/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "integrator/photon_caustics.h"

#include "scene/devicescene.h"
#include "scene/object.h"
#include "scene/scene.h"

#include "util/hash.h"
#include "util/math.h"

CCL_NAMESPACE_BEGIN

void photon_caustics_scene_bounds(const Scene *scene, PhotonCausticsParams &params)
{
  /* Only sun lights use the bounds: none without them. The same lights as
   * PhotonCausticsPass::update_lights() reads. */
  const DeviceScene &dscene = scene->dscene;
  const size_t num_lights = min(size_t(max(dscene.data.integrator.num_lights, 0)),
                                dscene.lights.size());
  bool has_sun = false;
  for (size_t i = 0; i < num_lights; i++) {
    if (dscene.lights.data()[i].type == LIGHT_SUN) {
      has_sun = true;
      break;
    }
  }
  if (!has_sun) {
    params.bounds_center = zero_float3();
    params.bounds_radius = 0.0f;
    return;
  }

  /* Objects that photons can hit: what scene_intersect() finds with the visibility of photon
   * rays. Lights are not traceable objects. */
  BoundBox bounds = BoundBox::empty;
  for (const Object *object : scene->objects) {
    if (object->is_traceable() &&
        (object->get_visibility() & (PATH_RAY_VISIBILITY_DIFFUSE | PATH_RAY_VISIBILITY_GLOSSY |
                                     PATH_RAY_VISIBILITY_TRANSMIT)))
    {
      bounds.grow(object->bounds);
    }
  }
  if (!bounds.valid()) {
    params.bounds_center = zero_float3();
    params.bounds_radius = 0.0f;
    return;
  }
  /* The sphere around the box, slightly larger so that rounding can't leave geometry outside. */
  params.bounds_center = bounds.center();
  params.bounds_radius = 0.5f * len(bounds.size()) * 1.001f + 1e-6f;
}

void PhotonCausticsPass::update_lights(const DeviceScene *device_scene,
                                       const PhotonCausticsParams &params)
{
  light_ids_.clear();
  light_cdf_.clear();
  bounds_center_ = params.bounds_center;
  bounds_radius_ = params.bounds_radius;

  /* Area, point, spot and sun lights. Each photon path picks a light with probability mostly
   * proportional to an estimate of its flux and divides its power by that probability, so any
   * estimate that is non-zero for every light that emits keeps the result unbiased; a better one
   * only spends the photons more evenly. The estimate is the flux of the light with a white
   * constant shader:
   * strength * |invarea| * area for area lights with full spread (|invarea| is 1 / area with
   * Normalize on, 1 with it off), and strength * pi * eval_fac * area for point lights, eval_fac
   * being invarea / pi and the area 4 pi r^2, or 4 for radius 0 (PointLight::area()). Spot lights
   * take the fraction of directions inside their cone. A sun's photons cross a disk that covers
   * the scene: strength * eval_fac / pdf * disk area, the radiance in a cone of solid angle 1 /
   * pdf (pdf 1 for angle 0, where eval_fac is the irradiance), about the irradiance times the disk
   * area. The shader, spread and blend are accounted for per photon.
   *
   * Only the real lights: portals are packed after them in the light array and most of their
   * kernel data is never written. */
  vector<float> power;
  const KernelLight *lights = device_scene->lights.data();
  const size_t num_lights = min(size_t(max(device_scene->data.integrator.num_lights, 0)),
                                device_scene->lights.size());
  for (size_t i = 0; i < num_lights; i++) {
    const KernelLight &klight = lights[i];
    const float strength = (fabsf(klight.strength[0]) + fabsf(klight.strength[1]) +
                            fabsf(klight.strength[2])) /
                           3.0f;
    float flux = 0.0f;
    if (klight.type == LIGHT_AREA) {
      flux = strength * fabsf(klight.area.invarea) * photon_area_light_area(&klight.area);
    }
    else if (klight.type == LIGHT_POINT || klight.type == LIGHT_SPOT) {
      const float radius = klight.spot.radius;
      const float area = (radius > 0.0f) ? 4.0f * M_PI_F * sqr(radius) : 4.0f;
      flux = strength * M_PI_F * klight.spot.eval_fac * area;
      if (klight.type == LIGHT_SPOT) {
        flux *= 0.5f * (1.0f - klight.spot.cos_half_spot_angle);
      }
    }
    else if (klight.type == LIGHT_SUN) {
      flux = strength * klight.sun.eval_fac / klight.sun.pdf * M_PI_F * sqr(bounds_radius_);
    }
    if (!(flux > 0.0f) || !isfinite_safe(flux)) {
      continue;
    }
    light_ids_.push_back(int(i));
    power.push_back(flux);
  }

  /* Light i is picked with probability 0.9 * flux_i / total + 0.1 / N, so that no light gets a
   * probability that rounds to zero in the float CDF (its caustics would be lost), and a light
   * whose node tree makes it far brighter than its estimate still gets photons. */
  double total = 0.0;
  for (const float p : power) {
    total += p;
  }
  const double uniform = 1.0 / double(max(power.size(), size_t(1)));
  light_cdf_.resize(light_ids_.size() + 1);
  light_cdf_[0] = 0.0f;
  double sum = 0.0;
  for (size_t i = 0; i < power.size(); i++) {
    sum += 0.9 * (power[i] / total) + 0.1 * uniform;
    light_cdf_[i + 1] = float(sum);
  }
  if (!light_ids_.empty()) {
    light_cdf_.back() = 1.0f;
  }
}

KernelPhotonEmit PhotonCausticsPass::emit_params(const int pass,
                                                 const int sample,
                                                 const uint scene_seed,
                                                 const int num_paths) const
{
  KernelPhotonEmit emit;
  emit.light_ids = light_ids_.data();
  emit.light_cdf = light_cdf_.data();
  emit.num_lights = int(light_ids_.size());
  emit.pass = uint(pass);
  emit.seed = hash_uint3(uint(sample), scene_seed, 0x7a3c9e51);
  emit.inv_num_paths = (num_paths > 0) ? 1.0f / float(num_paths) : 0.0f;
  emit.bounds_center = bounds_center_;
  emit.bounds_radius = bounds_radius_;
  return emit;
}

float PhotonCausticsPass::pass_radius(const PhotonCausticsParams &params, const int pass)
{
  return params.radius * sqrtf(powf(float(max(pass, 1)), params.alpha - 1.0f));
}

void PhotonCausticsPass::build(vector<KernelPhoton> &photons, const float radius)
{
  const size_t num = photons.size();
  const float cell_size = 2.0f * radius;

  /* Power-of-two table, at least twice the number of photons. */
  size_t table_size = 1024;
  while (table_size < 2 * num) {
    table_size *= 2;
  }
  const uint table_mask = uint(table_size - 1);

  kernel_map_.cell_size_inv = 1.0f / cell_size;
  kernel_map_.table_mask = table_mask;

  /* Counting sort by slot. */
  cell_start_.assign(table_size + 1, 0);
  vector<uint> slots(num);
  for (size_t i = 0; i < num; i++) {
    slots[i] = photon_grid_slot(photon_grid_cell(float3(photons[i].P), kernel_map_.cell_size_inv),
                                table_mask);
    cell_start_[slots[i] + 1]++;
  }
  for (size_t i = 0; i < table_size; i++) {
    cell_start_[i + 1] += cell_start_[i];
  }
  photons_.resize(num);
  vector<uint> fill(cell_start_.begin(), cell_start_.end() - 1);
  for (size_t i = 0; i < num; i++) {
    photons_[fill[slots[i]]++] = photons[i];
  }

  kernel_map_.photons = photons_.data();
  kernel_map_.cell_start = cell_start_.data();
  kernel_map_.num_photons = uint(num);
  kernel_map_.radius_sq = radius * radius;
  kernel_map_.inv_kernel_area = 1.0f / (M_PI_F * radius * radius);
  kernel_map_.half_thickness = PHOTON_GATHER_HALF_THICKNESS * radius;
}

CCL_NAMESPACE_END
