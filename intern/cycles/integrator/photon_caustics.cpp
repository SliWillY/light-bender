/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "integrator/photon_caustics.h"

#include "scene/devicescene.h"

#include "util/hash.h"
#include "util/math.h"

CCL_NAMESPACE_BEGIN

void PhotonCausticsPass::update_lights(const DeviceScene *device_scene)
{
  light_ids_.clear();
  light_cdf_.clear();

  /* Area lights only for now. Power estimate: the flux of a white emitter with full spread,
   * strength * |invarea| * area (|invarea| is 1 / area with Normalize on, 1 with it off). The
   * emission shader and the spread angle are accounted for per photon, so they only affect
   * efficiency.
   *
   * Only the real lights: portals are packed after them in the light array and most of their
   * kernel data is never written. */
  vector<float> power;
  const KernelLight *lights = device_scene->lights.data();
  const size_t num_lights = min(size_t(max(device_scene->data.integrator.num_lights, 0)),
                                device_scene->lights.size());
  for (size_t i = 0; i < num_lights; i++) {
    const KernelLight &klight = lights[i];
    if (klight.type != LIGHT_AREA) {
      continue;
    }
    const float invarea = fabsf(klight.area.invarea);
    const float area = photon_area_light_area(&klight.area);
    const float strength = (fabsf(klight.strength[0]) + fabsf(klight.strength[1]) +
                            fabsf(klight.strength[2])) /
                           3.0f;
    const float flux = strength * invarea * area;
    if (!(flux > 0.0f) || !isfinite_safe(flux)) {
      continue;
    }
    light_ids_.push_back(int(i));
    power.push_back(flux);
  }

  double total = 0.0;
  for (const float p : power) {
    total += p;
  }
  light_cdf_.resize(light_ids_.size() + 1);
  light_cdf_[0] = 0.0f;
  double sum = 0.0;
  for (size_t i = 0; i < power.size(); i++) {
    sum += power[i];
    light_cdf_[i + 1] = float(sum / total);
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
