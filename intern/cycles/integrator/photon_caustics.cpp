/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "integrator/photon_caustics.h"

#include <numeric>

#include "kernel/camera/projection.h"

#include "scene/background.h"
#include "scene/bake.h"
#include "scene/camera.h"
#include "scene/devicescene.h"
#include "scene/image.h"
#include "scene/light.h"
#include "scene/mesh.h"
#include "scene/object.h"
#include "scene/scene.h"
#include "scene/shader.h"
#include "scene/shader_graph.h"
#include "scene/shader_nodes.h"
#include "scene/volume.h"

#include "util/algorithm.h"
#include "util/hash.h"
#include "util/log.h"
#include "util/math.h"

CCL_NAMESPACE_BEGIN

static_assert(sizeof(KernelPhoton) == 60,
              "KernelPhoton: 48 bytes of position, normal, direction and power, 12 of bounce "
              "counts, light index and flags");

/* Probability that a photon aims at the casters, with Casters: All and Selected (M3.6.T3, D94 B:
 * Selected aimed every photon before, and lost the light that reaches a caster through fog, a ray
 * portal or by a bounce). The rest samples its light as without casters, so the caustics of every
 * surface stay correct; M0 validated 0.8. The two modes differ only in what they store. */
static constexpr float PHOTON_AIM_PROBABILITY = 0.8f;

/* Objects that photons can hit: what scene_intersect() finds with the visibility of photon rays,
 * with Volume Caustics (`volume`) also objects visible only to Volume Scatter rays, which a camera
 * path reaches after a scatter in a volume, where the cut applies (M3.GF, gate review A-n6:
 * photon_trace()'s trace_visibility). Lights are not traceable objects. */
static bool photon_caustics_object_traced(const Object *object, const bool volume)
{
  const uint kinds = PATH_RAY_VISIBILITY_DIFFUSE | PATH_RAY_VISIBILITY_GLOSSY |
                     PATH_RAY_VISIBILITY_TRANSMIT |
                     (volume ? uint(PATH_RAY_VISIBILITY_VOLUME_SCATTER) : 0u);
  return object->is_traceable() && (object->get_visibility() & kinds);
}

/* An object's world bounds, motion included. With motion blur, Object::compute_bounds() samples
 * the motion at t = 0, 1/128 .. 127/128 and misses its end: the bounds at t = 1 are added here. */
static BoundBox photon_caustics_object_bounds(const Scene *scene, const Object *object)
{
  BoundBox bounds = object->bounds;
  if (scene->need_motion() == Scene::MOTION_BLUR && object->use_motion()) {
    const array<Transform> &motion = object->get_motion();
    bounds.grow(object->get_geometry()->bounds.transformed(&motion[motion.size() - 1]));
  }
  return bounds;
}

/* The sphere around a box, slightly larger so that rounding can't leave geometry outside. */
static void photon_caustics_box_sphere(const BoundBox &bounds, float3 &center, float &radius)
{
  center = bounds.center();
  radius = 0.5f * len(bounds.size()) * 1.001f + 1e-6f;
}

/* The world as an emitter. It emits photons if its shader's emission isn't zero, with or without
 * a background light: camera paths get the light of a world that light sampling doesn't serve (a
 * plain colour, or Multiple Importance off) by rays that leave the scene. The estimate of its
 * average radiance, for the emitter pick, is the background light's (from the importance map,
 * LightManager::device_update_background()) or, without one, the shader's emission estimate.
 *
 * Whether that estimate can be far wrong (the emitter pick, update_lights()). The importance map
 * evaluates the shader itself, with the flags the photons use (PATH_RAY_EMISSION and no ray type,
 * bake.h and photon_emit_world()), so textures, Sky and a Light Path mix are all in it. Without a map
 * a constant shader's estimate is exact, but a linked Color or Strength reads as 1
 * (output_estimate_emission()), whatever the texture holds: that one can be far wrong. */
static void photon_caustics_world(const Scene *scene, PhotonCausticsSceneData &data)
{
  data.world_radiance = 0.0f;
  data.world_radiance_exact = false;
  data.world_cast = scene->background->get_photon_caustics_cast();
  const Shader *shader = scene->background->get_shader(scene);
  if (!shader || is_zero(shader->emission_estimate)) {
    return;
  }
  float radiance = average(fabs(shader->emission_estimate));
  data.world_radiance_exact = shader->emission_is_constant;
  for (const Object *object : scene->objects) {
    const Geometry *geometry = object->get_geometry();
    if (!geometry || !geometry->is_light()) {
      continue;
    }
    const Light *light = static_cast<const Light *>(geometry);
    if (light->is_background_light() && light->get_is_enabled()) {
      const float average_radiance =
          static_cast<const BackgroundLight *>(light)->get_average_radiance();
      if (average_radiance > 0.0f && isfinite_safe(average_radiance)) {
        radiance = average_radiance;
        data.world_radiance_exact = true;
      }
    }
  }
  data.world_radiance = isfinite_safe(radiance) ? radiance : 0.0f;
}

static void photon_caustics_scene_bounds(const Scene *scene,
                                         const bool volume,
                                         PhotonCausticsSceneData &data)
{
  data.bounds_center = zero_float3();
  data.bounds_radius = 0.0f;
  data.geometry_center = zero_float3();
  data.has_geometry = false;

  BoundBox bounds = BoundBox::empty;
  for (const Object *object : scene->objects) {
    if (photon_caustics_object_traced(object, volume)) {
      bounds.grow(photon_caustics_object_bounds(scene, object));
    }
  }
  if (!bounds.valid()) {
    return;
  }
  /* The auto radius's last fallback (photon_caustics_auto_radius()). */
  float geometry_radius = 0.0f;
  photon_caustics_box_sphere(bounds, data.geometry_center, geometry_radius);
  data.has_geometry = true;

  /* Only sun lights and the world use the bounds: none without them. The same lights as
   * PhotonCausticsPass::update_lights() reads. */
  const DeviceScene &dscene = scene->dscene;
  const size_t num_lights = min(size_t(max(dscene.data.integrator.num_lights, 0)),
                                dscene.lights.size());
  bool has_sun = (data.world_radiance > 0.0f);
  for (size_t i = 0; i < num_lights; i++) {
    if (dscene.lights.data()[i].type == LIGHT_SUN) {
      has_sun = true;
      break;
    }
  }
  if (has_sun) {
    photon_caustics_box_sphere(bounds, data.bounds_center, data.bounds_radius);
  }
}

/* Three 10 bit coordinates interleaved into a 30 bit Morton code. */
static uint photon_caustics_morton_spread(uint v)
{
  v &= 0x3ff;
  v = (v | (v << 16)) & 0x030000ff;
  v = (v | (v << 8)) & 0x0300f00f;
  v = (v | (v << 4)) & 0x030c30c3;
  v = (v | (v << 2)) & 0x09249249;
  return v;
}

/* Whether a lobe of this roughness (Shader::photon_cast_roughness, photon_sharp_roughness; FLT_MAX:
 * none) is sharp under the roughness threshold `rough_threshold` (T^4, as the kernel has it: a lobe
 * is rough when its alphas' product reaches it, photon_lobe_is_rough()); every lobe is without the
 * threshold (0). */
static bool photon_caustics_roughness_sharp(const float roughness, const float rough_threshold)
{
  return roughness < FLT_MAX &&
         (!(rough_threshold > 0.0f) || sqr(sqr(roughness)) < rough_threshold);
}

/* Whether an object is ticked as a caster, or uses a ticked material in any slot (decision D25). */
static bool photon_caustics_object_ticked(const Object *object)
{
  if (object->get_photon_caustics_cast()) {
    return true;
  }
  for (const Node *node : object->get_geometry()->get_used_shaders()) {
    if (static_cast<const Shader *>(node)->get_photon_caustics_cast()) {
      return true;
    }
  }
  return false;
}

/* Automatic aiming (M3.T8-B, design M3.T7 §8): on unless the test variable CYCLES_PHOTON_AUTO_AIM
 * is 0. */
static bool photon_caustics_auto_aim_enabled()
{
  static const bool enabled = []() {
    const char *value = getenv("CYCLES_PHOTON_AUTO_AIM");
    const bool on = !(value && *value && atoi(value) == 0);
    if (!on) {
      LOG_INFO << "Caustic photons: CYCLES_PHOTON_AUTO_AIM=0, no automatic aiming";
    }
    return on;
  }();
  return enabled;
}

/* M3.5.T0F: the smallest pick of an emitter without the floor: 2^-20, 16 steps of the float CDF just
 * below 1 (2^-24), where the last emitter (the world) sits. */
static constexpr double PHOTON_PICK_MINIMUM = 1.0 / 1048576.0;

/* The emitter pick before M3.5.T0F (the floor on every emitter, a lamp's estimate white whatever its
 * constant shader) under the test variable CYCLES_PHOTON_PICK_OLD=1. */
static bool photon_caustics_pick_old()
{
  static const bool old = []() {
    const char *value = getenv("CYCLES_PHOTON_PICK_OLD");
    const bool on = value && *value && atoi(value) != 0;
    if (on) {
      LOG_INFO << "Caustic photons: CYCLES_PHOTON_PICK_OLD=1, the floor on every emitter";
    }
    return on;
  }();
  return old;
}

/* M3.5.T0F-D (D86): each exact emitter gets a floor PHOTON_PICK_FLOOR / N of the pick, N the
 * emitters, as a hedge for a dim exact emitter that makes the caustic in view beside a bright one: a
 * lamp's caustic beside a sun with 1000x its flux was 25x noisier than with the pick before M3.5.T0F
 * without the floor, 6.5x with it (M3.5.T0F-C item 7). It costs a near-black world beside a lamp
 * 0.5% of the paths. With one emitter nothing changes: its pick is 1. */
static constexpr double PHOTON_PICK_FLOOR = 0.01;

/* The floor F of the pick for exact emitters: PHOTON_PICK_FLOOR, or the test variable
 * CYCLES_PHOTON_PICK_FLOOR=F (M3.5.T0F-C; 0 turns the floor off, M3.5.T0F's pick, for comparisons;
 * at most 0.5). */
static double photon_caustics_pick_floor()
{
  static const double floor = []() {
    const char *value = getenv("CYCLES_PHOTON_PICK_FLOOR");
    if (!(value && *value)) {
      return PHOTON_PICK_FLOOR;
    }
    const double v = atof(value);
    const double f = (v > 0.0) ? std::min(v, 0.5) : 0.0;
    LOG_INFO << "Caustic photons: CYCLES_PHOTON_PICK_FLOOR=" << f << ", a floor " << f
             << " / N on exact emitters";
    return f;
  }();
  return floor;
}

/* M3.5.T0F: the throughput from which a photon path always goes on (photon_russian_roulette()), by
 * a sweep: 0.2 / 0.1 / 0.05 / 0.03 read a geometric mean of 1.35 / 1.36 / 1.35 / 1.35 over the rows,
 * and 2.6 / 3.7 / 4.2 / 4.2 on Ola's perfume. */
static constexpr float PHOTON_ROULETTE_REF = 0.05f;

struct PhotonRouletteRefs {
  float ref;
  float volume;
};

/* The roulette's constants, or the test variables CYCLES_PHOTON_ROULETTE_REF (1 = the rule before
 * M3.5.T0F) and CYCLES_PHOTON_ROULETTE_REF_VOLUME. At a volume scatter the rule before M3.5.T0F
 * stays: Volume Caustics' cost and memory are bounded by it, and the sweep's reference there was
 * worse on a fog box (median tile gain 1.39 against 1.52, photon time 47.5 against 38.6 ms). */
static const PhotonRouletteRefs &photon_caustics_roulette_refs()
{
  static const PhotonRouletteRefs refs = []() {
    const auto read = [](const char *name, const float fallback) {
      const char *value = getenv(name);
      const float parsed = (value && *value) ? float(atof(value)) : 0.0f;
      return (parsed > 0.0f && parsed <= 1.0f) ? parsed : fallback;
    };
    PhotonRouletteRefs r;
    r.ref = read("CYCLES_PHOTON_ROULETTE_REF", PHOTON_ROULETTE_REF);
    r.volume = read("CYCLES_PHOTON_ROULETTE_REF_VOLUME", 1.0f);
    LOG_INFO << "Caustic photons: roulette reference " << r.ref << ", at a volume scatter "
             << r.volume;
    return r;
  }();
  return refs;
}

/* The photon-pass skip (M3.T8-B): on unless the test variable CYCLES_PHOTON_PASS_SKIP is 0. */
static bool photon_caustics_skip_enabled()
{
  static const bool enabled = []() {
    const char *value = getenv("CYCLES_PHOTON_PASS_SKIP");
    const bool on = !(value && *value && atoi(value) == 0);
    if (!on) {
      LOG_INFO << "Caustic photons: CYCLES_PHOTON_PASS_SKIP=0, the photon pass is never skipped";
    }
    return on;
  }();
  return enabled;
}

/* A Caustics Only light stays hidden from camera paths while photons are on, and in a render where
 * no photon is emitted it lights nothing: with every light Caustics Only the render is black. By
 * the rule, but said aloud (M3.6.T3 item 9, T0's N5), wherever a render emits no photon: `why`
 * says which rule left none. */
static void photon_caustics_only_warning(const Scene *scene, const char *why)
{
  int num_caustics_only = 0;
  for (const Object *object : scene->objects) {
    const Geometry *geometry = object->get_geometry();
    if (geometry && geometry->is_light() &&
        static_cast<const Light *>(geometry)->is_photon_caustics_only)
    {
      num_caustics_only++;
    }
  }
  if (num_caustics_only > 0) {
    LOG_WARNING << "Caustic photons: " << num_caustics_only
                << (num_caustics_only == 1 ? " light is" : " lights are") << " Caustics Only, but "
                << why << ": Caustics Only lights light nothing in this render";
  }
}

/* The photon-pass skip (M3.T8-B): with nothing ticked, whether no material of an object photons
 * can hit (with Volume Caustics also of one visible to Volume Scatter rays,
 * photon_caustics_object_traced()) has a lobe that the caustics cut can drop under the roughness
 * threshold
 * (Shader::photon_sharp_roughness: also Principled's dielectric specular and coat, and linked
 * roughness or weights, a wider set than automatic aiming's). Then no photon path can take a cut
 * bounce, so no photon could be stored, and camera paths cut nothing: no photon pass is traced, and
 * the image is the one the pass would give. */
static void photon_caustics_skip(const Scene *scene,
                                 const PhotonCausticsParams &params,
                                 PhotonCausticsSceneData &data)
{
  data.skip_pass = false;
  if (data.any_ticked || !photon_caustics_skip_enabled()) {
    return;
  }
  for (const Object *object : scene->objects) {
    if (!photon_caustics_object_traced(object, params.use_volume)) {
      continue;
    }
    for (const Node *node : object->get_geometry()->get_used_shaders()) {
      if (photon_caustics_roughness_sharp(static_cast<const Shader *>(node)->photon_sharp_roughness,
                                          params.rough_threshold))
      {
        return;
      }
    }
  }
  data.skip_pass = true;
  LOG_INFO << "Caustic photons: nothing is ticked and no material can make caustics under the "
              "roughness threshold: no photon pass is traced";
  photon_caustics_only_warning(scene,
                               "no photon pass is traced (nothing is ticked and no material can "
                               "make caustics under the Glossy Threshold)");
}

/* Bounding spheres of the casters: one per object that photons can hit and that is ticked or uses
 * a ticked material in any slot (decision D25), from the object's world bounds, motion included.
 * With Casters: All and nothing ticked, automatic aiming (M3.T8-B) takes the objects a user would
 * tick: those with a material whose surface can make caustics under the roughness threshold
 * (Shader::photon_cast_roughness: Glass and Refraction nodes, Glossy and Metallic nodes and
 * Principled with Metallic or Transmission below T, Toon's glossy, OSL scripts, any linked
 * roughness or weight); Principled's dielectric specular and coat alone don't make a caster. Any
 * tick turns it off. Instances are separate objects with a sphere each. Above PHOTON_MAX_CASTERS,
 * the spheres are sorted by the Morton code of their centres and contiguous runs are merged, so
 * nearby casters share a sphere. Deterministic: the order of the scene's objects and a stable
 * sort. */
static void photon_caustics_casters(const Scene *scene,
                                    const PhotonCausticsParams &params,
                                    PhotonCausticsSceneData &data)
{
  data.smallest_caster_radius = 0.0f;
  data.any_ticked = false;
  for (const Object *object : scene->objects) {
    if (photon_caustics_object_traced(object, params.use_volume) &&
        photon_caustics_object_ticked(object))
    {
      data.any_ticked = true;
      break;
    }
  }
  const bool auto_aim = !params.casters_selected && !data.any_ticked &&
                        photon_caustics_auto_aim_enabled();
  string auto_names;
  int num_auto = 0;

  vector<KernelPhotonCaster> spheres;
  for (const Object *object : scene->objects) {
    if (!photon_caustics_object_traced(object, params.use_volume)) {
      continue;
    }
    bool cast = photon_caustics_object_ticked(object);
    if (!cast && auto_aim) {
      for (const Node *node : object->get_geometry()->get_used_shaders()) {
        if (photon_caustics_roughness_sharp(
                static_cast<const Shader *>(node)->photon_cast_roughness, params.rough_threshold))
        {
          cast = true;
          break;
        }
      }
      if (cast) {
        num_auto++;
        if (num_auto <= 16) {
          auto_names += string((num_auto > 1) ? ", " : "") + object->name.c_str();
        }
      }
    }
    if (!cast) {
      continue;
    }
    float3 center;
    float radius;
    photon_caustics_box_sphere(photon_caustics_object_bounds(scene, object), center, radius);
    KernelPhotonCaster caster;
    caster.center = center;
    caster.radius = radius;
    /* M3.13.T1: take the smallest radius before merging aiming spheres. */
    if (radius > 0.0f && isfinite_safe(radius) &&
        (data.smallest_caster_radius == 0.0f || radius < data.smallest_caster_radius))
    {
      data.smallest_caster_radius = radius;
    }
    spheres.push_back(caster);
  }
  if (auto_aim) {
    if (num_auto > 0) {
      LOG_INFO << "Caustic photons: automatic aiming (Casters All, nothing ticked) at " << num_auto
               << " objects with a material that can make caustics: " << auto_names
               << ((num_auto > 16) ? ", ..." : "");
    }
    else {
      LOG_INFO << "Caustic photons: automatic aiming (Casters All, nothing ticked) found no object "
                  "with a material that can make caustics";
    }
  }

  const size_t num = spheres.size();
  if (num <= PHOTON_MAX_CASTERS) {
    data.num_casters = int(num);
    for (size_t i = 0; i < num; i++) {
      data.casters[i] = spheres[i];
    }
    return;
  }

  BoundBox centers = BoundBox::empty;
  for (const KernelPhotonCaster &sphere : spheres) {
    centers.grow(float3(sphere.center));
  }
  const float3 size = centers.size();
  /* Morton code in the high bits, the object's position in the list in the low ones. */
  vector<uint64_t> order(num);
  for (size_t i = 0; i < num; i++) {
    const float3 p = float3(spheres[i].center) - centers.min;
    uint q[3];
    for (int axis = 0; axis < 3; axis++) {
      const float t = (size[axis] > 0.0f) ? p[axis] / size[axis] : 0.0f;
      q[axis] = uint(clamp(t * 1023.0f + 0.5f, 0.0f, 1023.0f));
    }
    const uint code = photon_caustics_morton_spread(q[0]) |
                      (photon_caustics_morton_spread(q[1]) << 1) |
                      (photon_caustics_morton_spread(q[2]) << 2);
    order[i] = (uint64_t(code) << 32) | uint64_t(i);
  }
  sort(order.begin(), order.end());

  for (int run = 0; run < PHOTON_MAX_CASTERS; run++) {
    const size_t begin = num * run / PHOTON_MAX_CASTERS;
    const size_t end = num * (run + 1) / PHOTON_MAX_CASTERS;
    BoundBox box = BoundBox::empty;
    for (size_t i = begin; i < end; i++) {
      const KernelPhotonCaster &sphere = spheres[order[i] & 0xffffffff];
      box.grow(float3(sphere.center), sphere.radius);
    }
    /* A sphere around the run's spheres: centred on their box, reaching the farthest one. */
    const float3 center = box.center();
    float radius = 0.0f;
    for (size_t i = begin; i < end; i++) {
      const KernelPhotonCaster &sphere = spheres[order[i] & 0xffffffff];
      radius = max(radius, len(float3(sphere.center) - center) + sphere.radius);
    }
    data.casters[run].center = center;
    data.casters[run].radius = radius * 1.001f + 1e-6f;
  }
  data.num_casters = PHOTON_MAX_CASTERS;
  LOG_INFO << "Caustic photons: " << num << " caster objects merged into " << PHOTON_MAX_CASTERS
           << " bounding spheres";
}

/* Whether a photon leaving the light can meet the caster's bounding sphere on its first segment,
 * which is what aiming needs. Only what is certain counts as out of reach, and a test that can't
 * decide (NaN) says the light reaches: an area light emits on the side its normal points to, so
 * not at a sphere behind the plane through its farthest point along the normal (a sheared light's
 * points lie off the plane through its centre), and a spot light inside its cone (the wider one
 * under non-uniform scale, as photon_emit_point_light() samples it), which must overlap the cone
 * photons aim at: from the centre toward the sphere grown by the light's radius. Spread, blend
 * and blockers are left to the photons. Point lights and suns reach every caster. */
static bool photon_caustics_light_reaches(const KernelLight &klight,
                                          const KernelPhotonCaster &caster)
{
  const float3 to_center = float3(caster.center) - float3(klight.co);
  if (klight.type == LIGHT_AREA) {
    const float3 dir = float3(klight.area.dir);
    const float extent = 0.5f * (fabsf(dot(float3(klight.area.axis_u), dir)) * klight.area.len_u +
                                 fabsf(dot(float3(klight.area.axis_v), dir)) * klight.area.len_v);
    return !(dot(to_center, dir) <= -caster.radius - extent);
  }
  if (klight.type == LIGHT_SPOT) {
    const float radius = caster.radius + klight.spot.radius;
    const float distance = len(to_center);
    if (!(distance > radius)) {
      return true;
    }
    /* A milliradian more, so that rounding never puts a caster out of reach. */
    const float angle = safe_acosf(dot(to_center, float3(klight.spot.dir)) / distance);
    return !(angle > safe_acosf(klight.spot.cos_half_larger_spread) +
                         safe_asinf(radius / distance) + 1e-3f);
  }
  return true;
}

static bool photon_caustics_light_reaches_casters(const KernelLight &klight,
                                                  const PhotonCausticsSceneData &data)
{
  for (int i = 0; i < data.num_casters; i++) {
    if (photon_caustics_light_reaches(klight, data.casters[i])) {
      return true;
    }
  }
  return false;
}

/* Cast Photon Caustics of each light in the device scene's light array (the real lights, as
 * PhotonCausticsPass::update_lights() reads them), and whether it can reach a caster. Returns
 * whether any light that emits photons has it on (an area, point, spot or sun light, not the
 * world's background light, whose setting nobody can untick), and in `any_reaching` whether one
 * of those can also reach a caster. */
static bool photon_caustics_lights(const Scene *scene,
                                   PhotonCausticsSceneData &data,
                                   bool &any_reaching)
{
  const DeviceScene &dscene = scene->dscene;
  const size_t num_lights = min(size_t(max(dscene.data.integrator.num_lights, 0)),
                                dscene.lights.size());
  data.light_cast.assign(num_lights, false);
  data.light_reaches.assign(num_lights, false);
  data.light_constant_emission.assign(num_lights, -1.0f);
  bool any = false;
  any_reaching = false;
  for (size_t i = 0; i < num_lights; i++) {
    const KernelLight &klight = dscene.lights.data()[i];
    data.light_reaches[i] = photon_caustics_light_reaches_casters(klight, data);
    const int object_id = klight.object_id;
    if (object_id < 0 || object_id >= int(scene->objects.size())) {
      continue;
    }
    const Geometry *geometry = scene->objects[object_id]->get_geometry();
    if (geometry && geometry->is_light()) {
      const Light *light = static_cast<const Light *>(geometry);
      data.light_cast[i] = light->get_photon_caustics_cast();
      /* As Light::has_contribution(). */
      const Shader *shader = light->get_shader() ? light->get_shader() : scene->default_light;
      if (shader->emission_is_constant) {
        data.light_constant_emission[i] = average(fabs(shader->emission_estimate));
      }
      if (klight.type == LIGHT_AREA || klight.type == LIGHT_POINT || klight.type == LIGHT_SPOT ||
          klight.type == LIGHT_SUN)
      {
        any |= data.light_cast[i];
        any_reaching |= data.light_cast[i] && data.light_reaches[i];
      }
    }
  }
  return any;
}

/* Mesh emitters: the mesh objects (not volumes) that camera paths can hit by a bounce and that
 * have emissive triangles, whatever their materials' Emission Sampling: camera paths get the light
 * of a triangle that isn't sampled as a light by hitting it. Only the triangles of materials with
 * Emit Photons on, with Casters: All and Selected (decision D62: the light of the others makes no
 * caustics, as with the caustics cut alone).
 *
 * Each emitter gets its emissive triangles and a CDF over them by world area times the shader's
 * emission estimate. The kernel reads a triangle's probability back from the same float CDF and
 * mixes a uniform pick into it, so the estimate only spends the photons, it can't bias them.
 * Textures, and whether a side emits at all, are accounted for per photon. */
static void photon_caustics_mesh_emitters(const Scene *scene,
                                          const bool volume,
                                          PhotonCausticsSceneData &data)
{
  data.mesh_emitters.clear();
  data.mesh_prims.clear();
  data.mesh_cdf.clear();
  data.mesh_flux.clear();
  data.mesh_flux_exact.clear();

  vector<float> shader_emission;
  vector<double> weights;
  size_t num_unrecorded = 0;
  for (const Object *object : scene->objects) {
    const Geometry *geometry = object->get_geometry();
    if (!geometry || !geometry->is_mesh() || !photon_caustics_object_traced(object, volume)) {
      continue;
    }
    const Mesh *mesh = static_cast<const Mesh *>(geometry);

    /* Emission estimate of each used shader; zero for one that emits no photons. */
    const array<Node *> &used_shaders = mesh->get_used_shaders();
    shader_emission.assign(used_shaders.size(), 0.0f);
    bool any_emission = false;
    bool flux_exact = true;
    for (size_t i = 0; i < used_shaders.size(); i++) {
      const Shader *shader = static_cast<const Shader *>(used_shaders[i]);
      if (!shader->get_photon_caustics_emit()) {
        continue;
      }
      shader_emission[i] = average(fabs(shader->emission_estimate));
      any_emission |= shader_emission[i] > 0.0f;
      /* A linked Color or Strength reads as 1 in the estimate, and Principled's emission isn't a
       * constant either (output_estimate_emission()). */
      flux_exact &= !(shader_emission[i] > 0.0f) || shader->emission_is_constant;
    }
    if (!any_emission) {
      continue;
    }
    if (object->index < 0 || uint(object->index) > PHOTON_LIGHT_MASK) {
      /* The photon record has PHOTON_LIGHT_BITS bits for the emitter's object. */
      num_unrecorded++;
      continue;
    }

    const size_t num_triangles = mesh->num_triangles();
    const packed_float3 *positions = mesh->get_position();
    const array<int> &triangle_shader = mesh->get_shader();
    const bool transform_applied = mesh->transform_applied;
    const Transform tfm = object->get_tfm();
    const size_t prim_offset = data.mesh_prims.size();
    weights.clear();
    double total = 0.0;
    for (size_t i = 0; i < num_triangles; i++) {
      const size_t shader_index = size_t(triangle_shader[i]);
      if (shader_index >= shader_emission.size() || !(shader_emission[shader_index] > 0.0f)) {
        continue;
      }
      const Mesh::Triangle triangle = mesh->get_triangle(i);
      if (!triangle.valid(positions)) {
        continue;
      }
      float3 p1 = positions[triangle.v[0]];
      float3 p2 = positions[triangle.v[1]];
      float3 p3 = positions[triangle.v[2]];
      if (!transform_applied) {
        p1 = transform_point(&tfm, p1);
        p2 = transform_point(&tfm, p2);
        p3 = transform_point(&tfm, p3);
      }
      const double weight = double(triangle_area(p1, p2, p3)) *
                            double(shader_emission[shader_index]);
      if (!(weight > 0.0) || !std::isfinite(weight)) {
        continue;
      }
      data.mesh_prims.push_back(int(i + mesh->prim_offset));
      weights.push_back(weight);
      total += weight;
    }
    if (weights.empty()) {
      continue;
    }

    KernelPhotonMeshEmitter emitter;
    emitter.object = object->index;
    emitter.prim_offset = int(prim_offset);
    emitter.cdf_offset = int(data.mesh_cdf.size());
    emitter.num_prims = int(weights.size());
    data.mesh_emitters.push_back(emitter);
    /* The flux of one side, as for an area light of that area and radiance. */
    data.mesh_flux.push_back(float(M_PI * total));
    data.mesh_flux_exact.push_back(flux_exact);

    /* Float CDF. The step of a small triangle can round to zero: the kernel mixes a uniform pick
     * into it (PHOTON_MESH_TRIANGLE_UNIFORM), so every triangle still emits. */
    data.mesh_cdf.push_back(0.0f);
    double sum = 0.0;
    for (const double weight : weights) {
      sum += weight;
      data.mesh_cdf.push_back(min(float(sum / total), 1.0f));
    }
    data.mesh_cdf.back() = 1.0f;
  }

  if (num_unrecorded) {
    LOG_WARNING << "Caustic photons: " << num_unrecorded << " emissive objects beyond the first "
                << PHOTON_LIGHT_MASK + 1 << " objects emit no photons";
  }
  LOG_DEBUG << "Caustic photons: " << data.mesh_emitters.size() << " mesh emitters with "
            << data.mesh_prims.size() << " emissive triangles";
}

/* Emitters that may lie inside a volume object: those whose bounds overlap the bounds of an
 * object with a volume, as Camera::device_update_volume() decides it for the camera. Only their
 * photons find the volume objects around their start point by tracing
 * (photon_volume_stack_init()); the others start with the world's volume alone. Suns and the
 * world start outside the scene's bounds, which hold every object photons can hit. A mesh
 * emitter's own volume doesn't count: the kernel tells from the side a photon leaves on whether
 * it starts inside (photon_volume_stack_set_emitter()). */
static void photon_caustics_volumes(const Scene *scene, PhotonCausticsSceneData &data)
{
  const DeviceScene &dscene = scene->dscene;
  const size_t num_lights = min(size_t(max(dscene.data.integrator.num_lights, 0)),
                                dscene.lights.size());
  data.light_in_volume.assign(num_lights, false);
  data.mesh_in_volume.assign(data.mesh_emitters.size(), false);
  vector<BoundBox> volumes;
  vector<int> volume_objects;
  /* The volume stack entries that can occur (object, shader index), for the GPU trace's table. */
  vector<int2> entries;
  for (size_t i = 0; i < scene->objects.size(); i++) {
    const Object *object = scene->objects[i];
    const Geometry *geometry = object->get_geometry();
    if (geometry && geometry->has_volume && object->bounds.valid()) {
      volumes.push_back(photon_caustics_object_bounds(scene, object));
      volume_objects.push_back(int(i));
      for (const Node *node : geometry->get_used_shaders()) {
        const Shader *shader = static_cast<const Shader *>(node);
        if (shader->has_volume) {
          entries.push_back(make_int2(int(i), int(shader->id)));
        }
      }
    }
  }
  {
    const Shader *world = scene->background->get_shader(scene);
    if (world && world->has_volume) {
      /* The world's stack entry has the background light's object, if any
       * (photon_volume_stack_init()). */
      entries.push_back(make_int2(dscene.data.background.object_index, int(world->id)));
    }
  }
  data.volume_keys.clear();
  if (!entries.empty()) {
    /* Open addressing with linear probing, at most half full, as photon_volume_coeff_find()
     * probes it. */
    uint size = 16;
    while (size < 2 * entries.size()) {
      size *= 2;
    }
    data.volume_keys.assign(size, make_int2(0, -1));
    for (const int2 &e : entries) {
      uint slot = hash_uint2(uint(e.x), uint(e.y)) & (size - 1);
      while (data.volume_keys[slot].y >= 0 &&
             !(data.volume_keys[slot].x == e.x && data.volume_keys[slot].y == e.y))
      {
        slot = (slot + 1) & (size - 1);
      }
      data.volume_keys[slot] = e;
    }
  }
  if (volumes.empty()) {
    return;
  }
  auto overlaps_volume = [&](const BoundBox &bounds, const int own_object) {
    for (size_t i = 0; i < volumes.size(); i++) {
      /* BoundBox::intersects() isn't const. */
      BoundBox &volume = volumes[i];
      if (volume_objects[i] != own_object && volume.intersects(bounds)) {
        return true;
      }
    }
    return false;
  };
  for (size_t i = 0; i < num_lights; i++) {
    const KernelLight &klight = dscene.lights.data()[i];
    float3 extent;
    if (klight.type == LIGHT_AREA) {
      extent = 0.5f * (fabs(float3(klight.area.axis_u)) * klight.area.len_u +
                       fabs(float3(klight.area.axis_v)) * klight.area.len_v);
    }
    else if (klight.type == LIGHT_POINT || klight.type == LIGHT_SPOT) {
      extent = make_float3(klight.spot.radius);
    }
    else {
      continue;
    }
    /* A margin, so that rounding can't put a light on a volume's boundary outside. */
    extent += make_float3(1e-4f * (1.0f + reduce_max(fabs(float3(klight.co)))));
    data.light_in_volume[i] = overlaps_volume(
        BoundBox(float3(klight.co) - extent, float3(klight.co) + extent), OBJECT_NONE);
  }
  for (size_t i = 0; i < data.mesh_emitters.size(); i++) {
    const int object = data.mesh_emitters[i].object;
    data.mesh_in_volume[i] = overlaps_volume(
        photon_caustics_object_bounds(scene, scene->objects[object]), object);
  }
}

/* Whether the caustics cut can leave a closure that camera paths sample as glossy: with SVM only
 * the hair closures (Hair BSDF, Principled Hair), which the cut never drops; with Open Shading
 * Language reflection(), refraction() and phong_ramp() too, in any shader. Without such a closure
 * photons skip the share of glossy rays at their vertices (integrator_photon_trace()). */
static void photon_caustics_shading(const Scene *scene, PhotonCausticsSceneData &data)
{
  data.cut_keeps_glossy = scene->shader_manager->use_osl();
  data.camera_dependent = false;
  /* M3.13.T1: keep scanning after hair or OSL. A Bump output can drive any socket,
   * and a Normal Map alone doesn't need a height step. OSL scripts can read Dx/Dy
   * directly. Include image cache candidates even without SVM derivative flags. */
  data.needs_footprint = false;
  const bool cache = scene->image_manager->get_use_texture_cache();
  for (const Shader *shader : scene->shaders) {
    if (!shader->reference_count() || !shader->graph) {
      continue;
    }
    data.needs_footprint |= shader->has_bump_from_displacement;
    for (ShaderNode *node : shader->graph->nodes) {
      if (node->special_type == SHADER_SPECIAL_TYPE_BUMP ||
          node->special_type == SHADER_SPECIAL_TYPE_OSL || node->need_derivatives() ||
          node->bump != SHADER_BUMP_NONE ||
          (cache && node->special_type == SHADER_SPECIAL_TYPE_IMAGE_SLOT) ||
          (node->type == WireframeNode::get_node_type() &&
           static_cast<WireframeNode *>(node)->get_use_pixel_size()))
      {
        data.needs_footprint = true;
      }
      /* B13 item 4: moving the view can change a photon's colour or direction.
       * An unused Camera or Window socket does not invalidate the maps. */
      if (node->type == TextureCoordinateNode::get_node_type()) {
        data.camera_dependent |= !node->output("Camera")->links.empty() ||
                                 !node->output("Window")->links.empty();
      }
      else if (node->type == VectorTransformNode::get_node_type()) {
        const auto *transform = static_cast<VectorTransformNode *>(node);
        data.camera_dependent |= transform->get_convert_from() ==
                                     NODE_VECTOR_TRANSFORM_CONVERT_SPACE_CAMERA ||
                                 transform->get_convert_to() ==
                                     NODE_VECTOR_TRANSFORM_CONVERT_SPACE_CAMERA;
      }
      else if (node->type == CameraNode::get_node_type()) {
        data.camera_dependent = true;
      }
      if (data.cut_keeps_glossy || node->special_type != SHADER_SPECIAL_TYPE_CLOSURE) {
        continue;
      }
      const ClosureType type = node->get_closure_type();
      if (type == CLOSURE_BSDF_HAIR_REFLECTION_ID || type == CLOSURE_BSDF_HAIR_TRANSMISSION_ID ||
          type == CLOSURE_BSDF_HAIR_CHIANG_ID || type == CLOSURE_BSDF_HAIR_HUANG_ID)
      {
        data.cut_keeps_glossy = true;
      }
    }
  }
  LOG_DEBUG << "Caustic photons: shader footprint " << (data.needs_footprint ? "on" : "off");
}

/* Time slabs (M3.6.T3 item 7): what moves during the shutter (PhotonCausticsSceneData::motion_any,
 * motion_receiver). Object::use_motion() and Geometry::has_motion_blur() hold only real motion
 * (Object::update_motion() clears equal steps; a mesh has motion positions only where they
 * differ). A volume moved by its velocity field has neither: it moves if it has a velocity
 * attribute and a Velocity Scale other than 0, the rule of the kernel's
 * SD_OBJECT_HAS_VOLUME_MOTION (ObjectManager::device_update_object_transform()).
 *
 * A moving object counts as a receiver unless it can't gather: Receive off (no photon is stored
 * on it or in it), or none of its materials has a surface lobe that gathers and, with Volume
 * Caustics, none has a volume that scatters, where the beam estimate gathers (M3.6.T3F item 4: a
 * moving fog object or smoke puff read dark over its sweep, as a moving floor did before the
 * slabs). */
static void photon_caustics_motion(const Scene *scene,
                                   const PhotonCausticsParams &params,
                                   PhotonCausticsSceneData &data)
{
  data.motion_any = false;
  data.motion_receiver = false;
  if (scene->need_motion() != Scene::MOTION_BLUR) {
    return;
  }
  for (const Object *object : scene->objects) {
    const Geometry *geom = object->get_geometry();
    const bool velocity_motion = geom->is_volume() &&
                                 geom->attributes.find(ATTR_STD_VOLUME_VELOCITY) != nullptr &&
                                 static_cast<const Volume *>(geom)->get_velocity_scale() != 0.0f;
    if (!(object->use_motion() || geom->has_motion_blur() || velocity_motion)) {
      continue;
    }
    data.motion_any = true;
    if (!object->get_photon_caustics_receive()) {
      continue;
    }
    for (const Node *node : geom->get_used_shaders()) {
      const Shader *shader = static_cast<const Shader *>(node);
      const float roughness = shader->photon_gather_roughness;
      if ((roughness >= 0.0f &&
           !photon_caustics_roughness_sharp(roughness, params.rough_threshold)) ||
          (params.use_volume && shader->has_volume_scatter))
      {
        data.motion_receiver = true;
        break;
      }
    }
    if (data.motion_receiver) {
      break;
    }
  }
  LOG_DEBUG << "Caustic photons: motion blur, "
            << (data.motion_any ? "an object moves" : "no object moves")
            << (data.motion_receiver ? ", a moving object can receive caustics" : "");
}

/* CYCLES_PHOTON_TIME_SLABS, a test setting, read here only: 0 never, 1 or 2 in every frame with
 * motion blur (2: one slab sequence also with Noise Threshold, PhotonCausticsPass::time_slab());
 * -1 if it isn't set. */
static int photon_caustics_time_slabs_setting()
{
  static const int setting = []() {
    const char *value = getenv("CYCLES_PHOTON_TIME_SLABS");
    return value ? atoi(value) : -1;
  }();
  return setting;
}

uint photon_caustics_kept_passes(const DeviceScene *device_scene, const uint passes)
{
  /* B9: probe passes have their own sequence and cannot fill a kept slab. */
  const bool separate = device_scene->data.film.pass_photon_nt != PASS_UNUSED &&
                        photon_caustics_time_slabs_setting() != 2;
  return separate ? passes - photon_nt_probe_count(passes) : passes;
}

uint photon_caustics_first_level(const uint kept)
{
  uint level = 0;
  while ((2u << level) <= kept) {
    level++;
  }
  return level;
}

bool photon_caustics_time_slabs(const Scene *scene, const PhotonCausticsParams &params)
{
  const int forced = photon_caustics_time_slabs_setting();
  const KernelCamera &cam = scene->dscene.data.cam;
  if (!params.use || forced == 0 || scene->need_motion() != Scene::MOTION_BLUR ||
      cam.shuttertime == -1.0f || cam.rolling_shutter_type != 0 || cam.type == CAMERA_CUSTOM ||
      scene->bake_manager->get_baking())
  {
    return false;
  }
  if (forced > 0) {
    return true;
  }
  const bool camera_moves = cam.num_motion_steps != 0 || cam.have_perspective_motion != 0;
  return params.scene.motion_receiver || (camera_moves && params.scene.motion_any);
}

void photon_caustics_scene_update(const Scene *scene, PhotonCausticsParams &params)
{
  PhotonCausticsSceneData &data = params.scene;
  photon_caustics_motion(scene, params, data);
  photon_caustics_world(scene, data);
  photon_caustics_scene_bounds(scene, params.use_volume, data);
  photon_caustics_casters(scene, params, data);
  photon_caustics_skip(scene, params, data);
  bool any_light_reaching = false;
  const bool any_light_cast = photon_caustics_lights(scene, data, any_light_reaching);
  photon_caustics_mesh_emitters(scene, params.use_volume, data);
  photon_caustics_volumes(scene, data);
  photon_caustics_shading(scene, data);

  /* Called once per render, and again when the scene changes. */
  if (params.casters_selected) {
    if (data.num_casters == 0) {
      LOG_WARNING
          << "Caustic photons: Casters is Selected, but no material or object is ticked as "
             "a caster (Cast Photon Caustics): no photon caustics render";
      /* No light, mesh emitter or world emits then (PhotonCausticsPass::update_lights()). */
      photon_caustics_only_warning(scene,
                                   "no photon is emitted (Casters is Selected and no material or "
                                   "object is ticked as a caster)");
    }
    else if (!data.mesh_emitters.empty() || (data.world_radiance > 0.0f && data.world_cast)) {
      /* Emissive surfaces of a material with Emit Photons on and the world reach every caster. */
    }
    else if (!any_light_cast) {
      LOG_WARNING << "Caustic photons: Casters is Selected, but no area, point, spot or sun light "
                     "has Cast Photon Caustics on, no emissive material has Emit Photons on, and "
                     "the world is black or has Cast Photon Caustics off: no photon caustics "
                     "render";
    }
    else if (!any_light_reaching) {
      LOG_WARNING << "Caustic photons: Casters is Selected, but no light with Cast Photon "
                     "Caustics on can reach a caster directly, no emissive material has Emit "
                     "Photons on, and the world is black or has Cast Photon Caustics off: no "
                     "photon is aimed, and only light that reaches a caster by a bounce, through "
                     "fog or a ray portal makes caustics";
    }
  }
}

/* The camera's pixel footprint at world position P, in scene units, at the full resolution (as
 * the kernel's ray differentials, KernelCamera::differential_scale): the angle between the
 * directions through neighbouring pixels at P's projection times P's distance from the camera,
 * the image's nearest pixel taken for points outside it (perspective and panoramic cameras); the
 * pixel's size (orthographic); the image centre's angle `custom_angle` times the distance (custom
 * cameras, whose points all count as in the image). Whether P lies in the image, in front of the
 * camera, in r_in_image. */
static float photon_caustics_pixel_footprint(const KernelCamera &cam,
                                             const float3 P,
                                             const float custom_angle,
                                             bool &r_in_image)
{
  const float3 Pc = transform_point(&cam.worldtocamera, P);
  const float w = cam.width;
  const float h = cam.height;
  r_in_image = false;
  if (cam.type == CAMERA_ORTHOGRAPHIC) {
    const float3 raster = transform_perspective(&cam.worldtoraster, P);
    r_in_image = Pc.z > 0.0f && raster.x >= 0.0f && raster.x < w && raster.y >= 0.0f &&
                 raster.y < h;
    return 0.5f * (len(make_float3(cam.dx)) + len(make_float3(cam.dy))) * cam.differential_scale;
  }
  if (cam.type == CAMERA_CUSTOM) {
    r_in_image = true;
    return custom_angle * len(Pc) * cam.differential_scale;
  }
  float3 D0;
  float3 D1;
  float3 D2;
  if (cam.type == CAMERA_PANORAMA) {
    /* The raster position of P's direction: rastertocamera is affine for panoramas (screen space
     * is camera space), its x and y in the panorama's coordinates. */
    const float2 uv = direction_to_panorama(&cam, normalize(Pc));
    const float3 o = transform_perspective(&cam.rastertocamera, zero_float3());
    const float3 ox = transform_perspective(&cam.rastertocamera, make_float3(1.0f, 0.0f, 0.0f));
    const float3 oy = transform_perspective(&cam.rastertocamera, make_float3(0.0f, 1.0f, 0.0f));
    float x = (ox.x != o.x) ? (uv.x - o.x) / (ox.x - o.x) : 0.5f * w;
    float y = (oy.y != o.y) ? (uv.y - o.y) / (oy.y - o.y) : 0.5f * h;
    r_in_image = x >= 0.0f && x < w && y >= 0.0f && y < h;
    x = clamp(x, 0.0f, w - 1.0f);
    y = clamp(y, 0.0f, h - 1.0f);
    const auto direction = [&cam](const float rx, const float ry) {
      const float3 p = transform_perspective(&cam.rastertocamera, make_float3(rx, ry, 0.0f));
      return safe_normalize(panorama_to_direction(&cam, p.x, p.y));
    };
    D0 = direction(x, y);
    D1 = direction(x + 1.0f, y);
    D2 = direction(x, y + 1.0f);
  }
  else {
    float3 raster = transform_perspective(&cam.worldtoraster, P);
    r_in_image = Pc.z > 0.0f && raster.x >= 0.0f && raster.x < w && raster.y >= 0.0f &&
                 raster.y < h;
    if (!(Pc.z > 0.0f)) {
      raster = make_float3(0.5f * w, 0.5f * h, 0.0f);
    }
    const float x = clamp(raster.x, 0.0f, w - 1.0f);
    const float y = clamp(raster.y, 0.0f, h - 1.0f);
    D0 = normalize(transform_perspective(&cam.rastertocamera, make_float3(x, y, 0.0f)));
    D1 = normalize(transform_perspective(&cam.rastertocamera, make_float3(x + 1.0f, y, 0.0f)));
    D2 = normalize(transform_perspective(&cam.rastertocamera, make_float3(x, y + 1.0f, 0.0f)));
  }
  const float angle = 0.5f * (len(D1 - D0) + len(D2 - D0));
  return angle * len(Pc) * cam.differential_scale;
}

/* M3.13.T1: take a full pixel before the viewport picks its next divider. Scaling the
 * divided camera's chord back changes low bits and invalidates otherwise reusable maps. */
void PhotonCausticsParams::set_shader_camera(const Scene *host_scene)
{
  const Camera &camera = *host_scene->camera;
  shader_camera = host_scene->dscene.data.cam;
  shader_camera.width = camera.get_full_width();
  shader_camera.height = camera.get_full_height();
  shader_camera.differential_scale = 1.0f;
  shader_camera.rastertocamera = camera.full_rastertocamera;
  if (shader_camera.type == CAMERA_ORTHOGRAPHIC) {
    shader_camera.dx = make_float4(camera.full_dx);
    shader_camera.dy = make_float4(camera.full_dy);
  }
  else if (shader_camera.type == CAMERA_CUSTOM) {
    /* Camera::update uses a perspective substitute for custom camera dicing. The OSL
     * shader needs the affine raster-to-screen transform at full resolution instead. */
    const Transform border = transform_from_viewplane(camera.viewport_camera_border);
    const Transform raster = transform_scale(shader_camera.width, shader_camera.height, 1.0f) *
                             transform_inverse(border);
    const Transform screen = border * transform_from_viewplane(camera.viewplane);
    shader_camera.rastertocamera = ProjectionTransform(transform_inverse(raster * screen));
  }
}

/* M3.13.T1: use the centre pixel's mean chord on the unit sphere. Work directly
 * in camera space so a distant world origin can't round away the neighbouring pixels.
 * Like the camera rays this uses the full resolution, even on a divided viewport. */
bool PhotonCausticsPass::update_footprint(const KernelCamera &cam, const float custom_angle)
{
  KernelPhotonFootprint next;
  if (scene_.needs_footprint) {
    const float fallback = 0.002f * scene_.smallest_caster_radius;
    next.fallback = fallback > 0.0f ? fallback : 0.001f;
    if (cam.type == CAMERA_ORTHOGRAPHIC) {
      const float width = 0.5f * (len(make_float3(cam.dx)) + len(make_float3(cam.dy))) *
                          cam.differential_scale;
      next.width = (isfinite_safe(width) && width > 0.0f) ? width : next.fallback;
    }
    else {
      float angle = custom_angle;
      if (cam.type != CAMERA_CUSTOM) {
        const auto direction = [&cam](const float x, const float y) {
          const float3 p = transform_perspective(
              &cam.rastertocamera, make_float3(0.5f * cam.width + x, 0.5f * cam.height + y, 0.0f));
          return cam.type == CAMERA_PANORAMA ?
                     safe_normalize(panorama_to_direction(&cam, p.x, p.y)) :
                     normalize(p);
        };
        const float3 centre = direction(0.0f, 0.0f);
        angle = 0.5f * (len(direction(1.0f, 0.0f) - centre) + len(direction(0.0f, 1.0f) - centre));
      }
      angle *= cam.differential_scale;
      const float3 origin = transform_point(&cam.cameratoworld, zero_float3());
      if (isfinite_safe(angle) && angle > 0.0f && isfinite_safe(origin)) {
        next.angle = angle;
        next.origin = origin;
      }
    }
  }
  const bool changed = !photon_same_footprint(footprint_, next);
  footprint_ = next;
  if (changed) {
    LOG_DEBUG << "Caustic photons: shader pixel width " << next.width << ", angle " << next.angle
              << ", fallback " << next.fallback;
  }
  return changed;
}

PhotonCausticsAutoRadius photon_caustics_auto_radius(const KernelCamera &cam,
                                                     const PhotonCausticsParams &params,
                                                     const vector<float3> &positions,
                                                     const float custom_camera_angle)
{
  PhotonCausticsAutoRadius result;
  result.num_photons = positions.size();
  bool in_image = false;

  /* The median of the footprints of the photons in the image (the lower one of an even count). */
  vector<float> footprints;
  footprints.reserve(positions.size());
  for (const float3 &P : positions) {
    const float footprint = photon_caustics_pixel_footprint(cam, P, custom_camera_angle, in_image);
    if (in_image && footprint > 0.0f && isfinite_safe(footprint)) {
      footprints.push_back(footprint);
    }
  }
  result.num_in_image = footprints.size();
  if (!footprints.empty()) {
    const size_t median = (footprints.size() - 1) / 2;
    std::nth_element(footprints.begin(), footprints.begin() + median, footprints.end());
    result.footprint = footprints[median];
    result.rule = "first pass's photons in the image, median footprint";
  }

  /* Fallbacks. */
  const float3 cam_P = transform_point(&cam.cameratoworld, zero_float3());
  const PhotonCausticsSceneData &scene = params.scene;
  if (result.footprint == 0.0f && scene.num_casters > 0) {
    int nearest = 0;
    float nearest_dist = FLT_MAX;
    for (int i = 0; i < scene.num_casters; i++) {
      const float d = len(float3(scene.casters[i].center) - cam_P);
      if (d < nearest_dist) {
        nearest_dist = d;
        nearest = i;
      }
    }
    result.footprint = photon_caustics_pixel_footprint(
        cam, float3(scene.casters[nearest].center), custom_camera_angle, in_image);
    result.rule = "no photon in the image: the nearest caster's centre";
  }
  if (result.footprint == 0.0f && cam.aperturesize > 0.0f) {
    /* The point at the focal distance along the image centre's ray (depth of field on; without
     * it Cycles has no focal distance). */
    float3 D = make_float3(0.0f, 0.0f, 1.0f);
    if (cam.type == CAMERA_PANORAMA) {
      const float3 p = transform_perspective(
          &cam.rastertocamera, make_float3(0.5f * cam.width, 0.5f * cam.height, 0.0f));
      D = safe_normalize(panorama_to_direction(&cam, p.x, p.y));
    }
    D = normalize(transform_direction(&cam.cameratoworld, D));
    result.footprint = photon_caustics_pixel_footprint(
        cam, cam_P + D * cam.focaldistance, custom_camera_angle, in_image);
    result.rule = "no photon in the image and no caster: the focal distance";
  }
  if (result.footprint == 0.0f && scene.has_geometry) {
    result.footprint = photon_caustics_pixel_footprint(
        cam, scene.geometry_center, custom_camera_angle, in_image);
    result.rule = "no photon in the image, no caster, no depth of field: the scene's centre";
  }
  if (!(result.footprint > 0.0f) || !isfinite_safe(result.footprint)) {
    result.footprint = 0.0f;
    result.rule = "no rule applies";
    return result;
  }
  result.radius = params.detail * result.footprint;
  return result;
}

void PhotonCausticsPass::update_lights(const DeviceScene *device_scene,
                                       const PhotonCausticsParams &params,
                                       const uint fixed_slabs,
                                       const uint first_level)
{
  light_ids_.clear();
  light_cdf_.clear();
  light_aim_probability_.clear();
  scene_ = params.scene;
  casters_selected_ = params.casters_selected;
  time_slabs_ = params.time_slabs;
  first_level_ = first_level;
  nt_probes_ = device_scene->data.film.pass_photon_nt != PASS_UNUSED;
  /* M3.13.T2: a step near the golden ratio's reciprocal spreads consecutive passes out.
   * Coprime to the count, it visits each slab exactly once. */
  if (fixed_slabs_ != fixed_slabs) {
    fixed_slabs_ = fixed_slabs;
    if (fixed_slabs_ != 0) {
      slab_step_ = uint(0.6180339887498948 * fixed_slabs_ + 0.5);
      while (std::gcd(slab_step_, fixed_slabs_) != 1) {
        slab_step_++;
      }
    }
  }
  intensity_ = params.intensity;
  interactive_ = params.interactive;
  kernel_map_.intensity = params.intensity;
  guiding_ = params.use_guiding;
  /* CYCLES_PHOTON_AIM_SHARE (a test variable, M3.7.T0): the aim share of both Casters modes before
   * Guiding learns one, for the aim share's curve per scene. */
  static const float aim_share = []() {
    const char *value = getenv("CYCLES_PHOTON_AIM_SHARE");
    const float share = value ? clamp(float(atof(value)), 0.0f, 1.0f) : PHOTON_AIM_PROBABILITY;
    if (value) {
      LOG_INFO << "Caustic photons: CYCLES_PHOTON_AIM_SHARE, aim share " << share;
    }
    return share;
  }();
  const float aim_probability = aim_share;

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
   * kernel data is never written. Only the lights with Cast Photon Caustics on, with Casters: All
   * and Selected (decision D62: an unticked light makes no caustics at all, as with the caustics
   * cut alone), and with Selected none if there is no caster.
   *
   * A light that can't reach any caster (photon_caustics_light_reaches()) doesn't aim: every
   * aimed photon would leave it in a direction it doesn't emit in. Its photons sample the light
   * as without casters. With Casters: Selected only light that has left a caster is stored, and
   * the light of such a light gets to one only by a bounce, through fog or a ray portal: its
   * estimate is scaled by the unaimed share, the part of their photons that the lights which aim
   * spend on such light (it emitted none before M3.6.T3, and that light was lost).
   *
   * A shader whose emission is a constant scales the estimate by that constant (M3.5.T0F), so that
   * the estimate can't be far wrong; `exact` says so for the pick below. */
  vector<float> power;
  vector<bool> exact;
  const bool pick_old = photon_caustics_pick_old();
  /* The area that the photons of a distant emitter (a sun, the world) cover: the scene's disk,
   * or with casters to aim at the casters' disks, where most of them go
   * (photon_sun_start_aimed()). Weighting by the scene's disk would give a sun over a large
   * scene almost every photon. */
  const float scene_area = M_PI_F * sqr(scene_.bounds_radius);
  float casters_area = 0.0f;
  for (int i = 0; i < scene_.num_casters; i++) {
    casters_area += M_PI_F * sqr(scene_.casters[i].radius);
  }
  const KernelLight *lights = device_scene->lights.data();
  const size_t num_lights = min(size_t(max(device_scene->data.integrator.num_lights, 0)),
                                device_scene->lights.size());
  for (size_t i = 0; i < num_lights; i++) {
    if (i > PHOTON_LIGHT_MASK) {
      /* The photon record has PHOTON_LIGHT_BITS bits for the light's index. */
      LOG_WARNING << "Caustic photons: only the first " << PHOTON_LIGHT_MASK + 1
                  << " lights emit photons";
      break;
    }
    if (i >= scene_.light_cast.size() || !scene_.light_cast[i] ||
        (casters_selected_ && scene_.num_casters == 0))
    {
      continue;
    }
    const KernelLight &klight = lights[i];
    const bool reaches = i >= scene_.light_reaches.size() || scene_.light_reaches[i];
    const float light_aim_probability = reaches ? aim_probability : 0.0f;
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
      flux = strength * klight.sun.eval_fac / klight.sun.pdf *
             ((light_aim_probability > 0.0f && casters_area > 0.0f) ? casters_area : scene_area);
    }
    const float constant_emission = (!pick_old && i < scene_.light_constant_emission.size()) ?
                                        scene_.light_constant_emission[i] :
                                        -1.0f;
    if (constant_emission >= 0.0f) {
      flux *= constant_emission;
    }
    if (casters_selected_ && !reaches) {
      flux *= 1.0f - aim_probability;
    }
    if (!(flux > 0.0f) || !isfinite_safe(flux)) {
      continue;
    }
    light_ids_.push_back(int(i));
    light_aim_probability_.push_back(light_aim_probability);
    power.push_back(flux);
    exact.push_back(constant_emission >= 0.0f);
  }

  kernel_map_.light_max_bounces_min = FLT_MAX;
  for (const int id : light_ids_) {
    kernel_map_.light_max_bounces_min = min(kernel_map_.light_max_bounces_min,
                                            lights[id].max_bounces);
  }

  /* Mesh emitters (photon_caustics_mesh_emitters()), after the lights as ~index, with the flux
   * of one side of their emissive triangles: an emissive quad gets about the photons of the area
   * light it stands for. They aim as a light that reaches every caster; they hold only the
   * triangles of materials with Emit Photons on, and with Casters: Selected none emit if there is
   * no caster. A light's Max Bounces doesn't apply to them. */
  if (!(casters_selected_ && scene_.num_casters == 0)) {
    for (size_t i = 0; i < scene_.mesh_emitters.size(); i++) {
      const float flux = scene_.mesh_flux[i];
      if (!(flux > 0.0f) || !isfinite_safe(flux)) {
        continue;
      }
      light_ids_.push_back(~int(i));
      light_aim_probability_.push_back((scene_.num_casters > 0) ? aim_probability : 0.0f);
      power.push_back(flux);
      exact.push_back(!pick_old && scene_.mesh_flux_exact[i]);
    }
  }

  /* The world (photon_caustics_world()), last, on the sun's scale: its radiance summed over all
   * directions times the area its photons cover. It aims as a sun does; it emits if its Cast
   * Photon Caustics is on (Casters: All and Selected, decision D62), with Selected only if there
   * is a caster. Its background light, if light
   * sampling serves the world, gives the kernel the light's flags and Max Bounces. */
  world_emitter_ = -1;
  world_light_ = LAMP_NONE;
  if (scene_.world_radiance > 0.0f && scene_area > 0.0f && scene_.world_cast &&
      !(casters_selected_ && scene_.num_casters == 0))
  {
    const float world_aim_probability = (scene_.num_casters > 0) ? aim_probability : 0.0f;
    const float flux = scene_.world_radiance * M_4PI_F *
                       ((world_aim_probability > 0.0f && casters_area > 0.0f) ? casters_area :
                                                                                scene_area);
    if (flux > 0.0f && isfinite_safe(flux)) {
      for (size_t i = 0; i < num_lights && i < PHOTON_LIGHT_MASK; i++) {
        if (lights[i].type == LIGHT_BACKGROUND) {
          world_light_ = int(i);
          kernel_map_.light_max_bounces_min = min(kernel_map_.light_max_bounces_min,
                                                  lights[i].max_bounces);
          break;
        }
      }
      world_emitter_ = int(light_ids_.size());
      light_ids_.push_back(world_light_);
      light_aim_probability_.push_back(world_aim_probability);
      power.push_back(flux);
      exact.push_back(!pick_old && scene_.world_radiance_exact);
    }
  }

  /* The emitter pick. The floor of 0.1 is insurance for an estimate that can be far wrong (a node
   * tree can make an emitter far brighter than its estimate, and without the floor it would get few
   * photons of great weight), so only such emitters share it (M3.5.T0F):
   *   pick_i = 0.9 * flux_i / total + 0.1 / M, M emitters that can be wrong, the rest without the
   *   0.1 / M; flux_i / total if no emitter can be wrong.
   * Charging every emitter gave a near-black world 5% of the paths (and 13.3% of OptiX's photon time
   * on Ola's perfume) for 4.7e-10 of the light.
   *
   * The exact emitters share a smaller floor instead, F / N each of N emitters (F
   * photon_caustics_pick_floor(), 0.01 by default, M3.5.T0F-D): a dim lamp whose caustic is in view
   * beside a far brighter sun keeps some paths. The pick before M3.5.T0F (CYCLES_PHOTON_PICK_OLD=1)
   * has no exact emitter and so no such floor.
   *
   * An emitter without the floor gets at least PHOTON_PICK_MINIMUM, so that no pick rounds to zero
   * in the float CDF (its caustics would be lost). A small right pick is no firefly: a path's weight
   * is its power over its pick, the same for every such emitter, and smaller still below the
   * minimum. */
  double total = 0.0;
  size_t num_floor = 0;
  for (size_t i = 0; i < power.size(); i++) {
    total += power[i];
    num_floor += exact[i] ? 0 : 1;
  }
  /* The floor for exact emitters (photon_caustics_pick_floor(), 0.01 / N by default). */
  const double exact_floor = pick_old ? 0.0 :
                                        photon_caustics_pick_floor() /
                                            double(max(power.size(), size_t(1)));
  const double share = ((num_floor > 0) ? 0.9 : 1.0) -
                       exact_floor * double(power.size() - num_floor);
  const double uniform = 1.0 / double(max(num_floor, size_t(1)));
  vector<double> pick(power.size());
  /* Each emitter's floor, for Guiding's learned pick (guide_update()). */
  vector<double> floors(power.size());
  double raised = 0.0;
  double rest = 0.0;
  for (size_t i = 0; i < power.size(); i++) {
    pick[i] = share * (power[i] / total);
    floors[i] = exact[i] ? exact_floor : 0.1 * uniform;
    pick[i] += floors[i];
    if (exact[i] && pick[i] < PHOTON_PICK_MINIMUM) {
      raised += PHOTON_PICK_MINIMUM;
    }
    else {
      rest += pick[i];
    }
  }
  light_cdf_.resize(light_ids_.size() + 1);
  light_cdf_[0] = 0.0f;
  double sum = 0.0;
  for (size_t i = 0; i < power.size(); i++) {
    if (raised > 0.0) {
      const bool raise = exact[i] && pick[i] < PHOTON_PICK_MINIMUM;
      pick[i] = raise ? PHOTON_PICK_MINIMUM : pick[i] * ((1.0 - raised) / rest);
      floors[i] = raise ? PHOTON_PICK_MINIMUM : floors[i] * ((1.0 - raised) / rest);
    }
    sum += pick[i];
    light_cdf_[i + 1] = float(sum);
  }
  if (!light_ids_.empty()) {
    light_cdf_.back() = 1.0f;
  }

  /* Guiding: the arrays as computed here, and over them what was learned so far (a render's later
   * works come through here again). */
  guide_base_cdf_ = light_cdf_;
  guide_base_aim_ = light_aim_probability_;
  guide_base_floor_ = std::move(floors);
  guide_apply();

  light_volume_init_.assign(light_ids_.size(), 0);
  for (size_t i = 0; i < light_ids_.size(); i++) {
    const int id = light_ids_[i];
    if (int(i) == world_emitter_) {
      continue;
    }
    if (id >= 0) {
      light_volume_init_[i] = size_t(id) < scene_.light_in_volume.size() &&
                              scene_.light_in_volume[id];
    }
    else {
      light_volume_init_[i] = size_t(~id) < scene_.mesh_in_volume.size() &&
                              scene_.mesh_in_volume[~id];
    }
  }
  for (size_t i = 0; i < light_ids_.size(); i++) {
    if (int(i) == world_emitter_) {
      LOG_DEBUG << "Caustic photons: the world (background light " << world_light_ << ") emits "
                << light_cdf_[i + 1] - light_cdf_[i] << " of the photons, flux share "
                << power[i] / total << (exact[i] ? "" : ", in the floor") << ", aim probability "
                << light_aim_probability_[i];
      continue;
    }
    LOG_DEBUG << "Caustic photons: " << ((light_ids_[i] >= 0) ? "light " : "mesh emitter, object ")
              << ((light_ids_[i] >= 0) ? light_ids_[i] :
                                         scene_.mesh_emitters[~light_ids_[i]].object)
              << " emits " << light_cdf_[i + 1] - light_cdf_[i] << " of the photons, flux share "
              << power[i] / total << (exact[i] ? "" : ", in the floor") << ", aim probability "
              << light_aim_probability_[i]
              << (light_volume_init_[i] ? ", may be inside a volume object" : "");
  }
}

/* -------------------------------------------------------------------- */
/* Guiding (M3.7.T3, decision D101). */

/* Test variables, read once per process. Only the scene's Guiding setting is a user setting. */
struct PhotonGuideSettings {
  /* CYCLES_PHOTON_GUIDE_BETA: the share of the aimed photons that sample the tables. */
  float beta = 0.8f;
  /* CYCLES_PHOTON_GUIDE_KEEP_W: the cost term's weight w, a path costing 1 + w x its stored
   * photons; 0: the term off, every path traced. */
  float keep_w = 3.0f;
  /* CYCLES_PHOTON_GUIDE_TRAIN=0: emission is counted and credited, nothing is learned. */
  bool train = true;
  /* CYCLES_PHOTON_GUIDE_TABLES, _AIM, _PICK = 0: without that learned part. */
  bool learn_tables = true;
  bool learn_aim = true;
  bool learn_pick = true;
  /* CYCLES_PHOTON_GUIDE_AIM_MIN, _AIM_MAX: the learned aim share's bounds. */
  float aim_min = 0.05f;
  float aim_max = 0.95f;
  /* CYCLES_PHOTON_GUIDE_PICK_BASE: the flux pick's part of the learned pick, over the unguided
   * pick's floors (guide_update()). */
  float pick_base = 0.2f;
  /* CYCLES_PHOTON_GUIDE_MIN_EVENTS: the credits an emitter needs before it trains. */
  double min_events = 2000.0;
  /* CYCLES_PHOTON_GUIDE_LOG=1: a line per emitter at each update, on stdout. */
  bool log = false;
  /* CYCLES_PHOTON_GUIDE_MAX_TABLES: fewer tables than PHOTON_GUIDE_MAX_TABLES, to test the scenes
   * that have more emitters than are guided. */
  int max_tables = PHOTON_GUIDE_MAX_TABLES;
};

static const PhotonGuideSettings &photon_guide_settings()
{
  static const PhotonGuideSettings settings = []() {
    PhotonGuideSettings s;
    const auto number = [](const char *name, const double fallback) {
      const char *value = getenv(name);
      return value ? atof(value) : fallback;
    };
    s.beta = clamp(float(number("CYCLES_PHOTON_GUIDE_BETA", s.beta)), 0.0f, 0.99f);
    s.keep_w = max(float(number("CYCLES_PHOTON_GUIDE_KEEP_W", s.keep_w)), 0.0f);
    s.train = number("CYCLES_PHOTON_GUIDE_TRAIN", 1.0) != 0.0;
    s.learn_tables = number("CYCLES_PHOTON_GUIDE_TABLES", 1.0) != 0.0;
    s.learn_aim = number("CYCLES_PHOTON_GUIDE_AIM", 1.0) != 0.0;
    s.learn_pick = number("CYCLES_PHOTON_GUIDE_PICK", 1.0) != 0.0;
    /* Shares, so within [0, 1], and the aim's bounds in order (review R-1 n1). */
    s.aim_min = clamp(float(number("CYCLES_PHOTON_GUIDE_AIM_MIN", s.aim_min)), 0.0f, 1.0f);
    s.aim_max = clamp(float(number("CYCLES_PHOTON_GUIDE_AIM_MAX", s.aim_max)), s.aim_min, 1.0f);
    s.pick_base = clamp(float(number("CYCLES_PHOTON_GUIDE_PICK_BASE", s.pick_base)), 0.0f, 1.0f);
    s.min_events = number("CYCLES_PHOTON_GUIDE_MIN_EVENTS", s.min_events);
    s.log = number("CYCLES_PHOTON_GUIDE_LOG", 0.0) != 0.0;
    s.max_tables = clamp(
        int(number("CYCLES_PHOTON_GUIDE_MAX_TABLES", s.max_tables)), 1, PHOTON_GUIDE_MAX_TABLES);
    return s;
  }();
  return settings;
}

/* A credit sum's value (photon_guide_sum_quantize()). */
static double photon_guide_sum_value(const uint64_t *sums)
{
  double value = 0.0;
  for (int s = 0; s < PHOTON_GUIDE_SUMS; s++) {
    if (sums[s]) {
      value += std::ldexp(double(sums[s]),
                          PHOTON_GUIDE_SUM_LOW + PHOTON_GUIDE_SUM_OCTAVES * s - 15);
    }
  }
  return value;
}

void PhotonCausticsPass::guide_apply()
{
  const PhotonGuideHost &g = guide_;
  guide_version_++;
  const size_t num_lights = light_ids_.size();
  if (guide_base_aim_.size() != num_lights || guide_base_cdf_.size() != num_lights + 1) {
    return;
  }
  light_aim_probability_ = guide_base_aim_;
  light_cdf_ = guide_base_cdf_;
  if (!g.active || g.slot.size() != num_lights) {
    return;
  }
  for (int e = 0; e < g.num_emitters; e++) {
    /* An emitter that can't aim (share 0) draws no aim number: it stays so. */
    const int light = g.light[e];
    if (g.aim[e] >= 0.0f && guide_base_aim_[light] > 0.0f) {
      light_aim_probability_[light] = g.aim[e];
    }
  }
  if (g.pick.size() == num_lights) {
    double sum = 0.0;
    for (size_t e = 0; e < num_lights; e++) {
      sum += g.pick[e];
      light_cdf_[e + 1] = float(sum);
    }
    light_cdf_.back() = 1.0f;
  }
}

/* The last number of counted passes up to `done` at which the tables are updated: 2, 4, 8 ...
 * 128, then every 128. */
static int guide_update_point(const int done)
{
  if (done >= 128) {
    return done - done % 128;
  }
  int point = 0;
  for (int p = 2; p <= done; p *= 2) {
    point = p;
  }
  return point;
}

bool PhotonCausticsPass::guide_update_due(const int counted) const
{
  return guide_.active &&
         guide_update_point(guide_.passes_counted + counted) > guide_.last_update;
}

void PhotonCausticsPass::guide_add_credits(const uint64_t *credit,
                                           const size_t num_credit,
                                           const uint64_t *share,
                                           const size_t num_share)
{
  PhotonGuideHost &g = guide_;
  /* Counters of other emitters or casters are an earlier render's. */
  if (!g.active || num_credit != g.credit.size() || num_share != g.share.size()) {
    return;
  }
  for (size_t i = 0; i < num_credit; i++) {
    g.credit[i] += credit[i];
  }
  for (size_t i = 0; i < num_share; i++) {
    g.share[i] += share[i];
  }
}

void PhotonCausticsPass::guide_add_emitted(const uint *emitted, const size_t num)
{
  PhotonGuideHost &g = guide_;
  if (!g.active || num != g.emitted.size()) {
    return;
  }
  /* guide_end_pass() folds the counters before a pass more can overflow them. */
  for (size_t i = 0; i < num; i++) {
    g.emitted[i] += emitted[i];
  }
}

void PhotonCausticsPass::guide_begin_pass(const int pass, const int kept_passes)
{
  PhotonGuideHost &g = guide_;
  guide_kept_passes_ = kept_passes;
  const int num_lights = int(light_ids_.size());
  const int num_casters = scene_.num_casters;
  /* A table per guided emitter and caster, at most PHOTON_GUIDE_MAX_TABLES: with more emitters
   * than that holds (at least 4 of them, at the most casters), the ones with the most light are
   * guided, those that can aim first, and the others emit as without Guiding. */
  const int num_emitters = (num_casters > 0 && guide_base_cdf_.size() == size_t(num_lights) + 1 &&
                            guide_base_aim_.size() == size_t(num_lights)) ?
                               min(min(num_lights, PHOTON_GUIDE_MAX_EMITTERS),
                                   photon_guide_settings().max_tables / num_casters) :
                               0;
  const int num_tables = num_emitters * num_casters;
  if (!guiding_ || num_tables == 0) {
    if (g.active) {
      g = PhotonGuideHost();
      guide_apply();
    }
    return;
  }
  vector<int> lights(num_lights);
  for (int i = 0; i < num_lights; i++) {
    lights[i] = i;
  }
  if (num_emitters < num_lights) {
    std::stable_sort(lights.begin(), lights.end(), [&](const int a, const int b) {
      const bool aims_a = guide_base_aim_[a] > 0.0f;
      const bool aims_b = guide_base_aim_[b] > 0.0f;
      if (aims_a != aims_b) {
        return aims_a;
      }
      return guide_base_cdf_[a + 1] - guide_base_cdf_[a] >
             guide_base_cdf_[b + 1] - guide_base_cdf_[b];
    });
    lights.resize(num_emitters);
    std::sort(lights.begin(), lights.end());
  }
  if (pass == 1 || !g.active || g.num_casters != num_casters || g.light != lights ||
      g.slot.size() != size_t(num_lights))
  {
    g = PhotonGuideHost();
    g.active = true;
    g.num_emitters = num_emitters;
    g.num_casters = num_casters;
    g.slot.assign(num_lights, -1);
    for (int e = 0; e < num_emitters; e++) {
      g.slot[lights[e]] = e;
    }
    g.light = lights;
    if (!guide_limit_logged_) {
      LOG_INFO << "Caustic photons: Guiding for " << num_emitters << " of " << num_lights
               << " emitters at " << num_casters << " casters, " << num_tables << " tables";
      guide_limit_logged_ = true;
    }
    const size_t cells = size_t(num_tables) * PHOTON_GUIDE_CELLS;
    g.trained.assign(num_emitters, 0);
    g.weight.assign(num_tables, 0.0f);
    g.tables.assign(num_tables, KernelPhotonGuideTable());
    g.emitted.assign(cells, 0u);
    g.emitted_sum.assign(cells, 0.0);
    g.credit.assign(cells * PHOTON_GUIDE_SUMS, 0);
    g.share.assign(size_t(num_emitters) * PHOTON_GUIDE_RHO_BINS * PHOTON_GUIDE_SHARE_STRIDE, 0);
    g.q2.assign(cells, 0.0);
    g.m_in.assign(num_emitters, 0.0);
    g.m_out.assign(num_emitters, 0.0);
    g.m_pick.assign(num_emitters, 0.0);
    g.events.assign(num_emitters, 0.0);
    g.paths.assign(num_emitters, 0.0);
    g.aim.assign(num_emitters, -1.0f);
    guide_apply();
  }
  /* An update point passed since the last update: on the CPU, which counts a pass at a time, at
   * the point itself; a device whose render call counted past it (a pass that waited for the
   * next call's map memory) updates at the next call's start. */
  if (guide_update_point(g.passes_counted) > g.last_update) {
    guide_update();
    guide_apply();
  }
}

void PhotonCausticsPass::guide_fold_emitted()
{
  PhotonGuideHost &g = guide_;
  for (size_t i = 0; i < g.emitted.size(); i++) {
    if (g.emitted[i]) {
      g.emitted_sum[i] += double(g.emitted[i]);
      g.emitted[i] = 0u;
    }
  }
  g.emitted_bound = 0.0;
}

void PhotonCausticsPass::guide_end_pass(const int traced_paths, const size_t num_stored)
{
  PhotonGuideHost &g = guide_;
  if (!g.active || traced_paths <= 0) {
    return;
  }
  /* The paths the cost term let through, in expectation: the same number in every run. */
  const double traced = double(traced_paths) * double(g.keep);
  for (int e = 0; e < g.num_emitters; e++) {
    const int light = g.light[e];
    g.paths[e] += traced * double(light_cdf_[light + 1] - light_cdf_[light]);
  }
  g.interval_traced += traced;
  g.interval_stored += double(num_stored);
  g.interval_passes++;
  g.passes_counted++;
  /* A cell's 32-bit counter holds the paths of 2^32 / Photons passes (D59: 42 passes at 100M). */
  g.emitted_bound += double(traced_paths);
  if (g.emitted_bound > 3.0e9) {
    guide_fold_emitted();
  }
}

void PhotonCausticsPass::guide_set_map(KernelPhotonMap &map, const bool counted) const
{
  const PhotonGuideHost &g = guide_;
  if (g.active && counted && map.guide_words != nullptr) {
    map.guide_credit = const_cast<uint64_t *>(g.credit.data());
    map.guide_share = const_cast<uint64_t *>(g.share.data());
    map.guide_num_emitters = g.num_emitters;
    map.guide_num_casters = g.num_casters;
  }
  else {
    map.guide_words = nullptr;
    map.guide_credit = nullptr;
    map.guide_share = nullptr;
    map.guide_num_emitters = 0;
    map.guide_num_casters = 0;
  }
}

void PhotonCausticsPass::guide_update()
{
  PhotonGuideHost &g = guide_;
  const PhotonGuideSettings &settings = photon_guide_settings();
  const int E = g.num_emitters;
  const int K = g.num_casters;
  const double passes = double(max(g.interval_passes, 1));
  const int done = g.passes_counted;
  guide_fold_emitted();

  for (int e = 0; settings.train && e < E; e++) {
    /* The emitter's second moments inside and outside its aim domains: each credit estimates a
     * sum of squared contributions, split by the aimed part's share of its path's density. */
    double s_in = 0.0;
    double s_out = 0.0;
    double events = 0.0;
    for (int r = 0; r < PHOTON_GUIDE_RHO_BINS; r++) {
      const double rho = (r == 0) ? 0.0 : (double(r) - 0.5) / double(PHOTON_GUIDE_RHO_BINS - 1);
      const uint64_t *sums = &g.share[(size_t(e) * PHOTON_GUIDE_RHO_BINS + r) *
                                      PHOTON_GUIDE_SHARE_STRIDE];
      const double x2 = photon_guide_sum_value(sums);
      s_in += x2 * rho;
      s_out += x2 * (1.0 - rho);
      events += double(sums[PHOTON_GUIDE_SUMS]);
    }
    g.events[e] += events;
    const double paths = g.paths[e];
    const int light = g.light[e];
    const double a0 = double(light_aim_probability_[light]);
    g.m_in[e] = 0.5 * g.m_in[e] + a0 * s_in * paths / passes;
    g.m_out[e] = 0.5 * g.m_out[e] + (1.0 - a0) * s_out * paths / passes;
    g.m_pick[e] = 0.5 * g.m_pick[e] + (s_in + s_out) * paths / passes;

    /* Tables: a cell's mass is its size times the root mean square of the contribution, sqrt(sum
     * of squares x paths emitted in the cell) / passes; old sums count half. */
    double total = 0.0;
    for (int k = 0; k < K; k++) {
      const size_t t = size_t(e) * K + k;
      for (int c = 0; c < PHOTON_GUIDE_CELLS; c++) {
        const size_t i = t * PHOTON_GUIDE_CELLS + c;
        const double s2 = photon_guide_sum_value(&g.credit[i * PHOTON_GUIDE_SUMS]);
        g.q2[i] = 0.5 * g.q2[i] + s2 * g.emitted_sum[i] / passes;
        total += sqrt(g.q2[i]);
      }
    }
    const float old_aim = light_aim_probability_[light];
    const bool enough = g.events[e] >= settings.min_events;
    if (settings.learn_aim && enough && guide_base_aim_[light] > 0.0f &&
        g.m_in[e] + g.m_out[e] > 0.0)
    {
      const double root_in = sqrt(g.m_in[e]);
      const double root_out = sqrt(g.m_out[e]);
      g.aim[e] = clamp(float(root_in / (root_in + root_out)), settings.aim_min, settings.aim_max);
    }
    double max_density = 0.0;
    /* The world has no table (its aim disks get the unguided share): its paths are counted for
     * its aim share and the pick only. */
    if (settings.learn_tables && enough && total > 0.0 && light != world_emitter_) {
      for (int k = 0; k < K; k++) {
        const size_t t = size_t(e) * K + k;
        KernelPhotonGuideTable &table = g.tables[t];
        double cell[PHOTON_GUIDE_CELLS];
        double sum = 0.0;
        for (int c = 0; c < PHOTON_GUIDE_CELLS; c++) {
          cell[c] = sqrt(g.q2[t * PHOTON_GUIDE_CELLS + c]);
          sum += cell[c];
        }
        g.weight[t] = float(sum / total);
        if (!(sum > 0.0) || g.weight[t] == 0.0f) {
          g.weight[t] = 0.0f;
          continue;
        }
        double cumulative = 0.0;
        table.cdf_row[0] = 0.0f;
        for (int r = 0; r < PHOTON_GUIDE_RES; r++) {
          double row = 0.0;
          for (int c = 0; c < PHOTON_GUIDE_RES; c++) {
            row += cell[r * PHOTON_GUIDE_RES + c];
          }
          table.cdf_col[r][0] = 0.0f;
          double in_row = 0.0;
          for (int c = 0; c < PHOTON_GUIDE_RES; c++) {
            in_row += cell[r * PHOTON_GUIDE_RES + c];
            table.cdf_col[r][c + 1] = (row > 0.0) ? float(in_row / row) :
                                                    float(c + 1) / float(PHOTON_GUIDE_RES);
          }
          table.cdf_col[r][PHOTON_GUIDE_RES] = 1.0f;
          cumulative += row;
          table.cdf_row[r + 1] = float(cumulative / sum);
        }
        table.cdf_row[PHOTON_GUIDE_RES] = 1.0f;
        /* The density from the tables the kernel samples with, so the two agree exactly. */
        for (int r = 0; r < PHOTON_GUIDE_RES; r++) {
          for (int c = 0; c < PHOTON_GUIDE_RES; c++) {
            const double p = double(table.cdf_row[r + 1] - table.cdf_row[r]) *
                             double(table.cdf_col[r][c + 1] - table.cdf_col[r][c]);
            table.density[r * PHOTON_GUIDE_RES + c] = float(p * double(PHOTON_GUIDE_CELLS));
            max_density = max(max_density, p * double(PHOTON_GUIDE_CELLS));
          }
        }
      }
      g.trained[e] = 1;
    }
    if (settings.log) {
      printf("PHOTON_GUIDE after %d passes: emitter %d credits %.0f paths %.0f aim %.4f -> %.4f "
             "(m_in %.4g m_out %.4g) trained %d max density %.2f weights",
             done,
             light,
             events,
             paths,
             double(old_aim),
             double((g.aim[e] >= 0.0f) ? g.aim[e] : old_aim),
             g.m_in[e],
             g.m_out[e],
             g.trained[e],
             max_density);
      for (int k = 0; k < K; k++) {
        printf(" %.3f", double(g.weight[size_t(e) * K + k]));
      }
      printf("\n");
    }
  }

  /* The pick: each emitter keeps its floor of the unguided pick (update_lights(): F / N for an
   * exact emitter, D86 B; 0.1 / M for the others), and the rest is shared between the flux pick
   * (pick_base) and the learned pick, in proportion to the root of each emitter's second moment at
   * pick probability one (T2's design: 0.2 flux + 0.8 learned). So no emitter gets less than its
   * unguided floor, and an exact emitter that brings nothing (a near-black world that casts) gets
   * that floor and no more, as unguided (M3.7.T3F, review R-1 m1: a uniform floor over every
   * emitter gave such a world about 10x its pick again). Only where every emitter is guided (each
   * is then its own light: g.light[e] == e); the flux pick otherwise. */
  if (settings.train && settings.learn_pick && E > 1 && size_t(E) == light_ids_.size() &&
      guide_base_cdf_.size() == size_t(E) + 1 && guide_base_floor_.size() == size_t(E))
  {
    double root_sum = 0.0;
    double floor_sum = 0.0;
    double flux_sum = 0.0;
    for (int e = 0; e < E; e++) {
      const double base = double(guide_base_cdf_[e + 1] - guide_base_cdf_[e]);
      if (base > 0.0) {
        root_sum += sqrt(g.m_pick[e]);
        floor_sum += guide_base_floor_[e];
        flux_sum += max(base - guide_base_floor_[e], 0.0);
      }
    }
    if (root_sum > 0.0) {
      g.pick.assign(E, 0.0);
      const double rest = max(1.0 - floor_sum, 0.0);
      double sum = 0.0;
      for (int e = 0; e < E; e++) {
        const double base = double(guide_base_cdf_[e + 1] - guide_base_cdf_[e]);
        if (base > 0.0) {
          const double flux = (flux_sum > 0.0) ?
                                  max(base - guide_base_floor_[e], 0.0) / flux_sum :
                                  0.0;
          const double learned = sqrt(g.m_pick[e]) / root_sum;
          g.pick[e] = max(guide_base_floor_[e] +
                              rest * (double(settings.pick_base) * flux +
                                      double(1.0f - settings.pick_base) * learned),
                          PHOTON_PICK_MINIMUM);
        }
        sum += g.pick[e];
      }
      for (int e = 0; e < E; e++) {
        g.pick[e] /= sum;
        if (settings.log) {
          printf("PHOTON_GUIDE after %d passes: emitter %d pick %.4f -> %.4f (flux pick %.4f, "
                 "floor %.4f)\n",
                 done,
                 e,
                 double(light_cdf_[e + 1] - light_cdf_[e]),
                 g.pick[e],
                 double(guide_base_cdf_[e + 1] - guide_base_cdf_[e]),
                 guide_base_floor_[e]);
        }
      }
    }
  }

  /* The cost term. Trained emission stores more photons a path, and a path's cost follows its
   * stored photons (about 1 + w x stored): the share of the paths to trace from here on, each
   * with 1 / share of the power, holds the cost of a pass at the unguided emission's. The yield
   * is the interval's, under the tables and shares of the update before this one; the first
   * interval's is the unguided one. */
  const double yield = (g.interval_traced > 0.0) ? g.interval_stored / g.interval_traced : 0.0;
  const float old_keep = g.keep;
  /* The term answers trained emission: where no emitter has trained its tables (a lamp inside its
   * casters' bounds, a world alone), it would thin the paths on the noise of the yield alone, and
   * every path is traced instead (M3.7.T3F, review R-1 m3). */
  bool any_trained = false;
  for (int e = 0; e < E; e++) {
    any_trained |= g.trained[e] != 0;
  }
  if (g.yield0 < 0.0) {
    if (yield > 0.0) {
      g.yield0 = yield;
    }
  }
  else if (settings.train && settings.keep_w > 0.0f && yield > 0.0 && any_trained) {
    const double w = double(settings.keep_w);
    g.keep = float(min(max((1.0 + w * g.yield0) / (1.0 + w * yield), 0.05), 1.0));
  }
  if (settings.log) {
    printf("PHOTON_GUIDE after %d passes: stored a traced path %.5f (unguided %.5f) keep %.4f -> "
           "%.4f\n",
           done,
           yield,
           g.yield0,
           double(old_keep),
           double(g.keep));
    fflush(stdout);
  }
  LOG_DEBUG << "Caustic photons: Guiding updated after " << done << " passes, traced share "
            << g.keep;

  std::fill(g.emitted_sum.begin(), g.emitted_sum.end(), 0.0);
  std::fill(g.credit.begin(), g.credit.end(), uint64_t(0));
  std::fill(g.share.begin(), g.share.end(), uint64_t(0));
  std::fill(g.paths.begin(), g.paths.end(), 0.0);
  g.interval_passes = 0;
  g.interval_traced = 0.0;
  g.interval_stored = 0.0;
  g.last_update = done;
}

KernelPhotonEmit PhotonCausticsPass::emit_params(const int pass,
                                                 const int sample,
                                                 const uint scene_seed,
                                                 const int num_paths) const
{
  KernelPhotonEmit emit;
  emit.light_ids = light_ids_.data();
  emit.light_cdf = light_cdf_.data();
  emit.light_aim_probability = light_aim_probability_.data();
  emit.light_volume_init = light_volume_init_.data();
  emit.num_lights = int(light_ids_.size());
  emit.world_emitter = world_emitter_;
  emit.world_light = world_light_;
  emit.mesh_emitters = scene_.mesh_emitters.data();
  emit.mesh_prims = scene_.mesh_prims.data();
  emit.mesh_cdf = scene_.mesh_cdf.data();
  emit.volume_keys = scene_.volume_keys.data();
  emit.num_volume_slots = uint(scene_.volume_keys.size());
  emit.pass = uint(pass);
  time_slab(pass, emit.time_slab_start, emit.time_slab_width);
  emit.seed = hash_uint3(uint(sample), scene_seed, 0x7a3c9e51);
  emit.inv_num_paths = (num_paths > 0) ? 1.0f / float(num_paths) : 0.0f;
  emit.bounds_center = scene_.bounds_center;
  emit.bounds_radius = scene_.bounds_radius;
  emit.num_casters = scene_.num_casters;
  for (int i = 0; i < scene_.num_casters; i++) {
    emit.casters[i] = scene_.casters[i];
    /* B13 item 5: at 16384 radii a step on the distant disk is already about
     * 1/512 of the caster radius. Keep ordinary scenes on the original path. */
    if (emit.casters[i].radius > 0.0f && emit.bounds_radius > 16384.0f * emit.casters[i].radius) {
      emit.precise_start[i / 32] |= 1u << (i % 32);
    }
  }
  emit.casters_selected = casters_selected_;
  emit.cut_keeps_glossy = scene_.cut_keeps_glossy;
  emit.footprint = footprint_;
  emit.volume_store_probability = volume_store_probability_;
  const PhotonRouletteRefs &roulette = photon_caustics_roulette_refs();
  emit.roulette_ref = roulette.ref;
  emit.roulette_ref_volume = roulette.volume;
  /* Guiding: not for a pass that may be kept (guide_begin_pass()): no words, nothing counted, and
   * no table trained before it, since a render's earlier passes are of the same kind. */
  if (guide_.active && pass > guide_kept_passes_) {
    emit.guide_num_emitters = guide_.num_emitters;
    emit.guide_slot = guide_.slot.data();
    emit.guide_beta = photon_guide_settings().beta;
    emit.guide_keep = guide_.keep;
    emit.guide_trained = guide_.trained.data();
    emit.guide_weight = guide_.weight.data();
    emit.guide_tables = guide_.tables.data();
    emit.guide_emitted = const_cast<uint *>(guide_.emitted.data());
  }
  return emit;
}

uint photon_caustics_dither_seed(const uint pass_seed)
{
  return hash_uint2(pass_seed, 0x64697468u);
}

void PhotonCausticsPass::time_slab(const int pass, float &r_start, float &r_width) const
{
  r_start = 0.0f;
  r_width = 0.0f;
  if (!time_slabs_ || pass < 1) {
    return;
  }
  /* The slab index of the pass: its number from 0. With Noise Threshold's probe test the samples
   * of every PHOTON_NT_PERIOD-th pass are probes, whose photon light only the stop test reads: in
   * one sequence they would all lie in one sixteenth of the shutter (the bit reversal of indices
   * with equal low bits), which the kept samples would never see. So the kept passes and the
   * probe passes each take the sequence by their own rank. CYCLES_PHOTON_TIME_SLABS=2 keeps one
   * sequence, to show that failing. */
  const bool one_sequence = photon_caustics_time_slabs_setting() == 2;
  uint index = uint(pass - 1);
  const bool separate = nt_probes_ && !one_sequence;
  if (separate && photon_nt_is_probe(index)) {
    index /= PHOTON_NT_PERIOD;
  }
  else {
    if (separate) {
      index -= photon_nt_probe_count(index);
    }
    /* B11 R-3 M5: only kept ranks fill the comb. Round the start independently of
     * the rounded width and keep the last slab inside the shutter. */
    if (fixed_slabs_ != 0) {
      const uint slab = uint((uint64_t(index) * slab_step_) % fixed_slabs_);
      r_width = 1.0f / float(fixed_slabs_);
      r_start = min(float(double(slab) / fixed_slabs_), 1.0f - r_width);
      return;
    }
    /* M3.13.T2 (D133): wide early slabs lose photons on moving receivers. Repeat the
     * first narrow level in place of the wider ones. Both cover the whole shutter
     * after this many kept passes, so all later ranks keep their original slabs. */
    const uint count = 1u << first_level_;
    if (first_level_ != 0 && index < count) {
      index += count;
    }
  }
  photon_time_slab_of_index(index, &r_start, &r_width);
}

/* Volume photons a pass may store per photon path, on average (update_volume_budget()). */
#define PHOTON_VOLUME_BUDGET_PER_PATH 2

void PhotonCausticsPass::update_volume_budget(const int pass,
                                              const int num_paths,
                                              const int max_volume_bounces,
                                              const size_t previous_num_volume)
{
  /* CYCLES_PHOTON_VOLUME_BUDGET: that many volume photons per path instead (a debug setting, to
   * test scenes where the budget binds after the first pass). */
  static const double per_path = []() {
    const char *value = getenv("CYCLES_PHOTON_VOLUME_BUDGET");
    return (value && *value) ? std::max(atof(value), 1e-6) : double(PHOTON_VOLUME_BUDGET_PER_PATH);
  }();
  const double budget = per_path * double(num_paths);
  double expected = (pass == 1) ? double(num_paths) * double(max(max_volume_bounces, 1)) :
                                  double(previous_num_volume) / double(volume_store_probability_);
  if (pass != 1 && volume_budget_paths_ > 0 && num_paths != volume_budget_paths_) {
    /* The previous pass traced a different number of paths (the photon budget under Noise
     * Threshold). */
    expected *= double(num_paths) / double(volume_budget_paths_);
  }
  volume_budget_paths_ = num_paths;
  volume_store_probability_ = (expected > budget) ? float(budget / expected) : 1.0f;
}

/* Most cells of the volume photon grid along the longest side of its bounds
 * (PhotonCausticsPass::build()). */
#define PHOTON_VOLUME_GRID_MAX_CELLS 256

float PhotonCausticsPass::pass_radius(const PhotonCausticsParams &params, const int pass)
{
  return pass_radius(params.radius, params.alpha, pass);
}

float PhotonCausticsPass::pass_radius(const float first_radius, const float alpha, const int pass)
{
  return first_radius * sqrtf(powf(float(max(pass, 1)), alpha - 1.0f));
}

/* Hash grid over photons: sorted by slot into `sorted`, slot i's photons from cell_start[i] to
 * cell_start[i + 1]. Returns the table mask. With `words` (Guiding), the photons' words go to
 * `sorted_words` in the same order. */
static uint photon_caustics_grid_build(const vector<KernelPhoton> &photons,
                                       const float cell_size_inv,
                                       vector<KernelPhoton> &sorted,
                                       vector<uint> &cell_start,
                                       const vector<uint> *words = nullptr,
                                       vector<uint> *sorted_words = nullptr)
{
  const size_t num = photons.size();

  /* Power-of-two table, at least twice the number of photons. */
  size_t table_size = 1024;
  while (table_size < 2 * num) {
    table_size *= 2;
  }
  const uint table_mask = uint(table_size - 1);

  /* Counting sort by slot. */
  cell_start.assign(table_size + 1, 0);
  vector<uint> slots(num);
  for (size_t i = 0; i < num; i++) {
    slots[i] = photon_grid_slot(photon_grid_cell(float3(photons[i].P), cell_size_inv), table_mask);
    cell_start[slots[i] + 1]++;
  }
  for (size_t i = 0; i < table_size; i++) {
    cell_start[i + 1] += cell_start[i];
  }
  sorted.resize(num);
  vector<uint> fill(cell_start.begin(), cell_start.end() - 1);
  if (words == nullptr) {
    for (size_t i = 0; i < num; i++) {
      sorted[fill[slots[i]]++] = photons[i];
    }
    return table_mask;
  }
  sorted_words->resize(num);
  for (size_t i = 0; i < num; i++) {
    const uint index = fill[slots[i]]++;
    sorted[index] = photons[i];
    (*sorted_words)[index] = (*words)[i];
  }
  return table_mask;
}

KernelPhotonMap PhotonCausticsPass::map_params(const float radius) const
{
  KernelPhotonMap map;
  map.intensity = kernel_map_.intensity;
  map.light_max_bounces_min = kernel_map_.light_max_bounces_min;
  set_map_radius(map, radius);
  return map;
}

void PhotonCausticsPass::set_map_radius(KernelPhotonMap &map, const float radius)
{
  map.cell_size_inv = 1.0f / (2.0f * radius);
  map.radius_sq = radius * radius;
  map.inv_kernel_area = 1.0f / (M_PI_F * radius * radius);
  map.half_thickness = PHOTON_GATHER_HALF_THICKNESS * radius;
  map.radius = radius;
}

int photon_cancel_chunk_paths()
{
  static const int chunk = [] {
    const char *value = getenv("CYCLES_PHOTON_CANCEL_CHUNK");
    return value ? std::max(atoi(value), 0) : PHOTON_CANCEL_CHUNK_PATHS;
  }();
  return chunk;
}

/* CYCLES_PHOTON_GATHER_CAP=K: at most K records per gather, 0 for no limit (debug setting, for
 * final renders and the viewport alike). -1 without it. */
static int photon_gather_cap_override()
{
  static const int fixed_cap = [] {
    const char *value = getenv("CYCLES_PHOTON_GATHER_CAP");
    return value ? std::max(atoi(value), 0) : -1;
  }();
  return fixed_cap;
}

uint PhotonCausticsPass::gather_cap(const size_t num_surface, const bool interactive)
{
  const int fixed_cap = photon_gather_cap_override();
  if (fixed_cap >= 0) {
    return (fixed_cap > 0) ? uint(std::max(fixed_cap, PHOTON_GATHER_CAP_MIN)) : 0u;
  }
  if (interactive) {
    /* A fixed number of records in the viewport (M3.VPF), unbiased as any cap. */
    return uint(PHOTON_GATHER_CAP_MIN);
  }
  const size_t cap = std::max(size_t(PHOTON_GATHER_CAP_MIN),
                              num_surface / PHOTON_GATHER_CAP_SHARE);
  return uint(std::min(cap, PHOTON_GATHER_CAP_MAX));
}

void PhotonCausticsPass::log_gather_cap(const KernelPhotonMap &map, const bool interactive)
{
  LOG_DEBUG << "Caustic photons: gather cap " << map.gather_cap << " for a map of "
            << map.num_photons << " surface photons ("
            << (interactive ? "viewport" : "final render")
            << ((photon_gather_cap_override() >= 0) ? ", CYCLES_PHOTON_GATHER_CAP" : "") << ")";
}

void PhotonCausticsPass::set_map_gather_radius(KernelPhotonMap &map, const float radius)
{
  map.radius_sq = radius * radius;
  map.inv_kernel_area = 1.0f / (M_PI_F * radius * radius);
  map.half_thickness = PHOTON_GATHER_HALF_THICKNESS * radius;
  map.radius = radius;
}

int photon_caustics_cache_max_passes()
{
  static const int max_passes = []() {
    const char *value = getenv("CYCLES_PHOTON_CACHE");
    return value ? std::clamp(atoi(value), 0, 64) : PHOTON_CACHE_MAX_PASSES;
  }();
  return max_passes;
}

size_t PhotonCausticsHostMap::memory_size() const
{
  return (photons.capacity() + volume_photons.capacity()) * sizeof(KernelPhoton) +
         (cell_start.capacity() + volume_cell_start.capacity()) * sizeof(uint);
}

void PhotonCausticsPass::copy_map(PhotonCausticsHostMap &r_map) const
{
  r_map.photons = photons_;
  r_map.cell_start = cell_start_;
  r_map.map = kernel_map_;
  r_map.map.photons = r_map.photons.data();
  r_map.map.cell_start = r_map.cell_start.data();
  if (kernel_map_.volume_photons != nullptr) {
    r_map.volume_photons = volume_photons_;
    r_map.volume_cell_start = volume_cell_start_;
    r_map.map.volume_photons = r_map.volume_photons.data();
    r_map.map.volume_cell_start = r_map.volume_cell_start.data();
  }
  else {
    r_map.volume_photons.clear();
    r_map.volume_cell_start.clear();
  }
}

void PhotonCausticsPass::free_memory()
{
  photons_ = vector<KernelPhoton>();
  cell_start_ = vector<uint>();
  guide_words_ = vector<uint>();
  kernel_map_.guide_words = nullptr;
  volume_input_ = vector<KernelPhoton>();
  volume_photons_ = vector<KernelPhoton>();
  volume_cell_start_ = vector<uint>();
  kernel_map_.photons = nullptr;
  kernel_map_.cell_start = nullptr;
  kernel_map_.num_photons = 0;
  kernel_map_.volume_photons = nullptr;
  kernel_map_.volume_cell_start = nullptr;
  kernel_map_.num_volume_photons = 0;
}

size_t PhotonCausticsPass::memory_size() const
{
  return (photons_.capacity() + volume_input_.capacity() + volume_photons_.capacity()) *
             sizeof(KernelPhoton) +
         (cell_start_.capacity() + volume_cell_start_.capacity() + guide_words_.capacity()) *
             sizeof(uint);
}

void PhotonCausticsPass::build(vector<KernelPhoton> &photons,
                               const float radius,
                               const float intensity_scale,
                               vector<uint> *guide_words)
{
  if (guide_words != nullptr && guide_words->size() != photons.size()) {
    guide_words = nullptr;
  }
  const float cell_size = 2.0f * radius;
  kernel_map_.cell_size_inv = 1.0f / cell_size;
  /* At 1 exactly Intensity, so the default stays exactly the estimate (photon_gather_write()). */
  kernel_map_.intensity = (intensity_scale == 1.0f) ? intensity_ : intensity_ * intensity_scale;

  /* Volume photons (Volume Caustics) get a grid of their own, with the same cells. The order of
   * each kind is kept, so the grids don't depend on the other kind. */
  volume_input_.clear();
  size_t num_surface = 0;
  for (size_t i = 0; i < photons.size(); i++) {
    if ((photons[i].light_flags >> PHOTON_LIGHT_BITS) & PHOTON_FLAG_VOLUME) {
      volume_input_.push_back(photons[i]);
    }
    else {
      if (guide_words != nullptr) {
        (*guide_words)[num_surface] = (*guide_words)[i];
      }
      photons[num_surface++] = photons[i];
    }
  }
  photons.resize(num_surface);

  /* Guiding: the surface photons' words go into the map in the order of its records. A map
   * whose pass isn't counted (Guiding off, a kept map) holds none. */
  if (guide_words != nullptr) {
    guide_words->resize(num_surface);
  }
  else {
    /* Released, not cleared: a render's uncounted passes keep no words' memory (review R-1 n2). */
    guide_words_ = vector<uint>();
  }
  kernel_map_.table_mask = photon_caustics_grid_build(
      photons, kernel_map_.cell_size_inv, photons_, cell_start_, guide_words, &guide_words_);
  kernel_map_.guide_words = (guide_words != nullptr) ? guide_words_.data() : nullptr;
  kernel_map_.photons = photons_.data();
  kernel_map_.cell_start = cell_start_.data();
  kernel_map_.num_photons = uint(photons_.size());
  kernel_map_.gather_cap = gather_cap(photons_.size(), interactive_);
  kernel_map_.radius_sq = radius * radius;
  kernel_map_.inv_kernel_area = 1.0f / (M_PI_F * radius * radius);
  kernel_map_.half_thickness = PHOTON_GATHER_HALF_THICKNESS * radius;
  kernel_map_.radius = radius;

  kernel_map_.num_volume_photons = uint(volume_input_.size());
  if (volume_input_.empty()) {
    kernel_map_.volume_photons = nullptr;
    kernel_map_.volume_cell_start = nullptr;
    return;
  }
  BoundBox bounds = BoundBox::empty;
  for (const KernelPhoton &photon : volume_input_) {
    bounds.grow(float3(photon.P));
  }
  kernel_map_.volume_bounds_min = bounds.min;
  kernel_map_.volume_bounds_max = bounds.max;
  /* A camera segment visits the cells along it (photon_volume_gather()), so their size is the
   * photons' mean spacing in their bounds, between 2 r and 16 r: volume photons fill whole fog
   * banks, where cells of the surface grid's size would mostly be empty. And at least
   * 1 / PHOTON_VOLUME_GRID_MAX_CELLS of the bounds' longest side, so that a segment visits a
   * bounded number of slabs where photons spread far (thin world fog). */
  const float3 extent = max(bounds.size(), make_float3(cell_size));
  const float spacing = cbrtf(extent.x * extent.y * extent.z / float(volume_input_.size()));
  const float cell = clamp(spacing, cell_size, 8.0f * cell_size);
  const float capped_cell = max(cell, reduce_max(extent) / float(PHOTON_VOLUME_GRID_MAX_CELLS));
  kernel_map_.volume_cell_size_inv = 1.0f / capped_cell;
  LOG_DEBUG << "Caustic photons: " << volume_input_.size() << " volume photons in bounds "
            << bounds.min << " to " << bounds.max << ", cells of " << capped_cell << " (uncapped "
            << cell << ")";
  kernel_map_.volume_table_mask = photon_caustics_grid_build(
      volume_input_, kernel_map_.volume_cell_size_inv, volume_photons_, volume_cell_start_);
  kernel_map_.volume_photons = volume_photons_.data();
  kernel_map_.volume_cell_start = volume_cell_start_.data();
}

CCL_NAMESPACE_END
