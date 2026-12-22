/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include "kernel/integrator/photon_caustics_types.h"

#include "util/vector.h"

CCL_NAMESPACE_BEGIN

class DeviceScene;
class Scene;

/* Which surfaces make photon caustics (scene setting Casters). */
enum PhotonCausticsCasters {
  /* Every surface. If any surface is ticked as a caster (Cast Photon Caustics on its material or
   * object), most photons aim at the casters' bounds. */
  PHOTON_CAUSTICS_CASTERS_ALL = 0,
  /* Only the ticked casters, from the ticked lights, on the objects that receive. */
  PHOTON_CAUSTICS_CASTERS_SELECTED = 1,

  PHOTON_CAUSTICS_CASTERS_NUM,
};

/* How the first pass's gather radius is set (scene setting Radius Mode). */
enum PhotonCausticsRadiusMode {
  /* Detail pixels of the camera's footprint where the first pass's photons land, so the same
   * setting works at any scene scale. */
  PHOTON_CAUSTICS_RADIUS_AUTO = 0,
  /* A radius in scene units (Radius). */
  PHOTON_CAUSTICS_RADIUS_FIXED = 1,

  PHOTON_CAUSTICS_RADIUS_NUM,
};

/* What the caustic photon pass takes from the scene's objects, materials and lights. */
struct PhotonCausticsSceneData {
  /* The GPU trace's key table of homogeneous volumes (KernelPhotonEmit::volume_keys): per slot a
   * volume stack entry's object and shader index, shader -1 for an empty slot; empty without
   * volumes. */
  vector<int2> volume_keys;
  /* Bounding sphere of the geometry photons can hit, for the photons of sun lights and the world;
   * zero if the scene has no sun and a black world. */
  float3 bounds_center = zero_float3();
  float bounds_radius = 0.0f;
  /* Centre of the bounds of the geometry photons can hit, if there is any (with any emitter). */
  float3 geometry_center = zero_float3();
  bool has_geometry = false;
  /* Bounding spheres of the caster objects, which photons aim at: the ticked ones, or with Casters:
   * All and nothing ticked those that automatic aiming picks (photon_caustics_casters()). */
  int num_casters = 0;
  /* Whether an object photons can hit is ticked as a caster or uses a ticked material. */
  bool any_ticked = false;
  /* The photon-pass skip (M3.T8-B): nothing is ticked and no material of an object photons can hit
   * has a lobe the caustics cut can drop (Shader::photon_sharp_roughness under the threshold), so
   * no photon could be stored: no photon pass is traced (PathTrace::photon_caustics_active()). */
  bool skip_pass = false;
  KernelPhotonCaster casters[PHOTON_MAX_CASTERS];
  /* Cast Photon Caustics per light of the device scene's light array (both Casters modes). */
  vector<bool> light_cast;
  /* Per light of the device scene's light array: whether it can reach a caster's bounding sphere
   * directly, so that its photons can aim. */
  vector<bool> light_reaches;
  /* Per light of the device scene's light array: the emission of its shader, if that is a
   * constant (Shader::emission_is_constant), so that its flux estimate can't be far wrong (M3.5.T0F,
   * the emitter pick in PhotonCausticsPass::update_lights()); negative if a node tree makes it
   * depend on the shading point. */
  vector<float> light_constant_emission;
  /* Mesh emitters: the objects whose emissive triangles emit photons, those triangles with the
   * CDFs they are picked with (KernelPhotonMeshEmitter), per emitter an estimate of its flux on the
   * scale of the lights' (PhotonCausticsPass::update_lights()), and whether that estimate can't be
   * far wrong: all its emissive shaders have a constant emission. */
  vector<KernelPhotonMeshEmitter> mesh_emitters;
  vector<int> mesh_prims;
  vector<float> mesh_cdf;
  vector<float> mesh_flux;
  vector<bool> mesh_flux_exact;
  /* The world as an emitter: an estimate of its average radiance, zero if its shader emits
   * nothing, its Cast Photon Caustics (Casters: All and Selected), and whether that estimate can't
   * be far wrong: it comes from the background light's importance map, or the shader's emission is
   * a constant. */
  float world_radiance = 0.0f;
  bool world_cast = true;
  bool world_radiance_exact = false;
  /* The caustics cut can keep a closure that camera paths sample as glossy: SVM's hair closures,
   * or any closure with Open Shading Language (photon_caustics_shading()). */
  bool cut_keeps_glossy = false;
  /* B13 item 4: a shader may read camera coordinates even without a footprint. */
  bool camera_dependent = false;
  /* M3.13.T1: shaders that need the camera's pixel footprint. */
  bool needs_footprint = false;
  float smallest_caster_radius = 0.0f;
  /* Per light of the device scene's light array and per mesh emitter: whether it may lie inside
   * a volume object (photon_caustics_volumes()). */
  vector<bool> light_in_volume;
  vector<bool> mesh_in_volume;
  /* Time slabs (M3.6.T3 item 7, decision D94 D; photon_caustics_time_slabs()), with motion blur
   * on: whether any object moves or deforms during the shutter, and whether one of them can
   * receive caustics (Receive on, and a material with a lobe that gathers photons,
   * Shader::photon_gather_roughness). Lamps and the world have no motion within a frame in
   * Cycles. */
  bool motion_any = false;
  bool motion_receiver = false;
};

/* Settings of the caustic photon pass. */
struct PhotonCausticsParams {
  bool use = false;
  /* Photon paths emitted per sample pass. */
  int num_photons = 1000000;
  /* Radius Mode Auto: the first pass's gather radius is `detail` pixels of the camera's footprint
   * (photon_caustics_auto_radius()). Fixed: it is `radius`. */
  bool radius_auto = true;
  float detail = 2.0f;
  /* Radius per Pixel (M3.T8-B, Radius Mode Auto only): each surface gather's radius is Detail x
   * its own pixel footprint, capped at the pass's radius (KernelPhotonMap::footprint_radius_scale).
   */
  bool radius_per_pixel = false;
  /* Gather radius of the first pass (Radius Mode Fixed), in scene units. The add-on's default
   * (properties.py, 0.01 m) as the socket's (Integrator::photon_caustics_radius): files without a
   * stored value are versioned to the earlier 0.02 by the add-on (version_update.py). */
  float radius = 0.01f;
  /* Radius schedule r_k^2 = r_1^2 * (C_k / N)^(alpha - 1), C_k the photon paths traced in passes
   * 1 to k (PathTrace::photon_caustics_pass_radius()): r_1^2 * k^(alpha - 1) when every pass traces
   * Photons (probabilistic progressive photon mapping, Knaus and Zwicker 2011), which makes the
   * estimate consistent. */
  float alpha = 2.0f / 3.0f;
  /* Casters: Selected. */
  bool casters_selected = false;
  /* Multiplier on photon light. 1 is physically correct. */
  float intensity = 1.0f;
  /* Volume Caustics: photons scatter in homogeneous volumes and camera rays gather them there. */
  bool use_volume = false;
  /* Guiding (M3.7.T3): emission learns where its photons are seen (PhotonCausticsPass::
   * guide_begin_pass()). */
  bool use_guiding = false;
  /* The roughness threshold as KernelIntegrator::photon_rough_threshold has it (T^4, M3.T8): 0 for
   * the rule without it, as while surface Path Guiding is on (Integrator::
   * get_photon_caustics_params()). */
  float rough_threshold = 0.0f;
  /* Denoise Direct Caustics off (M3.11.T1): the denoiser holds the direct caustic out of its input
   * and adds it back after (DenoiserGPU, OIDNDenoiser). Set only where that runs
   * (Integrator::get_photon_caustics_params()); the film then has the direct pass and the device
   * runs the classed kernels that write it. A different value drops the map cache (Session). */
  bool denoise_hold_direct = false;
  /* Time slabs (decision D94 D): in this frame pass k's photons and the camera samples that
   * gather them draw their times in one slab of the shutter (photon_time_slab_of_index()). Set by
   * the session from the scene and the camera (photon_caustics_time_slabs()). */
  bool time_slabs = false;
  /* From the scene (photon_caustics_scene_update()), kept until the scene changes. */
  PhotonCausticsSceneData scene;
  /* M3.13.T1: camera-only updates reuse scene data but can change the shader pixel. */
  KernelCamera shader_camera = {};
  void set_shader_camera(const Scene *host_scene);
  /* The photon map cache's generation (Session::run_update_for_next_iteration()): a new one
   * whenever a pass's photons can differ (the scene, these settings, the seed, the camera with
   * motion blur), so that the maps cached under another are never used. */
  uint64_t cache_generation = 0;
  /* Whether the map cache can be reused, so whether it keeps maps: in interactive (viewport)
   * sessions, and in final renders with more than one tile (Session). A single-tile final render
   * never renders a pass twice (a Persistent Data re-render re-syncs the scene: a new generation),
   * so it keeps no maps and takes no memory for them. */
  bool use_cache = true;
  /* An interactive (viewport) session, not a final render (Session, !background): a gather then
   * visits at most PHOTON_GATHER_CAP_MIN records whatever the map (PhotonCausticsPass::
   * gather_cap(), M3.VPF), so a redraw's gathers cost a bounded time per pixel. */
  bool interactive = false;
};

/* The photon map cache (M3 design §3): the maps of a scene state's first passes are kept, so a
 * render that starts again after a camera move (every viewport navigation step) or the next tile
 * reuses them instead of tracing them again (PhotonCausticsParams::use_cache). At most this many
 * passes, by default PHOTON_CACHE_MAX_PASSES; CYCLES_PHOTON_CACHE=N sets N (0: no cache, a debug
 * setting for comparisons). The memory for them sets how many are kept, at least
 * PHOTON_CACHE_MIN_PASSES where it allows. */
static constexpr int PHOTON_CACHE_MAX_PASSES = 16;
static constexpr int PHOTON_CACHE_MIN_PASSES = 4;
int photon_caustics_cache_max_passes();

/* A kept map's grid and the radius (M3.T5): a grid serves any radius up to the one it was built for
 * (cells of twice that), exactly. At the final resolution divider:
 * - a larger radius (the view zoomed out, with Radius Mode Auto) builds it again, for
 *   PHOTON_CACHE_HEADROOM times the radius, and keeps that grid, so that the next steps out serve
 *   as they are (before, every render call built the grid again while the radius stayed larger);
 * - a radius below the built one over PHOTON_CACHE_COARSE (zoomed back in) builds it again for the
 *   radius and keeps it, at most PHOTON_CACHE_REBUILDS_PER_CALL maps per render call, the coarse
 *   grid serving until then (exact, only slower: its gathers walk cells too large).
 * Above the final divider (navigation) a larger radius builds the grid in the call's memory, as
 * before, and the kept one stays. */
/* The surface gather's subset (M3.T5, photon_gather_subset()): with Radius Mode Auto the radius is
 * a number of pixels, so where a caustic covers only a few pixels (the view zoomed far out) every
 * gather near it holds a large share of the pass's photons: 44% at 1M paths with the sphere seen
 * from 16 times its distance, against at most 1% in the usual view (records_per_query.py). A
 * gather then visits a stratified subset of at most the larger of PHOTON_GATHER_CAP_MIN records
 * and 1 / PHOTON_GATHER_CAP_SHARE of the pass's surface photons, unbiased, so that a pixel near
 * such a caustic costs about as much as one in a bright caustic seen up close.
 * In interactive sessions the cap is PHOTON_GATHER_CAP_MIN whatever the map (M3.VPF): a share of
 * the map grows with Photons and with automatic aiming (5.6x the stored photons in the bottle
 * room), so it bounded work per query relative to the map, not time per redraw (M3.VP: a far
 * Principled floor at 10M visited up to 87k records per gather, 796 ms per redraw). A fixed number
 * bounds a redraw by its gathering pixels whatever Photons, aiming, distance or divider; final
 * renders keep the share up to a fixed ceiling. */
static constexpr int PHOTON_GATHER_CAP_MIN = 4096;
static constexpr size_t PHOTON_GATHER_CAP_SHARE = 32;
/* B13 item 6: with a large fixed radius, even one launch at 131072 visits per
 * pixel exceeded a second. Bound the work before the Windows watchdog intervenes. */
static constexpr size_t PHOTON_GATHER_CAP_MAX = 65536;

static constexpr float PHOTON_CACHE_HEADROOM = 1.25f;
static constexpr float PHOTON_CACHE_COARSE = 1.5f;
static constexpr int PHOTON_CACHE_REBUILDS_PER_CALL = 2;

/* A photon map on the host, sorted into its grids (PhotonCausticsPass::build()), as the CPU's map
 * cache keeps it. */
struct PhotonCausticsHostMap {
  vector<KernelPhoton> photons;
  vector<uint> cell_start;
  vector<KernelPhoton> volume_photons;
  vector<uint> volume_cell_start;
  /* Points into the arrays above. */
  KernelPhotonMap map;

  size_t memory_size() const;
};

/* What one photon pass on the GPU did (PhotonCausticsGPU::trace_pass()). */
struct PhotonPassGPUStats {
  /* Photon paths traced (none without an emitter). */
  int num_paths = 0;
  /* Photons in the pass's map, and of them the volume photons (Volume Caustics), counted when the
   * map is built (PhotonCausticsGPU::build_map()). */
  size_t num_stored = 0;
  size_t num_volume = 0;
  /* The volume photons of the whole pass, for the volume budget: num_volume, scaled to every
   * traced path where only the first paths_kept paths' photons were kept
   * (photon_pass_volume_count(), M3.5.GF). */
  size_t num_volume_pass = 0;
  /* Photons the pass stored beyond what the photon memory holds, left out: the map then has the
   * photons of its first paths_kept paths, their light scaled to the pass. */
  size_t num_dropped = 0;
  int paths_kept = 0;
  /* Paths that ended with light left to store at the per-path limit (as on the CPU). */
  int num_capped = 0;
  /* Passes traced without host round trips (PhotonCausticsGPU::finish_maps()). */
  int num_fast = 0;
  /* The most photons one path stored. */
  uint path_max = 0;
  /* Batches or passes traced again: image cache misses, a larger batch output or photon memory.
   */
  int num_retraced = 0;
  double trace_time = 0.0;
  double build_time = 0.0;
  /* Of build_time, the beam estimate's acceleration structure (Volume Caustics), and its size. */
  double accel_time = 0.0;
  size_t accel_bytes = 0;
  /* A kept map's grid built again and kept (PHOTON_CACHE_HEADROOM), and whether because it was too
   * coarse (PHOTON_CACHE_COARSE). */
  int num_rebuilt = 0;
  bool rebuilt_coarse = false;
  /* The trace stopped part way for a cancel (PhotonCancelCheck): the pass is abandoned, nothing of
   * it is kept, used or counted (M3.VPF). */
  bool cancelled = false;
};

/* The volume photons a whole pass stored, for the volume budget (PhotonCausticsPass::
 * update_volume_budget(), which sets the next pass's store probability from them against the
 * pass's traced paths): a pass whose photon memory kept only the photons of its first paths_kept
 * of num_paths paths counts its kept volume photons scaled to all of them, as its light is. Else a
 * capped pass reads low and the store probability climbs toward 1 (M3.5.GF, gate review B-m2). */
inline size_t photon_pass_volume_count(const size_t num_volume,
                                       const int num_paths,
                                       const int paths_kept)
{
  if (paths_kept <= 0 || paths_kept >= num_paths) {
    return num_volume;
  }
  return size_t(double(num_volume) * double(num_paths) / double(paths_kept) + 0.5);
}

/* Most photon paths traced between two cancel checks in an interactive session (M3.VPF): a pass of
 * more paths is traced in chunks of at most this many and stops between them when a cancel is
 * requested, so a camera move in the viewport waits for at most one chunk, not for a whole pass.
 * Final renders trace memory-sized batches (M3.VPF-B: a chunk costs its launch's tail and a round
 * trip, and their cancel is bounded per work); the CPU's (PathTraceWorkCPU::
 * trace_photons() checks far more often, every 1024 paths of a thread). 2^19: aimed paths in the
 * bottle room with a Principled floor take about 62 ms per million on an RTX 4070 Ti, so a chunk
 * of 2^20 took 65 ms; 2^19 about 33 ms. */
static constexpr int PHOTON_CANCEL_CHUNK_PATHS = 1 << 19;
/* The GPU trace's chunk: PHOTON_CANCEL_CHUNK_PATHS, or CYCLES_PHOTON_CANCEL_CHUNK=N paths (0: no
 * limit, the batches as before M3.VPF; a debug setting, to measure the chunks' cost). */
int photon_cancel_chunk_paths();

/* The photon loop's cancel checks in a render work (M3.VPF; PathTrace::
 * path_trace_photon_caustics(), PhotonCausticsGPU::trace_pass(), PathTraceWorkCPU::
 * trace_photons()): whether a cancel is requested (PathTrace::cancel(), as the loop always read
 * it), and the longest span of wall time in which a requested cancel isn't seen, logged per work.
 * requested() is a check; restart() follows work that checked all along (the camera samples, a
 * wave of CPU photon chunks); note() a span measured elsewhere (a CPU chunk on its thread). */
struct PhotonCancelCheck {
  const bool *flag = nullptr;
  /* An interactive session (PhotonCausticsParams::interactive): the GPU traces a pass in chunks
   * (PhotonCausticsGPU::trace_pass()), and its passes traced without round trips also stay within
   * a chunk and wait for each group (trace_pass_fast()): a cancel waits for at most one chunk. */
  bool interactive = false;
  double last = 0.0;
  double longest = 0.0;
  /* What the longest span was (a label of the check that ended it). */
  const char *longest_what = "";
  int num_checks = 0;

  void begin(const bool *cancel_flag, const bool is_interactive, double now)
  {
    flag = cancel_flag;
    interactive = is_interactive;
    last = now;
    longest = 0.0;
    longest_what = "";
    num_checks = 0;
  }
  /* A check, `what` the work since the last one. */
  bool requested(double now, const char *what)
  {
    note(now - last, what);
    last = now;
    num_checks++;
    return flag != nullptr && *flag;
  }
  void restart(double now)
  {
    last = now;
  }
  void note(double span, const char *what)
  {
    if (span > longest) {
      longest = span;
      longest_what = what;
    }
  }
};

/* Set params.scene from the scene's objects, materials and lights. Call after the scene's device
 * update. With Casters: Selected and no caster, or no emitter (a ticked light, or an emissive
 * material with Emit Photons on), warns that no photon caustics render; where no light can aim at
 * a caster, that no photon is aimed. */
void photon_caustics_scene_update(const Scene *scene, PhotonCausticsParams &params);

/* Time slabs (M3.6.T3 item 7, decision D94 D), once per frame and again when the scene or the
 * camera changes: on only with motion blur, and where a pass's time-averaged photon map can be
 * wrong for a camera sample's instant: a moving object can receive caustics, or the camera moves
 * while any object moves (a caster, a mesh emitter, a receiver, anything that shadows photons).
 * Every other frame keeps a time of its own per photon and per camera sample (decision D42),
 * with less noise in moving caustics. Off with a rolling shutter, a custom camera and while
 * baking, whose samples can't follow a slab. Call after the scene's device update. */
bool photon_caustics_time_slabs(const Scene *scene, const PhotonCausticsParams &params);

/* B11 R-3 M5: count only passes that fill the kept sequence, excluding separate probes. */
uint photon_caustics_kept_passes(const DeviceScene *device_scene, uint passes);

/* The finest complete power-of-two level before a pixel can stop. */
uint photon_caustics_first_level(uint kept);

/* The seed of the gather's dither far from the origin (KernelPhotonMap::dither_seed) for the pass
 * whose emission seed is `pass_seed`: a new dither per pass and per seed (M3.6.T3F item 5). */
uint photon_caustics_dither_seed(const uint pass_seed);

/* Radius Mode Auto: the first pass's gather radius is Detail times the median pixel footprint of
 * the first pass's first PHOTON_AUTO_RADIUS_MAX_SURFACE surface photons (in path order, among its
 * first PHOTON_AUTO_RADIUS_MAX_RECORDS photons) that lie in the image: the same photons on the CPU
 * and the GPU, so both compute the same radius. */
static constexpr size_t PHOTON_AUTO_RADIUS_MAX_SURFACE = 65536;
static constexpr size_t PHOTON_AUTO_RADIUS_MAX_RECORDS = size_t(1) << 20;

/* What photon_caustics_auto_radius() found. */
struct PhotonCausticsAutoRadius {
  /* The first pass's radius, Detail times `footprint`; zero if no rule applied (no photon in the
   * image and no fallback). */
  float radius = 0.0f;
  /* The camera's pixel footprint, in scene units. */
  float footprint = 0.0f;
  /* The rule or fallback that set it. */
  const char *rule = "";
  /* The surface photons looked at, and of them those in the image. */
  size_t num_photons = 0;
  size_t num_in_image = 0;
};

/* The auto radius from `positions` (pass 1's surface photons as above) and the camera, at the
 * render's full resolution (KernelCamera::differential_scale). The footprint at a point is the
 * angle between the rays through neighbouring pixels at its projection times its distance from
 * the camera (perspective, panoramic), or the pixel's size (orthographic). A custom camera has no
 * inverse mapping: every point takes the angle at the image centre, `custom_camera_angle`
 * (PathTraceWork::photon_custom_camera_angle()). Without photons in the image: the nearest
 * caster's centre, then the focal distance (with depth of field), then the centre of the geometry
 * photons can hit. */
PhotonCausticsAutoRadius photon_caustics_auto_radius(const KernelCamera &cam,
                                                     const PhotonCausticsParams &params,
                                                     const vector<float3> &positions,
                                                     float custom_camera_angle);

/* M3.13.T1: exact key for the maps and pass-one positions. Ortho has no origin term. */
inline bool photon_same_footprint(const KernelPhotonFootprint &a, const KernelPhotonFootprint &b)
{
  return a.width == b.width && a.angle == b.angle && float3(a.origin) == float3(b.origin) &&
         a.fallback == b.fallback;
}

/* Host side of one photon pass: which lights emit, and the hash grid over the stored photons. */
class PhotonCausticsPass {
 public:
  /* Choose the emitters (lights and mesh emitters), their probabilities and how often each aims
   * at the casters, and take what emission and the gather need from params (scene data, Casters,
   * Intensity). */
  void update_lights(const DeviceScene *device_scene,
                     const PhotonCausticsParams &params,
                     uint fixed_slabs,
                     uint first_level);
  /* M3.13.T1: true when the previous maps shaded a different footprint. */
  bool update_footprint(const KernelCamera &cam, float custom_angle);
  const KernelPhotonFootprint &footprint() const
  {
    return footprint_;
  }

  /* Emission parameters of pass `pass` (starting at 1). The random numbers are seeded by the
   * sample index and the scene's seed (KernelIntegrator::seed), so a different seed or animated
   * seed gives independent photon maps. */
  KernelPhotonEmit emit_params(int pass, int sample, uint scene_seed, int num_paths) const;

  /* Guiding (M3.7.T3, decision D101; kernel/integrator/photon_caustics_types.h, "Guiding"). The
   * emission of a traced pass is counted and its photons carry words; the gathers of its map add
   * credits; after 2, 4, 8 ... 128 counted passes and then every 128, guide_begin_pass() turns the
   * counters into each emitter's tables, its aim share, the emitters' pick and the cost term's
   * share of traced paths. Every counter is an integer and the update runs in a fixed order, so a
   * render learns the same tables whatever the threads do.
   *
   * guide_begin_pass(): before emit_params() of every pass that may be traced; pass 1 starts
   * untrained. guide_end_pass(): after a pass was traced, with its paths and stored photons (a
   * kept map's pass isn't counted). guide_set_map(): the credit counters for a map's gathers, or
   * none for a map whose emission wasn't counted.
   *
   * kept_passes: the passes of the session's map cache (photon_caustics_cache_max_passes(); 0
   * without one). A kept map is gathered by every later view of an interactive session and by
   * every tile, so it may not carry what one of them learned: tables trained by a render's first
   * tile left the other tiles' caustics with fewer photons than no Guiding does (M3.7.T3 run 17).
   * So the passes that may be kept are emitted without Guiding and not counted, whether a pass
   * is then kept or not: the same passes on every device, whatever its memory holds. */
  void guide_begin_pass(int pass, int kept_passes);
  void guide_end_pass(int traced_paths, size_t num_stored);
  /* For a device that counts by itself and sets up several passes before their samples render
   * (the GPU, PathTrace::render_samples_photon_caustics()): guide_version() changes whenever the
   * emitters' pick, aim shares or tables may have (they are uploaded again);
   * guide_update_due(): whether an update is due once `counted` more passes are counted, so the
   * render call ends there and the tables change at the same passes as on the CPU;
   * guide_add_credits() and guide_add_emitted(): the device's counters into the host's, before
   * guide_end_pass() of each counted pass. */
  int guide_version() const
  {
    return guide_version_;
  }
  bool guide_update_due(int counted) const;
  void guide_add_credits(const uint64_t *credit,
                         size_t num_credit,
                         const uint64_t *share,
                         size_t num_share);
  void guide_add_emitted(const uint *emitted, size_t num);
  void guide_set_map(KernelPhotonMap &map, bool counted) const;
  void guide_set_pass_map(const bool counted)
  {
    guide_set_map(kernel_map_, counted);
  }

  /* Time slabs: the slab of the shutter of pass `pass` (starting at 1) as its start and width in
   * the shutter's random number, width 0 in a frame without slabs (KernelPhotonEmit and
   * KernelPhotonMap::time_slab_start, time_slab_width; emit_params() sets the emission's). With
   * Noise Threshold, probes take the progressive sequence by probe rank. Kept ranks visit
   * equal slabs once if all passes are guaranteed. Otherwise the first complete level replaces
   * the wider early slabs, then the progressive sequence continues (B11 R-3 M5). */
  void time_slab(int pass, float &r_start, float &r_width) const;

  /* Radius of pass `pass`, with Radius Mode Fixed; with a first radius `first_radius`. */
  static float pass_radius(const PhotonCausticsParams &params, int pass);
  static float pass_radius(float first_radius, float alpha, int pass);

  /* Volume Caustics: hold the volume photons of pass `pass` to a budget of
   * PHOTON_VOLUME_BUDGET_PER_PATH per photon path, by the probability with which the kernel stores
   * each (KernelPhotonEmit::volume_store_probability), set from what the previous pass would have
   * stored without it (`previous_num_volume` photons stored), or on the first pass from the most
   * a path can store (one per volume bounce). Call before emit_params(). */
  void update_volume_budget(int pass,
                            int num_paths,
                            int max_volume_bounces,
                            size_t previous_num_volume);

  float volume_store_probability() const
  {
    return volume_store_probability_;
  }
  /* The paths of the pass the volume budget was set for, when it traces another number than
   * update_volume_budget() was given (a pass during viewport navigation): the probability doesn't
   * depend on them, the next pass's does. */
  void set_volume_budget_paths(const int num_paths)
  {
    volume_budget_paths_ = num_paths;
  }
  /* What update_volume_budget() and set_volume_budget_paths() change: a pass that is set up but
   * not rendered (a cancel, M3.VPF) gives it back, so that the pass's next try sets the same budget
   * (PathTrace::path_trace_photon_caustics()). */
  struct VolumeBudgetState {
    float store_probability = 1.0f;
    int paths = 0;
  };
  VolumeBudgetState volume_budget_state() const
  {
    return {volume_store_probability_, volume_budget_paths_};
  }
  void set_volume_budget_state(const VolumeBudgetState &state)
  {
    volume_store_probability_ = state.store_probability;
    volume_budget_paths_ = state.paths;
  }

  /* Take the photons of this pass and build the grid for gather radius `radius`. With
   * `intensity_scale` the photons' light is scaled (a pass that kept the photons of its first
   * paths only, PathTraceWorkCPU::trace_photons()). `guide_words`: the photons' words while
   * Guiding counts the pass, which the map keeps in the order of its records. */
  void build(vector<KernelPhoton> &photons,
             float radius,
             float intensity_scale = 1.0f,
             vector<uint> *guide_words = nullptr);

  /* Host memory the photon map holds, in bytes. */
  size_t memory_size() const;

  /* The map's gather parameters for radius `radius` (those build() sets besides the photons and
   * the grid), for a map built on the GPU (PhotonCausticsGPU). */
  KernelPhotonMap map_params(float radius) const;
  /* Set the gather parameters of `map` that depend on the radius. */
  static void set_map_radius(KernelPhotonMap &map, float radius);
  /* Those of them a gather with a radius up to the one the grid was built for (cell size twice
   * that) takes: the grid's cells stay, any smaller radius lies in a gather's 2x2x2 cells
   * (photon_grid_gather_corner()); on the CPU the volume grid's cells are larger still. */
  static void set_map_gather_radius(KernelPhotonMap &map, float radius);
  /* The most records a surface gather of a map with num_surface surface photons visits
   * (KernelPhotonMap::gather_cap, photon_gather_subset()): in a final render
   * the map's share clamped to [PHOTON_GATHER_CAP_MIN, PHOTON_GATHER_CAP_MAX]. In an interactive
   * session PHOTON_GATHER_CAP_MIN whatever the map (M3.VPF). CYCLES_PHOTON_GATHER_CAP overrides
   * both. */
  static uint gather_cap(size_t num_surface, bool interactive);
  /* Log the gather cap of a map a render call uses (one line per map, M3.VPF). */
  static void log_gather_cap(const KernelPhotonMap &map, bool interactive);

  /* A copy of the map built last (build()), its pointers into `r_map`'s arrays. */
  void copy_map(PhotonCausticsHostMap &r_map) const;
  /* Free the host memory of the photon map. */
  void free_memory();

  const KernelPhotonMap *kernel_map() const
  {
    return &kernel_map_;
  }
  /* Radius per Pixel (M3.T8-B): KernelPhotonMap::footprint_radius_scale of `map`, or of the map
   * built last, from `per_radius` (Detail / the first pass's radius, 0 for off) and the map's gather
   * radius. */
  static void set_map_footprint_radius(KernelPhotonMap &map, const float per_radius)
  {
    map.footprint_radius_scale = per_radius * map.radius;
  }
  void set_footprint_radius(const float per_radius)
  {
    set_map_footprint_radius(kernel_map_, per_radius);
  }
  /* Noise Threshold's probe test (M3.STF): the map's weight, its traced photon paths / Photons
   * (KernelPhotonMap::nt_weight). */
  void set_nt_weight(const float weight)
  {
    kernel_map_.nt_weight = weight;
  }
  /* What a map takes from the pass of `emit` that gathers from it (`map`, or the map built last;
   * also a kept map, whose own pass may have been another): the pass's time slab, for its camera
   * samples, and the seed of the gather's dither far from the origin (M3.6.T3F item 5: a new
   * dither per pass and per seed). */
  static void set_map_pass_data(KernelPhotonMap &map, const KernelPhotonEmit &emit)
  {
    map.time_slab_start = emit.time_slab_start;
    map.time_slab_width = emit.time_slab_width;
    map.dither_seed = photon_caustics_dither_seed(emit.seed);
  }
  void set_pass_data(const KernelPhotonEmit &emit)
  {
    set_map_pass_data(kernel_map_, emit);
  }

 private:
  vector<int> light_ids_;
  vector<float> light_cdf_;
  /* Probability that a photon of each emitting light aims at the casters. */
  vector<float> light_aim_probability_;
  /* Guiding. The emitter pick and the aim shares as update_lights() computes them, under what
   * guide_apply() writes over them. */
  void guide_update();
  void guide_apply();
  void guide_fold_emitted();
  struct PhotonGuideHost {
    bool active = false;
    int num_emitters = 0;
    int num_casters = 0;
    /* The guided emitters: per light of the pass its number among them or -1, and each one's
     * light. All the lights in their order, unless their tables would be more than
     * PHOTON_GUIDE_MAX_TABLES (guide_begin_pass()). */
    vector<int> slot;
    vector<int> light;
    /* Passes counted since pass 1, and their number at the last update. */
    int passes_counted = 0;
    int last_update = 0;
    /* What the kernel reads: per emitter whether its tables are trained, per table its caster's
     * weight and the table. */
    vector<int> trained;
    vector<float> weight;
    vector<KernelPhotonGuideTable> tables;
    /* What the kernel adds to: the paths emitted per table cell (folded into emitted_sum before
     * they can overflow: emitted_bound paths since the last fold), the credits per table cell and
     * the aim share's sums per emitter and rho bin (photon_guide_sum_quantize()). */
    vector<uint> emitted;
    vector<double> emitted_sum;
    double emitted_bound = 0.0;
    vector<uint64_t> credit;
    vector<uint64_t> share;
    /* Per table cell: the decayed sum of squared contributions times paths. */
    vector<double> q2;
    /* Per emitter: second moments inside and outside the aim domains and in all, the credits so
     * far, and the paths expected from it since the last update. */
    vector<double> m_in;
    vector<double> m_out;
    vector<double> m_pick;
    vector<double> events;
    vector<double> paths;
    int interval_passes = 0;
    /* The cost term: paths traced and photons stored since the last update, the unguided yield
     * (stored photons a traced path; negative: not measured yet) and the share of paths traced. */
    double interval_traced = 0.0;
    double interval_stored = 0.0;
    double yield0 = -1.0;
    float keep = 1.0f;
    /* Learned aim share per emitter (negative: none) and pick probabilities (empty: none). */
    vector<float> aim;
    vector<double> pick;
  };
  PhotonGuideHost guide_;
  bool guiding_ = false;
  int guide_version_ = 0;
  bool guide_limit_logged_ = false;
  /* The passes that may be kept, emitted without Guiding (guide_begin_pass()). */
  int guide_kept_passes_ = 0;
  vector<float> guide_base_cdf_;
  vector<float> guide_base_aim_;
  /* Each emitter's floor in the unguided pick (update_lights(): F / N for exact emitters, 0.1 / M
   * for the others), which the learned pick keeps (guide_update()). */
  vector<double> guide_base_floor_;
  /* Whether each emitter may lie inside a volume object (KernelPhotonEmit). */
  vector<int> light_volume_init_;
  PhotonCausticsSceneData scene_;
  KernelPhotonFootprint footprint_;
  bool casters_selected_ = false;
  /* Time slabs: PhotonCausticsParams::time_slabs, and whether Noise Threshold's probe test runs
   * (the film has PASS_PHOTON_NT), for time_slab(). */
  bool time_slabs_ = false;
  bool nt_probes_ = false;
  /* M3.13.T2: equal slabs at a fixed count, or the first level for kept adaptive passes.
   * Both zero leave the progressive sequence alone. */
  uint fixed_slabs_ = 0;
  uint slab_step_ = 0;
  uint first_level_ = 0;
  /* Intensity (PhotonCausticsParams), before a pass's scale (build()). */
  float intensity_ = 1.0f;
  /* PhotonCausticsParams::interactive: the gather cap of the maps build() builds. */
  bool interactive_ = false;
  /* The world among the emitters, and its background light (KernelPhotonEmit). */
  int world_emitter_ = -1;
  int world_light_ = LAMP_NONE;

  vector<KernelPhoton> photons_;
  vector<uint> cell_start_;
  /* Guiding: the surface photons' words, in the order of photons_ (empty: none). */
  vector<uint> guide_words_;
  /* Volume photons, as they come and sorted (Volume Caustics). */
  float volume_store_probability_ = 1.0f;
  /* The photon paths of the pass the volume budget was last set for (passes of different sizes
   * under the photon budget with Noise Threshold). */
  int volume_budget_paths_ = 0;
  vector<KernelPhoton> volume_input_;
  vector<KernelPhoton> volume_photons_;
  vector<uint> volume_cell_start_;
  KernelPhotonMap kernel_map_;
};

CCL_NAMESPACE_END
