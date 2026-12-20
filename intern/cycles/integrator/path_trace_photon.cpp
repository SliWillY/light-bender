/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* The caustic photon pass's part of class PathTrace (Light Bender): its memory, radius schedule,
 * photon budget, map cache and the photon render loop path_trace_photon_caustics(). Moved out of
 * path_trace.cpp verbatim so that the stock file holds only the calls (M3.6.T3, T1's R3). */

#include "integrator/path_trace.h"

#include "device/cpu/device.h"
#include "device/device.h"

#include "integrator/pass_accessor.h"
#include "integrator/path_trace_display.h"
#include "integrator/path_trace_tile.h"
#include "integrator/photon_split.h"
#include "integrator/render_scheduler.h"

#include "scene/pass.h"
#include "scene/scene.h"

#include "session/display_driver.h"
#include "session/tile.h"

#include "util/log.h"
#include "util/progress.h"
#include "util/scoped_defer.h"
#include "util/string.h"
#include "util/system.h"
#include "util/tbb.h"
#include "util/time.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>

CCL_NAMESPACE_BEGIN

void PathTrace::photon_caustics_free_volume_memory()
{
  for (auto &&path_trace_work : path_trace_works_) {
    path_trace_work->photon_free_volume_memory();
  }
}

void PathTrace::photon_caustics_layer_finish()
{
  for (auto &&path_trace_work : path_trace_works_) {
    path_trace_work->photon_free_growth();
  }
  photon_caustics_free_volume_memory();
}

size_t PathTrace::photon_caustics_denoiser_room()
{
  if (!denoiser_) {
    return 0;
  }
  const Device *denoiser_device = denoiser_->get_denoiser_device();
  if (denoiser_device == nullptr || denoiser_device->info.type == DEVICE_CPU) {
    return 0;
  }
  /* A tiled render denoises its full frame once every tile is done, read back from disk to the
   * host (process_full_buffer_from_disk()). */
  return denoiser_->photon_device_memory(full_params_, tile_manager_.has_multiple_tiles());
}

/* Host memory per photon a CPU photon pass keeps, at its peak: the pass's photons (60 bytes), the
 * map's sorted copy (60), the grid build's slots and slot table (up to 36), and room for the
 * buffers' growth. */
#define PHOTON_CPU_PEAK_BYTES_PER_PHOTON 192

/* The host memory a CPU photon pass may keep photons in (PathTraceWorkCPU::trace_photons()): half
 * of the free host memory, beside the photon memory held already (`held_bytes`, which the next
 * pass reuses), so that a pass of up to 2^30 paths can't take all of it. Read once per render
 * call. CYCLES_PHOTON_CPU_MEMORY sets a budget in MB instead (a debug setting, as
 * CYCLES_PHOTON_GPU_MEMORY on the GPU). Guiding's host tables and counters (about 92 KB a table,
 * 24 MB at the cap of 256 tables) are not counted here, small beside the photons; the GPU counts
 * its tables in the photon budget (M3.7.T3F, review R-1 n3). */
static size_t photon_cpu_budget(const size_t held_bytes)
{
  if (const char *budget_mb = getenv("CYCLES_PHOTON_CPU_MEMORY")) {
    return size_t(std::max(atoll(budget_mb), 1LL)) << 20;
  }
  size_t available = system_available_ram();
  if (available == 0) {
    available = system_physical_ram() / 2;
  }
  return available / 2 + held_bytes;
}

/* The most photons one CPU photon pass keeps in `budget`: at least what one chunk of the trace
 * can store. A photon of a pass that counts Guiding's emission (`words`) also has its word, in the
 * pass's buffer and in the map; a pass without words keeps as many photons as with Guiding off
 * (M3.7.T3F, review R-1 m2: the word's bytes on every pass of a guided render kept fewer photons
 * in the uncounted passes, under a binding budget). */
static size_t photon_cpu_max_stored(const size_t budget, const bool words)
{
  const size_t min_photons = size_t(1024) *
                             (PHOTON_MAX_STORED_PER_PATH + PHOTON_MAX_VOLUME_STORED_PER_PATH);
  const size_t bytes_per_photon = PHOTON_CPU_PEAK_BYTES_PER_PHOTON +
                                  (words ? 2 * sizeof(uint) : 0);
  return std::max(budget / bytes_per_photon, min_photons);
}

void PathTrace::set_photon_caustics_params(const PhotonCausticsParams &params)
{
  photon_caustics_params_ = params;
}

void PathTrace::photon_caustics_set_first_radius(const vector<float3> &positions)
{
  const PhotonCausticsParams &params = photon_caustics_params_;
  if (!params.radius_auto) {
    photon_caustics_first_radius_ = params.radius;
    LOG_INFO << "Caustic photons: first radius " << params.radius << " (Radius Mode Fixed)";
    return;
  }
  const KernelCamera &cam = device_scene_->data.cam;
  const float custom_angle = (cam.type == CAMERA_CUSTOM) ?
                                 path_trace_works_[0]->photon_custom_camera_angle(nullptr) :
                                 0.0f;
  const PhotonCausticsAutoRadius result = photon_caustics_auto_radius(
      cam, params, positions, custom_angle);
  if (result.radius > 0.0f) {
    photon_caustics_first_radius_ = result.radius;
    /* Nine digits: CPU and GPU radii are compared from the log. */
    LOG_INFO << "Caustic photons: first radius " << string_printf("%.9g", result.radius)
             << " (Radius Mode Auto) = Detail " << params.detail << " px x footprint "
             << string_printf("%.9g", result.footprint) << " (" << result.rule << "; "
             << result.num_in_image << " of " << result.num_photons
             << " surface photons of pass 1 in the image; camera type " << cam.type << ", "
             << cam.width << " x " << cam.height << ", differential scale "
             << cam.differential_scale << ")";
  }
  else {
    photon_caustics_first_radius_ = params.radius;
    LOG_WARNING << "Caustic photons: no auto radius (" << result.rule << ", " << result.num_photons
                << " surface photons of pass 1): the Radius setting, " << params.radius
                << ", instead";
  }
}

/* How the tiles of a tiled render share the photon budget's schedule (photon_pass_paths()).
 * CYCLES_PHOTON_TILE_SCHEDULE overrides it (a debug setting for measurements). */
enum PhotonTileSchedule {
  /* Each tile its own photon paths per pass and radii, from its own counts (before M3.T6F). */
  PHOTON_TILE_SCHEDULE_PER_TILE = 0,
  /* One schedule for the frame: the photon paths per pass of each interval, and with them the
   * radii, as the first tile to reach the interval decided them. The default (M3.GF-B). Its limit
   * (gate review B-m1): a first tile that stops sampling early gives later tiles fewer photon
   * paths per pass, so more noise there, never a wrong brightness. At 4K with 2048 px tiles on
   * OptiX (M3.GF) a frame took 37.1 s against one tile's 28.0 s (28.2 s against 25.6 s with the
   * caustic outside the first tile), every tile's caustic equal to one tile's within noise. */
  PHOTON_TILE_SCHEDULE_FRAME = 1,
  /* Each tile its own photon paths per pass, but the radii of the frame's schedule. */
  PHOTON_TILE_SCHEDULE_FRAME_RADIUS = 2,
  /* Every pass of a tiled frame traces Photons (M3.GF, gate review B-m1): the tile that would
   * decide an interval for the frame (the first, at the buffer's origin) can't tell whether later
   * tiles hold caustics, so a background first tile would set the floor for the frame's caustic
   * tiles. A debug mode now: in the same measurement it took 119.3 s (75.3 s) and gained nothing
   * measurable. */
  PHOTON_TILE_SCHEDULE_FULL = 3,
};

static PhotonTileSchedule photon_tile_schedule()
{
  static const PhotonTileSchedule schedule = []() {
    const char *value = getenv("CYCLES_PHOTON_TILE_SCHEDULE");
    const int mode = value ? atoi(value) : int(PHOTON_TILE_SCHEDULE_FRAME);
    return (mode >= 0 && mode <= 3) ? PhotonTileSchedule(mode) : PHOTON_TILE_SCHEDULE_FRAME;
  }();
  return schedule;
}

float PathTrace::photon_caustics_pass_radius(const int pass) const
{
  const float first_radius = photon_caustics_params_.radius_auto ? photon_caustics_first_radius_ :
                                                                   photon_caustics_params_.radius;
  /* By the photon paths traced since the first pass, C_k: r_k^2 = r_1^2 (C_k / N)^(alpha - 1),
   * today's schedule r_1^2 k^(alpha - 1) when every pass traced N (computed as before then, so
   * renders without Noise Threshold are unchanged). A pass of N/10 paths moves the schedule on by
   * a tenth of a pass. */
  const int64_t num_photons = max(photon_caustics_params_.num_photons, 1);
  /* A tiled render's tiles share the frame's schedule (photon_pass_paths()); with the debug
   * setting CYCLES_PHOTON_TILE_SCHEDULE=2 only its radii. */
  const int64_t cumulative = photon_cumulative_paths(
      pass, photon_budget_tiled() && photon_tile_schedule() == PHOTON_TILE_SCHEDULE_FRAME_RADIUS);
  if (cumulative == int64_t(max(pass, 1)) * num_photons) {
    return PhotonCausticsPass::pass_radius(first_radius, photon_caustics_params_.alpha, pass);
  }
  const double k = double(cumulative) / double(num_photons);
  return first_radius * sqrtf(powf(float(k), photon_caustics_params_.alpha - 1.0f));
}

/* The photon budget's first filter sample (0-based, relative to the sample offset), as
 * AdaptiveSampling::align_samples() and need_filter() place it. */
static int photon_budget_first_filter(const AdaptiveSampling &adaptive)
{
  return (adaptive.min_samples + 1) | (adaptive.adaptive_step - 1);
}

/* The photon budget's adaptive interval of 0-based sample s (relative to the sample offset): 0 up
 * to and with the first filter sample, then one per adaptive step. */
static int photon_budget_interval(const AdaptiveSampling &adaptive, const int s)
{
  const int first_filter = photon_budget_first_filter(adaptive);
  return (s <= first_filter) ? 0 : 1 + (s - first_filter - 1) / adaptive.adaptive_step;
}

/* The number of passes of interval j. */
static int photon_budget_interval_passes(const AdaptiveSampling &adaptive, const int interval)
{
  return (interval == 0) ? photon_budget_first_filter(adaptive) + 1 : adaptive.adaptive_step;
}

/* The budget's floor F: the fewest photon paths per pass, as a share of Photons.
 * CYCLES_PHOTON_BUDGET overrides it (a debug setting for measurements; 1 turns the rule off). */
#define PHOTON_BUDGET_FLOOR 0.1f

static float photon_budget_floor()
{
  static const float floor = []() {
    const char *value = getenv("CYCLES_PHOTON_BUDGET");
    const float f = value ? float(atof(value)) : PHOTON_BUDGET_FLOOR;
    return (f > 0.0f) ? std::min(f, 1.0f) : PHOTON_BUDGET_FLOOR;
  }();
  return floor;
}

bool PathTrace::photon_budget_active() const
{
  return photon_budget_adaptive_.use && photon_budget_adaptive_.adaptive_step > 0 &&
         photon_budget_floor() < 1.0f;
}

bool PathTrace::photon_budget_tiled() const
{
  return tile_manager_.has_multiple_tiles() &&
         photon_tile_schedule() != PHOTON_TILE_SCHEDULE_PER_TILE;
}

bool PathTrace::photon_budget_later_tile() const
{
  /* The tiles of a frame are rendered in order, the first at the buffer's origin
   * (TileManager::get_tile_for_index()); every frame starts with it again. */
  const Tile &tile = tile_manager_.get_current_tile();
  return photon_budget_tiled() && (tile.x != 0 || tile.y != 0);
}

int PathTrace::photon_pass_paths(const int pass)
{
  const int num_paths = photon_caustics_params_.num_photons;
  if (pass <= 1) {
    photon_budget_marked_ = -1;
    photon_budget_active_pixels_.clear();
    /* A tiled render's later tiles keep the frame's schedule (photon_budget_frame_paths_), which
     * the first tile starts. */
    if (!photon_budget_later_tile()) {
      photon_budget_frame_paths_.clear();
      photon_budget_frame_paths_before_.clear();
    }
    photon_budget_paths_.clear();
    photon_budget_paths_before_.clear();
    if (photon_budget_later_tile() && photon_tile_schedule() == PHOTON_TILE_SCHEDULE_FRAME) {
      photon_budget_paths_ = photon_budget_frame_paths_;
    }
  }
  if (!photon_budget_active()) {
    return num_paths;
  }
  if (photon_tile_schedule() == PHOTON_TILE_SCHEDULE_FULL && tile_manager_.has_multiple_tiles()) {
    return num_paths;
  }
  const int interval = photon_budget_interval(photon_budget_adaptive_, pass - 1);
  if (interval < 2) {
    return num_paths;
  }
  if (interval < int(photon_budget_paths_.size()) && photon_budget_paths_[interval] > 0) {
    return photon_budget_paths_[interval];
  }
  /* Decided at the interval's first pass, after the adaptive filter that ended the interval
   * before. Without counts (a render that didn't start at pass 1, no memory for the marks, or no
   * filter counted) every pass traces N. */
  int paths = num_paths;
  const float floor = photon_budget_floor();
  const int64_t marked = photon_budget_marked_;
  const int64_t pixels = int64_t(render_state_.effective_big_tile_params.width) *
                         int64_t(render_state_.effective_big_tile_params.height);
  const int64_t active = (interval - 1 < int(photon_budget_active_pixels_.size())) ?
                             photon_budget_active_pixels_[interval - 1] :
                             -1;
  /* A tiled render's schedule serves every tile of the frame, so the tile that decides an interval
   * can't tell from its own pixels that photons add nothing: the floor for no caustic pixel in
   * interval 0 applies to renders of one tile. */
  const bool tiled = photon_budget_tiled();
  double share = 1.0;
  if ((marked >= 0 || tiled) && active >= 0 && pixels > 0) {
    /* The pixels still sampling, as the camera's work: no caustic pixel in interval 0 means
     * photons add nothing to the image, so the floor. */
    share = (marked > 0 || tiled) ? std::min(double(active) / double(pixels), 1.0) : 0.0;
    const int floor_paths = max(int(std::round(double(num_paths) * double(floor))), 1);
    paths = std::clamp(int(std::round(double(num_paths) * share)), floor_paths, num_paths);
  }
  if (int(photon_budget_paths_.size()) <= interval) {
    photon_budget_paths_.resize(interval + 1, 0);
  }
  photon_budget_paths_[interval] = paths;
  /* The sums of the intervals after this one change (photon_cumulative_paths()). */
  if (int(photon_budget_paths_before_.size()) > interval + 1) {
    photon_budget_paths_before_.resize(interval + 1);
  }
  if (tiled) {
    /* The frame's schedule: the first tile to reach an interval decides it for every later tile.
     */
    if (int(photon_budget_frame_paths_.size()) <= interval) {
      photon_budget_frame_paths_.resize(interval + 1, 0);
    }
    if (photon_budget_frame_paths_[interval] <= 0) {
      photon_budget_frame_paths_[interval] = paths;
      if (int(photon_budget_frame_paths_before_.size()) > interval + 1) {
        photon_budget_frame_paths_before_.resize(interval + 1);
      }
    }
  }
  LOG_INFO << "Caustic photons: Noise Threshold interval " << interval << " from pass " << pass
           << ": " << active << " of " << pixels << " pixels active after the filter of interval "
           << interval - 1 << " (" << marked << " caustic pixels in interval 0), share " << share
           << ", floor " << floor << ": " << paths << " photon paths per pass"
           << (tiled ? " (decided for the frame's tiles)" : "");
  return paths;
}

int PathTrace::photon_budget_mark_last_pass() const
{
  return photon_budget_first_filter(photon_budget_adaptive_) + 1;
}

void PathTrace::photon_budget_count(const int first_pass,
                                    const int num_passes,
                                    const uint64_t marked)
{
  if (num_passes <= 0) {
    return;
  }
  const int interval = photon_budget_interval(photon_budget_adaptive_, first_pass - 1);
  const int last_interval = photon_budget_interval(photon_budget_adaptive_,
                                                   first_pass + num_passes - 2);
  if (last_interval != interval) {
    /* Works end at filter samples (AdaptiveSampling::align_samples()), so this doesn't happen:
     * a count belongs to one interval. Left uncounted. */
    LOG_WARNING << "Caustic photons: a work of passes " << first_pass << " to "
                << first_pass + num_passes - 1 << " spans Noise Threshold intervals " << interval
                << " to " << last_interval << ": not counted for the photon budget";
    return;
  }
  if (interval != 0) {
    return;
  }
  /* The marks of interval 0 so far; final after its last work. Only from pass 1 on with every work
   * counted (else -1: a render resumed after pass 1, or a work without the marks' memory), so the
   * marks cover all of interval 0. */
  if (first_pass == 1 || photon_budget_marked_ >= 0) {
    photon_budget_marked_ = int64_t(marked);
  }
  LOG_TRACE << "Caustic photons: passes " << first_pass << " to " << first_pass + num_passes - 1
            << " (Noise Threshold interval 0): " << marked << " caustic pixels";
}

void PathTrace::photon_budget_filtered(const uint num_active_pixels)
{
  if (!photon_budget_active() || photon_budget_last_pass_ <= 0) {
    return;
  }
  /* The filter at the end of the last work: its last pass is the interval's filter sample. */
  const int interval = photon_budget_interval(photon_budget_adaptive_,
                                              photon_budget_last_pass_ - 1);
  if (int(photon_budget_active_pixels_.size()) <= interval) {
    photon_budget_active_pixels_.resize(interval + 1, -1);
  }
  photon_budget_active_pixels_[interval] = int64_t(num_active_pixels);
  LOG_TRACE << "Caustic photons: " << num_active_pixels << " pixels active after the filter of "
            << "Noise Threshold interval " << interval << " (pass " << photon_budget_last_pass_
            << ")";
}

int64_t PathTrace::photon_cumulative_paths(const int pass, const bool frame) const
{
  const int64_t num_paths = photon_caustics_params_.num_photons;
  const vector<int> &schedule = frame ? photon_budget_frame_paths_ : photon_budget_paths_;
  if (!photon_budget_active() || schedule.empty()) {
    return int64_t(max(pass, 1)) * num_paths;
  }
  const AdaptiveSampling &adaptive = photon_budget_adaptive_;
  const int k = max(pass, 1);
  const int interval = photon_budget_interval(adaptive, k - 1);
  const auto interval_paths = [&](const int j) -> int64_t {
    return (j < int(schedule.size()) && schedule[j] > 0) ? int64_t(schedule[j]) : num_paths;
  };
  /* The paths of the intervals before this one, as running sums kept from earlier calls (deciding
   * an interval drops those after it, photon_pass_paths()): each interval is summed once. */
  vector<int64_t> &before = frame ? photon_budget_frame_paths_before_ :
                                    photon_budget_paths_before_;
  if (before.empty()) {
    before.push_back(0);
  }
  while (int(before.size()) <= interval) {
    const int j = int(before.size()) - 1;
    before.push_back(before.back() +
                     int64_t(photon_budget_interval_passes(adaptive, j)) * interval_paths(j));
  }
  /* The interval's first pass (1-based). */
  const int first = (interval == 0) ? 1 :
                                      photon_budget_first_filter(adaptive) + 2 +
                                          (interval - 1) * adaptive.adaptive_step;
  return before[interval] + int64_t(k - first + 1) * interval_paths(interval);
}

float PathTrace::photon_nt_map_weight(const int paths) const
{
  /* A pass of P paths estimates the same light as a full one, with about Photons / P times its
   * variance: weighted by P / Photons, low-photon passes (the budget's, the navigation divider's)
   * cost no extra variance (M3.ST-B). 1 at Photons paths. */
  return float(paths) / float(max(photon_caustics_params_.num_photons, 1));
}

/* Radius Mode Auto: the positions of a CPU pass's first surface photons, as the GPU reads them
 * back (PathTraceWork::photon_device_surface_positions()). */
static void photon_caustics_first_surface_positions(const vector<KernelPhoton> &photons,
                                                    vector<float3> &r_positions)
{
  r_positions.clear();
  const size_t num = min(photons.size(), PHOTON_AUTO_RADIUS_MAX_RECORDS);
  for (size_t i = 0; i < num && r_positions.size() < PHOTON_AUTO_RADIUS_MAX_SURFACE; i++) {
    if (!((photons[i].light_flags >> PHOTON_LIGHT_BITS) & PHOTON_FLAG_VOLUME)) {
      r_positions.push_back(float3(photons[i].P));
    }
  }
}

float PathTrace::photon_footprint_per_radius() const
{
  /* Radius per Pixel (M3.T8-B, Radius Mode Auto): a gather's radius is Detail x its footprint x
   * (the pass's radius / the first pass's), capped at the pass's radius; per map that is
   * KernelPhotonMap::footprint_radius_scale = this x the map's radius. 0: off. */
  const PhotonCausticsParams &params = photon_caustics_params_;
  if (!params.radius_per_pixel || !params.radius_auto || !(params.detail > 0.0f) ||
      !(photon_caustics_first_radius_ > 0.0f))
  {
    return 0.0f;
  }
  return params.detail / photon_caustics_first_radius_;
}

bool PathTrace::photon_caustics_active() const
{
  /* A single device: the CPU, or OptiX (Integrator::get_photon_caustics_params()). Not where no
   * material can make caustics and nothing is ticked (M3.T8-B, the photon-pass skip): camera paths
   * then render as with the pass, which could store no photon, without its time and memory. */
  return photon_caustics_params_.use && !photon_caustics_params_.scene.skip_pass &&
         device_scene_->data.integrator.use_photon_caustics && path_trace_works_.size() == 1 &&
         path_trace_works_[0]->supports_photon_caustics();
}

void PathTrace::photon_cache_begin(const uint64_t generation)
{
  /* M3.13.T1: check both radius modes before any map or first-radius lookup. A camera
   * move changes shading only for footprint readers. Keep the scene generation and seed. */
  const KernelCamera &cam = photon_caustics_params_.shader_camera;
  const float custom_angle = (photon_caustics_params_.scene.needs_footprint &&
                              cam.type == CAMERA_CUSTOM) ?
                                 path_trace_works_[0]->photon_custom_camera_angle(&cam) :
                                 0.0f;
  const bool changed = photon_caustics_pass_.update_footprint(cam, custom_angle);
  if (generation != photon_cache_generation_ || changed) {
    if (!photon_cpu_cache_.empty()) {
      LOG_DEBUG << "Caustic photons: the scene or shader footprint changed, "
                << photon_cpu_cache_.size() << " maps dropped from the map cache";
    }
    photon_cpu_cache_.clear();
    photon_cpu_cache_max_ = 0;
    photon_cpu_cache_planned_ = 0;
    photon_cpu_cache_used_ = 0;
    photon_cache_positions_.clear();
    photon_cache_positions_valid_ = false;
    if (generation != photon_cache_generation_) {
      photon_split_history_.reset_warning();
    }
    photon_cache_generation_ = generation;
    /* M3.13.T3-D run 2e: the split's sums go with the kept maps. */
    photon_split_history_.clear();
  }
  path_trace_works_[0]->photon_cache_begin(generation, photon_caustics_pass_.footprint());
}

bool PathTrace::photon_cache_first_radius(const int pass, const KernelPhotonEmit &emit)
{
  if (!photon_caustics_params_.radius_auto || pass != 1) {
    return true;
  }
  if (!photon_cache_positions_valid_ || photon_cache_positions_seed_ != emit.seed) {
    return false;
  }
  photon_caustics_set_first_radius(photon_cache_positions_);
  return true;
}

bool PathTrace::photon_cpu_cache_wants(const int pass) const
{
  const int limit = (photon_cpu_cache_max_ > 0) ? photon_cpu_cache_max_ :
                                                  photon_caustics_cache_max_passes();
  return photon_cpu_cache_max_ >= 0 && pass >= 1 && pass <= limit &&
         int(photon_cpu_cache_.size()) < limit;
}

const PathTrace::PhotonCPUCachedMap *PathTrace::photon_cpu_cache_find(const KernelPhotonEmit &emit,
                                                                      const int num_paths) const
{
  for (const unique_ptr<PhotonCPUCachedMap> &entry : photon_cpu_cache_) {
    if (entry->pass == emit.pass && entry->seed == emit.seed && entry->num_paths == num_paths &&
        entry->split_sums.enabled ==
            photon_split_history_.active(int(emit.pass), photon_split_settings_) &&
        entry->volume_store_probability == emit.volume_store_probability)
    {
      return entry.get();
    }
  }
  return nullptr;
}

void PathTrace::photon_cpu_cache_store(const KernelPhotonEmit &emit,
                                       const int num_paths,
                                       const float radius,
                                       const float intensity_scale)
{
  if (!photon_cpu_cache_wants(int(emit.pass))) {
    return;
  }
  const KernelPhotonMap *map = photon_caustics_pass_.kernel_map();
  /* The records and both grids' slot tables (table_mask + 2 starts each). */
  const size_t map_bytes =
      (size_t(map->num_photons) + size_t(map->num_volume_photons)) * sizeof(KernelPhoton) +
      (size_t(map->table_mask) + 2) * sizeof(uint) +
      ((map->num_volume_photons > 0) ? (size_t(map->volume_table_mask) + 2) * sizeof(uint) : 0);
  if (photon_cpu_cache_max_ == 0) {
    /* As many maps as an eighth of the free host memory holds (the GPU's map share), at least
     * PHOTON_CACHE_MIN_PASSES where half of it holds them, with room for passes that store a
     * quarter more. CYCLES_PHOTON_CPU_MEMORY sets the host budget (photon_cpu_max_stored()). */
    size_t available = 0;
    if (const char *budget_mb = getenv("CYCLES_PHOTON_CPU_MEMORY")) {
      available = size_t(std::max(atoll(budget_mb), 1LL)) << 20;
    }
    else {
      available = system_available_ram();
      if (available == 0) {
        available = system_physical_ram() / 2;
      }
    }
    const size_t per_map = max(map_bytes + map_bytes / 4, size_t(1));
    size_t num = std::min(std::max(available / 8 / per_map, size_t(PHOTON_CACHE_MIN_PASSES)),
                          size_t(photon_caustics_cache_max_passes()));
    while (num > 0 && num * per_map > available / 2) {
      num--;
    }
    photon_cpu_cache_max_ = (num > 0) ? int(num) : -1;
    photon_cpu_cache_planned_ = num * per_map;
    photon_cpu_cache_used_ = 0;
    LOG_INFO << "Caustic photons: map cache for the first " << num << " passes (maps of "
             << string_human_readable_size(map_bytes) << ", "
             << string_human_readable_size(photon_cpu_cache_planned_) << " planned)";
    if (num == 0) {
      return;
    }
  }
  if (int(photon_cpu_cache_.size()) >= photon_cpu_cache_max_) {
    return;
  }
  if (photon_cpu_cache_used_ + map_bytes > photon_cpu_cache_planned_) {
    /* Later passes can store several times more than the first, which the plan was sized from
     * (Volume Caustics with Volume Bounces 3 or more, whose first pass's volume budget is lower):
     * keep no more maps than the planned memory holds, as the GPU's cache_fits() (M3.GF, gate
     * review B-m3). The passes not kept are traced again where a render needs them. */
    LOG_INFO << "Caustic photons: pass " << emit.pass << "'s map ("
             << string_human_readable_size(map_bytes) << ") doesn't fit in the map cache's "
             << string_human_readable_size(photon_cpu_cache_planned_ - photon_cpu_cache_used_)
             << " left: the cache keeps its " << photon_cpu_cache_.size() << " maps";
    photon_cpu_cache_max_ = max(int(photon_cpu_cache_.size()), 1);
    return;
  }
  unique_ptr<PhotonCPUCachedMap> entry = make_unique<PhotonCPUCachedMap>();
  entry->pass = emit.pass;
  entry->seed = emit.seed;
  entry->num_paths = num_paths;
  entry->volume_store_probability = emit.volume_store_probability;
  entry->radius = radius;
  entry->intensity_scale = intensity_scale;
  /* The whole pass's (photon_pass_volume_count(), M3.5.GF): a pass that kept its first paths'
   * photons has its light, and its volume photons, scaled by intensity_scale. */
  entry->num_volume = (intensity_scale > 1.0f) ?
                          size_t(double(map->num_volume_photons) * double(intensity_scale) + 0.5) :
                          map->num_volume_photons;
  photon_caustics_pass_.copy_map(entry->map);
  /* M3.13.T3-D run 2e: the split's sums of the pass, set after its trace (empty without it). */
  if (photon_split_history_.active(int(emit.pass), photon_split_settings_)) {
    entry->split_sums = photon_split_history_.pass_sums(int(emit.pass));
  }
  photon_cpu_cache_.push_back(std::move(entry));
  photon_cpu_cache_used_ += map_bytes;
  LOG_DEBUG << "Caustic photons: pass " << emit.pass << " kept in the map cache ("
            << photon_cpu_cache_.size() << " of " << photon_cpu_cache_max_ << " maps, "
            << string_human_readable_size(map_bytes) << "; "
            << string_human_readable_size(photon_cpu_cache_used_) << " of "
            << string_human_readable_size(photon_cpu_cache_planned_) << " planned)";
}

void PathTrace::photon_caustics_free_host_memory()
{
  photon_cpu_cache_.clear();
  photon_cpu_cache_max_ = 0;
  photon_cpu_cache_planned_ = 0;
  photon_cpu_cache_used_ = 0;
  photon_cache_positions_ = vector<float3>();
  photon_cache_positions_valid_ = false;
  photon_cache_generation_ = ~uint64_t(0);
  photon_split_history_.clear();
  photon_caustics_buffer_ = vector<KernelPhoton>();
  photon_caustics_guide_words_ = vector<uint>();
  photon_caustics_pass_.free_memory();
}

void PathTrace::path_trace_photon_caustics(RenderWork &render_work)
{
  const int start_sample = render_work.path_trace.start_sample;
  const int num_samples = render_work.path_trace.num_samples;
  const int sample_offset = render_work.path_trace.sample_offset;
  const int num_paths = photon_caustics_params_.num_photons;

  LOG_DEBUG << "Will path trace " << num_samples << " samples with caustic photons at the "
            << "resolution divider " << render_work.resolution_divider;

  const double start_time = time_dt();
  thread_capture_fp_settings();

  PathTraceWork *path_trace_work = path_trace_works_[0].get();
  /* The denoiser may have changed since the photon memory was reserved (M3.GF). */
  path_trace_work->photon_set_denoiser_room(photon_caustics_denoiser_room());
  /* M3.13.T2: pass numbers start at one after the sample offset, on every tile. The scheduler
   * already clipped this layer's count to the subset. A GPU work may cover only part of it. */
  uint slabs = 0;
  uint first_level = 0;
  uint passes = 0;
  uint kept_passes = 0;
  if (photon_caustics_params_.time_slabs && !photon_caustics_params_.interactive) {
    /* B11 R-3 M5: the first filter can only skip later passes. If every pixel finishes
     * first, give its kept passes equal slabs. A time limit guarantees no passes. */
    const uint samples = uint(render_scheduler_.get_num_samples());
    if (render_scheduler_.get_time_limit() == 0.0) {
      passes = render_scheduler_.is_adaptive_sampling_used() ?
                   std::min(samples,
                            uint(photon_budget_first_filter(photon_budget_adaptive_) + 1)) :
                   samples;
      kept_passes = photon_caustics_kept_passes(device_scene_, passes);
      if (passes == samples) {
        slabs = kept_passes;
      }
      else {
        first_level = photon_caustics_first_level(kept_passes);
      }
    }
  }
  photon_caustics_pass_.update_lights(device_scene_, photon_caustics_params_, slabs, first_level);
  /* The first radius, for a render from its first pass (also after a reset): with Radius Mode
   * Auto from pass 1's photons, below. A render without pass 1 takes the auto radius's fallbacks.
   */
  const bool radius_auto = photon_caustics_params_.radius_auto;
  if (start_sample == sample_offset || photon_caustics_first_radius_ <= 0.0f) {
    photon_caustics_first_radius_ = 0.0f;
    if (!radius_auto || start_sample != sample_offset) {
      photon_caustics_set_first_radius({});
    }
  }
  /* On the GPU the photon map is built on the device (PhotonCausticsGPU). */
  const bool map_on_device = path_trace_work->photon_map_on_device();
  PhotonPassGPUStats device_totals;
  /* The photon budget under Noise Threshold: the passes of interval 0 mark the caustic pixels,
   * which are counted after each of its works (photon_pass_paths()); later works need neither. */
  const int first_pass = start_sample - sample_offset + 1;
  const int mark_last_pass = photon_budget_mark_last_pass();
  photon_budget_last_pass_ = 0;
  bool count_pixels = false;
  if (!photon_budget_active() || first_pass > mark_last_pass) {
    /* No marks in this work (also not stale ones of an earlier buffer on the device). */
    path_trace_work->photon_begin_caustic_pixels(false, 0);
  }
  else {
    count_pixels = path_trace_work->photon_begin_caustic_pixels(first_pass == 1, mark_last_pass);
    if (!count_pixels) {
      if (!photon_budget_no_memory_logged_) {
        LOG_WARNING << "Caustic photons: the photon budget has no marks of caustic pixels (no "
                    << "memory for them): every pass traces Photons";
        photon_budget_no_memory_logged_ = true;
      }
      /* No counts from this work, so none for the rest of the render: every pass traces N. */
      photon_budget_marked_ = -1;
    }
  }
  /* Photon paths traced in this work. */
  int64_t work_paths = 0;

  /* One photon pass per sample, each with its own grid and radius, as in the validated
   * estimator: pass k gathers with r_k^2 = r_1^2 * (C_k / N)^(alpha - 1)
   * (photon_caustics_pass_radius()). */
  PathTraceWork::RenderStatistics statistics;
  double photon_time = 0.0;
  size_t num_stored = 0;
  size_t num_stored_volume = 0;
  size_t num_capped = 0;
  float min_volume_store_probability = 1.0f;
  int num_rendered = 0;
  int num_calls = 0;

  /* The map cache (photon_cache_begin()). With Radius Mode Auto the radius follows the resolution
   * divider: the same in rendered pixels (the auto radius is the full resolution's,
   * photon_caustics_auto_radius()), so also the viewport's Pixel Size and the DLSS upscale. A
   * Fixed radius is in metres: as in a final render, only scaled by the divider over the final one
   * while the viewport starts again after a change (navigation), with fewer paths then. Above the
   * final divider a pass that isn't kept traces Photons / divider^2 paths, the same per divided
   * pixel, and isn't kept. */
  /* B11 R-3 M5: the same comb count with and without probes gives different pass ranks.
   * Counts use up to 2^24. Keep levels and separate probes in their own ranges. */
  const uint partition = (first_level ? (1u << 25) | first_level : slabs) |
                         (passes != kept_passes ? (1u << 26) : 0u);
  const uint64_t generation = (photon_caustics_params_.cache_generation << 29) | partition;
  /* B11 R-3 M5: motion updates can advance the generation again after the first pass.
   * Report the schedule only at the first sample of the first tile. */
  if (photon_caustics_params_.time_slabs && !photon_caustics_params_.interactive &&
      start_sample == sample_offset && !tile_manager_.has_written_tiles())
  {
    LOG_INFO << "Caustic photons: time slabs " << (slabs ? "comb " : "level ")
             << (slabs ? slabs : first_level) << ", guaranteed passes: " << kept_passes
             << " kept, " << passes - kept_passes << " probes";
  }
  photon_cache_begin(generation);
  /* Guiding (M3.7.T3): the passes that may be kept are emitted without it
   * (PhotonCausticsPass::guide_begin_pass()). */
  const int guide_kept_passes = photon_caustics_params_.use_cache ?
                                    photon_caustics_cache_max_passes() :
                                    0;
  const float divider = max(render_work.resolution_divider, 1.0f);
  const float navigation = max(render_work.denoised_resolution_divider /
                                   float(max(render_scheduler_.get_pixel_size(), 1)),
                               1.0f);
  const bool final_divider = navigation <= 1.0f;
  const float radius_scale = radius_auto ? divider : navigation;
  LOG_DEBUG << "Caustic photons: radius x " << radius_scale << " (Radius Mode "
            << (radius_auto ? "Auto, the resolution divider " : "Fixed, the navigation divider ")
            << (radius_auto ? divider : navigation) << "), pass " << first_pass << "'s radius "
            << string_printf("%.9g", photon_caustics_pass_radius(first_pass) * radius_scale);
  const auto navigation_paths = [&](const int pass_paths) {
    return final_divider ? pass_paths :
                           max(int(double(pass_paths) / double(navigation * navigation)), 1);
  };
  const uint scene_seed = uint(device_scene_->data.integrator.seed);
  const int max_volume_bounces = device_scene_->data.integrator.max_volume_bounce - 1;
  /* Passes from the map cache, and photon paths traced, in this work; kept grids built again and
   * kept, and of them those that were too coarse (PHOTON_CACHE_REBUILDS_PER_CALL). */
  int num_cached = 0;
  int64_t traced_paths = 0;
  int num_rebuilt = 0;
  int coarse_rebuilds = 0;

  /* On the GPU one render call renders several samples (PhotonCausticsGPU): their passes are
   * traced first, each into a map of its own, as many as the device's map memory holds, and the
   * samples then render together, each gathering from its own pass's map. A pass whose map didn't
   * fit beside the others is the first map of the next call. */
  const int max_device_maps = map_on_device ? path_trace_work->photon_max_device_maps() : 1;
  bool device_pass_waiting = false;
  /* A kept pass waiting for room in the next call (its emission and volume budget set already). */
  bool cached_waiting = false;
  KernelPhotonEmit waiting_emit;
  int waiting_paths = 0;
  /* The emitter arrays are uploaded before the work's first trace. */
  bool emitters_uploaded = false;
  PhotonPassGPUStats stats;
  /* Cancel checks (M3.VPF): the loops below and the photon traces check for a cancel
   * (PathTrace::cancel()), in an interactive session at least every PHOTON_CANCEL_CHUNK_PATHS
   * paths (final renders between their batches), and stop: a pass whose
   * trace stopped part way, or passes set up but not yet rendered, are abandoned. The longest span
   * without a check is logged per work. The camera samples check on their own (restart()). */
  photon_cancel_check_.begin(
      &render_cancel_.is_requested, photon_caustics_params_.interactive, time_dt());
  path_trace_work->photon_set_cancel_check(&photon_cancel_check_);
  /* The volume budget's state before each pass of this work set its own (photon_last_volume_ and
   * PhotonCausticsPass's), so that passes set up but not rendered give it back (below): a later
   * work that goes on from the first of them sets the same budgets as without the cancel. */
  struct PassBudgetState {
    bool saved = false;
    size_t last_volume = 0;
    PhotonCausticsPass::VolumeBudgetState budget;
  };
  vector<PassBudgetState> pass_budget_states;
  const auto save_pass_budget = [&](const int pass) {
    const size_t k = size_t(pass - first_pass);
    if (pass_budget_states.size() <= k) {
      pass_budget_states.resize(k + 1);
    }
    if (!pass_budget_states[k].saved) {
      pass_budget_states[k] = {
          true, photon_last_volume_, photon_caustics_pass_.volume_budget_state()};
    }
  };
  /* The volume budget of a pass follows the volume photons its previous pass stored
   * (photon_last_volume_, one count for both devices, kept across works): each pass's map is built
   * (or a kept one added) before the next pass's budget is set, so a pass's volume photons don't
   * depend on where the scheduler's works begin (render timing). */
  for (int i = 0; map_on_device && i < num_samples;) {
    /* Only an instant cancel stops here, as in the work's own sample loop: after the user's Esc
     * the scheduled samples finish, since the scheduler has already counted them. */
    if (photon_cancel_check_.requested(time_dt(), "render call start") ||
        path_trace_work->get_device()->have_error())
    {
      break;
    }
    const double photon_start_time = time_dt();
    path_trace_work->photon_begin_device_maps();
    int num_maps = 0;
    bool failed = false;
    while (num_maps < max_device_maps && i + num_maps < num_samples) {
      const int sample = start_sample + i + num_maps;
      const int pass = sample - sample_offset + 1;
      if (!device_pass_waiting || cached_waiting) {
        /* Guiding (M3.7.T3): the device's counts reach the host after the call's samples rendered
         * (photon_guide_pull_device_maps() below), so a call ends where the passes counted with
         * its maps make an update due: the tables change at the same passes as on the CPU, and
         * every pass between two updates is traced with the same tables. */
        if (num_maps > 0 && photon_caustics_pass_.guide_update_due(
                                path_trace_work->photon_guide_counted_device_maps()))
        {
          break;
        }
        int pass_paths = 0;
        KernelPhotonEmit emit;
        if (cached_waiting) {
          emit = waiting_emit;
          pass_paths = waiting_paths;
        }
        else {
          pass_paths = photon_pass_paths(pass);
          save_pass_budget(pass);
          photon_caustics_pass_.update_volume_budget(
              pass, pass_paths, max_volume_bounces, photon_last_volume_);
          /* Guiding: a new render starts untrained; an update that is due runs here, before the
           * pass's emission is set (the call's first pass, see above). What it changes is
           * uploaded again. */
          const int guide_version = photon_caustics_pass_.guide_version();
          photon_caustics_pass_.guide_begin_pass(pass, guide_kept_passes);
          if (photon_caustics_pass_.guide_version() != guide_version) {
            emitters_uploaded = false;
          }
          emit = photon_caustics_pass_.emit_params(pass, sample, scene_seed, pass_paths);
        }
        device_pass_waiting = false;
        cached_waiting = false;
        /* A kept map of this pass. */
        const bool kept = path_trace_work->photon_cache_has(emit, pass_paths) &&
                          photon_cache_first_radius(pass, emit);
        if (kept) {
          const int added = path_trace_work->photon_add_cached_map(
              emit,
              pass_paths,
              photon_caustics_pass_radius(pass) * radius_scale,
              final_divider,
              final_divider && coarse_rebuilds < PHOTON_CACHE_REBUILDS_PER_CALL,
              stats);
          num_rebuilt += stats.num_rebuilt;
          coarse_rebuilds += stats.rebuilt_coarse ? 1 : 0;
          if (added == 0) {
            /* No room beside the call's other maps (a grid built again): the next call's. */
            device_pass_waiting = true;
            cached_waiting = true;
            waiting_emit = emit;
            waiting_paths = pass_paths;
            break;
          }
          if (added > 0) {
            photon_last_volume_ = stats.num_volume_pass;
            min_volume_store_probability = min(min_volume_store_probability,
                                               emit.volume_store_probability);
            num_stored += stats.num_stored;
            num_stored_volume += stats.num_volume;
            device_totals.build_time += stats.build_time;
            device_totals.accel_time += stats.accel_time;
            num_cached++;
            num_maps++;
            if (photon_cancel_check_.requested(time_dt(), "kept map")) {
              break;
            }
            continue;
          }
          /* It can't be added (no memory to build its grid again): traced. */
        }
        /* Traced: with Photons / divider^2 paths while the scene is being edited. */
        const int trace_paths = kept ? pass_paths : navigation_paths(pass_paths);
        if (trace_paths != pass_paths) {
          photon_caustics_pass_.set_volume_budget_paths(trace_paths);
          emit = photon_caustics_pass_.emit_params(pass, sample, scene_seed, trace_paths);
        }
        min_volume_store_probability = min(min_volume_store_probability,
                                           photon_caustics_pass_.volume_store_probability());
        const bool cache = photon_caustics_params_.use_cache && !kept && final_divider &&
                           trace_paths == photon_caustics_params_.num_photons &&
                           path_trace_work->photon_cache_wants(pass);
        /* With Radius Mode Auto pass 1 is traced before its radius is known: a placeholder. */
        const bool first_auto = radius_auto && pass == 1;
        KernelPhotonMap map_params = photon_caustics_pass_.map_params(
            first_auto ? 1.0f : photon_caustics_pass_radius(pass) * radius_scale);
        /* Noise Threshold's probe test (M3.STF): the map's weight by its paths (a kept map's is
         * the one it was traced with). */
        map_params.nt_weight = photon_nt_map_weight(trace_paths);
        /* The pass's time slab, for the camera samples that gather from its map, and the seed of
         * its gathers' dither. */
        PhotonCausticsPass::set_map_pass_data(map_params, emit);
        if (!path_trace_work->photon_pass_device(
                emit, !emitters_uploaded, trace_paths, map_params, stats, cache))
        {
          failed = true;
          break;
        }
        emitters_uploaded = true;
        if (stats.cancelled) {
          /* Stopped part way for a cancel: abandoned (the render call ends below). */
          break;
        }
        traced_paths += trace_paths;
        if (first_auto) {
          /* The first radius from this pass's photons, for its map. */
          vector<float3> positions;
          path_trace_work->photon_device_surface_positions(positions);
          photon_caustics_set_first_radius(positions);
          if (cache) {
            photon_cache_positions_ = std::move(positions);
            photon_cache_positions_seed_ = emit.seed;
            photon_cache_positions_valid_ = true;
          }
          path_trace_work->photon_set_device_pending_radius(photon_caustics_pass_radius(pass) *
                                                            radius_scale);
        }
      }
      if (!path_trace_work->photon_build_device_map(stats)) {
        /* No room beside the call's other maps: this pass waits for the next call. */
        failed = (num_maps == 0) || path_trace_work->get_device()->have_error();
        device_pass_waiting = !failed;
        break;
      }
      device_pass_waiting = false;
      /* The whole pass's volume photons, also where it kept only its first paths' (M3.5.GF). */
      photon_last_volume_ = stats.num_volume_pass;
      num_stored += stats.num_stored;
      num_stored_volume += stats.num_volume;
      num_capped += stats.num_capped;
      device_totals.num_dropped += stats.num_dropped;
      device_totals.path_max = max(device_totals.path_max, stats.path_max);
      device_totals.num_retraced += stats.num_retraced;
      device_totals.trace_time += stats.trace_time;
      device_totals.build_time += stats.build_time;
      device_totals.accel_time += stats.accel_time;
      LOG_TRACE << "Caustic photon pass " << pass << " (GPU): " << stats.num_paths
                << " photon paths traced in " << stats.trace_time << " s, " << stats.num_stored
                << " photons stored, grid in " << stats.build_time << " s, " << stats.num_capped
                << " paths at the per-path limit, at most " << stats.path_max
                << " photons per path, the photons of " << stats.paths_kept << " paths kept, "
                << stats.num_retraced
                << " retraces (batches or the whole pass; their time counted)";
      if (stats.num_volume != 0) {
        LOG_TRACE << "Caustic photon pass " << pass << " (GPU): " << stats.num_volume
                  << " of them volume photons (stored with probability "
                  << photon_caustics_pass_.volume_store_probability() << "), beam AS in "
                  << stats.accel_time << " s (part of the grid's time), " << stats.accel_bytes
                  << " bytes";
      }
      if (stats.num_dropped != 0 && !photon_caustics_dropped_logged_) {
        /* The photon memory holds fewer photons than the pass stores: its first paths are kept,
         * their light scaled to the whole pass (PhotonCausticsGPU::trace_pass()). */
        LOG_WARNING
            << "Caustic photons: pass " << pass << " stored "
            << stats.num_stored + stats.num_dropped
            << " photons, more than the GPU's memory for photons holds: the photons of its "
            << "first " << stats.paths_kept << " of " << stats.num_paths
            << " paths are kept, scaled to the pass";
        photon_caustics_dropped_logged_ = true;
      }
      num_maps++;
      if (photon_cancel_check_.requested(time_dt(), "GPU pass end and grid")) {
        break;
      }
    }
    if (failed || render_cancel_.is_requested) {
      break;
    }
    /* The passes traced without round trips, checked once for the call. */
    PhotonPassGPUStats fast_stats;
    const int num_good = path_trace_work->photon_finish_device_maps(fast_stats);
    if (path_trace_work->get_device()->have_error()) {
      break;
    }
    /* finish_maps() waited for the passes traced without round trips: a check, and a cancel
     * abandons the call's maps (not rendered). */
    if (photon_cancel_check_.requested(time_dt(), "passes without round trips")) {
      break;
    }
    if (num_good < num_maps) {
      /* The passes from the first one that needs the synchronous trace on are traced again by the
       * next call (the same photons: a pass's photons depend only on its pass and paths), kept
       * ones added again. */
      num_maps = num_good;
      device_pass_waiting = false;
      cached_waiting = false;
    }
    num_stored += fast_stats.num_stored;
    num_capped += fast_stats.num_capped;
    device_totals.num_fast += fast_stats.num_fast;
    device_totals.path_max = max(device_totals.path_max, fast_stats.path_max);
    device_totals.trace_time += fast_stats.trace_time;
    photon_time += time_dt() - photon_start_time;
    if (num_maps == 0) {
      continue;
    }
    path_trace_work->photon_use_device_maps(
        start_sample + i, photon_footprint_per_radius(), photon_caustics_params_.interactive);
    path_trace_work->render_samples(statistics, start_sample + i, num_maps, sample_offset);
    /* Guiding: the rendered maps' emitted paths and their gathers' credits, counted pass by pass
     * in the call's order (guide_end_pass()). After every call, so the device's credits are zero
     * at each call's start and a new render needs no reset there. */
    path_trace_work->photon_guide_pull_device_maps(photon_caustics_pass_);
    photon_cancel_check_.restart(time_dt());
    num_rendered += num_maps;
    num_calls++;
    i += num_maps;
  }

  /* On the CPU a pass keeps at most the photons the host memory for photons holds. */
  const size_t cpu_photon_budget = map_on_device ?
                                       0 :
                                       photon_cpu_budget(photon_caustics_buffer_.capacity() *
                                                             sizeof(KernelPhoton) +
                                                         photon_caustics_guide_words_.capacity() *
                                                             sizeof(uint) +
                                                         photon_caustics_pass_.memory_size());
  if (!map_on_device) {
    LOG_DEBUG << "Caustic photons: at most " << photon_cpu_max_stored(cpu_photon_budget, false)
              << " photons kept per pass"
              << (photon_caustics_params_.use_guiding ?
                      ", " + std::to_string(photon_cpu_max_stored(cpu_photon_budget, true)) +
                          " in a pass that counts Guiding's emission" :
                      string());
  }
  /* M3.13.T3-D: a work can span the decision or start after it. The GPU keeps its own
   * settings and history. */
  if (!map_on_device && first_pass == 1) {
    photon_split_settings_ = PhotonSplitSettings::from_env();
    if (photon_split_settings_.enabled() && !path_trace_work->supports_photon_split()) {
      LOG_WARNING << "Caustic photons: the one-class split is unavailable in this build";
      photon_split_settings_.mode = PhotonSplitPolicy::OFF;
    }
  }
  const PhotonSplitSettings &split_settings = photon_split_settings_;
  /* The rate log's own writing time so far (M3.13.T3-D run 2d). */
  double split_log_time = 0.0;
  for (int i = 0; !map_on_device && i < num_samples; i++) {
    /* Only an instant cancel stops here, as in the work's own sample loop: after the user's Esc
     * the scheduled samples finish, since the scheduler has already counted them. */
    if (photon_cancel_check_.requested(time_dt(), "pass start") ||
        path_trace_work->get_device()->have_error())
    {
      break;
    }
    const int sample = start_sample + i;
    const int pass = sample - sample_offset + 1;
    const bool use_split = photon_split_history_.active(pass, split_settings);

    const double photon_start_time = time_dt();
    const int pass_paths = photon_pass_paths(pass);
    save_pass_budget(pass);
    photon_caustics_pass_.update_volume_budget(
        pass, pass_paths, max_volume_bounces, photon_last_volume_);
    /* Guiding (M3.7.T3): a new render starts untrained; an update that is due runs here, before
     * the pass's emission is set. */
    photon_caustics_pass_.guide_begin_pass(pass, guide_kept_passes);
    KernelPhotonEmit emit = photon_caustics_pass_.emit_params(
        pass, sample, scene_seed, pass_paths);
    /* Its grids may be built again and kept below. */
    PhotonCPUCachedMap *kept = const_cast<PhotonCPUCachedMap *>(
        photon_cpu_cache_find(emit, pass_paths));
    if (kept != nullptr && photon_cache_first_radius(pass, emit)) {
      /* A kept map: as it is up to the radius its grids were built for, else built again from its
       * photons (the same photons, in another order within a slot than a pass traced now). At the
       * final divider the grids built again are kept, also those far too coarse for the radius
       * (PHOTON_CACHE_HEADROOM, PHOTON_CACHE_COARSE). */
      const float radius = photon_caustics_pass_radius(pass) * radius_scale;
      const bool coarse = final_divider && coarse_rebuilds < PHOTON_CACHE_REBUILDS_PER_CALL &&
                          radius * PHOTON_CACHE_COARSE < kept->radius;
      if (final_divider && (radius > kept->radius || coarse)) {
        const float built = coarse ? radius : radius * PHOTON_CACHE_HEADROOM;
        photon_caustics_buffer_.clear();
        photon_caustics_buffer_.insert(
            photon_caustics_buffer_.end(), kept->map.photons.begin(), kept->map.photons.end());
        photon_caustics_buffer_.insert(photon_caustics_buffer_.end(),
                                       kept->map.volume_photons.begin(),
                                       kept->map.volume_photons.end());
        photon_caustics_pass_.build(photon_caustics_buffer_, built, kept->intensity_scale);
        photon_caustics_pass_.copy_map(kept->map);
        LOG_TRACE << "Caustic photons: pass " << pass << "'s kept grids built again for radius "
                  << built << " (" << (coarse ? "too coarse, " : "") << "was " << kept->radius
                  << ", gathers " << radius << ")";
        kept->radius = built;
        num_rebuilt++;
        coarse_rebuilds += coarse ? 1 : 0;
      }
      if (radius <= kept->radius) {
        photon_cpu_cache_map_ = kept->map.map;
        /* Noise Threshold's probe test (M3.STF): the map's weight by its paths. */
        photon_cpu_cache_map_.nt_weight = photon_nt_map_weight(pass_paths);
        PhotonCausticsPass::set_map_pass_data(photon_cpu_cache_map_, emit);
        /* A kept map's emission isn't counted: no credits from its gathers. */
        photon_caustics_pass_.guide_set_map(photon_cpu_cache_map_, false);
        PhotonCausticsPass::set_map_gather_radius(photon_cpu_cache_map_, radius);
        PhotonCausticsPass::set_map_footprint_radius(photon_cpu_cache_map_,
                                                     photon_footprint_per_radius());
        path_trace_work->set_photon_map(&photon_cpu_cache_map_);
        PhotonCausticsPass::log_gather_cap(photon_cpu_cache_map_,
                                           photon_caustics_params_.interactive);
      }
      else {
        photon_caustics_buffer_.clear();
        photon_caustics_buffer_.insert(
            photon_caustics_buffer_.end(), kept->map.photons.begin(), kept->map.photons.end());
        photon_caustics_buffer_.insert(photon_caustics_buffer_.end(),
                                       kept->map.volume_photons.begin(),
                                       kept->map.volume_photons.end());
        photon_caustics_pass_.build(photon_caustics_buffer_, radius, kept->intensity_scale);
        photon_caustics_pass_.set_footprint_radius(photon_footprint_per_radius());
        photon_caustics_pass_.set_nt_weight(photon_nt_map_weight(pass_paths));
        photon_caustics_pass_.set_pass_data(emit);
        photon_caustics_pass_.guide_set_pass_map(false);
        path_trace_work->set_photon_map(photon_caustics_pass_.kernel_map());
        PhotonCausticsPass::log_gather_cap(*photon_caustics_pass_.kernel_map(),
                                           photon_caustics_params_.interactive);
      }
      photon_last_volume_ = kept->num_volume;
      if (use_split) {
        /* M3.13.T3-D run 2e: the kept map's sums, from the trace that made it. */
        photon_split_history_.set_pass(pass, kept->split_sums, split_settings);
      }
      min_volume_store_probability = min(min_volume_store_probability,
                                         emit.volume_store_probability);
      num_stored += kept->map.photons.size() + kept->map.volume_photons.size();
      num_stored_volume += kept->map.volume_photons.size();
      num_cached++;
      photon_time += time_dt() - photon_start_time;
      /* The kept map's grids built again: a check (a cancel abandons the pass, not rendered). */
      if (photon_cancel_check_.requested(time_dt(), "kept map")) {
        break;
      }
      path_trace_work->photon_set_caustic_marking(count_pixels && pass <= mark_last_pass);
      path_trace_work->render_samples(statistics, sample, 1, sample_offset);
      photon_cancel_check_.restart(time_dt());
      num_rendered++;
      continue;
    }
    /* Traced: with Photons / divider^2 paths while the scene is being edited. */
    const int trace_paths = navigation_paths(pass_paths);
    if (trace_paths != pass_paths) {
      photon_caustics_pass_.set_volume_budget_paths(trace_paths);
      emit = photon_caustics_pass_.emit_params(pass, sample, scene_seed, trace_paths);
    }
    min_volume_store_probability = min(min_volume_store_probability,
                                       photon_caustics_pass_.volume_store_probability());
    const bool cache = photon_caustics_params_.use_cache && final_divider &&
                       trace_paths == photon_caustics_params_.num_photons &&
                       photon_cpu_cache_wants(pass);
    photon_caustics_buffer_.clear();
    /* Guiding: the photons' words, while the pass's emission is counted; no memory otherwise. */
    vector<uint> *guide_words = nullptr;
    if (emit.guide_num_emitters > 0) {
      photon_caustics_guide_words_.clear();
      guide_words = &photon_caustics_guide_words_;
    }
    else if (photon_caustics_guide_words_.capacity() != 0) {
      photon_caustics_guide_words_ = vector<uint>();
    }
    const size_t max_cpu_photons = photon_cpu_max_stored(cpu_photon_budget,
                                                         guide_words != nullptr);
    /* Paths that ended with light left to store, having stored as many photons as one path can. */
    int num_capped_pass = 0;
    int paths_kept = trace_paths;
    /* The split's pass: its parents' photons come first in the buffer, its children's after. */
    PhotonSplitPassLog split_log;
    if (use_split && split_settings.plan_cross_pass) {
      split_log.plan_q = photon_split_history_.plan_q(pass);
    }
    if (emit.num_lights > 0) {
      if (use_split) {
        num_capped_pass = path_trace_work->trace_photons_split(emit,
                                                               trace_paths,
                                                               max_cpu_photons,
                                                               photon_caustics_buffer_,
                                                               guide_words,
                                                               paths_kept,
                                                               split_settings,
                                                               split_log);
      }
      else {
        num_capped_pass = path_trace_work->trace_photons(
            emit, trace_paths, max_cpu_photons, photon_caustics_buffer_, guide_words, paths_kept);
      }
    }
    /* M3.13.T3-D run 2d: the host work between the trace and the grid, in the rate log. */
    const double split_host_start = time_dt();
    const size_t num_parent_photons = (use_split && emit.num_lights > 0) ?
                                          split_log.num_parent_records :
                                          photon_caustics_buffer_.size();
    if (photon_cancel_check_.requested(time_dt(), "CPU trace end")) {
      /* The photon trace stopped part way: no grid and no sample for this pass, nothing of it
       * counted. */
      break;
    }
    if (use_split) {
      /* M3.13.T3-D run 2e: the pass's sums, for the cross-pass plan of the passes after it. */
      if (split_log.num_mismatch) {
        photon_split_history_.warn_mismatch();
        if (split_settings.verify) {
          device_->set_error("Caustic photons: split prefix mismatch");
          break;
        }
      }
      photon_split_history_.set_pass(pass, split_log.sums(), split_settings);
    }
    if (emit.num_lights > 0) {
      traced_paths += trace_paths;
    }
    if (radius_auto && pass == 1) {
      /* The first radius from this pass's photons. */
      vector<float3> positions;
      if (num_parent_photons < photon_caustics_buffer_.size()) {
        /* M3.13.T3-D: from the parents' photons, as without the split. */
        const vector<KernelPhoton> parents(photon_caustics_buffer_.begin(),
                                           photon_caustics_buffer_.begin() + num_parent_photons);
        photon_caustics_first_surface_positions(parents, positions);
      }
      else {
        photon_caustics_first_surface_positions(photon_caustics_buffer_, positions);
      }
      photon_caustics_set_first_radius(positions);
      if (cache) {
        photon_cache_positions_ = std::move(positions);
        photon_cache_positions_seed_ = emit.seed;
        photon_cache_positions_valid_ = true;
      }
    }
    float intensity_scale = 1.0f;
    if (emit.num_lights > 0 && paths_kept < trace_paths) {
      /* The host memory for photons holds fewer than the pass stores: the photons of its first
       * paths are kept, their light scaled to the whole pass, as on the GPU
       * (PhotonCausticsGPU::trace_pass()). */
      intensity_scale = (paths_kept > 0) ? float(trace_paths) / float(paths_kept) : 0.0f;
      if (!photon_caustics_dropped_logged_) {
        LOG_WARNING << "Caustic photons: pass " << pass << " stores more than the "
                    << max_cpu_photons
                    << " photons the host memory for photons holds: the photons of its first "
                    << paths_kept << " of " << trace_paths
                    << " paths are kept, scaled to the pass";
        photon_caustics_dropped_logged_ = true;
      }
    }
    num_stored += photon_caustics_buffer_.size();
    num_capped += num_capped_pass;
    /* Guiding: the pass's emission was counted (not that of a pass that may be kept). */
    if (guide_words != nullptr) {
      /* M3.13.T3-D: with the split, its parents' photons (the children aren't paths). */
      photon_caustics_pass_.guide_end_pass((emit.num_lights > 0) ? paths_kept : 0,
                                           num_parent_photons);
    }
    LOG_TRACE << "Caustic photon pass " << pass << ": "
              << ((emit.num_lights > 0) ? trace_paths : 0) << " photon paths traced, "
              << photon_caustics_buffer_.size() << " photons stored, " << num_capped_pass
              << " paths ended with light left to store at the limit of "
              << PHOTON_MAX_STORED_PER_PATH << " stored surface photons or "
              << PHOTON_MAX_VOLUME_STORED_PER_PATH << " stored volume photons per path";
    /* CYCLES_PHOTON_DUMP=PREFIX writes each pass's photons to PREFIX_pass{k}.bin (raw KernelPhoton
     * records, 60 bytes each, in path order), for comparing photons between devices
     * (PhotonCausticsGPU writes the GPU's the same way). */
    if (const char *dump_prefix = getenv("CYCLES_PHOTON_DUMP")) {
      const string filename = string_printf("%s_pass%d.bin", dump_prefix, pass);
      if (FILE *f = fopen(filename.c_str(), "wb")) {
        fwrite(photon_caustics_buffer_.data(),
               sizeof(KernelPhoton),
               photon_caustics_buffer_.size(),
               f);
        fclose(f);
      }
    }
    split_log.time_host = time_dt() - split_host_start;
    const double split_build_start = time_dt();
    const float radius = photon_caustics_pass_radius(pass) * radius_scale;
    photon_caustics_pass_.build(photon_caustics_buffer_, radius, intensity_scale, guide_words);
    photon_caustics_pass_.set_footprint_radius(photon_footprint_per_radius());
    /* Noise Threshold's probe test (M3.STF): the map's weight by its traced paths. */
    photon_caustics_pass_.set_nt_weight(photon_nt_map_weight(trace_paths));
    /* The pass's time slab, for the camera samples that gather from its map, and the seed of its
     * gathers' dither. */
    photon_caustics_pass_.set_pass_data(emit);
    photon_caustics_pass_.guide_set_pass_map(true);
    path_trace_work->set_photon_map(photon_caustics_pass_.kernel_map());
    PhotonCausticsPass::log_gather_cap(*photon_caustics_pass_.kernel_map(),
                                       photon_caustics_params_.interactive);
    /* The whole pass's volume photons, also where the host memory kept only its first paths'
     * (M3.5.GF, gate review B-m2). */
    photon_last_volume_ = photon_pass_volume_count(
        photon_caustics_pass_.kernel_map()->num_volume_photons, trace_paths, paths_kept);
    num_stored_volume += photon_caustics_pass_.kernel_map()->num_volume_photons;
    if (photon_last_volume_ != 0) {
      LOG_TRACE << "Caustic photon pass " << pass << ": " << photon_last_volume_
                << " of them volume photons (stored with probability "
                << emit.volume_store_probability << ")";
    }
    if (cache) {
      photon_cpu_cache_store(emit, trace_paths, radius, intensity_scale);
    }
    split_log.time_build = time_dt() - split_build_start;
    if (use_split && emit.num_lights > 0) {
      LOG_DEBUG << "Caustic photon pass " << pass << ": the split's " << split_log.num_events
                << " events, " << split_log.num_split << " split, " << split_log.num_too_heavy
                << " too heavy, " << split_log.num_budget_cut << " beyond the budget of "
                << split_log.budget << "; " << split_log.num_children << " children with "
                << split_log.num_child_records << " photons; " << split_log.num_mismatch
                << " prefix mismatches"
                << (split_settings.verify ? ", " + std::to_string(split_log.num_verify_differ) +
                                                " of " + std::to_string(split_log.num_verify) +
                                                " replays differ" :
                                            string());
      /* After the grid (M3.13.T3-D run 2d), so that its row holds the build's time. */
      split_log.time_log_before = split_log_time;
      const double split_log_start = time_dt();
      photon_split_write_log(split_settings.log_prefix, split_log);
      split_log_time += time_dt() - split_log_start;
    }
    photon_time += time_dt() - photon_start_time;
    /* The grid's build: a check (a cancel abandons the pass, not rendered; a map kept above is a
     * whole pass, as good as tracing it again). */
    if (photon_cancel_check_.requested(time_dt(), "CPU grid build")) {
      break;
    }

    path_trace_work->photon_set_caustic_marking(count_pixels && pass <= mark_last_pass);
    path_trace_work->render_samples(statistics, sample, 1, sample_offset);
    photon_cancel_check_.restart(time_dt());
    num_rendered++;
  }
  /* Passes set up but not rendered (a cancel): the volume budget as after the last rendered pass
   * (photon_last_volume_ and PhotonCausticsPass's state), so they count nowhere. */
  if (size_t(num_rendered) < pass_budget_states.size() && pass_budget_states[num_rendered].saved) {
    photon_last_volume_ = pass_budget_states[num_rendered].last_volume;
    photon_caustics_pass_.set_volume_budget_state(pass_budget_states[num_rendered].budget);
  }
  path_trace_work->photon_set_cancel_check(nullptr);
  if (photon_cancel_check_.num_checks > 0) {
    LOG_INFO << "Caustic photons: longest span without a cancel check "
             << string_printf("%.1f", 1000.0 * photon_cancel_check_.longest) << " ms ("
             << photon_cancel_check_.longest_what << ") in the photon passes ("
             << photon_cancel_check_.num_checks << " checks)";
  }
  path_trace_work->set_photon_map(nullptr);
  if (count_pixels) {
    path_trace_work->photon_set_caustic_marking(false);
    /* The caustic pixels. */
    uint64_t marked = 0;
    if (num_rendered > 0 && path_trace_work->photon_count_caustic_pixels(marked)) {
      photon_budget_count(first_pass, num_rendered, marked);
    }
  }
  /* For the adaptive filter after this work (photon_budget_filtered()). */
  photon_budget_last_pass_ = (num_rendered > 0) ? first_pass + num_rendered - 1 : 0;
  if (num_rendered > 0) {
    const int last_pass = first_pass + num_rendered - 1;
    work_paths = photon_cumulative_paths(last_pass) -
                 ((first_pass > 1) ? photon_cumulative_paths(first_pass - 1) : 0);
  }
  if (map_on_device) {
    path_trace_work->photon_clear_device_map();
    LOG_INFO << "Caustic photons (GPU): " << device_totals.trace_time << " s tracing, "
             << device_totals.build_time << " s building grids (of it " << device_totals.accel_time
             << " s the beam's acceleration structures), at most " << device_totals.path_max
             << " photons per path, " << device_totals.num_retraced
             << " batches or passes traced again, " << device_totals.num_dropped
             << " photons beyond the photon memory, " << device_totals.num_fast
             << " passes traced without round trips; " << num_calls
             << " render calls, maps per call: "
             << (num_calls ? double(num_rendered) / double(num_calls) : 0.0) << "; photon memory "
             << string_human_readable_size(path_trace_work->photon_device_memory());
    /* Exact, for the memory stage's toggle row (M3.7.T3F): none left once Guiding is off. */
    LOG_DEBUG << "Caustic photons (GPU): of the photon memory, Guiding's arrays hold "
              << path_trace_work->photon_guide_device_memory() << " bytes";
  }

  const double work_time = time_dt() - start_time;
  work_balance_infos_[0].time_spent += work_time;
  work_balance_infos_[0].occupancy = statistics.occupancy;

  LOG_INFO << "Caustic photons: " << num_rendered << " passes, " << work_paths
           << " photon paths (Photons " << num_paths << "; "
           << photon_cumulative_paths(first_pass + max(num_rendered, 1) - 1)
           << " since the first pass), " << (num_rendered ? num_stored / num_rendered : 0)
           << " photons stored per pass, " << photon_time << " of " << work_time
           << " seconds spent on photons; " << num_cached << " passes from the map cache, "
           << traced_paths << " photon paths traced, resolution divider " << divider << "; "
           << num_rebuilt << " kept grids built again and kept, " << coarse_rebuilds
           << " of them too coarse";
  if (photon_caustics_params_.use_volume) {
    LOG_INFO << "Caustic photons: of these, "
             << (num_rendered ? num_stored_volume / num_rendered : 0)
             << " volume photons stored per pass, with probability down to "
             << min_volume_store_probability;
  }
  if (num_capped != 0) {
    /* What such a path would have stored further on is missing from the render. */
    LOG_INFO << "Caustic photons: " << num_capped
             << " photon paths ended with light left to store at the limit of "
             << PHOTON_MAX_STORED_PER_PATH << " stored surface photons or "
             << PHOTON_MAX_VOLUME_STORED_PER_PATH << " stored volume photons per path";
  }

  /* A device photon work renders its samples in render calls of at most max_device_maps()
   * samples, so the occupancy measured in them is tiny whatever the work's size, and the
   * scheduler would grow the next work by 0.7 / occupancy and predict its time divided by that
   * factor, while the photon passes keep their cost per sample however many samples a work has.
   * So report full occupancy, as the CPU does (PathTraceWorkCPU): works are then sized by the
   * measured time per sample, photons included, for Time Limit and the update interval. */
  render_scheduler_.report_path_trace_occupancy(render_work,
                                                map_on_device ? 1.0f : statistics.occupancy);
  render_scheduler_.report_path_trace_time(render_work, work_time, is_cancel_requested());
}

CCL_NAMESPACE_END
