/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "integrator/photon_caustics_gpu.h"

#include "device/device.h"
#include "device/queue.h"

#include "util/log.h"
#include "util/string.h"
#include "util/time.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

CCL_NAMESPACE_BEGIN

/* Most and fewest photon paths in one batch. Batches are as large as the integrator states the
 * trace uses as scratch, up to the most whose keys fit 32 bits; one with too little memory for its
 * output halves, down to the fewest, whose output the batch memory always holds. */
#define PHOTON_GPU_MAX_BATCH_PATHS (1 << 24)
#define PHOTON_GPU_MIN_BATCH_PATHS 1024
static_assert(PHOTON_GPU_MAX_BATCH_PATHS <= PHOTON_GPU_MAX_BATCH_KEY_PATHS,
              "batch keys must fit 32 bits");
/* Most photons one pass keeps. Counts, offsets and slot starts are unsigned 32-bit and kernel
 * sizes signed 32-bit; at about 90 bytes per photon at the grid build's peak even a 96 GB card
 * holds about 10^9, so this guards the types more than it limits. */
#define PHOTON_GPU_MAX_STORED ((size_t(1) << 31) - 65536)
/* Most slots of the grid's table: its mask and the scan of its counts stay within 32 bits. */
#define PHOTON_GPU_MAX_TABLE (size_t(1) << 30)
/* Threads per block and tile sizes of the photon kernels (kernel/device/cuda/kernel_photon.cu). */
#define PHOTON_GPU_BLOCK_SIZE 256
#define PHOTON_GPU_SCAN_TILE (PHOTON_GPU_BLOCK_SIZE * 8)
#define PHOTON_GPU_SORT_TILE (PHOTON_GPU_BLOCK_SIZE * 16)
#define PHOTON_GPU_SORT_RADIX 256
/* Passes traced without host round trips (trace_pass_fast()): at most this many paths in one
 * group's batch (the memory of the paths' photon counts and offsets, claimed once). A pass of more
 * paths costs far more than a round trip. */
#define PHOTON_GPU_FAST_MAX_PATHS (1 << 20)
static_assert(PHOTON_GPU_FAST_MAX_PATHS <= PHOTON_GPU_SORT_CHUNK,
              "a group of passes is one chunk of the path order (sort_batch_paths())");
/* The sorted megakernel's order and keys (alloc_path_sort()) take at most this share of the photon
 * budget; a smaller budget traces in index order (M3.6.T3F item 7). The order is at most 76 MB (64
 * for the largest batch's 2^24 paths, 12 for a chunk's keys and second buffers), the room of 0.8M
 * photons at 96 bytes each. Under a sixteenth of the budget a pass that outgrows its arrays keeps
 * at most 6% fewer paths than index order would, for a trace 1.3 to 2 times faster; an idle card
 * of 8 GB or more keeps the order at every path count (its budget is 1.7 GB or more), and a card
 * with most of its memory held, or a small CYCLES_PHOTON_GPU_MEMORY, keeps every photon that
 * index order kept before the sort existed. */
#define PHOTON_GPU_SORT_BUDGET_SHARE 16
/* The sorted megakernel (sort_batch_paths()): batches of fewer paths are traced in index order. */
#define PHOTON_GPU_SORT_MIN_PATHS 1024
/* CYCLES_PHOTON_SORT (a debug setting, and the speed stage's control): 0 traces every batch in
 * index order; 1, 2 or 3 gives every emitter that key layout (PhotonSortLayout). Unset: the paths
 * are ordered, each emitter by its own layout (photon_sort_emitter_narrow()). Returns -1 for
 * off, else the layout to force (0: per emitter). */
static int photon_gpu_sort_setting()
{
  static const int setting = []() {
    const char *value = getenv("CYCLES_PHOTON_SORT");
    if (value == nullptr) {
      return 0;
    }
    const int layout = atoi(value);
    return (layout >= PHOTON_SORT_DIRECTION && layout <= PHOTON_SORT_BALANCED) ? layout : -1;
  }();
  return setting;
}
/* An area lamp with a spread under this many degrees takes the position key of the sorted
 * megakernel (photon_sort_emitter_layout(); KernelPhotonBatch::sort_narrow_tan).
 * CYCLES_PHOTON_SORT_NARROW_DEG sets another (a debug setting, for the layout sweep). */
#define PHOTON_GPU_SORT_NARROW_DEG 1.5f
static float photon_gpu_sort_narrow_tan()
{
  static const float narrow_tan = []() {
    const char *value = getenv("CYCLES_PHOTON_SORT_NARROW_DEG");
    const float degrees = value ? float(atof(value)) : PHOTON_GPU_SORT_NARROW_DEG;
    return tanf(0.5f * clamp(degrees, 0.0f, 179.0f) * (M_PI_F / 180.0f));
  }();
  return narrow_tan;
}
/* Times a batch is traced again after its shaders missed the image cache, before the pass goes on
 * with what it has. */
#define PHOTON_GPU_MAX_CACHE_RETRIES 4
/* Most photon maps, so passes, in one render call: by default, and with CYCLES_PHOTON_GPU_PASSES
 * (a debug setting for tests, at most PHOTON_GPU_MAX_MAPS_LIMIT). */
#define PHOTON_GPU_MAX_MAPS 16
#define PHOTON_GPU_MAX_MAPS_LIMIT 64
/* The map memory takes at most a share (1 / share) of the photon memory's budget, and at least
 * one pass's map: PHOTON_GPU_MAP_RESERVE_SHARE in the reservation, before the integrator states
 * are sized from the memory left (so they stay as many as before), and PHOTON_GPU_MAP_BUDGET_SHARE
 * when it grows for passes that store more than the reservation's estimate (the debug setting
 * CYCLES_PHOTON_GPU_MAP_SHARE sets this one). A render call's samples are its maps, and every
 * call drains the integrator's wavefront: with automatic aiming a pass at 10M paths stores 2-3M
 * photons, and an eighth of the budget held 2 maps, 8 calls for 16 samples, about 1.3 ms per
 * sample more camera time than 2 calls (M3.T8F). Half the budget holds 8 such maps; at 1M paths
 * the maps are small and their number is capped (PHOTON_GPU_MAX_MAPS). */
#define PHOTON_GPU_MAP_RESERVE_SHARE 8
#define PHOTON_GPU_MAP_BUDGET_SHARE 2
/* The viewport's map cache takes at most this share of the budget for its maps. */
#define PHOTON_GPU_CACHE_BUDGET_SHARE 8
/* After the pass arrays grow, the first launch traces at most this many paths and the free memory
 * is checked after it (trace_batch(), M3.5.T0F-B): where the memory is short, that launch is the
 * only one that can be slow. */
#define PHOTON_GPU_SETTLE_PATHS (1 << 20)
/* A drop of the free memory beyond what was taken counts as hidden memory from this size on. */
#define PHOTON_GPU_HIDDEN_MIN (size_t(64) << 20)
/* Most growths of the pass arrays in one pass (each one shrinks back where the memory is short). */
#define PHOTON_GPU_MAX_GROWTHS 3
/* Most retraces of one pass with fewer paths so that its volume photons' beam fits (build_map(),
 * M3.5.T0F-C); beyond them its volume light is left out (logged). */
#define PHOTON_GPU_BEAM_RETRACES 3
/* The margin on the volume photons' share once the memory limits the pass arrays (M3.8.G1 run 8):
 * a pass that fills its arrays stores volume photons by its own share, which the growth estimated
 * from its first photons (0.22% low at most in M3.8.G1's world fog, 0.015% spread between passes).
 * 1/64 covers that 7x over at ~0.4% of the arrays; the beam's retrace keeps the volume photons that
 * fit less the same margin, so a small miss costs what it misses rather than a tenth of the pass. */
#define PHOTON_GPU_VOLUME_MARGIN (1.0 / 64.0)
/* Records per chunk of Radius Mode Auto's read of pass 1's photons (pending_surface_positions()). */
#define PHOTON_GPU_AUTO_RADIUS_CHUNK 65536

static int divide_up_int(const size_t a, const size_t b)
{
  return int((a + b - 1) / b);
}

/* Smallest power of two table at least twice the photons, as the CPU's grid
 * (photon_caustics_grid_build()). */
static size_t photon_grid_table_size(const size_t num_photons)
{
  size_t table_size = 1024;
  while (table_size < 2 * num_photons && table_size < PHOTON_GPU_MAX_TABLE) {
    table_size *= 2;
  }
  return table_size;
}

/* CYCLES_PHOTON_GUIDE_LOG=1 (M3.7.VF): a line per counted pass with its photons and grid table, on
 * stdout beside Guiding's update lines; the guiding stage's table check reads them. The pass's paths
 * and the measuring pass's photons and paths (table_stored_, table_paths_) follow (M3.8.G1 F4), so
 * the check recomputes the rule's table (counted_table_size()) from each line alone. */
static void photon_guide_log_table(const int pass,
                                   const size_t num_photons,
                                   const size_t table_size,
                                   const int num_paths,
                                   const size_t table_stored,
                                   const int table_paths)
{
  static const bool log = []() {
    const char *value = getenv("CYCLES_PHOTON_GUIDE_LOG");
    return value != nullptr && atof(value) != 0.0;
  }();
  if (log) {
    printf("PHOTON_GUIDE table: pass %d photons %zu table %zu load %.4f paths %d stored_m %zu "
           "paths_m %d\n",
           pass,
           num_photons,
           table_size,
           (table_size > 0) ? double(num_photons) / double(table_size) : 0.0,
           num_paths,
           table_stored,
           table_paths);
  }
}

/* CYCLES_PHOTON_GPU_TABLE_RATIO=K (M3.8.G1 U, test only): the measuring pass's photons taken K times,
 * so every counted pass's table (counted_table_size()) is sized for K times the photons a path it
 * has. The memory stage's part u uses it to reach build_map()'s retrace with a rule's table larger
 * than the pass's own, which no natural render reached. Unset or 1: inert. Read on the first
 * measured pass, so only while photons render. */
static double photon_gpu_table_ratio()
{
  static const double ratio = []() {
    const char *value = getenv("CYCLES_PHOTON_GPU_TABLE_RATIO");
    const double k = (value != nullptr) ? atof(value) : 1.0;
    if (!(k > 0.0) || k == 1.0) {
      return 1.0;
    }
    LOG_INFO << "Caustic photons (GPU): CYCLES_PHOTON_GPU_TABLE_RATIO=" << k
             << ": counted passes' grid tables sized for " << k
             << "x the measuring pass's photons a path (test only)";
    return k;
  }();
  return ratio;
}

static int photon_bits_for(const size_t num_values)
{
  int bits = 1;
  while (bits < 32 && (size_t(1) << bits) < num_values) {
    bits++;
  }
  return bits;
}

PhotonCausticsGPU::PhotonCausticsGPU(Device *device,
                                     DeviceQueue *queue,
                                     const bool launch_room_needed)
    : device_(device),
      queue_(queue),
      split_settings_(PhotonSplitSettings::from_env(device)),
      split_(device, "photon_split", MEM_READ_ONLY, MEM_FLAG_NO_HOST_FALLBACK),
      split_events_(device, "photon_split_events", MEM_READ_WRITE),
      split_children_(device, "photon_split_children", MEM_READ_WRITE),
      split_left_(device, "photon_split_left", MEM_READ_WRITE),
      split_sort_(device, "photon_split_sort"),
      emit_(device, "photon_emit", MEM_READ_ONLY),
      light_ids_(device, "photon_light_ids", MEM_READ_ONLY),
      light_cdf_(device, "photon_light_cdf", MEM_READ_ONLY),
      light_aim_probability_(device, "photon_light_aim_probability", MEM_READ_ONLY),
      light_volume_init_(device, "photon_light_volume_init", MEM_READ_ONLY),
      volume_keys_(device, "photon_volume_keys", MEM_READ_ONLY),
      volume_coeffs_(device, "photon_volume_coeffs"),
      auto_radius_records_(device, "photon_auto_radius", MEM_READ_WRITE),
      mesh_emitters_(device, "photon_mesh_emitters", MEM_READ_ONLY),
      mesh_prims_(device, "photon_mesh_prims", MEM_READ_ONLY),
      mesh_cdf_(device, "photon_mesh_cdf", MEM_READ_ONLY),
      guide_slot_(device, "photon_guide_slot", MEM_READ_ONLY),
      guide_trained_(device, "photon_guide_trained", MEM_READ_ONLY),
      guide_weight_(device, "photon_guide_weight", MEM_READ_ONLY),
      guide_tables_(device, "photon_guide_tables", MEM_READ_ONLY),
      path_words_(device, "photon_guide_path_words"),
      pass_words_(device, "photon_guide_pass_words"),
      map_words_(device, "photon_guide_map_words"),
      guide_credit_(device, "photon_guide_credit", MEM_READ_WRITE),
      guide_share_(device, "photon_guide_share", MEM_READ_WRITE),
      guide_emitted_(device, "photon_guide_emitted", MEM_READ_WRITE),
      guide_emitted_sync_(device, "photon_guide_emitted_sync", MEM_READ_WRITE),
      batch_(device, "photon_batch", MEM_READ_ONLY),
      counters_(device, "photon_counters", MEM_READ_WRITE, MEM_FLAG_NO_HOST_FALLBACK),
      batch_photons_(device, "photon_batch_photons"),
      batch_keys_(device, "photon_batch_keys", MEM_READ_WRITE, MEM_FLAG_NO_HOST_FALLBACK),
      batch_keys_b_(device, "photon_batch_keys_b"),
      batch_order_(device, "photon_batch_order"),
      batch_order_b_(device, "photon_batch_order_b"),
      pass_photons_(device, "photon_pass"),
      keys_(device, "photon_keys"),
      keys_b_(device, "photon_keys_b"),
      values_(device, "photon_values"),
      values_b_(device, "photon_values_b"),
      map_photons_(device, "photon_map_photons"),
      map_cells_(device, "photon_map_cells"),
      map_volume_photons_(device, "photon_map_volume_photons"),
      map_volume_accel_(device, "photon_map_volume_accel"),
      volume_aabbs_(device, "photon_volume_aabbs"),
      volume_accel_temp_(device, "photon_volume_accel_temp"),
      volume_accel_chunk_(device, "photon_volume_accel_chunk"),
      volume_compacted_size_(device, "photon_volume_compacted_size", MEM_READ_WRITE),
      volume_instances_(device, "photon_volume_instances", MEM_READ_ONLY),
      check_(device, "photon_beam_check", MEM_READ_ONLY),
      check_segments_(device, "photon_beam_check_segments", MEM_READ_ONLY),
      check_results_(device, "photon_beam_check_results", MEM_READ_WRITE),
      check_brute_(device, "photon_beam_check_brute", MEM_READ_WRITE),
      check_bounds_(device, "photon_beam_check_bounds", MEM_READ_WRITE),
      volume_count_(device, "photon_volume_count", MEM_READ_WRITE),
      volume_bounds_(device, "photon_volume_bounds", MEM_READ_WRITE),
      bounds_partials_(device, "photon_bounds_partials"),
      histogram_(device, "photon_histogram"),
      maps_(device, "photon_maps", MEM_READ_ONLY),
      maps_table_(device, "photon_maps_table", MEM_READ_ONLY),
      launch_room_(device, "photon_launch_room"),
      path_counts_(device, "photon_path_counts"),
      path_offsets_(device, "photon_path_offsets"),
      path_perm_(device, "photon_path_perm"),
      path_sort_keys_(device, "photon_path_sort_keys"),
      path_sort_keys_b_(device, "photon_path_sort_keys_b"),
      path_sort_order_b_(device, "photon_path_sort_order_b"),
      call_counters_(device, "photon_call_counters", MEM_READ_WRITE),
      group_emits_(device, "photon_group_emits", MEM_READ_ONLY),
      caustic_pixels_(device, "photon_caustic_pixels", false),
      caustic_pixel_counts_(device, "photon_caustic_pixel_counts", MEM_READ_WRITE),
      cache_photons_(device, "photon_cache_photons"),
      cache_cells_(device, "photon_cache_cells"),
      cache_volume_photons_(device, "photon_cache_volume_photons"),
      cache_accel_(device, "photon_cache_accel")
{
  launch_room_needed_ = launch_room_needed;
  counters_.alloc(PHOTON_GPU_COUNTER_NUM);
  /* A counter block per map, then per group of passes traced in one batch (flush_group()). */
  call_counters_.alloc(size_t(2 * PHOTON_GPU_MAX_MAPS_LIMIT) * PHOTON_GPU_COUNTER_NUM);
  group_emits_.alloc(PHOTON_GPU_MAX_MAPS_LIMIT);
  queue_->zero_to_device(call_counters_);
  batch_.alloc(1);
  maps_.alloc(PHOTON_GPU_MAX_MAPS_LIMIT);
  maps_table_.alloc(1);
  emit_.alloc(1);
  volume_count_.alloc(1);
  volume_bounds_.alloc(6);
  /* Device memory now: the batch's pointers to them go to the device before the first trace. */
  queue_->zero_to_device(counters_);
  queue_->zero_to_device(batch_);
  queue_->zero_to_device(volume_count_);
  queue_->zero_to_device(volume_bounds_);
  /* Debug: a budget for the photon memory in MB, as on a smaller card (device_has_memory()). */
  if (const char *budget = getenv("CYCLES_PHOTON_GPU_MEMORY")) {
    memory_budget_ = size_t(std::max(atoll(budget), 1LL)) << 20;
    LOG_INFO << "Caustic photons (GPU): photon memory budget "
             << string_human_readable_size(memory_budget_) << " (CYCLES_PHOTON_GPU_MEMORY)";
  }
  /* Debug: the beam's compaction ratio before the first build, as an earlier scene of the session
   * would leave it (a test of a build that outgrows its room, build_map()). */
  if (const char *ratio = getenv("CYCLES_PHOTON_BEAM_COMPACT_RATIO")) {
    beam_compact_ratio_ = std::clamp(atof(ratio), 0.01, 1.0);
  }
}

PhotonCausticsGPU::~PhotonCausticsGPU()
{
  /* The launch parameters set once (trace_pass(), use_maps()) point into this object's memory. */
  device_ptr d_null = 0;
  if (trace_pointers_set_) {
    device_->const_copy_to("photon_emit", &d_null, sizeof(d_null));
    device_->const_copy_to("photon_batch", &d_null, sizeof(d_null));
  }
  if (map_pointer_set_) {
    device_->const_copy_to("photon_map", &d_null, sizeof(d_null));
  }
}

/* A map's photon records sorted by slot and its slot table, of up to 4 entries per photon
 * (photon_grid_table_size()). */
static size_t photon_map_bytes_per_photon()
{
  return sizeof(KernelPhotonGPU) + 4 * sizeof(uint);
}

size_t PhotonCausticsGPU::pass_bytes_per_photon() const
{
  /* Records in path order, keys and values of the sort (double buffered), and the map memory for
   * at least one map. */
  /* With Guiding a word beside each record of the pass arrays and of the map memory. */
  return sizeof(KernelPhotonGPU) + 4 * sizeof(uint) + photon_map_bytes_per_photon() +
         (use_guiding_ ? 2 * sizeof(uint) : 0);
}

int PhotonCausticsGPU::max_maps() const
{
  static const int max_maps = []() {
    const char *passes = getenv("CYCLES_PHOTON_GPU_PASSES");
    return passes ? std::clamp(atoi(passes), 1, PHOTON_GPU_MAX_MAPS_LIMIT) : PHOTON_GPU_MAX_MAPS;
  }();
  return max_maps;
}

bool PhotonCausticsGPU::device_has_memory(const size_t bytes)
{
  return device_spare_memory() >= bytes;
}

/* Debug, M3.8.G1: a cut of the free memory like the one Windows makes at pass 1's growth when other
 * programs hold the card, without the other programs. CYCLES_PHOTON_GPU_SIMULATE_CUT=<MB>: every
 * free-memory reading of the photon memory from pass 1's growth to the end of the render is lower
 * by that much, except between a resize of the pass arrays and the next photon trace launch, where
 * a real cut comes back with the memory the resize gave back (M3.8.G1 run 4). */
static size_t photon_gpu_simulated_cut()
{
  static const size_t bytes = []() {
    const char *value = getenv("CYCLES_PHOTON_GPU_SIMULATE_CUT");
    const long long mb = value ? atoll(value) : 0;
    return (mb > 0) ? size_t(mb) << 20 : size_t(0);
  }();
  return bytes;
}

/* Debug variables of M3.8.G1's negative controls: an integer from `lo` to `hi`, `unset` where the
 * variable isn't set. An empty, non-numeric or out-of-range value is rejected (logged) and taken as
 * unset, never clamped to the range, so a mistyped control can't act as another one (M3.8.G1F). */
static int photon_gpu_debug_int(const char *name, const int lo, const int hi, const int unset)
{
  const char *value = getenv(name);
  if (value == nullptr) {
    return unset;
  }
  char *end = nullptr;
  const long parsed = strtol(value, &end, 10);
  if (end == value || *end != '\0' || parsed < lo || parsed > hi) {
    LOG_WARNING << "Caustic photons (GPU): " << name << "=\"" << value << "\" rejected (expects "
                << lo << " to " << hi << "): taken as unset";
    return unset;
  }
  return int(parsed);
}

/* Debug, M3.8.G1: the in-build negative controls of the cut's accounting.
 * CYCLES_PHOTON_GPU_OLD_HIDDEN=1 keeps a cut free a second time beside the free memory that shows
 * it (09555cf2aaf); =2 takes any fall at a launch for the launches' room (51eb41e9781). Read where
 * it acts (hidden_part(), launch_room_seen()), logged once there. */
static int photon_gpu_old_hidden()
{
  static const int mode = []() {
    const int m = photon_gpu_debug_int("CYCLES_PHOTON_GPU_OLD_HIDDEN", 0, 2, 0);
    if (m == 1) {
      LOG_INFO << "Caustic photons (GPU): debug: CYCLES_PHOTON_GPU_OLD_HIDDEN=1: a cut of the free "
                  "memory is kept free a second time (09555cf2aaf's accounting)";
    }
    else if (m == 2) {
      LOG_INFO << "Caustic photons (GPU): debug: CYCLES_PHOTON_GPU_OLD_HIDDEN=2: any fall of the "
                  "free memory at a photon trace launch is taken for the launches' room "
                  "(51eb41e9781)";
    }
    return m;
  }();
  return mode;
}

/* Debug, M3.8.G1 run 8: CYCLES_PHOTON_GPU_VOLUME_MARGIN=0 gives back the volume room without a
 * margin and the beam's retrace by nine tenths on every try (d6e4150b7c7), the margin's negative
 * control. Read where it acts (volume_room() once the margin is kept, keep_volume_margin(), the
 * beam's first retrace of a pass), logged once there. */
static bool photon_gpu_volume_margin()
{
  static const bool on = []() {
    const bool margin = photon_gpu_debug_int("CYCLES_PHOTON_GPU_VOLUME_MARGIN", 0, 1, 1) != 0;
    if (!margin) {
      LOG_INFO << "Caustic photons (GPU): debug: the volume map and beam's room without a margin, "
                  "the beam's retrace by nine tenths on every try "
                  "(CYCLES_PHOTON_GPU_VOLUME_MARGIN=0)";
    }
    return margin;
  }();
  return on;
}

/* Debug, M3.8.G1 U: CYCLES_PHOTON_GPU_RETRACE_OWN_TABLE=1 sizes build_map()'s retrace of a counted
 * pass by the photons' own grid table (73b6f80a053's parent), part u's negative control. Read where
 * it acts (the retrace), logged once there. */
static bool photon_gpu_retrace_own_table()
{
  static const bool on = []() {
    const bool own = photon_gpu_debug_int("CYCLES_PHOTON_GPU_RETRACE_OWN_TABLE", 0, 1, 0) != 0;
    if (own) {
      LOG_INFO << "Caustic photons (GPU): debug: a counted pass's retrace sized by the photons' own "
                  "grid table, not the rule's (CYCLES_PHOTON_GPU_RETRACE_OWN_TABLE=1)";
    }
    return own;
  }();
  return on;
}

/* Debug, M3.8.G1 run 10: CYCLES_PHOTON_GPU_ONE_STEP_GROWTH=1 grows the pass arrays in one step
 * where the staged growth takes two (c701ce0195f), the staged growth's negative control. */
static bool photon_gpu_one_step_growth()
{
  static const bool on = []() {
    const char *value = getenv("CYCLES_PHOTON_GPU_ONE_STEP_GROWTH");
    return value && atoi(value) == 1;
  }();
  return on;
}

void PhotonCausticsGPU::memory_info(size_t &total, size_t &free)
{
  queue_->memory_info(total, free);
  if (sim_cut_bytes_ != 0 && !sim_cut_lifted_) {
    free = (free > sim_cut_bytes_) ? free - sim_cut_bytes_ : 0;
  }
}

/* The memory photon memory may still take. It grows into the device's free memory where a pass
 * needs it, beyond the photon budget (free / 4 at reservation, which sizes the maps per call and
 * the map cache), and goes back to its reservation at the end of a view layer and in
 * PathTrace::device_free() (free_growth(); M3.GF, gate review B-m2, D74 B). */
size_t PhotonCausticsGPU::device_reserve(const size_t total) const
{
  /* Keep a tenth of the device free, as the integrator states do (ConcurrentStatesParams), and
   * from the first trace on also the room of the OptiX launches' stack: a driver that gives it
   * back when a CUDA kernel runs takes it anew at the next OptiX launch (reserve_launch_memory()),
   * so photon memory allocated in between must leave it free, or that launch pages (Windows) or
   * fails (Linux). Where the room is still taken, right after an OptiX launch or with a driver
   * that keeps it (an RTX 4070 Ti with CUDA 13.4 on Windows: free memory is the same before and
   * after every photon trace launch, measured in M4core GF), this is conservative. */
  const size_t room = (launch_room_released_ && launch_room_needed_) ? launch_room_bytes_ : 0;
  /* And the memory of a denoiser that runs on this device when it runs (set_denoiser_room()): it
   * allocates it only then, after the passes grew (M3.GF, gate review B-m2). Memory that came back
   * after a cut of the free memory is kept free beside this, by the reading that shows it
   * (hidden_part()). */
  const size_t old_hidden = (photon_gpu_old_hidden() == 1) ? hidden_bytes_ : 0;
  return total / 10 + room + denoiser_room_ + old_hidden;
}

size_t PhotonCausticsGPU::device_memory_short()
{
  size_t total = 0;
  size_t free = 0;
  memory_info(total, free);
  const size_t reserve = device_reserve(total) + hidden_part(free) + volume_room(capacity_);
  return (free < reserve) ? reserve - free : 0;
}

size_t PhotonCausticsGPU::hidden_part(const size_t free)
{
  /* After a cut (hidden_memory_seen()) the driver's free memory shows it: free memory and photon
   * memory then add up to the ceiling. Free memory a later reading shows above the ceiling came
   * back without photon memory giving any back (memory the desktop gave back, or a budget Windows
   * raised again): it can be taken back the same way, so it stays free. The cut itself isn't kept
   * free a second time: it already left the free memory, and keeping it free again shrank the
   * photon arrays to their reservation where the device still had room for them (M3.8.G1, gate
   * review B-n4). Growing or shrinking photon memory moves the free memory by as much the other
   * way, so it leaves this part as it is. */
  if (hidden_ceiling_ == 0 || photon_gpu_old_hidden() == 1) {
    return 0;
  }
  const size_t seen = free + memory_size();
  return (seen > hidden_ceiling_) ? seen - hidden_ceiling_ : 0;
}

void PhotonCausticsGPU::hidden_memory_seen(const size_t free_before,
                                           const size_t free_after,
                                           const size_t taken,
                                           const char *what)
{
  /* On Windows the driver's free memory (cuMemGetInfo under WDDM) counts memory as free that the
   * desktop and Windows hold, until an allocation reaches it: then it falls by more than was
   * allocated, and WDDM moves part of this process's memory to system memory instead of failing
   * the allocation (the driver's default CUDA sysmem fallback). Every kernel that touches it then
   * reads it over PCIe: the photon trace ran 20-100x slower (M3.5.T0F-B, an RTX 4070 Ti with 12 GB
   * and a 2.3 GB desktop: free memory fell 0.6-1.3 GB beyond the photon arrays' growth, 0.31 GB of
   * the process paged out). The free memory after the drop shows the cut, so it isn't kept free
   * again; what comes back later above the ceiling it sets is (hidden_part()). */
  const size_t drop = (free_before > free_after) ? free_before - free_after : 0;
  if (drop <= taken + PHOTON_GPU_HIDDEN_MIN) {
    return;
  }
  const size_t seen = free_after + memory_size();
  if (hidden_ceiling_ != 0 && seen >= hidden_ceiling_) {
    return;
  }
  hidden_ceiling_ = seen;
  hidden_bytes_ = max(hidden_bytes_, drop - taken);
  LOG_INFO << "Caustic photons (GPU): the device's free memory fell by "
           << string_human_readable_size(drop) << " at " << what << ", "
           << string_human_readable_size(drop - taken)
           << " more than the photon memory took (memory held elsewhere that the driver counted as "
              "free): the free memory shows the cut now, so photon memory keeps free only what "
              "comes back above the "
           << string_human_readable_size(seen) << " that free and photon memory add up to now";
}

size_t PhotonCausticsGPU::device_spare_memory()
{
  if (memory_budget_ != 0 && memory_size() >= memory_budget_) {
    return 0;
  }
  const size_t budget_spare = (memory_budget_ != 0) ? memory_budget_ - memory_size() : SIZE_MAX;
  size_t total = 0;
  size_t free = 0;
  memory_info(total, free);
  const size_t room = (launch_room_released_ && launch_room_needed_) ? launch_room_bytes_ : 0;
  const size_t hidden = hidden_part(free);
  const size_t reserve = device_reserve(total) + hidden;
  const size_t spare = std::min((free > reserve) ? free - reserve : size_t(0), budget_spare);
  LOG_TRACE << "Caustic photons (GPU): " << string_human_readable_size(spare)
            << " more photon memory fits (free " << string_human_readable_size(free)
            << ", kept free " << string_human_readable_size(reserve) << ", of it "
            << string_human_readable_size(room) << " for the OptiX launches, "
            << string_human_readable_size(denoiser_room_) << " for the denoiser and "
            << string_human_readable_size(hidden) << " hidden)";
  return spare;
}

bool PhotonCausticsGPU::alloc_pass_arrays(const size_t capacity)
{
  pass_photons_.alloc_to_device(capacity, false);
  keys_.alloc_to_device(capacity, false);
  keys_b_.alloc_to_device(capacity, false);
  values_.alloc_to_device(capacity, false);
  values_b_.alloc_to_device(capacity, false);
  /* Histograms of the largest sort: the photons, or the output of a batch. */
  histogram_.alloc_to_device(sort_histogram_entries(capacity), false);
  capacity_ = capacity;
  /* The map memory holds the maps of one render call of full passes, at least one (the caller
   * checked the device's memory for one); while it holds maps of the render call, it grows at the
   * next call's first map instead (build_map()). */
  if (num_maps_ == 0) {
    alloc_map_memory_for(capacity, true);
  }
  return !device_->have_error();
}

size_t PhotonCausticsGPU::sort_histogram_entries(const size_t capacity) const
{
  /* The largest sort: the pass's photons, a batch's output, a chunk of paths (sort_batch_paths()). */
  return PHOTON_GPU_SORT_RADIX *
             size_t(divide_up_int(max(max(capacity, batch_capacity_), path_sort_chunk_),
                                  PHOTON_GPU_SORT_TILE)) +
         1;
}

/* With Guiding the arrays' bytes count the photons' words, beside the records of the pass arrays
 * and of the map memory (pass_words_, map_words_: guide_ensure_arrays(), guide_gather_words()), as
 * the reservation does (pass_bytes_per_photon()), so that a growth leaves room for them (M3.7.T3F,
 * review R-2 m2). */
size_t PhotonCausticsGPU::pass_arrays_bytes(const size_t capacity) const
{
  size_t bytes = capacity * (sizeof(KernelPhotonGPU) + 4 * sizeof(uint)) +
                 sort_histogram_entries(capacity) * sizeof(uint);
  if (num_maps_ == 0) {
    bytes += capacity * sizeof(KernelPhotonGPU) +
             (photon_grid_table_size(capacity) + 1) * sizeof(uint);
  }
  if (use_guiding_) {
    bytes += capacity * sizeof(uint) * (num_maps_ == 0 ? 2 : 1);
  }
  return bytes;
}

size_t PhotonCausticsGPU::pass_arrays_memory()
{
  size_t bytes = pass_photons_.memory_size() + keys_.memory_size() + keys_b_.memory_size() +
                 values_.memory_size() + values_b_.memory_size() + histogram_.memory_size() +
                 pass_words_.memory_size();
  if (num_maps_ == 0) {
    bytes += map_photons_.memory_size() + map_cells_.memory_size() + map_words_.memory_size();
  }
  return bytes;
}

size_t PhotonCausticsGPU::pass_arrays_growth(const size_t capacity) const
{
  /* As alloc_pass_arrays() allocates: each array that grows is allocated anew at its new size and
   * its old memory freed. */
  const auto growth = [](const device_memory &mem, const size_t num, const size_t bytes_each) {
    return (num > mem.data_size) ? (num - mem.data_size) * bytes_each : size_t(0);
  };
  size_t bytes = growth(pass_photons_, capacity, sizeof(KernelPhotonGPU)) +
                 growth(keys_, capacity, sizeof(uint)) + growth(keys_b_, capacity, sizeof(uint)) +
                 growth(values_, capacity, sizeof(uint)) +
                 growth(values_b_, capacity, sizeof(uint)) +
                 growth(histogram_, sort_histogram_entries(capacity), sizeof(uint));
  if (num_maps_ == 0) {
    /* One map; more maps are allocated only where the memory has room for them beside it
     * (alloc_map_memory_for()). */
    bytes += growth(map_photons_, capacity, sizeof(KernelPhotonGPU)) +
             growth(map_cells_, photon_grid_table_size(capacity) + 1, sizeof(uint));
  }
  if (use_guiding_) {
    /* The words, grown where a pass is counted (guide_ensure_arrays()). */
    bytes += growth(pass_words_, capacity, sizeof(uint)) +
             (num_maps_ == 0 ? growth(map_words_, capacity, sizeof(uint)) : size_t(0));
  }
  return bytes;
}

size_t PhotonCausticsGPU::volume_growth(const size_t num_volume)
{
  if (num_volume == 0) {
    return 0;
  }
  const size_t clusters = divide_up(num_volume, size_t(beam_cluster_size()));
  const int chunk = int(min(size_t(beam_chunk_clusters()), clusters));
  size_t output = 0;
  size_t temp = 0;
  if (!volume_accel_sizes(num_volume, chunk, output, temp)) {
    return SIZE_MAX / 4;
  }
  /* The compacted estimate once a build has measured it, else the whole output (the first build
   * claims the compacted size itself, build_volume_accel()). */
  const size_t estimate = volume_accel_bytes(num_volume, chunk);
  const size_t accel = (estimate > 0) ? estimate : output;
  const auto growth = [](const size_t want, const size_t have) {
    return (want > have) ? want - have : size_t(0);
  };
  return growth(num_volume, map_volume_photons_.data_size) * sizeof(KernelPhotonGPU) +
         growth(accel, map_volume_accel_.data_size) + growth(temp, volume_accel_temp_.data_size);
}

size_t PhotonCausticsGPU::volume_room(const size_t capacity)
{
  if (growth_volume_share_ <= 0.0) {
    return 0;
  }
  const double share = (volume_margin_ && photon_gpu_volume_margin()) ?
                           growth_volume_share_ * (1.0 + PHOTON_GPU_VOLUME_MARGIN) :
                           growth_volume_share_;
  return volume_growth(size_t(std::ceil(double(capacity) * share)));
}

size_t PhotonCausticsGPU::growth_with_volume(const size_t capacity)
{
  return pass_arrays_growth(capacity) + volume_room(capacity);
}

size_t PhotonCausticsGPU::capacity_for_growth(const size_t bytes)
{
  /* The growth is monotonic in the capacity: the largest capacity within `bytes`. With Volume
   * Caustics it includes the room for the pass's volume map and beam (M3.5.T0F-C). */
  size_t lo = capacity_;
  size_t hi = PHOTON_GPU_MAX_STORED;
  while (lo < hi) {
    const size_t mid = lo + (hi - lo + 1) / 2;
    if (growth_with_volume(mid) <= bytes) {
      lo = mid;
    }
    else {
      hi = mid - 1;
    }
  }
  return lo;
}

size_t PhotonCausticsGPU::growth_fitting(const size_t projected)
{
  size_t fits = capacity_for_growth(device_spare_memory() / 10 * 9);
  if (fits < projected && growth_volume_share_ > 0.0 && !volume_margin_) {
    /* The fit binds below the pass, which then fills the arrays: as where the arrays shrink
     * (fit_pass_arrays()), also where no later shrink comes (M3.8.G1 run 10). */
    keep_volume_margin();
    if (photon_gpu_volume_margin()) {
      fits = capacity_for_growth(device_spare_memory() / 10 * 9);
    }
  }
  return fits;
}

void PhotonCausticsGPU::keep_volume_margin()
{
  if (growth_volume_share_ <= 0.0 || volume_margin_) {
    return;
  }
  /* The memory limits the arrays below the pass, which then fills them: its volume photons follow
   * its own share, not the growth's estimate, so the room keeps a margin over it (M3.8.G1 run 8;
   * with room to spare the 25% slack of the growth's projection covers it). */
  volume_margin_ = true;
  if (photon_gpu_volume_margin()) {
    LOG_INFO << "Caustic photons (GPU): the memory limits the photon arrays: the volume map and "
                "beam's room keeps a margin of 1/64 over their share for the rest of this render";
  }
  else {
    LOG_INFO << "Caustic photons (GPU): debug: the volume map and beam's room without a margin, "
                "the beam's retrace by nine tenths (CYCLES_PHOTON_GPU_VOLUME_MARGIN=0)";
  }
}

bool PhotonCausticsGPU::grow_pass_arrays(size_t capacity, const size_t projected)
{
  growth_floor_ = capacity_;
  growth_projected_ = projected;
  growth_floor_map_photons_ = map_photons_.data_size;
  growth_floor_map_cells_ = map_cells_.data_size;
  size_t total = 0;
  size_t free_before = 0;
  memory_info(total, free_before);
  size_t size_before = memory_size();
  const auto start_simulated_cut = [this]() {
    if (sim_cut_bytes_ == 0 && photon_gpu_simulated_cut() != 0) {
      sim_cut_bytes_ = photon_gpu_simulated_cut();
      sim_cut_lifted_ = false;
    }
  };
  /* The driver's free memory counts memory that Windows holds for other programs as free until an
   * allocation reaches it (hidden_memory_seen()): a growth sized from it took all the device had,
   * and paged until the arrays shrank (M3.8.G1 run 9: every held session, every build). So a growth
   * that takes more than half the spare memory allocates half first and reads the free memory
   * again: where it shows a cut, the rest is sized from what is really free; else the arrays grow
   * on to their target. They are still empty (the pass is traced again): nothing is copied. */
  const size_t spare = device_spare_memory();
  if (growth_with_volume(capacity) > spare / 2) {
    const size_t step = photon_gpu_one_step_growth() ? capacity_ : capacity_for_growth(spare / 2);
    if (photon_gpu_one_step_growth()) {
      LOG_INFO << "Caustic photons (GPU): debug: the photon arrays grow in one step "
                  "(CYCLES_PHOTON_GPU_ONE_STEP_GROWTH=1)";
    }
    if (step > capacity_ && step < capacity) {
      if (!alloc_pass_arrays(step)) {
        return false;
      }
      start_simulated_cut();
      size_t free_step = 0;
      memory_info(total, free_step);
      const size_t taken = memory_size() - size_before;
      const bool cut = free_before > free_step + taken + PHOTON_GPU_HIDDEN_MIN;
      hidden_memory_seen(free_before, free_step, taken, "the photon arrays' first growth step");
      if (cut && !device_has_memory(growth_with_volume(capacity))) {
        const size_t fits = std::min(growth_fitting(projected), capacity);
        LOG_INFO << "Caustic photons (GPU): the photon arrays' first growth step to " << step
                 << " photons showed the cut: they grow on to " << fits << " photons, not "
                 << capacity;
        capacity = fits;
      }
      free_before = free_step;
      size_before = memory_size();
    }
  }
  if (capacity > capacity_ && !alloc_pass_arrays(capacity)) {
    return false;
  }
  start_simulated_cut();
  if (sim_cut_bytes_ != 0 || photon_gpu_old_hidden() != 0) {
    LOG_INFO << "Caustic photons (GPU): debug: simulated cut "
             << string_human_readable_size(sim_cut_bytes_) << " from the photon arrays' growth, "
             << "old accounting " << photon_gpu_old_hidden()
             << " (CYCLES_PHOTON_GPU_SIMULATE_CUT, CYCLES_PHOTON_GPU_OLD_HIDDEN)";
  }
  size_t free_after = 0;
  memory_info(total, free_after);
  const size_t size_after = memory_size();
  hidden_memory_seen(free_before,
                     free_after,
                     (size_after > size_before) ? size_after - size_before : 0,
                     "the photon arrays' growth");
  /* No launch has touched the new memory yet: the first one after the growth checks again. */
  growth_unsettled_ = true;
  return fit_pass_arrays();
}

bool PhotonCausticsGPU::fit_pass_arrays()
{
  /* A few rounds: the free memory may fall again as the arrays shrink (as it fell beyond the
   * growth). With Volume Caustics the room for the pass's volume map and beam stays free too
   * (volume_room(), M3.5.T0F-C). */
  /* The ceiling below is set only where the capacity fell: a resize to the same capacity gives back
   * the extra maps the growth took, and needn't stop later growths (M3.5.GF, gate review B-n3). */
  const size_t capacity_before = capacity_;
  for (int round = 0; round < 4 && capacity_ > growth_floor_; round++) {
    size_t total = 0;
    size_t free = 0;
    memory_info(total, free);
    const size_t reserve = device_reserve(total) + hidden_part(free);
    if (free >= reserve + volume_room(capacity_)) {
      break;
    }
    /* The largest capacity whose arrays, with their volume room, take what the arrays take now
     * plus the free memory beyond the reserve, counting the map memory as resize_pass_arrays()
     * keeps it: never below what it held before the growth (a reservation's several maps). */
    const size_t now = pass_arrays_memory();
    const size_t target = (now + free > reserve) ? now + free - reserve : 0;
    const auto kept_bytes = [&](const size_t capacity) {
      size_t bytes = pass_arrays_bytes(capacity);
      if (num_maps_ == 0) {
        bytes -= capacity * sizeof(KernelPhotonGPU) +
                 (photon_grid_table_size(capacity) + 1) * sizeof(uint);
        bytes += max(capacity, growth_floor_map_photons_) * sizeof(KernelPhotonGPU) +
                 max(photon_grid_table_size(capacity) + 1, growth_floor_map_cells_) *
                     sizeof(uint);
        if (use_guiding_) {
          bytes += (max(capacity, growth_floor_map_photons_) - capacity) * sizeof(uint);
        }
      }
      return bytes;
    };
    const auto largest_fitting = [&]() {
      size_t lo = growth_floor_;
      size_t hi = capacity_;
      while (lo < hi) {
        const size_t mid = lo + (hi - lo + 1) / 2;
        if (kept_bytes(mid) + volume_room(mid) <= target) {
          lo = mid;
        }
        else {
          hi = mid - 1;
        }
      }
      return lo;
    };
    size_t lo = largest_fitting();
    if (lo < growth_projected_ && growth_volume_share_ > 0.0 && !volume_margin_) {
      /* The arrays end below the pass, which then fills them: the volume room keeps its margin from
       * here on (keep_volume_margin(), as growth_fitting()). A shrink that leaves them above the
       * pass keeps the growth's 25% slack over it instead (M3.8.G1F, G1 review nit 3). */
      keep_volume_margin();
      if (photon_gpu_volume_margin()) {
        lo = largest_fitting();
      }
    }
    LOG_INFO << "Caustic photons (GPU): free memory " << string_human_readable_size(free)
             << " under the " << string_human_readable_size(reserve) << " kept free"
             << (growth_volume_share_ > 0.0 ? " beside the volume map and beam's room" : "")
             << ": photon arrays shrunk from " << capacity_ << " to " << lo << " photons";
    if (!resize_pass_arrays(lo)) {
      return false;
    }
  }
  if (capacity_ < capacity_before && (growth_ceiling_ == 0 || capacity_ < growth_ceiling_)) {
    growth_ceiling_ = capacity_;
    LOG_INFO << "Caustic photons (GPU): the photon arrays grow to at most " << growth_ceiling_
             << " photons for the rest of this render";
  }
  return true;
}

bool PhotonCausticsGPU::resize_pass_arrays(size_t capacity)
{
  capacity = max(capacity, growth_floor_);
  sim_cut_lifted_ = (sim_cut_bytes_ != 0);
  pass_photons_.alloc_to_device(capacity, true);
  keys_.alloc_to_device(capacity, true);
  keys_b_.alloc_to_device(capacity, true);
  values_.alloc_to_device(capacity, true);
  values_b_.alloc_to_device(capacity, true);
  capacity_ = capacity;
  histogram_.alloc_to_device(sort_histogram_entries(capacity), true);
  if (num_maps_ == 0) {
    map_photons_.alloc_to_device(max(capacity, growth_floor_map_photons_), true);
    map_cells_.alloc_to_device(max(photon_grid_table_size(capacity) + 1, growth_floor_map_cells_),
                               true);
  }
  /* Guiding's words, counted with the arrays (pass_arrays_memory()): no larger than the arrays
   * they follow; grown again where a pass is counted (guide_ensure_arrays()). */
  if (pass_words_.data_size > capacity_) {
    pass_words_.alloc_to_device(capacity_, true);
  }
  if (num_maps_ == 0 && map_words_.data_size > map_photons_.data_size) {
    map_words_.alloc_to_device(map_photons_.data_size, true);
  }
  return !device_->have_error();
}

bool PhotonCausticsGPU::alloc_map_memory(const size_t num_photons, const size_t num_cells)
{
  DCHECK(num_maps_ == 0);
  map_photons_.alloc_to_device(max(num_photons, map_photons_.data_size), false);
  map_cells_.alloc_to_device(max(num_cells, map_cells_.data_size), false);
  return !device_->have_error();
}

bool PhotonCausticsGPU::alloc_map_memory_for(const size_t capacity,
                                             const bool first_map_checked,
                                             const size_t num_cells_each)
{
  DCHECK(num_maps_ == 0);
  const size_t cells = (num_cells_each != 0) ? num_cells_each :
                                               photon_grid_table_size(capacity) + 1;
  /* With Guiding a map's photons have their words too (guide_gather_words()). */
  const size_t words_each = use_guiding_ ? sizeof(uint) : 0;
  const size_t map_bytes = capacity * (sizeof(KernelPhotonGPU) + words_each) +
                           cells * sizeof(uint);
  for (size_t num_maps = std::clamp(map_budget_ / map_bytes, size_t(1), size_t(max_maps()));
       num_maps > 0;
       num_maps--)
  {
    if (num_maps == 1 && first_map_checked) {
      return alloc_map_memory(capacity, cells);
    }
    const size_t num_photons = num_maps * capacity;
    const size_t num_cells = num_maps * cells;
    const size_t growth = (num_photons > map_photons_.data_size ?
                               (num_photons - map_photons_.data_size) * sizeof(KernelPhotonGPU) :
                               0) +
                          (num_cells > map_cells_.data_size ?
                               (num_cells - map_cells_.data_size) * sizeof(uint) :
                               0);
    if (growth == 0) {
      return true;
    }
    /* The words grow with the records they follow, where a pass is counted. */
    const size_t words_growth = (num_photons > map_words_.data_size) ?
                                    (num_photons - map_words_.data_size) * words_each :
                                    0;
    if (device_has_memory(growth + words_growth)) {
      return alloc_map_memory(num_photons, num_cells);
    }
  }
  return false;
}

bool PhotonCausticsGPU::alloc_volume_map_memory_for(const size_t num_volume,
                                                    const int chunk_clusters)
{
  DCHECK(num_maps_ == 0);
  const size_t accel = volume_accel_bytes(num_volume, chunk_clusters);
  if (num_volume <= map_volume_photons_.data_size && accel <= map_volume_accel_.data_size) {
    return true;
  }
  /* The growth of the volume map memory to hold `photons` volume photons and `bytes` of their
   * acceleration structures. */
  const auto growth = [this](const size_t photons, const size_t bytes) {
    return ((photons > map_volume_photons_.data_size) ?
                (photons - map_volume_photons_.data_size) * sizeof(KernelPhotonGPU) :
                0) +
           ((bytes > map_volume_accel_.data_size) ? bytes - map_volume_accel_.data_size : 0);
  };
  const auto alloc = [this](const size_t photons, const size_t bytes) {
    if (photons > map_volume_photons_.data_size) {
      map_volume_photons_.alloc_to_device(photons, false);
    }
    if (bytes > map_volume_accel_.data_size) {
      map_volume_accel_.alloc_to_device(bytes, false);
    }
    return !device_->have_error();
  };
  /* Room for passes that store a little more, as many maps as the map memory's share of the
   * budget holds, fewer where the device lacks the memory, and then one map of exactly this pass.
   */
  const size_t per_map = num_volume + num_volume / 4;
  const size_t per_map_accel = volume_accel_bytes(per_map, chunk_clusters);
  /* M3.5.T0F-C: before the first build the compacted size isn't known (0 here: that build claims
   * its memory itself), so the check counts the whole output: the volume records of several maps
   * took the memory the first build then needed, and the pass lost its beam. */
  const auto check_accel = [&](const size_t photons, const size_t bytes) {
    if (bytes > 0 || photons == 0) {
      return bytes;
    }
    size_t output = 0;
    size_t temp = 0;
    return volume_accel_sizes(photons, chunk_clusters, output, temp) ? output : SIZE_MAX / 4;
  };
  const size_t per_map_check = check_accel(per_map, per_map_accel);
  const size_t map_bytes = max(per_map * sizeof(KernelPhotonGPU) + per_map_accel, size_t(1));
  for (size_t num_maps = std::clamp(map_budget_ / map_bytes, size_t(1), size_t(max_maps()));
       num_maps > 0;
       num_maps--)
  {
    if (device_has_memory(growth(num_maps * per_map, num_maps * per_map_check))) {
      return alloc(num_maps * per_map, num_maps * per_map_accel);
    }
  }
  if (device_has_memory(growth(num_volume, check_accel(num_volume, accel)))) {
    return alloc(num_volume, accel);
  }
  return false;
}

size_t PhotonCausticsGPU::map_photons_fitting() const
{
  size_t num_photons = map_photons_.data_size;
  while (num_photons > 0 && photon_grid_table_size(num_photons) + 1 > map_cells_.data_size) {
    /* The most photons of the next smaller table. */
    num_photons = photon_grid_table_size(num_photons) / 4;
  }
  return num_photons;
}

void PhotonCausticsGPU::reserve_launch_memory(const bool shade_raytrace, const bool volume)
{
  /* Kernels' stacks and local memory are device memory that the driver sizes for every thread the
   * device can run. The photon binary's CUDA kernels commit theirs at their first launch and keep
   * it (CU_CTX_LMEM_RESIZE_TO_MAX), as the main kernels do (CUDADevice::reserve_local_memory()).
   * An OptiX launch grows it to its pipeline's stack, 5 to 9 KB per thread for the photon trace,
   * over a gigabyte on large cards, and the next CUDA kernel shrinks it again (measured, M4core
   * T3R): every photon trace takes that memory anew, while the integrator states are allocated.
   * So the states must leave it free: launch_room_ holds it while they are sized, and gives it
   * back before the first trace (trace_pass()); from then on photon memory leaves it free
   * (device_has_memory(), launch_room_bytes_). The launches below have no work: the photon trace
   * returns at once without a batch (no photon_batch launch parameter yet), the shading kernels
   * without work or a render buffer. */
  size_t total = 0;
  size_t free_before = 0;
  memory_info(total, free_before);
  device_ptr d_path_index = 0;
  device_ptr d_render_buffer = 0;
  int d_work_size = 0;
  const DeviceKernelArguments shade_args(&d_path_index, &d_render_buffer, &d_work_size);
  /* Guiding: measured with the guided pair, whose stacks are the larger ones. */
  use_guide_kernels(true);
  /* The free memory after launching `kernel` with no work. */
  const auto free_after_launch = [&](const DeviceKernel kernel,
                                     const DeviceKernelArguments &args) {
    queue_->enqueue(kernel, 1, args);
    queue_->synchronize();
    size_t free = 0;
    memory_info(total, free);
    return free;
  };
  /* The CUDA kernels' local memory, which stays. */
  const size_t free_cuda = free_after_launch(DEVICE_KERNEL_INTEGRATOR_SHADE_SURFACE_PHOTON,
                                             shade_args);
  /* What the OptiX launches take beyond it. Once the trace's launch parameters are set, a launch
   * of it would trace (trace_pass()): a measurement again then keeps the earlier trace's room. */
  size_t room = 0;
  if (!trace_pointers_set_) {
    device_ptr d_null = 0;
    const DeviceKernelArguments args(&d_null);
    /* M3.13.T3-D: allow for either trace's stack before allocating the states. */
    use_split_kernel(false);
    size_t free_trace = free_after_launch(DEVICE_KERNEL_INTEGRATOR_PHOTON_TRACE, args);
    if (split_settings_.enabled()) {
      use_split_kernel(true);
      free_trace = std::min(free_trace,
                            free_after_launch(DEVICE_KERNEL_INTEGRATOR_PHOTON_TRACE, args));
    }
    room = (free_cuda > free_trace) ? free_cuda - free_trace : 0;
  }
  else {
    room = launch_room_bytes_;
  }
  if (shade_raytrace) {
    /* OptiXDeviceQueue::enqueue() runs the photon module's shading for it. */
    const size_t free_shade = free_after_launch(DEVICE_KERNEL_INTEGRATOR_SHADE_SURFACE_RAYTRACE,
                                                shade_args);
    room = max(room, (free_cuda > free_shade) ? free_cuda - free_shade : size_t(0));
  }
  if (volume) {
    /* Volume Caustics: the photon volume module's pipeline, by its exactly-once check's ray
     * generation, which returns at once without a check. */
    device_ptr d_null = 0;
    const DeviceKernelArguments args(&d_null, &d_null);
    const size_t free_volume = free_after_launch(DEVICE_KERNEL_PHOTON_BEAM_CHECK, args);
    room = max(room, (free_cuda > free_volume) ? free_cuda - free_volume : size_t(0));
  }
  /* The driver may keep the larger local memory until a kernel is first launched (as seen with
   * an RTX 4070 Ti and CUDA 13): only what it gave back is held. */
  const size_t free_now = free_after_launch(DEVICE_KERNEL_INTEGRATOR_SHADE_SURFACE_PHOTON,
                                            shade_args);
  const size_t kept = (free_cuda > free_now) ? min(free_cuda - free_now, room) : 0;
  const size_t hold = room - kept;
  launch_memory_ = ((free_before > free_cuda) ? free_before - free_cuda : 0) + room;
  /* Kept free for the launches once the states are allocated, measured anew on every reserve. */
  launch_room_bytes_ = room;
  launch_room_released_ = false;
  /* Held if the device has it beside the tenth that stays free. */
  const bool held = hold > 0 && free_now > total / 10 && free_now - total / 10 >= hold;
  if (held) {
    launch_room_.alloc_to_device(hold);
  }
  LOG_INFO << "Caustic photons (GPU): the photon kernels' stack and local memory take "
           << string_human_readable_size(launch_memory_) << ", "
           << string_human_readable_size(room) << " of it while OptiX runs them ("
           << string_human_readable_size(kept) << " still in use, "
           << string_human_readable_size(held ? hold : 0)
           << " held until the integrator states are allocated"
           << ((hold > 0 && !held) ? ", too little free memory to hold the rest" : "")
           << "; free memory " << string_human_readable_size(free_before) << " of "
           << string_human_readable_size(total) << "); photon memory leaves "
           << string_human_readable_size(room) << " free for them "
           << (launch_room_needed_ ? "(a launch took it anew before)" :
                                     "once a launch is seen to take it anew");
}

bool PhotonCausticsGPU::alloc_batch_output(const size_t capacity)
{
  batch_photons_.alloc_to_device(capacity, false);
  if (batch_keys_.data_size < capacity) {
    /* Host memory as well: the keys of a pass that fills the photon memory are read back
     * (trace_pass()). */
    batch_keys_.alloc(capacity);
    queue_->zero_to_device(batch_keys_);
  }
  batch_keys_b_.alloc_to_device(capacity, false);
  batch_order_.alloc_to_device(capacity, false);
  batch_order_b_.alloc_to_device(capacity, false);
  batch_capacity_ = capacity;
  histogram_.alloc_to_device(sort_histogram_entries(capacity_), false);
  return !device_->have_error();
}

void PhotonCausticsGPU::alloc_path_sort(const size_t num_paths, const size_t budget)
{
  if (photon_gpu_sort_setting() < 0) {
    LOG_INFO << "Caustic photons (GPU): CYCLES_PHOTON_SORT=0, photon paths are traced in index "
                "order";
    return;
  }
  /* The order holds the largest batch: a pass may grow to twice the reserved paths before the
   * memory is reserved anew (reservation_holds()), and a group of small passes holds max_maps()
   * of them, at most a chunk's paths (trace_pass_fast()). The keys and the sort's second buffers
   * hold one chunk of it (M3.6.T3F item 7: a pass of 10k paths took 16 MB, now 5 MB).
   * Allocated here once and never after, so that no kernel in the queue loses them. */
  const size_t pass_paths = 2 * num_paths;
  const size_t group_paths = std::min(size_t(max_maps()) * pass_paths,
                                      size_t(PHOTON_GPU_FAST_MAX_PATHS));
  const size_t order = std::min(std::max(pass_paths, group_paths),
                                size_t(PHOTON_GPU_MAX_BATCH_PATHS));
  const size_t chunk = std::min(order, size_t(PHOTON_GPU_SORT_CHUNK));
  const size_t bytes = (order + 3 * chunk) * sizeof(uint);
  /* Inside the photon budget, and no order where it would take more than a sixteenth of it
   * (PHOTON_GPU_SORT_BUDGET_SHARE): the order is speed, the pass arrays after it are light. */
  if (bytes > budget / PHOTON_GPU_SORT_BUDGET_SHARE || !device_has_memory(bytes)) {
    LOG_INFO << "Caustic photons (GPU): no memory for the order of the photon paths ("
             << string_human_readable_size(bytes) << ", photon budget "
             << string_human_readable_size(budget) << "): they are traced in index order";
    return;
  }
  path_perm_.alloc_to_device(order, false);
  path_sort_keys_.alloc_to_device(chunk, false);
  path_sort_keys_b_.alloc_to_device(chunk, false);
  path_sort_order_b_.alloc_to_device(chunk, false);
  if (device_->have_error()) {
    return;
  }
  path_sort_chunk_ = chunk;
  /* The memory of the key sorts' scans, ahead (scan_reserve()). */
  scan_reserve(PHOTON_GPU_SORT_RADIX * divide_up_int(int(chunk), PHOTON_GPU_SORT_TILE));
  LOG_INFO << "Caustic photons (GPU): photon paths are traced in the order of their emission "
              "keys ("
           << ((photon_gpu_sort_setting() == 0) ?
                   string("a layout per emitter") :
                   string_printf("CYCLES_PHOTON_SORT: layout %d", photon_gpu_sort_setting()))
           << "; " << string_human_readable_size(bytes) << " for batches of up to " << order
           << " paths)";
}

void PhotonCausticsGPU::launch_room_seen(const size_t free_before, const size_t free_after)
{
  if (launch_room_needed_ || launch_room_bytes_ == 0) {
    return;
  }
  /* A drop of at least half the room: this driver gives the launches' stack back when CUDA
   * kernels run and takes it anew at an OptiX launch, so photon memory must leave it free. A drop
   * beyond the room is something else: on Windows a cut of the free memory comes back with the
   * memory a resize of the pass arrays gives back and leaves again at the next launch, several GB
   * at once; keeping the room free for it shrank the arrays a second time (M3.8.G1 runs 4, 5: the
   * first launch after the growth's shrink, and the first launch of a pass traced again after a
   * later shrink). A driver that takes the room anew takes it at every pass's first launch. */
  const size_t drop = (free_before > free_after) ? free_before - free_after : 0;
  const bool room_sized = photon_gpu_old_hidden() == 2 ||
                          drop <= launch_room_bytes_ + PHOTON_GPU_HIDDEN_MIN;
  if (room_sized && drop >= launch_room_bytes_ / 2) {
    launch_room_needed_ = true;
    LOG_INFO << "Caustic photons (GPU): a photon trace launch took "
             << string_human_readable_size(free_before - free_after)
             << " of device memory anew: photon memory leaves the launches' "
             << string_human_readable_size(launch_room_bytes_) << " free from now on";
  }
}

size_t PhotonCausticsGPU::batch_bytes_per_photon()
{
  /* The record, its key and its place in the sort by key (both double buffered). */
  return sizeof(KernelPhotonGPU) + 4 * sizeof(uint);
}

bool PhotonCausticsGPU::reservation_holds(const int num_paths,
                                          const bool shade_raytrace,
                                          const bool volume,
                                          const bool full,
                                          const bool guiding) const
{
  /* A lower count keeps the memory: no thrashing while Photons is dragged. Guiding as reserved:
   * its words are in pass_bytes_per_photon(), so a reservation made with Guiding keeps fewer
   * photons than one made without it, and one made without it has no room for the words; a
   * toggle reserves again, and the guide arrays go with the old memory (M3.7.T3F, review R-2 m2:
   * Guiding turned off in a viewport session kept the guided reservation's capacity and arrays). */
  return int64_t(num_paths) <= 2 * int64_t(reserved_paths_) &&
         (!shade_raytrace || reserved_raytrace_) && (!volume || reserved_volume_) &&
         full == reserved_full_ && guiding == reserved_guiding_ &&
         split_settings_.mode == PhotonSplitSettings::mode_from_env(device_);
}

void PhotonCausticsGPU::reserve(const int num_paths,
                                const bool shade_raytrace,
                                const bool volume,
                                const bool full)
{
  if (capacity_ != 0) {
    return;
  }
  reserved_paths_ = num_paths;
  reserved_raytrace_ = shade_raytrace;
  reserved_volume_ = volume;
  reserved_full_ = full;
  reserved_guiding_ = use_guiding_;
  /* The photon kernels' stack and local memory first, so that the free memory below and the
   * integrator states after it leave them out. */
  reserve_launch_memory(shade_raytrace, volume);
  /* The photon arrays take at most a quarter of the free memory, so the integrator states keep
   * room; with the debug budget at most what it leaves beside the launch memory. */
  size_t total = 0;
  size_t free = 0;
  memory_info(total, free);
  size_t budget = free / 4;
  if (memory_budget_ != 0) {
    budget = std::min(budget,
                      (memory_budget_ > launch_memory_) ? memory_budget_ - launch_memory_ : 0);
  }
  /* The map memory's share of it: the reservation's here, the larger one for its growth after
   * (PHOTON_GPU_MAP_BUDGET_SHARE). */
  static const size_t map_share = []() {
    const char *value = getenv("CYCLES_PHOTON_GPU_MAP_SHARE");
    return value ? size_t(std::clamp(atoi(value), 1, 64)) : size_t(PHOTON_GPU_MAP_BUDGET_SHARE);
  }();
  budget_ = max(budget, size_t(1));
  map_budget_ = budget / PHOTON_GPU_MAP_RESERVE_SHARE;
  cache_budget_ = budget / PHOTON_GPU_CACHE_BUDGET_SHARE;
  /* A first estimate of the stored photons, of a batch and of a pass: one per 16 paths (a glass
   * sphere over a floor stores one per 20), and for a batch at least those of the smallest batch
   * at the per-path limit. Scenes that store more grow the arrays on their first pass, if the
   * memory allows (trace_batch(), trace_pass()). */
  const size_t batch_paths = std::min(size_t(max(num_paths, 1)),
                                      size_t(PHOTON_GPU_MAX_BATCH_PATHS));
  /* The sorted megakernel's memory, inside the budget like the batch output after it. */
  alloc_path_sort(size_t(max(num_paths, 1)), budget_);
  alloc_batch_output(
      std::max(batch_paths / 16, size_t(PHOTON_GPU_MIN_BATCH_PATHS) * PHOTON_GPU_KEY_STRIDE));
  /* M3.13.T3-D: reserve a batch of events and the pass's child metadata before
   * the integrator states take their share. Overflow retries can use smaller batches. */
  if (split_settings_.enabled()) {
    const size_t events = std::clamp(batch_paths / 64, size_t(1024), size_t(65536));
    split_events_.alloc(events);
    queue_->zero_to_device(split_events_);
    split_sort_.alloc_to_device(4 * events, false);
    const size_t children = photon_split_budget(split_settings_, num_paths);
    if (children) {
      split_children_.alloc(children);
      queue_->zero_to_device(split_children_);
    }
  }
  const size_t batch_memory = memory_size() - launch_memory_;
  const size_t room = (budget > batch_memory) ? budget - batch_memory : 0;
  /* What every pass needs beside its arrays is claimed with them before the integrator states (D50
   * C), so that a pass of the reserved size keeps its light whatever the states leave (M3.5.GF-B).
   * On Windows the driver counts memory other processes hold as free until an allocation reaches
   * it: the states, half the free memory above a tenth, then took 4.25 GB whether other processes
   * held 2 or 5 GiB of a 12 GB card, and left less than the tenth photon memory keeps free. What
   * was allocated after them found nothing: every pass's beam was dropped with its light, at 1M
   * paths too, and the volume table and the auto radius's read were missing (M3.5.GV B4, GF-B item
   * 1a). With Volume Caustics the reserved pass's volume photons and beam fit the room with its
   * arrays (every record a volume photon). CYCLES_PHOTON_GPU_RESERVE_OLD=1 (a debug setting)
   * reserves as before, so that tests can still make a beam outgrow its memory (the suite's
   * viewport session gfvol). */
  static const bool reserve_old = []() {
    const char *value = getenv("CYCLES_PHOTON_GPU_RESERVE_OLD");
    return value && atoi(value) != 0;
  }();
  const bool reserve_volume = volume && !reserve_old;
  /* M3.13.T3-D: even the largest first family must fit, as on the CPU. */
  const size_t minimum = split_settings_.enabled() ? PHOTON_SPLIT_N_MAX * PHOTON_GPU_KEY_STRIDE :
                                                     65536;
  size_t max_capacity = std::min(std::max(room / pass_bytes_per_photon(), minimum),
                                 PHOTON_GPU_MAX_STORED);
  if (reserve_volume) {
    size_t lo = minimum;
    size_t hi = max(max_capacity, lo);
    while (lo < hi) {
      const size_t mid = lo + (hi - lo + 1) / 2;
      if (mid * pass_bytes_per_photon() + volume_reserve_bytes(mid) <= room) {
        lo = mid;
      }
      else {
        hi = mid - 1;
      }
    }
    max_capacity = lo;
  }
  const size_t capacity = std::min(std::max(size_t(num_paths) / 16, minimum), max_capacity);
  /* With map memory for the maps of one render call of passes of that size. */
  alloc_pass_arrays(capacity);
  if (volume) {
    /* Volume Caustics: volume map memory and a beam acceleration structure's build for passes of
     * as many volume photons, claimed with the rest: as many maps as the map budget holds where the
     * device has the memory, and at least one, which the room above holds. */
    alloc_volume_map_memory_for(capacity, beam_chunk_clusters());
    int chunk = 0;
    if (!reserve_volume) {
      alloc_volume_accel_scratch(capacity, chunk);
    }
    else {
      if (map_volume_photons_.data_size < capacity) {
        map_volume_photons_.alloc_to_device(capacity, false);
      }
      claim_volume_reserve(capacity);
    }
  }
  if (!reserve_old) {
    /* The table of the scene's homogeneous volumes (trace_pass()), a few KB. */
    if (volume_slots_ > 0 && volume_keys_.size() < volume_slots_) {
      volume_keys_.alloc(volume_slots_);
      queue_->zero_to_device(volume_keys_);
      volume_keys_uploaded_ = false;
    }
    if (volume_slots_ > 0 && volume_coeffs_.data_size < volume_slots_) {
      volume_coeffs_.free();
      volume_coeffs_.alloc_to_device(volume_slots_, false);
    }
    /* Radius Mode Auto's read of pass 1's photons, 2 MB. */
    if (auto_radius_records_.size() < PHOTON_GPU_AUTO_RADIUS_CHUNK) {
      auto_radius_records_.alloc(PHOTON_GPU_AUTO_RADIUS_CHUNK);
      queue_->zero_to_device(auto_radius_records_);
    }
  }
  LOG_INFO << "Caustic photons (GPU): reserved beside the arrays"
           << (reserve_old ? " (CYCLES_PHOTON_GPU_RESERVE_OLD: as before M3.5.GF-B)" : "") << ": "
           << (volume ? string_printf("volume photons for %zu, ", map_volume_photons_.data_size) +
                            "the beam's build scratch (" +
                            string_human_readable_size(volume_accel_temp_.memory_size() +
                                                       volume_aabbs_.memory_size() +
                                                       volume_accel_chunk_.memory_size()) +
                            ") and output (" +
                            string_human_readable_size(map_volume_accel_.memory_size()) + "), " :
                        string())
           << "the table of " << volume_keys_.size() << " homogeneous volume slots, the auto radius's read ("
           << string_human_readable_size(auto_radius_records_.memory_size()) << ")";
  map_budget_ = budget / map_share;
  reserved_capacity_ = capacity_;
  reserved_batch_capacity_ = batch_capacity_;
  reserved_map_photons_ = map_photons_.data_size;
  reserved_map_cells_ = map_cells_.data_size;
  reserved_histogram_ = histogram_.data_size;
  LOG_INFO << "Caustic photons (GPU): memory for " << capacity << " photons per pass, "
           << map_photons_.data_size / capacity << " maps of that size and " << batch_capacity_
           << " photons per batch reserved"
           << (volume ? string_printf(", volume photons for %zu maps of that size",
                                      map_volume_photons_.data_size / capacity) :
                        string())
           << ", " << string_human_readable_size(memory_size()) << " with the kernels' stack"
           << " (photon budget " << string_human_readable_size(budget_) << ", "
           << string_human_readable_size(denoiser_room_) << " kept free for the denoiser)";
}

size_t PhotonCausticsGPU::memory_size()
{
  size_t size = 0;
  device_memory *mems[] = {&split_,
                           &split_events_,
                           &split_children_,
                           &split_sort_,
                           &split_left_,
                           &batch_photons_,
                           &batch_keys_,
                           &batch_keys_b_,
                           &batch_order_,
                           &batch_order_b_,
                           &pass_photons_,
                           &keys_,
                           &keys_b_,
                           &values_,
                           &values_b_,
                           &map_photons_,
                           &map_cells_,
                           &map_volume_photons_,
                           &map_volume_accel_,
                           &volume_aabbs_,
                           &volume_accel_temp_,
                           &volume_accel_chunk_,
                           &bounds_partials_,
                           &histogram_,
                           &path_counts_,
                           &path_offsets_,
                           &path_perm_,
                           &path_sort_keys_,
                           &path_sort_keys_b_,
                           &path_sort_order_b_,
                           &caustic_pixels_,
                           &cache_photons_,
                           &cache_cells_,
                           &cache_volume_photons_,
                           &cache_accel_,
                           &volume_keys_,
                           &volume_coeffs_,
                           &auto_radius_records_};
  for (device_memory *mem : mems) {
    size += mem->memory_size();
  }
  for (const unique_ptr<device_only_memory<uint>> &sums : scan_block_sums_) {
    size += sums->memory_size();
  }
  return size + guide_memory_size() + launch_memory_;
}

size_t PhotonCausticsGPU::guide_memory_size()
{
  size_t size = 0;
  device_memory *mems[] = {&guide_slot_,
                           &guide_trained_,
                           &guide_weight_,
                           &guide_tables_,
                           &path_words_,
                           &pass_words_,
                           &map_words_,
                           &guide_credit_,
                           &guide_share_,
                           &guide_emitted_,
                           &guide_emitted_sync_};
  for (device_memory *mem : mems) {
    size += mem->memory_size();
  }
  return size;
}

/* Copies to the device go through the queue: ordered before the kernels launched after them on
 * its stream, which a device copy's return doesn't guarantee (for pageable host memory the copy
 * may still be under way). */
template<typename T>
static void photon_upload(DeviceQueue *queue, device_vector<T> &v, const T *src, const int num)
{
  T *dst = v.alloc(max(num, 1));
  if (num > 0) {
    std::copy(src, src + num, dst);
  }
  else {
    *dst = T();
  }
  queue->copy_to_device(v);
}

/* --------------------------------------------------------------------------------------------
 * Guiding (M3.7.T3; kernel/integrator/photon_caustics_types.h, "Guiding"). The host learns from
 * integer counters (PhotonCausticsPass::guide_update()). On the device, kernels of the photon
 * binary count them (kernel_photon.cu, "Guiding"): the paths emitted per table cell from one word
 * a batch path, never in the trace, whose emission is sampled more than once (the key launch, a
 * batch traced again); the gathers' credits through one word a stored photon, which follows its
 * record from the batch into the pass arrays and the map. A pass without the memory for that is
 * traced and gathered the same and isn't counted, which the host's update allows for any pass. */

size_t PhotonCausticsGPU::guide_cells() const
{
  return size_t(guide_num_emitters_) * size_t(guide_num_casters_) * PHOTON_GUIDE_CELLS;
}

void PhotonCausticsGPU::use_guide_kernels(const bool guide)
{
  /* Which pair of photon modules and binaries the launches that follow run: those with Guiding's
   * code, or those without it (OptiXDevice::photon_const_copy_to()). Code compiled into a kernel
   * costs the paths that never run it, so a pass emitted without Guiding and a render call that
   * counts nothing run what a render with Guiding off runs, at its cost (M3.7.T3 run 21: the 16
   * passes of the map cache took 2 to 4 % longer in the guided modules). The device keeps the
   * last choice and has one pair only with Guiding off. */
  if (!use_guiding_) {
    return;
  }
  int use_guide = int(guide);
  device_->const_copy_to("photon_guide_kernels", &use_guide, sizeof(use_guide));
}

void PhotonCausticsGPU::use_split_kernel(const bool split)
{
  if (split_settings_.enabled()) {
    int use_split = int(split);
    device_->const_copy_to("photon_split_kernel", &use_split, sizeof(use_split));
  }
}

int PhotonCausticsGPU::guide_counted_maps() const
{
  int counted = 0;
  for (int i = 0; i < num_maps_ && i < int(guide_maps_.size()); i++) {
    counted += int(guide_maps_[i].counted);
  }
  return counted;
}

PhotonCausticsGPU::GuideMap &PhotonCausticsGPU::guide_map(const int index)
{
  if (guide_maps_.size() <= size_t(index)) {
    guide_maps_.resize(size_t(index) + 1);
  }
  return guide_maps_[index];
}

/* Whether the emitters' pick, aim shares or tables differ from the device's (the host copies of
 * the uploads): an update of the host's ran. */
bool PhotonCausticsGPU::guide_emit_changed(const KernelPhotonEmit &emit) const
{
  const size_t num_lights = size_t(emit.num_lights);
  const size_t num_emitters = size_t(emit.guide_num_emitters);
  const size_t num_tables = num_emitters * size_t(emit.num_casters);
  if (light_cdf_.size() != num_lights + 1 || light_aim_probability_.size() != num_lights ||
      guide_trained_.size() != num_emitters || guide_weight_.size() != num_tables ||
      guide_tables_.size() != num_tables)
  {
    return true;
  }
  return memcmp(light_cdf_.data(), emit.light_cdf, (num_lights + 1) * sizeof(float)) != 0 ||
         memcmp(light_aim_probability_.data(),
                emit.light_aim_probability,
                num_lights * sizeof(float)) != 0 ||
         memcmp(guide_trained_.data(), emit.guide_trained, num_emitters * sizeof(int)) != 0 ||
         memcmp(guide_weight_.data(), emit.guide_weight, num_tables * sizeof(float)) != 0 ||
         memcmp(guide_tables_.data(),
                emit.guide_tables,
                num_tables * sizeof(KernelPhotonGuideTable)) != 0;
}

/* The emitters' tables to the device. False without the memory for them: the pass then emits as
 * without Guiding. */
bool PhotonCausticsGPU::guide_upload(const KernelPhotonEmit &emit)
{
  const int num_emitters = emit.guide_num_emitters;
  const int num_tables = num_emitters * emit.num_casters;
  if (guide_slot_.size() != size_t(emit.num_lights) ||
      guide_trained_.size() != size_t(num_emitters) || guide_tables_.size() != size_t(num_tables))
  {
    const size_t bytes = size_t(emit.num_lights + num_emitters) * sizeof(int) +
                         size_t(num_tables) * (sizeof(float) + sizeof(KernelPhotonGuideTable));
    if (!device_has_memory(bytes)) {
      return false;
    }
    /* Other sizes: another scene's. Nothing of the last render still reads the old arrays. */
    queue_->synchronize();
  }
  photon_upload(queue_, guide_slot_, emit.guide_slot, emit.num_lights);
  photon_upload(queue_, guide_trained_, emit.guide_trained, num_emitters);
  photon_upload(queue_, guide_weight_, emit.guide_weight, num_tables);
  photon_upload(queue_, guide_tables_, emit.guide_tables, num_tables);
  return !device_->have_error();
}

/* The counters and the words of a counted pass, for the emitters and casters of `emit`, batches
 * of up to max_batch_paths paths, the pass arrays and the map memory as they are now. Grown here
 * only (the photon arrays keep their own policies), never while a map of the call reads them.
 * False without the memory: the pass isn't counted. */
bool PhotonCausticsGPU::guide_ensure_arrays(const KernelPhotonEmit &emit,
                                            const int max_batch_paths)
{
  const int num_emitters = emit.guide_num_emitters;
  const int num_casters = emit.num_casters;
  const size_t cells = size_t(num_emitters) * size_t(num_casters) * PHOTON_GUIDE_CELLS;
  const size_t num_credit = cells * PHOTON_GUIDE_SUMS;
  const size_t num_share = size_t(num_emitters) * PHOTON_GUIDE_RHO_BINS *
                           PHOTON_GUIDE_SHARE_STRIDE;
  const size_t num_emitted = cells * size_t(max_maps());
  const bool in_use = guide_counted_maps() > 0;
  if (guide_num_emitters_ != num_emitters || guide_num_casters_ != num_casters ||
      guide_credit_.size() != num_credit || guide_share_.size() != num_share ||
      guide_emitted_.size() != num_emitted || guide_emitted_sync_.size() != cells)
  {
    /* Other emitters or casters are another render's (PhotonCausticsPass::guide_begin_pass()
     * starts anew), and the last call's credits were pulled. */
    const size_t bytes = (num_credit + num_share) * sizeof(uint64_t) +
                         (num_emitted + cells) * sizeof(uint);
    if (in_use || !device_has_memory(bytes)) {
      return false;
    }
    queue_->synchronize();
    guide_credit_.alloc(num_credit);
    guide_share_.alloc(num_share);
    guide_emitted_.alloc(num_emitted);
    guide_emitted_sync_.alloc(cells);
    queue_->zero_to_device(guide_credit_);
    queue_->zero_to_device(guide_share_);
    queue_->zero_to_device(guide_emitted_);
    queue_->zero_to_device(guide_emitted_sync_);
    guide_num_emitters_ = num_emitters;
    guide_num_casters_ = num_casters;
    if (device_->have_error()) {
      return false;
    }
  }
  const size_t want_paths = size_t(max(max_batch_paths, 1));
  const size_t want_pass = capacity_;
  const size_t want_map = map_photons_.data_size;
  const bool grow_paths = path_words_.data_size < want_paths;
  const bool grow_pass = pass_words_.data_size < want_pass;
  const bool grow_map = map_words_.data_size < want_map;
  if (grow_paths || grow_pass || grow_map) {
    const size_t bytes = ((grow_paths ? want_paths : 0) + (grow_pass ? want_pass : 0) +
                          (grow_map ? want_map : 0)) *
                         sizeof(uint);
    /* The call's counted maps read their words in map_words_. */
    if ((grow_map && in_use) || !device_has_memory(bytes)) {
      return false;
    }
    /* Kernels of a pass attempt that was given up may still write the old arrays. */
    queue_->synchronize();
    if (grow_paths) {
      path_words_.alloc_to_device(want_paths, false);
    }
    if (grow_pass) {
      pass_words_.alloc_to_device(want_pass, false);
    }
    if (grow_map) {
      map_words_.alloc_to_device(want_map, false);
    }
    if (device_->have_error()) {
      return false;
    }
  }
  return true;
}

/* A map's words and counters for its gathers' credits (words_base: its first record in the map
 * memory), or none for a map that isn't counted. */
void PhotonCausticsGPU::guide_set_map(KernelPhotonMap &map,
                                      const bool counted,
                                      const size_t words_base) const
{
  if (counted) {
    map.guide_words = (const uint *)map_words_.device_pointer + words_base;
    map.guide_credit = (uint64_t *)guide_credit_.device_pointer;
    map.guide_share = (uint64_t *)guide_share_.device_pointer;
    map.guide_num_emitters = guide_num_emitters_;
    map.guide_num_casters = guide_num_casters_;
  }
  else {
    map.guide_words = nullptr;
    map.guide_credit = nullptr;
    map.guide_share = nullptr;
    map.guide_num_emitters = 0;
    map.guide_num_casters = 0;
  }
}

/* Count the first num_paths batch paths of the batch traced last, from their words: into the
 * block at d_emitted, or with paths_per_pass into the block of each path's pass from there on
 * (photon_guide_emitted). */
void PhotonCausticsGPU::guide_enqueue_emitted(const int num_paths,
                                              const int paths_per_pass,
                                              const device_ptr d_emitted)
{
  device_ptr d_words = path_words_.device_pointer;
  device_ptr d_out = d_emitted;
  int n = num_paths;
  int per_pass = paths_per_pass;
  int block_stride = int(guide_cells());
  int num_emitters = guide_num_emitters_;
  int num_casters = guide_num_casters_;
  const DeviceKernelArguments args(
      &d_words, &n, &per_pass, &d_out, &block_stride, &num_emitters, &num_casters);
  queue_->enqueue(DEVICE_KERNEL_PHOTON_GUIDE_EMITTED, n, args);
}

/* Whether the pass build_map() builds is counted: traced with words, all the photons it kept
 * still here (a pass whose map found no memory is left out), and not built into the map cache's
 * memory, whose maps outlive the call's words (a kept map's pass isn't counted when it is used
 * either). */
bool PhotonCausticsGPU::guide_pending_counted(const bool to_cache, const size_t num_photons) const
{
  return pending_guide_ && !to_cache && num_photons == pending_guide_stored_;
}

/* Guiding (M3.7.VF): the grid table of a pass of num_paths paths and num_surface surface photons.
 * Guiding's credit picks a photon among the records a gather visits in slot order, so the table's
 * size picks the photon. A table sized from the pass's own count (synchronous) or from the fast
 * path's estimate (fast_ratio_, raised call by call) would make the credits, and the passes emitted
 * from them, depend on how the passes fall into render calls. A counted pass's table follows the
 * photons per path of the pass that measured the room after the last reset (synchronous in every
 * grouping) instead. Any table holds any number of photons (records sorted by slot); its size only
 * sets the slots' sharing. Passes not counted, kept maps and Volume Caustics (every pass
 * synchronous) keep their own count's table. */
size_t PhotonCausticsGPU::counted_table_size(const size_t num_surface,
                                             const bool counted,
                                             const int num_paths) const
{
  if (!counted || use_volume_ || table_paths_ <= 0 || num_paths <= 0) {
    return photon_grid_table_size(num_surface);
  }
  /* Integer arithmetic, rounded up: 2^30 photons times 10^8 paths holds in 64 bits (D59). */
  const uint64_t scaled = (uint64_t(table_stored_) * uint64_t(num_paths) + uint64_t(table_paths_) -
                           1) /
                          uint64_t(table_paths_);
  return photon_grid_table_size(size_t(scaled));
}

/* photon_grid_gather for the pass's words: the surface photons' words in the order of the map's
 * records, at the map's place in the map memory. False without the memory. */
bool PhotonCausticsGPU::guide_gather_words(const device_ptr d_order, const size_t num_surface)
{
  if (map_words_.data_size < map_photons_.data_size) {
    /* The map memory grew for this map, the call's first (alloc_map_memory_for()). */
    if (guide_counted_maps() > 0 || !device_has_memory(map_photons_.data_size * sizeof(uint))) {
      return false;
    }
    queue_->synchronize();
    map_words_.alloc_to_device(map_photons_.data_size, false);
    if (device_->have_error()) {
      return false;
    }
  }
  device_ptr d_in = pass_words_.device_pointer;
  device_ptr d_order_in = d_order;
  device_ptr d_out = map_words_.device_pointer + map_photons_used_ * sizeof(uint);
  int n = int(num_surface);
  const DeviceKernelArguments args(&d_in, &d_order_in, &d_out, &n);
  queue_->enqueue(DEVICE_KERNEL_PHOTON_GUIDE_GATHER_WORDS, n, args);
  return !device_->have_error();
}

/* The map build_map() builds as the call's next: its words, and what the host gets for it. */
void PhotonCausticsGPU::guide_finish_map(KernelPhotonMap &map,
                                         const bool counted,
                                         const size_t num_photons,
                                         const size_t num_surface)
{
  guide_set_map(map, counted && num_surface > 0, map_photons_used_);
  GuideMap &guide = guide_map(num_maps_);
  guide = GuideMap();
  if (counted) {
    guide.counted = true;
    guide.num_paths = pending_guide_paths_;
    /* M3.13.T3-D: Guiding estimates yield from parents alone. */
    guide.num_stored = pending_split_ ? split_log_.num_parent_records : num_photons;
    guide.emitted = pending_guide_emitted_;
  }
}

void PhotonCausticsGPU::guide_pull(PhotonCausticsPass &pass)
{
  const int counted = guide_counted_maps();
  if (counted == 0) {
    guide_maps_.clear();
    return;
  }
  /* The call's samples have rendered: their credits, and zero for the next call's. */
  queue_->copy_from_device(guide_credit_);
  queue_->copy_from_device(guide_share_);
  queue_->zero_to_device(guide_credit_);
  queue_->zero_to_device(guide_share_);
  if (!queue_->synchronize()) {
    guide_maps_.clear();
    return;
  }
  pass.guide_add_credits(
      guide_credit_.data(), guide_credit_.size(), guide_share_.data(), guide_share_.size());
  for (int i = 0; i < num_maps_ && i < int(guide_maps_.size()); i++) {
    const GuideMap &guide = guide_maps_[i];
    if (guide.counted) {
      pass.guide_add_emitted(guide.emitted.data(), guide.emitted.size());
      pass.guide_end_pass(guide.num_paths, guide.num_stored);
    }
  }
  /* At debug level: the memory stage's toggle row reads it (M3.7.T3F). */
  LOG_DEBUG << "Caustic photons (GPU): Guiding: " << counted << " of the call's " << num_maps_
            << " maps counted";
  guide_maps_.clear();
}

void PhotonCausticsGPU::scan(const device_ptr in,
                             const device_ptr out,
                             const int n,
                             const int level)
{
  if (n <= 0) {
    return;
  }
  const int tiles = divide_up_int(n, PHOTON_GPU_SCAN_TILE);
  while (int(scan_block_sums_.size()) <= level) {
    scan_block_sums_.push_back(make_unique<device_only_memory<uint>>(device_, "photon_scan_sums"));
  }
  device_only_memory<uint> &sums = *scan_block_sums_[level];
  sums.alloc_to_device(size_t(tiles), false);
  device_ptr d_sums = sums.device_pointer;
  {
    device_ptr d_in = in;
    device_ptr d_out = out;
    int num = n;
    const DeviceKernelArguments args(&d_in, &d_out, &d_sums, &num);
    queue_->enqueue(DEVICE_KERNEL_PHOTON_SCAN_TILES, tiles * PHOTON_GPU_BLOCK_SIZE, args);
  }
  if (tiles > 1) {
    scan(d_sums, d_sums, tiles, level + 1);
    device_ptr d_out = out;
    int num = n;
    const DeviceKernelArguments args(&d_out, &d_sums, &num);
    queue_->enqueue(DEVICE_KERNEL_PHOTON_SCAN_ADD, n, args);
  }
}

void PhotonCausticsGPU::scan_reserve(int n)
{
  for (int level = 0; n > 0; level++) {
    const int tiles = divide_up_int(n, PHOTON_GPU_SCAN_TILE);
    while (int(scan_block_sums_.size()) <= level) {
      scan_block_sums_.push_back(
          make_unique<device_only_memory<uint>>(device_, "photon_scan_sums"));
    }
    scan_block_sums_[level]->alloc_to_device(size_t(tiles), false);
    if (tiles <= 1) {
      break;
    }
    n = tiles;
  }
}

device_ptr PhotonCausticsGPU::sort_batch_paths(const uint path_offset,
                                               const int num_paths,
                                               const device_ptr d_emits,
                                               const uint paths_per_pass)
{
  if (path_sort_chunk_ == 0 || num_paths <= PHOTON_GPU_SORT_MIN_PATHS ||
      size_t(num_paths) > path_perm_.data_size)
  {
    return 0;
  }
  if (d_emits != 0 && num_paths > PHOTON_GPU_SORT_CHUNK) {
    /* A chunk's key launch names its first path by path_offset, which a batch of several passes
     * can't (KernelPhotonBatch::emits); such batches are one chunk (PHOTON_GPU_FAST_MAX_PATHS). */
    return 0;
  }
  KernelPhotonBatch &batch = *batch_.data();
  for (int base = 0; base < num_paths; base += PHOTON_GPU_SORT_CHUNK) {
    int n = min(num_paths - base, PHOTON_GPU_SORT_CHUNK);
    /* The key launch: the trace kernel with sort_keys set ends each path after its emission
     * sample (photon_gpu_sort_key_store()). It stores no photon; a miss of the image cache in a
     * light's shader is counted in the synchronous trace's counters, which that trace zeroes
     * before it reads them, and costs that path a good key only. */
    batch.photons = (KernelPhotonGPU *)batch_photons_.device_pointer;
    batch.keys = (uint *)batch_keys_.device_pointer;
    batch.counters = (uint *)counters_.device_pointer;
    batch.capacity = uint(batch_capacity_);
    batch.path_offset = path_offset + uint(base);
    batch.path_counts = nullptr;
    batch.emits = (const KernelPhotonEmit *)d_emits;
    batch.paths_per_pass = paths_per_pass;
    batch.sort_layout = uint(photon_gpu_sort_setting());
    batch.sort_narrow_tan = photon_gpu_sort_narrow_tan();
    batch.sort_keys = (uint *)path_sort_keys_.device_pointer;
    batch.perm = nullptr;
    batch.guide_words = nullptr;
    batch.split = nullptr;
    queue_->copy_to_device(batch_);
    {
      device_ptr d_null = 0;
      const DeviceKernelArguments args(&d_null);
      queue_->enqueue(DEVICE_KERNEL_INTEGRATOR_PHOTON_TRACE, n, args);
    }
    /* The chunk's paths by key: the order's values are the paths' indices in the chunk. All 32
     * bits are four passes, which end in the first buffers: the order's own. */
    device_ptr d_keys = path_sort_keys_.device_pointer;
    device_ptr d_keys_b = path_sort_keys_b_.device_pointer;
    device_ptr d_order = path_perm_.device_pointer + size_t(base) * sizeof(uint);
    device_ptr d_order_b = path_sort_order_b_.device_pointer;
    {
      const DeviceKernelArguments args(&d_order, &n);
      queue_->enqueue(DEVICE_KERNEL_PHOTON_IOTA, n, args);
    }
    if (sort_pairs(d_keys, d_order, d_keys_b, d_order_b, n, 32)) {
      /* Never with four passes; an order left in the second buffers isn't one to trace by. */
      return 0;
    }
  }
  return path_perm_.device_pointer;
}

bool PhotonCausticsGPU::sort_pairs(const device_ptr keys_a,
                                   const device_ptr values_a,
                                   const device_ptr keys_b,
                                   const device_ptr values_b,
                                   const int n,
                                   const int bits)
{
  if (n <= 1) {
    return false;
  }
  const int num_tiles = divide_up_int(n, PHOTON_GPU_SORT_TILE);
  if (histogram_.data_size < size_t(PHOTON_GPU_SORT_RADIX) * num_tiles) {
    histogram_.alloc_to_device(size_t(PHOTON_GPU_SORT_RADIX) * num_tiles + 1, false);
  }
  device_ptr d_hist = histogram_.device_pointer;
  bool in_b = false;
  for (int shift = 0; shift < bits; shift += 8) {
    device_ptr k_in = in_b ? keys_b : keys_a;
    device_ptr v_in = in_b ? values_b : values_a;
    device_ptr k_out = in_b ? keys_a : keys_b;
    device_ptr v_out = in_b ? values_a : values_b;
    int num = n;
    int s = shift;
    int tiles = num_tiles;
    {
      const DeviceKernelArguments args(&k_in, &num, &s, &tiles, &d_hist);
      queue_->enqueue(DEVICE_KERNEL_PHOTON_SORT_HISTOGRAM, tiles * PHOTON_GPU_BLOCK_SIZE, args);
    }
    scan(d_hist, d_hist, PHOTON_GPU_SORT_RADIX * num_tiles);
    {
      const DeviceKernelArguments args(&k_in, &v_in, &k_out, &v_out, &num, &s, &tiles, &d_hist);
      queue_->enqueue(DEVICE_KERNEL_PHOTON_SORT_SCATTER, tiles * PHOTON_GPU_BLOCK_SIZE, args);
    }
    in_b = !in_b;
  }
  return in_b;
}

bool PhotonCausticsGPU::trace_batch(const uint path_offset,
                                    const int num_paths,
                                    const size_t out_base,
                                    PhotonPassGPUStats &stats,
                                    size_t &r_num_stored,
                                    bool &r_output_full)
{
  r_num_stored = 0;
  r_output_full = false;
  batch_cancelled_ = false;
  /* Guiding: the pass's key launches and trace run the pair it needs. */
  use_guide_kernels(pass_guide_kernels_);
  use_split_kernel(pending_split_);
  /* A batch traced again (an image cache miss, a larger output): a cancel check between the two
   * launches (M3.VPF); on a cancel the caller abandons the pass. */
  const auto retry_cancelled = [&]() {
    batch_cancelled_ = cancel_check_ != nullptr &&
                       cancel_check_->requested(time_dt(), "GPU trace chunk, traced again");
    return batch_cancelled_;
  };
  KernelPhotonBatch &batch = *batch_.data();
  const bool split = pending_split_;
  const bool parent = split && !split_child_;
  /* A split pass is a group of one. Use the fast path's scan and scatter where
   * possible. A short output still needs sorted keys for batch_paths_fitting(). */
  const bool fast = parent && !getenv("CYCLES_PHOTON_GPU_SYNC") &&
                    size_t(num_paths) <= path_counts_.data_size;
  uint num_batch = 0;
  device_ptr d_perm = 0;
  for (int attempt = 0;; attempt++) {
    /* The free device memory around a pass's first launch: whether it took the room of its
     * stack's local memory anew (reserve_launch_memory(), launch_room_seen()). Read before the
     * key launches of the paths' order, which are launches of the same pipeline. */
    const bool log_memory = LOG_IS_ON(LOG_LEVEL_TRACE);
    const bool measure = log_memory || (path_offset == 0 && attempt == 0);
    size_t total = 0;
    size_t free_before_launch = 0;
    if (measure) {
      memory_info(total, free_before_launch);
    }
    if (attempt == 0) {
      /* The sorted megakernel: the batch's paths in the order of their emission keys. A batch
       * traced again keeps its order. */
      if (!split_child_) {
        d_perm = sort_batch_paths(path_offset, num_paths, 0, 0);
      }
    }

    batch.photons = (KernelPhotonGPU *)batch_photons_.device_pointer;
    batch.keys = (uint *)batch_keys_.device_pointer;
    batch.counters = (uint *)counters_.device_pointer;
    batch.capacity = uint(batch_capacity_);
    batch.path_offset = path_offset;
    /* One pass, the photon_emit launch parameter's (the host memory of batch_ isn't constructed). */
    batch.path_counts = nullptr;
    batch.emits = nullptr;
    batch.paths_per_pass = 0;
    batch.sort_layout = 0;
    batch.sort_keys = nullptr;
    batch.perm = (const uint *)d_perm;
    /* Guiding: a counted pass's paths leave their words (trace_pass()). */
    batch.guide_words = pass_guide_ && !split_child_ ? (uint *)path_words_.device_pointer :
                                                       nullptr;
    batch.split = nullptr;
    if (split) {
      KernelPhotonSplit &s = *split_.data();
      s.mode = parent ? PHOTON_SPLIT_PARENT : PHOTON_SPLIT_CHILD;
      s.capacity = uint(split_events_.size());
      s.events = (PhotonSplitEvent *)split_events_.device_pointer;
      if (parent && s.left) {
        queue_->zero_to_device(split_left_);
      }
      if (fast) {
        batch.path_counts = (uint *)path_counts_.device_pointer;
      }
      queue_->copy_to_device(split_);
      batch.split = (KernelPhotonSplit *)split_.device_pointer;
    }
    queue_->copy_to_device(batch_);
    queue_->zero_to_device(counters_);

    device_ptr d_null = 0;
    const DeviceKernelArguments args(&d_null);
    queue_->enqueue(DEVICE_KERNEL_INTEGRATOR_PHOTON_TRACE, num_paths, args);

    queue_->copy_from_device(counters_);
    if (!queue_->synchronize()) {
      return false;
    }
    sim_cut_lifted_ = false;
    if (measure) {
      size_t free_after_launch = 0;
      memory_info(total, free_after_launch);
      /* The first launch on grown pass arrays may commit the memory they took, and on Windows the
       * free memory then falls by a cut of several GB, after rising as much where the arrays
       * shrank (the cut comes back with the memory resize_pass_arrays() gave back and leaves again
       * when a launch touches the new arrays). Such a fall isn't the launches' stack taken anew:
       * keeping that room free from then on shrank the arrays a second time, by 12-15 %, though
       * every later launch read the same free memory before and after it (M3.8.G1 run 4). The same
       * fall follows any shrink, at the first launch of the pass traced again (run 5), so
       * launch_room_seen() takes only a fall the size of the room. */
      launch_room_seen(free_before_launch, free_after_launch);
      LOG_TRACE << "Caustic photons (GPU): free memory "
                << string_human_readable_size(free_before_launch)
                << " before the photon trace launch of paths " << path_offset << " to "
                << path_offset + uint(num_paths) << ", "
                << string_human_readable_size(free_after_launch) << " after it";
      if (growth_unsettled_) {
        /* The first launch on grown pass arrays (grow_pass_arrays()): the driver may count the
         * memory they took only now. Where the free memory is short, the arrays shrink and the
         * pass is traced again (trace_pass()); this launch traced few paths. */
        growth_unsettled_ = false;
        /* A driver that takes the launches' room anew takes it at every launch, this one too, and
         * device_reserve() keeps it free already: not hidden memory (M3.5.T0F-C, review minor 1). */
        const size_t room = launch_room_needed_ ? launch_room_bytes_ : 0;
        hidden_memory_seen(free_before_launch,
                           free_after_launch,
                           room,
                           "the first photon trace launch after the photon arrays grew");
        if (capacity_ > growth_floor_ && device_memory_short() > 0) {
          memory_short_ = true;
          return !device_->have_error();
        }
      }
    }
    const uint *counters = counters_.data();
    if (counters[PHOTON_GPU_COUNTER_CACHE_MISS] != 0 && attempt < PHOTON_GPU_MAX_CACHE_RETRIES) {
      /* Shading missed the image cache: load the tiles and trace the batch again. */
      LOG_DEBUG << "Caustic photons (GPU): image cache miss in the photon trace, tracing the "
                   "batch again";
      device_->image_load_requested_gpu(*queue_);
      stats.num_retraced++;
      if (retry_cancelled()) {
        return true;
      }
      continue;
    }
    if (parent && counters[PHOTON_GPU_COUNTER_CACHE_MISS]) {
      /* B9 R-1: after the last retry a replay might see different tiles.
       * Leave every parent in this batch at full power. */
      counters_.data()[PHOTON_SPLIT_EVENTS] = 0;
    }
    if (split_child_ && counters[PHOTON_SPLIT_MISMATCH] && split_settings_.verify) {
      device_->set_error("Caustic photons: split prefix mismatch");
      return false;
    }
    if (parent && counters[PHOTON_SPLIT_EVENTS] > split_events_.size()) {
      const size_t want = counters[PHOTON_SPLIT_EVENTS];
      if (!device_has_memory((want - split_events_.size()) * sizeof(PhotonSplitEvent))) {
        r_output_full = true;
        return true;
      }
      split_events_.alloc(want);
      queue_->zero_to_device(split_events_);
      stats.num_retraced++;
      if (retry_cancelled()) {
        return true;
      }
      continue;
    }
    num_batch = counters[PHOTON_GPU_COUNTER_STORED];
    if (num_batch > batch_capacity_) {
      /* The batch stored more photons than its output holds: grow it and trace the batch again,
       * or if the memory doesn't allow, let the caller trace fewer paths per batch. The smallest
       * batch always fits (reserve()). */
      const size_t capacity = size_t(num_batch) + num_batch / 4;
      if (!device_has_memory((capacity - batch_capacity_) * batch_bytes_per_photon())) {
        r_output_full = true;
        return true;
      }
      if (!alloc_batch_output(capacity)) {
        return false;
      }
      LOG_DEBUG << "Caustic photons (GPU): batch output grown to " << batch_capacity_
                << " photons";
      /* Larger batches may fit again from the next batch on. */
      batch_paths_limit_ = 0;
      stats.num_retraced++;
      if (retry_cancelled()) {
        return true;
      }
      continue;
    }
    stats.num_capped += int(counters[PHOTON_GPU_COUNTER_CAPPED]);
    stats.path_max = max(stats.path_max, counters[PHOTON_GPU_COUNTER_PATH_MAX]);
    break;
  }
  r_num_stored = num_batch;
  const uint events = parent ? counters_.data()[PHOTON_SPLIT_EVENTS] : 0;
  if (parent && split_.data()->left) {
    split_left_.copy_from_device();
    const uint *left = split_left_.data();
    split_log_.left_inside += left[0];
    split_log_.left_light += left[1];
    split_log_.left_later += left[2];
    split_log_.left_volume += left[3];
    split_log_.left_translucent += left[4];
  }
  if (fast && num_batch && out_base + num_batch <= split_limit_) {
    device_ptr offsets = path_offsets_.device_pointer;
    scan(path_counts_.device_pointer, offsets, num_paths);
    device_ptr records = batch_photons_.device_pointer;
    device_ptr keys = batch_keys_.device_pointer;
    device_ptr counts = counters_.device_pointer;
    device_ptr out = pass_photons_.device_pointer + out_base * sizeof(KernelPhotonGPU);
    int paths = num_paths;
    const int room = int(num_batch);
    const DeviceKernelArguments args(
        &records, &keys, &counts, &room, &offsets, &out, &room, &paths);
    queue_->enqueue(DEVICE_KERNEL_PHOTON_PATH_SCATTER, int(num_batch), args);
    if (pass_guide_) {
      device_ptr words = path_words_.device_pointer;
      device_ptr dst = pass_words_.device_pointer + out_base * sizeof(uint);
      const DeviceKernelArguments word_args(
          &keys, &counts, &room, &words, &offsets, &dst, &room, &paths);
      queue_->enqueue(DEVICE_KERNEL_PHOTON_GUIDE_WORDS, int(num_batch), word_args);
    }
    return split_collect(events, out_base, num_batch, offsets);
  }
  if (num_batch == 0) {
    if (events) {
      return split_collect(events, out_base, 0, 0);
    }
    return !device_->have_error();
  }

  /* Path order: the batch's photons sorted by their keys (batch path, then photon), all 32 bits so
   * that the sorted keys end in batch_keys_ (four passes), then into the pass array at out_base,
   * as many as it holds. */
  device_ptr d_keys = batch_keys_.device_pointer;
  device_ptr d_keys_b = batch_keys_b_.device_pointer;
  device_ptr d_order = batch_order_.device_pointer;
  device_ptr d_order_b = batch_order_b_.device_pointer;
  int n = int(num_batch);
  {
    const DeviceKernelArguments args(&d_order, &n);
    queue_->enqueue(DEVICE_KERNEL_PHOTON_IOTA, n, args);
  }
  const bool in_b = sort_pairs(d_keys, d_order, d_keys_b, d_order_b, n, 32);
  if (in_b) {
    d_order = d_order_b;
  }
  if (out_base < capacity_) {
    device_ptr d_photons = batch_photons_.device_pointer;
    device_ptr d_out = pass_photons_.device_pointer + out_base * sizeof(KernelPhotonGPU);
    int num = int(min(size_t(num_batch), capacity_ - out_base));
    const DeviceKernelArguments args(&d_photons, &d_order, &d_out, &num);
    queue_->enqueue(DEVICE_KERNEL_PHOTON_GRID_GATHER, num, args);
    if (pass_guide_ && split_child_) {
      split_.data()->base = uint(out_base);
      split_launch(PHOTON_SPLIT_WORDS, num);
    }
    else if (pass_guide_) {
      /* Guiding: the photons' words beside them, from the sorted keys' batch paths
       * (photon_guide_words). */
      device_ptr d_sorted_keys = in_b ? d_keys_b : d_keys;
      device_ptr d_none = 0;
      device_ptr d_words = path_words_.device_pointer;
      device_ptr d_words_out = pass_words_.device_pointer + out_base * sizeof(uint);
      int zero = 0;
      const DeviceKernelArguments words_args(
          &d_sorted_keys, &d_none, &num, &d_words, &d_none, &d_words_out, &zero, &zero);
      queue_->enqueue(DEVICE_KERNEL_PHOTON_GUIDE_WORDS, num, words_args);
    }
  }
  if (events) {
    return split_collect(events, out_base, num_batch, 0);
  }
  return !device_->have_error();
}

/* The batch path boundary at or below `room` photons of the batch just traced: the batch path of
 * its photon `room` in path order, from the sorted keys around it (trace_batch()). Its paths
 * before that one fit whole; returns their photons in r_num_kept. */
int PhotonCausticsGPU::batch_paths_fitting(const size_t room, size_t &r_num_kept)
{
  /* A path has at most PHOTON_GPU_KEY_STRIDE photons, so its first is within that of `room`. */
  const size_t first = (room >= PHOTON_GPU_KEY_STRIDE) ? room - PHOTON_GPU_KEY_STRIDE : 0;
  const size_t num = room - first + 1;
  queue_->synchronize();
  batch_keys_.copy_from_device(first, 1, num);
  const uint *keys = batch_keys_.data();
  const uint path = keys[room] / PHOTON_GPU_KEY_STRIDE;
  size_t kept = room;
  while (kept > first && keys[kept - 1] / PHOTON_GPU_KEY_STRIDE == path) {
    kept--;
  }
  r_num_kept = kept;
  return int(path);
}

/* M3.13.T3-D: use the split raygen for the short event operations too, so the four
 * original modules and the camera kernels have no split code in their call graphs. */
void PhotonCausticsGPU::split_launch(const PhotonSplitLaunch mode, const int n)
{
  split_.data()->mode = mode;
  queue_->copy_to_device(split_);
  device_ptr null_ptr = 0;
  const DeviceKernelArguments args(&null_ptr);
  queue_->enqueue(DEVICE_KERNEL_INTEGRATOR_PHOTON_TRACE, n, args);
}

bool PhotonCausticsGPU::split_collect(const uint count,
                                      const size_t base,
                                      const uint stored,
                                      const device_ptr offsets)
{
  if (count == 0) {
    return !device_->have_error();
  }
  KernelPhotonSplit &s = *split_.data();
  s.base = uint(base);
  s.stored = stored;
  s.order = (uint *)offsets;
  split_launch(PHOTON_SPLIT_LOCATE, int(count));
  if (!queue_->synchronize()) {
    return false;
  }
  split_events_.copy_from_device(0, 1, count);
  auto &events = split_log_.events;
  events.insert(events.end(), split_events_.data(), split_events_.data() + count);
  return !device_->have_error();
}

/* M3.13.T3-D: close the pass before the next pass reads its sums. No lag, even
 * when several maps are rendered together. The host supplies q, never N. */
bool PhotonCausticsGPU::split_plan()
{
  PhotonSplitPassLog &log = split_log_;
  auto &events = log.events;
  std::sort(
      events.begin(), events.end(), [](const auto &a, const auto &b) { return a.path < b.path; });
  while (!events.empty() && events.back().path >= log.paths_kept) {
    events.pop_back();
  }
  log.num_events = int(events.size());
  log.budget = photon_split_budget(split_settings_, log.num_paths);
  if (events.empty()) {
    return true;
  }
  if (split_settings_.plan_cross_pass) {
    log.plan_q = split_history_.plan_q(log.pass);
  }
  for (PhotonSplitEvent &e : events) {
    if (log.plan_q.enabled) {
      e.q = log.plan_q.q(e.light, e.caster, &e.q_neutral);
      log.num_q_neutral += int(e.q_neutral);
    }
    e.n_plan_want = split_settings_.force_n ? split_settings_.force_n : e.n_want;
    /* M3.13.T3-D review item 3: reserve one path even below the largest family's
     * size. Decide from the cap before looking at the children's actual stores. */
    if (e.path == 0 && e.n_plan_want * PHOTON_GPU_KEY_STRIDE > split_limit_) {
      e.n_plan_want = 1;
    }
  }

  const size_t n = events.size();
  /* M3.13.T3-D: claim the whole plan before scaling any parent. The budget
   * counts parents too, so it bounds the children even before the scan. */
  const size_t children = size_t(log.budget);
  const auto extra = [](const size_t need, const size_t have) {
    return need > have ? need - have : 0;
  };
  const size_t growth = extra(n, split_events_.size()) * sizeof(PhotonSplitEvent) +
                        extra(4 * n, split_sort_.data_size) * sizeof(uint) +
                        extra(children, split_children_.size()) * sizeof(PhotonSplitChild);
  if (growth && !device_has_memory(growth)) {
    log.memory_limited = true;
    LOG_INFO << "Caustic photons (GPU): pass " << log.pass
             << " has no room for the split plan, keeping N = 1";
    for (PhotonSplitEvent &e : events) {
      e.n = 1;
    }
    return true;
  }
  if (children > split_children_.size()) {
    split_children_.alloc(children);
    queue_->zero_to_device(split_children_);
  }
  if (split_events_.size() < n) {
    split_events_.alloc(n);
  }
  std::copy(events.begin(), events.end(), split_events_.data());
  queue_->copy_to_device(split_events_);
  split_sort_.alloc_to_device(4 * n, false);
  const device_ptr keys = split_sort_.device_pointer;
  const size_t stride = n * sizeof(uint);
  KernelPhotonSplit &s = *split_.data();
  s.events = (PhotonSplitEvent *)split_events_.device_pointer;
  s.count = uint(n);
  s.keys = (uint *)keys;
  s.order = (uint *)(keys + stride);
  s.budget = uint(log.budget);
  s.cross_pass = log.plan_q.enabled;
  s.records = (void *)pass_photons_.device_pointer;
  s.words = pass_guide_ ? (uint *)pass_words_.device_pointer : nullptr;
  split_launch(PHOTON_SPLIT_KEYS, int(n));
  sort_pairs(keys, keys + stride, keys + 2 * stride, keys + 3 * stride, int(n), 32);
  split_launch(PHOTON_SPLIT_PLAN, 1);
  split_launch(PHOTON_SPLIT_SCALE, int(n));
  if (!queue_->synchronize()) {
    return false;
  }
  split_events_.copy_from_device(0, 1, n);
  std::copy_n(split_events_.data(), n, events.begin());
  for (int i = 0; i < log.num_events; i++) {
    const PhotonSplitEvent &e = events[i];
    if (e.n > 1) {
      log.num_split++;
      log.planned += e.n;
      for (uint j = 1; j < e.n; j++) {
        PhotonSplitChild child;
        child.event = i;
        child.child = int(j);
        log.children.push_back(child);
      }
    }
    else if (e.n_plan_want > PHOTON_SPLIT_N_MAX) {
      log.num_too_heavy++;
    }
    else if (e.n_plan_want > log.budget) {
      log.num_over_budget++;
    }
    else if (e.n_plan_want > 1) {
      log.num_budget_cut++;
    }
  }
  return !device_->have_error();
}

bool PhotonCausticsGPU::split_trace_children(int batch_paths,
                                             size_t &stored,
                                             PhotonPassGPUStats &stats)
{
  PhotonSplitPassLog &log = split_log_;
  const int n = int(log.children.size());
  if (!n) {
    return true;
  }
  const double start = time_dt();
  assert(size_t(n) <= split_children_.size());
  std::copy(log.children.begin(), log.children.end(), split_children_.data());
  queue_->copy_to_device(split_children_);
  split_.data()->children = (PhotonSplitChild *)split_children_.device_pointer;
  for (int offset = 0; offset < n;) {
    if (cancel_check_ && cancel_check_->requested(time_dt(), "GPU split children")) {
      stats.cancelled = true;
      return true;
    }
    const int work = min(batch_paths, n - offset);
    bool full = false;
    size_t records = 0;
    split_child_ = true;
    const bool ok = trace_batch(uint(offset), work, stored, stats, records, full);
    split_child_ = false;
    if (!ok || batch_cancelled_) {
      stats.cancelled = batch_cancelled_;
      return ok;
    }
    if (full) {
      batch_paths = max(batch_paths / 2, PHOTON_GPU_MIN_BATCH_PATHS);
      stats.num_retraced++;
      continue;
    }
    stored += records;
    offset += work;
  }
  if (!queue_->synchronize()) {
    return false;
  }
  split_children_.copy_from_device(0, 1, n);
  std::copy_n(split_children_.data(), n, log.children.begin());
  for (const PhotonSplitChild &child : log.children) {
    log.num_fallback += child.fallback;
    log.num_mismatch += child.mismatch || child.prefix_count_mismatch;
  }
  if (log.num_mismatch) {
    split_history_.warn_mismatch();
  }
  log.num_children = n;
  log.num_child_records = stored - log.num_parent_records;
  log.time_children = time_dt() - start;
  return !device_->have_error();
}

bool PhotonCausticsGPU::trace_pass(const KernelPhotonEmit &emit,
                                   const bool emitters_changed,
                                   const int num_paths,
                                   const int max_batch_paths,
                                   const KernelPhotonMap &map,
                                   PhotonPassGPUStats &stats,
                                   const bool cache,
                                   const size_t max_stored)
{
  stats = PhotonPassGPUStats();
  stats.paths_kept = num_paths;
  has_pending_ = true;
  pending_cache_ = cache;
  pending_photons_ = 0;
  pending_volume_ = 0;
  pending_counted_ = false;
  pending_map_ = map;
  pending_emit_ = emit;
  pending_split_ = split_history_.active(int(emit.pass), split_settings_);
  pending_num_paths_ = num_paths;
  pending_max_batch_paths_ = max_batch_paths;
  pending_map_params_ = map;
  fast_pending_ = false;
  pass_guide_ = false;
  pass_guide_kernels_ = false;
  pending_guide_ = false;
  if (emit.pass <= 1) {
    /* A render's first pass (also after a reset) is traced synchronously: its exact count
     * estimates the room of the passes after it. */
    fast_ratio_ = -1.0;
    table_stored_ = 0;
    table_paths_ = 0;
  }
  /* The integrator states are allocated: the room the trace's stack takes is free from here on,
   * and photon memory leaves it free (reserve_launch_memory(), device_has_memory()). */
  if (!launch_room_released_) {
    if (launch_room_.device_pointer != 0) {
      launch_room_.free();
    }
    launch_room_released_ = true;
  }
  if (emit.num_lights == 0 || num_paths <= 0 || max_batch_paths <= 0) {
    if (pending_split_) {
      split_log_ = PhotonSplitPassLog();
    }
    return !device_->have_error();
  }
  stats.num_paths = num_paths;
  /* The most photons the pass keeps; only without a limit may the photon arrays grow. */
  size_t limit = (max_stored != 0) ? std::min(max_stored, capacity_) : capacity_;
  /* M3.5.T0F-C: a pass of this render was traced again with fewer paths so that its beam fit
   * (build_map()): later passes keep at most that many photons at once, without growing. */
  const bool beam_limited = use_volume_ && max_stored == 0 && beam_fit_limit_ != 0 &&
                            beam_fit_limit_ < limit;
  if (beam_limited) {
    limit = beam_fit_limit_;
  }

  /* Guiding (M3.7.T3): an update of the host's changed the emitters' pick, aim shares or tables
   * (emitters_changed alone is true at every work's first pass). The passes traced without round
   * trips have rooms for the most photons a path seen so far, which trained tables raise: this
   * pass is traced synchronously and measures it anew. */
  /* The device's copies are this pass's by comparison where the caller's flag is silent: a pass
   * in the middle of a work can be the first with tables (the passes that may be kept are emitted
   * without Guiding, PhotonCausticsPass::guide_begin_pass()), with nothing uploaded in this
   * render yet or with the last render's tables still on the device. An upload that failed for
   * memory is tried again with the caller's flag only. */
  if (emitters_changed) {
    guide_upload_failed_ = false;
  }
  const bool emit_changed = emitters_changed ||
                            (emit.guide_num_emitters > 0 && !guide_upload_failed_ &&
                             guide_emit_changed(emit));
  if (emit_changed && emit.guide_num_emitters > 0) {
    flush_group();
    if (emit.pass > 1 && guide_emit_changed(emit)) {
      fast_ratio_ = -1.0;
      table_stored_ = 0;
      table_paths_ = 0;
    }
  }
  /* Emission parameters, with device pointers. */
  if (emit_changed) {
    photon_upload(queue_, light_ids_, emit.light_ids, emit.num_lights);
    photon_upload(queue_, light_cdf_, emit.light_cdf, emit.num_lights + 1);
    photon_upload(queue_, light_aim_probability_, emit.light_aim_probability, emit.num_lights);
    photon_upload(queue_, light_volume_init_, emit.light_volume_init, emit.num_lights);
    int num_mesh = 0;
    int num_prims = 0;
    int num_cdf = 0;
    if (emit.mesh_emitters != nullptr) {
      for (int i = 0; i < emit.num_lights; i++) {
        if (emit.light_ids[i] < 0 && i != emit.world_emitter) {
          const KernelPhotonMeshEmitter &mesh = emit.mesh_emitters[~emit.light_ids[i]];
          num_mesh = max(num_mesh, ~emit.light_ids[i] + 1);
          num_prims = max(num_prims, mesh.prim_offset + mesh.num_prims);
          num_cdf = max(num_cdf, mesh.cdf_offset + mesh.num_prims + 1);
        }
      }
    }
    photon_upload(queue_, mesh_emitters_, emit.mesh_emitters, num_mesh);
    photon_upload(queue_, mesh_prims_, emit.mesh_prims, num_prims);
    photon_upload(queue_, mesh_cdf_, emit.mesh_cdf, num_cdf);
  }
  KernelPhotonEmit &device_emit = *emit_.data();
  device_emit = emit;
  device_emit.light_ids = (const int *)light_ids_.device_pointer;
  device_emit.light_cdf = (const float *)light_cdf_.device_pointer;
  device_emit.light_aim_probability = (const float *)light_aim_probability_.device_pointer;
  device_emit.light_volume_init = (const int *)light_volume_init_.device_pointer;
  device_emit.mesh_emitters = (const KernelPhotonMeshEmitter *)mesh_emitters_.device_pointer;
  device_emit.mesh_prims = (const int *)mesh_prims_.device_pointer;
  device_emit.mesh_cdf = (const float *)mesh_cdf_.device_pointer;
  /* Guiding (M3.7.T3): the emitters' tables on the device, and whether this pass is counted (the
   * paths emitted per table cell, and its photons' words for its gathers' credits). Without the
   * memory for the tables the pass emits as without Guiding; without the memory for the counts
   * it is traced the same and not counted. Nothing is counted by the trace itself: on the device
   * a path's emission is sampled more than once (guide_enqueue_emitted()). */
  device_emit.guide_slot = nullptr;
  device_emit.guide_trained = nullptr;
  device_emit.guide_weight = nullptr;
  device_emit.guide_tables = nullptr;
  device_emit.guide_emitted = nullptr;
  if (emit.guide_num_emitters > 0) {
    if (emit_changed) {
      guide_uploaded_ = use_guiding_ && guide_upload(emit);
      guide_upload_failed_ = !guide_uploaded_;
    }
    if (guide_uploaded_ && guide_slot_.size() == size_t(emit.num_lights) &&
        guide_trained_.size() == size_t(emit.guide_num_emitters) &&
        guide_tables_.size() == size_t(emit.guide_num_emitters) * size_t(emit.num_casters))
    {
      device_emit.guide_slot = (const int *)guide_slot_.device_pointer;
      device_emit.guide_trained = (const int *)guide_trained_.device_pointer;
      device_emit.guide_weight = (const float *)guide_weight_.device_pointer;
      device_emit.guide_tables = (const KernelPhotonGuideTable *)guide_tables_.device_pointer;
      pass_guide_ = guide_ensure_arrays(emit, max_batch_paths);
      /* Emitted from the tables, counted or not: the guided module's trace. */
      pass_guide_kernels_ = true;
    }
    else {
      device_emit.guide_num_emitters = 0;
    }
    if (!pass_guide_ && !guide_logged_) {
      LOG_INFO << "Caustic photons (GPU): Guiding: no memory for the "
               << (device_emit.guide_num_emitters > 0 ? "counts" : "tables") << " of pass "
               << emit.pass << ": it isn't counted (logged once)";
      guide_logged_ = true;
    }
  }
  /* The homogeneous volumes' coefficients for this pass, before its trace (in queue order). */
  device_emit.volume_keys = nullptr;
  device_emit.volume_coeffs = nullptr;
  device_emit.num_volume_slots = 0;
  /* Debug setting CYCLES_PHOTON_VOLUME_TABLE=0: every segment evaluates its volumes. */
  static const bool use_volume_table = [] {
    const char *value = getenv("CYCLES_PHOTON_VOLUME_TABLE");
    return value == nullptr || atoi(value) != 0;
  }();
  if (emit.num_volume_slots != 0 && use_volume_table) {
    const size_t num_slots = size_t(emit.num_volume_slots);
    /* The keys are the scene's (PhotonCausticsSceneData::volume_keys): uploaded once per cache
     * generation, which every scene change starts. The table takes photon memory only where the
     * device has it (D50 C); without, every segment evaluates its volumes, the same photons. */
    const bool keys_resized = volume_keys_.size() != num_slots;
    const size_t growth = (keys_resized ? num_slots * sizeof(int2) : 0) +
                          ((volume_coeffs_.data_size < num_slots) ?
                               num_slots * sizeof(KernelPhotonVolumeCoeff) :
                               0);
    const bool table_fits = growth == 0 || device_has_memory(growth);
    if (table_fits && (keys_resized || !volume_keys_uploaded_ ||
                       volume_keys_generation_ != cache_generation_))
    {
      photon_upload(queue_, volume_keys_, emit.volume_keys, int(num_slots));
      volume_keys_uploaded_ = true;
      volume_keys_generation_ = cache_generation_;
    }
    if (table_fits && volume_coeffs_.data_size < num_slots) {
      volume_coeffs_.free();
      volume_coeffs_.alloc_to_device(num_slots, false);
    }
    if (!table_fits && !logged_no_volume_table_) {
      LOG_INFO << "Caustic photons (GPU): no memory for the table of " << num_slots
               << " homogeneous volumes: their segments evaluate the volumes";
      logged_no_volume_table_ = true;
    }
    if (table_fits && !device_->have_error()) {
      device_ptr d_keys = volume_keys_.device_pointer;
      device_ptr d_coeffs = volume_coeffs_.device_pointer;
      int n = int(num_slots);
      const DeviceKernelArguments args(&d_keys, &n, &d_coeffs);
      queue_->enqueue(DEVICE_KERNEL_PHOTON_VOLUME_COEFFS, n, args);
      device_emit.volume_keys = (const int2 *)volume_keys_.device_pointer;
      device_emit.volume_coeffs = (const KernelPhotonVolumeCoeff *)volume_coeffs_.device_pointer;
      device_emit.num_volume_slots = emit.num_volume_slots;
    }
  }
  if (!trace_pointers_set_) {
    /* The trace finds the emission parameters and its batch through launch parameters. Their
     * device pointers stay the same from the first copy on (emit_ just now, batch_ in the
     * constructor), so they are set once, before any trace launch reads them. */
    queue_->copy_to_device(emit_);
    queue_->synchronize();
    device_ptr d_emit = emit_.device_pointer;
    device_ptr d_batch = batch_.device_pointer;
    device_->const_copy_to("photon_emit", &d_emit, sizeof(d_emit));
    device_->const_copy_to("photon_batch", &d_batch, sizeof(d_batch));
    trace_pointers_set_ = true;
  }

  /* M3.13.T3-D: the next plan needs this pass's history. Keep the fast scatter,
   * but finish the trace of one pass at a time, before the next emission. */
  const bool split = pending_split_;
  if (!split && max_stored == 0 && !cache && trace_pass_fast(num_paths, max_batch_paths, stats)) {
    return !device_->have_error();
  }
  /* A synchronous pass: the deferred passes go first (their grids then don't wait for it). */
  flush_group();
  queue_->copy_to_device(emit_);

  /* Batches as large as the scratch states allow: few launches, each with a short tail. Fewer
   * paths while the batch output can't hold a larger batch's photons (trace_batch()). */
  int batch_paths = min(min(num_paths, max_batch_paths),
                        (batch_paths_limit_ != 0) ? batch_paths_limit_ :
                                                    PHOTON_GPU_MAX_BATCH_PATHS);
  /* In an interactive session at most a chunk's paths between two cancel checks (M3.VPF): a camera
   * move in the viewport waits for one chunk, not for the whole pass. The batches' boundaries
   * don't change the photons or their path order in the pass array, so neither the map nor the
   * image.
   * Final renders keep their memory-sized batches (M3.VPF-B): each batch costs a host round trip
   * and the tail of its launch, where the GPU runs out of paths while the slowest ones finish
   * (about 0.56 ms per 2^19-path chunk at 10M paths, 8% of the trace), which no queueing ahead
   * hides on one in-order queue; their cancel is bounded per work (M4 core's GF). */
  const int chunk = (cancel_check_ != nullptr && cancel_check_->interactive) ?
                        photon_cancel_chunk_paths() :
                        0;
  if (chunk > 0) {
    batch_paths = min(batch_paths, chunk);
  }

  const double trace_start = time_dt();
  /* What the span up to the next cancel check holds (PhotonCancelCheck). */
  const char *span_what = "GPU pass setup";
  /* A cancel check (M3.VPF). On a cancel the pass is abandoned: nothing of it is kept or used (no
   * map is built from it, so it is neither cached nor counted), and nothing it would set for later
   * passes is set (fast_ratio_, the pending map). */
  const auto abandon = [&]() {
    stats.cancelled = true;
    has_pending_ = false;
    pending_photons_ = 0;
  };
  const auto cancelled = [&](const char *what) {
    if (cancel_check_ == nullptr || !cancel_check_->requested(time_dt(), what)) {
      return false;
    }
    abandon();
    return true;
  };
  size_t num_stored = 0;
  int num_growths = 0;
  if (split && max_stored == 0) {
    limit = std::max(limit, size_t(PHOTON_GPU_KEY_STRIDE));
  }
  int path_end = num_paths;
  size_t family_limit = 0;
  size_t family_room = 0;
  const auto may_grow = [&]() {
    return !family_limit && max_stored == 0 && !beam_limited &&
           num_growths < PHOTON_GPU_MAX_GROWTHS;
  };
  vector<PhotonSplitEvent> fitted;
  if (split) {
    split_.alloc(1);
    KernelPhotonSplit &s = *split_.data();
    s = {};
    s.guide_unsplit = split_settings_.guide_unsplit;
    if (!split_settings_.log_prefix.empty()) {
      split_left_.alloc(5);
      queue_->zero_to_device(split_left_);
      s.left = (uint *)split_left_.device_pointer;
    }
    if (!split_events_.size()) {
      split_events_.alloc(std::clamp(size_t(num_paths) / 64, size_t(1024), size_t(65536)));
      queue_->zero_to_device(split_events_);
    }
    const size_t count = std::min(size_t(batch_paths), size_t(PHOTON_GPU_FAST_MAX_PATHS));
    if (!getenv("CYCLES_PHOTON_GPU_SYNC") && path_counts_.data_size < count &&
        device_has_memory(2 * count * sizeof(uint)))
    {
      path_counts_.alloc_to_device(count, false);
      path_offsets_.alloc_to_device(count, false);
    }
  }
  for (bool done = false; !done;) {
    if (split) {
      split_limit_ = limit;
      if (!family_limit) {
        split_log_ = PhotonSplitPassLog();
        split_log_.pass = int(emit.pass);
        split_log_.seed = emit.seed;
        split_log_.num_paths = num_paths;
      }
    }
    done = true;
    num_stored = 0;
    stats.num_capped = 0;
    stats.num_dropped = 0;
    stats.paths_kept = path_end;
    if (pass_guide_) {
      /* Guiding: the words' arrays follow the pass arrays, which this attempt may have grown; the
       * paths emitted are counted per attempt of the whole pass. */
      pass_guide_ = guide_ensure_arrays(emit, max_batch_paths);
      if (pass_guide_) {
        queue_->zero_to_device(guide_emitted_sync_);
      }
    }
    for (int offset = 0; offset < path_end;) {
      /* A check before each batch, also before one traced again (the photon arrays or the
       * batch output grown). */
      if (cancelled(span_what)) {
        return !device_->have_error();
      }
      span_what = "GPU trace chunk";
      /* The first launch on grown pass arrays traces few paths (PHOTON_GPU_SETTLE_PATHS). */
      const int work = min(path_end - offset,
                           growth_unsettled_ ? min(batch_paths, PHOTON_GPU_SETTLE_PATHS) :
                                               batch_paths);
      size_t batch_stored = 0;
      bool output_full = false;
      if (!trace_batch(uint(offset), work, num_stored, stats, batch_stored, output_full)) {
        return false;
      }
      if (batch_cancelled_) {
        abandon();
        return !device_->have_error();
      }
      if (memory_short_) {
        /* The grown pass arrays left the device short of the memory it keeps free: they shrink
         * and the pass is traced again from its first path. */
        memory_short_ = false;
        if (!fit_pass_arrays()) {
          return false;
        }
        limit = (max_stored != 0) ? std::min(max_stored, capacity_) : capacity_;
        span_what = "GPU trace chunk, photon arrays shrunk";
        stats.num_retraced++;
        done = false;
        break;
      }
      if (output_full) {
        /* The batch's output can't grow: fewer paths per batch from here on, also in the next
         * passes. */
        batch_paths = max(batch_paths / 2, PHOTON_GPU_MIN_BATCH_PATHS);
        batch_paths_limit_ = batch_paths;
        span_what = "GPU trace chunk, batch output grown";
        stats.num_retraced++;
        continue;
      }
      if (num_stored + batch_stored <= limit) {
        if (pass_guide_) {
          /* Guiding: the batch is kept: its paths are counted. */
          guide_enqueue_emitted(work, 0, guide_emitted_sync_.device_pointer);
        }
        num_stored += batch_stored;
        offset += work;
        continue;
      }
      /* The pass stores more than the photon arrays hold: grow them for the pass's projected
       * total and trace it again, if the device has the memory; if it hasn't, as far as nine
       * tenths of the memory it has room for (D74 B), at least by a quarter, so the pass keeps
       * more of its paths. The growth counts the arrays as they are allocated, and the free
       * memory is checked after it and after the first launch on it: where it is short, the
       * arrays shrink back (grow_pass_arrays(), M3.5.T0F-B). */
      const double projected = double(num_stored + batch_stored) * double(num_paths) /
                               double(offset + work);
      size_t capacity = std::min(size_t(projected * 1.25) + 65536, PHOTON_GPU_MAX_STORED);
      if (may_grow() && growth_ceiling_ != 0) {
        /* The arrays had to shrink back in this render: growing past that again would only take
         * the driver's free memory that came back with the shrink and lose it again. */
        capacity = std::min(capacity, std::max(growth_ceiling_, capacity_));
      }
      if (may_grow() && capacity > capacity_) {
        /* M3.5.T0F-C: with Volume Caustics the arrays leave room for the pass's volume map and its
         * beam, built after the trace (build_map()): by the share of volume photons among the
         * photons stored so far. Without it the growth took the memory first and every pass's
         * volume light was left out (world fog at 100M paths, 16 of 16 passes). */
        growth_volume_share_ = 0.0;
        if (use_volume_) {
          /* The pass arrays' photons and the batch just traced (in its output, in store order). */
          const size_t num_volume = count_volume(num_stored) +
                                    count_volume(batch_stored, batch_photons_.device_pointer);
          if (device_->have_error()) {
            return false;
          }
          const size_t counted = num_stored + batch_stored;
          growth_volume_share_ = (counted > 0) ? double(num_volume) / double(counted) : 1.0;
        }
      }
      if (may_grow() && capacity > capacity_ && !device_has_memory(growth_with_volume(capacity))) {
        const size_t fits = growth_fitting(size_t(projected));
        capacity = (fits >= capacity_ + capacity_ / 4) ? std::min(fits, capacity) : capacity_;
      }
      if (may_grow() && capacity > capacity_) {
        /* The batch just traced, then the arrays grown: a check between them. */
        if (cancelled("GPU trace chunk")) {
          return !device_->have_error();
        }
        LOG_INFO << "Caustic photons (GPU): pass " << emit.pass << " stores about "
                 << size_t(projected) << " photons, more than the " << capacity_
                 << " the photon memory holds: grown to " << capacity << ", tracing it again";
        if (growth_volume_share_ > 0.0) {
          LOG_INFO << "Caustic photons (GPU): " << int(growth_volume_share_ * 100.0 + 0.5)
                   << "% of them volume photons: the growth leaves "
                   << string_human_readable_size(volume_room(capacity))
                   << " free for their volume map and beam";
        }
        num_growths++;
        if (!grow_pass_arrays(capacity, size_t(projected))) {
          return false;
        }
        limit = capacity_;
        span_what = "GPU trace chunk, photon arrays grown";
        stats.num_retraced++;
        done = false;
        break;
      }
      /* Keep the photons of the paths that fit, scaled to the whole pass below. */
      size_t batch_kept = 0;
      const int fit = batch_paths_fitting(limit - num_stored, batch_kept);
      if (device_->have_error()) {
        return false;
      }
      if (pass_guide_ && fit > 0) {
        /* Guiding: the batch's first paths are kept, and counted. */
        guide_enqueue_emitted(fit, 0, guide_emitted_sync_.device_pointer);
      }
      const size_t kept = num_stored + batch_kept;
      stats.paths_kept = offset + fit;
      /* The rest of the pass isn't traced: its photons count as projected. */
      stats.num_dropped += size_t(std::max(projected - double(kept), 0.0));
      num_stored = kept;
      break;
    }
    if (split && done) {
      PhotonSplitPassLog &log = split_log_;
      log.time_parents = time_dt() - trace_start;
      log.num_parent_records = num_stored;
      log.paths_kept = stats.paths_kept;
      if (!family_limit) {
        log.num_parent_paths = stats.paths_kept;
        if (!split_plan()) {
          return false;
        }
      }
      else {
        /* The retrace only compacts the chosen prefix. Keep the original N, ordinal
         * and history, including sums of parents beyond the family boundary. */
        log.events = std::move(fitted);
        int n = 0;
        for (PhotonSplitEvent &e : log.events) {
          e.kept = e.path < stats.paths_kept;
          n += int(e.kept);
          log.num_families_dropped += !e.kept && e.n > 1;
        }
        log.children.erase(std::remove_if(log.children.begin(),
                                          log.children.end(),
                                          [n](const auto &c) { return c.event >= n; }),
                           log.children.end());
        log.num_children = log.num_child_records = log.num_fallback = 0;
        if (n) {
          std::copy_n(log.events.data(), n, split_events_.data());
          queue_->copy_to_device(split_events_);
          split_launch(PHOTON_SPLIT_SCALE, n);
        }
      }
      if (!split_trace_children(batch_paths, num_stored, stats)) {
        return false;
      }
      if (stats.cancelled) {
        abandon();
        return true;
      }
      if (family_limit) {
        if (num_stored > family_limit || num_stored > family_room) {
          device_->set_error("Caustic photons: split family replay exceeded its reservation");
          return false;
        }
        stats.num_dropped += family_limit - num_stored;
      }
      else if (num_stored > limit) {
        /* M3.13.T3-D: the complete count includes children beyond the end of the
         * array. Grow for all of them before falling back to a prefix. */
        if (may_grow()) {
          /* B9: leave room for variation between passes, as for the parents. */
          size_t capacity = std::min(size_t(num_stored * 1.25) + 65536, PHOTON_GPU_MAX_STORED);
          if (growth_ceiling_) {
            capacity = std::min(capacity, std::max(growth_ceiling_, capacity_));
          }
          growth_volume_share_ = use_volume_ ? double(count_volume(limit)) / double(limit) : 0.0;
          if (device_->have_error()) {
            return false;
          }
          if (capacity > capacity_ && !device_has_memory(growth_with_volume(capacity))) {
            const size_t fits = growth_fitting(num_stored);
            capacity = (fits >= capacity_ + capacity_ / 4) ? std::min(fits, capacity) : capacity_;
          }
          if (capacity > capacity_) {
            /* B11 R-3 N9: as for parents, check before growing and replaying the batch. */
            if (cancelled("GPU trace chunk")) {
              return !device_->have_error();
            }
            LOG_INFO << "Caustic photons (GPU): pass " << emit.pass << " stores " << num_stored
                     << " photons with children, growing to " << capacity << " and tracing again";
            num_growths++;
            if (!grow_pass_arrays(capacity, num_stored)) {
              return false;
            }
            limit = capacity_;
            stats.num_retraced++;
            done = false;
            continue;
          }
        }
        /* M3.13.T3-D: charge each family to its parent. Stop before the first
         * family that cannot fit, reserving room for all earlier children. Where
         * ordinary paths fill the gap, batch_paths_fitting finds their boundary. */
        family_limit = num_stored;
        family_room = limit;
        size_t reserved = 0;
        size_t j = 0;
        path_end = stats.paths_kept;
        for (int i = 0; i < log.num_events; i++) {
          const PhotonSplitEvent &e = log.events[i];
          size_t family = 0;
          while (j < log.children.size() && log.children[j].event == i) {
            family += log.children[j++].num_records;
          }
          if (e.first_record + e.num_records + reserved + family > limit) {
            path_end = e.path;
            break;
          }
          reserved += family;
        }
        limit -= reserved;
        /* Keep the phase-one counters, including the paths later dropped. */
        split_.data()->left = nullptr;
        fitted = std::move(log.events);
        stats.num_retraced++;
        done = false;
      }
    }
  }
  if (pass_guide_) {
    queue_->copy_from_device(guide_emitted_sync_);
  }
  queue_->synchronize();
  stats.trace_time = time_dt() - trace_start;
  stats.num_stored = num_stored;
  if (pass_guide_ && !device_->have_error()) {
    /* Guiding: what the host gets for this pass once its map has rendered (build_map(),
     * guide_pull()). */
    pending_guide_ = true;
    pending_guide_paths_ = stats.paths_kept;
    pending_guide_stored_ = num_stored;
    pending_guide_emitted_.assign(guide_emitted_sync_.data(),
                                  guide_emitted_sync_.data() + guide_emitted_sync_.size());
  }
  if (stats.paths_kept == num_paths && max_stored == 0) {
    /* The most photons per path so far, for the room of passes traced without round trips. */
    fast_ratio_ = std::max(fast_ratio_, double(num_stored) / double(num_paths));
    if (table_paths_ == 0) {
      /* The pass that measured the room: synchronous in every grouping of passes into calls. */
      const double ratio = photon_gpu_table_ratio();
      table_stored_ = (ratio == 1.0) ? num_stored : size_t(double(num_stored) * ratio + 0.5);
      table_paths_ = num_paths;
    }
  }
  fast_off_next_ = false;

  pending_photons_ = num_stored;
  if (stats.paths_kept < num_paths) {
    /* The map has the photons of the first paths_kept paths of the pass: scale their light to
     * the pass's paths. Photon i of a pass is sample i of the pass's sequence, so the first paths
     * are as good a sample as all of them. */
    pending_map_.intensity *= (stats.paths_kept > 0) ? float(num_paths) / float(stats.paths_kept) :
                                                       0.0f;
  }

  if (getenv("CYCLES_PHOTON_DUMP") != nullptr) {
    dump_pass(emit, num_stored);
  }
  return !device_->have_error();
}

/* Counter blocks of call_counters_: one per map, then one per group's batch. */
#define PHOTON_GPU_FAST_GROUP_BLOCKS PHOTON_GPU_MAX_MAPS_LIMIT

bool PhotonCausticsGPU::trace_pass_fast(const int num_paths,
                                        const int max_batch_paths,
                                        PhotonPassGPUStats &stats)
{
  /* CYCLES_PHOTON_GPU_SYNC: every pass synchronous (a debug setting, for measurements). */
  static const bool sync_only = getenv("CYCLES_PHOTON_GPU_SYNC") != nullptr;
  static const bool dump = getenv("CYCLES_PHOTON_DUMP") != nullptr;
  int batch_limit = std::min({(batch_paths_limit_ != 0) ? batch_paths_limit_ :
                                                          PHOTON_GPU_MAX_BATCH_PATHS,
                              max_batch_paths,
                              PHOTON_GPU_FAST_MAX_PATHS});
  /* In an interactive session a group holds at most a chunk's paths and is waited for when it is
   * launched (flush_group()), so a cancel waits for at most one chunk (M3.VPF); a larger pass is
   * traced synchronously in chunks. */
  const bool bounded = cancel_check_ != nullptr && cancel_check_->interactive &&
                       photon_cancel_chunk_paths() > 0;
  if (bounded) {
    batch_limit = std::min(batch_limit, photon_cancel_chunk_paths());
  }
  const size_t want_counts = size_t(std::min(max_batch_paths, PHOTON_GPU_FAST_MAX_PATHS));
  if (path_counts_.data_size != 0 && path_counts_.data_size < want_counts && group_.empty() &&
      fast_maps_.empty() &&
      device_has_memory((want_counts - path_counts_.data_size) * 2 * sizeof(uint)))
  {
    /* Grown with the batches the integrator states allow (R1 m3), between render calls' groups:
     * the last call's kernels have finished (its samples were rendered). */
    path_counts_.alloc_to_device(want_counts, false);
    path_offsets_.alloc_to_device(want_counts, false);
    if (device_->have_error()) {
      return false;
    }
  }
  if (path_counts_.data_size != 0) {
    /* The per-path counts, claimed by the first such pass and kept (below), bound a group's paths:
     * a later call may allow larger batches (integrator states sized anew). */
    batch_limit = std::min(batch_limit, int(path_counts_.data_size));
  }
  if (sync_only || dump || fast_ratio_ < 0.0 || fast_off_next_ || use_volume_ ||
      (pass_guide_ && table_paths_ == 0) ||
      num_paths > batch_limit || num_maps_ >= max_maps() ||
      num_groups_ >= PHOTON_GPU_FAST_GROUP_BLOCKS)
  {
    return false;
  }
  /* Room for a quarter more photons than the most per path seen so far would store, and a table
   * sized for that many (any size gives the same photons; it only sets the slots' sharing). */
  const size_t estimate = size_t(std::ceil(fast_ratio_ * double(num_paths)));
  const size_t margin = estimate + estimate / 4;
  /* CYCLES_PHOTON_GPU_FAST_ROOM: a room of that many photons (a debug setting, to test passes that
   * don't fit their room, finish_maps()). */
  static const size_t debug_room = []() {
    const char *value = getenv("CYCLES_PHOTON_GPU_FAST_ROOM");
    return value ? size_t(std::max(atoll(value), 1LL)) : size_t(0);
  }();
  const size_t room = (debug_room != 0) ? debug_room : margin + 1024;
  /* A counted pass's table follows the pass, not the call (counted_table_size()); it is never larger
   * than the estimate's, since the measuring pass's photons per path are at most fast_ratio_.
   * CYCLES_PHOTON_GPU_FAST_TABLE=K: these passes' tables 2^K times that (a debug setting, the
   * negative control of the guiding stage's table check). */
  static const int debug_table_shift = []() {
    const char *value = getenv("CYCLES_PHOTON_GPU_FAST_TABLE");
    return value ? std::clamp(atoi(value), 0, 8) : 0;
  }();
  const size_t table_size = std::min(
      (pass_guide_ ? counted_table_size(estimate, true, num_paths) :
                     photon_grid_table_size(estimate))
          << debug_table_shift,
      PHOTON_GPU_MAX_TABLE);
  /* A group of n such passes: their paths in one batch, their photons in its output, their rooms
   * in the pass array, their grids in one sort. */
  const auto group_fits = [&](const size_t n) {
    return n * size_t(num_paths) <= size_t(batch_limit) && n * margin <= batch_capacity_ &&
           n * room <= capacity_ && n * (table_size + 1) < (size_t(1) << 31);
  };
  if (!group_fits(1)) {
    return false;
  }
  if (!group_.empty() &&
      (num_paths != group_num_paths_ || room != group_room_ || table_size != group_table_size_ ||
       pass_guide_ != group_guide_ || !group_fits(group_.size() + 1)))
  {
    flush_group();
  }
  const size_t cells = table_size + 1 + (group_.empty() ? 1 : 0);
  if (map_photons_used_ + room > map_photons_.data_size ||
      map_cells_used_ + cells > map_cells_.data_size)
  {
    return false;
  }
  if (path_counts_.data_size == 0) {
    /* Claimed once and kept: a flushed group's kernels may still use them. */
    const size_t num = size_t(std::min(max_batch_paths, PHOTON_GPU_FAST_MAX_PATHS));
    if (!device_has_memory(2 * num * sizeof(uint))) {
      return false;
    }
    path_counts_.alloc_to_device(num, false);
    path_offsets_.alloc_to_device(num, false);
    if (device_->have_error()) {
      return false;
    }
  }
  if (group_.empty()) {
    group_num_paths_ = num_paths;
    group_room_ = room;
    /* Guiding: a group's passes are all counted, or none (one batch, one array of words). */
    group_guide_ = pass_guide_;
    group_guide_kernels_ = false;
    group_table_size_ = table_size;
    group_photons_base_ = map_photons_used_;
    group_cells_base_ = map_cells_used_;
    map_cells_used_ += 1;
  }
  /* The pass's map and emission parameters (with device pointers, as trace_pass() set them). */
  KernelPhotonMap &map = maps_.data()[num_maps_];
  map = pending_map_;
  map.photons = nullptr;
  map.volume_photons = nullptr;
  map.volume_cell_start = nullptr;
  map.num_volume_photons = 0;
  map.gpu_volume_photons = nullptr;
  map.volume_traversable = 0;
  map.caustic_pixels = caustic_pixels_pointer(int(pending_emit_.pass));
  map.num_photons = 0;
  map.table_mask = uint(table_size - 1);
  FastPass pass;
  pass.emit = *emit_.data();
  /* Guiding: counted with its group (flush_group() sets the words, finish_maps() the counts). */
  guide_set_map(map, false, 0);
  guide_map(num_maps_) = GuideMap();
  guide_map(num_maps_).counted = pass_guide_;
  /* One launch traces the group: the guided module if a pass of it needs it. */
  group_guide_kernels_ |= pass_guide_kernels_;
  pass.map_index = num_maps_;
  group_.push_back(pass);
  map_photons_used_ += room;
  map_cells_used_ += table_size + 1;
  fast_pending_ = true;
  pending_photons_ = 0;
  stats.trace_time = 0.0;
  return true;
}

void PhotonCausticsGPU::flush_group()
{
  if (group_.empty()) {
    return;
  }
  const double start = time_dt();
  const int num_passes = int(group_.size());
  const int paths_per_pass = group_num_paths_;
  const int num_paths = num_passes * paths_per_pass;
  const size_t room = group_room_;
  const size_t table_size = group_table_size_;
  const int first_map = group_.front().map_index;
  /* Guiding: the group's key launch and trace run the pair its passes need. */
  use_guide_kernels(group_guide_kernels_);
  /* M3.13.T3-D: a deferred group always traces without splitting. */
  use_split_kernel(false);
  if (!call_counters_zeroed_) {
    queue_->zero_to_device(call_counters_);
    call_counters_zeroed_ = true;
  }
  if (group_guide_ && !guide_emitted_zeroed_) {
    /* Guiding: the emitted paths' blocks, one a map of the call. */
    queue_->zero_to_device(guide_emitted_);
    guide_emitted_zeroed_ = true;
  }

  /* The passes' emission parameters and maps (the grid build reads their cell sizes). */
  for (int j = 0; j < num_passes; j++) {
    group_emits_.data()[j] = group_[j].emit;
    KernelPhotonMap &map = maps_.data()[first_map + j];
    map.gpu_photons = (const KernelPhotonGPU *)map_photons_.device_pointer + group_photons_base_;
    map.cell_start = (const uint *)map_cells_.device_pointer + group_cells_base_ +
                     size_t(j) * (table_size + 1);
    /* Guiding: the group's maps share one record array, and one array of words. */
    guide_set_map(map, group_guide_, group_photons_base_);
  }
  queue_->copy_to_device(group_emits_);
  queue_->copy_to_device(maps_);

  /* The memory of the group's largest scan, of its paths' counts or of its grid sort's
   * histograms, before the group's first kernel (the paths' order below scans less, and comes
   * first). */
  scan_reserve(max(num_paths,
                   PHOTON_GPU_SORT_RADIX *
                       divide_up_int(int(size_t(num_passes) * room), PHOTON_GPU_SORT_TILE)));
  /* The sorted megakernel: the batch's paths in the order of their emission keys, inside the
   * reading of the launch's memory below (its key launch is a launch of the same pipeline). */
  size_t launch_total = 0;
  size_t launch_free_before = 0;
  memory_info(launch_total, launch_free_before);
  const device_ptr d_perm = sort_batch_paths(
      0, num_paths, group_emits_.device_pointer, uint(paths_per_pass));

  /* One batch: pass j's path i is batch path j * paths_per_pass + i. */
  device_ptr d_counters = call_counters_.device_pointer +
                          size_t(PHOTON_GPU_FAST_GROUP_BLOCKS + num_groups_) *
                              PHOTON_GPU_COUNTER_NUM * sizeof(uint);
  device_ptr d_pass_counters = call_counters_.device_pointer +
                               size_t(first_map) * PHOTON_GPU_COUNTER_NUM * sizeof(uint);
  KernelPhotonBatch &batch = *batch_.data();
  batch.photons = (KernelPhotonGPU *)batch_photons_.device_pointer;
  batch.keys = (uint *)batch_keys_.device_pointer;
  batch.counters = (uint *)d_counters;
  batch.capacity = uint(batch_capacity_);
  batch.path_offset = 0;
  batch.path_counts = (uint *)path_counts_.device_pointer;
  batch.emits = (const KernelPhotonEmit *)group_emits_.device_pointer;
  batch.paths_per_pass = uint(paths_per_pass);
  batch.sort_layout = 0;
  batch.sort_keys = nullptr;
  batch.perm = (const uint *)d_perm;
  batch.split = nullptr;
  batch.guide_words = group_guide_ ? (uint *)path_words_.device_pointer : nullptr;
  queue_->copy_to_device(batch_);
  {
    /* The launch's memory, as in trace_batch(): the driver commits a kernel's local memory when
     * it launches it. */
    device_ptr d_null = 0;
    const DeviceKernelArguments args(&d_null);
    queue_->enqueue(DEVICE_KERNEL_INTEGRATOR_PHOTON_TRACE, num_paths, args);
    sim_cut_lifted_ = false;
    size_t free_after = 0;
    memory_info(launch_total, free_after);
    launch_room_seen(launch_free_before, free_after);
  }
  if (group_guide_) {
    /* Guiding: the paths emitted per table cell, pass j's into the block of its map. */
    guide_enqueue_emitted(num_paths,
                          paths_per_pass,
                          guide_emitted_.device_pointer +
                              size_t(first_map) * guide_cells() * sizeof(uint));
  }

  /* Path order: each pass's photons into its room in the pass array, from the exclusive scan of
   * the paths' counts; each pass's count into its map's counter block. */
  device_ptr d_path_counts = path_counts_.device_pointer;
  device_ptr d_offsets = path_offsets_.device_pointer;
  scan(d_path_counts, d_offsets, num_paths);
  int per_pass = paths_per_pass;
  {
    int n = num_passes;
    const DeviceKernelArguments args(&d_path_counts, &d_offsets, &per_pass, &n, &d_pass_counters);
    queue_->enqueue(DEVICE_KERNEL_PHOTON_PASS_COUNTS, num_passes, args);
  }
  device_ptr d_pass = pass_photons_.device_pointer;
  int n = int(size_t(num_passes) * room);
  {
    device_ptr d_photons = batch_photons_.device_pointer;
    device_ptr d_keys = batch_keys_.device_pointer;
    int capacity = int(batch_capacity_);
    int room_int = int(room);
    const DeviceKernelArguments args(
        &d_photons, &d_keys, &d_counters, &capacity, &d_offsets, &d_pass, &room_int, &per_pass);
    /* More batch photons than the rooms hold make a pass too large, found by finish_maps(). */
    queue_->enqueue(DEVICE_KERNEL_PHOTON_PATH_SCATTER, min(n, capacity), args);
  }
  if (group_guide_) {
    /* Guiding: the photons' words to the same places (photon_guide_words). */
    device_ptr d_keys = batch_keys_.device_pointer;
    device_ptr d_words = path_words_.device_pointer;
    device_ptr d_words_out = pass_words_.device_pointer;
    int capacity = int(batch_capacity_);
    int room_int = int(room);
    const DeviceKernelArguments args(
        &d_keys, &d_counters, &capacity, &d_words, &d_offsets, &d_words_out, &room_int, &per_pass);
    queue_->enqueue(DEVICE_KERNEL_PHOTON_GUIDE_WORDS, min(n, capacity), args);
  }

  /* The grids of all passes in one sort (photon_grid_keys_group). */
  device_ptr d_keys = keys_.device_pointer;
  device_ptr d_values = values_.device_pointer;
  {
    int room_int = int(room);
    device_ptr d_maps = maps_.device_pointer + size_t(first_map) * sizeof(KernelPhotonMap);
    int slots = int(table_size);
    const DeviceKernelArguments args(
        &d_pass, &n, &room_int, &d_maps, &d_pass_counters, &slots, &d_keys, &d_values);
    queue_->enqueue(DEVICE_KERNEL_PHOTON_GRID_KEYS_GROUP, n, args);
  }
  const size_t num_slots = size_t(num_passes) * (table_size + 1);
  device_ptr d_keys_b = keys_b_.device_pointer;
  device_ptr d_values_b = values_b_.device_pointer;
  const bool in_b = sort_pairs(d_keys, d_values, d_keys_b, d_values_b, n, photon_bits_for(num_slots));
  device_ptr d_order = in_b ? d_values_b : d_values;
  device_ptr d_sorted_keys = in_b ? d_keys_b : d_keys;
  device_ptr d_sorted = map_photons_.device_pointer +
                        group_photons_base_ * sizeof(KernelPhotonGPU);
  {
    const DeviceKernelArguments args(&d_pass, &d_order, &d_sorted, &n);
    queue_->enqueue(DEVICE_KERNEL_PHOTON_GRID_GATHER, n, args);
  }
  if (group_guide_) {
    /* Guiding: the words in the order of the group's records. */
    device_ptr d_words = pass_words_.device_pointer;
    device_ptr d_words_out = map_words_.device_pointer + group_photons_base_ * sizeof(uint);
    const DeviceKernelArguments args(&d_words, &d_order, &d_words_out, &n);
    queue_->enqueue(DEVICE_KERNEL_PHOTON_GUIDE_GATHER_WORDS, n, args);
  }
  device_ptr d_cells = map_cells_.device_pointer + group_cells_base_ * sizeof(uint);
  {
    int slots = int(num_slots);
    const DeviceKernelArguments args(&d_sorted_keys, &n, &slots, &d_cells);
    queue_->enqueue(DEVICE_KERNEL_PHOTON_GRID_CELLS, n + 1, args);
  }
  {
    /* The grids' occupancy bits, for the gather's early-out. */
    int room_int = int(room);
    device_ptr d_maps = maps_.device_pointer + size_t(first_map) * sizeof(KernelPhotonMap);
    int slots = int(table_size);
    const DeviceKernelArguments args(
        &d_pass, &n, &room_int, &d_maps, &d_pass_counters, &slots, &d_cells);
    queue_->enqueue(DEVICE_KERNEL_PHOTON_GRID_OCCUPANCY_GROUP, n, args);
  }

  for (int j = 0; j < num_passes; j++) {
    FastMap fast;
    fast.map_index = first_map + j;
    fast.num_paths = paths_per_pass;
    fast.room = room;
    fast.group = num_groups_;
    fast.guide = group_guide_;
    fast.pass = group_[j].emit.pass;
    fast.table_size = group_table_size_;
    fast_maps_.push_back(fast);
  }
  num_groups_++;
  group_.clear();
  fast_enqueue_time_ += time_dt() - start;
  if (cancel_check_ != nullptr && cancel_check_->interactive && photon_cancel_chunk_paths() > 0) {
    /* Interactive (trace_pass_fast()): the group's kernels finish here, so the photon loop's next
     * check comes after at most one chunk of GPU work, not after every group of the call
     * (finish_maps()). */
    queue_->synchronize();
  }
}

int PhotonCausticsGPU::finish_maps(PhotonPassGPUStats &stats)
{
  flush_group();
  if (fast_maps_.empty()) {
    return num_maps_;
  }
  /* The call's one read-back. */
  const double start = time_dt();
  queue_->copy_from_device(call_counters_);
  bool guide_fast = false;
  for (const FastMap &fast : fast_maps_) {
    guide_fast |= fast.guide;
  }
  if (!queue_->synchronize()) {
    fast_maps_.clear();
    guide_maps_.clear();
    return 0;
  }
  if (guide_fast) {
    /* Guiding: the emitted paths of the counted passes, only the blocks of the call's maps (the
     * array holds max_maps() blocks of the tables' cells: up to 16 MiB at the table cap where a
     * call has a few maps, M3.7.T3F, review R-2 m3). The device's copy runs outside the queue's
     * stream, after the synchronization above. */
    const size_t num = std::min(size_t(num_maps_) * guide_cells(), guide_emitted_.size());
    guide_emitted_.copy_from_device(0, 1, num);
    /* For the memory stage's read-back row (M3.7.T3F): num_maps_ x cells x 4 bytes. */
    LOG_DEBUG << "Caustic photons (GPU): Guiding: the emitted paths of " << num_maps_
              << " maps read back, " << num * sizeof(uint) << " bytes (" << guide_cells()
              << " cells a map; the array holds " << guide_emitted_.size() << " cells)";
    if (device_->have_error()) {
      fast_maps_.clear();
      guide_maps_.clear();
      return 0;
    }
  }
  const uint *counters = call_counters_.data();
  const auto block = [counters](const int index) {
    return counters + size_t(index) * PHOTON_GPU_COUNTER_NUM;
  };
  int good = num_maps_;
  vector<bool> group_counted(num_groups_, false);
  for (const FastMap &fast : fast_maps_) {
    const uint *g = block(PHOTON_GPU_FAST_GROUP_BLOCKS + fast.group);
    const size_t num_stored = block(fast.map_index)[PHOTON_GPU_COUNTER_STORED];
    fast_ratio_ = std::max(fast_ratio_, double(num_stored) / double(fast.num_paths));
    if (fast.map_index >= good) {
      continue;
    }
    if (g[PHOTON_GPU_COUNTER_CACHE_MISS] != 0 || g[PHOTON_GPU_COUNTER_STORED] > batch_capacity_ ||
        num_stored > fast.room)
    {
      /* The synchronous trace handles these (image tiles loaded, arrays grown): from this map on
       * the call's maps are dropped and traced again. */
      LOG_DEBUG << "Caustic photons (GPU): a pass traced without round trips stored " << num_stored
                << " photons (room " << fast.room << "; its batch " << g[PHOTON_GPU_COUNTER_STORED]
                << " of " << batch_capacity_ << ", image cache misses "
                << g[PHOTON_GPU_COUNTER_CACHE_MISS] << "): traced again synchronously";
      good = fast.map_index;
      fast_off_next_ = true;
      continue;
    }
    maps_.data()[fast.map_index].num_photons = uint(num_stored);
    if (fast.guide) {
      /* Guiding: what the host gets for this pass once its map has rendered (guide_pull()). */
      const size_t cells = guide_cells();
      const uint *emitted = guide_emitted_.data() + size_t(fast.map_index) * cells;
      GuideMap &guide = guide_map(fast.map_index);
      guide.counted = true;
      guide.num_paths = fast.num_paths;
      guide.num_stored = num_stored;
      guide.emitted.assign(emitted, emitted + cells);
      photon_guide_log_table(
          fast.pass, num_stored, fast.table_size, fast.num_paths, table_stored_, table_paths_);
    }
    stats.num_fast++;
    stats.num_paths += fast.num_paths;
    stats.num_stored += num_stored;
    if (!group_counted[fast.group]) {
      group_counted[fast.group] = true;
      stats.num_capped += int(g[PHOTON_GPU_COUNTER_CAPPED]);
      stats.path_max = max(stats.path_max, g[PHOTON_GPU_COUNTER_PATH_MAX]);
    }
  }
  stats.trace_time += fast_enqueue_time_ + (time_dt() - start);
  fast_enqueue_time_ = 0.0;
  fast_maps_.clear();
  num_groups_ = 0;
  num_maps_ = good;
  /* Guiding: the dropped maps aren't rendered, so their passes aren't counted here. */
  for (size_t i = size_t(good); i < guide_maps_.size(); i++) {
    guide_maps_[i] = GuideMap();
  }
  return good;
}

bool PhotonCausticsGPU::begin_caustic_pixels(const bool clear,
                                             const int mark_last_pass,
                                             const size_t num_pixels)
{
  /* Until set again below no map marks: also for a work that marks none (mark_last_pass 0), so
   * that marks sized for an earlier buffer are never written. */
  caustic_mark_last_pass_ = 0;
  if (num_pixels == 0 || mark_last_pass <= 0) {
    return false;
  }
  if (caustic_pixels_.data_size != num_pixels) {
    /* A byte per pixel, allocated after the integrator states, so checked (D50 C). */
    caustic_pixels_.free();
    if (!device_has_memory(num_pixels)) {
      return false;
    }
    caustic_pixels_.alloc_to_device(num_pixels, false);
    if (device_->have_error()) {
      return false;
    }
    queue_->zero_to_device(caustic_pixels_);
  }
  else if (clear) {
    queue_->zero_to_device(caustic_pixels_);
  }
  if (caustic_pixel_counts_.size() < 1) {
    caustic_pixel_counts_.alloc(1);
  }
  caustic_mark_last_pass_ = mark_last_pass;
  return true;
}

uchar *PhotonCausticsGPU::caustic_pixels_pointer(const int pass) const
{
  if (pass > caustic_mark_last_pass_ || caustic_pixels_.device_pointer == 0) {
    return nullptr;
  }
  return (uchar *)caustic_pixels_.device_pointer;
}

bool PhotonCausticsGPU::count_caustic_pixels(uint64_t &r_marked)
{
  r_marked = 0;
  if (caustic_pixels_.device_pointer == 0 || caustic_pixel_counts_.size() < 1) {
    return false;
  }
  queue_->zero_to_device(caustic_pixel_counts_);
  device_ptr d_marks = caustic_pixels_.device_pointer;
  device_ptr d_count = caustic_pixel_counts_.device_pointer;
  int n = int(caustic_pixels_.data_size);
  const DeviceKernelArguments args(&d_marks, &n, &d_count);
  queue_->enqueue(DEVICE_KERNEL_PHOTON_CAUSTIC_PIXELS, n, args);
  queue_->copy_from_device(caustic_pixel_counts_);
  if (!queue_->synchronize()) {
    return false;
  }
  r_marked = caustic_pixel_counts_.data()[0];
  return true;
}

void PhotonCausticsGPU::begin_maps()
{
  group_.clear();
  fast_maps_.clear();
  num_groups_ = 0;
  fast_pending_ = false;
  fast_enqueue_time_ = 0.0;
  call_counters_zeroed_ = false;
  num_maps_ = 0;
  guide_maps_.clear();
  guide_emitted_zeroed_ = false;
  map_photons_used_ = 0;
  map_cells_used_ = 0;
  map_volume_used_ = 0;
  map_volume_accel_used_ = 0;
}

void PhotonCausticsGPU::cache_clear()
{
  cache_.clear();
  split_history_.clear();
  cache_max_ = 0;
  cache_photons_used_ = 0;
  cache_cells_used_ = 0;
  cache_volume_used_ = 0;
  cache_accel_used_ = 0;
}

bool PhotonCausticsGPU::grow_call_accel(const size_t needed, const size_t num_volume)
{
  if (map_volume_accel_used_ != 0) {
    return false;
  }
  /* For as many maps as the volume map memory holds the volume photons of. */
  const size_t maps = std::clamp(map_volume_photons_.data_size / std::max(num_volume, size_t(1)),
                                 size_t(1),
                                 size_t(max_maps()));
  for (size_t m = maps; m >= 1; m--) {
    const size_t want = m * (needed + needed / 8);
    if (want <= map_volume_accel_.data_size) {
      return true;
    }
    if (device_has_memory(want - map_volume_accel_.data_size)) {
      map_volume_accel_.alloc_to_device(want, false);
      return !device_->have_error();
    }
  }
  return false;
}

bool PhotonCausticsGPU::grow_cache_accel(const size_t needed)
{
  if (cache_accel_used_ != 0) {
    return false;
  }
  /* For the cache's maps, a quarter more each (passes that store more). */
  for (int m = cache_max_; m >= 1; m--) {
    const size_t want = size_t(m) * (needed + needed / 4);
    if (want <= cache_accel_.data_size) {
      return true;
    }
    if (device_has_memory(want - cache_accel_.data_size)) {
      cache_accel_.alloc_to_device(want, false);
      return !device_->have_error();
    }
  }
  return false;
}

void PhotonCausticsGPU::free_volume_memory()
{
  bool cached_volume = false;
  for (const CachedMap &entry : cache_) {
    cached_volume |= entry.num_volume_stored > 0;
  }
  if (cached_volume) {
    cache_clear();
  }
  size_t freed = map_volume_photons_.memory_size() + map_volume_accel_.memory_size() +
                 volume_aabbs_.memory_size() + volume_accel_temp_.memory_size() +
                 volume_accel_chunk_.memory_size() + bounds_partials_.memory_size();
  map_volume_photons_.free();
  map_volume_accel_.free();
  volume_aabbs_.free();
  volume_accel_temp_.free();
  volume_accel_chunk_.free();
  bounds_partials_.free();
  /* The cache's, unless it keeps maps without volume photons. */
  if (cache_.empty()) {
    freed += cache_volume_photons_.memory_size() + cache_accel_.memory_size();
    cache_volume_photons_.free();
    cache_accel_.free();
  }
  map_volume_used_ = 0;
  map_volume_accel_used_ = 0;
  if (freed > 0) {
    LOG_INFO << "Caustic photons (GPU): volume photon memory freed ("
             << string_human_readable_size(freed) << ")";
  }
}

/* B9: the split can finish long before the renderer gives the other arrays back. */
void PhotonCausticsGPU::free_split_growth()
{
  split_.free();
  /* M3.13.T3-D: keep the plan space claimed before the integrator states. */
  if (split_settings_.enabled()) {
    const size_t paths = std::min(size_t(max(reserved_paths_, 1)),
                                  size_t(PHOTON_GPU_MAX_BATCH_PATHS));
    const size_t events = std::clamp(paths / 64, size_t(1024), size_t(65536));
    const size_t children = photon_split_budget(split_settings_, reserved_paths_);
    if (split_events_.size() > events) {
      split_events_.alloc(events);
      queue_->zero_to_device(split_events_);
    }
    if (split_sort_.data_size > 4 * events) {
      split_sort_.alloc_to_device(4 * events, true);
    }
    if (split_children_.size() > children) {
      split_children_.free();
      if (children) {
        split_children_.alloc(children);
        queue_->zero_to_device(split_children_);
      }
    }
  }
  split_left_.free();
  split_log_ = PhotonSplitPassLog();
}

void PhotonCausticsGPU::free_growth()
{
  if (capacity_ == 0) {
    return;
  }
  const size_t before = memory_size();
  /* The render call's maps, and a pass traced but not built yet (its photons are in the pass
   * arrays). */
  clear_map();
  has_pending_ = false;
  pending_photons_ = 0;
  pending_volume_ = 0;
  pending_counted_ = false;
  /* The map cache holds the maps of one scene state; what follows is another (a view layer) or
   * nothing (device_free()). */
  cache_clear();
  cache_photons_.free();
  cache_cells_.free();
  cache_volume_photons_.free();
  cache_accel_.free();
  free_volume_memory();
  /* Scratch allocated where a pass needs it. */
  free_split_growth();
  path_counts_.free();
  path_offsets_.free();
  /* Guiding's words (guide_ensure_arrays()). */
  path_words_.free();
  pass_words_.free();
  map_words_.free();
  caustic_pixels_.free();
  scan_block_sums_.clear();
  const auto shrink = [](auto &mem, const size_t size) {
    if (mem.data_size > size) {
      mem.alloc_to_device(size, true);
    }
  };
  shrink(pass_photons_, reserved_capacity_);
  shrink(keys_, reserved_capacity_);
  shrink(keys_b_, reserved_capacity_);
  shrink(values_, reserved_capacity_);
  shrink(values_b_, reserved_capacity_);
  capacity_ = reserved_capacity_;
  shrink(batch_photons_, reserved_batch_capacity_);
  shrink(batch_keys_b_, reserved_batch_capacity_);
  shrink(batch_order_, reserved_batch_capacity_);
  shrink(batch_order_b_, reserved_batch_capacity_);
  if (batch_keys_.data_size > reserved_batch_capacity_) {
    batch_keys_.alloc(reserved_batch_capacity_);
    queue_->zero_to_device(batch_keys_);
  }
  batch_capacity_ = reserved_batch_capacity_;
  batch_paths_limit_ = 0;
  shrink(histogram_, reserved_histogram_);
  shrink(map_photons_, reserved_map_photons_);
  shrink(map_cells_, reserved_map_cells_);
  growth_unsettled_ = false;
  memory_short_ = false;
  growth_volume_share_ = 0.0;
  volume_margin_ = false;
  growth_projected_ = 0;
  growth_ceiling_ = 0;
  beam_fit_limit_ = 0;
  /* Hidden memory is learned anew per render (M3.5.T0F-C, review minor 1): a drop that another
   * process's allocation made at that moment, or memory the desktop has given back since, doesn't
   * keep a margin for the rest of the session. */
  if (hidden_bytes_ != 0) {
    LOG_INFO << "Caustic photons (GPU): forgetting the " << string_human_readable_size(hidden_bytes_)
             << " of hidden memory learned in this render";
    hidden_bytes_ = 0;
  }
  hidden_ceiling_ = 0;
  sim_cut_bytes_ = 0;
  sim_cut_lifted_ = false;
  const size_t after = memory_size();
  if (after < before) {
    LOG_INFO << "Caustic photons (GPU): photon memory back to its reservation, "
             << string_human_readable_size(before) << " -> " << string_human_readable_size(after);
  }
}

void PhotonCausticsGPU::forget_render_limits(const char *why, const bool all)
{
  if (beam_fit_limit_ != 0) {
    LOG_INFO << "Caustic photons (GPU): forgetting the beam's limit of " << beam_fit_limit_
             << " photons per pass (" << why << ")";
    beam_fit_limit_ = 0;
  }
  volume_margin_ = false;
  if (!all) {
    if (growth_volume_share_ > 0.0) {
      LOG_INFO << "Caustic photons (GPU): forgetting the growth's room for volume photons ("
               << int(growth_volume_share_ * 100.0 + 0.5) << "% of the photons; " << why << ")";
      growth_volume_share_ = 0.0;
    }
    return;
  }
  if (growth_ceiling_ != 0) {
    LOG_INFO << "Caustic photons (GPU): forgetting the photon arrays' ceiling of "
             << growth_ceiling_ << " photons (" << why << ")";
    growth_ceiling_ = 0;
  }
  if (hidden_bytes_ != 0) {
    LOG_INFO << "Caustic photons (GPU): forgetting the " << string_human_readable_size(hidden_bytes_)
             << " of hidden memory (" << why << ")";
    hidden_bytes_ = 0;
  }
  hidden_ceiling_ = 0;
  sim_cut_bytes_ = 0;
  sim_cut_lifted_ = false;
}

void PhotonCausticsGPU::cache_begin(const uint64_t generation)
{
  if (generation != cache_generation_) {
    if (!cache_.empty()) {
      LOG_DEBUG << "Caustic photons (GPU): the scene changed, " << cache_.size()
                << " maps dropped from the map cache";
    }
    cache_clear();
    /* The maps are traced anew (a scene edit, not a camera move, where the generation stays): the
     * limits this object learned from the memory under the last scene go, as free_growth() lets
     * them go between final renders, which an interactive session never reaches (M3.5.GF, gate
     * review B-m1). Not at the first generation: nothing was learned yet. */
    if (cache_generation_ != ~uint64_t(0)) {
      forget_render_limits("the scene changed", true);
    }
    split_history_.reset_warning();
    cache_generation_ = generation;
  }
}

bool PhotonCausticsGPU::cache_wants(const int pass) const
{
  const int limit = (cache_max_ > 0) ? cache_max_ : photon_caustics_cache_max_passes();
  return cache_max_ >= 0 && pass >= 1 && pass <= limit && int(cache_.size()) < limit;
}

const PhotonCausticsGPU::CachedMap *PhotonCausticsGPU::find_cached(const KernelPhotonEmit &emit,
                                                                   const int num_paths) const
{
  for (const CachedMap &entry : cache_) {
    if (entry.pass == emit.pass && entry.seed == emit.seed && entry.num_paths == num_paths &&
        entry.split_sums.enabled == split_history_.active(int(emit.pass), split_settings_) &&
        entry.volume_store_probability == emit.volume_store_probability)
    {
      return &entry;
    }
  }
  return nullptr;
}

void PhotonCausticsGPU::cache_set_footprint(const KernelPhotonFootprint &footprint)
{
  /* M3.13.T1: drop stale maps before lookup, keeping this scene's learned memory limits. */
  if (!photon_same_footprint(cache_footprint_, footprint)) {
    cache_clear();
    cache_footprint_ = footprint;
  }
}

bool PhotonCausticsGPU::cache_has(const KernelPhotonEmit &emit, const int num_paths) const
{
  return find_cached(emit, num_paths) != nullptr;
}

bool PhotonCausticsGPU::cache_reserve(const size_t num_surface,
                                      const size_t num_volume,
                                      const int chunk)
{
  if (cache_max_ != 0) {
    return cache_max_ > 0;
  }
  const int limit = photon_caustics_cache_max_passes();
  if (limit <= 0) {
    cache_max_ = -1;
    return false;
  }
  /* Room per map for passes that store a quarter more than this one. */
  const size_t per_photons = num_surface + num_surface / 4 + 1024;
  const size_t per_cells = photon_grid_table_size(per_photons) + 1;
  const size_t per_volume = (num_volume > 0) ? num_volume + num_volume / 4 + 1024 : 0;
  const size_t per_accel = (num_volume > 0) ? volume_accel_bytes(per_volume, chunk) : 0;
  const size_t map_bytes = per_photons * sizeof(KernelPhotonGPU) + per_cells * sizeof(uint) +
                           per_volume * sizeof(KernelPhotonGPU) + per_accel;
  const auto growth = [&](const size_t n) {
    const auto grow = [](const size_t want, const size_t have, const size_t bytes) {
      return (want > have) ? (want - have) * bytes : size_t(0);
    };
    return grow(n * per_photons, cache_photons_.data_size, sizeof(KernelPhotonGPU)) +
           grow(n * per_cells, cache_cells_.data_size, sizeof(uint)) +
           grow(n * per_volume, cache_volume_photons_.data_size, sizeof(KernelPhotonGPU)) +
           grow(n * per_accel, cache_accel_.data_size, 1);
  };
  /* As many maps as the cache's share holds, at least PHOTON_CACHE_MIN_PASSES; fewer where
   * the device lacks the memory for them and one more map beside them (D52: the cache takes
   * memory only where the passes after it keep theirs). */
  int num = int(std::min(std::max(cache_budget_ / std::max(map_bytes, size_t(1)),
                                  size_t(PHOTON_CACHE_MIN_PASSES)),
                         size_t(limit)));
  while (num > 0 && growth(num) != 0 && !device_has_memory(growth(num) + map_bytes)) {
    num--;
  }
  if (num == 0) {
    LOG_INFO << "Caustic photons (GPU): no memory for the map cache (maps of "
             << string_human_readable_size(map_bytes) << ")";
    cache_max_ = -1;
    return false;
  }
  const auto alloc = [&](auto &mem, const size_t want) {
    if (want > mem.data_size) {
      mem.alloc_to_device(want, false);
    }
  };
  alloc(cache_photons_, num * per_photons);
  alloc(cache_cells_, num * per_cells);
  alloc(cache_volume_photons_, num * per_volume);
  alloc(cache_accel_, num * per_accel);
  if (device_->have_error()) {
    cache_max_ = -1;
    return false;
  }
  cache_max_ = num;
  LOG_INFO << "Caustic photons (GPU): map cache for the first " << num << " passes, "
           << string_human_readable_size(cache_photons_.memory_size() + cache_cells_.memory_size() +
                                         cache_volume_photons_.memory_size() +
                                         cache_accel_.memory_size());
  return true;
}

bool PhotonCausticsGPU::cache_fits(const size_t num_surface, const size_t num_volume, const int chunk)
{
  const size_t num_cells = (num_surface > 0) ? photon_grid_table_size(num_surface) + 1 : 0;
  return int(cache_.size()) < cache_max_ &&
         cache_photons_used_ + num_surface <= cache_photons_.data_size &&
         cache_cells_used_ + num_cells <= cache_cells_.data_size &&
         cache_volume_used_ + num_volume <= cache_volume_photons_.data_size &&
         (num_volume == 0 ||
          (chunk > 0 &&
           cache_accel_used_ + volume_accel_bytes(num_volume, chunk) <= cache_accel_.data_size));
}

int PhotonCausticsGPU::add_cached_map(const KernelPhotonEmit &emit,
                                      const int num_paths,
                                      const float radius,
                                      const bool keep_rebuilt,
                                      const bool rebuild_coarse,
                                      PhotonPassGPUStats &stats)
{
  stats = PhotonPassGPUStats();
  /* The entry's grid may be built again and kept below. */
  CachedMap *entry = const_cast<CachedMap *>(find_cached(emit, num_paths));
  if (entry == nullptr) {
    return -1;
  }
  if (num_maps_ >= max_maps()) {
    return 0;
  }
  /* After the deferred passes so far: a group's maps are consecutive (flush_group()). */
  flush_group();

  /* A grid that doesn't serve the radius, or one far too coarse for it, built again into the kept
   * map's own memory and kept (PHOTON_CACHE_HEADROOM, PHOTON_CACHE_COARSE): from a copy of its
   * records in the call's map memory, sorted by the new grid's slots back into its place. */
  if (keep_rebuilt && entry->num_surface > 0 &&
      (radius > entry->radius ||
       (rebuild_coarse && radius * PHOTON_CACHE_COARSE < entry->radius)))
  {
    const double start = time_dt();
    const bool coarse = (radius <= entry->radius);
    const size_t num_surface = entry->num_surface;
    if (num_surface > capacity_) {
      return -1;
    }
    if (map_photons_used_ + num_surface > map_photons_.data_size) {
      if (num_maps_ > 0) {
        return 0;
      }
      if (!alloc_map_memory_for(num_surface, false) ||
          map_photons_used_ + num_surface > map_photons_.data_size)
      {
        return -1;
      }
    }
    const device_ptr d_copy = map_photons_.device_pointer +
                              map_photons_used_ * sizeof(KernelPhotonGPU);
    {
      device_ptr d_order = values_.device_pointer;
      device_ptr d_records = device_ptr(entry->map.gpu_photons);
      device_ptr d_copy_out = d_copy;
      int n = int(num_surface);
      const DeviceKernelArguments iota_args(&d_order, &n);
      queue_->enqueue(DEVICE_KERNEL_PHOTON_IOTA, n, iota_args);
      const DeviceKernelArguments gather_args(&d_records, &d_order, &d_copy_out, &n);
      queue_->enqueue(DEVICE_KERNEL_PHOTON_GRID_GATHER, n, gather_args);
    }
    const float built = coarse ? radius : radius * PHOTON_CACHE_HEADROOM;
    KernelPhotonMap built_map = entry->map;
    PhotonCausticsPass::set_map_radius(built_map, built);
    bool order_in_b = false;
    build_grid(d_copy,
               num_surface,
               num_surface,
               size_t(entry->map.table_mask) + 1,
               built_map.cell_size_inv,
               device_ptr(entry->map.gpu_photons),
               device_ptr(entry->map.cell_start),
               order_in_b);
    if (device_->have_error()) {
      return -1;
    }
    LOG_TRACE << "Caustic photons (GPU): pass " << emit.pass << "'s kept grid built again for radius "
              << built << " (" << (coarse ? "too coarse, " : "") << "was " << entry->radius
              << ", gathers " << radius << ")";
    entry->map.cell_size_inv = built_map.cell_size_inv;
    entry->radius = built;
    stats.num_rebuilt = 1;
    stats.rebuilt_coarse = coarse;
    stats.build_time = time_dt() - start;
  }

  KernelPhotonMap map = entry->map;
  /* The pass's time slab (the one the entry was traced in: a frame's slabs don't change within
   * a cache generation) and the seed of its gathers' dither. */
  PhotonCausticsPass::set_map_pass_data(map, emit);
  /* The grid serves gathers up to the radius it was built for (cells of twice that), the beam's
   * acceleration structure those up to the radius its boxes are grown by. */
  const bool grid_serves = entry->num_surface == 0 || radius <= entry->radius;
  const bool beam_serves = entry->num_volume == 0 || radius <= entry->beam_radius;
  if (!grid_serves || !beam_serves) {
    const double start = time_dt();
    const size_t num_surface = entry->num_surface;
    const size_t num_volume = entry->num_volume;
    const size_t table_size = (num_surface > 0) ? photon_grid_table_size(num_surface) : 0;
    int chunk = 0;
    if (!beam_serves) {
      if (!alloc_volume_accel_scratch(num_volume, chunk)) {
        return -1;
      }
      const size_t accel = volume_accel_bytes(num_volume, chunk);
      if (map_volume_accel_used_ + accel > map_volume_accel_.data_size) {
        if (num_maps_ > 0) {
          return 0;
        }
        if (!device_has_memory(map_volume_accel_used_ + accel - map_volume_accel_.data_size)) {
          return -1;
        }
        map_volume_accel_.alloc_to_device(map_volume_accel_used_ + accel, false);
        if (device_->have_error()) {
          return -1;
        }
      }
    }
    if (!grid_serves) {
      if (num_surface > capacity_) {
        return -1;
      }
      if (map_photons_used_ + num_surface > map_photons_.data_size ||
          map_cells_used_ + table_size + 1 > map_cells_.data_size)
      {
        if (num_maps_ > 0) {
          return 0;
        }
        if (!alloc_map_memory_for(num_surface, false) ||
            map_photons_used_ + num_surface > map_photons_.data_size ||
            map_cells_used_ + table_size + 1 > map_cells_.data_size)
        {
          return -1;
        }
      }
      /* The kept records are sorted by their slots of the old grid: sorted again by the new
       * grid's (stably), the same photons in another order within a slot than a pass traced now
       * (the same gather up to float order). */
      const device_ptr d_photons_out = map_photons_.device_pointer +
                                       map_photons_used_ * sizeof(KernelPhotonGPU);
      const device_ptr d_cells_out = map_cells_.device_pointer + map_cells_used_ * sizeof(uint);
      PhotonCausticsPass::set_map_radius(map, radius);
      bool order_in_b = false;
      build_grid(device_ptr(entry->map.gpu_photons),
                 num_surface,
                 num_surface,
                 table_size,
                 map.cell_size_inv,
                 d_photons_out,
                 d_cells_out,
                 order_in_b);
      map.gpu_photons = (const KernelPhotonGPU *)d_photons_out;
      map.cell_start = (const uint *)d_cells_out;
      map.table_mask = uint(table_size - 1);
      map_photons_used_ += num_surface;
      map_cells_used_ += table_size + 1;
    }
    if (!beam_serves) {
      /* The boxes' padding reads the volume photons' bounds (photon_volume_aabbs). */
      float *bounds = volume_bounds_.data();
      bounds[0] = entry->map.volume_bounds_min.x;
      bounds[1] = entry->map.volume_bounds_min.y;
      bounds[2] = entry->map.volume_bounds_min.z;
      bounds[3] = entry->map.volume_bounds_max.x;
      bounds[4] = entry->map.volume_bounds_max.y;
      bounds[5] = entry->map.volume_bounds_max.z;
      queue_->copy_to_device(volume_bounds_);
      map.radius = radius;
      if (!build_volume_accel(
              device_ptr(entry->map.gpu_volume_photons),
              num_volume,
              chunk,
              map_volume_accel_,
              map_volume_accel_used_,
              map,
              stats,
              [&](const size_t needed) { return grow_call_accel(needed, num_volume); }))
      {
        if (!grid_serves) {
          /* The pass is traced instead: the grid built again above leaves the call's memory. */
          map_photons_used_ -= num_surface;
          map_cells_used_ -= table_size + 1;
        }
        return -1;
      }
    }
    stats.build_time += time_dt() - start;
    LOG_TRACE << "Caustic photons (GPU): pass " << emit.pass << " from the map cache, its "
              << (grid_serves ? "" : "grid ") << (beam_serves ? "" : "beam ")
              << "built again for radius " << radius << " (kept for " << entry->radius << ", "
              << entry->beam_radius << ") in " << stats.build_time << " s";
  }
  PhotonCausticsPass::set_map_gather_radius(map, radius);
  map.caustic_pixels = caustic_pixels_pointer(int(emit.pass));
  /* Guiding: a kept map's pass isn't counted. */
  guide_set_map(map, false, 0);
  guide_map(num_maps_) = GuideMap();
  maps_.data()[num_maps_] = map;
  num_maps_++;
  stats.num_paths = 0;
  if (entry->split_sums.enabled) {
    split_history_.set_pass(int(emit.pass), entry->split_sums, split_settings_);
  }
  stats.num_stored = entry->num_surface + entry->num_volume;
  stats.num_volume = entry->num_volume_stored;
  stats.num_volume_pass = entry->num_volume_pass;
  return device_->have_error() ? -1 : 1;
}

/* The beam estimate's acceleration structure (Volume Caustics, photon_beam_* in
 * kernel/integrator/photon_caustics.h): records per cluster, a custom primitive, and clusters per
 * GAS, by default and with CYCLES_PHOTON_BEAM_CLUSTER and CYCLES_PHOTON_BEAM_CHUNK (debug settings,
 * for measurements and the exactly-once check). Chunks shrink, down to the smallest, while the
 * device lacks the memory for a chunk's build.
 *
 * One photon per primitive: a cluster's box spans its records' spacing, which in sparse fog (world
 * fog far from the scene) is far larger than the gather radius, and every ray through a box tests
 * the cluster's photons. Measured at 1920x1080 on an RTX 4070 Ti (M4core T2, 100M photon paths per
 * pass, 2 mm radius): camera time per sample in world fog 175 ms with 1 per cluster, 3.7 s with 2,
 * 8.6 s with 4 (stock 69 ms); in a fog box 110 and 138 ms (stock 43 ms); the structures' build 43
 * against 13 ms per pass in world fog, 290 MB more at peak. Chunks of 2^23 photons were no faster
 * than of 2^21 and took 170 MB more. */
#define PHOTON_GPU_BEAM_CLUSTER 1
#define PHOTON_GPU_BEAM_CHUNK (1 << 21)
#define PHOTON_GPU_BEAM_MIN_CHUNK 4096
/* OPTIX_ACCEL_BUFFER_BYTE_ALIGNMENT: each acceleration structure in the map memory starts on it. */
#define PHOTON_GPU_ACCEL_ALIGNMENT 128

static size_t photon_accel_align(const size_t bytes)
{
  return (bytes + PHOTON_GPU_ACCEL_ALIGNMENT - 1) / PHOTON_GPU_ACCEL_ALIGNMENT *
         PHOTON_GPU_ACCEL_ALIGNMENT;
}

static int photon_env_int(const char *name, const int fallback, const int lo, const int hi)
{
  const char *value = getenv(name);
  return (value && *value) ? std::clamp(atoi(value), lo, hi) : fallback;
}

int PhotonCausticsGPU::beam_cluster_size()
{
  static const int size = photon_env_int(
      "CYCLES_PHOTON_BEAM_CLUSTER", PHOTON_GPU_BEAM_CLUSTER, 1, 64);
  return size;
}

int PhotonCausticsGPU::beam_chunk_clusters()
{
  static const int size = photon_env_int(
      "CYCLES_PHOTON_BEAM_CHUNK", PHOTON_GPU_BEAM_CHUNK, 1, 1 << 28);
  return size;
}

/* GAS compaction (M3 design 5.3; every fog scene, D58): each chunk's GAS is built into scratch of a
 * full chunk's size, its compacted size read back (a sync per chunk) and the GAS compacted into
 * the map memory: a fog box's structures shrink 4-7%, world fog's about half. Off with
 * CYCLES_PHOTON_BEAM_COMPACT=0 (a debug setting, for comparisons). */
static bool photon_beam_compact()
{
  static const bool compact = []() {
    const char *value = getenv("CYCLES_PHOTON_BEAM_COMPACT");
    return !(value && atoi(value) == 0);
  }();
  return compact;
}

bool PhotonCausticsGPU::volume_accel_sizes(const size_t num_volume,
                                           const int chunk_clusters,
                                           size_t &r_output,
                                           size_t &r_temp,
                                           size_t *r_ias)
{
  r_output = 0;
  r_temp = 0;
  if (r_ias) {
    *r_ias = 0;
  }
  if (num_volume == 0) {
    return true;
  }
  const bool compact = photon_beam_compact();
  const size_t clusters = divide_up(num_volume, size_t(beam_cluster_size()));
  const size_t chunks = divide_up(clusters, size_t(chunk_clusters));
  const size_t last = clusters - (chunks - 1) * size_t(chunk_clusters);
  size_t output = 0;
  size_t temp = 0;
  if (chunks > 1) {
    if (!device_->photon_accel_sizes(false, chunk_clusters, output, temp, compact)) {
      return false;
    }
    r_output += (chunks - 1) * photon_accel_align(output);
    r_temp = max(r_temp, temp);
  }
  if (!device_->photon_accel_sizes(false, int(last), output, temp, compact)) {
    return false;
  }
  r_output += photon_accel_align(output);
  r_temp = max(r_temp, temp);
  if (!device_->photon_accel_sizes(true, int(chunks), output, temp)) {
    return false;
  }
  r_output += photon_accel_align(output);
  r_temp = max(r_temp, temp);
  if (r_ias) {
    *r_ias = photon_accel_align(output);
  }
  return true;
}

size_t PhotonCausticsGPU::volume_accel_bytes(const size_t num_volume, const int chunk_clusters)
{
  size_t output = 0;
  size_t temp = 0;
  size_t ias = 0;
  volume_accel_sizes(num_volume, chunk_clusters, output, temp, &ias);
  if (!photon_beam_compact() || num_volume == 0) {
    return output;
  }
  if (beam_compact_ratio_ < 0.0) {
    /* Not known before the first build: that build sizes its memory by the GASes' compacted size
     * (build_volume_accel()). */
    return 0;
  }
  /* By the share the last build's GASes kept, with a tenth more and each chunk's alignment. */
  const size_t clusters = divide_up(num_volume, size_t(beam_cluster_size()));
  const size_t chunks = divide_up(clusters, size_t(chunk_clusters));
  const size_t gas = output - ias;
  const size_t estimate = size_t(double(gas) * std::min(beam_compact_ratio_ * 1.1, 1.0)) +
                          chunks * PHOTON_GPU_ACCEL_ALIGNMENT + ias;
  return std::min(estimate, output);
}

size_t PhotonCausticsGPU::volume_reserve_bytes(const size_t num_volume)
{
  /* As claim_volume_reserve() claims it: one map of volume photons, the build's scratch for the
   * default chunks and the whole output. */
  const size_t clusters = divide_up(max(num_volume, size_t(1)), size_t(beam_cluster_size()));
  const int chunk = int(min(size_t(beam_chunk_clusters()), clusters));
  size_t output = 0;
  size_t temp = 0;
  if (!volume_accel_sizes(num_volume, chunk, output, temp)) {
    return SIZE_MAX / 4;
  }
  size_t chunk_output = 0;
  if (photon_beam_compact()) {
    size_t chunk_temp = 0;
    if (!device_->photon_accel_sizes(false, chunk, chunk_output, chunk_temp, true)) {
      return SIZE_MAX / 4;
    }
    chunk_output = photon_accel_align(chunk_output);
  }
  return num_volume * sizeof(KernelPhotonGPU) + output + temp +
         size_t(chunk) * 6 * sizeof(float) + chunk_output;
}

void PhotonCausticsGPU::claim_volume_reserve(const size_t num_volume)
{
  /* The beam of a pass of num_volume volume photons, claimed without a check of the device's
   * memory: reserve() sized the reservation to hold it (volume_reserve_bytes()). The output is the
   * whole one, since the compacted size isn't known before the first build (which then claims
   * nothing more, build_volume_accel()). */
  const size_t clusters = divide_up(max(num_volume, size_t(1)), size_t(beam_cluster_size()));
  const int chunk = int(min(size_t(beam_chunk_clusters()), clusters));
  size_t output = 0;
  size_t temp = 0;
  if (!volume_accel_sizes(num_volume, chunk, output, temp)) {
    return;
  }
  size_t chunk_output = 0;
  if (photon_beam_compact()) {
    size_t chunk_temp = 0;
    if (device_->photon_accel_sizes(false, chunk, chunk_output, chunk_temp, true)) {
      chunk_output = photon_accel_align(chunk_output);
    }
  }
  const size_t aabbs = size_t(chunk) * 6;
  if (temp > volume_accel_temp_.data_size) {
    volume_accel_temp_.alloc_to_device(temp, false);
  }
  if (aabbs > volume_aabbs_.data_size) {
    volume_aabbs_.alloc_to_device(aabbs, false);
  }
  if (chunk_output > volume_accel_chunk_.data_size) {
    volume_accel_chunk_.alloc_to_device(chunk_output, false);
  }
  if (output > map_volume_accel_.data_size) {
    map_volume_accel_.alloc_to_device(output, false);
  }
}

bool PhotonCausticsGPU::alloc_volume_accel_scratch(const size_t num_volume,
                                                   int &r_chunk_clusters)
{
  const size_t clusters = divide_up(max(num_volume, size_t(1)), size_t(beam_cluster_size()));
  int chunk = int(min(size_t(beam_chunk_clusters()), clusters));
  const bool compact = photon_beam_compact();
  for (;;) {
    size_t output = 0;
    size_t temp = 0;
    if (!volume_accel_sizes(num_volume, chunk, output, temp)) {
      return false;
    }
    /* With compaction a chunk's GAS is built here first. */
    size_t chunk_output = 0;
    if (compact) {
      size_t chunk_temp = 0;
      if (!device_->photon_accel_sizes(false, chunk, chunk_output, chunk_temp, true)) {
        return false;
      }
      chunk_output = photon_accel_align(chunk_output);
    }
    const size_t aabbs = size_t(chunk) * 6;
    const size_t growth = ((temp > volume_accel_temp_.data_size) ?
                               temp - volume_accel_temp_.data_size :
                               0) +
                          ((aabbs > volume_aabbs_.data_size) ?
                               (aabbs - volume_aabbs_.data_size) * sizeof(float) :
                               0) +
                          ((chunk_output > volume_accel_chunk_.data_size) ?
                               chunk_output - volume_accel_chunk_.data_size :
                               0);
    if (growth == 0 || device_has_memory(growth)) {
      if (temp > volume_accel_temp_.data_size) {
        volume_accel_temp_.alloc_to_device(temp, false);
      }
      if (aabbs > volume_aabbs_.data_size) {
        volume_aabbs_.alloc_to_device(aabbs, false);
      }
      if (chunk_output > volume_accel_chunk_.data_size) {
        volume_accel_chunk_.alloc_to_device(chunk_output, false);
      }
      r_chunk_clusters = chunk;
      return !device_->have_error();
    }
    if (chunk <= PHOTON_GPU_BEAM_MIN_CHUNK) {
      return false;
    }
    chunk = max(chunk / 2, PHOTON_GPU_BEAM_MIN_CHUNK);
  }
}

bool PhotonCausticsGPU::build_volume_accel(const device_ptr records,
                                           const size_t num_volume,
                                           const int chunk,
                                           device_only_memory<uchar> &out,
                                           size_t &out_used,
                                           KernelPhotonMap &map,
                                           PhotonPassGPUStats &stats,
                                           const std::function<bool(size_t)> &grow)
{
  const double start = time_dt();
  const bool compact = photon_beam_compact();
  size_t output = 0;
  size_t temp = 0;
  size_t ias_bytes = 0;
  if (chunk <= 0 || !volume_accel_sizes(num_volume, chunk, output, temp, &ias_bytes) ||
      temp > volume_accel_temp_.data_size || size_t(chunk) * 6 > volume_aabbs_.data_size)
  {
    return false;
  }
  const size_t cluster_size = size_t(beam_cluster_size());
  const size_t clusters = divide_up(num_volume, cluster_size);
  if (size_t(chunk) < min(size_t(beam_chunk_clusters()), clusters) && !logged_small_chunk_) {
    /* alloc_volume_accel_scratch() found no memory for the default chunks' build: more, smaller
     * GASes, a little more memory and a slower beam (decision D52: the beam is kept). */
    LOG_INFO << "Caustic photons (GPU): the beam's acceleration structure over the " << num_volume
             << " volume photons of pass " << pending_emit_.pass << " is built in chunks of "
             << chunk << " clusters instead of "
             << min(size_t(beam_chunk_clusters()), clusters)
             << ", as the device's free memory allows";
    logged_small_chunk_ = true;
  }
  const size_t chunks = divide_up(clusters, size_t(chunk));
  KernelPhotonAccelInstance *instances = volume_instances_.alloc(chunks);
  device_ptr d_records = records;
  device_ptr d_aabbs = volume_aabbs_.device_pointer;
  device_ptr d_bounds = volume_bounds_.device_pointer;
  int n = int(num_volume);
  int k = int(cluster_size);
  float radius = map.radius;
  /* A chunk's boxes and its GAS: into `gas_out` (the chunk scratch with compaction, else `out`),
   * with its compacted size to volume_compacted_size_. */
  const auto build_chunk = [&](const size_t i,
                               const device_ptr gas_out,
                               const size_t gas_room,
                               size_t &r_gas_output,
                               uint64_t &r_handle) {
    int first = int(i * size_t(chunk));
    int num = int(min(size_t(chunk), clusters - size_t(first)));
    {
      const DeviceKernelArguments args(
          &d_records, &n, &k, &first, &num, &radius, &d_bounds, &d_aabbs);
      queue_->enqueue(DEVICE_KERNEL_PHOTON_VOLUME_AABBS, num, args);
    }
    size_t gas_temp = 0;
    return device_->photon_accel_sizes(false, num, r_gas_output, gas_temp, compact) &&
           r_gas_output <= gas_room &&
           device_->photon_accel_build(queue_,
                                       false,
                                       d_aabbs,
                                       num,
                                       volume_accel_temp_.device_pointer,
                                       volume_accel_temp_.data_size,
                                       gas_out,
                                       r_gas_output,
                                       r_handle,
                                       compact,
                                       compact ? volume_compacted_size_.device_pointer : 0);
  };
  const auto read_compacted_size = [&]() -> size_t {
    queue_->copy_from_device(volume_compacted_size_);
    if (!queue_->synchronize()) {
      return 0;
    }
    return size_t(volume_compacted_size_.data()[0]);
  };
  if (compact) {
    if (volume_compacted_size_.size() == 0) {
      volume_compacted_size_.alloc(1);
      queue_->zero_to_device(volume_compacted_size_);
    }
    if (beam_compact_ratio_ < 0.0) {
      /* The first build: its GASes' compacted sizes first (built once more below), so that the
       * memory for them is claimed at their compacted size. */
      size_t needed = 0;
      size_t measured_full = 0;
      size_t measured_compacted = 0;
      for (size_t i = 0; i < chunks; i++) {
        size_t gas_output = 0;
        uint64_t handle = 0;
        if (!build_chunk(
                i, volume_accel_chunk_.device_pointer, volume_accel_chunk_.data_size, gas_output, handle))
        {
          return false;
        }
        const size_t compacted = read_compacted_size();
        if (compacted == 0) {
          return false;
        }
        needed += photon_accel_align(compacted);
        measured_full += gas_output;
        measured_compacted += compacted;
      }
      needed += ias_bytes;
      if (out_used + needed > out.data_size && !grow(needed)) {
        /* No room for them (other maps of the call hold the memory): the ratio measured, so that
         * the pass's next build is sized by it (build_map()). */
        beam_compact_ratio_ = double(measured_compacted) / double(max(measured_full, size_t(1)));
        return false;
      }
    }
  }
  else if (out_used + output > out.data_size) {
    return false;
  }
  device_ptr d_out = out.device_pointer + out_used;
  const device_ptr d_end = out.device_pointer + out.data_size;
  size_t gas_full = 0;
  size_t gas_compacted = 0;
  for (size_t i = 0; i < chunks; i++) {
    size_t gas_output = 0;
    uint64_t handle = 0;
    if (compact) {
      if (!build_chunk(
              i, volume_accel_chunk_.device_pointer, volume_accel_chunk_.data_size, gas_output, handle))
      {
        return false;
      }
      const size_t compacted = read_compacted_size();
      if (compacted == 0) {
        return false;
      }
      if (d_out + compacted > d_end) {
        /* The GASes compact less than the ratio the room was sized by (the last build's, maybe an
         * earlier scene's in the same session): the ratio measured so far, this chunk included, and
         * at least a tenth more than the old one, sizes the pass's next build (build_map()). */
        const double measured = double(gas_compacted + compacted) /
                                double(max(gas_full + gas_output, size_t(1)));
        LOG_DEBUG << "Caustic photons (GPU): the beam's compacted acceleration structures of pass "
                  << pending_emit_.pass << " outgrew their room (compaction ratio "
                  << beam_compact_ratio_ << ", measured " << measured << ")";
        beam_compact_ratio_ = std::min(std::max(measured, beam_compact_ratio_ * 1.1), 1.0);
        return false;
      }
      if (!device_->photon_accel_compact(queue_, handle, d_out, compacted, handle)) {
        return false;
      }
      gas_full += gas_output;
      gas_compacted += compacted;
      gas_output = compacted;
    }
    else if (!build_chunk(i, d_out, size_t(d_end - d_out), gas_output, handle)) {
      return false;
    }
    else {
      gas_full += gas_output;
    }
    KernelPhotonAccelInstance &instance = instances[i];
    instance = KernelPhotonAccelInstance();
    instance.transform[0] = 1.0f;
    instance.transform[5] = 1.0f;
    instance.transform[10] = 1.0f;
    instance.instance_id = uint(i);
    /* The beam's hit group: beam rays pass SBT offset 0 (photon_beam_trace()). */
    instance.sbt_offset = PHOTON_BEAM_SBT_OFFSET;
    instance.visibility_mask = 0xFF;
    instance.traversable = handle;
    d_out += photon_accel_align(gas_output);
  }
  queue_->copy_to_device(volume_instances_);
  size_t ias_output = 0;
  size_t ias_temp = 0;
  uint64_t ias = 0;
  if (!device_->photon_accel_sizes(true, int(chunks), ias_output, ias_temp) ||
      d_out + ias_output > d_end ||
      !device_->photon_accel_build(queue_,
                                   true,
                                   volume_instances_.device_pointer,
                                   int(chunks),
                                   volume_accel_temp_.device_pointer,
                                   volume_accel_temp_.data_size,
                                   d_out,
                                   ias_output,
                                   ias))
  {
    return false;
  }
  d_out += photon_accel_align(ias_output);
  map.volume_traversable = ias;
  map.volume_cluster_size = uint(cluster_size);
  map.volume_chunk_clusters = uint(chunk);
  const size_t used = size_t(d_out - out.device_pointer);
  stats.accel_bytes += used - out_used;
  out_used = used;
  LOG_TRACE << "Caustic photons (GPU): the beam over the " << num_volume << " volume photons of pass "
            << pending_emit_.pass << ": " << chunks << " GASes of " << gas_full << " bytes, "
            << gas_compacted << " compacted, instance AS " << ias_output << " bytes";
  if (compact && gas_full > 0) {
    const bool first = beam_compact_ratio_ < 0.0;
    beam_compact_ratio_ = double(gas_compacted) / double(gas_full);
    if (first) {
      LOG_INFO << "Caustic photons (GPU): the beam's acceleration structures compacted from "
               << string_human_readable_size(gas_full) << " to "
               << string_human_readable_size(gas_compacted) << " ("
               << 100.0 * beam_compact_ratio_ << "%) over " << num_volume << " volume photons";
    }
  }
  /* Also before the next build reallocates the instances: the instance AS's build reads them. */
  queue_->synchronize();
  stats.accel_time += time_dt() - start;
  return !device_->have_error();
}

void PhotonCausticsGPU::check_volume_accel(const KernelPhotonMap &map)
{
  const int num_segments = photon_env_int("CYCLES_PHOTON_BEAM_CHECK", 0, 0, 1 << 20);
  if (num_segments == 0) {
    return;
  }
  /* Segments through the volume photons' bounds grown by a tenth, in a fixed pseudo-random
   * sequence: every fourth along an axis, every eighth only a few radii long. */
  const float3 lo = float3(map.volume_bounds_min);
  const float3 hi = float3(map.volume_bounds_max);
  const float3 margin = (hi - lo) * 0.1f + make_float3(map.radius);
  float4 *segments = check_segments_.alloc(2 * size_t(num_segments));
  uint rng = 0x12345678u ^ uint(map.num_volume_photons);
  const auto rand = [&rng]() {
    rng = hash_uint(rng);
    return float(rng >> 8) * (1.0f / 16777216.0f);
  };
  const auto point = [&]() {
    return lo - margin + (hi - lo + margin * 2.0f) * make_float3(rand(), rand(), rand());
  };
  for (int i = 0; i < num_segments; i++) {
    const float3 A = point();
    float3 B = point();
    if (i % 4 == 1) {
      const int axis = (i / 4) % 3;
      const float delta = ((rand() < 0.5f) ? -1.0f : 1.0f) * reduce_max(hi - lo);
      B = A + make_float3((axis == 0) ? delta : 0.0f,
                          (axis == 1) ? delta : 0.0f,
                          (axis == 2) ? delta : 0.0f);
    }
    float length = len(B - A);
    const float3 D = (length > 0.0f) ? (B - A) / length : make_float3(0.0f, 0.0f, 1.0f);
    if (i % 8 == 3) {
      length = 4.0f * map.radius;
    }
    const float t0 = rand() * 0.25f * length;
    segments[2 * i] = make_float4(A.x, A.y, A.z, t0);
    segments[2 * i + 1] = make_float4(D.x, D.y, D.z, length);
  }
  queue_->copy_to_device(check_segments_);
  /* The map as the device sees it: in maps_, at its index in the call. */
  queue_->copy_to_device(maps_);
  /* Where the segments traced in pieces are cut at photons (KernelPhotonBeamCheck::bounds): found
   * by a first brute-force pass. */
  uint64_t *bounds = check_bounds_.alloc(2 * size_t(num_segments));
  std::fill(bounds, bounds + 2 * size_t(num_segments), ~uint64_t(0));
  queue_->copy_to_device(check_bounds_);
  KernelPhotonBeamCheck &check = *check_.alloc(1);
  check.map = (const KernelPhotonMap *)maps_.device_pointer + num_maps_;
  check.segments = (const float4 *)check_segments_.device_pointer;
  check.num_segments = uint(num_segments);
  check.bounds = (uint64_t *)check_bounds_.device_pointer;
  check.bounds_pass = 1;
  queue_->copy_to_device(check_);
  check_results_.alloc(3 * size_t(num_segments));
  check_brute_.alloc(3 * size_t(num_segments));
  queue_->zero_to_device(check_results_);
  queue_->zero_to_device(check_brute_);
  device_ptr d_check = check_.device_pointer;
  device_ptr d_results = check_results_.device_pointer;
  device_ptr d_brute = check_brute_.device_pointer;
  {
    const DeviceKernelArguments args(&d_check, &d_brute);
    queue_->enqueue(DEVICE_KERNEL_PHOTON_BEAM_CHECK_BRUTE, int(map.num_volume_photons), args);
  }
  queue_->synchronize();
  check.bounds_pass = 0;
  queue_->copy_to_device(check_);
  const double start = time_dt();
  {
    const DeviceKernelArguments args(&d_check, &d_results);
    queue_->enqueue(DEVICE_KERNEL_PHOTON_BEAM_CHECK, num_segments, args);
  }
  queue_->synchronize();
  const double trace_time = time_dt() - start;
  {
    const DeviceKernelArguments args(&d_check, &d_brute);
    queue_->enqueue(DEVICE_KERNEL_PHOTON_BEAM_CHECK_BRUTE, int(map.num_volume_photons), args);
  }
  queue_->copy_from_device(check_results_);
  queue_->copy_from_device(check_brute_);
  queue_->synchronize();
  const uint64_t *a = check_results_.data();
  const uint64_t *b = check_brute_.data();
  uint64_t total = 0;
  uint64_t most = 0;
  int differ = 0;
  int empty = 0;
  for (int i = 0; i < num_segments; i++) {
    total += b[3 * i];
    most = max(most, b[3 * i]);
    empty += (b[3 * i] == 0);
    if (a[3 * i] != b[3 * i] || a[3 * i + 1] != b[3 * i + 1] || a[3 * i + 2] != b[3 * i + 2]) {
      if (differ < 8) {
        LOG_ERROR << "Caustic photons (GPU): beam check, pass " << pending_emit_.pass
                  << " segment " << i << ": the beam counts " << a[3 * i] << " photons, every "
                  << "photon tested counts " << b[3 * i];
      }
      differ++;
    }
  }
  LOG_INFO << "Caustic photons (GPU): beam check, pass " << pending_emit_.pass << ": "
           << num_segments << " segments, " << total << " photons counted (at most " << most
           << " by one, " << empty << " segments with none) of " << map.num_volume_photons
           << " in " << divide_up(size_t(map.num_volume_photons), size_t(map.volume_cluster_size))
           << " clusters of " << map.volume_cluster_size << " in chunks of "
           << map.volume_chunk_clusters << ", every other segment traced in up to "
           << PHOTON_BEAM_CHECK_PIECES + 2 << " pieces cut at photons and even steps; " << differ
           << " segments differ from the brute-force count (traced in " << trace_time << " s)";
}

size_t PhotonCausticsGPU::count_volume(const size_t num_photons, const device_ptr photons)
{
  if (num_photons == 0) {
    return 0;
  }
  queue_->zero_to_device(volume_count_);
  device_ptr d_photons = (photons != 0) ? photons : pass_photons_.device_pointer;
  device_ptr d_count = volume_count_.device_pointer;
  int n = int(num_photons);
  const DeviceKernelArguments args(&d_photons, &n, &d_count);
  queue_->enqueue(DEVICE_KERNEL_PHOTON_VOLUME_COUNT, n, args);
  queue_->copy_from_device(volume_count_);
  queue_->synchronize();
  return size_t(volume_count_.data()[0]);
}

bool PhotonCausticsGPU::build_map(PhotonPassGPUStats &stats)
{
  if (fast_pending_) {
    /* A pass traced without round trips: its map's room was set aside when it was traced, its
     * grid is built with its group's (flush_group()). */
    num_maps_++;
    has_pending_ = false;
    fast_pending_ = false;
    stats.num_volume = 0;
    stats.num_volume_pass = 0;
    return !device_->have_error();
  }
  if (!has_pending_ || num_maps_ >= max_maps()) {
    return false;
  }
  /* Whether the map memory has room beside the call's other maps for a map of num_surface surface
   * and num_volume volume photons, the latter's beam acceleration structure built in chunks of
   * `chunk` clusters (0: not even the smallest chunks' build gets the memory). */
  /* The grid table of such a map in the map memory (counted_table_size()). */
  const auto table_for = [this](const size_t num_surface, const size_t num_volume) {
    return counted_table_size(num_surface,
                              guide_pending_counted(false, num_surface + num_volume),
                              pending_guide_paths_);
  };
  const auto map_fits =
      [this, &table_for](const size_t num_surface, const size_t num_volume, const int chunk) {
        const size_t num_cells = (num_surface > 0) ? table_for(num_surface, num_volume) + 1 : 0;
        return map_photons_used_ + num_surface <= map_photons_.data_size &&
               map_cells_used_ + num_cells <= map_cells_.data_size &&
               map_volume_used_ + num_volume <= map_volume_photons_.data_size &&
               (num_volume == 0 ||
                (chunk > 0 && map_volume_accel_used_ + volume_accel_bytes(num_volume, chunk) <=
                                  map_volume_accel_.data_size));
      };
  /* The chunk the beam's acceleration structure will be built in (build_volume_accel()): the
   * default, or smaller where the device lacks the memory for its build, whose scratch this claims
   * (alloc_volume_accel_scratch()); smaller chunks make more GASes, so more output memory. */
  int chunk = 0;
  /* A pass to keep goes into the cache's memory if that has room (sized by the generation's first
   * such pass); otherwise it is built as any other pass, into the call's map memory. */
  bool to_cache = false;
  if (pending_cache_) {
    if (!pending_counted_) {
      pending_volume_ = use_volume_ ? count_volume(pending_photons_) : 0;
      pending_counted_ = true;
      if (device_->have_error()) {
        return false;
      }
    }
    const size_t num_volume = pending_volume_;
    const size_t num_surface = pending_photons_ - num_volume;
    if (num_volume > 0 && !alloc_volume_accel_scratch(num_volume, chunk)) {
      chunk = 0;
    }
    if (device_->have_error()) {
      return false;
    }
    to_cache = (num_volume == 0 || chunk > 0) && cache_reserve(num_surface, num_volume, chunk) &&
               cache_fits(num_surface, num_volume, chunk);
    if (device_->have_error()) {
      return false;
    }
  }
  /* The pass traced again below (its beam's memory, or its map's): trace_pass() starts the stats
   * anew, so the earlier traces' time and retraces are added back and this retrace counted
   * (M3.5.GF, gate review B-m5: the speed stage read the last trace's time only). A cancel during
   * it abandons the pass: nothing more is built (gate review A-n3, B-n2). */
  const auto trace_again = [&](const size_t max_stored) {
    const double earlier_time = stats.trace_time;
    const int earlier_retraced = stats.num_retraced;
    if (!trace_pass(pending_emit_,
                    false,
                    pending_num_paths_,
                    pending_max_batch_paths_,
                    pending_map_params_,
                    stats,
                    pending_cache_,
                    max_stored))
    {
      return false;
    }
    stats.trace_time += earlier_time;
    stats.num_retraced += earlier_retraced + 1;
    return !stats.cancelled;
  };
  /* The pass's volume photons are left out of its map when the beam's memory is missing (decided
   * once per pass, the surface photons kept: M3 design 5.5). */
  bool drop_volume = false;
  int beam_retraces = 0;
  for (int attempt = 0; !to_cache; attempt++) {
    if (!pending_counted_) {
      /* Without Volume Caustics a pass has no volume photons. */
      pending_volume_ = use_volume_ ? count_volume(pending_photons_) : 0;
      pending_counted_ = true;
      if (device_->have_error()) {
        return false;
      }
    }
    const size_t num_volume = pending_volume_;
    const size_t num_surface = pending_photons_ - num_volume;
    chunk = 0;
    if (num_volume > 0 && !alloc_volume_accel_scratch(num_volume, chunk)) {
      chunk = 0;
    }
    if (device_->have_error()) {
      return false;
    }
    if (map_fits(num_surface, num_volume, chunk)) {
      break;
    }
    if (num_maps_ > 0) {
      /* No room beside the call's other maps: the next call's first map. */
      return false;
    }
    /* A pass larger than the map memory, after its photon arrays grew while the map memory held
     * the last call's maps: grow it for the maps of this call, as many as its budget allows, if
     * the device has the memory: maps of this pass's photons and its table (a counted pass's
     * follows the rule, counted_table_size()), not photon records for half its table (M3.8.G1 F1:
     * up to twice the photons, Guiding off too). */
    const bool surface_fits =
        map_fits(num_surface, 0, 0) ||
        (alloc_map_memory_for(num_surface, false, table_for(num_surface, 0) + 1) &&
         map_fits(num_surface, 0, 0));
    if (device_->have_error()) {
      return false;
    }
    if (surface_fits &&
        (num_volume == 0 || (chunk > 0 && alloc_volume_map_memory_for(num_volume, chunk))))
    {
      continue;
    }
    if (device_->have_error()) {
      return false;
    }
    if (surface_fits && num_volume > 0 && beam_retraces < PHOTON_GPU_BEAM_RETRACES) {
      /* M3.5.T0F-C: only the beam's memory is missing. The pass keeps the photons of its first
       * paths whose volume photons the memory holds with their beam, traced once more and scaled to
       * the pass (right brightness, as for the surface map below; decision D52), instead of
       * leaving its volume light out: by the largest number of volume photons whose volume map
       * memory and build scratch the device has, less the volume room's margin on the pass's first
       * retrace (M3.8.G1 run 8: nine tenths before, so a miss of 0.22% cost the render 10% of its
       * photons). A second or third retrace of the same pass shows that volume_growth() misses the
       * beam's memory by more than the margin: it keeps nine tenths as before, so three retraces
       * still cover a miss of about a quarter, at a few percent of the pass's photons, where the
       * margin alone covered 4.7% and a larger miss left the volume light out (M3.8.G1F). */
      const size_t spare = device_spare_memory();
      size_t lo = 0;
      size_t hi = num_volume;
      while (lo < hi) {
        const size_t mid = lo + (hi - lo + 1) / 2;
        if (volume_growth(mid) <= spare) {
          lo = mid;
        }
        else {
          hi = mid - 1;
        }
      }
      const double kept = (beam_retraces == 0 && photon_gpu_volume_margin()) ?
                              1.0 - PHOTON_GPU_VOLUME_MARGIN :
                              0.9;
      const size_t fitting = size_t(double(pending_photons_) *
                                    (double(lo) / double(num_volume)) * kept);
      if (fitting > 0 && fitting < pending_photons_) {
        LOG_INFO << "Caustic photons (GPU): no memory for the beam over the " << num_volume
                 << " volume photons of pass " << pending_emit_.pass << ": keeping at most "
                 << fitting << " of its " << pending_photons_
                 << " photons (the first paths' photons, scaled), tracing it again";
        beam_retraces++;
        beam_fit_limit_ = (beam_fit_limit_ == 0) ? fitting : std::min(beam_fit_limit_, fitting);
        if (!trace_again(fitting)) {
          return false;
        }
        continue;
      }
    }
    if (surface_fits) {
      /* Only the beam's memory is missing (its scratch even in the smallest chunks, or the volume
       * photons and their structures), and fewer paths didn't help: the map keeps the pass's
       * surface photons, its volume photons' light is left out (logged once). */
      if (!logged_volume_dropped_) {
        /* With the numbers (M3.5.GF-B): since the reservation holds the beam of a pass of its size,
         * this is a pass that kept more photons than that and found no memory for its beam, and
         * none for fewer paths' either. */
        size_t total = 0;
        size_t free = 0;
        memory_info(total, free);
        LOG_WARNING << "Caustic photons (GPU): no memory for the beam over the " << num_volume
                    << " volume photons of pass " << pending_emit_.pass
                    << (chunk == 0 ? " (not even for its build in the smallest chunks)" : "")
                    << ": their light is left out, the " << num_surface
                    << " surface photons are kept (the beam needs "
                    << string_human_readable_size(volume_growth(num_volume))
                    << " more photon memory, " << string_human_readable_size(device_spare_memory())
                    << " fits: free " << string_human_readable_size(free) << ", kept free "
                    << string_human_readable_size(device_reserve(total) + hidden_part(free))
                    << "; volume map memory for "
                    << map_volume_photons_.data_size << " volume photons, beam output "
                    << string_human_readable_size(map_volume_accel_.memory_size()) << ", "
                    << beam_retraces << " retraces with fewer paths; logged once)";
        logged_volume_dropped_ = true;
      }
      drop_volume = true;
      break;
    }
    /* Not even the surface map fits: the pass keeps the photons of its first paths that the map
     * memory holds, traced once more, scaled to the pass (decision D52: cap, and the render goes
     * on); without room for any, or still too many, the pass's light is lost (logged). */
    const size_t fitting_surface = map_photons_fitting();
    double share = (num_surface > 0) ?
                       std::min(double(fitting_surface) / double(num_surface), 1.0) :
                       0.0;
    /* A counted pass's map takes the rule's table (counted_table_size()), which follows the paths
     * kept and the measuring pass's photons per path, not the photons kept: the retrace keeps no
     * more paths than leave the rule's table within the map memory's cells too. Sized by the
     * photons' own table alone, a pass with fewer photons a path than the measuring pass was
     * traced again to a table that still did not fit, and its light was left out (M3.8.G1 U).
     * CYCLES_PHOTON_GPU_RETRACE_OWN_TABLE=1: the old sizing (the guard's negative control). */
    if (share > 0.0 && !photon_gpu_retrace_own_table() && !use_volume_ && table_paths_ > 0 &&
        table_stored_ > 0 && pending_guide_paths_ > 0 &&
        guide_pending_counted(false, num_surface + num_volume))
    {
      /* The largest table the cells hold (photon_grid_table_size() of at most half its size). */
      size_t table = 1024;
      while (table < PHOTON_GPU_MAX_TABLE && 2 * table + 1 <= map_cells_.data_size) {
        table *= 2;
      }
      if (table + 1 > map_cells_.data_size) {
        share = 0.0;
      }
      else if (table < PHOTON_GPU_MAX_TABLE) {
        share = std::min(share,
                         double(table / 2) * double(table_paths_) /
                             (double(table_stored_) * double(pending_guide_paths_)));
      }
    }
    const size_t fitting = (num_surface > 0) ?
                               size_t(double(pending_photons_) * share * 0.95) :
                               0;
    LOG_WARNING << "Caustic photons (GPU): no memory for the photon map of pass "
                << pending_emit_.pass << " (" << pending_photons_ << " photons, " << num_volume
                << " of them volume photons): "
                << ((attempt == 0 && fitting > 0) ? "keeping at most " + std::to_string(fitting) :
                                                    string("its light is left out"));
    if (attempt > 0 || fitting == 0) {
      stats.num_dropped += pending_photons_;
      stats.paths_kept = 0;
      pending_photons_ = 0;
      pending_volume_ = 0;
      break;
    }
    if (!trace_again(fitting)) {
      return false;
    }
  }
  const size_t num_photons = pending_photons_;
  const size_t num_volume = pending_volume_;
  const size_t num_surface = num_photons - num_volume;
  const size_t table_size = (num_surface > 0) ? counted_table_size(
                                                    num_surface,
                                                    guide_pending_counted(to_cache, num_photons),
                                                    pending_guide_paths_) :
                                                0;
  const size_t num_cells = (num_surface > 0) ? table_size + 1 : 0;
  if (!to_cache && num_maps_ == 0 && max_maps() > 1 && !logged_one_map_ && num_photons > 0 &&
      (map_photons_.data_size < 2 * num_surface || map_cells_.data_size < 2 * num_cells ||
       map_volume_photons_.data_size < 2 * num_volume))
  {
    /* Every call then renders one sample, as with one photon pass per call (decision D52). */
    LOG_INFO << "Caustic photons (GPU): the photon memory holds one photon map of " << num_photons
             << " photons: one sample per render call";
    logged_one_map_ = true;
  }

  const double build_start = time_dt();
  /* Into the call's map memory, or the cache's. */
  const device_ptr d_photons_out = to_cache ? cache_photons_.device_pointer +
                                                  cache_photons_used_ * sizeof(KernelPhotonGPU) :
                                              map_photons_.device_pointer +
                                                  map_photons_used_ * sizeof(KernelPhotonGPU);
  const device_ptr d_cells_out = to_cache ?
                                     cache_cells_.device_pointer + cache_cells_used_ * sizeof(uint) :
                                     map_cells_.device_pointer + map_cells_used_ * sizeof(uint);
  const device_ptr d_volume_out = to_cache ? cache_volume_photons_.device_pointer +
                                                 cache_volume_used_ * sizeof(KernelPhotonGPU) :
                                             map_volume_photons_.device_pointer +
                                                 map_volume_used_ * sizeof(KernelPhotonGPU);
  KernelPhotonMap &map = maps_.data()[num_maps_];
  map = pending_map_;
  map.photons = nullptr;
  map.volume_photons = nullptr;
  map.volume_cell_start = nullptr;
  map.num_volume_photons = 0;
  map.gpu_volume_photons = nullptr;
  map.volume_traversable = 0;
  map.caustic_pixels = caustic_pixels_pointer(int(pending_emit_.pass));
  size_t num_beam = 0;
  /* Guiding (M3.7.T3): whether this pass is counted. */
  bool guide_counted = guide_pending_counted(to_cache, num_photons);
  if (num_photons > 0) {
    bool order_in_b = false;
    const device_ptr d_order = build_grid(pass_photons_.device_pointer,
                                          num_photons,
                                          num_surface,
                                          table_size,
                                          pending_map_.cell_size_inv,
                                          d_photons_out,
                                          d_cells_out,
                                          order_in_b);
    if (guide_counted && num_surface > 0) {
      /* Guiding: the words beside the records, before the volume build takes the order. */
      guide_counted = guide_gather_words(d_order, num_surface);
    }
    if (guide_counted) {
      photon_guide_log_table(int(pending_emit_.pass),
                             num_surface,
                             table_size,
                             pending_guide_paths_,
                             table_stored_,
                             table_paths_);
    }
    if (num_volume > 0 && !drop_volume) {
      build_volume(d_order, order_in_b, num_surface, num_volume, d_volume_out, map);
      if (build_volume_accel(d_volume_out,
                             num_volume,
                             chunk,
                             to_cache ? cache_accel_ : map_volume_accel_,
                             to_cache ? cache_accel_used_ : map_volume_accel_used_,
                             map,
                             stats,
                             [&](const size_t needed) {
                               return to_cache ? grow_cache_accel(needed) :
                                                 grow_call_accel(needed, num_volume);
                             }))
      {
        num_beam = num_volume;
      }
      else {
        if (device_->have_error()) {
          return false;
        }
        if (!beam_retry_) {
          /* The structures outgrew the room the loop above sized for them (map_fits(),
           * cache_fits()): with compaction by the ratio of an earlier build, maybe of another scene
           * in the same session, which build_volume_accel() has now corrected. The pass is built
           * once more from the start, sized by that ratio, into the call's map memory (a pass to
           * keep isn't kept then): the memory grown for it, or it is the next call's first map.
           * Nothing of this attempt is claimed (the used counts advance below). */
          beam_retry_ = true;
          pending_cache_ = false;
          const bool built = build_map(stats);
          beam_retry_ = false;
          return built;
        }
        /* Not expected: built once more by the corrected ratio, the beam still didn't fit. The map
         * then has no volume photons, and the pass's beam is missing (logged; not counted as
         * dropped photons, which path_trace.cpp reports as a pass that keeps its first paths'
         * photons). */
        if (!logged_no_accel_) {
          LOG_WARNING << "Caustic photons (GPU): the acceleration structure over the " << num_volume
                      << " volume photons of pass " << pending_emit_.pass
                      << " couldn't be built: their light is left out";
          logged_no_accel_ = true;
        }
        map.volume_traversable = 0;
      }
    }
  }
  map.gpu_photons = (num_surface > 0) ? (const KernelPhotonGPU *)d_photons_out : nullptr;
  map.cell_start = (num_surface > 0) ? (const uint *)d_cells_out : nullptr;
  map.num_photons = uint(num_surface);
  map.table_mask = (num_surface > 0) ? uint(table_size - 1) : 0u;
  map.num_volume_photons = uint(num_beam);
  map.gpu_volume_photons = (num_beam > 0) ? (const KernelPhotonGPU *)d_volume_out : nullptr;
  guide_finish_map(map, guide_counted, num_photons, num_surface);
  /* M3.13.T3-D: commit only the plan whose map fits. A retrace replaces the attempt. */
  if (pending_split_) {
    split_history_.set_pass(int(pending_emit_.pass), split_log_.sums(), split_settings_);
  }
  /* A pass to keep whose beam failed was built again into the call's map memory (above), so a map
   * in the cache's memory is always kept: no cache memory is used by a map that isn't. */
  if (to_cache) {
    cache_photons_used_ += num_surface;
    cache_cells_used_ += num_cells;
    cache_volume_used_ += num_volume;
    CachedMap entry;
    entry.pass = pending_emit_.pass;
    entry.seed = pending_emit_.seed;
    entry.num_paths = pending_num_paths_;
    entry.volume_store_probability = pending_emit_.volume_store_probability;
    entry.map = map;
    entry.map.caustic_pixels = nullptr;
    entry.radius = map.radius;
    entry.beam_radius = map.radius;
    entry.num_surface = num_surface;
    entry.num_volume = num_beam;
    entry.num_volume_stored = num_volume;
    entry.num_volume_pass = photon_pass_volume_count(num_volume, stats.num_paths, stats.paths_kept);
    if (pending_split_) {
      entry.split_sums = split_history_.pass_sums(int(entry.pass));
    }
    cache_.push_back(entry);
    LOG_DEBUG << "Caustic photons (GPU): pass " << entry.pass << " kept in the map cache ("
              << cache_.size() << " of " << cache_max_ << " maps, " << num_surface
              << " surface and " << num_beam << " volume photons)";
  }
  else {
    map_photons_used_ += num_surface;
    map_cells_used_ += num_cells;
    map_volume_used_ += drop_volume ? 0 : num_volume;
  }
  queue_->synchronize();
  stats.build_time += time_dt() - build_start;
  stats.num_volume = num_volume;
  /* The volume budget's count: the whole pass's (M3.5.GF, gate review B-m2). */
  stats.num_volume_pass = photon_pass_volume_count(num_volume, stats.num_paths, stats.paths_kept);
  if (pending_split_ && pending_emit_.num_lights > 0) {
    split_log_.time_build = stats.build_time;
    photon_split_write_log(split_settings_.log_prefix, split_log_);
  }
  if (pending_split_ && !split_history_.active(int(pending_emit_.pass) + 1, split_settings_)) {
    const size_t before = memory_size();
    free_split_growth();
    LOG_INFO << "Caustic photons (GPU): split back to its reservation after pass "
             << pending_emit_.pass << ", photon memory " << before << " -> " << memory_size()
             << " bytes";
  }
  if (num_beam > 0 && getenv("CYCLES_PHOTON_BEAM_CHECK")) {
    check_volume_accel(map);
  }
  num_maps_++;
  has_pending_ = false;
  return !device_->have_error();
}

void PhotonCausticsGPU::use_maps(const int first_sample,
                                 const float footprint_per_radius,
                                 const bool interactive)
{
  /* The CUDA photon kernels' gather (debug settings: PhotonGatherMode, and the fewest records of a
   * query that its warp gathers together). */
  static const int gather_mode = [] {
    const char *value = getenv("CYCLES_PHOTON_GATHER_MODE");
    return value ? atoi(value) : int(PHOTON_GATHER_MODE_AUTO);
  }();
  static const uint gather_coop_min = [] {
    const char *value = getenv("CYCLES_PHOTON_GATHER_COOP");
    return value ? uint(max(atoi(value), 0)) : 32u;
  }();
  for (int i = 0; i < num_maps_; i++) {
    maps_.data()[i].gather_mode = gather_mode;
    maps_.data()[i].gather_coop_min = gather_coop_min;
    /* The gather's subset (photon_gather_subset()), as the CPU's map has it. */
    maps_.data()[i].gather_cap = PhotonCausticsPass::gather_cap(maps_.data()[i].num_photons,
                                                                interactive);
    PhotonCausticsPass::log_gather_cap(maps_.data()[i], interactive);
    /* Radius per Pixel (M3.T8-B), from the map's gather radius, as the CPU's map has it. */
    PhotonCausticsPass::set_map_footprint_radius(maps_.data()[i], footprint_per_radius);
  }
  /* The camera's surface shading (M3.IQF): interactive sessions take the coop binary's, whose
   * warps gather general receivers' queries of many records together (a far view gathers
   * thousands per query, M3.VPF-B); final renders the photon binary's, as at the M3 gate, since the
   * general gather's code in the kernel slows every camera path 3-6% (kernel_photon.cu, top).
   * Debug setting CYCLES_PHOTON_COOP_BINARY: 0 or 1 forces one. */
  static const int coop_binary = [] {
    const char *value = getenv("CYCLES_PHOTON_COOP_BINARY");
    return value ? atoi(value) : -1;
  }();
  int use_coop = (coop_binary >= 0) ? int(coop_binary != 0) : int(interactive);
  device_->const_copy_to("photon_coop", &use_coop, sizeof(use_coop));
  /* Time slabs (M3.6.T3 item 7): where the call's maps have slabs, its camera paths start in the
   * photon binary's camera kernel, which draws a sample's time in the slab of its map
   * (OptiXDeviceQueue::enqueue()). A frame's passes all have slabs or none. */
  int use_camera = 0;
  for (int i = 0; i < num_maps_; i++) {
    use_camera |= int(maps_.data()[i].time_slab_width > 0.0f);
  }
  device_->const_copy_to("photon_camera", &use_camera, sizeof(use_camera));
  /* Guiding (M3.7.T3): where a map of the call takes its gathers' credits, the credit kernel
   * runs after each surface shading kernel (OptiXDeviceQueue::enqueue()). */
  int use_guide = 0;
  for (int i = 0; i < num_maps_; i++) {
    use_guide |= int(maps_.data()[i].guide_share != nullptr);
  }
  device_->const_copy_to("photon_guide", &use_guide, sizeof(use_guide));
  /* And its surface shading runs the binaries with Guiding's code only then: a call whose maps
   * take no credits (the passes of the map cache) shades as a render with Guiding off does. */
  use_guide_kernels(use_guide != 0);
  /* The maps first: a device_vector has its device pointer from its first copy on. */
  queue_->copy_to_device(maps_);
  KernelPhotonMapsGPU &table = *maps_table_.data();
  table.maps = (const KernelPhotonMap *)maps_.device_pointer;
  table.first_sample = uint(first_sample);
  table.num_maps = uint(num_maps_);
  queue_->copy_to_device(maps_table_);
  if (!map_pointer_set_) {
    /* The gather finds the table through a launch parameter (and a constant of the CUDA photon
     * kernels), whose device pointer stays the same from the first copy on: set once, before the
     * first samples gather. Without maps the table holds none (clear_map()). */
    queue_->synchronize();
    device_ptr d_table = maps_table_.device_pointer;
    device_->const_copy_to("photon_map", &d_table, sizeof(d_table));
    map_pointer_set_ = true;
  }
}

device_ptr PhotonCausticsGPU::build_grid(const device_ptr photons,
                                         const size_t num_photons,
                                         const size_t num_surface,
                                         const size_t table_size,
                                         const float cell_size_inv_in,
                                         const device_ptr out_photons,
                                         const device_ptr out_cells,
                                         bool &r_order_in_b)
{
  device_ptr d_photons = photons;
  device_ptr d_keys = keys_.device_pointer;
  device_ptr d_values = values_.device_pointer;
  int n = int(num_photons);
  r_order_in_b = false;
  if (num_surface == 0) {
    /* Volume photons only: they are in path order already. */
    const DeviceKernelArguments args(&d_values, &n);
    queue_->enqueue(DEVICE_KERNEL_PHOTON_IOTA, n, args);
    return d_values;
  }
  float cell_size_inv = cell_size_inv_in;
  int mask = int(table_size - 1);
  {
    const DeviceKernelArguments args(&d_photons, &n, &cell_size_inv, &mask, &d_keys, &d_values);
    queue_->enqueue(DEVICE_KERNEL_PHOTON_GRID_KEYS, n, args);
  }

  /* Volume photons have the key one past the last slot (photon_grid_keys). */
  device_ptr d_keys_b = keys_b_.device_pointer;
  device_ptr d_values_b = values_b_.device_pointer;
  const bool in_b = sort_pairs(d_keys,
                               d_values,
                               d_keys_b,
                               d_values_b,
                               n,
                               photon_bits_for((num_surface < num_photons) ? table_size + 1 :
                                                                             table_size));
  device_ptr d_order = in_b ? d_values_b : d_values;
  device_ptr d_sorted_keys = in_b ? d_keys_b : d_keys;
  device_ptr d_sorted = out_photons;
  int n_surface = int(num_surface);
  {
    const DeviceKernelArguments args(&d_photons, &d_order, &d_sorted, &n_surface);
    queue_->enqueue(DEVICE_KERNEL_PHOTON_GRID_GATHER, n_surface, args);
  }
  /* The slot starts from the sorted keys, as a scan of the slots' counts would give them. */
  device_ptr d_cells = out_cells;
  int num_slots = int(table_size);
  {
    const DeviceKernelArguments args(&d_sorted_keys, &n_surface, &num_slots, &d_cells);
    queue_->enqueue(DEVICE_KERNEL_PHOTON_GRID_CELLS, n_surface + 1, args);
  }
  {
    /* The grid's occupancy bits, for the gather's early-out. */
    const DeviceKernelArguments args(&d_sorted, &n_surface, &cell_size_inv, &mask, &d_cells);
    queue_->enqueue(DEVICE_KERNEL_PHOTON_GRID_OCCUPANCY, n_surface, args);
  }
  r_order_in_b = in_b;
  return d_order;
}

void PhotonCausticsGPU::build_volume(const device_ptr order,
                                     const bool order_in_b,
                                     const size_t num_surface,
                                     const size_t num_volume,
                                     const device_ptr out,
                                     KernelPhotonMap &map)
{
  device_ptr d_photons = pass_photons_.device_pointer;
  device_ptr d_volume_order = order + num_surface * sizeof(uint);
  int n = int(num_volume);

  /* Bounds: one box per block, then the boxes' boxes, down to one, which goes to volume_bounds_.
   * Each level's boxes after the last's in bounds_partials_. */
  {
    size_t num_partials = 0;
    for (int blocks = divide_up_int(num_volume, PHOTON_GPU_BLOCK_SIZE); blocks > 1;
         blocks = divide_up_int(size_t(blocks), PHOTON_GPU_BLOCK_SIZE))
    {
      num_partials += size_t(blocks);
    }
    bounds_partials_.alloc_to_device(max(num_partials, size_t(1)) * 6, false);
    device_ptr d_null = 0;
    device_ptr d_in = 0;
    device_ptr d_out = bounds_partials_.device_pointer;
    int num = n;
    for (bool first = true;; first = false) {
      const int blocks = divide_up_int(size_t(num), PHOTON_GPU_BLOCK_SIZE);
      if (blocks == 1) {
        d_out = volume_bounds_.device_pointer;
      }
      const DeviceKernelArguments args(first ? &d_photons : &d_null,
                                       first ? &d_volume_order : &d_null,
                                       &num,
                                       first ? &d_null : &d_in,
                                       &d_out);
      queue_->enqueue(DEVICE_KERNEL_PHOTON_VOLUME_BOUNDS, num, args);
      if (blocks == 1) {
        break;
      }
      d_in = d_out;
      d_out += size_t(blocks) * 6 * sizeof(float);
      num = blocks;
    }
  }

  /* Morton order over the bounds, ties in path order, into the volume map memory. The surface
   * grid's sort keys are free now, and so is its other value array; `order` is free once read. */
  device_ptr d_keys = keys_.device_pointer;
  device_ptr d_values = order_in_b ? values_.device_pointer : values_b_.device_pointer;
  device_ptr d_keys_b = keys_b_.device_pointer;
  device_ptr d_values_b = order;
  device_ptr d_bounds = volume_bounds_.device_pointer;
  {
    const DeviceKernelArguments args(
        &d_photons, &d_volume_order, &n, &d_bounds, &d_keys, &d_values);
    queue_->enqueue(DEVICE_KERNEL_PHOTON_VOLUME_MORTON, n, args);
  }
  const bool in_b = sort_pairs(d_keys, d_values, d_keys_b, d_values_b, n, 30);
  device_ptr d_morton_order = in_b ? d_values_b : d_values;
  device_ptr d_out = out;
  {
    const DeviceKernelArguments args(&d_photons, &d_morton_order, &d_out, &n);
    queue_->enqueue(DEVICE_KERNEL_PHOTON_GRID_GATHER, n, args);
  }

  queue_->copy_from_device(volume_bounds_);
  queue_->synchronize();
  const float *b = volume_bounds_.data();
  map.volume_bounds_min = make_float3(b[0], b[1], b[2]);
  map.volume_bounds_max = make_float3(b[3], b[4], b[5]);
}

void PhotonCausticsGPU::clear_map()
{
  if (map_pointer_set_) {
    /* Time slabs: camera paths start in the main binary's kernel again. */
    int use_camera = 0;
    device_->const_copy_to("photon_camera", &use_camera, sizeof(use_camera));
    /* Guiding: no credit kernel either. */
    int use_guide = 0;
    device_->const_copy_to("photon_guide", &use_guide, sizeof(use_guide));
  }
  if (map_pointer_set_) {
    maps_table_.data()->num_maps = 0;
    queue_->copy_to_device(maps_table_);
    queue_->synchronize();
  }
  begin_maps();
}

void PhotonCausticsGPU::pending_surface_positions(const size_t max_surface,
                                                  const size_t max_records,
                                                  vector<float3> &r_positions)
{
  r_positions.clear();
  const size_t parents = pending_split_ ? split_log_.num_parent_records : pending_photons_;
  const size_t num_records = has_pending_ ? std::min(parents, max_records) : 0;
  if (num_records == 0 || max_surface == 0) {
    return;
  }
  /* Chunks of the pass array in path order, through an identity order in keys_b_ (free between the
   * trace and the grid build, as in dump_pass()), until max_surface surface photons are found. */
  const size_t chunk = std::min(num_records, size_t(PHOTON_GPU_AUTO_RADIUS_CHUNK));
  /* Reserved before the integrator states (reserve(), M3.5.GF-B); a pass traced without a
   * reservation allocates it after them, checked (D50 C): without it Radius Mode Auto takes its
   * fallbacks. */
  device_vector<KernelPhotonGPU> local(device_, "photon_auto_radius", MEM_READ_WRITE);
  device_vector<KernelPhotonGPU> &records = (auto_radius_records_.size() >= chunk) ?
                                                auto_radius_records_ :
                                                local;
  if (&records == &local) {
    if (!device_has_memory(chunk * sizeof(KernelPhotonGPU))) {
      LOG_WARNING << "Caustic photons (GPU): no memory to read pass 1's photons for the auto radius";
      return;
    }
    local.alloc(chunk);
    /* Allocates it on the device. */
    queue_->zero_to_device(local);
  }
  device_ptr d_order = keys_b_.device_pointer;
  device_ptr d_records = records.device_pointer;
  {
    int n = int(chunk);
    const DeviceKernelArguments args(&d_order, &n);
    queue_->enqueue(DEVICE_KERNEL_PHOTON_IOTA, n, args);
  }
  for (size_t start = 0; start < num_records && r_positions.size() < max_surface; start += chunk) {
    int n = int(std::min(chunk, num_records - start));
    device_ptr d_photons = pass_photons_.device_pointer + start * sizeof(KernelPhotonGPU);
    const DeviceKernelArguments args(&d_photons, &d_order, &d_records, &n);
    queue_->enqueue(DEVICE_KERNEL_PHOTON_GRID_GATHER, n, args);
    queue_->copy_from_device(records);
    queue_->synchronize();
    if (device_->have_error()) {
      r_positions.clear();
      return;
    }
    for (int i = 0; i < n && r_positions.size() < max_surface; i++) {
      const KernelPhotonGPU &record = records.data()[i];
      if (!photon_record_is_volume(record)) {
        r_positions.push_back(float3(record.P));
      }
    }
  }
}

void PhotonCausticsGPU::set_pending_radius(const float radius)
{
  /* Also for the pass traced again with fewer photons if its map can't get the memory. */
  PhotonCausticsPass::set_map_radius(pending_map_, radius);
  PhotonCausticsPass::set_map_radius(pending_map_params_, radius);
}

/* CYCLES_PHOTON_DUMP=PREFIX: each pass's photons in path order to PREFIX_pass{k}.bin, as the CPU
 * writes them (raw KernelPhoton records, 60 bytes each), decoded from the GPU's records: for
 * comparing the GPU's photons with the CPU's. Volume photons differ as their records do: power
 * times the scattering coefficient, and in N.x the g of the photon's phase where it was one
 * Henyey-Greenstein lobe, else 0. */
void PhotonCausticsGPU::dump_pass(const KernelPhotonEmit &emit, const size_t num_photons)
{
  const char *prefix = getenv("CYCLES_PHOTON_DUMP");
  device_vector<KernelPhotonGPU> records(device_, "photon_dump", MEM_READ_WRITE);
  if (num_photons > 0) {
    /* A copy in path order (the pass array through an identity order), to the host. */
    records.alloc(num_photons);
    queue_->zero_to_device(records);
    device_ptr d_order = keys_b_.device_pointer;
    device_ptr d_photons = pass_photons_.device_pointer;
    device_ptr d_records = records.device_pointer;
    int n = int(num_photons);
    {
      const DeviceKernelArguments args(&d_order, &n);
      queue_->enqueue(DEVICE_KERNEL_PHOTON_IOTA, n, args);
    }
    {
      const DeviceKernelArguments args(&d_photons, &d_order, &d_records, &n);
      queue_->enqueue(DEVICE_KERNEL_PHOTON_GRID_GATHER, n, args);
    }
    queue_->copy_from_device(records);
    queue_->synchronize();
  }
  const string filename = string_printf("%s_pass%u.bin", prefix, emit.pass);
  FILE *f = fopen(filename.c_str(), "wb");
  if (f == nullptr) {
    return;
  }
  for (size_t i = 0; i < num_photons; i++) {
    const KernelPhotonGPU &record = records.data()[i];
    KernelPhoton photon;
    /* The struct's padding too, so that two dumps of the same photons are the same bytes. */
    memset((void *)&photon, 0, sizeof(photon));
    photon.P = record.P;
    /* A volume photon's N is zero, as on the CPU; its record's Henyey-Greenstein g, if it has one,
     * goes to N.x instead, and its power is times the scattering coefficient
     * (photon_volume_record_encode()). */
    if (!photon_record_is_volume(record)) {
      photon.N = photon_record_N(record);
    }
    else if (photon_volume_record_has_g(record)) {
      photon.N = make_float3(photon_volume_record_g(record), 0.0f, 0.0f);
    }
    else {
      photon.N = zero_float3();
    }
    photon.wi = photon_record_wi(record);
    photon.power = photon_record_power(record);
    const PhotonRecordMeta meta = photon_record_meta(record);
    photon.diffuse_bounce = uint8_t(meta.diffuse_bounce);
    photon.glossy_bounce = uint8_t(meta.glossy_bounce);
    photon.transmission_bounce = uint8_t(meta.transmission_bounce);
    photon.transparent_bounce = uint8_t(meta.transparent_bounce);
    photon.volume_bounce = uint8_t(meta.volume_bounce);
    photon.no_glossy_receiver = uint8_t(meta.no_glossy_receiver);
    photon.direct = uint8_t(meta.direct);
    /* M3.11.T1: the CPU record's own byte, its light_flags without the GPU's bit for it. */
    photon.caustic_direct = uint8_t(meta.caustic_direct);
    photon.light_flags = photon_record_is_volume(record) ?
                             meta.light_flags :
                             (meta.light_flags &
                              ~(uint(PHOTON_FLAG_CAUSTIC_DIRECT) << PHOTON_LIGHT_BITS));
    fwrite(&photon, sizeof(KernelPhoton), 1, f);
  }
  fclose(f);
}

CCL_NAMESPACE_END
