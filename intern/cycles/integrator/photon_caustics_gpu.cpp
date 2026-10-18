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
#include <cstdio>
#include <cstdlib>

CCL_NAMESPACE_BEGIN

/* Most and fewest photon paths in one batch; in between the batch follows the device's free memory
 * (reserve()). Each path's slots take PHOTON_GPU_SLOTS_PER_PATH records. */
#define PHOTON_GPU_MAX_BATCH_PATHS (1 << 20)
#define PHOTON_GPU_MIN_BATCH_PATHS 1024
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
/* Times a batch is traced again after its shaders missed the image cache, before the pass goes on
 * with what it has. */
#define PHOTON_GPU_MAX_CACHE_RETRIES 4
/* Most photon maps, so passes, in one render call: by default, and with CYCLES_PHOTON_GPU_PASSES
 * (a debug setting for tests, at most PHOTON_GPU_MAX_MAPS_LIMIT). */
#define PHOTON_GPU_MAX_MAPS 16
#define PHOTON_GPU_MAX_MAPS_LIMIT 64
/* The map memory takes at most this share of the photon memory's budget, and at least one pass's
 * map. */
#define PHOTON_GPU_MAP_BUDGET_SHARE 8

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

static int photon_bits_for(const size_t num_values)
{
  int bits = 1;
  while (bits < 32 && (size_t(1) << bits) < num_values) {
    bits++;
  }
  return bits;
}

PhotonCausticsGPU::PhotonCausticsGPU(Device *device, DeviceQueue *queue)
    : device_(device),
      queue_(queue),
      emit_(device, "photon_emit", MEM_READ_ONLY),
      light_ids_(device, "photon_light_ids", MEM_READ_ONLY),
      light_cdf_(device, "photon_light_cdf", MEM_READ_ONLY),
      light_aim_probability_(device, "photon_light_aim_probability", MEM_READ_ONLY),
      light_volume_init_(device, "photon_light_volume_init", MEM_READ_ONLY),
      mesh_emitters_(device, "photon_mesh_emitters", MEM_READ_ONLY),
      mesh_prims_(device, "photon_mesh_prims", MEM_READ_ONLY),
      mesh_cdf_(device, "photon_mesh_cdf", MEM_READ_ONLY),
      batch_(device, "photon_batch", MEM_READ_ONLY),
      counters_(device, "photon_counters", MEM_READ_WRITE, MEM_FLAG_NO_HOST_FALLBACK),
      slots_(device, "photon_slots"),
      counts_(device, "photon_counts"),
      offsets_(device, "photon_offsets", MEM_READ_WRITE, MEM_FLAG_NO_HOST_FALLBACK),
      overflow_counts_(device, "photon_overflow_counts"),
      overflow_offsets_(device, "photon_overflow_offsets"),
      overflow_(device, "photon_overflow"),
      overflow_keys_(device, "photon_overflow_keys"),
      overflow_keys_b_(device, "photon_overflow_keys_b"),
      overflow_order_(device, "photon_overflow_order"),
      overflow_order_b_(device, "photon_overflow_order_b"),
      pass_photons_(device, "photon_pass"),
      keys_(device, "photon_keys"),
      keys_b_(device, "photon_keys_b"),
      values_(device, "photon_values"),
      values_b_(device, "photon_values_b"),
      map_photons_(device, "photon_map_photons"),
      map_cells_(device, "photon_map_cells"),
      histogram_(device, "photon_histogram"),
      maps_(device, "photon_maps", MEM_READ_ONLY),
      maps_table_(device, "photon_maps_table", MEM_READ_ONLY)
{
  counters_.alloc(PHOTON_GPU_COUNTER_NUM);
  batch_.alloc(1);
  maps_.alloc(PHOTON_GPU_MAX_MAPS_LIMIT);
  maps_table_.alloc(1);
  emit_.alloc(1);
  /* Device memory now: the batch's pointers to them go to the device before the first trace. */
  queue_->zero_to_device(counters_);
  queue_->zero_to_device(batch_);
  /* Debug: a budget for the photon memory in MB, as on a smaller card (device_has_memory()). */
  if (const char *budget = getenv("CYCLES_PHOTON_GPU_MEMORY")) {
    memory_budget_ = size_t(std::max(atoll(budget), 1LL)) << 20;
    LOG_INFO << "Caustic photons (GPU): photon memory budget "
             << string_human_readable_size(memory_budget_) << " (CYCLES_PHOTON_GPU_MEMORY)";
  }
}

PhotonCausticsGPU::~PhotonCausticsGPU() = default;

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
  return sizeof(KernelPhotonGPU) + 4 * sizeof(uint) + photon_map_bytes_per_photon();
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
  if (memory_budget_ != 0 && memory_size() + bytes > memory_budget_) {
    return false;
  }
  size_t total = 0;
  size_t free = 0;
  queue_->memory_info(total, free);
  /* Keep a tenth of the device free, as the integrator states do (ConcurrentStatesParams). */
  const size_t reserve = total / 10;
  return free > reserve && free - reserve >= bytes;
}

bool PhotonCausticsGPU::alloc_pass_arrays(const size_t capacity)
{
  pass_photons_.alloc_to_device(capacity, false);
  keys_.alloc_to_device(capacity, false);
  keys_b_.alloc_to_device(capacity, false);
  values_.alloc_to_device(capacity, false);
  values_b_.alloc_to_device(capacity, false);
  /* Histograms of the largest sort: the photons, or the overflow area of a batch. */
  const size_t sort_tiles = size_t(
      divide_up_int(max(capacity, overflow_capacity_), PHOTON_GPU_SORT_TILE));
  histogram_.alloc_to_device(PHOTON_GPU_SORT_RADIX * sort_tiles + 1, false);
  capacity_ = capacity;
  /* The map memory holds at least one map of a full pass; while it holds maps of the render call,
   * it grows at the next call's first map instead (build_map()). */
  if (num_maps_ == 0 && !alloc_map_memory(capacity, photon_grid_table_size(capacity) + 1)) {
    return false;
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

bool PhotonCausticsGPU::alloc_overflow(const size_t capacity)
{
  overflow_.alloc_to_device(capacity, false);
  overflow_keys_.alloc_to_device(capacity, false);
  overflow_keys_b_.alloc_to_device(capacity, false);
  overflow_order_.alloc_to_device(capacity, false);
  overflow_order_b_.alloc_to_device(capacity, false);
  overflow_capacity_ = capacity;
  const size_t sort_tiles = size_t(divide_up_int(max(capacity_, capacity), PHOTON_GPU_SORT_TILE));
  histogram_.alloc_to_device(PHOTON_GPU_SORT_RADIX * sort_tiles + 1, false);
  return !device_->have_error();
}

bool PhotonCausticsGPU::alloc_batch(const int num_paths)
{
  /* One more count, so the scan's last entry is the batch's total. */
  slots_.alloc_to_device(size_t(num_paths) * PHOTON_GPU_SLOTS_PER_PATH, false);
  counts_.alloc_to_device(size_t(num_paths) + 1, false);
  offsets_.alloc(size_t(num_paths) + 1);
  queue_->zero_to_device(offsets_);
  overflow_counts_.alloc_to_device(size_t(num_paths) + 1, false);
  overflow_offsets_.alloc_to_device(size_t(num_paths) + 1, false);
  batch_paths_ = num_paths;
  if (overflow_capacity_ == 0) {
    alloc_overflow(size_t(max(num_paths / 4, 1024)));
  }
  return !device_->have_error();
}

size_t PhotonCausticsGPU::batch_bytes_per_path()
{
  /* Slots, counts and offsets of both scans, and the overflow area at a quarter of the paths. */
  return PHOTON_GPU_SLOTS_PER_PATH * sizeof(KernelPhotonGPU) + 4 * sizeof(uint) +
         (sizeof(KernelPhotonGPU) + 4 * sizeof(uint)) / 4;
}

void PhotonCausticsGPU::reserve(const int num_paths)
{
  /* The photon memory takes at most a quarter of the free memory (or the debug budget), so the
   * integrator states keep room; the batch at most a thirty-second of that. */
  size_t total = 0;
  size_t free = 0;
  queue_->memory_info(total, free);
  size_t budget = free / 4;
  if (memory_budget_ != 0) {
    budget = std::min(budget, memory_budget_);
  }
  max_batch_paths_ = int(std::clamp(budget / 32 / batch_bytes_per_path(),
                                    size_t(PHOTON_GPU_MIN_BATCH_PATHS),
                                    size_t(PHOTON_GPU_MAX_BATCH_PATHS)));
  const int batch_paths = clamp(num_paths, 1, max_batch_paths_);
  if (batch_paths > batch_paths_) {
    alloc_batch(batch_paths);
  }
  if (capacity_ != 0) {
    return;
  }
  /* A first estimate of the stored photons: one per 16 paths (a glass sphere over a floor stores
   * one per 20). Scenes that store more grow the arrays on their first pass, if the memory allows
   * (trace_pass()). */
  const size_t batch_memory = memory_size();
  const size_t room = (budget > batch_memory) ? budget - batch_memory : 0;
  const size_t max_capacity = std::min(std::max(room / pass_bytes_per_photon(), size_t(65536)),
                                       PHOTON_GPU_MAX_STORED);
  const size_t capacity = std::min(std::max(size_t(num_paths) / 16, size_t(65536)), max_capacity);
  alloc_pass_arrays(capacity);
  /* Map memory for more maps of that size, the passes of one render call, from its share of the
   * budget. */
  const size_t cells = photon_grid_table_size(capacity) + 1;
  const size_t map_bytes = capacity * sizeof(KernelPhotonGPU) + cells * sizeof(uint);
  const size_t num_maps = std::clamp(
      budget / PHOTON_GPU_MAP_BUDGET_SHARE / map_bytes, size_t(1), size_t(max_maps()));
  if (num_maps > 1) {
    alloc_map_memory(num_maps * capacity, num_maps * cells);
  }
  LOG_INFO << "Caustic photons (GPU): memory for " << capacity << " photons per pass, " << num_maps
           << " maps of that size and " << batch_paths_ << " paths per batch reserved, "
           << string_human_readable_size(memory_size());
}

size_t PhotonCausticsGPU::memory_size()
{
  size_t size = 0;
  device_memory *mems[] = {&slots_,
                           &counts_,
                           &offsets_,
                           &overflow_counts_,
                           &overflow_offsets_,
                           &overflow_,
                           &overflow_keys_,
                           &overflow_keys_b_,
                           &overflow_order_,
                           &overflow_order_b_,
                           &pass_photons_,
                           &keys_,
                           &keys_b_,
                           &values_,
                           &values_b_,
                           &map_photons_,
                           &map_cells_,
                           &histogram_};
  for (device_memory *mem : mems) {
    size += mem->memory_size();
  }
  for (const unique_ptr<device_only_memory<uint>> &sums : scan_block_sums_) {
    size += sums->memory_size();
  }
  return size;
}

template<typename T> static void photon_upload(device_vector<T> &v, const T *src, const int num)
{
  T *dst = v.alloc(max(num, 1));
  if (num > 0) {
    std::copy(src, src + num, dst);
  }
  else {
    *dst = T();
  }
  v.copy_to_device();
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
                                    const bool drop_overflow,
                                    PhotonPassGPUStats &stats,
                                    size_t &r_num_stored,
                                    bool &r_overflow_full)
{
  r_num_stored = 0;
  r_overflow_full = false;
  KernelPhotonBatch &batch = *batch_.data();
  size_t num_overflow = 0;
  for (int attempt = 0;; attempt++) {
    batch.slots = (KernelPhotonGPU *)slots_.device_pointer;
    batch.counts = (uint *)counts_.device_pointer;
    batch.overflow = (KernelPhotonGPU *)overflow_.device_pointer;
    batch.overflow_keys = (uint *)overflow_keys_.device_pointer;
    batch.counters = (uint *)counters_.device_pointer;
    batch.overflow_capacity = uint(overflow_capacity_);
    batch.path_offset = path_offset;
    batch_.copy_to_device();
    queue_->zero_to_device(counters_);
    /* The entries past the batch stay zero, so the scans' last entries are the totals. */
    queue_->zero_to_device(counts_);
    queue_->zero_to_device(overflow_counts_);

    /* The first launch of the photon trace takes local memory for its stack, for every thread the
     * device can run (logged). */
    size_t total = 0;
    size_t free_before = 0;
    if (!first_trace_logged_) {
      queue_->synchronize();
      queue_->memory_info(total, free_before);
    }

    device_ptr d_null = 0;
    const DeviceKernelArguments args(&d_null);
    queue_->enqueue(DEVICE_KERNEL_INTEGRATOR_PHOTON_TRACE, num_paths, args);

    queue_->copy_from_device(counters_);
    if (!queue_->synchronize()) {
      return false;
    }
    if (!first_trace_logged_) {
      size_t free_after = 0;
      queue_->memory_info(total, free_after);
      LOG_INFO << "Caustic photons (GPU): the first photon trace took "
               << string_human_readable_size(
                      (free_before > free_after) ? free_before - free_after : 0)
               << " of device memory (its stack)";
      first_trace_logged_ = true;
    }
    const uint *counters = counters_.data();
    if (counters[PHOTON_GPU_COUNTER_CACHE_MISS] != 0 && attempt < PHOTON_GPU_MAX_CACHE_RETRIES) {
      /* Shading missed the image cache: load the tiles and trace the batch again. */
      LOG_DEBUG << "Caustic photons (GPU): image cache miss in the photon trace, tracing the "
                   "batch again";
      device_->image_load_requested_gpu(*queue_);
      stats.num_retraced++;
      continue;
    }
    num_overflow = counters[PHOTON_GPU_COUNTER_OVERFLOW];
    if (num_overflow > overflow_capacity_ && !drop_overflow) {
      /* Paths stored more photons than their slots and the overflow area hold: grow it and trace
       * the batch again, or if the memory doesn't allow, let the caller trace fewer paths per
       * batch. */
      const size_t capacity = num_overflow + num_overflow / 4;
      const size_t bytes = (capacity - overflow_capacity_) *
                           (sizeof(KernelPhotonGPU) + 4 * sizeof(uint));
      if (!device_has_memory(bytes)) {
        r_overflow_full = true;
        return true;
      }
      if (!alloc_overflow(capacity)) {
        return false;
      }
      LOG_DEBUG << "Caustic photons (GPU): overflow area grown to " << overflow_capacity_
                << " photons";
      stats.num_retraced++;
      continue;
    }
    stats.num_capped += int(counters[PHOTON_GPU_COUNTER_CAPPED]);
    if (drop_overflow && num_overflow > 0) {
      /* Even the smallest batch's overflow didn't fit: its paths keep their slots' photons. */
      stats.num_dropped += num_overflow;
      num_overflow = 0;
    }
    break;
  }

  /* Counts past the slots and the batch statistics, the scans of both counts. */
  device_ptr d_counts = counts_.device_pointer;
  device_ptr d_offsets = offsets_.device_pointer;
  device_ptr d_overflow_counts = overflow_counts_.device_pointer;
  device_ptr d_overflow_offsets = overflow_offsets_.device_pointer;
  device_ptr d_counters = counters_.device_pointer;
  int num = num_paths;
  int drop = drop_overflow ? 1 : 0;
  {
    const DeviceKernelArguments args(&d_counts, &d_overflow_counts, &d_counters, &num, &drop);
    queue_->enqueue(DEVICE_KERNEL_PHOTON_BATCH_OVERFLOW_COUNTS, num_paths, args);
  }
  scan(d_counts, d_offsets, num_paths + 1);

  /* The overflow photons in path order: sorted by their keys (batch path, then photon). */
  device_ptr d_overflow_order = overflow_order_.device_pointer;
  if (num_overflow > 0) {
    scan(d_overflow_counts, d_overflow_offsets, num_paths + 1);
    device_ptr d_keys = overflow_keys_.device_pointer;
    device_ptr d_keys_b = overflow_keys_b_.device_pointer;
    device_ptr d_order_b = overflow_order_b_.device_pointer;
    int n = int(num_overflow);
    {
      const DeviceKernelArguments args(&d_overflow_order, &n);
      queue_->enqueue(DEVICE_KERNEL_PHOTON_IOTA, n, args);
    }
    const int bits = photon_bits_for(size_t(num_paths) * PHOTON_GPU_OVERFLOW_KEY_STRIDE);
    if (sort_pairs(d_keys, d_overflow_order, d_keys_b, d_order_b, n, bits)) {
      d_overflow_order = d_order_b;
    }
  }

  /* The batch's total, then its photons into the pass array. */
  uint total = 0;
  uint stats_counters[2] = {0, 0};
  queue_->copy_from_device(counters_);
  if (!queue_->synchronize()) {
    return false;
  }
  offsets_.copy_from_device(size_t(num_paths), 1, 1);
  total = offsets_.data()[num_paths];
  stats_counters[0] = counters_.data()[PHOTON_GPU_COUNTER_PATH_MAX];
  stats_counters[1] = counters_.data()[PHOTON_GPU_COUNTER_PATHS_OVER];
  stats.path_max = max(stats.path_max, stats_counters[0]);
  stats.paths_over += stats_counters[1];
  r_num_stored = total;

  device_ptr d_slots = slots_.device_pointer;
  device_ptr d_overflow = overflow_.device_pointer;
  device_ptr d_out = pass_photons_.device_pointer;
  int base = int(out_base);
  int capacity = int(capacity_);
  {
    const DeviceKernelArguments args(&d_slots,
                                     &d_counts,
                                     &d_offsets,
                                     &d_overflow,
                                     &d_overflow_order,
                                     &d_overflow_offsets,
                                     &d_out,
                                     &base,
                                     &capacity,
                                     &num);
    queue_->enqueue(DEVICE_KERNEL_PHOTON_BATCH_COMPACT, num_paths, args);
  }
  return !device_->have_error();
}

/* The path boundary at or below `room` photons in the batch just traced: the number of its first
 * paths whose photons all fit, from the offsets of trace_batch(). */
static int photon_paths_fitting(const uint *offsets, const int num_paths, const size_t room)
{
  /* offsets[i] is the photons of paths 0 .. i - 1. */
  const uint *end = std::upper_bound(
      offsets, offsets + num_paths + 1, uint(min(room, size_t(~0u))));
  return int(end - offsets) - 1;
}

bool PhotonCausticsGPU::trace_pass(const KernelPhotonEmit &emit,
                                   const bool emitters_changed,
                                   const int num_paths,
                                   const int max_batch_paths,
                                   const KernelPhotonMap &map,
                                   PhotonPassGPUStats &stats)
{
  stats = PhotonPassGPUStats();
  stats.paths_kept = num_paths;
  has_pending_ = true;
  pending_photons_ = 0;
  pending_map_ = map;
  if (emit.num_lights == 0 || num_paths <= 0 || max_batch_paths <= 0) {
    return !device_->have_error();
  }
  stats.num_paths = num_paths;

  /* Emission parameters, with device pointers. */
  if (emitters_changed) {
    photon_upload(light_ids_, emit.light_ids, emit.num_lights);
    photon_upload(light_cdf_, emit.light_cdf, emit.num_lights + 1);
    photon_upload(light_aim_probability_, emit.light_aim_probability, emit.num_lights);
    photon_upload(light_volume_init_, emit.light_volume_init, emit.num_lights);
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
    photon_upload(mesh_emitters_, emit.mesh_emitters, num_mesh);
    photon_upload(mesh_prims_, emit.mesh_prims, num_prims);
    photon_upload(mesh_cdf_, emit.mesh_cdf, num_cdf);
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
  queue_->synchronize();
  emit_.copy_to_device();
  batch_.copy_to_device();
  device_ptr d_emit = emit_.device_pointer;
  device_ptr d_batch = batch_.device_pointer;
  device_->const_copy_to("photon_emit", &d_emit, sizeof(d_emit));
  device_->const_copy_to("photon_batch", &d_batch, sizeof(d_batch));

  if (max_batch_paths_ == 0) {
    reserve(num_paths);
  }
  int batch_paths = min(min(num_paths, max_batch_paths), max_batch_paths_);
  if (batch_paths > batch_paths_) {
    if (!alloc_batch(batch_paths)) {
      return false;
    }
  }
  batch_paths = min(batch_paths, batch_paths_);

  const double trace_start = time_dt();
  size_t num_stored = 0;
  for (bool done = false; !done;) {
    done = true;
    num_stored = 0;
    stats.num_capped = 0;
    stats.num_dropped = 0;
    stats.paths_kept = num_paths;
    for (int offset = 0; offset < num_paths;) {
      const int work = min(num_paths - offset, batch_paths);
      size_t batch_stored = 0;
      bool overflow_full = false;
      if (!trace_batch(uint(offset),
                       work,
                       num_stored,
                       batch_paths <= PHOTON_GPU_MIN_BATCH_PATHS,
                       stats,
                       batch_stored,
                       overflow_full))
      {
        return false;
      }
      if (overflow_full) {
        /* The batch's overflow area can't grow: fewer paths per batch from here on. */
        batch_paths = max(batch_paths / 2, PHOTON_GPU_MIN_BATCH_PATHS);
        stats.num_retraced++;
        continue;
      }
      if (num_stored + batch_stored <= capacity_) {
        num_stored += batch_stored;
        offset += work;
        continue;
      }
      /* The pass stores more than the photon arrays hold: grow them for the pass's projected
       * total and trace it again, if the device has the memory. */
      const double projected = double(num_stored + batch_stored) * double(num_paths) /
                               double(offset + work);
      const size_t capacity = std::min(size_t(projected * 1.25) + 65536, PHOTON_GPU_MAX_STORED);
      if (capacity > capacity_ &&
          device_has_memory((capacity - capacity_) * pass_bytes_per_photon()))
      {
        LOG_INFO << "Caustic photons (GPU): pass " << emit.pass << " stores about "
                 << size_t(projected) << " photons, more than the " << capacity_
                 << " the photon memory holds: grown to " << capacity << ", tracing it again";
        if (!alloc_pass_arrays(capacity)) {
          return false;
        }
        stats.num_retraced++;
        done = false;
        break;
      }
      /* Keep the photons of the paths that fit, scaled to the whole pass below. */
      if (!queue_->synchronize()) {
        return false;
      }
      offsets_.copy_from_device(0, size_t(work) + 1, 1);
      const int fit = photon_paths_fitting(offsets_.data(), work, capacity_ - num_stored);
      const size_t kept = num_stored + offsets_.data()[fit];
      stats.paths_kept = offset + fit;
      /* The rest of the pass isn't traced: its photons count as projected. */
      stats.num_dropped += size_t(std::max(projected - double(kept), 0.0));
      num_stored = kept;
      break;
    }
  }
  queue_->synchronize();
  stats.trace_time = time_dt() - trace_start;
  stats.num_stored = num_stored;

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

void PhotonCausticsGPU::begin_maps()
{
  num_maps_ = 0;
  map_photons_used_ = 0;
  map_cells_used_ = 0;
}

bool PhotonCausticsGPU::build_map(PhotonPassGPUStats &stats)
{
  if (!has_pending_ || num_maps_ >= max_maps()) {
    return false;
  }
  const size_t num_photons = pending_photons_;
  const size_t table_size = (num_photons > 0) ? photon_grid_table_size(num_photons) : 0;
  const size_t num_cells = (num_photons > 0) ? table_size + 1 : 0;
  if (map_photons_used_ + num_photons > map_photons_.data_size ||
      map_cells_used_ + num_cells > map_cells_.data_size)
  {
    if (num_maps_ > 0) {
      /* No room beside the call's other maps: the next call's first map. */
      return false;
    }
    /* A pass larger than the map memory, after its photon arrays grew (trace_pass() checked the
     * memory for one map of it). */
    if (!alloc_map_memory(num_photons, num_cells)) {
      return false;
    }
  }
  if (num_maps_ == 0 && max_maps() > 1 && !logged_one_map_ && num_photons > 0 &&
      (map_photons_.data_size < 2 * num_photons || map_cells_.data_size < 2 * num_cells))
  {
    /* Every call then renders one sample, as with one photon pass per call (decision D52). */
    LOG_INFO << "Caustic photons (GPU): the photon memory holds one photon map of " << num_photons
             << " photons: one sample per render call";
    logged_one_map_ = true;
  }

  const double build_start = time_dt();
  if (num_photons > 0) {
    build_grid(num_photons, table_size);
  }
  KernelPhotonMap &map = maps_.data()[num_maps_];
  map = pending_map_;
  map.photons = nullptr;
  map.volume_photons = nullptr;
  map.volume_cell_start = nullptr;
  map.num_volume_photons = 0;
  map.gpu_photons = (num_photons > 0) ?
                        (const KernelPhotonGPU *)map_photons_.device_pointer + map_photons_used_ :
                        nullptr;
  map.cell_start = (num_photons > 0) ? (const uint *)map_cells_.device_pointer + map_cells_used_ :
                                       nullptr;
  map.num_photons = uint(num_photons);
  map.table_mask = (num_photons > 0) ? uint(table_size - 1) : 0u;
  map_photons_used_ += num_photons;
  map_cells_used_ += num_cells;
  num_maps_++;
  has_pending_ = false;
  queue_->synchronize();
  stats.build_time += time_dt() - build_start;
  return !device_->have_error();
}

void PhotonCausticsGPU::use_maps(const int first_sample)
{
  queue_->synchronize();
  /* The maps first: a device_vector has its device pointer from its first copy on. */
  maps_.copy_to_device();
  KernelPhotonMapsGPU &table = *maps_table_.data();
  table.maps = (const KernelPhotonMap *)maps_.device_pointer;
  table.first_sample = uint(first_sample);
  table.num_maps = uint(num_maps_);
  maps_table_.copy_to_device();
  device_ptr d_table = maps_table_.device_pointer;
  device_->const_copy_to("photon_map", &d_table, sizeof(d_table));
}

void PhotonCausticsGPU::build_grid(const size_t num_photons, const size_t table_size)
{
  device_ptr d_photons = pass_photons_.device_pointer;
  device_ptr d_keys = keys_.device_pointer;
  device_ptr d_values = values_.device_pointer;
  int n = int(num_photons);
  float cell_size_inv = pending_map_.cell_size_inv;
  int mask = int(table_size - 1);
  {
    const DeviceKernelArguments args(&d_photons, &n, &cell_size_inv, &mask, &d_keys, &d_values);
    queue_->enqueue(DEVICE_KERNEL_PHOTON_GRID_KEYS, n, args);
  }

  device_ptr d_keys_b = keys_b_.device_pointer;
  device_ptr d_values_b = values_b_.device_pointer;
  const bool in_b = sort_pairs(
      d_keys, d_values, d_keys_b, d_values_b, n, photon_bits_for(table_size));
  device_ptr d_order = in_b ? d_values_b : d_values;
  device_ptr d_sorted_keys = in_b ? d_keys_b : d_keys;
  device_ptr d_sorted = map_photons_.device_pointer + map_photons_used_ * sizeof(KernelPhotonGPU);
  {
    const DeviceKernelArguments args(&d_photons, &d_order, &d_sorted, &n);
    queue_->enqueue(DEVICE_KERNEL_PHOTON_GRID_GATHER, n, args);
  }
  /* The slot starts from the sorted keys, as a scan of the slots' counts would give them. */
  device_ptr d_cells = map_cells_.device_pointer + map_cells_used_ * sizeof(uint);
  int num_slots = int(table_size);
  {
    const DeviceKernelArguments args(&d_sorted_keys, &n, &num_slots, &d_cells);
    queue_->enqueue(DEVICE_KERNEL_PHOTON_GRID_CELLS, n + 1, args);
  }
}

void PhotonCausticsGPU::clear_map()
{
  device_ptr d_null = 0;
  queue_->synchronize();
  device_->const_copy_to("photon_map", &d_null, sizeof(d_null));
  begin_maps();
}

/* CYCLES_PHOTON_DUMP=PREFIX: each pass's photons in path order to PREFIX_pass{k}.bin, as the CPU
 * writes them (raw KernelPhoton records, 60 bytes each), decoded from the GPU's records: for
 * comparing the GPU's photons with the CPU's. */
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
    photon.P = record.P;
    photon.N = photon_record_N(record);
    photon.wi = photon_record_wi(record);
    photon.power = photon_record_power(record);
    const PhotonRecordMeta meta = photon_record_meta(record);
    photon.diffuse_bounce = uint8_t(meta.diffuse_bounce);
    photon.glossy_bounce = uint8_t(meta.glossy_bounce);
    photon.transmission_bounce = uint8_t(meta.transmission_bounce);
    photon.transparent_bounce = uint8_t(meta.transparent_bounce);
    photon.volume_bounce = uint8_t(meta.volume_bounce);
    photon.light_flags = meta.light_flags;
    fwrite(&photon, sizeof(KernelPhoton), 1, f);
  }
  fclose(f);
}

CCL_NAMESPACE_END
