/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* CUDA kernels of the caustic photon pass on the GPU, in a binary of their own
 * (kernel_photon_sm_XX.cubin), loaded only with KERNEL_FEATURE_PHOTON_CAUSTICS: putting the photon
 * trace's output in path order and building the hash grid over it (photon_caustics_gpu.cpp), and
 * the surface shading of camera paths with the photon gather. The photon trace itself runs in
 * OptiX's photon module (kernel/device/optix/kernel_photon.cu), as does shading with shader
 * ray-tracing nodes.
 *
 * The photon output and the grid are integer work on photon records, so the result doesn't depend
 * on thread timing: counts are integer atomics, the sort is a stable LSD radix sort, scans are
 * exact. */

#ifdef __CUDA_ARCH__

/* Only this binary has the photon pass among the CUDA kernels (kernel/features.h). */
#  define __KERNEL_CUDA_PHOTON__

#  include "kernel/device/cuda/compat.h"
#  include "kernel/device/cuda/config.h"
#  include "kernel/device/cuda/globals.h"

#  include "kernel/device/gpu/image.h" /* Texture lookup uses normal CUDA intrinsics. */

#  include "kernel/integrator/photon_caustics_types.h"

/* The photon maps of the render call's samples, for the gather (photon_kernel_map()). Set by the
 * host with the launch parameters of OptiX's photon module (OptiXDevice::const_copy_to()), as is
 * this binary's copy of kernel_params, which mirrors the main binary's
 * (CUDADevice::const_copy_to()). */
__constant__ const KernelPhotonMapsGPU *kernel_photon_maps;

#  include "kernel/tables.h"

#  include "kernel/integrator/state.h"
#  include "kernel/integrator/state_flow.h"
#  include "kernel/integrator/state_util.h"

#  include "kernel/integrator/shade_surface.h"

/* --------------------------------------------------------------------------------------------
 * Surface shading of camera paths with the photon gather: integrator_shade_surface() as the main
 * binary's kernel of the same name compiles it (kernel/device/gpu/kernel.h), with the photon pass.
 * OptiXDeviceQueue::enqueue() runs it instead of that kernel while the photon pass is on. */

ccl_gpu_kernel(GPU_KERNEL_BLOCK_NUM_THREADS, GPU_KERNEL_MAX_REGISTERS)
    ccl_gpu_kernel_signature(integrator_shade_surface_photon,
                             const ccl_global int *path_index_array,
                             ccl_global float *render_buffer,
                             const int work_size)
{
  const int global_index = ccl_gpu_global_id_x();

  if (ccl_gpu_kernel_within_bounds(global_index, work_size)) {
    const int state = (path_index_array) ? path_index_array[global_index] : global_index;
    ccl_gpu_kernel_call(integrator_shade_surface(nullptr, state, render_buffer));
  }
}
ccl_gpu_kernel_postfix

/* Threads per block of every kernel here (CUDADeviceKernels::load_photon() launches them so). */
#  define PHOTON_GPU_BLOCK_SIZE 256
/* Elements per block of the scan: 8 per thread. */
#  define PHOTON_GPU_SCAN_ITEMS 8
#  define PHOTON_GPU_SCAN_TILE (PHOTON_GPU_BLOCK_SIZE * PHOTON_GPU_SCAN_ITEMS)
/* Radix sort: 8-bit digits, tiles of 16 rounds of a block's threads. */
#  define PHOTON_GPU_SORT_RADIX 256
#  define PHOTON_GPU_SORT_ROUNDS 16
#  define PHOTON_GPU_SORT_TILE (PHOTON_GPU_BLOCK_SIZE * PHOTON_GPU_SORT_ROUNDS)
#  define PHOTON_GPU_NUM_WARPS (PHOTON_GPU_BLOCK_SIZE / 32)

#  define PHOTON_GPU_KERNEL(name) \
    extern "C" __global__ void __launch_bounds__(PHOTON_GPU_BLOCK_SIZE) kernel_gpu_##name

/* --------------------------------------------------------------------------------------------
 * Exclusive scan of n uints, out[i] = in[0] + ... + in[i - 1] (in place allowed): each block scans
 * a tile of PHOTON_GPU_SCAN_TILE elements and writes its total to block_sums; the block sums are
 * scanned the same way (recursively, by the host), then added back. */

PHOTON_GPU_KERNEL(photon_scan_tiles)(const uint *in, uint *out, uint *block_sums, const uint n)
{
  __shared__ uint warp_sums[PHOTON_GPU_NUM_WARPS];
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int64_t base = int64_t(blockIdx.x) * PHOTON_GPU_SCAN_TILE +
                       int64_t(tid) * PHOTON_GPU_SCAN_ITEMS;

  /* Each thread's run of items, then a block scan of the thread totals. */
  uint items[PHOTON_GPU_SCAN_ITEMS];
  uint total = 0;
  for (int i = 0; i < PHOTON_GPU_SCAN_ITEMS; i++) {
    const int64_t index = base + i;
    items[i] = (index < n) ? in[index] : 0u;
    total += items[i];
  }
  uint inclusive = total;
  for (int offset = 1; offset < 32; offset <<= 1) {
    const uint other = __shfl_up_sync(0xffffffff, inclusive, offset);
    if (lane >= offset) {
      inclusive += other;
    }
  }
  if (lane == 31) {
    warp_sums[warp] = inclusive;
  }
  __syncthreads();
  if (warp == 0) {
    uint w = (lane < PHOTON_GPU_NUM_WARPS) ? warp_sums[lane] : 0u;
    for (int offset = 1; offset < 32; offset <<= 1) {
      const uint other = __shfl_up_sync(0xffffffff, w, offset);
      if (lane >= offset) {
        w += other;
      }
    }
    if (lane < PHOTON_GPU_NUM_WARPS) {
      warp_sums[lane] = w;
    }
  }
  __syncthreads();
  uint running = inclusive - total + ((warp > 0) ? warp_sums[warp - 1] : 0u);
  for (int i = 0; i < PHOTON_GPU_SCAN_ITEMS; i++) {
    const int64_t index = base + i;
    if (index < n) {
      out[index] = running;
    }
    running += items[i];
  }
  if (tid == PHOTON_GPU_BLOCK_SIZE - 1) {
    block_sums[blockIdx.x] = running;
  }
}

PHOTON_GPU_KERNEL(photon_scan_add)(uint *data, const uint *block_prefix, const uint n)
{
  const int64_t index = int64_t(blockIdx.x) * PHOTON_GPU_BLOCK_SIZE + threadIdx.x;
  if (index < n) {
    data[index] += block_prefix[index / PHOTON_GPU_SCAN_TILE];
  }
}

/* --------------------------------------------------------------------------------------------
 * Stable LSD radix sort of (key, value) pairs, one 8-bit digit per pass at `shift`. Per tile of
 * PHOTON_GPU_SORT_TILE pairs: the digit histogram (photon_sort_histogram), stored digit-major so
 * that its exclusive scan gives each tile's first slot per digit, then the scatter
 * (photon_sort_scatter), which ranks each pair among the tile's earlier pairs of the same digit in
 * the order of the input. */

PHOTON_GPU_KERNEL(photon_sort_histogram)(
    const uint *keys, const uint n, const int shift, const uint num_tiles, uint *histogram)
{
  __shared__ uint counts[PHOTON_GPU_SORT_RADIX];
  const int tid = threadIdx.x;
  counts[tid] = 0u;
  __syncthreads();
  const int64_t tile_base = int64_t(blockIdx.x) * PHOTON_GPU_SORT_TILE;
  for (int round = 0; round < PHOTON_GPU_SORT_ROUNDS; round++) {
    const int64_t index = tile_base + int64_t(round) * PHOTON_GPU_BLOCK_SIZE + tid;
    if (index < n) {
      atomicAdd(&counts[(keys[index] >> shift) & (PHOTON_GPU_SORT_RADIX - 1)], 1u);
    }
  }
  __syncthreads();
  histogram[int64_t(tid) * num_tiles + blockIdx.x] = counts[tid];
}

PHOTON_GPU_KERNEL(photon_sort_scatter)(const uint *keys_in,
                                       const uint *values_in,
                                       uint *keys_out,
                                       uint *values_out,
                                       const uint n,
                                       const int shift,
                                       const uint num_tiles,
                                       const uint *offsets)
{
  /* Per digit: the tile's pairs placed so far, and per warp the count in the current round. */
  __shared__ uint running[PHOTON_GPU_SORT_RADIX];
  __shared__ uint first[PHOTON_GPU_SORT_RADIX];
  __shared__ uint warp_counts[PHOTON_GPU_NUM_WARPS][PHOTON_GPU_SORT_RADIX];
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  running[tid] = 0u;
  first[tid] = offsets[int64_t(tid) * num_tiles + blockIdx.x];
  for (int w = 0; w < PHOTON_GPU_NUM_WARPS; w++) {
    warp_counts[w][tid] = 0u;
  }
  __syncthreads();

  const uint lanemask_lt = (1u << lane) - 1u;
  const int64_t tile_base = int64_t(blockIdx.x) * PHOTON_GPU_SORT_TILE;
  for (int round = 0; round < PHOTON_GPU_SORT_ROUNDS; round++) {
    const int64_t index = tile_base + int64_t(round) * PHOTON_GPU_BLOCK_SIZE + tid;
    const bool valid = index < n;
    const uint key = valid ? keys_in[index] : 0u;
    const uint digit = (key >> shift) & (PHOTON_GPU_SORT_RADIX - 1);
    /* Lanes of the warp with the same digit; a lane past the end matches none. */
    const uint peers = __match_any_sync(0xffffffff,
                                        valid ? digit : (PHOTON_GPU_SORT_RADIX + lane));
    const uint rank_in_warp = __popc(peers & lanemask_lt);
    if (valid && rank_in_warp == 0) {
      warp_counts[warp][digit] = __popc(peers);
    }
    __syncthreads();
    if (valid) {
      uint rank = running[digit] + rank_in_warp;
      for (int w = 0; w < warp; w++) {
        rank += warp_counts[w][digit];
      }
      const uint dest = first[digit] + rank;
      keys_out[dest] = key;
      values_out[dest] = values_in[index];
    }
    __syncthreads();
    uint sum = 0u;
    for (int w = 0; w < PHOTON_GPU_NUM_WARPS; w++) {
      sum += warp_counts[w][tid];
      warp_counts[w][tid] = 0u;
    }
    running[tid] += sum;
    __syncthreads();
  }
}

PHOTON_GPU_KERNEL(photon_iota)(uint *values, const uint n)
{
  const int64_t index = int64_t(blockIdx.x) * PHOTON_GPU_BLOCK_SIZE + threadIdx.x;
  if (index < n) {
    values[index] = uint(index);
  }
}

/* Passes traced without host round trips (PhotonCausticsGPU::flush_group()): a batch of several
 * passes of paths_per_pass paths each, whose counts stay on the device.
 *
 * photon_path_scatter puts the batch's photons in path order without a sort: photon k of batch path
 * p, of pass j = p / paths_per_pass, goes to place offsets[p] - offsets[j * paths_per_pass] + k of
 * pass j's room of `room` records in `out`, offsets being the exclusive scan of the paths' photon
 * counts (KernelPhotonBatch::path_counts). The batch's photon count is
 * counters[PHOTON_GPU_COUNTER_STORED]. Places past the room are left out: the host finds that pass
 * too large (PhotonCausticsGPU::finish_maps()). */
PHOTON_GPU_KERNEL(photon_path_scatter)(const KernelPhotonGPU *photons,
                                       const uint *keys,
                                       const uint *counters,
                                       const uint capacity,
                                       const uint *offsets,
                                       KernelPhotonGPU *out,
                                       const uint room,
                                       const uint paths_per_pass)
{
  const int64_t index = int64_t(blockIdx.x) * PHOTON_GPU_BLOCK_SIZE + threadIdx.x;
  if (index >= min(counters[PHOTON_GPU_COUNTER_STORED], capacity)) {
    return;
  }
  const uint key = keys[index];
  const uint path = key / PHOTON_GPU_KEY_STRIDE;
  const uint pass = path / paths_per_pass;
  const uint place = offsets[path] - offsets[pass * paths_per_pass] + key % PHOTON_GPU_KEY_STRIDE;
  if (place < room) {
    out[int64_t(pass) * room + place] = photons[index];
  }
}

/* Each pass's photon count, into its map's counter block: pass_counters[j * PHOTON_GPU_COUNTER_NUM
 * + PHOTON_GPU_COUNTER_STORED], from the exclusive scan of the batch paths' counts. */
PHOTON_GPU_KERNEL(photon_pass_counts)(const uint *path_counts,
                                      const uint *offsets,
                                      const uint paths_per_pass,
                                      const uint num_passes,
                                      uint *pass_counters)
{
  const int64_t index = int64_t(blockIdx.x) * PHOTON_GPU_BLOCK_SIZE + threadIdx.x;
  if (index >= num_passes) {
    return;
  }
  const uint first = uint(index) * paths_per_pass;
  const uint last = first + paths_per_pass - 1;
  pass_counters[index * PHOTON_GPU_COUNTER_NUM + PHOTON_GPU_COUNTER_STORED] = offsets[last] +
                                                                             path_counts[last] -
                                                                             offsets[first];
}

/* Slot keys of the passes' rooms (photon_path_scatter): entry i is place i % room of pass
 * j = i / room, whose map is maps[j] (its cell size) and whose count is in
 * pass_counters[j * PHOTON_GPU_COUNTER_NUM + PHOTON_GPU_COUNTER_STORED]. Each pass has table_size
 * slots and one past them for its room's unused places, so pass j's keys run from
 * j * (table_size + 1): one sort orders every pass's grid, each pass's photons in its own slots,
 * in path order, and the padding after them (photon_grid_cells over all passes' slots). */
PHOTON_GPU_KERNEL(photon_grid_keys_group)(const KernelPhotonGPU *photons,
                                          const uint n,
                                          const uint room,
                                          const KernelPhotonMap *maps,
                                          const uint *pass_counters,
                                          const uint table_size,
                                          uint *keys,
                                          uint *values)
{
  const int64_t index = int64_t(blockIdx.x) * PHOTON_GPU_BLOCK_SIZE + threadIdx.x;
  if (index >= n) {
    return;
  }
  const uint pass = uint(index / room);
  const uint place = uint(index % room);
  const uint num = pass_counters[pass * PHOTON_GPU_COUNTER_NUM + PHOTON_GPU_COUNTER_STORED];
  const uint slot = (place >= num) ? table_size :
                                     photon_grid_slot(photon_grid_cell(float3(photons[index].P),
                                                                       maps[pass].cell_size_inv),
                                                      table_size - 1);
  keys[index] = pass * (table_size + 1) + slot;
  values[index] = uint(index);
}

/* --------------------------------------------------------------------------------------------
 * Hash grid over the pass's surface photons, as PhotonCausticsPass::build() builds it on the CPU:
 * slot keys, the sort by slot (stable, so each slot's photons stay in path order), the photons
 * gathered into slot order, and the slot starts from the sorted keys. A pass's volume photons
 * (Volume Caustics) get the key one past the last slot, so the same stable sort leaves them after
 * the surface photons, in path order: the CPU's partition (PhotonCausticsPass::build()). */

PHOTON_GPU_KERNEL(photon_grid_keys)(const KernelPhotonGPU *photons,
                                    const uint n,
                                    const float cell_size_inv,
                                    const uint table_mask,
                                    uint *keys,
                                    uint *values)
{
  const int64_t index = int64_t(blockIdx.x) * PHOTON_GPU_BLOCK_SIZE + threadIdx.x;
  if (index >= n) {
    return;
  }
  keys[index] = photon_record_is_volume(photons[index]) ?
                    table_mask + 1u :
                    photon_grid_slot(photon_grid_cell(float3(photons[index].P), cell_size_inv),
                                     table_mask);
  values[index] = uint(index);
}

/* Slot starts from the n sorted slot keys: cell_start[s] is the number of photons in slots below
 * s, for s from 0 to num_slots (whose entry is n). Thread i writes the entries of the slots after
 * the slot of photon i - 1 up to that of photon i, thread n those after the last photon's: each
 * entry once, as an exclusive scan of the slot counts gives them. */
PHOTON_GPU_KERNEL(photon_grid_cells)(const uint *sorted_keys,
                                     const uint n,
                                     const uint num_slots,
                                     uint *cell_start)
{
  const int64_t index = int64_t(blockIdx.x) * PHOTON_GPU_BLOCK_SIZE + threadIdx.x;
  if (index > n) {
    return;
  }
  const uint first = (index == 0) ? 0u : sorted_keys[index - 1] + 1u;
  const uint last = (index == n) ? num_slots : sorted_keys[index];
  for (uint s = first; s <= last; s++) {
    cell_start[s] = uint(index);
  }
}

PHOTON_GPU_KERNEL(photon_grid_gather)(const KernelPhotonGPU *in,
                                      const uint *order,
                                      KernelPhotonGPU *out,
                                      const uint n)
{
  const int64_t index = int64_t(blockIdx.x) * PHOTON_GPU_BLOCK_SIZE + threadIdx.x;
  if (index < n) {
    out[index] = in[order[index]];
  }
}

/* --------------------------------------------------------------------------------------------
 * Volume photons (Volume Caustics): counted, then, after the surface grid's sort has put them
 * last in path order, their bounds and their order along a Morton curve over the bounds, for the
 * beam estimate's acceleration structure (photon_caustics_gpu.cpp, photon_beam_trace() in
 * photon_caustics.h). */

/* The number of volume photons among n, added to *count (integer atomics: exact). */
PHOTON_GPU_KERNEL(photon_volume_count)(const KernelPhotonGPU *photons, const uint n, uint *count)
{
  const int64_t index = int64_t(blockIdx.x) * PHOTON_GPU_BLOCK_SIZE + threadIdx.x;
  /* Every lane takes part in the ballot, those past the end as surface photons. */
  const bool volume = (index < n) && photon_record_is_volume(photons[index]);
  const uint ballot = __ballot_sync(0xffffffff, volume);
  if ((threadIdx.x & 31) == 0 && ballot != 0u) {
    atomicAdd(count, uint(__popc(ballot)));
  }
}

/* The photon budget under Noise Threshold (PathTrace::photon_pass_paths()): of the n pixels of a
 * work's render buffer, the caustic pixels (marks[i] set by photon_gather_write()) into
 * counts[0], and those of them that adaptive sampling hasn't stopped (film_need_sample_pixel():
 * their aux pass's w is 0; every one without the aux pass, aux_offset -1) into counts[1]. One
 * atomic per warp and counter; integer counts, so the same in any order. */
PHOTON_GPU_KERNEL(photon_caustic_pixels)(const uchar *marks,
                                         const float *render_buffer,
                                         const int n,
                                         const int pass_stride,
                                         const int aux_offset,
                                         uint *counts)
{
  const int64_t index = int64_t(blockIdx.x) * PHOTON_GPU_BLOCK_SIZE + threadIdx.x;
  /* Every lane takes part in the ballots, those past the end unmarked. */
  const bool marked = (index < n) && marks[index] != 0;
  const bool sampling = marked &&
                        (aux_offset < 0 ||
                         render_buffer[index * pass_stride + aux_offset + 3] == 0.0f);
  const uint ballot_marked = __ballot_sync(0xffffffff, marked);
  const uint ballot_sampling = __ballot_sync(0xffffffff, sampling);
  if ((threadIdx.x & 31) == 0) {
    if (ballot_marked != 0u) {
      atomicAdd(&counts[0], uint(__popc(ballot_marked)));
    }
    if (ballot_sampling != 0u) {
      atomicAdd(&counts[1], uint(__popc(ballot_sampling)));
    }
  }
}

/* Bounds of photons[order[i]] for i below n (with `partials` null), or of the n boxes in
 * `partials` (min x, y, z, max x, y, z each): one box per block into `out`. Minimum and maximum
 * are exact, so the result doesn't depend on the order. */
PHOTON_GPU_KERNEL(photon_volume_bounds)(const KernelPhotonGPU *photons,
                                        const uint *order,
                                        const uint n,
                                        const float *partials,
                                        float *out)
{
  __shared__ float lo[3][PHOTON_GPU_BLOCK_SIZE];
  __shared__ float hi[3][PHOTON_GPU_BLOCK_SIZE];
  const int tid = threadIdx.x;
  const int64_t index = int64_t(blockIdx.x) * PHOTON_GPU_BLOCK_SIZE + tid;
  float3 a = make_float3(FLT_MAX, FLT_MAX, FLT_MAX);
  float3 b = make_float3(-FLT_MAX, -FLT_MAX, -FLT_MAX);
  if (index < n) {
    if (partials) {
      a = make_float3(partials[index * 6 + 0], partials[index * 6 + 1], partials[index * 6 + 2]);
      b = make_float3(partials[index * 6 + 3], partials[index * 6 + 4], partials[index * 6 + 5]);
    }
    else {
      a = b = float3(photons[order[index]].P);
    }
  }
  lo[0][tid] = a.x;
  lo[1][tid] = a.y;
  lo[2][tid] = a.z;
  hi[0][tid] = b.x;
  hi[1][tid] = b.y;
  hi[2][tid] = b.z;
  __syncthreads();
  for (int stride = PHOTON_GPU_BLOCK_SIZE / 2; stride > 0; stride >>= 1) {
    if (tid < stride) {
      for (int c = 0; c < 3; c++) {
        lo[c][tid] = fminf(lo[c][tid], lo[c][tid + stride]);
        hi[c][tid] = fmaxf(hi[c][tid], hi[c][tid + stride]);
      }
    }
    __syncthreads();
  }
  if (tid < 6) {
    out[int64_t(blockIdx.x) * 6 + tid] = (tid < 3) ? lo[tid][0] : hi[tid - 3][0];
  }
}

/* 10 bits of x spread to every third bit. */
ccl_device_inline uint photon_morton_spread(uint x)
{
  x &= 0x3ffu;
  x = (x | (x << 16)) & 0x030000ffu;
  x = (x | (x << 8)) & 0x0300f00fu;
  x = (x | (x << 4)) & 0x030c30c3u;
  x = (x | (x << 2)) & 0x09249249u;
  return x;
}

/* For i below n, the 30-bit Morton code of photons[order[i]] on a grid of 1024 cubic cells along
 * the longest side of `bounds` (min x, y, z, max x, y, z, on the device), and the record index:
 * the stable sort by it orders the volume photons along a Morton curve, ties in path order. */
PHOTON_GPU_KERNEL(photon_volume_morton)(const KernelPhotonGPU *photons,
                                        const uint *order,
                                        const uint n,
                                        const float *bounds,
                                        uint *keys,
                                        uint *values)
{
  const int64_t index = int64_t(blockIdx.x) * PHOTON_GPU_BLOCK_SIZE + threadIdx.x;
  if (index >= n) {
    return;
  }
  const float3 lo = make_float3(bounds[0], bounds[1], bounds[2]);
  const float extent = fmaxf(fmaxf(bounds[3] - bounds[0], bounds[4] - bounds[1]),
                             bounds[5] - bounds[2]);
  const float scale = (extent > 0.0f) ? 1024.0f / extent : 0.0f;
  const uint i = order[index];
  const float3 q = (float3(photons[i].P) - lo) * scale;
  const uint x = uint(clamp(q.x, 0.0f, 1023.0f));
  const uint y = uint(clamp(q.y, 0.0f, 1023.0f));
  const uint z = uint(clamp(q.z, 0.0f, 1023.0f));
  keys[index] = photon_morton_spread(x) | (photon_morton_spread(y) << 1) |
                (photon_morton_spread(z) << 2);
  values[index] = i;
}

/* The boxes of clusters first .. first + num - 1 of the map's n volume records in Morton order,
 * the beam's custom primitives (kernel/device/optix/kernel_photon_volume.cu): each cluster's
 * records' positions grown by the gather radius, and a little more, since the beam's photon test
 * rounds (photon_beam_photon_counts()) by a few float steps of the coordinates, at most the bounds'
 * largest: a photon it counts may lie that far beyond the radius. Six floats per box, as
 * OptixAabb. */
PHOTON_GPU_KERNEL(photon_volume_aabbs)(const KernelPhotonGPU *records,
                                       const uint n,
                                       const uint cluster_size,
                                       const uint first,
                                       const uint num,
                                       const float radius,
                                       const float *bounds,
                                       float *aabbs)
{
  const int64_t index = int64_t(blockIdx.x) * PHOTON_GPU_BLOCK_SIZE + threadIdx.x;
  if (index >= num) {
    return;
  }
  const uint begin = (first + uint(index)) * cluster_size;
  const uint end = min(begin + cluster_size, n);
  float3 lo = make_float3(FLT_MAX, FLT_MAX, FLT_MAX);
  float3 hi = make_float3(-FLT_MAX, -FLT_MAX, -FLT_MAX);
  for (uint k = begin; k < end; k++) {
    const float3 P = float3(records[k].P);
    lo = min(lo, P);
    hi = max(hi, P);
  }
  const float extent = fmaxf(
      fmaxf(fmaxf(fabsf(bounds[0]), fabsf(bounds[1])), fmaxf(fabsf(bounds[2]), fabsf(bounds[3]))),
      fmaxf(fabsf(bounds[4]), fabsf(bounds[5])));
  const float pad = radius * 1.0001f + (extent + radius) * 2e-6f;
  float *box = aabbs + index * 6;
  box[0] = lo.x - pad;
  box[1] = lo.y - pad;
  box[2] = lo.z - pad;
  box[3] = hi.x + pad;
  box[4] = hi.y + pad;
  box[5] = hi.z + pad;
}

/* The beam estimate's exactly-once check's reference count (KernelPhotonBeamCheck): every volume
 * photon of the map against every whole segment, by the beam's own test
 * (photon_beam_photon_counts()), counted and hashed per segment as the beam's any-hit program does
 * it. Integer atomics: exact. With bounds_pass, instead the photons where the segments traced in
 * pieces are cut. */
PHOTON_GPU_KERNEL(photon_beam_check_brute)(const KernelPhotonBeamCheck *check,
                                           unsigned long long *results)
{
  const int64_t index = int64_t(blockIdx.x) * PHOTON_GPU_BLOCK_SIZE + threadIdx.x;
  const KernelPhotonMap *map = check->map;
  if (index >= map->num_volume_photons) {
    return;
  }
  const uint k = uint(index);
  const float3 P = float3(map->gpu_volume_photons[k].P);
  for (uint i = 0; i < check->num_segments; i++) {
    const float4 a = check->segments[2 * i];
    const float4 b = check->segments[2 * i + 1];
    PhotonBeamRay ray;
    photon_beam_ray_init(
        &ray, make_float3(a.x, a.y, a.z), make_float3(b.x, b.y, b.z), a.w, b.w, false, a.w);
    float t;
    if (photon_beam_photon_counts(&ray, P, map->radius_sq, &t)) {
      if (check->bounds_pass) {
        /* Where segments traced in pieces are cut, besides the even steps. */
        if (i & 1) {
          unsigned long long *bounds = (unsigned long long *)check->bounds;
          const unsigned long long bits = __float_as_uint(t);
          atomicMin(&bounds[2 * i + 0], ((unsigned long long)hash_uint(k) << 32) | bits);
          atomicMin(&bounds[2 * i + 1],
                    ((unsigned long long)hash_uint2(k, 0x7f4a7c15u) << 32) | bits);
        }
        continue;
      }
      atomicAdd(&results[3 * i + 0], 1ull);
      atomicAdd(&results[3 * i + 1], (unsigned long long)hash_uint(k));
      atomicAdd(&results[3 * i + 2], (unsigned long long)hash_uint2(k, 0x9e3779b9u));
    }
  }
}

#endif /* __CUDA_ARCH__ */
