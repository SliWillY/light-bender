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

/* --------------------------------------------------------------------------------------------
 * Trace output in path order. */

/* Per batch path: the photons past its own slots, and the batch statistics (the most photons one
 * path stored, and how many paths needed the overflow area). */
PHOTON_GPU_KERNEL(photon_batch_overflow_counts)(uint *counts,
                                                uint *overflow_counts,
                                                uint *counters,
                                                const uint num_paths,
                                                const int drop_overflow)
{
  const int64_t index = int64_t(blockIdx.x) * PHOTON_GPU_BLOCK_SIZE + threadIdx.x;
  if (index >= num_paths) {
    return;
  }
  uint count = counts[index];
  const uint over = (count > PHOTON_GPU_SLOTS_PER_PATH) ? count - PHOTON_GPU_SLOTS_PER_PATH : 0u;
  if (drop_overflow && over > 0u) {
    /* The overflow area couldn't hold the batch's photons: keep each path's slots only. */
    count = PHOTON_GPU_SLOTS_PER_PATH;
    counts[index] = count;
  }
  overflow_counts[index] = drop_overflow ? 0u : over;
  if (count > 0u) {
    atomicMax(&counters[PHOTON_GPU_COUNTER_PATH_MAX], count);
  }
  if (over > 0u) {
    atomicAdd(&counters[PHOTON_GPU_COUNTER_PATHS_OVER], 1u);
  }
}

/* Write the photons of batch path i to out[out_base + offsets[i] + k] in the order the path stored
 * them: its slots, then its overflow photons, which the overflow sort put in path order
 * (overflow_order[overflow_offsets[i] + k - PHOTON_GPU_SLOTS_PER_PATH] is the index of photon k in
 * the overflow area). Photons past out_capacity are left out (the host logs them). */
PHOTON_GPU_KERNEL(photon_batch_compact)(const KernelPhotonGPU *slots,
                                        const uint *counts,
                                        const uint *offsets,
                                        const KernelPhotonGPU *overflow,
                                        const uint *overflow_order,
                                        const uint *overflow_offsets,
                                        KernelPhotonGPU *out,
                                        const uint out_base,
                                        const uint out_capacity,
                                        const uint num_paths)
{
  const int64_t index = int64_t(blockIdx.x) * PHOTON_GPU_BLOCK_SIZE + threadIdx.x;
  if (index >= num_paths) {
    return;
  }
  const uint count = counts[index];
  const uint first = out_base + offsets[index];
  for (uint k = 0; k < count; k++) {
    const uint dest = first + k;
    if (dest >= out_capacity) {
      break;
    }
    out[dest] =
        (k < PHOTON_GPU_SLOTS_PER_PATH) ?
            slots[index * PHOTON_GPU_SLOTS_PER_PATH + k] :
            overflow[overflow_order[overflow_offsets[index] + k - PHOTON_GPU_SLOTS_PER_PATH]];
  }
}

/* --------------------------------------------------------------------------------------------
 * Hash grid over the pass's photons, as PhotonCausticsPass::build() builds it on the CPU: slot
 * keys, the sort by slot (stable, so each slot's photons stay in path order), the photons gathered
 * into slot order, and the slot starts from the sorted keys. */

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
  keys[index] = photon_grid_slot(photon_grid_cell(float3(photons[index].P), cell_size_inv),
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

#endif /* __CUDA_ARCH__ */
