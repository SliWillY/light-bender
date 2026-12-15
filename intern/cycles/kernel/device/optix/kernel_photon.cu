/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* The caustic photon pass on OptiX, in a module of its own: photon tracing, and surface shading
 * with the photon gather for camera paths at shaders with ray-tracing nodes (other surface shading
 * with the gather is a CUDA kernel of the photon binary, kernel/device/cuda/kernel_photon.cu). It
 * is loaded only with KERNEL_FEATURE_PHOTON_CAUSTICS, and only it and that binary have
 * __PHOTON_CAUSTICS__ (kernel/features.h), so the other modules and the CUDA kernels are built as
 * without the photon pass.
 *
 * This file is compiled four times: with the full and with the lean shader data
 * (kernel_photon_lean.cu), each without Guiding and with it (kernel_photon_guide.cu,
 * kernel_photon_lean_guide.cu; __PHOTON_GUIDE__ in kernel/photon_caustics_features.h). A scene
 * loads one trace of the four (OptiXDevice::photon_module_use()). */

#define __KERNEL_OPTIX_PHOTON__

#include "kernel/device/optix/compat.h"

/* Inlining policy of this module: that of the CUDA kernels (kernel/device/cuda/compat.h), not
 * OptiX's. OptiX's compat.h forces every function inline; photon tracing has all of shading, light
 * sampling and volumes in one ray generation program, and with everything inlined the module was
 * 22 MB of PTX that OptiX's compiler didn't finish compiling with over 20 GB of memory (M4core
 * T0). Here functions are inlined as the compiler sees fit, as in the CUDA kernels that do camera
 * shading on the OptiX device, so the shading raygens below compile as stock's do there. The
 * shader evaluations of the photon trace are out of line besides (photon_surface_shader_eval()).
 */
#undef ccl_device
#undef ccl_device_inline
#undef ccl_device_forceinline
#undef ccl_device_inline_method
#define ccl_device static __device__ __inline__
#define ccl_device_inline static __device__ __inline__
#define ccl_device_forceinline static __device__ __forceinline__
#define ccl_device_inline_method __device__ __inline__

#include "kernel/device/optix/globals.h"

#include "kernel/device/gpu/image.h" /* Texture lookup uses normal CUDA intrinsics. */

#include "kernel/integrator/photon_trace.h"
#include "kernel/integrator/shade_surface.h"

#ifdef __KERNEL_OPTIX_PHOTON_LEAN__
static_assert(MAX_CLOSURE == PHOTON_GPU_LEAN_MAX_CLOSURE,
              "the lean photon trace holds the closures the host expects");
#endif

#ifdef __PHOTON_SPLIT__
/* M3.13.T3-D: small launches of the split module between the parents and their children.
 * The input of the stable radix sort is already in path order, so its high word alone
 * completes the priority key. Only eligible events enter the 64-bit inclusive scan. */
ccl_device void photon_split_prepare(KernelPhotonBatch *batch, KernelPhotonSplit *s, uint i)
{
  /* M3.13.T3-D review item 1: give the records their words separately.
   * The child trace cannot write the emitted paths' words. */
  if (s->mode == PHOTON_SPLIT_WORDS) {
    const uint slot = batch->path_offset + batch->keys[i] / PHOTON_GPU_KEY_STRIDE;
    s->words[s->base + i] = s->guide_unsplit ? PHOTON_GUIDE_NONE :
                                               s->events[s->children[slot].event].word;
    return;
  }
  if (s->mode == PHOTON_SPLIT_PLAN) {
    uint64_t scan = 0;
    uint ordinal = 0;
    for (uint j = 0; j < s->count; j++) {
      PhotonSplitEvent &e = s->events[s->order[j]];
      if (photon_split_eligible(e.n_plan_want, s->budget)) {
        scan += e.n_plan_want;
      }
      e.n = photon_split_plan_n(e.n_plan_want, scan, s->budget);
      if (e.n > 1) {
        e.ordinal = ordinal++;
      }
      if (scan > s->budget) {
        /* Later events keep the initial N of one. */
        break;
      }
    }
    return;
  }
  PhotonSplitEvent &e = s->events[i];
  if (s->mode == PHOTON_SPLIT_LOCATE) {
    const uint path = uint(e.path) - batch->path_offset;
    uint lo = 0;
    if (s->order) {
      lo = s->order[path];
    }
    else {
      uint hi = s->stored;
      while (lo < hi) {
        const uint mid = (lo + hi) / 2;
        if (batch->keys[mid] / PHOTON_GPU_KEY_STRIDE < path) {
          lo = mid + 1;
        }
        else {
          hi = mid;
        }
      }
    }
    e.first_record = size_t(s->base) + lo;
  }
  else if (s->mode == PHOTON_SPLIT_KEYS) {
    const uint64_t key = s->cross_pass ? photon_split_priority_key(e.h, e.q, uint(e.path)) :
                                         photon_split_order_key(e.n_plan_want, uint(e.path));
    s->keys[i] = uint(key >> 32);
    s->order[i] = i;
  }
  else if (e.n > 1) {
    /* Power of two: shift the packed exponent, preserving the stochastic rounding.
     * A prefix store belongs to the parent alone and retains its original word. */
    const uint shift = 31u - __clz(e.n);
    for (int r = e.records_before; r < e.num_records; r++) {
      const size_t index = e.first_record + r;
      uint &power = ((KernelPhotonGPU *)s->records)[index].power;
      power = (power >> 24) >= shift + 2 ? power - (shift << 24) : 0u;
      if (s->words && s->guide_unsplit && s->words[index] != PHOTON_GUIDE_NONE) {
        s->words[index] |= shift << PHOTON_GUIDE_SPLIT_SHIFT;
      }
    }
  }
}

ccl_device void photon_split_finish(KernelPhotonBatch *batch,
                                    KernelPhotonSplit *s,
                                    const PhotonSplitPath &p,
                                    const int num,
                                    const bool capped)
{
  if (p.child >= 0) {
    PhotonSplitChild &c = s->children[p.slot];
    c.num_records = max(num - p.skip, 0);
    c.weight = p.weight;
    c.attempts = p.attempts;
    c.fallback = p.fallback;
    c.capped = capped;
    c.mismatch = p.mismatch;
    c.prefix_count_mismatch = p.records_before != p.skip;
    if (c.mismatch || c.prefix_count_mismatch) {
      atomicAdd(&batch->counters[PHOTON_SPLIT_MISMATCH], 1u);
    }
    return;
  }
  if (s->left) {
    const int left[] = {
        p.left_inside, p.left_light, p.left_later, p.left_volume, p.left_translucent};
    for (int i = 0; i < 5; i++) {
      if (left[i]) {
        atomicAdd(s->left + i, uint(left[i]));
      }
    }
  }
  if (p.event) {
    const uint i = atomicAdd(&batch->counters[PHOTON_SPLIT_EVENTS], 1u);
    if (i < s->capacity) {
      PhotonSplitEvent e;
      e.path = int(p.slot);
      e.word = batch->guide_words ? batch->guide_words[p.slot - batch->path_offset] :
                                    PHOTON_GUIDE_NONE;
      e.light = p.light;
      e.caster = p.caster;
      e.step = p.step;
      e.records_before = p.records_before;
      e.num_records = num;
      e.h = p.h;
      e.rho = p.rho;
      e.albedo = p.albedo;
      e.t = p.t;
      e.weight = p.weight;
      e.power = p.power;
      e.stored_after = p.stored;
      e.s_fixed = photon_split_s_fixed(p.stored, p.power);
      e.n_want = p.n_want;
      s->events[i] = e;
    }
  }
}
#endif

/* Photon tracing: one thread per photon path of the batch (KernelPhotonBatch). Thread i uses
 * integrator state i and shadow state i as the scratch space of shader evaluation and its volume
 * stack: photons are traced between samples, when no camera path is active. */
extern "C" __global__ void __raygen__kernel_optix_integrator_photon_trace()
{
  const uint global_index = optixGetLaunchIndex().x;
  const ccl_global KernelPhotonEmit *emit = (const ccl_global KernelPhotonEmit *)
                                                kernel_params.photon_emit;
  ccl_global KernelPhotonBatch *batch = photon_gpu_batch();
  if (batch == nullptr) {
    /* The launch without work that commits this pipeline's stack before the integrator states
     * are allocated (PhotonCausticsGPU::reserve_launch_memory()). */
    return;
  }
#ifdef __PHOTON_SPLIT__
  KernelPhotonSplit *s = batch->split;
  if (s && s->mode != PHOTON_SPLIT_PARENT && s->mode != PHOTON_SPLIT_CHILD) {
    photon_split_prepare(batch, s, global_index);
    return;
  }
#endif
  /* The batch path this thread traces: its own, or with an order the one its chunk's order gives
   * it (KernelPhotonBatch::perm, the sorted megakernel). The thread's own states stay its scratch
   * space. */
  uint batch_path = global_index;
  if (batch->perm != nullptr) {
    batch_path = (global_index & ~uint(PHOTON_GPU_SORT_CHUNK - 1)) + batch->perm[global_index];
  }
  /* Several passes in one batch (KernelPhotonBatch::emits): this path's pass. */
  uint path = batch_path;
  if (batch->emits != nullptr) {
    emit = batch->emits + batch_path / batch->paths_per_pass;
    path = batch_path % batch->paths_per_pass;
  }
  if (batch->sort_keys != nullptr) {
    /* A key launch: a path that ends before its emission sample sorts last. */
    batch->sort_keys[batch_path] = 0xffffffffu;
  }
#ifdef __PHOTON_GUIDE__
  else if (batch->guide_words != nullptr) {
    /* Guiding: a path that ends before its emission has no word. */
    batch->guide_words[batch_path] = PHOTON_GUIDE_NONE;
  }
#endif
#ifdef __PHOTON_SPLIT__
  /* M3.13.T3-D: one trace call site. The replay starts at the parent's index,
   * but output belongs to this slot, including after the random index switches. */
  PhotonSplitPath context;
  context.slot = batch->path_offset + path;
  uint index = context.slot;
  if (s && s->mode == PHOTON_SPLIT_CHILD) {
    const PhotonSplitChild &c = s->children[context.slot];
    const PhotonSplitEvent &e = s->events[c.event];
    index = uint(e.path);
    context.child = c.child;
    context.event_step = e.step;
    context.event_caster = e.caster;
    context.ordinal = e.ordinal;
    context.scale = 1.0f / float(e.n);
    context.skip = e.records_before;
    context.mismatch = 1;
  }
#endif
  bool capped = false;
  /* At most as many photons per path as the CPU's per-path buffer holds
   * (PathTraceWorkCPU::trace_photons()). */
  const int num = integrator_photon_trace(nullptr,
                                          int(global_index),
                                          emit,
#ifdef __PHOTON_SPLIT__
                                          index,
                                          &context,
#else
                                          batch->path_offset + path,
#endif
                                          nullptr,
                                          PHOTON_MAX_STORED_PER_PATH +
                                              PHOTON_MAX_VOLUME_STORED_PER_PATH,
                                          &capped,
                                          nullptr);
#ifdef __PHOTON_SPLIT__
  if (s) {
    photon_split_finish(batch, s, context, num, capped);
  }
#endif
  if (batch->path_counts != nullptr) {
    batch->path_counts[batch_path] = uint(num);
  }
  if (num > 0) {
    atomicMax(&batch->counters[PHOTON_GPU_COUNTER_PATH_MAX], uint(num));
  }
  if (capped) {
    atomic_fetch_and_add_uint32(&batch->counters[PHOTON_GPU_COUNTER_CAPPED], 1);
  }
}

#ifndef __KERNEL_OPTIX_PHOTON_LEAN__
/* Surface shading of camera paths with the photon gather at shaders with ray-tracing nodes
 * (Ambient Occlusion, Bevel): integrator_shade_surface_raytrace(), which
 * OptiXDeviceQueue::enqueue() runs instead of the shader ray-tracing module's while the photon
 * pass is on. Camera paths keep the full shader data: not in the lean module. */
extern "C" __global__ void __raygen__kernel_optix_integrator_shade_surface_raytrace_photon()
{
  if (kernel_params.render_buffer == nullptr) {
    /* The launch without work that commits this pipeline's stack before the integrator states
     * are allocated (PhotonCausticsGPU::reserve_launch_memory()). */
    return;
  }
  const int global_index = optixGetLaunchIndex().x;
  const int path_index = (kernel_params.path_index_array) ?
                             kernel_params.path_index_array[global_index] :
                             global_index;
  integrator_shade_surface_raytrace(nullptr, path_index, kernel_params.render_buffer);
}
#endif
