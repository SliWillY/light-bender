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
  bool capped = false;
  /* At most as many photons per path as the CPU's per-path buffer holds
   * (PathTraceWorkCPU::trace_photons()). */
  const int num = integrator_photon_trace(nullptr,
                                          int(global_index),
                                          emit,
                                          batch->path_offset + path,
                                          nullptr,
                                          PHOTON_MAX_STORED_PER_PATH +
                                              PHOTON_MAX_VOLUME_STORED_PER_PATH,
                                          &capped,
                                          nullptr);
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
