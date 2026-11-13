/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* Constant Globals */

#pragma once

#include "kernel/types.h"
#include "kernel/util/profiler.h"

/* Light Bender: after kernel/types.h, which defines the macro (kernel/photon_caustics_features.h). */
#ifdef __PHOTON_LAYOUT__
/* The copy without the photon pass needs the pointer's type only. Without the header its
 * translation unit keeps stock's order of definitions (the header brings util/hash.h forward) and
 * holds no photon function (checkpoint0/suite/tools/check_stock_tu.py compares the two). */
CCL_NAMESPACE_BEGIN
struct KernelPhotonMap;
CCL_NAMESPACE_END
#  ifndef __KERNEL_PHOTON_FREE__
#    include "kernel/integrator/photon_caustics_types.h"
#  endif
#endif

#ifdef __OSL__
#  include "kernel/osl/globals.h"
#endif

#include "util/guiding.h"      // IWYU pragma: keep
#include "util/types_image.h"  // IWYU pragma: keep
#include "util/unique_ptr.h"

CCL_NAMESPACE_BEGIN

struct OSLGlobals;

/* On the CPU, we pass along the struct KernelGlobals to nearly everywhere in
 * the kernel, to access constant data. These are all stored as flat arrays.
 * these are really just standard arrays. We can't use actually globals because
 * multiple renders may be running inside the same process. */

/* Array for kernel data, with size to be able to assert on invalid data access. */
template<typename T> struct kernel_array {
  const ccl_always_inline T &fetch(const int index) const
  {
    kernel_assert(index >= 0 && index < width);
    return data[index];
  }

  ccl_always_inline void write(const int index, const T &value) const
  {
    data[index] = value;
  }

  T *data = nullptr;
  int width = 0;
};

/* Constant globals shared between all threads. */
struct KernelGlobalsCPU {
#define KERNEL_DATA_ARRAY(type, name) kernel_array<const type> name;
#define KERNEL_DATA_ARRAY_WRITABLE(type, name) kernel_array<type> name;
#include "kernel/data_arrays.h"

  KernelData data = {};

  KernelImageLoadRequestedCPU image_load_requested_cpu;

  ProfilingState profiler;
};

/* Per-thread global state.
 *
 * To avoid pointer indirection, the constant globals are copied to each thread.
 *
 * This may not be ideal for cache pressure. Alternative would be to pass an
 * additional thread index to every function, and potentially to make the shared
 * part an actual global variable. That would match the GPU more closely, but
 * also require mutex locks for multiple Cycles instances. */
struct ThreadKernelGlobalsCPU : public KernelGlobalsCPU {
  ThreadKernelGlobalsCPU(const KernelGlobalsCPU &kernel_globals,
                         OSLGlobals *osl_globals_memory,
                         Profiler &cpu_profiler,
                         const int thread_index);

  ThreadKernelGlobalsCPU(ThreadKernelGlobalsCPU &other) = delete;
  ThreadKernelGlobalsCPU(ThreadKernelGlobalsCPU &&other) noexcept = default;
  ThreadKernelGlobalsCPU &operator=(const ThreadKernelGlobalsCPU &other) = delete;
  ThreadKernelGlobalsCPU &operator=(ThreadKernelGlobalsCPU &&other) = delete;

  void start_profiling();
  void stop_profiling();

#ifdef __OSL__
  OSLThreadData osl;
#endif

#if defined(__PATH_GUIDING__)
  /* Pointers to shared global data structures. */
  openpgl::cpp::SampleStorage *opgl_sample_data_storage = nullptr;
  openpgl::cpp::Field *opgl_guiding_field = nullptr;

  /* Local data structures owned by the thread. */
  unique_ptr<openpgl::cpp::PathSegmentStorage> opgl_path_segment_storage;
  int opgl_path_segment_storage_size = 0;
  unique_ptr<openpgl::cpp::SurfaceSamplingDistribution> opgl_surface_sampling_distribution;
  unique_ptr<openpgl::cpp::VolumeSamplingDistribution> opgl_volume_sampling_distribution;
#endif

#ifdef __PHOTON_LAYOUT__
  /* Photon map of the current sample pass, shared by all threads (read only). */
  const KernelPhotonMap *photon_map = nullptr;
  /* The marks of caustic pixels of the current pass (photon_gather_write(), KernelPhotonMap's
   * caustic_pixels on the GPU), owned by the work (PathTraceWorkCPU) and shared by all threads (a
   * pixel's sample runs on one thread); null when not marked. */
  uchar *photon_caustic_pixels = nullptr;
  /* Light Bender (D63), M3.STF: the bounds (x0, y0, x1, y1) of the work's pixels, which the
   * probe test pools over (film_adaptive_sampling_convergence_check()); set by the work before its
   * checks. */
  int photon_nt_bounds[4] = {0, 0, 0, 0};

#endif
 protected:
  Profiler &cpu_profiler_;
};

using KernelGlobals = const ThreadKernelGlobalsCPU *;

/* Abstraction macros */
#define kernel_data_fetch(name, index) (kg->name.fetch(index))
#define kernel_data_write(name, index, value) (kg->name.write(index, value))
#define kernel_data_array(name) (kg->name.data)
#define kernel_data (kg->data)
#if defined(WITH_PATH_GUIDING)
#  define guiding_guiding_field kg->opgl_guiding_field
#  define guiding_ssd kg->opgl_surface_sampling_distribution
#  define guiding_vsd kg->opgl_volume_sampling_distribution
#endif

CCL_NAMESPACE_END
