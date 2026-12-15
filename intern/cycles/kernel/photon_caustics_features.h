/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* The caustic photon pass's kernel features and the macros its code sits under in stock kernel files
 * (included by kernel/features.h; M3.6.T3, decision D94 A).
 *
 * The CPU kernel is compiled twice: kernel.cpp / kernel_avx2.cpp as always, with the photon pass,
 * and kernel_photon_free.cpp / kernel_avx2_photon_free.cpp (with OSL's
 * osl/closures_photon_free.cpp), which define __KERNEL_PHOTON_FREE__ and render every scene whose
 * photon pass is off. In that copy none of the macros below except __PHOTON_LAYOUT__ is defined,
 * so the text of every stock kernel function is the base commit's, token for token: "photons off =
 * stock" then holds by construction, whatever the compiler does with floating point around a
 * photon hunk (MSVC's /fp:fast changed the rounding of stock code that shared a function with a
 * hunk, M3.6.T0's F1). checkpoint0/suite/tools/check_stock_text.py proves it from the text; the
 * suite stage featureoff_sweep from renders.
 *
 * - __PHOTON_LAYOUT__: always defined. Declarations that both copies and the host share: struct
 *   members, enum values, pass and flag constants. Never code.
 * - __PHOTON_HUNKS__: photon code in a stock function or file, with stock's text in its #else
 *   branch. Defined everywhere but in the photon-free copy (the GPU kernels all have it: their
 *   photons-off identity is judged by the featureoff stage, D56 / D60 B).
 * - __PHOTON_CAUSTICS__: the photon pass itself (trace, gather, the cut's photon rules): the CPU's
 *   photon copy, OptiX's photon modules and the CUDA photon kernels.
 * - __PHOTON_NT__: Noise Threshold's probe test where a camera sample starts and convergence is
 *   tested: the CPU's photon copy and CUDA.
 *
 * A new photon line in a stock kernel file goes under one of these, or the text check fails. */

#pragma once

/* Caustic photon pass on the GPU (OptiX): loads the photon module and routes surface shading to
 * it. Never set on the CPU, which has the pass in its kernels. */
#define KERNEL_FEATURE_PHOTON_CAUSTICS (1ULL << 33ULL)
/* With the photon pass on the GPU: a scene's shaders have more closures than the lean photon
 * trace's shader data holds (PHOTON_GPU_LEAN_MAX_CLOSURE), so the trace with the full shader data
 * runs, which needs a larger stack. */
#define KERNEL_FEATURE_PHOTON_CAUSTICS_FULL_CLOSURES (1ULL << 34ULL)
/* With the photon pass on the GPU: Volume Caustics. Loads the photon volume module
 * (kernel/device/optix/kernel_photon_volume.cu) with the beam estimate's programs and routes volume
 * shading to it. */
#define KERNEL_FEATURE_PHOTON_CAUSTICS_VOLUME (1ULL << 35ULL)
/* With the photon pass on the GPU: Guiding. A path state then holds its gather's credit
 * (photon_guide_index, photon_guide_value in kernel/integrator/state_template.h) until the
 * credit kernel adds it to the counters (integrator_photon_guide_credit), and the photon modules
 * loaded are the guided ones (kernel/device/optix/kernel_photon_guide.cu). */
#define KERNEL_FEATURE_PHOTON_CAUSTICS_GUIDE (1ULL << 36ULL)
/* M3.13.T3-D: only the split trace modules carry the event and replay code. */
#define KERNEL_FEATURE_PHOTON_CAUSTICS_SPLIT (1ULL << 37ULL)
/* Closures the lean photon trace's shader data holds (kernel/device/optix/kernel_photon_lean.cu).
 */
#define PHOTON_GPU_LEAN_MAX_CLOSURE 16

#define __PHOTON_LAYOUT__

#ifndef __KERNEL_PHOTON_FREE__
#  define __PHOTON_HUNKS__

/* Caustic photon pass: on the CPU; on the GPU only in OptiX's photon module
 * (kernel/device/optix/kernel_photon.cu) and the CUDA photon kernels
 * (kernel/device/cuda/kernel_photon.cu): every other module and the CUDA kernels are built
 * without the photon pass. */
#  if !defined(__KERNEL_GPU__) || \
      (defined(__KERNEL_OPTIX__) && defined(__KERNEL_OPTIX_PHOTON__)) || \
      (defined(__KERNEL_CUDA__) && defined(__KERNEL_CUDA_PHOTON__))
#    define __PHOTON_CAUSTICS__
#  endif

/* Guiding (M3.7.T3): emission by learned tables, the word a photon carries and the gather's
 * credit (kernel/integrator/photon_caustics_types.h, "Guiding"): on the CPU wherever the photon
 * pass is compiled, on the GPU only in the guided copies of the photon pass's binaries. On the GPU
 * a gather leaves its credit in the path state and a kernel of its own adds it to the counters,
 * outside the shade kernels' call graph. The struct members it reads are __PHOTON_LAYOUT__'s:
 * always there.
 *
 * OptiX's photon modules have it only in their guided copies (kernel_photon_guide.cu,
 * kernel_photon_lean_guide.cu), which load with KERNEL_FEATURE_PHOTON_CAUSTICS_GUIDE. The photon
 * trace is one ray generation program, and the guided emission compiled into it slowed every
 * path of a render with Guiding off, by 0.27 ms a pass of 1M paths (4% of a small render's time;
 * M3.7.T3 run 10): with Guiding off the trace is the module without that code.
 *
 * The CUDA photon binaries likewise (kernel/device/cuda/kernel_photon_guide.cu,
 * kernel_photon_coop_guide.cu; CUDADevice::load_photon_kernels()). The gather's pick compiled
 * into the camera's surface shading, never run with Guiding off, made that kernel 0.72-0.93 ms
 * a 1920x1080 sample slower on every scene (13% of the kernel: 8,700 more instructions and a
 * third more stack stores; M3.7.T3 run 12), as the general gather's code did before
 * (kernel_photon.cu, M3.IQF): with Guiding off surface shading is the binary without that code. */
#  if defined(__PHOTON_CAUSTICS__) && \
      (!defined(__KERNEL_GPU__) || defined(__KERNEL_OPTIX_PHOTON_GUIDE__) || \
       defined(__KERNEL_CUDA_PHOTON_GUIDE__))
#    define __PHOTON_GUIDE__
#  endif

/* The direct caustic's classes (M3.11.T1): the gathers that sum the direct share apart for its
 * pass (KernelFilm::pass_caustics_direct) and the test classification's filter
 * (KernelIntegrator::photon_class_debug). Wherever the photon pass is compiled, except in the CUDA
 * photon binaries, which have it only in their classed copies of the camera's surface shading
 * (kernel/device/cuda/kernel_photon_classes*.cu; CUDADevice::use_photon_classes()): a render
 * without the direct pass or the filter runs binaries with none of that code. The classed code in
 * the camera's surface shading moved the registers, spills and stack of the gathers beside it,
 * never run, by up to 416 bytes of stack and 2% of the kernel's time on the perfume (M3.11.T1 runs
 * 3-4): ptxas places a function by the whole call graph of its kernel.
 *
 * On the CPU the classes have a copy of the kernel of their own (kernel_photon_classes.cpp,
 * kernel_avx2_photon_classes.cpp, which define __KERNEL_CPU_PHOTON_CLASSES__;
 * PathTraceWorkCPU::kernels()), by the same rule as CUDA's: MSVC's /fp:fast contracts and
 * reassociates each function after inlining, so the classes' code compiled into the default copy
 * moved the rounding of six functions on the default path (the photon trace, the camera's surface
 * shading and the gathers), never run, and 6 of 82 regress renders by up to 6e-8 (M3.11.T1 run 7).
 * __PHOTON_CLASS_RULE__ holds the rest of the classes' code: the trace's classification, the
 * camera's PATH_RAY_PHOTON_CAMERA_BROAD, the gathers' and writes' direct share and the volume
 * gathers' filter. On the GPU it is wherever the photon pass is compiled (the photon trace, and
 * the default CUDA photon binaries' write signatures), on the CPU only in the classed copy: the
 * default copy compiles the photon pass's text of before the classes. */
#  if defined(__PHOTON_CAUSTICS__) && defined(__KERNEL_GPU__) && \
      (!defined(__KERNEL_CUDA_PHOTON__) || defined(__KERNEL_CUDA_PHOTON_CLASSES__))
#    define __PHOTON_CLASSES__
#  elif defined(__PHOTON_CAUSTICS__) && !defined(__KERNEL_GPU__) && \
      defined(__KERNEL_CPU_PHOTON_CLASSES__)
#    define __PHOTON_CLASSES__
#  endif
#  if defined(__PHOTON_CAUSTICS__) && \
      (defined(__KERNEL_GPU__) || defined(__KERNEL_CPU_PHOTON_CLASSES__))
#    define __PHOTON_CLASS_RULE__
#  endif

/* M3.13.T3-D (D130): the one-class split of caustic photons (kernel/integrator/photon_split_types.h)
 * in the photon trace. On the CPU in a copy of the kernel of its own (kernel_photon_split.cpp,
 * kernel_avx2_photon_split.cpp, which define __KERNEL_CPU_PHOTON_SPLIT__ and, for the records'
 * classes, __KERNEL_CPU_PHOTON_CLASSES__), whose trace alone runs, and only with
 * CYCLES_PHOTON_SPLIT on (PathTraceWorkCPU::trace_photons_split()), by the classes' rule above:
 * every other copy compiles the trace's text of before the split. */
#  if defined(__PHOTON_CAUSTICS__) && !defined(__KERNEL_GPU__) && \
      defined(__KERNEL_CPU_PHOTON_SPLIT__)
#    define __PHOTON_SPLIT__
#  endif

/* Light Bender (D63), M3.STF-B: Noise Threshold's probe test in the code that starts a camera
 * sample and tests convergence. On the GPU that code runs in the main CUDA binary, for photon
 * renders on OptiX too, so this isn't __PHOTON_CAUSTICS__: the CPU and CUDA have it, and backends
 * without caustic photons (HIP, Metal, oneAPI) compile that code as stock. OptiX's modules don't
 * start samples. */
#  if !defined(__KERNEL_GPU__) || defined(__KERNEL_CUDA__)
#    define __PHOTON_NT__
#  endif
#endif /* !__KERNEL_PHOTON_FREE__ */
