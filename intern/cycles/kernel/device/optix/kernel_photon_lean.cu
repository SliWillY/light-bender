/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* The photon trace of the caustic photon pass on OptiX with a lean shader data: room for
 * PHOTON_GPU_LEAN_MAX_CLOSURE closures instead of MAX_CLOSURE's 64. OptiX gives every thread the
 * device can run a stack as large as the largest program's, so the trace's shader data sets the
 * pass's memory: with 64 closures its stack is about 9 KB and takes about 1.5 GB on an RTX 4070 Ti,
 * with 16 about 5 KB and 0.45 GB (M4core T3). Only the trace is in this module.
 *
 * It runs only when no shader evaluation of the trace can make more closures than that
 * (Scene::get_photon_trace_closure_count(), which counts a volume stack's phase functions,
 * KERNEL_FEATURE_PHOTON_CAUSTICS_FULL_CLOSURES), so photons evaluate every closure camera paths
 * do; otherwise the trace of kernel_photon.cu runs. In the viewport kernel_data.max_closures is the
 * most a build holds, so shader evaluation here caps it at MAX_CLOSURE
 * (__KERNEL_OPTIX_PHOTON_LEAN__ in surface_shader_eval() and volume_shader_eval()). */

#define __KERNEL_OPTIX_PHOTON_LEAN__
/* PHOTON_GPU_LEAN_MAX_CLOSURE (kernel/features.h, checked in kernel_photon.cu). */
#define __MAX_CLOSURE__ 16

#include "kernel/device/optix/kernel_photon.cu"
