/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* The caustic photon pass's CUDA kernels (kernel_photon.cu) with Guiding: the same file compiled
 * with the gather's pick, the credit written to the path state and Guiding's own kernels
 * (__PHOTON_GUIDE__, kernel/photon_caustics_features.h), in a binary of its own
 * (kernel_photon_guide_sm_XX.cubin). It is loaded instead of the photon binary when the scene has
 * Guiding on (KERNEL_FEATURE_PHOTON_CAUSTICS_GUIDE, CUDADevice::load_photon_kernels()).
 *
 * A binary of its own because the camera's surface shading is one kernel: with the pick compiled
 * into it, a render with Guiding off shaded 0.72-0.93 ms a 1920x1080 sample slower than the
 * binary without that code, in threads that never ran it (sphere 8.4% of the camera part, pane
 * 6.9%, bottle room 4.6% at 1M paths; M3.7.T3 run 12). Guiding is off by default, so the default surface
 * shading is the binary without it. */

#define __KERNEL_CUDA_PHOTON_GUIDE__

#include "kernel/device/cuda/kernel_photon.cu"
