/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* The camera's surface shading of interactive sessions (kernel_photon_coop.cu) with Guiding, in a
 * binary of its own (kernel_photon_coop_guide_sm_XX.cubin), loaded beside the guided photon
 * binary: see kernel_photon_guide.cu and the top of kernel_photon.cu. */

#define __KERNEL_CUDA_PHOTON_COOP__
#define __KERNEL_CUDA_PHOTON_GUIDE__

#include "kernel/device/cuda/kernel_photon.cu"
