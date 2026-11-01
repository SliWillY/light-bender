/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* The camera's surface shading with the photon gather's general receivers gathered by their warps
 * together (M3.VPF-B), in a binary of its own (kernel_photon_coop_sm_XX.cubin), for interactive
 * sessions: see the top of kernel_photon.cu (M3.IQF). */

#define __KERNEL_CUDA_PHOTON_COOP__
#include "kernel/device/cuda/kernel_photon.cu"
