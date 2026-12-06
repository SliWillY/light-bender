/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* The camera's surface shading of interactive sessions (kernel_photon_coop.cu) with the direct
 * caustic's classes, in a binary of its own (kernel_photon_classes_coop_sm_XX.cubin): see
 * kernel_photon_classes.cu and the top of kernel_photon.cu. */

#define __KERNEL_CUDA_PHOTON_CLASSES__
#define __KERNEL_CUDA_PHOTON_COOP__

#include "kernel/device/cuda/kernel_photon.cu"
