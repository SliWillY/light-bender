/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* The camera's surface shading of the guided photon binary (kernel_photon_guide.cu) with the
 * direct caustic's classes, alone, in a binary of its own (kernel_photon_classes_guide_sm_XX.cubin):
 * see kernel_photon_classes.cu and the top of kernel_photon.cu. */

#define __KERNEL_CUDA_PHOTON_CLASSES__
#define __KERNEL_CUDA_PHOTON_GUIDE__

#include "kernel/device/cuda/kernel_photon.cu"
