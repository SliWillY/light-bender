/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* The camera's surface shading of the photon binary (kernel_photon.cu) with the direct caustic's
 * classes (M3.11.T1), alone, in a binary of its own (kernel_photon_classes_sm_XX.cubin): a render
 * with the direct pass or the test classification's filter shades with it instead of the photon
 * binary's kernel, whose photon kernels it keeps. The classed gathers compiled into the photon
 * binary's surface shading, never run, moved the registers, spills and stack of the gathers beside
 * them (ptxas places a function by its kernel's whole call graph): a render without the direct pass
 * runs a binary without that code. See the top of kernel_photon.cu. */

#define __KERNEL_CUDA_PHOTON_CLASSES__

#include "kernel/device/cuda/kernel_photon.cu"
