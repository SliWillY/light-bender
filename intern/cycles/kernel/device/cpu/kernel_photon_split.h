/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* M3.13.T3-D (D130): the entry points of the CPU kernel's copy with the one-class split
 * (kernel_photon_split.cpp, kernel_avx2_photon_split.cpp; kernel/photon_caustics_features.h),
 * declared for the host's table of kernel functions (CPUKernels, device/cpu/kernel.cpp). */

#pragma once

#include "kernel/device/cpu/kernel.h"

CCL_NAMESPACE_BEGIN

#define KERNEL_ARCH cpu_photon_split
#include "kernel/device/cpu/kernel_arch.h"

#define KERNEL_ARCH cpu_avx2_photon_split
#include "kernel/device/cpu/kernel_arch.h"

CCL_NAMESPACE_END
