/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* Light Bender (D63), M3.11.T1: the entry points of the CPU kernel's copy with the direct
 * caustic's classes (kernel_photon_classes.cpp, kernel_avx2_photon_classes.cpp;
 * kernel/photon_caustics_features.h), declared for the host's table of kernel functions
 * (CPUKernels, device/cpu/kernel.cpp). */

#pragma once

#include "kernel/device/cpu/kernel.h"

CCL_NAMESPACE_BEGIN

#define KERNEL_ARCH cpu_photon_classes
#include "kernel/device/cpu/kernel_arch.h"

#define KERNEL_ARCH cpu_avx2_photon_classes
#include "kernel/device/cpu/kernel_arch.h"

CCL_NAMESPACE_END
