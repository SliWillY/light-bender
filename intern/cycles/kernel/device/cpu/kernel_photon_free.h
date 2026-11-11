/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* Light Bender (M3.6.T3, decision D94 A): the entry points of the CPU kernel's copy without the
 * caustic photon pass (kernel_photon_free.cpp, kernel_avx2_photon_free.cpp;
 * kernel/photon_caustics_features.h), declared for the host's table of kernel functions
 * (CPUKernels, device/cpu/kernel.cpp). That copy has no integrator_photon_trace. */

#pragma once

#include "kernel/device/cpu/kernel.h"

CCL_NAMESPACE_BEGIN

#define KERNEL_ARCH cpu_photon_free
#include "kernel/device/cpu/kernel_arch.h"

#define KERNEL_ARCH cpu_avx2_photon_free
#include "kernel/device/cpu/kernel_arch.h"

CCL_NAMESPACE_END
