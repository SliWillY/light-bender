/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* Light Bender (D63), M3.11.T1: the CPU kernel with the direct caustic's classes, for every render
 * whose photon pass sums the direct share for its pass or runs the classes' test filter
 * (PathTraceWorkCPU::kernels()). It is kernel.cpp compiled again with
 * __KERNEL_CPU_PHOTON_CLASSES__, under which __PHOTON_CLASSES__ and __PHOTON_CLASS_RULE__ hold
 * (kernel/photon_caustics_features.h): the default copy compiles the photon pass without that code,
 * so a render without the direct pass is rounded as before the classes. OSL's closures have no
 * classes' code: this copy calls the default copy's osl_eval_nodes. */

#define __KERNEL_CPU_PHOTON_CLASSES__

#include "kernel/device/cpu/kernel.cpp"
