/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* M3.13.T3-D (D130): the CPU kernel with the one-class split of caustic photons, whose photon trace
 * alone runs, and only with CYCLES_PHOTON_SPLIT on (PathTraceWorkCPU::trace_photons_split()). It
 * is kernel.cpp compiled again with __KERNEL_CPU_PHOTON_SPLIT__, under which __PHOTON_SPLIT__
 * holds, and with __KERNEL_CPU_PHOTON_CLASSES__, so that its records carry the direct caustic's
 * classes for either Denoise Direct Caustics setting (kernel/photon_caustics_features.h): every
 * other copy compiles the trace without the split's code, so photons with the split off are
 * rounded as before it. */

#define __KERNEL_CPU_PHOTON_SPLIT__
#define __KERNEL_CPU_PHOTON_CLASSES__

#include "kernel/device/cpu/kernel.cpp"
