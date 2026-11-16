/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* The caustic photon pass's OptiX module (kernel_photon.cu) with Guiding: the same file compiled
 * with the guided emission, the path's word and the gather's credit (__PHOTON_GUIDE__,
 * kernel/photon_caustics_features.h). It is loaded instead of the photon module when the scene has
 * Guiding on (KERNEL_FEATURE_PHOTON_CAUSTICS_GUIDE, OptiXDevice::photon_module_use()).
 *
 * A module of its own because the photon trace is one ray generation program: with the guiding
 * code compiled into it, a render with Guiding off traced 0.27 ms a pass of 1M paths slower than
 * the module without that code, on paths that never ran it (ring 3.8% of the whole render, pane
 * 1.7%, the pool 1.6%; M3.7.T3 run 10). Guiding is off by default, so the default trace is the
 * module without it. */

#define __KERNEL_OPTIX_PHOTON_GUIDE__

#include "kernel/device/optix/kernel_photon.cu"
