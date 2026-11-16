/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* The lean photon trace (kernel_photon_lean.cu) with Guiding: loaded instead of it when the scene
 * has Guiding on (kernel_photon_guide.cu has the why). */

#define __KERNEL_OPTIX_PHOTON_GUIDE__

#include "kernel/device/optix/kernel_photon_lean.cu"
