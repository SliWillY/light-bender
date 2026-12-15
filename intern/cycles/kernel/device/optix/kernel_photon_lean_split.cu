/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* M3.13.T3-D: include Guiding even on passes that have no tables. */
#define __PHOTON_SPLIT__
#define __KERNEL_OPTIX_PHOTON_GUIDE__

#include "kernel/device/optix/kernel_photon_lean.cu"
