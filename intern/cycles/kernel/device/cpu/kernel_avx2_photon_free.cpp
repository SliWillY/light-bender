/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* Light Bender (M3.6.T3, decision D94 A): the CPU kernel without the caustic photon pass, for every
 * render whose photon pass is off. It is kernel_avx2.cpp compiled again with __KERNEL_PHOTON_FREE__, under which
 * every photon hunk in a stock kernel file is preprocessed away (kernel/photon_caustics_features.h),
 * so stock's functions are stock's text and "photons off = stock" doesn't depend on how the
 * compiler rounds around a hunk. Nothing but these defines and the include belongs here
 * (checkpoint0/suite/tools/check_stock_text.py checks it). */

#define __KERNEL_PHOTON_FREE__
/* OSL's shader evaluation is compiled twice as well (kernel/osl/closures_photon_free.cpp): this
 * copy calls that one. */
#define osl_eval_nodes osl_eval_nodes_photon_free
#define osl_eval_camera osl_eval_camera_photon_free

#include "kernel/device/cpu/kernel_avx2.cpp"
