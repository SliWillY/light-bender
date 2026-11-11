/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* Light Bender (M3.6.T3, decision D94 A): the CPU kernel without the caustic photon pass, for every
 * render whose photon pass is off. It is OSL's closures.cpp compiled again with __KERNEL_PHOTON_FREE__, under which
 * every photon hunk in a stock kernel file is preprocessed away (kernel/photon_caustics_features.h),
 * so stock's functions are stock's text and "photons off = stock" doesn't depend on how the
 * compiler rounds around a hunk. Nothing but these defines and the include belongs here
 * (checkpoint0/suite/tools/check_stock_text.py checks it). */

#define __KERNEL_PHOTON_FREE__
/* The functions with external linkage get names of their own, so the linker can't take one copy
 * for the other. */
#define osl_eval_nodes osl_eval_nodes_photon_free
#define osl_eval_nodes_surface osl_eval_nodes_surface_photon_free
#define osl_eval_nodes_volume osl_eval_nodes_volume_photon_free
#define osl_eval_nodes_displacement osl_eval_nodes_displacement_photon_free
#define osl_eval_camera osl_eval_camera_photon_free

#include "kernel/osl/closures.cpp"
