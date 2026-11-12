/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* Time slabs of the caustic photon pass, the camera's side (M3.6.T3 item 7, decision D94 D):
 * included by kernel/integrator/init_from_camera.h where the photon pass is compiled
 * (__PHOTON_CAUSTICS__: the CPU's photon copy and the CUDA photon binary's camera kernel). The
 * slabs themselves: photon_time_slab_of_index() in photon_caustics_types.h. */

#pragma once

#include "kernel/integrator/photon_caustics_types.h"

CCL_NAMESPACE_BEGIN

/* The shutter's random number of the camera sample `sample`: inside the slab of the photon map
 * its gathers will read (on the CPU the pass's map, on the GPU the map of the sample in the render
 * call's table, as photon_kernel_map()), or `rand` itself without slabs or without a map. Out of
 * line on the CPU, as ccl_photon_outline: the camera sample's own code keeps its size, so renders
 * without slabs keep their bits. */
#ifdef __KERNEL_GPU__
ccl_device_inline
#else
static ccl_never_inline
#endif
    float
    photon_camera_time_rand(KernelGlobals kg, const uint sample, const float rand)
{
  (void)sample;
  const ccl_global KernelPhotonMap *map = photon_kernel_map_of_sample(kg, sample);
  if (map == nullptr || !(map->time_slab_width > 0.0f)) {
    return rand;
  }
  return photon_time_slab_rand(map->time_slab_start, map->time_slab_width, rand);
}

CCL_NAMESPACE_END
