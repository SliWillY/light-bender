/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* Data shared between the host and the CPU kernel for the caustic photon pass.
 *
 * Each sample pass traces photons from the lights, stores them at surfaces that can be gathered
 * from (see photon_caustics.h), and builds a hash grid over them on the host. The camera paths of
 * that pass gather from the grid at their first diffuse vertex. */

#pragma once

#include "util/hash.h"
#include "util/math.h"
#include "util/types.h"

CCL_NAMESPACE_BEGIN

/* A stored photon. */
struct KernelPhoton {
  /* Position on the surface. */
  packed_float3 P;
  /* Geometric normal, facing the side the photon arrived from. */
  packed_float3 N;
  /* Direction toward where the photon came from. */
  packed_float3 wi;
  /* Flux carried by the part of the photon path that the caustics cut removes from camera
   * paths, already divided by the number of photon paths emitted in the pass. */
  packed_float3 power;
};

/* Hash grid over the photons of one pass, read by the gather. */
struct KernelPhotonMap {
  /* Photons sorted by grid slot. */
  const KernelPhoton *photons = nullptr;
  /* Photons of slot i are photons[cell_start[i]] .. photons[cell_start[i + 1] - 1]. */
  const uint *cell_start = nullptr;
  uint num_photons = 0;
  /* Number of slots minus one, the number of slots being a power of two. */
  uint table_mask = 0;
  /* One over the cell size. The cell size is twice the gather radius, so a gather visits at most
   * two cells per axis. */
  float cell_size_inv = 0.0f;
  float radius_sq = 0.0f;
  /* 1 / (pi r^2): the disk kernel normalization. */
  float inv_kernel_area = 0.0f;
};

/* What the photon tracing kernel needs to emit the photons of one pass. */
struct KernelPhotonEmit {
  /* Lights to emit from, chosen with probability proportional to an estimate of their power. */
  const int *light_ids = nullptr;
  /* num_lights + 1 entries, from 0 to 1. */
  const float *light_cdf = nullptr;
  int num_lights = 0;
  /* Pass number, starting at 1. */
  uint pass = 0;
  /* Seed for the random numbers of this pass. */
  uint seed = 0;
  /* 1 / number of photon paths emitted in this pass. */
  float inv_num_paths = 0.0f;
};

ccl_device_inline int3 photon_grid_cell(const float3 P, const float cell_size_inv)
{
  return make_int3(int(floorf(P.x * cell_size_inv)),
                   int(floorf(P.y * cell_size_inv)),
                   int(floorf(P.z * cell_size_inv)));
}

ccl_device_inline uint photon_grid_slot(const int3 cell, const uint table_mask)
{
  return hash_uint3(uint(cell.x), uint(cell.y), uint(cell.z)) & table_mask;
}

CCL_NAMESPACE_END
