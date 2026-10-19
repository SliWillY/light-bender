/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* The caustic photon pass's Volume Caustics on OptiX, in a module of its own: the beam estimate's
 * search for the volume photons near a camera segment, as a ray through an acceleration structure
 * over them (photon_beam_trace() in photon_caustics.h), and the camera paths' volume shading with
 * it. Loaded only with KERNEL_FEATURE_PHOTON_CAUSTICS_VOLUME, which also routes
 * DEVICE_KERNEL_INTEGRATOR_SHADE_VOLUME here (OptiXDeviceQueue::enqueue()): camera paths' volume
 * shading must have the photon pass then, for its gathers and the cut after a volume scatter
 * (PATH_RAY_VOLUME_CAUSTICS).
 *
 * The volume photons of a pass are custom primitives (PhotonCausticsGPU::build_volume_accel()):
 * clusters of up to volume_cluster_size records in Morton order, each primitive's box the
 * records' positions grown by the gather radius, in chunks of volume_chunk_clusters clusters, one
 * GAS each, one instance AS over them. The intersection program reports every cluster whose box
 * the ray's box test passes, at the ray's tmin; the any-hit program sums the cluster's photons
 * within the radius of the segment (photon_beam_cluster()) and ignores the hit, so traversal goes
 * on. The GASes are built with OPTIX_GEOMETRY_FLAG_REQUIRE_SINGLE_ANYHIT_CALL, so the any-hit
 * program runs exactly once for each primitive the ray reaches, however often OptiX runs the
 * intersection program for it; each photon is in one cluster of one chunk, so it counts exactly
 * once, in whatever order the clusters come. photon_beam_check checks this against a brute-force
 * count (CYCLES_PHOTON_BEAM_CHECK, PhotonCausticsGPU::check_volume_accel()). */

#define __KERNEL_OPTIX_PHOTON__
#define __KERNEL_OPTIX_PHOTON_VOLUME__

#include "kernel/device/optix/compat.h"

/* The inlining policy of the photon module (kernel_photon.cu): that of the CUDA kernels, which do
 * stock's volume shading on the OptiX device without the photon pass. */
#undef ccl_device
#undef ccl_device_inline
#undef ccl_device_forceinline
#undef ccl_device_inline_method
#define ccl_device static __device__ __inline__
#define ccl_device_inline static __device__ __inline__
#define ccl_device_forceinline static __device__ __forceinline__
#define ccl_device_inline_method __device__ __inline__

#include "kernel/device/optix/globals.h"

#include "kernel/device/gpu/image.h" /* Texture lookup uses normal CUDA intrinsics. */

#include "kernel/integrator/photon_trace.h"
#include "kernel/integrator/shade_volume.h"

/* Volume shading of camera paths with the photon pass: integrator_shade_volume() with the beam
 * estimate and the cut after a volume scatter. */
extern "C" __global__ void __raygen__kernel_optix_integrator_shade_volume_photon()
{
  if (kernel_params.render_buffer == nullptr) {
    /* The launch without work that commits this pipeline's stack before the integrator states
     * are allocated (PhotonCausticsGPU::reserve_launch_memory()). */
    return;
  }
  const int global_index = optixGetLaunchIndex().x;
  const int path_index = (kernel_params.path_index_array) ?
                             kernel_params.path_index_array[global_index] :
                             global_index;
  integrator_shade_volume(nullptr, path_index, kernel_params.render_buffer);
}

/* The beam estimate's exactly-once check (KernelPhotonBeamCheck): segment i traced through the
 * map's volume photons, whole or (odd i) in consecutive pieces, counting them and summing two
 * hashes of their indices into results[3 i] onward, to compare with photon_beam_check_brute's
 * count of every photon against the whole segment. The check's data come through the path index
 * and render buffer launch parameters. */
extern "C" __global__ void __raygen__kernel_optix_photon_beam_check()
{
  const ccl_global KernelPhotonBeamCheck *check = (const ccl_global KernelPhotonBeamCheck *)
                                                      kernel_params.path_index_array;
  if (check == nullptr) {
    return;
  }
  const uint i = optixGetLaunchIndex().x;
  if (i >= check->num_segments) {
    return;
  }
  const float4 a = check->segments[2 * i];
  const float4 b = check->segments[2 * i + 1];
  PhotonBeamQuery q;
  photon_beam_query_init(&q, check->map);
  q.check = true;
  photon_beam_ray_init(
      &q.ray, make_float3(a.x, a.y, a.z), make_float3(b.x, b.y, b.z), a.w, b.w, false, a.w);
  if (!(i & 1) || check->bounds == nullptr) {
    photon_beam_trace(check->map, &q, a.w, b.w);
  }
  else {
    /* In consecutive pieces [lo, hi), the last one closed, as a heterogeneous segment's walk
     * traces its chunks (integrate_volume_photon_gather_heterogeneous()): cut at the t of up to
     * two photons that count and at even steps, in ascending order. */
    float cuts[PHOTON_BEAM_CHECK_PIECES + 1];
    int num_cuts = 0;
    for (int j = 0; j < 2; j++) {
      const uint64_t bound = check->bounds[2 * i + j];
      if (bound != ~uint64_t(0)) {
        cuts[num_cuts++] = __uint_as_float(uint(bound & 0xffffffffu));
      }
    }
    for (int j = 1; j < PHOTON_BEAM_CHECK_PIECES; j++) {
      cuts[num_cuts++] = a.w + (b.w - a.w) * (float(j) / float(PHOTON_BEAM_CHECK_PIECES));
    }
    for (int j = 1; j < num_cuts; j++) {
      const float cut = cuts[j];
      int m = j;
      for (; m > 0 && cuts[m - 1] > cut; m--) {
        cuts[m] = cuts[m - 1];
      }
      cuts[m] = cut;
    }
    float lo = a.w;
    for (int j = 0; j <= num_cuts; j++) {
      const float hi = (j < num_cuts) ? fmaxf(cuts[j], lo) : b.w;
      photon_beam_ray_piece(&q.ray, lo, hi, j < num_cuts);
      photon_beam_trace(check->map, &q, lo, hi);
      lo = hi;
    }
  }
  ccl_global uint64_t *results = (ccl_global uint64_t *)kernel_params.render_buffer;
  results[3 * i + 0] = q.check_count;
  results[3 * i + 1] = q.check_hash[0];
  results[3 * i + 2] = q.check_hash[1];
}

/* Every cluster whose box the ray reaches: one hit at tmin, so that the any-hit program runs. */
extern "C" __global__ void __intersection__kernel_optix_photon_beam()
{
  optixReportIntersection(optixGetRayTmin(), 0);
}

/* The cluster's photons near the segment into the query, which the payload points to; the hit is
 * ignored, so traversal goes on to every other cluster the ray reaches. */
extern "C" __global__ void __anyhit__kernel_optix_photon_beam()
{
  ccl_private PhotonBeamQuery *q = pointer_unpack_from_uint<PhotonBeamQuery>(optixGetPayload_0(),
                                                                             optixGetPayload_1());
  photon_beam_cluster(nullptr, q, optixGetInstanceId(), optixGetPrimitiveIndex());
  optixIgnoreIntersection();
}
