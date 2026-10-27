/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* CUDA kernels of the caustic photon pass on the GPU, in a binary of their own
 * (kernel_photon_sm_XX.cubin), loaded only with KERNEL_FEATURE_PHOTON_CAUSTICS: putting the photon
 * trace's output in path order and building the hash grid over it (photon_caustics_gpu.cpp), and
 * the surface shading of camera paths with the photon gather. The photon trace itself runs in
 * OptiX's photon module (kernel/device/optix/kernel_photon.cu), as does shading with shader
 * ray-tracing nodes.
 *
 * The photon output and the grid are integer work on photon records, so the result doesn't depend
 * on thread timing: counts are integer atomics, the sort is a stable LSD radix sort, scans are
 * exact. */

#ifdef __CUDA_ARCH__

/* Only this binary has the photon pass among the CUDA kernels (kernel/features.h). */
#  define __KERNEL_CUDA_PHOTON__

#  include "kernel/device/cuda/compat.h"
#  include "kernel/device/cuda/config.h"
#  include "kernel/device/cuda/globals.h"

#  include "kernel/device/gpu/image.h" /* Texture lookup uses normal CUDA intrinsics. */

#  include "kernel/integrator/photon_caustics_types.h"

/* The photon maps of the render call's samples, for the gather (photon_kernel_map()). Set by the
 * host with the launch parameters of OptiX's photon module (OptiXDevice::const_copy_to()), as is
 * this binary's copy of kernel_params, which mirrors the main binary's
 * (CUDADevice::const_copy_to()). */
__constant__ const KernelPhotonMapsGPU *kernel_photon_maps;

#  include "kernel/tables.h"

#  include "kernel/integrator/state.h"
#  include "kernel/integrator/state_flow.h"
#  include "kernel/integrator/state_util.h"

#  include "kernel/integrator/shade_surface.h"

/* --------------------------------------------------------------------------------------------
 * The surface gather of the CUDA photon kernels. integrate_surface_photon_gather() hands every
 * gathering camera vertex to photon_gather_cuda():
 *
 * - A vertex whose 2x2x2 cells lie in blocks without surface photons (the grid's occupancy bits,
 *   photon_grid_occupancy) gathers nothing: most pixels far from caustics stop there, after one
 *   load of an often shared word instead of the eight slot lookups of the walk.
 * - A Lambertian receiver (every BSDF closure a Diffuse BSDF of roughness 0, all with one normal
 *   N; no shadow-terminator offset) without light passes or light groups: each of its closures
 *   evaluates to max(dot(N, wo), 0) / pi with that pdf, so photon_gather()'s one-sample MIS ratio
 *   pdf_diffuse / pdf_all is 1 where the photon arrived above Ng and 0 below it, and the sum is
 *   W / pi * sum(power * cos(N) / cos(Ng)) with W the closures' weights: the same up to float
 *   order, with no closure evaluated per photon. Where N differs from the smoothed normal sd->N (a
 *   bump, or only the rounding of a normalised normal: a quarter of the bottle room's pixels in
 *   M3.T8F), each term also takes bsdf_eval()'s bump shadowing term (photon_fast_bump_term()).
 *   A query whose cells hold more than gather_coop_min records is deferred to the end of the
 *   kernel (photon_gather_deferred_finish()), where the warp is converged and gathers it together,
 *   consecutive records in consecutive lanes (coalesced loads, and one heavy pixel no longer holds
 *   31 lanes idle); the others are gathered at once by their own thread.
 * - Other receivers gather in place with photon_gather().
 *
 * Both ways a query's sum is formed the same way (photon_fast_lane_partial()): record r of the
 * query (its cells' records in slot order) goes to partial r mod 32, each partial is a compensated
 * sum in record order, and the 32 partials are added by a fixed pairwise tree. A thread forms the
 * tree with a stack (PhotonPairwiseSum), the warp by a butterfly of shuffles, which adds the same
 * pairs: so the bits don't depend on which warp a pixel's path lands in (the shading queue's order
 * varies from run to run), and the image stays the same from run to run. */

/* A vertex's deferred Lambertian gather, in the kernel's per-thread slot (the kernel passes its
 * address as the kernel globals, which no GPU code reads: kernel/device/cuda/globals.h). */
struct PhotonGatherDeferred {
  int pending;
  int camera_above;
  float3 P;
  float3 Ng;
  float3 N;
  /* The smoothed normal sd->N where the closures' N differs from it, and PhotonFastQuery::bump. */
  float3 Ns;
  int bump;
  float half_thickness;
  /* The query's radius terms (photon_gather_kernel(): the map's, or its own with Radius per
   * Pixel). */
  float radius_sq;
  float inv_kernel_area;
  /* The closures' weights W, and the path's throughput. */
  Spectrum weight;
  Spectrum throughput;
  const ccl_global KernelPhotonMap *map;
  ccl_global float *buffer;
  uint32_t path_flag;
  uint32_t visibility;
  int sample;
  int pixel_index;
  PhotonGatherBounces camera;
  /* The random number of the query's subset (photon_gather_subset()), if its cells hold more than
   * the map's gather_cap records. */
  float subset_rand;
};

/* The slot travels as the KernelGlobals pointer from integrator_shade_surface_photon() through the
 * surface shading to photon_gather_cuda(), the only two places that convert it. This binary's GPU
 * code never reads through KernelGlobals otherwise (kernel_data and the photon maps are constants),
 * which kernel/device/cuda/globals.h notes for code added later. */
ccl_device_forceinline KernelGlobals photon_gather_deferred_globals(ccl_private PhotonGatherDeferred *d)
{
  return (KernelGlobals)d;
}

ccl_device_forceinline ccl_private PhotonGatherDeferred *photon_gather_deferred_slot(KernelGlobals kg)
{
  return (ccl_private PhotonGatherDeferred *)kg;
}

/* A Lambertian query as the photon terms read it, with its cells' record ranges (the slots of
 * photon_gather()'s walk in its order, a slot seen before empty). */
struct PhotonFastQuery {
  float3 P;
  float3 Ng;
  /* The closures' normal; where it differs from the smoothed normal Ns (bump, or rounding),
   * bsdf_eval() weights each photon by bump_shadowing_term(): bump 1, or 2 with Bump Map
   * Correction (0: N is Ns). */
  float3 N;
  float3 Ns;
  int bump;
  float half_thickness;
  float radius_sq;
  int camera_above;
  const ccl_global KernelPhotonMap *map;
  PhotonGatherBounces camera;
  uint begin[8];
  uint end[8];
  /* The records visited (photon_gather_subset()): every stride-th from offset. */
  uint stride;
  uint offset;
  /* Noise Threshold with photons (PhotonGatherRing, M3.GF): the cells' box, whose records outside
   * the disk form the ring, and what turns a ring record's term into its s (the path's throughput
   * times the closures' weights). Set only for the ring's instantiations. */
  float3 box_min;
  float3 box_max;
  float3 ring_scale;
};

/* Whether any block of 8^3 cells that the gather around P visits holds a surface photon. */
ccl_device_forceinline bool photon_grid_occupied(const ccl_global KernelPhotonMap *map,
                                                 const float3 P)
{
  const int3 lo = photon_grid_gather_corner(P, map->cell_size_inv);
  const int3 b0 = photon_grid_block(lo);
  const int3 b1 = photon_grid_block(make_int3(lo.x + 1, lo.y + 1, lo.z + 1));
  for (int z = b0.z; z <= b1.z; z++) {
    for (int y = b0.y; y <= b1.y; y++) {
      for (int x = b0.x; x <= b1.x; x++) {
        if (map->cell_start[photon_grid_slot(make_int3(x, y, z), map->table_mask)] &
            PHOTON_GRID_OCCUPIED)
        {
          return true;
        }
      }
    }
  }
  return false;
}

/* Whether the receiver's BSDF closures are all Lambertian with one normal (see above), their
 * weights and that normal. */
ccl_device_forceinline bool photon_gather_lambertian(KernelGlobals kg,
                                                     const ccl_private ShaderData *sd,
                                                     ccl_private Spectrum *r_weight,
                                                     ccl_private float3 *r_N)
{
  if (sd->type & PRIMITIVE_CURVE) {
    /* photon_closure_can_sample() tests curves against the closure's normal. */
    return false;
  }
  Spectrum weight = zero_spectrum();
  float sample_weight = 0.0f;
  bool first = true;
  float3 N = sd->N;
  for (int i = 0; i < sd->num_closure; i++) {
    const ccl_private ShaderClosure *sc = &sd->closure[i];
    if (!CLOSURE_IS_BSDF(sc->type)) {
      continue;
    }
    if (sc->type != CLOSURE_BSDF_DIFFUSE_ID || (!first && !isequal(sc->N, N))) {
      return false;
    }
    N = sc->N;
    first = false;
    weight += sc->weight;
    sample_weight += sc->sample_weight;
  }
  /* With no sample weight photon_gather()'s pdf_all is 0 and it adds nothing. */
  if (!(sample_weight > 0.0f) ||
      kernel_data_fetch(objects, sd->object).shadow_terminator_shading_offset > 1.0f)
  {
    return false;
  }
  *r_weight = weight;
  *r_N = N;
  return true;
}

/* bump_shadowing_term() (kernel/closure/bsdf.h) of a diffuse closure with normal N at a vertex
 * with the smoothed normal Ns, for the direction wo as bsdf_eval() asks for it: the same
 * operations, from the query's copies of the normals. */
ccl_device_forceinline float photon_fast_bump_term(const float3 Ns,
                                                   const float3 N,
                                                   const bool use_correction,
                                                   const float3 wo)
{
  const float cosNsI = dot(Ns, wo);
  const float cosNsN = dot(Ns, N);
  const float cosNI = dot(N, wo);
  if (cosNsI * cosNsN * cosNI < 0.0f) {
    return 0.0f;
  }
  if (!use_correction) {
    return 1.0f;
  }
  const float cos_i = fabsf(cosNsI);
  const float cos_d = fabsf(cosNsN);
  if (cos_d >= 1.0f || cos_i >= 1.0f) {
    return 1.0f;
  }
  if (cos_i < 1e-6f) {
    return 0.0f;
  }
  const float tan2_d = 1.0f / sqr(cos_d) - 1.0f;
  const float bump_alpha2 = saturatef(0.125f * tan2_d);
  return bsdf_G<MicrofacetType::GGX>(bump_alpha2, cos_i);
}

/* The query's normals: the closures' N from photon_gather_lambertian(), the smoothed sd->N. */
ccl_device_forceinline void photon_fast_query_normals(ccl_private PhotonFastQuery *q,
                                                      const ccl_private ShaderData *sd,
                                                      const float3 N)
{
  q->N = N;
  q->Ns = sd->N;
  q->bump = isequal(N, sd->N) ? 0 : ((sd->shader_flag & SD_USE_BUMP_MAP_CORRECTION) ? 2 : 1);
}

/* The record ranges of the gather's cells around q->P, in photon_gather()'s order, a slot seen
 * before left empty. Returns the number of records. */
ccl_device_forceinline uint photon_fast_query_ranges(ccl_private PhotonFastQuery *q)
{
  const ccl_global KernelPhotonMap *map = q->map;
  const int3 lo = photon_grid_gather_corner(q->P, map->cell_size_inv);
  uint slots[8];
  uint total = 0;
#  pragma unroll
  for (int i = 0; i < 8; i++) {
    const uint slot = photon_grid_slot(
        make_int3(lo.x + (i & 1), lo.y + ((i >> 1) & 1), lo.z + (i >> 2)), map->table_mask);
    bool seen = false;
#  pragma unroll
    for (int j = 0; j < i; j++) {
      seen |= (slots[j] == slot);
    }
    slots[i] = slot;
    q->begin[i] = seen ? 0u : (map->cell_start[slot] & PHOTON_GRID_START_MASK);
    q->end[i] = seen ? 0u : (map->cell_start[slot + 1] & PHOTON_GRID_START_MASK);
    total += q->end[i] - q->begin[i];
  }
  return total;
}

/* A photon's term in a Lambertian query's sum: photon_gather()'s tests, then power * cos(N) /
 * (pi cos(Ng)). The last products are __fmul_rn, which the compiler never fuses into the sums
 * after them, so a term has the same bits wherever it is summed. */
ccl_device_forceinline float3 photon_fast_term(const ccl_private PhotonFastQuery *q,
                                               const ccl_private KernelPhotonGPU &photon)
{
  const float3 d = photon_record_P(photon) - q->P;
  const float dist_sq = dot(d, d);
  if (dist_sq > q->radius_sq) {
    return zero_float3();
  }
  const float3 photon_N = photon_record_N(photon);
  const float cos_n = dot(photon_N, q->Ng);
  if (fabsf(cos_n) < 0.9f) {
    return zero_float3();
  }
  const float3 photon_N_aligned = (cos_n < 0.0f) ? -photon_N : photon_N;
  const float max_plane_distance = q->half_thickness +
                                   sqrtf(dist_sq * len_squared(photon_N_aligned - q->Ng));
  if (fabsf(dot(d, q->Ng)) > max_plane_distance) {
    return zero_float3();
  }
  const float3 wo = photon_record_wi(photon);
  const float cos_NgO = dot(q->Ng, wo);
  /* Only photons above Ng: below it the diffuse samplers reject the direction (pdf_diffuse 0). */
  if (!(cos_NgO > 1e-4f)) {
    return zero_float3();
  }
  if (!photon_gather_bounces_allow(nullptr,
                                   q->map,
                                   &q->camera,
                                   photon_record_meta(photon),
                                   q->camera_above ? PHOTON_RECEIVER_REFLECT :
                                                     PHOTON_RECEIVER_TRANSMIT))
  {
    return zero_float3();
  }
  float cos_term = fmaxf(dot(q->N, wo), 0.0f) * M_1_PI_F;
  if (q->bump != 0) {
    const float bump_shadowing = photon_fast_bump_term(q->Ns, q->N, q->bump == 2, wo);
    if (bump_shadowing == 0.0f) {
      return zero_float3();
    }
    cos_term *= bump_shadowing;
  }
  const float ratio = cos_term / cos_NgO;
  const float3 power = photon_record_power(photon);
  return make_float3(
      __fmul_rn(power.x, ratio), __fmul_rn(power.y, ratio), __fmul_rn(power.z, ratio));
}

/* A ring record's s (PhotonGatherRing): a record of the cells' box outside the disk that passes
 * the disk's other tests, with its term as photon_fast_term() forms it; 0 for other records. */
ccl_device_forceinline float photon_fast_ring_term(const ccl_private PhotonFastQuery *q,
                                                   const ccl_private KernelPhotonGPU &photon)
{
  const float3 p = photon_record_P(photon);
  const float3 d = p - q->P;
  const float dist_sq = dot(d, d);
  if (dist_sq <= q->radius_sq || !(p.x >= q->box_min.x && p.y >= q->box_min.y &&
                                   p.z >= q->box_min.z && p.x < q->box_max.x &&
                                   p.y < q->box_max.y && p.z < q->box_max.z))
  {
    return 0.0f;
  }
  const float3 photon_N = photon_record_N(photon);
  const float cos_n = dot(photon_N, q->Ng);
  if (fabsf(cos_n) < 0.9f) {
    return 0.0f;
  }
  const float3 photon_N_aligned = (cos_n < 0.0f) ? -photon_N : photon_N;
  const float max_plane_distance = q->half_thickness +
                                   sqrtf(dist_sq * len_squared(photon_N_aligned - q->Ng));
  if (fabsf(dot(d, q->Ng)) > max_plane_distance) {
    return 0.0f;
  }
  const float3 wo = photon_record_wi(photon);
  const float cos_NgO = dot(q->Ng, wo);
  if (!(cos_NgO > 1e-4f)) {
    return 0.0f;
  }
  if (!photon_gather_bounces_allow(nullptr,
                                   q->map,
                                   &q->camera,
                                   photon_record_meta(photon),
                                   q->camera_above ? PHOTON_RECEIVER_REFLECT :
                                                     PHOTON_RECEIVER_TRANSMIT))
  {
    return 0.0f;
  }
  float cos_term = fmaxf(dot(q->N, wo), 0.0f) * M_1_PI_F;
  if (q->bump != 0) {
    cos_term *= photon_fast_bump_term(q->Ns, q->N, q->bump == 2, wo);
  }
  return dot(q->ring_scale, photon_record_power(photon)) * (cos_term / cos_NgO);
}

/* Partial j of the query's sum: the compensated sum, in record order, of its visited records i
 * (counted among the visited ones: record r = offset + stride i of its cells' records in slot
 * order) with i mod 32 = j. Without a subset (stride 1) every record r with r mod 32 = j. With
 * use_ring also the ring's sums of s and s^2 of those records, in r_ring (x, y), summed in the
 * same order. */
template<bool use_ring = false>
ccl_device_forceinline float3 photon_fast_lane_partial(const ccl_private PhotonFastQuery *q,
                                                       const uint j,
                                                       ccl_private float3 *r_ring = nullptr)
{
  PhotonGatherSum sum;
  photon_gather_sum_init(&sum);
  float ring_sum = 0.0f;
  float ring_sum_sq = 0.0f;
  const uint step = 32u * q->stride;
  const uint first = q->offset + q->stride * j;
  uint base = 0;
#  pragma unroll
  for (int s = 0; s < 8; s++) {
    const uint end = q->end[s];
    const uint len = end - q->begin[s];
    const uint skip = (q->stride == 1u) ? ((j - base) & 31u) :
                                          photon_gather_subset_first(base, first, step, len);
    for (uint k = q->begin[s] + skip; k < end; k += step) {
      const KernelPhotonGPU photon = q->map->gpu_photons[k];
      photon_gather_sum_add(&sum, photon_fast_term(q, photon));
      if (use_ring) {
        const float ring_s = photon_fast_ring_term(q, photon);
        ring_sum += ring_s;
        ring_sum_sq += ring_s * ring_s;
      }
    }
    base += len;
  }
  if (use_ring) {
    *r_ring = make_float3(ring_sum, ring_sum_sq, 0.0f);
  }
  return photon_gather_sum_get(&sum);
}

/* The pairwise tree over positions 0..31 formed by one thread: position p completes the subtrees
 * of p's trailing ones. */
struct PhotonPairwiseSum {
  float3 level[5];
  float3 root;
};

ccl_device_forceinline void photon_pairwise_push(ccl_private PhotonPairwiseSum *t,
                                                 const uint p,
                                                 float3 v)
{
  if (p & 1u) {
    v = t->level[0] + v;
    if (p & 2u) {
      v = t->level[1] + v;
      if (p & 4u) {
        v = t->level[2] + v;
        if (p & 8u) {
          v = t->level[3] + v;
          if (p & 16u) {
            t->root = t->level[4] + v;
            return;
          }
          t->level[4] = v;
          return;
        }
        t->level[3] = v;
        return;
      }
      t->level[2] = v;
      return;
    }
    t->level[1] = v;
    return;
  }
  t->level[0] = v;
}

/* The tree's sum with positions m..31 zero (m <= 32). */
ccl_device_forceinline float3 photon_pairwise_finish(const ccl_private PhotonPairwiseSum *t,
                                                     const uint m)
{
  if (m >= 32u) {
    return t->root;
  }
  float3 sum = zero_float3();
  bool any = false;
#  pragma unroll
  for (int l = 0; l < 5; l++) {
    if (m & (1u << l)) {
      sum = any ? t->level[l] + sum : t->level[l];
      any = true;
    }
  }
  return sum;
}

/* The same tree over the warp's 32 lanes (lane j holding position j), in every lane. */
ccl_device_forceinline float3 photon_warp_pairwise_sum(float3 v)
{
#  pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    v.x += __shfl_xor_sync(0xffffffffu, v.x, o);
    v.y += __shfl_xor_sync(0xffffffffu, v.y, o);
    v.z += __shfl_xor_sync(0xffffffffu, v.z, o);
  }
  return v;
}

/* The query's sum formed by its own thread; with use_ring also the ring's sums (r_ring x, y) by
 * the same tree. */
template<bool use_ring = false>
ccl_device_forceinline float3 photon_fast_sum_thread(const ccl_private PhotonFastQuery *q,
                                                     const uint num_records,
                                                     ccl_private float3 *r_ring = nullptr)
{
  PhotonPairwiseSum tree;
  PhotonPairwiseSum ring_tree;
  if (num_records <= 32u && q->stride == 1u) {
    /* One record per partial: the partial is 0 + its term, as its compensated sum gives it. */
    uint p = 0;
#  pragma unroll
    for (int s = 0; s < 8; s++) {
      for (uint k = q->begin[s]; k < q->end[s]; k++, p++) {
        const KernelPhotonGPU photon = q->map->gpu_photons[k];
        photon_pairwise_push(&tree, p, zero_float3() + photon_fast_term(q, photon));
        if (use_ring) {
          const float ring_s = photon_fast_ring_term(q, photon);
          photon_pairwise_push(&ring_tree, p, make_float3(ring_s, ring_s * ring_s, 0.0f));
        }
      }
    }
    if (use_ring) {
      *r_ring = photon_pairwise_finish(&ring_tree, num_records);
    }
    return photon_pairwise_finish(&tree, num_records);
  }
  for (uint j = 0; j < 32u; j++) {
    float3 ring_partial = zero_float3();
    photon_pairwise_push(&tree, j, photon_fast_lane_partial<use_ring>(q, j, &ring_partial));
    if (use_ring) {
      photon_pairwise_push(&ring_tree, j, ring_partial);
    }
  }
  if (use_ring) {
    *r_ring = ring_tree.root;
  }
  return tree.root;
}

/* PHOTON_GATHER_MODE_FAST: a plain compensated sum in record order (with use_ring the ring's plain
 * sums in r_ring x, y). */
template<bool use_ring = false>
ccl_device_forceinline float3 photon_fast_sum_sequential(const ccl_private PhotonFastQuery *q,
                                                         ccl_private float3 *r_ring = nullptr)
{
  PhotonGatherSum sum;
  photon_gather_sum_init(&sum);
  float ring_sum = 0.0f;
  float ring_sum_sq = 0.0f;
  uint base = 0;
#  pragma unroll
  for (int s = 0; s < 8; s++) {
    const uint len = q->end[s] - q->begin[s];
    for (uint k = q->begin[s] + photon_gather_subset_first(base, q->offset, q->stride, len);
         k < q->end[s];
         k += q->stride)
    {
      const KernelPhotonGPU photon = q->map->gpu_photons[k];
      photon_gather_sum_add(&sum, photon_fast_term(q, photon));
      if (use_ring) {
        const float ring_s = photon_fast_ring_term(q, photon);
        ring_sum += ring_s;
        ring_sum_sq += ring_s * ring_s;
      }
    }
    base += len;
  }
  if (use_ring) {
    *r_ring = make_float3(ring_sum, ring_sum_sq, 0.0f);
  }
  return photon_gather_sum_get(&sum);
}

/* Lane src's query in every lane of the (full) warp. */
ccl_device_forceinline void photon_fast_query_broadcast(const ccl_private PhotonFastQuery *q,
                                                        const int src,
                                                        ccl_private PhotonFastQuery *b)
{
  const uint full = 0xffffffffu;
  b->P = make_float3(__shfl_sync(full, q->P.x, src),
                     __shfl_sync(full, q->P.y, src),
                     __shfl_sync(full, q->P.z, src));
  b->Ng = make_float3(__shfl_sync(full, q->Ng.x, src),
                      __shfl_sync(full, q->Ng.y, src),
                      __shfl_sync(full, q->Ng.z, src));
  b->N = make_float3(__shfl_sync(full, q->N.x, src),
                     __shfl_sync(full, q->N.y, src),
                     __shfl_sync(full, q->N.z, src));
  b->bump = __shfl_sync(full, q->bump, src);
  if (b->bump != 0) {
    /* Uniform over the warp: every lane takes the source's bump. */
    b->Ns = make_float3(__shfl_sync(full, q->Ns.x, src),
                        __shfl_sync(full, q->Ns.y, src),
                        __shfl_sync(full, q->Ns.z, src));
  }
  else {
    b->Ns = b->N;
  }
  b->half_thickness = __shfl_sync(full, q->half_thickness, src);
  b->radius_sq = __shfl_sync(full, q->radius_sq, src);
  b->camera_above = __shfl_sync(full, q->camera_above, src);
  const uint64_t map_bits = uint64_t(q->map);
  const uint lo = __shfl_sync(full, uint(map_bits & 0xffffffffu), src);
  const uint hi = __shfl_sync(full, uint(map_bits >> 32), src);
  b->map = (const ccl_global KernelPhotonMap *)((uint64_t(hi) << 32) | uint64_t(lo));
  b->camera.bounce = __shfl_sync(full, q->camera.bounce, src);
  b->camera.diffuse = __shfl_sync(full, q->camera.diffuse, src);
  b->camera.glossy = __shfl_sync(full, q->camera.glossy, src);
  b->camera.transmission = __shfl_sync(full, q->camera.transmission, src);
  b->camera.transparent = __shfl_sync(full, q->camera.transparent, src);
  b->camera.volume = __shfl_sync(full, q->camera.volume, src);
#  pragma unroll
  for (int s = 0; s < 8; s++) {
    b->begin[s] = __shfl_sync(full, q->begin[s], src);
    b->end[s] = __shfl_sync(full, q->end[s], src);
  }
  b->stride = __shfl_sync(full, q->stride, src);
  b->offset = __shfl_sync(full, q->offset, src);
}

/* The ring's part of lane src's query (photon_fast_query_broadcast()). */
ccl_device_forceinline void photon_fast_query_broadcast_ring(const ccl_private PhotonFastQuery *q,
                                                             const int src,
                                                             ccl_private PhotonFastQuery *b)
{
  const uint full = 0xffffffffu;
  b->box_min = make_float3(__shfl_sync(full, q->box_min.x, src),
                           __shfl_sync(full, q->box_min.y, src),
                           __shfl_sync(full, q->box_min.z, src));
  b->box_max = make_float3(__shfl_sync(full, q->box_max.x, src),
                           __shfl_sync(full, q->box_max.y, src),
                           __shfl_sync(full, q->box_max.z, src));
  b->ring_scale = make_float3(__shfl_sync(full, q->ring_scale.x, src),
                              __shfl_sync(full, q->ring_scale.y, src),
                              __shfl_sync(full, q->ring_scale.z, src));
}

/* The ring of a Lambertian query at P (PhotonGatherRing): its cells' box and its scale. */
ccl_device_forceinline void photon_fast_query_ring(ccl_private PhotonFastQuery *q,
                                                   const Spectrum weight,
                                                   const Spectrum throughput)
{
  PhotonGatherRing ring;
  photon_gather_ring_init(&ring, q->map, q->P);
  q->box_min = ring.box_min;
  q->box_max = ring.box_max;
  q->ring_scale = spectrum_to_rgb(throughput * weight);
}

/* With the ring (PhotonGatherRing): its expectations from the query's ring sums R (x: s, y: s^2,
 * with the subset's stride), and the light written to Combined, summed over RGB. */
ccl_device_forceinline void photon_fast_ring_write(const ccl_global KernelPhotonMap *map,
                                                   const float3 P,
                                                   const float3 Ng,
                                                   const float radius_sq,
                                                   const float3 R,
                                                   const float found,
                                                   ccl_global float *buffer)
{
  PhotonGatherRing ring;
  photon_gather_ring_init(&ring, map, P);
  ring.sum = R.x;
  ring.sum_sq = R.y;
  photon_gather_ring_write(nullptr, map, &ring, P, Ng, radius_sq, found, buffer);
}

/* Write a deferred gather's sum S, as photon_gather_write() writes photon_gather()'s result
 * without light passes and light groups. With `adaptive` (the ring's pass) Combined is written as
 * photon_film_write_combined_adaptive() writes it; returns the light written there, summed over
 * RGB. */
ccl_device_forceinline float photon_fast_write(const ccl_global KernelPhotonMap *map,
                                               const float inv_kernel_area,
                                               const float3 S,
                                               const Spectrum weight,
                                               const Spectrum throughput,
                                               const uint32_t visibility,
                                               const uint32_t path_flag,
                                               const int sample,
                                               const int pixel_index,
                                               ccl_global float *buffer,
                                               const bool adaptive = false)
{
  const Spectrum L = rgb_to_spectrum(S) * weight * inv_kernel_area;
  if (is_zero(L)) {
    return 0.0f;
  }
  /* The photon budget's caustic pixels, as photon_gather_write(). */
  if (map->caustic_pixels != nullptr) {
    map->caustic_pixels[pixel_index] = 1;
  }
  Spectrum contribution = throughput * L;
  if (map->intensity != 1.0f) {
    contribution *= map->intensity;
  }
  contribution = ensure_finite(contribution);
  float found = 0.0f;
  if (adaptive) {
    if (photon_film_write_combined_adaptive(
            nullptr, PathRayVisibility(visibility), path_flag, contribution, buffer))
    {
      found = reduce_add(spectrum_to_rgb(contribution));
    }
  }
  else {
    film_write_combined_pass(
        nullptr, PathRayVisibility(visibility), path_flag, sample, contribution, buffer);
  }
  if (kernel_data.film.pass_caustics != PASS_UNUSED) {
    film_write_pass_spectrum(buffer + kernel_data.film.pass_caustics, contribution);
  }
  return found;
}

/* A deferred gather's sum S, and with use_ring its ring sums R. */
template<bool use_ring = false>
ccl_device_forceinline void photon_gather_deferred_write(const ccl_private PhotonGatherDeferred *d,
                                                         const float3 S,
                                                         const float3 R = zero_float3())
{
  const float found = photon_fast_write(d->map,
                                        d->inv_kernel_area,
                                        S,
                                        d->weight,
                                        d->throughput,
                                        d->visibility,
                                        d->path_flag,
                                        d->sample,
                                        d->pixel_index,
                                        d->buffer,
                                        use_ring);
  if (use_ring) {
    photon_fast_ring_write(d->map, d->P, d->Ng, d->radius_sq, R, found, d->buffer);
  }
}

ccl_device bool photon_gather_cuda(KernelGlobals kg,
                                   ConstIntegratorState state,
                                   ccl_private ShaderData *sd,
                                   const ccl_global KernelPhotonMap *map,
                                   const ccl_private PhotonGatherBounces *camera,
                                   ccl_global float *buffer,
                                   const Spectrum throughput,
                                   const uint32_t path_flag,
                                   const bool use_passes)
{
  const int mode = map->gather_mode;
  if (mode == PHOTON_GATHER_MODE_LEGACY) {
    return false;
  }
  if (mode == PHOTON_GATHER_MODE_SKIP || !photon_grid_occupied(map, sd->P)) {
    return true;
  }
  Spectrum weight;
  float3 lambert_N;
  if (use_passes || mode == PHOTON_GATHER_MODE_EARLY ||
      !photon_gather_lambertian(kg, sd, &weight, &lambert_N))
  {
    return false;
  }
  PhotonFastQuery q;
  q.P = sd->P;
  q.Ng = sd->Ng;
  photon_fast_query_normals(&q, sd, lambert_N);
  /* As photon_gather(), with the gather's own radius under Radius per Pixel (M3.T8-B). */
  const PhotonGatherKernel kern = photon_gather_kernel(map, sd);
  q.half_thickness = kern.half_thickness + 1e-6f * reduce_max(fabs(sd->P));
  q.radius_sq = kern.radius_sq;
  q.camera_above = dot(sd->Ng, sd->wi) > 0.0f;
  q.map = map;
  q.camera = *camera;
  const uint num_records = photon_fast_query_ranges(&q);
  if (num_records == 0u) {
    return true;
  }
  /* A subset of the records if they are too many (photon_gather_subset()). */
  const bool capped = (map->gather_cap > 0u && num_records > map->gather_cap);
  const float subset_rand = capped ? photon_gather_subset_rand(kg, state) : 0.0f;
  const PhotonGatherSubset subset = photon_gather_subset(num_records, map->gather_cap, subset_rand);
  q.stride = subset.stride;
  q.offset = subset.offset;
  if (mode == PHOTON_GATHER_MODE_WARP ||
      (mode == PHOTON_GATHER_MODE_AUTO && num_records > map->gather_coop_min))
  {
    /* For the warp, at the end of the kernel. */
    ccl_private PhotonGatherDeferred *d = photon_gather_deferred_slot(kg);
    d->pending = 1;
    d->camera_above = q.camera_above;
    d->P = q.P;
    d->Ng = q.Ng;
    d->N = q.N;
    d->Ns = q.Ns;
    d->bump = q.bump;
    d->half_thickness = q.half_thickness;
    d->radius_sq = q.radius_sq;
    d->inv_kernel_area = kern.inv_kernel_area;
    d->weight = weight;
    d->throughput = throughput;
    d->map = map;
    d->buffer = buffer;
    d->path_flag = path_flag;
    d->visibility = uint32_t(INTEGRATOR_STATE(state, path, visibility));
    d->sample = INTEGRATOR_STATE(state, path, sample);
    d->pixel_index = INTEGRATOR_STATE(state, path, render_pixel_index);
    d->camera = *camera;
    d->subset_rand = subset_rand;
    return true;
  }
  /* Few records: here, by this thread. */
  if (kernel_data.film.pass_photon_adaptive != PASS_UNUSED) {
    /* Noise Threshold with photons: the ring's sums too (PhotonGatherRing, M3.GF). */
    photon_fast_query_ring(&q, weight, throughput);
    float3 R = zero_float3();
    const float3 S = (mode == PHOTON_GATHER_MODE_FAST) ?
                         photon_fast_sum_sequential<true>(&q, &R) :
                         photon_fast_sum_thread<true>(&q, num_records, &R);
    const float found = photon_fast_write(map,
                                          kern.inv_kernel_area,
                                          S * float(q.stride),
                                          weight,
                                          throughput,
                                          uint32_t(INTEGRATOR_STATE(state, path, visibility)),
                                          path_flag,
                                          INTEGRATOR_STATE(state, path, sample),
                                          INTEGRATOR_STATE(state, path, render_pixel_index),
                                          buffer,
                                          true);
    photon_fast_ring_write(map, q.P, q.Ng, q.radius_sq, R * float(q.stride), found, buffer);
    return true;
  }
  const float3 S = (mode == PHOTON_GATHER_MODE_FAST) ? photon_fast_sum_sequential(&q) :
                                                       photon_fast_sum_thread(&q, num_records);
  /* The subset's weight (exactly the sum without a subset). */
  photon_fast_write(map,
                    kern.inv_kernel_area,
                    S * float(q.stride),
                    weight,
                    throughput,
                    uint32_t(INTEGRATOR_STATE(state, path, visibility)),
                    path_flag,
                    INTEGRATOR_STATE(state, path, sample),
                    INTEGRATOR_STATE(state, path, render_pixel_index),
                    buffer);
  return true;
}

/* The deferred Lambertian gathers of the warp, at the end of the kernel (every thread of the block
 * calls it); with use_ring also their rings' sums (PhotonGatherRing, M3.GF), by the same trees. */
template<bool use_ring>
ccl_device_forceinline void photon_gather_deferred_finish_impl(
    const ccl_private PhotonGatherDeferred *d)
{
  const uint lane = threadIdx.x & 31u;
  const uint first = threadIdx.x - lane;
  const uint lanes = min(blockDim.x - first, 32u);
  const uint warp_mask = (lanes == 32u) ? 0xffffffffu : ((1u << lanes) - 1u);
  const bool pending = d->pending != 0;
  if (__ballot_sync(warp_mask, pending) == 0u) {
    return;
  }

  PhotonFastQuery q;
  uint num_records = 0;
  int mode = PHOTON_GATHER_MODE_AUTO;
  if (pending) {
    q.P = d->P;
    q.Ng = d->Ng;
    q.N = d->N;
    q.Ns = d->Ns;
    q.bump = d->bump;
    q.half_thickness = d->half_thickness;
    q.radius_sq = d->radius_sq;
    q.camera_above = d->camera_above;
    q.map = d->map;
    q.camera = d->camera;
    num_records = photon_fast_query_ranges(&q);
    mode = q.map->gather_mode;
    const PhotonGatherSubset subset = photon_gather_subset(
        num_records, q.map->gather_cap, d->subset_rand);
    q.stride = subset.stride;
    q.offset = subset.offset;
    if (use_ring) {
      photon_fast_query_ring(&q, d->weight, d->throughput);
    }
  }
  else {
    /* Never a source of the broadcasts below; set so that every lane offers defined values. */
    q.P = q.Ng = q.N = q.Ns = zero_float3();
    q.bump = 0;
    q.half_thickness = q.radius_sq = 0.0f;
    q.camera_above = 0;
    q.map = nullptr;
    q.camera.bounce = q.camera.diffuse = q.camera.glossy = 0;
    q.camera.transmission = q.camera.transparent = q.camera.volume = 0;
#  pragma unroll
    for (int s = 0; s < 8; s++) {
      q.begin[s] = q.end[s] = 0u;
    }
    q.stride = 1u;
    q.offset = 0u;
    q.box_min = q.box_max = q.ring_scale = zero_float3();
  }

  /* The warp's queries with many records, gathered together in lane order. Without a full warp
   * (a block size that isn't a multiple of 32) every query is its thread's. */
  const bool coop = pending && lanes == 32u;
  const uint coop_mask = __ballot_sync(warp_mask, coop);
  float3 S = zero_float3();
  float3 R = zero_float3();
  for (uint m = coop_mask; m != 0u; m &= m - 1u) {
    const int src = __ffs(m) - 1;
    PhotonFastQuery b;
    photon_fast_query_broadcast(&q, src, &b);
    if (use_ring) {
      photon_fast_query_broadcast_ring(&q, src, &b);
    }
    float3 ring_partial = zero_float3();
    const float3 total = photon_warp_pairwise_sum(
        photon_fast_lane_partial<use_ring>(&b, lane, &ring_partial));
    const float3 ring_total = use_ring ? photon_warp_pairwise_sum(ring_partial) : zero_float3();
    if (int(lane) == src) {
      S = total;
      R = ring_total;
    }
  }
  if (!pending) {
    return;
  }
  if (!coop && num_records > 0u) {
    S = (mode == PHOTON_GATHER_MODE_FAST) ? photon_fast_sum_sequential<use_ring>(&q, &R) :
                                            photon_fast_sum_thread<use_ring>(&q, num_records, &R);
  }
  /* The subset's weight (exactly the sum without a subset). */
  photon_gather_deferred_write<use_ring>(d, S * float(q.stride), R * float(q.stride));
}

ccl_device_forceinline void photon_gather_deferred_finish(const ccl_private PhotonGatherDeferred *d)
{
  /* The same for every thread (a launch's constant). */
  if (kernel_data.film.pass_photon_adaptive != PASS_UNUSED) {
    photon_gather_deferred_finish_impl<true>(d);
  }
  else {
    photon_gather_deferred_finish_impl<false>(d);
  }
}

/* --------------------------------------------------------------------------------------------
 * Surface shading of camera paths with the photon gather: integrator_shade_surface() as the main
 * binary's kernel of the same name compiles it (kernel/device/gpu/kernel.h), with the photon pass.
 * OptiXDeviceQueue::enqueue() runs it instead of that kernel while the photon pass is on. Each
 * thread's deferred gather (photon_gather_cuda()) is done at the end, by its warp. */

ccl_gpu_kernel(GPU_KERNEL_BLOCK_NUM_THREADS, GPU_KERNEL_MAX_REGISTERS)
    ccl_gpu_kernel_signature(integrator_shade_surface_photon,
                             const ccl_global int *path_index_array,
                             ccl_global float *render_buffer,
                             const int work_size)
{
  const int global_index = ccl_gpu_global_id_x();

  PhotonGatherDeferred deferred;
  deferred.pending = 0;
  if (ccl_gpu_kernel_within_bounds(global_index, work_size)) {
    const int state = (path_index_array) ? path_index_array[global_index] : global_index;
    ccl_gpu_kernel_call(
        integrator_shade_surface(photon_gather_deferred_globals(&deferred), state, render_buffer));
  }
  photon_gather_deferred_finish(&deferred);
}
ccl_gpu_kernel_postfix

/* Threads per block of every kernel here (CUDADeviceKernels::load_photon() launches them so). */
#  define PHOTON_GPU_BLOCK_SIZE 256
/* Elements per block of the scan: 8 per thread. */
#  define PHOTON_GPU_SCAN_ITEMS 8
#  define PHOTON_GPU_SCAN_TILE (PHOTON_GPU_BLOCK_SIZE * PHOTON_GPU_SCAN_ITEMS)
/* Radix sort: 8-bit digits, tiles of 16 rounds of a block's threads. */
#  define PHOTON_GPU_SORT_RADIX 256
#  define PHOTON_GPU_SORT_ROUNDS 16
#  define PHOTON_GPU_SORT_TILE (PHOTON_GPU_BLOCK_SIZE * PHOTON_GPU_SORT_ROUNDS)
#  define PHOTON_GPU_NUM_WARPS (PHOTON_GPU_BLOCK_SIZE / 32)

#  define PHOTON_GPU_KERNEL(name) \
    extern "C" __global__ void __launch_bounds__(PHOTON_GPU_BLOCK_SIZE) kernel_gpu_##name

/* --------------------------------------------------------------------------------------------
 * Exclusive scan of n uints, out[i] = in[0] + ... + in[i - 1] (in place allowed): each block scans
 * a tile of PHOTON_GPU_SCAN_TILE elements and writes its total to block_sums; the block sums are
 * scanned the same way (recursively, by the host), then added back. */

PHOTON_GPU_KERNEL(photon_scan_tiles)(const uint *in, uint *out, uint *block_sums, const uint n)
{
  __shared__ uint warp_sums[PHOTON_GPU_NUM_WARPS];
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int64_t base = int64_t(blockIdx.x) * PHOTON_GPU_SCAN_TILE +
                       int64_t(tid) * PHOTON_GPU_SCAN_ITEMS;

  /* Each thread's run of items, then a block scan of the thread totals. */
  uint items[PHOTON_GPU_SCAN_ITEMS];
  uint total = 0;
  for (int i = 0; i < PHOTON_GPU_SCAN_ITEMS; i++) {
    const int64_t index = base + i;
    items[i] = (index < n) ? in[index] : 0u;
    total += items[i];
  }
  uint inclusive = total;
  for (int offset = 1; offset < 32; offset <<= 1) {
    const uint other = __shfl_up_sync(0xffffffff, inclusive, offset);
    if (lane >= offset) {
      inclusive += other;
    }
  }
  if (lane == 31) {
    warp_sums[warp] = inclusive;
  }
  __syncthreads();
  if (warp == 0) {
    uint w = (lane < PHOTON_GPU_NUM_WARPS) ? warp_sums[lane] : 0u;
    for (int offset = 1; offset < 32; offset <<= 1) {
      const uint other = __shfl_up_sync(0xffffffff, w, offset);
      if (lane >= offset) {
        w += other;
      }
    }
    if (lane < PHOTON_GPU_NUM_WARPS) {
      warp_sums[lane] = w;
    }
  }
  __syncthreads();
  uint running = inclusive - total + ((warp > 0) ? warp_sums[warp - 1] : 0u);
  for (int i = 0; i < PHOTON_GPU_SCAN_ITEMS; i++) {
    const int64_t index = base + i;
    if (index < n) {
      out[index] = running;
    }
    running += items[i];
  }
  if (tid == PHOTON_GPU_BLOCK_SIZE - 1) {
    block_sums[blockIdx.x] = running;
  }
}

PHOTON_GPU_KERNEL(photon_scan_add)(uint *data, const uint *block_prefix, const uint n)
{
  const int64_t index = int64_t(blockIdx.x) * PHOTON_GPU_BLOCK_SIZE + threadIdx.x;
  if (index < n) {
    data[index] += block_prefix[index / PHOTON_GPU_SCAN_TILE];
  }
}

/* --------------------------------------------------------------------------------------------
 * Stable LSD radix sort of (key, value) pairs, one 8-bit digit per pass at `shift`. Per tile of
 * PHOTON_GPU_SORT_TILE pairs: the digit histogram (photon_sort_histogram), stored digit-major so
 * that its exclusive scan gives each tile's first slot per digit, then the scatter
 * (photon_sort_scatter), which ranks each pair among the tile's earlier pairs of the same digit in
 * the order of the input. */

PHOTON_GPU_KERNEL(photon_sort_histogram)(
    const uint *keys, const uint n, const int shift, const uint num_tiles, uint *histogram)
{
  __shared__ uint counts[PHOTON_GPU_SORT_RADIX];
  const int tid = threadIdx.x;
  counts[tid] = 0u;
  __syncthreads();
  const int64_t tile_base = int64_t(blockIdx.x) * PHOTON_GPU_SORT_TILE;
  for (int round = 0; round < PHOTON_GPU_SORT_ROUNDS; round++) {
    const int64_t index = tile_base + int64_t(round) * PHOTON_GPU_BLOCK_SIZE + tid;
    if (index < n) {
      atomicAdd(&counts[(keys[index] >> shift) & (PHOTON_GPU_SORT_RADIX - 1)], 1u);
    }
  }
  __syncthreads();
  histogram[int64_t(tid) * num_tiles + blockIdx.x] = counts[tid];
}

PHOTON_GPU_KERNEL(photon_sort_scatter)(const uint *keys_in,
                                       const uint *values_in,
                                       uint *keys_out,
                                       uint *values_out,
                                       const uint n,
                                       const int shift,
                                       const uint num_tiles,
                                       const uint *offsets)
{
  /* Per digit: the tile's pairs placed so far, and per warp the count in the current round. */
  __shared__ uint running[PHOTON_GPU_SORT_RADIX];
  __shared__ uint first[PHOTON_GPU_SORT_RADIX];
  __shared__ uint warp_counts[PHOTON_GPU_NUM_WARPS][PHOTON_GPU_SORT_RADIX];
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  running[tid] = 0u;
  first[tid] = offsets[int64_t(tid) * num_tiles + blockIdx.x];
  for (int w = 0; w < PHOTON_GPU_NUM_WARPS; w++) {
    warp_counts[w][tid] = 0u;
  }
  __syncthreads();

  const uint lanemask_lt = (1u << lane) - 1u;
  const int64_t tile_base = int64_t(blockIdx.x) * PHOTON_GPU_SORT_TILE;
  for (int round = 0; round < PHOTON_GPU_SORT_ROUNDS; round++) {
    const int64_t index = tile_base + int64_t(round) * PHOTON_GPU_BLOCK_SIZE + tid;
    const bool valid = index < n;
    const uint key = valid ? keys_in[index] : 0u;
    const uint digit = (key >> shift) & (PHOTON_GPU_SORT_RADIX - 1);
    /* Lanes of the warp with the same digit; a lane past the end matches none. */
    const uint peers = __match_any_sync(0xffffffff,
                                        valid ? digit : (PHOTON_GPU_SORT_RADIX + lane));
    const uint rank_in_warp = __popc(peers & lanemask_lt);
    if (valid && rank_in_warp == 0) {
      warp_counts[warp][digit] = __popc(peers);
    }
    __syncthreads();
    if (valid) {
      uint rank = running[digit] + rank_in_warp;
      for (int w = 0; w < warp; w++) {
        rank += warp_counts[w][digit];
      }
      const uint dest = first[digit] + rank;
      keys_out[dest] = key;
      values_out[dest] = values_in[index];
    }
    __syncthreads();
    uint sum = 0u;
    for (int w = 0; w < PHOTON_GPU_NUM_WARPS; w++) {
      sum += warp_counts[w][tid];
      warp_counts[w][tid] = 0u;
    }
    running[tid] += sum;
    __syncthreads();
  }
}

PHOTON_GPU_KERNEL(photon_iota)(uint *values, const uint n)
{
  const int64_t index = int64_t(blockIdx.x) * PHOTON_GPU_BLOCK_SIZE + threadIdx.x;
  if (index < n) {
    values[index] = uint(index);
  }
}

/* Passes traced without host round trips (PhotonCausticsGPU::flush_group()): a batch of several
 * passes of paths_per_pass paths each, whose counts stay on the device.
 *
 * photon_path_scatter puts the batch's photons in path order without a sort: photon k of batch path
 * p, of pass j = p / paths_per_pass, goes to place offsets[p] - offsets[j * paths_per_pass] + k of
 * pass j's room of `room` records in `out`, offsets being the exclusive scan of the paths' photon
 * counts (KernelPhotonBatch::path_counts). The batch's photon count is
 * counters[PHOTON_GPU_COUNTER_STORED]. Places past the room are left out: the host finds that pass
 * too large (PhotonCausticsGPU::finish_maps()). */
PHOTON_GPU_KERNEL(photon_path_scatter)(const KernelPhotonGPU *photons,
                                       const uint *keys,
                                       const uint *counters,
                                       const uint capacity,
                                       const uint *offsets,
                                       KernelPhotonGPU *out,
                                       const uint room,
                                       const uint paths_per_pass)
{
  const int64_t index = int64_t(blockIdx.x) * PHOTON_GPU_BLOCK_SIZE + threadIdx.x;
  if (index >= min(counters[PHOTON_GPU_COUNTER_STORED], capacity)) {
    return;
  }
  const uint key = keys[index];
  const uint path = key / PHOTON_GPU_KEY_STRIDE;
  const uint pass = path / paths_per_pass;
  const uint place = offsets[path] - offsets[pass * paths_per_pass] + key % PHOTON_GPU_KEY_STRIDE;
  if (place < room) {
    out[int64_t(pass) * room + place] = photons[index];
  }
}

/* Each pass's photon count, into its map's counter block: pass_counters[j * PHOTON_GPU_COUNTER_NUM
 * + PHOTON_GPU_COUNTER_STORED], from the exclusive scan of the batch paths' counts. */
PHOTON_GPU_KERNEL(photon_pass_counts)(const uint *path_counts,
                                      const uint *offsets,
                                      const uint paths_per_pass,
                                      const uint num_passes,
                                      uint *pass_counters)
{
  const int64_t index = int64_t(blockIdx.x) * PHOTON_GPU_BLOCK_SIZE + threadIdx.x;
  if (index >= num_passes) {
    return;
  }
  const uint first = uint(index) * paths_per_pass;
  const uint last = first + paths_per_pass - 1;
  pass_counters[index * PHOTON_GPU_COUNTER_NUM + PHOTON_GPU_COUNTER_STORED] = offsets[last] +
                                                                             path_counts[last] -
                                                                             offsets[first];
}

/* Slot keys of the passes' rooms (photon_path_scatter): entry i is place i % room of pass
 * j = i / room, whose map is maps[j] (its cell size) and whose count is in
 * pass_counters[j * PHOTON_GPU_COUNTER_NUM + PHOTON_GPU_COUNTER_STORED]. Each pass has table_size
 * slots and one past them for its room's unused places, so pass j's keys run from
 * j * (table_size + 1): one sort orders every pass's grid, each pass's photons in its own slots,
 * in path order, and the padding after them (photon_grid_cells over all passes' slots). */
PHOTON_GPU_KERNEL(photon_grid_keys_group)(const KernelPhotonGPU *photons,
                                          const uint n,
                                          const uint room,
                                          const KernelPhotonMap *maps,
                                          const uint *pass_counters,
                                          const uint table_size,
                                          uint *keys,
                                          uint *values)
{
  const int64_t index = int64_t(blockIdx.x) * PHOTON_GPU_BLOCK_SIZE + threadIdx.x;
  if (index >= n) {
    return;
  }
  const uint pass = uint(index / room);
  const uint place = uint(index % room);
  const uint num = pass_counters[pass * PHOTON_GPU_COUNTER_NUM + PHOTON_GPU_COUNTER_STORED];
  const uint slot = (place >= num) ? table_size :
                                     photon_grid_slot(photon_grid_cell(float3(photons[index].P),
                                                                       maps[pass].cell_size_inv),
                                                      table_size - 1);
  keys[index] = pass * (table_size + 1) + slot;
  values[index] = uint(index);
}

/* --------------------------------------------------------------------------------------------
 * Hash grid over the pass's surface photons, as PhotonCausticsPass::build() builds it on the CPU:
 * slot keys, the sort by slot (stable, so each slot's photons stay in path order), the photons
 * gathered into slot order, and the slot starts from the sorted keys. A pass's volume photons
 * (Volume Caustics) get the key one past the last slot, so the same stable sort leaves them after
 * the surface photons, in path order: the CPU's partition (PhotonCausticsPass::build()). */

PHOTON_GPU_KERNEL(photon_grid_keys)(const KernelPhotonGPU *photons,
                                    const uint n,
                                    const float cell_size_inv,
                                    const uint table_mask,
                                    uint *keys,
                                    uint *values)
{
  const int64_t index = int64_t(blockIdx.x) * PHOTON_GPU_BLOCK_SIZE + threadIdx.x;
  if (index >= n) {
    return;
  }
  keys[index] = photon_record_is_volume(photons[index]) ?
                    table_mask + 1u :
                    photon_grid_slot(photon_grid_cell(float3(photons[index].P), cell_size_inv),
                                     table_mask);
  values[index] = uint(index);
}

/* Slot starts from the n sorted slot keys: cell_start[s] is the number of photons in slots below
 * s, for s from 0 to num_slots (whose entry is n). Thread i writes the entries of the slots after
 * the slot of photon i - 1 up to that of photon i, thread n those after the last photon's: each
 * entry once, as an exclusive scan of the slot counts gives them. */
PHOTON_GPU_KERNEL(photon_grid_cells)(const uint *sorted_keys,
                                     const uint n,
                                     const uint num_slots,
                                     uint *cell_start)
{
  const int64_t index = int64_t(blockIdx.x) * PHOTON_GPU_BLOCK_SIZE + threadIdx.x;
  if (index > n) {
    return;
  }
  const uint first = (index == 0) ? 0u : sorted_keys[index - 1] + 1u;
  const uint last = (index == n) ? num_slots : sorted_keys[index];
  for (uint s = first; s <= last; s++) {
    cell_start[s] = uint(index);
  }
}

/* The grid's occupancy bits (PHOTON_GRID_OCCUPIED, photon_caustics_types.h), after
 * photon_grid_cells wrote the starts: one atomic OR per block that holds photons, mostly, as a
 * set bit is read first. photon_grid_occupancy for one grid over its n sorted surface photons,
 * photon_grid_occupancy_group for a group's passes as photon_grid_keys_group keys them, the grid
 * of pass j at cells + j * (table_size + 1). */
ccl_device_forceinline void photon_grid_occupancy_set(ccl_global uint *cell_start,
                                                      const float3 P,
                                                      const float cell_size_inv,
                                                      const uint table_mask)
{
  ccl_global uint *word =
      cell_start +
      photon_grid_slot(photon_grid_block(photon_grid_cell(P, cell_size_inv)), table_mask);
  if (!(*word & PHOTON_GRID_OCCUPIED)) {
    atomicOr(word, PHOTON_GRID_OCCUPIED);
  }
}

/* --------------------------------------------------------------------------------------------
 * The pass's coefficient table of homogeneous volumes (KernelPhotonVolumeCoeff), before its trace:
 * the volume of each key evaluated alone, as volume_shader_eval() evaluates each entry of a stack,
 * with the photons' visibility; the trace sums the entries of a stack that a ray sees. */

PHOTON_GPU_KERNEL(photon_volume_coeffs)(const int2 *keys,
                                        const uint num_slots,
                                        KernelPhotonVolumeCoeff *coeffs)
{
  const int64_t index = int64_t(blockIdx.x) * PHOTON_GPU_BLOCK_SIZE + threadIdx.x;
  if (index >= num_slots) {
    return;
  }
  KernelPhotonVolumeCoeff &coeff = coeffs[index];
  coeff.flags = 0;
  const int2 key = keys[index];
  if (key.y < 0) {
    return;
  }
  const uint shader_flag = kernel_data_fetch(shaders, key.y).flags;
  if ((shader_flag & (SD_HETEROGENEOUS_VOLUME | SD_HAS_LIGHT_PATH_NODE)) ||
      (key.x != OBJECT_NONE && (kernel_data_fetch(object_flag, key.x) & SD_OBJECT_MOTION)))
  {
    return;
  }
  /* A homogeneous volume doesn't depend on where it is evaluated. */
  Ray ray;
  ray.P = zero_float3();
  ray.D = make_float3(0.0f, 0.0f, 1.0f);
  ray.tmin = 0.0f;
  ray.tmax = 1.0f;
  ray.time = 0.5f;
  ray.dP = differential_zero_compact();
  ray.dD = differential_zero_compact();
  ShaderData sd;
  shader_setup_from_volume(&sd, &ray, OBJECT_NONE);
  sd.lcg_state = lcg_state_init(uint(index), 0u, 0u, 0x15b4f88d);
  sd.num_closure = 0;
  sd.num_closure_left = kernel_data.max_closures;
  sd.shader_flag = 0;
  sd.runtime_flag = SR_IS_VOLUME_SHADER_EVAL | (sd.runtime_flag & ~SR_CLOSURE_FLAG);
  sd.object_flag = 0;
  VolumeStack entry;
  entry.object = key.x;
  entry.shader = key.y;
  volume_shader_eval_entry<false, KERNEL_FEATURE_NODE_MASK_VOLUME>(
      nullptr, IntegratorShadowState(0), &sd, entry, PHOTON_VOLUME_VISIBILITY, PATH_RAY_FLAG_NONE);
  if (sd.runtime_flag & SR_CACHE_MISS) {
    return;
  }
  uint flags = PHOTON_VOLUME_COEFF_VALID;
  float3 sigma_t = zero_float3();
  float3 sigma_s = zero_float3();
  if (sd.runtime_flag & SR_EXTINCTION) {
    flags |= PHOTON_VOLUME_COEFF_EXTINCTION;
    sigma_t = spectrum_to_rgb(sd.closure_transparent_extinction);
  }
  int num_phases = 0;
  if (sd.runtime_flag & SR_SCATTER) {
    flags |= PHOTON_VOLUME_COEFF_SCATTER;
    Spectrum s = zero_spectrum();
    for (int i = 0; i < sd.num_closure; i++) {
      const ccl_private ShaderClosure *sc = &sd.closure[i];
      if (CLOSURE_IS_VOLUME(sc->type)) {
        s += sc->weight;
      }
      if (CLOSURE_IS_VOLUME_SCATTER(sc->type)) {
        if (num_phases < PHOTON_VOLUME_COEFF_PHASES) {
          /* As volume_shader_copy_phases() copies them. */
          coeff.phases[num_phases] = *((const ccl_private ShaderVolumeClosure *)sc);
        }
        num_phases++;
      }
    }
    sigma_s = spectrum_to_rgb(s);
  }
  if (num_phases > PHOTON_VOLUME_COEFF_PHASES) {
    flags |= PHOTON_VOLUME_COEFF_MANY_PHASES;
  }
  coeff.num_closure = sd.num_closure;
  coeff.num_phases = min(num_phases, PHOTON_VOLUME_COEFF_PHASES);
  coeff.sigma_t[0] = sigma_t.x;
  coeff.sigma_t[1] = sigma_t.y;
  coeff.sigma_t[2] = sigma_t.z;
  coeff.sigma_s[0] = sigma_s.x;
  coeff.sigma_s[1] = sigma_s.y;
  coeff.sigma_s[2] = sigma_s.z;
  coeff.flags = flags;
}

PHOTON_GPU_KERNEL(photon_grid_occupancy)(const KernelPhotonGPU *photons,
                                         const uint n,
                                         const float cell_size_inv,
                                         const uint table_mask,
                                         uint *cell_start)
{
  const int64_t index = int64_t(blockIdx.x) * PHOTON_GPU_BLOCK_SIZE + threadIdx.x;
  if (index >= n) {
    return;
  }
  photon_grid_occupancy_set(cell_start, float3(photons[index].P), cell_size_inv, table_mask);
}

PHOTON_GPU_KERNEL(photon_grid_occupancy_group)(const KernelPhotonGPU *photons,
                                               const uint n,
                                               const uint room,
                                               const KernelPhotonMap *maps,
                                               const uint *pass_counters,
                                               const uint table_size,
                                               uint *cells)
{
  const int64_t index = int64_t(blockIdx.x) * PHOTON_GPU_BLOCK_SIZE + threadIdx.x;
  if (index >= n) {
    return;
  }
  const uint pass = uint(index / room);
  const uint place = uint(index % room);
  if (place >= pass_counters[pass * PHOTON_GPU_COUNTER_NUM + PHOTON_GPU_COUNTER_STORED]) {
    return;
  }
  photon_grid_occupancy_set(cells + size_t(pass) * (table_size + 1),
                            float3(photons[index].P),
                            maps[pass].cell_size_inv,
                            table_size - 1);
}

PHOTON_GPU_KERNEL(photon_grid_gather)(const KernelPhotonGPU *in,
                                      const uint *order,
                                      KernelPhotonGPU *out,
                                      const uint n)
{
  const int64_t index = int64_t(blockIdx.x) * PHOTON_GPU_BLOCK_SIZE + threadIdx.x;
  if (index < n) {
    out[index] = in[order[index]];
  }
}

/* --------------------------------------------------------------------------------------------
 * Volume photons (Volume Caustics): counted, then, after the surface grid's sort has put them
 * last in path order, their bounds and their order along a Morton curve over the bounds, for the
 * beam estimate's acceleration structure (photon_caustics_gpu.cpp, photon_beam_trace() in
 * photon_caustics.h). */

/* The number of volume photons among n, added to *count (integer atomics: exact). */
PHOTON_GPU_KERNEL(photon_volume_count)(const KernelPhotonGPU *photons, const uint n, uint *count)
{
  const int64_t index = int64_t(blockIdx.x) * PHOTON_GPU_BLOCK_SIZE + threadIdx.x;
  /* Every lane takes part in the ballot, those past the end as surface photons. */
  const bool volume = (index < n) && photon_record_is_volume(photons[index]);
  const uint ballot = __ballot_sync(0xffffffff, volume);
  if ((threadIdx.x & 31) == 0 && ballot != 0u) {
    atomicAdd(count, uint(__popc(ballot)));
  }
}

/* The photon budget under Noise Threshold (PathTrace::photon_pass_paths()): of the n pixels of a
 * work's render buffer, the caustic pixels (marks[i] set by photon_gather_write()) into *count.
 * One atomic per warp; an integer count, so the same in any order. */
PHOTON_GPU_KERNEL(photon_caustic_pixels)(const uchar *marks, const int n, uint *count)
{
  const int64_t index = int64_t(blockIdx.x) * PHOTON_GPU_BLOCK_SIZE + threadIdx.x;
  /* Every lane takes part in the ballot, those past the end unmarked. */
  const bool marked = (index < n) && marks[index] != 0;
  const uint ballot = __ballot_sync(0xffffffff, marked);
  if ((threadIdx.x & 31) == 0 && ballot != 0u) {
    atomicAdd(count, uint(__popc(ballot)));
  }
}

/* Bounds of photons[order[i]] for i below n (with `partials` null), or of the n boxes in
 * `partials` (min x, y, z, max x, y, z each): one box per block into `out`. Minimum and maximum
 * are exact, so the result doesn't depend on the order. */
PHOTON_GPU_KERNEL(photon_volume_bounds)(const KernelPhotonGPU *photons,
                                        const uint *order,
                                        const uint n,
                                        const float *partials,
                                        float *out)
{
  __shared__ float lo[3][PHOTON_GPU_BLOCK_SIZE];
  __shared__ float hi[3][PHOTON_GPU_BLOCK_SIZE];
  const int tid = threadIdx.x;
  const int64_t index = int64_t(blockIdx.x) * PHOTON_GPU_BLOCK_SIZE + tid;
  float3 a = make_float3(FLT_MAX, FLT_MAX, FLT_MAX);
  float3 b = make_float3(-FLT_MAX, -FLT_MAX, -FLT_MAX);
  if (index < n) {
    if (partials) {
      a = make_float3(partials[index * 6 + 0], partials[index * 6 + 1], partials[index * 6 + 2]);
      b = make_float3(partials[index * 6 + 3], partials[index * 6 + 4], partials[index * 6 + 5]);
    }
    else {
      a = b = float3(photons[order[index]].P);
    }
  }
  lo[0][tid] = a.x;
  lo[1][tid] = a.y;
  lo[2][tid] = a.z;
  hi[0][tid] = b.x;
  hi[1][tid] = b.y;
  hi[2][tid] = b.z;
  __syncthreads();
  for (int stride = PHOTON_GPU_BLOCK_SIZE / 2; stride > 0; stride >>= 1) {
    if (tid < stride) {
      for (int c = 0; c < 3; c++) {
        lo[c][tid] = fminf(lo[c][tid], lo[c][tid + stride]);
        hi[c][tid] = fmaxf(hi[c][tid], hi[c][tid + stride]);
      }
    }
    __syncthreads();
  }
  if (tid < 6) {
    out[int64_t(blockIdx.x) * 6 + tid] = (tid < 3) ? lo[tid][0] : hi[tid - 3][0];
  }
}

/* 10 bits of x spread to every third bit. */
ccl_device_inline uint photon_morton_spread(uint x)
{
  x &= 0x3ffu;
  x = (x | (x << 16)) & 0x030000ffu;
  x = (x | (x << 8)) & 0x0300f00fu;
  x = (x | (x << 4)) & 0x030c30c3u;
  x = (x | (x << 2)) & 0x09249249u;
  return x;
}

/* For i below n, the 30-bit Morton code of photons[order[i]] on a grid of 1024 cubic cells along
 * the longest side of `bounds` (min x, y, z, max x, y, z, on the device), and the record index:
 * the stable sort by it orders the volume photons along a Morton curve, ties in path order. */
PHOTON_GPU_KERNEL(photon_volume_morton)(const KernelPhotonGPU *photons,
                                        const uint *order,
                                        const uint n,
                                        const float *bounds,
                                        uint *keys,
                                        uint *values)
{
  const int64_t index = int64_t(blockIdx.x) * PHOTON_GPU_BLOCK_SIZE + threadIdx.x;
  if (index >= n) {
    return;
  }
  const float3 lo = make_float3(bounds[0], bounds[1], bounds[2]);
  const float extent = fmaxf(fmaxf(bounds[3] - bounds[0], bounds[4] - bounds[1]),
                             bounds[5] - bounds[2]);
  const float scale = (extent > 0.0f) ? 1024.0f / extent : 0.0f;
  const uint i = order[index];
  const float3 q = (float3(photons[i].P) - lo) * scale;
  const uint x = uint(clamp(q.x, 0.0f, 1023.0f));
  const uint y = uint(clamp(q.y, 0.0f, 1023.0f));
  const uint z = uint(clamp(q.z, 0.0f, 1023.0f));
  keys[index] = photon_morton_spread(x) | (photon_morton_spread(y) << 1) |
                (photon_morton_spread(z) << 2);
  values[index] = i;
}

/* The boxes of clusters first .. first + num - 1 of the map's n volume records in Morton order,
 * the beam's custom primitives (kernel/device/optix/kernel_photon_volume.cu): each cluster's
 * records' positions grown by the gather radius, and a little more, since the beam's photon test
 * rounds (photon_beam_photon_counts()) by a few float steps of the coordinates, at most the bounds'
 * largest: a photon it counts may lie that far beyond the radius. Six floats per box, as
 * OptixAabb. */
PHOTON_GPU_KERNEL(photon_volume_aabbs)(const KernelPhotonGPU *records,
                                       const uint n,
                                       const uint cluster_size,
                                       const uint first,
                                       const uint num,
                                       const float radius,
                                       const float *bounds,
                                       float *aabbs)
{
  const int64_t index = int64_t(blockIdx.x) * PHOTON_GPU_BLOCK_SIZE + threadIdx.x;
  if (index >= num) {
    return;
  }
  const uint begin = (first + uint(index)) * cluster_size;
  const uint end = min(begin + cluster_size, n);
  float3 lo = make_float3(FLT_MAX, FLT_MAX, FLT_MAX);
  float3 hi = make_float3(-FLT_MAX, -FLT_MAX, -FLT_MAX);
  for (uint k = begin; k < end; k++) {
    const float3 P = float3(records[k].P);
    lo = min(lo, P);
    hi = max(hi, P);
  }
  const float extent = fmaxf(
      fmaxf(fmaxf(fabsf(bounds[0]), fabsf(bounds[1])), fmaxf(fabsf(bounds[2]), fabsf(bounds[3]))),
      fmaxf(fabsf(bounds[4]), fabsf(bounds[5])));
  const float pad = radius * 1.0001f + (extent + radius) * 2e-6f;
  float *box = aabbs + index * 6;
  box[0] = lo.x - pad;
  box[1] = lo.y - pad;
  box[2] = lo.z - pad;
  box[3] = hi.x + pad;
  box[4] = hi.y + pad;
  box[5] = hi.z + pad;
}

/* The beam estimate's exactly-once check's reference count (KernelPhotonBeamCheck): every volume
 * photon of the map against every whole segment, by the beam's own test
 * (photon_beam_photon_counts()), counted and hashed per segment as the beam's any-hit program does
 * it. Integer atomics: exact. With bounds_pass, instead the photons where the segments traced in
 * pieces are cut. */
PHOTON_GPU_KERNEL(photon_beam_check_brute)(const KernelPhotonBeamCheck *check,
                                           unsigned long long *results)
{
  const int64_t index = int64_t(blockIdx.x) * PHOTON_GPU_BLOCK_SIZE + threadIdx.x;
  const KernelPhotonMap *map = check->map;
  if (index >= map->num_volume_photons) {
    return;
  }
  const uint k = uint(index);
  const float3 P = float3(map->gpu_volume_photons[k].P);
  for (uint i = 0; i < check->num_segments; i++) {
    const float4 a = check->segments[2 * i];
    const float4 b = check->segments[2 * i + 1];
    PhotonBeamRay ray;
    photon_beam_ray_init(
        &ray, make_float3(a.x, a.y, a.z), make_float3(b.x, b.y, b.z), a.w, b.w, false, a.w);
    float t;
    if (photon_beam_photon_counts(&ray, P, map->radius_sq, &t)) {
      if (check->bounds_pass) {
        /* Where segments traced in pieces are cut, besides the even steps. */
        if (i & 1) {
          unsigned long long *bounds = (unsigned long long *)check->bounds;
          const unsigned long long bits = __float_as_uint(t);
          atomicMin(&bounds[2 * i + 0], ((unsigned long long)hash_uint(k) << 32) | bits);
          atomicMin(&bounds[2 * i + 1],
                    ((unsigned long long)hash_uint2(k, 0x7f4a7c15u) << 32) | bits);
        }
        continue;
      }
      atomicAdd(&results[3 * i + 0], 1ull);
      atomicAdd(&results[3 * i + 1], (unsigned long long)hash_uint(k));
      atomicAdd(&results[3 * i + 2], (unsigned long long)hash_uint2(k, 0x9e3779b9u));
    }
  }
}

#endif /* __CUDA_ARCH__ */
