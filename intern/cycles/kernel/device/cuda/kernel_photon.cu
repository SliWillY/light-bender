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
/* Two binaries are built from this file (M3.IQF). kernel_photon_sm_XX.cubin holds every photon
 * kernel, its camera surface shading gathering general receivers (not Lambertian) in place with
 * photon_gather(), as at the M3 gate. kernel_photon_coop_sm_XX.cubin (kernel_photon_coop.cu,
 * __KERNEL_CUDA_PHOTON_COOP__) holds that surface shading alone, with the general gather of
 * M3.VPF-B, whose warps gather queries of many records together: interactive sessions use it
 * (PhotonCausticsGPU::use_maps()), for the viewport's far views. Not one binary: the general
 * gather's code in the surface shading's call graph, even never run, made the compiler place the
 * whole kernel's registers and spills worse, a cost of 3-6% of the camera part on every scene
 * (M3.IQF item 1, the VPF-C regression).
 *
 * For the same reason each of the two has a copy with Guiding (M3.7.T3 run 12;
 * kernel_photon_guide.cu and kernel_photon_coop_guide.cu, __KERNEL_CUDA_PHOTON_GUIDE__, which
 * turns on __PHOTON_GUIDE__ in kernel/photon_caustics_features.h): the gather's pick, the credit
 * written to the path state and Guiding's own kernels ("Guiding", below) are in the copies only,
 * which a render with Guiding on loads instead (CUDADevice::load_photon_kernels()).
 *
 * And each of the four has a classed copy of its camera surface shading alone (M3.11.T1;
 * kernel_photon_classes.cu, kernel_photon_classes_guide.cu, kernel_photon_classes_coop.cu,
 * kernel_photon_classes_coop_guide.cu; __KERNEL_CUDA_PHOTON_CLASSES__, which turns on
 * __PHOTON_CLASSES__ in kernel/photon_caustics_features.h): the gathers that sum the direct
 * caustic apart for its pass, and the test classification's filter. A render with the direct pass
 * or the filter shades with the copy of the binary in use (CUDADevice::use_photon_classes()); the
 * photon kernels stay the binary's. */

/* The binaries that hold the camera's surface shading alone: the coop binaries and the classed
 * copies. */
#  if defined(__KERNEL_CUDA_PHOTON_COOP__) || defined(__KERNEL_CUDA_PHOTON_CLASSES__)
#    define __KERNEL_CUDA_PHOTON_SHADE_ONLY__
#  endif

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

/* The camera kernel of frames with time slabs (integrator_init_from_camera_photon, below). */
#  ifndef __KERNEL_CUDA_PHOTON_SHADE_ONLY__
#    include "kernel/device/gpu/work_stealing.h"

#    include "kernel/integrator/init_from_camera.h"
#  endif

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
 * - Other receivers (Principled, rough reflection lobes, several closure normals: the general
 *   gather, M3.VPF-B) without light passes or light groups, whose BSDF closures and their Fresnel
 *   data fit PHOTON_GENERAL_MAX_SLOTS (no hair, no ramps, not a curve): a query whose cells hold
 *   more than gather_coop_min records is deferred to the end of the kernel with a copy of what
 *   photon_gather() reads of the receiver's ShaderData, and the warp gathers it together
 *   (photon_general_sum_warp()): the lanes test 32 consecutive visited records with
 *   photon_gather()'s tests, the records that pass ("candidates") are queued in order, and the
 *   closures are evaluated for 32 candidates at once, so a warp step evaluates closures for 32
 *   photons instead of for the one in five that pass the tests. Smaller queries are summed in
 *   place by their own thread (photon_general_sum_thread()), the same way. The records visited
 *   are photon_gather()'s, so the result differs from it only by float order.
 * - Other receivers gather in place with photon_gather().
 *
 * Both ways a query's sum is formed the same way (photon_fast_lane_partial()): record r of the
 * query (its cells' records in slot order) goes to partial r mod 32, each partial is a compensated
 * sum in record order, and the 32 partials are added by a fixed pairwise tree. A thread forms the
 * tree with a stack (PhotonPairwiseSum), the warp by a butterfly of shuffles, which adds the same
 * pairs: so the bits don't depend on which warp a pixel's path lands in (the shading queue's order
 * varies from run to run), and the image stays the same from run to run. A general query's sum
 * is formed alike over its candidates: candidate p (in the order of the records visited) goes to
 * partial p mod 32. */

/* Most BSDF closures plus their Fresnel data a deferred general query carries (M3.VPF-B). */
#  define PHOTON_GENERAL_MAX_SLOTS 8
/* CYCLES_PHOTON_GATHER_MODE=7, a debug setting for timing and comparison: as AUTO, but general
 * receivers gathered by photon_gather() as before M3.VPF-B. */
#  define PHOTON_GATHER_MODE_GENERAL_OLD 7

/* A vertex's deferred gather, in the kernel's per-thread slot (the kernel passes its address as
 * the kernel globals, which no GPU code reads: kernel/device/cuda/globals.h): pending 1 for a
 * Lambertian query, 2 for a general one. */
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
  /* The camera path's state, for Noise Threshold's probe test (photon_nt_write(), M3.STF). */
  int state;
  PhotonGatherBounces camera;
  /* The random number of the query's subset (photon_gather_subset()), if its cells hold more than
   * the map's gather_cap records. */
  float subset_rand;
#  ifdef __PHOTON_GUIDE__
  /* Guiding: the seed of the query's pick (photon_fast_pick_seed()) where its map is counted,
   * taken where the query is formed, as its own thread would take it: at the end of the kernel
   * the path's bounce is already the next vertex's. */
  uint pick_seed;
#  endif
#  ifdef __KERNEL_CUDA_PHOTON_COOP__
  /* A general query (pending 2): what photon_general_term() reads of the receiver's ShaderData
   * besides P and Ng, its BSDF closures in their order, then their Fresnel data; extra[i] is the
   * slot of closure i's Fresnel data, -1 for none. */
  float3 wi;
  float3 sd_N;
  int sd_type;
  int sd_object;
  int sd_shader_flag;
  int has_rough;
  int num_closure;
  int num_slots;
  signed char extra[PHOTON_GENERAL_MAX_SLOTS];
  ShaderClosure closure[PHOTON_GENERAL_MAX_SLOTS];
#  endif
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

/* The record ranges of the gather's cells around P, in photon_gather()'s order, a slot seen
 * before left empty. Returns the number of records. */
ccl_device_forceinline uint photon_cell_ranges(const ccl_global KernelPhotonMap *map,
                                               const float3 P,
                                               ccl_private uint *begin,
                                               ccl_private uint *end)
{
  const int3 lo = photon_grid_gather_corner(P, map->cell_size_inv);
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
    begin[i] = seen ? 0u : (map->cell_start[slot] & PHOTON_GRID_START_MASK);
    end[i] = seen ? 0u : (map->cell_start[slot + 1] & PHOTON_GRID_START_MASK);
    total += end[i] - begin[i];
  }
  return total;
}

ccl_device_forceinline uint photon_fast_query_ranges(ccl_private PhotonFastQuery *q)
{
  return photon_cell_ranges(q->map, q->P, q->begin, q->end);
}

/* A photon's term in a Lambertian query's sum: photon_gather()'s tests, then power * cos(N) /
 * (pi cos(Ng)). The last products are __fmul_rn, which the compiler never fuses into the sums
 * after them, so a term has the same bits wherever it is summed. */
ccl_device_forceinline float3 photon_fast_term(const ccl_private PhotonFastQuery *q,
                                               const ccl_private KernelPhotonGPU &photon)
{
  /* No dither here: a gather that dithers its records is photon_gather()'s
   * (photon_gather_cuda()). */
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

/* The direct caustic (M3.11.T1) in this binary's own gathers: which classes of light a query's sum
 * keeps, as photon_gather_direct_init() and photon_gather_direct_keeps() decide for photon_gather().
 * A record's light is direct where the camera path is sharp (no PATH_RAY_PHOTON_CAMERA_BROAD) and
 * the record is (PHOTON_FLAG_CAUSTIC_DIRECT); the camera's part is folded into the bits, so a sum
 * tests only the record's. With PHOTON_SELECT_DIRECT_SUM the query sums the direct share apart,
 * by a second walk over its records that keeps the direct class only, formed as the sum it is a
 * share of (the same partials, a dropped record adding zero): so under the test filter that keeps
 * the direct class the two sums are equal bit for bit. Guiding's picks weigh every record, as the
 * CPU's credit does. With neither the direct pass nor the test filter (every render with the
 * defaults) no query is classed, and the gathers run their code of before, out of line from the
 * classed ones (M3.IQF: code beside the camera's hot path costs every path). */
#  define PHOTON_SELECT_DROP_INDIRECT 1u
#  define PHOTON_SELECT_DROP_DIRECT 2u
#  define PHOTON_SELECT_DIRECT_SUM 4u

/* Whether any query of the render can be classed (uniform over the launch). */
ccl_device_forceinline bool photon_gather_classes_on()
{
#  ifdef __PHOTON_CLASSES__
  return kernel_data.film.pass_caustics_direct != PASS_UNUSED ||
         (kernel_data.integrator.photon_class_debug &
          (PHOTON_CLASS_DEBUG_KEEP_DIRECT | PHOTON_CLASS_DEBUG_KEEP_INDIRECT)) != 0;
#  else
  /* The binaries without the classes (a render without the direct pass and the filter). */
  return false;
#  endif
}

/* The PHOTON_SELECT_* bits of a query whose camera path has the flags path_flag (0: not classed). */
ccl_device_forceinline uint photon_gather_select(const uint32_t path_flag)
{
  if (!photon_gather_classes_on()) {
    return 0u;
  }
  const int debug = kernel_data.integrator.photon_class_debug;
  const int filter = debug & (PHOTON_CLASS_DEBUG_KEEP_DIRECT | PHOTON_CLASS_DEBUG_KEEP_INDIRECT);
  const bool sum = kernel_data.film.pass_caustics_direct != PASS_UNUSED;
  if (!sum && filter == 0) {
    return 0u;
  }
  const bool camera_sharp = !(path_flag & PATH_RAY_PHOTON_CAMERA_BROAD) &&
                            !(debug & PHOTON_CLASS_DEBUG_ZERO);
  uint select = 0u;
  if (filter == PHOTON_CLASS_DEBUG_KEEP_DIRECT) {
    select = camera_sharp ? PHOTON_SELECT_DROP_INDIRECT :
                            (PHOTON_SELECT_DROP_INDIRECT | PHOTON_SELECT_DROP_DIRECT);
  }
  else if (filter != 0) {
    select = camera_sharp ? PHOTON_SELECT_DROP_DIRECT : 0u;
  }
  /* No direct share where the filter drops the direct class (photon_gather(): a record it doesn't
   * keep adds to no sum). */
  if (sum && camera_sharp && !(select & PHOTON_SELECT_DROP_DIRECT)) {
    select |= PHOTON_SELECT_DIRECT_SUM;
  }
  return select;
}

/* Whether a sum with the bits `select` keeps the record's light. */
ccl_device_forceinline bool photon_select_keeps(const uint select,
                                                const ccl_private KernelPhotonGPU &photon)
{
  return !(select & (photon_record_meta(photon).caustic_direct ? PHOTON_SELECT_DROP_DIRECT :
                                                                 PHOTON_SELECT_DROP_INDIRECT));
}

/* photon_fast_term() of a record that a sum with the bits `select` keeps, else zero. */
ccl_device_forceinline float3 photon_fast_term_kept(const ccl_private PhotonFastQuery *q,
                                                    const ccl_private KernelPhotonGPU &photon,
                                                    const uint select)
{
  return photon_select_keeps(select, photon) ? photon_fast_term(q, photon) : zero_float3();
}

/* Partial j of the query's sum: the compensated sum, in record order, of its visited records i
 * (counted among the visited ones: record r = offset + stride i of its cells' records in slot
 * order) with i mod 32 = j. Without a subset (stride 1) every record r with r mod 32 = j. */
#  ifdef __PHOTON_GUIDE__
/* Guiding's credit in the Lambertian gather (photon_caustics.h, PhotonGuideReservoir): a pick of
 * one visited record with probability x_i / S, x_i = the sum of |term_i|'s channels (three times
 * the CPU's average: as in the general pick, a product in `sum += x` could be fused into the add
 * in one loop and not in the other; photon_fast_pick_write() folds the third), kept per partial
 * sum and merged over the 32 partials in their order, so that a query's own thread and its warp
 * pick the same record. The picked record's term is formed again afterwards
 * (photon_fast_pick_value()), so the loops keep only S and an index. */
struct PhotonFastPick {
  uint rng;
  float sum;
  uint index;
};

ccl_device_forceinline void photon_fast_pick_init(ccl_private PhotonFastPick *p,
                                                  const uint seed,
                                                  const uint j)
{
  p->rng = hash_uint2(seed, j);
  p->sum = 0.0f;
  p->index = 0u;
}

/* One candidate of weight x (zero: never picked). */
ccl_device_forceinline void photon_fast_pick_add(ccl_private PhotonFastPick *p,
                                                 const float x,
                                                 const uint index)
{
  p->sum += x;
  p->rng = p->rng * 747796405u + 2891336453u;
  if (float(p->rng >> 8) * (1.0f / 16777216.0f) * p->sum < x) {
    p->index = index;
  }
}

/* The seed of a gather's picks: photon_guide_reservoir_init()'s. Read where the query is formed
 * (a deferred query keeps it, PhotonGatherDeferred::pick_seed): once the vertex has bounced, the
 * state's bounce is another, and a query's thread and its warp would pick by different seeds. */
ccl_device_forceinline uint photon_fast_pick_seed(const int state)
{
  return hash_uint3(INTEGRATOR_STATE(state, path, rng_pixel),
                    uint(INTEGRATOR_STATE(state, path, sample)),
                    uint(INTEGRATOR_STATE(state, path, bounce)) ^ 0x67756964u);
}

/* The picked record's credit into the path state (photon_guide_credit(); the credit kernel adds
 * it): V = (x k)^2 S / x', x = average(|term W|) as the CPU measures a photon, x' the weight it was
 * picked by, k the sum's scale (kernel area, subset stride) times the throughput. S and x' are both
 * sums over the channels, so their ratio is that of the averages and the third cancels. Its
 * expectation over the pick is the sum of (x_i k)^2, as on the CPU. */
ccl_device_forceinline void photon_fast_pick_write(const ccl_private PhotonFastQuery *q,
                                                   const float pick_sum,
                                                   const uint pick_index,
                                                   const Spectrum weight,
                                                   const Spectrum throughput,
                                                   const float scale,
                                                   const int state)
{
  if (!(pick_sum > 0.0f)) {
    return;
  }
  const KernelPhotonGPU photon = q->map->gpu_photons[pick_index];
  const float3 term = photon_fast_term(q, photon);
  const float x_pick = reduce_add(fabs(term));
  if (!(x_pick > 0.0f)) {
    return;
  }
  const float k = scale * average(fabs(throughput));
  const float x = average(fabs(term * weight)) * k;
  INTEGRATOR_STATE_WRITE(state, path, photon_guide_index) = pick_index;
  INTEGRATOR_STATE_WRITE(state, path, photon_guide_value) = x * x * (pick_sum / x_pick);
}
#  else
struct PhotonFastPick;
#  endif

/* classed: the sum keeps the classes of `select` (photon_gather_select()), the pick weighs every
 * record. */
template<bool guide, bool classed = false>
ccl_device_forceinline float3 photon_fast_lane_partial(const ccl_private PhotonFastQuery *q,
                                                       const uint j,
                                                       ccl_private PhotonFastPick *pick = nullptr,
                                                       const uint select = 0u)
{
  PhotonGatherSum sum;
  photon_gather_sum_init(&sum);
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
#  ifdef __PHOTON_GUIDE__
      if (guide) {
        const float3 term = photon_fast_term(q, photon);
        if (classed) {
          photon_gather_sum_add(&sum,
                                photon_select_keeps(select, photon) ? term : zero_float3());
        }
        else {
          photon_gather_sum_add(&sum, term);
        }
        photon_fast_pick_add(pick, reduce_add(fabs(term)), k);
        continue;
      }
#  endif
      if (classed) {
        photon_gather_sum_add(&sum, photon_fast_term_kept(q, photon, select));
        continue;
      }
      photon_gather_sum_add(&sum, photon_fast_term(q, photon));
    }
    base += len;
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

#  ifdef __PHOTON_GUIDE__
/* The query's sum formed by its own thread, with the pick: *r_pick_sum is S (zero: no pick) and
 * *r_pick_index the picked record. The partials and their merge are the warp's
 * (photon_gather_deferred_finish()), value for value. classed: as photon_fast_lane_partial(). */
template<bool classed>
ccl_device_forceinline float3 photon_fast_sum_thread_pick_body(const ccl_private PhotonFastQuery *q,
                                                               const uint num_records,
                                                               const uint seed,
                                                               ccl_private float *r_pick_sum,
                                                               ccl_private uint *r_pick_index,
                                                               const uint select)
{
  PhotonPairwiseSum tree;
  PhotonFastPick merged;
  photon_fast_pick_init(&merged, seed, 32u);
  uint index = 0u;
  if (num_records <= 32u && q->stride == 1u) {
    /* One record per partial (photon_fast_sum_thread()): partial p's pick is its record, and
     * the partials past the records are empty; the merge still takes its 32 steps. */
    uint p = 0;
#  pragma unroll
    for (int s = 0; s < 8; s++) {
      for (uint k = q->begin[s]; k < q->end[s]; k++, p++) {
        const KernelPhotonGPU photon = q->map->gpu_photons[k];
        const float3 term = photon_fast_term(q, photon);
        if (classed) {
          photon_pairwise_push(
              &tree, p, zero_float3() + (photon_select_keeps(select, photon) ? term : zero_float3()));
        }
        else {
          photon_pairwise_push(&tree, p, zero_float3() + term);
        }
        const uint before = merged.index;
        merged.index = 0xffffffffu;
        photon_fast_pick_add(&merged, reduce_add(fabs(term)), p);
        if (merged.index == p) {
          index = k;
        }
        else {
          merged.index = before;
        }
      }
    }
    for (; p < 32u; p++) {
      photon_fast_pick_add(&merged, 0.0f, p);
    }
    *r_pick_sum = merged.sum;
    *r_pick_index = index;
    return photon_pairwise_finish(&tree, num_records);
  }
  for (uint j = 0; j < 32u; j++) {
    PhotonFastPick pick;
    photon_fast_pick_init(&pick, seed, j);
    photon_pairwise_push(&tree, j, photon_fast_lane_partial<true, classed>(q, j, &pick, select));
    const uint before = merged.index;
    merged.index = 0xffffffffu;
    photon_fast_pick_add(&merged, pick.sum, j);
    if (merged.index == j) {
      index = pick.index;
    }
    else {
      merged.index = before;
    }
  }
  *r_pick_sum = merged.sum;
  *r_pick_index = index;
  return tree.root;
}

/* Out of line, each: the default one keeps its signature and code of before (M3.11.T1). */
ccl_device_noinline float3 photon_fast_sum_thread_pick(const ccl_private PhotonFastQuery *q,
                                                       const uint num_records,
                                                       const uint seed,
                                                       ccl_private float *r_pick_sum,
                                                       ccl_private uint *r_pick_index)
{
  return photon_fast_sum_thread_pick_body<false>(
      q, num_records, seed, r_pick_sum, r_pick_index, 0u);
}

ccl_device_noinline float3 photon_fast_sum_thread_pick_classed(const ccl_private PhotonFastQuery *q,
                                                               const uint num_records,
                                                               const uint seed,
                                                               ccl_private float *r_pick_sum,
                                                               ccl_private uint *r_pick_index,
                                                               const uint select)
{
  return photon_fast_sum_thread_pick_body<true>(
      q, num_records, seed, r_pick_sum, r_pick_index, select);
}
#  endif

/* The query's sum formed by its own thread. classed: as photon_fast_lane_partial(). */
template<bool classed = false>
ccl_device_forceinline float3 photon_fast_sum_thread(const ccl_private PhotonFastQuery *q,
                                                     const uint num_records,
                                                     const uint select = 0u)
{
  PhotonPairwiseSum tree;
  if (num_records <= 32u && q->stride == 1u) {
    /* One record per partial: the partial is 0 + its term, as its compensated sum gives it. */
    uint p = 0;
#  pragma unroll
    for (int s = 0; s < 8; s++) {
      for (uint k = q->begin[s]; k < q->end[s]; k++, p++) {
        const KernelPhotonGPU photon = q->map->gpu_photons[k];
        if (classed) {
          photon_pairwise_push(&tree, p, zero_float3() + photon_fast_term_kept(q, photon, select));
          continue;
        }
        photon_pairwise_push(&tree, p, zero_float3() + photon_fast_term(q, photon));
      }
    }
    return photon_pairwise_finish(&tree, num_records);
  }
  for (uint j = 0; j < 32u; j++) {
    photon_pairwise_push(&tree, j, photon_fast_lane_partial<false, classed>(q, j, nullptr, select));
  }
  return tree.root;
}

/* PHOTON_GATHER_MODE_FAST: a plain compensated sum in record order. classed: as
 * photon_fast_lane_partial(). */
template<bool classed = false>
ccl_device_forceinline float3 photon_fast_sum_sequential(const ccl_private PhotonFastQuery *q,
                                                         const uint select = 0u)
{
  PhotonGatherSum sum;
  photon_gather_sum_init(&sum);
  uint base = 0;
#  pragma unroll
  for (int s = 0; s < 8; s++) {
    const uint len = q->end[s] - q->begin[s];
    for (uint k = q->begin[s] + photon_gather_subset_first(base, q->offset, q->stride, len);
         k < q->end[s];
         k += q->stride)
    {
      const KernelPhotonGPU photon = q->map->gpu_photons[k];
      if (classed) {
        photon_gather_sum_add(&sum, photon_fast_term_kept(q, photon, select));
        continue;
      }
      photon_gather_sum_add(&sum, photon_fast_term(q, photon));
    }
    base += len;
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

/* Write a deferred gather's sum S, as photon_gather_write() writes photon_gather()'s result
 * without light passes and light groups. direct (a classed query, M3.11.T1): S_direct, the direct
 * caustic's share of S, goes to the direct pass by the Caustics pass's weights, as
 * photon_gather_write() writes L_direct. */
template<bool direct = false>
ccl_device_forceinline void photon_fast_write(const ccl_global KernelPhotonMap *map,
                                              const float inv_kernel_area,
                                              const float3 S,
                                              const Spectrum weight,
                                              const Spectrum throughput,
                                              const uint32_t visibility,
                                              const uint32_t path_flag,
                                              const int sample,
                                              const int pixel_index,
                                              const int state,
                                              ccl_global float *buffer,
                                              const float3 S_direct = zero_float3())
{
  const Spectrum L = rgb_to_spectrum(S) * weight * inv_kernel_area;
  const Spectrum L_direct = direct ? rgb_to_spectrum(S_direct) * weight * inv_kernel_area :
                                     zero_spectrum();
  if (is_zero(L) && (!direct || is_zero(L_direct))) {
    return;
  }
  /* The photon budget's caustic pixels, as photon_gather_write(). */
  if (map->caustic_pixels != nullptr) {
    map->caustic_pixels[pixel_index] = 1;
  }
  /* Noise Threshold's probe test (M3.STF), as photon_gather_write(): no light passes here. */
  if (kernel_data.film.pass_photon_nt != PASS_UNUSED) {
    float probe = (path_flag & PATH_RAY_PHOTON_NT_PROBE) ?
                      INTEGRATOR_STATE(state, path, photon_probe) :
                      0.0f;
    if (!photon_nt_write(nullptr,
                         map,
                         PathRayVisibility(visibility),
                         path_flag,
                         &probe,
                         throughput * L * map->intensity,
                         direct ? throughput * L_direct * map->intensity : zero_spectrum(),
                         buffer))
    {
      INTEGRATOR_STATE_WRITE(state, path, photon_probe) = probe;
    }
    return;
  }
  Spectrum contribution = throughput * L;
  if (map->intensity != 1.0f) {
    contribution *= map->intensity;
  }
  contribution = ensure_finite(contribution);
  photon_film_write_combined(
      nullptr, PathRayVisibility(visibility), path_flag, sample, contribution, buffer);
  if (kernel_data.film.pass_caustics != PASS_UNUSED) {
    film_write_pass_spectrum(buffer + kernel_data.film.pass_caustics, contribution);
  }
  /* Matte paths only in a scene with a shadow catcher (photon_direct_pass_write()). */
  if (direct && photon_direct_pass_write(nullptr, path_flag)) {
    Spectrum contribution_direct = throughput * L_direct;
    if (map->intensity != 1.0f) {
      contribution_direct *= map->intensity;
    }
    film_write_pass_spectrum(buffer + kernel_data.film.pass_caustics_direct,
                             ensure_finite(contribution_direct));
  }
}

template<bool direct = false>
ccl_device_forceinline void photon_gather_deferred_write(const ccl_private PhotonGatherDeferred *d,
                                                         const float3 S,
                                                         const float3 S_direct = zero_float3())
{
  photon_fast_write<direct>(d->map,
                            d->inv_kernel_area,
                            S,
                            d->weight,
                            d->throughput,
                            d->visibility,
                            d->path_flag,
                            d->sample,
                            d->pixel_index,
                            d->state,
                            d->buffer,
                            S_direct);
}

/* A classed Lambertian query's sums by its own thread (M3.11.T1): S of the classes it keeps, with
 * Guiding's pick where `pick` (the map is counted, not PHOTON_GATHER_MODE_FAST), and the direct
 * share S_direct where its bits ask for it. */
struct PhotonFastClassSums {
  float3 S;
  float3 S_direct;
  float pick_sum;
  uint pick_index;
};

/* Inlined only into the classed variants of the gathers, which are out of line
 * (photon_gather_cuda_classes(), photon_gather_deferred_finish_classes()): the default gathers keep
 * their code, registers and stack. */
ccl_device_forceinline PhotonFastClassSums photon_fast_sum_classes(const ccl_private PhotonFastQuery *q,
                                                                const uint num_records,
                                                                const int mode,
                                                                const uint select,
                                                                const bool pick,
                                                                const uint seed)
{
  PhotonFastClassSums r;
  r.pick_sum = 0.0f;
  r.pick_index = 0u;
  r.S_direct = zero_float3();
#  ifdef __PHOTON_GUIDE__
  if (pick && mode != PHOTON_GATHER_MODE_FAST) {
    r.S = photon_fast_sum_thread_pick_classed(
        q, num_records, seed, &r.pick_sum, &r.pick_index, select);
  }
  else
#  endif
  {
    r.S = (mode == PHOTON_GATHER_MODE_FAST) ? photon_fast_sum_sequential<true>(q, select) :
                                              photon_fast_sum_thread<true>(q, num_records, select);
  }
  if (select & PHOTON_SELECT_DIRECT_SUM) {
    r.S_direct = (mode == PHOTON_GATHER_MODE_FAST) ?
                     photon_fast_sum_sequential<true>(q, PHOTON_SELECT_DROP_INDIRECT) :
                     photon_fast_sum_thread<true>(q, num_records, PHOTON_SELECT_DROP_INDIRECT);
  }
  return r;
}

/* The same for the warp's query b, broadcast to every lane (the whole warp calls it, converged):
 * as photon_gather_deferred_finish()'s warp sums, in every lane. */
ccl_device_forceinline PhotonFastClassSums photon_fast_warp_classes(const ccl_private PhotonFastQuery *b,
                                                                 const uint lane,
                                                                 const uint select,
                                                                 const uint seed)
{
  PhotonFastClassSums r;
  r.pick_sum = 0.0f;
  r.pick_index = 0u;
  r.S_direct = zero_float3();
#  ifdef __PHOTON_GUIDE__
  if (b->map->guide_share != nullptr) {
    PhotonFastPick pick;
    photon_fast_pick_init(&pick, seed, lane);
    r.S = photon_warp_pairwise_sum(photon_fast_lane_partial<true, true>(b, lane, &pick, select));
    PhotonFastPick merged;
    photon_fast_pick_init(&merged, seed, 32u);
    uint winner = 0u;
#    pragma unroll
    for (int j = 0; j < 32; j++) {
      const uint before = merged.index;
      merged.index = 0xffffffffu;
      photon_fast_pick_add(&merged, __shfl_sync(0xffffffffu, pick.sum, j), uint(j));
      if (merged.index == uint(j)) {
        winner = uint(j);
      }
      else {
        merged.index = before;
      }
    }
    r.pick_sum = merged.sum;
    r.pick_index = __shfl_sync(0xffffffffu, pick.index, int(winner));
  }
  else
#  endif
  {
    r.S = photon_warp_pairwise_sum(photon_fast_lane_partial<false, true>(b, lane, nullptr, select));
  }
  if (select & PHOTON_SELECT_DIRECT_SUM) {
    r.S_direct = photon_warp_pairwise_sum(
        photon_fast_lane_partial<false, true>(b, lane, nullptr, PHOTON_SELECT_DROP_INDIRECT));
  }
  return r;
}

/* A classed Lambertian query gathered by its own thread, with its writes (photon_gather_cuda()). */
ccl_device_forceinline void photon_fast_gather_classes(const ccl_private PhotonFastQuery *q,
                                                    const uint num_records,
                                                    const int mode,
                                                    const uint select,
                                                    const float inv_kernel_area,
                                                    const Spectrum weight,
                                                    const Spectrum throughput,
                                                    const uint32_t path_flag,
                                                    const int state,
                                                    ccl_global float *buffer)
{
#  ifdef __PHOTON_GUIDE__
  const bool pick = q->map->guide_share != nullptr;
  const PhotonFastClassSums r = photon_fast_sum_classes(
      q, num_records, mode, select, pick, pick ? photon_fast_pick_seed(state) : 0u);
  photon_fast_pick_write(
      q, r.pick_sum, r.pick_index, weight, throughput, inv_kernel_area * float(q->stride), state);
#  else
  const PhotonFastClassSums r = photon_fast_sum_classes(q, num_records, mode, select, false, 0u);
#  endif
  /* The subset's weight (exactly the sum without a subset). */
  photon_fast_write<true>(q->map,
                          inv_kernel_area,
                          r.S * float(q->stride),
                          weight,
                          throughput,
                          uint32_t(INTEGRATOR_STATE(state, path, visibility)),
                          path_flag,
                          INTEGRATOR_STATE(state, path, sample),
                          INTEGRATOR_STATE(state, path, render_pixel_index),
                          state,
                          buffer,
                          r.S_direct * float(q->stride));
}

#  ifdef __KERNEL_CUDA_PHOTON_COOP__
/* --------------------------------------------------------------------------------------------
 * The general gather (M3.VPF-B; see the top of this file), in the coop binary only. */

/* What photon_gather()'s tests of a record read of its query: passed by value. */
struct PhotonGeneralTests {
  float3 P;
  float3 Ng;
  float half_thickness;
  float radius_sq;
  /* photon_gather_dithers() of P and radius_sq: set once where the tests are made, read per
   * record. */
  int dither;
  int camera_above;
  int has_rough;
  const ccl_global KernelPhotonMap *map;
  PhotonGatherBounces camera;
};

/* A general query: its tests, and its cells' record ranges with the subset it visits. */
struct PhotonGeneralQuery {
  PhotonGeneralTests t;
  uint begin[8];
  uint end[8];
  uint stride;
  uint offset;
};

/* The warp's copy of the general query it gathers, in its slot (PhotonGeneralPool): the query,
 * a ShaderData holding what photon_general_term() reads of it (N, Ng, wi, type, object,
 * shader_flag, num_closure; the other members are left unset) with its closures, the candidates'
 * queue. */
#    define PHOTON_GENERAL_VIEW_BYTES \
      (offsetof(ShaderData, closure) + PHOTON_GENERAL_MAX_SLOTS * sizeof(ShaderClosure))
#    define PHOTON_GENERAL_QUEUE 64
struct PhotonGeneralShared {
  PhotonGeneralQuery q;
  int4 view[(PHOTON_GENERAL_VIEW_BYTES + 15) / 16];
  uint queue[PHOTON_GENERAL_QUEUE];
};

/* The warps' copies of their general queries live in device memory, num_slots of them, each
 * claimed by one warp for its photon_general_finish() and given back after (M3.IQF). Not in
 * shared memory: a static __shared__ array in integrator_shade_surface_photon() makes the driver
 * set aside shared memory on every SM for every launch of the camera's surface shading, general
 * receivers or not, and that space comes out of the L1 cache holding the kernel's large
 * per-thread stack (16 KB per block cost the camera part 13% on the 4070 Ti). Set by the host
 * (CUDADevice::load_photon_kernels()) with one slot per warp that can be resident running that
 * kernel, so a warp never waits for one; with fewer, warps would wait for each other but never
 * deadlock (a warp holding a slot waits for nothing). */
struct PhotonGeneralPool {
  ccl_global PhotonGeneralShared *slots;
  ccl_global uint *used;
  uint num_slots;
};
__constant__ PhotonGeneralPool kernel_photon_general_pool;
/* The size of a slot, read by the host by this plain name (CUDADevice::photon_alloc_general_pool(),
 * cuModuleGetGlobal): external C linkage, so that no compiler mangles it or drops it as an unused
 * internal constant (M3.5.GF, gate review A-n1). */
extern "C" __device__ const uint kernel_photon_general_slot_bytes = sizeof(PhotonGeneralShared);

/* A free slot for the warp (lane 0 claims it; every lane of the converged warp calls this). */
ccl_device_forceinline uint photon_general_claim(const uint lane)
{
  const uint n = kernel_photon_general_pool.num_slots;
  uint slot = 0u;
  if (lane == 0u) {
    slot = (blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5)) % n;
    while (atomicCAS(kernel_photon_general_pool.used + slot, 0u, 1u) != 0u) {
      slot = (slot + 1u == n) ? 0u : slot + 1u;
    }
    /* The previous holder's writes come before this warp's. */
    __threadfence();
  }
  slot = __shfl_sync(0xffffffffu, slot, 0);
  __syncwarp();
  return slot;
}

/* The warp's slot back to the pool, after every lane's last access to it. */
ccl_device_forceinline void photon_general_release(const uint slot, const uint lane)
{
  __threadfence();
  __syncwarp();
  if (lane == 0u) {
    atomicExch(kernel_photon_general_pool.used + slot, 0u);
  }
}

/* Slots of sc's Fresnel data (closure_alloc_extra()), -1 for data the copy can't carry. */
ccl_device_forceinline int photon_general_extra_slots(const ccl_private ShaderClosure *sc)
{
  if (!CLOSURE_IS_BSDF_MICROFACET(sc->type)) {
    return 0;
  }
  size_t size = 0;
  switch (((const ccl_private MicrofacetBsdf *)sc)->fresnel_type) {
    case MicrofacetFresnel::NONE:
    case MicrofacetFresnel::DIELECTRIC:
      return 0;
    case MicrofacetFresnel::DIELECTRIC_TINT:
      size = sizeof(FresnelDielectricTint);
      break;
    case MicrofacetFresnel::CONDUCTOR:
      size = sizeof(FresnelConductor);
      break;
    case MicrofacetFresnel::GENERALIZED_SCHLICK:
      size = sizeof(FresnelGeneralizedSchlick);
      break;
    case MicrofacetFresnel::F82_TINT:
      size = sizeof(FresnelF82Tint);
      break;
    default:
      return -1;
  }
  return int((size + sizeof(ShaderClosure) - 1) / sizeof(ShaderClosure));
}

/* The slots a deferred query needs for sd's BSDF closures and their Fresnel data, -1 if one of
 * them reads more than the copy holds (hair, ramps: data outside the closure, or ShaderData
 * members photon_general_term() doesn't copy). */
ccl_device_forceinline int photon_general_slots(const ccl_private ShaderData *sd)
{
  int num = 0;
  for (int i = 0; i < sd->num_closure; i++) {
    const ccl_private ShaderClosure *sc = &sd->closure[i];
    if (!CLOSURE_IS_BSDF(sc->type)) {
      continue;
    }
    if (sc->type == CLOSURE_BSDF_HAIR_CHIANG_ID || sc->type == CLOSURE_BSDF_HAIR_HUANG_ID ||
        sc->type == CLOSURE_BSDF_PHONG_RAMP_ID || sc->type == CLOSURE_BSDF_DIFFUSE_RAMP_ID)
    {
      return -1;
    }
    const int extra = photon_general_extra_slots(sc);
    if (extra < 0) {
      return -1;
    }
    num += 1 + extra;
  }
  return num;
}

/* photon_gather()'s tests of a record before its closures, in its order: the disk, the same
 * surface, a direction off the surface, the bounce limits and ray visibility of the receiver's
 * diffuse and rough bounces. A record that passes is a candidate. */
ccl_device_forceinline bool photon_general_test(KernelGlobals kg,
                                                const ccl_private PhotonGeneralTests &t,
                                                const ccl_private KernelPhotonGPU &photon,
                                                ccl_private bool *r_allow_diffuse,
                                                ccl_private bool *r_allow_rough,
                                                ccl_private float *r_cos_g)
{
  const float3 d = photon_record_P(photon) - t.P;
  /* Far from the origin the record's position is dithered and the disk is measured in the
   * receiver's plane, as in photon_gather(). */
  const float dist_sq = t.dither ? photon_gather_dither_dist_sq(photon_record_P(photon),
                                                                d,
                                                                t.Ng,
                                                                t.radius_sq,
                                                                t.map->dither_seed) :
                                   dot(d, d);
  if (dist_sq > t.radius_sq) {
    return false;
  }
  const float3 photon_N = photon_record_N(photon);
  const float cos_n = dot(photon_N, t.Ng);
  if (fabsf(cos_n) < 0.9f) {
    return false;
  }
  const float3 photon_N_aligned = (cos_n < 0.0f) ? -photon_N : photon_N;
  const float max_plane_distance = t.half_thickness +
                                   sqrtf(dist_sq * len_squared(photon_N_aligned - t.Ng));
  if (fabsf(dot(d, t.Ng)) > max_plane_distance) {
    return false;
  }
  const float3 wo = photon_record_wi(photon);
  const float cos_NgO = dot(t.Ng, wo);
  const float cos_g = fabsf(cos_NgO);
  if (cos_g <= 1e-4f) {
    return false;
  }
  const bool receiver_transmits = (cos_NgO > 0.0f) != (t.camera_above != 0);
  const PhotonRecordMeta meta = photon_record_meta(photon);
  const bool allow_diffuse = photon_gather_bounces_allow(
      kg,
      t.map,
      &t.camera,
      meta,
      receiver_transmits ? PHOTON_RECEIVER_TRANSMIT : PHOTON_RECEIVER_REFLECT);
  /* The direct part only for rough lobes (M3.IQF), as photon_gather(). */
  const bool allow_rough = t.has_rough && meta.direct && !receiver_transmits &&
                           photon_gather_bounces_allow(
                               kg, t.map, &t.camera, meta, PHOTON_RECEIVER_GLOSSY);
  *r_allow_diffuse = allow_diffuse;
  *r_allow_rough = allow_rough;
  *r_cos_g = cos_g;
  return allow_diffuse || allow_rough;
}

/* Record k's term in the general query's sum: photon_gather()'s, from the receiver's closures in
 * sd (the vertex's own, or the warp's copy). Out of line, so that the thread and the warp form
 * every term with the same instructions. */
ccl_device_noinline Spectrum photon_general_term(KernelGlobals kg,
                                                 ccl_private ShaderData *sd,
                                                 const PhotonGeneralTests t,
                                                 const uint k)
{
  const KernelPhotonGPU photon = t.map->gpu_photons[k];
  bool allow_diffuse;
  bool allow_rough;
  float cos_g;
  if (!photon_general_test(kg, t, photon, &allow_diffuse, &allow_rough, &cos_g)) {
    return zero_spectrum();
  }
  const float3 wo = photon_record_wi(photon);
  Spectrum eval_all = zero_spectrum();
  float pdf_all = 0.0f;
  float pdf_diffuse = 0.0f;
  for (int i = 0; i < sd->num_closure; i++) {
    const ccl_private ShaderClosure *sc = &sd->closure[i];
    if (!CLOSURE_IS_BSDF(sc->type)) {
      continue;
    }
    float pdf = 0.0f;
    const Spectrum eval = bsdf_eval(kg, sd, sc, wo, &pdf);
    if (pdf == 0.0f) {
      continue;
    }
    eval_all += eval * sc->weight;
    pdf_all += pdf * sc->sample_weight;
    if (photon_closure_is_diffuse(sc->type) ?
            (allow_diffuse && photon_closure_can_sample(sd, sc, wo)) :
            (allow_rough && photon_closure_is_rough(kg, sc) &&
             photon_rough_can_sample(sd, sc, wo)))
    {
      pdf_diffuse += pdf * sc->sample_weight;
    }
  }
  if (pdf_diffuse == 0.0f) {
    return zero_spectrum();
  }
  const Spectrum power = rgb_to_spectrum(photon_record_power(photon));
  return eval_all * (pdf_diffuse / (pdf_all * cos_g)) * power;
}

/* photon_general_term() of a record that a sum with the bits `select` keeps, else zero
 * (photon_gather_select(), M3.11.T1). */
ccl_device_forceinline Spectrum photon_general_term_kept(KernelGlobals kg,
                                                         ccl_private ShaderData *sd,
                                                         const PhotonGeneralTests t,
                                                         const uint k,
                                                         const uint select)
{
  const KernelPhotonGPU photon = t.map->gpu_photons[k];
  return photon_select_keeps(select, photon) ? photon_general_term(kg, sd, t, k) :
                                               zero_spectrum();
}

/* Whether record k of the query is a candidate. */
ccl_device_forceinline bool photon_general_candidate(KernelGlobals kg,
                                                     const ccl_private PhotonGeneralTests &t,
                                                     const uint k)
{
  const KernelPhotonGPU photon = t.map->gpu_photons[k];
  bool allow_diffuse;
  bool allow_rough;
  float cos_g;
  return photon_general_test(kg, t, photon, &allow_diffuse, &allow_rough, &cos_g);
}

/* The query's sum formed by its own thread from sd: candidate p to partial p mod 32. classed: the
 * sum keeps the classes of `select` (photon_gather_select()), every candidate keeping its
 * partial. */
template<bool classed = false>
ccl_device_forceinline float3 photon_general_sum_thread(KernelGlobals kg,
                                                        ccl_private ShaderData *sd,
                                                        const ccl_private PhotonGeneralQuery *q,
                                                        const uint num_records,
                                                        const uint select = 0u)
{
  PhotonPairwiseSum tree;
  if (num_records <= 32u) {
    /* At most one candidate per partial: the partial is 0 + its term, as its compensated sum
     * gives it. */
    uint p = 0;
    uint base = 0;
    for (int s = 0; s < 8; s++) {
      const uint len = q->end[s] - q->begin[s];
      for (uint k = q->begin[s] + photon_gather_subset_first(base, q->offset, q->stride, len);
           k < q->end[s];
           k += q->stride)
      {
        if (photon_general_candidate(kg, q->t, k)) {
          if (classed) {
            photon_pairwise_push(
                &tree, p, zero_float3() + photon_general_term_kept(kg, sd, q->t, k, select));
          }
          else {
            photon_pairwise_push(&tree, p, zero_float3() + photon_general_term(kg, sd, q->t, k));
          }
          p++;
        }
      }
      base += len;
    }
    return photon_pairwise_finish(&tree, p);
  }
  for (uint j = 0; j < 32u; j++) {
    PhotonGatherSum sum;
    photon_gather_sum_init(&sum);
    uint rank = 0;
    uint base = 0;
    for (int s = 0; s < 8; s++) {
      const uint len = q->end[s] - q->begin[s];
      for (uint k = q->begin[s] + photon_gather_subset_first(base, q->offset, q->stride, len);
           k < q->end[s];
           k += q->stride)
      {
        if (photon_general_candidate(kg, q->t, k)) {
          if ((rank & 31u) == j) {
            if (classed) {
              photon_gather_sum_add(&sum, photon_general_term_kept(kg, sd, q->t, k, select));
            }
            else {
              photon_gather_sum_add(&sum, photon_general_term(kg, sd, q->t, k));
            }
          }
          rank++;
        }
      }
      base += len;
    }
    photon_pairwise_push(&tree, j, photon_gather_sum_get(&sum));
  }
  return tree.root;
}

/* The warp's sum of the query in sh (the whole warp calls it, converged): each step the lanes test
 * 32 consecutive visited records, the candidates join the queue in visited order, and every 32
 * queued candidates are evaluated at once, candidate p by lane p mod 32 into its partial. classed:
 * as photon_general_sum_thread(). */
template<bool classed = false>
ccl_device_forceinline float3 photon_general_sum_warp(KernelGlobals kg,
                                                      ccl_private PhotonGeneralShared *sh,
                                                      const uint lane,
                                                      const uint select = 0u)
{
  const uint full = 0xffffffffu;
  const uint lanes_below = (1u << lane) - 1u;
  ccl_private ShaderData *sd = (ccl_private ShaderData *)sh->view;
  const PhotonGeneralTests t = sh->q.t;
  const uint stride = sh->q.stride;
  const uint step = 32u * stride;
  PhotonGatherSum partial;
  photon_gather_sum_init(&partial);
  /* The queue: candidates head .. head + count - 1 (head a multiple of 32). */
  uint head = 0;
  uint count = 0;
  uint base = 0;
  for (int s = 0; s < 8; s++) {
    const uint begin = sh->q.begin[s];
    const uint end = sh->q.end[s];
    const uint len = end - begin;
    const uint skip = photon_gather_subset_first(base, sh->q.offset, stride, len);
    base += len;
    for (uint k0 = begin + skip; k0 < end; k0 += step) {
      const uint k = k0 + stride * lane;
      const bool candidate = (k < end) && photon_general_candidate(kg, t, k);
      const uint ballot = __ballot_sync(full, candidate);
      if (candidate) {
        sh->queue[(head + count + __popc(ballot & lanes_below)) % PHOTON_GENERAL_QUEUE] = k;
      }
      count += __popc(ballot);
      __syncwarp();
      if (count >= 32u) {
        const uint kk = sh->queue[(head + lane) % PHOTON_GENERAL_QUEUE];
        if (classed) {
          photon_gather_sum_add(&partial, photon_general_term_kept(kg, sd, t, kk, select));
        }
        else {
          photon_gather_sum_add(&partial, photon_general_term(kg, sd, t, kk));
        }
        head += 32u;
        count -= 32u;
        __syncwarp();
      }
    }
  }
  if (lane < count) {
    if (classed) {
      photon_gather_sum_add(
          &partial,
          photon_general_term_kept(
              kg, sd, t, sh->queue[(head + lane) % PHOTON_GENERAL_QUEUE], select));
    }
    else {
      photon_gather_sum_add(
          &partial,
          photon_general_term(kg, sd, t, sh->queue[(head + lane) % PHOTON_GENERAL_QUEUE]));
    }
  }
  return photon_warp_pairwise_sum(photon_gather_sum_get(&partial));
}

#    ifdef __PHOTON_GUIDE__
/* Guiding's credit in the general gather (photon_caustics.h, PhotonGuideReservoir; the Lambertian
 * gather's is PhotonFastPick): a pick of one candidate with probability x_i / S, kept per partial
 * sum and merged over the 32 partials in their order, so that a query's own thread and its warp
 * pick the same record. A general term can't be formed again cheaply, so the pick keeps the
 * picked candidate's x beside its index.
 *
 * x_i is the sum of |term_i|'s channels, three times the average that the CPU weighs a photon by:
 * the third is taken once, after the loops (photon_general_pick_write()). With the average in the
 * loops, `sum += x` would hold a product that the compiler may fuse into the add in one of the
 * two loops and not in the other, and the thread and the warp could pick differently. */
struct PhotonGeneralPick {
  uint rng;
  float sum;
  uint index;
  float x;
};

ccl_device_forceinline void photon_general_pick_init(ccl_private PhotonGeneralPick *p,
                                                     const uint seed,
                                                     const uint j)
{
  p->rng = hash_uint2(seed, j);
  p->sum = 0.0f;
  p->index = 0u;
  p->x = 0.0f;
}

/* One candidate of weight x (zero: never picked): true where it is picked. */
ccl_device_forceinline bool photon_general_pick_add(ccl_private PhotonGeneralPick *p,
                                                    const float x,
                                                    const uint index)
{
  p->sum += x;
  p->rng = p->rng * 747796405u + 2891336453u;
  if (float(p->rng >> 8) * (1.0f / 16777216.0f) * p->sum < x) {
    p->index = index;
    p->x = x;
    return true;
  }
  return false;
}

ccl_device_forceinline float photon_general_pick_weight(const Spectrum term)
{
  return reduce_add(fabs(term));
}

/* photon_general_sum_thread() with the pick: r_pick->sum is S (zero: no pick), r_pick->index the
 * picked record and r_pick->x its weight. The partials and their merge are the warp's
 * (photon_general_sum_warp_pick()), value for value. classed: the sum as
 * photon_general_sum_thread()'s, the pick weighing every candidate. */
template<bool classed>
ccl_device_forceinline float3 photon_general_sum_thread_pick_body(
    KernelGlobals kg,
    ccl_private ShaderData *sd,
    const ccl_private PhotonGeneralQuery *q,
    const uint num_records,
    const uint seed,
    ccl_private PhotonGeneralPick *r_pick,
    const uint select)
{
  PhotonPairwiseSum tree;
  PhotonGeneralPick merged;
  photon_general_pick_init(&merged, seed, 32u);
  r_pick->index = 0u;
  r_pick->x = 0.0f;
  if (num_records <= 32u) {
    /* At most one candidate per partial (photon_general_sum_thread()): partial p's pick is its
     * candidate, and the partials past the candidates are empty; the merge still takes its 32
     * steps. */
    uint p = 0;
    uint base = 0;
    for (int s = 0; s < 8; s++) {
      const uint len = q->end[s] - q->begin[s];
      for (uint k = q->begin[s] + photon_gather_subset_first(base, q->offset, q->stride, len);
           k < q->end[s];
           k += q->stride)
      {
        if (photon_general_candidate(kg, q->t, k)) {
          const Spectrum term = photon_general_term(kg, sd, q->t, k);
          if (classed) {
            photon_pairwise_push(&tree,
                                 p,
                                 zero_float3() + (photon_select_keeps(select, q->t.map->gpu_photons[k]) ?
                                                      term :
                                                      zero_spectrum()));
          }
          else {
            photon_pairwise_push(&tree, p, zero_float3() + term);
          }
          const float x = photon_general_pick_weight(term);
          if (photon_general_pick_add(&merged, x, p)) {
            r_pick->index = k;
            r_pick->x = x;
          }
          p++;
        }
      }
      base += len;
    }
    const uint num_candidates = p;
    for (; p < 32u; p++) {
      photon_general_pick_add(&merged, 0.0f, p);
    }
    r_pick->sum = merged.sum;
    return photon_pairwise_finish(&tree, num_candidates);
  }
  for (uint j = 0; j < 32u; j++) {
    PhotonGatherSum sum;
    photon_gather_sum_init(&sum);
    PhotonGeneralPick pick;
    photon_general_pick_init(&pick, seed, j);
    uint rank = 0;
    uint base = 0;
    for (int s = 0; s < 8; s++) {
      const uint len = q->end[s] - q->begin[s];
      for (uint k = q->begin[s] + photon_gather_subset_first(base, q->offset, q->stride, len);
           k < q->end[s];
           k += q->stride)
      {
        if (photon_general_candidate(kg, q->t, k)) {
          if ((rank & 31u) == j) {
            const Spectrum term = photon_general_term(kg, sd, q->t, k);
            if (classed) {
              photon_gather_sum_add(
                  &sum,
                  photon_select_keeps(select, q->t.map->gpu_photons[k]) ? term : zero_spectrum());
            }
            else {
              photon_gather_sum_add(&sum, term);
            }
            photon_general_pick_add(&pick, photon_general_pick_weight(term), k);
          }
          rank++;
        }
      }
      base += len;
    }
    photon_pairwise_push(&tree, j, photon_gather_sum_get(&sum));
    if (photon_general_pick_add(&merged, pick.sum, j)) {
      r_pick->index = pick.index;
      r_pick->x = pick.x;
    }
  }
  r_pick->sum = merged.sum;
  return tree.root;
}

/* Out of line, each: the default one keeps its signature and code of before (M3.11.T1). */
ccl_device_noinline float3 photon_general_sum_thread_pick(KernelGlobals kg,
                                                          ccl_private ShaderData *sd,
                                                          const ccl_private PhotonGeneralQuery *q,
                                                          const uint num_records,
                                                          const uint seed,
                                                          ccl_private PhotonGeneralPick *r_pick)
{
  return photon_general_sum_thread_pick_body<false>(kg, sd, q, num_records, seed, r_pick, 0u);
}

ccl_device_noinline float3 photon_general_sum_thread_pick_classed(
    KernelGlobals kg,
    ccl_private ShaderData *sd,
    const ccl_private PhotonGeneralQuery *q,
    const uint num_records,
    const uint seed,
    ccl_private PhotonGeneralPick *r_pick,
    const uint select)
{
  return photon_general_sum_thread_pick_body<true>(kg, sd, q, num_records, seed, r_pick, select);
}

/* photon_general_sum_warp() with the pick: lane j keeps partial j's pick, and every lane merges
 * the 32 picks in the order of j (photon_general_sum_thread_pick()), so *r_pick is the query's in
 * every lane. `seed` is the query's (photon_fast_pick_seed() of its path state). classed: as
 * photon_general_sum_thread_pick(). */
template<bool classed = false>
ccl_device_forceinline float3 photon_general_sum_warp_pick(KernelGlobals kg,
                                                           ccl_private PhotonGeneralShared *sh,
                                                           const uint lane,
                                                           const uint seed,
                                                           ccl_private PhotonGeneralPick *r_pick,
                                                           const uint select = 0u)
{
  const uint full = 0xffffffffu;
  const uint lanes_below = (1u << lane) - 1u;
  ccl_private ShaderData *sd = (ccl_private ShaderData *)sh->view;
  const PhotonGeneralTests t = sh->q.t;
  const uint stride = sh->q.stride;
  const uint step = 32u * stride;
  PhotonGatherSum partial;
  photon_gather_sum_init(&partial);
  PhotonGeneralPick pick;
  photon_general_pick_init(&pick, seed, lane);
  /* The queue: candidates head .. head + count - 1 (head a multiple of 32). */
  uint head = 0;
  uint count = 0;
  uint base = 0;
  for (int s = 0; s < 8; s++) {
    const uint begin = sh->q.begin[s];
    const uint end = sh->q.end[s];
    const uint len = end - begin;
    const uint skip = photon_gather_subset_first(base, sh->q.offset, stride, len);
    base += len;
    for (uint k0 = begin + skip; k0 < end; k0 += step) {
      const uint k = k0 + stride * lane;
      const bool candidate = (k < end) && photon_general_candidate(kg, t, k);
      const uint ballot = __ballot_sync(full, candidate);
      if (candidate) {
        sh->queue[(head + count + __popc(ballot & lanes_below)) % PHOTON_GENERAL_QUEUE] = k;
      }
      count += __popc(ballot);
      __syncwarp();
      if (count >= 32u) {
        const uint kk = sh->queue[(head + lane) % PHOTON_GENERAL_QUEUE];
        const Spectrum term = photon_general_term(kg, sd, t, kk);
        if (classed) {
          photon_gather_sum_add(
              &partial,
              photon_select_keeps(select, t.map->gpu_photons[kk]) ? term : zero_spectrum());
        }
        else {
          photon_gather_sum_add(&partial, term);
        }
        photon_general_pick_add(&pick, photon_general_pick_weight(term), kk);
        head += 32u;
        count -= 32u;
        __syncwarp();
      }
    }
  }
  if (lane < count) {
    const uint kk = sh->queue[(head + lane) % PHOTON_GENERAL_QUEUE];
    const Spectrum term = photon_general_term(kg, sd, t, kk);
    if (classed) {
      photon_gather_sum_add(
          &partial, photon_select_keeps(select, t.map->gpu_photons[kk]) ? term : zero_spectrum());
    }
    else {
      photon_gather_sum_add(&partial, term);
    }
    photon_general_pick_add(&pick, photon_general_pick_weight(term), kk);
  }
  const float3 total = photon_warp_pairwise_sum(photon_gather_sum_get(&partial));
  PhotonGeneralPick merged;
  photon_general_pick_init(&merged, seed, 32u);
#      pragma unroll
  for (int j = 0; j < 32; j++) {
    photon_general_pick_add(&merged, __shfl_sync(full, pick.sum, j), uint(j));
  }
  /* merged.index is the partial that won (with no candidate of weight, the sum is zero and
   * nothing is read of the others). */
  r_pick->sum = merged.sum;
  r_pick->index = __shfl_sync(full, pick.index, int(merged.index));
  r_pick->x = __shfl_sync(full, pick.x, int(merged.index));
  return total;
}

/* The picked candidate's credit into the path state (photon_guide_credit(); the credit kernel
 * adds it): V = (S k)(x k) as photon_guide_credit_value(), S and x the averages over the channels
 * (a third of the picks' sums each), k the sum's scale (kernel area, subset stride) times the
 * throughput. A general term holds the receiver's closures, so nothing else weighs it. */
ccl_device_forceinline void photon_general_pick_write(const ccl_private PhotonGeneralPick *pick,
                                                      const Spectrum throughput,
                                                      const float scale,
                                                      const int state)
{
  if (!(pick->sum > 0.0f && pick->x > 0.0f)) {
    return;
  }
  const float k = scale * average(fabs(throughput)) * (1.0f / 3.0f);
  INTEGRATOR_STATE_WRITE(state, path, photon_guide_index) = pick->index;
  INTEGRATOR_STATE_WRITE(state, path, photon_guide_value) = (pick->sum * k) * (pick->x * k);
}
#    endif /* __PHOTON_GUIDE__ */

/* Lane src's deferred general query into the warp's slot (by lane src alone). */
ccl_device_forceinline void photon_general_publish(const ccl_private PhotonGatherDeferred *d,
                                                   ccl_private PhotonGeneralShared *sh)
{
  PhotonGeneralQuery &q = sh->q;
  q.t.P = d->P;
  q.t.Ng = d->Ng;
  q.t.half_thickness = d->half_thickness;
  q.t.radius_sq = d->radius_sq;
  q.t.dither = photon_gather_dithers(q.t.P, q.t.radius_sq);
  q.t.camera_above = d->camera_above;
  q.t.has_rough = d->has_rough;
  q.t.map = d->map;
  q.t.camera = d->camera;
  const uint num_records = photon_cell_ranges(d->map, d->P, q.begin, q.end);
  const PhotonGatherSubset subset = photon_gather_subset(
      num_records, d->map->gather_cap, d->subset_rand);
  q.stride = subset.stride;
  q.offset = subset.offset;
  ccl_private ShaderData *sd = (ccl_private ShaderData *)sh->view;
  sd->N = d->sd_N;
  sd->Ng = d->Ng;
  sd->wi = d->wi;
  sd->type = d->sd_type;
  sd->object = d->sd_object;
  sd->shader_flag = d->sd_shader_flag;
  sd->num_closure = d->num_closure;
  for (int i = 0; i < d->num_slots; i++) {
    sd->closure[i] = d->closure[i];
  }
  for (int i = 0; i < d->num_closure; i++) {
    if (d->extra[i] >= 0) {
      ((ccl_private MicrofacetBsdf *)&sd->closure[i])->fresnel = &sd->closure[d->extra[i]];
    }
  }
}

/* The warp's deferred general queries, one after another (the whole warp, converged), in a slot
 * of the pool. Not inlined, as photon_gather_general_cuda(): the camera's surface shading inlines
 * everything else, and this code, run only for general receivers, inlined into it, made the
 * compiler place that kernel's registers and spills worse for every path (M3.IQF). classes: the
 * queries may be classed (photon_gather_classes_on(), M3.11.T1); without, the code of before. */
template<bool classes>
ccl_device_noinline void photon_general_finish(const ccl_private PhotonGatherDeferred *d,
                                               const uint lane,
                                               const uint mask)
{
  const uint slot = photon_general_claim(lane);
  ccl_global PhotonGeneralShared *sh = kernel_photon_general_pool.slots + slot;
  KernelGlobals kg = photon_gather_deferred_globals((ccl_private PhotonGatherDeferred *)d);
  float3 S = zero_float3();
  uint stride = 1u;
  /* The direct caustic (M3.11.T1): the classes this lane's query keeps, and its direct share. */
  const uint select = (classes && d->pending == 2) ? photon_gather_select(d->path_flag) : 0u;
  float3 S_direct = zero_float3();
#    ifdef __PHOTON_GUIDE__
  /* Guiding: whether this lane's query is of a counted map, its seed (set where the query was
   * deferred), and its pick. */
  const uint pick_counted = (d->pending == 2 && d->map->guide_share != nullptr) ? 1u : 0u;
  const uint pick_seed = pick_counted ? d->pick_seed : 0u;
  PhotonGeneralPick pick;
  photon_general_pick_init(&pick, 0u, 0u);
#    endif
  for (uint m = mask; m != 0u; m &= m - 1u) {
    const int src = __ffs(m) - 1;
    if (int(lane) == src) {
      photon_general_publish(d, sh);
    }
    __syncwarp();
    /* The query's classes (0 without classes). */
    const uint b_select = classes ? __shfl_sync(0xffffffffu, select, src) : 0u;
    if (classes && (b_select & PHOTON_SELECT_DIRECT_SUM)) {
      /* Its direct share, a second walk (the sum below is formed as before, classed). */
      const float3 total_direct = photon_general_sum_warp<true>(
          kg, sh, lane, PHOTON_SELECT_DROP_INDIRECT);
      if (int(lane) == src) {
        S_direct = total_direct;
      }
      __syncwarp();
    }
#    ifdef __PHOTON_GUIDE__
    if (__shfl_sync(0xffffffffu, pick_counted, src) != 0u) {
      /* Guiding: the warp's sum with the query's pick (the same in every lane). */
      PhotonGeneralPick merged;
      const float3 total_pick =
          (classes && b_select != 0u) ?
              photon_general_sum_warp_pick<true>(
                  kg, sh, lane, __shfl_sync(0xffffffffu, pick_seed, src), &merged, b_select) :
              photon_general_sum_warp_pick(
                  kg, sh, lane, __shfl_sync(0xffffffffu, pick_seed, src), &merged);
      if (int(lane) == src) {
        S = total_pick;
        stride = sh->q.stride;
        pick.sum = merged.sum;
        pick.index = merged.index;
        pick.x = merged.x;
      }
      __syncwarp();
      continue;
    }
#    endif
    const float3 total = (classes && b_select != 0u) ?
                             photon_general_sum_warp<true>(kg, sh, lane, b_select) :
                             photon_general_sum_warp(kg, sh, lane);
    if (int(lane) == src) {
      S = total;
      stride = sh->q.stride;
    }
    __syncwarp();
  }
  photon_general_release(slot, lane);
  if (d->pending == 2) {
#    ifdef __PHOTON_GUIDE__
    /* Guiding: the credit into the path state (nothing where no candidate was picked). */
    photon_general_pick_write(&pick, d->throughput, d->inv_kernel_area * float(stride), d->state);
#    endif
    if (classes && select != 0u) {
      photon_fast_write<true>(d->map,
                              d->inv_kernel_area,
                              S * float(stride),
                              one_spectrum(),
                              d->throughput,
                              d->visibility,
                              d->path_flag,
                              d->sample,
                              d->pixel_index,
                              d->state,
                              d->buffer,
                              S_direct * float(stride));
      return;
    }
    /* The subset's weight (exactly the sum without a subset). */
    photon_fast_write(d->map,
                      d->inv_kernel_area,
                      S * float(stride),
                      one_spectrum(),
                      d->throughput,
                      d->visibility,
                      d->path_flag,
                      d->sample,
                      d->pixel_index,
                      d->state,
                      d->buffer);
  }
}

/* A classed general query gathered by its own thread, with its writes (M3.11.T1). */
ccl_device_forceinline void photon_general_gather_classes(KernelGlobals kg,
                                                          ConstIntegratorState state,
                                                          ccl_private ShaderData *sd,
                                                          const ccl_private PhotonGeneralQuery *q,
                                                          const uint num_records,
                                                          const uint select,
                                                          const float inv_kernel_area,
                                                          const Spectrum throughput,
                                                          const uint32_t path_flag,
                                                          ccl_global float *buffer)
{
  float3 S;
#    ifdef __PHOTON_GUIDE__
  if (q->t.map->guide_share != nullptr) {
    /* Guiding: the sum with its pick of every candidate, and the credit into the path state. */
    PhotonGeneralPick pick;
    S = photon_general_sum_thread_pick_classed(
        kg, sd, q, num_records, photon_fast_pick_seed(state), &pick, select);
    photon_general_pick_write(&pick, throughput, inv_kernel_area * float(q->stride), state);
  }
  else
#    endif
  {
    S = photon_general_sum_thread<true>(kg, sd, q, num_records, select);
  }
  const float3 S_direct = (select & PHOTON_SELECT_DIRECT_SUM) ?
                              photon_general_sum_thread<true>(
                                  kg, sd, q, num_records, PHOTON_SELECT_DROP_INDIRECT) :
                              zero_float3();
  /* The subset's weight (exactly the sum without a subset). */
  photon_fast_write<true>(q->t.map,
                          inv_kernel_area,
                          S * float(q->stride),
                          one_spectrum(),
                          throughput,
                          uint32_t(INTEGRATOR_STATE(state, path, visibility)),
                          path_flag,
                          INTEGRATOR_STATE(state, path, sample),
                          INTEGRATOR_STATE(state, path, render_pixel_index),
                          state,
                          buffer,
                          S_direct * float(q->stride));
}

/* A general receiver's gather by the general path: false where photon_gather() is to gather.
 * classes: the query may be classed (M3.11.T1); without, the code of before. */
template<bool classes>
ccl_device_forceinline bool photon_gather_general_try(
    KernelGlobals kg,
    ConstIntegratorState state,
    ccl_private ShaderData *sd,
    const ccl_global KernelPhotonMap *map,
    const ccl_private PhotonGatherBounces *camera,
    ccl_global float *buffer,
    const Spectrum throughput,
    const uint32_t path_flag,
    const int mode)
{
  if ((mode != PHOTON_GATHER_MODE_AUTO && mode != PHOTON_GATHER_MODE_WARP &&
       mode != PHOTON_GATHER_MODE_THREAD) ||
      (sd->type & PRIMITIVE_CURVE))
  {
    return false;
  }
  const int num_slots = photon_general_slots(sd);
  if (num_slots < 0 || num_slots > PHOTON_GENERAL_MAX_SLOTS) {
    return false;
  }
  /* As photon_gather(), with the gather's own radius under Radius per Pixel (M3.T8-B). */
  const PhotonGatherKernel kern = photon_gather_kernel(map, sd);
  PhotonGeneralQuery q;
  q.t.P = sd->P;
  q.t.Ng = sd->Ng;
  q.t.half_thickness = kern.half_thickness + 1e-6f * reduce_max(fabs(sd->P));
  q.t.radius_sq = kern.radius_sq;
  q.t.dither = photon_gather_dithers(q.t.P, q.t.radius_sq);
  q.t.camera_above = dot(sd->Ng, sd->wi) > 0.0f;
  q.t.has_rough = photon_shader_has_rough(kg, sd);
  q.t.map = map;
  q.t.camera = *camera;
  const uint num_records = photon_cell_ranges(map, sd->P, q.begin, q.end);
  if (num_records == 0u) {
    return true;
  }
  /* A subset of the records if they are too many (photon_gather_subset()). */
  const bool capped = (map->gather_cap > 0u && num_records > map->gather_cap);
  const float subset_rand = capped ? photon_gather_subset_rand(kg, state) : 0.0f;
  const PhotonGatherSubset subset = photon_gather_subset(
      num_records, map->gather_cap, subset_rand);
  q.stride = subset.stride;
  q.offset = subset.offset;
  /* The warp gathers deferred queries only in whole warps (photon_gather_deferred_finish()), in a
   * slot of the pool (none if the host couldn't allocate it). */
  if ((blockDim.x & 31u) == 0u && kernel_photon_general_pool.num_slots > 0u &&
      (mode == PHOTON_GATHER_MODE_WARP ||
       (mode == PHOTON_GATHER_MODE_AUTO && num_records > map->gather_coop_min)))
  {
    /* For the warp, at the end of the kernel. */
    ccl_private PhotonGatherDeferred *d = photon_gather_deferred_slot(kg);
    d->pending = 2;
    d->camera_above = q.t.camera_above;
    d->P = q.t.P;
    d->Ng = q.t.Ng;
    d->half_thickness = q.t.half_thickness;
    d->radius_sq = q.t.radius_sq;
    d->inv_kernel_area = kern.inv_kernel_area;
    d->throughput = throughput;
    d->map = map;
    d->buffer = buffer;
    d->path_flag = path_flag;
    d->visibility = uint32_t(INTEGRATOR_STATE(state, path, visibility));
    d->sample = INTEGRATOR_STATE(state, path, sample);
    d->pixel_index = INTEGRATOR_STATE(state, path, render_pixel_index);
    d->state = state;
    d->camera = *camera;
    d->subset_rand = subset_rand;
#    ifdef __PHOTON_GUIDE__
    d->pick_seed = (map->guide_share != nullptr) ? photon_fast_pick_seed(state) : 0u;
#    endif
    d->wi = sd->wi;
    d->sd_N = sd->N;
    d->sd_type = sd->type;
    d->sd_object = sd->object;
    d->sd_shader_flag = sd->shader_flag;
    d->has_rough = q.t.has_rough;
    /* The BSDF closures in their order, then their Fresnel data. */
    int num_closure = 0;
    for (int i = 0; i < sd->num_closure; i++) {
      if (CLOSURE_IS_BSDF(sd->closure[i].type)) {
        d->closure[num_closure++] = sd->closure[i];
      }
    }
    int slot = num_closure;
    for (int i = 0, c = 0; i < sd->num_closure; i++) {
      const ccl_private ShaderClosure *sc = &sd->closure[i];
      if (!CLOSURE_IS_BSDF(sc->type)) {
        continue;
      }
      const int extra = photon_general_extra_slots(sc);
      d->extra[c] = (extra > 0) ? (signed char)slot : (signed char)-1;
      if (extra > 0) {
        const ccl_private ShaderClosure *data =
            (const ccl_private ShaderClosure *)((const ccl_private MicrofacetBsdf *)sc)->fresnel;
        for (int e = 0; e < extra; e++) {
          d->closure[slot++] = data[e];
        }
      }
      c++;
    }
    d->num_closure = num_closure;
    d->num_slots = slot;
    return true;
  }
  /* Here, by this thread. */
  if (classes) {
    /* The direct caustic (M3.11.T1). */
    const uint select = photon_gather_select(path_flag);
    if (select != 0u) {
      photon_general_gather_classes(kg,
                                    state,
                                    sd,
                                    &q,
                                    num_records,
                                    select,
                                    kern.inv_kernel_area,
                                    throughput,
                                    path_flag,
                                    buffer);
      return true;
    }
  }
#    ifdef __PHOTON_GUIDE__
  if (map->guide_share != nullptr) {
    /* Guiding: the sum with its pick, and the credit into the path state. */
    PhotonGeneralPick pick;
    const float3 S_pick = photon_general_sum_thread_pick(
        kg, sd, &q, num_records, photon_fast_pick_seed(state), &pick);
    photon_general_pick_write(&pick, throughput, kern.inv_kernel_area * float(q.stride), state);
    photon_fast_write(map,
                      kern.inv_kernel_area,
                      S_pick * float(q.stride),
                      one_spectrum(),
                      throughput,
                      uint32_t(INTEGRATOR_STATE(state, path, visibility)),
                      path_flag,
                      INTEGRATOR_STATE(state, path, sample),
                      INTEGRATOR_STATE(state, path, render_pixel_index),
                      state,
                      buffer);
    return true;
  }
#    endif
  const float3 S = photon_general_sum_thread(kg, sd, &q, num_records);
  /* The subset's weight (exactly the sum without a subset). */
  photon_fast_write(map,
                    kern.inv_kernel_area,
                    S * float(q.stride),
                    one_spectrum(),
                    throughput,
                    uint32_t(INTEGRATOR_STATE(state, path, visibility)),
                    path_flag,
                    INTEGRATOR_STATE(state, path, sample),
                    INTEGRATOR_STATE(state, path, render_pixel_index),
                    state,
                    buffer);
  return true;
}

/* A general receiver's whole gather (photon_gather_cuda()): by the general path, or by
 * photon_gather() where that can't take it, as integrate_surface_photon_gather() would (a general
 * query has no light passes). Out of line and the caller's last call, so that nothing of the
 * gather's hot path (the occupancy early-out, Lambertian receivers) has to live across it: with
 * this code inlined, or called with values live after it, the compiler placed that path's
 * registers and spills worse, a cost every camera path paid, general receivers or not (M3.IQF).
 * classes: as photon_gather_general_try(); two out-of-line instantiations below. */
template<bool classes>
ccl_device_forceinline void photon_gather_general_cuda_impl(
    KernelGlobals kg,
    ConstIntegratorState state,
    ccl_private ShaderData *sd,
    const ccl_global KernelPhotonMap *map,
    const ccl_private PhotonGatherBounces *camera,
    ccl_global float *buffer,
    const Spectrum throughput,
    const uint32_t path_flag)
{
  if (photon_gather_general_try<classes>(
          kg, state, sd, map, camera, buffer, throughput, path_flag, map->gather_mode))
  {
    return;
  }
  PhotonGatherPasses passes;
  photon_gather_passes_init(kg, state, map, path_flag, buffer, throughput, &passes);
  const PhotonGatherKernel kern = photon_gather_kernel(map, sd);
  passes.inv_kernel_area = kern.inv_kernel_area;
  /* The direct caustic's share (M3.11.T1), as integrate_surface_photon_gather(). */
  PhotonGatherDirect direct_sum;
  PhotonGatherDirect *direct = photon_gather_direct_init(kg, path_flag, &direct_sum) ?
                                   &direct_sum :
                                   nullptr;
#    ifdef __PHOTON_GUIDE__
  /* Guiding: the gather's credit, where its map's pass is being counted, as
   * integrate_surface_photon_gather(). */
  PhotonGuideReservoir guide_reservoir;
  PhotonGuideReservoir *guide = nullptr;
  if (map->guide_share != nullptr) {
    photon_guide_reservoir_init(&guide_reservoir, state);
    guide = &guide_reservoir;
  }
  const Spectrum L = photon_gather<false>(
      kg, state, sd, map, &kern, camera, nullptr, direct, guide);
  if (guide) {
    photon_guide_credit(state, map, guide, throughput);
  }
#    else
  const Spectrum L = photon_gather<false>(kg, state, sd, map, &kern, camera, nullptr, direct);
#    endif
  photon_gather_write(kg,
                      state,
                      map,
                      path_flag,
                      path_flag,
                      throughput,
                      L,
                      photon_gather_direct_get(direct),
                      &passes,
                      buffer);
}

ccl_device_noinline void photon_gather_general_cuda(KernelGlobals kg,
                                                    ConstIntegratorState state,
                                                    ccl_private ShaderData *sd,
                                                    const ccl_global KernelPhotonMap *map,
                                                    const ccl_private PhotonGatherBounces *camera,
                                                    ccl_global float *buffer,
                                                    const Spectrum throughput,
                                                    const uint32_t path_flag)
{
  photon_gather_general_cuda_impl<false>(
      kg, state, sd, map, camera, buffer, throughput, path_flag);
}

/* A classed general query's gather (M3.11.T1), from photon_gather_cuda_classes(). */
ccl_device_noinline void photon_gather_general_cuda_classes(
    KernelGlobals kg,
    ConstIntegratorState state,
    ccl_private ShaderData *sd,
    const ccl_global KernelPhotonMap *map,
    const ccl_private PhotonGatherBounces *camera,
    ccl_global float *buffer,
    const Spectrum throughput,
    const uint32_t path_flag)
{
  photon_gather_general_cuda_impl<true>(
      kg, state, sd, map, camera, buffer, throughput, path_flag);
}
#  endif /* __KERNEL_CUDA_PHOTON_COOP__ */

/* classes: the query is classed (photon_gather_select(), M3.11.T1); without, the code of before. */
template<bool classes>
ccl_device_forceinline bool photon_gather_cuda_impl(KernelGlobals kg,
                                                    ConstIntegratorState state,
                                                    ccl_private ShaderData *sd,
                                                    const ccl_global KernelPhotonMap *map,
                                                    const ccl_private PhotonGatherBounces *camera,
                                                    ccl_global float *buffer,
                                                    const Spectrum throughput,
                                                    const uint32_t path_flag,
                                                    const bool use_passes)
{
  const bool general_old = (map->gather_mode == PHOTON_GATHER_MODE_GENERAL_OLD);
  const int mode = general_old ? int(PHOTON_GATHER_MODE_AUTO) : map->gather_mode;
  if (mode == PHOTON_GATHER_MODE_LEGACY) {
    return false;
  }
  if (mode == PHOTON_GATHER_MODE_SKIP || !photon_grid_occupied(map, sd->P)) {
    return true;
  }
  Spectrum weight;
  float3 lambert_N;
  if (use_passes || mode == PHOTON_GATHER_MODE_EARLY) {
    return false;
  }
  if (!photon_gather_lambertian(kg, sd, &weight, &lambert_N)) {
#  ifdef __KERNEL_CUDA_PHOTON_COOP__
    if (general_old) {
      return false;
    }
    if (classes) {
      photon_gather_general_cuda_classes(
          kg, state, sd, map, camera, buffer, throughput, path_flag);
    }
    else {
      photon_gather_general_cuda(kg, state, sd, map, camera, buffer, throughput, path_flag);
    }
    return true;
#  else
    /* Here by photon_gather() (the general gather is the coop binary's). */
    return false;
#  endif
  }
  /* As photon_gather(), with the gather's own radius under Radius per Pixel (M3.T8-B). */
  const PhotonGatherKernel kern = photon_gather_kernel(map, sd);
  /* Far from the origin a gather dithers its records' positions (photon_gather_dithers(), M3.6.T3
   * item 4). Such a gather is photon_gather()'s, so that the fast gather's record loops hold
   * neither the dither nor its test (item 4e: with the test in them the camera part of every
   * photon render cost 0.6% to 1.0% more). */
  if (photon_gather_dithers(sd->P, kern.radius_sq)) {
    return false;
  }
  PhotonFastQuery q;
  q.P = sd->P;
  q.Ng = sd->Ng;
  photon_fast_query_normals(&q, sd, lambert_N);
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
    d->state = state;
    d->camera = *camera;
    d->subset_rand = subset_rand;
#  ifdef __PHOTON_GUIDE__
    d->pick_seed = (map->guide_share != nullptr) ? photon_fast_pick_seed(state) : 0u;
#  endif
    return true;
  }
  /* Few records: here, by this thread. */
  if (classes) {
    photon_fast_gather_classes(&q,
                               num_records,
                               mode,
                               photon_gather_select(path_flag),
                               kern.inv_kernel_area,
                               weight,
                               throughput,
                               path_flag,
                               state,
                               buffer);
    return true;
  }
#  ifdef __PHOTON_GUIDE__
  if (map->guide_share != nullptr && mode != PHOTON_GATHER_MODE_FAST) {
    /* Guiding: the sum with its pick, and the credit into the path state. */
    float pick_sum = 0.0f;
    uint pick_index = 0u;
    const float3 S_pick = photon_fast_sum_thread_pick(
        &q, num_records, photon_fast_pick_seed(state), &pick_sum, &pick_index);
    photon_fast_pick_write(&q,
                           pick_sum,
                           pick_index,
                           weight,
                           throughput,
                           kern.inv_kernel_area * float(q.stride),
                           state);
    photon_fast_write(map,
                      kern.inv_kernel_area,
                      S_pick * float(q.stride),
                      weight,
                      throughput,
                      uint32_t(INTEGRATOR_STATE(state, path, visibility)),
                      path_flag,
                      INTEGRATOR_STATE(state, path, sample),
                      INTEGRATOR_STATE(state, path, render_pixel_index),
                      state,
                      buffer);
    return true;
  }
#  endif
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
                    state,
                    buffer);
  return true;
}

#  ifdef __PHOTON_CLASSES__
/* Whether the query of a camera path with the flags path_flag is classed (M3.11.T1). */
ccl_device_forceinline bool photon_gather_cuda_classed(const uint32_t path_flag)
{
  return photon_gather_classes_on() && photon_gather_select(path_flag) != 0u;
}

/* A classed query's gather (M3.11.T1), out of line: only pointers and scalars cross the call, so
 * the default gather keeps its code, registers and stack. Called by the camera's gather itself
 * (integrate_surface_photon_gather()), beside photon_gather_cuda(), so that the default gather's
 * function and its callees stay as before (ptxas places a callee by its call graph). */
ccl_device_noinline bool photon_gather_cuda_classes(KernelGlobals kg,
                                                    ConstIntegratorState state,
                                                    ccl_private ShaderData *sd,
                                                    const ccl_global KernelPhotonMap *map,
                                                    const ccl_private PhotonGatherBounces *camera,
                                                    ccl_global float *buffer,
                                                    const Spectrum throughput,
                                                    const uint32_t path_flag,
                                                    const bool use_passes)
{
  return photon_gather_cuda_impl<true>(
      kg, state, sd, map, camera, buffer, throughput, path_flag, use_passes);
}
#  endif /* __PHOTON_CLASSES__ */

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
  return photon_gather_cuda_impl<false>(
      kg, state, sd, map, camera, buffer, throughput, path_flag, use_passes);
}

/* The deferred Lambertian gathers of the warp, at the end of the kernel (every thread of the block
 * calls it). classes: queries may be classed (photon_gather_classes_on(), M3.11.T1); without,
 * the code of before. */
template<bool classes>
ccl_device_forceinline void photon_gather_deferred_finish_impl(
    const ccl_private PhotonGatherDeferred *d)
{
  const uint lane = threadIdx.x & 31u;
  const uint first = threadIdx.x - lane;
  const uint lanes = min(blockDim.x - first, 32u);
  const uint warp_mask = (lanes == 32u) ? 0xffffffffu : ((1u << lanes) - 1u);
#  ifdef __KERNEL_CUDA_PHOTON_COOP__
  /* General queries, deferred only in whole warps (photon_gather_general_try()). */
  const uint general_mask = __ballot_sync(warp_mask, d->pending == 2);
  if (general_mask != 0u) {
    photon_general_finish<classes>(d, lane, general_mask);
  }
#  endif
  /* Lambertian queries. */
  const bool pending = d->pending == 1;
  if (__ballot_sync(warp_mask, pending) == 0u) {
    return;
  }

  PhotonFastQuery q;
  uint num_records = 0;
  int mode = PHOTON_GATHER_MODE_AUTO;
#  ifdef __PHOTON_GUIDE__
  /* Guiding: the gather's seed (set where the query was deferred), and its pick. */
  const uint pick_seed = pending ? d->pick_seed : 0u;
  float pick_sum = 0.0f;
  uint pick_index = 0u;
#  endif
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
  }

  /* The warp's queries with many records, gathered together in lane order. Without a full warp
   * (a block size that isn't a multiple of 32) every query is its thread's. */
  const bool coop = pending && lanes == 32u;
  const uint coop_mask = __ballot_sync(warp_mask, coop);
  float3 S = zero_float3();
  /* The direct caustic (M3.11.T1): the classes this lane's query keeps, and its direct share. */
  const uint select = (classes && pending) ? photon_gather_select(d->path_flag) : 0u;
  float3 S_direct = zero_float3();
  for (uint m = coop_mask; m != 0u; m &= m - 1u) {
    const int src = __ffs(m) - 1;
    PhotonFastQuery b;
    photon_fast_query_broadcast(&q, src, &b);
    if (classes) {
      const uint b_select = __shfl_sync(0xffffffffu, select, src);
      if (b_select != 0u) {
#  ifdef __PHOTON_GUIDE__
        const uint seed = __shfl_sync(0xffffffffu, pick_seed, src);
#  else
        const uint seed = 0u;
#  endif
        const PhotonFastClassSums r = photon_fast_warp_classes(&b, lane, b_select, seed);
        if (int(lane) == src) {
          S = r.S;
          S_direct = r.S_direct;
#  ifdef __PHOTON_GUIDE__
          pick_sum = r.pick_sum;
          pick_index = r.pick_index;
#  endif
        }
        continue;
      }
    }
#  ifdef __PHOTON_GUIDE__
    if (b.map->guide_share != nullptr) {
      /* Guiding: lane j's partial with its pick, then the merge of the 32 picks in the order of
       * j, in every lane alike (photon_fast_sum_thread_pick()). */
      const uint seed = __shfl_sync(0xffffffffu, pick_seed, src);
      PhotonFastPick pick;
      photon_fast_pick_init(&pick, seed, lane);
      const float3 total = photon_warp_pairwise_sum(
          photon_fast_lane_partial<true>(&b, lane, &pick));
      PhotonFastPick merged;
      photon_fast_pick_init(&merged, seed, 32u);
      uint winner = 0u;
#    pragma unroll
      for (int j = 0; j < 32; j++) {
        const uint before = merged.index;
        merged.index = 0xffffffffu;
        photon_fast_pick_add(&merged, __shfl_sync(0xffffffffu, pick.sum, j), uint(j));
        if (merged.index == uint(j)) {
          winner = uint(j);
        }
        else {
          merged.index = before;
        }
      }
      const uint index = __shfl_sync(0xffffffffu, pick.index, int(winner));
      if (int(lane) == src) {
        S = total;
        pick_sum = merged.sum;
        pick_index = index;
      }
      continue;
    }
#  endif
    const float3 total = photon_warp_pairwise_sum(photon_fast_lane_partial<false>(&b, lane));
    if (int(lane) == src) {
      S = total;
    }
  }
  if (!pending) {
    return;
  }
  if (!coop && num_records > 0u) {
    if (classes && select != 0u) {
#  ifdef __PHOTON_GUIDE__
      const PhotonFastClassSums r = photon_fast_sum_classes(
          &q, num_records, mode, select, q.map->guide_share != nullptr, pick_seed);
      pick_sum = r.pick_sum;
      pick_index = r.pick_index;
#  else
      const PhotonFastClassSums r = photon_fast_sum_classes(
          &q, num_records, mode, select, false, 0u);
#  endif
      S = r.S;
      S_direct = r.S_direct;
    }
    else
#  ifdef __PHOTON_GUIDE__
        if (q.map->guide_share != nullptr && mode != PHOTON_GATHER_MODE_FAST)
    {
      S = photon_fast_sum_thread_pick(&q, num_records, pick_seed, &pick_sum, &pick_index);
    }
    else
#  endif
    {
      S = (mode == PHOTON_GATHER_MODE_FAST) ? photon_fast_sum_sequential(&q) :
                                              photon_fast_sum_thread(&q, num_records);
    }
  }
#  ifdef __PHOTON_GUIDE__
  photon_fast_pick_write(&q,
                         pick_sum,
                         pick_index,
                         d->weight,
                         d->throughput,
                         d->inv_kernel_area * float(q.stride),
                         d->state);
#  endif
  /* The subset's weight (exactly the sum without a subset). */
  if (classes && select != 0u) {
    photon_gather_deferred_write<true>(d, S * float(q.stride), S_direct * float(q.stride));
    return;
  }
  photon_gather_deferred_write(d, S * float(q.stride));
}

#  ifdef __PHOTON_CLASSES__
/* The deferred gathers of a render whose queries may be classed (M3.11.T1), out of line. */
ccl_device_noinline void photon_gather_deferred_finish_classes(
    const ccl_private PhotonGatherDeferred *d)
{
  photon_gather_deferred_finish_impl<true>(d);
}
#  endif

ccl_device_forceinline void photon_gather_deferred_finish(const ccl_private PhotonGatherDeferred *d)
{
#  ifdef __PHOTON_CLASSES__
  if (photon_gather_classes_on()) {
    photon_gather_deferred_finish_classes(d);
    return;
  }
#  endif
  photon_gather_deferred_finish_impl<false>(d);
}

/* --------------------------------------------------------------------------------------------
 * Surface shading of camera paths with the photon gather: integrator_shade_surface() as the main
 * binary's kernel of the same name compiles it (kernel/device/gpu/kernel.h), with the photon pass.
 * OptiXDeviceQueue::enqueue() runs it instead of that kernel while the photon pass is on. Each
 * thread's deferred gather (photon_gather_cuda()) is done at the end, by its warp. Keep its
 * launch resources those of the main binary's kernel: no shared memory (PhotonGeneralPool), the
 * same registers, and a stack no larger than the main binary's largest (which sizes the context's
 * local memory); the validation suite's speed stage checks them (M3.IQF). */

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

/* The other photon kernels, in the photon binaries only (not in those of the surface shading
 * alone). */
#  ifndef __KERNEL_CUDA_PHOTON_SHADE_ONLY__

/* --------------------------------------------------------------------------------------------
 * The start of camera paths in frames with time slabs (M3.6.T3 item 7, decision D94 D;
 * photon_time_slab_of_index()): integrator_init_from_camera() as the main binary's kernel of the
 * same name compiles it (kernel/device/gpu/kernel.h), with the photon pass, so that a sample's time
 * lies in the slab of the photon map it gathers from (photon_camera_time_rand()).
 * OptiXDeviceQueue::enqueue() runs it instead of that kernel while the render call's maps have
 * slabs (PhotonCausticsGPU::use_maps()), and only then: the main binary's camera kernel holds no
 * slab code, so every other frame starts its samples in the same code as before. */

ccl_gpu_kernel(GPU_KERNEL_BLOCK_NUM_THREADS, GPU_KERNEL_MAX_REGISTERS)
    ccl_gpu_kernel_signature(integrator_init_from_camera_photon,
                             ccl_global KernelWorkTile *tiles,
                             const int num_tiles,
                             ccl_global float *render_buffer,
                             const int max_tile_work_size,
                             const ccl_global int *path_index_array,
                             const int num_active_paths)
{
  const int work_index = ccl_gpu_global_id_x();

  if (tiles) {
    if (work_index >= max_tile_work_size * num_tiles) {
      return;
    }

    const int tile_index = work_index / max_tile_work_size;
    const int tile_work_index = work_index - tile_index * max_tile_work_size;

    const ccl_global KernelWorkTile *tile = &tiles[tile_index];

    if (tile_work_index >= tile->work_size) {
      return;
    }

    const int state = tile->path_index_offset + tile_work_index;

    uint x, y, sample;
    ccl_gpu_kernel_call(get_work_pixel(tile, tile_work_index, &x, &y, &sample));

    ccl_gpu_kernel_call(
        integrator_init_from_camera(nullptr, state, tile, render_buffer, x, y, sample));
  }
  else {
    if (work_index >= num_active_paths) {
      return;
    }

    const int state = (path_index_array) ? path_index_array[work_index] : work_index;

    ccl_gpu_kernel_call(
        integrator_init_from_camera(nullptr, state, nullptr, render_buffer, 0, 0, 0));
  }
}
ccl_gpu_kernel_postfix

/* Threads per block of every kernel here (CUDADeviceKernels::load_photon() launches them so). */
#    define PHOTON_GPU_BLOCK_SIZE 256
/* Elements per block of the scan: 8 per thread. */
#    define PHOTON_GPU_SCAN_ITEMS 8
#    define PHOTON_GPU_SCAN_TILE (PHOTON_GPU_BLOCK_SIZE * PHOTON_GPU_SCAN_ITEMS)
/* Radix sort: 8-bit digits, tiles of 16 rounds of a block's threads. */
#    define PHOTON_GPU_SORT_RADIX 256
#    define PHOTON_GPU_SORT_ROUNDS 16
#    define PHOTON_GPU_SORT_TILE (PHOTON_GPU_BLOCK_SIZE * PHOTON_GPU_SORT_ROUNDS)
#    define PHOTON_GPU_NUM_WARPS (PHOTON_GPU_BLOCK_SIZE / 32)

#    define PHOTON_GPU_KERNEL(name) \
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
#    if defined(__KERNEL_CUDA__) && __CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ <= 5
  /* B14 item 2: lanes can shade different volumes. As in integrate_light_nee(), keep the
   * SVM stack pointer live until the last lane has finished reading it. */
  if (__popc(threadIdx.x) <= threadIdx.x) {
    __syncwarp();
  }
#    endif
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

#    ifdef __PHOTON_GUIDE__
/* --------------------------------------------------------------------------------------------
 * Guiding (M3.7.T3; photon_caustics_types.h, "Guiding"). The trace leaves one word a batch path
 * (KernelPhotonBatch::guide_words); these kernels count the emitted paths from them, give every
 * stored photon its path's word in the order of its map's records, and add the gathers' credits
 * that the shade kernels left in the path states. All counters are integer atomics: exact,
 * whatever the threads' order. */

/* The paths emitted per table cell: one count for each of the n batch paths whose word lies
 * inside an aim domain, into the block of the path's pass (block_stride uints a block, pass
 * i / paths_per_pass; paths_per_pass 0: one block). */
PHOTON_GPU_KERNEL(photon_guide_emitted)(const uint *path_words,
                                        const uint n,
                                        const uint paths_per_pass,
                                        uint *emitted,
                                        const uint block_stride,
                                        const uint num_emitters,
                                        const uint num_casters)
{
  const int64_t index = int64_t(blockIdx.x) * PHOTON_GPU_BLOCK_SIZE + threadIdx.x;
  if (index >= n) {
    return;
  }
  const uint word = path_words[index];
  if (word == PHOTON_GUIDE_NONE || !(word & PHOTON_GUIDE_INSIDE)) {
    return;
  }
  const uint emitter = photon_guide_word_emitter(word);
  const uint caster = photon_guide_word_caster(word);
  if (emitter >= num_emitters || caster >= num_casters) {
    return;
  }
  const uint block = (paths_per_pass != 0u) ? uint(index) / paths_per_pass : 0u;
  atomic_fetch_and_add_uint32(&emitted[size_t(block) * block_stride +
                                       (size_t(emitter) * num_casters + caster) *
                                           PHOTON_GUIDE_CELLS +
                                       photon_guide_word_cell(word)],
                              1);
}

/* Each batch photon's word, to the photon's place in path order. Without offsets (a batch sorted
 * by its keys, PhotonCausticsGPU::trace_batch()): out[i] is the word of sorted key i's path, for
 * i < capacity. With offsets: the place photon_path_scatter gives the photon in its pass's room. */
PHOTON_GPU_KERNEL(photon_guide_words)(const uint *keys,
                                      const uint *counters,
                                      const uint capacity,
                                      const uint *path_words,
                                      const uint *offsets,
                                      uint *out,
                                      const uint room,
                                      const uint paths_per_pass)
{
  const int64_t index = int64_t(blockIdx.x) * PHOTON_GPU_BLOCK_SIZE + threadIdx.x;
  if (offsets == nullptr) {
    if (index < capacity) {
      out[index] = path_words[keys[index] / PHOTON_GPU_KEY_STRIDE];
    }
    return;
  }
  if (index >= min(counters[PHOTON_GPU_COUNTER_STORED], capacity)) {
    return;
  }
  const uint key = keys[index];
  const uint path = key / PHOTON_GPU_KEY_STRIDE;
  const uint pass = path / paths_per_pass;
  const uint place = offsets[path] - offsets[pass * paths_per_pass] + key % PHOTON_GPU_KEY_STRIDE;
  if (place < room) {
    out[int64_t(pass) * room + place] = path_words[path];
  }
}

/* photon_grid_gather for the words: the map's words in the order of its records. */
PHOTON_GPU_KERNEL(photon_guide_gather_words)(const uint *in,
                                             const uint *order,
                                             uint *out,
                                             const uint n)
{
  const int64_t index = int64_t(blockIdx.x) * PHOTON_GPU_BLOCK_SIZE + threadIdx.x;
  if (index < n) {
    out[index] = in[order[index]];
  }
}

/* The credits of the camera paths a shade kernel just ran (OptiXDeviceQueue::enqueue() launches
 * this after it, with the same paths): a state with a value adds it to the counters of its
 * sample's map (photon_guide_credit_add()) and is cleared. With `reset` every state is cleared:
 * state memory isn't zeroed when it is allocated. */
PHOTON_GPU_KERNEL(photon_guide_credit)(const int *path_index_array,
                                       const int work_size,
                                       const int reset)
{
  const int64_t index = int64_t(blockIdx.x) * PHOTON_GPU_BLOCK_SIZE + threadIdx.x;
  if (index >= work_size) {
    return;
  }
  const int state = (path_index_array) ? path_index_array[index] : int(index);
  if (reset) {
    INTEGRATOR_STATE_WRITE(state, path, photon_guide_value) = 0.0f;
    return;
  }
  const float value = INTEGRATOR_STATE(state, path, photon_guide_value);
  if (!(value > 0.0f)) {
    return;
  }
  INTEGRATOR_STATE_WRITE(state, path, photon_guide_value) = 0.0f;
  const ccl_global KernelPhotonMap *map = photon_gpu_map(
      kernel_photon_maps, uint(INTEGRATOR_STATE(state, path, sample)));
  if (map == nullptr || map->guide_share == nullptr) {
    return;
  }
  photon_guide_credit_add(map, INTEGRATOR_STATE(state, path, photon_guide_index), value);
}
#    endif /* __PHOTON_GUIDE__ */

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

#  endif /* !__KERNEL_CUDA_PHOTON_SHADE_ONLY__ */

#endif /* __CUDA_ARCH__ */
