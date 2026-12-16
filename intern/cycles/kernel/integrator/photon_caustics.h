/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* Caustic photon pass: diffuse closures and the gather on camera paths.
 *
 * With the photon pass enabled, camera paths run with the Reflective and Refractive Caustics
 * switches off: a glossy or transmission closure is dropped when the ray arriving at it was
 * produced by a diffuse bounce (svm/closure.h). The photons supply exactly that missing light.
 * A camera vertex with no diffuse bounce before it gathers the photons around it, weighting each
 * one by the part of the vertex's BSDF that Cycles would have sampled with a diffuse label: those
 * are the bounces after which the cut applies. Every path is then counted once, by the path
 * tracer when the light-side part is unaffected by the cut, by the photons otherwise. */

#pragma once

#include "kernel/integrator/photon_caustics_types.h"
#include "kernel/integrator/surface_shader.h"
#ifdef __VOLUME__
#  include "kernel/integrator/volume_shader.h"
#endif

#include "kernel/film/light_passes.h"
#include "kernel/film/write.h"

#include "util/math_intersect.h"

CCL_NAMESPACE_BEGIN

/* Closures sampled with LABEL_DIFFUSE: a camera path that bounces off one of them has the caustics
 * cut applied at its next surface. */
ccl_device_inline bool photon_closure_is_diffuse(const ClosureType type)
{
  return CLOSURE_IS_BSDF_DIFFUSE(type) || type == CLOSURE_BSDF_ASHIKHMIN_VELVET_ID;
}

/* Whether the closure's sampler can return direction wo. The diffuse samplers reject directions on
 * the wrong side of the geometric normal (bsdf_diffuse.h and the others): below it for reflection,
 * above it for translucency. bsdf_eval() doesn't test this, so with smooth shading it accepts
 * directions that a camera path can't sample from the closure. */
ccl_device_inline bool photon_closure_can_sample(const ccl_private ShaderData *sd,
                                                 const ccl_private ShaderClosure *sc,
                                                 const float3 wo)
{
  /* bsdf_sample() uses the closure's normal for curves. */
  const float3 Ng = (sd->type & PRIMITIVE_CURVE) ? sc->N : sd->Ng;
  const float cos_NgO = dot(Ng, wo);
  if (sc->type == CLOSURE_BSDF_TRANSLUCENT_ID || sc->type == CLOSURE_BSDF_ROUGH_TRANSLUCENT_ID) {
    return cos_NgO < 0.0f;
  }
  return cos_NgO > 0.0f;
}

ccl_device_inline bool photon_shader_has_diffuse(const ccl_private ShaderData *sd)
{
  for (int i = 0; i < sd->num_closure; i++) {
    if (photon_closure_is_diffuse(sd->closure[i].type)) {
      return true;
    }
  }
  return false;
}

/* Whether the shader has a rough reflection lobe (M3.T8, photon_closure_is_rough()). */
ccl_photon_outline bool photon_shader_has_rough(KernelGlobals kg, const ccl_private ShaderData *sd)
{
  if (!(kernel_data.integrator.photon_rough_threshold > 0.0f)) {
    return false;
  }
  for (int i = 0; i < sd->num_closure; i++) {
    if (photon_closure_is_rough(kg, &sd->closure[i])) {
      return true;
    }
  }
  return false;
}

/* Whether photons are stored on and gathered at this surface: it has a diffuse closure or a rough
 * reflection lobe (M3.T8), which act alike for the photon pass. */
ccl_device_inline bool photon_shader_gathers(KernelGlobals kg, const ccl_private ShaderData *sd)
{
  return photon_shader_has_diffuse(sd) || photon_shader_has_rough(kg, sd);
}

/* Whether a rough reflection lobe's sampler can return direction wo: bsdf_microfacet_sample()
 * rejects a reflected direction below the geometric normal (the closure's normal for curves, as
 * bsdf_sample() passes it) or below the closure's own normal. */
ccl_device_inline bool photon_rough_can_sample(const ccl_private ShaderData *sd,
                                               const ccl_private ShaderClosure *sc,
                                               const float3 wo)
{
  const float3 Ng = (sd->type & PRIMITIVE_CURVE) ? sc->N : sd->Ng;
  return !(dot(Ng, wo) < 0.0f) && !(dot(sc->N, wo) < 0.0f);
}

/* Whether a camera path at sd (arriving along sd->wi) that leaves toward wo by closure sc bounces
 * off a rough reflection lobe (M3.T8): sc is rough and wo lies on the camera's side; toward the
 * other side a glass closure refracts, which is sharp. */
ccl_device_inline bool photon_rough_toward(KernelGlobals kg,
                                           const ccl_private ShaderData *sd,
                                           const ccl_private ShaderClosure *sc,
                                           const float3 wo)
{
  return photon_closure_is_rough(kg, sc) &&
         ((dot(sd->Ng, wo) > 0.0f) == (dot(sd->Ng, sd->wi) > 0.0f));
}

/* Bounce limits for photon light: the rule is in photon_trace.h's header. */

/* The bounce counts of a camera path on arrival at x1, as path_state_next() leaves them. */
ccl_device_inline bool photon_path_bounces_allow(KernelGlobals kg,
                                                 const int bounce,
                                                 const int diffuse,
                                                 const int glossy,
                                                 const int transmission,
                                                 const int volume)
{
  return bounce < kernel_data.integrator.max_bounce &&
         diffuse < kernel_data.integrator.max_diffuse_bounce &&
         glossy < kernel_data.integrator.max_glossy_bounce &&
         transmission < kernel_data.integrator.max_transmission_bounce &&
         volume < kernel_data.integrator.max_volume_bounce;
}

/* The caustic bounce limits (M3.10.T1, D112): a photon's own glossy and transmission bounces after
 * its first scattering vertex, whatever the camera path that gathers it. For a caustic seen
 * directly on an opaque diffuse surface or in a volume this is the Light Paths test with these
 * limits. A translucent or rough glossy receiver adds its own bounce to the Light Paths test
 * (photon_path_bounces_allow()) but not to this one, by design: the limits count the photon's
 * bounces, not the receiver's (D112). The trace stops a photon once its counts fail it
 * (photon_trace_bounces_allow()), so a stored photon's counts pass it and a record's saturated
 * count (photon_count_saturate(), PHOTON_RECORD_BOUNCE_MAX) never decides it. */
ccl_device_inline bool photon_caustic_bounces_allow(KernelGlobals kg,
                                                    const int glossy,
                                                    const int transmission)
{
  return glossy < kernel_data.integrator.photon_max_glossy_bounce &&
         transmission < kernel_data.integrator.photon_max_transmission_bounce;
}

/* The transparent count of a camera path on arrival at the light: T crossings in all, some of
 * them between x1 and the light if PHOTON_FLAG_TRANSPARENT_FIRST_SEGMENT. */
ccl_device_inline bool photon_path_transparent_allows(KernelGlobals kg,
                                                      const int transparent,
                                                      const uint flags)
{
  const int limit = kernel_data.integrator.transparent_max_bounce;
  if (!(flags & PHOTON_FLAG_TRANSPARENT_FIRST_SEGMENT)) {
    return transparent == 0 || transparent < limit;
  }
  return transparent <= ((flags & PHOTON_FLAG_SINGULAR_FIRST) ? max(limit, 1) : limit);
}

/* A light's Max Bounces for a camera path with this total count at x1. A mesh emitter has none
 * (`light` is then its object), nor has the world without a background light (`light` is then
 * LAMP_NONE, or PHOTON_LIGHT_MASK from a photon's record). */
ccl_device_inline bool photon_light_bounces_allow(KernelGlobals kg,
                                                  const int light,
                                                  const int bounce,
                                                  const uint flags)
{
  if ((flags & (PHOTON_FLAG_SINGULAR_FIRST | PHOTON_FLAG_MESH_EMITTER)) ||
      ((flags & PHOTON_FLAG_WORLD) && (uint(light) & PHOTON_LIGHT_MASK) == PHOTON_LIGHT_MASK))
  {
    return true;
  }
  return !(float(bounce) > kernel_data_fetch(lights, light).max_bounces);
}

/* The camera path's bounce counts on arrival at the receiver. */
struct PhotonGatherBounces {
  int bounce;
  int diffuse;
  int glossy;
  int transmission;
  int transparent;
  int volume;
};

/* The camera path's bounce at the receiver. */
enum PhotonReceiverBounce {
  PHOTON_RECEIVER_REFLECT,
  PHOTON_RECEIVER_TRANSMIT,
  /* A scatter in a volume, at a volume photon. */
  PHOTON_RECEIVER_VOLUME,
  /* A glossy reflection off a rough reflection lobe (M3.T8): a glossy bounce and a glossy ray. */
  PHOTON_RECEIVER_GLOSSY,
};

/* Whether the camera path at the receiver, bouncing there by a reflection, a transmission or a
 * volume scatter, can use the photon's light under the bounce limits and object ray visibility.
 * Integer tests only. */
ccl_device_inline bool photon_gather_bounces_allow(KernelGlobals kg,
                                                   const ccl_global KernelPhotonMap *map,
                                                   const ccl_private PhotonGatherBounces *camera,
                                                   const ccl_private PhotonRecordMeta &photon,
                                                   const PhotonReceiverBounce receiver)
{
  const uint flags = photon.light_flags >> PHOTON_LIGHT_BITS;
  /* Object ray visibility: the receiver's bounce must see the photon's previous vertex. */
  if ((receiver == PHOTON_RECEIVER_REFLECT && (flags & PHOTON_FLAG_NO_REFLECT_RECEIVER)) ||
      (receiver == PHOTON_RECEIVER_TRANSMIT && (flags & PHOTON_FLAG_NO_TRANSMIT_RECEIVER)) ||
      (receiver == PHOTON_RECEIVER_GLOSSY && photon.no_glossy_receiver))
  {
    return false;
  }
  const int bounce = camera->bounce + 1 + photon.diffuse_bounce + photon.glossy_bounce +
                     photon.transmission_bounce + photon.volume_bounce;
  if (!photon_path_bounces_allow(
          kg,
          bounce,
          camera->diffuse + photon.diffuse_bounce + (receiver == PHOTON_RECEIVER_REFLECT),
          camera->glossy + photon.glossy_bounce + (receiver == PHOTON_RECEIVER_GLOSSY),
          camera->transmission + photon.transmission_bounce +
              (receiver == PHOTON_RECEIVER_TRANSMIT),
          camera->volume + photon.volume_bounce + (receiver == PHOTON_RECEIVER_VOLUME)) ||
      !photon_caustic_bounces_allow(kg, photon.glossy_bounce, photon.transmission_bounce) ||
      !photon_path_transparent_allows(kg, camera->transparent + photon.transparent_bounce, flags))
  {
    return false;
  }
  /* The light's Max Bounces, read only when some emitting light's is that low. */
  return !(float(bounce) > map->light_max_bounces_min) ||
         photon_light_bounces_allow(
             kg, int(photon.light_flags & PHOTON_LIGHT_MASK), bounce, flags);
}

/* The gather's sum over photons. A gather can add up thousands of photons, hundreds of thousands
 * with many photons per pass, and a plain float sum of that many terms drifts: by 1e-4 to 2e-3 of
 * the result at 15,000 to 150,000 photons per gather, by 3% at 1.5 million (measured against a
 * double sum, checkpoint0/results/M4core/T1/q2_bias_v1.csv). On the GPU the sum is compensated
 * (Kahan), which stays within 1e-9 of the double sum there. The CPU sums in double: as exact, as
 * fast there, and safe under MSVC's /fp:fast, which may simplify Kahan's correction away. Used for
 * every sum over photons: Combined and the Caustics pass, the light passes and the light groups,
 * so that they keep adding up to Combined. */
struct PhotonGatherSum {
#ifdef __KERNEL_GPU__
  Spectrum sum;
  Spectrum compensation;
#else
  double sum[SPECTRUM_CHANNELS];
#endif
};

ccl_device_inline void photon_gather_sum_init(ccl_private PhotonGatherSum *s)
{
#ifdef __KERNEL_GPU__
  s->sum = zero_spectrum();
  s->compensation = zero_spectrum();
#else
  for (int i = 0; i < SPECTRUM_CHANNELS; i++) {
    s->sum[i] = 0.0;
  }
#endif
}

ccl_device_inline void photon_gather_sum_add(ccl_private PhotonGatherSum *s, const Spectrum x)
{
#ifdef __KERNEL_GPU__
  const Spectrum y = x - s->compensation;
  const Spectrum t = s->sum + y;
  s->compensation = (t - s->sum) - y;
  s->sum = t;
#else
  FOREACH_SPECTRUM_CHANNEL (i) {
    s->sum[i] += double(GET_SPECTRUM_CHANNEL(x, i));
  }
#endif
}

ccl_device_inline Spectrum photon_gather_sum_get(const ccl_private PhotonGatherSum *s)
{
#ifdef __KERNEL_GPU__
  return s->sum;
#else
  Spectrum result;
  FOREACH_SPECTRUM_CHANNEL (i) {
    GET_SPECTRUM_CHANNEL(result, i) = float(s->sum[i]);
  }
  return result;
#endif
}

#ifdef __PHOTON_CLASS_RULE__
/* The direct caustic (M3.11.T1): the light of photons classified direct
 * (KernelPhoton::caustic_direct: no broad scattering vertex before the store) gathered by a camera
 * path that has no broad bounce before the receiver (no PATH_RAY_PHOTON_CAMERA_BROAD). Summed
 * beside the gather's L, with the same terms in the same order, when the direct pass exists
 * (KernelFilm::pass_caustics_direct), so that the denoisers can hold it out of their input; the
 * test filter (KernelIntegrator::photon_class_debug, PhotonClassDebug) keeps only one class in L,
 * every pass and the direct sum, never in Guiding's credit (its tables must not change). */
struct PhotonGatherDirect {
  PhotonGatherSum L;
  /* The weight L is scaled by, as the gather's own result (inv_kernel_area x the subset's). */
  float scale;
  /* The camera path counts as sharp: photons classified direct are direct here. */
  bool camera_sharp;
  /* Sum the direct share into L (the direct pass exists). */
  bool sum;
  /* PHOTON_CLASS_DEBUG_KEEP_DIRECT or PHOTON_CLASS_DEBUG_KEEP_INDIRECT, else 0. */
  int filter;
};

/* Whether this kernel writes the direct caustic's pass: while the pass exists, in kernels that
 * have the classes (__PHOTON_CLASSES__; the CUDA photon binaries without them write nothing). */
ccl_device_forceinline bool photon_direct_pass_on(KernelGlobals kg)
{
#ifdef __PHOTON_CLASSES__
  return kernel_data.film.pass_caustics_direct != PASS_UNUSED;
#else
  (void)kg;
  return false;
#endif
}

/* Whether a gather on a camera path with path flag path_flag writes its direct share to the direct
 * pass: photon_direct_pass_on(), and in a scene with a shadow catcher only on matte paths. The
 * denoisers hold the direct pass out of Combined and of the catcher's matte (M3.11.T1), so it
 * must be part of both: light gathered on a path that hit the catcher reaches Combined but not
 * the matte (film_write_shadow_catcher()). A direct caustic on the catcher surface itself so stays
 * in the denoised light, a documented limit. */
ccl_device_forceinline bool photon_direct_pass_write(KernelGlobals kg, const uint32_t path_flag)
{
  if (!photon_direct_pass_on(kg)) {
    return false;
  }
#ifdef __SHADOW_CATCHER__
  if (kernel_data.integrator.has_shadow_catcher &&
      !kernel_shadow_catcher_is_matte_path(path_flag))
  {
    return false;
  }
#else
  (void)path_flag;
#endif
  return true;
}

/* Set up *direct for a surface gather with path flag path_flag; returns false (nothing to do, the
 * gather runs as without the direct caustic) when there is neither a direct pass nor a test
 * filter, as in every render with the defaults. */
ccl_device_inline bool photon_gather_direct_init(KernelGlobals kg,
                                                 const uint32_t path_flag,
                                                 ccl_private PhotonGatherDirect *direct)
{
#ifdef __PHOTON_CLASSES__
  const int debug = kernel_data.integrator.photon_class_debug;
  direct->sum = photon_direct_pass_on(kg);
  direct->filter = debug &
                   (PHOTON_CLASS_DEBUG_KEEP_DIRECT | PHOTON_CLASS_DEBUG_KEEP_INDIRECT);
  if (!direct->sum && !direct->filter) {
    return false;
  }
  direct->camera_sharp = !(path_flag & PATH_RAY_PHOTON_CAMERA_BROAD) &&
                         !(debug & PHOTON_CLASS_DEBUG_ZERO);
  direct->scale = 0.0f;
  photon_gather_sum_init(&direct->L);
  return true;
#else
  /* Without the classes (a CUDA photon binary of renders without the direct pass): never. */
  (void)kg;
  (void)path_flag;
  (void)direct;
  return false;
#endif
}

/* Whether a gather keeps a photon of class is_direct under the test filter. */
ccl_device_inline bool photon_gather_direct_keeps(const int filter, const bool is_direct)
{
  return (filter == 0) || (is_direct == (filter == PHOTON_CLASS_DEBUG_KEEP_DIRECT));
}

/* The direct share of the gather's result, in its units. */
ccl_device_inline Spectrum photon_gather_direct_get(const ccl_private PhotonGatherDirect *direct)
{
  return direct ? photon_gather_sum_get(&direct->L) * direct->scale : zero_spectrum();
}

#  ifdef __PATH_GUIDING__
/* The class rule under CPU Path Guiding (M3.11.T1F). Surface guiding turns the cut's roughness
 * threshold off (M3.T8-B: the cut, the receiver and the store treat rough reflections as sharp
 * ones), but a bounce off a lobe at or above the Glossy Threshold still gives the light found
 * beyond it that bounce's per-sample grain: the class rule keeps the threshold
 * (KernelIntegrator::photon_class_rough_threshold), so such light stays denoised, guided or not.
 * Whenever the cut's threshold is on, the two are equal and these tests are the cut's. Only
 * here: guiding runs on the CPU only, and elsewhere the class rule reads the cut's tests. */
ccl_device_inline bool photon_class_lobe_is_rough(KernelGlobals kg, const float ax, const float ay)
{
  const float threshold = kernel_data.integrator.photon_class_rough_threshold;
  return threshold > 0.0f && saturatef(ax) * saturatef(ay) >= threshold;
}

/* Freeze each microfacet closure's reflection class by the class threshold, as
 * photon_closures_freeze_rough() does for the cut's (before Filter Glossy raises the alphas),
 * into the same field. Only while the cut's threshold is off: with it on, the field holds this
 * class already; with it off, the cut never reads the field (photon_closure_is_rough()). */
ccl_device_inline void photon_closures_freeze_class(KernelGlobals kg, ccl_private ShaderData *sd)
{
  if (kernel_data.integrator.photon_rough_threshold > 0.0f ||
      !(kernel_data.integrator.photon_class_rough_threshold > 0.0f))
  {
    return;
  }
  for (int i = 0; i < sd->num_closure; i++) {
    ccl_private ShaderClosure *sc = &sd->closure[i];
    if (CLOSURE_IS_BSDF_MICROFACET(sc->type)) {
      ccl_private MicrofacetBsdf *bsdf = (ccl_private MicrofacetBsdf *)sc;
      bsdf->photon_rough = int(photon_closure_reflection_splits(bsdf) &&
                               photon_class_lobe_is_rough(kg, bsdf->alpha_x, bsdf->alpha_y));
    }
  }
}

/* The class of sc's reflection lobe by the class threshold, frozen at shader evaluation (the
 * camera side: photon_closures_freeze_class()). */
ccl_device_inline bool photon_class_closure_is_rough(KernelGlobals kg,
                                                     const ccl_private ShaderClosure *sc)
{
  return kernel_data.integrator.photon_class_rough_threshold > 0.0f &&
         CLOSURE_IS_BSDF_MICROFACET(sc->type) &&
         ((const ccl_private MicrofacetBsdf *)sc)->photon_rough != 0;
}

/* The class of sc's reflection lobe by the class threshold, from the alphas at a photon's
 * bounce: photons never blur them (no surface_shader_prepare_closures()), so these are the alphas
 * a freeze reads. */
ccl_device_inline bool photon_class_reflection_is_rough(KernelGlobals kg,
                                                        const ccl_private ShaderClosure *sc)
{
  if (!CLOSURE_IS_BSDF_MICROFACET(sc->type)) {
    return false;
  }
  const ccl_private MicrofacetBsdf *bsdf = (const ccl_private MicrofacetBsdf *)sc;
  return photon_closure_reflection_splits(bsdf) &&
         photon_class_lobe_is_rough(kg, bsdf->alpha_x, bsdf->alpha_y);
}

/* Whether a camera bounce off sc with this label is broad (PATH_RAY_PHOTON_CAMERA_BROAD): a rough
 * reflection by the frozen class, or a rough microfacet transmission by its sampled alphas. Under
 * surface guiding the label can come from another closure than sc (Product MIS's guided
 * direction, whose sampled roughness is (1, 1); RIS's guided candidate, a closure picked by the
 * pdfs at wo; surface_shader.h), and which one isn't known here: the bounce is broad if any
 * closure that can give the label is broad. Exact where the shader's closures agree; where they
 * don't, broad, which keeps the light denoised as with the setting on. */
ccl_device_inline bool photon_camera_bounce_broad(KernelGlobals kg,
                                                  IntegratorState state,
                                                  const ccl_private ShaderData *sd,
                                                  const ccl_private ShaderClosure *sc,
                                                  const int label,
                                                  const float2 sampled_roughness)
{
  if (!(label & LABEL_GLOSSY) || (label & (LABEL_TRANSPARENT | LABEL_SINGULAR))) {
    return false;
  }
  const bool reflect = (label & LABEL_REFLECT) != 0;
#    if PATH_GUIDING_LEVEL >= 4
  if (kernel_data.integrator.use_surface_guiding &&
      (kernel_data.kernel_features & KERNEL_FEATURE_PATH_GUIDING) &&
      INTEGRATOR_STATE(state, guiding, use_surface_guiding))
  {
    for (int i = 0; i < sd->num_closure; i++) {
      const ccl_private ShaderClosure *ci = &sd->closure[i];
      if (reflect ? photon_class_closure_is_rough(kg, ci) :
                    (CLOSURE_IS_BSDF_MICROFACET(ci->type) &&
                     (CLOSURE_IS_BSDF_TRANSMISSION(ci->type) || CLOSURE_IS_GLASS(ci->type)) &&
                     photon_class_lobe_is_rough(kg,
                                                ((const ccl_private MicrofacetBsdf *)ci)->alpha_x,
                                                ((const ccl_private MicrofacetBsdf *)ci)->alpha_y)))
      {
        return true;
      }
    }
    return false;
  }
#    else
  (void)state;
  (void)sd;
#    endif
  return reflect ? photon_class_closure_is_rough(kg, sc) :
                   (CLOSURE_IS_BSDF_MICROFACET(sc->type) &&
                    photon_class_lobe_is_rough(kg, sampled_roughness.x, sampled_roughness.y));
}
#  endif /* __PATH_GUIDING__ */
#endif /* __PHOTON_CLASS_RULE__ */

/* Most light groups a gather sums separately; a photon of any further group is written at once
 * (photon_gather_lightgroup_add()). */
#define PHOTON_GATHER_MAX_LIGHTGROUPS 8

/* Where gathered light goes besides Combined and the Caustics pass: the light passes and light
 * groups, as for the light of the camera paths that the photons stand for. Summed per photon by
 * photon_gather(), written by integrate_surface_photon_gather(). */
struct PhotonGatherPasses {
  /* The camera vertex is the path's first surface, or one reached after a glossy bounce (a sharp
   * chain, or since M3.IQF a rough lobe's pick) whose path has its pass weights already
   * (PATH_RAY_SURFACE_PASS, photon_gather_write_light_passes()). On the first surface the light
   * is split by the receiver's closures, as bsdf_eval_accum() splits an evaluation toward the
   * photon, the pass weights stock would set after sampling that direction. */
  bool split;
  PhotonGatherSum diffuse;
  PhotonGatherSum glossy;
  /* Light from the lights of each light group (LIGHTGROUP_NONE left out). */
  bool lightgroups;
  int num_lightgroups;
  int lightgroup[PHOTON_GATHER_MAX_LIGHTGROUPS];
  PhotonGatherSum lightgroup_light[PHOTON_GATHER_MAX_LIGHTGROUPS];
  /* For a group beyond PHOTON_GATHER_MAX_LIGHTGROUPS: the pixel's buffer, and what turns a
   * photon's term into a contribution (photon_gather_contribution()). */
  ccl_global float *buffer;
  Spectrum throughput;
  float intensity;
  /* The light groups' first pass (KernelFilm::pass_lightgroup), or under Noise Threshold's probe test
   * their photon light (pass_photon_nt_lightgroup, M3.STF), for every light group write. */
  int lightgroup_base;
  /* The gather's 1 / (pi r^2): the map's, or the surface gather's own with Radius per Pixel
   * (photon_gather_kernel()). */
  float inv_kernel_area;
  /* Whether the light passes are written. */
  bool light_passes;
};

/* The radius terms of one surface gather (M3.T8-B): the map's, or with Radius per Pixel
 * (KernelPhotonMap::footprint_radius_scale) those of footprint_radius_scale x sd->dP where that is
 * smaller than the map's radius. The cells are the map's, sized for its radius, so the smaller disk
 * lies within the cells a gather visits. */
struct PhotonGatherKernel {
  float radius_sq;
  float inv_kernel_area;
  float half_thickness;
};

ccl_device_inline PhotonGatherKernel photon_gather_kernel(const ccl_global KernelPhotonMap *map,
                                                          const ccl_private ShaderData *sd)
{
  PhotonGatherKernel kern;
  kern.radius_sq = map->radius_sq;
  kern.inv_kernel_area = map->inv_kernel_area;
  kern.half_thickness = map->half_thickness;
  if (map->footprint_radius_scale > 0.0f) {
    float r = map->footprint_radius_scale * sd->dP;
    if (r > 0.0f && r < map->radius) {
      /* At least 1e-4 of the pass's radius, so that a footprint whose square underflows can't
       * make the kernel's area 0 and its inverse inf (M3.GF, gate review A-n5). */
      r = fmaxf(r, 1e-4f * map->radius);
      kern.radius_sq = r * r;
      kern.inv_kernel_area = 1.0f / (M_PI_F * r * r);
      kern.half_thickness = PHOTON_GATHER_HALF_THICKNESS * r;
    }
  }
  return kern;
}

/* Contribution to the pixel of light summed over photons: the path's throughput, the disk
 * kernel's normalization and Intensity. */
ccl_device_inline Spectrum photon_gather_contribution(const Spectrum throughput,
                                                      const Spectrum light,
                                                      const float inv_kernel_area,
                                                      const float intensity)
{
  Spectrum contribution = throughput * (light * inv_kernel_area);
  if (intensity != 1.0f) {
    contribution *= intensity;
  }
  return ensure_finite(contribution);
}

ccl_device_inline void photon_gather_lightgroup_add(KernelGlobals kg,
                                                    ccl_private PhotonGatherPasses *passes,
                                                    const ccl_global KernelPhotonMap *map,
                                                    const uint light_flags,
                                                    const Spectrum light)
{
  /* The world's group, or that of the light's object or the mesh emitter's. */
  const int id = int(light_flags & PHOTON_LIGHT_MASK);
  const uint flags = light_flags >> PHOTON_LIGHT_BITS;
  int group;
  if (flags & PHOTON_FLAG_WORLD) {
    group = kernel_data.background.lightgroup;
  }
  else {
    group = object_lightgroup(
        kg, (flags & PHOTON_FLAG_MESH_EMITTER) ? id : kernel_data_fetch(lights, id).object_id);
  }
  if (group == LIGHTGROUP_NONE) {
    return;
  }
  for (int i = 0; i < passes->num_lightgroups; i++) {
    if (passes->lightgroup[i] == group) {
      photon_gather_sum_add(&passes->lightgroup_light[i], light);
      return;
    }
  }
  if (passes->num_lightgroups < PHOTON_GATHER_MAX_LIGHTGROUPS) {
    passes->lightgroup[passes->num_lightgroups] = group;
    photon_gather_sum_init(&passes->lightgroup_light[passes->num_lightgroups]);
    photon_gather_sum_add(&passes->lightgroup_light[passes->num_lightgroups], light);
    passes->num_lightgroups++;
    return;
  }
  film_write_pass_spectrum(
      passes->buffer + passes->lightgroup_base + 3 * group,
      photon_gather_contribution(
          passes->throughput, light, passes->inv_kernel_area, passes->intensity));
}

/* The gather's dither far from the origin (M3.6.T3 item 4; M3.6.T0's F2). A photon's stored
 * position and the gather point both lie on the float lattice. Far away its step is a good part of
 * the radius (1.95 mm at 30 km), so the disk counts lattice points instead of measuring an area:
 * +9% at 30 km with a 1 cm radius, -7% at 7 mm (M3.6.T2). The photon's true position lies within
 * half a step of the stored one on each axis. Moving the stored one by a dither of that size makes
 * the expected count that of the true positions.
 *
 * The dither is a hash of the position's own bits and of the map's seed
 * (KernelPhotonMap::dither_seed, its pass's): a record gets one dither wherever it is read within
 * a pass, on the CPU and on the GPU (the same numbers; the last bit of the distance can differ, the
 * CPU's compiler may fuse a product into a sum), and another in the next pass, so that a pixel's
 * lattice error averages out over the passes instead of staying as a fixed pattern (M3.6.T3F
 * item 5).
 *
 * The true positions lie on the receiver, the dither fills the float cell on all three axes. So
 * while it dithers, a gather measures the disk in the receiver's plane
 * (photon_gather_dither_dist_sq()): the part of the offset along the receiver's normal, the
 * dither's and the lattice's own, would make the disk smaller than its area (by about a twelfth
 * of (step / radius)^2 on a wall that faces the far axis: -2% at a radius of 2 steps). The offset
 * is taken into the plane along one coordinate axis, the normal's largest: the two other
 * coordinates then place the record, each a lattice value and its dither, whose density is even.
 * Taken along the normal, a tilted receiver's in-plane position would be a mean of a coarse
 * coordinate and a fine one, and such a mean is densest at the gather point itself: +1.7% on a
 * 45-degree ramp at a radius of 1.6 steps.
 *
 * Only where the radius is under PHOTON_GATHER_DITHER_STEPS float steps of the gather point's
 * largest coordinate (a 1 cm radius beyond about 5 km): near the origin no gather changes. */
#define PHOTON_GATHER_DITHER_STEPS 16.0f

/* The distance between neighbouring floats of x's size, 2^(exponent - 23); 0 below 1.2e-38. Forced
 * inline: the photon trace's ray start uses it at every surface hit (photon_surface_ray_offset()),
 * and in the OptiX photon module ccl_device_inline is only a hint. */
ccl_device_forceinline float photon_float_step(const float x)
{
  return __uint_as_float(__float_as_uint(x) & 0x7f800000u) * 1.1920929e-7f;
}

/* Whether a gather at P with this radius dithers its records: one test per gather. */
ccl_device_inline bool photon_gather_dithers(const float3 P, const float radius_sq)
{
  const float steps = PHOTON_GATHER_DITHER_STEPS * photon_float_step(reduce_max(fabs(P)));
  return radius_sq < steps * steps;
}

/* A dithering gather's disk test of one record: the squared distance in the receiver's plane
 * between the gather point and the record's position moved by its dither, up to half a float step
 * of each of its coordinates. `d` is the record's position less the gather point (exact: both are
 * on the lattice), `Ng` the receiver's normal, `seed` the map's dither seed. On the GPU the
 * dither's products are rounded on their own, so that the compiler can't fuse them into the sums.
 *
 * The part along the normal doesn't count for the disk, but it stays bounded as the ball bounded
 * it: within the radius and three float steps (the lattice's and the dither's share of it is 2.6
 * steps at most), FLT_MAX beyond. The same-surface test after it has a slack of 1e-6 of the
 * position (30 mm at 30 km), more than a radius that dithers.
 *
 * Out of line on the GPU (M3.6.T3 item 4e): a record loop then holds the test and a call. Inline,
 * the three hashes were copied into every record loop of the CUDA photon binary
 * (photon_gather_cuda() +23% of its code), and the camera part of a photon render cost 0.6% to
 * 1.0% more, also where no gather dithers. */
#ifdef __KERNEL_GPU__
ccl_device_noinline
#else
ccl_device_inline
#endif
float photon_gather_dither_dist_sq(const float3 photon_P,
                                   const float3 d,
                                   const float3 Ng,
                                   const float radius_sq,
                                   const uint seed)
{
  const uint kx = __float_as_uint(photon_P.x);
  const uint ky = __float_as_uint(photon_P.y);
  const uint kz = __float_as_uint(photon_P.z);
  const float ux = hash_uint4_to_float(kx, ky, kz, seed ^ 0x6a09e667u) - 0.5f;
  const float uy = hash_uint4_to_float(kx, ky, kz, seed ^ 0xbb67ae85u) - 0.5f;
  const float uz = hash_uint4_to_float(kx, ky, kz, seed ^ 0x3c6ef372u) - 0.5f;
#ifdef __KERNEL_GPU__
  const float3 dither = make_float3(__fmul_rn(ux, photon_float_step(photon_P.x)),
                                    __fmul_rn(uy, photon_float_step(photon_P.y)),
                                    __fmul_rn(uz, photon_float_step(photon_P.z)));
#else
  const float3 dither = make_float3(ux * photon_float_step(photon_P.x),
                                    uy * photon_float_step(photon_P.y),
                                    uz * photon_float_step(photon_P.z));
#endif
  const float3 moved = d + dither;
  const float along = dot(moved, Ng);
  const float along_max = sqrtf(radius_sq) + 3.0f * photon_float_step(reduce_max(fabs(photon_P)));
  if (along * along > along_max * along_max) {
    return FLT_MAX;
  }
  /* Into the plane along the axis of the normal's largest component (the comment above
   * PHOTON_GATHER_DITHER_STEPS); on a receiver that faces an axis this is the normal itself. Ng is
   * a unit vector, so that component is 0.57 or more. */
  const float3 a = fabs(Ng);
  float3 in_plane = moved;
  if (a.x >= a.y && a.x >= a.z) {
    in_plane.x -= along / Ng.x;
  }
  else if (a.y >= a.z) {
    in_plane.y -= along / Ng.y;
  }
  else {
    in_plane.z -= along / Ng.z;
  }
  return dot(in_plane, in_plane);
}

#ifdef __PHOTON_GUIDE__
/* Guiding's credit (photon_caustics_types.h, "Guiding"): a gather picks one of its photons with
 * probability x_i / S, x_i being what photon i adds to the camera sample and S their sum, in the
 * loop's registers; after the loop it credits S x_i to that photon's cell, whose expectation is the
 * cell's sum of x_i^2. The random numbers are a sequence of the gather's own, seeded by the pixel,
 * the sample and the bounce, so they take nothing from the path's. */
struct PhotonGuideReservoir {
  uint rng;
  /* S, the picked photon's x and its index in the map (its word is read once, after the loop),
   * and what x is multiplied by after the loop: the kernel's normalization and the subset's
   * weight. */
  float sum;
  float x;
  uint index;
  float scale;
};

ccl_device_inline void photon_guide_reservoir_init(ccl_private PhotonGuideReservoir *r,
                                                   ConstIntegratorState state)
{
  r->rng = hash_uint3(INTEGRATOR_STATE(state, path, rng_pixel),
                      uint(INTEGRATOR_STATE(state, path, sample)),
                      uint(INTEGRATOR_STATE(state, path, bounce)) ^ 0x67756964u);
  r->sum = 0.0f;
  r->x = 0.0f;
  r->index = 0u;
  r->scale = 0.0f;
}

ccl_device_inline void photon_guide_reservoir_add(ccl_private PhotonGuideReservoir *r,
                                                  const float x,
                                                  const uint index)
{
  if (!(x > 0.0f)) {
    return;
  }
  r->sum += x;
  r->rng = r->rng * 747796405u + 2891336453u;
  if (float(r->rng >> 8) * (1.0f / 16777216.0f) * r->sum < x) {
    r->x = x;
    r->index = index;
  }
}

/* The value of a gather's one credit, S x_j in the camera sample's units. */
ccl_device_inline float photon_guide_credit_value(const ccl_private PhotonGuideReservoir *r,
                                                  const Spectrum throughput)
{
  const float k = r->scale * average(fabs(throughput));
  return (r->sum * k) * (r->x * k);
}

/* 64-bit counters: the CPU's atomics, the GPU's own (util/atomic.h has none there). */
#  ifdef __KERNEL_GPU__
#    define photon_guide_atomic_add64(p, v) \
      atomicAdd((unsigned long long *)(p), (unsigned long long)(v))
#  else
#    define photon_guide_atomic_add64(p, v) atomic_add_and_fetch_uint64((p), uint64_t(v))
#  endif

/* A gather's one credit, to the counters of the map's pass (integer adds: the order of the
 * threads doesn't show). `index` is the picked photon's in the map, `value` its credit. On the CPU
 * the gather calls this; on the GPU the gather writes both to its path state and the credit
 * kernel calls it, so that the shade kernels' code holds no counter. */
ccl_photon_outline void photon_guide_credit_add(const ccl_global KernelPhotonMap *map,
                                                const uint index,
                                                const float value)
{
  const uint word = map->guide_words[index];
  if (word == PHOTON_GUIDE_NONE) {
    return;
  }
  const uint emitter = photon_guide_word_emitter(word);
  if (emitter >= uint(map->guide_num_emitters)) {
    return;
  }
  /* A split family's parent record: the credit of its unsplit power (photon_guide_word_split()). */
  const uint split_log2 = photon_guide_word_split(word);
  int sum;
  uint add;
  if (!photon_guide_sum_quantize(
          (split_log2 != 0u) ? value * float(1u << (2u * split_log2)) : value, &sum, &add))
  {
    return;
  }
  uint64_t *share = map->guide_share +
                    (size_t(emitter) * PHOTON_GUIDE_RHO_BINS + photon_guide_word_rho(word)) *
                        PHOTON_GUIDE_SHARE_STRIDE;
  photon_guide_atomic_add64(&share[sum], add);
  photon_guide_atomic_add64(&share[PHOTON_GUIDE_SUMS], 1);
  const uint caster = photon_guide_word_caster(word);
  if ((word & PHOTON_GUIDE_INSIDE) && caster < uint(map->guide_num_casters)) {
    const size_t table = size_t(emitter) * size_t(map->guide_num_casters) + caster;
    photon_guide_atomic_add64(
        &map->guide_credit[(table * PHOTON_GUIDE_CELLS + photon_guide_word_cell(word)) *
                               PHOTON_GUIDE_SUMS +
                           sum],
        add);
  }
}

/* After a gather's loop: its credit, where a photon was picked. */
ccl_device_inline void photon_guide_credit(IntegratorState state,
                                           const ccl_global KernelPhotonMap *map,
                                           const ccl_private PhotonGuideReservoir *r,
                                           const Spectrum throughput)
{
  if (!(r->x > 0.0f)) {
    /* No photon was picked. */
    return;
  }
#  ifdef __KERNEL_GPU__
  INTEGRATOR_STATE_WRITE(state, path, photon_guide_index) = r->index;
  INTEGRATOR_STATE_WRITE(state, path, photon_guide_value) = photon_guide_credit_value(
      r, throughput);
#  else
  photon_guide_credit_add(map, r->index, photon_guide_credit_value(r, throughput));
#  endif
}
#else
struct PhotonGuideReservoir;
#endif

/* The random number of a camera vertex's gather subset (photon_gather_subset()): from the camera
 * path's own sequence, scrambled away from stock's dimensions. */
ccl_device_inline float photon_gather_subset_rand(KernelGlobals kg, ConstIntegratorState state)
{
  RNGState rng_state;
  path_state_rng_load(state, &rng_state);
  path_state_rng_scramble(&rng_state, 0x2c1f8e3b);
  return path_state_rng_1D(kg, &rng_state, PRNG_SURFACE_BSDF);
}

/* Reflected radiance from the photons around sd->P, for the camera path arriving at sd, within the
 * radius of `kern` (photon_gather_kernel()). With use_passes, also the light passes' split and the
 * light groups (PhotonGatherPasses). With more records in the query's cells than the map's
 * gather_cap, a subset of them (photon_gather_subset()). */
template<bool use_passes>
ccl_device Spectrum photon_gather(KernelGlobals kg,
                                  ConstIntegratorState state,
                                  ccl_private ShaderData *sd,
                                  const ccl_global KernelPhotonMap *map,
                                  const ccl_private PhotonGatherKernel *kern,
                                  const ccl_private PhotonGatherBounces *camera,
                                  ccl_private PhotonGatherPasses *passes,
#ifdef __PHOTON_CLASS_RULE__
                                  ccl_private PhotonGatherDirect *direct,
#endif
                                  ccl_private PhotonGuideReservoir *guide = nullptr)
{
  PhotonGatherSum L;
  photon_gather_sum_init(&L);
  const float3 P = sd->P;
  const int3 lo = photon_grid_gather_corner(P, map->cell_size_inv);

  /* The kernel is a disk on the receiver's surface, not a ball: a photon may lie off the tangent
   * plane by the kernel's half thickness plus what the surface's curvature explains. On a sphere
   * of radius R, a photon at distance d is d^2 / 2R off the plane and its normal is tilted by
   * about d / R, so |d| * |N_photon - Ng| (about d^2 / R) covers it, also on faceted meshes. A
   * photon on the other side of a closed thin shell has a parallel normal and is rejected once the
   * shell is thicker than the half thickness; a curved shell must also be thicker than its sag
   * r^2 / 2R. The ball's 1 / (pi r^2) normalization stays: a ball cuts exactly that area from a
   * sphere. A few float steps of |P| are added to the half thickness, so that far from the origin
   * the kernel gets thicker instead of losing photons on the receiver itself. */
  const float half_thickness = kern->half_thickness + 1e-6f * reduce_max(fabs(P));
  /* Rough reflection lobes gather as diffuse closures do (M3.T8); without one the gather is the
   * rule without the threshold. */
  const bool has_rough = photon_shader_has_rough(kg, sd);

  /* The cell size is twice the radius, so exactly 2x2x2 cells. Different cells can share a slot;
   * visit each slot once so no photon is counted twice. */
  uint slots[8];
  int num_slots = 0;
  for (int z = lo.z; z <= lo.z + 1; z++) {
    for (int y = lo.y; y <= lo.y + 1; y++) {
      for (int x = lo.x; x <= lo.x + 1; x++) {
        const uint slot = photon_grid_slot(make_int3(x, y, z), map->table_mask);
        bool seen = false;
        for (int i = 0; i < num_slots; i++) {
          seen |= (slots[i] == slot);
        }
        if (!seen) {
          slots[num_slots++] = slot;
        }
      }
    }
  }

  uint begins[8];
  uint ends[8];
  uint num_records = 0;
  for (int s = 0; s < num_slots; s++) {
#ifdef __KERNEL_GPU__
    /* Without the GPU grid's occupancy bits (PHOTON_GRID_OCCUPIED). */
    begins[s] = map->cell_start[slots[s]] & PHOTON_GRID_START_MASK;
    ends[s] = map->cell_start[slots[s] + 1] & PHOTON_GRID_START_MASK;
#else
    /* The CPU's grid has no occupancy bits: its starts use all 32 bits. */
    begins[s] = map->cell_start[slots[s]];
    ends[s] = map->cell_start[slots[s] + 1];
#endif
    num_records += ends[s] - begins[s];
  }
  /* A subset of the records if they are too many, each weighted by the stride (an exact 1
   * otherwise). */
  const PhotonGatherSubset subset = photon_gather_subset(
      num_records,
      map->gather_cap,
      (map->gather_cap > 0u && num_records > map->gather_cap) ?
          photon_gather_subset_rand(kg, state) :
          0.0f);
  const float subset_weight = float(subset.stride);
  /* Far from the origin the records' positions are dithered and the disk is measured in the
   * receiver's plane (photon_gather_dither_dist_sq()). */
  const bool dither = photon_gather_dithers(P, kern->radius_sq);

  uint base = 0;
  for (int s = 0; s < num_slots; s++) {
    const uint begin = begins[s];
    const uint end = ends[s];
    const uint len = end - begin;
    const uint skip = photon_gather_subset_first(base, subset.offset, subset.stride, len);
    base += len;
    for (uint k = begin + skip; k < end; k += subset.stride) {
      PHOTON_MAP_SURFACE_RECORD(photon, map, k);
      const float3 d = photon_record_P(photon) - P;
      const float dist_sq = dither ?
                                photon_gather_dither_dist_sq(photon_record_P(photon),
                                                             d,
                                                             sd->Ng,
                                                             kern->radius_sq,
                                                             map->dither_seed) :
                                dot(d, d);
      if (dist_sq > kern->radius_sq) {
        continue;
      }
      /* Same surface. Photons that arrived from either side are kept: the receiver's BSDF decides
       * what reaches the camera side, so a translucent closure picks up light arriving from
       * behind, while a diffuse one evaluates to zero for it. */
      const float3 photon_N = photon_record_N(photon);
      const float cos_n = dot(photon_N, sd->Ng);
      if (fabsf(cos_n) < 0.9f) {
        continue;
      }
      const float3 photon_N_aligned = (cos_n < 0.0f) ? -photon_N : photon_N;
      const float max_plane_distance = half_thickness +
                                       sqrtf(dist_sq * len_squared(photon_N_aligned - sd->Ng));
      if (fabsf(dot(d, sd->Ng)) > max_plane_distance) {
        continue;
      }

      const float3 wo = photon_record_wi(photon);
      const float cos_NgO = dot(sd->Ng, wo);
      const float cos_g = fabsf(cos_NgO);
      if (cos_g <= 1e-4f) {
        continue;
      }

      /* Bounce limits and object ray visibility. The receiver's bounce is a transmission if the
       * photon arrived on the other side from the camera path. */
      const bool receiver_transmits = (cos_NgO > 0.0f) != (dot(sd->Ng, sd->wi) > 0.0f);
      const PhotonRecordMeta meta = photon_record_meta(photon);
      const bool allow_diffuse = photon_gather_bounces_allow(
          kg,
          map,
          camera,
          meta,
          receiver_transmits ? PHOTON_RECEIVER_TRANSMIT : PHOTON_RECEIVER_REFLECT);
      /* A rough reflection lobe's bounce is a glossy reflection, on the camera's side only (M3.T8:
       * transmission lobes are sharp). Its share takes only the photon's direct part (M3.IQF): a
       * camera path that leaves by the lobe finds the rest at the photon's previous vertex or
       * beyond, from the denser photon light there (KernelPhoton::direct). */
      const bool allow_rough = has_rough && meta.direct && !receiver_transmits &&
                               photon_gather_bounces_allow(
                                   kg, map, camera, meta, PHOTON_RECEIVER_GLOSSY);
      if (!allow_diffuse && !allow_rough) {
        continue;
      }

      /* Cycles' one-sample MIS over closures: the camera path would have sampled this direction
       * from a diffuse closure with probability pdf_diffuse / pdf_all, and weighted it by the sum
       * of all closures. A closure whose sampler rejects the direction contributes nothing to
       * pdf_diffuse, but still to eval_all and pdf_all, as in surface_shader_bsdf_sample_closure()
       * where a rejected sample ends the path and the MIS sums include every closure. Rough
       * reflection lobes count as diffuse closures (M3.T8), each closure under its own bounce's
       * limits and ray visibility. */
      Spectrum eval_all = zero_spectrum();
      float pdf_all = 0.0f;
      float pdf_diffuse = 0.0f;
      BsdfEval split_eval;
      if (use_passes) {
        bsdf_eval_init(&split_eval, zero_spectrum());
      }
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
        if (use_passes && passes->split) {
          bsdf_eval_accum(&split_eval, sc, wo, eval * sc->weight);
        }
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
        continue;
      }

      /* The photon density is flux per unit of geometric area, while Cycles' BSDF evaluation
       * includes the cosine to the shading normal: divide by the geometric cosine. */
      const Spectrum power = rgb_to_spectrum(photon_record_power(photon));
#ifdef __PHOTON_CLASS_RULE__
      /* The direct caustic (M3.11.T1): its share summed with the same term; the test filter skips
       * the other class everywhere but in Guiding's credit. */
      bool keep = true;
      if (direct) {
        const bool is_direct = direct->camera_sharp && meta.caustic_direct;
        keep = photon_gather_direct_keeps(direct->filter, is_direct);
        if (keep && is_direct && direct->sum) {
          photon_gather_sum_add(&direct->L, eval_all * (pdf_diffuse / (pdf_all * cos_g)) * power);
        }
      }
      if (keep) {
        photon_gather_sum_add(&L, eval_all * (pdf_diffuse / (pdf_all * cos_g)) * power);
      }
#else
      photon_gather_sum_add(&L, eval_all * (pdf_diffuse / (pdf_all * cos_g)) * power);
#endif
#ifdef __PHOTON_GUIDE__
      if (guide) {
        photon_guide_reservoir_add(
            guide,
            average(fabs(eval_all * (pdf_diffuse / (pdf_all * cos_g)) * power)),
            k);
      }
#endif

#ifdef __PHOTON_CLASS_RULE__
      if (use_passes && keep) {
#else
      if (use_passes) {
#endif
        const float weight = pdf_diffuse / (pdf_all * cos_g) * subset_weight;
        if (passes->split) {
          photon_gather_sum_add(&passes->diffuse, split_eval.diffuse * weight * power);
          photon_gather_sum_add(&passes->glossy, split_eval.glossy * weight * power);
        }
        if (passes->lightgroups) {
          photon_gather_lightgroup_add(
              kg, passes, map, photon.light_flags, eval_all * weight * power);
        }
      }
    }
  }

#ifdef __PHOTON_GUIDE__
  if (guide) {
    guide->scale = kern->inv_kernel_area * subset_weight;
  }
#endif
#ifdef __PHOTON_CLASS_RULE__
  if (direct) {
    direct->scale = kern->inv_kernel_area * subset_weight;
  }
#endif
  /* The subset's weight on the sum (exactly the sum without a subset). */
  return photon_gather_sum_get(&L) * (kern->inv_kernel_area * subset_weight);
}

/* Write gathered light to the light passes, always the Indirect ones (the camera path connects to
 * the light after at least the receiver's bounce), as film_write_direct_light() writes the light
 * of a shadow ray: by the path's pass weights if it has them, else by the receiver's split. */
ccl_device_inline void photon_gather_write_light_passes(KernelGlobals kg,
                                                        ConstIntegratorState state,
                                                        const uint32_t path_flag,
                                                        const Spectrum contribution,
                                                        const Spectrum diffuse,
                                                        const Spectrum glossy,
                                                        ccl_global float *ccl_restrict buffer)
{
  Spectrum diffuse_part;
  Spectrum glossy_part;
  if (path_flag & PATH_RAY_SURFACE_PASS) {
    const Spectrum diffuse_weight = INTEGRATOR_STATE(state, path, pass_diffuse_weight);
    const Spectrum glossy_weight = INTEGRATOR_STATE(state, path, pass_glossy_weight);
    diffuse_part = diffuse_weight * contribution;
    glossy_part = glossy_weight * contribution;
  }
  else if (path_flag & PATH_RAY_VOLUME_PASS) {
    if (kernel_data.film.pass_volume_indirect != PASS_UNUSED) {
      film_write_pass_spectrum(buffer + kernel_data.film.pass_volume_indirect, contribution);
    }
    return;
  }
  else {
    diffuse_part = diffuse;
    glossy_part = glossy;
  }

  if (kernel_data.film.pass_glossy_indirect != PASS_UNUSED) {
    film_write_pass_spectrum(buffer + kernel_data.film.pass_glossy_indirect, glossy_part);
  }
  if (kernel_data.film.pass_transmission_indirect != PASS_UNUSED) {
    /* What isn't diffuse or glossy, as in stock. */
    film_write_pass_spectrum(buffer + kernel_data.film.pass_transmission_indirect,
                             contribution - diffuse_part - glossy_part);
  }
  if (kernel_data.film.pass_diffuse_indirect != PASS_UNUSED) {
    film_write_pass_spectrum(buffer + kernel_data.film.pass_diffuse_indirect, diffuse_part);
  }
}

/* photon_gather_write_light_passes() under Noise Threshold's probe test (M3.STF item 2): the
 * light passes' photon light, kept apart from their path-traced light (PASS_PHOTON_NT_LIGHT),
 * weighted by photon counts (the light carries the map's weight), so that the read-out divides
 * it by W as Combined's (kernel/film/read.h) and the passes still add up to Combined. */
ccl_photon_nt_outline void photon_nt_write_light_passes(KernelGlobals kg,
                                                        ConstIntegratorState state,
                                                        const uint32_t path_flag,
                                                        const Spectrum contribution,
                                                        const Spectrum diffuse,
                                                        const Spectrum glossy,
                                                        ccl_global float *ccl_restrict buffer)
{
  Spectrum diffuse_part;
  Spectrum glossy_part;
  if (path_flag & PATH_RAY_SURFACE_PASS) {
    const Spectrum diffuse_weight = INTEGRATOR_STATE(state, path, pass_diffuse_weight);
    const Spectrum glossy_weight = INTEGRATOR_STATE(state, path, pass_glossy_weight);
    diffuse_part = diffuse_weight * contribution;
    glossy_part = glossy_weight * contribution;
  }
  else if (path_flag & PATH_RAY_VOLUME_PASS) {
    if (kernel_data.film.pass_photon_nt_volume != PASS_UNUSED) {
      film_write_pass_spectrum(buffer + kernel_data.film.pass_photon_nt_volume, contribution);
    }
    return;
  }
  else {
    diffuse_part = diffuse;
    glossy_part = glossy;
  }

  if (kernel_data.film.pass_photon_nt_glossy != PASS_UNUSED) {
    film_write_pass_spectrum(buffer + kernel_data.film.pass_photon_nt_glossy, glossy_part);
  }
  if (kernel_data.film.pass_photon_nt_transmission != PASS_UNUSED) {
    film_write_pass_spectrum(buffer + kernel_data.film.pass_photon_nt_transmission,
                             contribution - diffuse_part - glossy_part);
  }
  if (kernel_data.film.pass_photon_nt_diffuse != PASS_UNUSED) {
    film_write_pass_spectrum(buffer + kernel_data.film.pass_photon_nt_diffuse, diffuse_part);
  }
}

/* Set up the light passes and light groups that gathered light goes to, as
 * film_write_direct_light() puts the light of camera paths: not on a path that has hit a shadow
 * catcher. Returns whether there are any. */
ccl_device_inline bool photon_gather_passes_init(KernelGlobals kg,
                                                 ConstIntegratorState state,
                                                 const ccl_global KernelPhotonMap *map,
                                                 const uint32_t path_flag,
                                                 ccl_global float *buffer,
                                                 const Spectrum throughput,
                                                 ccl_private PhotonGatherPasses *passes)
{
  bool any_pass = (kernel_data.film.light_pass_flag & PASS_ANY) &&
                  !(path_flag & PATH_RAY_SHADOW_CATCHER_HIT);
  passes->intensity = map->intensity;
  passes->lightgroup_base = kernel_data.film.pass_lightgroup;
  if (kernel_data.film.pass_photon_nt != PASS_UNUSED) {
    /* Noise Threshold's probe test (M3.STF): a probe sample keeps no photon light, so it writes
     * none to the light passes and light groups either. A kept sample's light goes to the light
     * groups' photon light weighted by w, as Combined's, or with equal weights where they have none
     * (item 2, Film::device_update()). */
    if (path_flag & PATH_RAY_PHOTON_NT_PROBE) {
      any_pass = false;
    }
    else if (kernel_data.film.pass_photon_nt_lightgroup != PASS_UNUSED) {
      passes->intensity *= map->nt_weight;
      passes->lightgroup_base = kernel_data.film.pass_photon_nt_lightgroup;
    }
    else {
      passes->intensity *= PHOTON_NT_KEPT_SCALE;
    }
  }
  passes->light_passes = any_pass && (kernel_data.kernel_features & KERNEL_FEATURE_LIGHT_PASSES);
  passes->lightgroups = any_pass && kernel_data.film.pass_lightgroup != PASS_UNUSED;
  passes->split = passes->light_passes && !(path_flag & PATH_RAY_ANY_PASS);
  photon_gather_sum_init(&passes->diffuse);
  photon_gather_sum_init(&passes->glossy);
  passes->num_lightgroups = 0;
  passes->buffer = buffer;
  passes->throughput = throughput;
  passes->inv_kernel_area = map->inv_kernel_area;
  return passes->light_passes || passes->lightgroups;
}

/* The camera path's bounce counts, for photon_gather_bounces_allow(). */
ccl_device_inline PhotonGatherBounces photon_gather_camera_bounces(ConstIntegratorState state)
{
  PhotonGatherBounces camera;
  camera.bounce = INTEGRATOR_STATE(state, path, bounce);
  camera.diffuse = INTEGRATOR_STATE(state, path, diffuse_bounce);
  camera.glossy = INTEGRATOR_STATE(state, path, glossy_bounce);
  camera.transmission = INTEGRATOR_STATE(state, path, transmission_bounce);
  camera.transparent = INTEGRATOR_STATE(state, path, transparent_bounce);
  camera.volume = INTEGRATOR_STATE(state, path, volume_bounce);
  return camera;
}

/* film_write_combined_pass() for photon light. Light Bender (D63), M3.GF item 10 (D74, method
 * (a)): under Noise Threshold with photons (PASS_PHOTON_ADAPTIVE allocated) the light goes to the
 * adaptive aux buffer on every sample with weight 1 instead of on half of them with weight 2, so
 * it cancels in the stop test's I - A, and the pass sums it over RGB, so the stop test leaves it
 * out of the intensity too (film_adaptive_sampling_convergence_check()): a pixel stops on its
 * path-traced noise, and the stopping time doesn't follow the photon values (stock's test let a
 * pixel whose gathers found no photon yet stop early, which made dim photon light read dark). */
ccl_device_inline void photon_film_write_combined(KernelGlobals kg,
                                                  const PathRayVisibility path_visibility,
                                                  const uint32_t path_flag,
                                                  const int sample,
                                                  const Spectrum contribution,
                                                  ccl_global float *ccl_restrict buffer)
{
  if (kernel_data.film.pass_photon_adaptive == PASS_UNUSED) {
    film_write_combined_pass(kg, path_visibility, path_flag, sample, contribution, buffer);
    return;
  }
#ifdef __SHADOW_CATCHER__
  if (film_write_shadow_catcher(kg, path_flag, contribution, buffer)) {
    return;
  }
#endif
  if (kernel_data.film.light_pass_flag & PASSMASK(COMBINED)) {
    film_write_pass_spectrum(buffer + kernel_data.film.pass_combined, contribution);
    const float3 rgb = spectrum_to_rgb(contribution);
    if (kernel_data.film.pass_adaptive_aux_buffer != PASS_UNUSED) {
      film_write_pass_float4(buffer + kernel_data.film.pass_adaptive_aux_buffer,
                             make_float4(rgb.x, rgb.y, rgb.z, 0.0f));
    }
    film_write_pass_float(buffer + kernel_data.film.pass_photon_adaptive, rgb.x + rgb.y + rgb.z);
  }
  film_write_volume_scattering_guiding_pass(kg, buffer, path_visibility, path_flag, contribution);
}

/* Light Bender (D63), M3.STF: Noise Threshold's probe test while caustic photons render
 * (PASS_PHOTON_NT; PHOTON_NT_* in photon_caustics_types.h). The light `light` of one gather
 * (throughput x L x the map's Intensity) of a sample marked in path_flag or not
 * (PATH_RAY_PHOTON_NT_PROBE, never read from a value: x has any sign under dispersion, M3.STF-B).
 * A probe sample keeps none: its running total t, *probe, grows by the light's RGB sum x, and the
 * stop test's sums get w x and w ((t + x)^2 - t^2), so over all its gathers they hold w X and w X^2
 * of the sample's total X; returns false. A kept sample writes w x light to
 * Combined's photon light (the Caustics pass, or PASS_PHOTON_NT_COMBINED: the same light, so
 * with the Caustics pass on it is written once) instead of Combined and the aux buffer; the matte
 * and volume guiding passes keep equal weights (x PHOTON_NT_KEPT_SCALE); returns true. A photon
 * gather never runs on a path that renders the Shadow Catcher pass
 * (integrate_surface_photon_gather()), so film_write_shadow_catcher() returns false for its light
 * and Combined gets the light exactly as the Caustics pass does. */
ccl_photon_nt_outline bool photon_nt_write(KernelGlobals kg,
                                           const ccl_global KernelPhotonMap *map,
                                           const PathRayVisibility path_visibility,
                                           const uint32_t path_flag,
                                           ccl_private float *probe,
                                           const Spectrum light,
#ifdef __PHOTON_CLASS_RULE__
                                           const Spectrum light_direct,
#endif
                                           ccl_global float *ccl_restrict buffer)
{
  const float w = map->nt_weight;
  if (path_flag & PATH_RAY_PHOTON_NT_PROBE) {
    const float3 rgb = spectrum_to_rgb(ensure_finite(light));
    const float x = rgb.x + rgb.y + rgb.z;
    const float t = *probe;
    const float wx = w * x;
    ccl_global float *nt = buffer + kernel_data.film.pass_photon_nt;
    film_write_pass_float(nt + PHOTON_NT_PROBE, wx);
    film_write_pass_float(nt + PHOTON_NT_PROBE_SQUARE, wx * (x + 2.0f * t));
    *probe = t + x;
    return false;
  }
  const Spectrum weighted = ensure_finite(light * w);
  const Spectrum equal = ensure_finite(light * PHOTON_NT_KEPT_SCALE);
#ifdef __SHADOW_CATCHER__
  if (!film_write_shadow_catcher(kg, path_flag, equal, buffer))
#endif
  {
    if ((kernel_data.film.light_pass_flag & PASSMASK(COMBINED)) &&
        kernel_data.film.pass_photon_nt_combined != kernel_data.film.pass_caustics)
    {
      film_write_pass_spectrum(buffer + kernel_data.film.pass_photon_nt_combined, weighted);
    }
    film_write_volume_scattering_guiding_pass(kg, buffer, path_visibility, path_flag, equal);
  }
  if (kernel_data.film.pass_caustics != PASS_UNUSED) {
    film_write_pass_spectrum(buffer + kernel_data.film.pass_caustics, weighted);
  }
#ifdef __PHOTON_CLASS_RULE__
  /* The direct caustic's share (M3.11.T1), weighted as the Caustics pass; read out by 1 / W as it
   * is (PassAccessor). Matte paths only in a scene with a shadow catcher. */
  if (photon_direct_pass_write(kg, path_flag)) {
    film_write_pass_spectrum(buffer + kernel_data.film.pass_caustics_direct,
                             ensure_finite(light_direct * w));
    /* M3.11.T1F: and with the matte's equal weights (as `equal` above), which the denoisers
     * hold out of the matte: this one is read per sample like the matte, so the matte's holdout
     * removes exactly its direct light. Only in a scene with a catcher, where the direct pass
     * has matte paths only. */
    if (kernel_data.film.pass_caustics_direct_matte != PASS_UNUSED) {
      film_write_pass_spectrum(buffer + kernel_data.film.pass_caustics_direct_matte,
                               ensure_finite(light_direct * PHOTON_NT_KEPT_SCALE));
    }
  }
#endif
  return true;
}

/* Write gathered light L to the combined and Caustics passes, and to the light passes (as
 * pass_flag files it) and light groups set up in passes; L_direct, the direct caustic's share of L
 * (M3.11.T1, zero without the direct pass), to the direct pass by the Caustics pass's weights. */
ccl_device_inline void photon_gather_write(KernelGlobals kg,
                                           IntegratorState state,
                                           const ccl_global KernelPhotonMap *map,
                                           const uint32_t path_flag,
                                           const uint32_t pass_flag,
                                           const Spectrum throughput,
                                           const Spectrum L,
#ifdef __PHOTON_CLASS_RULE__
                                           const Spectrum L_direct,
#endif
                                           const ccl_private PhotonGatherPasses *passes,
                                           ccl_global float *ccl_restrict buffer)
{
#ifdef __PHOTON_CLASS_RULE__
  if (is_zero(L) && is_zero(L_direct)) {
#else
  if (is_zero(L)) {
#endif
    return;
  }

  /* The photon budget under Noise Threshold (PathTrace::photon_pass_paths()): in the passes of the
   * first adaptive interval a pixel whose gather finds light (the surface gather, or any fog
   * segment's) is marked a caustic pixel. Every write stores the same 1, so the marks don't depend
   * on order and need no atomics. The GPU's map of the pass holds the marks (null after the first
   * interval), the CPU's kernel globals. */
#ifdef __KERNEL_GPU__
  ccl_global uchar *caustic_pixels = map->caustic_pixels;
#else
  uchar *caustic_pixels = kg->photon_caustic_pixels;
#endif
  if (caustic_pixels != nullptr) {
    caustic_pixels[INTEGRATOR_STATE(state, path, render_pixel_index)] = 1;
  }

  const PathRayVisibility path_visibility = INTEGRATOR_STATE(state, path, visibility);
  /* The Intensity of the light passes. */
  float intensity = map->intensity;
  const bool use_nt = kernel_data.film.pass_photon_nt != PASS_UNUSED;
  if (use_nt) {
    /* Noise Threshold's probe test (M3.STF): Combined's and the Caustics pass's photon light
     * weighted by photon counts, or a probe's sums. A kept sample's light goes to the Indirect
     * light passes' photon light weighted by w too (item 2), so they add up to Combined. */
    float probe = (path_flag & PATH_RAY_PHOTON_NT_PROBE) ?
                      INTEGRATOR_STATE(state, path, photon_probe) :
                      0.0f;
#ifdef __PHOTON_CLASS_RULE__
    if (!photon_nt_write(kg,
                         map,
                         path_visibility,
                         path_flag,
                         &probe,
                         throughput * L * intensity,
                         throughput * L_direct * intensity,
                         buffer))
#else
    if (!photon_nt_write(
            kg, map, path_visibility, path_flag, &probe, throughput * L * intensity, buffer))
#endif
    {
      INTEGRATOR_STATE_WRITE(state, path, photon_probe) = probe;
      return;
    }
    intensity *= map->nt_weight;
  }

  Spectrum contribution = throughput * L;
  if (intensity != 1.0f) {
    /* Intensity, an artistic choice: skipped at 1, so the default is exactly the estimate. */
    contribution *= intensity;
  }
  /* Not clamped (decision D26): photon light is a smooth density estimate, not a firefly, and
   * Clamp Indirect would flatten every bright caustic. As for camera path samples, non-finite
   * values are removed. */
  contribution = ensure_finite(contribution);

  if (!use_nt) {
    const int sample = INTEGRATOR_STATE(state, path, sample);
    photon_film_write_combined(kg, path_visibility, path_flag, sample, contribution, buffer);
    if (kernel_data.film.pass_caustics != PASS_UNUSED) {
      film_write_pass_spectrum(buffer + kernel_data.film.pass_caustics, contribution);
    }
#ifdef __PHOTON_CLASS_RULE__
    /* The direct caustic's share (M3.11.T1), by the Caustics pass's expression. Matte paths only
     * in a scene with a shadow catcher. */
    if (photon_direct_pass_write(kg, path_flag)) {
      Spectrum contribution_direct = throughput * L_direct;
      if (intensity != 1.0f) {
        contribution_direct *= intensity;
      }
      film_write_pass_spectrum(buffer + kernel_data.film.pass_caustics_direct,
                               ensure_finite(contribution_direct));
    }
#endif
  }

  if (passes->light_passes) {
    Spectrum diffuse = zero_spectrum();
    Spectrum glossy = zero_spectrum();
    if (passes->split) {
      diffuse = photon_gather_contribution(throughput,
                                           photon_gather_sum_get(&passes->diffuse),
                                           passes->inv_kernel_area,
                                           intensity);
      glossy = photon_gather_contribution(throughput,
                                          photon_gather_sum_get(&passes->glossy),
                                          passes->inv_kernel_area,
                                          intensity);
    }
    if (use_nt) {
      photon_nt_write_light_passes(kg, state, pass_flag, contribution, diffuse, glossy, buffer);
    }
    else {
      photon_gather_write_light_passes(
          kg, state, pass_flag, contribution, diffuse, glossy, buffer);
    }
  }
  if (passes->lightgroups) {
    /* The light groups' passes, or under the probe test their photon light
     * (photon_gather_passes_init()). */
    for (int i = 0; i < passes->num_lightgroups; i++) {
      film_write_pass_spectrum(
          buffer + passes->lightgroup_base + 3 * passes->lightgroup[i],
          photon_gather_contribution(throughput,
                                     photon_gather_sum_get(&passes->lightgroup_light[i]),
                                     passes->inv_kernel_area,
                                     passes->intensity));
    }
  }
}

#if defined(__KERNEL_CUDA_PHOTON__)
/* The CUDA photon kernels' gather (kernel/device/cuda/kernel_photon.cu): the early-out by the
 * grid's occupancy bits, and Lambertian receivers deferred to the end of the kernel, where the
 * warp gathers them. Returns false for a vertex that photon_gather() is to gather. */
ccl_device bool photon_gather_cuda(KernelGlobals kg,
                                   ConstIntegratorState state,
                                   ccl_private ShaderData *sd,
                                   const ccl_global KernelPhotonMap *map,
                                   const ccl_private PhotonGatherBounces *camera,
                                   ccl_global float *buffer,
                                   const Spectrum throughput,
                                   const uint32_t path_flag,
                                   const bool use_passes);
#  ifdef __PHOTON_CLASSES__
/* The same for a query classed by the direct caustic (M3.11.T1), out of line: in the classed
 * binaries only (kernel_photon_classes*.cu). */
ccl_device_forceinline bool photon_gather_cuda_classed(const uint32_t path_flag);
ccl_device_noinline bool photon_gather_cuda_classes(KernelGlobals kg,
                                                    ConstIntegratorState state,
                                                    ccl_private ShaderData *sd,
                                                    const ccl_global KernelPhotonMap *map,
                                                    const ccl_private PhotonGatherBounces *camera,
                                                    ccl_global float *buffer,
                                                    const Spectrum throughput,
                                                    const uint32_t path_flag,
                                                    const bool use_passes);
#  endif
#endif

/* Gather at a camera vertex that has no diffuse bounce before it, and write the result to the
 * combined and Caustics passes, and to the light passes and light groups if the scene has them.
 * Kept out of line so the surface kernel is unchanged when the photon pass is off. */
ccl_device_noinline void integrate_surface_photon_gather(KernelGlobals kg,
                                                         IntegratorState state,
                                                         ccl_private ShaderData *sd,
                                                         ccl_global float *ccl_restrict
                                                             render_buffer)
{
  const ccl_global KernelPhotonMap *map = photon_kernel_map(kg, state);
  if (map == nullptr || map->num_photons == 0 || !photon_shader_gathers(kg, sd)) {
    return;
  }

  /* M3.13.T2: a neighbour inside the radius can supply photons even when this object
   * stores none. Check the camera hit (also a subsurface exit) before either gather. */
  if ((kernel_data.integrator.use_photon_caustics & PHOTON_CAUSTICS_KERNEL_SELECTED) &&
      (sd->object_flag & SD_OBJECT_PHOTON_NO_RECEIVE))
  {
    return;
  }

  const uint32_t path_flag = INTEGRATOR_STATE(state, path, flag);
  /* The copy of a camera path that renders the Shadow Catcher pass sees only shadow catcher
   * objects (SHADOW_CATCHER_PATH_VISIBILITY), so in stock it gets no caustics of other objects.
   * Photons were traced through the whole scene: no gather there. The caustic lands in Combined
   * through the main path, as in stock. */
  if (path_flag & PATH_RAY_SHADOW_CATCHER_PASS) {
    return;
  }
  /* Volume Caustics: after a scatter in a volume the path has gathered along that segment
   * already (integrate_volume_photon_gather() and its heterogeneous variant). */
  if (path_flag & PATH_RAY_VOLUME_CAUSTICS) {
    return;
  }

  ccl_global float *buffer = film_pass_pixel_render_buffer(kg, state, render_buffer);
  const Spectrum throughput = INTEGRATOR_STATE(state, path, throughput);
  const PhotonGatherBounces camera = photon_gather_camera_bounces(state);

  PhotonGatherPasses passes;
  const bool use_passes = photon_gather_passes_init(
      kg, state, map, path_flag, buffer, throughput, &passes);
#if defined(__KERNEL_CUDA_PHOTON__)
#  ifdef __PHOTON_CLASSES__
  if (photon_gather_cuda_classed(path_flag) ?
          photon_gather_cuda_classes(
              kg, state, sd, map, &camera, buffer, throughput, path_flag, use_passes) :
          photon_gather_cuda(
              kg, state, sd, map, &camera, buffer, throughput, path_flag, use_passes))
  {
    return;
  }
#  else
  if (photon_gather_cuda(kg, state, sd, map, &camera, buffer, throughput, path_flag, use_passes))
  {
    return;
  }
#  endif
#endif
  /* The gather's radius: the map's, or its own with Radius per Pixel (M3.T8-B). */
  const PhotonGatherKernel kern = photon_gather_kernel(map, sd);
  passes.inv_kernel_area = kern.inv_kernel_area;
#ifdef __PHOTON_CLASS_RULE__
  /* The direct caustic's share (M3.11.T1), only with the direct pass or the test filter. */
  PhotonGatherDirect direct_sum;
  PhotonGatherDirect *direct = photon_gather_direct_init(kg, path_flag, &direct_sum) ?
                                   &direct_sum :
                                   nullptr;
#endif
#ifdef __PHOTON_GUIDE__
  /* Guiding: the gather's credit, where its map's pass is being counted. */
  PhotonGuideReservoir guide_reservoir;
  PhotonGuideReservoir *guide = nullptr;
  if (map->guide_share != nullptr) {
    photon_guide_reservoir_init(&guide_reservoir, state);
    guide = &guide_reservoir;
  }
#  ifdef __PHOTON_CLASS_RULE__
  const Spectrum L = use_passes ? photon_gather<true>(
                                      kg, state, sd, map, &kern, &camera, &passes, direct, guide) :
                                  photon_gather<false>(
                                      kg, state, sd, map, &kern, &camera, nullptr, direct, guide);
#  else
  const Spectrum L = use_passes ?
                         photon_gather<true>(kg, state, sd, map, &kern, &camera, &passes, guide) :
                         photon_gather<false>(kg, state, sd, map, &kern, &camera, nullptr, guide);
#  endif
  if (guide) {
    photon_guide_credit(state, map, guide, throughput);
  }
#elif defined(__PHOTON_CLASS_RULE__)
  const Spectrum L = use_passes ?
                         photon_gather<true>(kg, state, sd, map, &kern, &camera, &passes, direct) :
                         photon_gather<false>(kg, state, sd, map, &kern, &camera, nullptr, direct);
#else
  const Spectrum L = use_passes ?
                         photon_gather<true>(kg, state, sd, map, &kern, &camera, &passes) :
                         photon_gather<false>(kg, state, sd, map, &kern, &camera, nullptr);
#endif
#ifdef __PHOTON_CLASS_RULE__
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
#else
  photon_gather_write(kg, state, map, path_flag, path_flag, throughput, L, &passes, buffer);
#endif
}

/* The beam estimate on the GPU (Volume Caustics on OptiX). The volume photons near a camera
 * segment are found by a ray through an acceleration structure over them, built per pass
 * (PhotonCausticsGPU::build_volume_accel(), kernel/device/optix/kernel_photon_volume.cu); its
 * any-hit program adds each photon that counts to the query the ray's payload points to
 * (photon_beam_cluster()). One query serves a homogeneous segment, or the chunks of a
 * heterogeneous segment's walk (integrate_volume_photon_gather_heterogeneous()). */

/* The part of a camera ray whose volume photons count: those at distance t along it in [t_lo,
 * t_hi], or [t_lo, t_hi) with open_hi, and within the gather radius of it, as on the CPU. Photons
 * are measured from S, at t0 along the camera ray, so that their rounding follows the traced
 * part's extent, not the camera's distance. S and t0 stay the same for a whole camera segment
 * while [t_lo, t_hi) moves along it (photon_beam_ray_piece(), the chunks of a heterogeneous
 * segment's walk): a photon then has the same t in every piece, so consecutive half-open pieces
 * count it exactly once. */
struct PhotonBeamRay {
  float3 S;
  float3 D;
  float t0;
  float t_lo;
  float t_hi;
  bool open_hi;
};

/* S = P + D t0, with explicit rounding on the GPU, so that the trace and the exactly-once check's
 * brute-force count (photon_beam_check_brute) get the same floats. */
ccl_device_inline void photon_beam_ray_init(ccl_private PhotonBeamRay *ray,
                                            const float3 P,
                                            const float3 D,
                                            const float t_lo,
                                            const float t_hi,
                                            const bool open_hi,
                                            const float t0)
{
#ifdef __KERNEL_GPU__
  ray->S = make_float3(__fadd_rn(P.x, __fmul_rn(D.x, t0)),
                       __fadd_rn(P.y, __fmul_rn(D.y, t0)),
                       __fadd_rn(P.z, __fmul_rn(D.z, t0)));
#else
  ray->S = P + D * t0;
#endif
  ray->D = D;
  ray->t0 = t0;
  ray->t_lo = t_lo;
  ray->t_hi = t_hi;
  ray->open_hi = open_hi;
}

/* From now on count the photons with t in [t_lo, t_hi), or [t_lo, t_hi] without open_hi, measured
 * from the same S. */
ccl_device_inline void photon_beam_ray_piece(ccl_private PhotonBeamRay *ray,
                                             const float t_lo,
                                             const float t_hi,
                                             const bool open_hi)
{
  ray->t_lo = t_lo;
  ray->t_hi = t_hi;
  ray->open_hi = open_hi;
}

/* The point at distance t along the camera ray, from S (explicit rounding on the GPU): where the
 * traversal of a piece from t on starts. */
ccl_device_inline float3 photon_beam_ray_point(const ccl_private PhotonBeamRay *ray, const float t)
{
#ifdef __KERNEL_GPU__
  const float dt = __fsub_rn(t, ray->t0);
  return make_float3(__fadd_rn(ray->S.x, __fmul_rn(ray->D.x, dt)),
                     __fadd_rn(ray->S.y, __fmul_rn(ray->D.y, dt)),
                     __fadd_rn(ray->S.z, __fmul_rn(ray->D.z, dt)));
#else
  return ray->S + ray->D * (t - ray->t0);
#endif
}

/* Whether a volume photon at photon_P counts for `ray`, and its distance t along the camera ray.
 * The same floats wherever it runs on the GPU (explicit rounding, no fused multiply-adds), so the
 * any-hit program and the brute-force check agree photon by photon. */
ccl_device_inline bool photon_beam_photon_counts(const ccl_private PhotonBeamRay *ray,
                                                 const float3 photon_P,
                                                 const float radius_sq,
                                                 ccl_private float *r_t)
{
#ifdef __KERNEL_GPU__
  const float dx = __fsub_rn(photon_P.x, ray->S.x);
  const float dy = __fsub_rn(photon_P.y, ray->S.y);
  const float dz = __fsub_rn(photon_P.z, ray->S.z);
  const float s = __fadd_rn(__fadd_rn(__fmul_rn(dx, ray->D.x), __fmul_rn(dy, ray->D.y)),
                            __fmul_rn(dz, ray->D.z));
  const float ex = __fsub_rn(dx, __fmul_rn(ray->D.x, s));
  const float ey = __fsub_rn(dy, __fmul_rn(ray->D.y, s));
  const float ez = __fsub_rn(dz, __fmul_rn(ray->D.z, s));
  const float dist_sq = __fadd_rn(__fadd_rn(__fmul_rn(ex, ex), __fmul_rn(ey, ey)),
                                  __fmul_rn(ez, ez));
  const float t = __fadd_rn(ray->t0, s);
#else
  const float3 d = photon_P - ray->S;
  const float s = dot(d, ray->D);
  const float dist_sq = len_squared(d - ray->D * s);
  const float t = ray->t0 + s;
#endif
  if (t < ray->t_lo || (ray->open_hi ? t >= ray->t_hi : t > ray->t_hi) || dist_sq > radius_sq) {
    return false;
  }
  *r_t = t;
  return true;
}

#ifdef __VOLUME__
struct PhotonBeamQuery {
  PhotonBeamRay ray;
  /* Exactly-once check (photon_beam_check, kernel_photon_volume.cu): count the photons that count
   * and sum two hashes of their indices, instead of their light. */
  bool check;
  uint check_count;
  uint64_t check_hash[2];
  /* Each photon's light toward the camera: the camera's transmittance to it times the camera's
   * phase functions `phases` (sd's wi points to the camera) times the record's power. A
   * homogeneous segment: the transmittance from t_start with sigma_t, and the segment's phase
   * functions. With walk_T, a chunk of a heterogeneous segment's walk: the transmittance after
   * each of its walk_n collisions at walk_t (ascending), T_lo before the first, and the chunk's
   * phase functions (photon_beam_chunk_phases()); if they are one Henyey-Greenstein lobe
   * (chunk_single_hg), a photon that scattered in one such lobe takes its own g instead
   * (photon_volume_record_g()), so that an anisotropy that varies in space is the photon's. */
  float t_start;
  Spectrum sigma_t;
  /* The camera's scattering coefficient, for records whose power leaves it out
   * (PHOTON_FLAG_VOLUME_CAMERA_SIGMA): the homogeneous segment's, or the chunk's where its phase
   * functions are evaluated (photon_beam_chunk_phases()). */
  Spectrum sigma_s;
  const ccl_private ShaderData *sd;
  const ccl_private ShaderVolumePhases *phases;
  const ccl_private float *walk_t;
  const ccl_private Spectrum *walk_T;
  int walk_n;
  Spectrum T_lo;
  bool chunk_single_hg;
  /* Probe (photon_beam_chunk_phases()): instead of summing light, find the photon that would count
   * nearest probe_mid along the ray (the lowest index among equally near ones, so whatever order
   * the traversal finds them in): its position, distance and index. */
  bool probe;
  bool probe_found;
  float probe_mid;
  float probe_dist;
  uint probe_k;
  float3 probe_P;
  /* The map, the camera path's bounce counts, the light passes and light groups (null for none),
   * and the sum. */
  const ccl_global KernelPhotonMap *map;
  const ccl_private PhotonGatherBounces *camera;
  ccl_private PhotonGatherPasses *passes;
  PhotonGatherSum L;
};

ccl_device_inline void photon_beam_query_init(ccl_private PhotonBeamQuery *q,
                                              const ccl_global KernelPhotonMap *map)
{
  q->check = false;
  q->check_count = 0;
  q->check_hash[0] = 0;
  q->check_hash[1] = 0;
  q->t_start = 0.0f;
  q->sigma_t = zero_spectrum();
  q->sigma_s = zero_spectrum();
  q->sd = nullptr;
  q->phases = nullptr;
  q->walk_t = nullptr;
  q->walk_T = nullptr;
  q->walk_n = 0;
  q->T_lo = one_spectrum();
  q->chunk_single_hg = false;
  q->probe = false;
  q->probe_found = false;
  q->probe_mid = 0.0f;
  q->probe_dist = 0.0f;
  q->probe_k = 0;
  q->probe_P = zero_float3();
  q->map = map;
  q->camera = nullptr;
  q->passes = nullptr;
  photon_gather_sum_init(&q->L);
}

/* Add volume photon k of the map to the query if it counts: the camera's in-scattering of its
 * light toward the camera, as photon_volume_gather() and the heterogeneous gather add a photon on
 * the CPU, with the record's power, which includes the scattering coefficient where the photon
 * scattered (photon_volume_record_encode()). */
ccl_device_inline void photon_beam_accumulate(KernelGlobals kg,
                                              ccl_private PhotonBeamQuery *q,
                                              const ccl_global KernelPhotonGPU &record,
                                              const uint k)
{
  const ccl_global KernelPhotonMap *map = q->map;
  float t;
  if (!photon_beam_photon_counts(&q->ray, photon_record_P(record), map->radius_sq, &t)) {
    return;
  }
  if (q->check) {
    q->check_count++;
    q->check_hash[0] += uint64_t(hash_uint(k));
    q->check_hash[1] += uint64_t(hash_uint2(k, 0x9e3779b9u));
    return;
  }
  if (!photon_gather_bounces_allow(
          kg, map, q->camera, photon_record_meta(record), PHOTON_RECEIVER_VOLUME))
  {
    return;
  }
  Spectrum T;
  if (q->walk_T == nullptr) {
    /* A homogeneous segment. */
    T = volume_color_transmittance(q->sigma_t, t - q->t_start);
  }
  else {
    /* A chunk of a heterogeneous segment's walk: the transmittance at t, looked up as on the
     * CPU. */
    T = q->T_lo;
    for (int j = 0; j < q->walk_n && q->walk_t[j] < t; j++) {
      T = q->walk_T[j];
    }
    if (is_zero(T)) {
      return;
    }
  }
  if (q->probe) {
    const float dist = fabsf(t - q->probe_mid);
    if (!q->probe_found || dist < q->probe_dist || (dist == q->probe_dist && k < q->probe_k)) {
      q->probe_found = true;
      q->probe_dist = dist;
      q->probe_k = k;
      q->probe_P = photon_record_P(record);
    }
    return;
  }
  const float3 wi = photon_record_wi(record);
  Spectrum power = rgb_to_spectrum(photon_record_power(record));
  if ((record.light_flags >> PHOTON_LIGHT_BITS) & PHOTON_FLAG_VOLUME_CAMERA_SIGMA) {
    /* A Light Path node in a volume where it scattered: the camera's coefficient. */
    power *= q->sigma_s;
  }
  Spectrum term;
  if (q->walk_T != nullptr && q->chunk_single_hg && photon_volume_record_has_g(record)) {
    /* The camera's phase function is one Henyey-Greenstein lobe, and so was the photon's: with the
     * photon's own g, its neighbourhood's (the camera ray points away from the camera, so the
     * scattering angle's cosine is D.wi, as volume_henyey_greenstein_eval() takes it). */
    term = T * phase_henyey_greenstein(dot(q->ray.D, wi), photon_volume_record_g(record)) * power;
  }
  else {
    /* The camera's phase functions, mixed by their sample weights as the camera path samples
     * them, toward the photon's previous vertex. */
    BsdfEval phase_eval;
    bsdf_eval_init(&phase_eval, zero_spectrum());
    _volume_shader_phase_eval_mis(q->sd, q->phases, wi, nullptr, &phase_eval, 0.0f, 0.0f);
    term = T * bsdf_eval_sum(&phase_eval) * power;
  }
  photon_gather_sum_add(&q->L, term);
  if (q->passes && q->passes->lightgroups) {
    photon_gather_lightgroup_add(kg, q->passes, map, record.light_flags, term);
  }
}

/* The photons of cluster `prim` of chunk `instance` (KernelPhotonMap::gpu_volume_photons) into
 * the query: from the beam's any-hit program, once per cluster the ray reaches. */
ccl_device_inline void photon_beam_cluster(KernelGlobals kg,
                                           ccl_private PhotonBeamQuery *q,
                                           const uint instance,
                                           const uint prim)
{
  const ccl_global KernelPhotonMap *map = q->map;
  const uint cluster = instance * map->volume_chunk_clusters + prim;
  const uint begin = cluster * map->volume_cluster_size;
  const uint end = min(begin + map->volume_cluster_size, map->num_volume_photons);
  for (uint k = begin; k < end; k++) {
    photon_beam_accumulate(kg, q, map->gpu_volume_photons[k], k);
  }
}

#  ifdef __KERNEL_OPTIX__
/* Every volume photon of the map that counts for q->ray (photon_beam_ray_init(),
 * photon_beam_ray_piece()) into the query: a ray from t0 to t1 along the camera ray through the
 * acceleration structure over them, whose any-hit program sums them. */
ccl_device_inline void photon_beam_trace(const ccl_global KernelPhotonMap *map,
                                         ccl_private PhotonBeamQuery *q,
                                         const float t0,
                                         const float t1)
{
  if (map->volume_traversable == 0 || !(t0 <= t1)) {
    return;
  }
  uint p0 = pointer_pack_to_uint_0(q);
  uint p1 = pointer_pack_to_uint_1(q);
  /* optixTraverse() runs only the intersection and any-hit programs: no closest-hit or miss
   * program reads payload values this ray doesn't have. The hit group is the instances' SBT
   * offset (PHOTON_BEAM_SBT_OFFSET); the ray's own is 0. */
  optixTraverse((OptixTraversableHandle)map->volume_traversable,
                photon_beam_ray_point(&q->ray, t0),
                q->ray.D,
                0.0f,
                t1 - t0,
                0.0f,
                0xFF,
                OPTIX_RAY_FLAG_ENFORCE_ANYHIT,
                0,
                0,
                0,
                p0,
                p1);
}
#  endif

/* Swizzle a vector so that component `axis` comes first, and back for cell coordinates. */
ccl_device_inline float3 photon_axis_first(const float3 v, const int axis)
{
  return (axis == 0) ? v : (axis == 1) ? make_float3(v.y, v.z, v.x) : make_float3(v.z, v.x, v.y);
}

ccl_device_inline int3 photon_axis_restore(const int3 c, const int axis)
{
  return (axis == 0) ? c : (axis == 1) ? make_int3(c.z, c.x, c.y) : make_int3(c.y, c.z, c.x);
}

/* The beam estimate (Volume Caustics): in-scattered photon light along the camera ray's segment
 * from ray->tmin to ray->tmax through a homogeneous medium with coefficients sigma_s and sigma_t
 * and the phase functions of sd. A 2D kernel across the ray: every volume photon within r of the
 * segment adds T(tmin, t) sigma_s phase(-D, wi) power / (pi r^2) at its distance t along the ray
 * (Jarosz et al. 2008). The cells are visited once each, slab by slab along the ray's major axis:
 * a point within r of the ray lies within r along that axis of the ray point closest to it, so
 * the slab's cells within r of the ray piece over the slab widened by r hold all its photons, and
 * a photon counts only in its own cell, which shared slots can't fool. */
template<bool use_passes>
ccl_device Spectrum photon_volume_gather(KernelGlobals kg,
                                         const ccl_private Ray *ray,
                                         const ccl_private ShaderData *sd,
                                         const Spectrum sigma_s,
                                         const Spectrum sigma_t,
                                         const ccl_global KernelPhotonMap *map,
                                         const ccl_private PhotonGatherBounces *camera,
                                         ccl_private PhotonGatherPasses *passes)
{
  PhotonGatherSum L;
  photon_gather_sum_init(&L);
  /* The part of the segment within r of the volume photons. */
  const float r = map->radius;
  const float3 r3 = make_float3(r, r, r);
  Interval<float> t_range = {ray->tmin, ray->tmax};
  if (!ray_aabb_intersect(float3(map->volume_bounds_min) - r3,
                          float3(map->volume_bounds_max) + r3,
                          ray->P,
                          ray->D,
                          &t_range))
  {
    return zero_spectrum();
  }

  ShaderVolumePhases phases;
  volume_shader_copy_phases(&phases, sd);
  if (phases.num_closure == 0) {
    return zero_spectrum();
  }

#  ifdef __KERNEL_OPTIX__
  /* On the GPU the beam is a ray through the volume photons' acceleration structure
   * (photon_beam_trace()), from the part within r of them on, counting the photons with t in
   * [tmin, tmax] as below. The scattering coefficient is in their power: the photon's own where it
   * scattered, which is the segment's in one homogeneous medium (photon_volume_record_encode()),
   * unless a Light Path node there can make it another: then the segment's, sigma_s
   * (PHOTON_FLAG_VOLUME_CAMERA_SIGMA). */
  (void)L;
  PhotonBeamQuery q;
  photon_beam_query_init(&q, map);
  q.t_start = ray->tmin;
  q.sigma_t = sigma_t;
  q.sigma_s = sigma_s;
  q.sd = sd;
  q.phases = &phases;
  q.camera = camera;
  q.passes = use_passes ? passes : nullptr;
  photon_beam_ray_init(&q.ray, ray->P, ray->D, ray->tmin, ray->tmax, false, t_range.min);
  photon_beam_trace(map, &q, t_range.min, t_range.max);
  return photon_gather_sum_get(&q.L) * map->inv_kernel_area;
#  else
  const float3 aD = fabs(ray->D);
  const int axis = (aD.x >= aD.y && aD.x >= aD.z) ? 0 : (aD.y >= aD.z ? 1 : 2);
  const float3 P = photon_axis_first(ray->P, axis);
  const float3 D = photon_axis_first(ray->D, axis);
  const float inv = map->volume_cell_size_inv;
  const float3 A = P + D * t_range.min;
  const float3 B = P + D * t_range.max;
  const int k_begin = photon_grid_coord((fminf(A.x, B.x) - r) * inv);
  const int k_end = photon_grid_coord((fmaxf(A.x, B.x) + r) * inv);
  for (int k = k_begin; k <= k_end; k++) {
    /* The ray piece over slab k widened by r. */
    const float x0 = float(k) / inv - r;
    const float x1 = float(k + 1) / inv + r;
    const float ta = (x0 - P.x) / D.x;
    const float tb = (x1 - P.x) / D.x;
    const float t0 = fmaxf(fminf(ta, tb), t_range.min);
    const float t1 = fminf(fmaxf(ta, tb), t_range.max);
    if (!(t0 <= t1)) {
      continue;
    }
    const float3 Q0 = P + D * t0;
    const float3 Q1 = P + D * t1;
    const int3 lo = photon_grid_cell(min(Q0, Q1) - r3, inv);
    const int3 hi = photon_grid_cell(max(Q0, Q1) + r3, inv);
    for (int z = lo.z; z <= hi.z; z++) {
      for (int y = lo.y; y <= hi.y; y++) {
        const int3 cell = photon_axis_restore(make_int3(k, y, z), axis);
        const uint slot = photon_grid_slot(cell, map->volume_table_mask);
        const uint begin = map->volume_cell_start[slot];
        const uint end = map->volume_cell_start[slot + 1];
        for (uint i = begin; i < end; i++) {
          const ccl_global KernelPhoton &photon = map->volume_photons[i];
          const float3 photon_P = float3(photon.P);
          const int3 photon_cell = photon_grid_cell(photon_P, inv);
          if (photon_cell.x != cell.x || photon_cell.y != cell.y || photon_cell.z != cell.z) {
            continue;
          }
          const float3 d = photon_P - ray->P;
          const float t = dot(d, ray->D);
          if (t < ray->tmin || t > ray->tmax || len_squared(d - ray->D * t) > map->radius_sq) {
            continue;
          }
          if (!photon_gather_bounces_allow(
                  kg, map, camera, photon_record_meta(photon), PHOTON_RECEIVER_VOLUME))
          {
            continue;
          }
          /* The camera path's in-scattering toward the photon's previous vertex, with the phase
           * functions mixed by their sample weights as the camera path samples them. */
          BsdfEval phase_eval;
          bsdf_eval_init(&phase_eval, zero_spectrum());
          _volume_shader_phase_eval_mis(
              sd, &phases, float3(photon.wi), nullptr, &phase_eval, 0.0f, 0.0f);
          const Spectrum term = volume_color_transmittance(sigma_t, t - ray->tmin) * sigma_s *
                                bsdf_eval_sum(&phase_eval) * rgb_to_spectrum(float3(photon.power));
          photon_gather_sum_add(&L, term);
          if (use_passes && passes->lightgroups) {
            photon_gather_lightgroup_add(kg, passes, map, photon.light_flags, term);
          }
        }
      }
    }
  }
  return photon_gather_sum_get(&L) * map->inv_kernel_area;
#  endif
}

/* M3.13.T2: match photon_volume_stack_receives() on the camera stack. A beam can reach
 * records across a volume boundary. The world has no object to opt out. */
ccl_device_inline bool photon_camera_volume_stack_receives(KernelGlobals kg,
                                                           ConstIntegratorState state)
{
  if (!(kernel_data.integrator.use_photon_caustics & PHOTON_CAUSTICS_KERNEL_SELECTED)) {
    return true;
  }
  for (int i = 0;; i++) {
    const VolumeStack entry = integrator_state_read_volume_stack(state, i);
    if (entry.shader == SHADER_NONE) {
      return true;
    }
    if (entry.object != OBJECT_NONE &&
        (kernel_data_fetch(object_flag, entry.object) & SD_OBJECT_PHOTON_NO_RECEIVE))
    {
      return false;
    }
  }
}

/* The beam estimate on a camera segment through a homogeneous medium that scatters (from
 * volume_integrate_homogeneous(), before the segment is sampled), on paths with no diffuse bounce
 * and no scatter in such a medium before it, written as integrate_surface_photon_gather() writes.
 * The light goes to the light passes as stock files the light that a volume scatter on this path
 * brings: Volume Indirect, or by the pass weights after a surface bounce. Out of line, so the
 * volume kernel is unchanged when the photon pass is off. */
ccl_device_noinline void integrate_volume_photon_gather(KernelGlobals kg,
                                                        IntegratorState state,
                                                        const ccl_private Ray *ray,
                                                        const ccl_private ShaderData *sd,
                                                        const Spectrum sigma_s,
                                                        const Spectrum sigma_t,
                                                        ccl_global float *ccl_restrict
                                                            render_buffer)
{
  const ccl_global KernelPhotonMap *map = photon_kernel_map(kg, state);
#ifdef __PHOTON_CLASS_RULE__
  /* The test filter keeping only the direct caustic (M3.11.T1): volume light is never direct. */
  if (map == nullptr || map->num_volume_photons == 0 ||
      (kernel_data.integrator.photon_class_debug & PHOTON_CLASS_DEBUG_KEEP_DIRECT))
  {
    return;
  }
#else
  if (map == nullptr || map->num_volume_photons == 0) {
    return;
  }
#endif
  /* On the GPU a segment whose shader evaluation missed the image cache is shaded again
   * (integrator_path_cache_miss()): it gathers then, once. */
  if (sd->runtime_flag & SR_CACHE_MISS) {
    return;
  }
  const uint32_t path_flag = INTEGRATOR_STATE(state, path, flag);
  if (path_flag &
      (PATH_RAY_DIFFUSE_ANCESTOR | PATH_RAY_VOLUME_CAUSTICS | PATH_RAY_SHADOW_CATCHER_PASS))
  {
    return;
  }
  /* The path survived Russian roulette to get here; stock divides its throughput by that
   * probability where it scatters next (volume_integrate_event()). */
  const float continuation_probability = INTEGRATOR_STATE(state, path, continuation_probability);
  if (!(continuation_probability > 0.0f) || !photon_camera_volume_stack_receives(kg, state)) {
    return;
  }

  ccl_global float *buffer = film_pass_pixel_render_buffer(kg, state, render_buffer);
  const Spectrum throughput = INTEGRATOR_STATE(state, path, throughput) / continuation_probability;
  const PhotonGatherBounces camera = photon_gather_camera_bounces(state);

  PhotonGatherPasses passes;
  const bool use_passes = photon_gather_passes_init(
      kg, state, map, path_flag, buffer, throughput, &passes);
  passes.split = false;
  const Spectrum L = use_passes ? photon_volume_gather<true>(
                                      kg, ray, sd, sigma_s, sigma_t, map, &camera, &passes) :
                                  photon_volume_gather<false>(
                                      kg, ray, sd, sigma_s, sigma_t, map, &camera, nullptr);
  const uint32_t pass_flag = (path_flag & PATH_RAY_ANY_PASS) ? path_flag :
                                                               (path_flag | PATH_RAY_VOLUME_PASS);
#ifdef __PHOTON_CLASS_RULE__
  /* Volume photons are never direct (M3.11.T1: beam light stays in the denoised part). */
  photon_gather_write(
      kg, state, map, path_flag, pass_flag, throughput, L, zero_spectrum(), &passes, buffer);
#else
  photon_gather_write(kg, state, map, path_flag, pass_flag, throughput, L, &passes, buffer);
#endif
}

/* The beam estimate on a camera segment through a stack with a heterogeneous volume (from
 * volume_integrate_null_scattering(), after stock's integration of the segment with `sd`, whose
 * image cache misses it takes into account). Defined in photon_trace.h, after stock's volume
 * integration, whose octree walk it takes. */
ccl_device_noinline void integrate_volume_photon_gather_heterogeneous(
    KernelGlobals kg,
    IntegratorState state,
    const ccl_private Ray *ray,
    ccl_private ShaderData *sd,
    const ccl_private RNGState *rng_state,
    ccl_global float *ccl_restrict render_buffer);
#endif

CCL_NAMESPACE_END
