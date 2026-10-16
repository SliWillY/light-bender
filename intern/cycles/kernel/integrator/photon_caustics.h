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

#include "kernel/film/light_passes.h"
#include "kernel/film/write.h"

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
};

/* Whether the camera path at the receiver, bouncing there by a reflection, a transmission or a
 * volume scatter, can use the photon's light under the bounce limits and object ray visibility.
 * Integer tests only. */
ccl_device_inline bool photon_gather_bounces_allow(KernelGlobals kg,
                                                   const ccl_global KernelPhotonMap *map,
                                                   const ccl_private PhotonGatherBounces *camera,
                                                   const ccl_global KernelPhoton &photon,
                                                   const PhotonReceiverBounce receiver)
{
  const uint flags = photon.light_flags >> PHOTON_LIGHT_BITS;
  /* Object ray visibility: the receiver's bounce must see the photon's previous vertex. */
  if ((receiver == PHOTON_RECEIVER_REFLECT && (flags & PHOTON_FLAG_NO_REFLECT_RECEIVER)) ||
      (receiver == PHOTON_RECEIVER_TRANSMIT && (flags & PHOTON_FLAG_NO_TRANSMIT_RECEIVER)))
  {
    return false;
  }
  const int bounce = camera->bounce + 1 + int(photon.diffuse_bounce) + int(photon.glossy_bounce) +
                     int(photon.transmission_bounce) + int(photon.volume_bounce);
  if (!photon_path_bounces_allow(
          kg,
          bounce,
          camera->diffuse + int(photon.diffuse_bounce) + (receiver == PHOTON_RECEIVER_REFLECT),
          camera->glossy + int(photon.glossy_bounce),
          camera->transmission + int(photon.transmission_bounce) +
              (receiver == PHOTON_RECEIVER_TRANSMIT),
          camera->volume + int(photon.volume_bounce) + (receiver == PHOTON_RECEIVER_VOLUME)) ||
      !photon_path_transparent_allows(
          kg, camera->transparent + int(photon.transparent_bounce), flags))
  {
    return false;
  }
  /* The light's Max Bounces, read only when some emitting light's is that low. */
  return !(float(bounce) > map->light_max_bounces_min) ||
         photon_light_bounces_allow(
             kg, int(photon.light_flags & PHOTON_LIGHT_MASK), bounce, flags);
}

/* Most light groups a gather sums separately; a photon of any further group is written at once
 * (photon_gather_lightgroup_add()). */
#define PHOTON_GATHER_MAX_LIGHTGROUPS 8

/* Where gathered light goes besides Combined and the Caustics pass: the light passes and light
 * groups, as for the light of the camera paths that the photons stand for. Summed per photon by
 * photon_gather(), written by integrate_surface_photon_gather(). */
struct PhotonGatherPasses {
  /* The camera vertex is the path's first surface, so the path has no pass weights yet: the light
   * is split by the receiver's closures, as bsdf_eval_accum() splits an evaluation toward the
   * photon, the pass weights stock would set after sampling that direction. */
  bool split;
  Spectrum diffuse;
  Spectrum glossy;
  /* Light from the lights of each light group (LIGHTGROUP_NONE left out). */
  bool lightgroups;
  int num_lightgroups;
  int lightgroup[PHOTON_GATHER_MAX_LIGHTGROUPS];
  Spectrum lightgroup_light[PHOTON_GATHER_MAX_LIGHTGROUPS];
  /* For a group beyond PHOTON_GATHER_MAX_LIGHTGROUPS: the pixel's buffer, and what turns a
   * photon's term into a contribution (photon_gather_contribution()). */
  ccl_global float *buffer;
  Spectrum throughput;
  float intensity;
};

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
      passes->lightgroup_light[i] += light;
      return;
    }
  }
  if (passes->num_lightgroups < PHOTON_GATHER_MAX_LIGHTGROUPS) {
    passes->lightgroup[passes->num_lightgroups] = group;
    passes->lightgroup_light[passes->num_lightgroups] = light;
    passes->num_lightgroups++;
    return;
  }
  film_write_pass_spectrum(
      passes->buffer + kernel_data.film.pass_lightgroup + 3 * group,
      photon_gather_contribution(
          passes->throughput, light, map->inv_kernel_area, passes->intensity));
}

/* Reflected radiance from the photons around sd->P, for the camera path arriving at sd. With
 * use_passes, also the light passes' split and the light groups (PhotonGatherPasses). */
template<bool use_passes>
ccl_device Spectrum photon_gather(KernelGlobals kg,
                                  ccl_private ShaderData *sd,
                                  const ccl_global KernelPhotonMap *map,
                                  const ccl_private PhotonGatherBounces *camera,
                                  ccl_private PhotonGatherPasses *passes)
{
  Spectrum L = zero_spectrum();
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
  const float half_thickness = map->half_thickness + 1e-6f * reduce_max(fabs(P));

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

  for (int s = 0; s < num_slots; s++) {
    const uint begin = map->cell_start[slots[s]];
    const uint end = map->cell_start[slots[s] + 1];
    for (uint k = begin; k < end; k++) {
      const ccl_global KernelPhoton &photon = map->photons[k];
      const float3 d = float3(photon.P) - P;
      const float dist_sq = dot(d, d);
      if (dist_sq > map->radius_sq) {
        continue;
      }
      /* Same surface. Photons that arrived from either side are kept: the receiver's BSDF decides
       * what reaches the camera side, so a translucent closure picks up light arriving from
       * behind, while a diffuse one evaluates to zero for it. */
      const float3 photon_N = float3(photon.N);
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

      const float3 wo = float3(photon.wi);
      const float cos_NgO = dot(sd->Ng, wo);
      const float cos_g = fabsf(cos_NgO);
      if (cos_g <= 1e-4f) {
        continue;
      }

      /* Bounce limits and object ray visibility. The receiver's bounce is a transmission if the
       * photon arrived on the other side from the camera path. */
      const bool receiver_transmits = (cos_NgO > 0.0f) != (dot(sd->Ng, sd->wi) > 0.0f);
      if (!photon_gather_bounces_allow(kg,
                                       map,
                                       camera,
                                       photon,
                                       receiver_transmits ? PHOTON_RECEIVER_TRANSMIT :
                                                            PHOTON_RECEIVER_REFLECT))
      {
        continue;
      }

      /* Cycles' one-sample MIS over closures: the camera path would have sampled this direction
       * from a diffuse closure with probability pdf_diffuse / pdf_all, and weighted it by the sum
       * of all closures. A closure whose sampler rejects the direction contributes nothing to
       * pdf_diffuse, but still to eval_all and pdf_all, as in surface_shader_bsdf_sample_closure()
       * where a rejected sample ends the path and the MIS sums include every closure. */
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
        if (photon_closure_is_diffuse(sc->type) && photon_closure_can_sample(sd, sc, wo)) {
          pdf_diffuse += pdf * sc->sample_weight;
        }
      }
      if (pdf_diffuse == 0.0f) {
        continue;
      }

      /* The photon density is flux per unit of geometric area, while Cycles' BSDF evaluation
       * includes the cosine to the shading normal: divide by the geometric cosine. */
      L += eval_all * (pdf_diffuse / (pdf_all * cos_g)) * rgb_to_spectrum(float3(photon.power));

      if (use_passes) {
        const float weight = pdf_diffuse / (pdf_all * cos_g);
        const Spectrum power = rgb_to_spectrum(float3(photon.power));
        if (passes->split) {
          passes->diffuse += split_eval.diffuse * weight * power;
          passes->glossy += split_eval.glossy * weight * power;
        }
        if (passes->lightgroups) {
          photon_gather_lightgroup_add(
              kg, passes, map, photon.light_flags, eval_all * weight * power);
        }
      }
    }
  }

  return L * map->inv_kernel_area;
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

/* Gather at a camera vertex that has no diffuse bounce before it, and write the result to the
 * combined and Caustics passes, and to the light passes and light groups if the scene has them.
 * Kept out of line so the surface kernel is unchanged when the photon pass is off. */
ccl_device_noinline void integrate_surface_photon_gather(KernelGlobals kg,
                                                         ConstIntegratorState state,
                                                         ccl_private ShaderData *sd,
                                                         ccl_global float *ccl_restrict
                                                             render_buffer)
{
  const ccl_global KernelPhotonMap *map = kg->photon_map;
  if (map == nullptr || map->num_photons == 0 || !photon_shader_has_diffuse(sd)) {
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
  /* Light passes and light groups get photon light where film_write_direct_light() puts the light
   * of camera paths: not on a path that has hit a shadow catcher. */
  const bool any_pass = (kernel_data.film.light_pass_flag & PASS_ANY) &&
                        !(path_flag & PATH_RAY_SHADOW_CATCHER_HIT);
  const bool write_light_passes = any_pass &&
                                  (kernel_data.kernel_features & KERNEL_FEATURE_LIGHT_PASSES);
  const bool write_lightgroups = any_pass && kernel_data.film.pass_lightgroup != PASS_UNUSED;

  ccl_global float *buffer = film_pass_pixel_render_buffer(kg, state, render_buffer);
  const Spectrum throughput = INTEGRATOR_STATE(state, path, throughput);

  PhotonGatherBounces camera;
  camera.bounce = INTEGRATOR_STATE(state, path, bounce);
  camera.diffuse = INTEGRATOR_STATE(state, path, diffuse_bounce);
  camera.glossy = INTEGRATOR_STATE(state, path, glossy_bounce);
  camera.transmission = INTEGRATOR_STATE(state, path, transmission_bounce);
  camera.transparent = INTEGRATOR_STATE(state, path, transparent_bounce);
  camera.volume = INTEGRATOR_STATE(state, path, volume_bounce);

  PhotonGatherPasses passes;
  Spectrum L;
  if (write_light_passes || write_lightgroups) {
    passes.split = write_light_passes && !(path_flag & PATH_RAY_ANY_PASS);
    passes.diffuse = zero_spectrum();
    passes.glossy = zero_spectrum();
    passes.lightgroups = write_lightgroups;
    passes.num_lightgroups = 0;
    passes.buffer = buffer;
    passes.throughput = throughput;
    passes.intensity = map->intensity;
    L = photon_gather<true>(kg, sd, map, &camera, &passes);
  }
  else {
    L = photon_gather<false>(kg, sd, map, &camera, nullptr);
  }
  if (is_zero(L)) {
    return;
  }

  Spectrum contribution = throughput * L;
  if (map->intensity != 1.0f) {
    /* Intensity, an artistic choice: skipped at 1, so the default is exactly the estimate. */
    contribution *= map->intensity;
  }
  /* Not clamped (decision D26): photon light is a smooth density estimate, not a firefly, and
   * Clamp Indirect would flatten every bright caustic. As for camera path samples, non-finite
   * values are removed. */
  contribution = ensure_finite(contribution);

  const PathRayVisibility path_visibility = INTEGRATOR_STATE(state, path, visibility);
  const int sample = INTEGRATOR_STATE(state, path, sample);

  film_write_combined_pass(kg, path_visibility, path_flag, sample, contribution, buffer);
  if (kernel_data.film.pass_caustics != PASS_UNUSED) {
    film_write_pass_spectrum(buffer + kernel_data.film.pass_caustics, contribution);
  }

  if (write_light_passes) {
    Spectrum diffuse = zero_spectrum();
    Spectrum glossy = zero_spectrum();
    if (passes.split) {
      diffuse = photon_gather_contribution(
          throughput, passes.diffuse, map->inv_kernel_area, map->intensity);
      glossy = photon_gather_contribution(
          throughput, passes.glossy, map->inv_kernel_area, map->intensity);
    }
    photon_gather_write_light_passes(kg, state, path_flag, contribution, diffuse, glossy, buffer);
  }
  if (write_lightgroups) {
    for (int i = 0; i < passes.num_lightgroups; i++) {
      film_write_pass_spectrum(
          buffer + kernel_data.film.pass_lightgroup + 3 * passes.lightgroup[i],
          photon_gather_contribution(
              throughput, passes.lightgroup_light[i], map->inv_kernel_area, map->intensity));
    }
  }
}

CCL_NAMESPACE_END
