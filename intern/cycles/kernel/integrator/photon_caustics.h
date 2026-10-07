/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* Caustic photon pass: closure classification and the gather on camera paths.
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

/* Closures that the caustics cut removes in SVM shaders (svm/closure.h): every microfacet closure
 * (glossy, metallic, refraction, glass, thin glass, coat, specular) and the glossy toon. */
ccl_device_inline bool photon_closure_is_caustic(const ClosureType type)
{
  return CLOSURE_IS_BSDF_MICROFACET(type) || type == CLOSURE_BSDF_GLOSSY_TOON_ID;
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

/* Reflected radiance from the photons around sd->P, for the camera path arriving at sd. */
ccl_device Spectrum photon_gather(KernelGlobals kg,
                                  ccl_private ShaderData *sd,
                                  const ccl_global KernelPhotonMap *map)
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
      const float cos_g = fabsf(dot(sd->Ng, wo));
      if (cos_g <= 1e-4f) {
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
    }
  }

  return L * map->inv_kernel_area;
}

/* Gather at a camera vertex that has no diffuse bounce before it, and write the result to the
 * combined and Caustics passes. Kept out of line so the surface kernel is unchanged when the
 * photon pass is off. */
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

  const Spectrum L = photon_gather(kg, sd, map);
  if (is_zero(L)) {
    return;
  }

  Spectrum contribution = INTEGRATOR_STATE(state, path, throughput) * L;
  /* Photon light has bounced at least once before reaching this vertex. */
  film_clamp_light(kg, &contribution, INTEGRATOR_STATE(state, path, bounce) + 1);

  ccl_global float *buffer = film_pass_pixel_render_buffer(kg, state, render_buffer);
  const PathRayVisibility path_visibility = INTEGRATOR_STATE(state, path, visibility);
  const uint32_t path_flag = INTEGRATOR_STATE(state, path, flag);
  const int sample = INTEGRATOR_STATE(state, path, sample);

  film_write_combined_pass(kg, path_visibility, path_flag, sample, contribution, buffer);
  if (kernel_data.film.pass_caustics != PASS_UNUSED) {
    film_write_pass_spectrum(buffer + kernel_data.film.pass_caustics, contribution);
  }
}

CCL_NAMESPACE_END
