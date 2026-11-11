/* SPDX-FileCopyrightText: 2019-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include "kernel/film/write.h"

/* Light Bender (D63), M3.STF: the probe test's constants and the photon map table. */
#ifdef __PHOTON_NT__
#  include "kernel/integrator/photon_caustics_types.h"

#  include "util/hash.h"
#endif

CCL_NAMESPACE_BEGIN

/* Check whether the pixel has converged and should not be sampled anymore. */

ccl_device_forceinline bool film_need_sample_pixel(KernelGlobals kg,
                                                   ConstIntegratorState state,
                                                   ccl_global float *render_buffer)
{
  if (kernel_data.film.pass_adaptive_aux_buffer == PASS_UNUSED) {
    return true;
  }

  ccl_global float *buffer = film_pass_pixel_render_buffer(kg, state, render_buffer);

  const uint aux_w_offset = kernel_data.film.pass_adaptive_aux_buffer + 3;
  return buffer[aux_w_offset] == 0.0f;
}

#ifdef __PHOTON_NT__
/* Light Bender (D63), M3.STF: a camera sample's start while caustic photons render with Noise
 * Threshold (PASS_PHOTON_NT; PHOTON_NT_* in photon_caustics_types.h). `sample` is the effective
 * sample (film_write_sample()), whose index from the render's sample offset is the pixel's own
 * count: a probe is marked on its path (PATH_RAY_PHOTON_NT_PROBE, kept by
 * path_state_init_integrator()) and its photon light starts at 0; any other sample keeps its photon
 * light and adds its photon map's weight to the pixel's W, whether its path gathers or not. The map
 * is the one its gathers read: on the CPU the pass's, on the GPU that of the sample in the call's
 * table, by the same index (photon_gpu_map()). */
ccl_photon_nt_outline void photon_nt_init_sample(KernelGlobals kg,
                                                 IntegratorState state,
                                                 const ccl_global KernelWorkTile *ccl_restrict
                                                     tile,
                                                 ccl_global float *render_buffer,
                                                 const int sample)
{
  if (photon_nt_is_probe(uint(sample - int(tile->sample_offset)))) {
    INTEGRATOR_STATE_WRITE(state, path, flag) = PATH_RAY_PHOTON_NT_PROBE;
    INTEGRATOR_STATE_WRITE(state, path, photon_probe) = 0.0f;
    return;
  }
  INTEGRATOR_STATE_WRITE(state, path, flag) = PATH_RAY_FLAG_NONE;
#  ifdef __KERNEL_GPU__
  const ccl_global KernelPhotonMap *map = photon_gpu_map(
      (const ccl_global KernelPhotonMapsGPU *)tile->photon_maps, uint(sample));
#  else
  const KernelPhotonMap *map = kg->photon_map;
#  endif
  if (map != nullptr) {
    film_write_pass_float(film_pass_pixel_render_buffer(kg, state, render_buffer) +
                              kernel_data.film.pass_photon_nt + PHOTON_NT_W,
                          map->nt_weight);
  }
}
#endif /* __PHOTON_NT__ */

/* Determines whether to continue sampling a given pixel or if it has sufficiently converged.
 * Light Bender (D63), M3.STF: x0, y0, x1, y1 are the bounds of the render's pixels (the work's
 * buffer: a tile, a border region) that the probe test pools over. */

ccl_device bool film_adaptive_sampling_convergence_check(KernelGlobals kg,
                                                         ccl_global float *render_buffer,
                                                         const int x,
                                                         const int y,
                                                         const float threshold,
                                                         const int reset,
                                                         const int offset,
#ifdef __PHOTON_HUNKS__
                                                         const int stride,
                                                         /* Light Bender (D63), M3.STF. */
                                                         const int x0,
                                                         const int y0,
                                                         const int x1,
                                                         const int y1)
#else
                                                         const int stride)
#endif
{
  kernel_assert(kernel_data.film.pass_adaptive_aux_buffer != PASS_UNUSED);
  kernel_assert(kernel_data.film.pass_sample_count != PASS_UNUSED);

  const int render_pixel_index = offset + x + y * stride;
  ccl_global float *buffer = render_buffer +
                             (uint64_t)render_pixel_index * kernel_data.film.pass_stride;

  /* TODO(Stefan): Is this better in linear, sRGB or something else? */

  const float4 A = kernel_read_pass_float4(buffer + kernel_data.film.pass_adaptive_aux_buffer);
  if (!reset && A.w != 0.0f) {
    /* If the pixel was considered converged, its state will not change in this kernel. Early
     * output before doing any math.
     *
     * TODO(sergey): On a GPU it might be better to keep thread alive for better coherency? */
    return true;
  }

  const float4 I = kernel_read_pass_float4(buffer + kernel_data.film.pass_combined);

  const float sample = __float_as_uint(buffer[kernel_data.film.pass_sample_count]);
  const float intensity_scale = kernel_data.film.exposure / sample;

  /* The per pixel error as seen in section 2.1 of
   * "A hierarchical automatic stopping condition for Monte Carlo global illumination"
   * Light Bender (D63), M3.STF: not const, the probe test below adds to both. */
#ifdef __PHOTON_HUNKS__
  float error_difference = (fabsf(I.x - A.x) + fabsf(I.y - A.y) + fabsf(I.z - A.z)) *
                           intensity_scale;
  float intensity = (I.x + I.y + I.z) * intensity_scale;
#else
  const float error_difference = (fabsf(I.x - A.x) + fabsf(I.y - A.y) + fabsf(I.z - A.z)) *
                                 intensity_scale;
  const float intensity = (I.x + I.y + I.z) * intensity_scale;
#endif
#ifdef __PHOTON_NT__
  bool photon_hold = false;

  if (kernel_data.film.pass_photon_nt != PASS_UNUSED) {
    /* Light Bender (D63), M3.STF: the probe test while caustic photons render (PHOTON_NT_* in
     * photon_caustics_types.h). I and A hold path-traced light only; a kept sample's photon light is
     * apart, weighted by w. The probes, pooled over the neighbourhood within the render's bounds,
     * give S1 = sum w x, S2 = sum w x^2, sn probes and SW their weights' sum, estimated per pixel as
     * probes_q W_q / kept_q (a pixel's probes and kept samples share its passes). With
     * Var(X_k) = s^2 / w_k, m = S1 / SW is the photon light per sample and
     * s^2 = S2 / sn - (SW / sn) m^2. The pixel's photon light in I's units is n P / W, of variance
     * n^2 s^2 / W: the test adds n m to the intensity, and n s / sqrt(W) x |N(0, 1)|, drawn from a
     * hash of the pixel, its samples and the seed (so seed sets stop independently, D18, M3.STF-B;
     * the same inputs on the CPU and the GPU), to the difference, in quadrature. Without probe photons
     * nearby it is the photon-blind test (D75). The hold: a pixel whose pooled probes give n m at
     * least its path-traced I (photon light at least half of it) doesn't converge before
     * photon_nt_hold samples. The decision never reads the photon light the pixel keeps. */
    const int pass_nt = kernel_data.film.pass_photon_nt;
    float s1 = 0.0f;
    float s2 = 0.0f;
    float sn = 0.0f;
    float sw = 0.0f;
    for (int dy = -PHOTON_NT_POOL; dy <= PHOTON_NT_POOL; dy++) {
      for (int dx = -PHOTON_NT_POOL; dx <= PHOTON_NT_POOL; dx++) {
        const int nx = x + dx;
        const int ny = y + dy;
        if ((dx != 0 || dy != 0) && (x1 <= x0 || nx < x0 || nx >= x1 || ny < y0 || ny >= y1)) {
          continue;
        }
        const ccl_global float *b = render_buffer + (uint64_t)(offset + nx + ny * stride) *
                                                        kernel_data.film.pass_stride;
        const uint nq = __float_as_uint(b[kernel_data.film.pass_sample_count]);
        const uint pq = photon_nt_probe_count(nq);
        const uint kq = nq - pq;
        s1 += b[pass_nt + PHOTON_NT_PROBE];
        s2 += b[pass_nt + PHOTON_NT_PROBE_SQUARE];
        sn += float(pq);
        sw += (kq > 0) ? float(pq) * b[pass_nt + PHOTON_NT_W] / float(kq) : float(pq);
      }
    }
    const uint n_own = __float_as_uint(buffer[kernel_data.film.pass_sample_count]);
    const float w_own = buffer[pass_nt + PHOTON_NT_W];
    float U = 0.0f;
    float sd = 0.0f;
    if (sn > 0.0f && sw > 0.0f) {
      const float m = s1 / sw;
      const float s_sq = fmaxf(s2 / sn - (sw / sn) * m * m, 0.0f);
      U = float(n_own) * m;
      if (w_own > 0.0f) {
        sd = float(n_own) * sqrtf(s_sq / w_own);
      }
      if (int(n_own) < kernel_data.integrator.photon_nt_hold && m > 0.0f &&
          m * float(n_own) >= (I.x + I.y + I.z))
      {
        photon_hold = true;
      }
    }
    const uint pix = uint(render_pixel_index);
    const uint seed = uint(kernel_data.integrator.seed);
    /* The seed hashed on its own per uniform (M3.5.T0F-C): with `constant ^ seed` the two
     * constants, which differ in their low 2 bits, paired seed s with seed s ^ 3. */
    const float u1 = fmaxf(hash_uint3_to_float(pix, n_own, hash_uint2(seed, 0x53545a31u)),
                           1e-12f);
    const float u2 = hash_uint3_to_float(pix, n_own, hash_uint2(seed, 0x53545a32u));
    const float d_photon = sd * sqrtf(-2.0f * logf(u1)) * fabsf(cosf(M_2PI_F * u2)) *
                           intensity_scale;
    error_difference = sqrtf(error_difference * error_difference + d_photon * d_photon);
    intensity = fmaxf((I.x + I.y + I.z + U) * intensity_scale, 0.0f);
  }
  else if (kernel_data.film.pass_photon_adaptive != PASS_UNUSED) {
    /* Light Bender (D63), M3.GF item 10 (D74, method (a)), the debug setting
     * CYCLES_PHOTON_NT_BLIND=1 since M3.STF: while caustic photons render, their light cancels in
     * I - A (photon_film_write_combined()) and the pass holds it, summed over RGB, so it leaves the
     * intensity too: the test sees the path-traced light and its noise only. */
    const float photon = kernel_read_pass_float(buffer + kernel_data.film.pass_photon_adaptive);
    intensity = fmaxf((I.x + I.y + I.z - photon) * intensity_scale, 0.0f);
  }
#endif /* __PHOTON_NT__ */

  /* Anything with R+G+B > 1 is highly exposed - even in sRGB it's a range that
   * some displays aren't even able to display without significant losses in
   * detalization. Everything with R+G+B > 3 is overexposed and should receive
   * even less samples. Filmic-like curves need maximum sampling rate at
   * intensity near 0.1-0.2, so threshold of 1 for R+G+B leaves an additional
   * fstop in case it is needed for compositing.
   */
  float error_normalize;
  if (intensity < 1.0f) {
    error_normalize = sqrtf(intensity);
  }
  else {
    error_normalize = intensity;
  }

  /* A small epsilon is added to the divisor to prevent division by zero. */
  const float error = error_difference / (0.0001f + error_normalize);
#ifdef __PHOTON_NT__
  /* Light Bender (D63), M3.STF: the probe test's hold. */
  const bool did_converge = (error < threshold) && !photon_hold;
#else
  const bool did_converge = (error < threshold);
#endif

  const uint aux_w_offset = kernel_data.film.pass_adaptive_aux_buffer + 3;
  buffer[aux_w_offset] = did_converge;

  return did_converge;
}

/* This is a simple box filter in two passes.
 * When a pixel demands more adaptive samples, let its neighboring pixels draw more samples too. */

ccl_device void film_adaptive_sampling_filter_x(KernelGlobals kg,
                                                ccl_global float *render_buffer,
                                                const int y,
                                                const int start_x,
                                                const int width,
                                                const int offset,
                                                const int stride)
{
  kernel_assert(kernel_data.film.pass_adaptive_aux_buffer != PASS_UNUSED);

  bool prev = false;
  for (int x = start_x; x < start_x + width; ++x) {
    int index = offset + x + y * stride;
    ccl_global float *buffer = render_buffer + (uint64_t)index * kernel_data.film.pass_stride;
    const uint aux_w_offset = kernel_data.film.pass_adaptive_aux_buffer + 3;

    if (buffer[aux_w_offset] == 0.0f) {
      if (x > start_x && !prev) {
        index = index - 1;
        buffer = render_buffer + (uint64_t)index * kernel_data.film.pass_stride;
        buffer[aux_w_offset] = 0.0f;
      }
      prev = true;
    }
    else {
      if (prev) {
        buffer[aux_w_offset] = 0.0f;
      }
      prev = false;
    }
  }
}

ccl_device void film_adaptive_sampling_filter_y(KernelGlobals kg,
                                                ccl_global float *render_buffer,
                                                const int x,
                                                const int start_y,
                                                const int height,
                                                const int offset,
                                                const int stride)
{
  kernel_assert(kernel_data.film.pass_adaptive_aux_buffer != PASS_UNUSED);

  bool prev = false;
  for (int y = start_y; y < start_y + height; ++y) {
    int index = offset + x + y * stride;
    ccl_global float *buffer = render_buffer + (uint64_t)index * kernel_data.film.pass_stride;
    const uint aux_w_offset = kernel_data.film.pass_adaptive_aux_buffer + 3;

    if (buffer[aux_w_offset] == 0.0f) {
      if (y > start_y && !prev) {
        index = index - stride;
        buffer = render_buffer + (uint64_t)index * kernel_data.film.pass_stride;
        buffer[aux_w_offset] = 0.0f;
      }
      prev = true;
    }
    else {
      if (prev) {
        buffer[aux_w_offset] = 0.0f;
      }
      prev = false;
    }
  }
}

CCL_NAMESPACE_END
