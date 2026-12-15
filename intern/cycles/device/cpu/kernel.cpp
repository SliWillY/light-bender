/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "device/cpu/kernel.h"

#include "kernel/device/cpu/kernel.h"
#include "kernel/device/cpu/kernel_photon_classes.h"
#include "kernel/device/cpu/kernel_photon_free.h"
#include "kernel/device/cpu/kernel_photon_split.h"

CCL_NAMESPACE_BEGIN

/* Light Bender (decision D94 A): each function from the copy of the kernel with the caustic photon
 * pass or from the copy without it. */
/* Light Bender (D63), M3.11.T1: or from the copy with the direct caustic's classes
 * (kernel_photon_classes.cpp). Light Bender (D63), M3.13.T3-D: or from the copy with the one-class
 * split (kernel_photon_split.cpp). */
#define KERNEL_FUNCTIONS(name) \
  (photon_split    ? KERNEL_NAME_EVAL(cpu_photon_split, name) : \
   photon_classes  ? KERNEL_NAME_EVAL(cpu_photon_classes, name) : \
   photon_caustics ? KERNEL_NAME_EVAL(cpu, name) : \
                     KERNEL_NAME_EVAL(cpu_photon_free, name)), \
      (photon_split    ? KERNEL_NAME_EVAL(cpu_avx2_photon_split, name) : \
       photon_classes  ? KERNEL_NAME_EVAL(cpu_avx2_photon_classes, name) : \
       photon_caustics ? KERNEL_NAME_EVAL(cpu_avx2, name) : \
                         KERNEL_NAME_EVAL(cpu_avx2_photon_free, name))
/* A function only the copies with the pass have. */
#define KERNEL_FUNCTIONS_PHOTON(name) \
  (photon_split    ? KERNEL_NAME_EVAL(cpu_photon_split, name) : \
   photon_classes  ? KERNEL_NAME_EVAL(cpu_photon_classes, name) : \
   photon_caustics ? KERNEL_NAME_EVAL(cpu, name) : \
                     nullptr), \
      (photon_split    ? KERNEL_NAME_EVAL(cpu_avx2_photon_split, name) : \
       photon_classes  ? KERNEL_NAME_EVAL(cpu_avx2_photon_classes, name) : \
       photon_caustics ? KERNEL_NAME_EVAL(cpu_avx2, name) : \
                         nullptr)

#define REGISTER_KERNEL(name) name(KERNEL_FUNCTIONS(name))
#define REGISTER_KERNEL_FILM_CONVERT(name) \
  film_convert_##name(KERNEL_FUNCTIONS(film_convert_##name)), \
      film_convert_half_rgba_##name(KERNEL_FUNCTIONS(film_convert_half_rgba_##name))

CPUKernels::CPUKernels(const bool photon_caustics,
                       const bool photon_classes,
                       const bool photon_split)
    : /* Integrator. */
      REGISTER_KERNEL(integrator_init_from_camera),
      REGISTER_KERNEL(integrator_init_from_bake),
      REGISTER_KERNEL(integrator_megakernel),
      integrator_photon_trace(KERNEL_FUNCTIONS_PHOTON(integrator_photon_trace)),
      /* Shader evaluation. */
      REGISTER_KERNEL(shader_eval_displace),
      REGISTER_KERNEL(shader_eval_background),
      REGISTER_KERNEL(shader_eval_curve_shadow_transparency),
      REGISTER_KERNEL(shader_eval_volume_density),
      /* Adaptive sampling. */
      REGISTER_KERNEL(adaptive_sampling_convergence_check),
      REGISTER_KERNEL(adaptive_sampling_filter_x),
      REGISTER_KERNEL(adaptive_sampling_filter_y),
      /* Volume Scattering Probability Guiding. */
      REGISTER_KERNEL(volume_guiding_filter_x),
      REGISTER_KERNEL(volume_guiding_filter_y),
      /* Cryptomatte. */
      REGISTER_KERNEL(cryptomatte_postprocess),
      /* Film Convert. */
      REGISTER_KERNEL_FILM_CONVERT(depth),
      REGISTER_KERNEL_FILM_CONVERT(mist),
      REGISTER_KERNEL_FILM_CONVERT(volume_majorant),
      REGISTER_KERNEL_FILM_CONVERT(sample_count),
      REGISTER_KERNEL_FILM_CONVERT(float),
      REGISTER_KERNEL_FILM_CONVERT(light_path),
      REGISTER_KERNEL_FILM_CONVERT(rgbe),
      REGISTER_KERNEL_FILM_CONVERT(float3),
      REGISTER_KERNEL_FILM_CONVERT(motion),
      REGISTER_KERNEL_FILM_CONVERT(cryptomatte),
      REGISTER_KERNEL_FILM_CONVERT(shadow_catcher),
      REGISTER_KERNEL_FILM_CONVERT(shadow_catcher_matte_with_shadow),
      REGISTER_KERNEL_FILM_CONVERT(combined),
      REGISTER_KERNEL_FILM_CONVERT(float4)
{
}

#undef REGISTER_KERNEL
#undef REGISTER_KERNEL_FILM_CONVERT
#undef KERNEL_FUNCTIONS
/* Light Bender: photon caustics. */
#undef KERNEL_FUNCTIONS_PHOTON

CCL_NAMESPACE_END
