/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "device/device.h"

#include "scene/background.h"
#include "scene/bake.h"
#include "scene/camera.h"
#include "scene/film.h"
#include "scene/integrator.h"
#include "scene/light.h"
#include "scene/object.h"
#include "scene/scene.h"
#include "scene/shader.h"
#include "scene/stats.h"
#include "scene/tabulated_sobol.h"
#include "scene/volume.h"

#include "kernel/types.h"

#include "util/hash.h"
#include "util/log.h"
#include "util/task.h"
#include "util/time.h"

/* Light Bender: photon caustics. */
#include <atomic>
#include <cstring>

CCL_NAMESPACE_BEGIN

/* The caustic photon pass's roughness threshold as KernelIntegrator::photon_rough_threshold:
 * T^4, times 0.9999 so that a lobe of roughness exactly T counts as rough despite float rounding
 * (M3.T8, D67; photon_lobe_is_rough()). T is the scene's Glossy Threshold `setting` (M3.T8-C, D68
 * A; 0.2 by default) unless the test variable CYCLES_PHOTON_ROUGH_T sets it: 0 is the rule without
 * the threshold; a T whose T^4 lies below the sharp-lobe bound PHOTON_SHARP_ALPHA_SQUARED is
 * refused (logged), since such a lobe would be kept by the cut and weighted as a delta at once.
 * The setting's floor, 0.14, is that bound to two decimals: a T from 0.14 up to the bound
 * (roughness 0.1414) gives the bound itself, where the rough class (alpha_x * alpha_y at least the
 * bound) and the sharp lobes (below it) meet exactly. */
static float photon_rough_threshold(const float setting)
{
  /* The test variable, read once per process: -1 unset or refused, 0 off, else T. */
  static const float requested_t = []() {
    const char *value = getenv("CYCLES_PHOTON_ROUGH_T");
    if (!(value && *value)) {
      return -1.0f;
    }
    const float requested = float(atof(value));
    if (requested <= 0.0f) {
      LOG_INFO << "Caustic photons: CYCLES_PHOTON_ROUGH_T=" << value << ", no roughness threshold";
      return 0.0f;
    }
    if (sqr(sqr(requested)) * 0.9999f < PHOTON_SHARP_ALPHA_SQUARED) {
      LOG_WARNING << "Caustic photons: CYCLES_PHOTON_ROUGH_T=" << value
                  << " refused: below the sharp-lobe bound (roughness "
                  << sqrtf(sqrtf(PHOTON_SHARP_ALPHA_SQUARED))
                  << "), using the Glossy Threshold setting";
      return -1.0f;
    }
    LOG_INFO << "Caustic photons: roughness threshold " << requested
             << " (CYCLES_PHOTON_ROUGH_T, over the Glossy Threshold setting)";
    return requested;
  }();
  if (requested_t == 0.0f) {
    return 0.0f;
  }
  const float t = (requested_t > 0.0f) ? requested_t : setting;
  const float threshold = max(sqr(sqr(t)) * 0.9999f, PHOTON_SHARP_ALPHA_SQUARED);
  /* Never below the sharp-lobe bound (photon_caustics_types.h). */
  assert(threshold >= PHOTON_SHARP_ALPHA_SQUARED);
  return threshold;
}

/* KernelIntegrator::photon_class_debug (M3.11.T1, PhotonClassDebug), tests only, from the test
 * variables CYCLES_PHOTON_DEBUG_CLASS (direct, indirect or zero) and CYCLES_PHOTON_DIRECT_RULE
 * (kept), read once per process. 0 without them. */
static int photon_class_debug_flags()
{
  static const int flags = []() {
    int result = 0;
    const char *value = getenv("CYCLES_PHOTON_DEBUG_CLASS");
    if (value && *value) {
      if (strcmp(value, "direct") == 0) {
        result |= PHOTON_CLASS_DEBUG_KEEP_DIRECT;
      }
      else if (strcmp(value, "indirect") == 0) {
        result |= PHOTON_CLASS_DEBUG_KEEP_INDIRECT;
      }
      else if (strcmp(value, "zero") == 0) {
        result |= PHOTON_CLASS_DEBUG_ZERO;
      }
      else {
        LOG_WARNING << "Caustic photons: CYCLES_PHOTON_DEBUG_CLASS=" << value
                    << " not known (direct, indirect or zero), ignored";
      }
    }
    const char *rule = getenv("CYCLES_PHOTON_DIRECT_RULE");
    if (rule && strcmp(rule, "kept") == 0) {
      result |= PHOTON_CLASS_DEBUG_KEPT_RULE;
    }
    if (result) {
      LOG_INFO << "Caustic photons: direct classification test flags " << result
               << " (CYCLES_PHOTON_DEBUG_CLASS, CYCLES_PHOTON_DIRECT_RULE)";
    }
    return result;
  }();
  return flags;
}

/* Halton sequence generator using only integer numbers.
 * See https://doi.org/10.1016/0010-4655(91)90064-R for details. */
static float halton(int &a, int &b, int base)
{
  int x = b - a;
  if (x == 1) {
    a = 1;
    b *= base;
  }
  else {
    int y = b / base;
    while (x <= y) {
      y /= base;
    }
    a = (1 + base) * y - x;
  }
  return static_cast<float>(a) / static_cast<float>(b);
}
float2 HaltonSequence::next()
{
  return make_float2(halton(a2, b2, 2) - 0.5f, halton(a3, b3, 3) - 0.5f);
}

NODE_DEFINE(Integrator)
{
  NodeType *type = NodeType::add("integrator", create);

  SOCKET_INT(min_bounce, "Min Bounce", 0);
  SOCKET_INT(max_bounce, "Max Bounce", 7);

  SOCKET_INT(max_diffuse_bounce, "Max Diffuse Bounce", 7);
  SOCKET_INT(max_glossy_bounce, "Max Glossy Bounce", 7);
  SOCKET_INT(max_transmission_bounce, "Max Transmission Bounce", 7);
  SOCKET_INT(max_volume_bounce, "Max Volume Bounce", 7);

  SOCKET_INT(transparent_min_bounce, "Transparent Min Bounce", 0);
  SOCKET_INT(transparent_max_bounce, "Transparent Max Bounce", 7);

#ifdef WITH_CYCLES_DEBUG
  static NodeEnum direct_light_sampling_type_enum;
  direct_light_sampling_type_enum.insert("multiple_importance_sampling",
                                         DIRECT_LIGHT_SAMPLING_MIS);
  direct_light_sampling_type_enum.insert("forward_path_tracing", DIRECT_LIGHT_SAMPLING_FORWARD);
  direct_light_sampling_type_enum.insert("next_event_estimation", DIRECT_LIGHT_SAMPLING_NEE);
  SOCKET_ENUM(direct_light_sampling_type,
              "Direct Light Sampling Type",
              direct_light_sampling_type_enum,
              DIRECT_LIGHT_SAMPLING_MIS);
#endif

  SOCKET_INT(ao_bounces, "AO Bounces", 0);
  SOCKET_FLOAT(ao_factor, "AO Factor", 0.0f);
  SOCKET_FLOAT(ao_distance, "AO Distance", FLT_MAX);
  SOCKET_FLOAT(ao_additive_factor, "AO Additive Factor", 0.0f);

  SOCKET_BOOLEAN(volume_ray_marching, "Biased", false);
  SOCKET_INT(volume_max_steps, "Volume Max Steps", 1024);
  SOCKET_FLOAT(volume_step_rate, "Volume Step Rate", 1.0f);

  static NodeEnum guiding_distribution_enum;
  guiding_distribution_enum.insert("PARALLAX_AWARE_VMM", GUIDING_TYPE_PARALLAX_AWARE_VMM);
  guiding_distribution_enum.insert("DIRECTIONAL_QUAD_TREE", GUIDING_TYPE_DIRECTIONAL_QUAD_TREE);
  guiding_distribution_enum.insert("VMM", GUIDING_TYPE_VMM);

  static NodeEnum guiding_directional_sampling_type_enum;
  guiding_directional_sampling_type_enum.insert("MIS",
                                                GUIDING_DIRECTIONAL_SAMPLING_TYPE_PRODUCT_MIS);
  guiding_directional_sampling_type_enum.insert("RIS", GUIDING_DIRECTIONAL_SAMPLING_TYPE_RIS);
  guiding_directional_sampling_type_enum.insert("ROUGHNESS",
                                                GUIDING_DIRECTIONAL_SAMPLING_TYPE_ROUGHNESS);

  SOCKET_BOOLEAN(use_guiding, "Guiding", false);
  SOCKET_BOOLEAN(deterministic_guiding, "Deterministic Guiding", true);
  SOCKET_BOOLEAN(use_surface_guiding, "Surface Guiding", true);
  SOCKET_FLOAT(surface_guiding_probability, "Surface Guiding Probability", 0.5f);
  SOCKET_BOOLEAN(use_volume_guiding, "Volume Guiding", true);
  SOCKET_FLOAT(volume_guiding_probability, "Volume Guiding Probability", 0.5f);
  SOCKET_INT(guiding_training_samples, "Training Samples", 128);
  SOCKET_BOOLEAN(use_guiding_direct_light, "Guide Direct Light", true);
  SOCKET_BOOLEAN(use_guiding_mis_weights, "Use MIS Weights", true);
  SOCKET_ENUM(guiding_distribution_type,
              "Guiding Distribution Type",
              guiding_distribution_enum,
              GUIDING_TYPE_PARALLAX_AWARE_VMM);
  SOCKET_ENUM(guiding_directional_sampling_type,
              "Guiding Directional Sampling Type",
              guiding_directional_sampling_type_enum,
              GUIDING_DIRECTIONAL_SAMPLING_TYPE_RIS);
  SOCKET_FLOAT(guiding_roughness_threshold, "Guiding Roughness Threshold", 0.05f);

  SOCKET_BOOLEAN(caustics_reflective, "Reflective Caustics", true);
  SOCKET_BOOLEAN(caustics_refractive, "Refractive Caustics", true);
  SOCKET_FLOAT(filter_glossy, "Filter Glossy", 1.0f);

  /* Light Bender: photon caustics. */
  SOCKET_BOOLEAN(use_photon_caustics, "Photon Caustics", false);
  SOCKET_INT(photon_caustics_photons, "Photon Caustics Photons", 1000000);
  static NodeEnum photon_caustics_radius_mode_enum;
  photon_caustics_radius_mode_enum.insert("auto", PHOTON_CAUSTICS_RADIUS_AUTO);
  photon_caustics_radius_mode_enum.insert("fixed", PHOTON_CAUSTICS_RADIUS_FIXED);
  SOCKET_ENUM(photon_caustics_radius_mode,
              "Photon Caustics Radius Mode",
              photon_caustics_radius_mode_enum,
              PHOTON_CAUSTICS_RADIUS_AUTO);
  SOCKET_FLOAT(photon_caustics_detail, "Photon Caustics Detail", 2.0f);
  SOCKET_BOOLEAN(photon_caustics_radius_per_pixel, "Photon Caustics Radius per Pixel", false);
  SOCKET_FLOAT(photon_caustics_radius, "Photon Caustics Radius", 0.01f);
  static NodeEnum photon_caustics_casters_enum;
  photon_caustics_casters_enum.insert("all", PHOTON_CAUSTICS_CASTERS_ALL);
  photon_caustics_casters_enum.insert("selected", PHOTON_CAUSTICS_CASTERS_SELECTED);
  SOCKET_ENUM(photon_caustics_casters,
              "Photon Caustics Casters",
              photon_caustics_casters_enum,
              PHOTON_CAUSTICS_CASTERS_ALL);
  SOCKET_FLOAT(photon_caustics_intensity, "Photon Caustics Intensity", 1.0f);
  SOCKET_BOOLEAN(photon_caustics_volume, "Photon Caustics Volume", false);
  /* Guiding (M3.7.T3, D101): photon emission learns where its photons are seen. On by default
   * (D105), as the add-on's property: it acts only while photons render. */
  SOCKET_BOOLEAN(photon_caustics_guiding, "Photon Caustics Guiding", true);
  /* Glossy Threshold (M3.T8-C, D68 A): the roughness T of the photon pass's threshold. */
  SOCKET_FLOAT(photon_caustics_glossy_threshold,
               "Photon Caustics Glossy Threshold",
               PHOTON_ROUGH_T_DEFAULT);
  /* Caustic bounce limits (M3.10.T1, D112): the photon's own glossy and transmission bounces
   * after its first scattering vertex. 1024, the Light Paths maximum, adds no limit. */
  SOCKET_INT(photon_caustics_max_glossy_bounce, "Photon Caustics Max Glossy Bounce", 1024);
  SOCKET_INT(photon_caustics_max_transmission_bounce,
             "Photon Caustics Max Transmission Bounce",
             1024);
  /* Light Bender (D63), M3.11.T1: Denoise Direct Caustics. Off keeps the direct caustic out of the
   * denoisers (PhotonCausticsParams::denoise_hold_direct); on, the default, renders as before. */
  SOCKET_BOOLEAN(photon_caustics_denoise_direct, "Photon Caustics Denoise Direct", true);

  SOCKET_BOOLEAN(use_direct_light, "Use Direct Light", true);
  SOCKET_BOOLEAN(use_indirect_light, "Use Indirect Light", true);
  SOCKET_BOOLEAN(use_diffuse, "Use Diffuse", true);
  SOCKET_BOOLEAN(use_glossy, "Use Glossy", true);
  SOCKET_BOOLEAN(use_transmission, "Use Transmission", true);
  SOCKET_BOOLEAN(use_emission, "Use Emission", true);

  SOCKET_INT(seed, "Seed", 0);

  SOCKET_FLOAT(sample_clamp_direct, "Sample Clamp Direct", 0.0f);
  SOCKET_FLOAT(sample_clamp_indirect, "Sample Clamp Indirect", 10.0f);
  SOCKET_BOOLEAN(motion_blur, "Motion Blur", false);

  SOCKET_INT(aa_samples, "AA Samples", 0);
  SOCKET_BOOLEAN(use_sample_subset, "Use Sample Subset", false);
  SOCKET_INT(sample_subset_offset, "Sample Subset Offset", 0);
  SOCKET_INT(sample_subset_length, "Sample Subset Length", MAX_SAMPLES);

  SOCKET_BOOLEAN(use_adaptive_sampling, "Use Adaptive Sampling", true);
  SOCKET_FLOAT(adaptive_threshold, "Adaptive Threshold", 0.01f);
  SOCKET_INT(adaptive_min_samples, "Adaptive Min Samples", 0);

  SOCKET_BOOLEAN(use_light_tree, "Use light tree to optimize many light sampling", true);
  SOCKET_FLOAT(light_sampling_threshold, "Light Sampling Threshold", 0.0f);

  static NodeEnum sampling_pattern_enum;
  sampling_pattern_enum.insert("sobol_burley", SAMPLING_PATTERN_SOBOL_BURLEY);
  sampling_pattern_enum.insert("tabulated_sobol", SAMPLING_PATTERN_TABULATED_SOBOL);
  sampling_pattern_enum.insert("blue_noise_pure", SAMPLING_PATTERN_BLUE_NOISE_PURE);
  sampling_pattern_enum.insert("blue_noise_round", SAMPLING_PATTERN_BLUE_NOISE_ROUND);
  sampling_pattern_enum.insert("blue_noise_first", SAMPLING_PATTERN_BLUE_NOISE_FIRST);
  SOCKET_ENUM(sampling_pattern,
              "Sampling Pattern",
              sampling_pattern_enum,
              SAMPLING_PATTERN_TABULATED_SOBOL);
  SOCKET_FLOAT(scrambling_distance, "Scrambling Distance", 1.0f);

  SOCKET_BOOLEAN(use_pixel_jitter, "Use Pixel Jitter", false);
  SOCKET_BOOLEAN(use_custom_pixel_jitter_sample, "Use custom pixel jitter sample value", false);
  SOCKET_FLOAT_ARRAY(
      custom_pixel_jitter_sample, "Custom pixel jitter sample overwrite value", array<float>());

  static NodeEnum denoiser_type_enum;
  denoiser_type_enum.insert("none", DENOISER_NONE);
  denoiser_type_enum.insert("optix", DENOISER_OPTIX);
  denoiser_type_enum.insert("openimagedenoise", DENOISER_OPENIMAGEDENOISE);
  denoiser_type_enum.insert("dlss", DENOISER_DLSS);

  static NodeEnum denoiser_prefilter_enum;
  denoiser_prefilter_enum.insert("none", DENOISER_PREFILTER_NONE);
  denoiser_prefilter_enum.insert("fast", DENOISER_PREFILTER_FAST);
  denoiser_prefilter_enum.insert("accurate", DENOISER_PREFILTER_ACCURATE);

  static NodeEnum denoiser_quality_enum;
  denoiser_quality_enum.insert("high", DENOISER_QUALITY_HIGH);
  denoiser_quality_enum.insert("balanced", DENOISER_QUALITY_BALANCED);
  denoiser_quality_enum.insert("fast", DENOISER_QUALITY_FAST);

  /* Default to accurate denoising with OpenImageDenoise. For interactive viewport
   * it's best use OptiX and disable the normal pass since it does not always have
   * the desired effect for that denoiser. */
  SOCKET_BOOLEAN(use_denoise, "Use Denoiser", false);
  SOCKET_ENUM(denoiser_type, "Denoiser Type", denoiser_type_enum, DENOISER_OPENIMAGEDENOISE);
  SOCKET_INT(denoise_start_sample, "Start Sample to Denoise", 0);
  SOCKET_INT(denoiser_passes, "Denoiser Passes", DENOISER_PASS_ALBEDO | DENOISER_PASS_NORMAL);
  SOCKET_ENUM(denoiser_prefilter,
              "Denoiser Prefilter",
              denoiser_prefilter_enum,
              DENOISER_PREFILTER_ACCURATE);
  SOCKET_BOOLEAN(denoise_use_gpu, "Denoise on GPU", true);
  SOCKET_ENUM(denoiser_quality, "Denoiser Quality", denoiser_quality_enum, DENOISER_QUALITY_HIGH);
  SOCKET_FLOAT(denoiser_upscale_factor, "Denoiser Upscale Factor", 1.0f);

  return type;
}

Integrator::Integrator() : Node(get_node_type()) {}

Integrator::~Integrator() = default;

void Integrator::device_update(Device *device, DeviceScene *dscene, Scene *scene)
{
  if (!is_modified()) {
    return;
  }

  const scoped_callback_timer timer([scene](double time) {
    if (scene->update_stats) {
      scene->update_stats->integrator.times.add_entry({"device_update", time});
    }
  });

  if (use_denoise && denoiser_type == DENOISER_DLSS) {
    use_pixel_jitter = true;
  }

  KernelIntegrator *kintegrator = &dscene->data.integrator;

  device_free(device, dscene);

  /* integrator parameters */

  /* Plus one so that a bounce of 0 indicates no global illumination, only direct illumination. */
  kintegrator->min_bounce = min_bounce + 1;
  kintegrator->max_bounce = max_bounce + 1;

  kintegrator->max_diffuse_bounce = max_diffuse_bounce + 1;
  kintegrator->max_glossy_bounce = max_glossy_bounce + 1;
  kintegrator->max_transmission_bounce = max_transmission_bounce + 1;
  kintegrator->max_volume_bounce = max_volume_bounce + 1;

  kintegrator->transparent_min_bounce = transparent_min_bounce + 1;

  /* Unlike other type of bounces, 0 transparent bounce means there is no transparent bounce in the
   * scene. */
  kintegrator->transparent_max_bounce = transparent_max_bounce;

  kintegrator->ao_bounces = (ao_factor != 0.0f) ? ao_bounces : 0;
  kintegrator->ao_bounces_distance = ao_distance;
  kintegrator->ao_bounces_factor = ao_factor;
  kintegrator->ao_additive_factor = ao_additive_factor;

#ifdef WITH_CYCLES_DEBUG
  kintegrator->direct_light_sampling_type = direct_light_sampling_type;
#else
  kintegrator->direct_light_sampling_type = DIRECT_LIGHT_SAMPLING_MIS;
#endif

  /* Transparent Shadows
   * We only need to enable transparent shadows, if we actually have
   * transparent shaders in the scene. Otherwise we can disable it
   * to improve performance a bit. */
  kintegrator->transparent_shadows = false;
  for (Shader *shader : scene->shaders) {
    if (shader->reference_count() == 0) {
      continue;
    }
    /* keep this in sync with SD_HAS_TRANSPARENT_SHADOW in shader.cpp */
    if ((shader->has_surface_transparent && shader->get_use_transparent_shadow()) ||
        shader->has_volume)
    {
      kintegrator->transparent_shadows = true;
      break;
    }
  }

  /* TODO(sergey): Treat Gaussian splats as semi-transparent objects. */
  /* It will allow accumulation of transparency in the intersect_shadows_all(). */

  kintegrator->volume_ray_marching = volume_ray_marching;
  kintegrator->volume_max_steps = volume_max_steps;

  /* With the caustic photon pass, camera paths run with both caustics switches off and the
   * photons supply the light the switches remove. */
  const PhotonCausticsParams photon_params = get_photon_caustics_params(device);
  const bool use_photons = photon_params.use;
  kintegrator->use_photon_caustics =
      use_photons ? (PHOTON_CAUSTICS_KERNEL_USE |
                     (photon_params.use_volume ? PHOTON_CAUSTICS_KERNEL_USE_VOLUME : 0) |
                     (photon_params.casters_selected ? PHOTON_CAUSTICS_KERNEL_SELECTED : 0)) :
                    0;
  /* Reflection lobes this rough act as diffuse closures for the photon pass (M3.T8), unless Path
   * Guiding is on (get_photon_caustics_params()). */
  kintegrator->photon_rough_threshold = use_photons ? photon_params.rough_threshold : 0.0f;
  /* Light Bender (D63), M3.11.T1F: the direct caustic's class rule keeps the Glossy Threshold
   * under Path Guiding too: a caustic seen in a rough mirror or through frosted glass carries
   * that bounce's grain and stays denoised, guided or not. The CPU's classed kernel copy reads it
   * only while guiding turns the cut's threshold off (photon_class_lobe_is_rough()). */
  kintegrator->photon_class_rough_threshold =
      use_photons ? photon_rough_threshold(photon_caustics_glossy_threshold) : 0.0f;
  /* The direct caustic's test classification (M3.11.T1), only while photons render. */
  kintegrator->photon_class_debug = use_photons ? photon_class_debug_flags() : 0;
  /* Its filter needs the classed gathers, on OptiX the classed copies of the photon binaries
   * (Device::has_photon_classes_kernels(), which logs why if not). */
  if ((kintegrator->photon_class_debug &
       (PHOTON_CLASS_DEBUG_KEEP_DIRECT | PHOTON_CLASS_DEBUG_KEEP_INDIRECT)) &&
      device->info.type == DEVICE_OPTIX && !device->has_photon_classes_kernels())
  {
    kintegrator->photon_class_debug &= ~(PHOTON_CLASS_DEBUG_KEEP_DIRECT |
                                         PHOTON_CLASS_DEBUG_KEEP_INDIRECT);
  }
  /* The caustic bounce limits (M3.10.T1, D112), plus one as the Light Paths limits above: a
   * photon's own glossy and transmission bounces after its first scattering vertex. Clamped to
   * the add-on's range first, for API callers: below 0 would keep photons the gather rejects, and
   * INT_MAX would overflow the + 1. */
  kintegrator->photon_max_glossy_bounce =
      use_photons ? clamp(photon_caustics_max_glossy_bounce, 0, 1024) + 1 : 0;
  kintegrator->photon_max_transmission_bounce =
      use_photons ? clamp(photon_caustics_max_transmission_bounce, 0, 1024) + 1 : 0;
  if (use_photons && photon_params.rough_threshold == 0.0f &&
      photon_rough_threshold(photon_caustics_glossy_threshold) > 0.0f)
  {
    LOG_INFO << "Caustic photons: Path Guiding is on, so the roughness threshold is off: rough "
                "reflection lobes are cut as sharp ones and lit by photons (the rule before M3.T8)";
  }
  /* Light Bender (D63), M3.STF: Noise Threshold's probe test holds photon-lit pixels to 256
   * samples, at most the render's own (its sample subset's). */
  {
    const int render_samples = (aa_samples > 0) ? min(aa_samples, MAX_SAMPLES) : MAX_SAMPLES;
    const int subset_samples = use_sample_subset ?
                                   max(min(sample_subset_offset + sample_subset_length,
                                           render_samples) -
                                           sample_subset_offset,
                                       0) :
                                   render_samples;
    kintegrator->photon_nt_hold = use_photons ? min(PHOTON_NT_HOLD_SAMPLES, subset_samples) : 0;
  }
  kintegrator->caustics_reflective = caustics_reflective && !use_photons;
  kintegrator->caustics_refractive = caustics_refractive && !use_photons;
  kintegrator->filter_glossy = (filter_glossy == 0.0f) ? FLT_MAX : 1.0f / filter_glossy;
  kintegrator->differential_widen_scale = min(1.0f, filter_glossy);

  kintegrator->filter_closures = 0;
  if (!use_direct_light) {
    kintegrator->filter_closures |= FILTER_CLOSURE_DIRECT_LIGHT;
  }
  if (!use_indirect_light) {
    kintegrator->min_bounce = 1;
    kintegrator->max_bounce = 1;
  }
  if (!use_diffuse) {
    kintegrator->filter_closures |= FILTER_CLOSURE_DIFFUSE;
  }
  if (!use_glossy) {
    kintegrator->filter_closures |= FILTER_CLOSURE_GLOSSY;
  }
  if (!use_transmission) {
    kintegrator->filter_closures |= FILTER_CLOSURE_TRANSMISSION;
  }
  if (!use_emission) {
    kintegrator->filter_closures |= FILTER_CLOSURE_EMISSION;
  }
  if (scene->bake_manager->get_baking()) {
    /* Baking does not need to trace through transparency, we only want to bake
     * the object itself. */
    kintegrator->filter_closures |= FILTER_CLOSURE_TRANSPARENT;
  }

  const GuidingParams guiding_params = get_guiding_params(device);
  kintegrator->use_guiding = guiding_params.use;
  kintegrator->train_guiding = kintegrator->use_guiding;
  kintegrator->use_surface_guiding = guiding_params.use_surface_guiding;
  kintegrator->use_volume_guiding = guiding_params.use_volume_guiding;
  kintegrator->surface_guiding_probability = surface_guiding_probability;
  kintegrator->volume_guiding_probability = volume_guiding_probability;
  kintegrator->use_guiding_direct_light = use_guiding_direct_light;
  kintegrator->use_guiding_mis_weights = use_guiding_mis_weights;
  kintegrator->guiding_distribution_type = guiding_params.type;
  kintegrator->guiding_directional_sampling_type = guiding_params.sampling_type;
  kintegrator->guiding_roughness_threshold = guiding_params.roughness_threshold;

  kintegrator->sample_clamp_direct = (sample_clamp_direct == 0.0f) ? FLT_MAX :
                                                                     sample_clamp_direct * 3.0f;
  kintegrator->sample_clamp_indirect = (sample_clamp_indirect == 0.0f) ?
                                           FLT_MAX :
                                           sample_clamp_indirect * 3.0f;

  const int clamped_aa_samples = min(aa_samples, MAX_SAMPLES);

  kintegrator->sampling_pattern = sampling_pattern;
  kintegrator->scrambling_distance = scrambling_distance;
  kintegrator->sobol_index_mask = reverse_integer_bits(next_power_of_two(clamped_aa_samples - 1) -
                                                       1);
  kintegrator->blue_noise_sequence_length = clamped_aa_samples;
  if (kintegrator->sampling_pattern == SAMPLING_PATTERN_BLUE_NOISE_ROUND) {
    if (!is_power_of_two(clamped_aa_samples)) {
      kintegrator->blue_noise_sequence_length = next_power_of_two(clamped_aa_samples);
    }
    kintegrator->sampling_pattern = SAMPLING_PATTERN_BLUE_NOISE_PURE;
  }
  if (kintegrator->sampling_pattern == SAMPLING_PATTERN_BLUE_NOISE_FIRST) {
    kintegrator->blue_noise_sequence_length -= 1;
  }

  /* Randomize the seed every frame when applying pixel jitter. */
  if (use_pixel_jitter) {
    if (use_custom_pixel_jitter_sample) {
      kintegrator->seed = hash_uint2(seed, pixel_jitter_frame);
    }
    else {
      kintegrator->seed = hash_uint3(seed, pixel_jitter_state.a2, pixel_jitter_state.a3);
    }
  }
  /* The blue-noise sampler needs a randomized seed to scramble properly, providing e.g. 0 won't
   * work properly. Therefore, hash the seed in those cases. */
  else if (kintegrator->sampling_pattern == SAMPLING_PATTERN_BLUE_NOISE_FIRST ||
           kintegrator->sampling_pattern == SAMPLING_PATTERN_BLUE_NOISE_PURE)
  {
    kintegrator->seed = hash_uint(seed);
  }
  else {
    kintegrator->seed = seed;
  }

  /* NOTE: The kintegrator->use_light_tree is assigned to the efficient value in the light manager,
   * and the synchronization code is expected to tag the light manager for update when the
   * `use_light_tree` is changed. */
  if (light_sampling_threshold > 0.0f && !kintegrator->use_light_tree) {
    kintegrator->light_inv_rr_threshold = scene->film->get_exposure() / light_sampling_threshold;
  }
  else {
    kintegrator->light_inv_rr_threshold = 0.0f;
  }

  /* Build pre-tabulated Sobol samples if needed. */
  const int sequence_size = clamp(
      next_power_of_two(clamped_aa_samples - 1), MIN_TAB_SOBOL_SAMPLES, MAX_TAB_SOBOL_SAMPLES);
  const int table_size = sequence_size * NUM_TAB_SOBOL_PATTERNS * NUM_TAB_SOBOL_DIMENSIONS;
  if (kintegrator->sampling_pattern == SAMPLING_PATTERN_TABULATED_SOBOL &&
      dscene->sample_pattern_lut.size() != table_size)
  {
    kintegrator->tabulated_sobol_sequence_size = sequence_size;

    if (dscene->sample_pattern_lut.size() != 0) {
      dscene->sample_pattern_lut.free();
    }
    float4 *directions = (float4 *)dscene->sample_pattern_lut.alloc(table_size);
    TaskPool pool;
    for (int j = 0; j < NUM_TAB_SOBOL_PATTERNS; ++j) {
      float4 *sequence = directions + j * sequence_size;
      pool.push([sequence, sequence_size, j] {
        tabulated_sobol_generate_4D(sequence, sequence_size, j);
      });
    }
    pool.wait_work();

    dscene->sample_pattern_lut.copy_to_device();
  }

  scene_has_shadow_catcher_ = scene->has_shadow_catcher();
  kintegrator->has_shadow_catcher = scene_has_shadow_catcher_;

  if (use_pixel_jitter) {
    if (use_custom_pixel_jitter_sample) {
      kintegrator->pixel_jitter = make_float2(custom_pixel_jitter_sample[0],
                                              custom_pixel_jitter_sample[1]);
      ++pixel_jitter_frame;
    }
    else {
      kintegrator->pixel_jitter = pixel_jitter_state.next();
    }
  }
  else {
    kintegrator->pixel_jitter = make_float2(FLT_MAX);
    pixel_jitter_state.reset();
  }

  dscene->sample_pattern_lut.clear_modified();
  clear_modified();
}

void Integrator::device_free(Device * /*unused*/, DeviceScene *dscene, bool force_free)
{
  dscene->sample_pattern_lut.free_if_need_realloc(force_free);
}

bool Integrator::is_modified() const
{
  return Node::is_modified() || shadow_catcher_needs_recalc_;
}

void Integrator::clear_modified()
{
  Node::clear_modified();
  shadow_catcher_needs_recalc_ = false;
}

void Integrator::tag_update(Scene *scene, const uint32_t flag)
{
  if (flag == UPDATE_ALL) {
    tag_modified();
  }

  if (flag & AO_PASS_MODIFIED) {
    /* tag only the ao_bounces socket as modified so we avoid updating sample_pattern_lut
     * unnecessarily */
    tag_ao_bounces_modified();
  }

  if (flag & OBJECT_MANAGER) {
    shadow_catcher_needs_recalc_ = true;
  }

  if (motion_blur_is_modified()) {
    scene->object_manager->tag_update(scene, ObjectManager::MOTION_BLUR_MODIFIED);
    scene->camera->tag_modified();
  }

  if (volume_ray_marching_is_modified()) {
    scene->volume_manager->tag_update_algorithm();
    scene->geometry_manager->tag_update(scene, GeometryManager::VOLUME_MODIFIED);
  }
}

uint64_t Integrator::get_kernel_features() const
{
  uint64_t kernel_features = 0;

  if (ao_additive_factor != 0.0f) {
    kernel_features |= KERNEL_FEATURE_AO_ADDITIVE;
  }

  if (get_use_light_tree()) {
    kernel_features |= KERNEL_FEATURE_LIGHT_TREE;
  }

  return kernel_features;
}

AdaptiveSampling Integrator::get_adaptive_sampling() const
{
  AdaptiveSampling adaptive_sampling;

  adaptive_sampling.use = use_adaptive_sampling;

  /* Disable sample count pass with upscaling. */
  if (use_denoise && (denoiser_upscale_factor != 1.0f || denoiser_type == DENOISER_DLSS)) {
    adaptive_sampling.use = false;
  }

  if (!adaptive_sampling.use) {
    return adaptive_sampling;
  }

  const int clamped_aa_samples = min(aa_samples, MAX_SAMPLES);

  if (clamped_aa_samples > 0 && adaptive_threshold == 0.0f) {
    adaptive_sampling.threshold = max(0.001f, 1.0f / (float)aa_samples);
    LOG_INFO << "Adaptive sampling: automatic threshold = " << adaptive_sampling.threshold;
  }
  else {
    adaptive_sampling.threshold = adaptive_threshold;
  }

  if (use_sample_subset && clamped_aa_samples > 0) {
    const int subset_samples = max(
        min(sample_subset_offset + sample_subset_length, clamped_aa_samples) -
            sample_subset_offset,
        0);

    adaptive_sampling.threshold *= sqrtf((float)subset_samples / (float)clamped_aa_samples);
  }

  if (adaptive_sampling.threshold > 0 && adaptive_min_samples == 0) {
    /* Threshold 0.1 -> 32, 0.01 -> 64, 0.001 -> 128.
     * This is highly scene dependent, we make a guess that seemed to work well
     * in various test scenes. */
    const int min_samples = (int)ceilf(16.0f / powf(adaptive_sampling.threshold, 0.3f));
    adaptive_sampling.min_samples = max(4, min_samples);
    LOG_INFO << "Adaptive sampling: automatic min samples = " << adaptive_sampling.min_samples;
  }
  else {
    adaptive_sampling.min_samples = max(4, adaptive_min_samples);
  }

  /* Arbitrary factor that makes the threshold more similar to what is was before,
   * and gives arguably more intuitive values. */
  adaptive_sampling.threshold *= 5.0f;

  adaptive_sampling.adaptive_step = 16;

  DCHECK(is_power_of_two(adaptive_sampling.adaptive_step))
      << "Adaptive step must be a power of two for bitwise operations to work";

  return adaptive_sampling;
}

DenoiseParams Integrator::get_denoise_params() const
{
  DenoiseParams denoise_params;

  denoise_params.use = use_denoise;

  denoise_params.type = denoiser_type;

  denoise_params.use_gpu = denoise_use_gpu;

  denoise_params.start_sample = denoise_start_sample;

  denoise_params.passes = denoiser_passes;

  denoise_params.prefilter = denoiser_prefilter;
  denoise_params.quality = denoiser_quality;
  denoise_params.upscale_factor = denoiser_upscale_factor;

  if (scene_has_shadow_catcher_) {
    /* Disable upscaling with shadow catcher, since not all passes required for shadow catcher
     * compositing can be upscaled currently. */
    denoise_params.upscale_factor = 1.0f;
  }

  return denoise_params;
}

/* Light Bender: photon caustics. */
PhotonCausticsParams Integrator::get_photon_caustics_params(const Device *device) const
{
  PhotonCausticsParams params;
  /* The CPU, and OptiX with SVM shading (M4core). Elsewhere the setting has no effect and Cycles
   * renders as usual. */
  const bool use_gpu = device->info.type == DEVICE_OPTIX && !scene_uses_osl_;
  const bool radius_auto = (photon_caustics_radius_mode == PHOTON_CAUSTICS_RADIUS_AUTO);
  /* Radius Mode Auto falls back to the Radius setting
   * (PathTrace::photon_caustics_set_first_radius()), so both modes need it. */
  params.use = use_photon_caustics && (device->info.type == DEVICE_CPU || use_gpu) &&
               photon_caustics_photons > 0 && photon_caustics_radius > 0.0f &&
               (!radius_auto || photon_caustics_detail > 0.0f);
  if (use_photon_caustics && device->info.type == DEVICE_OPTIX && !use_gpu) {
    /* Logged once; scene updates of several sessions can get here at once. */
    static std::atomic<bool> logged{false};
    if (!logged.exchange(true)) {
      LOG_WARNING << "Caustic photons: off on the GPU in a scene with Open Shading Language (not "
                     "supported there yet); the scene renders as without them";
    }
  }
  /* On the GPU the card and the build must also have the photon pass's kernels: Turing and newer
   * cards (decision D52). Without them the scene renders as without the pass, and the device logs
   * why. */
  if (params.use && device->info.type == DEVICE_OPTIX && !device->has_photon_caustics_kernels()) {
    params.use = false;
#ifndef WITH_CYCLES_PHOTON_CAUSTICS_GPU
    /* A build without the GPU photon code (M3.6.T3 item 8): logged once, as the device does in a
     * build with it. */
    static std::atomic<bool> logged_build{false};
    if (!logged_build.exchange(true)) {
      LOG_WARNING << "Caustic photons: off on the GPU (this build renders them on the CPU only); "
                     "the scene renders as without them";
    }
#endif
  }
  /* At most 2^30 photon paths per pass (photon path indices are 32-bit, decision D50). */
  params.num_photons = min(photon_caustics_photons, 1 << 30);
  params.radius_auto = radius_auto;
  params.detail = photon_caustics_detail;
  params.radius_per_pixel = photon_caustics_radius_per_pixel && radius_auto;
  params.radius = photon_caustics_radius;
  params.casters_selected = (photon_caustics_casters == PHOTON_CAUSTICS_CASTERS_SELECTED);
  params.intensity = max(photon_caustics_intensity, 0.0f);
  /* On the GPU Guiding also needs its own binary and modules (M3.7.T3F): without them the photon
   * pass renders unguided, and the device logs why. */
  params.use_guiding = photon_caustics_guiding &&
                       !(params.use && device->info.type == DEVICE_OPTIX &&
                         !device->has_photon_guide_kernels());
  /* The roughness threshold (M3.T8) stays off with surface Path Guiding (M3.T8-B). Together
   * they count part of the caustic twice (row t8guide, caustic +5.8%),
   * without it guided renders match path tracing. Decided from the settings that turn guiding on
   * (get_guiding_params()), so the kernel, aiming and the photon-pass skip read the same value. */
  params.rough_threshold = get_guiding_params(device).use_surface_guiding ?
                               0.0f :
                               photon_rough_threshold(photon_caustics_glossy_threshold);
  /* Volume Caustics need Cycles' unbiased volume sampling: with Volumes > Biased, volumes only dim
   * photons, as without the setting. So they do in a scene where no volume can scatter: there is
   * then no volume light to add, and photons and camera paths stay as without the setting. */
  params.use_volume = photon_caustics_volume && !volume_ray_marching && scene_has_volume_scatter_;
  /* On the GPU they also need the photon volume module: without it volumes only dim photons there,
   * as without the setting, and the device logs why. */
  if (params.use && params.use_volume && device->info.type == DEVICE_OPTIX &&
      !device->has_photon_volume_kernels())
  {
    params.use_volume = false;
  }
  /* Light Bender (D63), M3.11.T1: Denoise Direct Caustics off holds the direct caustic out of the
   * denoiser where the photon light's own denoise steps run (SC6's conditions): OpenImageDenoise or
   * OptiX, no upscaling (only DLSS upscales), the photon pass on (one device), and on OptiX only
   * with the classed copies of the photon binaries, which write the direct pass
   * (Device::has_photon_classes_kernels(), which logs why if not; asked only here, so only a
   * render that wants the pass logs it). Only then does the film get the direct pass and the
   * device the classed kernels; otherwise, as with the setting on (the default), neither exists
   * and the image is the setting on's. */
  if (params.use && !photon_caustics_denoise_direct) {
    const DenoiseParams denoise_params = get_denoise_params();
    params.denoise_hold_direct = denoise_params.use &&
                                 (denoise_params.type == DENOISER_OPENIMAGEDENOISE ||
                                  denoise_params.type == DENOISER_OPTIX) &&
                                 denoise_params.upscale_factor == 1.0f &&
                                 (device->info.type != DEVICE_OPTIX ||
                                  device->has_photon_classes_kernels());
  }
  return params;
}

GuidingParams Integrator::get_guiding_params(const Device *device) const
{
  const bool use = use_guiding && device->info.has_guiding;

  GuidingParams guiding_params;
  guiding_params.use_surface_guiding = use && use_surface_guiding &&
                                       surface_guiding_probability > 0.0f;
  guiding_params.use_volume_guiding = use && use_volume_guiding &&
                                      volume_guiding_probability > 0.0f;
  guiding_params.use = guiding_params.use_surface_guiding || guiding_params.use_volume_guiding;
  guiding_params.type = guiding_distribution_type;
  guiding_params.training_samples = guiding_training_samples;
  guiding_params.deterministic = deterministic_guiding;
  guiding_params.sampling_type = guiding_directional_sampling_type;
  // In Blender/Cycles the user set roughness is squared to behave more linear.
  guiding_params.roughness_threshold = guiding_roughness_threshold * guiding_roughness_threshold;
  return guiding_params;
}
CCL_NAMESPACE_END
