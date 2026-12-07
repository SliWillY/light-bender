/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "integrator/denoiser_gpu.h"

#include <algorithm> /* Light Bender (D63), M3.11.T1: photon_oidn_autoexposure(). */
#include <cfloat>
#include <climits>
#include <cmath>
#include <cstdio>

#include "device/denoise.h"
#include "device/device.h"
#include "device/memory.h"
#include "device/queue.h"

#include "integrator/pass_accessor_gpu.h"

#include "session/buffers.h"

#include "util/log.h"

CCL_NAMESPACE_BEGIN

DenoiserGPU::DenoiserGPU(Device *denoiser_device, const DenoiseParams &params)
    : Denoiser(denoiser_device, params)
{
  denoiser_queue_ = denoiser_device->gpu_queue_create();
  DCHECK(denoiser_queue_);
}

DenoiserGPU::~DenoiserGPU()  // NOLINT
{
  /* Explicit implementation, to allow forward declaration of Device in the header. */
}

size_t DenoiserGPU::photon_device_memory(const BufferParams &params, const bool on_host)
{
  const size_t num_pixels = size_t(max(params.width, 0)) * size_t(max(params.height, 0));
  /* Light Bender (D63), M3.5.QSP: the OptiX input clamp's excess (DenoiseContext::clamp_excess),
   * 12 B/px on the denoiser's device whether the buffer is there or copied to it (M3.5.QSPF: a
   * tiled render's full-frame denoise from disk allocates it too). Only the photon pass calls
   * this, so the photon pass renders. One buffer serves Combined and the shadow catcher's matte. */
  const size_t clamp_excess_bytes = (params_.type == DENOISER_OPTIX &&
                                     params_.upscale_factor == 1.0f) ?
                                        num_pixels * 3 * sizeof(float) :
                                        0;
  /* Light Bender (D63), M3.11.T1: the direct caustic held out (DenoiseContext::photon_direct),
   * 12 B/px wherever the buffer has the direct pass and the denoiser can hold it out (counted
   * also when the pass is there for another reason). */
  const size_t photon_direct_bytes = ((params_.type == DENOISER_OPTIX ||
                                       params_.type == DENOISER_OPENIMAGEDENOISE) &&
                                      params_.upscale_factor == 1.0f &&
                                      params.get_pass_offset(PASS_CAUSTICS_DIRECT) !=
                                          PASS_UNUSED) ?
                                         num_pixels * 3 * sizeof(float) :
                                         0;
  if (on_host) {
    /* The buffer's copy on the denoiser's device, which the denoise then modifies in place. */
    return num_pixels * size_t(max(params.pass_stride, 0)) * sizeof(float) + clamp_excess_bytes +
           photon_direct_bytes;
  }
  /* The guiding passes as DenoiseContext gathers them: albedo, normal and the motion flow. */
  size_t floats = 0;
  if (params_.passes & DENOISER_PASS_ALBEDO) {
    floats += 3;
  }
  if (params_.passes & DENOISER_PASS_NORMAL) {
    floats += 3;
  }
  if (params.get_pass_offset(PASS_MOTION) != PASS_UNUSED) {
    floats += 2;
  }
  return num_pixels * floats * sizeof(float) + clamp_excess_bytes + photon_direct_bytes;
}

bool DenoiserGPU::denoise_buffer(const BufferParams &buffer_params,
                                 const BufferParams &denoised_buffer_params,
                                 RenderBuffers *render_buffers,
                                 const int num_samples,
                                 const bool allow_inplace_modification,
                                 const float2 pixel_jitter)
{
  Device *denoiser_device = get_denoiser_device();
  if (!denoiser_device) {
    return false;
  }

  RenderBuffers local_render_buffers(denoiser_device);
  bool local_buffer_used = false;

  if (denoiser_device == render_buffers->buffer.device) {
    /* The device can access an existing buffer pointer. */
    local_buffer_used = false;
  }
  else {
    LOG_DEBUG << "Creating temporary buffer on denoiser device.";

    /* Create buffer which is available by the device used by denoiser. */

    /* TODO(sergey): Optimize data transfers. For example, only copy denoising related passes,
     * ignoring other light ad data passes. */

    local_buffer_used = true;

    render_buffers->copy_from_device();

    local_render_buffers.reset(denoised_buffer_params);

    /* NOTE: The local buffer is allocated for an exact size of the effective render size, while
     * the input render buffer is allocated for the lowest resolution divider possible. So it is
     * important to only copy actually needed part of the input buffer. */
    memcpy(local_render_buffers.buffer.data(),
           render_buffers->buffer.data(),
           sizeof(float) * local_render_buffers.buffer.size());

    denoiser_queue_->copy_to_device(local_render_buffers.buffer);
  }

  {
    DenoiseContext context(denoiser_device,
                           params_,
                           buffer_params,
                           denoised_buffer_params,
                           local_buffer_used ? &local_render_buffers : render_buffers,
                           num_samples,
                           local_buffer_used || allow_inplace_modification,
                           pixel_jitter);

    if (!denoise_ensure(context)) {
      return false;
    }

    if (!denoise_filter_guiding_preprocess(context)) {
      LOG_ERROR << "Error preprocessing guiding passes.";
      return false;
    }

    /* Passes which will use real albedo when it is available. */
    if (!denoise_pass(context, PASS_COMBINED)) {
      return false;
    }
    if (!denoise_pass(context, PASS_SHADOW_CATCHER_MATTE)) {
      return false;
    }

    /* Passes which do not need albedo and hence if real is present it needs to become fake. */
    if (!denoise_pass(context, PASS_SHADOW_CATCHER)) {
      return false;
    }
  }

  if (local_buffer_used) {
    local_render_buffers.copy_from_device();

    render_buffers_host_copy_denoised(render_buffers,
                                      denoised_buffer_params,
                                      &local_render_buffers,
                                      local_render_buffers.params);

    render_buffers->copy_to_device();
  }

  return true;
}

bool DenoiserGPU::denoise_ensure(DenoiseContext &context)
{
  if (!denoise_create_if_needed(context)) {
    LOG_ERROR << "GPU denoiser creation has failed.";
    return false;
  }

  if (!denoise_configure_if_needed(context)) {
    LOG_ERROR << "GPU denoiser configuration has failed.";
    return false;
  }

  return true;
}

bool DenoiserGPU::denoise_filter_guiding_preprocess(DenoiseContext &context)
{
  const BufferParams &buffer_params = context.buffer_params;

  /* Delay the allocation of the guiding buffer to first use, in case it's not actually needed
   * (e.g. with the DLSS denoiser, which overrides this implementation). */
  if (context.use_guiding_passes && !context.guiding_params.device_pointer) {
    context.guiding_buffer.alloc_to_device(buffer_params.width * buffer_params.height *
                                           context.guiding_params.pass_stride);
    context.guiding_params.device_pointer = context.guiding_buffer.device_pointer;
  }

  const int work_size = buffer_params.width * buffer_params.height;

  const DeviceKernelArguments args(&context.guiding_params.device_pointer,
                                   &context.guiding_params.pass_stride,
                                   &context.guiding_params.pass_albedo,
                                   &context.guiding_params.pass_normal,
                                   &context.guiding_params.pass_flow,
                                   &context.render_buffers->buffer.device_pointer,
                                   &buffer_params.offset,
                                   &buffer_params.stride,
                                   &buffer_params.pass_stride,
                                   &context.pass_sample_count,
                                   &context.pass_denoising_albedo,
                                   &context.pass_denoising_normal,
                                   &context.pass_motion,
                                   &buffer_params.full_x,
                                   &buffer_params.full_y,
                                   &buffer_params.width,
                                   &buffer_params.height,
                                   &context.num_samples);

  return denoiser_queue_->enqueue(DEVICE_KERNEL_FILTER_GUIDING_PREPROCESS, work_size, args) &&
         denoise_filter_guiding_flip_y(context);
}

DenoiserGPU::DenoiseContext::DenoiseContext(Device *device,
                                            const DenoiseParams &params,
                                            const BufferParams &buffer_params,
                                            const BufferParams &denoised_buffer_params,
                                            RenderBuffers *render_buffers,
                                            const int num_samples,
                                            const bool allow_inplace_modification,
                                            const float2 pixel_jitter)
    : denoise_params(params),
      render_buffers(render_buffers),
      buffer_params(buffer_params),
      denoised_buffer_params(denoised_buffer_params),
      guiding_buffer(device, "denoiser guiding passes buffer", true),
      use_guiding_passes(params.passes != DENOISER_PASS_NONE),
      num_samples(num_samples),
      pixel_jitter(pixel_jitter),
      /* Light Bender (D63), M3.5.QSP: denoise_keeps_clamped_color(). */
      clamp_excess(device, "denoiser clamp excess", true),
      /* Light Bender (D63), M3.11.T1: denoise_holds_direct(). */
      photon_direct(device, "denoiser photon direct", true)
{
  pass_motion = buffer_params.get_pass_offset(PASS_MOTION);
  pass_sample_count = buffer_params.get_pass_offset(PASS_SAMPLE_COUNT);

  if (params.passes & DENOISER_PASS_ALBEDO) {
    pass_denoising_albedo = buffer_params.get_pass_offset(PASS_DENOISING_ALBEDO);
  }
  if (params.passes & DENOISER_PASS_NORMAL) {
    pass_denoising_normal = buffer_params.get_pass_offset(PASS_DENOISING_NORMAL);
  }

  if (params.temporally_stable) {
    prev_output.device_pointer = render_buffers->buffer.device_pointer;

    prev_output.offset = buffer_params.get_pass_offset(PASS_DENOISING_PREVIOUS);

    prev_output.stride = buffer_params.stride;
    prev_output.pass_stride = buffer_params.pass_stride;
  }

  if (use_guiding_passes) {
    if (allow_inplace_modification) {
      guiding_params.device_pointer = render_buffers->buffer.device_pointer;

      guiding_params.pass_albedo = pass_denoising_albedo;
      guiding_params.pass_normal = pass_denoising_normal;
      guiding_params.pass_flow = pass_motion;

      guiding_params.stride = buffer_params.stride;
      guiding_params.pass_stride = buffer_params.pass_stride;
    }
    else {
      guiding_params.pass_stride = 0;
      if (params.passes & DENOISER_PASS_ALBEDO) {
        guiding_params.pass_albedo = guiding_params.pass_stride;
        guiding_params.pass_stride += 3;
      }
      if (params.passes & DENOISER_PASS_NORMAL) {
        guiding_params.pass_normal = guiding_params.pass_stride;
        guiding_params.pass_stride += 3;
      }
      if (pass_motion != PASS_UNUSED) {
        guiding_params.pass_flow = guiding_params.pass_stride;
        guiding_params.pass_stride += 2;
      }

      guiding_params.stride = buffer_params.width;
    }
  }
}

bool DenoiserGPU::denoise_filter_color_postprocess(const DenoiseContext &context,
                                                   const DenoisePass &pass)
{
  if (!denoise_filter_color_flip_y(context, context.denoised_buffer_params, pass)) {
    return false;
  }

  const BufferParams &buffer_params = context.denoised_buffer_params;

  const int work_size = buffer_params.width * buffer_params.height;

  /* Light Bender (D63), M3.5.QSP: the color above the input clamp, added back (null: stock). The
   * preprocess stored it in the row order the denoiser got (denoise_flips_rows()). */
  const device_ptr d_clamp_excess = denoise_keeps_clamped_color(context, pass) ?
                                        context.clamp_excess.device_pointer :
                                        device_ptr(0);
  const int clamp_excess_flip_y = denoise_flips_rows(context) ? 1 : 0;
  /* Light Bender (D63), M3.11.T1: the direct caustic held out, added back (null: stock, or
   * CYCLES_PHOTON_DENOISE_DIRECT_ADDBACK=0). */
  const device_ptr d_photon_direct = (denoise_holds_direct(context, pass) &&
                                      photon_denoise_direct_addback()) ?
                                         context.photon_direct.device_pointer :
                                         device_ptr(0);

  const DeviceKernelArguments args(&context.render_buffers->buffer.device_pointer,
                                   &buffer_params.full_x,
                                   &buffer_params.full_y,
                                   &buffer_params.width,
                                   &buffer_params.height,
                                   &buffer_params.offset,
                                   &buffer_params.stride,
                                   &buffer_params.pass_stride,
                                   &context.num_samples,
                                   &pass.noisy_offset,
                                   &pass.denoised_offset,
                                   &context.pass_sample_count,
                                   &pass.num_components,
                                   &params_.upscale_factor,
                                   /* Light Bender (D63), M3.5.QSP: the add-back's arguments. */
                                   &d_clamp_excess,
                                   &clamp_excess_flip_y,
                                   /* Light Bender (D63), M3.11.T1: the direct add-back. */
                                   &d_photon_direct);

  return denoiser_queue_->enqueue(DEVICE_KERNEL_FILTER_COLOR_POSTPROCESS, work_size, args);
}

/* Light Bender (D63), M3.6.VF: the debug variable CYCLES_PHOTON_DENOISE_ADDBACK, read once:
 * exactly "0" turns the add-back off, so a photon render's OptiX denoise gets stock's clamp (the
 * suite's dnoptix stage renders its exact check's reference so, with the same binary); unset or
 * any other value: on. Read only while the photon pass renders (photon_caustics_active_ comes
 * first). */
static bool photon_denoise_addback_enabled()
{
  static const bool enabled = []() {
    const char *value = getenv("CYCLES_PHOTON_DENOISE_ADDBACK");
    const bool off = value != nullptr && value[0] == '0' && value[1] == '\0';
    if (off) {
      LOG_INFO << "Caustic photons: CYCLES_PHOTON_DENOISE_ADDBACK=0, the OptiX denoiser keeps "
                  "stock's input clamp (no add-back)";
    }
    return !off;
  }();
  return enabled;
}

/* Light Bender (D63), M3.11.T1: Denoiser's debug switches for the holdout (denoiser.h). */
bool Denoiser::photon_denoise_identity()
{
  static const bool on = []() {
    const char *value = getenv("CYCLES_PHOTON_DENOISE_IDENTITY");
    const bool on = value != nullptr && value[0] == '1' && value[1] == '\0';
    if (on) {
      LOG_INFO << "Caustic photons: CYCLES_PHOTON_DENOISE_IDENTITY=1, the denoisers skip their own "
                  "call while photons render (the steps around it kept)";
    }
    return on;
  }();
  return on;
}

bool Denoiser::photon_denoise_direct_addback()
{
  static const bool enabled = []() {
    const char *value = getenv("CYCLES_PHOTON_DENOISE_DIRECT_ADDBACK");
    const bool off = value != nullptr && value[0] == '0' && value[1] == '\0';
    if (off) {
      LOG_INFO << "Caustic photons: CYCLES_PHOTON_DENOISE_DIRECT_ADDBACK=0, the held-out direct "
                  "caustic is not added back";
    }
    return !off;
  }();
  return enabled;
}

int Denoiser::photon_denoise_lock()
{
  static const int lock = []() {
    const char *value = getenv("CYCLES_PHOTON_DENOISE_LOCK");
    if (value == nullptr || value[0] == '\0') {
      return 1;
    }
    /* Only 0, 1 and 2 have a meaning: any other value ("on", a typo) keeps the default rather
     * than turning the lock off. */
    if (!((value[0] == '0' || value[0] == '1' || value[0] == '2') && value[1] == '\0')) {
      LOG_WARNING << "Caustic photons: CYCLES_PHOTON_DENOISE_LOCK=" << value
                  << " is not 0, 1 or 2, the exposure lock keeps its default (1)";
      return 1;
    }
    const int lock = value[0] - '0';
    if (lock != 1) {
      LOG_INFO << "Caustic photons: CYCLES_PHOTON_DENOISE_LOCK=" << lock
               << (lock == 0 ? ", the holdout's exposure lock off" :
                               ", the exposure lock also with Denoise Direct Caustics on");
    }
    return lock;
  }();
  return lock;
}

/* Light Bender (D63), M3.11.T1: OpenImageDenoise 2.5's autoexposure (core/autoexposure.h,
 * cpu_autoexposure.cpp): the image in bins of at most 16 x 16 pixels, each bin's mean luminance
 * (0.212671, 0.715160, 0.072169) of the color with NaN as 0 and negatives as 0, then
 * 0.18 / 2^(mean log2) over the bins above 1e-8 (1 when none). OIDN sums the bins' logs in a
 * parallel reduction whose order is not fixed; this sums them in double, so the value matches
 * OIDN's to rounding, not always bit for bit. */
float Denoiser::photon_oidn_autoexposure(const float *rgb,
                                         const int64_t pixel_stride,
                                         const int64_t row_stride,
                                         const int width,
                                         const int height)
{
  constexpr int max_bin_size = 16;
  const int num_bins_h = (height + max_bin_size - 1) / max_bin_size;
  const int num_bins_w = (width + max_bin_size - 1) / max_bin_size;
  double log_sum = 0.0;
  int num_bins = 0;
  for (int i = 0; i < num_bins_h; i++) {
    const int begin_h = int(int64_t(i) * height / num_bins_h);
    const int end_h = int(int64_t(i + 1) * height / num_bins_h);
    for (int j = 0; j < num_bins_w; j++) {
      const int begin_w = int(int64_t(j) * width / num_bins_w);
      const int end_w = int(int64_t(j + 1) * width / num_bins_w);
      float L = 0.0f;
      for (int h = begin_h; h < end_h; h++) {
        const float *row = rgb + h * row_stride;
        for (int w = begin_w; w < end_w; w++) {
          const float *pixel = row + w * pixel_stride;
          float c[3];
          for (int k = 0; k < 3; k++) {
            const float v = std::isnan(pixel[k]) ? 0.0f : pixel[k];
            c[k] = std::min(std::max(v, 0.0f), FLT_MAX);
          }
          L += 0.212671f * c[0] + 0.715160f * c[1] + 0.072169f * c[2];
        }
      }
      L /= float((end_h - begin_h) * (end_w - begin_w));
      if (L > 1e-8f) {
        log_sum += std::log2(double(L));
        num_bins++;
      }
    }
  }
  float scale = (num_bins > 0) ? 0.18f / std::exp2(float(log_sum / num_bins)) : 1.0f;

  /* CYCLES_PHOTON_DENOISE_LOCK_ULPS=k (test only, read once): the value moved by k float steps
   * and logged, to find how far OIDN's own value on a device (its own reduction order) lies
   * from this one: the k whose denoise equals OIDN's own bit for bit. */
  static const int lock_ulps = []() {
    const char *value = getenv("CYCLES_PHOTON_DENOISE_LOCK_ULPS");
    return (value != nullptr && value[0] != '\0') ? atoi(value) : INT_MIN;
  }();
  if (lock_ulps != INT_MIN) {
    const float computed = scale;
    for (int i = 0; i < std::abs(lock_ulps); i++) {
      scale = std::nextafter(scale, lock_ulps > 0 ? FLT_MAX : 0.0f);
    }
    char text[96];
    snprintf(text, sizeof(text), "%.9g, moved by %d steps to %.9g", computed, lock_ulps, scale);
    LOG_INFO << "Caustic photons: CYCLES_PHOTON_DENOISE_LOCK_ULPS, OIDN's exposure lock " << text;
  }
  return scale;
}

/* Light Bender (D63), M3.5.QSP, M3.5.QSPF, M3.5.QSPF-B, M3.6.VF: true only when all of these hold:
 * - the caustic photon pass rendered the buffer (photon_caustics_active_, set before each
 *   denoise_buffer(): photons on, one device, the photon kernels present, the pass not skipped
 *   for want of a sharp lobe). PathTrace::denoise() reads PathTrace::photon_caustics_active();
 *   a tiled render's full frame, denoised from disk after every view layer has rendered, reads
 *   the state its file recorded when its own layer rendered (TileManager::
 *   set_photon_caustics_active());
 * - the OptiX denoiser (the only one whose preprocess clamps its input);
 * - no upscaling (the postprocess's pixel_scale is per pixel only then);
 * - the pass is Combined, or the shadow catcher's matte, which a scene with a shadow catcher
 *   shows as Combined (BufferParams::get_actual_display_pass(); the approximate shadow catcher
 *   builds on the denoised matte too);
 * - the noisy and denoised buffers have the same width and height (the excess is indexed by
 *   the pixel in both);
 * - CYCLES_PHOTON_DENOISE_ADDBACK is not "0" (photon_denoise_addback_enabled()).
 * Otherwise stock's clamp stays: Denoise Animation (its own Denoiser, where the flag is never
 * set), OptiX upscaling, a view layer whose photon pass is skipped (tiled or not), other
 * denoisers.
 * Combined and the matte share DenoiseContext::clamp_excess: denoise_pass() runs them one after
 * another on one queue and synchronizes at its end, and each pass's preprocess writes every
 * pixel's excess before its own postprocess reads it. */
bool DenoiserGPU::denoise_keeps_clamped_color(const DenoiseContext &context,
                                              const DenoisePass &pass) const
{
  return photon_caustics_active_ && photon_denoise_addback_enabled() &&
         context.denoise_params.type == DENOISER_OPTIX &&
         context.denoise_params.upscale_factor == 1.0f &&
         (pass.type == PASS_COMBINED || pass.type == PASS_SHADOW_CATCHER_MATTE) &&
         context.buffer_params.width == context.denoised_buffer_params.width &&
         context.buffer_params.height == context.denoised_buffer_params.height;
}

/* Light Bender (D63), M3.5.QSPF: the stock condition of both flips (filter_color_flip_y and the
 * guiding flip), in one place so the add-back of the clamped color reads the same answer. */
bool DenoiserGPU::denoise_flips_rows(const DenoiseContext &context)
{
  return context.denoise_params.type == DENOISER_OPTIX &&
         !context.denoise_params.temporally_stable;
}

/* Light Bender (D63), M3.11.T1: the holdout's conditions, SC6's (denoise_keeps_clamped_color())
 * with OpenImageDenoise too: photon_hold_direct_ (Denoise Direct Caustics off, set beside
 * photon_caustics_active_ and from the same sources), the photon pass rendered the buffer, OptiX
 * or OpenImageDenoise, no upscaling, Combined or the matte (with a shadow catcher the kernels
 * write the direct pass only on matte paths, so it is part of both), equal sizes, and the buffer
 * has the direct pass. */
bool DenoiserGPU::denoise_holds_direct(const DenoiseContext &context,
                                       const DenoisePass &pass) const
{
  return photon_caustics_active_ && photon_hold_direct_ &&
         (context.denoise_params.type == DENOISER_OPTIX ||
          context.denoise_params.type == DENOISER_OPENIMAGEDENOISE) &&
         context.denoise_params.upscale_factor == 1.0f &&
         (pass.type == PASS_COMBINED || pass.type == PASS_SHADOW_CATCHER_MATTE) &&
         context.buffer_params.width == context.denoised_buffer_params.width &&
         context.buffer_params.height == context.denoised_buffer_params.height &&
         context.buffer_params.get_pass_offset(PASS_CAUSTICS_DIRECT) != PASS_UNUSED;
}

/* Light Bender (D63), M3.11.T1: the exposure lock acts with the holdout (unless
 * CYCLES_PHOTON_DENOISE_LOCK=0), and with CYCLES_PHOTON_DENOISE_LOCK=2 on every Combined and matte
 * denoise the holdout could act on while photons render (the lock's proof: the full input with
 * the explicit exposure against the denoiser's own). */
bool DenoiserGPU::denoise_locks_exposure(const DenoiseContext &context,
                                         const DenoisePass &pass,
                                         const bool hold) const
{
  if (!photon_caustics_active_) {
    return false;
  }
  const int lock = photon_denoise_lock();
  if (lock == 2) {
    return (context.denoise_params.type == DENOISER_OPTIX ||
            context.denoise_params.type == DENOISER_OPENIMAGEDENOISE) &&
           context.denoise_params.upscale_factor == 1.0f &&
           (pass.type == PASS_COMBINED || pass.type == PASS_SHADOW_CATCHER_MATTE) &&
           context.buffer_params.width == context.denoised_buffer_params.width &&
           context.buffer_params.height == context.denoised_buffer_params.height;
  }
  return hold && lock != 0;
}

bool DenoiserGPU::denoise_filter_color_preprocess(const DenoiseContext &context,
                                                  const DenoisePass &pass)
{
  /* Light Bender (D63), M3.11.T1: the holdout and the exposure lock (neither: stock). */
  const bool photon_hold = denoise_holds_direct(context, pass);
  const bool photon_lock = denoise_locks_exposure(context, pass, photon_hold);
  const bool use_clamp = context.denoise_params.type == DENOISER_OPTIX;

  if (!use_clamp && !photon_hold && !photon_lock) {
    /* Pass preprocessing is used to clamp values for the OptiX denoiser.
     * Clamping is not necessary for other denoisers, so just skip this preprocess step. */
    return true;
  }

  if (!denoise_filter_color_flip_y(context, context.buffer_params, pass)) {
    return false;
  }

  const BufferParams &buffer_params = context.buffer_params;

  const int work_size = buffer_params.width * buffer_params.height;

  /* Light Bender (D63), M3.11.T1: the kernel's photon arguments (null and 0 where they don't act;
   * the clamp as stock's for OptiX, none for OpenImageDenoise). */
  const int photon_clamp = use_clamp ? 1 : 0;
  const int photon_direct_flip_y = denoise_flips_rows(context) ? 1 : 0;
  const device_ptr d_photon_null = 0;

  /* Light Bender (D63), M3.11.T1: the exposure lock, from the input as today's denoise sees it
   * (before the holdout), copied into photon_direct and handed to the denoiser's own exposure
   * rule, before the direct pass replaces the copy. */
  if (photon_lock) {
    const device_ptr d_photon_copy = context.photon_direct.device_pointer;
    const DeviceKernelArguments copy_args(&context.render_buffers->buffer.device_pointer,
                                          &buffer_params.full_x,
                                          &buffer_params.full_y,
                                          &buffer_params.width,
                                          &buffer_params.height,
                                          &buffer_params.offset,
                                          &buffer_params.stride,
                                          &buffer_params.pass_stride,
                                          &pass.denoised_offset,
                                          &d_photon_null,
                                          &d_photon_null,
                                          &photon_direct_flip_y,
                                          &d_photon_copy,
                                          &photon_clamp);
    if (!denoiser_queue_->enqueue(DEVICE_KERNEL_FILTER_COLOR_PREPROCESS, work_size, copy_args)) {
      return false;
    }
    if (!denoise_photon_exposure(context, d_photon_copy)) {
      LOG_WARNING << "Caustic photons: the denoiser's exposure lock is unavailable, the "
                     "denoiser sets its own exposure";
    }
  }
  if (photon_hold) {
    denoise_direct_read(context, pass);
  }
  else if (!use_clamp) {
    /* CYCLES_PHOTON_DENOISE_LOCK=2 on OpenImageDenoise without the holdout: its input as it is. */
    return true;
  }

  /* Light Bender (D63), M3.5.QSP: where to keep the color above the clamp (null: stock).
   * denoise_pass() allocated it. */
  const device_ptr d_clamp_excess = denoise_keeps_clamped_color(context, pass) ?
                                        context.clamp_excess.device_pointer :
                                        device_ptr(0);
  /* Light Bender (D63), M3.11.T1: the direct caustic to hold out (null: stock). */
  const device_ptr d_photon_direct = photon_hold ? context.photon_direct.device_pointer :
                                                   device_ptr(0);

  const DeviceKernelArguments args(&context.render_buffers->buffer.device_pointer,
                                   &buffer_params.full_x,
                                   &buffer_params.full_y,
                                   &buffer_params.width,
                                   &buffer_params.height,
                                   &buffer_params.offset,
                                   &buffer_params.stride,
                                   &buffer_params.pass_stride,
                                   &pass.denoised_offset,
                                   /* Light Bender (D63), M3.5.QSP: where to keep the excess. */
                                   &d_clamp_excess,
                                   /* Light Bender (D63), M3.11.T1: the holdout's arguments. */
                                   &d_photon_direct,
                                   &photon_direct_flip_y,
                                   &d_photon_null,
                                   &photon_clamp);

  if (!denoiser_queue_->enqueue(DEVICE_KERNEL_FILTER_COLOR_PREPROCESS, work_size, args)) {
    return false;
  }
  /* Light Bender (D63), M3.11.T1: OpenImageDenoise reads the buffer on its own stream once the
   * queue's work is done (stock's input is ready when PassAccessorGPU synchronizes). */
  return use_clamp || denoiser_queue_->synchronize();
}

/* Light Bender (D63), M3.11.T1: the direct caustic's pass read exactly as denoise_color_read()
 * reads the color (noisy, exposure 1, per sample, Noise Threshold's photon part by PassAccessor),
 * into the compact photon_direct, rows in the buffer's order. */
void DenoiserGPU::denoise_direct_read(const DenoiseContext &context, const DenoisePass &pass)
{
  /* Light Bender (D63), M3.11.T1F: the matte holds out its own share where the buffer has it
   * (Noise Threshold's probe test with a catcher: the matte's equal weights), else the direct
   * pass. */
  const PassType direct_type = (pass.type == PASS_SHADOW_CATCHER_MATTE &&
                                context.buffer_params.get_pass_offset(
                                    PASS_CAUSTICS_DIRECT_MATTE) != PASS_UNUSED) ?
                                   PASS_CAUSTICS_DIRECT_MATTE :
                                   PASS_CAUSTICS_DIRECT;
  PassAccessor::PassAccessInfo pass_access_info;
  pass_access_info.type = direct_type;
  pass_access_info.mode = PassMode::NOISY;
  pass_access_info.offset = context.buffer_params.get_pass_offset(direct_type);
  pass_access_info.use_approximate_shadow_catcher = false;
  pass_access_info.use_approximate_shadow_catcher_background = false;
  pass_access_info.show_active_pixels = false;

  const PassAccessorGPU pass_accessor(
      denoiser_queue_.get(), pass_access_info, 1.0f, context.num_samples);

  PassAccessor::Destination destination(pass_access_info.type, pass_access_info.mode);
  destination.d_pixels = context.photon_direct.device_pointer;
  destination.num_components = 3;
  destination.pixel_offset = 0;
  destination.pixel_stride = 3;

  BufferParams buffer_params = context.buffer_params;
  buffer_params.window_x = 0;
  buffer_params.window_y = 0;
  buffer_params.window_width = buffer_params.width;
  buffer_params.window_height = buffer_params.height;

  pass_accessor.get_render_tile_pixels(context.render_buffers, buffer_params, destination);
}

bool DenoiserGPU::denoise_filter_color_flip_y(const DenoiseContext &context,
                                              const BufferParams &buffer_params,
                                              const DenoisePass &pass)
{
  /* Light Bender (D63), M3.5.QSPF: stock's condition, read from denoise_flips_rows(). */
  if (!denoise_flips_rows(context)) {
    /* Flipping the image is used to improve result quality with the OptiX denoiser.
     * It is not necessary for other denoisers, so just skip this preprocess step. */
    return true;
  }

  const int work_size = buffer_params.width * buffer_params.height / 2;

  const DeviceKernelArguments args(&context.render_buffers->buffer.device_pointer,
                                   &buffer_params.full_x,
                                   &buffer_params.full_y,
                                   &buffer_params.width,
                                   &buffer_params.height,
                                   &buffer_params.offset,
                                   &buffer_params.stride,
                                   &buffer_params.pass_stride,
                                   &pass.denoised_offset,
                                   &pass.num_components);

  return denoiser_queue_->enqueue(DEVICE_KERNEL_FILTER_COLOR_FLIP_Y, work_size, args);
}

bool DenoiserGPU::denoise_filter_guiding_flip_y(const DenoiseContext &context)
{
  /* Light Bender (D63), M3.5.QSPF: stock's condition, read from denoise_flips_rows(). */
  if (!denoise_flips_rows(context)) {
    /* Flipping the image is used to improve result quality with the OptiX denoiser.
     * It is not necessary for other denoisers, so just skip this preprocess step. */
    return true;
  }

  const BufferParams &buffer_params = context.buffer_params;

  const int guiding_offset = 0;
  const int num_components = 3;

  const int work_size = buffer_params.width * buffer_params.height / 2;

  const int guiding_passes[] = {context.guiding_params.pass_albedo,
                                context.guiding_params.pass_normal};
  for (const int guiding_pass : guiding_passes) {
    if (guiding_pass == PASS_UNUSED) {
      continue;
    }

    const DeviceKernelArguments args(&context.guiding_params.device_pointer,
                                     &guiding_offset,
                                     &guiding_offset,
                                     &buffer_params.width,
                                     &buffer_params.height,
                                     &guiding_offset,
                                     &context.guiding_params.stride,
                                     &context.guiding_params.pass_stride,
                                     &guiding_pass,
                                     &num_components);

    if (!denoiser_queue_->enqueue(DEVICE_KERNEL_FILTER_COLOR_FLIP_Y, work_size, args)) {
      return false;
    }
  }
  return true;
}

bool DenoiserGPU::denoise_filter_guiding_set_fake_albedo(DenoiseContext &context)
{
  const BufferParams &buffer_params = context.buffer_params;

  if (context.use_guiding_passes && !context.guiding_params.device_pointer) {
    context.guiding_buffer.alloc_to_device(buffer_params.width * buffer_params.height *
                                           context.guiding_params.pass_stride);
    context.guiding_params.device_pointer = context.guiding_buffer.device_pointer;
  }

  const int work_size = buffer_params.width * buffer_params.height;

  const DeviceKernelArguments args(&context.guiding_params.device_pointer,
                                   &context.guiding_params.pass_stride,
                                   &context.guiding_params.pass_albedo,
                                   &buffer_params.width,
                                   &buffer_params.height);

  return denoiser_queue_->enqueue(DEVICE_KERNEL_FILTER_GUIDING_SET_FAKE_ALBEDO, work_size, args);
}

void DenoiserGPU::denoise_color_read(const DenoiseContext &context, const DenoisePass &pass)
{
  PassAccessor::PassAccessInfo pass_access_info;
  pass_access_info.type = pass.type;
  pass_access_info.mode = PassMode::NOISY;
  pass_access_info.offset = pass.noisy_offset;

  /* Denoiser operates on passes which are used to calculate the approximation, and is never used
   * on the approximation. The latter is not even possible because OptiX does not support
   * denoising of semi-transparent pixels. */
  pass_access_info.use_approximate_shadow_catcher = false;
  pass_access_info.use_approximate_shadow_catcher_background = false;
  pass_access_info.show_active_pixels = false;

  /* TODO(sergey): Consider adding support of actual exposure, to avoid clamping in extreme cases.
   */
  const PassAccessorGPU pass_accessor(
      denoiser_queue_.get(), pass_access_info, 1.0f, context.num_samples);

  PassAccessor::Destination destination(pass_access_info.type, pass_access_info.mode);
  destination.d_pixels = context.render_buffers->buffer.device_pointer;
  destination.num_components = pass.num_components;
  destination.pixel_offset = pass.denoised_offset;
  destination.pixel_stride = context.buffer_params.pass_stride;

  BufferParams buffer_params = context.buffer_params;
  buffer_params.window_x = 0;
  buffer_params.window_y = 0;
  buffer_params.window_width = buffer_params.width;
  buffer_params.window_height = buffer_params.height;

  pass_accessor.get_render_tile_pixels(context.render_buffers, buffer_params, destination);
}

bool DenoiserGPU::denoise_pass(DenoiseContext &context, PassType pass_type)
{
  /* Light Bender (D63), M3.11.T1: no exposure lock left over from an earlier pass. */
  denoise_photon_exposure_clear();

  const BufferParams &buffer_params = context.buffer_params;

  const DenoisePass pass(pass_type, buffer_params);

  if (pass.noisy_offset == PASS_UNUSED) {
    return true;
  }
  if (pass.denoised_offset == PASS_UNUSED) {
    LOG_DFATAL << "Missing denoised pass " << pass_type_as_string(pass_type);
    return false;
  }

  if (pass.use_denoising_albedo) {
    if (context.albedo_replaced_with_fake) {
      LOG_ERROR << "Pass which requires albedo is denoised after fake albedo has been set.";
      return false;
    }
  }
  else if (context.use_guiding_passes && !context.albedo_replaced_with_fake) {
    context.albedo_replaced_with_fake = true;
    if (!denoise_filter_guiding_set_fake_albedo(context)) {
      LOG_ERROR << "Error replacing real albedo with the fake one.";
      return false;
    }
  }

  /* Light Bender (D63), M3.5.QSP: room for the color above the OptiX input clamp (once per
   * context: the shadow catcher's matte reuses Combined's). */
  if (denoise_keeps_clamped_color(context, pass) && !context.clamp_excess.device_pointer) {
    context.clamp_excess.alloc_to_device(size_t(buffer_params.width) *
                                         size_t(buffer_params.height) * 3);
  }
  /* Light Bender (D63), M3.11.T1: room for the direct caustic held out and the exposure lock's
   * copy of the input (once per context: the matte reuses Combined's). */
  if (!context.photon_direct.device_pointer) {
    const bool photon_hold = denoise_holds_direct(context, pass);
    if (photon_hold || denoise_locks_exposure(context, pass, photon_hold)) {
      context.photon_direct.alloc_to_device(size_t(buffer_params.width) *
                                            size_t(buffer_params.height) * 3);
    }
  }

  /* Read and preprocess noisy color input pass. */
  denoise_color_read(context, pass);
  if (!denoise_filter_color_preprocess(context, pass)) {
    LOG_ERROR << "Error converting denoising passes to RGB buffer.";
    return false;
  }

  if (!denoise_run(context, pass)) {
    LOG_ERROR << "Error running denoiser.";
    return false;
  }

  /* Store result in the combined pass of the render buffer.
   *
   * This will scale the denoiser result up to match the number of, possibly per-pixel, samples. */
  if (!denoise_filter_color_postprocess(context, pass)) {
    LOG_ERROR << "Error copying denoiser result to the denoised pass.";
    return false;
  }

  return denoiser_queue_->synchronize();
}

CCL_NAMESPACE_END
