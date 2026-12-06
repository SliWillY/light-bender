/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "integrator/denoiser_gpu.h"

#include <algorithm> /* Light Bender (D63), M3.11.T1: photon_oidn_autoexposure(). */
#include <cfloat>
#include <cmath>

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
  if (on_host) {
    /* The buffer's copy on the denoiser's device, which the denoise then modifies in place. */
    return num_pixels * size_t(max(params.pass_stride, 0)) * sizeof(float) + clamp_excess_bytes;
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
  return num_pixels * floats * sizeof(float) + clamp_excess_bytes;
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
      clamp_excess(device, "denoiser clamp excess", true)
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
                                   &clamp_excess_flip_y);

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
    const int lock = (value != nullptr && value[0] != '\0') ? atoi(value) : 1;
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
  return (num_bins > 0) ? 0.18f / std::exp2(float(log_sum / num_bins)) : 1.0f;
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

bool DenoiserGPU::denoise_filter_color_preprocess(const DenoiseContext &context,
                                                  const DenoisePass &pass)
{
  if (context.denoise_params.type != DENOISER_OPTIX) {
    /* Pass preprocessing is used to clamp values for the OptiX denoiser.
     * Clamping is not necessary for other denoisers, so just skip this preprocess step. */
    return true;
  }

  if (!denoise_filter_color_flip_y(context, context.buffer_params, pass)) {
    return false;
  }

  const BufferParams &buffer_params = context.buffer_params;

  const int work_size = buffer_params.width * buffer_params.height;

  /* Light Bender (D63), M3.5.QSP: where to keep the color above the clamp (null: stock).
   * denoise_pass() allocated it. */
  const device_ptr d_clamp_excess = denoise_keeps_clamped_color(context, pass) ?
                                        context.clamp_excess.device_pointer :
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
                                   &d_clamp_excess);

  return denoiser_queue_->enqueue(DEVICE_KERNEL_FILTER_COLOR_PREPROCESS, work_size, args);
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
