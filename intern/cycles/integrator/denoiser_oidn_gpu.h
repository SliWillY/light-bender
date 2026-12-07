/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#if defined(WITH_OPENIMAGEDENOISE)

#  include "integrator/denoiser_gpu.h"
#  include "integrator/denoiser_oidn_base.h"
#  include "util/openimagedenoise.h"  // IWYU pragma: keep

CCL_NAMESPACE_BEGIN

/* Implementation of a GPU denoiser which uses OpenImageDenoise library. */
class OIDNDenoiserGPU : public DenoiserGPU {
 public:
  class State;

  OIDNDenoiserGPU(Device *denoiser_device, const DenoiseParams &params);

  static bool is_device_supported(const DeviceInfo &device);

  /* Light Bender: photon caustics. */
  /* Caustic photon pass: DenoiserGPU's, and the scratch memory the filters may take (their
   * maxMemoryMB, max_mem_; the color, output and guides are the render buffer's own). */
  size_t photon_device_memory(const BufferParams &params, bool on_host) override
  {
    return DenoiserGPU::photon_device_memory(params, on_host) + (size_t(max_mem_) << 20);
  }

 protected:
  enum class ExecMode {
    SYNC,
    ASYNC,
  };

  /* Create OIDN denoiser descriptor if needed.
   * Will do nothing if the current OIDN descriptor is usable for the given parameters.
   * If the OIDN denoiser descriptor did re-allocate here it is left unconfigured. */
  bool denoise_create_if_needed(DenoiseContext &context) override;

  /* Configure existing OIDN denoiser descriptor for the use for the given task. */
  bool denoise_configure_if_needed(DenoiseContext &context) override;

  /* Run configured denoiser. */
  bool denoise_run(const DenoiseContext &context, const DenoisePass &pass) override;

  /* Light Bender (D63), M3.11.T1: the exposure lock: OpenImageDenoise's autoexposure of the input
   * at d_rgb (Denoiser::photon_oidn_autoexposure() on a host copy) into photon_input_scale_,
   * which the next denoise_run() sets as the filter's inputScale (NaN in stock: OIDN's own). */
  bool denoise_photon_exposure(const DenoiseContext &context, device_ptr d_rgb) override;
  void denoise_photon_exposure_clear() override
  {
    photon_input_scale_ = NAN;
  }
  float photon_input_scale_ = NAN;

  bool commit_and_execute_filter(OIDNFilter filter, ExecMode mode = ExecMode::SYNC);

  void set_filter_pass(OIDNFilter filter,
                       const char *name,
                       device_ptr ptr,
                       const int format,
                       const int width,
                       const int height,
                       const size_t offset_in_bytes,
                       const size_t pixel_stride_in_bytes,
                       size_t row_stride_in_bytes);

  OIDNDenoiserBase base_;

  /* Filter memory usage limit if we ran out of memory with OIDN's default limit. */
  int max_mem_ = 768;
};

CCL_NAMESPACE_END

#endif
