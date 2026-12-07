/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#ifdef WITH_OPTIX

#  include "integrator/denoiser_gpu.h"

#  include "device/optix/util.h"

CCL_NAMESPACE_BEGIN

/* Implementation of denoising API which uses the OptiX denoiser. */
class OptiXDenoiser : public DenoiserGPU {
 public:
  OptiXDenoiser(Device *denoiser_device, const DenoiseParams &params);
  ~OptiXDenoiser();

  virtual bool denoise_buffer(const BufferParams &buffer_params,
                              const BufferParams &denoised_buffer_params,
                              RenderBuffers *render_buffers,
                              int num_samples,
                              bool allow_inplace_modification,
                              float2 pixel_jitter) override;

  static bool is_device_supported(const DeviceInfo &device);

  /* Light Bender: Caustic photon pass: DenoiserGPU's, and the state and scratch memory that
   * optixDenoiserComputeMemoryResources() gives for the tile denoise_configure_if_needed() would
   * set up, from a temporary denoiser handle of the parameters' model and guides (the size is kept
   * for the next calls with the same tile and passes). */
  size_t photon_device_memory(const BufferParams &params, bool on_host) override;

 private:
  /* The last photon_device_memory() estimate of the OptiX state and scratch, and what for. */
  size_t photon_optix_bytes_ = 0;
  int2 photon_tile_ = make_int2(0, 0);
  int photon_passes_ = -1;
  bool photon_upscale_ = false;

  /* Set fake albedo pixels in the albedo guiding pass storage.
   * After this point only passes which do not need albedo for denoising can be processed. */
  bool denoise_filter_guiding_set_fake_albedo(const DenoiseContext &context);

  /* Create OptiX denoiser descriptor if needed.
   * Will do nothing if the current OptiX descriptor is usable for the given parameters.
   * If the OptiX denoiser descriptor did re-allocate here it is left unconfigured. */
  virtual bool denoise_create_if_needed(DenoiseContext &context) override;

  /* Configure existing OptiX denoiser descriptor for the use for the given task. */
  virtual bool denoise_configure_if_needed(DenoiseContext &context) override;

  /* Run configured denoiser. */
  virtual bool denoise_run(const DenoiseContext &context, const DenoisePass &pass) override;

  /* Light Bender (D63), M3.11.T1: the exposure lock: optixDenoiserComputeIntensity() and
   * optixDenoiserComputeAverageColor() of the given input into photon_exposure_, which the next
   * denoise_run() hands to OptiX as hdrIntensity and hdrAverageColor (OptiX computes both from
   * its input when they are null, as in stock). */
  bool denoise_photon_exposure(const DenoiseContext &context, device_ptr d_rgb) override;
  void denoise_photon_exposure_clear() override
  {
    photon_exposure_set_ = false;
  }

  OptixDenoiser optix_denoiser_ = nullptr;

  /* Configuration size, as provided to `optixDenoiserSetup`.
   * If the `optixDenoiserSetup()` was never used on the current `optix_denoiser` the
   * `is_configured` will be false. */
  bool is_configured_ = false;
  int2 configured_size_ = make_int2(0, 0);

  /* OptiX denoiser state and scratch buffers, stored in a single memory buffer.
   * The memory layout goes as following: [denoiser state][scratch buffer]. */
  device_only_memory<unsigned char> state_;
  OptixDenoiserSizes sizes_ = {};

  bool use_pass_albedo_ = false;
  bool use_pass_normal_ = false;
  bool use_pass_motion_ = false;
  bool use_upscale_model_ = false;

  /* Light Bender (D63), M3.11.T1: denoise_photon_exposure()'s result: [0] the intensity, [1..3]
   * the average log color, then scratch when the state's is too small. */
  device_only_memory<float> photon_exposure_;
  /* Whether photon_exposure_ holds the lock for the next denoise_run() (reset there and at the
   * start of each pass's denoise). */
  bool photon_exposure_set_ = false;
};

CCL_NAMESPACE_END

#endif
