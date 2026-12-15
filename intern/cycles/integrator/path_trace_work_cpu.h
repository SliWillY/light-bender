/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include "kernel/device/cpu/globals.h"
#include "kernel/integrator/state.h"

#include "device/queue.h"

#include "integrator/path_trace_work.h"

#include "util/vector.h"

CCL_NAMESPACE_BEGIN

struct KernelWorkTile;
struct ThreadKernelGlobalsCPU;
struct IntegratorStateCPU;

class CPUKernels;

/* Implementation of PathTraceWork which schedules work on to queues pixel-by-pixel,
 * for CPU devices.
 *
 * NOTE: For the CPU rendering there are assumptions about TBB arena size and number of concurrent
 * queues on the render device which makes this work be only usable on CPU. */
class PathTraceWorkCPU : public PathTraceWork {
 public:
  PathTraceWorkCPU(Device *device,
                   Film *film,
                   DeviceScene *device_scene,
                   const bool *cancel_requested_flag);

  void init_execution() override;
  void deinit_execution() override;

  void render_samples(RenderStatistics &statistics,
                      const int start_sample,
                      const int samples_num,
                      const int sample_offset) override;

  void copy_to_display(PathTraceDisplay *display,
                       PassMode pass_mode,
                       const int num_samples) override;
  void destroy_gpu_resources(PathTraceDisplay *display) override;

  bool copy_render_buffers_from_device() override;
  bool copy_render_buffers_to_device() override;
  bool zero_render_buffers() override;

  int adaptive_sampling_converge_filter_count_active(const float threshold, bool reset) override;
  void cryptomatte_postproces() override;
  void denoise_volume_guiding_buffers() override;

#if defined(WITH_PATH_GUIDING)
  /* Initializes the per-thread guiding kernel data. The function sets the pointers to the
   * global guiding field and the sample data storage as well es initializes the per-thread
   * guided sampling distributions (e.g., SurfaceSamplingDistribution and
   * VolumeSamplingDistribution). */
  void guiding_init_kernel_globals(void *guiding_field,
                                   void *sample_data_storage,
                                   const bool train) override;

  /* Pushes the collected training data/samples of a path to the global sample storage.
   * This function is called at the end of a random walk/path generation. */
  void guiding_push_sample_data_to_global_storage(ThreadKernelGlobalsCPU *kg,
                                                  IntegratorStateCPU *state,
                                                  ccl_global float *ccl_restrict render_buffer);
#endif

  bool supports_photon_caustics() const override
  {
    return true;
  }
  int trace_photons(const KernelPhotonEmit &emit,
                    const int num_paths,
                    size_t max_photons,
                    vector<KernelPhoton> &photons,
                    vector<uint> *guide_words,
                    int &r_paths_kept) override;
  /* Light Bender (D63), M3.13.T3-D: the one-class split (integrator/photon_split.h). */
  bool supports_photon_split() const override
  {
    return true;
  }
  int trace_photons_split(const KernelPhotonEmit &emit,
                          const int num_paths,
                          size_t max_photons,
                          vector<KernelPhoton> &photons,
                          vector<uint> *guide_words,
                          int &r_paths_kept,
                          const PhotonSplitSettings &settings,
                          PhotonSplitPassLog &log) override;
  void set_photon_map(const KernelPhotonMap *map) override;
  float photon_custom_camera_angle(const KernelCamera *cam) override;
  bool photon_begin_caustic_pixels(bool clear, int mark_last_pass) override;
  void photon_set_caustic_marking(bool mark) override;
  bool photon_count_caustic_pixels(uint64_t &r_marked) override;

 protected:
  /* The caustic pixels' marks (ThreadKernelGlobalsCPU::photon_caustic_pixels), one per pixel of the
   * render buffer. */
  vector<uchar> photon_caustic_pixels_;

  /* Core path tracing routine. Renders given work time on the given queue. */
  void render_samples_full_pipeline(ThreadKernelGlobalsCPU *kernel_globals,
                                    const KernelWorkTile &work_tile,
                                    const int samples_num);

  /* CPU kernels. */
  /* Light Bender (decision D94 A): the kernel exists twice, with the caustic photon pass and
   * without it (kernel/photon_caustics_features.h); kernels() is the copy for the scene as it is
   * on the device now. The functions below that call kernels read it once, into a local
   * `kernels_`. */
  const CPUKernels &kernels_photon_;
  const CPUKernels &kernels_photon_free_;
  /* Light Bender (D63), M3.11.T1: the copy with the direct caustic's classes. */
  const CPUKernels &kernels_photon_classes_;
  /* Light Bender (D63), M3.13.T3-D: the copy with the one-class split, whose photon trace alone
   * runs (trace_photons_split()). */
  const CPUKernels &kernels_photon_split_;
  const CPUKernels &kernels() const;

  /* Pointer to device-owned kernel globals which is suitable for concurrent access from multiple
   * threads. This allows dynamic updates to image_info when textures are loaded on demand. */
  vector<ThreadKernelGlobalsCPU> *kernel_thread_globals_ = nullptr;
};

CCL_NAMESPACE_END
