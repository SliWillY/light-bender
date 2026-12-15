/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include "integrator/pass_accessor.h"
/* Light Bender: photon caustics. */
#include "integrator/photon_caustics.h"
#include "kernel/integrator/photon_caustics_types.h"
#include "scene/pass.h"
#include "session/buffers.h"
#include "util/unique_ptr.h"
#include "util/vector.h"

CCL_NAMESPACE_BEGIN

class BufferParams;
class Device;
class DeviceScene;
class Film;
class PathTraceDisplay;
class RenderBuffers;
/* Light Bender: photon caustics. */
struct PhotonCancelCheck;
/* Light Bender (D63), M3.13.T3-D: the one-class split (integrator/photon_split.h). */
struct PhotonSplitSettings;
struct PhotonSplitPassLog;

class PathTraceWork {
 public:
  struct RenderStatistics {
    float occupancy = 1.0f;
  };

  /* Create path trace work which fits best the device.
   *
   * The cancel request flag is used for a cheap check whether cancel is to be performed as soon as
   * possible. This could be, for example, request to cancel rendering on camera navigation in
   * viewport. */
  static unique_ptr<PathTraceWork> create(Device *device,
                                          Film *film,
                                          DeviceScene *device_scene,
                                          const bool *cancel_requested_flag);

  virtual ~PathTraceWork();

  /* Access the render buffers.
   *
   * Is only supposed to be used by the PathTrace to update buffer allocation and slicing to
   * correspond to the big tile size and relative device performance. */
  RenderBuffers *get_render_buffers();

  /* Set effective parameters of the big tile and the work itself. */
  void set_effective_buffer_params(const BufferParams &effective_big_tile_params,
                                   const BufferParams &effective_buffer_params,
                                   const BufferParams &effective_denoised_big_tile_params,
                                   const BufferParams &effective_denoised_buffer_params);

  /* Check whether the big tile is being worked on by multiple path trace works. */
  bool has_multiple_works() const;

  /* Allocate working memory for execution. Must be called before init_execution(). */
  virtual void alloc_work_memory() {};

  /* Initialize execution of kernels.
   * Will ensure that all device queues are initialized for execution.
   *
   * This method is to be called after any change in the scene. It is not needed to call it prior
   * to an every call of the `render_samples()`. */
  virtual void init_execution() = 0;

  /* Release resources acquired by init_execution(). */
  virtual void deinit_execution() {}

  /* Render given number of samples as a synchronous blocking call.
   * The samples are added to the render buffer associated with this work. */
  virtual void render_samples(RenderStatistics &statistics,
                              const int start_sample,
                              const int samples_num,
                              const int sample_offset) = 0;

  /* Copy render result from this work to the corresponding place of the GPU display.
   *
   * The `pass_mode` indicates whether to access denoised or noisy version of the display pass. The
   * noisy pass mode will be passed here when it is known that the buffer does not have denoised
   * passes yet (because denoiser did not run). If the denoised pass is requested and denoiser is
   * not used then this function will fall-back to the noisy pass instead. */
  virtual void copy_to_display(PathTraceDisplay *display,
                               PassMode pass_mode,
                               const int num_samples) = 0;

  virtual void destroy_gpu_resources(PathTraceDisplay *display) = 0;

  /* Copy data from/to given render buffers.
   * Will copy pixels from a corresponding place (from multi-device point of view) of the render
   * buffers, and copy work's render buffers to the corresponding place of the destination. */

  /* Notes:
   * - Copies work's render buffer from the device.
   * - Copies CPU-side buffer of the given buffer
   * - Does not copy the buffer to its device. */
  void copy_to_render_buffers(RenderBuffers *render_buffers);

  /* Notes:
   * - Does not copy given render buffers from the device.
   * - Copies work's render buffer to its device. */
  void copy_from_render_buffers(const RenderBuffers *render_buffers);

  /* Special version of the `copy_from_render_buffers()` which only copies denoised passes from the
   * given render buffers, leaving rest of the passes.
   *
   * Same notes about device copying applies to this call as well. */
  void copy_from_denoised_render_buffers(const RenderBuffers *render_buffers);

  /* Copy render buffers to/from device using an appropriate device queue when needed so that
   * things are executed in order with the `render_samples()`. */
  virtual bool copy_render_buffers_from_device() = 0;
  virtual bool copy_render_buffers_to_device() = 0;

  /* Zero render buffers to/from device using an appropriate device queue when needed so that
   * things are executed in order with the `render_samples()`. */
  virtual bool zero_render_buffers() = 0;

  /* Access pixels rendered by this work and copy them to the corresponding location in the
   * destination.
   *
   * NOTE: Does not perform copy of buffers from the device. Use `copy_render_tile_from_device()`
   * to update host-side data. */
  bool get_render_tile_pixels(const PassAccessor &pass_accessor,
                              const PassAccessor::Destination &destination);

  /* Set pass data for baking. */
  bool set_render_tile_pixels(PassAccessor &pass_accessor, const PassAccessor::Source &source);

  /* Perform convergence test on the render buffer, and filter the convergence mask.
   * Returns number of active pixels (the ones which did not converge yet). */
  virtual int adaptive_sampling_converge_filter_count_active(const float threshold,
                                                             bool reset) = 0;

  /* Denoise Volume Scattering Probability Guiding buffers. */
  virtual void denoise_volume_guiding_buffers() = 0;

  /* Run cryptomatte pass post-processing kernels. */
  virtual void cryptomatte_postproces() = 0;

  /* Cheap-ish request to see whether rendering is requested and is to be stopped as soon as
   * possible, without waiting for any samples to be finished. */
  bool is_cancel_requested() const
  {
    /* NOTE: Rely on the fact that on x86 CPU reading scalar can happen without atomic even in
     * threaded environment. */
    return *cancel_requested_flag_;
  }

  /* Access to the device which is used to path trace this work on. */
  Device *get_device() const
  {
    return device_;
  }

#if defined(WITH_PATH_GUIDING)
  /* Initializes the per-thread guiding kernel data. */
  virtual void guiding_init_kernel_globals(void * /*unused*/,
                                           void * /*unused*/,
                                           const bool /*unused*/)
  {
  }
#endif

  /* Light Bender: Caustic photon pass, only supported by the CPU work for now. */
  virtual bool supports_photon_caustics() const
  {
    return false;
  }
  /* Trace `num_paths` photon paths and append the stored photons to `photons`, in an order that
   * does not depend on threading, at most `max_photons` of them: those of the first
   * r_paths_kept paths (all paths if they fit). Returns the number of paths that had stored as
   * many photons as one path can store and ended with light left to store. With `guide_words`
   * (Guiding counts the pass, else null) the word of each appended photon is appended to it. */
  virtual int trace_photons(const KernelPhotonEmit & /*emit*/,
                            const int num_paths,
                            const size_t /*max_photons*/,
                            vector<KernelPhoton> & /*photons*/,
                            vector<uint> * /*guide_words*/,
                            int &r_paths_kept)
  {
    r_paths_kept = num_paths;
    return 0;
  }
  /* Light Bender (D63), M3.13.T3-D: trace_photons() with the one-class split
   * (CYCLES_PHOTON_SPLIT, PathTraceWorkCPU), its pass described in `log`. A work without it
   * traces as trace_photons() and leaves `log` as it is. */
  virtual bool supports_photon_split() const
  {
    return false;
  }
  virtual int trace_photons_split(const KernelPhotonEmit &emit,
                                  const int num_paths,
                                  const size_t max_photons,
                                  vector<KernelPhoton> &photons,
                                  vector<uint> *guide_words,
                                  int &r_paths_kept,
                                  const PhotonSplitSettings & /*settings*/,
                                  PhotonSplitPassLog & /*log*/)
  {
    return trace_photons(emit, num_paths, max_photons, photons, guide_words, r_paths_kept);
  }
  /* Photon map used by the camera paths of the next samples (nullptr: none). */
  virtual void set_photon_map(const KernelPhotonMap * /*map*/) {}
  /* The photon loop's cancel checks for the photon traces of the work (PathTrace, M3.VPF), or
   * null. */
  void photon_set_cancel_check(PhotonCancelCheck *check)
  {
    photon_cancel_check_ = check;
  }

  /* Caustic photon pass on the device (the GPU's): the maps stay on the device, several per render
   * call, one for each sample (PhotonCausticsGPU). photon_pass_device() traces a pass,
   * photon_build_device_map() builds its map as the call's next one, photon_use_device_maps()
   * hands the call's maps to the camera paths of its samples; trace_photons() and set_photon_map()
   * are not used. */
  virtual bool photon_map_on_device() const
  {
    return false;
  }
  /* Reserve the photon pass's memory for passes of `num_paths` photon paths. Called before
   * alloc_work_memory(), so that the integrator states take what is left. A reservation that
   * holds such passes is kept; else (more than twice the paths reserved, Volume Caustics or
   * shading with shader ray-tracing nodes turned on, the photon trace's pipeline switched between
   * the lean and the full one) the photon memory and the integrator states are freed, the memory
   * reserved again and the states sized again. */
  virtual void photon_reserve(const int /*num_paths*/) {}
  /* Without the photon pass (photons off, or a device that can't run them): free its memory and,
   * if the integrator states were sized beside it, the states, so that they are sized again. */
  virtual void photon_release() {}
  /* Free the memory of the volume photons' maps (Volume Caustics), between renders. */
  virtual void photon_free_volume_memory() {}
  /* Between renders: the photon memory back to its reservation (PhotonCausticsGPU::
   * free_growth()). */
  virtual void photon_free_growth() {}
  /* The device memory a denoiser on the work's device takes when it runs, which the photon memory
   * leaves free (PhotonCausticsGPU::set_denoiser_room()). */
  virtual void photon_set_denoiser_room(const size_t /*bytes*/) {}
  /* The slots of the scene's table of homogeneous volumes, which the photon memory reserves with the
   * rest (PhotonCausticsGPU::set_volume_slots(), M3.5.GF-B). */
  virtual void photon_set_volume_slots(const size_t /*num_slots*/) {}
  /* Trace pass `emit` of `num_paths` photon paths, to be built with the gather parameters of
   * `map`. `emitters_changed`: the emitter arrays `emit` points to changed since the last pass.
   * With `cache`, its map goes to the device's map cache if that has room. Returns false on a
   * device error. */
  virtual bool photon_pass_device(const KernelPhotonEmit & /*emit*/,
                                  bool /*emitters_changed*/,
                                  int /*num_paths*/,
                                  const KernelPhotonMap & /*map*/,
                                  PhotonPassGPUStats & /*stats*/,
                                  bool /*cache*/)
  {
    return false;
  }
  /* The device's map cache (PhotonCausticsGPU::cache_begin() and what follows it): the maps of the
   * first passes of one scene state, kept across render calls and renders. */
  virtual void photon_cache_begin(uint64_t /*generation*/,
                                  const KernelPhotonFootprint & /*footprint*/)
  {
  }
  virtual bool photon_cache_wants(int /*pass*/) const
  {
    return false;
  }
  virtual bool photon_cache_has(const KernelPhotonEmit & /*emit*/, int /*num_paths*/) const
  {
    return false;
  }
  virtual int photon_add_cached_map(const KernelPhotonEmit & /*emit*/,
                                    int /*num_paths*/,
                                    float /*radius*/,
                                    bool /*keep_rebuilt*/,
                                    bool /*rebuild_coarse*/,
                                    PhotonPassGPUStats & /*stats*/)
  {
    return -1;
  }
  /* Drop the maps of the last render call. */
  virtual void photon_begin_device_maps() {}
  /* Build the map of the pass traced last as the render call's next map. False if the device's map
   * memory has no room for it beside the call's other maps: the next call's first build takes it.
   */
  virtual bool photon_build_device_map(PhotonPassGPUStats & /*stats*/)
  {
    return false;
  }
  /* Most maps in one render call. */
  virtual int photon_max_device_maps() const
  {
    return 1;
  }
  /* The call's maps for its samples: map k for sample first_sample + k. `footprint_per_radius`:
   * Radius per Pixel's term (PathTrace::photon_footprint_per_radius()); `interactive`: the gather
   * cap (PhotonCausticsPass::gather_cap()). */
  virtual void photon_use_device_maps(int /*first_sample*/,
                                      float /*footprint_per_radius*/,
                                      bool /*interactive*/)
  {
  }
  /* No photon map for the next samples. */
  virtual void photon_clear_device_map() {}
  /* Passes traced without host round trips (PhotonCausticsGPU::trace_pass()) are checked once per
   * render call, before its samples render: returns how many of the call's maps are good (a pass
   * that needed the synchronous trace and its maps after it are dropped, and traced again by the
   * next call), and adds the checked passes' statistics to `stats`. */
  virtual int photon_finish_device_maps(PhotonPassGPUStats & /*stats*/)
  {
    return 0;
  }
  /* Guiding (M3.7.T3) on a device that counts by itself: how many of the render call's maps so
   * far are counted, and, after the call's samples rendered, the counted maps' emitted paths and
   * the gathers' credits into the host's counters, map by map (PhotonCausticsGPU::guide_pull()). */
  virtual int photon_guide_counted_device_maps() const
  {
    return 0;
  }
  virtual void photon_guide_pull_device_maps(PhotonCausticsPass & /*pass*/) {}

  /* The photon budget under Noise Threshold (PathTrace::photon_pass_paths()): one mark per pixel of
   * the work's render buffer, set by gathers that find photon light. photon_begin_caustic_pixels()
   * before a work's passes: cleared with `clear` (pass 1), and set by the passes up to
   * mark_last_pass (on the device by its maps; the CPU marks a pass after
   * photon_set_caustic_marking(true)); 0 marks none. False without the memory for them, or with
   * mark_last_pass 0. After the work, photon_count_caustic_pixels() counts the marked pixels: an
   * integer, the same on every device. */
  virtual bool photon_begin_caustic_pixels(bool /*clear*/, int /*mark_last_pass*/)
  {
    return false;
  }
  virtual void photon_set_caustic_marking(bool /*mark*/) {}
  virtual bool photon_count_caustic_pixels(uint64_t & /*r_marked*/)
  {
    return false;
  }

  /* Radius Mode Auto (photon_caustics_auto_radius()). The positions of the first surface photons
   * of the pass traced last on the device, before its map is built, as the CPU takes them from its
   * pass (PHOTON_AUTO_RADIUS_MAX_SURFACE among the first PHOTON_AUTO_RADIUS_MAX_RECORDS photons,
   * in path order); then the gather radius of that pass's map. */
  virtual void photon_device_surface_positions(vector<float3> &r_positions)
  {
    r_positions.clear();
  }
  virtual void photon_set_device_pending_radius(float /*radius*/) {}
  /* The device memory the photon pass holds, in bytes (PhotonCausticsGPU::memory_size()). */
  virtual size_t photon_device_memory()
  {
    return 0;
  }
  /* Of it, Guiding's arrays (PhotonCausticsGPU::guide_memory_size()). */
  virtual size_t photon_guide_device_memory()
  {
    return 0;
  }
  /* For a custom camera: the angle between the rays through the image centre and its neighbouring
   * pixels; 0 where the camera can't be evaluated here. */
  virtual float photon_custom_camera_angle(const KernelCamera * /*cam*/ = nullptr)
  {
    return 0.0f;
  }

 protected:
  PathTraceWork(Device *device,
                Film *film,
                DeviceScene *device_scene,
                const bool *cancel_requested_flag);

  PassAccessor::PassAccessInfo get_display_pass_access_info(PassMode pass_mode) const;

  /* Get destination which offset and stride are configured so that writing to it will write to a
   * proper location of GPU display texture, taking current tile and device slice into account. */
  PassAccessor::Destination get_display_destination_template(const PathTraceDisplay *display,
                                                             const PassMode mode) const;

  /* Device which will be used for path tracing.
   * Note that it is an actual render device (and never is a multi-device). */
  Device *device_;

  /* Film is used to access display pass configuration for GPU display update.
   * Note that only fields which are not a part of kernel data can be accessed via the Film. */
  Film *film_;

  /* Device side scene storage, that may be used for integrator logic. */
  DeviceScene *device_scene_;

  /* Render buffers where sampling is being accumulated into, allocated for a fraction of the big
   * tile which is being rendered by this work.
   * It also defines possible subset of a big tile in the case of multi-device rendering. */
  unique_ptr<RenderBuffers> buffers_;

  /* Effective parameters of the big tile, and current work render buffer.
   * The latter might be different from `buffers_->params` when there is a resolution divider
   * involved. */
  BufferParams effective_big_tile_params_;
  BufferParams effective_buffer_params_;
  BufferParams effective_denoised_big_tile_params_;
  BufferParams effective_denoised_buffer_params_;

  const bool *cancel_requested_flag_ = nullptr;
  /* Light Bender: The photon loop's cancel checks (photon_set_cancel_check()), or null. */
  PhotonCancelCheck *photon_cancel_check_ = nullptr;
};

CCL_NAMESPACE_END
