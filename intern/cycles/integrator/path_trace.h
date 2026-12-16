/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include <functional>

/* Light Bender: photon caustics. */
#include "integrator/adaptive_sampling.h"
#include "integrator/denoiser.h"
#include "integrator/guiding.h"
#include "integrator/pass_accessor.h"
#include "integrator/path_trace_work.h"
#include "integrator/photon_caustics.h"
#include "integrator/photon_split.h"
#include "integrator/work_balancer.h"

#include "session/buffers.h"

#include "util/guiding.h"  // IWYU pragma: keep
#include "util/thread.h"
#include "util/unique_ptr.h"
#include "util/vector.h"

CCL_NAMESPACE_BEGIN

class AdaptiveSampling;
class Device;
class DeviceScene;
class DisplayDriver;
class Film;
class RenderBuffers;
class RenderScheduler;
class RenderWork;
class PathTraceDisplay;
class OutputDriver;
class Progress;
class TileManager;

/* PathTrace class takes care of kernel graph and scheduling on a (multi)device. It takes care of
 * all the common steps of path tracing which are not device-specific. The list of tasks includes
 * but is not limited to:
 *  - Kernel graph.
 *  - Scheduling logic.
 *  - Queues management.
 *  - Adaptive stopping. */
class PathTrace {
 public:
  /* Render scheduler is used to report timing information and access things like start/finish
   * sample. */
  PathTrace(Device *device,
            Device *denoise_device,
            Film *film,
            DeviceScene *device_scene,
            RenderScheduler &render_scheduler,
            TileManager &tile_manager);
  ~PathTrace();

  /* Create devices and load kernels which are created on-demand (for example, denoising devices).
   * The progress is reported to the currently configure progress object (via `set_progress`). */
  void load_kernels();

  /* Allocate working memory. This runs after scene memory allocation, so that the number of
   * path states can take the updated scene into account. Scene memory can be moved back to
   * the host as part of this allocation, as work memory is not host mapped and allocating
   * it may request more space to be freed on the GPU. */
  void alloc_work_memory();

  /* Check whether now it is a good time to reset rendering.
   * Used to avoid very often resets in the viewport, giving it a chance to draw intermediate
   * render result. */
  bool ready_to_reset();

  void reset(const BufferParams &full_params,
             const BufferParams &big_tile_params,
             bool reset_rendering);

  void device_free();

  /* Set progress tracker.
   * Used to communicate details about the progress to the outer world, check whether rendering is
   * to be canceled.
   *
   * The path tracer writes to this object, and then at a convenient moment runs
   * progress_update_cb() callback. */
  void set_progress(Progress *progress);

  /* NOTE: This is a blocking call. Meaning, it will not return until given number of samples are
   * rendered (or until rendering is requested to be canceled). */
  void render(const RenderWork &render_work);

  /* TODO(sergey): Decide whether denoiser is really a part of path tracer. Currently it is
   * convenient to have it here because then its easy to access render buffer. But the downside is
   * that this adds too much of entities which can live separately with some clear API. */

  /* Set denoiser parameters.
   * Use this to configure the denoiser before rendering any samples. */
  void set_denoiser_params(const DenoiseParams &params);

  /* Set parameters used for adaptive sampling.
   * Use this to configure the adaptive sampler before rendering any samples. */
  void set_adaptive_sampling(const AdaptiveSampling &adaptive_sampling);

  /* Set the parameters for guiding.
   * Use to setup the guiding structures before each rendering iteration. */
  void set_guiding_params(const GuidingParams &params, const bool reset);

  /* Light Bender: Set and get the parameters of the caustic photon pass. */
  void set_photon_caustics_params(const PhotonCausticsParams &params);
  const PhotonCausticsParams &get_photon_caustics_params() const
  {
    return photon_caustics_params_;
  }

  /* Sets output driver for render buffer output. */
  void set_output_driver(unique_ptr<OutputDriver> driver);

  /* Set display driver for interactive render buffer display. */
  void set_display_driver(unique_ptr<DisplayDriver> driver);

  /* Clear the display buffer by filling it in with all zeroes. */
  void zero_display();

  /* Perform drawing of the current state of the DisplayDriver. */
  void draw();

  /* Flush outstanding display commands before ending the render loop. */
  void flush_display();

  /* Cancel rendering process as soon as possible, without waiting for full tile to be sampled.
   * Used in cases like reset of render session.
   *
   * This is a blocking call, which returns as soon as there is no running `render_samples()` call.
   */
  void cancel();

  /* Copy an entire render buffer to/from the path trace. */

  /* Copy happens via CPU side buffer: data will be copied from every device of the path trace, and
   * the data will be copied to the device of the given render buffers. */
  void copy_to_render_buffers(RenderBuffers *render_buffers);

  /* Copy happens via CPU side buffer: data will be copied from the device of the given render
   * buffers and will be copied to all devices of the path trace. */
  void copy_from_render_buffers(RenderBuffers *render_buffers);

  /* Copy render buffers of the big tile from the device to host.
   * Return true if all copies are successful. */
  bool copy_render_tile_from_device();

  /* Read given full-frame file from disk, perform needed processing and write it to the software
   * via the write callback. */
  void process_full_buffer_from_disk(string_view filename);

  /* Get number of samples in the current big tile render buffers. */
  int get_num_render_tile_samples() const;

  /* Get pass data of the entire big tile.
   * This call puts pass render result from all devices into the final pixels storage.
   *
   * NOTE: Expects buffers to be copied to the host using `copy_render_tile_from_device()`.
   *
   * Returns false if any of the accessor's `get_render_tile_pixels()` returned false. */
  bool get_render_tile_pixels(const PassAccessor &pass_accessor,
                              const PassAccessor::Destination &destination);

  /* Set pass data for baking. */
  bool set_render_tile_pixels(PassAccessor &pass_accessor, const PassAccessor::Source &source);

  /* Check whether denoiser was run and denoised passes are available. */
  bool has_denoised_result() const;

  /* Get size and offset (relative to the buffer's full x/y) of the currently rendering tile.
   * In the case of tiled rendering this will return full-frame after all tiles has been rendered.
   *
   * NOTE: If the full-frame buffer processing is in progress, returns parameters of the full-frame
   * instead. */
  int2 get_render_tile_size() const;
  int2 get_render_tile_offset() const;
  int2 get_render_size() const;

  /* Get buffer parameters of the current tile.
   *
   * NOTE: If the full-frame buffer processing is in progress, returns parameters of the full-frame
   * instead. */
  const BufferParams &get_render_tile_params() const;

  /* Generate full multi-line report of the rendering process, including rendering parameters,
   * times, and so on. */
  string full_report() const;

  /* Callback which is called to report current rendering progress.
   *
   * It is supposed to be cheaper than buffer update/write, hence can be called more often.
   * Additionally, it might be called form the middle of wavefront (meaning, it is not guaranteed
   * that the buffer is "uniformly" sampled at the moment of this callback). */
  std::function<void(void)> progress_update_cb;

  /* Light Bender: photon caustics. */
  /* Free the memory of the caustic photon pass's volume maps (Volume Caustics): after a final
   * render (device_free()), and at the end of each frame with Persistent Data
   * (Session::photon_caustics_frame_finish()). */
  void photon_caustics_free_volume_memory();
  /* At the end of a view layer's render (Session::photon_caustics_layer_finish()) and in
   * device_free(): the photon memory on the GPU back to its reservation, the volume maps freed, so
   * that the next view layer's scene and a denoise of the full frame find the memory the passes
   * grew into (M3.GF, gate review B-m2). */
  void photon_caustics_layer_finish();

 protected:
  /* Actual implementation of the rendering pipeline.
   * Calls steps in order, checking for the cancel to be requested in between.
   *
   * Is separate from `render()` to simplify dealing with the early outputs and keeping
   * `render_cancel_` in the consistent state. */
  void render_pipeline(RenderWork render_work);

  /* Initialize kernel execution on all integrator queues. */
  void render_init_kernel_execution();

  /* Release kernel execution resources on all integrator queues. */
  void render_deinit_kernel_execution();

  /* Make sure both allocated and effective buffer parameters of path tracer works are up to date
   * with the current big tile parameters, performance-dependent slicing, and resolution divider.
   */
  void update_work_buffer_params_if_needed(const RenderWork &render_work);
  void update_allocated_work_buffer_params();
  void update_effective_work_buffer_params(const RenderWork &render_work);

  /* Perform various steps of the render work.
   *
   * Note that some steps might modify the work, forcing some steps to happen within this iteration
   * of rendering. */
  void init_render_buffers(const RenderWork &render_work);
  void path_trace(RenderWork &render_work);
  void adaptive_sample(RenderWork &render_work);
  void denoise(const RenderWork &render_work);
  void denoise_volume_guiding_buffers(const RenderWork &render_work, const bool has_volume);
  void cryptomatte_postprocess(const RenderWork &render_work);
  void update_display(const RenderWork &render_work);
  void rebalance(const RenderWork &render_work);
  void write_tile_buffer(const RenderWork &render_work);
  void finalize_full_buffer_on_disk(const RenderWork &render_work);

  /* Updates/initializes the guiding structures after a rendering iteration.
   * The structures are updated using the training data/samples generated during the previous
   * rendering iteration */
  void guiding_update_structures();

  /* Prepares the per-kernel thread related guiding structures (e.g., PathSegmentStorage,
   * pointers to the global Field and SegmentStorage)*/
  void guiding_prepare_structures();

  /* Light Bender: photon caustics. */
  /* Caustic photon pass: whether it runs for this render, and the path tracing loop that traces
   * a photon pass and builds its grid before every sample. */
  bool photon_caustics_active() const;
  /* Radius per Pixel (M3.T8-B): Detail / the first pass's radius, which times a map's gather radius
   * is its KernelPhotonMap::footprint_radius_scale; 0 when off. */
  float photon_footprint_per_radius() const;
  void path_trace_photon_caustics(RenderWork &render_work);
  /* The render's first radius: the Radius setting (Radius Mode Fixed), or with Auto the radius
   * set from pass 1's surface photons `positions` (photon_caustics_auto_radius()), logged. Then
   * the radius of pass `pass`. */
  void photon_caustics_set_first_radius(const vector<float3> &positions);
  float photon_caustics_pass_radius(int pass) const;

  /* The photon map cache (M3 design §3, PhotonCausticsParams::cache_generation): the maps of the
   * first passes of a scene state are kept (on the GPU by PhotonCausticsGPU, on the CPU here), and
   * a render that starts again while only the camera changed (viewport navigation, the resolution
   * divider's steps) or the next tile reuses them; only where they can be reused
   * (PhotonCausticsParams::use_cache: not in a single-tile final render). A pass is kept when
   * traced at the final resolution divider with Photons paths; while the divider is above it (the
   * scene being edited) a pass that isn't kept traces Photons / divider^2 paths and isn't kept.
   * photon_cache_begin() drops what another generation kept. photon_cache_first_radius(): for a
   * kept pass 1 with Radius Mode Auto, the first radius from its kept positions (false if they
   * aren't kept: trace it). */
  void photon_cache_begin(uint64_t generation);
  bool photon_cache_first_radius(int pass, const KernelPhotonEmit &emit);
  struct PhotonCPUCachedMap {
    uint pass = 0;
    uint seed = 0;
    int num_paths = 0;
    float volume_store_probability = 1.0f;
    /* The radius the grids were built for, the light's scale (a pass that kept its first paths'
     * photons), and the volume photons the pass stored (for the volume budget). */
    float radius = 0.0f;
    float intensity_scale = 1.0f;
    size_t num_volume = 0;
    PhotonCausticsHostMap map;
    /* Light Bender (D63), M3.13.T3-D run 2e: the split's sums of the pass (PhotonSplitHistory). */
    PhotonSplitPassSums split_sums;
  };
  bool photon_cpu_cache_wants(int pass) const;
  const PhotonCPUCachedMap *photon_cpu_cache_find(const KernelPhotonEmit &emit,
                                                  int num_paths) const;
  /* Keep the map built last (photon_caustics_pass_), if the host memory allows. */
  void photon_cpu_cache_store(const KernelPhotonEmit &emit,
                              int num_paths,
                              float radius,
                              float intensity_scale);
  /* Free the host memory of the CPU's photon maps (photons turned off). */
  void photon_caustics_free_host_memory();
  /* The GPU memory the denoiser takes when it denoises the frame (Denoiser::
   * photon_device_memory(): the full frame, read back from disk when it is rendered in tiles), 0
   * without a denoiser on a GPU; handed to the works before they reserve and grow photon memory
   * (M3.GF, gate review B-m2). */
  size_t photon_caustics_denoiser_room();

  /* The photon budget under Noise Threshold (M3 design §2). With Noise Threshold the passes of an
   * adaptive interval (0 up to the first filter sample, then one per adaptive step) trace
   * photon_pass_paths() paths: Photons N in intervals 0 and 1, and in interval j
   * clamp(round(N x share), F x N, N): photons follow the camera's work. share is the pixels still
   * active after the adaptive filter that ended interval j - 1 (stock's count,
   * adaptive_sampling_converge_filter_count_active(), photon_budget_filtered()) over the pixels of
   * the rendered region (a tile's or a border's own), and 0 if interval 0 found no caustic pixel,
   * one whose gather found photon light (marked by the kernel, photon_budget_count()). So it doesn't
   * depend on the photons or the radius of earlier passes. A function of the pass's interval, so
   * the same for any split of an interval into works, which never span a filter sample. Without
   * Noise Threshold every pass traces N. The radius follows the photon paths traced
   * since the first pass (photon_cumulative_paths()). A tiled render runs each tile from pass 1
   * with the frame's schedule: the N_j of an interval, and with them the radii, as the first tile
   * to reach that interval decided them from its own counts (without the floor for no caustic
   * pixel, which one tile can't tell for the frame), so the tiles' caustics join without a step
   * (M3.T6F). photon_budget_tiled(): a tiled render with that schedule;
   * photon_budget_later_tile(): rendering one of its tiles after the first. */
  bool photon_budget_active() const;
  bool photon_budget_tiled() const;
  bool photon_budget_later_tile() const;
  int photon_pass_paths(int pass);
  /* The last pass (1-based) of interval 0, in which caustic pixels are marked. */
  int photon_budget_mark_last_pass() const;
  /* A work of interval 0, of num_passes passes from first_pass: its caustic pixels so far. */
  void photon_budget_count(int first_pass, int num_passes, uint64_t marked);
  /* The adaptive filter after the last photon work left num_active_pixels pixels active. */
  void photon_budget_filtered(uint num_active_pixels);
  /* C_k: the photon paths of passes 1 to `pass`, by this render's N_j, or with `frame` by the
   * frame's schedule (photon_budget_frame_paths_). */
  int64_t photon_cumulative_paths(int pass, bool frame = false) const;
  /* Noise Threshold's probe test (M3.STF): a photon map's weight, its traced photon paths /
   * Photons (KernelPhotonMap::nt_weight), from the photon schedule only. */
  float photon_nt_map_weight(int paths) const;

  /* Get number of samples in the current state of the render buffers. */
  int get_num_samples_in_buffer();

  /* Check whether user requested to cancel rendering, so that path tracing is to be finished as
   * soon as possible. */
  bool is_cancel_requested();

  /* Write the big tile render buffer via the write callback. */
  void tile_buffer_write();

  /* Read the big tile render buffer via the read callback. */
  void tile_buffer_read();

  /* Write current tile into the file on disk. */
  void tile_buffer_write_to_disk();

  /* Run the progress_update_cb callback if it is needed. */
  void progress_update_if_needed(const RenderWork &render_work);

  void progress_set_status(const string &status, const string &substatus = "");

  /* Destroy GPU resources (such as graphics interop) used by work. */
  void destroy_gpu_resources();

  /* Pointer to a device which is configured to be used for path tracing. If multiple devices
   * are configured this is a `MultiDevice`. */
  Device *device_ = nullptr;

  /* Pointer to a device which is configured to be used for denoising. Can be identical
   * to the device */
  Device *denoise_device_ = nullptr;

  /* CPU device for creating temporary render buffers on the CPU side. */
  unique_ptr<Device> cpu_device_;

  Film *film_;
  DeviceScene *device_scene_;

  RenderScheduler &render_scheduler_;
  TileManager &tile_manager_;

  /* Display driver for interactive render buffer display. */
  unique_ptr<PathTraceDisplay> display_;

  /* Output driver to write render buffer to. */
  unique_ptr<OutputDriver> output_driver_;

  /* Per-compute device descriptors of work which is responsible for path tracing on its configured
   * device. */
  vector<unique_ptr<PathTraceWork>> path_trace_works_;

  /* Per-path trace work information needed for multi-device balancing. */
  vector<WorkBalanceInfo> work_balance_infos_;

  /* Render buffer parameters of the full frame and current big tile. */
  BufferParams full_params_;
  BufferParams big_tile_params_;

  /* Denoiser which takes care of denoising the big tile. */
  unique_ptr<Denoiser> denoiser_;

  /* Denoiser device descriptor which holds the denoised big tile for multi-device workloads. */
  unique_ptr<PathTraceWork> big_tile_denoise_work_;

#if defined(WITH_PATH_GUIDING)
  /* Guiding related attributes */
  GuidingParams guiding_params_;

  /* The guiding field which holds the representation of the incident radiance field for the
   * complete scene. */
  unique_ptr<openpgl::cpp::Field> guiding_field_;

  /* The storage container which holds the training data/samples generated during the last
   * rendering iteration. */
  unique_ptr<openpgl::cpp::SampleStorage> guiding_sample_data_storage_;

  /* The number of already performed training iterations for the guiding field. */
  int guiding_update_count = 0;
#endif

  /* Light Bender: Caustic photon pass. */
  PhotonCausticsParams photon_caustics_params_;
  PhotonCausticsPass photon_caustics_pass_;
  vector<KernelPhoton> photon_caustics_buffer_;
  /* Guiding: the word of each photon of the buffer, while a pass's emission is counted. */
  vector<uint> photon_caustics_guide_words_;
  /* The photon memory (the GPU's, or the host's on the CPU) was too small for a pass: logged once
   * (path_trace_photon_caustics()). */
  bool photon_caustics_dropped_logged_ = false;
  /* The current render's first radius (photon_caustics_set_first_radius()); zero until set. */
  float photon_caustics_first_radius_ = 0.0f;
  /* The map cache (photon_cache_begin()): its generation; pass 1's surface photons' positions for
   * the auto radius, of the pass-1 emission with seed photon_cache_positions_seed_; on the CPU the
   * kept maps, how many fit (0: not sized in this generation, -1: none), and the kept map handed
   * to the kernels, with the sample's radius. The volume photons the last pass stored on the CPU,
   * for the next pass's volume budget. */
  uint64_t photon_cache_generation_ = ~uint64_t(0);
  vector<float3> photon_cache_positions_;
  uint photon_cache_positions_seed_ = 0;
  bool photon_cache_positions_valid_ = false;
  vector<unique_ptr<PhotonCPUCachedMap>> photon_cpu_cache_;
  int photon_cpu_cache_max_ = 0;
  /* The host memory the CPU's map cache was planned with when it was sized, and what its kept maps
   * take: a map is kept only while it fits in what is left (M3.GF, gate review B-m3). */
  size_t photon_cpu_cache_planned_ = 0;
  size_t photon_cpu_cache_used_ = 0;
  KernelPhotonMap photon_cpu_cache_map_;
  size_t photon_last_volume_ = 0;
  /* Light Bender (D63), M3.13.T3-D run 2e: the split's cross-pass plan, kept and reset with the
   * kept maps. */
  PhotonSplitHistory photon_split_history_;
  PhotonSplitSettings photon_split_settings_;
  /* The photon loop's cancel checks in the current work (M3.VPF). */
  PhotonCancelCheck photon_cancel_check_;
  /* The photon budget under Noise Threshold (photon_pass_paths()): the adaptive sampling settings;
   * the caustic pixels counted in interval 0 (-1: none counted yet); per interval the pixels active
   * after the filter that ended it (-1: no filter counted); the last pass of the last photon work;
   * the photon paths per pass decided (0: not decided, N); and photon_cumulative_paths()'s sums of
   * the intervals before interval j, computed up to where they are known. */
  AdaptiveSampling photon_budget_adaptive_;
  int64_t photon_budget_marked_ = -1;
  vector<int64_t> photon_budget_active_pixels_;
  int photon_budget_last_pass_ = 0;
  vector<int> photon_budget_paths_;
  mutable vector<int64_t> photon_budget_paths_before_;
  /* A tiled render's schedule for the frame's tiles (photon_pass_paths()), and its sums. */
  vector<int> photon_budget_frame_paths_;
  mutable vector<int64_t> photon_budget_frame_paths_before_;
  /* Logged once when the device had no memory for the marks of caustic pixels. */
  bool photon_budget_no_memory_logged_ = false;

  /* State which is common for all the steps of the render work.
   * Is brought up to date in the `render()` call and is accessed from all the steps involved into
   * rendering the work. */
  struct {
    /* Denotes whether render buffers parameters of path trace works are to be reset for the new
     * value of the big tile parameters. */
    bool need_reset_params = false;

    /* Divider of the resolution for faster previews.
     *
     * Allows to re-use same render buffer, but have less pixels rendered into in it. The way to
     * think of render buffer in this case is as an over-allocated array: the resolution divider
     * affects both resolution and stride as visible by the integrator kernels. */
    float resolution_divider = 0;

    /* Parameters of the big tile with the current resolution divider applied. */
    BufferParams effective_big_tile_params;
    BufferParams effective_denoised_big_tile_params;

    /* Denoiser was run and there are denoised versions of the passes in the render buffers. */
    bool has_denoised_result = false;

    /* Current tile has been written (to either disk or callback.
     * Indicates that no more work will be done on this tile. */
    bool tile_written = false;
  } render_state_;

  /* Progress object which is used to communicate sample progress. */
  Progress *progress_;

  /* Fields required for canceling render on demand, as quickly as possible. */
  struct {
    /* Indicates whether there is an on-going `render_samples()` call. */
    bool is_rendering = false;

    /* Indicates whether rendering is requested to be canceled by `cancel()`. */
    bool is_requested = false;

    /* Synchronization between thread which does `render_samples()` and thread which does
     * `cancel()`. */
    thread_mutex mutex;
    thread_condition_variable condition;
  } render_cancel_;

  /* Indicates whether a render result was drawn after latest session reset.
   * Used by `ready_to_reset()` to implement logic which feels the most interactive. */
  bool did_draw_after_reset_ = true;

  /* State of the full frame processing and writing to the software. */
  struct {
    RenderBuffers *render_buffers = nullptr;
  } full_frame_state_;
};

CCL_NAMESPACE_END
