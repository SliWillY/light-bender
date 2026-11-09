/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "integrator/path_trace.h"

#include "device/cpu/device.h"
#include "device/device.h"

#include "integrator/pass_accessor.h"
#include "integrator/path_trace_display.h"
#include "integrator/path_trace_tile.h"
#include "integrator/render_scheduler.h"

#include "scene/pass.h"
#include "scene/scene.h"

#include "session/display_driver.h"
#include "session/tile.h"

#include "util/log.h"
#include "util/progress.h"
#include "util/scoped_defer.h"
#include "util/string.h"
#include "util/system.h"
#include "util/tbb.h"
#include "util/time.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>

CCL_NAMESPACE_BEGIN

PathTrace::PathTrace(Device *device,
                     Device *denoise_device,
                     Film *film,
                     DeviceScene *device_scene,
                     RenderScheduler &render_scheduler,
                     TileManager &tile_manager)
    : device_(device),
      denoise_device_(denoise_device),
      film_(film),
      device_scene_(device_scene),
      render_scheduler_(render_scheduler),
      tile_manager_(tile_manager)
{
  DCHECK_NE(device_, nullptr);

  {
    vector<DeviceInfo> cpu_devices;
    device_cpu_info(cpu_devices);

    cpu_device_ = device_cpu_create(
        cpu_devices[0], device->stats, device->profiler, device_->headless);
  }

  /* Create path tracing work in advance, so that it can be reused by incremental sampling as much
   * as possible. */
  device_->foreach_device([&](Device *path_trace_device) {
    unique_ptr<PathTraceWork> work = PathTraceWork::create(
        path_trace_device, film, device_scene, &render_cancel_.is_requested);
    if (work) {
      path_trace_works_.emplace_back(std::move(work));
    }
  });

  work_balance_infos_.resize(path_trace_works_.size());
  work_balance_do_initial(work_balance_infos_);

  render_scheduler.set_need_schedule_rebalance(path_trace_works_.size() > 1);
}

PathTrace::~PathTrace()
{
  destroy_gpu_resources();
}

void PathTrace::load_kernels()
{
  if (denoiser_) {
    /* Activate graphics interop while denoiser device is created, so that it can choose a device
     * that supports interop for faster display updates. */
    if (display_ && path_trace_works_.size() > 1) {
      display_->graphics_interop_activate();
    }

    denoiser_->load_kernels(progress_);

    if (display_ && path_trace_works_.size() > 1) {
      display_->graphics_interop_deactivate();
    }
  }
}

void PathTrace::alloc_work_memory()
{
  /* The caustic photon pass on the GPU reserves its memory first: the integrator states take what
   * is left. */
  const bool reserve_photons = photon_caustics_active();
  if (!reserve_photons &&
      (photon_caustics_buffer_.capacity() != 0 || photon_caustics_pass_.memory_size() != 0 ||
       !photon_cpu_cache_.empty()))
  {
    /* Photons turned off: their host memory too (the CPU's maps and the map cache). */
    photon_caustics_free_host_memory();
  }
  const size_t denoiser_room = reserve_photons ? photon_caustics_denoiser_room() : 0;
  for (auto &&path_trace_work : path_trace_works_) {
    /* Re-reserved when the photon pass needs more, freed without it, with the states sized again
     * either way (PathTraceWork::photon_reserve()). */
    if (reserve_photons) {
      path_trace_work->photon_set_denoiser_room(denoiser_room);
      path_trace_work->photon_set_volume_slots(photon_caustics_params_.scene.volume_keys.size());
      path_trace_work->photon_reserve(photon_caustics_params_.num_photons);
    }
    else {
      /* Camera paths may still gather (the photon-pass skip keeps the kernel's photon settings),
       * without a map: on the GPU the launch parameter is cleared with the photon memory, on the
       * CPU each render's kernel thread globals start without one. */
      path_trace_work->photon_release();
    }
    path_trace_work->alloc_work_memory();
  }
}

bool PathTrace::ready_to_reset()
{
  /* The logic here is optimized for the best feedback in the viewport, which implies having a GPU
   * display. Of there is no such display, the logic here will break. */
  DCHECK(display_);

  /* The logic here tries to provide behavior which feels the most interactive feel to artists.
   * General idea is to be able to reset as quickly as possible, while still providing interactive
   * feel.
   *
   * If the render result was ever drawn after previous reset, consider that reset is now possible.
   * This way camera navigation gives the quickest feedback of rendered pixels, regardless of
   * whether CPU or GPU drawing pipeline is used.
   *
   * Consider reset happening after redraw "slow" enough to not clog anything. This is a bit
   * arbitrary, but seems to work very well with viewport navigation in Blender. */

  if (did_draw_after_reset_) {
    return true;
  }

  return false;
}

void PathTrace::reset(const BufferParams &full_params,
                      const BufferParams &big_tile_params,
                      const bool reset_rendering)
{
  if (big_tile_params_.modified(big_tile_params)) {
    big_tile_params_ = big_tile_params;
    render_state_.need_reset_params = true;
  }

  full_params_ = full_params;

  /* NOTE: GPU display checks for buffer modification and avoids unnecessary re-allocation.
   * It is requires to inform about reset whenever it happens, so that the redraw state tracking is
   * properly updated. */
  if (display_) {
    display_->reset(big_tile_params, reset_rendering);
  }

  render_state_.has_denoised_result = false;
  render_state_.tile_written = false;

  did_draw_after_reset_ = false;
}

void PathTrace::device_free()
{
  /* Free render buffers used by the path trace work to reduce memory peak. */
  BufferParams empty_params;
  empty_params.pass_stride = 0;
  empty_params.update_offset_stride();
  for (auto &&path_trace_work : path_trace_works_) {
    path_trace_work->get_render_buffers()->reset(empty_params);
  }
  render_state_.need_reset_params = true;
  /* The caustic photon pass's volume maps (M3 design 5.4) and its other memory beyond the
   * reservation (M3.GF): after a final render. */
  photon_caustics_layer_finish();
}

void PathTrace::photon_caustics_free_volume_memory()
{
  for (auto &&path_trace_work : path_trace_works_) {
    path_trace_work->photon_free_volume_memory();
  }
}

void PathTrace::photon_caustics_layer_finish()
{
  for (auto &&path_trace_work : path_trace_works_) {
    path_trace_work->photon_free_growth();
  }
  photon_caustics_free_volume_memory();
}

size_t PathTrace::photon_caustics_denoiser_room()
{
  if (!denoiser_) {
    return 0;
  }
  const Device *denoiser_device = denoiser_->get_denoiser_device();
  if (denoiser_device == nullptr || denoiser_device->info.type == DEVICE_CPU) {
    return 0;
  }
  /* A tiled render denoises its full frame once every tile is done, read back from disk to the
   * host (process_full_buffer_from_disk()). */
  return denoiser_->photon_device_memory(full_params_, tile_manager_.has_multiple_tiles());
}

void PathTrace::set_progress(Progress *progress)
{
  progress_ = progress;
}

void PathTrace::render(const RenderWork &render_work)
{
  /* Indicate that rendering has started and that it can be requested to cancel. */
  {
    const thread_scoped_lock lock(render_cancel_.mutex);
    if (render_cancel_.is_requested) {
      return;
    }
    render_cancel_.is_rendering = true;
  }

  render_pipeline(render_work);

  /* Indicate that rendering has finished, making it so thread which requested `cancel()` can carry
   * on. */
  {
    const thread_scoped_lock lock(render_cancel_.mutex);
    render_cancel_.is_rendering = false;
    render_cancel_.condition.notify_one();
  }
}

void PathTrace::render_pipeline(RenderWork render_work)
{
  /* NOTE: Only check for "instant" cancel here. The user-requested cancel via progress is
   * checked in Session and the work in the event of cancel is to be finished here. */

  render_scheduler_.set_need_schedule_cryptomatte(device_scene_->data.film.cryptomatte_passes !=
                                                  0);

  render_init_kernel_execution();
  SCOPED_DEFER(render_deinit_kernel_execution());

  render_scheduler_.report_work_begin(render_work);

  init_render_buffers(render_work);

  rebalance(render_work);

  /* Reset sample limit. */
  render_scheduler_.set_limit_samples_per_update(0);

  /* Prepare all per-thread guiding structures before we start with the next rendering
   * iteration/progression. */
  const bool use_guiding = device_scene_->data.integrator.use_guiding;
  if (use_guiding) {
    guiding_prepare_structures();
  }

  const bool has_volume = device_scene_->data.integrator.use_volumes;
  if (has_volume) {
    const uint num_rendered_samples = render_scheduler_.get_num_rendered_samples();
    const uint limit = next_power_of_two(num_rendered_samples) - num_rendered_samples;
    render_scheduler_.set_limit_samples_per_update(limit);
  }

  path_trace(render_work);
  if (render_cancel_.is_requested) {
    return;
  }

  /* Update the guiding field using the training data/samples collected during the rendering
   * iteration/progression. */
  const bool train_guiding = device_scene_->data.integrator.train_guiding;
  if (use_guiding && train_guiding) {
    guiding_update_structures();
  }

  adaptive_sample(render_work);
  if (render_cancel_.is_requested) {
    return;
  }

  cryptomatte_postprocess(render_work);
  if (render_cancel_.is_requested) {
    return;
  }

  denoise(render_work);
  if (render_cancel_.is_requested) {
    return;
  }

  denoise_volume_guiding_buffers(render_work, has_volume);
  if (render_cancel_.is_requested) {
    return;
  }

  write_tile_buffer(render_work);
  update_display(render_work);

  progress_update_if_needed(render_work);

  finalize_full_buffer_on_disk(render_work);
}

void PathTrace::render_init_kernel_execution()
{
  for (auto &&path_trace_work : path_trace_works_) {
    path_trace_work->init_execution();
  }
}

void PathTrace::render_deinit_kernel_execution()
{
  for (auto &&path_trace_work : path_trace_works_) {
    path_trace_work->deinit_execution();
  }
}

/* Scale down an Y coordinate for slicing the buffer. */
static int scale_window_y(const int window_y,
                          const int window_height,
                          const int scaled_window_height,
                          const float resolution_divider)
{
  if (window_y >= window_height) {
    return scaled_window_height;
  }

  return min(int(window_y / resolution_divider), scaled_window_height);
}

/*
 * Get the parameters of the horizontal slice of the buffer, for a given work index and
 * balancing weights. Note the result can be empty with many devices and small height.
 *
 * The split is computed at the full resolution, and then scaled down. This keeps the slices
 * filling the window exactly at every resolution and keeps a slice that is empty at full
 * resolution empty at the downscaled resolution. Slicing at different resolutions with
 * float weights can lead to mismatches.
 */
static BufferParams slice_buffer_params(const BufferParams &buffer_params,
                                        const float resolution_divider,
                                        const int full_res_window_height,
                                        const vector<WorkBalanceInfo> &work_balance_infos,
                                        const int index,
                                        const int overscan)
{
  const int num_works = work_balance_infos.size();

  /* Find the Y coordinates at which the slice starts and ends, at the full resolution. */
  int full_res_window_y = 0;
  int full_res_window_end_y = 0;

  for (int i = 0; i <= index; i++) {
    full_res_window_y = full_res_window_end_y;

    const double weight = work_balance_infos[i].weight;
    const int slice_window_height = max(lround(full_res_window_height * weight), 1);

    const int remaining_window_height = max(0, full_res_window_height - full_res_window_y);
    full_res_window_end_y = full_res_window_y +
                            ((i < num_works - 1) ?
                                 min(slice_window_height, remaining_window_height) :
                                 remaining_window_height);
  }

  /* Scale the Y coordinates down to the resolution of the buffer. */
  const int window_y = scale_window_y(
      full_res_window_y, full_res_window_height, buffer_params.window_height, resolution_divider);
  const int window_end_y = scale_window_y(full_res_window_end_y,
                                          full_res_window_height,
                                          buffer_params.window_height,
                                          resolution_divider);

  const int slice_window_full_y = buffer_params.full_y + buffer_params.window_y + window_y;

  BufferParams slice_params = buffer_params;

  slice_params.full_y = max(slice_window_full_y - overscan, buffer_params.full_y);
  slice_params.window_y = slice_window_full_y - slice_params.full_y;
  slice_params.window_height = window_end_y - window_y;

  slice_params.height = slice_params.window_y + slice_params.window_height + overscan;
  slice_params.height = min(slice_params.height,
                            buffer_params.height + buffer_params.full_y - slice_params.full_y);

  slice_params.update_offset_stride();

  return slice_params;
}

void PathTrace::update_allocated_work_buffer_params()
{
  const int overscan = tile_manager_.get_tile_overscan();

  const int num_works = path_trace_works_.size();
  for (int i = 0; i < num_works; ++i) {
    const BufferParams slice_params = slice_buffer_params(
        big_tile_params_, 1.0f, big_tile_params_.window_height, work_balance_infos_, i, overscan);

    RenderBuffers *buffers = path_trace_works_[i]->get_render_buffers();
    buffers->reset(slice_params);
  }
}

static BufferParams scale_buffer_params(const BufferParams &params, const float resolution_divider)
{
  BufferParams scaled_params = params;

  scaled_params.window_x = int(params.window_x / resolution_divider);
  scaled_params.window_y = int(params.window_y / resolution_divider);
  scaled_params.window_width = max(1, int(params.window_width / resolution_divider));
  scaled_params.window_height = max(1, int(params.window_height / resolution_divider));

  /* Scaled down buffer size, but not smaller than the window that we need to write into. */
  scaled_params.width = max(int(params.width / resolution_divider),
                            scaled_params.window_x + scaled_params.window_width);
  scaled_params.height = max(int(params.height / resolution_divider),
                             scaled_params.window_y + scaled_params.window_height);

  scaled_params.full_x = int(params.full_x / resolution_divider);
  scaled_params.full_y = int(params.full_y / resolution_divider);
  scaled_params.full_width = max(1, int(params.full_width / resolution_divider));
  scaled_params.full_height = max(1, int(params.full_height / resolution_divider));

  scaled_params.update_offset_stride();

  return scaled_params;
}

void PathTrace::update_effective_work_buffer_params(const RenderWork &render_work)
{
  const float denoised_resolution_divider = render_work.denoised_resolution_divider;
  const float resolution_divider = render_work.resolution_divider / denoised_resolution_divider;

  const BufferParams denoised_big_tile_params = scale_buffer_params(big_tile_params_,
                                                                    denoised_resolution_divider);
  const BufferParams scaled_big_tile_params = scale_buffer_params(denoised_big_tile_params,
                                                                  resolution_divider);

  const int overscan = tile_manager_.get_tile_overscan();
  const int scaled_overscan = int(overscan / resolution_divider);
  const int full_res_window_height = big_tile_params_.window_height;

  const int num_works = path_trace_works_.size();
  for (int i = 0; i < num_works; ++i) {
    const BufferParams denoised_slice_params = slice_buffer_params(denoised_big_tile_params,
                                                                   denoised_resolution_divider,
                                                                   full_res_window_height,
                                                                   work_balance_infos_,
                                                                   i,
                                                                   overscan);

    const BufferParams slice_params = slice_buffer_params(scaled_big_tile_params,
                                                          render_work.resolution_divider,
                                                          full_res_window_height,
                                                          work_balance_infos_,
                                                          i,
                                                          scaled_overscan);

    path_trace_works_[i]->set_effective_buffer_params(
        scaled_big_tile_params, slice_params, denoised_big_tile_params, denoised_slice_params);
  }

  render_state_.effective_big_tile_params = scaled_big_tile_params;
  render_state_.effective_denoised_big_tile_params = denoised_big_tile_params;
}

void PathTrace::update_work_buffer_params_if_needed(const RenderWork &render_work)
{
  if (render_state_.need_reset_params) {
    update_allocated_work_buffer_params();
  }

  if (render_state_.need_reset_params ||
      render_state_.resolution_divider != render_work.resolution_divider)
  {
    update_effective_work_buffer_params(render_work);
  }

  render_state_.resolution_divider = render_work.resolution_divider;
  render_state_.need_reset_params = false;
}

void PathTrace::init_render_buffers(const RenderWork &render_work)
{
  update_work_buffer_params_if_needed(render_work);

  /* Handle initialization scheduled by the render scheduler. */
  if (render_work.init_render_buffers) {
    parallel_for_each(path_trace_works_, [&](unique_ptr<PathTraceWork> &path_trace_work) {
      path_trace_work->zero_render_buffers();
    });

    tile_buffer_read();
  }
}

void PathTrace::path_trace(RenderWork &render_work)
{
  if (!render_work.path_trace.num_samples) {
    return;
  }

  if (photon_caustics_active()) {
    path_trace_photon_caustics(render_work);
    return;
  }

  LOG_DEBUG << "Will path trace " << render_work.path_trace.num_samples
            << " samples at the resolution divider " << render_work.resolution_divider;

  const double start_time = time_dt();

  const int num_works = path_trace_works_.size();

  thread_capture_fp_settings();

  parallel_for(0, num_works, [&](int i) {
    const double work_start_time = time_dt();
    const int num_samples = render_work.path_trace.num_samples;

    PathTraceWork *path_trace_work = path_trace_works_[i].get();
    if (path_trace_work->get_device()->have_error()) {
      return;
    }

    PathTraceWork::RenderStatistics statistics;
    path_trace_work->render_samples(statistics,
                                    render_work.path_trace.start_sample,
                                    num_samples,
                                    render_work.path_trace.sample_offset);

    DCHECK(isfinite(statistics.occupancy));

    const double work_time = time_dt() - work_start_time;
    work_balance_infos_[i].time_spent += work_time;
    work_balance_infos_[i].occupancy = statistics.occupancy;

    LOG_INFO << "Rendered " << num_samples << " samples in " << work_time << " seconds ("
             << work_time / num_samples
             << " seconds per sample), occupancy: " << statistics.occupancy;
  });

  float occupancy_accum = 0.0f;
  for (const WorkBalanceInfo &balance_info : work_balance_infos_) {
    occupancy_accum += balance_info.occupancy;
  }
  const float occupancy = occupancy_accum / num_works;
  render_scheduler_.report_path_trace_occupancy(render_work, occupancy);

  render_scheduler_.report_path_trace_time(
      render_work, time_dt() - start_time, is_cancel_requested());
}

/* Host memory per photon a CPU photon pass keeps, at its peak: the pass's photons (60 bytes), the
 * map's sorted copy (60), the grid build's slots and slot table (up to 36), and room for the
 * buffers' growth. */
#define PHOTON_CPU_PEAK_BYTES_PER_PHOTON 192

/* The most photons one CPU photon pass keeps (PathTraceWorkCPU::trace_photons()): what half of
 * the free host memory holds, beside the photon memory held already (`held_bytes`, which the next
 * pass reuses), so that a pass of up to 2^30 paths can't take all of it. At least what one chunk
 * of the trace can store. CYCLES_PHOTON_CPU_MEMORY sets a budget in MB instead (a debug setting,
 * as CYCLES_PHOTON_GPU_MEMORY on the GPU). */
static size_t photon_cpu_max_stored(const size_t held_bytes)
{
  size_t budget;
  if (const char *budget_mb = getenv("CYCLES_PHOTON_CPU_MEMORY")) {
    budget = size_t(std::max(atoll(budget_mb), 1LL)) << 20;
  }
  else {
    size_t available = system_available_ram();
    if (available == 0) {
      available = system_physical_ram() / 2;
    }
    budget = available / 2 + held_bytes;
  }
  const size_t min_photons = size_t(1024) *
                             (PHOTON_MAX_STORED_PER_PATH + PHOTON_MAX_VOLUME_STORED_PER_PATH);
  return std::max(budget / PHOTON_CPU_PEAK_BYTES_PER_PHOTON, min_photons);
}

void PathTrace::set_photon_caustics_params(const PhotonCausticsParams &params)
{
  photon_caustics_params_ = params;
}

void PathTrace::photon_caustics_set_first_radius(const vector<float3> &positions)
{
  const PhotonCausticsParams &params = photon_caustics_params_;
  if (!params.radius_auto) {
    photon_caustics_first_radius_ = params.radius;
    LOG_INFO << "Caustic photons: first radius " << params.radius << " (Radius Mode Fixed)";
    return;
  }
  const KernelCamera &cam = device_scene_->data.cam;
  const float custom_angle = (cam.type == CAMERA_CUSTOM) ?
                                 path_trace_works_[0]->photon_custom_camera_angle() :
                                 0.0f;
  const PhotonCausticsAutoRadius result = photon_caustics_auto_radius(
      cam, params, positions, custom_angle);
  if (result.radius > 0.0f) {
    photon_caustics_first_radius_ = result.radius;
    /* Nine digits: CPU and GPU radii are compared from the log. */
    LOG_INFO << "Caustic photons: first radius " << string_printf("%.9g", result.radius)
             << " (Radius Mode Auto) = Detail " << params.detail << " px x footprint "
             << string_printf("%.9g", result.footprint) << " (" << result.rule << "; "
             << result.num_in_image << " of " << result.num_photons
             << " surface photons of pass 1 in the image; camera type " << cam.type << ", "
             << cam.width << " x " << cam.height << ", differential scale "
             << cam.differential_scale << ")";
  }
  else {
    photon_caustics_first_radius_ = params.radius;
    LOG_WARNING << "Caustic photons: no auto radius (" << result.rule << ", " << result.num_photons
                << " surface photons of pass 1): the Radius setting, " << params.radius
                << ", instead";
  }
}

/* How the tiles of a tiled render share the photon budget's schedule (photon_pass_paths()).
 * CYCLES_PHOTON_TILE_SCHEDULE overrides it (a debug setting for measurements). */
enum PhotonTileSchedule {
  /* Each tile its own photon paths per pass and radii, from its own counts (before M3.T6F). */
  PHOTON_TILE_SCHEDULE_PER_TILE = 0,
  /* One schedule for the frame: the photon paths per pass of each interval, and with them the
   * radii, as the first tile to reach the interval decided them. The default (M3.GF-B). Its limit
   * (gate review B-m1): a first tile that stops sampling early gives later tiles fewer photon
   * paths per pass, so more noise there, never a wrong brightness. At 4K with 2048 px tiles on
   * OptiX (M3.GF) a frame took 37.1 s against one tile's 28.0 s (28.2 s against 25.6 s with the
   * caustic outside the first tile), every tile's caustic equal to one tile's within noise. */
  PHOTON_TILE_SCHEDULE_FRAME = 1,
  /* Each tile its own photon paths per pass, but the radii of the frame's schedule. */
  PHOTON_TILE_SCHEDULE_FRAME_RADIUS = 2,
  /* Every pass of a tiled frame traces Photons (M3.GF, gate review B-m1): the tile that would
   * decide an interval for the frame (the first, at the buffer's origin) can't tell whether later
   * tiles hold caustics, so a background first tile would set the floor for the frame's caustic
   * tiles. A debug mode now: in the same measurement it took 119.3 s (75.3 s) and gained nothing
   * measurable. */
  PHOTON_TILE_SCHEDULE_FULL = 3,
};

static PhotonTileSchedule photon_tile_schedule()
{
  static const PhotonTileSchedule schedule = []() {
    const char *value = getenv("CYCLES_PHOTON_TILE_SCHEDULE");
    const int mode = value ? atoi(value) : int(PHOTON_TILE_SCHEDULE_FRAME);
    return (mode >= 0 && mode <= 3) ? PhotonTileSchedule(mode) : PHOTON_TILE_SCHEDULE_FRAME;
  }();
  return schedule;
}

float PathTrace::photon_caustics_pass_radius(const int pass) const
{
  const float first_radius = photon_caustics_params_.radius_auto ?
                                 photon_caustics_first_radius_ :
                                 photon_caustics_params_.radius;
  /* By the photon paths traced since the first pass, C_k: r_k^2 = r_1^2 (C_k / N)^(alpha - 1),
   * today's schedule r_1^2 k^(alpha - 1) when every pass traced N (computed as before then, so
   * renders without Noise Threshold are unchanged). A pass of N/10 paths moves the schedule on by a
   * tenth of a pass. */
  const int64_t num_photons = max(photon_caustics_params_.num_photons, 1);
  /* A tiled render's tiles share the frame's schedule (photon_pass_paths()); with the debug
   * setting CYCLES_PHOTON_TILE_SCHEDULE=2 only its radii. */
  const int64_t cumulative = photon_cumulative_paths(
      pass, photon_budget_tiled() && photon_tile_schedule() == PHOTON_TILE_SCHEDULE_FRAME_RADIUS);
  if (cumulative == int64_t(max(pass, 1)) * num_photons) {
    return PhotonCausticsPass::pass_radius(first_radius, photon_caustics_params_.alpha, pass);
  }
  const double k = double(cumulative) / double(num_photons);
  return first_radius * sqrtf(powf(float(k), photon_caustics_params_.alpha - 1.0f));
}

/* The photon budget's first filter sample (0-based, relative to the sample offset), as
 * AdaptiveSampling::align_samples() and need_filter() place it. */
static int photon_budget_first_filter(const AdaptiveSampling &adaptive)
{
  return (adaptive.min_samples + 1) | (adaptive.adaptive_step - 1);
}

/* The photon budget's adaptive interval of 0-based sample s (relative to the sample offset): 0 up
 * to and with the first filter sample, then one per adaptive step. */
static int photon_budget_interval(const AdaptiveSampling &adaptive, const int s)
{
  const int first_filter = photon_budget_first_filter(adaptive);
  return (s <= first_filter) ? 0 : 1 + (s - first_filter - 1) / adaptive.adaptive_step;
}

/* The number of passes of interval j. */
static int photon_budget_interval_passes(const AdaptiveSampling &adaptive, const int interval)
{
  return (interval == 0) ? photon_budget_first_filter(adaptive) + 1 : adaptive.adaptive_step;
}

/* The budget's floor F: the fewest photon paths per pass, as a share of Photons.
 * CYCLES_PHOTON_BUDGET overrides it (a debug setting for measurements; 1 turns the rule off). */
#define PHOTON_BUDGET_FLOOR 0.1f

static float photon_budget_floor()
{
  static const float floor = []() {
    const char *value = getenv("CYCLES_PHOTON_BUDGET");
    const float f = value ? float(atof(value)) : PHOTON_BUDGET_FLOOR;
    return (f > 0.0f) ? std::min(f, 1.0f) : PHOTON_BUDGET_FLOOR;
  }();
  return floor;
}

bool PathTrace::photon_budget_active() const
{
  return photon_budget_adaptive_.use && photon_budget_adaptive_.adaptive_step > 0 &&
         photon_budget_floor() < 1.0f;
}

bool PathTrace::photon_budget_tiled() const
{
  return tile_manager_.has_multiple_tiles() &&
         photon_tile_schedule() != PHOTON_TILE_SCHEDULE_PER_TILE;
}

bool PathTrace::photon_budget_later_tile() const
{
  /* The tiles of a frame are rendered in order, the first at the buffer's origin
   * (TileManager::get_tile_for_index()); every frame starts with it again. */
  const Tile &tile = tile_manager_.get_current_tile();
  return photon_budget_tiled() && (tile.x != 0 || tile.y != 0);
}

int PathTrace::photon_pass_paths(const int pass)
{
  const int num_paths = photon_caustics_params_.num_photons;
  if (pass <= 1) {
    photon_budget_marked_ = -1;
    photon_budget_active_pixels_.clear();
    /* A tiled render's later tiles keep the frame's schedule (photon_budget_frame_paths_), which
     * the first tile starts. */
    if (!photon_budget_later_tile()) {
      photon_budget_frame_paths_.clear();
      photon_budget_frame_paths_before_.clear();
    }
    photon_budget_paths_.clear();
    photon_budget_paths_before_.clear();
    if (photon_budget_later_tile() && photon_tile_schedule() == PHOTON_TILE_SCHEDULE_FRAME) {
      photon_budget_paths_ = photon_budget_frame_paths_;
    }
  }
  if (!photon_budget_active()) {
    return num_paths;
  }
  if (photon_tile_schedule() == PHOTON_TILE_SCHEDULE_FULL && tile_manager_.has_multiple_tiles()) {
    return num_paths;
  }
  const int interval = photon_budget_interval(photon_budget_adaptive_, pass - 1);
  if (interval < 2) {
    return num_paths;
  }
  if (interval < int(photon_budget_paths_.size()) && photon_budget_paths_[interval] > 0) {
    return photon_budget_paths_[interval];
  }
  /* Decided at the interval's first pass, after the adaptive filter that ended the interval
   * before. Without counts (a render that didn't start at pass 1, no memory for the marks, or no
   * filter counted) every pass traces N. */
  int paths = num_paths;
  const float floor = photon_budget_floor();
  const int64_t marked = photon_budget_marked_;
  const int64_t pixels = int64_t(render_state_.effective_big_tile_params.width) *
                         int64_t(render_state_.effective_big_tile_params.height);
  const int64_t active = (interval - 1 < int(photon_budget_active_pixels_.size())) ?
                             photon_budget_active_pixels_[interval - 1] :
                             -1;
  /* A tiled render's schedule serves every tile of the frame, so the tile that decides an interval
   * can't tell from its own pixels that photons add nothing: the floor for no caustic pixel in
   * interval 0 applies to renders of one tile. */
  const bool tiled = photon_budget_tiled();
  double share = 1.0;
  if ((marked >= 0 || tiled) && active >= 0 && pixels > 0) {
    /* The pixels still sampling, as the camera's work: no caustic pixel in interval 0 means
     * photons add nothing to the image, so the floor. */
    share = (marked > 0 || tiled) ? std::min(double(active) / double(pixels), 1.0) : 0.0;
    const int floor_paths = max(int(std::round(double(num_paths) * double(floor))), 1);
    paths = std::clamp(int(std::round(double(num_paths) * share)), floor_paths, num_paths);
  }
  if (int(photon_budget_paths_.size()) <= interval) {
    photon_budget_paths_.resize(interval + 1, 0);
  }
  photon_budget_paths_[interval] = paths;
  /* The sums of the intervals after this one change (photon_cumulative_paths()). */
  if (int(photon_budget_paths_before_.size()) > interval + 1) {
    photon_budget_paths_before_.resize(interval + 1);
  }
  if (tiled) {
    /* The frame's schedule: the first tile to reach an interval decides it for every later tile.
     */
    if (int(photon_budget_frame_paths_.size()) <= interval) {
      photon_budget_frame_paths_.resize(interval + 1, 0);
    }
    if (photon_budget_frame_paths_[interval] <= 0) {
      photon_budget_frame_paths_[interval] = paths;
      if (int(photon_budget_frame_paths_before_.size()) > interval + 1) {
        photon_budget_frame_paths_before_.resize(interval + 1);
      }
    }
  }
  LOG_INFO << "Caustic photons: Noise Threshold interval " << interval << " from pass " << pass
           << ": " << active << " of " << pixels << " pixels active after the filter of interval "
           << interval - 1 << " (" << marked << " caustic pixels in interval 0), share " << share
           << ", floor " << floor << ": " << paths << " photon paths per pass"
           << (tiled ? " (decided for the frame's tiles)" : "");
  return paths;
}

int PathTrace::photon_budget_mark_last_pass() const
{
  return photon_budget_first_filter(photon_budget_adaptive_) + 1;
}

void PathTrace::photon_budget_count(const int first_pass, const int num_passes, const uint64_t marked)
{
  if (num_passes <= 0) {
    return;
  }
  const int interval = photon_budget_interval(photon_budget_adaptive_, first_pass - 1);
  const int last_interval = photon_budget_interval(photon_budget_adaptive_,
                                                   first_pass + num_passes - 2);
  if (last_interval != interval) {
    /* Works end at filter samples (AdaptiveSampling::align_samples()), so this doesn't happen:
     * a count belongs to one interval. Left uncounted. */
    LOG_WARNING << "Caustic photons: a work of passes " << first_pass << " to "
                << first_pass + num_passes - 1 << " spans Noise Threshold intervals " << interval
                << " to " << last_interval << ": not counted for the photon budget";
    return;
  }
  if (interval != 0) {
    return;
  }
  /* The marks of interval 0 so far; final after its last work. Only from pass 1 on with every work
   * counted (else -1: a render resumed after pass 1, or a work without the marks' memory), so the
   * marks cover all of interval 0. */
  if (first_pass == 1 || photon_budget_marked_ >= 0) {
    photon_budget_marked_ = int64_t(marked);
  }
  LOG_TRACE << "Caustic photons: passes " << first_pass << " to " << first_pass + num_passes - 1
            << " (Noise Threshold interval 0): " << marked << " caustic pixels";
}

void PathTrace::photon_budget_filtered(const uint num_active_pixels)
{
  if (!photon_budget_active() || photon_budget_last_pass_ <= 0) {
    return;
  }
  /* The filter at the end of the last work: its last pass is the interval's filter sample. */
  const int interval = photon_budget_interval(photon_budget_adaptive_,
                                              photon_budget_last_pass_ - 1);
  if (int(photon_budget_active_pixels_.size()) <= interval) {
    photon_budget_active_pixels_.resize(interval + 1, -1);
  }
  photon_budget_active_pixels_[interval] = int64_t(num_active_pixels);
  LOG_TRACE << "Caustic photons: " << num_active_pixels << " pixels active after the filter of "
            << "Noise Threshold interval " << interval << " (pass " << photon_budget_last_pass_
            << ")";
}

int64_t PathTrace::photon_cumulative_paths(const int pass, const bool frame) const
{
  const int64_t num_paths = photon_caustics_params_.num_photons;
  const vector<int> &schedule = frame ? photon_budget_frame_paths_ : photon_budget_paths_;
  if (!photon_budget_active() || schedule.empty()) {
    return int64_t(max(pass, 1)) * num_paths;
  }
  const AdaptiveSampling &adaptive = photon_budget_adaptive_;
  const int k = max(pass, 1);
  const int interval = photon_budget_interval(adaptive, k - 1);
  const auto interval_paths = [&](const int j) -> int64_t {
    return (j < int(schedule.size()) && schedule[j] > 0) ? int64_t(schedule[j]) : num_paths;
  };
  /* The paths of the intervals before this one, as running sums kept from earlier calls (deciding
   * an interval drops those after it, photon_pass_paths()): each interval is summed once. */
  vector<int64_t> &before = frame ? photon_budget_frame_paths_before_ :
                                    photon_budget_paths_before_;
  if (before.empty()) {
    before.push_back(0);
  }
  while (int(before.size()) <= interval) {
    const int j = int(before.size()) - 1;
    before.push_back(before.back() +
                     int64_t(photon_budget_interval_passes(adaptive, j)) * interval_paths(j));
  }
  /* The interval's first pass (1-based). */
  const int first = (interval == 0) ? 1 :
                                      photon_budget_first_filter(adaptive) + 2 +
                                          (interval - 1) * adaptive.adaptive_step;
  return before[interval] + int64_t(k - first + 1) * interval_paths(interval);
}

float PathTrace::photon_nt_map_weight(const int paths) const
{
  /* A pass of P paths estimates the same light as a full one, with about Photons / P times its
   * variance: weighted by P / Photons, low-photon passes (the budget's, the navigation divider's)
   * cost no extra variance (M3.ST-B). 1 at Photons paths. */
  return float(paths) / float(max(photon_caustics_params_.num_photons, 1));
}

/* Radius Mode Auto: the positions of a CPU pass's first surface photons, as the GPU reads them
 * back (PathTraceWork::photon_device_surface_positions()). */
static void photon_caustics_first_surface_positions(const vector<KernelPhoton> &photons,
                                                    vector<float3> &r_positions)
{
  r_positions.clear();
  const size_t num = min(photons.size(), PHOTON_AUTO_RADIUS_MAX_RECORDS);
  for (size_t i = 0; i < num && r_positions.size() < PHOTON_AUTO_RADIUS_MAX_SURFACE; i++) {
    if (!((photons[i].light_flags >> PHOTON_LIGHT_BITS) & PHOTON_FLAG_VOLUME)) {
      r_positions.push_back(float3(photons[i].P));
    }
  }
}

float PathTrace::photon_footprint_per_radius() const
{
  /* Radius per Pixel (M3.T8-B, Radius Mode Auto): a gather's radius is Detail x its footprint x
   * (the pass's radius / the first pass's), capped at the pass's radius; per map that is
   * KernelPhotonMap::footprint_radius_scale = this x the map's radius. 0: off. */
  const PhotonCausticsParams &params = photon_caustics_params_;
  if (!params.radius_per_pixel || !params.radius_auto || !(params.detail > 0.0f) ||
      !(photon_caustics_first_radius_ > 0.0f))
  {
    return 0.0f;
  }
  return params.detail / photon_caustics_first_radius_;
}

bool PathTrace::photon_caustics_active() const
{
  /* A single device: the CPU, or OptiX (Integrator::get_photon_caustics_params()). Not where no
   * material can make caustics and nothing is ticked (M3.T8-B, the photon-pass skip): camera paths
   * then render as with the pass, which could store no photon, without its time and memory. */
  return photon_caustics_params_.use && !photon_caustics_params_.scene.skip_pass &&
         device_scene_->data.integrator.use_photon_caustics && path_trace_works_.size() == 1 &&
         path_trace_works_[0]->supports_photon_caustics();
}

void PathTrace::photon_cache_begin(const uint64_t generation)
{
  if (generation != photon_cache_generation_) {
    if (!photon_cpu_cache_.empty()) {
      LOG_DEBUG << "Caustic photons: the scene changed, " << photon_cpu_cache_.size()
                << " maps dropped from the map cache";
    }
    photon_cpu_cache_.clear();
    photon_cpu_cache_max_ = 0;
    photon_cpu_cache_planned_ = 0;
    photon_cpu_cache_used_ = 0;
    photon_cache_positions_.clear();
    photon_cache_positions_valid_ = false;
    photon_cache_generation_ = generation;
  }
  path_trace_works_[0]->photon_cache_begin(generation);
}

bool PathTrace::photon_cache_first_radius(const int pass, const KernelPhotonEmit &emit)
{
  if (!photon_caustics_params_.radius_auto || pass != 1) {
    return true;
  }
  if (!photon_cache_positions_valid_ || photon_cache_positions_seed_ != emit.seed) {
    return false;
  }
  photon_caustics_set_first_radius(photon_cache_positions_);
  return true;
}

bool PathTrace::photon_cpu_cache_wants(const int pass) const
{
  const int limit = (photon_cpu_cache_max_ > 0) ? photon_cpu_cache_max_ :
                                                  photon_caustics_cache_max_passes();
  return photon_cpu_cache_max_ >= 0 && pass >= 1 && pass <= limit &&
         int(photon_cpu_cache_.size()) < limit;
}

const PathTrace::PhotonCPUCachedMap *PathTrace::photon_cpu_cache_find(
    const KernelPhotonEmit &emit, const int num_paths) const
{
  for (const unique_ptr<PhotonCPUCachedMap> &entry : photon_cpu_cache_) {
    if (entry->pass == emit.pass && entry->seed == emit.seed && entry->num_paths == num_paths &&
        entry->volume_store_probability == emit.volume_store_probability)
    {
      return entry.get();
    }
  }
  return nullptr;
}

void PathTrace::photon_cpu_cache_store(const KernelPhotonEmit &emit,
                                       const int num_paths,
                                       const float radius,
                                       const float intensity_scale)
{
  if (!photon_cpu_cache_wants(int(emit.pass))) {
    return;
  }
  const KernelPhotonMap *map = photon_caustics_pass_.kernel_map();
  /* The records and both grids' slot tables (table_mask + 2 starts each). */
  const size_t map_bytes = (size_t(map->num_photons) + size_t(map->num_volume_photons)) *
                               sizeof(KernelPhoton) +
                           (size_t(map->table_mask) + 2) * sizeof(uint) +
                           ((map->num_volume_photons > 0) ?
                                (size_t(map->volume_table_mask) + 2) * sizeof(uint) :
                                0);
  if (photon_cpu_cache_max_ == 0) {
    /* As many maps as an eighth of the free host memory holds (the GPU's map share), at least
     * PHOTON_CACHE_MIN_PASSES where half of it holds them, with room for passes that store a
     * quarter more. CYCLES_PHOTON_CPU_MEMORY sets the host budget (photon_cpu_max_stored()). */
    size_t available = 0;
    if (const char *budget_mb = getenv("CYCLES_PHOTON_CPU_MEMORY")) {
      available = size_t(std::max(atoll(budget_mb), 1LL)) << 20;
    }
    else {
      available = system_available_ram();
      if (available == 0) {
        available = system_physical_ram() / 2;
      }
    }
    const size_t per_map = max(map_bytes + map_bytes / 4, size_t(1));
    size_t num = std::min(std::max(available / 8 / per_map, size_t(PHOTON_CACHE_MIN_PASSES)),
                          size_t(photon_caustics_cache_max_passes()));
    while (num > 0 && num * per_map > available / 2) {
      num--;
    }
    photon_cpu_cache_max_ = (num > 0) ? int(num) : -1;
    photon_cpu_cache_planned_ = num * per_map;
    photon_cpu_cache_used_ = 0;
    LOG_INFO << "Caustic photons: map cache for the first " << num << " passes (maps of "
             << string_human_readable_size(map_bytes) << ", "
             << string_human_readable_size(photon_cpu_cache_planned_) << " planned)";
    if (num == 0) {
      return;
    }
  }
  if (int(photon_cpu_cache_.size()) >= photon_cpu_cache_max_) {
    return;
  }
  if (photon_cpu_cache_used_ + map_bytes > photon_cpu_cache_planned_) {
    /* Later passes can store several times more than the first, which the plan was sized from
     * (Volume Caustics with Volume Bounces 3 or more, whose first pass's volume budget is lower):
     * keep no more maps than the planned memory holds, as the GPU's cache_fits() (M3.GF, gate
     * review B-m3). The passes not kept are traced again where a render needs them. */
    LOG_INFO << "Caustic photons: pass " << emit.pass << "'s map ("
             << string_human_readable_size(map_bytes) << ") doesn't fit in the map cache's "
             << string_human_readable_size(photon_cpu_cache_planned_ - photon_cpu_cache_used_)
             << " left: the cache keeps its " << photon_cpu_cache_.size() << " maps";
    photon_cpu_cache_max_ = max(int(photon_cpu_cache_.size()), 1);
    return;
  }
  unique_ptr<PhotonCPUCachedMap> entry = make_unique<PhotonCPUCachedMap>();
  entry->pass = emit.pass;
  entry->seed = emit.seed;
  entry->num_paths = num_paths;
  entry->volume_store_probability = emit.volume_store_probability;
  entry->radius = radius;
  entry->intensity_scale = intensity_scale;
  /* The whole pass's (photon_pass_volume_count(), M3.5.GF): a pass that kept its first paths'
   * photons has its light, and its volume photons, scaled by intensity_scale. */
  entry->num_volume = (intensity_scale > 1.0f) ?
                          size_t(double(map->num_volume_photons) * double(intensity_scale) + 0.5) :
                          map->num_volume_photons;
  photon_caustics_pass_.copy_map(entry->map);
  photon_cpu_cache_.push_back(std::move(entry));
  photon_cpu_cache_used_ += map_bytes;
  LOG_DEBUG << "Caustic photons: pass " << emit.pass << " kept in the map cache ("
            << photon_cpu_cache_.size() << " of " << photon_cpu_cache_max_ << " maps, "
            << string_human_readable_size(map_bytes) << "; "
            << string_human_readable_size(photon_cpu_cache_used_) << " of "
            << string_human_readable_size(photon_cpu_cache_planned_) << " planned)";
}

void PathTrace::photon_caustics_free_host_memory()
{
  photon_cpu_cache_.clear();
  photon_cpu_cache_max_ = 0;
  photon_cpu_cache_planned_ = 0;
  photon_cpu_cache_used_ = 0;
  photon_cache_positions_ = vector<float3>();
  photon_cache_positions_valid_ = false;
  photon_cache_generation_ = ~uint64_t(0);
  photon_caustics_buffer_ = vector<KernelPhoton>();
  photon_caustics_pass_.free_memory();
}

void PathTrace::path_trace_photon_caustics(RenderWork &render_work)
{
  const int start_sample = render_work.path_trace.start_sample;
  const int num_samples = render_work.path_trace.num_samples;
  const int sample_offset = render_work.path_trace.sample_offset;
  const int num_paths = photon_caustics_params_.num_photons;

  LOG_DEBUG << "Will path trace " << num_samples << " samples with caustic photons at the "
            << "resolution divider " << render_work.resolution_divider;

  const double start_time = time_dt();
  thread_capture_fp_settings();

  PathTraceWork *path_trace_work = path_trace_works_[0].get();
  /* The denoiser may have changed since the photon memory was reserved (M3.GF). */
  path_trace_work->photon_set_denoiser_room(photon_caustics_denoiser_room());
  photon_caustics_pass_.update_lights(device_scene_, photon_caustics_params_);
  /* The first radius, for a render from its first pass (also after a reset): with Radius Mode
   * Auto from pass 1's photons, below. A render without pass 1 takes the auto radius's fallbacks.
   */
  const bool radius_auto = photon_caustics_params_.radius_auto;
  if (start_sample == sample_offset || photon_caustics_first_radius_ <= 0.0f) {
    photon_caustics_first_radius_ = 0.0f;
    if (!radius_auto || start_sample != sample_offset) {
      photon_caustics_set_first_radius({});
    }
  }
  /* On the GPU the photon map is built on the device (PhotonCausticsGPU). */
  const bool map_on_device = path_trace_work->photon_map_on_device();
  PhotonPassGPUStats device_totals;
  /* The photon budget under Noise Threshold: the passes of interval 0 mark the caustic pixels, which
   * are counted after each of its works (photon_pass_paths()); later works need neither. */
  const int first_pass = start_sample - sample_offset + 1;
  const int mark_last_pass = photon_budget_mark_last_pass();
  photon_budget_last_pass_ = 0;
  bool count_pixels = false;
  if (!photon_budget_active() || first_pass > mark_last_pass) {
    /* No marks in this work (also not stale ones of an earlier buffer on the device). */
    path_trace_work->photon_begin_caustic_pixels(false, 0);
  }
  else {
    count_pixels = path_trace_work->photon_begin_caustic_pixels(first_pass == 1, mark_last_pass);
    if (!count_pixels) {
      if (!photon_budget_no_memory_logged_) {
        LOG_WARNING << "Caustic photons: the photon budget has no marks of caustic pixels (no "
                    << "memory for them): every pass traces Photons";
        photon_budget_no_memory_logged_ = true;
      }
      /* No counts from this work, so none for the rest of the render: every pass traces N. */
      photon_budget_marked_ = -1;
    }
  }
  /* Photon paths traced in this work. */
  int64_t work_paths = 0;

  /* One photon pass per sample, each with its own grid and radius, as in the validated
   * estimator: pass k gathers with r_k^2 = r_1^2 * (C_k / N)^(alpha - 1)
   * (photon_caustics_pass_radius()). */
  PathTraceWork::RenderStatistics statistics;
  double photon_time = 0.0;
  size_t num_stored = 0;
  size_t num_stored_volume = 0;
  size_t num_capped = 0;
  float min_volume_store_probability = 1.0f;
  int num_rendered = 0;
  int num_calls = 0;

  /* The map cache (photon_cache_begin()). With Radius Mode Auto the radius follows the resolution
   * divider: the same in rendered pixels (the auto radius is the full resolution's,
   * photon_caustics_auto_radius()), so also the viewport's Pixel Size and the DLSS upscale. A Fixed
   * radius is in metres: as in a final render, only scaled by the divider over the final one while
   * the viewport starts again after a change (navigation), with fewer paths then. Above the final
   * divider a pass that isn't kept traces Photons / divider^2 paths, the same per divided pixel, and
   * isn't kept. */
  photon_cache_begin(photon_caustics_params_.cache_generation);
  const float divider = max(render_work.resolution_divider, 1.0f);
  const float navigation = max(render_work.denoised_resolution_divider /
                                   float(max(render_scheduler_.get_pixel_size(), 1)),
                               1.0f);
  const bool final_divider = navigation <= 1.0f;
  const float radius_scale = radius_auto ? divider : navigation;
  LOG_DEBUG << "Caustic photons: radius x " << radius_scale << " (Radius Mode "
            << (radius_auto ? "Auto, the resolution divider " : "Fixed, the navigation divider ")
            << (radius_auto ? divider : navigation) << "), pass " << first_pass << "'s radius "
            << string_printf("%.9g", photon_caustics_pass_radius(first_pass) * radius_scale);
  const auto navigation_paths = [&](const int pass_paths) {
    return final_divider ? pass_paths :
                           max(int(double(pass_paths) / double(navigation * navigation)), 1);
  };
  const uint scene_seed = uint(device_scene_->data.integrator.seed);
  const int max_volume_bounces = device_scene_->data.integrator.max_volume_bounce - 1;
  /* Passes from the map cache, and photon paths traced, in this work; kept grids built again and
   * kept, and of them those that were too coarse (PHOTON_CACHE_REBUILDS_PER_CALL). */
  int num_cached = 0;
  int64_t traced_paths = 0;
  int num_rebuilt = 0;
  int coarse_rebuilds = 0;

  /* On the GPU one render call renders several samples (PhotonCausticsGPU): their passes are
   * traced first, each into a map of its own, as many as the device's map memory holds, and the
   * samples then render together, each gathering from its own pass's map. A pass whose map didn't
   * fit beside the others is the first map of the next call. */
  const int max_device_maps = map_on_device ? path_trace_work->photon_max_device_maps() : 1;
  bool device_pass_waiting = false;
  /* A kept pass waiting for room in the next call (its emission and volume budget set already). */
  bool cached_waiting = false;
  KernelPhotonEmit waiting_emit;
  int waiting_paths = 0;
  /* The emitter arrays are uploaded before the work's first trace. */
  bool emitters_uploaded = false;
  PhotonPassGPUStats stats;
  /* Cancel checks (M3.VPF): the loops below and the photon traces check for a cancel
   * (PathTrace::cancel()), in an interactive session at least every PHOTON_CANCEL_CHUNK_PATHS
   * paths (final renders between their batches), and stop: a pass whose
   * trace stopped part way, or passes set up but not yet rendered, are abandoned. The longest span
   * without a check is logged per work. The camera samples check on their own (restart()). */
  photon_cancel_check_.begin(
      &render_cancel_.is_requested, photon_caustics_params_.interactive, time_dt());
  path_trace_work->photon_set_cancel_check(&photon_cancel_check_);
  /* The volume budget's state before each pass of this work set its own (photon_last_volume_ and
   * PhotonCausticsPass's), so that passes set up but not rendered give it back (below): a later
   * work that goes on from the first of them sets the same budgets as without the cancel. */
  struct PassBudgetState {
    bool saved = false;
    size_t last_volume = 0;
    PhotonCausticsPass::VolumeBudgetState budget;
  };
  vector<PassBudgetState> pass_budget_states;
  const auto save_pass_budget = [&](const int pass) {
    const size_t k = size_t(pass - first_pass);
    if (pass_budget_states.size() <= k) {
      pass_budget_states.resize(k + 1);
    }
    if (!pass_budget_states[k].saved) {
      pass_budget_states[k] = {
          true, photon_last_volume_, photon_caustics_pass_.volume_budget_state()};
    }
  };
  /* The volume budget of a pass follows the volume photons its previous pass stored
   * (photon_last_volume_, one count for both devices, kept across works): each pass's map is built
   * (or a kept one added) before the next pass's budget is set, so a pass's volume photons don't
   * depend on where the scheduler's works begin (render timing). */
  for (int i = 0; map_on_device && i < num_samples;) {
    /* Only an instant cancel stops here, as in the work's own sample loop: after the user's Esc
     * the scheduled samples finish, since the scheduler has already counted them. */
    if (photon_cancel_check_.requested(time_dt(), "render call start") ||
        path_trace_work->get_device()->have_error())
    {
      break;
    }
    const double photon_start_time = time_dt();
    path_trace_work->photon_begin_device_maps();
    int num_maps = 0;
    bool failed = false;
    while (num_maps < max_device_maps && i + num_maps < num_samples) {
      const int sample = start_sample + i + num_maps;
      const int pass = sample - sample_offset + 1;
      if (!device_pass_waiting || cached_waiting) {
        int pass_paths = 0;
        KernelPhotonEmit emit;
        if (cached_waiting) {
          emit = waiting_emit;
          pass_paths = waiting_paths;
        }
        else {
          pass_paths = photon_pass_paths(pass);
          save_pass_budget(pass);
          photon_caustics_pass_.update_volume_budget(
              pass, pass_paths, max_volume_bounces, photon_last_volume_);
          emit = photon_caustics_pass_.emit_params(pass, sample, scene_seed, pass_paths);
        }
        device_pass_waiting = false;
        cached_waiting = false;
        /* A kept map of this pass. */
        const bool kept = path_trace_work->photon_cache_has(emit, pass_paths) &&
                          photon_cache_first_radius(pass, emit);
        if (kept) {
          const int added = path_trace_work->photon_add_cached_map(
              emit,
              pass_paths,
              photon_caustics_pass_radius(pass) * radius_scale,
              final_divider,
              final_divider && coarse_rebuilds < PHOTON_CACHE_REBUILDS_PER_CALL,
              stats);
          num_rebuilt += stats.num_rebuilt;
          coarse_rebuilds += stats.rebuilt_coarse ? 1 : 0;
          if (added == 0) {
            /* No room beside the call's other maps (a grid built again): the next call's. */
            device_pass_waiting = true;
            cached_waiting = true;
            waiting_emit = emit;
            waiting_paths = pass_paths;
            break;
          }
          if (added > 0) {
            photon_last_volume_ = stats.num_volume_pass;
            min_volume_store_probability = min(min_volume_store_probability,
                                               emit.volume_store_probability);
            num_stored += stats.num_stored;
            num_stored_volume += stats.num_volume;
            device_totals.build_time += stats.build_time;
            device_totals.accel_time += stats.accel_time;
            num_cached++;
            num_maps++;
            if (photon_cancel_check_.requested(time_dt(), "kept map")) {
              break;
            }
            continue;
          }
          /* It can't be added (no memory to build its grid again): traced. */
        }
        /* Traced: with Photons / divider^2 paths while the scene is being edited. */
        const int trace_paths = kept ? pass_paths : navigation_paths(pass_paths);
        if (trace_paths != pass_paths) {
          photon_caustics_pass_.set_volume_budget_paths(trace_paths);
          emit = photon_caustics_pass_.emit_params(pass, sample, scene_seed, trace_paths);
        }
        min_volume_store_probability = min(min_volume_store_probability,
                                           photon_caustics_pass_.volume_store_probability());
        const bool cache = photon_caustics_params_.use_cache && !kept && final_divider &&
                           trace_paths == photon_caustics_params_.num_photons &&
                           path_trace_work->photon_cache_wants(pass);
        /* With Radius Mode Auto pass 1 is traced before its radius is known: a placeholder. */
        const bool first_auto = radius_auto && pass == 1;
        KernelPhotonMap map_params = photon_caustics_pass_.map_params(
            first_auto ? 1.0f : photon_caustics_pass_radius(pass) * radius_scale);
        /* Noise Threshold's probe test (M3.STF): the map's weight by its paths (a kept map's is
         * the one it was traced with). */
        map_params.nt_weight = photon_nt_map_weight(trace_paths);
        if (!path_trace_work->photon_pass_device(
                emit, !emitters_uploaded, trace_paths, map_params, stats, cache))
        {
          failed = true;
          break;
        }
        emitters_uploaded = true;
        if (stats.cancelled) {
          /* Stopped part way for a cancel: abandoned (the render call ends below). */
          break;
        }
        traced_paths += trace_paths;
        if (first_auto) {
          /* The first radius from this pass's photons, for its map. */
          vector<float3> positions;
          path_trace_work->photon_device_surface_positions(positions);
          photon_caustics_set_first_radius(positions);
          if (cache) {
            photon_cache_positions_ = std::move(positions);
            photon_cache_positions_seed_ = emit.seed;
            photon_cache_positions_valid_ = true;
          }
          path_trace_work->photon_set_device_pending_radius(photon_caustics_pass_radius(pass) *
                                                            radius_scale);
        }
      }
      if (!path_trace_work->photon_build_device_map(stats)) {
        /* No room beside the call's other maps: this pass waits for the next call. */
        failed = (num_maps == 0) || path_trace_work->get_device()->have_error();
        device_pass_waiting = !failed;
        break;
      }
      device_pass_waiting = false;
      /* The whole pass's volume photons, also where it kept only its first paths' (M3.5.GF). */
      photon_last_volume_ = stats.num_volume_pass;
      num_stored += stats.num_stored;
      num_stored_volume += stats.num_volume;
      num_capped += stats.num_capped;
      device_totals.num_dropped += stats.num_dropped;
      device_totals.path_max = max(device_totals.path_max, stats.path_max);
      device_totals.num_retraced += stats.num_retraced;
      device_totals.trace_time += stats.trace_time;
      device_totals.build_time += stats.build_time;
      device_totals.accel_time += stats.accel_time;
      LOG_TRACE << "Caustic photon pass " << pass << " (GPU): " << stats.num_paths
                << " photon paths traced in " << stats.trace_time << " s, " << stats.num_stored
                << " photons stored, grid in " << stats.build_time << " s, " << stats.num_capped
                << " paths at the per-path limit, at most " << stats.path_max
                << " photons per path, the photons of " << stats.paths_kept << " paths kept, "
                << stats.num_retraced << " retraces (batches or the whole pass; their time counted)";
      if (stats.num_volume != 0) {
        LOG_TRACE << "Caustic photon pass " << pass << " (GPU): " << stats.num_volume
                  << " of them volume photons (stored with probability "
                  << photon_caustics_pass_.volume_store_probability() << "), beam AS in "
                  << stats.accel_time << " s (part of the grid's time), " << stats.accel_bytes
                  << " bytes";
      }
      if (stats.num_dropped != 0 && !photon_caustics_dropped_logged_) {
        /* The photon memory holds fewer photons than the pass stores: its first paths are kept,
         * their light scaled to the whole pass (PhotonCausticsGPU::trace_pass()). */
        LOG_WARNING
            << "Caustic photons: pass " << pass << " stored "
            << stats.num_stored + stats.num_dropped
            << " photons, more than the GPU's memory for photons holds: the photons of its "
            << "first " << stats.paths_kept << " of " << stats.num_paths
            << " paths are kept, scaled to the pass";
        photon_caustics_dropped_logged_ = true;
      }
      num_maps++;
      if (photon_cancel_check_.requested(time_dt(), "GPU pass end and grid")) {
        break;
      }
    }
    if (failed || render_cancel_.is_requested) {
      break;
    }
    /* The passes traced without round trips, checked once for the call. */
    PhotonPassGPUStats fast_stats;
    const int num_good = path_trace_work->photon_finish_device_maps(fast_stats);
    if (path_trace_work->get_device()->have_error()) {
      break;
    }
    /* finish_maps() waited for the passes traced without round trips: a check, and a cancel
     * abandons the call's maps (not rendered). */
    if (photon_cancel_check_.requested(time_dt(), "passes without round trips")) {
      break;
    }
    if (num_good < num_maps) {
      /* The passes from the first one that needs the synchronous trace on are traced again by the
       * next call (the same photons: a pass's photons depend only on its pass and paths), kept
       * ones added again. */
      num_maps = num_good;
      device_pass_waiting = false;
      cached_waiting = false;
    }
    num_stored += fast_stats.num_stored;
    num_capped += fast_stats.num_capped;
    device_totals.num_fast += fast_stats.num_fast;
    device_totals.path_max = max(device_totals.path_max, fast_stats.path_max);
    device_totals.trace_time += fast_stats.trace_time;
    photon_time += time_dt() - photon_start_time;
    if (num_maps == 0) {
      continue;
    }
    path_trace_work->photon_use_device_maps(
        start_sample + i, photon_footprint_per_radius(), photon_caustics_params_.interactive);
    path_trace_work->render_samples(statistics, start_sample + i, num_maps, sample_offset);
    photon_cancel_check_.restart(time_dt());
    num_rendered += num_maps;
    num_calls++;
    i += num_maps;
  }

  /* On the CPU a pass keeps at most the photons the host memory for photons holds. */
  const size_t max_cpu_photons = map_on_device ?
                                     0 :
                                     photon_cpu_max_stored(photon_caustics_buffer_.capacity() *
                                                               sizeof(KernelPhoton) +
                                                           photon_caustics_pass_.memory_size());
  if (!map_on_device) {
    LOG_DEBUG << "Caustic photons: at most " << max_cpu_photons << " photons kept per pass";
  }
  for (int i = 0; !map_on_device && i < num_samples; i++) {
    /* Only an instant cancel stops here, as in the work's own sample loop: after the user's Esc
     * the scheduled samples finish, since the scheduler has already counted them. */
    if (photon_cancel_check_.requested(time_dt(), "pass start") ||
        path_trace_work->get_device()->have_error())
    {
      break;
    }
    const int sample = start_sample + i;
    const int pass = sample - sample_offset + 1;

    const double photon_start_time = time_dt();
    const int pass_paths = photon_pass_paths(pass);
    save_pass_budget(pass);
    photon_caustics_pass_.update_volume_budget(
        pass, pass_paths, max_volume_bounces, photon_last_volume_);
    KernelPhotonEmit emit = photon_caustics_pass_.emit_params(
        pass, sample, scene_seed, pass_paths);
    /* Its grids may be built again and kept below. */
    PhotonCPUCachedMap *kept = const_cast<PhotonCPUCachedMap *>(
        photon_cpu_cache_find(emit, pass_paths));
    if (kept != nullptr && photon_cache_first_radius(pass, emit)) {
      /* A kept map: as it is up to the radius its grids were built for, else built again from its
       * photons (the same photons, in another order within a slot than a pass traced now). At the
       * final divider the grids built again are kept, also those far too coarse for the radius
       * (PHOTON_CACHE_HEADROOM, PHOTON_CACHE_COARSE). */
      const float radius = photon_caustics_pass_radius(pass) * radius_scale;
      const bool coarse = final_divider && coarse_rebuilds < PHOTON_CACHE_REBUILDS_PER_CALL &&
                          radius * PHOTON_CACHE_COARSE < kept->radius;
      if (final_divider && (radius > kept->radius || coarse)) {
        const float built = coarse ? radius : radius * PHOTON_CACHE_HEADROOM;
        photon_caustics_buffer_.clear();
        photon_caustics_buffer_.insert(
            photon_caustics_buffer_.end(), kept->map.photons.begin(), kept->map.photons.end());
        photon_caustics_buffer_.insert(photon_caustics_buffer_.end(),
                                       kept->map.volume_photons.begin(),
                                       kept->map.volume_photons.end());
        photon_caustics_pass_.build(photon_caustics_buffer_, built, kept->intensity_scale);
        photon_caustics_pass_.copy_map(kept->map);
        LOG_TRACE << "Caustic photons: pass " << pass << "'s kept grids built again for radius "
                  << built << " (" << (coarse ? "too coarse, " : "") << "was " << kept->radius
                  << ", gathers " << radius << ")";
        kept->radius = built;
        num_rebuilt++;
        coarse_rebuilds += coarse ? 1 : 0;
      }
      if (radius <= kept->radius) {
        photon_cpu_cache_map_ = kept->map.map;
        /* Noise Threshold's probe test (M3.STF): the map's weight by its paths. */
        photon_cpu_cache_map_.nt_weight = photon_nt_map_weight(pass_paths);
        PhotonCausticsPass::set_map_gather_radius(photon_cpu_cache_map_, radius);
        PhotonCausticsPass::set_map_footprint_radius(photon_cpu_cache_map_,
                                                     photon_footprint_per_radius());
        path_trace_work->set_photon_map(&photon_cpu_cache_map_);
        PhotonCausticsPass::log_gather_cap(photon_cpu_cache_map_,
                                           photon_caustics_params_.interactive);
      }
      else {
        photon_caustics_buffer_.clear();
        photon_caustics_buffer_.insert(
            photon_caustics_buffer_.end(), kept->map.photons.begin(), kept->map.photons.end());
        photon_caustics_buffer_.insert(photon_caustics_buffer_.end(),
                                       kept->map.volume_photons.begin(),
                                       kept->map.volume_photons.end());
        photon_caustics_pass_.build(photon_caustics_buffer_, radius, kept->intensity_scale);
        photon_caustics_pass_.set_footprint_radius(photon_footprint_per_radius());
        photon_caustics_pass_.set_nt_weight(photon_nt_map_weight(pass_paths));
        path_trace_work->set_photon_map(photon_caustics_pass_.kernel_map());
        PhotonCausticsPass::log_gather_cap(*photon_caustics_pass_.kernel_map(),
                                           photon_caustics_params_.interactive);
      }
      photon_last_volume_ = kept->num_volume;
      min_volume_store_probability = min(min_volume_store_probability,
                                         emit.volume_store_probability);
      num_stored += kept->map.photons.size() + kept->map.volume_photons.size();
      num_stored_volume += kept->map.volume_photons.size();
      num_cached++;
      photon_time += time_dt() - photon_start_time;
      /* The kept map's grids built again: a check (a cancel abandons the pass, not rendered). */
      if (photon_cancel_check_.requested(time_dt(), "kept map")) {
        break;
      }
      path_trace_work->photon_set_caustic_marking(count_pixels && pass <= mark_last_pass);
      path_trace_work->render_samples(statistics, sample, 1, sample_offset);
      photon_cancel_check_.restart(time_dt());
      num_rendered++;
      continue;
    }
    /* Traced: with Photons / divider^2 paths while the scene is being edited. */
    const int trace_paths = navigation_paths(pass_paths);
    if (trace_paths != pass_paths) {
      photon_caustics_pass_.set_volume_budget_paths(trace_paths);
      emit = photon_caustics_pass_.emit_params(pass, sample, scene_seed, trace_paths);
    }
    min_volume_store_probability = min(min_volume_store_probability,
                                       photon_caustics_pass_.volume_store_probability());
    const bool cache = photon_caustics_params_.use_cache && final_divider &&
                       trace_paths == photon_caustics_params_.num_photons &&
                       photon_cpu_cache_wants(pass);
    photon_caustics_buffer_.clear();
    /* Paths that ended with light left to store, having stored as many photons as one path can. */
    int num_capped_pass = 0;
    int paths_kept = trace_paths;
    if (emit.num_lights > 0) {
      num_capped_pass = path_trace_work->trace_photons(
          emit, trace_paths, max_cpu_photons, photon_caustics_buffer_, paths_kept);
    }
    if (photon_cancel_check_.requested(time_dt(), "CPU trace end")) {
      /* The photon trace stopped part way: no grid and no sample for this pass, nothing of it
       * counted. */
      break;
    }
    if (emit.num_lights > 0) {
      traced_paths += trace_paths;
    }
    if (radius_auto && pass == 1) {
      /* The first radius from this pass's photons. */
      vector<float3> positions;
      photon_caustics_first_surface_positions(photon_caustics_buffer_, positions);
      photon_caustics_set_first_radius(positions);
      if (cache) {
        photon_cache_positions_ = std::move(positions);
        photon_cache_positions_seed_ = emit.seed;
        photon_cache_positions_valid_ = true;
      }
    }
    float intensity_scale = 1.0f;
    if (emit.num_lights > 0 && paths_kept < trace_paths) {
      /* The host memory for photons holds fewer than the pass stores: the photons of its first
       * paths are kept, their light scaled to the whole pass, as on the GPU
       * (PhotonCausticsGPU::trace_pass()). */
      intensity_scale = (paths_kept > 0) ? float(trace_paths) / float(paths_kept) : 0.0f;
      if (!photon_caustics_dropped_logged_) {
        LOG_WARNING << "Caustic photons: pass " << pass << " stores more than the "
                    << max_cpu_photons
                    << " photons the host memory for photons holds: the photons of its first "
                    << paths_kept << " of " << trace_paths
                    << " paths are kept, scaled to the pass";
        photon_caustics_dropped_logged_ = true;
      }
    }
    num_stored += photon_caustics_buffer_.size();
    num_capped += num_capped_pass;
    LOG_TRACE << "Caustic photon pass " << pass << ": " << ((emit.num_lights > 0) ? trace_paths : 0)
              << " photon paths traced, " << photon_caustics_buffer_.size() << " photons stored, "
              << num_capped_pass << " paths ended with light left to store at the limit of "
              << PHOTON_MAX_STORED_PER_PATH << " stored surface photons or "
              << PHOTON_MAX_VOLUME_STORED_PER_PATH << " stored volume photons per path";
    /* CYCLES_PHOTON_DUMP=PREFIX writes each pass's photons to PREFIX_pass{k}.bin (raw KernelPhoton
     * records, 60 bytes each, in path order), for comparing photons between devices
     * (PhotonCausticsGPU writes the GPU's the same way). */
    if (const char *dump_prefix = getenv("CYCLES_PHOTON_DUMP")) {
      const string filename = string_printf("%s_pass%d.bin", dump_prefix, pass);
      if (FILE *f = fopen(filename.c_str(), "wb")) {
        fwrite(photon_caustics_buffer_.data(),
               sizeof(KernelPhoton),
               photon_caustics_buffer_.size(),
               f);
        fclose(f);
      }
    }
    const float radius = photon_caustics_pass_radius(pass) * radius_scale;
    photon_caustics_pass_.build(photon_caustics_buffer_, radius, intensity_scale);
    photon_caustics_pass_.set_footprint_radius(photon_footprint_per_radius());
    /* Noise Threshold's probe test (M3.STF): the map's weight by its traced paths. */
    photon_caustics_pass_.set_nt_weight(photon_nt_map_weight(trace_paths));
    path_trace_work->set_photon_map(photon_caustics_pass_.kernel_map());
    PhotonCausticsPass::log_gather_cap(*photon_caustics_pass_.kernel_map(),
                                       photon_caustics_params_.interactive);
    /* The whole pass's volume photons, also where the host memory kept only its first paths'
     * (M3.5.GF, gate review B-m2). */
    photon_last_volume_ = photon_pass_volume_count(
        photon_caustics_pass_.kernel_map()->num_volume_photons, trace_paths, paths_kept);
    num_stored_volume += photon_caustics_pass_.kernel_map()->num_volume_photons;
    if (photon_last_volume_ != 0) {
      LOG_TRACE << "Caustic photon pass " << pass << ": " << photon_last_volume_
                << " of them volume photons (stored with probability "
                << emit.volume_store_probability << ")";
    }
    if (cache) {
      photon_cpu_cache_store(emit, trace_paths, radius, intensity_scale);
    }
    photon_time += time_dt() - photon_start_time;
    /* The grid's build: a check (a cancel abandons the pass, not rendered; a map kept above is a
     * whole pass, as good as tracing it again). */
    if (photon_cancel_check_.requested(time_dt(), "CPU grid build")) {
      break;
    }

    path_trace_work->photon_set_caustic_marking(count_pixels && pass <= mark_last_pass);
    path_trace_work->render_samples(statistics, sample, 1, sample_offset);
    photon_cancel_check_.restart(time_dt());
    num_rendered++;
  }
  /* Passes set up but not rendered (a cancel): the volume budget as after the last rendered pass
   * (photon_last_volume_ and PhotonCausticsPass's state), so they count nowhere. */
  if (size_t(num_rendered) < pass_budget_states.size() && pass_budget_states[num_rendered].saved) {
    photon_last_volume_ = pass_budget_states[num_rendered].last_volume;
    photon_caustics_pass_.set_volume_budget_state(pass_budget_states[num_rendered].budget);
  }
  path_trace_work->photon_set_cancel_check(nullptr);
  if (photon_cancel_check_.num_checks > 0) {
    LOG_INFO << "Caustic photons: longest span without a cancel check "
             << string_printf("%.1f", 1000.0 * photon_cancel_check_.longest) << " ms ("
             << photon_cancel_check_.longest_what << ") in the photon passes ("
             << photon_cancel_check_.num_checks << " checks)";
  }
  path_trace_work->set_photon_map(nullptr);
  if (count_pixels) {
    path_trace_work->photon_set_caustic_marking(false);
    /* The caustic pixels. */
    uint64_t marked = 0;
    if (num_rendered > 0 && path_trace_work->photon_count_caustic_pixels(marked)) {
      photon_budget_count(first_pass, num_rendered, marked);
    }
  }
  /* For the adaptive filter after this work (photon_budget_filtered()). */
  photon_budget_last_pass_ = (num_rendered > 0) ? first_pass + num_rendered - 1 : 0;
  if (num_rendered > 0) {
    const int last_pass = first_pass + num_rendered - 1;
    work_paths = photon_cumulative_paths(last_pass) -
                 ((first_pass > 1) ? photon_cumulative_paths(first_pass - 1) : 0);
  }
  if (map_on_device) {
    path_trace_work->photon_clear_device_map();
    LOG_INFO << "Caustic photons (GPU): " << device_totals.trace_time << " s tracing, "
             << device_totals.build_time << " s building grids (of it "
             << device_totals.accel_time << " s the beam's acceleration structures), at most "
             << device_totals.path_max
             << " photons per path, " << device_totals.num_retraced
             << " batches or passes traced again, " << device_totals.num_dropped
             << " photons beyond the photon memory, " << device_totals.num_fast
             << " passes traced without round trips; " << num_calls
             << " render calls, maps per call: "
             << (num_calls ? double(num_rendered) / double(num_calls) : 0.0)
             << "; photon memory " << string_human_readable_size(path_trace_work->photon_device_memory());
  }

  const double work_time = time_dt() - start_time;
  work_balance_infos_[0].time_spent += work_time;
  work_balance_infos_[0].occupancy = statistics.occupancy;

  LOG_INFO << "Caustic photons: " << num_rendered << " passes, " << work_paths
           << " photon paths (Photons " << num_paths << "; "
           << photon_cumulative_paths(first_pass + max(num_rendered, 1) - 1)
           << " since the first pass), " << (num_rendered ? num_stored / num_rendered : 0)
           << " photons stored per pass, " << photon_time << " of " << work_time
           << " seconds spent on photons; " << num_cached << " passes from the map cache, "
           << traced_paths << " photon paths traced, resolution divider " << divider << "; "
           << num_rebuilt << " kept grids built again and kept, " << coarse_rebuilds
           << " of them too coarse";
  if (photon_caustics_params_.use_volume) {
    LOG_INFO << "Caustic photons: of these, "
             << (num_rendered ? num_stored_volume / num_rendered : 0)
             << " volume photons stored per pass, with probability down to "
             << min_volume_store_probability;
  }
  if (num_capped != 0) {
    /* What such a path would have stored further on is missing from the render. */
    LOG_INFO << "Caustic photons: " << num_capped
             << " photon paths ended with light left to store at the limit of "
             << PHOTON_MAX_STORED_PER_PATH << " stored surface photons or "
             << PHOTON_MAX_VOLUME_STORED_PER_PATH << " stored volume photons per path";
  }

  /* A device photon work renders its samples in render calls of at most max_device_maps()
   * samples, so the occupancy measured in them is tiny whatever the work's size, and the
   * scheduler would grow the next work by 0.7 / occupancy and predict its time divided by that
   * factor, while the photon passes keep their cost per sample however many samples a work has.
   * So report full occupancy, as the CPU does (PathTraceWorkCPU): works are then sized by the
   * measured time per sample, photons included, for Time Limit and the update interval. */
  render_scheduler_.report_path_trace_occupancy(render_work,
                                                map_on_device ? 1.0f : statistics.occupancy);
  render_scheduler_.report_path_trace_time(render_work, work_time, is_cancel_requested());
}

void PathTrace::adaptive_sample(RenderWork &render_work)
{
  if (!render_work.adaptive_sampling.filter) {
    return;
  }

  bool did_reschedule_on_idle = false;
  uint photon_num_active_pixels = 0;

  while (true) {
    LOG_DEBUG << "Will filter adaptive stopping buffer, threshold "
              << render_work.adaptive_sampling.threshold;
    if (render_work.adaptive_sampling.reset) {
      LOG_DEBUG << "Will re-calculate convergency flag for currently converged pixels.";
    }

    const double start_time = time_dt();

    uint num_active_pixels = 0;
    parallel_for_each(path_trace_works_, [&](unique_ptr<PathTraceWork> &path_trace_work) {
      const uint num_active_pixels_in_work =
          path_trace_work->adaptive_sampling_converge_filter_count_active(
              render_work.adaptive_sampling.threshold, render_work.adaptive_sampling.reset);
      if (num_active_pixels_in_work) {
        atomic_add_and_fetch_u(&num_active_pixels, num_active_pixels_in_work);
      }
    });

    render_scheduler_.report_adaptive_filter_time(
        render_work, time_dt() - start_time, is_cancel_requested());
    photon_num_active_pixels = num_active_pixels;

    if (num_active_pixels == 0) {
      LOG_DEBUG << "All pixels converged.";
      if (!render_scheduler_.render_work_reschedule_on_converge(render_work)) {
        break;
      }
      LOG_DEBUG << "Continuing with lower threshold.";
    }
    else if (did_reschedule_on_idle) {
      break;
    }
    else if (num_active_pixels < 128 * 128) {
      /* NOTE: The hardcoded value of 128^2 is more of an empirical value to keep GPU busy so that
       * there is no performance loss from the progressive noise floor feature.
       *
       * A better heuristic is possible here: for example, use maximum of 128^2 and percentage of
       * the final resolution. */
      if (!render_scheduler_.render_work_reschedule_on_idle(render_work)) {
        LOG_DEBUG << "Rescheduling is not possible: final threshold is reached.";
        break;
      }
      LOG_DEBUG << "Rescheduling lower threshold.";
      did_reschedule_on_idle = true;
    }
    else {
      break;
    }
  }
  if (photon_caustics_active()) {
    /* The photon budget under Noise Threshold: the pixels active for the next interval. */
    photon_budget_filtered(photon_num_active_pixels);
  }
}

void PathTrace::set_denoiser_params(const DenoiseParams &params)
{
  if (!params.use) {
    denoiser_.reset();
    render_scheduler_.set_denoiser_params(params);
    return;
  }

  GraphicsInteropDevice interop_device;
  if (display_) {
    interop_device = display_->graphics_interop_get_device();
  }

  Device *effective_denoise_device;
  Device *cpu_fallback_device = cpu_device_.get();
  const DenoiseParams effective_denoise_params = get_effective_denoise_params(
      denoise_device_, cpu_fallback_device, params, interop_device, effective_denoise_device);

  bool need_to_recreate_denoiser = false;
  if (denoiser_) {
    const DenoiseParams old_denoiser_params = denoiser_->get_params();

    const bool is_cpu_denoising = old_denoiser_params.type == DENOISER_OPENIMAGEDENOISE &&
                                  old_denoiser_params.use_gpu == false;
    const bool always_gpu_denoising = effective_denoise_params.type == DENOISER_DLSS ||
                                      effective_denoise_params.type == DENOISER_OPTIX;
    const bool requested_gpu_denoising = always_gpu_denoising ||
                                         (effective_denoise_params.type ==
                                              DENOISER_OPENIMAGEDENOISE &&
                                          effective_denoise_params.use_gpu == true);
    if (requested_gpu_denoising && is_cpu_denoising &&
        effective_denoise_device->info.type == DEVICE_CPU)
    {
      /* It won't be possible to use GPU denoising when according to user settings we have
       * only CPU as available denoising device. So we just exiting early to avoid
       * unnecessary denoiser recreation or parameters update. */
      return;
    }

    const bool is_same_denoising_device_type = old_denoiser_params.use_gpu ==
                                               effective_denoise_params.use_gpu;
    /* Optix Denoiser is not supporting CPU devices, so use_gpu option is not
     * shown in the UI and changes in the option value should not be checked. */
    if (old_denoiser_params.type == effective_denoise_params.type &&
        (is_same_denoising_device_type || always_gpu_denoising))
    {
      denoiser_->set_params(effective_denoise_params);
    }
    else {
      need_to_recreate_denoiser = true;
    }
  }
  else {
    /* if there is no denoiser and param.use is true, then we need to create it. */
    need_to_recreate_denoiser = true;
  }

  if (need_to_recreate_denoiser) {
    denoiser_ = Denoiser::create(
        effective_denoise_device, cpu_fallback_device, effective_denoise_params, interop_device);

    if (denoiser_) {
      /* Only take into account the "immediate" cancel to have interactive rendering responding to
       * navigation as quickly as possible, but allow to run denoiser after user hit Escape key
       * while doing offline rendering. */
      denoiser_->is_cancelled_cb = [this]() { return render_cancel_.is_requested; };
    }
  }

  /* Use actual parameters, if available */
  if (denoise_device_ && denoiser_) {
    render_scheduler_.set_denoiser_params(denoiser_->get_params());
  }
  else {
    render_scheduler_.set_denoiser_params(effective_denoise_params);
  }
}

void PathTrace::set_adaptive_sampling(const AdaptiveSampling &adaptive_sampling)
{
  render_scheduler_.set_adaptive_sampling(adaptive_sampling);
  /* The photon budget's adaptive intervals (photon_pass_paths()). */
  photon_budget_adaptive_ = adaptive_sampling;
}

void PathTrace::cryptomatte_postprocess(const RenderWork &render_work)
{
  if (!render_work.cryptomatte.postprocess) {
    return;
  }
  LOG_DEBUG << "Perform cryptomatte work.";

  parallel_for_each(path_trace_works_, [&](unique_ptr<PathTraceWork> &path_trace_work) {
    path_trace_work->cryptomatte_postproces();
  });
}

void PathTrace::denoise(const RenderWork &render_work)
{
  if (!render_work.tile.denoise) {
    return;
  }

  if (!denoiser_) {
    /* Denoiser was not configured, so nothing to do here. */
    return;
  }

  LOG_DEBUG << "Perform denoising work.";

  const double start_time = time_dt();

  RenderBuffers *buffer_to_denoise = nullptr;
  bool allow_inplace_modification = false;

  Device *denoiser_device = denoiser_->get_denoiser_device();
  if (path_trace_works_.size() > 1 && denoiser_device && !big_tile_denoise_work_) {
    big_tile_denoise_work_ = PathTraceWork::create(denoiser_device, film_, device_scene_, nullptr);
  }

  if (big_tile_denoise_work_) {
    big_tile_denoise_work_->set_effective_buffer_params(
        render_state_.effective_big_tile_params,
        render_state_.effective_big_tile_params,
        render_state_.effective_denoised_big_tile_params,
        render_state_.effective_denoised_big_tile_params);

    buffer_to_denoise = big_tile_denoise_work_->get_render_buffers();
    buffer_to_denoise->reset(render_state_.effective_denoised_big_tile_params);

    copy_to_render_buffers(buffer_to_denoise);

    allow_inplace_modification = true;
  }
  else {
    DCHECK_EQ(path_trace_works_.size(), 1);

    buffer_to_denoise = path_trace_works_.front()->get_render_buffers();
  }

  /* Light Bender (D63), M3.5.QSP: the OptiX denoiser keeps the color above its input clamp
   * while the caustic photon pass renders. */
  denoiser_->set_photon_caustics_active(photon_caustics_active());

  if (denoiser_->denoise_buffer(render_state_.effective_big_tile_params,
                                render_state_.effective_denoised_big_tile_params,
                                buffer_to_denoise,
                                get_num_samples_in_buffer(),
                                allow_inplace_modification,
                                device_scene_->data.integrator.pixel_jitter))
  {
    render_state_.has_denoised_result = true;
  }

  render_scheduler_.report_denoise_time(render_work, time_dt() - start_time);
}

void PathTrace::denoise_volume_guiding_buffers(const RenderWork &render_work,
                                               const bool has_volume)
{
  if (!has_volume || !render_work.volume_guiding_denoise) {
    return;
  }

  LOG_DEBUG << "Denoise volume guiding buffers.";

  const double start_time = time_dt();

  /* TODO: in the multi-GPU case, we can denoise on one device and copy to the rest, instead of
   * denoising on each device separately. */
  parallel_for_each(path_trace_works_, [&](unique_ptr<PathTraceWork> &path_trace_work) {
    path_trace_work->denoise_volume_guiding_buffers();
  });

  render_scheduler_.report_volume_guiding_denoise_time(render_work, time_dt() - start_time);
}

void PathTrace::set_output_driver(unique_ptr<OutputDriver> driver)
{
  output_driver_ = std::move(driver);
}

void PathTrace::set_display_driver(unique_ptr<DisplayDriver> driver)
{
  /* The display driver is the source of the drawing context which might be used by
   * path trace works. Make sure there is no graphics interop using resources from
   * the old display, as it might no longer be available after this call. */
  destroy_gpu_resources();

  if (driver) {
    display_ = make_unique<PathTraceDisplay>(std::move(driver));
  }
  else {
    display_ = nullptr;
  }
}

void PathTrace::zero_display()
{
  if (display_) {
    display_->zero();
  }
}

void PathTrace::draw()
{
  if (!display_) {
    return;
  }

  did_draw_after_reset_ |= display_->draw();
}

void PathTrace::flush_display()
{
  if (!display_) {
    return;
  }

  display_->flush();
}

void PathTrace::update_display(const RenderWork &render_work)
{
  if (!render_work.display.update) {
    return;
  }

  if (!display_ && !output_driver_) {
    LOG_DEBUG << "Ignore display update.";
    return;
  }

  if (full_params_.width == 0 || full_params_.height == 0) {
    LOG_DEBUG << "Skipping PathTraceDisplay update due to 0 size of the render buffer.";
    return;
  }

  const double start_time = time_dt();

  if (output_driver_) {
    LOG_DEBUG << "Invoke buffer update callback.";

    const PathTraceTile tile(*this);
    output_driver_->update_render_tile(tile);
  }

  if (display_) {
    LOG_DEBUG << "Perform copy to GPUDisplay work.";

    const PassType pass_type = film_->get_display_pass();
    const bool show_denoised =
        ((render_work.display.use_denoised_result && has_denoised_result() &&
          big_tile_params_.get_pass_offset(pass_type, PassMode::DENOISED) != PASS_UNUSED) ||
         is_volume_guiding_pass(pass_type));

    const int texture_width = show_denoised ?
                                  render_state_.effective_denoised_big_tile_params.window_width :
                                  render_state_.effective_big_tile_params.window_width;
    const int texture_height = show_denoised ?
                                   render_state_.effective_denoised_big_tile_params.window_height :
                                   render_state_.effective_big_tile_params.window_height;
    if (!display_->update_begin(texture_width, texture_height)) {
      LOG_ERROR << "Error beginning GPUDisplay update.";
      return;
    }

    const PassMode pass_mode = show_denoised ? PassMode::DENOISED : PassMode::NOISY;

    /* TODO(sergey): When using multi-device rendering map the GPUDisplay once and copy data from
     * all works in parallel. */
    const int num_samples = get_num_samples_in_buffer();
    if (big_tile_denoise_work_ && render_state_.has_denoised_result) {
      big_tile_denoise_work_->copy_to_display(display_.get(), pass_mode, num_samples);
    }
    else {
      for (auto &&path_trace_work : path_trace_works_) {
        path_trace_work->copy_to_display(display_.get(), pass_mode, num_samples);
      }
    }

    display_->update_end();
  }

  render_scheduler_.report_display_update_time(render_work, time_dt() - start_time);
}

void PathTrace::rebalance(const RenderWork &render_work)
{
  if (!render_work.rebalance) {
    return;
  }

  const int num_works = path_trace_works_.size();

  if (num_works == 1) {
    LOG_DEBUG << "Ignoring rebalance work due to single device render.";
    return;
  }

  const double start_time = time_dt();

  if (LOG_IS_ON(LOG_LEVEL_DEBUG)) {
    LOG_DEBUG << "Perform rebalance work.";
    LOG_DEBUG << "Per-device path tracing time (seconds):";
    for (int i = 0; i < num_works; ++i) {
      LOG_DEBUG << path_trace_works_[i]->get_device()->info.description << ": "
                << work_balance_infos_[i].time_spent;
    }
  }

  const bool did_rebalance = work_balance_do_rebalance(work_balance_infos_);

  if (LOG_IS_ON(LOG_LEVEL_DEBUG)) {
    LOG_DEBUG << "Calculated per-device weights for works:";
    for (int i = 0; i < num_works; ++i) {
      LOG_DEBUG << path_trace_works_[i]->get_device()->info.description << ": "
                << work_balance_infos_[i].weight;
    }
  }

  if (!did_rebalance) {
    LOG_DEBUG << "Balance in path trace works did not change.";
    render_scheduler_.report_rebalance_time(render_work, time_dt() - start_time, false);
    return;
  }

  RenderBuffers big_tile_cpu_buffers(cpu_device_.get());
  big_tile_cpu_buffers.reset(render_state_.effective_big_tile_params);

  copy_to_render_buffers(&big_tile_cpu_buffers);

  render_state_.need_reset_params = true;
  update_work_buffer_params_if_needed(render_work);

  copy_from_render_buffers(&big_tile_cpu_buffers);

  render_scheduler_.report_rebalance_time(render_work, time_dt() - start_time, true);
}

void PathTrace::write_tile_buffer(const RenderWork &render_work)
{
  if (!render_work.tile.write) {
    return;
  }

  LOG_DEBUG << "Write tile result.";

  render_state_.tile_written = true;

  const bool has_multiple_tiles = tile_manager_.has_multiple_tiles();

  /* Write render tile result, but only if not using tiled rendering.
   *
   * Tiles are written to a file during rendering, and written to the software at the end
   * of rendering (wither when all tiles are finished, or when rendering was requested to be
   * canceled).
   *
   * Important thing is: tile should be written to the software via callback only once. */
  if (!has_multiple_tiles) {
    LOG_DEBUG << "Write tile result via buffer write callback.";
    tile_buffer_write();
  }
  /* Write tile to disk, so that the render work's render buffer can be re-used for the next tile.
   */
  else {
    LOG_DEBUG << "Write tile result to disk.";
    tile_buffer_write_to_disk();
  }
}

void PathTrace::finalize_full_buffer_on_disk(const RenderWork &render_work)
{
  if (!render_work.full.write) {
    return;
  }

  LOG_DEBUG << "Handle full-frame render buffer work.";

  if (!tile_manager_.has_written_tiles()) {
    LOG_DEBUG << "No tiles on disk.";
    return;
  }

  /* Make sure writing to the file is fully finished.
   * This will include writing all possible missing tiles, ensuring validness of the file. */
  tile_manager_.finish_write_tiles();

  /* NOTE: The rest of full-frame post-processing (such as full-frame denoising) will be done after
   * all scenes and layers are rendered by the Session (which happens after freeing Session memory,
   * so that we never hold scene and full-frame buffer in memory at the same time). */
}

void PathTrace::cancel()
{
  thread_scoped_lock lock(render_cancel_.mutex);

  /* With interactive denoisers like DLSS always render 1 complete sample,
   * otherwise interactivity becomes bad. Otherwise cancel immediately so
   * the main thread isn't blocked. */
  if (!render_scheduler_.is_denoiser_interactive() || get_num_samples_in_buffer() > 1) {
    render_cancel_.is_requested = true;
  }

  while (render_cancel_.is_rendering) {
    render_cancel_.condition.wait(lock);
  }

  render_cancel_.is_requested = false;

  if (display_) {
    display_->reset();
  }
}

int PathTrace::get_num_samples_in_buffer()
{
  return render_scheduler_.get_num_rendered_samples();
}

bool PathTrace::is_cancel_requested()
{
  if (render_cancel_.is_requested) {
    return true;
  }

  if (progress_ != nullptr) {
    if (progress_->get_cancel()) {
      return true;
    }
  }

  return false;
}

void PathTrace::tile_buffer_write()
{
  if (!output_driver_) {
    return;
  }

  const PathTraceTile tile(*this);
  output_driver_->write_render_tile(tile);
}

void PathTrace::tile_buffer_read()
{
  if (!device_scene_->data.bake.use) {
    return;
  }

  if (!output_driver_) {
    return;
  }

  /* Read buffers back from device. */
  parallel_for_each(path_trace_works_, [&](unique_ptr<PathTraceWork> &path_trace_work) {
    path_trace_work->copy_render_buffers_from_device();
  });

  /* Read (subset of) passes from output driver. */
  const PathTraceTile tile(*this);
  if (output_driver_->read_render_tile(tile)) {
    /* Copy buffers to device again. */
    parallel_for_each(path_trace_works_, [](unique_ptr<PathTraceWork> &path_trace_work) {
      path_trace_work->copy_render_buffers_to_device();
    });
  }
}

void PathTrace::tile_buffer_write_to_disk()
{
  /* Sample count pass is required to support per-tile partial results stored in the file. */
  DCHECK_NE(big_tile_params_.get_pass_offset(PASS_SAMPLE_COUNT), PASS_UNUSED);

  const int num_rendered_samples = render_scheduler_.get_num_rendered_samples();

  if (num_rendered_samples == 0) {
    /* The tile has zero samples, no need to write it. */
    return;
  }

  /* Get access to the CPU-side render buffers of the current big tile. */
  RenderBuffers *buffers;
  RenderBuffers big_tile_cpu_buffers(cpu_device_.get());

  if (path_trace_works_.size() == 1) {
    path_trace_works_[0]->copy_render_buffers_from_device();
    buffers = path_trace_works_[0]->get_render_buffers();
  }
  else {
    big_tile_cpu_buffers.reset(render_state_.effective_big_tile_params);
    copy_to_render_buffers(&big_tile_cpu_buffers);

    buffers = &big_tile_cpu_buffers;
  }

  /* Light Bender (D63), M3.5.QSPF-B: the layer's photon state goes into the file with its tiles,
   * for the full-frame denoise (process_full_buffer_from_disk()). */
  tile_manager_.set_photon_caustics_active(photon_caustics_active());

  if (!tile_manager_.write_tile(*buffers)) {
    device_->set_error("Error writing tile to file");
  }
}

void PathTrace::progress_update_if_needed(const RenderWork &render_work)
{
  if (progress_ != nullptr) {
    const int2 tile_size = get_render_tile_size();
    const uint64_t num_samples_added = uint64_t(tile_size.x) * tile_size.y *
                                       render_work.path_trace.num_samples;
    const int current_sample = render_scheduler_.get_total_rendered_samples();
    progress_->add_samples(num_samples_added, current_sample);
  }

  if (progress_update_cb) {
    progress_update_cb();
  }
}

void PathTrace::progress_set_status(const string &status, const string &substatus)
{
  if (progress_ != nullptr) {
    progress_->set_status(status, substatus);
  }
}

void PathTrace::copy_to_render_buffers(RenderBuffers *render_buffers)
{
  parallel_for_each(path_trace_works_,
                    [&render_buffers](unique_ptr<PathTraceWork> &path_trace_work) {
                      path_trace_work->copy_to_render_buffers(render_buffers);
                    });
  render_buffers->copy_to_device();
}

void PathTrace::copy_from_render_buffers(RenderBuffers *render_buffers)
{
  render_buffers->copy_from_device();
  parallel_for_each(path_trace_works_,
                    [&render_buffers](unique_ptr<PathTraceWork> &path_trace_work) {
                      path_trace_work->copy_from_render_buffers(render_buffers);
                    });
}

bool PathTrace::copy_render_tile_from_device()
{
  if (full_frame_state_.render_buffers) {
    /* Full-frame buffer is always allocated on CPU. */
    return true;
  }

  if (big_tile_denoise_work_ && render_state_.has_denoised_result) {
    return big_tile_denoise_work_->copy_render_buffers_from_device();
  }

  bool success = true;

  parallel_for_each(path_trace_works_, [&](unique_ptr<PathTraceWork> &path_trace_work) {
    if (!success) {
      return;
    }
    if (!path_trace_work->copy_render_buffers_from_device()) {
      success = false;
    }
  });

  return success;
}

static string get_layer_view_name(const RenderBuffers &buffers)
{
  string result;

  if (!buffers.params.layer.empty()) {
    result += string(buffers.params.layer);
  }

  if (!buffers.params.view.empty()) {
    if (!result.empty()) {
      result += ", ";
    }
    result += string(buffers.params.view);
  }

  return result;
}

void PathTrace::process_full_buffer_from_disk(string_view filename)
{
  LOG_DEBUG << "Processing full frame buffer file " << filename;

  progress_set_status("Reading full buffer from disk");

  RenderBuffers full_frame_buffers(cpu_device_.get());

  DenoiseParams denoise_params;
  /* Light Bender (D63), M3.5.QSPF-B: whether the photon pass rendered this file's layer. */
  bool file_photon_caustics_active = false;
  if (!tile_manager_.read_full_buffer_from_disk(
          filename, &full_frame_buffers, &denoise_params, &file_photon_caustics_active))
  {
    const string error_message = "Error reading tiles from file";
    if (progress_) {
      progress_->set_error(error_message);
      progress_->set_cancel(error_message);
    }
    else {
      LOG_ERROR << error_message;
    }
    return;
  }

  const string layer_view_name = get_layer_view_name(full_frame_buffers);

  render_state_.has_denoised_result = false;

  if (denoise_params.use && denoiser_ && !progress_->get_cancel()) {
    progress_set_status(layer_view_name, "Denoising");

    /* If GPU should be used is not based on file metadata. */
    denoise_params.use_gpu = render_scheduler_.is_denoiser_gpu_used();

    /* Re-use the denoiser as much as possible, avoiding possible device re-initialization.
     *
     * It will not conflict with the regular rendering as:
     *  - Rendering is supposed to be finished here.
     *  - The next rendering will go via Session's `run_update_for_next_iteration` which will
     *    ensure proper denoiser is used. */
    set_denoiser_params(denoise_params);

    /* Light Bender (D63), M3.5.QSP, M3.5.QSPF-B: as in denoise(), with the state the file recorded
     * when its layer rendered: Blender denoises every layer's file after all view layers have
     * rendered (BlenderSession::render_frame_finish()), when photon_caustics_active() is the last
     * layer's. */
    denoiser_->set_photon_caustics_active(file_photon_caustics_active);

    /* Number of samples doesn't matter too much, since the samples count pass will be used. */
    denoiser_->denoise_buffer(
        full_frame_buffers.params, full_frame_buffers.params, &full_frame_buffers, 0, false);

    render_state_.has_denoised_result = true;
  }

  full_frame_state_.render_buffers = &full_frame_buffers;

  progress_set_status(layer_view_name, "Finishing");

  /* Write the full result pretending that there is a single tile.
   * Requires some state change, but allows to use same communication API with the software. */
  tile_buffer_write();

  full_frame_state_.render_buffers = nullptr;
}

int PathTrace::get_num_render_tile_samples() const
{
  if (full_frame_state_.render_buffers) {
    return full_frame_state_.render_buffers->params.samples;
  }

  return render_scheduler_.get_num_rendered_samples();
}

bool PathTrace::get_render_tile_pixels(const PassAccessor &pass_accessor,
                                       const PassAccessor::Destination &destination)
{
  if (full_frame_state_.render_buffers) {
    return pass_accessor.get_render_tile_pixels(full_frame_state_.render_buffers, destination);
  }

  if (big_tile_denoise_work_ && render_state_.has_denoised_result) {
    /* Only use the big tile denoised buffer to access the denoised passes.
     * The guiding passes are allowed to be modified in-place for the needs of the denoiser,
     * so copy those from the original devices buffers. */
    if (pass_accessor.get_pass_access_info().mode == PassMode::DENOISED) {
      return big_tile_denoise_work_->get_render_tile_pixels(pass_accessor, destination);
    }
  }

  bool success = true;

  parallel_for_each(path_trace_works_, [&](unique_ptr<PathTraceWork> &path_trace_work) {
    if (!success) {
      return;
    }
    if (!path_trace_work->get_render_tile_pixels(pass_accessor, destination)) {
      success = false;
    }
  });

  return success;
}

bool PathTrace::set_render_tile_pixels(PassAccessor &pass_accessor,
                                       const PassAccessor::Source &source)
{
  bool success = true;

  parallel_for_each(path_trace_works_, [&](unique_ptr<PathTraceWork> &path_trace_work) {
    if (!success) {
      return;
    }
    if (!path_trace_work->set_render_tile_pixels(pass_accessor, source)) {
      success = false;
    }
  });

  return success;
}

int2 PathTrace::get_render_tile_size() const
{
  if (full_frame_state_.render_buffers) {
    return make_int2(full_frame_state_.render_buffers->params.window_width,
                     full_frame_state_.render_buffers->params.window_height);
  }

  const Tile &tile = tile_manager_.get_current_tile();
  return make_int2(tile.window_width, tile.window_height);
}

int2 PathTrace::get_render_tile_offset() const
{
  if (full_frame_state_.render_buffers) {
    return make_int2(0, 0);
  }

  const Tile &tile = tile_manager_.get_current_tile();
  return make_int2(tile.x + tile.window_x, tile.y + tile.window_y);
}

int2 PathTrace::get_render_size() const
{
  return tile_manager_.get_size();
}

const BufferParams &PathTrace::get_render_tile_params() const
{
  if (full_frame_state_.render_buffers) {
    return full_frame_state_.render_buffers->params;
  }

  return big_tile_params_;
}

bool PathTrace::has_denoised_result() const
{
  return render_state_.has_denoised_result;
}

void PathTrace::destroy_gpu_resources()
{
  /* Destroy any GPU resource which was used for graphics interop.
   * Need to have access to the PathTraceDisplay as it is the only source of drawing context which
   * is used for interop. */
  if (display_) {
    for (auto &&path_trace_work : path_trace_works_) {
      path_trace_work->destroy_gpu_resources(display_.get());
    }

    if (big_tile_denoise_work_) {
      big_tile_denoise_work_->destroy_gpu_resources(display_.get());
    }
  }
}

/* --------------------------------------------------------------------
 * Report generation.
 */

static const char *device_type_for_description(const DeviceType type)
{
  switch (type) {
    case DEVICE_NONE:
      return "None";

    case DEVICE_CPU:
      return "CPU";
    case DEVICE_CUDA:
      return "CUDA";
    case DEVICE_OPTIX:
      return "OptiX";
    case DEVICE_HIP:
      return "HIP";
    case DEVICE_HIPRT:
      return "HIPRT";
    case DEVICE_ONEAPI:
      return "oneAPI";
    case DEVICE_DUMMY:
      return "Dummy";
    case DEVICE_MULTI:
      return "Multi";
    case DEVICE_METAL:
      return "Metal";
  }

  return "UNKNOWN";
}

/* Construct description of the device which will appear in the full report. */
/* TODO(sergey): Consider making it more reusable utility. */
static string full_device_info_description(const DeviceInfo &device_info)
{
  string full_description = device_info.description;

  full_description += " (" + string(device_type_for_description(device_info.type)) + ")";

  if (device_info.display_device) {
    full_description += " (display)";
  }

  if (device_info.type == DEVICE_CPU) {
    full_description += " (" + to_string(device_info.cpu_threads) + " threads)";
  }

  full_description += " [" + device_info.id + "]";

  return full_description;
}

/* Construct string which will contain information about devices, possibly multiple of the devices.
 *
 * In the simple case the result looks like:
 *
 *   Message: Full Device Description
 *
 * If there are multiple devices then the result looks like:
 *
 *   Message: Full First Device Description
 *            Full Second Device Description
 *
 * Note that the newlines are placed in a way so that the result can be easily concatenated to the
 * full report. */
static string device_info_list_report(const string &message,
                                      const DeviceInfo &device_info,
                                      const bool show_hardware_raytracing)
{
  string result = "\n" + message + ": ";
  const string pad(message.length() + 2, ' ');

  if (device_info.multi_devices.empty()) {
    result += full_device_info_description(device_info) + "\n";
    if (show_hardware_raytracing) {
      result += pad +
                "  Hardware Ray-Tracing: " + (device_info.use_hardware_raytracing ? "On" : "Off") +
                "\n";
    }
    return result;
  }

  bool is_first = true;
  for (const DeviceInfo &sub_device_info : device_info.multi_devices) {
    if (!is_first) {
      result += pad;
    }

    result += full_device_info_description(sub_device_info) + "\n";
    if (show_hardware_raytracing) {
      result += pad + "  Hardware Ray-Tracing: " +
                (sub_device_info.use_hardware_raytracing ? "On" : "Off") + "\n";
    }

    is_first = false;
  }

  return result;
}

static string path_trace_devices_report(const vector<unique_ptr<PathTraceWork>> &path_trace_works)
{
  DeviceInfo device_info;
  device_info.type = DEVICE_MULTI;

  for (auto &&path_trace_work : path_trace_works) {
    device_info.multi_devices.push_back(path_trace_work->get_device()->info);
  }

  return device_info_list_report("Path tracing on", device_info, true);
}

static string denoiser_device_report(const Denoiser *denoiser)
{
  if (!denoiser) {
    return "";
  }

  if (!denoiser->get_params().use) {
    return "";
  }

  const Device *denoiser_device = denoiser->get_denoiser_device();
  if (!denoiser_device) {
    return "";
  }

  return device_info_list_report("Denoising on", denoiser_device->info, false);
}

string PathTrace::full_report() const
{
  string result = "Full path tracing report:\n";

  result += path_trace_devices_report(path_trace_works_);
  result += denoiser_device_report(denoiser_.get());

  /* Report from the render scheduler, which includes:
   * - Render mode (interactive, offline, headless)
   * - Adaptive sampling and denoiser parameters
   * - Breakdown of timing. */
  result += render_scheduler_.full_report();

  return result;
}

void PathTrace::set_guiding_params(const GuidingParams &guiding_params, const bool reset)
{
#if defined(WITH_PATH_GUIDING)
  if (guiding_params_.modified(guiding_params)) {
    guiding_params_ = guiding_params;

#  if !(OPENPGL_VERSION_MAJOR == 0 && OPENPGL_VERSION_MINOR <= 5)
#    define OPENPGL_USE_FIELD_CONFIG
#  endif

    if (guiding_params_.use) {
#  ifdef OPENPGL_USE_FIELD_CONFIG
      openpgl::cpp::FieldConfig field_config;
#  else
      PGLFieldArguments field_args;
#  endif
      switch (guiding_params_.type) {
        default:
        /* Parallax-aware von Mises-Fisher mixture models. */
        case GUIDING_TYPE_PARALLAX_AWARE_VMM: {
#  ifdef OPENPGL_USE_FIELD_CONFIG
          field_config.Init(
              PGL_SPATIAL_STRUCTURE_TYPE::PGL_SPATIAL_STRUCTURE_KDTREE,
              PGL_DIRECTIONAL_DISTRIBUTION_TYPE::PGL_DIRECTIONAL_DISTRIBUTION_PARALLAX_AWARE_VMM,
              guiding_params.deterministic);
#  else
          pglFieldArgumentsSetDefaults(
              field_args,
              PGL_SPATIAL_STRUCTURE_TYPE::PGL_SPATIAL_STRUCTURE_KDTREE,
              PGL_DIRECTIONAL_DISTRIBUTION_TYPE::PGL_DIRECTIONAL_DISTRIBUTION_PARALLAX_AWARE_VMM);
#  endif
          break;
        }
        /* Directional quad-trees. */
        case GUIDING_TYPE_DIRECTIONAL_QUAD_TREE: {
#  ifdef OPENPGL_USE_FIELD_CONFIG
          field_config.Init(
              PGL_SPATIAL_STRUCTURE_TYPE::PGL_SPATIAL_STRUCTURE_KDTREE,
              PGL_DIRECTIONAL_DISTRIBUTION_TYPE::PGL_DIRECTIONAL_DISTRIBUTION_QUADTREE,
              guiding_params.deterministic);
#  else
          pglFieldArgumentsSetDefaults(
              field_args,
              PGL_SPATIAL_STRUCTURE_TYPE::PGL_SPATIAL_STRUCTURE_KDTREE,
              PGL_DIRECTIONAL_DISTRIBUTION_TYPE::PGL_DIRECTIONAL_DISTRIBUTION_QUADTREE);
#  endif
          break;
        }
        /* von Mises-Fisher mixture models. */
        case GUIDING_TYPE_VMM: {
#  ifdef OPENPGL_USE_FIELD_CONFIG
          field_config.Init(PGL_SPATIAL_STRUCTURE_TYPE::PGL_SPATIAL_STRUCTURE_KDTREE,
                            PGL_DIRECTIONAL_DISTRIBUTION_TYPE::PGL_DIRECTIONAL_DISTRIBUTION_VMM,
                            guiding_params.deterministic);
#  else
          pglFieldArgumentsSetDefaults(
              field_args,
              PGL_SPATIAL_STRUCTURE_TYPE::PGL_SPATIAL_STRUCTURE_KDTREE,
              PGL_DIRECTIONAL_DISTRIBUTION_TYPE::PGL_DIRECTIONAL_DISTRIBUTION_VMM);
#  endif
          break;
        }
      }
#  ifdef OPENPGL_USE_FIELD_CONFIG
      field_config.SetSpatialStructureArgMaxDepth(16);
#  else
      field_args.deterministic = guiding_params.deterministic;
      reinterpret_cast<PGLKDTreeArguments *>(field_args.spatialSturctureArguments)->maxDepth = 16;
#  endif
      openpgl::cpp::Device *guiding_device = static_cast<openpgl::cpp::Device *>(
          device_->get_guiding_device());
      if (guiding_device) {
        guiding_sample_data_storage_ = make_unique<openpgl::cpp::SampleStorage>();
#  ifdef OPENPGL_USE_FIELD_CONFIG
        guiding_field_ = make_unique<openpgl::cpp::Field>(guiding_device, field_config);
#  else
        guiding_field_ = make_unique<openpgl::cpp::Field>(guiding_device, field_args);
#  endif
      }
      else {
        guiding_sample_data_storage_ = nullptr;
        guiding_field_ = nullptr;
      }
    }
    else {
      guiding_sample_data_storage_ = nullptr;
      guiding_field_ = nullptr;
    }
  }
  else if (reset) {
    if (guiding_field_) {
      guiding_field_->Reset();
    }
  }
#else
  (void)guiding_params;
  (void)reset;
#endif
}

void PathTrace::guiding_prepare_structures()
{
#if defined(WITH_PATH_GUIDING)
  const bool train = (guiding_params_.training_samples == 0) ||
                     (guiding_field_->GetIteration() < guiding_params_.training_samples);

  for (auto &&path_trace_work : path_trace_works_) {
    path_trace_work->guiding_init_kernel_globals(
        guiding_field_.get(), guiding_sample_data_storage_.get(), train);
  }

  if (train) {
    /* For training the guiding distribution we need to force the number of samples
     * per update to be limited, for reproducible results and reasonable training size.
     *
     * Idea: we could stochastically discard samples with a probability of 1/num_samples_per_update
     * we can then update only after the num_samples_per_update iterations are rendered. */
    render_scheduler_.set_limit_samples_per_update(4);
  }
  else {
    render_scheduler_.set_limit_samples_per_update(0);
  }
#endif
}

void PathTrace::guiding_update_structures()
{
#if defined(WITH_PATH_GUIDING)
  LOG_DEBUG << "Update path guiding structures";

  LOG_TRACE << "Number of surface samples: " << guiding_sample_data_storage_->GetSizeSurface();
  LOG_TRACE << "Number of volume samples: " << guiding_sample_data_storage_->GetSizeVolume();

  const size_t num_valid_samples = guiding_sample_data_storage_->GetSizeSurface() +
                                   guiding_sample_data_storage_->GetSizeVolume();

  /* we wait until we have at least 1024 samples */
  if (num_valid_samples >= 1024) {
    guiding_field_->Update(*guiding_sample_data_storage_);
    guiding_update_count++;

    LOG_TRACE << "Path guiding field valid: " << guiding_field_->Validate();

    guiding_sample_data_storage_->Clear();
  }
#endif
}

CCL_NAMESPACE_END
