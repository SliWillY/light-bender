/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "integrator/path_trace_work_cpu.h"

#include "device/cpu/kernel.h"
#include "device/device.h"

#ifdef WITH_CYCLES_DEBUG
#  include "kernel/film/write.h"
#endif

/* Light Bender: photon caustics. */
#include "kernel/camera/camera.h"
#include "kernel/integrator/path_state.h"

#include "integrator/pass_accessor_cpu.h"
#include "integrator/path_trace_display.h"
#include "integrator/photon_caustics.h"

#include "scene/scene.h"
#include "session/buffers.h"

#include "util/tbb.h"
#include "util/time.h"

CCL_NAMESPACE_BEGIN

/* Create TBB arena for execution of path tracing and rendering tasks. */
static inline tbb::task_arena local_tbb_arena_create(const Device *device)
{
  /* TODO: limit this to number of threads of CPU device, it may be smaller than
   * the system number of threads when we reduce the number of CPU threads in
   * CPU + GPU rendering to dedicate some cores to handling the GPU device. */
  return tbb::task_arena(device->info.cpu_threads);
}

/* Get ThreadKernelGlobalsCPU for the current thread. */
static inline ThreadKernelGlobalsCPU *kernel_thread_globals_get(
    vector<ThreadKernelGlobalsCPU> &kernel_thread_globals)
{
  const int thread_index = tbb::this_task_arena::current_thread_index();
  DCHECK_GE(thread_index, 0);
  DCHECK_LE(thread_index, kernel_thread_globals.size());

  return &kernel_thread_globals[thread_index];
}

PathTraceWorkCPU::PathTraceWorkCPU(Device *device,
                                   Film *film,
                                   DeviceScene *device_scene,
                                   const bool *cancel_requested_flag)
    : PathTraceWork(device, film, device_scene, cancel_requested_flag),
      kernels_photon_(Device::get_cpu_kernels(true)),
      kernels_photon_free_(Device::get_cpu_kernels(false)),
      /* Light Bender (D63), M3.11.T1: the copy with the direct caustic's classes. */
      kernels_photon_classes_(Device::get_cpu_kernels(true, true))
{
  DCHECK_EQ(device->info.type, DEVICE_CPU);
}

/* Light Bender (decision D94 A): the kernel's copy with the caustic photon pass while the pass
 * renders, else the copy without it. */
const CPUKernels &PathTraceWorkCPU::kernels() const
{
  const KernelData &data = device_scene_->data;
  if (!data.integrator.use_photon_caustics) {
    return kernels_photon_free_;
  }
  /* Light Bender (D63), M3.11.T1: a render with the direct caustic's pass or its test filter
   * traces and gathers with the copy that has the classes, by CUDADevice::use_photon_classes()'s
   * rule; every other photon render with the copy without their code, rounded as before them
   * (photon_caustics_features.h). The trace and the gathers of a render read the same data, so
   * they run the same copy. */
  const bool photon_classes = data.film.pass_caustics_direct != PASS_UNUSED ||
                              (data.integrator.photon_class_debug &
                               (PHOTON_CLASS_DEBUG_KEEP_DIRECT |
                                PHOTON_CLASS_DEBUG_KEEP_INDIRECT)) != 0;
  return photon_classes ? kernels_photon_classes_ : kernels_photon_;
}

void PathTraceWorkCPU::init_execution()
{
  /* Acquire thread globals, updating all data pointers. */
  kernel_thread_globals_ = device_->acquire_cpu_kernel_thread_globals();
}

void PathTraceWorkCPU::deinit_execution()
{
  device_->release_cpu_kernel_thread_globals();
  kernel_thread_globals_ = nullptr;
}

void PathTraceWorkCPU::render_samples(RenderStatistics &statistics,
                                      const int start_sample,
                                      const int samples_num,
                                      const int sample_offset)
{
  const int64_t image_width = effective_buffer_params_.width;
  const int64_t image_height = effective_buffer_params_.height;
  const int64_t total_pixels_num = image_width * image_height;

  if (device_->profiler.active()) {
    for (ThreadKernelGlobalsCPU &kernel_globals : *kernel_thread_globals_) {
      kernel_globals.start_profiling();
    }
  }

  tbb::task_arena local_arena = local_tbb_arena_create(device_);
  local_arena.execute([&]() {
    parallel_for(int64_t(0), total_pixels_num, [&](int64_t work_index) {
      if (is_cancel_requested()) {
        return;
      }

      const int y = work_index / image_width;
      const int x = work_index - y * image_width;

      KernelWorkTile work_tile;
      work_tile.x = effective_buffer_params_.full_x + x;
      work_tile.y = effective_buffer_params_.full_y + y;
      work_tile.w = 1;
      work_tile.h = 1;
      work_tile.start_sample = start_sample;
      work_tile.sample_offset = sample_offset;
      work_tile.num_samples = 1;
      work_tile.offset = effective_buffer_params_.offset;
      work_tile.stride = effective_buffer_params_.stride;
      /* Light Bender (D63), M3.STF: unused on the CPU (the kernel globals' photon map). */
      work_tile.photon_maps = 0;

      ThreadKernelGlobalsCPU *kernel_globals = kernel_thread_globals_get(*kernel_thread_globals_);

      render_samples_full_pipeline(kernel_globals, work_tile, samples_num);
    });
  });
  if (device_->profiler.active()) {
    for (ThreadKernelGlobalsCPU &kernel_globals : *kernel_thread_globals_) {
      kernel_globals.stop_profiling();
    }
  }

  statistics.occupancy = 1.0f;
}

void PathTraceWorkCPU::render_samples_full_pipeline(ThreadKernelGlobalsCPU *kernel_globals,
                                                    const KernelWorkTile &work_tile,
                                                    const int samples_num)
{
  /* Light Bender (decision D94 A): the kernel's copy for this scene. */
  const CPUKernels &kernels_ = kernels();
  const bool has_bake = device_scene_->data.bake.use;

  IntegratorStateCPU integrator_states[2];

  IntegratorStateCPU *state = &integrator_states[0];
  IntegratorStateCPU *shadow_catcher_state = nullptr;

  if (device_scene_->data.integrator.has_shadow_catcher) {
    shadow_catcher_state = &integrator_states[1];
    path_state_init_queues(shadow_catcher_state);
  }

  KernelWorkTile sample_work_tile = work_tile;
  float *render_buffer = buffers_->buffer.data();

  fast_timer render_timer;

  for (int sample = 0; sample < samples_num; ++sample) {
    if (is_cancel_requested()) {
      break;
    }

    if (has_bake) {
      if (!kernels_.integrator_init_from_bake(
              kernel_globals, state, &sample_work_tile, render_buffer))
      {
        break;
      }
    }
    else {
      if (!kernels_.integrator_init_from_camera(
              kernel_globals, state, &sample_work_tile, render_buffer))
      {
        break;
      }
    }

#if defined(WITH_PATH_GUIDING)
    if (kernel_globals->data.integrator.train_guiding) {
      assert(kernel_globals->opgl_path_segment_storage);
      assert(kernel_globals->opgl_path_segment_storage->GetNumSegments() == 0);

      kernels_.integrator_megakernel(kernel_globals, state, render_buffer);

      /* Push the generated sample data to the global sample data storage. */
      guiding_push_sample_data_to_global_storage(kernel_globals, state, render_buffer);

      /* No training for shadow catcher paths. */
      if (shadow_catcher_state) {
        kernel_globals->data.integrator.train_guiding = false;
        kernels_.integrator_megakernel(kernel_globals, shadow_catcher_state, render_buffer);
        kernel_globals->data.integrator.train_guiding = true;
      }
    }
    else
#endif
    {
      kernels_.integrator_megakernel(kernel_globals, state, render_buffer);
      if (shadow_catcher_state) {
        kernels_.integrator_megakernel(kernel_globals, shadow_catcher_state, render_buffer);
      }
    }

    if (kernel_globals->data.film.pass_render_time != PASS_UNUSED) {
      uint64_t time;
      if (render_timer.lap(time)) {
        ccl_global float *buffer = render_buffer + (uint64_t)state->path.render_pixel_index *
                                                       kernel_globals->data.film.pass_stride;
        *(buffer + kernel_globals->data.film.pass_render_time) += float(time);
      }
    }
    ++sample_work_tile.start_sample;
  }
}

void PathTraceWorkCPU::copy_to_display(PathTraceDisplay *display,
                                       PassMode pass_mode,
                                       const int num_samples)
{
  half4 *rgba_half = display->map_texture_buffer();
  if (!rgba_half) {
    /* TODO(sergey): Look into using copy_to_display() if mapping failed. Might be needed for
     * some implementations of PathTraceDisplay which can not map memory? */
    return;
  }

  const KernelFilm &kfilm = device_scene_->data.film;

  const PassAccessor::PassAccessInfo pass_access_info = get_display_pass_access_info(pass_mode);
  if (pass_access_info.type == PASS_NONE) {
    return;
  }

  const BufferParams &effective_buffer_params = (pass_mode == PassMode::DENOISED) ?
                                                    effective_denoised_buffer_params_ :
                                                    effective_buffer_params_;

  const PassAccessorCPU pass_accessor(pass_access_info, kfilm.exposure, num_samples);

  PassAccessor::Destination destination = get_display_destination_template(display, pass_mode);
  destination.pixels_half_rgba = rgba_half;

  tbb::task_arena local_arena = local_tbb_arena_create(device_);
  local_arena.execute([&]() {
    pass_accessor.get_render_tile_pixels(buffers_.get(), effective_buffer_params, destination);
  });

  display->unmap_texture_buffer();
}

void PathTraceWorkCPU::destroy_gpu_resources(PathTraceDisplay * /*display*/) {}

bool PathTraceWorkCPU::copy_render_buffers_from_device()
{
  return buffers_->copy_from_device();
}

bool PathTraceWorkCPU::copy_render_buffers_to_device()
{
  buffers_->buffer.copy_to_device();
  return true;
}

bool PathTraceWorkCPU::zero_render_buffers()
{
  buffers_->zero();
  return true;
}

int PathTraceWorkCPU::adaptive_sampling_converge_filter_count_active(const float threshold,
                                                                     bool reset)
{
  /* Light Bender (decision D94 A): the kernel's copy for this scene. */
  const CPUKernels &kernels_ = kernels();
  const int full_x = effective_buffer_params_.full_x;
  const int full_y = effective_buffer_params_.full_y;
  const int width = effective_buffer_params_.width;
  const int height = effective_buffer_params_.height;
  const int offset = effective_buffer_params_.offset;
  const int stride = effective_buffer_params_.stride;

  float *render_buffer = buffers_->buffer.data();

  uint num_active_pixels = 0;

  /* Light Bender (D63), M3.STF: the bounds of the probe test's pool. */
  for (ThreadKernelGlobalsCPU &kernel_globals : *kernel_thread_globals_) {
    kernel_globals.photon_nt_bounds[0] = full_x;
    kernel_globals.photon_nt_bounds[1] = full_y;
    kernel_globals.photon_nt_bounds[2] = full_x + width;
    kernel_globals.photon_nt_bounds[3] = full_y + height;
  }

  tbb::task_arena local_arena = local_tbb_arena_create(device_);

  /* Check convergency and do x-filter in a single `parallel_for`, to reduce threading overhead. */
  local_arena.execute([&]() {
    parallel_for(full_y, full_y + height, [&](int y) {
      ThreadKernelGlobalsCPU *kernel_globals = kernel_thread_globals_->data();

      bool row_converged = true;
      uint num_row_pixels_active = 0;
      for (int x = 0; x < width; ++x) {
        if (!kernels_.adaptive_sampling_convergence_check(
                kernel_globals, render_buffer, full_x + x, y, threshold, reset, offset, stride))
        {
          ++num_row_pixels_active;
          row_converged = false;
        }
      }

      atomic_fetch_and_add_uint32(&num_active_pixels, num_row_pixels_active);

      if (!row_converged) {
        kernels_.adaptive_sampling_filter_x(
            kernel_globals, render_buffer, y, full_x, width, offset, stride);
      }
    });
  });

  if (num_active_pixels) {
    local_arena.execute([&]() {
      parallel_for(full_x, full_x + width, [&](int x) {
        ThreadKernelGlobalsCPU *kernel_globals = kernel_thread_globals_->data();
        kernels_.adaptive_sampling_filter_y(
            kernel_globals, render_buffer, x, full_y, height, offset, stride);
      });
    });
  }

  return num_active_pixels;
}

void PathTraceWorkCPU::cryptomatte_postproces()
{
  /* Light Bender (decision D94 A): the kernel's copy for this scene. */
  const CPUKernels &kernels_ = kernels();
  const int width = effective_buffer_params_.width;
  const int height = effective_buffer_params_.height;

  float *render_buffer = buffers_->buffer.data();

  tbb::task_arena local_arena = local_tbb_arena_create(device_);

  /* Check convergency and do x-filter in a single `parallel_for`, to reduce threading overhead. */
  local_arena.execute([&]() {
    parallel_for(0, height, [&](int y) {
      ThreadKernelGlobalsCPU *kernel_globals = kernel_thread_globals_->data();
      int pixel_index = y * width;

      for (int x = 0; x < width; ++x, ++pixel_index) {
        kernels_.cryptomatte_postprocess(kernel_globals, render_buffer, pixel_index);
      }
    });
  });
}

void PathTraceWorkCPU::denoise_volume_guiding_buffers()
{
  /* Light Bender (decision D94 A): the kernel's copy for this scene. */
  const CPUKernels &kernels_ = kernels();
  const int min_x = effective_buffer_params_.full_x;
  const int min_y = effective_buffer_params_.full_y;
  const int max_x = effective_buffer_params_.width + min_x;
  const int max_y = effective_buffer_params_.height + min_y;
  const int offset = effective_buffer_params_.offset;
  const int stride = effective_buffer_params_.stride;

  float *render_buffer = buffers_->buffer.data();

  tbb::task_arena local_arena = local_tbb_arena_create(device_);

  const blocked_range2d<int> range(min_x, max_x, min_y, max_y);

  /* Filter in x direction. */
  local_arena.execute([&]() {
    parallel_for(range, [&](const blocked_range2d<int> r) {
      ThreadKernelGlobalsCPU *kernel_globals = kernel_thread_globals_->data();
      for (int y = r.cols().begin(); y < r.cols().end(); ++y) {
        for (int x = r.rows().begin(); x < r.rows().end(); ++x) {
          kernels_.volume_guiding_filter_x(
              kernel_globals, render_buffer, y, x, min_x, max_x, offset, stride);
        }
      }
    });
  });

  /* Filter in y direction. Unlike `filter_x`, the inner loop of `filter_y` is serially run inside
   * the kernel, to avoid the need of intermediate buffers. */
  local_arena.execute([&]() {
    parallel_for(min_x, max_x, [&](int x) {
      ThreadKernelGlobalsCPU *kernel_globals = kernel_thread_globals_->data();
      kernels_.volume_guiding_filter_y(
          kernel_globals, render_buffer, x, min_y, max_y, offset, stride);
    });
  });
}

#if defined(WITH_PATH_GUIDING)
/* NOTE: It seems that this is called before every rendering iteration/progression and not once per
 * rendering. May be we find a way to call it only once per rendering. */
void PathTraceWorkCPU::guiding_init_kernel_globals(void *guiding_field,
                                                   void *sample_data_storage,
                                                   const bool train)
{
  /* Linking the global guiding structures (e.g., Field and SampleStorage) to the per-thread
   * kernel globals. */
  for (int thread_index = 0; thread_index < kernel_thread_globals_->size(); thread_index++) {
    ThreadKernelGlobalsCPU &kg = (*kernel_thread_globals_)[thread_index];
    openpgl::cpp::Field *field = (openpgl::cpp::Field *)guiding_field;

    /* Allocate sampling distributions. */
    kg.opgl_guiding_field = field;

#  if PATH_GUIDING_LEVEL >= 4
    if (kg.opgl_surface_sampling_distribution) {
      kg.opgl_surface_sampling_distribution.reset();
    }
    if (kg.opgl_volume_sampling_distribution) {
      kg.opgl_volume_sampling_distribution.reset();
    }

    if (field) {
      kg.opgl_surface_sampling_distribution =
          make_unique<openpgl::cpp::SurfaceSamplingDistribution>(field);
      kg.opgl_volume_sampling_distribution = make_unique<openpgl::cpp::VolumeSamplingDistribution>(
          field);
    }
#  endif

    /* Reserve storage for training. */
    kg.data.integrator.train_guiding = train;
    kg.opgl_sample_data_storage = (openpgl::cpp::SampleStorage *)sample_data_storage;

    if (train) {
      kg.opgl_path_segment_storage_size = kg.data.integrator.transparent_max_bounce +
                                          kg.data.integrator.max_bounce + 3;
      kg.opgl_path_segment_storage->Reserve(kg.opgl_path_segment_storage_size);
      kg.opgl_path_segment_storage->Clear();
    }
  }
}

void PathTraceWorkCPU::guiding_push_sample_data_to_global_storage(ThreadKernelGlobalsCPU *kg,
                                                                  IntegratorStateCPU *state,
                                                                  ccl_global float *ccl_restrict
                                                                      render_buffer)
{
#  ifdef WITH_CYCLES_DEBUG
  if (LOG_IS_ON(LOG_LEVEL_DEBUG)) {
    /* Check if the generated path segments contain valid values. */
    const bool validSegments = kg->opgl_path_segment_storage->ValidateSegments();
    if (!validSegments) {
      LOG_DEBUG << "Guiding: invalid path segments!";
    }
  }

  /* Write debug render pass to validate it matches combined pass. */
  pgl_vec3f pgl_final_color = kg->opgl_path_segment_storage->CalculatePixelEstimate(false);
  ccl_global float *buffer = film_pass_pixel_render_buffer(kg, state, render_buffer);
  float3 final_color = make_float3(pgl_final_color.x, pgl_final_color.y, pgl_final_color.z);
  if (kernel_data.film.pass_guiding_color != PASS_UNUSED) {
    film_write_pass_float3(buffer + kernel_data.film.pass_guiding_color, final_color);
  }
#  else
  (void)state;
  (void)render_buffer;
#  endif

  /* Convert the path segment representation of the random walk into radiance samples. */
#  if PATH_GUIDING_LEVEL >= 2
  const bool use_direct_light = kernel_data.integrator.use_guiding_direct_light;
  const bool use_mis_weights = kernel_data.integrator.use_guiding_mis_weights;
  kg->opgl_path_segment_storage->PrepareSamples(use_mis_weights, use_direct_light, false);
#  endif

#  ifdef WITH_CYCLES_DEBUG
  /* Check if the training/radiance samples generated by the path segment storage are valid. */
  if (LOG_IS_ON(LOG_LEVEL_DEBUG)) {
    const bool validSamples = kg->opgl_path_segment_storage->ValidateSamples();
    if (!validSamples) {
      LOG_DEBUG
          << "Guiding: path segment storage generated/contains invalid radiance/training samples!";
    }
  }
#  endif

#  if PATH_GUIDING_LEVEL >= 3
  /* Push radiance samples from current random walk/path to the global sample storage. */
  size_t num_samples = 0;
  const openpgl::cpp::SampleData *samples = kg->opgl_path_segment_storage->GetSamples(num_samples);
  kg->opgl_sample_data_storage->AddSamples(samples, num_samples);
#  endif

  /* Clear storage for the current path, to be ready for the next path. */
  kg->opgl_path_segment_storage->Clear();
}
#endif

int PathTraceWorkCPU::trace_photons(const KernelPhotonEmit &emit,
                                    const int num_paths,
                                    const size_t max_photons,
                                    vector<KernelPhoton> &photons,
                                    vector<uint> *guide_words,
                                    int &r_paths_kept)
{
  /* Light Bender (decision D94 A): the kernel's copy for this scene. */
  const CPUKernels &kernels_ = kernels();
  /* Fixed chunks, appended in chunk order: the result does not depend on the number of threads or
   * on scheduling. The chunks are traced in waves, so that a pass that stores more than
   * max_photons keeps the photons of its first chunks that fit (its first paths, as on the GPU)
   * without holding many more at once: the first wave is as large as fits at the per-path limit,
   * at most 256 chunks (a whole pass of the default size), the next ones as large as a quarter of
   * the room left holds at the photons per chunk so far. Without the cap every chunk is kept, in
   * the same order as in one wave. */
  constexpr int chunk_size = 1024;
  constexpr int max_photons_per_path = PHOTON_MAX_STORED_PER_PATH +
                                       PHOTON_MAX_VOLUME_STORED_PER_PATH;
  constexpr size_t max_first_wave = 256;
  const int num_chunks = divide_up(num_paths, chunk_size);
  const size_t first_photon = photons.size();
  r_paths_kept = num_paths;
  int num_capped = 0;

  tbb::task_arena local_arena = local_tbb_arena_create(device_);
  int wave = int(std::clamp(
      max_photons / (size_t(chunk_size) * max_photons_per_path), size_t(1), max_first_wave));
  /* The photon loop's cancel checks (M3.VPF): each chunk checks before it starts, so a cancel waits
   * for the chunks in flight, at most one per thread (noted, the longest); between waves the host
   * work is a span of its own. */
  PhotonCancelCheck *check = photon_cancel_check_;
  for (int first_chunk = 0; first_chunk < num_chunks;) {
    if (check != nullptr && check->requested(time_dt(), "host work between CPU waves")) {
      break;
    }
    const int num_wave = min(wave, num_chunks - first_chunk);
    vector<vector<KernelPhoton>> chunk_photons(num_wave);
    /* Guiding: each photon's word, the one of its path. */
    vector<vector<uint>> chunk_words((guide_words != nullptr) ? num_wave : 0);
    /* Paths that the kernel ended with a full buffer and light left to store. */
    vector<int> chunk_num_capped(num_wave, 0);
    vector<double> chunk_time(num_wave, 0.0);

    local_arena.execute([&]() {
      parallel_for(0, num_wave, [&](const int c) {
        if (is_cancel_requested()) {
          return;
        }
        ThreadKernelGlobalsCPU *kernel_globals = kernel_thread_globals_get(
            *kernel_thread_globals_);
        IntegratorStateCPU state = {};
        /* Light Bender (D63), M3.11.T1F: zeroed, as the kernel copy without the direct caustic's
         * classes never writes the records' caustic_direct byte, which photon dumps carry. */
        KernelPhoton path_photons[max_photons_per_path] = {};
        vector<KernelPhoton> &out = chunk_photons[c];

        const double chunk_start = time_dt();
        const int begin = (first_chunk + c) * chunk_size;
        const int end = min(begin + chunk_size, num_paths);
        for (int i = begin; i < end; i++) {
          bool capped = false;
          uint guide_word = PHOTON_GUIDE_NONE;
          const int num = kernels_.integrator_photon_trace(kernel_globals,
                                                           &state,
                                                           &emit,
                                                           uint(i),
                                                           path_photons,
                                                           max_photons_per_path,
                                                           &capped,
                                                           &guide_word);
          out.insert(out.end(), path_photons, path_photons + num);
          if (guide_words != nullptr) {
            chunk_words[c].insert(chunk_words[c].end(), size_t(num), guide_word);
          }
          if (capped) {
            chunk_num_capped[c]++;
          }
        }
        chunk_time[c] = time_dt() - chunk_start;
      });
    });
    if (check != nullptr) {
      check->note(*std::max_element(chunk_time.begin(), chunk_time.end()), "CPU trace chunk");
      check->restart(time_dt());
    }
    if (is_cancel_requested()) {
      break;
    }

    /* The wave's chunks in order, as many as fit. */
    size_t total = photons.size();
    int num_fitting = 0;
    while (num_fitting < num_wave &&
           total - first_photon + chunk_photons[num_fitting].size() <= max_photons)
    {
      total += chunk_photons[num_fitting].size();
      num_fitting++;
    }
    if (photons.capacity() < total) {
      /* With room to grow, within the cap: few reallocations over the waves. */
      photons.reserve(std::min(std::max(total, photons.capacity() + photons.capacity() / 2),
                               first_photon + max_photons));
    }
    if (guide_words != nullptr &&
        guide_words->capacity() < guide_words->size() + (total - photons.size()))
    {
      /* One word a photon: the words grow with the photons, in the same steps. */
      guide_words->reserve(guide_words->size() + (photons.capacity() - photons.size()));
    }
    for (int c = 0; c < num_fitting; c++) {
      photons.insert(photons.end(), chunk_photons[c].begin(), chunk_photons[c].end());
      if (guide_words != nullptr) {
        guide_words->insert(guide_words->end(), chunk_words[c].begin(), chunk_words[c].end());
      }
      num_capped += chunk_num_capped[c];
    }
    if (num_fitting < num_wave) {
      r_paths_kept = (first_chunk + num_fitting) * chunk_size;
      break;
    }
    first_chunk += num_wave;

    const double photons_per_chunk = double(photons.size() - first_photon) / double(first_chunk);
    const double room = double(max_photons - (photons.size() - first_photon));
    wave = int(
        std::clamp(room / (4.0 * std::max(photons_per_chunk, 1.0)), 1.0, double(num_chunks)));
  }
  return num_capped;
}

void PathTraceWorkCPU::set_photon_map(const KernelPhotonMap *map)
{
  for (ThreadKernelGlobalsCPU &kernel_globals : *kernel_thread_globals_) {
    kernel_globals.photon_map = map;
  }
}

bool PathTraceWorkCPU::photon_begin_caustic_pixels(const bool clear, const int mark_last_pass)
{
  if (mark_last_pass <= 0) {
    /* No pass of the work marks (photon_set_caustic_marking() is off for each). */
    return false;
  }
  /* One mark per pixel of the buffer (render_pixel_index, path_state_init()). The CPU marks the
   * passes PathTrace says to (photon_set_caustic_marking()). */
  const size_t num_pixels = size_t(effective_buffer_params_.width) *
                            size_t(effective_buffer_params_.height);
  if (num_pixels == 0) {
    return false;
  }
  if (clear || photon_caustic_pixels_.size() != num_pixels) {
    photon_caustic_pixels_.assign(num_pixels, uchar(0));
  }
  return true;
}

void PathTraceWorkCPU::photon_set_caustic_marking(const bool mark)
{
  uchar *marks = (mark && !photon_caustic_pixels_.empty()) ? photon_caustic_pixels_.data() :
                                                              nullptr;
  for (ThreadKernelGlobalsCPU &kernel_globals : *kernel_thread_globals_) {
    kernel_globals.photon_caustic_pixels = marks;
  }
}

bool PathTraceWorkCPU::photon_count_caustic_pixels(uint64_t &r_marked)
{
  r_marked = 0;
  if (photon_caustic_pixels_.empty()) {
    return false;
  }
  /* As the GPU's kernel (photon_caustic_pixels in kernel/device/cuda/kernel_photon.cu): the marked
   * pixels. */
  for (size_t i = 0; i < photon_caustic_pixels_.size(); i++) {
    if (photon_caustic_pixels_[i] != 0) {
      r_marked++;
    }
  }
  return true;
}

float PathTraceWorkCPU::photon_custom_camera_angle(const KernelCamera *cam)
{
  /* The camera rays through the image centre and its neighbouring pixels, from the camera's OSL
   * shader with the first thread's kernel globals (no kernel runs meanwhile), at the shutter's
   * centre and the lens's. */
  ThreadKernelGlobalsCPU *kg = kernel_thread_globals_->data();
  if (!cam) {
    cam = &kg->data.cam;
  }
  if (cam->type != CAMERA_CUSTOM) {
    return 0.0f;
  }
  const float2 centre = make_float2(0.5f * cam->width, 0.5f * cam->height);
  const float2 offsets[3] = {zero_float2(), make_float2(1.0f, 0.0f), make_float2(0.0f, 1.0f)};
  float3 D[3];
  for (int i = 0; i < 3; i++) {
    Ray ray = {};
    ray.time = 0.5f;
    int cache_miss = 0;
    const Spectrum throughput = camera_sample_custom(kg,
                                                     cam,
                                                     kg->camera_motion.data,
                                                     centre + offsets[i],
                                                     make_float2(0.5f, 0.5f),
                                                     &ray,
                                                     cache_miss);
    if (cache_miss || is_zero(throughput) || !isfinite_safe(ray.D)) {
      return 0.0f;
    }
    D[i] = normalize(ray.D);
  }
  return 0.5f * (len(D[1] - D[0]) + len(D[2] - D[0]));
}

CCL_NAMESPACE_END
