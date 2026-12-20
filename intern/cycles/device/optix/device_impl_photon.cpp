/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* The caustic photon pass's part of the OptiX device (Light Bender): which of its modules a scene
 * needs, their loading, program groups and pipelines (called from OptiXDevice::load_kernels()),
 * its launch parameters, whether the card and the build have its kernels, and the acceleration
 * structures of the volume photons' beam estimate. Moved out of device_impl.cpp so that the stock
 * file holds only the calls (M3.6.T3, T1's R3). */

#ifdef WITH_OPTIX

#  include "device/optix/device_impl.h"
#  include "device/optix/queue.h"

#  include "util/debug.h"
#  include "util/log.h"
#  include "util/path.h"
#  include "util/string.h"
#  include "util/task.h"
#  include "util/time.h"

#  include <algorithm>
#  include <cstdlib>
#  include <cstring>

#  define __KERNEL_OPTIX__
#  include "kernel/device/optix/globals.h"
#  include "kernel/integrator/photon_caustics_types.h"

CCL_NAMESPACE_BEGIN

OptiXDevice::PhotonModuleUse OptiXDevice::photon_module_use(const uint64_t kernel_features,
                                                            const bool use_osl_shading,
                                                            const bool use_shader_raytrace)
{
  PhotonModuleUse use;

  /* The caustic photon pass: never with OSL shading, for which the photon pass is off on the GPU
   * (Integrator::get_photon_caustics_params()). */
  use.photons = (kernel_features & KERNEL_FEATURE_PHOTON_CAUSTICS) && !use_osl_shading;
  /* Its photon trace with the lean shader data, unless the scene's shaders have more closures
   * than it holds (kernel_photon_lean.cu); the photon module for the trace with the full shader
   * data and for shading with shader ray-tracing nodes. */
  use.full = use.photons && (kernel_features & KERNEL_FEATURE_PHOTON_CAUSTICS_FULL_CLOSURES);
  use.module = use.photons && (use.full || use_shader_raytrace);
  use.lean_module = use.photons && !use.full;
  /* Guiding: the copies of the two with the guiding code (kernel_photon_guide.cu). Without it the
   * photon trace and shading with shader ray-tracing nodes run the modules that don't have that
   * code, so a render with Guiding off never pays for it. */
  use.guide = use.photons && (kernel_features & KERNEL_FEATURE_PHOTON_CAUSTICS_GUIDE);
  /* CYCLES_PHOTON_GUIDE_MODULES=1 (debug): the guided pair with Guiding off too, and with it the
   * guided CUDA photon binaries (photon_pipelines_create()). The two pairs are two compiles of the
   * same emission code, and nvcc may round a photon's power another way in each (an area light's
   * Spread: one photon in 400,000 a packing step apart); the CUDA binaries are two compiles of the
   * same surface shading. Tests that hold a render with Guiding on to one with Guiding off bit for
   * bit compare inside one pair. */
  const char *guide_modules = getenv("CYCLES_PHOTON_GUIDE_MODULES");
  const bool guide_only = (guide_modules != nullptr && atoi(guide_modules) != 0);
  /* Guiding on: the pair without its code too. The passes of the session's map cache are emitted
   * without Guiding and count nothing (PhotonCausticsPass::guide_begin_pass()), and code compiled
   * into a kernel costs the paths that never run it: such a pass took 2 to 4 % longer to trace
   * in the guided modules and 2 to 7 % longer on the camera side than with Guiding off (M3.7.T3
   * run 21). PhotonCausticsGPU names the pair before each trace and each render call
   * ("photon_guide_kernels"). Not under CYCLES_PHOTON_GUIDE_MODULES=1, which keeps every pass of
   * every render in the guided pair. */
  use.split = use.photons && (kernel_features & KERNEL_FEATURE_PHOTON_CAUSTICS_SPLIT);
  use.plain = use.guide && !guide_only;
  if (use.photons && !use.guide) {
    use.guide = guide_only;
  }
  /* Volume Caustics: the beam estimate's module, with volume shading for camera paths. */
  use.volume = use.photons && (kernel_features & KERNEL_FEATURE_PHOTON_CAUSTICS_VOLUME);
  return use;
}

void OptiXDevice::photon_modules_destroy()
{
  if (photon_split_module != nullptr) {
    optixModuleDestroy(photon_split_module);
    photon_split_module = nullptr;
  }
  photon_split_kernel = false;
  if (photon_module != nullptr) {
    optixModuleDestroy(photon_module);
    photon_module = nullptr;
  }
  if (photon_lean_module != nullptr) {
    optixModuleDestroy(photon_lean_module);
    photon_lean_module = nullptr;
  }
  if (photon_volume_module != nullptr) {
    optixModuleDestroy(photon_volume_module);
    photon_volume_module = nullptr;
  }
  if (photon_plain_module != nullptr) {
    optixModuleDestroy(photon_plain_module);
    photon_plain_module = nullptr;
  }
  if (photon_lean_plain_module != nullptr) {
    optixModuleDestroy(photon_lean_plain_module);
    photon_lean_plain_module = nullptr;
  }
  photon_has_plain_kernels = false;
  photon_plain_kernels = false;
  use_photon_shading = false;
  use_photon_camera = false;
  use_photon_guide = false;
  use_photon_volume_shading = false;
}

bool OptiXDevice::photon_modules_read(
    const PhotonModuleUse &use,
    const std::function<bool(const string &, string &)> &load_optional_module,
    PhotonModuleLoad &load)
{
  /* M3.13.T3-D: once the split stands down even unused replay code costs trace time.
   * Keep the original modules and add only the split trace the scene needs. */
  if (use.split && !load_optional_module(use.full ? "kernel_optix_photon_split" :
                                                    "kernel_optix_photon_lean_split",
                                         load.split_ptx_data))
  {
    return false;
  }
  if (use.module &&
      !load_optional_module(use.guide ? "kernel_optix_photon_guide" : "kernel_optix_photon",
                            load.ptx_data))
  {
    return false;
  }
  if (use.lean_module && !load_optional_module(use.guide ? "kernel_optix_photon_lean_guide" :
                                                           "kernel_optix_photon_lean",
                                               load.lean_ptx_data))
  {
    return false;
  }
  if (use.volume && !load_optional_module("kernel_optix_photon_volume", load.volume_ptx_data)) {
    return false;
  }
  /* Guiding: the same two without its code (photon_module_use()). */
  if (use.plain && use.module && !load_optional_module("kernel_optix_photon", load.plain_ptx_data))
  {
    return false;
  }
  if (use.plain && use.lean_module &&
      !load_optional_module("kernel_optix_photon_lean", load.lean_plain_ptx_data))
  {
    return false;
  }
  return true;
}

void OptiXDevice::photon_modules_create(const PhotonModuleUse &use,
                                        TaskPool &pool,
                                        const OptixModuleCompileOptions &module_options,
                                        PhotonModuleLoad &load)
{
  /* The photon modules with up to 168 registers per thread, as Cycles' CUDA kernels have
   * (GPU_KERNEL_MAX_REGISTERS): OptiX's own choice is 128, at which the photon trace spills and
   * runs a third slower (M4core T3, RTX 4070 Ti; 144 to 224 measured, 168 best).
   * CYCLES_PHOTON_OPTIX_MAX_REGISTERS overrides it (a debug setting, 0 for OptiX's choice). */
  load.module_options = module_options;
  load.module_options.maxRegisterCount = 168;
  if (const char *max_registers = getenv("CYCLES_PHOTON_OPTIX_MAX_REGISTERS")) {
    load.module_options.maxRegisterCount = std::max(atoi(max_registers), 0);
    LOG_INFO << "OptiX: photon modules with at most " << load.module_options.maxRegisterCount
             << " registers (CYCLES_PHOTON_OPTIX_MAX_REGISTERS)";
  }
  if (use.split) {
    create_optix_module(
        pool, load.module_options, load.split_ptx_data, photon_split_module, load.split_result);
  }
  if (use.module) {
    create_optix_module(pool, load.module_options, load.ptx_data, photon_module, load.result);
  }
  if (use.lean_module) {
    create_optix_module(
        pool, load.module_options, load.lean_ptx_data, photon_lean_module, load.lean_result);
  }
  if (use.volume) {
    create_optix_module(
        pool, load.module_options, load.volume_ptx_data, photon_volume_module, load.volume_result);
  }
  if (use.plain && use.module) {
    create_optix_module(
        pool, load.module_options, load.plain_ptx_data, photon_plain_module, load.plain_result);
  }
  if (use.plain && use.lean_module) {
    create_optix_module(pool,
                        load.module_options,
                        load.lean_plain_ptx_data,
                        photon_lean_plain_module,
                        load.lean_plain_result);
  }
}

bool OptiXDevice::photon_modules_created(const PhotonModuleLoad &load)
{
  if (load.split_result != OPTIX_SUCCESS) {
    set_error(string_printf("Failed to load OptiX photon split kernel (%s)",
                            optixGetErrorName(load.split_result)));
    return false;
  }
  if (load.result != OPTIX_SUCCESS || load.lean_result != OPTIX_SUCCESS ||
      load.volume_result != OPTIX_SUCCESS || load.plain_result != OPTIX_SUCCESS ||
      load.lean_plain_result != OPTIX_SUCCESS)
  {
    const OptixResult result = (load.result != OPTIX_SUCCESS)       ? load.result :
                               (load.lean_result != OPTIX_SUCCESS)  ? load.lean_result :
                               (load.plain_result != OPTIX_SUCCESS) ? load.plain_result :
                               (load.lean_plain_result != OPTIX_SUCCESS) ?
                                                                      load.lean_plain_result :
                                                                      load.volume_result;
    set_error(string_printf("Failed to load OptiX photon kernel (%s)", optixGetErrorName(result)));
    return false;
  }
  return true;
}

void OptiXDevice::photon_program_groups(const PhotonModuleUse &use,
                                        const bool use_shader_raytrace,
                                        OptixProgramGroupDesc *group_descs)
{
  if (use.photons) {
    group_descs[PG_RGEN_PHOTON_TRACE].kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
    group_descs[PG_RGEN_PHOTON_TRACE].raygen.module = use.full ? photon_module :
                                                                 photon_lean_module;
    group_descs[PG_RGEN_PHOTON_TRACE].raygen.entryFunctionName =
        "__raygen__kernel_optix_integrator_photon_trace";
    if (use.split) {
      group_descs[PG_RGEN_PHOTON_TRACE_SPLIT] = group_descs[PG_RGEN_PHOTON_TRACE];
      group_descs[PG_RGEN_PHOTON_TRACE_SPLIT].raygen.module = photon_split_module;
    }
    if (use_shader_raytrace) {
      group_descs[PG_RGEN_SHADE_SURFACE_RAYTRACE_PHOTON].kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
      group_descs[PG_RGEN_SHADE_SURFACE_RAYTRACE_PHOTON].raygen.module = photon_module;
      group_descs[PG_RGEN_SHADE_SURFACE_RAYTRACE_PHOTON].raygen.entryFunctionName =
          "__raygen__kernel_optix_integrator_shade_surface_raytrace_photon";
    }
    if (use.plain) {
      /* Guiding: the same entry points of the modules without its code. */
      group_descs[PG_RGEN_PHOTON_TRACE_PLAIN].kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
      group_descs[PG_RGEN_PHOTON_TRACE_PLAIN].raygen.module = use.full ? photon_plain_module :
                                                                         photon_lean_plain_module;
      group_descs[PG_RGEN_PHOTON_TRACE_PLAIN].raygen.entryFunctionName =
          "__raygen__kernel_optix_integrator_photon_trace";
      if (use_shader_raytrace) {
        group_descs[PG_RGEN_SHADE_SURFACE_RAYTRACE_PHOTON_PLAIN].kind =
            OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
        group_descs[PG_RGEN_SHADE_SURFACE_RAYTRACE_PHOTON_PLAIN].raygen.module =
            photon_plain_module;
        group_descs[PG_RGEN_SHADE_SURFACE_RAYTRACE_PHOTON_PLAIN].raygen.entryFunctionName =
            "__raygen__kernel_optix_integrator_shade_surface_raytrace_photon";
      }
    }
    if (use.volume) {
      group_descs[PG_RGEN_SHADE_VOLUME_PHOTON].kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
      group_descs[PG_RGEN_SHADE_VOLUME_PHOTON].raygen.module = photon_volume_module;
      group_descs[PG_RGEN_SHADE_VOLUME_PHOTON].raygen.entryFunctionName =
          "__raygen__kernel_optix_integrator_shade_volume_photon";
      group_descs[PG_RGEN_PHOTON_BEAM_CHECK].kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
      group_descs[PG_RGEN_PHOTON_BEAM_CHECK].raygen.module = photon_volume_module;
      group_descs[PG_RGEN_PHOTON_BEAM_CHECK].raygen.entryFunctionName =
          "__raygen__kernel_optix_photon_beam_check";
      group_descs[PG_HIT_PHOTON_BEAM].kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
      group_descs[PG_HIT_PHOTON_BEAM].hitgroup.moduleIS = photon_volume_module;
      group_descs[PG_HIT_PHOTON_BEAM].hitgroup.entryFunctionNameIS =
          "__intersection__kernel_optix_photon_beam";
      group_descs[PG_HIT_PHOTON_BEAM].hitgroup.moduleAH = photon_volume_module;
      group_descs[PG_HIT_PHOTON_BEAM].hitgroup.entryFunctionNameAH =
          "__anyhit__kernel_optix_photon_beam";
    }
  }
}

bool OptiXDevice::photon_pipelines_create(
    const PhotonModuleUse &use,
    const uint64_t kernel_features,
    const bool use_shader_raytrace,
    const OptixPipelineLinkOptions &link_options,
    const std::function<void(vector<OptixProgramGroup> &)> &add_hit_miss_program_groups,
    const std::function<vector<OptixStackSizes>(OptixPipeline,
                                                const vector<OptixProgramGroup> &,
                                                unsigned int &)> &get_pipeline_stack_size)
{
  /* Caustic photon pass: the photon trace in a pipeline of its own, so its stack (which the
   * shader data sets, kernel_photon_lean.cu) applies to it alone, and surface shading with the
   * gather for camera paths at shaders with shader ray-tracing nodes in another
   * (OptiXDeviceQueue::enqueue() runs it instead of the shader ray-tracing module's). Both call
   * that module's direct callables for those nodes; other surface shading with the gather is a
   * CUDA kernel of the photon binary. */
  for (const int pipeline : {int(PIP_PHOTON_TRACE),
                             int(PIP_PHOTON_TRACE_SPLIT),
                             int(PIP_PHOTON_SHADE),
                             int(PIP_PHOTON_TRACE_PLAIN),
                             int(PIP_PHOTON_SHADE_PLAIN)})
  {
    /* Guiding: the two again from the modules without its code (photon_module_use()). */
    const bool plain = (pipeline == PIP_PHOTON_TRACE_PLAIN || pipeline == PIP_PHOTON_SHADE_PLAIN);
    const bool split = pipeline == PIP_PHOTON_TRACE_SPLIT;
    const bool trace = split || pipeline == PIP_PHOTON_TRACE || pipeline == PIP_PHOTON_TRACE_PLAIN;
    const int raygen = split ? PG_RGEN_PHOTON_TRACE_SPLIT :
                       trace ? (plain ? PG_RGEN_PHOTON_TRACE_PLAIN : PG_RGEN_PHOTON_TRACE) :
                               (plain ? PG_RGEN_SHADE_SURFACE_RAYTRACE_PHOTON_PLAIN :
                                        PG_RGEN_SHADE_SURFACE_RAYTRACE_PHOTON);
    if ((!trace && !use_shader_raytrace) || (plain && !use.plain) || (split && !use.split)) {
      continue;
    }
    vector<OptixProgramGroup> pipeline_groups;
    pipeline_groups.reserve(NUM_PROGRAM_GROUPS);
    pipeline_groups.push_back(groups[raygen]);
    if (use_shader_raytrace) {
      pipeline_groups.push_back(groups[PG_CALL_SVM_AO]);
      pipeline_groups.push_back(groups[PG_CALL_SVM_BEVEL]);
    }
    add_hit_miss_program_groups(pipeline_groups);

    optix_assert(optixPipelineCreate(context,
                                     &pipeline_options,
                                     &link_options,
                                     pipeline_groups.data(),
                                     pipeline_groups.size(),
                                     nullptr,
                                     nullptr,
                                     &pipelines[pipeline]));

    unsigned int trace_css;
    vector<OptixStackSizes> stack_size = get_pipeline_stack_size(
        pipelines[pipeline], pipeline_groups, trace_css);
    const unsigned int css = stack_size[raygen].cssRG + link_options.maxTraceDepth * trace_css;
    const unsigned int dss = use_shader_raytrace ? std::max(stack_size[PG_CALL_SVM_AO].dssDC,
                                                            stack_size[PG_CALL_SVM_BEVEL].dssDC) :
                                                   0;
    if (trace) {
      LOG_INFO << "OptiX: photon trace pipeline with the "
               << (use.full ? "full shader data (the scene's shaders have more than " :
                              "lean shader data (the scene's shaders have at most ")
               << PHOTON_GPU_LEAN_MAX_CLOSURE << " closures)"
               << (split                 ? ", the split module" :
                   (use.guide && !plain) ? ", the guided module" :
                                           "")
               << (plain ? ", the module without Guiding for the passes emitted without it" : "")
               << ", continuation stack " << css << " bytes";
    }
    else {
      LOG_INFO << "OptiX: photon shading pipeline"
               << (plain ? " without Guiding for the render calls that count nothing" : "")
               << ", continuation stack " << css << " bytes";
    }
    optix_assert(optixPipelineSetStackSize(
        pipelines[pipeline], 0, dss, css, pipeline_options.usesMotionBlur ? 3 : 2));
  }

  if (use.volume) {
    /* Volume Caustics: volume shading with the beam estimate and the beam's exactly-once check,
     * whose only rays are beam rays through the volume photons' acceleration structures
     * (PG_HIT_PHOTON_BEAM; optixTraverse() calls no miss program, which is here for the SBT). */
    vector<OptixProgramGroup> pipeline_groups;
    pipeline_groups.push_back(groups[PG_RGEN_SHADE_VOLUME_PHOTON]);
    pipeline_groups.push_back(groups[PG_RGEN_PHOTON_BEAM_CHECK]);
    pipeline_groups.push_back(groups[PG_MISS]);
    pipeline_groups.push_back(groups[PG_HIT_PHOTON_BEAM]);
    optix_assert(optixPipelineCreate(context,
                                     &pipeline_options,
                                     &link_options,
                                     pipeline_groups.data(),
                                     pipeline_groups.size(),
                                     nullptr,
                                     nullptr,
                                     &pipelines[PIP_PHOTON_VOLUME]));
    unsigned int scene_trace_css;
    vector<OptixStackSizes> stack_size = get_pipeline_stack_size(
        pipelines[PIP_PHOTON_VOLUME], pipeline_groups, scene_trace_css);
    const unsigned int trace_css = stack_size[PG_HIT_PHOTON_BEAM].cssIS +
                                   stack_size[PG_HIT_PHOTON_BEAM].cssAH;
    const unsigned int css = std::max(stack_size[PG_RGEN_SHADE_VOLUME_PHOTON].cssRG,
                                      stack_size[PG_RGEN_PHOTON_BEAM_CHECK].cssRG) +
                             link_options.maxTraceDepth * trace_css;
    LOG_INFO << "OptiX: photon volume pipeline, continuation stack " << css
             << " bytes (volume shading " << stack_size[PG_RGEN_SHADE_VOLUME_PHOTON].cssRG
             << ", beam any-hit " << stack_size[PG_HIT_PHOTON_BEAM].cssAH << ")";
    optix_assert(optixPipelineSetStackSize(
        pipelines[PIP_PHOTON_VOLUME], 0, 0, css, pipeline_options.usesMotionBlur ? 3 : 2));
    use_photon_volume_shading = true;
  }

  /* The CUDA kernels that order the photon trace's output, build the grid and shade: the
   * binaries with Guiding's code beside the guided modules, else those without it. */
  if (use.plain && !load_photon_kernels(kernel_features, false)) {
    return false;
  }
  if (!load_photon_kernels(kernel_features, use.guide)) {
    return false;
  }
  /* Guiding: both pairs are loaded, and the guided one is in use until PhotonCausticsGPU names
   * the other (photon_const_copy_to()). */
  photon_has_plain_kernels = use.plain;
  photon_plain_kernels = false;
  photon_split_kernel = use.split;
  /* No photon map, emission or batch until PhotonCausticsGPU sets them, once: they keep their
   * values when the kernels load again (in the viewport). */
  if (!photon_launch_params_set) {
    void *null_pointer = nullptr;
    update_launch_params(offsetof(KernelParamsOptiX, photon_map), &null_pointer, sizeof(void *));
    update_launch_params(offsetof(KernelParamsOptiX, photon_emit), &null_pointer, sizeof(void *));
    update_launch_params(offsetof(KernelParamsOptiX, photon_batch), &null_pointer, sizeof(void *));
    photon_launch_params_set = true;
  }
  use_photon_shading = true;
  return true;
}

bool OptiXDevice::photon_const_copy_to(const char *name, void *host, const size_t size)
{
  /* Caustic photon pass: which binary's surface shading the render call's camera paths use, an
   * int (PhotonCausticsGPU::use_maps(), M3.IQF): 1 the coop binary's, with the general gather. */
  if (strcmp(name, "photon_coop") == 0) {
    kernels.set_photon_coop(size == sizeof(int) && *static_cast<const int *>(host) != 0);
    return true;
  }
  /* Caustic photon pass, time slabs (M3.6.T3 item 7): whether the render call's camera paths
   * start in the photon binary's camera kernel, an int (PhotonCausticsGPU::use_maps(); 0 again
   * from clear_map()). */
  if (strcmp(name, "photon_camera") == 0) {
    use_photon_camera = use_photon_shading && size == sizeof(int) &&
                        *static_cast<const int *>(host) != 0 &&
                        kernels.available(DEVICE_KERNEL_INTEGRATOR_INIT_FROM_CAMERA_PHOTON);
    return true;
  }
  /* Caustic photon pass, Guiding (M3.7.T3): whether the render call's maps take their gathers'
   * credits, an int (PhotonCausticsGPU::use_maps(); 0 again from clear_map()). */
  if (strcmp(name, "photon_guide") == 0) {
    use_photon_guide = use_photon_shading && size == sizeof(int) &&
                       *static_cast<const int *>(host) != 0 &&
                       kernels.available(DEVICE_KERNEL_PHOTON_GUIDE_CREDIT);
    return true;
  }
  /* Caustic photon pass, Guiding (M3.7.T3 run 21): the pair of modules and binaries of the photon
   * trace or the render call that follows, an int: 1 those with Guiding's code, 0 those without
   * it, for passes emitted without Guiding and render calls whose maps take no credits
   * (PhotonCausticsGPU::use_guide_kernels()). Only a render with Guiding on has both. */
  if (strcmp(name, "photon_guide_kernels") == 0) {
    const bool plain = photon_has_plain_kernels && size == sizeof(int) &&
                       *static_cast<const int *>(host) == 0;
    if (plain != photon_plain_kernels) {
      const double start = time_dt();
      photon_plain_kernels = plain;
      use_photon_kernels(!plain);
      LOG_INFO << "Caustic photons (GPU): Guiding: photon kernels "
               << (plain ? "without Guiding's code from here (passes emitted without it)" :
                           "with Guiding's code from here")
               << ", switched in " << (time_dt() - start) * 1e3 << " ms";
    }
    return true;
  }
  /* M3.13.T3-D: select the trace on the host, leaving launches already queued alone. */
  if (strcmp(name, "photon_split_kernel") == 0) {
    photon_split_kernel = photon_split_module && size == sizeof(int) &&
                          *static_cast<const int *>(host) != 0;
    return true;
  }
  /* Caustic photon pass: device pointers for kernel_photon.cu, the photon maps also for the CUDA
   * photon kernels' surface shading. */
  if (strcmp(name, "photon_map") == 0) {
    update_launch_params(offsetof(KernelParamsOptiX, photon_map), host, size);
    photon_set_maps(host, size);
    return true;
  }
  if (strcmp(name, "photon_emit") == 0) {
    update_launch_params(offsetof(KernelParamsOptiX, photon_emit), host, size);
    return true;
  }
  if (strcmp(name, "photon_batch") == 0) {
    update_launch_params(offsetof(KernelParamsOptiX, photon_batch), host, size);
    return true;
  }
  return false;
}

/* Whether the build has a photon CUDA binary named NAME (kernel_photon, kernel_photon_guide) for a
 * card of compute capability MAJOR.MINOR, found as CUDADevice::compile_kernel() searches for the
 * closest binary or PTX. */
static bool photon_cuda_binary_found(const char *name, const int major, const int minor)
{
  bool found = false;
  for (int cubin_minor = minor; cubin_minor >= 0 && !found; cubin_minor--) {
    found = path_exists(
        path_get(string_printf("lib/%s_sm_%d%d.cubin.zst", name, major, cubin_minor)));
  }
  for (int ptx_major = major, ptx_minor = minor; ptx_major >= 5 && !found;) {
    found = path_exists(
        path_get(string_printf("lib/%s_compute_%d%d.ptx.zst", name, ptx_major, ptx_minor)));
    if (ptx_minor > 0) {
      ptx_minor--;
    }
    else {
      ptx_major--;
      ptx_minor = 9;
    }
  }
  return found;
}

string OptiXDevice::photon_kernels_missing_reason(const int cuda_device)
{
  int major = 0;
  int minor = 0;
  cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, cuda_device);
  cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, cuda_device);
  string reason;
  if (major * 10 + minor < 75) {
    /* The photon kernels use warp instructions of Turing (RTX 20) and newer cards, which the
     * build makes them for only (kernel/device/cuda/CMakeLists.txt, decision D52). */
    reason = string_printf(
        "compute capability %d.%d, the photon pass needs 7.5 (Turing) or newer", major, minor);
  }
  else if (!DebugFlags().cuda.adaptive_compile && have_precompiled_kernels()) {
    /* The build's kernels, found as loading finds them: the photon pass's CUDA binary as
     * CUDADevice::compile_kernel() searches for the closest binary or PTX, its OptiX modules as
     * load_kernels() does. Without them loading would fail, so the pass is off instead. Guiding's
     * binary and modules are asked for apart (photon_guide_kernels_missing_reason()). */
    if (!photon_cuda_binary_found("kernel_photon", major, minor)) {
      reason = string_printf(
          "the build has no photon kernels for compute capability %d.%d", major, minor);
    }
    else if (path_file_size(path_get("lib/kernel_optix_photon.ptx.zst")) == -1 ||
             path_file_size(path_get("lib/kernel_optix_photon_lean.ptx.zst")) == -1)
    {
      reason = "the build has no OptiX photon modules";
    }
  }
  /* Otherwise Cycles compiles its kernels at run time, and the photon pass's with them. The
   * photon volume module is needed with Volume Caustics only (has_photon_volume_kernels()). */
  return reason;
}

string OptiXDevice::photon_guide_kernels_missing_reason(const int cuda_device)
{
  /* A render with Guiding on loads the guided CUDA binary (CUDADevice::load_photon_kernels()) and
   * the guided OptiX modules (load_kernels()) beside the plain ones. A build or an install without
   * them (a copy step that missed the new files, an arch list that dropped one) would fail every
   * guided render, Guiding's default included (D105), so Guiding is off there instead and the
   * photon pass renders unguided. The coop binaries stay optional, as for the plain pair. */
  if (DebugFlags().cuda.adaptive_compile || !have_precompiled_kernels()) {
    return "";
  }
  int major = 0;
  int minor = 0;
  cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, cuda_device);
  cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, cuda_device);
  if (!photon_cuda_binary_found("kernel_photon_guide", major, minor)) {
    return string_printf(
        "the build has no guided photon kernels for compute capability %d.%d", major, minor);
  }
  if (path_file_size(path_get("lib/kernel_optix_photon_guide.ptx.zst")) == -1 ||
      path_file_size(path_get("lib/kernel_optix_photon_lean_guide.ptx.zst")) == -1)
  {
    return "the build has no guided OptiX photon modules";
  }
  return "";
}

string OptiXDevice::photon_classes_kernels_missing_reason(const int cuda_device)
{
  /* A render with the direct caustic's pass or its test filter shades its camera paths with the
   * classed copies of the photon binaries' surface shading (CUDADevice::use_photon_classes()),
   * those of the plain binary and of the guided one, either of which a render may run. A build or
   * an install without them would leave the CUDA gathers' share out of the pass, so no render gets
   * it there instead: the pass stays empty and the denoisers hold nothing out. The coop copies stay
   * optional, as the coop binaries are: without them interactive sessions gather general
   * receivers in place. */
  if (DebugFlags().cuda.adaptive_compile || !have_precompiled_kernels()) {
    return "the photon kernels compile at run time, without the classed copies";
  }
  int major = 0;
  int minor = 0;
  cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, cuda_device);
  cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, cuda_device);
  /* CYCLES_PHOTON_NO_CLASSES_KERNELS, a test setting: as a build without them. */
  if (getenv("CYCLES_PHOTON_NO_CLASSES_KERNELS") != nullptr) {
    return "CYCLES_PHOTON_NO_CLASSES_KERNELS is set";
  }
  for (const char *name : {"kernel_photon_classes", "kernel_photon_classes_guide"}) {
    if (!photon_cuda_binary_found(name, major, minor)) {
      return string_printf(
          "the build has no %s binary for compute capability %d.%d", name, major, minor);
    }
  }
  return "";
}

bool OptiXDevice::has_photon_classes_kernels() const
{
  if (!has_photon_caustics_kernels()) {
    return false;
  }
  /* Once per device, at the first scene that asks for the direct caustic's pass. */
  std::call_once(photon_classes_kernels_once_, [this]() {
    const string reason = photon_classes_kernels_missing_reason(cuDevId);
    photon_classes_kernels_available_ = reason.empty();
    if (!photon_classes_kernels_available_) {
      LOG_WARNING << "Caustic photons: no direct caustic pass on " << info.description << " ("
                  << reason << "); the denoisers denoise the direct caustic with the scene there";
    }
  });
  return photon_classes_kernels_available_;
}

bool OptiXDevice::has_photon_caustics_kernels() const
{
  /* Once per device: the card and the build don't change. Called while the scene updates, after
   * the debug flags are known. */
  std::call_once(photon_kernels_once_, [this]() {
    const string reason = photon_kernels_missing_reason(cuDevId);
    photon_kernels_available_ = reason.empty();
    if (!photon_kernels_available_) {
      LOG_WARNING << "Caustic photons: off on " << info.description << " (" << reason
                  << "); the scene renders as without them";
    }
  });
  return photon_kernels_available_;
}

bool OptiXDevice::has_photon_volume_kernels() const
{
  if (!has_photon_caustics_kernels()) {
    return false;
  }
  /* Once per device, at the first scene that asks for Volume Caustics. Loading would fail without
   * the module (load_kernels()), so Volume Caustics are off instead. */
  std::call_once(photon_volume_kernels_once_, [this]() {
    photon_volume_kernels_available_ = DebugFlags().cuda.adaptive_compile ||
                                       !have_precompiled_kernels() ||
                                       path_file_size(path_get(
                                           "lib/kernel_optix_photon_volume.ptx.zst")) != -1;
    if (!photon_volume_kernels_available_) {
      LOG_WARNING << "Caustic photons: Volume Caustics off on " << info.description
                  << " (the build has no OptiX photon volume module); volumes only dim photons "
                     "there, as without the setting";
    }
  });
  return photon_volume_kernels_available_;
}

bool OptiXDevice::has_photon_split_kernels() const
{
  if (!has_photon_caustics_kernels()) {
    return false;
  }
  /* B11 R-3 N10: as for Guiding, only a precompiled build needs both modules on disk. */
  std::call_once(photon_split_kernels_once_, [this]() {
    photon_split_kernels_available_ =
        DebugFlags().cuda.adaptive_compile || !have_precompiled_kernels() ||
        (path_file_size(path_get("lib/kernel_optix_photon_split.ptx.zst")) != -1 &&
         path_file_size(path_get("lib/kernel_optix_photon_lean_split.ptx.zst")) != -1);
    if (!photon_split_kernels_available_) {
      LOG_WARNING << "Caustic photons: missing OptiX split module on " << info.description
                  << ", rendering unsplit";
    }
  });
  return photon_split_kernels_available_;
}

bool OptiXDevice::has_photon_guide_kernels() const
{
  if (!has_photon_caustics_kernels()) {
    return false;
  }
  /* Once per device, at the first scene that asks for Guiding. */
  std::call_once(photon_guide_kernels_once_, [this]() {
    const string reason = photon_guide_kernels_missing_reason(cuDevId);
    photon_guide_kernels_available_ = reason.empty();
    if (!photon_guide_kernels_available_) {
      LOG_WARNING << "Caustic photons: Guiding off on " << info.description << " (" << reason
                  << "); photons render unguided there";
    }
  });
  return photon_guide_kernels_available_;
}

bool OptiXDevice::has_photon_camera_kernel() const
{
  /* CYCLES_PHOTON_NO_CAMERA_KERNEL, a test setting: as a photon binary without the kernel. */
  static const bool forced_off = getenv("CYCLES_PHOTON_NO_CAMERA_KERNEL") != nullptr;
  return !forced_off && kernels.available(DEVICE_KERNEL_INTEGRATOR_INIT_FROM_CAMERA_PHOTON);
}

/* The caustic photon pass's beam estimate (PhotonCausticsGPU::build_volume_accel()). */
static_assert(sizeof(KernelPhotonAccelInstance) == sizeof(OptixInstance) &&
                  offsetof(KernelPhotonAccelInstance, instance_id) ==
                      offsetof(OptixInstance, instanceId) &&
                  offsetof(KernelPhotonAccelInstance, visibility_mask) ==
                      offsetof(OptixInstance, visibilityMask) &&
                  offsetof(KernelPhotonAccelInstance, traversable) ==
                      offsetof(OptixInstance, traversableHandle),
              "photon beam instances are OptiX instances");
static_assert(PG_HIT_PHOTON_BEAM - PG_HITD == PHOTON_BEAM_SBT_OFFSET,
              "the beam instances' SBT offset selects the photon beam's hit group");

/* The build input of a GAS over `num` custom primitives whose boxes are at *input, with any-hit
 * called once per primitive (the beam's exactly-once rule), or of an IAS over `num` instances. */
static OptixBuildInput photon_accel_input(const bool instances,
                                          const CUdeviceptr *input,
                                          const int num,
                                          const unsigned int *flags)
{
  OptixBuildInput build_input = {};
  if (instances) {
    build_input.type = OPTIX_BUILD_INPUT_TYPE_INSTANCES;
    build_input.instanceArray.instances = *input;
    build_input.instanceArray.numInstances = num;
  }
  else {
    build_input.type = OPTIX_BUILD_INPUT_TYPE_CUSTOM_PRIMITIVES;
    build_input.customPrimitiveArray.aabbBuffers = input;
    build_input.customPrimitiveArray.numPrimitives = num;
    build_input.customPrimitiveArray.strideInBytes = sizeof(OptixAabb);
    build_input.customPrimitiveArray.flags = flags;
    build_input.customPrimitiveArray.numSbtRecords = 1;
  }
  return build_input;
}

static OptixAccelBuildOptions photon_accel_options(const bool instances, const bool compact)
{
  OptixAccelBuildOptions options = {};
  options.operation = OPTIX_BUILD_OPERATION_BUILD;
  /* A pass's structures are built once and traced by that pass's sample: the faster trace, unless
   * CYCLES_PHOTON_BEAM_FAST_BUILD=1 (a debug setting, for measurements). The instance AS is
   * small. */
  static const bool fast_build = []() {
    const char *value = getenv("CYCLES_PHOTON_BEAM_FAST_BUILD");
    return value && atoi(value) != 0;
  }();
  options.buildFlags = (instances || fast_build) ? OPTIX_BUILD_FLAG_PREFER_FAST_BUILD :
                                                   OPTIX_BUILD_FLAG_PREFER_FAST_TRACE;
  if (compact) {
    options.buildFlags |= OPTIX_BUILD_FLAG_ALLOW_COMPACTION;
  }
  return options;
}

bool OptiXDevice::photon_accel_sizes(
    const bool instances, const int num, size_t &r_output, size_t &r_temp, const bool compact)
{
  const CUDAContextScope scope(this);
  const CUdeviceptr input = 0;
  const unsigned int flags = OPTIX_GEOMETRY_FLAG_REQUIRE_SINGLE_ANYHIT_CALL;
  const OptixBuildInput build_input = photon_accel_input(instances, &input, num, &flags);
  const OptixAccelBuildOptions options = photon_accel_options(instances, compact);
  OptixAccelBufferSizes sizes = {};
  optix_assert(optixAccelComputeMemoryUsage(context, &options, &build_input, 1, &sizes));
  r_output = sizes.outputSizeInBytes;
  r_temp = sizes.tempSizeInBytes;
  return !have_error();
}

bool OptiXDevice::photon_accel_build(DeviceQueue *queue,
                                     const bool instances,
                                     const device_ptr input,
                                     const int num,
                                     const device_ptr temp,
                                     const size_t temp_size,
                                     const device_ptr output,
                                     const size_t output_size,
                                     uint64_t &r_handle,
                                     const bool compact,
                                     const device_ptr compacted_size)
{
  const CUDAContextScope scope(this);
  const CUdeviceptr input_ptr = input;
  const unsigned int flags = OPTIX_GEOMETRY_FLAG_REQUIRE_SINGLE_ANYHIT_CALL;
  const OptixBuildInput build_input = photon_accel_input(instances, &input_ptr, num, &flags);
  const OptixAccelBuildOptions options = photon_accel_options(instances, compact);
  OptixAccelEmitDesc emit = {};
  emit.result = CUdeviceptr(compacted_size);
  emit.type = OPTIX_PROPERTY_TYPE_COMPACTED_SIZE;
  const bool emit_size = compact && compacted_size != 0;
  OptixTraversableHandle handle = 0;
  optix_assert(optixAccelBuild(context,
                               static_cast<CUDADeviceQueue *>(queue)->stream(),
                               &options,
                               &build_input,
                               1,
                               temp,
                               temp_size,
                               output,
                               output_size,
                               &handle,
                               emit_size ? &emit : nullptr,
                               emit_size ? 1 : 0));
  r_handle = uint64_t(handle);
  return !have_error();
}

bool OptiXDevice::photon_accel_compact(DeviceQueue *queue,
                                       const uint64_t handle,
                                       const device_ptr output,
                                       const size_t output_size,
                                       uint64_t &r_handle)
{
  const CUDAContextScope scope(this);
  OptixTraversableHandle compacted = 0;
  optix_assert(optixAccelCompact(context,
                                 static_cast<CUDADeviceQueue *>(queue)->stream(),
                                 OptixTraversableHandle(handle),
                                 output,
                                 output_size,
                                 &compacted));
  r_handle = uint64_t(compacted);
  return !have_error();
}

CCL_NAMESPACE_END

#endif /* WITH_OPTIX */
