/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#ifdef WITH_OPTIX

#  include "device/optix/queue.h"
#  include "device/optix/device_impl.h"

#  define __KERNEL_OPTIX__
#  include "kernel/device/optix/globals.h"

CCL_NAMESPACE_BEGIN

/* CUDADeviceQueue */

OptiXDeviceQueue::OptiXDeviceQueue(OptiXDevice *device) : CUDADeviceQueue(device) {}

void OptiXDeviceQueue::init_execution()
{
  CUDADeviceQueue::init_execution();
}

#  ifdef WITH_CYCLES_PHOTON_CAUSTICS_GPU
/* Light Bender: photon caustics. */
static bool is_optix_specific_kernel(DeviceKernel kernel,
                                     bool osl_shading,
                                     bool osl_camera,
                                     bool photon_shading,
                                     bool photon_volume_shading)
#  else
static bool is_optix_specific_kernel(DeviceKernel kernel, bool osl_shading, bool osl_camera)
#  endif
{
#  ifdef WITH_CYCLES_PHOTON_CAUSTICS_GPU
  /* The caustic photon pass: the photon trace, and surface shading with the gather and shader
   * ray-tracing nodes, run in the photon module (kernel_photon.cu); with Volume Caustics volume
   * shading and the beam check run in the photon volume module (kernel_photon_volume.cu). */
  if (kernel == DEVICE_KERNEL_INTEGRATOR_PHOTON_TRACE ||
      kernel == DEVICE_KERNEL_PHOTON_BEAM_CHECK)
  {
    return true;
  }
  if (photon_shading && kernel == DEVICE_KERNEL_INTEGRATOR_SHADE_SURFACE_RAYTRACE) {
    return true;
  }
  if (photon_volume_shading && kernel == DEVICE_KERNEL_INTEGRATOR_SHADE_VOLUME) {
    return true;
  }
#  endif
#  ifdef WITH_OSL
  /* OSL uses direct callables to execute, so shading needs to be done in OptiX if OSL is used. */
  if (osl_shading && device_kernel_has_shading(kernel)) {
    return true;
  }
  if (osl_camera && kernel == DEVICE_KERNEL_INTEGRATOR_INIT_FROM_CAMERA) {
    return true;
  }
#  else
  (void)osl_shading;
  (void)osl_camera;
#  endif

  return device_kernel_has_intersection(kernel);
}

bool OptiXDeviceQueue::enqueue(DeviceKernel kernel,
                               const int work_size,
                               const DeviceKernelArguments &args)
{
  OptiXDevice *const optix_device = static_cast<OptiXDevice *>(cuda_device_);

#  ifdef WITH_OSL
  const OSLGlobals *og = static_cast<const OSLGlobals *>(optix_device->get_cpu_osl_memory());
  const bool osl_shading = og->use_shading;
  const bool osl_camera = og->use_camera;
#  else
  const bool osl_shading = false;
  const bool osl_camera = false;
#  endif

#  ifdef WITH_CYCLES_PHOTON_CAUSTICS_GPU
  /* Light Bender: photon caustics. */
  const bool photon_shading = optix_device->use_photon_shading;
  const bool photon_volume_shading = optix_device->use_photon_volume_shading;
  /* Guiding (M3.7.T3): a surface shading kernel's gathers leave their credits in the path states;
   * the photon binary's credit kernel, launched after it with the same paths, adds them to the
   * counters, so that the shade kernels' code holds none (kernel_photon.cu, photon_guide_credit).
   * Only while the render call's maps take credits (OptiXDevice::use_photon_guide). */
  const auto photon_guide_credit = [&]() {
    int32_t reset = 0;
    DeviceKernelArguments credit_args;
    credit_args.add(DeviceKernelArguments::POINTER, args.values[0], sizeof(device_ptr));
    credit_args.add(&work_size);
    credit_args.add(&reset);
    return CUDADeviceQueue::enqueue(DEVICE_KERNEL_PHOTON_GUIDE_CREDIT, work_size, credit_args);
  };
  if (photon_shading && kernel == DEVICE_KERNEL_INTEGRATOR_SHADE_SURFACE) {
    /* The caustic photon pass: surface shading with the gather, a CUDA kernel of the photon
     * binary (kernel/device/cuda/kernel_photon.cu), compiled as the main binary's. */
    if (!CUDADeviceQueue::enqueue(DEVICE_KERNEL_INTEGRATOR_SHADE_SURFACE_PHOTON, work_size, args))
    {
      return false;
    }
    return !optix_device->use_photon_guide || photon_guide_credit();
  }
  if (photon_shading && optix_device->use_photon_camera && !osl_camera &&
      kernel == DEVICE_KERNEL_INTEGRATOR_INIT_FROM_CAMERA)
  {
    /* Time slabs (M3.6.T3 item 7): the photon binary's camera kernel, compiled as the main
     * binary's with the slab of the sample's photon map. The paths' queued kernel stays the main
     * one's name, as with surface shading. */
    return CUDADeviceQueue::enqueue(
        DEVICE_KERNEL_INTEGRATOR_INIT_FROM_CAMERA_PHOTON, work_size, args);
  }
  if (!is_optix_specific_kernel(
          kernel, osl_shading, osl_camera, photon_shading, photon_volume_shading))
  {
#  else
  if (!is_optix_specific_kernel(kernel, osl_shading, osl_camera)) {
#  endif
    return CUDADeviceQueue::enqueue(kernel, work_size, args);
  }

  if (cuda_device_->have_error()) {
    return false;
  }

  debug_enqueue_begin(kernel, work_size);

  const CUDAContextScope scope(cuda_device_);

#  ifdef WITH_CYCLES_PHOTON_CAUSTICS_GPU
  /* Light Bender (D63), B13 item 1: a photon allocation can move textures to host
   * memory before any CUDA kernel gets a chance to refresh their addresses. */
  if (kernel == DEVICE_KERNEL_INTEGRATOR_PHOTON_TRACE && cuda_device_->load_image_info(nullptr)) {
    cuda_device_assert(cuda_device_, cuCtxSynchronize());
    if (cuda_device_->have_error()) {
      return false;
    }
  }
#  endif

  const device_ptr sbt_data_ptr = optix_device->sbt_data.device_pointer;
  const device_ptr launch_params_ptr = optix_device->launch_params.device_pointer;

  auto set_launch_param = [&](size_t offset, size_t size, int arg) {
    cuda_device_assert(
        cuda_device_,
        cuMemcpyHtoDAsync(launch_params_ptr + offset, args.values[arg], size, cuda_stream_));
  };

  set_launch_param(offsetof(KernelParamsOptiX, path_index_array), sizeof(device_ptr), 0);

#  ifdef WITH_CYCLES_PHOTON_CAUSTICS_GPU
  /* Light Bender: photon caustics. */
  if (kernel == DEVICE_KERNEL_INTEGRATOR_INTERSECT_CLOSEST || device_kernel_has_shading(kernel) ||
      kernel == DEVICE_KERNEL_PHOTON_BEAM_CHECK)
  {
#  else
  if (kernel == DEVICE_KERNEL_INTEGRATOR_INTERSECT_CLOSEST || device_kernel_has_shading(kernel)) {
#  endif
    /* The beam check's data come through the path index and render buffer parameters
     * (kernel_photon_volume.cu). */
    set_launch_param(offsetof(KernelParamsOptiX, render_buffer), sizeof(device_ptr), 1);
  }
  if (kernel == DEVICE_KERNEL_SHADER_EVAL_DISPLACE ||
      kernel == DEVICE_KERNEL_SHADER_EVAL_BACKGROUND ||
      kernel == DEVICE_KERNEL_SHADER_EVAL_CURVE_SHADOW_TRANSPARENCY ||
      kernel == DEVICE_KERNEL_SHADER_EVAL_VOLUME_DENSITY)
  {
    set_launch_param(offsetof(KernelParamsOptiX, shader_eval_cache_miss), sizeof(device_ptr), 2);
    set_launch_param(offsetof(KernelParamsOptiX, shader_eval_offset), sizeof(int32_t), 3);
  }

  if (kernel == DEVICE_KERNEL_INTEGRATOR_INIT_FROM_CAMERA) {
    set_launch_param(offsetof(KernelParamsOptiX, num_tiles), sizeof(int32_t), 1);
    set_launch_param(offsetof(KernelParamsOptiX, render_buffer), sizeof(device_ptr), 2);
    set_launch_param(offsetof(KernelParamsOptiX, max_tile_work_size), sizeof(int32_t), 3);
  }

  cuda_device_assert(cuda_device_, cuStreamSynchronize(cuda_stream_));

  OptixPipeline pipeline = nullptr;
  OptixShaderBindingTable sbt_params = {};

  switch (kernel) {
    case DEVICE_KERNEL_INTEGRATOR_SHADE_BACKGROUND:
      pipeline = optix_device->pipelines[PIP_SHADE];
      sbt_params.raygenRecord = sbt_data_ptr + PG_RGEN_SHADE_BACKGROUND * sizeof(SbtRecord);
      break;
    case DEVICE_KERNEL_INTEGRATOR_SHADE_LIGHT_NEE:
      pipeline = optix_device->pipelines[PIP_SHADE];
      sbt_params.raygenRecord = sbt_data_ptr + PG_RGEN_SHADE_LIGHT_NEE * sizeof(SbtRecord);
      break;
    case DEVICE_KERNEL_INTEGRATOR_SHADE_LIGHT_FORWARD:
      pipeline = optix_device->pipelines[PIP_SHADE];
      sbt_params.raygenRecord = sbt_data_ptr + PG_RGEN_SHADE_LIGHT_FORWARD * sizeof(SbtRecord);
      break;
    case DEVICE_KERNEL_INTEGRATOR_SHADE_SURFACE:
      pipeline = optix_device->pipelines[PIP_SHADE];
      sbt_params.raygenRecord = sbt_data_ptr + PG_RGEN_SHADE_SURFACE * sizeof(SbtRecord);
      break;
    case DEVICE_KERNEL_INTEGRATOR_SHADE_SURFACE_RAYTRACE:
#  ifdef WITH_CYCLES_PHOTON_CAUSTICS_GPU
      /* Light Bender: photon caustics. */
      if (photon_shading) {
        /* Guiding: from the module without its code where the render call's maps take no
         * credits (OptiXDevice::photon_plain_kernels). */
        const bool plain = optix_device->photon_plain_kernels;
        pipeline = optix_device->pipelines[plain ? PIP_PHOTON_SHADE_PLAIN : PIP_PHOTON_SHADE];
        sbt_params.raygenRecord = sbt_data_ptr +
                                  (plain ? PG_RGEN_SHADE_SURFACE_RAYTRACE_PHOTON_PLAIN :
                                           PG_RGEN_SHADE_SURFACE_RAYTRACE_PHOTON) *
                                      sizeof(SbtRecord);
        break;
      }
#  endif
      pipeline = optix_device->pipelines[PIP_SHADE];
      sbt_params.raygenRecord = sbt_data_ptr + PG_RGEN_SHADE_SURFACE_RAYTRACE * sizeof(SbtRecord);
#  ifdef WITH_CYCLES_PHOTON_CAUSTICS_GPU
      break;
    case DEVICE_KERNEL_INTEGRATOR_PHOTON_TRACE:
      /* Light Bender (D63), M3.13.T3-D: the split trace handles both kinds of emission.
       * After pass eight the original pair can take over, including for grouped passes. */
      if (optix_device->photon_split_kernel) {
        pipeline = optix_device->pipelines[PIP_PHOTON_TRACE_SPLIT];
        sbt_params.raygenRecord = sbt_data_ptr + PG_RGEN_PHOTON_TRACE_SPLIT * sizeof(SbtRecord);
        break;
      }
      /* Guiding: a pass emitted without it is traced by the module without its code
       * (OptiXDevice::photon_plain_kernels). */
      if (optix_device->photon_plain_kernels) {
        pipeline = optix_device->pipelines[PIP_PHOTON_TRACE_PLAIN];
        sbt_params.raygenRecord = sbt_data_ptr + PG_RGEN_PHOTON_TRACE_PLAIN * sizeof(SbtRecord);
        break;
      }
      pipeline = optix_device->pipelines[PIP_PHOTON_TRACE];
      sbt_params.raygenRecord = sbt_data_ptr + PG_RGEN_PHOTON_TRACE * sizeof(SbtRecord);
      break;
    case DEVICE_KERNEL_PHOTON_BEAM_CHECK:
      pipeline = optix_device->pipelines[PIP_PHOTON_VOLUME];
      sbt_params.raygenRecord = sbt_data_ptr + PG_RGEN_PHOTON_BEAM_CHECK * sizeof(SbtRecord);
#  endif
      break;
    case DEVICE_KERNEL_INTEGRATOR_INTERSECT_MNEE:
      pipeline = optix_device->pipelines[PIP_SHADE];
      sbt_params.raygenRecord = sbt_data_ptr + PG_RGEN_INTERSECT_MNEE * sizeof(SbtRecord);
      break;
    case DEVICE_KERNEL_INTEGRATOR_SHADE_VOLUME:
#  ifdef WITH_CYCLES_PHOTON_CAUSTICS_GPU
      if (photon_volume_shading) {
        /* Volume Caustics: volume shading with the beam estimate and the cut after a volume
         * scatter (kernel_photon_volume.cu). */
        pipeline = optix_device->pipelines[PIP_PHOTON_VOLUME];
        sbt_params.raygenRecord = sbt_data_ptr + PG_RGEN_SHADE_VOLUME_PHOTON * sizeof(SbtRecord);
        break;
      }
#  endif
      pipeline = optix_device->pipelines[PIP_SHADE];
      sbt_params.raygenRecord = sbt_data_ptr + PG_RGEN_SHADE_VOLUME * sizeof(SbtRecord);
      break;
    case DEVICE_KERNEL_INTEGRATOR_SHADE_VOLUME_RAY_MARCHING:
      pipeline = optix_device->pipelines[PIP_SHADE];
      sbt_params.raygenRecord = sbt_data_ptr +
                                PG_RGEN_SHADE_VOLUME_RAY_MARCHING * sizeof(SbtRecord);
      break;
    case DEVICE_KERNEL_INTEGRATOR_SHADE_SHADOW:
      pipeline = optix_device->pipelines[PIP_SHADE];
      sbt_params.raygenRecord = sbt_data_ptr + PG_RGEN_SHADE_SHADOW * sizeof(SbtRecord);
      break;
    case DEVICE_KERNEL_INTEGRATOR_SHADE_DEDICATED_LIGHT:
      pipeline = optix_device->pipelines[PIP_SHADE];
      sbt_params.raygenRecord = sbt_data_ptr + PG_RGEN_SHADE_DEDICATED_LIGHT * sizeof(SbtRecord);
      break;

    case DEVICE_KERNEL_INTEGRATOR_INTERSECT_CLOSEST:
      pipeline = optix_device->pipelines[PIP_INTERSECT];
      sbt_params.raygenRecord = sbt_data_ptr + PG_RGEN_INTERSECT_CLOSEST * sizeof(SbtRecord);
      break;
    case DEVICE_KERNEL_INTEGRATOR_INTERSECT_SHADOW:
      pipeline = optix_device->pipelines[PIP_INTERSECT];
      sbt_params.raygenRecord = sbt_data_ptr + PG_RGEN_INTERSECT_SHADOW * sizeof(SbtRecord);
      break;
    case DEVICE_KERNEL_INTEGRATOR_INTERSECT_SUBSURFACE:
      pipeline = optix_device->pipelines[PIP_INTERSECT];
      sbt_params.raygenRecord = sbt_data_ptr + PG_RGEN_INTERSECT_SUBSURFACE * sizeof(SbtRecord);
      break;
    case DEVICE_KERNEL_INTEGRATOR_INTERSECT_VOLUME_STACK:
      pipeline = optix_device->pipelines[PIP_INTERSECT];
      sbt_params.raygenRecord = sbt_data_ptr + PG_RGEN_INTERSECT_VOLUME_STACK * sizeof(SbtRecord);
      break;
    case DEVICE_KERNEL_INTEGRATOR_INTERSECT_DEDICATED_LIGHT:
      pipeline = optix_device->pipelines[PIP_INTERSECT];
      sbt_params.raygenRecord = sbt_data_ptr +
                                PG_RGEN_INTERSECT_DEDICATED_LIGHT * sizeof(SbtRecord);
      break;

    case DEVICE_KERNEL_SHADER_EVAL_DISPLACE:
      pipeline = optix_device->pipelines[PIP_SHADE];
      sbt_params.raygenRecord = sbt_data_ptr + PG_RGEN_EVAL_DISPLACE * sizeof(SbtRecord);
      break;
    case DEVICE_KERNEL_SHADER_EVAL_BACKGROUND:
      pipeline = optix_device->pipelines[PIP_SHADE];
      sbt_params.raygenRecord = sbt_data_ptr + PG_RGEN_EVAL_BACKGROUND * sizeof(SbtRecord);
      break;
    case DEVICE_KERNEL_SHADER_EVAL_CURVE_SHADOW_TRANSPARENCY:
      pipeline = optix_device->pipelines[PIP_SHADE];
      sbt_params.raygenRecord = sbt_data_ptr +
                                PG_RGEN_EVAL_CURVE_SHADOW_TRANSPARENCY * sizeof(SbtRecord);
      break;
    case DEVICE_KERNEL_SHADER_EVAL_VOLUME_DENSITY:
      pipeline = optix_device->pipelines[PIP_SHADE];
      sbt_params.raygenRecord = sbt_data_ptr + PG_RGEN_EVAL_VOLUME_DENSITY * sizeof(SbtRecord);
      break;

    case DEVICE_KERNEL_INTEGRATOR_INIT_FROM_CAMERA:
      pipeline = optix_device->pipelines[PIP_SHADE];
      sbt_params.raygenRecord = sbt_data_ptr + PG_RGEN_INIT_FROM_CAMERA * sizeof(SbtRecord);
      break;

    default:
      LOG_ERROR << "Invalid kernel " << device_kernel_as_string(kernel)
                << " is attempted to be enqueued.";
      return false;
  }

  sbt_params.missRecordBase = sbt_data_ptr + MISS_PROGRAM_GROUP_OFFSET * sizeof(SbtRecord);
  sbt_params.missRecordStrideInBytes = sizeof(SbtRecord);
  sbt_params.missRecordCount = NUM_MISS_PROGRAM_GROUPS;
  sbt_params.hitgroupRecordBase = sbt_data_ptr + HIT_PROGAM_GROUP_OFFSET * sizeof(SbtRecord);
  sbt_params.hitgroupRecordStrideInBytes = sizeof(SbtRecord);
  sbt_params.hitgroupRecordCount = NUM_HIT_PROGRAM_GROUPS;
#  ifdef WITH_CYCLES_PHOTON_CAUSTICS_GPU
  /* Light Bender: photon caustics. */
  if (pipeline == optix_device->pipelines[PIP_PHOTON_VOLUME]) {
    /* The caustic photon pass's beam rays use the hit group after the scene's. */
    sbt_params.hitgroupRecordCount = NUM_HIT_PROGRAM_GROUPS + 1;
  }
#  endif
  sbt_params.callablesRecordBase = sbt_data_ptr + CALLABLE_PROGRAM_GROUPS_BASE * sizeof(SbtRecord);
  sbt_params.callablesRecordCount = NUM_CALLABLE_PROGRAM_GROUPS;
  sbt_params.callablesRecordStrideInBytes = sizeof(SbtRecord);

#  ifdef WITH_OSL
  if (osl_shading || osl_camera) {
    sbt_params.callablesRecordCount += static_cast<unsigned int>(optix_device->osl_groups.size());
  }
#  endif

  /* Launch the ray generation program. */
  optix_device_assert(optix_device,
                      optixLaunch(pipeline,
                                  cuda_stream_,
                                  launch_params_ptr,
                                  optix_device->launch_params.data_elements,
                                  &sbt_params,
                                  work_size,
                                  1,
                                  1));

  debug_enqueue_end();

#  ifdef WITH_CYCLES_PHOTON_CAUSTICS_GPU
  /* Light Bender: photon caustics. Guiding: the credits of the photon module's surface shading
   * with shader ray tracing (above). */
  if (photon_shading && optix_device->use_photon_guide &&
      kernel == DEVICE_KERNEL_INTEGRATOR_SHADE_SURFACE_RAYTRACE && !optix_device->have_error())
  {
    return photon_guide_credit();
  }
#  endif

  return !(optix_device->have_error());
}

CCL_NAMESPACE_END

#endif /* WITH_OPTIX */
