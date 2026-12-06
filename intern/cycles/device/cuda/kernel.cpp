/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#ifdef WITH_CUDA

#  include "device/cuda/kernel.h"
#  include "device/cuda/device_impl.h"

CCL_NAMESPACE_BEGIN

void CUDADeviceKernels::load(CUDADevice *device)
{
  CUmodule cuModule = device->cuModule;

  for (int i = 0; i < (int)DEVICE_KERNEL_NUM; i++) {
    CUDADeviceKernel &kernel = kernels_[i];

    if (!device_kernel_has_gpu_function((DeviceKernel)i)) {
      continue;
    }

    const std::string function_name = std::string("kernel_gpu_") +
                                      device_kernel_as_string((DeviceKernel)i);
    cuda_device_assert(device,
                       cuModuleGetFunction(&kernel.function, cuModule, function_name.c_str()));

    if (kernel.function) {
      cuda_device_assert(device, cuFuncSetCacheConfig(kernel.function, CU_FUNC_CACHE_PREFER_L1));

      cuda_device_assert(
          device,
          cuOccupancyMaxPotentialBlockSize(
              &kernel.min_blocks, &kernel.num_threads_per_block, kernel.function, nullptr, 0, 0));
    }
    else {
      LOG_ERROR << "Unable to load kernel " << function_name;
    }
  }

  loaded = true;
}

#  ifdef WITH_CYCLES_PHOTON_CAUSTICS_GPU
/* Light Bender: photon caustics. */
void CUDADeviceKernels::load_photon(CUDADevice *device,
                                    CUmodule module,
                                    const bool guide,
                                    const bool keep_guide_kernels)
{
  for (int i = 0; i < (int)DEVICE_KERNEL_NUM; i++) {
    if (!device_kernel_is_photon_cuda((DeviceKernel)i)) {
      continue;
    }
    CUDADeviceKernel &kernel = kernels_[i];
    if (!guide && i >= DEVICE_KERNEL_PHOTON_GUIDE_EMITTED && i <= DEVICE_KERNEL_PHOTON_GUIDE_CREDIT)
    {
      /* Guiding's own kernels are in the guided binary only (kernel_photon_guide.cu), and only a
       * render with Guiding on launches them. Such a render keeps them while its passes without
       * Guiding run this binary (CUDADevice::use_photon_kernels()). */
      if (!keep_guide_kernels) {
        kernel.function = nullptr;
      }
      continue;
    }
    const std::string function_name = std::string("kernel_gpu_") +
                                      device_kernel_as_string((DeviceKernel)i);
    if (i == DEVICE_KERNEL_INTEGRATOR_INIT_FROM_CAMERA_PHOTON) {
      /* The camera kernel of frames with time slabs is optional: a photon binary without it
       * renders such frames without slabs (Device::has_photon_camera_kernel()). */
      if (cuModuleGetFunction(&kernel.function, module, function_name.c_str()) != CUDA_SUCCESS) {
        kernel.function = nullptr;
        LOG_WARNING << "Caustic photons: the photon kernels have no " << function_name
                    << "; motion blur renders without time slabs";
        continue;
      }
    }
    else {
      cuda_device_assert(device,
                         cuModuleGetFunction(&kernel.function, module, function_name.c_str()));
    }
    if (kernel.function) {
      cuda_device_assert(device, cuFuncSetCacheConfig(kernel.function, CU_FUNC_CACHE_PREFER_L1));
      if (i == DEVICE_KERNEL_INTEGRATOR_SHADE_SURFACE_PHOTON ||
          i == DEVICE_KERNEL_INTEGRATOR_INIT_FROM_CAMERA_PHOTON)
      {
        /* Surface shading and the camera kernel of frames with time slabs: launched as the main
         * binary's kernels are (load()). */
        cuda_device_assert(device,
                           cuOccupancyMaxPotentialBlockSize(&kernel.min_blocks,
                                                            &kernel.num_threads_per_block,
                                                            kernel.function,
                                                            nullptr,
                                                            0,
                                                            0));
      }
      else {
        /* The kernels' tiles and shared memory are sized for this block size. */
        kernel.num_threads_per_block = 256;
        kernel.min_blocks = 1;
      }
    }
    else {
      LOG_ERROR << "Unable to load kernel " << function_name;
    }
  }
}

void CUDADeviceKernels::load_photon_coop(CUDADevice *device, CUmodule module)
{
  load_photon_shade(device, module, photon_coop_shade_);
}

void CUDADeviceKernels::load_photon_classes(CUDADevice *device,
                                            CUmodule module,
                                            CUmodule coop_module)
{
  load_photon_shade(device, module, photon_classes_shade_);
  load_photon_shade(device, coop_module, photon_coop_classes_shade_);
}

void CUDADeviceKernels::load_photon_shade(CUDADevice *device,
                                          CUmodule module,
                                          CUDADeviceKernel &kernel)
{
  const std::string function_name = std::string("kernel_gpu_") +
                                    device_kernel_as_string(
                                        DEVICE_KERNEL_INTEGRATOR_SHADE_SURFACE_PHOTON);
  if (module == nullptr ||
      cuModuleGetFunction(&kernel.function, module, function_name.c_str()) != CUDA_SUCCESS)
  {
    kernel.function = nullptr;
    return;
  }
  /* As the photon binary's (load_photon()). */
  cuda_device_assert(device, cuFuncSetCacheConfig(kernel.function, CU_FUNC_CACHE_PREFER_L1));
  cuda_device_assert(
      device,
      cuOccupancyMaxPotentialBlockSize(
          &kernel.min_blocks, &kernel.num_threads_per_block, kernel.function, nullptr, 0, 0));
}
#  endif

const CUDADeviceKernel &CUDADeviceKernels::get(DeviceKernel kernel) const
{
#  ifdef WITH_CYCLES_PHOTON_CAUSTICS_GPU
  if (kernel == DEVICE_KERNEL_INTEGRATOR_SHADE_SURFACE_PHOTON) {
    /* The direct caustic's classes (M3.11.T1): the classed copy of the kernel in use. Without the
     * coop binary's copy, interactive sessions gather general receivers in place, as without the
     * coop binary. */
    if (use_photon_classes_) {
      if (use_photon_coop_ && photon_coop_classes_shade_.function) {
        return photon_coop_classes_shade_;
      }
      if (photon_classes_shade_.function) {
        return photon_classes_shade_;
      }
    }
    if (use_photon_coop_ && photon_coop_shade_.function) {
      return photon_coop_shade_;
    }
  }
#  endif
  return kernels_[(int)kernel];
}

bool CUDADeviceKernels::available(DeviceKernel kernel) const
{
  return kernels_[(int)kernel].function != nullptr;
}

CCL_NAMESPACE_END

#endif /* WITH_CUDA */
