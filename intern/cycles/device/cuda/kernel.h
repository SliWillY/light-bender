/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#ifdef WITH_CUDA

#  include "device/kernel.h"

#  ifdef WITH_CUDA_DYNLOAD
#    include "cuew.h"
#  else
#    include <cuda.h>
#  endif

CCL_NAMESPACE_BEGIN

class CUDADevice;

/* CUDA kernel and associate occupancy information. */
class CUDADeviceKernel {
 public:
  CUfunction function = nullptr;

  int num_threads_per_block = 0;
  int min_blocks = 0;
};

/* Cache of CUDA kernels for each DeviceKernel. */
class CUDADeviceKernels {
 public:
  void load(CUDADevice *device);
#  ifdef WITH_CYCLES_PHOTON_CAUSTICS_GPU
  /* Light Bender: The caustic photon pass's kernels, from their own module: the photon binary, or
   * with `guide` its copy with Guiding's code, the only one that holds Guiding's own kernels
   * (M3.7.T3 run 12). Called again when a render needs the other one (a session whose Guiding
   * was switched): every photon kernel is then that module's. */
  void load_photon(CUDADevice *device, CUmodule module, bool guide, bool keep_guide_kernels);
  /* The photon surface shading with the general gather, from the coop module (M3.IQF) of the
   * same pair, or none (a null module): get() returns it for
   * DEVICE_KERNEL_INTEGRATOR_SHADE_SURFACE_PHOTON while set_photon_coop(true). */
  void load_photon_coop(CUDADevice *device, CUmodule module);
  void set_photon_coop(const bool use)
  {
    use_photon_coop_ = use;
  }
  const CUDADeviceKernel &photon_coop_shade() const
  {
    return photon_coop_shade_;
  }
  /* The same two kernels with the direct caustic's classes (M3.11.T1), from the classed copies
   * of the same pair (kernel_photon_classes*.cu), or none (null modules): get() returns them for
   * DEVICE_KERNEL_INTEGRATOR_SHADE_SURFACE_PHOTON while set_photon_classes(true). */
  void load_photon_classes(CUDADevice *device, CUmodule module, CUmodule coop_module);
  void set_photon_classes(const bool use)
  {
    use_photon_classes_ = use;
  }
  const CUDADeviceKernel &photon_coop_classes_shade() const
  {
    return photon_coop_classes_shade_;
  }
#  endif
  const CUDADeviceKernel &get(DeviceKernel kernel) const;
  bool available(DeviceKernel kernel) const;

 protected:
  CUDADeviceKernel kernels_[DEVICE_KERNEL_NUM];
#  ifdef WITH_CYCLES_PHOTON_CAUSTICS_GPU
  CUDADeviceKernel photon_coop_shade_;
  bool use_photon_coop_ = false;
  CUDADeviceKernel photon_classes_shade_;
  CUDADeviceKernel photon_coop_classes_shade_;
  bool use_photon_classes_ = false;
  /* The photon surface shading kernel of MODULE into KERNEL, null without it. */
  static void load_photon_shade(CUDADevice *device, CUmodule module, CUDADeviceKernel &kernel);
#  endif
  bool loaded = false;
};

CCL_NAMESPACE_END

#endif /* WITH_CUDA */
