/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#ifdef WITH_CUDA

#  include "device/cuda/kernel.h"
#  include "device/cuda/queue.h"
#  include "device/cuda/util.h"
#  include "device/device.h"

#  ifdef WITH_CUDA_DYNLOAD
#    include "cuew.h"
#  else
#    include <cuda.h>
#    include <cudaGL.h>
#  endif

CCL_NAMESPACE_BEGIN

class DeviceQueue;

class CUDADevice : public GPUDevice {

  friend class CUDAContextScope;

 public:
  CUdevice cuDevice;
  CUcontext cuContext;
  CUmodule cuModule;
#  ifdef WITH_CYCLES_PHOTON_CAUSTICS_GPU
  /* Light Bender: photon caustics. */
  /* The caustic photon pass's kernels (load_photon_kernels()), or null; their binary's copy of
   * kernel_params, which const_copy_to() keeps equal to the main binary's, and its pointer to the
   * photon maps of the render call (photon_set_maps()). */
  CUmodule cuPhotonModule = nullptr;
  CUdeviceptr photon_kernel_params_ = 0;
  CUdeviceptr photon_kernel_maps_ = 0;
  /* The camera's surface shading with the general gather, for interactive sessions
   * (kernel_photon_coop.cu, load_photon_coop_kernel()), or null; its binary's copies of
   * kernel_params and the maps' pointer, kept as the photon binary's; the general gather's
   * per-warp slots (kernel_photon.cu, PhotonGeneralPool). */
  CUmodule cuPhotonCoopModule = nullptr;
  CUdeviceptr photon_coop_kernel_params_ = 0;
  CUdeviceptr photon_coop_kernel_maps_ = 0;
  CUdeviceptr photon_general_pool_ = 0;
  size_t photon_general_pool_bytes_ = 0;
#  endif
  bool integrated_gpu = false;
  int pitch_alignment;
  int max_shared_mem_bytes = 0;
  int cuDevId;
  int cuDevArchitecture;
  bool first_error;
  int scene_max_shaders_ = 0;

  CUDADeviceKernels kernels;

  static bool have_precompiled_kernels();

  BVHLayoutMask get_bvh_layout_mask(uint64_t kernel_features) const override;

  void set_error(const string &error) override;

  CUDADevice(const DeviceInfo &info, Stats &stats, Profiler &profiler, bool headless);

  ~CUDADevice() override;

  bool support_device(const uint64_t kernel_features);

  bool check_peer_access(Device *peer_device) override;

  bool use_adaptive_compilation();

  string compile_kernel_get_common_cflags(uint64_t kernel_features);

  string compile_kernel(const string &cflags, const char *name, bool optix = false);

  bool load_kernels(uint64_t kernel_features) override;
#  ifdef WITH_CYCLES_PHOTON_CAUSTICS_GPU
  /* Light Bender: photon caustics. */
  /* Load the caustic photon pass's CUDA kernels (kernel_photon.cu), once, compiled for
   * kernel_features where kernels compile at run time. */
  bool load_photon_kernels(uint64_t kernel_features);
  /* The photon maps (KernelPhotonMapsGPU) the photon kernels' surface shading gathers from. */
  void photon_set_maps(const void *host, size_t size);
  void load_photon_coop_kernel(const string &photon_cubin, CUdeviceptr main_kernel_params);
  void photon_alloc_general_pool();
#  endif
  void reserve_local_memory(uint64_t kernel_features);

  /* All memory types. */
  void mem_alloc(device_memory &mem) override;
  void mem_copy_to(device_memory &mem) override;
  void mem_move_to_host(device_memory &mem) override;
  void mem_copy_from(
      device_memory &mem, const size_t y, size_t w, const size_t h, size_t elem) override;
  void mem_zero(device_memory &mem) override;
  void mem_free(device_memory &mem) override;

  device_ptr mem_alloc_sub_ptr(device_memory &mem, const size_t offset, size_t /*size*/) override;

  /* Global memory. */
  void global_alloc(device_memory &mem);
  void global_copy_to(device_memory &mem);
  void global_free(device_memory &mem);

  /* Image memory. */
  void image_alloc(device_image &mem);
  void image_copy_to(device_image &mem);
  void image_free(device_image &mem);

  /* Device side memory. */
  GPUDevice::Mem *generic_alloc(device_memory &mem, const size_t pitch_padding = 0) override;
  void get_device_memory_info(size_t &total, size_t &free) override;
  bool alloc_device(void *&device_pointer, const size_t size) override;
  void free_device(void *device_pointer) override;

  /* Shared memory. */
  bool shared_alloc(void *&shared_pointer, const size_t size) override;
  void shared_free(void *shared_pointer, const size_t size) override;
  void *shared_to_device_pointer(const void *shared_pointer) override;

  /* Memory copy. */
  void copy_host_to_device(void *device_pointer, void *host_pointer, const size_t size) override;
  void const_copy_to(const char *name, void *host, const size_t size) override;

  bool should_use_graphics_interop(const GraphicsInteropDevice &interop_device,
                                   const bool log) override;

  unique_ptr<DeviceQueue> gpu_queue_create() override;

  int get_num_multiprocessors();
  int get_max_num_threads_per_multiprocessor();

 protected:
  bool get_device_attribute(CUdevice_attribute attribute, int *value);
  int get_device_default_attribute(CUdevice_attribute attribute, const int default_value);
};

CCL_NAMESPACE_END

#endif
