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
  /* The caustic photon pass's CUDA binaries (load_photon_kernels()). The photon binary
   * (kernel_photon.cu) holds the pass's kernels; the coop binary beside it (kernel_photon_coop.cu,
   * M3.IQF) the camera's surface shading with the general gather, for interactive sessions. Each
   * exists without Guiding's code and with it (kernel_photon_guide.cu,
   * kernel_photon_coop_guide.cu; M3.7.T3 run 12): a pair loads when a render first needs it and
   * stays, and the kernels in use are those of the pair the last load_photon_kernels() or
   * use_photon_kernels() asked for. A render with Guiding on loads both pairs: its passes that are
   * emitted without Guiding and its render calls that count nothing run the pair without Guiding's
   * code (M3.7.T3 run 21).
   *
   * Per binary: its module, or null; its copy of kernel_params, which const_copy_to() keeps equal
   * to the main binary's; its pointer to the photon maps of the render call (photon_set_maps());
   * and for a coop binary the general gather's per-warp slots (kernel_photon.cu,
   * PhotonGeneralPool). */
  enum {
    PHOTON_BINARY_MAIN = 0,
    PHOTON_BINARY_COOP = 1,
    /* Added to the two above: their guided copies. */
    PHOTON_BINARY_GUIDE = 2,
    PHOTON_BINARY_NUM = 4,
  };
  struct PhotonBinary {
    CUmodule module = nullptr;
    CUdeviceptr kernel_params = 0;
    CUdeviceptr kernel_maps = 0;
    CUdeviceptr general_pool = 0;
    size_t general_pool_bytes = 0;
    bool general_pool_tried = false;
  };
  PhotonBinary photon_binaries_[PHOTON_BINARY_NUM];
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
  /* Load the caustic photon pass's CUDA kernels (kernel_photon.cu), compiled for kernel_features
   * where kernels compile at run time, and make them the photon kernels in use: the binaries
   * with Guiding's code if `guide`, else those without it. Each pair is read once. */
  bool load_photon_kernels(uint64_t kernel_features, bool guide);
  /* Make a loaded pair the photon kernels in use (no binary is read here). Guiding's own kernels
   * stay those of the guided binary while it is loaded: they are launched for counted passes
   * only, whatever pair shades or sorts. */
  void use_photon_kernels(bool guide);
  /* The photon maps (KernelPhotonMapsGPU) the photon kernels' surface shading gathers from. */
  void photon_set_maps(const void *host, size_t size);
  bool load_photon_binary(PhotonBinary &binary, const string &cubin, CUdeviceptr main_kernel_params);
  void photon_alloc_general_pool(PhotonBinary &coop);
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
