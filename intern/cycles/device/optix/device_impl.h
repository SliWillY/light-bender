/* SPDX-FileCopyrightText: 2019 NVIDIA Corporation
 * SPDX-FileCopyrightText: 2019-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#ifdef WITH_OPTIX

#  include "device/cuda/device_impl.h"
#  include "device/optix/util.h"  // IWYU pragma: keep
#  include "kernel/osl/globals.h"

#  include "util/task.h"

#  ifdef WITH_CYCLES_PHOTON_CAUSTICS_GPU
/* Light Bender: photon caustics. */
#  include <functional>
#  include <mutex>
#  endif

CCL_NAMESPACE_BEGIN

class BVHOptiX;
struct KernelParamsOptiX;

/* List of OptiX program groups. */
enum {
  /* Ray generation */
  PG_RGEN_INTERSECT_CLOSEST,
  PG_RGEN_INTERSECT_SHADOW,
  PG_RGEN_INTERSECT_SUBSURFACE,
  PG_RGEN_INTERSECT_VOLUME_STACK,
  PG_RGEN_INTERSECT_DEDICATED_LIGHT,
  PG_RGEN_INTERSECT_MNEE,
  PG_RGEN_SHADE_BACKGROUND,
  PG_RGEN_SHADE_LIGHT_NEE,
  PG_RGEN_SHADE_LIGHT_FORWARD,
  PG_RGEN_SHADE_SURFACE,
  PG_RGEN_SHADE_SURFACE_RAYTRACE,
  PG_RGEN_SHADE_VOLUME,
  PG_RGEN_SHADE_VOLUME_RAY_MARCHING,
  PG_RGEN_SHADE_SHADOW,
  PG_RGEN_SHADE_DEDICATED_LIGHT,
  PG_RGEN_EVAL_DISPLACE,
  PG_RGEN_EVAL_BACKGROUND,
  PG_RGEN_EVAL_CURVE_SHADOW_TRANSPARENCY,
  PG_RGEN_INIT_FROM_CAMERA,
  PG_RGEN_EVAL_VOLUME_DENSITY,
#  ifdef WITH_CYCLES_PHOTON_CAUSTICS_GPU
  /* Light Bender: Caustic photon pass (kernel_photon.cu, kernel_photon_volume.cu). */
  PG_RGEN_PHOTON_TRACE,
  PG_RGEN_SHADE_SURFACE_RAYTRACE_PHOTON,
  PG_RGEN_SHADE_VOLUME_PHOTON,
  PG_RGEN_PHOTON_BEAM_CHECK,
  /* Guiding: the first two from the modules without its code (PIP_PHOTON_TRACE_PLAIN). */
  PG_RGEN_PHOTON_TRACE_PLAIN,
  PG_RGEN_SHADE_SURFACE_RAYTRACE_PHOTON_PLAIN,
  /* Light Bender (D63), M3.13.T3-D: a separate trace until the split stands down. */
  PG_RGEN_PHOTON_TRACE_SPLIT,
#  endif

  /* Miss */
  PG_MISS,

  /* Hit */
  PG_HITD, /* Default hit group. */
  PG_HITS, /* __SHADOW_RECORD_ALL__ hit group. */
  PG_HITL, /* __BVH_LOCAL__ hit group (only used for triangles). */
  PG_HITV, /* __VOLUME__ hit group. */
  PG_HITD_MOTION,
  PG_HITS_MOTION,
  PG_HITL_MOTION,
  PG_HITV_MOTION,
  PG_HITD_CURVE_LINEAR,
  PG_HITS_CURVE_LINEAR,
  PG_HITV_CURVE_LINEAR,
  PG_HITL_CURVE_LINEAR,
  PG_HITD_CURVE_LINEAR_MOTION,
  PG_HITS_CURVE_LINEAR_MOTION,
  PG_HITV_CURVE_LINEAR_MOTION,
  PG_HITL_CURVE_LINEAR_MOTION,
  PG_HITD_CURVE_RIBBON,
  PG_HITS_CURVE_RIBBON,
  PG_HITV_CURVE_RIBBON,
  PG_HITL_CURVE_RIBBON,
  PG_HITD_POINTCLOUD,
  PG_HITS_POINTCLOUD,
  PG_HITV_POINTCLOUD,
  PG_HITL_POINTCLOUD,
#  ifdef WITH_CYCLES_PHOTON_CAUSTICS_GPU
  /* Light Bender: photon caustics. */
  /* The caustic photon pass's beam estimate (kernel_photon_volume.cu): after the scene's hit
   * groups, in the SBT only of the launches of PIP_PHOTON_VOLUME (PHOTON_BEAM_SBT_OFFSET). */
  PG_HIT_PHOTON_BEAM,
#  endif

  /* Callable */
  PG_CALL_SVM_AO,
  PG_CALL_SVM_BEVEL,

  NUM_PROGRAM_GROUPS
};

static const int MISS_PROGRAM_GROUP_OFFSET = PG_MISS;
static const int NUM_MISS_PROGRAM_GROUPS = 1;
static const int HIT_PROGAM_GROUP_OFFSET = PG_HITD;
static const int NUM_HIT_PROGRAM_GROUPS = 24;
static const int CALLABLE_PROGRAM_GROUPS_BASE = PG_CALL_SVM_AO;
static const int NUM_CALLABLE_PROGRAM_GROUPS = 2;

/* List of OptiX pipelines. */
#  ifdef WITH_CYCLES_PHOTON_CAUSTICS_GPU
/* Light Bender: photon caustics. */
/* PIP_PHOTON_TRACE: the caustic photon pass's photon trace, in a pipeline of its own so that its
 * stack is set by it alone; PIP_PHOTON_SHADE: its shading with shader ray-tracing nodes;
 * PIP_PHOTON_VOLUME: volume shading with its beam estimate (Volume Caustics).
 * PIP_PHOTON_TRACE_PLAIN, PIP_PHOTON_SHADE_PLAIN: with Guiding on, the first two from the modules
 * without Guiding's code, for the passes that are emitted without it and the render calls whose
 * maps take no credits (OptiXDevice::photon_plain_kernels). */
enum {
  PIP_SHADE,
  PIP_INTERSECT,
  PIP_PHOTON_TRACE,
  PIP_PHOTON_SHADE,
  PIP_PHOTON_VOLUME,
  PIP_PHOTON_TRACE_PLAIN,
  PIP_PHOTON_SHADE_PLAIN,
  PIP_PHOTON_TRACE_SPLIT,
  NUM_PIPELINES
};
#  else
enum { PIP_SHADE, PIP_INTERSECT, NUM_PIPELINES };
#  endif

/* A single shader binding table entry. */
struct SbtRecord {
  char header[OPTIX_SBT_RECORD_HEADER_SIZE];
};

class OptiXDevice : public CUDADevice {
 public:
  OptixDeviceContext context = nullptr;

  OptixModule optix_module = nullptr;
  OptixModule mnee_module = nullptr;
  OptixModule shader_raytrace_module = nullptr;
#  ifdef WITH_CYCLES_PHOTON_CAUSTICS_GPU
  /* Light Bender: photon caustics. */
  /* Caustic photon pass: its modules, the photon trace with the lean shader data in its own
   * (kernel_photon_lean.cu), and whether surface shading runs there (load_kernels()). */
  OptixModule photon_module = nullptr;
  OptixModule photon_lean_module = nullptr;
  /* Light Bender (D63), M3.13.T3-D: only the trace needs a split copy. Keep the
   * ordinary trace and camera modules available for the rest of the render. */
  OptixModule photon_split_module = nullptr;
  bool photon_split_kernel = false;
  bool use_photon_shading = false;
  /* Time slabs (M3.6.T3 item 7): the render call's camera paths start in the CUDA photon binary's
   * camera kernel (PhotonCausticsGPU::use_maps(), photon_const_copy_to()). */
  bool use_photon_camera = false;
  /* Guiding (M3.7.T3): the render call's maps take their gathers' credits, so the queue launches
   * the photon binary's credit kernel after each surface shading kernel
   * (PhotonCausticsGPU::use_maps(), OptiXDeviceQueue::enqueue()). */
  bool use_photon_guide = false;
  /* Guiding (M3.7.T3 run 21): a render with Guiding on emits some passes without it and counts
   * nothing for them (the passes of the session's map cache, PhotonCausticsPass::
   * guide_begin_pass()). Such a pass must cost what it costs with Guiding off, so the modules
   * without Guiding's code are loaded beside the guided ones (photon_has_plain_kernels, their
   * pipelines PIP_PHOTON_TRACE_PLAIN and PIP_PHOTON_SHADE_PLAIN), and PhotonCausticsGPU names the
   * pair before each photon trace and each render call (photon_const_copy_to(),
   * "photon_guide_kernels"): photon_plain_kernels while the plain pair is the one in use, for the
   * queue's choice of pipeline and, in CUDADevice, of the photon binaries. */
  OptixModule photon_plain_module = nullptr;
  OptixModule photon_lean_plain_module = nullptr;
  bool photon_has_plain_kernels = false;
  bool photon_plain_kernels = false;
  /* Volume Caustics: the module with the beam estimate, and whether volume shading runs there. */
  OptixModule photon_volume_module = nullptr;
  bool use_photon_volume_shading = false;
  /* The photon pass's launch parameters have their first values (load_kernels()). */
  bool photon_launch_params_set = false;
#  endif
  OptixModule builtin_modules[4] = {};
  OptixPipeline pipelines[NUM_PIPELINES] = {};
  OptixProgramGroup groups[NUM_PROGRAM_GROUPS] = {};
  OptixPipelineCompileOptions pipeline_options = {};

#  ifdef WITH_OSL
  OSLGlobals osl_globals;
  vector<OptixModule> osl_modules;
  vector<OptixProgramGroup> osl_groups;
  OptixModule osl_camera_module = nullptr;
  OptixModule osl_shadow_module = nullptr;
  OptixModule osl_shadow_curve_module = nullptr;
  OptixModule osl_volume_module = nullptr;
  device_vector<uint8_t> osl_colorsystem;
#  endif

  device_vector<SbtRecord> sbt_data;
  device_only_memory<KernelParamsOptiX> launch_params;

 private:
  OptixTraversableHandle tlas_handle = 0;
  vector<unique_ptr<device_only_memory<char>>> delayed_free_bvh_memory;
  thread_mutex delayed_free_bvh_mutex;
#  ifdef WITH_CYCLES_PHOTON_CAUSTICS_GPU
  /* Light Bender: Caustic photon pass: whether the card and the build have its kernels, found once
   * (has_photon_caustics_kernels()). */
  mutable std::once_flag photon_kernels_once_;
  mutable bool photon_kernels_available_ = false;
  /* The same for the photon volume module (has_photon_volume_kernels()). */
  mutable std::once_flag photon_volume_kernels_once_;
  mutable bool photon_volume_kernels_available_ = false;
  /* The same for Guiding's binary and modules (has_photon_guide_kernels()). */
  mutable std::once_flag photon_guide_kernels_once_;
  mutable bool photon_guide_kernels_available_ = false;
  /* Light Bender (D63), B9: the two split modules. */
  mutable std::once_flag photon_split_kernels_once_;
  mutable bool photon_split_kernels_available_ = false;
  /* The same for the classed copies of the photon binaries (has_photon_classes_kernels()). */
  mutable std::once_flag photon_classes_kernels_once_;
  mutable bool photon_classes_kernels_available_ = false;
#  endif

 public:
  OptiXDevice(const DeviceInfo &info, Stats &stats, Profiler &profiler, bool headless);
  ~OptiXDevice() override;

  BVHLayoutMask get_bvh_layout_mask(uint64_t kernel_features) const override;

  string compile_kernel_get_common_cflags(uint64_t kernel_features);

  void create_optix_module(TaskPool &pool,
                           OptixModuleCompileOptions &module_options,
                           string &ptx_data,
                           OptixModule &module,
                           OptixResult &failure_reason);

  bool load_kernels(uint64_t kernel_features) override;

  bool load_osl_kernels() override;

#  ifdef WITH_CYCLES_PHOTON_CAUSTICS_GPU
  /* Light Bender: the caustic photon pass's part of load_kernels(), of the destructor and of
   * const_copy_to() (device_impl_photon.cpp). */
  /* Which of its modules the scene's kernel features need. */
  struct PhotonModuleUse {
    /* The photon pass renders on this device. */
    bool photons = false;
    /* The photon trace with the full shader data (else the lean one, kernel_photon_lean.cu). */
    bool full = false;
    /* Guiding: the modules are their guided copies (kernel_photon_guide.cu). */
    bool guide = false;
    /* Light Bender (D63), M3.13.T3-D: one trace for both kinds of passes. */
    bool split = false;
    /* Guiding: the modules without its code are loaded too, for the passes emitted without it. */
    bool plain = false;
    /* The photon module, the lean photon module, the volume module (Volume Caustics). */
    bool module = false;
    bool lean_module = false;
    bool volume = false;
  };
  /* The modules' PTX and the results of creating them, alive until the pool's tasks are done. */
  struct PhotonModuleLoad {
    string ptx_data;
    string lean_ptx_data;
    string volume_ptx_data;
    string plain_ptx_data;
    string lean_plain_ptx_data;
    string split_ptx_data;
    OptixModuleCompileOptions module_options = {};
    OptixResult result = OPTIX_SUCCESS;
    OptixResult lean_result = OPTIX_SUCCESS;
    OptixResult volume_result = OPTIX_SUCCESS;
    OptixResult plain_result = OPTIX_SUCCESS;
    OptixResult lean_plain_result = OPTIX_SUCCESS;
    OptixResult split_result = OPTIX_SUCCESS;
  };
  static PhotonModuleUse photon_module_use(uint64_t kernel_features,
                                           bool use_osl_shading,
                                           bool use_shader_raytrace);
  void photon_modules_destroy();
  bool photon_modules_read(
      const PhotonModuleUse &use,
      const std::function<bool(const string &, string &)> &load_optional_module,
      PhotonModuleLoad &load);
  void photon_modules_create(const PhotonModuleUse &use,
                             TaskPool &pool,
                             const OptixModuleCompileOptions &module_options,
                             PhotonModuleLoad &load);
  bool photon_modules_created(const PhotonModuleLoad &load);
  void photon_program_groups(const PhotonModuleUse &use,
                             bool use_shader_raytrace,
                             OptixProgramGroupDesc *group_descs);
  bool photon_pipelines_create(
      const PhotonModuleUse &use,
      uint64_t kernel_features,
      bool use_shader_raytrace,
      const OptixPipelineLinkOptions &link_options,
      const std::function<void(vector<OptixProgramGroup> &)> &add_hit_miss_program_groups,
      const std::function<vector<OptixStackSizes>(OptixPipeline,
                                                  const vector<OptixProgramGroup> &,
                                                  unsigned int &)> &get_pipeline_stack_size);
  bool photon_const_copy_to(const char *name, void *host, size_t size);

  /* Why the caustic photon pass can't render on the card with this CUDA device number, with
   * this build's kernels; empty if it can (has_photon_caustics_kernels(), and the UI through
   * device_optix_photon_caustics_available()). */
  static string photon_kernels_missing_reason(int cuda_device);
  /* The same for Guiding's CUDA binary and OptiX modules (has_photon_guide_kernels()). */
  static string photon_guide_kernels_missing_reason(int cuda_device);
  /* The same for the classed copies of the photon binaries (has_photon_classes_kernels()). */
  static string photon_classes_kernels_missing_reason(int cuda_device);
  bool has_photon_caustics_kernels() const override;
  bool has_photon_volume_kernels() const override;
  bool has_photon_guide_kernels() const override;
  /* Light Bender (D63), B9. */
  bool has_photon_split_kernels() const override;
  bool has_photon_classes_kernels() const override;
  bool has_photon_camera_kernel() const override;

  bool photon_accel_sizes(
      bool instances, int num, size_t &r_output, size_t &r_temp, bool compact) override;
  bool photon_accel_build(DeviceQueue *queue,
                          bool instances,
                          device_ptr input,
                          int num,
                          device_ptr temp,
                          size_t temp_size,
                          device_ptr output,
                          size_t output_size,
                          uint64_t &r_handle,
                          bool compact,
                          device_ptr compacted_size) override;
  bool photon_accel_compact(DeviceQueue *queue,
                            uint64_t handle,
                            device_ptr output,
                            size_t output_size,
                            uint64_t &r_handle) override;
#  endif

  bool build_optix_bvh(BVHOptiX *bvh,
                       OptixBuildOperation operation,
                       const OptixBuildInput &build_input,
                       uint16_t num_motion_steps);

  void build_bvh(BVH *bvh, Progress &progress, bool refit) override;

  void release_bvh(BVH *bvh) override;
  void free_bvh_memory_delayed();

  void const_copy_to(const char *name, void *host, const size_t size) override;

  void update_launch_params(const size_t offset, void *data, const size_t data_size);

  unique_ptr<DeviceQueue> gpu_queue_create() override;

  OSLGlobals *get_cpu_osl_memory() override;
};

CCL_NAMESPACE_END

#endif /* WITH_OPTIX */
