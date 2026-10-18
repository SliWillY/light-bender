/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include "device/memory.h"

#include "integrator/photon_caustics.h"

#include "util/unique_ptr.h"
#include "util/vector.h"

CCL_NAMESPACE_BEGIN

class Device;
class DeviceQueue;

/* The caustic photon pass on the GPU (OptiX): each pass is traced on the device in batches of
 * photon paths, its photons are written out in path order and the hash grid is built over them on
 * the device, so the photon map never leaves it. The photon trace is in OptiX's photon module
 * (kernel/device/optix/kernel_photon.cu); the ordering, the grid and the surface shading with the
 * gather in the CUDA photon kernels (kernel/device/cuda/kernel_photon.cu), shading at shaders
 * with ray-tracing nodes in the photon module.
 *
 * One render call renders several samples, each gathering from its own pass's map: the passes are
 * traced first and their maps kept side by side in the map memory (begin_maps(), build_map(),
 * use_maps()), as many as it holds, so the camera samples of the call run together as in a render
 * without photons. The estimator is the same as with one pass per call.
 *
 * Memory: the batch's output, the pass's photon arrays and the map memory are allocated by
 * reserve() before the integrator states, which then take what is left (decision D50); all are
 * sized by the photons stored, not by the paths. A batch or pass that stores more photons than its
 * arrays hold grows them if the device has the memory, and is traced again; otherwise a batch
 * traces fewer paths, and a pass keeps the photons of its first paths, scaled to the whole pass
 * (PhotonPassGPUStats). The map memory holds at least one pass's map: with less room for more,
 * every call renders one sample (logged).
 */
class PhotonCausticsGPU {
 public:
  PhotonCausticsGPU(Device *device, DeviceQueue *queue);
  ~PhotonCausticsGPU();

  /* Allocate the memory of passes of `num_paths` photon paths: the batch slots, the photon arrays
   * for a first estimate of the stored photons and the map memory. Call before the integrator
   * states are allocated; later calls only grow the batch slots for more paths. */
  void reserve(int num_paths);

  /* Trace pass `emit` of `num_paths` photon paths, in batches of at most `max_batch_paths` (the
   * integrator states, which the trace uses as scratch), keeping its photons for build_map() with
   * the gather parameters of `map` (PhotonCausticsPass::map_params()). With `emitters_changed` the
   * emitter arrays that `emit` points to are uploaded first. Returns false if the device has an
   * error. */
  bool trace_pass(const KernelPhotonEmit &emit,
                  bool emitters_changed,
                  int num_paths,
                  int max_batch_paths,
                  const KernelPhotonMap &map,
                  PhotonPassGPUStats &stats);

  /* The maps of one render call. begin_maps() drops the last call's. build_map() builds the grid
   * of the pass traced last as the call's next map, if the map memory has room for it beside the
   * call's other maps, and returns whether it did; the pass is kept otherwise, and the next call's
   * first build_map() builds it. use_maps() puts the call's maps in the launch parameters: map k
   * for sample first_sample + k. */
  void begin_maps();
  bool build_map(PhotonPassGPUStats &stats);
  void use_maps(int first_sample);
  int num_maps() const
  {
    return num_maps_;
  }
  /* Most maps, so passes, in one render call. */
  int max_maps() const;

  /* No photon map for the next samples. */
  void clear_map();

  /* Device memory in use, in bytes. */
  size_t memory_size();

 private:
  /* The photons of one batch of paths, sorted into path order and appended to the pass array at
   * out_base, as many as it holds. r_num_stored: the photons the batch stored (also those that
   * didn't fit); r_output_full: the batch's output was too small and can't grow, nothing done. */
  bool trace_batch(uint path_offset,
                   int num_paths,
                   size_t out_base,
                   PhotonPassGPUStats &stats,
                   size_t &r_num_stored,
                   bool &r_output_full);
  /* After trace_batch(): the batch path of the batch's photon `room` in path order, so the number
   * of its first paths whose photons all fit in `room`, with their photons in r_num_kept. */
  int batch_paths_fitting(size_t room, size_t &r_num_kept);
  /* The grid over the pass's num_photons photons into the map memory at map_photons_used_ and
   * map_cells_used_, with `table_size` slots. */
  void build_grid(size_t num_photons, size_t table_size);
  /* Grow the map memory to hold `num_photons` photons and `num_cells` slot entries. Only while it
   * holds no map. */
  bool alloc_map_memory(size_t num_photons, size_t num_cells);

  /* Exclusive scan of n uints from `in` to `out` (in place allowed). */
  void scan(device_ptr in, device_ptr out, int n, int level = 0);
  /* Stable sort of n (key, value) pairs by the low `bits` bits of the key: in the a arrays to
   * begin with, returns whether the result is in the b arrays. */
  bool sort_pairs(device_ptr keys_a,
                  device_ptr values_a,
                  device_ptr keys_b,
                  device_ptr values_b,
                  int n,
                  int bits);

  bool alloc_pass_arrays(size_t capacity);
  bool alloc_batch_output(size_t capacity);
  size_t pass_bytes_per_photon() const;
  bool device_has_memory(size_t bytes);
  static size_t batch_bytes_per_photon();
  void dump_pass(const KernelPhotonEmit &emit, size_t num_photons);

  Device *device_;
  DeviceQueue *queue_;

  /* Emission parameters and the emitter arrays they point to. */
  device_vector<KernelPhotonEmit> emit_;
  device_vector<int> light_ids_;
  device_vector<float> light_cdf_;
  device_vector<float> light_aim_probability_;
  device_vector<int> light_volume_init_;
  device_vector<KernelPhotonMeshEmitter> mesh_emitters_;
  device_vector<int> mesh_prims_;
  device_vector<float> mesh_cdf_;

  /* One batch of photon paths (KernelPhotonBatch): its photons in the order they were stored,
   * their keys, and the sort into path order. */
  device_vector<KernelPhotonBatch> batch_;
  device_vector<uint> counters_;
  device_only_memory<KernelPhotonGPU> batch_photons_;
  device_vector<uint> batch_keys_;
  device_only_memory<uint> batch_keys_b_;
  device_only_memory<uint> batch_order_;
  device_only_memory<uint> batch_order_b_;
  size_t batch_capacity_ = 0;
  /* Debug budget for the photon memory (CYCLES_PHOTON_GPU_MEMORY, MB), 0 for none. */
  size_t memory_budget_ = 0;

  /* The pass's photons in path order, and the grid sort's keys and values. */
  device_only_memory<KernelPhotonGPU> pass_photons_;
  device_only_memory<uint> keys_;
  device_only_memory<uint> keys_b_;
  device_only_memory<uint> values_;
  device_only_memory<uint> values_b_;
  size_t capacity_ = 0;
  /* The pass traced last, until build_map(): its photons and its map's gather parameters. */
  size_t pending_photons_ = 0;
  KernelPhotonMap pending_map_;
  bool has_pending_ = false;

  /* Map memory: the maps of the render call side by side, each its photons sorted by slot and
   * its slot starts. */
  device_only_memory<KernelPhotonGPU> map_photons_;
  device_only_memory<uint> map_cells_;
  size_t map_photons_used_ = 0;
  size_t map_cells_used_ = 0;
  int num_maps_ = 0;
  /* A render call with room for one map only was logged, and the memory the first photon trace
   * took. */
  bool logged_one_map_ = false;
  bool first_trace_logged_ = false;

  /* Scratch of scan() per recursion level, and the sort's digit histograms. */
  vector<unique_ptr<device_only_memory<uint>>> scan_block_sums_;
  device_only_memory<uint> histogram_;

  /* The call's maps (KernelPhotonMap with device pointers) and their table, which the gather
   * reads. */
  device_vector<KernelPhotonMap> maps_;
  device_vector<KernelPhotonMapsGPU> maps_table_;
};

CCL_NAMESPACE_END
