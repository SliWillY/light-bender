/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include "device/memory.h"

#include "integrator/photon_caustics.h"
#include "integrator/photon_split.h"

#include "util/unique_ptr.h"
#include "util/vector.h"

#include <functional>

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
 * Memory: the stack and local memory of the photon kernels, the batch's output, the pass's photon
 * arrays and the map memory are claimed by reserve() before the integrator states, which then take
 * what is left (decision D50); the arrays are sized by the photons stored, not by the paths. A
 * batch or pass that stores more photons than its arrays hold grows them if the device has the
 * memory, and is traced again; otherwise a batch traces fewer paths, and a pass keeps the photons
 * of its first paths, scaled to the whole pass (PhotonPassGPUStats). The map memory holds the maps
 * of one render call that its share of the budget allows, at least one pass's map: with room for
 * one only, every call renders one sample (logged). Nothing fails for want of memory (decision
 * D52): a pass whose map can't get the memory keeps fewer photons.
 */
class PhotonCausticsGPU {
 public:
  /* `launch_room_needed`: a photon trace launch was seen to take its stack's memory anew
   * (launch_room_needed()), so the photon memory leaves it free from the start. */
  PhotonCausticsGPU(Device *device, DeviceQueue *queue, bool launch_room_needed = false);
  ~PhotonCausticsGPU();

  /* Claim the memory of passes of `num_paths` photon paths: the photon kernels' stack and local
   * memory (with `shade_raytrace`, also that of shading with shader ray-tracing nodes; with
   * `volume`, Volume Caustics, that of volume shading), the batch output, the photon arrays for a
   * first estimate of the stored photons, and the map memory; `full`: the photon trace is the
   * full one (KERNEL_FEATURE_PHOTON_CAUSTICS_FULL_CLOSURES). Call before the integrator states
   * are allocated; later calls do nothing (the arrays grow by need while passes are traced).
   * reservation_holds(): whether the reservation serves such passes (up to twice the paths
   * reserved, no pipeline it didn't claim the launch memory of, and Guiding as reserved: its
   * words are in the reservation's bytes per photon, M3.7.T3F, review R-2 m2). */
  void reserve(int num_paths, bool shade_raytrace, bool volume, bool full);
  bool reservation_holds(
      int num_paths, bool shade_raytrace, bool volume, bool full, bool guiding) const;

  /* Trace pass `emit` of `num_paths` photon paths, in batches of at most `max_batch_paths` (the
   * integrator states, which the trace uses as scratch), keeping its photons for build_map() with
   * the gather parameters of `map` (PhotonCausticsPass::map_params()). With `emitters_changed` the
   * emitter arrays that `emit` points to are uploaded first; Guiding's tables also whenever they
   * differ from the device's copies. With `max_stored`, the pass keeps at
   * most that many photons (those of its first paths) and the photon arrays don't grow. With
   * `cache`, build_map() puts its map in the map cache, if that has room (cache_wants()); such a
   * pass is traced synchronously. Returns false if the device has an error. */
  bool trace_pass(const KernelPhotonEmit &emit,
                  bool emitters_changed,
                  int num_paths,
                  int max_batch_paths,
                  const KernelPhotonMap &map,
                  PhotonPassGPUStats &stats,
                  bool cache = false,
                  size_t max_stored = 0);

  /* The map cache (PhotonCausticsParams::cache_generation, M3 design §3): the maps of the first
   * passes of one scene state, in memory of their own, kept across render calls and renders.
   * cache_begin() drops them if `generation` is another. cache_wants(): whether pass `pass` would
   * be kept (within the passes the cache's memory holds). add_cached_map(): if pass `emit` of
   * `num_paths` paths is kept, add its map as the call's next one with gather radius `radius`:
   * as it is up to the radius it was built for, else with its grid (and its beam's acceleration
   * structure) built again for `radius` from the kept photons in the call's map memory. Returns 1
   * if added (stats.num_volume: the volume photons the pass stored, for the volume budget), 0 if
   * the call's map memory has no room beside its other maps (the next call's first map), -1 if
   * the pass isn't kept or can't be added (trace it). With keep_rebuilt (the final resolution
   * divider) a grid built again is built into the kept map's own memory and kept
   * (PHOTON_CACHE_HEADROOM), and with rebuild_coarse also a grid too coarse for `radius`
   * (PHOTON_CACHE_COARSE): stats.num_rebuilt. */
  void cache_begin(uint64_t generation);
  bool cache_wants(int pass) const;
  void cache_set_footprint(const KernelPhotonFootprint &footprint);
  bool cache_has(const KernelPhotonEmit &emit, int num_paths) const;
  int add_cached_map(const KernelPhotonEmit &emit,
                     int num_paths,
                     float radius,
                     bool keep_rebuilt,
                     bool rebuild_coarse,
                     PhotonPassGPUStats &stats);

  /* The maps of one render call. begin_maps() drops the last call's. build_map() builds the grid
   * of the pass traced last as the call's next map, if the map memory has room for it beside the
   * call's other maps, and returns whether it did; the pass is kept otherwise, and the next call's
   * first build_map() builds it. use_maps() puts the call's maps in the launch parameters: map k
   * for sample first_sample + k, with Radius per Pixel's term `footprint_per_radius` (0: off;
   * KernelPhotonMap::footprint_radius_scale). */
  void begin_maps();
  bool build_map(PhotonPassGPUStats &stats);
  /* `interactive`: the maps' gather cap (PhotonCausticsPass::gather_cap()). */
  void use_maps(int first_sample, float footprint_per_radius, bool interactive);
  /* Passes traced without host round trips (trace_pass()): their counters are read back once,
   * here, before use_maps(). Returns how many of the call's maps are good: from the first such pass
   * that needed the synchronous trace (its photons didn't fit the room estimated for them, or its
   * shaders missed the image cache), the maps are dropped, and the next pass traced is synchronous.
   * Adds the checked passes' statistics to `stats`. */
  int finish_maps(PhotonPassGPUStats &stats);

  /* Guiding (M3.7.T3; kernel/integrator/photon_caustics_types.h, "Guiding").
   * set_use_guiding(): the path states have the members that carry a gather's credit
   * (KERNEL_FEATURE_PHOTON_CAUSTICS_GUIDE); without them no pass is counted, and the reservation
   * leaves no room for the words. guide_counted_maps(): how many of the call's maps so far are
   * counted. guide_pull(): after the call's samples rendered, the gathers' credits and the
   * counted maps' emitted paths go into the host's counters, map by map in the call's order
   * (PhotonCausticsPass::guide_end_pass()), and the device's credits are zero again. */
  void set_use_guiding(const bool use_guiding)
  {
    use_guiding_ = use_guiding;
  }
  int guide_counted_maps() const;
  void guide_pull(PhotonCausticsPass &pass);

  /* The photon budget under Noise Threshold: begin_caustic_pixels() makes room for num_pixels
   * marks, one per pixel of the work's render buffer (false without the memory), clears them with
   * `clear`, and from then on the maps of passes up to mark_last_pass point at them
   * (KernelPhotonMap::caustic_pixels); 0 marks none. count_caustic_pixels() counts the marked
   * pixels: one small kernel and one read-back. */
  bool begin_caustic_pixels(bool clear, int mark_last_pass, size_t num_pixels);
  bool count_caustic_pixels(uint64_t &r_marked);
  int num_maps() const
  {
    return num_maps_;
  }
  /* Most maps, so passes, in one render call. */
  int max_maps() const;
  /* Light Bender (D63), M3.STF: the device address of the render call's map table
   * (KernelPhotonMapsGPU), which the camera samples' start reads (KernelWorkTile::photon_maps); 0
   * before the first use_maps(). */
  uint64_t maps_table_device_pointer() const
  {
    return uint64_t(maps_table_.device_pointer);
  }

  /* No photon map for the next samples. */
  void clear_map();

  /* Radius Mode Auto, for the pass traced last, before build_map(): the positions of its first
   * `max_surface` surface photons among its first `max_records` photons, in path order (read back
   * in chunks); its map's gather radius. */
  void pending_surface_positions(size_t max_surface,
                                 size_t max_records,
                                 vector<float3> &r_positions);
  void set_pending_radius(float radius);

  /* Whether the next passes have Volume Caustics (KERNEL_FEATURE_PHOTON_CAUSTICS_VOLUME): without
   * them they store no volume photons, which build_map() then doesn't count. */
  void set_use_volume(const bool use_volume)
  {
    /* Volume Caustics turned off: the limits volume photons set go before this pass chooses its
     * path count, whatever the order of the reservation's volume_off() (M3.5.GF-B item 2: in GV's
     * gfvol session volume_off() did come first; the pass under the old limit after the setting
     * changed was still traced with Volume Caustics, before the change reached the render). */
    if (use_volume_ && !use_volume) {
      forget_render_limits("Volume Caustics off", false);
    }
    use_volume_ = use_volume;
  }
  /* The photon loop's cancel checks (M3.VPF), or null: trace_pass() checks between its batches, in
   * an interactive session chunks of at most photon_cancel_chunk_paths() paths, and abandons the
   * pass on a cancel (PhotonPassGPUStats::cancelled). */
  void set_cancel_check(PhotonCancelCheck *check)
  {
    cancel_check_ = check;
  }

  /* Device memory in use, in bytes, with what the photon kernels' stack and local memory took. */
  size_t memory_size();
  /* Of it, Guiding's arrays: the tables, the words and the counters; 0 once Guiding is off (a
   * toggle reserves again, reservation_holds()). */
  size_t guide_memory_size();

  /* Free the volume photons' memory (Volume Caustics): the maps, their beams' acceleration
   * structures, the build's scratch, and the kept maps that have volume photons (M3 design 5.4).
   * Between renders. */
  void free_volume_memory();
  /* Volume Caustics turned off: their memory freed, and reserved again when they turn on. The
   * limits that volume photons set (the beam's, and the growth's room for them) go too: an
   * interactive session keeps this object (M3.5.GF, gate review B-m1). */
  void volume_off()
  {
    if (reserved_volume_) {
      free_volume_memory();
      reserved_volume_ = false;
    }
    forget_render_limits("Volume Caustics off", false);
  }

  /* The device memory that a denoiser on this device takes when it runs (Denoiser::
   * photon_device_memory()), which device_has_memory() keeps free beside a tenth of the device
   * and the launch room (M3.GF, gate review B-m2). */
  void set_denoiser_room(const size_t bytes)
  {
    denoiser_room_ = bytes;
  }
  /* The slots of the scene's table of homogeneous volumes (PhotonCausticsSceneData::volume_keys),
   * which reserve() claims with the rest (M3.5.GF-B): a later scene with more claims them at its
   * first pass, where the device has the memory. */
  void set_volume_slots(const size_t num_slots)
  {
    volume_slots_ = num_slots;
  }

  /* Between renders (the end of a view layer, PathTrace::device_free()): the photon memory back to
   * what reserve() claimed, so that what comes next (the next view layer's scene, a denoise of the
   * full frame) finds the memory the photon passes grew into free: the pass and batch arrays and
   * the map memory shrink to their reserved sizes, the map cache's memory and the volume memory
   * (free_volume_memory()) are freed, the render call's maps and a pass not yet built dropped. The
   * next passes grow them again where the memory allows (M3.GF, gate review B-m2). */
  void free_growth();
  void free_split_growth();
  /* Whether a photon trace launch took its stack's memory anew (launch_room_seen()). */
  bool launch_room_needed() const
  {
    return launch_room_needed_;
  }

 private:
  /* The limits a render learns from the memory as it goes, forgotten where they no longer hold,
   * each one logged. `all` false (Volume Caustics off): the volume photons' own, the beam's limit
   * and the growth's volume share. `all` true (cache_begin(): an interactive session's maps traced
   * anew after a scene edit, not a camera move; free_growth() does the same between renders): the
   * beam's limit, the growth ceiling and the hidden memory. M3.5.GF, gate review B-m1. */
  void forget_render_limits(const char *why, bool all);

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
  /* The grid over the num_surface surface photons among the num_photons photons at `photons` (the
   * pass array, or a kept map's records), cells of 1 / cell_size_inv, `table_size` slots: the
   * photons sorted by slot to `out_photons`, the slot starts to `out_cells`. The volume photons
   * are left after the surface photons in their order: returns the device array of the photons'
   * indices in that order, in values_ or values_b_ (r_order_in_b). */
  device_ptr build_grid(device_ptr photons,
                        size_t num_photons,
                        size_t num_surface,
                        size_t table_size,
                        float cell_size_inv,
                        device_ptr out_photons,
                        device_ptr out_cells,
                        bool &r_order_in_b);
  /* The volume photons of the pass, `order` from num_surface on (build_grid()), into Morton order at
   * `out` (volume map memory), and their bounds into `map`. */
  void build_volume(device_ptr order,
                    bool order_in_b,
                    size_t num_surface,
                    size_t num_volume,
                    device_ptr out,
                    KernelPhotonMap &map);
  /* The number of volume photons among the pass's num_photons photons, or among num_photons
   * records at `photons` (M3.5.T0F-C: a batch's output). */
  size_t count_volume(size_t num_photons, device_ptr photons = 0);
  /* Grow the volume map memory for the volume photons of the maps of one render call of
   * `num_volume` volume photons each, and their beam acceleration structures in chunks of
   * chunk_clusters clusters: as many maps as its share of the budget holds, at least one if the
   * device has the memory. Only while it holds no map. */
  bool alloc_volume_map_memory_for(size_t num_volume, int chunk_clusters);

  /* The beam estimate's acceleration structure over a map's volume photons (Volume Caustics):
   * records per cluster (a custom primitive) and clusters per GAS; the output and temporary memory
   * of the structures over num_volume photons in GASes of chunk_clusters clusters; the output
   * alone. */
  static int beam_cluster_size();
  static int beam_chunk_clusters();
  bool volume_accel_sizes(size_t num_volume,
                          int chunk_clusters,
                          size_t &r_output,
                          size_t &r_temp,
                          size_t *r_ias = nullptr);
  /* With GAS compaction (photon_beam_compact()) the output's estimate by the last build's
   * compacted share; 0 before the first build, which claims its memory itself (`grow` of
   * build_volume_accel()). */
  size_t volume_accel_bytes(size_t num_volume, int chunk_clusters);
  /* The scratch of a build over num_volume volume photons, in chunks of the default size or as
   * large as the device has the memory for, at least PHOTON_GPU_BEAM_MIN_CHUNK clusters: the
   * chunk size in r_chunk_clusters. False if not even the smallest chunks get the memory. */
  bool alloc_volume_accel_scratch(size_t num_volume, int &r_chunk_clusters);
  /* The memory a pass of num_volume volume photons needs for them and their beam, and its claim in
   * reserve(), before the integrator states (M3.5.GF-B). */
  size_t volume_reserve_bytes(size_t num_volume);
  void claim_volume_reserve(size_t num_volume);
  /* Build it over the num_volume volume photons at `records` (build_volume()), their boxes grown
   * by map.radius, into `out` from `out_used` on (advanced past it), its traversable into `map`, in
   * chunks of `chunk` clusters, whose scratch and output memory the caller checked
   * (alloc_volume_accel_scratch()). With compaction each chunk's GAS is built in
   * volume_accel_chunk_ and compacted into `out`; the first build (no compacted share known yet)
   * finds the GASes' compacted size first and calls `grow` with the bytes it needs from out_used
   * on (false: no memory). False if they don't suffice or on a device error. */
  bool build_volume_accel(device_ptr records,
                          size_t num_volume,
                          int chunk,
                          device_only_memory<uchar> &out,
                          size_t &out_used,
                          KernelPhotonMap &map,
                          PhotonPassGPUStats &stats,
                          const std::function<bool(size_t)> &grow);
  /* Grow the call's beam memory for `needed` bytes of a map of num_volume volume photons (as
   * many such maps as the volume map memory holds), the cache's for its maps; only while it holds
   * no structure. */
  bool grow_call_accel(size_t needed, size_t num_volume);
  bool grow_cache_accel(size_t needed);
  /* A photon trace launch took this much memory: the launch room rule (M3 design 5.2). */
  void launch_room_seen(size_t free_before, size_t free_after);
  /* The exactly-once check of the map just built (CYCLES_PHOTON_BEAM_CHECK=N, a debug setting):
   * N segments through its volume photons, every other one traced in consecutive pieces as the
   * heterogeneous gather's chunks are (KernelPhotonBeamCheck), against the brute-force count of
   * the whole segment (logged). */
  void check_volume_accel(const KernelPhotonMap &map);
  /* Grow the map memory to hold `num_photons` photons and `num_cells` slot entries. Only while it
   * holds no map. */
  bool alloc_map_memory(size_t num_photons, size_t num_cells);
  /* Grow the map memory for maps of passes of `capacity` photons: as many as its share of the
   * budget holds (reserve()), at most max_maps(), fewer where the device lacks the memory, and one
   * without asking if `first_map_checked` (the caller checked the memory for one). Only while it
   * holds no map. False if not even one map fits, or on a device error. A map's slot table takes
   * `num_cells` cells where given (a counted pass's table, M3.8.G1 F1), else its own count's. */
  bool alloc_map_memory_for(size_t capacity, bool first_map_checked, size_t num_cells = 0);
  /* The most photons whose map the map memory holds (alone). */
  size_t map_photons_fitting() const;
  /* Launch the photon kernels once with no work, so that their stack and local memory are
   * committed now, before the integrator states are sized (reserve()); with `shade_raytrace` also
   * the shading with shader ray-tracing nodes, with `volume` the photon volume module's pipeline.
   * Records what they took in launch_memory_. */
  void reserve_launch_memory(bool shade_raytrace, bool volume);

  /* Exclusive scan of n uints from `in` to `out` (in place allowed). */
  void scan(device_ptr in, device_ptr out, int n, int level = 0);
  /* The memory of a scan of n uints, allocated ahead: a scan that allocates it between kernels
   * already in the queue would free memory they use (flush_group()). */
  void scan_reserve(int n);

  /* The sorted megakernel (M3.6.T3 item 5). The batch's paths in the order of their emission
   * keys: per chunk of PHOTON_GPU_SORT_CHUNK paths a key launch of the trace kernel and a sort
   * by key, all enqueued and not waited for. `d_emits` and `paths_per_pass` as
   * KernelPhotonBatch::emits and paths_per_pass. Returns the order's device pointer
   * (KernelPhotonBatch::perm), or 0 where the batch is traced in index order: the sort off, no
   * memory for it, a batch of few paths. The photons are the same either way. */
  device_ptr sort_batch_paths(uint path_offset,
                              int num_paths,
                              device_ptr d_emits,
                              uint paths_per_pass);
  /* The order's and the sort's memory for passes of `num_paths` paths, where the device has it
   * and it is a small share of the photon budget `budget` (PHOTON_GPU_SORT_BUDGET_SHARE). */
  void alloc_path_sort(size_t num_paths, size_t budget);
  /* Stable sort of n (key, value) pairs by the low `bits` bits of the key: in the a arrays to
   * begin with, returns whether the result is in the b arrays. */
  bool sort_pairs(device_ptr keys_a,
                  device_ptr values_a,
                  device_ptr keys_b,
                  device_ptr values_b,
                  int n,
                  int bits);

  bool alloc_pass_arrays(size_t capacity);
  /* The pass arrays (and, while it holds no map, the map memory) grown to `capacity` photons, then
   * checked against the device's free memory and shrunk where it falls short (fit_pass_arrays();
   * M3.5.T0F-B); a growth that takes more than half the spare memory in two steps (M3.8.G1 run
   * 10). `projected`: the photons the pass stores. False on a device error. */
  bool grow_pass_arrays(size_t capacity, size_t projected);
  /* The most photons the pass arrays grow to within nine tenths of the spare memory (D74 B), the
   * volume room with its margin where that binds below the `projected` pass (keep_volume_margin()). */
  size_t growth_fitting(size_t projected);
  /* From here to the end of the render the volume room keeps a margin over its share (M3.8.G1). */
  void keep_volume_margin();
  /* While the device's free memory is under what device_spare_memory() keeps free, the pass arrays
   * shrink, not below what they held before they grew (growth_floor_); the volume room keeps its
   * margin where they shrink below the pass the growth projected (growth_projected_). False on a
   * device error. */
  bool fit_pass_arrays();
  /* The pass arrays, their sort histogram and (while it holds no map) the map memory at exactly
   * `capacity` photons and one map, not below what they held before they grew. */
  bool resize_pass_arrays(size_t capacity);
  /* Bytes of the pass arrays, their sort histogram and (while it holds no map) one map of
   * `capacity` photons; what they take now; what growing them to `capacity` adds (as allocated: the
   * map's slot table rounded to a power of two, the histogram). */
  size_t pass_arrays_bytes(size_t capacity) const;
  size_t pass_arrays_memory();
  size_t pass_arrays_growth(size_t capacity) const;
  /* M3.5.T0F-C: what the volume map memory and the beam's build scratch grow by to hold one map of
   * `num_volume` volume photons and their beam (alloc_volume_map_memory_for(),
   * alloc_volume_accel_scratch(), at the default chunk); the room the pass arrays must leave for
   * the volume photons of a pass of `capacity` photons (growth_volume_share_); and the pass arrays'
   * growth to `capacity` with that room. */
  size_t volume_growth(size_t num_volume);
  size_t volume_room(size_t capacity);
  size_t growth_with_volume(size_t capacity);
  /* The most photons whose pass arrays grow, with the volume room, by at most `bytes`. */
  size_t capacity_for_growth(size_t bytes);
  size_t sort_histogram_entries(size_t capacity) const;
  /* A drop of the device's free memory by more than the photon memory took (an allocation, a
   * launch): the driver counted memory as free that it wasn't (hidden_ceiling_). */
  void hidden_memory_seen(size_t free_before, size_t free_after, size_t taken, const char *what);
  /* The part of a reading of `free` free memory above the ceiling the last cut set: kept free
   * beside device_reserve() (0 without a cut). */
  size_t hidden_part(size_t free);
  /* The device's memory as the photon memory reads it: the queue's, less a simulated cut. */
  void memory_info(size_t &total, size_t &free);
  /* What device_spare_memory() keeps free on a device of `total` bytes. */
  size_t device_reserve(size_t total) const;
  /* How much the device's free memory is under that, 0 if it isn't. */
  size_t device_memory_short();
  bool alloc_batch_output(size_t capacity);
  size_t pass_bytes_per_photon() const;
  bool device_has_memory(size_t bytes);
  size_t device_spare_memory();
  static size_t batch_bytes_per_photon();
  void dump_pass(const KernelPhotonEmit &emit, size_t num_photons);

  Device *device_;
  DeviceQueue *queue_;

  /* M3.13.T3-D: only metadata crosses the bus between trace phases. The maps, the
   * priority sort and scan, and both sets of photon records stay on the device. */
  PhotonSplitSettings split_settings_;
  PhotonSplitHistory split_history_;
  PhotonSplitPassLog split_log_;
  /* M3.13.T3-D: the reservation lasts for the session, the plan for one pass. */
  bool pending_split_ = false;
  device_vector<KernelPhotonSplit> split_;
  device_vector<PhotonSplitEvent> split_events_;
  device_vector<PhotonSplitChild> split_children_;
  device_vector<uint> split_left_;
  device_only_memory<uint> split_sort_;
  bool split_child_ = false;
  size_t split_limit_ = 0;
  void split_launch(PhotonSplitLaunch mode, int n);
  bool split_collect(uint count, size_t base, uint stored, device_ptr offsets);
  bool split_plan();
  bool split_trace_children(int batch_paths, size_t &stored, PhotonPassGPUStats &stats);

  /* Emission parameters and the emitter arrays they point to. */
  device_vector<KernelPhotonEmit> emit_;
  device_vector<int> light_ids_;
  device_vector<float> light_cdf_;
  device_vector<float> light_aim_probability_;
  device_vector<int> light_volume_init_;
  /* The trace's table of homogeneous volumes (KernelPhotonVolumeCoeff): its keys, and the
   * coefficients filled before each pass's trace. */
  device_vector<int2> volume_keys_;
  device_only_memory<KernelPhotonVolumeCoeff> volume_coeffs_;
  /* The keys on the device are those of this cache generation (trace_pass()); no memory for the
   * table was logged. */
  bool volume_keys_uploaded_ = false;
  uint64_t volume_keys_generation_ = 0;
  bool logged_no_volume_table_ = false;
  /* The table's slots to reserve (set_volume_slots()); reserve() also claims the beam's output for
   * the reserved photons (M3.5.GF-B). */
  size_t volume_slots_ = 0;
  /* Radius Mode Auto's read of pass 1's photons (pending_surface_positions()), reserved with the
   * rest (M3.5.GF-B): allocated after the integrator states it found no memory where other
   * processes held the card. */
  device_vector<KernelPhotonGPU> auto_radius_records_;
  device_vector<KernelPhotonMeshEmitter> mesh_emitters_;
  device_vector<int> mesh_prims_;
  device_vector<float> mesh_cdf_;

  /* Guiding (M3.7.T3). What the trace reads: per light its guided emitter, per guided emitter
   * whether it is trained, per table its caster's weight and the table (KernelPhotonEmit),
   * uploaded when the host's update changed them. What a counted pass adds: one word a batch path
   * (path_words_, from the trace), from which a kernel counts the paths emitted per table cell
   * (guide_emitted_: a block a map of the call for the passes traced without round trips;
   * guide_emitted_sync_: the synchronous pass's) and which follow the photons beside their
   * records into the pass arrays (pass_words_) and the map memory (map_words_), where the gathers'
   * credits find them (guide_credit_, guide_share_: KernelPhotonMap). The words and counters are
   * allocated where a pass is first counted and the device has the memory; a pass that isn't
   * counted is traced and gathered the same. */
  device_vector<int> guide_slot_;
  device_vector<int> guide_trained_;
  device_vector<float> guide_weight_;
  device_vector<KernelPhotonGuideTable> guide_tables_;
  device_only_memory<uint> path_words_;
  device_only_memory<uint> pass_words_;
  device_only_memory<uint> map_words_;
  device_vector<uint64_t> guide_credit_;
  device_vector<uint64_t> guide_share_;
  device_vector<uint> guide_emitted_;
  device_vector<uint> guide_emitted_sync_;
  bool use_guiding_ = false;
  bool guide_uploaded_ = false;
  /* The tables' upload failed for memory: tried again when the caller says the emitters changed,
   * not at every pass (trace_pass()). */
  bool guide_upload_failed_ = false;
  bool guide_logged_ = false;
  int guide_num_emitters_ = 0;
  int guide_num_casters_ = 0;
  /* The pass being traced is counted; the synchronous pass traced last was, with its kept paths,
   * stored photons and emitted paths per table cell, until build_map(). */
  bool pass_guide_ = false;
  /* The pass, or a pass of the group, is emitted from Guiding's tables or counted: its trace
   * runs the guided module. Any other pass of a render with Guiding on (the passes of the map
   * cache) runs the module without Guiding's code, as a render with Guiding off does, and a
   * render call whose maps take no credits the binaries without it (use_guide_kernels()). */
  bool pass_guide_kernels_ = false;
  bool group_guide_kernels_ = false;
  void use_guide_kernels(bool guide);
  void use_split_kernel(bool split);
  bool pending_guide_ = false;
  int pending_guide_paths_ = 0;
  size_t pending_guide_stored_ = 0;
  vector<uint> pending_guide_emitted_;
  /* Per map of the call: whether it is counted, and what guide_pull() gives the host for it. */
  struct GuideMap {
    bool counted = false;
    int num_paths = 0;
    size_t num_stored = 0;
    vector<uint> emitted;
  };
  vector<GuideMap> guide_maps_;
  bool guide_emitted_zeroed_ = false;
  GuideMap &guide_map(int index);
  size_t guide_cells() const;
  bool guide_emit_changed(const KernelPhotonEmit &emit) const;
  bool guide_upload(const KernelPhotonEmit &emit);
  bool guide_ensure_arrays(const KernelPhotonEmit &emit, int max_batch_paths);
  void guide_set_map(KernelPhotonMap &map, bool counted, size_t words_base) const;
  void guide_enqueue_emitted(int num_paths, int paths_per_pass, device_ptr d_emitted);
  bool guide_pending_counted(bool to_cache, size_t num_photons) const;
  bool guide_gather_words(device_ptr d_order, size_t num_surface);
  void guide_finish_map(KernelPhotonMap &map, bool counted, size_t num_photons, size_t num_surface);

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
  /* Most paths per batch, 0 for the most a batch can have: halved while a batch's output can't
   * grow, kept for the next passes (trace_pass()), back to 0 when the output grows. */
  int batch_paths_limit_ = 0;
  /* The launch parameters that point to emit_ and batch_, and to maps_table_, are set (once:
   * those device pointers don't change). */
  bool trace_pointers_set_ = false;
  bool map_pointer_set_ = false;
  /* Debug budget for the photon memory (CYCLES_PHOTON_GPU_MEMORY, MB), 0 for none. It includes
   * launch_memory_. */
  size_t memory_budget_ = 0;
  /* The memory the photon kernels' stack and local memory took (reserve_launch_memory()). */
  size_t launch_memory_ = 0;
  /* The part of it that OptiX's launches take beyond the CUDA kernels' local memory, measured at
   * reserve_launch_memory(): a driver may give it back when a CUDA kernel runs and take it anew
   * at the next OptiX launch. From the first trace on (launch_room_ released) the photon memory
   * leaves it free (device_has_memory()). */
  size_t launch_room_bytes_ = 0;
  bool launch_room_released_ = false;
  /* A launch was seen to take the room anew (sticky for the session, PathTraceWorkGPU): only
   * then does the photon memory leave it free; until then a tenth of the device stays free. */
  bool launch_room_needed_ = false;
  /* The photon budget (reserve(): a quarter of the free memory then, without the kernels'
   * stack), which all photon memory together stays within, beside the kernels' stack (M3.GF, gate
   * review B-m2, D71); the map memory's share of it, and the map cache's. */
  size_t budget_ = 0;
  size_t map_budget_ = 0;
  size_t cache_budget_ = 0;
  /* The room device_has_memory() keeps free for a denoiser (set_denoiser_room()). */
  size_t denoiser_room_ = 0;
  /* Memory the driver's free memory counted as free but that wasn't: the most its free memory was
   * seen to fall beyond what the photon memory took (hidden_memory_seen(), M3.5.T0F-B), for the
   * log. On Windows the fall is the cut Windows makes in this process's video memory budget, which
   * CUDA's free memory already shows once made (measured, M3.5.T0F-C item 1). So what is kept free
   * is not the cut a second time (gate review B-n4; it shrank the photon arrays to their
   * reservation in renders with room for them, M3.8.G1) but what comes back above the free and
   * photon memory the lowest cut left (hidden_ceiling_, 0 = no cut; hidden_part()). Both are
   * learned anew per render: free_growth() resets them (M3.5.T0F-C), and an interactive session's
   * scene edit (cache_begin(), M3.5.GF). */
  size_t hidden_bytes_ = 0;
  size_t hidden_ceiling_ = 0;
  /* Debug (M3.8.G1): the simulated cut now (CYCLES_PHOTON_GPU_SIMULATE_CUT, 0 = none) and whether
   * a resize lifted it until the next photon trace launch (memory_info()). */
  size_t sim_cut_bytes_ = 0;
  bool sim_cut_lifted_ = false;
  /* The pass arrays grew and no trace launch has used them yet: the first launch after the growth
   * traces a few paths and checks the free memory after it (trace_batch()); memory_short_: it found
   * it short, so the arrays shrink and the pass is traced again (trace_pass()). */
  bool growth_unsettled_ = false;
  bool memory_short_ = false;
  /* M3.5.T0F-C: the share of volume photons among the photons of the pass that grew the arrays
   * (Volume Caustics; trace_pass()): the growth and fit_pass_arrays() leave room for their volume map
   * and beam. 0 without volume photons. */
  double growth_volume_share_ = 0.0;
  /* M3.8.G1 run 8: the memory limited the pass arrays below the pass, which then fills them: where a
   * shrink (fit_pass_arrays()) or the growth's own fit (growth_fitting(), run 10) ends below the
   * projected pass. From then on the volume room keeps a margin over growth_volume_share_
   * (PHOTON_GPU_VOLUME_MARGIN). Forgotten with the render's other limits. */
  bool volume_margin_ = false;
  /* The photons the pass that last grew the pass arrays stores, as projected then
   * (grow_pass_arrays()): fit_pass_arrays() keeps the volume margin only below it. */
  size_t growth_projected_ = 0;
  /* M3.5.T0F-C: the most photons the pass arrays may grow to for the rest of the render, 0 for no
   * limit: set where they had to shrink back (fit_pass_arrays()), since the driver's free memory then
   * comes back with the shrink and the next growth would take and lose it again (in M3.5.T0F-C's
   * speed run: 3 growths and shrinks in every pass, each pass traced 3x as long). free_growth() resets
   * it. */
  size_t growth_ceiling_ = 0;
  /* M3.5.T0F-C: the most photons a pass keeps for the rest of the render after a pass had to be
   * traced again with fewer paths so that its beam fit (build_map()), 0 for no limit. Reset by
   * free_growth(). */
  size_t beam_fit_limit_ = 0;
  /* What the pass arrays and the map memory held before they last grew (fit_pass_arrays()). */
  size_t growth_floor_ = 0;
  size_t growth_floor_map_photons_ = 0;
  size_t growth_floor_map_cells_ = 0;
  /* What reserve() gave the pass and batch arrays and the map memory (free_growth()). */
  size_t reserved_capacity_ = 0;
  size_t reserved_batch_capacity_ = 0;
  size_t reserved_map_photons_ = 0;
  size_t reserved_map_cells_ = 0;
  size_t reserved_histogram_ = 0;
  /* What reserve() reserved for. */
  int reserved_paths_ = 0;
  bool reserved_raytrace_ = false;
  bool reserved_volume_ = false;
  bool reserved_full_ = false;
  bool reserved_guiding_ = false;

  /* The pass's photons in path order, and the grid sort's keys and values. */
  device_only_memory<KernelPhotonGPU> pass_photons_;
  device_only_memory<uint> keys_;
  device_only_memory<uint> keys_b_;
  device_only_memory<uint> values_;
  device_only_memory<uint> values_b_;
  size_t capacity_ = 0;
  /* The pass traced last, until build_map(): its photons and its map's gather parameters, and
   * what traced it, to trace it again with fewer photons if its map can't get the memory. Of its
   * photons pending_volume_ are volume photons, once counted. */
  size_t pending_photons_ = 0;
  size_t pending_volume_ = 0;
  bool pending_counted_ = false;
  KernelPhotonMap pending_map_;
  bool has_pending_ = false;
  PhotonCancelCheck *cancel_check_ = nullptr;
  /* trace_batch() stopped for a cancel between two launches of its batch. */
  bool batch_cancelled_ = false;
  KernelPhotonEmit pending_emit_;
  int pending_num_paths_ = 0;
  int pending_max_batch_paths_ = 0;
  KernelPhotonMap pending_map_params_;

  /* Map memory: the maps of the render call side by side, each its photons sorted by slot and
   * its slot starts. */
  device_only_memory<KernelPhotonGPU> map_photons_;
  device_only_memory<uint> map_cells_;
  size_t map_photons_used_ = 0;
  size_t map_cells_used_ = 0;
  int num_maps_ = 0;
  /* The volume photons of the render call's maps side by side, each map's in Morton order, and
   * their beam acceleration structures (bytes; a GAS per chunk and the IAS each map). */
  device_only_memory<KernelPhotonGPU> map_volume_photons_;
  size_t map_volume_used_ = 0;
  device_only_memory<uchar> map_volume_accel_;
  size_t map_volume_accel_used_ = 0;
  /* Scratch of a beam acceleration structure's build: a chunk's boxes, the temporary memory, the
   * instances; and of the exactly-once check. */
  device_only_memory<float> volume_aabbs_;
  device_only_memory<uchar> volume_accel_temp_;
  /* With GAS compaction: a chunk's GAS before it is compacted, its compacted size, and the
   * compacted share of the last build's GASes (-1 before the first; CYCLES_PHOTON_BEAM_COMPACT_RATIO
   * sets it, a debug setting), corrected by a build that outgrew the room it sized. */
  device_only_memory<uchar> volume_accel_chunk_;
  device_vector<uint64_t> volume_compacted_size_;
  double beam_compact_ratio_ = -1.0;
  /* build_map() builds a pass once more after its beam's structures didn't fit (at most once). */
  bool beam_retry_ = false;
  /* A pass's volume photons were left out for want of the beam's memory (logged once). */
  bool logged_volume_dropped_ = false;
  device_vector<KernelPhotonAccelInstance> volume_instances_;
  device_vector<KernelPhotonBeamCheck> check_;
  device_vector<float4> check_segments_;
  device_vector<uint64_t> check_results_;
  device_vector<uint64_t> check_brute_;
  device_vector<uint64_t> check_bounds_;
  /* A beam acceleration structure couldn't be built, or was built in chunks smaller than the
   * default for want of memory (each logged once). */
  bool logged_no_accel_ = false;
  bool logged_small_chunk_ = false;
  /* Volume Caustics in the passes traced (set_use_volume()): without, no volume photons. */
  bool use_volume_ = false;
  /* Counts and bounds read back by build_map(), and the bounds reduction's scratch. */
  device_vector<uint> volume_count_;
  device_vector<float> volume_bounds_;
  device_only_memory<float> bounds_partials_;
  /* A render call with room for one map only was logged. */
  bool logged_one_map_ = false;

  /* Scratch of scan() per recursion level, and the sort's digit histograms. */
  vector<unique_ptr<device_only_memory<uint>>> scan_block_sums_;
  device_only_memory<uint> histogram_;

  /* The call's maps (KernelPhotonMap with device pointers) and their table, which the gather
   * reads. */
  device_vector<KernelPhotonMap> maps_;
  device_vector<KernelPhotonMapsGPU> maps_table_;

  /* Holds the memory that OptiX's launches of the photon kernels take beyond the CUDA kernels'
   * local memory, from reserve() until the first trace, so that the integrator states leave it
   * free (reserve_launch_memory()); from then on device_has_memory() keeps it free. */
  device_only_memory<uchar> launch_room_;

  /* Passes traced without host round trips (M3.T2): a surface-only pass of one batch after the
   * render's first pass. trace_pass_fast() sets aside its map's room, for 1.25 times the photons
   * that the most per path seen so far (fast_ratio_) would store, and defers it; flush_group()
   * traces the deferred passes of equal paths in one batch, whose paths write their photon counts
   * (path_counts_; their exclusive scan, path_offsets_, puts each pass's photons in path order
   * without a sort), and builds their grids in one sort; the counts stay on the device (a counter
   * block per map and per group in call_counters_) until finish_maps() reads the call's back. */
  struct FastPass {
    KernelPhotonEmit emit;
    int map_index = 0;
  };
  struct FastMap {
    int map_index = 0;
    /* The pass and its grid table (the guide log's table lines). */
    int pass = 0;
    size_t table_size = 0;
    int num_paths = 0;
    size_t room = 0;
    int group = 0;
    /* Guiding: its group is counted. */
    bool guide = false;
  };
  bool trace_pass_fast(int num_paths, int max_batch_paths, PhotonPassGPUStats &stats);
  void flush_group();
  bool fast_pending_ = false;
  bool call_counters_zeroed_ = false;
  vector<FastPass> group_;
  int group_num_paths_ = 0;
  size_t group_room_ = 0;
  bool group_guide_ = false;
  size_t group_table_size_ = 0;
  size_t group_photons_base_ = 0;
  size_t group_cells_base_ = 0;
  int num_groups_ = 0;
  vector<FastMap> fast_maps_;
  double fast_ratio_ = -1.0;
  /* Guiding (M3.7.VF): the stored photons and paths of the pass that measured the room after the
   * last reset (0 paths: none yet), which size a counted pass's grid table
   * (counted_table_size()). */
  size_t table_stored_ = 0;
  int table_paths_ = 0;
  size_t counted_table_size(size_t num_surface, bool counted, int num_paths) const;
  bool fast_off_next_ = false;
  double fast_enqueue_time_ = 0.0;
  device_only_memory<uint> path_counts_;
  device_only_memory<uint> path_offsets_;
  /* The sorted megakernel: the order of the largest batch's paths, and one chunk's keys with the
   * sort's second buffers (sort_batch_paths()). path_sort_chunk_ is the paths those hold (a chunk,
   * or the largest batch if that is smaller), 0 without them. */
  device_only_memory<uint> path_perm_;
  device_only_memory<uint> path_sort_keys_;
  device_only_memory<uint> path_sort_keys_b_;
  device_only_memory<uint> path_sort_order_b_;
  size_t path_sort_chunk_ = 0;
  device_vector<uint> call_counters_;
  device_vector<KernelPhotonEmit> group_emits_;

  /* The caustic pixels' marks (begin_caustic_pixels()), the counts' read-back, and the last pass
   * whose map marks them. */
  device_only_memory<uchar> caustic_pixels_;
  device_vector<uint> caustic_pixel_counts_;
  int caustic_mark_last_pass_ = 0;
  uchar *caustic_pixels_pointer(int pass) const;

  /* The map cache (cache_begin()). A kept map: the pass it is of (its emission's pass, seed, paths
   * and volume store probability, so the same photons), its map with pointers into the cache's
   * memory, the radius it was built for, its photons, and the volume photons the pass stored (for
   * the volume budget, also when the map has none of them). */
  struct CachedMap {
    PhotonSplitPassSums split_sums;
    uint pass = 0;
    uint seed = 0;
    int num_paths = 0;
    float volume_store_probability = 1.0f;
    KernelPhotonMap map;
    /* The radii the grid and the beam's acceleration structure were built for. */
    float radius = 0.0f;
    float beam_radius = 0.0f;
    size_t num_surface = 0;
    size_t num_volume = 0;
    size_t num_volume_stored = 0;
    /* num_volume_stored scaled to the whole pass where it kept its first paths' photons
     * (PhotonPassGPUStats::num_volume_pass, M3.5.GF). */
    size_t num_volume_pass = 0;
  };
  const CachedMap *find_cached(const KernelPhotonEmit &emit, int num_paths) const;
  /* Size the cache's memory for maps like the pending pass's (num_surface surface and num_volume
   * volume photons, the beam built in chunks of `chunk` clusters), once per generation: as many as
   * the map memory's share holds, at least PHOTON_CACHE_MIN_PASSES, at most
   * photon_caustics_cache_max_passes(), fewer where the device lacks the memory. False without a
   * cache for this generation. */
  bool cache_reserve(size_t num_surface, size_t num_volume, int chunk);
  /* Whether the cache's memory has room for such a map. */
  bool cache_fits(size_t num_surface, size_t num_volume, int chunk);
  /* Drop the kept maps (their memory stays). */
  void cache_clear();
  vector<CachedMap> cache_;
  uint64_t cache_generation_ = ~uint64_t(0);
  KernelPhotonFootprint cache_footprint_;
  /* Maps the cache's memory holds: 0 not sized yet in this generation, -1 no cache. */
  int cache_max_ = 0;
  device_only_memory<KernelPhotonGPU> cache_photons_;
  device_only_memory<uint> cache_cells_;
  device_only_memory<KernelPhotonGPU> cache_volume_photons_;
  device_only_memory<uchar> cache_accel_;
  size_t cache_photons_used_ = 0;
  size_t cache_cells_used_ = 0;
  size_t cache_volume_used_ = 0;
  size_t cache_accel_used_ = 0;
  /* The pending pass goes to the cache (trace_pass()). */
  bool pending_cache_ = false;
};

CCL_NAMESPACE_END
