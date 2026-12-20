/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* M3.13.T3-D (D130): settings, history and rate log for the one-class split on CPU and OptiX.
 * The CPU plans here and OptiX plans on the device. Both use the same budget and family rule
 * (kernel/integrator/photon_split_types.h). */

#pragma once

#include "util/math_base.h"
#include "util/string.h"
#include "util/types.h"
#include "util/vector.h"

#include "kernel/integrator/photon_split_types.h"

CCL_NAMESPACE_BEGIN

class Device;

enum class PhotonSplitPolicy { OFF, AUTO, ALWAYS };

/* Read from the environment (PhotonSplitSettings::from_env()):
 * - CYCLES_PHOTON_SPLIT: 0 never splits, 1 always splits. By default, keep splitting after
 *   eight passes only if the plan split at least one event and at least a quarter of all
 *   events in those passes (M3.13.T3-D, D132).
 * - CYCLES_PHOTON_SPLIT_N: every event's N_want forced to this power of two (1: no event splits).
 * - CYCLES_PHOTON_SPLIT_BUDGET: family members as a share of the pass's paths (default 0.01).
 * - CYCLES_PHOTON_SPLIT_VERIFY: on the CPU, 1 retraces each event with the parent's own
 *   numbers (child 0) and compares its records with the parent's, bit for bit.
 * - CYCLES_PHOTON_SPLIT_LOG: PREFIX of the rate log, PREFIX_passes.csv, PREFIX_events.csv and
 *   PREFIX_children.csv, appended to.
 * - CYCLES_PHOTON_SPLIT_GUIDE: 1 (the default) lets Guiding learn from a split family as from its
 *   parent unsplit on both devices. Only the parent credits Guiding, at full power.
 *   With 0 each record credits its own share instead.
 * - CYCLES_PHOTON_SPLIT_PLAN: 1 (the default) orders the events by the cross-pass plan
 *   (PhotonSplitHistory, M3.13.T3-D run 2e); 0 by N_want alone, as before. */
struct PhotonSplitSettings {
  PhotonSplitPolicy mode = PhotonSplitPolicy::OFF;
  uint force_n = 0;
  double budget = PHOTON_SPLIT_BUDGET_DEFAULT;
  bool verify = false;
  bool guide_unsplit = true;
  bool plan_cross_pass = true;
  string log_prefix;

  bool enabled() const
  {
    return mode != PhotonSplitPolicy::OFF;
  }
  static PhotonSplitPolicy mode_from_env(const Device *device = nullptr);
  static PhotonSplitSettings from_env(const Device *device = nullptr);
};

/* M3.13.T3-D run 2e: one group's (an event's light and caster) sum of s, as fixed point, and its
 * number of events. */
struct PhotonSplitGroupSums {
  int light = -1;
  int caster = -1;
  uint64_t sum = 0;
  uint64_t count = 0;
};

/* The cross-pass plan's q for one pass (PhotonSplitHistory::plan_q()): the groups with at least
 * PHOTON_SPLIT_Q_MIN_EVENTS events in the earlier passes, sorted by light and caster, with their
 * sums; every other group takes `neutral`. Without `enabled` the plan orders by N_want alone. */
struct PhotonSplitPlanQ {
  bool enabled = false;
  float neutral = 1.0f;
  vector<PhotonSplitGroupSums> groups;

  /* q of an event of (light, caster); `r_neutral` where it is the neutral one. */
  float q(int light, int caster, bool *r_neutral) const;
};

/* M3.13.T3-D: a kept map must tell us how many events the plan split, even if a
 * memory limit later dropped some families. An empty plan still counts as a pass. */
struct PhotonSplitPassSums {
  vector<PhotonSplitGroupSums> groups;
  int events = 0;
  int split = 0;
  bool enabled = false;
};

/* The sums of earlier passes in this render. Both devices cache the sums with each kept map
 * and restore them in pass order, so a cached prefix gives the same plan as a fresh trace. */
class PhotonSplitHistory {
 public:
  void clear();
  /* B11 R-3 N1: a tile can replay pass one without starting a new render. */
  void reset_warning()
  {
    warned_ = false;
  }
  void warn_mismatch();
  bool active(int pass, const PhotonSplitSettings &settings) const;
  void set_pass(int pass, PhotonSplitPassSums sums, const PhotonSplitSettings &settings);
  /* The sums of `pass` (empty where not set). */
  const PhotonSplitPassSums &pass_sums(int pass) const;
  /* The q of `pass` from the sums of passes 1 .. pass - 1. */
  PhotonSplitPlanQ plan_q(int pass) const;

 private:
  static constexpr int decision_pass = 8;
  bool warned_ = false;
  bool decided_ = false;
  bool stand_down_ = false;
  vector<PhotonSplitPassSums> passes_;
};

/* One traced pass of the split, for the rate log. */
struct PhotonSplitPassLog {
  /* The host supplies q from earlier passes for both the CPU and OptiX plans. */
  PhotonSplitPlanQ plan_q;
  int num_q_neutral = 0;
  int pass = 0;
  uint seed = 0;
  int num_paths = 0;
  int paths_kept = 0;
  size_t num_parent_records = 0;
  size_t num_child_records = 0;
  uint64_t budget = 0;
  uint64_t planned = 0;
  int num_events = 0;
  int num_too_heavy = 0;
  int num_budget_cut = 0;
  int num_over_budget = 0;
  int num_split = 0;
  int num_families_dropped = 0;
  uint64_t num_children = 0;
  bool memory_limited = false;
  int num_mismatch = 0;
  int num_fallback = 0;
  int num_verify = 0;
  int num_verify_differ = 0;
  int left_inside = 0;
  int left_light = 0;
  int left_later = 0;
  int left_volume = 0;
  int left_translucent = 0;
  /* Wall times of the parents' phase and of the children's (with the verify replays), the
   * replays' threads' time, and the threads' times of the kept parents' and children's traces (c, a
   * child's cost in parent paths, is their ratio per path). */
  double time_parents = 0.0;
  double time_children = 0.0;
  double time_verify = 0.0;
  double thread_parents = 0.0;
  double thread_children = 0.0;
  /* M3.13.T3-D run 2d, the host work around the trace: after the children's phase (the fit, the
   * 1 / N, the words, the appends), at the call site between the trace and the grid (the first
   * radius, Guiding's pass end, the dump), the grid's build with the map's setup, and the rate
   * log's writing in the pass before (its own time can't be in its row). */
  double time_post = 0.0;
  double time_host = 0.0;
  double time_build = 0.0;
  double time_log_before = 0.0;
  int num_parent_paths = 0;
  vector<PhotonSplitEvent> events;
  vector<PhotonSplitChild> children;

  PhotonSplitPassSums sums() const;
};

/* The pass's budget of family members (N_want summed over the split events): BUDGET x paths,
 * held to twice PHOTON_SPLIT_MAX_FAMILIES. */
uint64_t photon_split_budget(const PhotonSplitSettings &settings, int num_paths);

/* Gives every event its N by photon_split_plan_n(), in photon_split_order_key() order (with
 * `plan_q` enabled: its q and photon_split_priority_key() order), and every split event its ordinal
 * in that order. Returns the family members planned. */
uint64_t photon_split_plan(vector<PhotonSplitEvent> &events,
                           uint64_t budget,
                           uint force_n,
                           const PhotonSplitPlanQ &plan_q);

/* Appends the pass's rows to the rate log. */
void photon_split_write_log(const string &prefix, const PhotonSplitPassLog &log);

CCL_NAMESPACE_END
