/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* M3.13.T3-D (D130): the host side of the one-class split of caustic photons on the CPU
 * (PathTraceWorkCPU::trace_photons_split()): its test settings, the plan that gives each event
 * its number of children by the rule shared with the devices
 * (kernel/integrator/photon_split_types.h), and its rate log. A test build's feature: it runs only
 * with CYCLES_PHOTON_SPLIT=1. */

#pragma once

#include "util/math_base.h"
#include "util/string.h"
#include "util/types.h"
#include "util/vector.h"

#include "kernel/integrator/photon_split_types.h"

CCL_NAMESPACE_BEGIN

/* Read once per render from the environment (PhotonSplitSettings::from_env()):
 * - CYCLES_PHOTON_SPLIT: 1 traces with the split, else without it (the default kernel's copy).
 * - CYCLES_PHOTON_SPLIT_N: every event's N_want forced to this power of two (1: no event splits).
 * - CYCLES_PHOTON_SPLIT_BUDGET: the children of a pass as a share of its paths (default 0.01).
 * - CYCLES_PHOTON_SPLIT_VERIFY: 1 traces every event's continuation again with the parent's own
 *   numbers (child 0) and compares its records with the parent's, bit for bit.
 * - CYCLES_PHOTON_SPLIT_LOG: PREFIX of the rate log, PREFIX_passes.csv, PREFIX_events.csv and
 *   PREFIX_children.csv, appended to.
 * - CYCLES_PHOTON_SPLIT_GUIDE: 1 (the default) lets Guiding learn from a split family as from its
 *   parent unsplit (PathTraceWorkCPU::trace_photons_split(), photon_guide_word_split()); 0 lets
 *   every record credit its own power, as M3.13.T3-D run 2b did.
 * - CYCLES_PHOTON_SPLIT_PLAN: 1 (the default) orders the events by the cross-pass plan
 *   (PhotonSplitHistory, M3.13.T3-D run 2e); 0 by N_want alone, as before. */
struct PhotonSplitSettings {
  bool enabled = false;
  uint force_n = 0;
  double budget = PHOTON_SPLIT_BUDGET_DEFAULT;
  bool verify = false;
  bool guide_unsplit = true;
  bool plan_cross_pass = true;
  string log_prefix;

  static PhotonSplitSettings from_env();
};

/* A parent's event (PhotonSplitPath), where its path's records are, and its plan. */
struct PhotonSplitEvent {
  int path = 0;
  int light = -1;
  int caster = -1;
  int step = -1;
  /* The parent path's records: those before the event keep their power, those from
   * `records_before` on carry 1 / n. `first_record` is the path's first record in the pass's
   * photons, counted from the pass's first. */
  int records_before = 0;
  int num_records = 0;
  size_t first_record = 0;
  float h = 0.0f;
  float rho = 0.0f;
  float albedo = 0.0f;
  float t = 0.0f;
  float weight = 0.0f;
  /* The cross-pass plan (M3.13.T3-D run 2e): the parent's power after the event's bounce, its
   * records' power after the event (luminance both, before the split's 1 / N), its s as fixed
   * point (photon_split_s_fixed()), and the q the plan gave the event (q_neutral: the group had
   * fewer than PHOTON_SPLIT_Q_MIN_EVENTS earlier events). */
  float power = 0.0f;
  float stored_after = 0.0f;
  uint64_t s_fixed = 0;
  float q = 1.0f;
  bool q_neutral = true;
  /* The trace's N_want, the one the plan used (CYCLES_PHOTON_SPLIT_N may force it), the planned
   * N, and the family's ordinal among the split events (photon_split_child_index()). */
  uint n_want = 1;
  uint n_plan_want = 1;
  uint n = 1;
  uint ordinal = 0;
  /* The family is in the pass's photons (photon_split_fit()). */
  bool kept = true;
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

/* The cross-pass plan's sums of every pass of the render (pass 1 first). A pass's are set when it
 * is traced and, for a kept map, from the trace that made it (PathTrace::PhotonCPUCachedMap), so
 * that a render continued from kept maps plans as a fresh one. Kept and reset with the kept maps.
 * A render traces its passes in order, so every pass before the one planned has its sums set by
 * the same render. */
class PhotonSplitHistory {
 public:
  void clear();
  void set_pass(int pass, vector<PhotonSplitGroupSums> sums);
  /* The sums of `pass` (empty where not set). */
  const vector<PhotonSplitGroupSums> &pass_sums(int pass) const;
  /* The q of `pass` from the sums of passes 1 .. pass - 1. */
  PhotonSplitPlanQ plan_q(int pass) const;

 private:
  vector<vector<PhotonSplitGroupSums>> passes_;
};

/* A pass's sums from its events (sorted by light and caster). */
vector<PhotonSplitGroupSums> photon_split_pass_sums(const vector<PhotonSplitEvent> &events);

/* A child's (or a verify replay's) trace. */
struct PhotonSplitChild {
  int event = 0;
  int child = 0;
  int attempts = 0;
  int fallback = 0;
  /* The parent's numbers didn't give the event (the kernel's check), or the child's records
   * before the event aren't as many as the parent's: a prefix mismatch, a defect. */
  int mismatch = 0;
  int prefix_count_mismatch = 0;
  /* A verify replay: its records differ from the parent's (count or bits). */
  int records_differ = 0;
  int capped = 0;
  int num_records = 0;
  float weight = 0.0f;
  double time = 0.0;
};

/* One traced pass of the split, for the rate log. */
struct PhotonSplitPassLog {
  /* Set by the caller before the trace: the cross-pass plan's q of the pass. */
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
  int num_split = 0;
  int num_families_dropped = 0;
  uint64_t num_children = 0;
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
