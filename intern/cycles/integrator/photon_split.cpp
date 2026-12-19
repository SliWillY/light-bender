/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "integrator/photon_split.h"

#include "device/device.h"
#include "util/log.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>

CCL_NAMESPACE_BEGIN

PhotonSplitPolicy PhotonSplitSettings::mode_from_env(const Device *device)
{
  const char *split = getenv("CYCLES_PHOTON_SPLIT");
  if (device && !device->has_photon_split_kernels()) {
    return PhotonSplitPolicy::OFF;
  }
  if (!split || !*split) {
    return PhotonSplitPolicy::AUTO;
  }
  return atoi(split) ? PhotonSplitPolicy::ALWAYS : PhotonSplitPolicy::OFF;
}

PhotonSplitSettings PhotonSplitSettings::from_env(const Device *device)
{
  PhotonSplitSettings settings;
  settings.mode = mode_from_env(device);
  if (!settings.enabled()) {
    return settings;
  }
  if (const char *n = getenv("CYCLES_PHOTON_SPLIT_N")) {
    const long value = atol(n);
    /* A power of two up to the "too heavy" N_want, else ignored. */
    if (value >= 1 && value <= long(2 * PHOTON_SPLIT_N_MAX) && (value & (value - 1)) == 0) {
      settings.force_n = uint(value);
    }
    else {
      LOG_WARNING << "Caustic photons: CYCLES_PHOTON_SPLIT_N=" << n
                  << " is not a power of two from 1 to " << 2 * PHOTON_SPLIT_N_MAX
                  << ", ignored";
    }
  }
  if (const char *budget = getenv("CYCLES_PHOTON_SPLIT_BUDGET")) {
    const double value = atof(budget);
    if (std::isfinite(value)) {
      settings.budget = std::max(value, 0.0);
    }
    else {
      LOG_WARNING << "Caustic photons: ignoring non-finite CYCLES_PHOTON_SPLIT_BUDGET";
    }
  }
  if (const char *verify = getenv("CYCLES_PHOTON_SPLIT_VERIFY")) {
    settings.verify = atoi(verify) != 0;
  }
  if (const char *prefix = getenv("CYCLES_PHOTON_SPLIT_LOG")) {
    settings.log_prefix = prefix;
  }
  if (const char *guide = getenv("CYCLES_PHOTON_SPLIT_GUIDE")) {
    settings.guide_unsplit = atoi(guide) != 0;
  }
  if (const char *plan = getenv("CYCLES_PHOTON_SPLIT_PLAN")) {
    settings.plan_cross_pass = atoi(plan) != 0;
  }
  LOG_INFO << "Caustic photons: the one-class split (M3.13.T3-D) on, budget " << settings.budget
           << " of a pass's paths"
           << (settings.force_n ? ", N_want forced to " + std::to_string(settings.force_n) :
                                  string())
           << (settings.verify ? ", every event's continuation traced again and compared" :
                                 string())
           << (settings.guide_unsplit ? "" : ", Guiding credits every record's own power")
           << (settings.plan_cross_pass ? ", the cross-pass plan" : ", the plan by N_want");
  return settings;
}

float PhotonSplitPlanQ::q(const int light, const int caster, bool *r_neutral) const
{
  const auto less = [](const PhotonSplitGroupSums &a, const std::pair<int, int> &b) {
    return std::make_pair(a.light, a.caster) < b;
  };
  const auto it = std::lower_bound(
      groups.begin(), groups.end(), std::make_pair(light, caster), less);
  if (it != groups.end() && it->light == light && it->caster == caster) {
    *r_neutral = false;
    return float(double(it->sum) / (double(it->count) * double(PHOTON_SPLIT_S_ONE)));
  }
  *r_neutral = true;
  return neutral;
}

void PhotonSplitHistory::clear()
{
  passes_.clear();
  decided_ = false;
  stand_down_ = false;
}

/* B9 R-1: a bad replay loses only its own records. Warn once across tiles. */
void PhotonSplitHistory::warn_mismatch()
{
  if (!warned_) {
    LOG_WARNING << "Caustic photons: split prefix mismatch, dropping affected children";
    warned_ = true;
  }
}

bool PhotonSplitHistory::active(const int pass, const PhotonSplitSettings &settings) const
{
  return settings.enabled() && (pass <= decision_pass || !stand_down_);
}

void PhotonSplitHistory::set_pass(const int pass,
                                  PhotonSplitPassSums sums,
                                  const PhotonSplitSettings &settings)
{
  if (pass < 1) {
    return;
  }
  if (pass == 1) {
    /* M3.13.T3-D: a reset can reuse maps. Replay their plans from the start. */
    clear();
  }
  if (passes_.size() < size_t(pass)) {
    passes_.resize(size_t(pass));
  }
  passes_[size_t(pass) - 1] = std::move(sums);
  if (settings.mode == PhotonSplitPolicy::AUTO && pass == decision_pass && !decided_) {
    /* M3.13.T3-D: decide once, from completed passes only. With no events, spare
     * later passes the cost of looking for rare heavy photons. */
    int64_t events = 0;
    int64_t split = 0;
    for (int i = 0; i < decision_pass; i++) {
      events += passes_[i].events;
      split += passes_[i].split;
    }
    stand_down_ = split == 0 || 4 * split < events;
    decided_ = true;
    LOG_INFO << "Caustic photons: automatic split after pass " << decision_pass << ": " << events
             << " events, " << split << " split, "
             << (stand_down_ ? "standing down" : "staying on");
  }
}

const PhotonSplitPassSums &PhotonSplitHistory::pass_sums(const int pass) const
{
  static const PhotonSplitPassSums none;
  return (pass >= 1 && size_t(pass) <= passes_.size()) ? passes_[size_t(pass) - 1] : none;
}

PhotonSplitPlanQ PhotonSplitHistory::plan_q(const int pass) const
{
  PhotonSplitPlanQ plan_q;
  plan_q.enabled = true;
  /* Integer sums: the same in any order. */
  vector<PhotonSplitGroupSums> merged;
  uint64_t sum_all = 0;
  uint64_t count_all = 0;
  const size_t last = std::min(size_t(std::max(pass - 1, 0)), passes_.size());
  for (size_t p = 0; p < last; p++) {
    for (const PhotonSplitGroupSums &group : passes_[p].groups) {
      merged.push_back(group);
      sum_all += group.sum;
      count_all += group.count;
    }
  }
  std::sort(merged.begin(), merged.end(), [](const auto &a, const auto &b) {
    return std::make_pair(a.light, a.caster) < std::make_pair(b.light, b.caster);
  });
  for (const PhotonSplitGroupSums &group : merged) {
    if (!plan_q.groups.empty() && plan_q.groups.back().light == group.light &&
        plan_q.groups.back().caster == group.caster)
    {
      plan_q.groups.back().sum += group.sum;
      plan_q.groups.back().count += group.count;
    }
    else {
      plan_q.groups.push_back(group);
    }
  }
  plan_q.groups.erase(std::remove_if(plan_q.groups.begin(),
                                     plan_q.groups.end(),
                                     [](const PhotonSplitGroupSums &group) {
                                       return group.count < PHOTON_SPLIT_Q_MIN_EVENTS;
                                     }),
                      plan_q.groups.end());
  plan_q.neutral = (count_all > 0) ?
                       float(double(sum_all) / (double(count_all) * double(PHOTON_SPLIT_S_ONE))) :
                       1.0f;
  return plan_q;
}

PhotonSplitPassSums PhotonSplitPassLog::sums() const
{
  vector<PhotonSplitGroupSums> sorted;
  for (const PhotonSplitEvent &event : events) {
    PhotonSplitGroupSums group;
    group.light = event.light;
    group.caster = event.caster;
    group.sum = event.s_fixed;
    group.count = 1;
    sorted.push_back(group);
  }
  std::sort(sorted.begin(), sorted.end(), [](const auto &a, const auto &b) {
    return std::make_pair(a.light, a.caster) < std::make_pair(b.light, b.caster);
  });
  vector<PhotonSplitGroupSums> out;
  for (const PhotonSplitGroupSums &group : sorted) {
    if (!out.empty() && out.back().light == group.light && out.back().caster == group.caster) {
      out.back().sum += group.sum;
      out.back().count += group.count;
    }
    else {
      out.push_back(group);
    }
  }
  /* B9 R-1: a forced unsplit pass tells us nothing about the fraction the plan
   * would split. Keep its group data for q, but omit it from the decision. */
  return {std::move(out), memory_limited ? 0 : num_events, memory_limited ? 0 : num_split, true};
}

uint64_t photon_split_budget(const PhotonSplitSettings &settings, const int num_paths)
{
  const double budget = std::floor(settings.budget * double(std::max(num_paths, 0)));
  const double limit = 2.0 * double(PHOTON_SPLIT_MAX_FAMILIES);
  return uint64_t(std::min(budget, limit));
}

uint64_t photon_split_plan(vector<PhotonSplitEvent> &events,
                           const uint64_t budget,
                           const uint force_n,
                           const PhotonSplitPlanQ &plan_q)
{
  /* Every event once (one event a path), so the keys are distinct and the order is total. */
  vector<std::pair<uint64_t, int>> order(events.size());
  for (size_t i = 0; i < events.size(); i++) {
    PhotonSplitEvent &event = events[i];
    event.n_plan_want = (force_n != 0) ? force_n : event.n_want;
    if (plan_q.enabled) {
      event.q = plan_q.q(event.light, event.caster, &event.q_neutral);
      order[i] = {photon_split_priority_key(event.h, event.q, uint(event.path)), int(i)};
    }
    else {
      event.q = 1.0f;
      event.q_neutral = true;
      order[i] = {photon_split_order_key(event.n_plan_want, uint(event.path)), int(i)};
    }
  }
  std::sort(order.begin(), order.end());
  /* Only families within both N_MAX and the whole pass budget enter the scan, as on OptiX. */
  uint64_t scan = 0;
  uint64_t planned = 0;
  uint ordinal = 0;
  for (const std::pair<uint64_t, int> &entry : order) {
    PhotonSplitEvent &event = events[entry.second];
    if (photon_split_eligible(event.n_plan_want, budget)) {
      scan += event.n_plan_want;
    }
    event.n = photon_split_plan_n(event.n_plan_want, scan, budget);
    event.ordinal = 0;
    if (event.n > 1) {
      event.ordinal = ordinal++;
      planned += event.n;
    }
  }
  /* The budget's limit (photon_split_budget()) keeps the ordinals within their index blocks. */
  assert(ordinal <= PHOTON_SPLIT_MAX_FAMILIES);
  return planned;
}

/* Opens PREFIX_name.csv to append, writing `header` first where the file is new. */
static FILE *photon_split_log_open(const string &prefix, const char *name, const char *header)
{
  const string filename = prefix + "_" + name + ".csv";
  bool exists = false;
  if (FILE *f = fopen(filename.c_str(), "rb")) {
    exists = true;
    fclose(f);
  }
  FILE *f = fopen(filename.c_str(), "ab");
  if (f != nullptr && !exists) {
    fprintf(f, "%s\n", header);
  }
  return f;
}

void photon_split_write_log(const string &prefix, const PhotonSplitPassLog &log)
{
  if (prefix.empty()) {
    return;
  }
  /* c: a child's trace in parent paths, by the threads' times. */
  const double per_parent = (log.num_parent_paths > 0) ?
                                log.thread_parents / double(log.num_parent_paths) :
                                0.0;
  const double per_child = (log.num_children > 0) ?
                               log.thread_children / double(log.num_children) :
                               0.0;
  const double c = (per_parent > 0.0) ? per_child / per_parent : 0.0;
  if (FILE *f = photon_split_log_open(
          prefix,
          "passes",
          "seed,pass,paths,paths_kept,parent_paths,parent_records,child_records,budget,planned,"
          "events,too_heavy,budget_cut,split,families_dropped,children,mismatch,fallback,verify,"
          "verify_differ,left_inside,left_light,left_later,left_volume,left_translucent,"
          "time_parents,time_children,time_verify,thread_parents,thread_children,c,time_post,"
          "time_host,time_build,time_log_before,plan_cross_pass,q_neutral,q_groups,over_budget"))
  {
    fprintf(f,
            "%u,%d,%d,%d,%d,%zu,%zu,%llu,%llu,%d,%d,%d,%d,%d,%llu,%d,%d,%d,%d,%d,%d,%d,%d,%d,"
            "%.6f,%.6f,%.6f,%.6f,%.6f,%.4f,%.6f,%.6f,%.6f,%.6f,%d,%d,%d,%d\n",
            log.seed,
            log.pass,
            log.num_paths,
            log.paths_kept,
            log.num_parent_paths,
            log.num_parent_records,
            log.num_child_records,
            (unsigned long long)log.budget,
            (unsigned long long)log.planned,
            log.num_events,
            log.num_too_heavy,
            log.num_budget_cut,
            log.num_split,
            log.num_families_dropped,
            (unsigned long long)log.num_children,
            log.num_mismatch,
            log.num_fallback,
            log.num_verify,
            log.num_verify_differ,
            log.left_inside,
            log.left_light,
            log.left_later,
            log.left_volume,
            log.left_translucent,
            log.time_parents,
            log.time_children,
            log.time_verify,
            log.thread_parents,
            log.thread_children,
            c,
            log.time_post,
            log.time_host,
            log.time_build,
            log.time_log_before,
            log.plan_q.enabled ? 1 : 0,
            log.num_q_neutral,
            int(log.plan_q.groups.size()),
            log.num_over_budget);
    fclose(f);
  }
  if (FILE *f = photon_split_log_open(prefix,
                                      "events",
                                      "seed,pass,path,light,caster,step,records_before,records,h,"
                                      "rho,albedo,t,weight,n_want,n_plan_want,n,ordinal,kept,q,"
                                      "q_neutral,power,stored_after,s"))
  {
    for (const PhotonSplitEvent &e : log.events) {
      fprintf(f,
              "%u,%d,%d,%d,%d,%d,%d,%d,%.9g,%.9g,%.9g,%.9g,%.9g,%u,%u,%u,%u,%d,%.9g,%d,%.9g,%.9g,"
              "%.9g\n",
              log.seed,
              log.pass,
              e.path,
              e.light,
              e.caster,
              e.step,
              e.records_before,
              e.num_records,
              double(e.h),
              double(e.rho),
              double(e.albedo),
              double(e.t),
              double(e.weight),
              e.n_want,
              e.n_plan_want,
              e.n,
              e.ordinal,
              e.kept ? 1 : 0,
              double(e.q),
              e.q_neutral ? 1 : 0,
              double(e.power),
              double(e.stored_after),
              double(e.s_fixed) / double(PHOTON_SPLIT_S_ONE));
    }
    fclose(f);
  }
  if (FILE *f = photon_split_log_open(prefix,
                                      "children",
                                      "seed,pass,path,child,n,attempts,fallback,mismatch,"
                                      "prefix_count_mismatch,records_differ,capped,records,"
                                      "weight,time_us"))
  {
    for (const PhotonSplitChild &child : log.children) {
      const PhotonSplitEvent &e = log.events[child.event];
      fprintf(f,
              "%u,%d,%d,%d,%u,%d,%d,%d,%d,%d,%d,%d,%.9g,%.3f\n",
              log.seed,
              log.pass,
              e.path,
              child.child,
              e.n,
              child.attempts,
              child.fallback,
              child.mismatch,
              child.prefix_count_mismatch,
              child.records_differ,
              child.capped,
              child.num_records,
              double(child.weight),
              child.time * 1e6);
    }
    fclose(f);
  }
}

CCL_NAMESPACE_END
