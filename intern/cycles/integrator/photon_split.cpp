/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "integrator/photon_split.h"

#include "util/log.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>

CCL_NAMESPACE_BEGIN

PhotonSplitSettings PhotonSplitSettings::from_env()
{
  PhotonSplitSettings settings;
  const char *split = getenv("CYCLES_PHOTON_SPLIT");
  settings.enabled = (split != nullptr && atoi(split) != 0);
  if (!settings.enabled) {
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
    settings.budget = std::max(atof(budget), 0.0);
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
  LOG_INFO << "Caustic photons: the one-class split (M3.13.T3-D) on, budget " << settings.budget
           << " of a pass's paths"
           << (settings.force_n ? ", N_want forced to " + std::to_string(settings.force_n) :
                                  string())
           << (settings.verify ? ", every event's continuation traced again and compared" :
                                 string())
           << (settings.guide_unsplit ? "" : ", Guiding credits every record's own power");
  return settings;
}

uint64_t photon_split_budget(const PhotonSplitSettings &settings, const int num_paths)
{
  const double budget = std::floor(settings.budget * double(std::max(num_paths, 0)));
  const double limit = 2.0 * double(PHOTON_SPLIT_MAX_FAMILIES);
  return uint64_t(std::min(budget, limit));
}

uint64_t photon_split_plan(vector<PhotonSplitEvent> &events,
                           const uint64_t budget,
                           const uint force_n)
{
  /* Every event once (one event a path), so the keys are distinct and the order is total. */
  vector<std::pair<uint64_t, int>> order(events.size());
  for (size_t i = 0; i < events.size(); i++) {
    PhotonSplitEvent &event = events[i];
    event.n_plan_want = (force_n != 0) ? force_n : event.n_want;
    order[i] = {photon_split_order_key(event.n_plan_want, uint(event.path)), int(i)};
  }
  std::sort(order.begin(), order.end());
  /* The inclusive scan of N_want over the events that can split (not those beyond N_MAX). */
  uint64_t scan = 0;
  uint64_t planned = 0;
  uint ordinal = 0;
  for (const std::pair<uint64_t, int> &entry : order) {
    PhotonSplitEvent &event = events[entry.second];
    if (event.n_plan_want <= PHOTON_SPLIT_N_MAX) {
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
          "time_host,time_build,time_log_before"))
  {
    fprintf(f,
            "%u,%d,%d,%d,%d,%zu,%zu,%llu,%llu,%d,%d,%d,%d,%d,%llu,%d,%d,%d,%d,%d,%d,%d,%d,%d,"
            "%.6f,%.6f,%.6f,%.6f,%.6f,%.4f,%.6f,%.6f,%.6f,%.6f\n",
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
            log.time_log_before);
    fclose(f);
  }
  if (FILE *f = photon_split_log_open(prefix,
                                      "events",
                                      "seed,pass,path,light,caster,step,records_before,records,h,"
                                      "rho,albedo,t,weight,n_want,n_plan_want,n,ordinal,kept"))
  {
    for (const PhotonSplitEvent &e : log.events) {
      fprintf(f,
              "%u,%d,%d,%d,%d,%d,%d,%d,%.9g,%.9g,%.9g,%.9g,%.9g,%u,%u,%u,%u,%d\n",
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
              e.kept ? 1 : 0);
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
