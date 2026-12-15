/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* M3.13.T3-D (D130): the one-class split of caustic photons, its constants, the rule that gives
 * each event its number of children (compiled for the host and the devices, so that the CPU and
 * OptiX get the same integers from the same inputs) and, on the CPU, the context through which
 * the host tells the trace which path it traces (kernel/integrator/photon_trace.h, under
 * __PHOTON_SPLIT__; integrator/photon_split.cpp).
 *
 * The event: at a photon's first scattering vertex the trace's own closure sample is a broad
 * (not delta-weighted) reflection whose direction falls in the cone of caster k, from outside its
 * bounding sphere (k the lowest such index), and the photon is heavy against the photons aimed at
 * k: h = rho_k A t >= PHOTON_SPLIT_H_MIN, with rho_k the density of the photons aimed at k over
 * the density of the photon's own start, A the vertex's reflecting closures' weight and t the
 * throughput on arrival. The path goes on as child 0; children 1..N-1 repeat its prefix and draw
 * their own sample at the event from the same closure sampler, by rejection inside the same cell
 * (the event with the same k), each with its own random numbers from there on. Every member of
 * the family carries 1 / N of the power. N follows from the prefix and k only, so the split is
 * unbiased without multiple importance. */

#pragma once

CCL_NAMESPACE_BEGIN

/* The heavy line: an event's photon carries at least this many times an aimed photon's power. */
#define PHOTON_SPLIT_H_MIN 8.0f
/* Children per unit of h: each child carries at most 1 / KAPPA of an aimed photon's power. */
#define PHOTON_SPLIT_KAPPA 2.0f
/* The most children of one event. An event that wants more isn't split ("too heavy"). */
#define PHOTON_SPLIT_N_MAX 1024u
/* Rejection attempts per child; a child that finds no sample in its cell takes the parent's. */
#define PHOTON_SPLIT_MAX_ATTEMPTS 64
/* The share of a pass's paths that its children may add (CYCLES_PHOTON_SPLIT_BUDGET). */
#define PHOTON_SPLIT_BUDGET_DEFAULT 0.01

/* How the emission measured the photon's start (photon_split_rho()). */
enum PhotonSplitMode {
  /* No aiming: rho is 1. */
  PHOTON_SPLIT_MODE_NONE = 0,
  /* A direction from the light's point, aimed at the casters' cones. */
  PHOTON_SPLIT_MODE_CONE = 1,
  /* A sun's or the world's start point, aimed at the casters' disks. */
  PHOTON_SPLIT_MODE_DISK = 2,
  /* A narrow-spread area light's point, aimed at the casters' (u, v) boxes. */
  PHOTON_SPLIT_MODE_BOX = 3,
};

/* The number of children an event of weight h wants: the power of two at or above KAPPA h, and
 * 2 N_MAX for any event beyond N_MAX (too heavy). */
ccl_device_inline uint photon_split_n_want(const float h)
{
  const float x = PHOTON_SPLIT_KAPPA * h;
  uint n = 1;
  while (float(n) < x && n <= PHOTON_SPLIT_N_MAX) {
    n <<= 1;
  }
  return n;
}

/* The order in which events take the pass's budget: the largest N_want first, then by path. */
ccl_device_inline uint64_t photon_split_order_key(const uint n_want, const uint path)
{
  return (uint64_t(0xffffffffu - n_want) << 32) | uint64_t(path);
}

/* The rule (the Lead's design check, item 1): a split is full or none. In photon_split_order_key()
 * order, with the inclusive scan of N_want over the events that can split, an event splits into
 * its full N_want while the scan stays within the budget; from the first one that doesn't fit,
 * every later event keeps N = 1, as does every event beyond N_MAX. Integers only, so both devices
 * agree; nothing of the event's own sample enters, so N stays fixed given the prefix, k and the
 * other photons. */
ccl_device_inline uint photon_split_plan_n(const uint n_want,
                                           const uint64_t scan_inclusive,
                                           const uint64_t budget)
{
  return (n_want <= PHOTON_SPLIT_N_MAX && scan_inclusive <= budget) ? n_want : 1u;
}

/* M3.13.T3-D run 2e, the cross-pass plan (PhotonSplitHistory, integrator/photon_split.h): the
 * events take the budget in the order of their priority h q, where q estimates what the
 * continuation of an event of the same light and caster stores: s, the parent's stored power after
 * its event over its power after the event's bounce, from the events of all earlier passes of the
 * render. No event's N then reads its own continuation (or any other of its pass), so the split
 * stays unbiased. q is the group's mean of s over at least PHOTON_SPLIT_Q_MIN_EVENTS earlier
 * events, else the mean over all groups, and 1 in pass 1. s is summed as fixed point
 * (PHOTON_SPLIT_S_ONE to 1, held to PHOTON_SPLIT_S_MAX), so that the sums are integer adds, the
 * same in any order. */
#define PHOTON_SPLIT_S_ONE 65536.0f
#define PHOTON_SPLIT_S_MAX 65536.0f
#define PHOTON_SPLIT_Q_MIN_EVENTS 4

/* An event's s as fixed point, from its parent's stored power after the event and its power after
 * the bounce (luminance both). */
ccl_device_inline uint64_t photon_split_s_fixed(const float stored, const float power)
{
  const float s = (stored > 0.0f && power > 0.0f) ? min(stored / power, PHOTON_SPLIT_S_MAX) :
                                                    0.0f;
  return uint64_t(s * PHOTON_SPLIT_S_ONE + 0.5f);
}

/* The order in which events take the pass's budget under the cross-pass plan: the largest h q
 * first (the bits of a float at or above zero order as its value), then by path. */
ccl_device_inline uint64_t photon_split_priority_key(const float h, const float q, const uint path)
{
  const float p = h * q;
  const uint bits = (p > 0.0f) ? __float_as_uint(min(p, FLT_MAX)) : 0u;
  return (uint64_t(0xffffffffu - bits) << 32) | uint64_t(path);
}

/* The split events of a pass, at most: the children's index blocks (photon_split_child_index())
 * then fit below 2^32. The plan's budget is held to twice this, each split event taking at least
 * two of it. */
#define PHOTON_SPLIT_MAX_FAMILIES (1u << 21)

/* The random index a child draws by after its event: family `ordinal` (its place among the pass's
 * split events in photon_split_order_key() order, from the shared plan) has the aligned block of
 * N_MAX indices at 2^31 + ordinal N_MAX, so that its children are one stratified block, and no
 * two families' blocks overlap each other or a parent's index (a path's index is below 2^30,
 * Integrator::get_photon_caustics_params()). */
ccl_device_inline uint photon_split_child_index(const uint ordinal, const int child)
{
  return 0x80000000u | (ordinal * PHOTON_SPLIT_N_MAX) | uint(child);
}

#ifndef __KERNEL_GPU__
/* The CPU's context of one traced path (PathTraceWorkCPU::trace_photons_split()). */
struct PhotonSplitPath {
  /* Set by the host. -1: a parent, which tests for its event; 0: a replay of the parent's
   * continuation (CYCLES_PHOTON_SPLIT_VERIFY); 1..N-1: a child. */
  int child = -1;
  /* A child: the parent's event step and caster, and the family's ordinal among the pass's split
   * events (photon_split_child_index()). */
  int event_step = -1;
  int event_caster = -1;
  uint ordinal = 0;

  /* Set by the trace. A parent's event. */
  int event = 0;
  int step = -1;
  int caster = -1;
  int light = -1;
  /* The records stored before the event's vertex: a parent's, and a child's or replay's, which the
   * host checks against its parent's. */
  int records_before = 0;
  float h = 0.0f;
  float rho = 0.0f;
  float albedo = 0.0f;
  float t = 0.0f;
  uint n_want = 0;
  /* A parent's or child's realized bounce weight at the event (luminance), and its power after the
   * bounce (luminance; the cross-pass plan's s, M3.13.T3-D run 2e). */
  float weight = 0.0f;
  float power = 0.0f;
  /* A child's (or replay's) rejection: attempts, whether it took the parent's sample, and whether
   * the parent's own numbers failed to give the event (a prefix mismatch, a defect). */
  int attempts = 0;
  int fallback = 0;
  int mismatch = 0;
  /* A parent's left-out candidates: a broad first reflection from inside a caster's sphere, an
   * event too light (h below H_MIN), a broad reflection into a cone after only broad ones, a
   * volume scatter or a diffuse transmission as the first scattering vertex. */
  int left_inside = 0;
  int left_light = 0;
  int left_later = 0;
  int left_volume = 0;
  int left_translucent = 0;
  /* The trace's own state: every scattering vertex so far a broad reflection; an event's weight
   * still to record. */
  int all_broad = 1;
  int pending = 0;
};

/* Read only by the split copy of the CPU kernel (kernel_photon_split.cpp). */
inline thread_local PhotonSplitPath *photon_split_path = nullptr;
#endif

CCL_NAMESPACE_END
