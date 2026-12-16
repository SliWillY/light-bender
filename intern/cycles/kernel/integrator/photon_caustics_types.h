/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* Data shared between the host and the CPU kernel for the caustic photon pass.
 *
 * Each sample pass traces photons from the lights, stores them at surfaces that can be gathered
 * from (see photon_caustics.h), and builds a hash grid over them on the host. The camera paths of
 * that pass gather from the grid at their first diffuse vertex. */

#pragma once

#include "kernel/types.h"

#include "util/atomic.h"
#include "util/hash.h"
#include "util/math.h"
#include "util/types.h"
#include "util/types_normal.h"

CCL_NAMESPACE_BEGIN

/* KernelIntegrator::use_photon_caustics. */
enum PhotonCausticsKernelFlag {
  PHOTON_CAUSTICS_KERNEL_USE = (1 << 0),
  /* Volume Caustics: photons scatter in homogeneous volumes and are stored there, and camera rays
   * gather them (photon_trace.h). */
  PHOTON_CAUSTICS_KERNEL_USE_VOLUME = (1 << 1),
  /* M3.13.T2: check Receive at camera vertices in Casters: Selected. */
  PHOTON_CAUSTICS_KERNEL_SELECTED = (1 << 2),
};

/* KernelPhoton::light_flags: the light's index in the kernel's light array in the low bits, or for
 * a photon of a mesh emitter (PHOTON_FLAG_MESH_EMITTER) the emitter's object, or for a photon of
 * the world (PHOTON_FLAG_WORLD) its background light, PhotonFlag bits above. */
#define PHOTON_LIGHT_BITS 24
#define PHOTON_LIGHT_MASK ((1u << PHOTON_LIGHT_BITS) - 1u)

enum PhotonFlag {
  /* The photon's first scattering bounce is singular (a mirror or smooth refraction): camera
   * paths reach the light from that vertex only by a BSDF-sampled ray that hits it. */
  PHOTON_FLAG_SINGULAR_FIRST = (1 << 0),
  /* The photon passed transparent surfaces before its first scattering vertex. */
  PHOTON_FLAG_TRANSPARENT_FIRST_SEGMENT = (1 << 1),
  /* A camera path that bounces at the photon's surface by a diffuse reflection (on the photon's
   * side) or by a transmission (behind it) can't carry its light: the ray of that bounce doesn't
   * see the object the photon came from, or what lies between (object ray visibility). */
  PHOTON_FLAG_NO_REFLECT_RECEIVER = (1 << 2),
  PHOTON_FLAG_NO_TRANSMIT_RECEIVER = (1 << 3),
  /* The photon comes from an emissive triangle: the index bits hold the emitter's object, whose
   * light group the photon's light goes to, and no light's Max Bounces applies. */
  PHOTON_FLAG_MESH_EMITTER = (1 << 4),
  /* The photon comes from the world: its light goes to the world's light group. The index bits
   * hold the background light, whose Max Bounces applies, or PHOTON_LIGHT_MASK if the world has
   * none (no light sampling: a plain colour, or Multiple Importance off and no portals). */
  PHOTON_FLAG_WORLD = (1 << 5),
  /* A volume photon (Volume Caustics): stored where the photon scattered in a homogeneous volume,
   * gathered along camera rays (photon_volume_gather()). Its N is zero. */
  PHOTON_FLAG_VOLUME = (1 << 6),
  /* A GPU volume record whose power leaves out the scattering coefficient: a volume shader where
   * the photon scattered has a Light Path node, so its coefficient for photons can differ from
   * the camera's, and the beam takes the camera's, as the CPU does (photon_beam_accumulate()). */
  PHOTON_FLAG_VOLUME_CAMERA_SIGMA = (1 << 7),
  /* M3.11.T1: on a GPU surface record (PHOTON_FLAG_VOLUME clear) the same bit holds
   * KernelPhoton::caustic_direct; surface records never set PHOTON_FLAG_VOLUME_CAMERA_SIGMA, and
   * every reader of the flag bits tests single bits, none of them this one on a surface record
   * (photon_record_meta()). The CPU record keeps it in its own byte, never in light_flags. */
  PHOTON_FLAG_CAUSTIC_DIRECT = (1 << 7),
};

/* KernelIntegrator::photon_class_debug (M3.11.T1), tests only, 0 in every render without the
 * debug variables (set only while photons render): CYCLES_PHOTON_DEBUG_CLASS=direct|indirect
 * makes every surface gather keep only the light classified direct (KernelPhoton::caustic_direct
 * and a camera path without PATH_RAY_PHOTON_CAMERA_BROAD) or only the rest, =zero classifies no
 * light direct; CYCLES_PHOTON_DIRECT_RULE=kept classifies photons by the design's alternative
 * rule (no earlier vertex with a kept weight). */
enum PhotonClassDebug {
  PHOTON_CLASS_DEBUG_KEEP_DIRECT = (1 << 0),
  PHOTON_CLASS_DEBUG_KEEP_INDIRECT = (1 << 1),
  PHOTON_CLASS_DEBUG_ZERO = (1 << 2),
  PHOTON_CLASS_DEBUG_KEPT_RULE = (1 << 3),
};

/* Microfacet closures narrower than this (alpha_x * alpha_y, roughness below about 0.1414) are
 * sharp lobes for the photon trace (photon_trace.h). The roughness threshold
 * (KernelIntegrator::photon_rough_threshold, M3.T8) must not lie below it: a lobe kept by the cut
 * as rough must not be weighted as a delta, whose kept weight the photon trace takes as 0. */
#define PHOTON_SHARP_ALPHA_SQUARED 4e-4f

/* A function kept out of line on every device (M3.T8): ccl_device_noinline is a plain inline on
 * the CPU, where the photon trace's inlining (and with /fp:fast its float rounding) follows its
 * size; the threshold's helpers stay out of it, so without the threshold the trace renders exactly
 * as before. */
#ifdef __KERNEL_GPU__
#  define ccl_photon_outline ccl_device_noinline
#else
#  define ccl_photon_outline static ccl_never_inline
#endif

/* Guiding's emission helpers (photon_trace.h, the six photon_guide_* functions that sample and
 * score the tables): out of line on the CPU, for ccl_photon_outline's reason. On the GPU they are
 * compiled only into the photon modules with Guiding (__PHOTON_GUIDE__), which a render without
 * Guiding never loads, and inline there: as calls they cost the sorted trace's emission-only
 * (key) launches a third of their time, 1.2 to 4.5 % of the guided trace (M3.7.T3 runs 25, 26).
 * None of them calls an OptiX device function (photon_guide_gpu_word_store() has the why), so
 * the emitters that call them stay out of line and the ray generation program keeps its frame. */
#ifdef __KERNEL_GPU__
#  define ccl_photon_guide_helper ccl_device_inline
#else
#  define ccl_photon_guide_helper ccl_photon_outline
#endif

/* The roughness threshold T for reflection lobes (M3.T8, D67): lobes of roughness T or more act
 * as diffuse closures for the photon pass. The default of the scene's Glossy Threshold (M3.T8-C,
 * D68 A, from 0.14, the sharp-lobe bound, to 1), T7's quality crossover (M3-T7-design.md section
 * 5); the test variable CYCLES_PHOTON_ROUGH_T overrides the setting (0: without the threshold). */
#define PHOTON_ROUGH_T_DEFAULT 0.2f

/* A stored photon, 60 bytes. */
struct KernelPhoton {
  /* Position on the surface, or in the volume. */
  packed_float3 P;
  /* Geometric normal, facing the side the photon arrived from. */
  packed_float3 N;
  /* Direction toward where the photon came from. */
  packed_float3 wi;
  /* Flux carried by the part of the photon path that the caustics cut removes from camera
   * paths, already divided by the number of photon paths emitted in the pass. A volume photon's
   * is the flux arriving at its scatter over the density of having scattered there, without the
   * scattering coefficient (photon_volume_sample()). */
  packed_float3 power;
  /* What a camera path that reaches the photon's surface adds to its bounce counts on its way back
   * to the photon's first scattering vertex, where it connects to the light: the photon's
   * scattering bounces after its first one, by kind as path_state_next() counts them (their sum is
   * the total), and all its transparent bounces, those before its first scattering vertex
   * included. Saturated at 255 (photon_count_saturate()). */
  uint8_t diffuse_bounce;
  uint8_t glossy_bounce;
  uint8_t transmission_bounce;
  uint8_t transparent_bounce;
  /* Light index, or the object of a mesh emitter, and PhotonFlag bits (PHOTON_LIGHT_BITS). */
  uint light_flags;
  /* Volume scatters, counted as the others (Volume Caustics). */
  uint8_t volume_bounce;
  /* 1 if a camera path that bounces at the photon's surface off a rough reflection lobe (a
   * glossy ray, M3.T8) can't carry its light: that ray doesn't see the object the photon came
   * from (object ray visibility), as PHOTON_FLAG_NO_REFLECT_RECEIVER for a diffuse one. In what
   * was padding, so the record stays 60 bytes. */
  uint8_t no_glossy_receiver;
  /* 1 if the power came straight from what the cut removes at the photon's last scattering
   * vertex (M3.IQF): only such light counts in a rough reflection lobe's share of the gather,
   * since a camera path that leaves a rough lobe finds the rest at that vertex or beyond
   * (photon_trace.h, throughput_cont). 0 on receivers without a rough lobe, and for volume
   * photons. In what was padding. */
  uint8_t direct;
  /* 1 if no scattering vertex of the photon before this store was broad (M3.11.T1): it sampled
   * no diffuse closure (subsurface included) and no rough reflection lobe (at or above the Glossy
   * Threshold, photon_closure_is_rough()), and didn't scatter in a volume; its first vertex
   * counts. Such light, gathered by a camera path without a broad bounce, is the direct caustic
   * that the denoisers leave out (PASS_CAUSTICS_DIRECT). A classification of the look only: it
   * decides which light skips the denoiser, not what Combined estimates. 0 for volume photons.
   * Unlike `direct`, which says what the cut removes at the last vertex. In the last padding
   * byte; on the GPU in light_flags (PHOTON_FLAG_CAUSTIC_DIRECT). */
  uint8_t caustic_direct;
};

static_assert(sizeof(KernelPhoton) == 60, "CPU photon records are 60 bytes");

ccl_device_inline uint8_t photon_count_saturate(const int count)
{
  return uint8_t(min(max(count, 0), 255));
}

/* A stored photon on the GPU, 32 bytes: the KernelPhoton fields the gather reads, with the
 * position and light_flags exact, the normal and direction octahedral (packed_normal, about 2e-5
 * radians), the power with a shared exponent and the bounce counts saturated at 63
 * (photon_record_encode()).
 *
 * A volume photon (PHOTON_FLAG_VOLUME in light_flags, which sits at the same place in both kinds)
 * has no normal: N holds the anisotropy g of its phase function where it scattered if that was
 * exactly one Henyey-Greenstein lobe (float bits), else PHOTON_VOLUME_RECORD_NO_G; power holds its
 * power times the scattering coefficient there (photon_volume_record_encode()). So the beam
 * estimate needs no scattering coefficient per photon, and through a textured anisotropy each
 * photon brings its own g (photon_beam_accumulate() in photon_caustics.h); the record stays 32
 * bytes. Where a volume shader there has a Light Path node, the power leaves the coefficient out
 * and the beam takes the camera's (PHOTON_FLAG_VOLUME_CAMERA_SIGMA). */
struct ccl_align(16) KernelPhotonGPU {
  packed_float3 P;
  uint N;
  uint wi;
  /* Three 7-bit magnitudes, each with a sign bit above it, and an 8-bit shared exponent on top
   * (photon_power_encode()). */
  uint power;
  uint light_flags;
  /* Diffuse, glossy, transmission, transparent and volume counts, 6 bits each from the bottom,
   * KernelPhoton::no_glossy_receiver in bit 30 (PHOTON_RECORD_NO_GLOSSY_RECEIVER) and
   * KernelPhoton::direct in bit 31 (PHOTON_RECORD_DIRECT). */
  uint bounces;
};

static_assert(sizeof(KernelPhotonGPU) == 32, "GPU photon records are 32 bytes");

/* KernelPhotonGPU::bounces: KernelPhoton::no_glossy_receiver (M3.T8), KernelPhoton::direct
 * (M3.IQF). */
#define PHOTON_RECORD_NO_GLOSSY_RECEIVER (1u << 30)
#define PHOTON_RECORD_DIRECT (1u << 31)

/* A photon's direct or other part (KernelPhoton::direct) at most this share of its full
 * throughput is rounding (contracted multiply-adds): it joins the other part, in one record. */
#define PHOTON_DIRECT_RESIDUE 1e-5f

#define PHOTON_RECORD_BOUNCE_BITS 6
#define PHOTON_RECORD_BOUNCE_MAX ((1 << PHOTON_RECORD_BOUNCE_BITS) - 1)

/* Photon power in 32 bits: c = (-1)^s * m * 2^(e - 128 - 7) per channel, with m < 128 and e the
 * stored exponent (0 for zero). Each channel is rounded stochastically with its own number in
 * [0, 1) from u, so the decoded power equals the photon's in expectation, channel by channel,
 * negative ones included (the RGB of one wavelength, with dispersion). The exponent spans float's
 * range: no scale to choose per pass. Relative step of the largest channel 1/128 to 1/64. */
ccl_device_inline uint photon_power_encode(const float3 c, const float3 u)
{
  const float m = fmaxf(fabsf(c.x), fmaxf(fabsf(c.y), fabsf(c.z)));
  if (!(m > 0.0f)) {
    return 0u;
  }
  int e;
  frexpf(m, &e); /* m = f * 2^e, f in [0.5, 1): m * 2^(7 - e) in [64, 128). */
  if (e < -126) {
    return 0u; /* Below float's normal range: nothing a gather would see. */
  }
  e = min(e, 127);
  float qx = floorf(ldexpf(fabsf(c.x), 7 - e) + u.x);
  float qy = floorf(ldexpf(fabsf(c.y), 7 - e) + u.y);
  float qz = floorf(ldexpf(fabsf(c.z), 7 - e) + u.z);
  if (fmaxf(qx, fmaxf(qy, qz)) >= 128.0f && e < 127) {
    /* Rounded up to 2^e: one more exponent. The same numbers keep each channel unbiased. At the
     * top exponent the magnitudes saturate at 127 instead (power of 2^127 and more, never seen),
     * so the stored exponent stays within its 8 bits. */
    e++;
    qx = floorf(ldexpf(fabsf(c.x), 7 - e) + u.x);
    qy = floorf(ldexpf(fabsf(c.y), 7 - e) + u.y);
    qz = floorf(ldexpf(fabsf(c.z), 7 - e) + u.z);
  }
  const uint sx = (c.x < 0.0f) ? 0x80u : 0u;
  const uint sy = (c.y < 0.0f) ? 0x80u : 0u;
  const uint sz = (c.z < 0.0f) ? 0x80u : 0u;
  return (uint(min(qx, 127.0f)) | sx) | ((uint(min(qy, 127.0f)) | sy) << 8) |
         ((uint(min(qz, 127.0f)) | sz) << 16) | (uint(e + 128) << 24);
}

ccl_device_inline float3 photon_power_decode(const uint v)
{
  const int e = int(v >> 24);
  if (e == 0) {
    return zero_float3();
  }
  const float s = ldexpf(1.0f, e - 128 - 7);
  const float x = float(v & 0x7fu) * s;
  const float y = float((v >> 8) & 0x7fu) * s;
  const float z = float((v >> 16) & 0x7fu) * s;
  return make_float3((v & 0x80u) ? -x : x, (v & 0x8000u) ? -y : y, (v & 0x800000u) ? -z : z);
}

/* The GPU record of `photon`. `rng` seeds the power's stochastic rounding: a different value per
 * photon of the pass. */
ccl_device_inline KernelPhotonGPU photon_record_encode(const ccl_private KernelPhoton &photon,
                                                       const uint rng)
{
  KernelPhotonGPU record;
  record.P = photon.P;
  record.N = packed_normal(float3(photon.N)).value;
  record.wi = packed_normal(float3(photon.wi)).value;
  const uint h0 = hash_uint(rng);
  const uint h1 = hash_uint(h0);
  const uint h2 = hash_uint(h1);
  const float inv = 1.0f / 16777216.0f;
  record.power = photon_power_encode(
      float3(photon.power),
      make_float3(float(h0 >> 8) * inv, float(h1 >> 8) * inv, float(h2 >> 8) * inv));
  /* A surface photon's caustic_direct in its flag bits (PHOTON_FLAG_CAUSTIC_DIRECT); a volume
   * photon's is always 0, so its PHOTON_FLAG_VOLUME_CAMERA_SIGMA stays as it is. */
  record.light_flags = photon.light_flags |
                       (photon.caustic_direct ?
                            (uint(PHOTON_FLAG_CAUSTIC_DIRECT) << PHOTON_LIGHT_BITS) :
                            0u);
  const uint bits = PHOTON_RECORD_BOUNCE_BITS;
  record.bounces = uint(min(int(photon.diffuse_bounce), PHOTON_RECORD_BOUNCE_MAX)) |
                   (uint(min(int(photon.glossy_bounce), PHOTON_RECORD_BOUNCE_MAX)) << bits) |
                   (uint(min(int(photon.transmission_bounce), PHOTON_RECORD_BOUNCE_MAX))
                    << (2 * bits)) |
                   (uint(min(int(photon.transparent_bounce), PHOTON_RECORD_BOUNCE_MAX))
                    << (3 * bits)) |
                   (uint(min(int(photon.volume_bounce), PHOTON_RECORD_BOUNCE_MAX)) << (4 * bits)) |
                   (photon.no_glossy_receiver ? PHOTON_RECORD_NO_GLOSSY_RECEIVER : 0u) |
                   (photon.direct ? PHOTON_RECORD_DIRECT : 0u);
  return record;
}

/* A GPU volume record's N when the photon's phase functions where it scattered weren't exactly one
 * Henyey-Greenstein lobe (a NaN's bits; never a clamped g of another phase type). */
#define PHOTON_VOLUME_RECORD_NO_G 0xffffffffu

/* The GPU record of volume photon `photon` (KernelPhotonGPU): its power times the scattering
 * coefficient sigma_s where it scattered, and in place of the normal g_bits (the anisotropy of its
 * one Henyey-Greenstein lobe there, or PHOTON_VOLUME_RECORD_NO_G). */
ccl_device_inline KernelPhotonGPU photon_volume_record_encode(const ccl_private KernelPhoton &photon,
                                                              const float3 sigma_s,
                                                              const uint g_bits,
                                                              const uint rng)
{
  KernelPhoton scattered = photon;
  scattered.power = float3(photon.power) * sigma_s;
  KernelPhotonGPU record = photon_record_encode(scattered, rng);
  record.N = g_bits;
  return record;
}

ccl_device_inline bool photon_record_is_volume(const ccl_global KernelPhotonGPU &record)
{
  return (record.light_flags >> PHOTON_LIGHT_BITS) & PHOTON_FLAG_VOLUME;
}

/* Whether a GPU volume photon scattered in exactly one Henyey-Greenstein lobe, and its g
 * (photon_volume_record_encode()). */
ccl_device_inline bool photon_volume_record_has_g(const ccl_global KernelPhotonGPU &record)
{
  return record.N != PHOTON_VOLUME_RECORD_NO_G;
}

ccl_device_inline float photon_volume_record_g(const ccl_global KernelPhotonGPU &record)
{
  return __uint_as_float(record.N);
}

/* What the gather's bounce and visibility tests read of a photon (photon_gather_bounces_allow()):
 * the bounce counts and light_flags, from either record. */
struct PhotonRecordMeta {
  int diffuse_bounce;
  int glossy_bounce;
  int transmission_bounce;
  int transparent_bounce;
  int volume_bounce;
  uint light_flags;
  /* KernelPhoton::no_glossy_receiver (M3.T8), KernelPhoton::direct (M3.IQF). */
  bool no_glossy_receiver;
  bool direct;
  /* KernelPhoton::caustic_direct (M3.11.T1). */
  bool caustic_direct;
};

ccl_device_inline PhotonRecordMeta photon_record_meta(const ccl_global KernelPhoton &photon)
{
  PhotonRecordMeta meta;
  meta.diffuse_bounce = int(photon.diffuse_bounce);
  meta.glossy_bounce = int(photon.glossy_bounce);
  meta.transmission_bounce = int(photon.transmission_bounce);
  meta.transparent_bounce = int(photon.transparent_bounce);
  meta.volume_bounce = int(photon.volume_bounce);
  meta.light_flags = photon.light_flags;
  meta.no_glossy_receiver = photon.no_glossy_receiver != 0;
  meta.direct = photon.direct != 0;
  meta.caustic_direct = photon.caustic_direct != 0;
  return meta;
}

ccl_device_inline PhotonRecordMeta photon_record_meta(const ccl_global KernelPhotonGPU &record)
{
  const uint bits = PHOTON_RECORD_BOUNCE_BITS;
  const uint mask = PHOTON_RECORD_BOUNCE_MAX;
  PhotonRecordMeta meta;
  meta.diffuse_bounce = int(record.bounces & mask);
  meta.glossy_bounce = int((record.bounces >> bits) & mask);
  meta.transmission_bounce = int((record.bounces >> (2 * bits)) & mask);
  meta.transparent_bounce = int((record.bounces >> (3 * bits)) & mask);
  meta.volume_bounce = int((record.bounces >> (4 * bits)) & mask);
  meta.light_flags = record.light_flags;
  meta.no_glossy_receiver = (record.bounces & PHOTON_RECORD_NO_GLOSSY_RECEIVER) != 0;
  meta.direct = (record.bounces & PHOTON_RECORD_DIRECT) != 0;
  meta.caustic_direct = ((record.light_flags >> PHOTON_LIGHT_BITS) &
                         uint(PHOTON_FLAG_VOLUME | PHOTON_FLAG_CAUSTIC_DIRECT)) ==
                        uint(PHOTON_FLAG_CAUSTIC_DIRECT);
  return meta;
}

/* The fields of either record as the gather reads them. */
ccl_device_inline float3 photon_record_P(const ccl_global KernelPhoton &photon)
{
  return float3(photon.P);
}
ccl_device_inline float3 photon_record_N(const ccl_global KernelPhoton &photon)
{
  return float3(photon.N);
}
ccl_device_inline float3 photon_record_wi(const ccl_global KernelPhoton &photon)
{
  return float3(photon.wi);
}
ccl_device_inline float3 photon_record_power(const ccl_global KernelPhoton &photon)
{
  return float3(photon.power);
}
ccl_device_inline float3 photon_record_P(const ccl_global KernelPhotonGPU &record)
{
  return float3(record.P);
}
ccl_device_inline float3 photon_record_N(const ccl_global KernelPhotonGPU &record)
{
  packed_normal n;
  n.value = record.N;
  return n.decode();
}
ccl_device_inline float3 photon_record_wi(const ccl_global KernelPhotonGPU &record)
{
  packed_normal n;
  n.value = record.wi;
  return n.decode();
}
ccl_device_inline float3 photon_record_power(const ccl_global KernelPhotonGPU &record)
{
  return photon_power_decode(record.power);
}

/* Most photons one photon path stores. A path that has more light to store ends there
 * (integrator_photon_trace()), so that light is missing; the render logs how many paths did. */
#define PHOTON_MAX_STORED_PER_PATH 64
/* And most volume photons, besides those. */
#define PHOTON_MAX_VOLUME_STORED_PER_PATH 64

/* Hash grids over the photons of one pass, read by the gathers: one over the surface photons, one
 * over the volume photons. */
struct KernelPhotonMap {
  /* Photons sorted by grid slot. */
  const KernelPhoton *photons = nullptr;
  /* Photons of slot i are photons[cell_start[i]] .. photons[cell_start[i + 1] - 1]. */
  const uint *cell_start = nullptr;
  uint num_photons = 0;
  /* Number of slots minus one, the number of slots being a power of two. */
  uint table_mask = 0;
  /* One over the cell size. The cell size is twice the gather radius, so a gather visits two
   * cells per axis (photon_grid_gather_corner()). */
  float cell_size_inv = 0.0f;
  float radius_sq = 0.0f;
  /* 1 / (pi r^2): the disk kernel normalization. */
  float inv_kernel_area = 0.0f;
  /* Half thickness of the disk kernel, PHOTON_GATHER_HALF_THICKNESS * r (see photon_gather()). */
  float half_thickness = 0.0f;
  /* Multiplier on gathered light (scene setting Intensity); 1 is physically correct. */
  float intensity = 1.0f;
  /* Lowest Max Bounces of the lights that emit photons: the gather reads a photon's light only
   * for a path with more bounces (photon_gather_bounces_allow()). */
  float light_max_bounces_min = FLT_MAX;
  /* The volume photons as above, in cells of their own size, and their bounds. */
  const KernelPhoton *volume_photons = nullptr;
  const uint *volume_cell_start = nullptr;
  uint num_volume_photons = 0;
  uint volume_table_mask = 0;
  float volume_cell_size_inv = 0.0f;
  packed_float3 volume_bounds_min = make_float3(0.0f, 0.0f, 0.0f);
  packed_float3 volume_bounds_max = make_float3(0.0f, 0.0f, 0.0f);
  float radius = 0.0f;
  /* On the GPU: the surface photons as compact records, sorted by slot as `photons` would be
   * (which stays null there). */
  const KernelPhotonGPU *gpu_photons = nullptr;
  /* On the GPU: the volume photons as compact records (photon_volume_record_encode()) in Morton
   * order, and the OptiX acceleration structure over them that the beam estimate traverses
   * (photon_beam_trace() in photon_caustics.h; volume_photons and the volume grid stay null
   * there). Its primitives are
   * clusters of up to volume_cluster_size consecutive records, in chunks of volume_chunk_clusters,
   * one instance each: primitive p of instance i holds the records from
   * (i * volume_chunk_clusters + p) * volume_cluster_size on. */
  const KernelPhotonGPU *gpu_volume_photons = nullptr;
  uint64_t volume_traversable = 0;
  uint volume_cluster_size = 0;
  uint volume_chunk_clusters = 0;
  /* On the GPU: one mark per pixel of the work's render buffer (by render_pixel_index), set by
   * photon_gather_write() when a gather from this map finds light (the photon budget under Noise
   * Threshold, PathTrace::photon_pass_paths()); null: not marked, as in every pass after the first
   * adaptive interval. The CPU's are in its kernel globals (ThreadKernelGlobalsCPU). */
  uchar *caustic_pixels = nullptr;
  /* The surface gather of the CUDA photon kernels (photon_gather_cuda() in
   * kernel/device/cuda/kernel_photon.cu): a PhotonGatherMode, and the fewest records a query's
   * cells must hold for the warp to gather it together. Debug settings CYCLES_PHOTON_GATHER_MODE
   * and CYCLES_PHOTON_GATHER_COOP (PhotonCausticsGPU::use_maps()); unused on the CPU. */
  int gather_mode = 0;
  uint gather_coop_min = 32;
  /* Most records a surface gather visits (photon_gather_subset()), 0 for no limit: a query whose
   * cells hold more gathers a stratified subset of them. Set per pass on both devices
   * (PhotonCausticsPass::gather_cap()). */
  uint gather_cap = 0;
  /* Radius per Pixel (M3.T8-B, design M3.T7 §9 variant m1): a surface gather's radius is this
   * times the gather's own pixel footprint sd->dP, capped at `radius` (photon_gather_kernel()), so
   * pixels nearer than the first pass's median photon get a smaller one; the cells stay. It is
   * Detail x radius / the first pass's radius: Detail pixels on the pass schedule, with the
   * resolution divider as the pass radius has it. 0: the map's radius for every gather. The beam
   * estimate and the volume gathers keep the map's radius. */
  float footprint_radius_scale = 0.0f;
  /* Noise Threshold's probe test (M3.STF, PHOTON_NT_*): the map's weight w, its traced photon
   * paths / Photons, from the photon schedule only (a pass's budget, the navigation divider's
   * paths), never from photon values. A kept sample's photon light counts w times, divided by the
   * pixel's sum of w (photon_nt_write()). Set by the host for every map; 1 at Photons paths. */
  float nt_weight = 1.0f;
  /* Time slabs (M3.6.T3 item 7, decision D94 D; photon_time_slab_of_index()): the slab of the shutter that
   * the map's pass shares with the camera samples that gather from it, as its start and width in
   * the shutter's random number; width 0 without slabs (a camera sample then keeps its own time).
   * The same two numbers as its pass's KernelPhotonEmit. */
  float time_slab_start = 0.0f;
  float time_slab_width = 0.0f;
  /* The seed of the gather's dither far from the origin (photon_gather_dither_dist_sq(), M3.6.T3F
   * item 5): from its pass's KernelPhotonEmit::seed, so every pass dithers anew, and the CPU and
   * the GPU alike. */
  uint dither_seed = 0;
  /* Guiding (M3.7.T3, "Guiding" below): the word of each surface photon, in an array beside the
   * records, where the gathers of this map's camera samples add their credits, and the sizes the
   * words are checked against. Null for a map whose pass's emission isn't being counted (Guiding
   * off, a kept map): no credits, and no words are held. */
  const uint *guide_words = nullptr;
  uint64_t *guide_credit = nullptr;
  uint64_t *guide_share = nullptr;
  int guide_num_emitters = 0;
  int guide_num_casters = 0;
};

/* Time slabs for motion blur (M3.6.T3 item 7, decision D94 D; Light Bender (D63) on the camera's
 * side, docs/lead/stock-changes.md). Without them every photon and every camera sample draws its
 * own time in the shutter (decision D42), so a pass's map holds the caustic averaged over the
 * shutter while a camera sample sees the scene at one instant: wrong where the two must agree (a
 * receiver that moves, a camera that follows a moving caustic). With slabs, pass k's photons and
 * the camera samples that gather from its map draw their times in one slab of the shutter: the
 * random number that reads the shutter table is start + rand x width instead of rand.
 *
 * The slabs halve as the passes double: slab index 0 and 1 are the whole shutter, indices
 * 2^l .. 2^(l + 1) - 1 are the 2^l slabs of width 1 / 2^l, each once, in bit-reversed order, so
 * any number of passes covers the shutter about evenly, and exactly at powers of two. A pass's
 * slab index is its number from 0. With Noise Threshold's probe test (PHOTON_NT_*) the kept
 * passes and the probe passes each take their own sequence, by their rank among the kept passes
 * and among the probes: in one sequence the probes, every 16th index, would all fall in one
 * sixteenth of the shutter, which no kept sample would then ever see.
 *
 * The host decides per frame whether slabs are on (photon_caustics_time_slabs()) and sets each
 * pass's slab in its KernelPhotonEmit and KernelPhotonMap (PhotonCausticsPass::time_slab()), so
 * the kernels only read two floats: the photons in photon_time_sample(), the camera in
 * photon_camera_time_rand() (kernel/integrator/photon_time_slab.h). */
ccl_device_inline void photon_time_slab_of_index(const uint index,
                                                 ccl_private float *r_start,
                                                 ccl_private float *r_width)
{
  if (index < 2u) {
    *r_start = 0.0f;
    *r_width = 1.0f;
    return;
  }
  /* Level l holds the indices 2^l to 2^(l+1) - 1. Passes number 2^24 at most; the bound keeps the
   * shift in range, and the loop finite, for any index (from 2^31 on the last level's slabs
   * repeat). */
  uint l = 0;
  while (l < 30u && (2u << l) <= index) {
    l++;
  }
  const uint n = 1u << l;
  const uint j = index - n;
  uint r = 0;
  for (uint b = 0; b < l; b++) {
    r = (r << 1) | ((j >> b) & 1u);
  }
  /* Exact in float: powers of two. */
  *r_width = 1.0f / float(n);
  *r_start = float(r) / float(n);
}

/* The shutter's random number of a photon or camera sample inside a slab. */
ccl_device_inline float photon_time_slab_rand(const float start, const float width, const float rand)
{
  return fminf(start + rand * width, 0.99999994f);
}

/* Noise Threshold with caustic photons, the probe test (Light Bender (D63), M3.STF; design
 * M3.ST to M3.ST-D, docs/progress.md). One sample in PHOTON_NT_PERIOD, the one whose index from the
 * render's sample offset is PHOTON_NT_PHASE modulo the period, is a probe: it keeps no photon
 * light, and its total photon light x (RGB sum over all its gathers: surface, continued, fog
 * segments) goes to the stop test's sums, w x and w x^2, w its map's weight. Every other sample
 * keeps its photon light X weighted by w, apart from path-traced light (in the Caustics pass, or
 * PASS_PHOTON_NT_COMBINED), and adds w to the pixel's W; the read-out divides that light by W
 * (C / n + P / W, kernel/film/read.h). The stop test reads the probes pooled over 5 x 5 pixels,
 * never the photon light a pixel keeps (film_adaptive_sampling_convergence_check()). PASS_PHOTON_NT
 * holds W, then the probes' sums. Passes that keep equal weights (the Shadow Catcher Matte, the
 * volume guiding passes) take a kept sample's light x PHOTON_NT_KEPT_SCALE, as does the light
 * groups' fallback when their layout check fails. A documented limit (M3.STF-B): that is exact at
 * multiples of PHOTON_NT_PERIOD; the matte's photon light reads up to +6.7% for n <= 8, within
 * +-0.8% near 64, +-0.2% near 256. An exact form would keep a weighted matte part, read as
 * n Pm / W, at the cost of more passes. */
#define PHOTON_NT_PERIOD 16u
#define PHOTON_NT_PHASE 8u
#define PHOTON_NT_KEPT_SCALE (16.0f / 15.0f)
#define PHOTON_NT_W 0
#define PHOTON_NT_PROBE 1
#define PHOTON_NT_PROBE_SQUARE 2
/* The stop test's pool: (2 x PHOTON_NT_POOL + 1)^2 pixels, clipped at the render's bounds. */
#define PHOTON_NT_POOL 2
/* The hold (KernelIntegrator::photon_nt_hold): photon-lit pixels sample at least this many
 * samples, since the denoisers clean photon noise poorly below it (M3.ST-C). */
#define PHOTON_NT_HOLD_SAMPLES 256

/* Of a pixel's n samples, the probes. */
ccl_device_inline uint photon_nt_probe_count(const uint n)
{
  return (n + (PHOTON_NT_PERIOD - 1u - PHOTON_NT_PHASE)) / PHOTON_NT_PERIOD;
}

/* Whether a pixel's sample of index n (from the render's sample offset) is a probe. */
ccl_device_inline bool photon_nt_is_probe(const uint n)
{
  return (n % PHOTON_NT_PERIOD) == PHOTON_NT_PHASE;
}

/* The NT writers and the stop test's photon terms: inline on the GPU, out of line on the CPU,
 * whose inlining (and with /fp:fast its rounding) follows function sizes, so that renders without
 * Noise Threshold keep their bits (as ccl_photon_outline). */
#ifdef __KERNEL_GPU__
#  define ccl_photon_nt_outline ccl_device_inline
#else
#  define ccl_photon_nt_outline static ccl_never_inline
#endif

/* The records a surface gather visits when its cells hold num_records > cap of them: every
 * stride-th from `offset` in the query's record order (its cells' records in slot order), with
 * stride = ceil(num_records / cap) and offset uniform in [0, stride) from the camera path's
 * random sequence (`rand`), each weighted by stride. Every record is visited with probability
 * 1 / stride, so the gather stays unbiased; the records of a cell lie in the order the photon
 * paths stored them, so the subset is spread over the cells like the whole. Without a cap, or with
 * few records, stride 1 and offset 0: every record, as before. */
struct PhotonGatherSubset {
  uint stride;
  uint offset;
};

ccl_device_inline PhotonGatherSubset photon_gather_subset(const uint num_records,
                                                          const uint cap,
                                                          const float rand)
{
  PhotonGatherSubset subset;
  subset.stride = 1u;
  subset.offset = 0u;
  if (cap > 0u && num_records > cap) {
    subset.stride = (num_records - 1u) / cap + 1u;
    subset.offset = min(uint(rand * float(subset.stride)), subset.stride - 1u);
  }
  return subset;
}

/* The first record of a slot's range [begin, begin + len) that the subset visits, as an offset from
 * begin, `base` being the number of the query's records before that slot, `first` the query's first
 * visited record and `step` the distance between visited records (len if none). */
ccl_device_inline uint photon_gather_subset_first(const uint base,
                                                  const uint first,
                                                  const uint step,
                                                  const uint len)
{
  if (first >= base) {
    return min(first - base, len);
  }
  const uint skip = (step - (base - first) % step) % step;
  return min(skip, len);
}

/* How the CUDA photon kernels gather at surfaces (KernelPhotonMap::gather_mode). Every mode but
 * SKIP gives the same image up to float order; AUTO, WARP and THREAD give the same bits. */
enum PhotonGatherMode {
  /* The early-out by the grid's occupancy bits; Lambertian receivers deferred to the end of the
   * kernel and gathered by the warp together where a query's cells hold more than
   * gather_coop_min records, by their own thread otherwise. */
  PHOTON_GATHER_MODE_AUTO = 0,
  /* No gather (timing). */
  PHOTON_GATHER_MODE_SKIP = 1,
  /* The early-out; Lambertian receivers each summed by their own thread in record order. */
  PHOTON_GATHER_MODE_FAST = 2,
  /* As AUTO, every Lambertian query gathered by the warp. */
  PHOTON_GATHER_MODE_WARP = 3,
  /* photon_gather() for every receiver, as before M3.T4. */
  PHOTON_GATHER_MODE_LEGACY = 4,
  /* The early-out, then photon_gather() for every receiver. */
  PHOTON_GATHER_MODE_EARLY = 5,
  /* As AUTO, every Lambertian query gathered by its own thread. */
  PHOTON_GATHER_MODE_THREAD = 6,
};

/* Declares `name` as surface photon k of the map, as the gather reads it: a reference to the CPU's
 * record, or a copy of the GPU's compact one (two 16-byte loads). */
#ifdef __KERNEL_GPU__
#  define PHOTON_MAP_SURFACE_RECORD(name, map, k) \
    const KernelPhotonGPU name = (map)->gpu_photons[(k)]
#else
#  define PHOTON_MAP_SURFACE_RECORD(name, map, k) \
    const ccl_global KernelPhoton &name = (map)->photons[(k)]
#endif

/* The photon maps of one render call on the GPU, one per sample: sample s of the call gathers from
 * maps[s - first_sample], the map of its own photon pass (PhotonCausticsGPU). */
struct KernelPhotonMapsGPU {
  const KernelPhotonMap *maps = nullptr;
  uint first_sample = 0;
  uint num_maps = 0;
};

ccl_device_inline const ccl_global KernelPhotonMap *photon_gpu_map(
    const ccl_global KernelPhotonMapsGPU *maps, const uint sample)
{
  if (maps == nullptr || maps->num_maps == 0) {
    return nullptr;
  }
  /* Modulo the maps: with adaptive sampling a pixel's sample index is its own sample count
   * (film_write_sample()), which trails the call's samples once the pixel has skipped some (it had
   * converged, then was found unconverged again). Its samples in the call are still consecutive,
   * so they take different maps, as every pixel's do. */
  const int num_maps = int(maps->num_maps);
  int i = (int(sample) - int(maps->first_sample)) % num_maps;
  if (i < 0) {
    i += num_maps;
  }
  return &maps->maps[i];
}

/* The photon map of the camera path in `state`: on the CPU the pass's, in the kernel globals; on
 * the GPU that of the path's sample, from a launch parameter in OptiX's photon module
 * (kernel/device/optix/kernel_photon.cu) and a constant in the CUDA photon kernels
 * (kernel/device/cuda/kernel_photon.cu). */
#if defined(__KERNEL_OPTIX__)
#  define photon_kernel_map_of_sample(kg, sample) \
    photon_gpu_map((const ccl_global KernelPhotonMapsGPU *)kernel_params.photon_map, sample)
#elif defined(__KERNEL_CUDA_PHOTON__)
#  define photon_kernel_map_of_sample(kg, sample) photon_gpu_map(kernel_photon_maps, sample)
#else
#  define photon_kernel_map_of_sample(kg, sample) ((kg)->photon_map)
#endif
#define photon_kernel_map(kg, state) \
  photon_kernel_map_of_sample(kg, INTEGRATOR_STATE(state, path, sample))

/* The beam estimate on the GPU (photon_beam_trace()): the SBT offset of the photon beam's hit group
 * from OptiX's first hit group (PG_HIT_PHOTON_BEAM - PG_HITD, checked in device/optix). The beam's
 * instances carry it (KernelPhotonAccelInstance::sbt_offset): a ray's own SBT offset has only 4
 * bits in OptiX, so a beam ray passes 0. */
#define PHOTON_BEAM_SBT_OFFSET 24

/* An instance of the beam's instance acceleration structure, laid out as OptixInstance (checked in
 * device/optix): one chunk of the volume photons' clusters. */
struct ccl_align(16) KernelPhotonAccelInstance {
  float transform[12] = {};
  uint instance_id = 0;
  uint sbt_offset = 0;
  uint visibility_mask = 0;
  uint flags = 0;
  uint64_t traversable = 0;
  uint pad[2] = {};
};

/* The beam estimate's exactly-once check (CYCLES_PHOTON_BEAM_CHECK, PhotonCausticsGPU): segment i
 * is the camera ray P + D t for t from segments[2 i].w to segments[2 i + 1].w, with P in
 * segments[2 i] and D in segments[2 i + 1]. Segments with odd i are traced in consecutive pieces
 * [lo, hi), the last one closed, as a heterogeneous segment's walk traces its chunks: cut at even
 * steps (PHOTON_BEAM_CHECK_PIECES pieces) and at the t of up to two photons that count, so that a
 * cut falls exactly on a photon. Those are bounds[2 i] and bounds[2 i + 1] (a hash of the photon's
 * index in the high 32 bits, so a pseudo-random one wins the minimum, its t's bits in the low
 * ones; all bits set for none), which the brute-force count fills first, with bounds_pass set. */
struct KernelPhotonBeamCheck {
  const KernelPhotonMap *map = nullptr;
  const float4 *segments = nullptr;
  uint num_segments = 0;
  uint64_t *bounds = nullptr;
  int bounds_pass = 0;
};
#define PHOTON_BEAM_CHECK_PIECES 8

/* Key of photon k of batch path i in a GPU batch's output: i * PHOTON_GPU_KEY_STRIDE + k. A path
 * stores at most PHOTON_MAX_STORED_PER_PATH + PHOTON_MAX_VOLUME_STORED_PER_PATH photons, and a
 * batch has at most PHOTON_GPU_MAX_BATCH_KEY_PATHS paths, so keys fit 32 bits. */
#define PHOTON_GPU_KEY_STRIDE 128
#define PHOTON_GPU_MAX_BATCH_KEY_PATHS (1 << 25)
static_assert(PHOTON_MAX_STORED_PER_PATH + PHOTON_MAX_VOLUME_STORED_PER_PATH <=
                  PHOTON_GPU_KEY_STRIDE,
              "a path's photons need distinct keys");

enum PhotonGPUCounter {
  /* Photons the batch stored, those beyond the output's capacity included. */
  PHOTON_GPU_COUNTER_STORED = 0,
  /* Paths that ended with light left to store at the per-path limit. */
  PHOTON_GPU_COUNTER_CAPPED = 1,
  /* Shader evaluations that missed the image cache. */
  PHOTON_GPU_COUNTER_CACHE_MISS = 2,
  /* The most photons one path of the batch stored. */
  PHOTON_GPU_COUNTER_PATH_MAX = 3,
  PHOTON_GPU_COUNTER_NUM = 8,
};

/* Where the photon paths of one GPU batch store (photon_gpu_store()): each photon goes to the next
 * free entry of `photons`, with its key (PHOTON_GPU_KEY_STRIDE) in `keys`, in whatever order the
 * threads run. The host then sorts them by key into path order
 * (integrator/photon_caustics_gpu.cpp), so the photon map doesn't depend on thread timing. Batch
 * path i is photon path path_offset + i. */
struct KernelPhotonEmit;
struct KernelPhotonGuideTable;

struct KernelPhotonBatch {
  KernelPhotonGPU *photons = nullptr;
  uint *keys = nullptr;
  uint *counters = nullptr;
  uint capacity = 0;
  uint path_offset = 0;
  /* If set, batch path i writes how many photons it stored to path_counts[i]: their exclusive scan
   * places each path's photons in path order without a sort (photon_path_scatter: passes traced
   * without host round trips, PhotonCausticsGPU::flush_group()). */
  uint *path_counts = nullptr;
  /* If set, the batch traces several passes of paths_per_pass paths each, batch path i being path
   * path_offset + i % paths_per_pass of the pass emits[i / paths_per_pass]; otherwise one pass, the
   * photon_emit launch parameter's. */
  const KernelPhotonEmit *emits = nullptr;
  uint paths_per_pass = 0;
  /* The sorted megakernel (M3.6.T3 item 5), both below.
   * A key launch (sort_keys set): each thread samples its path's emission, writes the path's sort
   * key to sort_keys[batch path] and ends (photon_gpu_sort_key_store()). sort_layout forces one
   * key layout for every emitter (PhotonSortLayout; a debug setting), 0 chooses per emitter. */
  uint sort_layout = 0;
  /* An area lamp whose tan(spread / 2) is under this takes the position key
   * (photon_sort_emitter_layout()); set by the host for a key launch. */
  float sort_narrow_tan = 0.0f;
  uint *sort_keys = nullptr;
  /* A trace launch with an order (perm set): thread i traces batch path
   * (i & ~(PHOTON_GPU_SORT_CHUNK - 1)) + perm[i], the paths of each chunk of
   * PHOTON_GPU_SORT_CHUNK threads in the order of their keys, so that a warp's paths start alike
   * and end together. The photons are keyed by their batch path (photon_gpu_store_record()): the
   * batch's output in path order, and so the map, is the same with any order. */
  const uint *perm = nullptr;
  /* Guiding (M3.7.T3): if set, batch path i writes its word to guide_words[i]
   * (photon_guide_gpu_word_store(); PHOTON_GUIDE_NONE where it has none), from which the host's
   * kernels count the emitted paths and give each stored photon its word. Null: the pass isn't
   * counted. */
  uint *guide_words = nullptr;
  /* M3.13.T3-D: only the split modules read the additional launch parameters. */
  struct KernelPhotonSplit *split = nullptr;
};

/* The paths of a batch are ordered in chunks of this many (KernelPhotonBatch::perm): the sort's
 * scratch memory is a chunk's, whatever the batch's size, and a chunk of a million paths is what
 * the order was measured on (M3.6.T2). */
#define PHOTON_GPU_SORT_CHUNK (1 << 20)

/* Layouts of a path's sort key below its emitter's two bits (photon_sort_key()). q is the point
 * of the path's first ray nearest the scene bounds' centre, in the bounds' cube; the direction is
 * on the octahedral map. */
enum PhotonSortLayout {
  /* Direction 2 x 8 bits, then q 3 x 4 bits: emitters that send light widely from an area. */
  PHOTON_SORT_DIRECTION = 1,
  /* q 3 x 10 bits: emitters whose rays through one point of the scene come from almost one
   * direction (a sun, the world, a lamp with a narrow spread), where q names the ray. */
  PHOTON_SORT_POSITION = 2,
  /* Direction 2 x 6 bits, then q 3 x 6 bits (a debug setting only). */
  PHOTON_SORT_BALANCED = 3,
};

/* KernelShader::photon_flags. */
enum PhotonShaderFlag {
  /* Surfaces with this shader are photon casters (material Cast Photon Caustics). */
  PHOTON_SHADER_CASTER = (1 << 0),
  /* The shader's volume can scatter (Shader::has_volume_scatter). */
  PHOTON_SHADER_VOLUME_SCATTER = (1 << 1),
};

/* Half thickness of the gather kernel as a fraction of its radius. Photons farther than this from
 * the receiver's tangent plane, beyond what the surface's curvature explains, lie on another
 * surface: e.g. the other side of a closed thin shell (Solidify). Shells thinner than this can't
 * be separated: 1.25 mm at the default first radius of 2 cm, and less as the radius shrinks. */
#define PHOTON_GATHER_HALF_THICKNESS 0.0625f

/* Most caster bounding spheres photons aim at. More caster objects are merged into this many
 * spheres (photon_caustics_scene_update()). */
#define PHOTON_MAX_CASTERS 64

/* Bounding sphere of a photon caster: an object that is ticked, or that uses a ticked material. */
struct KernelPhotonCaster {
  packed_float3 center;
  float radius;
};

/* A mesh emitter: an object whose emissive triangles emit photons (photon_emit_mesh_light()). */
struct KernelPhotonMeshEmitter {
  int object;
  /* Its emissive triangles are KernelPhotonEmit::mesh_prims[prim_offset .. prim_offset +
   * num_prims - 1], and triangle i is picked with probability mesh_cdf[cdf_offset + i + 1] -
   * mesh_cdf[cdf_offset + i]: num_prims + 1 entries from 0 to 1. */
  int prim_offset;
  int cdf_offset;
  int num_prims;
};

/* The visibility that volume shaders are evaluated with for photons (the Light Path node in a
 * volume shader sees a bounce ray). */
#define PHOTON_VOLUME_VISIBILITY \
  (PATH_RAY_VISIBILITY_DIFFUSE | PATH_RAY_VISIBILITY_GLOSSY | PATH_RAY_VISIBILITY_TRANSMIT | \
   PATH_RAY_VISIBILITY_VOLUME_SCATTER)

/* The GPU photon trace's table of homogeneous volumes: per volume stack entry (object, shader), its
 * coefficients as an evaluation of that entry alone gives them, evaluated once per pass before the
 * trace (photon_volume_coeffs in kernel/device/cuda/kernel_photon.cu) at the slot that the host's
 * open-addressing key table gives it (KernelPhotonEmit::volume_keys, photon_volume_coeff_find() in
 * photon_trace.h). Valid only for volumes whose coefficients can't depend on the ray or the photon:
 * homogeneous, no Light Path node, no object motion. */
#define PHOTON_VOLUME_COEFF_PHASES 4
enum PhotonVolumeCoeffFlag {
  PHOTON_VOLUME_COEFF_VALID = (1 << 0),
  PHOTON_VOLUME_COEFF_EXTINCTION = (1 << 1),
  PHOTON_VOLUME_COEFF_SCATTER = (1 << 2),
  /* More phase functions than the entry holds: a scatter evaluates the volumes. */
  PHOTON_VOLUME_COEFF_MANY_PHASES = (1 << 3),
};
struct KernelPhotonVolumeCoeff {
  uint flags;
  int num_closure;
  int num_phases;
  float sigma_t[3];
  float sigma_s[3];
  ShaderVolumeClosure phases[PHOTON_VOLUME_COEFF_PHASES];
};

/* M3.13.T1: a camera pixel at the surface, independent of photon count and gather radius.
 * A zero fallback leaves the old zero-width shading alone. */
struct KernelPhotonFootprint {
  packed_float3 origin = make_float3(0.0f);
  float width = 0.0f;
  float angle = 0.0f;
  float fallback = 0.0f;
};

/* What the photon tracing kernel needs to emit the photons of one pass. */
struct KernelPhotonEmit {
  /* Emitters, chosen with probability mostly proportional to an estimate of their power: a light
   * (its index in the kernel's light array), or mesh emitter i as ~i. */
  const int *light_ids = nullptr;
  /* num_lights + 1 entries, from 0 to 1. */
  const float *light_cdf = nullptr;
  /* Caster aiming (photon_aim_sample()), num_lights entries: a photon of that light aims at the
   * casters' bounding spheres with this probability and otherwise samples its light as without
   * casters. Zero for a light that can't reach any caster, and for every light if there are no
   * casters: such a light emits as without aiming, and draws no random number for it. */
  const float *light_aim_probability = nullptr;
  /* num_lights entries: whether the emitter may lie inside a volume object (its bounds overlap
   * one's), so that its photons find their volume stack by tracing (photon_volume_stack_init()).
   * Zero for distant emitters. */
  const int *light_volume_init = nullptr;
  int num_lights = 0;
  /* The world: which of the emitters it is, or -1 if it emits no photons, and its background
   * light in the kernel's light array, or LAMP_NONE if light sampling doesn't serve it
   * (photon_emit_world()). */
  int world_emitter = -1;
  int world_light = LAMP_NONE;
  /* Mesh emitters, their triangles (indices into the kernel's triangle arrays) and the CDFs the
   * triangles are picked with. */
  const KernelPhotonMeshEmitter *mesh_emitters = nullptr;
  const int *mesh_prims = nullptr;
  const float *mesh_cdf = nullptr;
  /* Pass number, starting at 1. */
  uint pass = 0;
  /* Time slabs (M3.6.T3 item 7, photon_time_slab_of_index()): the pass's slab of the shutter, as in its
   * KernelPhotonMap; width 0 without slabs (photon_time_sample()). */
  float time_slab_start = 0.0f;
  float time_slab_width = 0.0f;
  /* Seed for the random numbers of this pass. */
  uint seed = 0;
  /* 1 / number of photon paths emitted in this pass. */
  float inv_num_paths = 0.0f;
  /* Bounding sphere of the geometry photons can hit. Photons from a sun start on a disk of this
   * radius (photon_emit_sun_light()). */
  packed_float3 bounds_center = make_float3(0.0f, 0.0f, 0.0f);
  float bounds_radius = 0.0f;
  /* Bounding spheres of the casters, which photons aim at. */
  int num_casters = 0;
  /* Casters: Selected. A photon is stored only after it has left a caster surface by a glossy,
   * transmission or transparent bounce, and only on objects that receive
   * (integrator_photon_trace()). */
  int casters_selected = 0;
  /* The caustics cut can keep a closure that camera paths sample as glossy (SVM hair closures, or
   * Open Shading Language): only then does a photon need the throughput of camera paths that
   * arrive by a glossy or transmission ray, throughput_uncut in integrator_photon_trace(). */
  int cut_keeps_glossy = 0;
  /* Volume Caustics: the probability with which a volume photon is stored, its power divided by
   * it, so that the volume photons of a pass stay within a budget
   * (PhotonCausticsPass::update_volume_budget()). One draws no random number. */
  float volume_store_probability = 1.0f;
  /* Photon Russian roulette (photon_russian_roulette()): the throughput from which a path always
   * goes on, at a surface and at a volume scatter. One is the rule before M3.5.T0F: survival equals
   * throughput. */
  float roulette_ref = 1.0f;
  float roulette_ref_volume = 1.0f;
  /* The homogeneous volumes' coefficient table (KernelPhotonVolumeCoeff): num_volume_slots slots (a
   * power of two, or 0), each with its key (object, shader index; shader -1: empty). Read on the GPU
   * only: the CPU's segments evaluate their volumes. */
  const int2 *volume_keys = nullptr;
  const KernelPhotonVolumeCoeff *volume_coeffs = nullptr;
  uint num_volume_slots = 0;
  /* Guiding (M3.7.T3, below): the number of emitters whose paths are counted and carry a word (0:
   * Guiding is off for this pass, and nothing below is read), per light of the pass its number
   * among them (-1: not guided, it emits as without Guiding), the share of the aimed photons that
   * sample the tables, the share of the paths that is traced (the cost term), per guided emitter
   * whether its tables are trained, per table (emitter * num_casters + caster) its caster's weight
   * among the emitter's and the table, and the counters of the paths emitted per table cell. */
  int guide_num_emitters = 0;
  const int *guide_slot = nullptr;
  float guide_beta = 0.0f;
  float guide_keep = 1.0f;
  const int *guide_trained = nullptr;
  const float *guide_weight = nullptr;
  const KernelPhotonGuideTable *guide_tables = nullptr;
  uint *guide_emitted = nullptr;
  KernelPhotonCaster casters[PHOTON_MAX_CASTERS];
  KernelPhotonFootprint footprint;
};

/* -------------------------------------------------------------------- */
/* Guiding (M3.7.T3, decision D101).
 *
 * Photon emission learns where its photons are seen. Every emitter has one table per caster over
 * the unit square that the caster's aim domain is sampled from (the aim cone of a point of the
 * light, the aim box of a narrow-spread area light, a sun's caster disk), a weight per caster, an
 * aim share and a pick probability. Of the aimed photons, guide_beta sample a caster by its weight
 * and a cell of its table, the rest aim as without tables; the density is the mixture's, read from
 * the same float tables the sampling walks, so it is exact and the estimate stays unbiased
 * whatever the tables hold.
 *
 * Training. A stored photon carries a word: its emitter, the caster and cell of the aim domain its
 * path left through, and the aimed part's share of its path's density. Each gather picks one of
 * its photons with probability x_i / S (x_i what photon i adds to the camera sample, S their sum)
 * and credits S x_i to that photon's cell: the expectation is the cell's sum of x_i^2, the second
 * moment the tables are built from (PhotonCausticsPass::guide_update()). All counters are
 * integers (paths emitted per cell; the credits as fixed-point sums, photon_guide_sum_quantize()),
 * so what is learned doesn't depend on the order of the threads. The words lie in an array beside
 * the records (KernelPhotonMap::guide_words) that exists only for a counted pass: with Guiding off
 * the records and their memory are as they were.
 *
 * At most PHOTON_GUIDE_MAX_TABLES tables: where the emitters times the casters are more, the
 * emitters with the most light are guided and the others emit as without Guiding
 * (PhotonCausticsPass::guide_begin_pass()).
 *
 * An untrained emitter (the first passes of a render) samples with the unguided code itself and
 * only derives its word: those passes are the render without Guiding, value for value. */

#define PHOTON_GUIDE_RES 32
#define PHOTON_GUIDE_CELLS (PHOTON_GUIDE_RES * PHOTON_GUIDE_RES)
/* The word's emitter and caster fields are 6 bits each. */
#define PHOTON_GUIDE_MAX_EMITTERS 63
#define PHOTON_GUIDE_MAX_TABLES 256
/* The aimed part's share of a path's density, in the word: bin 0 is a path outside every aim
 * domain. */
#define PHOTON_GUIDE_RHO_BINS 32
/* A credit sum: PHOTON_GUIDE_SUMS integers, one per PHOTON_GUIDE_SUM_OCTAVES octaves of the
 * credited value from 2^PHOTON_GUIDE_SUM_LOW up. */
#define PHOTON_GUIDE_SUMS 8
#define PHOTON_GUIDE_SUM_OCTAVES 16
#define PHOTON_GUIDE_SUM_LOW (-64)
/* The aim share's sums, per emitter and rho bin: a credit sum, then the number of credits. */
#define PHOTON_GUIDE_SHARE_STRIDE (PHOTON_GUIDE_SUMS + 1)
/* The word of a photon whose path isn't counted. */
#define PHOTON_GUIDE_NONE 0xFFFFFFFFu
/* The path left inside an aim domain: the word's caster and cell are set. */
#define PHOTON_GUIDE_INSIDE (1u << 22)

struct KernelPhotonGuideTable {
  /* Cell probability times the number of cells: the density against a uniform point. */
  float density[PHOTON_GUIDE_CELLS];
  float cdf_row[PHOTON_GUIDE_RES + 1];
  float cdf_col[PHOTON_GUIDE_RES][PHOTON_GUIDE_RES + 1];
};

ccl_device_inline int photon_guide_cell(const float2 uv)
{
  const int ix = clamp(int(uv.x * float(PHOTON_GUIDE_RES)), 0, PHOTON_GUIDE_RES - 1);
  const int iy = clamp(int(uv.y * float(PHOTON_GUIDE_RES)), 0, PHOTON_GUIDE_RES - 1);
  return iy * PHOTON_GUIDE_RES + ix;
}

/* Warp a uniform point of the unit square by the table; returns its cell. */
ccl_device_inline int photon_guide_table_sample(const ccl_global KernelPhotonGuideTable *table,
                                                ccl_private float2 *rand)
{
  int row = 0;
  while (row < PHOTON_GUIDE_RES - 1 && rand->y >= table->cdf_row[row + 1]) {
    row++;
  }
  const float r0 = table->cdf_row[row];
  const float r1 = table->cdf_row[row + 1];
  const float fy = (r1 > r0) ? clamp((rand->y - r0) / (r1 - r0), 0.0f, 1.0f) : 0.5f;
  const ccl_global float *cdf = table->cdf_col[row];
  int col = 0;
  while (col < PHOTON_GUIDE_RES - 1 && rand->x >= cdf[col + 1]) {
    col++;
  }
  const float c0 = cdf[col];
  const float c1 = cdf[col + 1];
  const float fx = (c1 > c0) ? clamp((rand->x - c0) / (c1 - c0), 0.0f, 1.0f) : 0.5f;
  rand->x = min((float(col) + fx) / float(PHOTON_GUIDE_RES), 0.99999994f);
  rand->y = min((float(row) + fy) / float(PHOTON_GUIDE_RES), 0.99999994f);
  return row * PHOTON_GUIDE_RES + col;
}

/* The word of a path of `emitter` that left outside every aim domain. */
ccl_device_inline uint photon_guide_word_outside(const int emitter)
{
  return uint(emitter) << 16;
}

/* The word of a path that left inside caster `caster`'s aim domain, in cell `cell` of its table;
 * rho is the aimed part's share of the path's density. */
ccl_device_inline uint photon_guide_word(const int emitter,
                                         const int caster,
                                         const int cell,
                                         const float rho)
{
  const uint rho_q = 1u + uint(clamp(int(rho * float(PHOTON_GUIDE_RHO_BINS - 1)),
                                     0,
                                     PHOTON_GUIDE_RHO_BINS - 2));
  return PHOTON_GUIDE_INSIDE | (rho_q << 23) | (uint(emitter) << 16) | (uint(caster) << 10) |
         uint(cell);
}

ccl_device_inline uint photon_guide_word_emitter(const uint word)
{
  return (word >> 16) & 63u;
}

ccl_device_inline uint photon_guide_word_caster(const uint word)
{
  return (word >> 10) & 63u;
}

ccl_device_inline uint photon_guide_word_cell(const uint word)
{
  return word & 1023u;
}

ccl_device_inline uint photon_guide_word_rho(const uint word)
{
  return (word >> 23) & 31u;
}

/* M3.13.T3-D run 2d: a split family's records (PathTraceWorkCPU::trace_photons_split()). The
 * parent's records after its event carry 1 / N of the power and log2 N in the word's top four
 * bits, which photon_guide_word() leaves zero; they credit N^2 times their value
 * (photon_guide_credit_add()). The children's records carry PHOTON_GUIDE_NONE. A credit estimates
 * the sum of x_i^2, so Guiding learns from the family, in expectation, what it learns from the
 * parent unsplit. */
#define PHOTON_GUIDE_SPLIT_SHIFT 28

ccl_device_inline uint photon_guide_word_split(const uint word)
{
  return word >> PHOTON_GUIDE_SPLIT_SHIFT;
}

/* A credited value as fixed point: which of the PHOTON_GUIDE_SUMS sums it adds to, and the
 * integer it adds, 15 to 31 bits in that sum's unit (2^(PHOTON_GUIDE_SUM_LOW +
 * PHOTON_GUIDE_SUM_OCTAVES * sum - 15)). False for a value that adds nothing (zero, not finite,
 * below 2^PHOTON_GUIDE_SUM_LOW). A sum holds 2^33 such adds. */
ccl_device_inline bool photon_guide_sum_quantize(const float value,
                                                 ccl_private int *sum,
                                                 ccl_private uint *add)
{
  if (!(value > 0.0f) || !(value < FLT_MAX)) {
    return false;
  }
  int exponent;
  frexpf(value, &exponent);
  const int octave = exponent - 1 - PHOTON_GUIDE_SUM_LOW;
  if (octave < 0) {
    return false;
  }
  const int s = min(octave / PHOTON_GUIDE_SUM_OCTAVES, PHOTON_GUIDE_SUMS - 1);
  *sum = s;
  *add = uint(min(ldexpf(value, 15 - PHOTON_GUIDE_SUM_LOW - PHOTON_GUIDE_SUM_OCTAVES * s),
                  2147483520.0f));
  return true;
}

/* Area of an area light. Its invarea is 1 / area only with Normalize on (and for portals); with
 * Normalize off it is +-1, so photon emission takes the area from the light's size. */
ccl_device_inline float photon_area_light_area(const ccl_global KernelAreaLight *light)
{
  const float area = light->len_u * light->len_v;
  /* Negative invarea indicates an ellipse (area_light_is_ellipse()). */
  return (light->invarea < 0.0f) ? area * M_PI_4_F : area;
}

/* Cell coordinates are clamped to +-2^30, so far away positions or tiny radii can't overflow the
 * float to int conversion (or the +1 of a gather). Far away cells then share the boundary cell,
 * which only makes it more crowded: the gather still checks the distance of every photon. */
#define PHOTON_GRID_MAX_CELL 1073741824.0f

ccl_device_inline int photon_grid_coord(const float x)
{
  /* Positions are finite: photons with a non-finite position are never stored. No NaN handling is
   * promised here: with fast math (/fp:fast) the compiler may assume there are none. */
  return int(fminf(fmaxf(floorf(x), -PHOTON_GRID_MAX_CELL), PHOTON_GRID_MAX_CELL));
}

/* Cell containing P. */
ccl_device_inline int3 photon_grid_cell(const float3 P, const float cell_size_inv)
{
  return make_int3(photon_grid_coord(P.x * cell_size_inv),
                   photon_grid_coord(P.y * cell_size_inv),
                   photon_grid_coord(P.z * cell_size_inv));
}

/* Lowest corner of the 2x2x2 block of cells that a gather around P visits. The cell size is twice
 * the gather radius, so along each axis the disk [P - r, P + r] is [p - 1/2, p + 1/2] in cell
 * units and covers exactly the cells floor(p - 1/2) and floor(p - 1/2) + 1. Computing the corner
 * from P * cell_size_inv, the same product as photon_grid_cell(), means rounding can never make a
 * gather need a third cell, as long as p - 1/2 is exact, i.e. |P| * cell_size_inv < 2^23. Beyond
 * that (2^24 radii from the origin, 335 km at r = 2 cm) a photon at the edge of the disk can be
 * missed. */
ccl_device_inline int3 photon_grid_gather_corner(const float3 P, const float cell_size_inv)
{
  return make_int3(photon_grid_coord(P.x * cell_size_inv - 0.5f),
                   photon_grid_coord(P.y * cell_size_inv - 0.5f),
                   photon_grid_coord(P.z * cell_size_inv - 0.5f));
}

ccl_device_inline uint photon_grid_slot(const int3 cell, const uint table_mask)
{
  return hash_uint3(uint(cell.x), uint(cell.y), uint(cell.z)) & table_mask;
}

/* Occupancy bits of a GPU grid: bit 31 of cell_start[photon_grid_slot(B)] is set for every block B
 * of 8^3 cells that holds a surface photon (photon_grid_occupancy in
 * kernel/device/cuda/kernel_photon.cu). The starts themselves stay below 2^31 (photon counts up to
 * 2^30), so a reader masks them with PHOTON_GRID_START_MASK; the CPU's grid has no bits. A gather
 * whose cells lie in unmarked blocks finds nothing: every photon within its radius lies in one of
 * its cells (photon_grid_gather_corner()). */
#define PHOTON_GRID_OCCUPIED 0x80000000u
#define PHOTON_GRID_START_MASK 0x7fffffffu
#define PHOTON_GRID_BLOCK_SHIFT 3

ccl_device_inline int3 photon_grid_block(const int3 cell)
{
  /* Arithmetic shifts: floor division, also for negative cells. */
  return make_int3(cell.x >> PHOTON_GRID_BLOCK_SHIFT,
                   cell.y >> PHOTON_GRID_BLOCK_SHIFT,
                   cell.z >> PHOTON_GRID_BLOCK_SHIFT);
}

CCL_NAMESPACE_END
