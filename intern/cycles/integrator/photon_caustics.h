/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include "kernel/integrator/photon_caustics_types.h"

#include "util/vector.h"

CCL_NAMESPACE_BEGIN

class DeviceScene;
class Scene;

/* Which surfaces make photon caustics (scene setting Casters). */
enum PhotonCausticsCasters {
  /* Every surface. If any surface is ticked as a caster (Cast Photon Caustics on its material or
   * object), most photons aim at the casters' bounds. */
  PHOTON_CAUSTICS_CASTERS_ALL = 0,
  /* Only the ticked casters, from the ticked lights, on the objects that receive. */
  PHOTON_CAUSTICS_CASTERS_SELECTED = 1,

  PHOTON_CAUSTICS_CASTERS_NUM,
};

/* Settings of the caustic photon pass. */
struct PhotonCausticsParams {
  bool use = false;
  /* Photon paths emitted per sample pass. */
  int num_photons = 100000;
  /* Gather radius of the first pass. */
  float radius = 0.02f;
  /* Radius schedule r_k^2 = r_1^2 * k^(alpha - 1) (probabilistic progressive photon mapping,
   * Knaus and Zwicker 2011), which makes the estimate consistent. */
  float alpha = 2.0f / 3.0f;
  /* Casters: Selected. */
  bool casters_selected = false;
  /* Multiplier on photon light. 1 is physically correct. */
  float intensity = 1.0f;
  /* Bounding sphere of the geometry photons can hit (photon_caustics_scene_bounds()), for the
   * photons of sun lights. */
  float3 bounds_center = zero_float3();
  float bounds_radius = 0.0f;
};

/* Set params.bounds_center and bounds_radius from the scene's objects that photons can hit, or to
 * zero if the scene has no sun light. Call after the scene's device update. */
void photon_caustics_scene_bounds(const Scene *scene, PhotonCausticsParams &params);

/* Host side of one photon pass: which lights emit, and the hash grid over the stored photons. */
class PhotonCausticsPass {
 public:
  /* Choose the emitting lights and their probabilities from the scene's lights. */
  void update_lights(const DeviceScene *device_scene, const PhotonCausticsParams &params);

  /* Emission parameters of pass `pass` (starting at 1). The random numbers are seeded by the
   * sample index and the scene's seed (KernelIntegrator::seed), so a different seed or animated
   * seed gives independent photon maps. */
  KernelPhotonEmit emit_params(int pass, int sample, uint scene_seed, int num_paths) const;

  /* Radius of pass `pass`. */
  static float pass_radius(const PhotonCausticsParams &params, int pass);

  /* Take the photons of this pass and build the grid for gather radius `radius`. */
  void build(vector<KernelPhoton> &photons, float radius);

  const KernelPhotonMap *kernel_map() const
  {
    return &kernel_map_;
  }

 private:
  vector<int> light_ids_;
  vector<float> light_cdf_;
  float3 bounds_center_ = zero_float3();
  float bounds_radius_ = 0.0f;

  vector<KernelPhoton> photons_;
  vector<uint> cell_start_;
  KernelPhotonMap kernel_map_;
};

CCL_NAMESPACE_END
