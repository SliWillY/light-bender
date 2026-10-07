/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include "kernel/integrator/photon_caustics_types.h"

#include "util/vector.h"

CCL_NAMESPACE_BEGIN

class DeviceScene;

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

  bool modified(const PhotonCausticsParams &other) const
  {
    return !(use == other.use && num_photons == other.num_photons && radius == other.radius &&
             alpha == other.alpha);
  }
};

/* Host side of one photon pass: which lights emit, and the hash grid over the stored photons. */
class PhotonCausticsPass {
 public:
  /* Choose the emitting lights and their probabilities from the scene's lights. */
  void update_lights(const DeviceScene *device_scene);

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

  int num_lights() const
  {
    return int(light_ids_.size());
  }

 private:
  vector<int> light_ids_;
  vector<float> light_cdf_;

  vector<KernelPhoton> photons_;
  vector<uint> cell_start_;
  KernelPhotonMap kernel_map_;
};

CCL_NAMESPACE_END
