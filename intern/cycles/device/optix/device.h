/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include "util/unique_ptr.h"
#include "util/vector.h"

CCL_NAMESPACE_BEGIN

class Device;
class DeviceInfo;
class Profiler;
class Stats;

bool device_optix_init(bool *r_meets_driver_requirement = nullptr);

unique_ptr<Device> device_optix_create(const DeviceInfo &info,
                                       Stats &stats,
                                       Profiler &profiler,
                                       bool headless);

/** Generate proper OptiX DeviceInfo based on an existing CUDA DeviceInfo for the same device.
 * Does not require usage of the OptiX API, only CUDA API. */
void device_optix_info(const vector<DeviceInfo> &cuda_devices, vector<DeviceInfo> &devices);

/* Light Bender: photon caustics. */
/* Whether the caustic photon pass can render on this OptiX device: the build has the GPU photon
 * code, and the card and the build have its kernels. What the render itself asks
 * (Device::has_photon_caustics_kernels()), for the UI. */
bool device_optix_photon_caustics_available(const DeviceInfo &info);

CCL_NAMESPACE_END
