/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include <superdex_lab/reset_sampler.h>

#include <superdex_robotics/domain_randomization/derive.h>
#include <superdex_robotics/domain_randomization/random.h>
#include <superdex_robotics/scene/bot_task.h>

#include <array>
#include <cmath>

namespace superdex::lab {
namespace {

/* The extrinsic XYZ rotation of (roll, pitch, yaw) as [x, y, z, w]: roll about +X, pitch about
   +Y, yaw about +Z. */
std::array<double, 4> EulerQuat(double roll, double pitch, double yaw) {
  double const cr = std::cos(roll / 2.0);
  double const sr = std::sin(roll / 2.0);
  double const cp = std::cos(pitch / 2.0);
  double const sp = std::sin(pitch / 2.0);
  double const cy = std::cos(yaw / 2.0);
  double const sy = std::sin(yaw / 2.0);
  return {
      cy * cp * sr - sy * sp * cr,
      cy * sp * cr + sy * cp * sr,
      sy * cp * cr - cy * sp * sr,
      cy * cp * cr + sy * sp * sr};
}

} // namespace

uint64_t EpisodeSeed(uint64_t seed, int64_t episode) {
  return robotics::Derive(seed, "episode", static_cast<uint64_t>(episode));
}

bool SampleResetValues(
    uint64_t episodeSeed,
    mochi::Span<PoseDraw const> draws,
    std::unordered_map<std::string, PoseClass> const& classes,
    mochi::DynamicArray<robotics::DREpisodeEntry>& values,
    std::string& error) {
  values.clear();
  for (PoseDraw const& draw : draws) {
    auto const found = classes.find(draw.poseClass);
    if (found == classes.end()) {
      error = draw.object + " draws from pose class '" + draw.poseClass + "', which is not defined";
      return false;
    }
    PoseClass const& c = found->second;
    mochi::DynamicString const key = robotics::SpawnPoseDRKey(draw.object, draw.poseClass);
    uint64_t state = robotics::Derive(episodeSeed, std::string_view{key.c_str(), key.size()});
    double const x = robotics::Uniform(state, c.posX[0], c.posX[1]);
    double const y = robotics::Uniform(state, c.posY[0], c.posY[1]);
    double const z = robotics::Uniform(state, c.posZ[0], c.posZ[1]);
    std::array<double, 4> rotation{};
    if (c.uniformRotation) {
      rotation = robotics::UniformQuat(state);
    } else {
      double const yaw = robotics::Uniform(state, c.yaw[0], c.yaw[1]);
      double const roll = robotics::Uniform(state, c.roll[0], c.roll[1]);
      double const pitch = robotics::Uniform(state, c.pitch[0], c.pitch[1]);
      rotation = EulerQuat(roll, pitch, yaw);
    }
    robotics::DREpisodeEntry entry;
    entry.key = key;
    entry.scalar = false;
    for (double const v : {x, y, z, rotation[0], rotation[1], rotation[2], rotation[3]}) {
      entry.value.push_back(static_cast<mochi::real>(v));
    }
    values.push_back(std::move(entry));
  }
  return true;
}

} // namespace superdex::lab
