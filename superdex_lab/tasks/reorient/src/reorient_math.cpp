/*
 * Portions Copyright (c) Meta Platforms, Inc. and affiliates.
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

// GoalTracker is adapted from the reorientation command's _update_command in wuji-mjlab
// (https://github.com/wuji-technology/wuji-mjlab, release v2026.9.27,
// src/wuji_mjlab/tasks/reorient/mdp/commands.py), licensed under the Apache License, Version 2.0
// (http://www.apache.org/licenses/LICENSE-2.0).
// Copyright 2026 Wuji Technology Co., Ltd.
// Modified by Meta Platforms, Inc. and affiliates. wuji-mjlab's NOTICE is in
// superdex_lab/thirdparty_licenses/wuji-mjlab/NOTICE.

#include "reorient_math.h"

#include <superdex_robotics/domain_randomization/random.h>

#include <mochi_core/utils/quaternion_utils.h>

#include <algorithm>
#include <array>
#include <cmath>

namespace superdex::lab::reorient {

mochi::Quaternion UniformRotation(uint64_t& state) {
  std::array<double, 4> const q = robotics::UniformQuat(state);
  auto const r = [](double v) { return static_cast<mochi::real>(v); };
  return mochi::Quaternion(r(q[0]), r(q[1]), r(q[2]), r(q[3]));
}

double RotationAngle(mochi::Quaternion const& a, mochi::Quaternion const& b) {
  double const dot = std::abs(
      static_cast<double>(a.data[0]) * b.data[0] + static_cast<double>(a.data[1]) * b.data[1] +
      static_cast<double>(a.data[2]) * b.data[2] + static_cast<double>(a.data[3]) * b.data[3]);
  return 2.0 * std::acos(std::min(dot, 1.0));
}

mochi::Matrix3x3r AxisAngleMatrix(mochi::Real3 const& axis, double angle) {
  auto const s = static_cast<mochi::real>(std::sin(0.5 * angle));
  return mochi::ToMatrix3x3(
      mochi::Quaternion(
          s * axis[0], s * axis[1], s * axis[2], static_cast<mochi::real>(std::cos(0.5 * angle))));
}

GoalTracker::GoalTracker(double threshold, int holdSteps, int switchDelay)
    : _threshold{threshold}, _holdSteps{holdSteps}, _switchDelay{switchDelay} {}

void GoalTracker::Reset() {
  *this = GoalTracker{_threshold, _holdSteps, _switchDelay};
}

bool GoalTracker::Update(double error) {
  ++_goalTimer;
  _within = error < _threshold;
  if (!_inWindow) {
    _holdCounter = _within ? _holdCounter + 1 : 0;
  }
  bool const succeeded = !_inWindow && _holdCounter >= _holdSteps;
  if (succeeded) {
    _inWindow = true;
    _windowTimer = 0;
    _holdCounter = 0;
    ++_reachCount;
  }
  if (_inWindow) {
    ++_windowTimer;
    _rewardHoldCounter += _within ? 1 : 0;
  }
  if (succeeded) {
    _rewardHoldCounter = 0;
  }
  _rewardWindowTimer = _windowTimer;
  _rewardHoldCounterSnapshot = _rewardHoldCounter;
  bool const switchGoal = _inWindow && _windowTimer >= _switchDelay;
  if (switchGoal) {
    _inWindow = false;
    _windowTimer = 0;
    _holdCounter = 0;
    _goalTimer = 0;
    _rewardHoldCounter = 0;
  }
  return switchGoal;
}

} // namespace superdex::lab::reorient
