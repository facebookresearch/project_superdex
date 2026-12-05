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

#pragma once

#include <mochi_core/utils/nd_array.h>
#include <mochi_core/utils/quaternion.h>

#include <cstdint>

/// The math of the reorient components, ported from SuperDex Lab's reorient `mdp.py`,
/// `goal_tracker.py` and `wuji_reorient_env.py` (in double precision, as their numpy is).
namespace superdex::lab::reorient {

/// A uniform rotation from three uniform draws of `state` (UniformQuat).
[[nodiscard]] mochi::Quaternion UniformRotation(uint64_t& state);
/// The angle between two unit rotations [rad], in [0, pi].
[[nodiscard]] double RotationAngle(mochi::Quaternion const& a, mochi::Quaternion const& b);
/// The rotation by `angle` [rad] about the unit `axis`.
[[nodiscard]] mochi::Matrix3x3r AxisAngleMatrix(mochi::Real3 const& axis, double angle);

/// The success state machine of wuji-mjlab's `InHandReorientCommand._update_command`, updated after
/// the step against the goal the step aimed at: a goal is reached after `holdSteps` consecutive
/// steps within `threshold`, which opens a window of `switchDelay` steps; at its end a new goal is
/// due. As wuji-mjlab's command, the reward hold counter restarts at the success step and the
/// window closes at the switch step, so `hold_escalation` (window × within × counter) pays a goal
/// held throughout 0 + 1 + ... + (switchDelay - 2) + 0 (171 at 20).
class GoalTracker {
 public:
  GoalTracker(double threshold, int holdSteps, int switchDelay);
  void Reset();
  /// One control step with orientation error `error` [rad]. Returns whether the goal switches.
  bool Update(double error);

  /// Consecutive steps within the threshold before a window opens.
  [[nodiscard]] int HoldCounter() const {
    return _holdCounter;
  }
  /// The step's position in the window, 0 outside it (before a switch resets it).
  [[nodiscard]] int WindowTimer() const {
    return _rewardWindowTimer;
  }
  [[nodiscard]] int ReachCount() const {
    return _reachCount;
  }
  /// The command's state as wuji-mjlab exposes it after an update: `in_success_window` (closed at
  /// a switch), `within_threshold`, `reward_hold_counter_snapshot` (taken before a switch resets
  /// it) and `goal_timer` (steps since the goal was drawn, 0 at a switch).
  [[nodiscard]] bool InSuccessWindow() const {
    return _inWindow;
  }
  [[nodiscard]] bool WithinThreshold() const {
    return _within;
  }
  [[nodiscard]] int RewardHoldCounter() const {
    return _rewardHoldCounterSnapshot;
  }
  [[nodiscard]] int GoalTimer() const {
    return _goalTimer;
  }

 private:
  double _threshold = 0.0;
  int _holdSteps = 0;
  int _switchDelay = 0;
  int _holdCounter = 0;
  int _reachCount = 0;
  bool _inWindow = false;
  int _windowTimer = 0;
  int _rewardHoldCounter = 0;
  int _rewardHoldCounterSnapshot = 0;
  int _rewardWindowTimer = 0;
  int _goalTimer = 0;
  bool _within = false;
};

} // namespace superdex::lab::reorient
