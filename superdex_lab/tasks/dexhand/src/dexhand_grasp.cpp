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

//
// Portions adapted from mjlab_hand (https://github.com/ruoyiqiao/mjlab_hand, commit 28427c4),
// src/mjlab_hand/grasp/mdp/rewards.py (EpisodicApproachReward, LiftReward, GoalProgressReward,
// smoothness_reward), licensed under the Apache License, Version 2.0
// (http://www.apache.org/licenses/LICENSE-2.0).
// mjlab_hand's NOTICE: "mjlab_hand, Copyright 2026 Ruoyi Qiao".
// Modified by Meta Platforms, Inc. and affiliates.

#include "dexhand_grasp.h"

#include <superdex_lab/component.h>
#include <superdex_lab/lab_kinds.h>
#include <superdex_lab/names.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace superdex::lab {

namespace {

constexpr std::string_view kGraspProgress = "grasp_progress";

using Vec3 = std::array<double, 3>;

Vec3 ReadAt(mochi::Span<float const> v, std::size_t i) {
  return {v[3 * i], v[3 * i + 1], v[3 * i + 2]};
}
double Distance(Vec3 const& a, Vec3 const& b) {
  return std::hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
}
double Dot(Vec3 const& a, Vec3 const& b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

} // namespace

namespace dexhand {
namespace {

/* grasp_progress's params (see dexhand_grasp.h). */
struct GraspProgressParams {
  std::string object;
  std::string keypoints;
  std::string goal;
  std::vector<std::string> jointVelocities;
  std::optional<double> liftThreshold;
  std::optional<double> goalTolerance;
  std::optional<double> goalBonus;
  std::optional<double> goalProgressScale;
  std::optional<double> liftBonus;

  MOCHI_STRUCT_BEGIN(superdex::lab::dexhand::GraspProgressParams)
  MOCHI_FIELD(object)
  MOCHI_FIELD(keypoints)
  MOCHI_FIELD(goal)
  MOCHI_FIELD(jointVelocities)
  MOCHI_FIELD(liftThreshold)
  MOCHI_FIELD(goalTolerance)
  MOCHI_FIELD(goalBonus)
  MOCHI_FIELD(goalProgressScale)
  MOCHI_FIELD(liftBonus)
  MOCHI_STRUCT_END()
};

} // namespace
} // namespace dexhand

namespace {

class GraspProgress final : public Component {
 public:
  static std::unique_ptr<Component> Make(BindContext& ctx) {
    auto const p = ctx.Params<dexhand::GraspProgressParams>();
    if (ctx.Failed()) {
      return nullptr;
    }
    if (!p.liftThreshold || !p.goalTolerance || !p.goalBonus || !p.goalProgressScale ||
        !p.liftBonus) {
      ctx.Fail(
          "needs liftThreshold, goalTolerance, goalBonus, goalProgressScale and liftBonus (no "
          "defaults)");
      return nullptr;
    }
    if (p.object.empty() || p.keypoints.empty() || p.goal.empty() || p.jointVelocities.empty() ||
        !(*p.liftThreshold > 0.0) || !(*p.goalTolerance > 0.0) || !(*p.goalBonus >= 0.0) ||
        !(*p.goalProgressScale >= 0.0) || !(*p.liftBonus >= 0.0)) {
      ctx.Fail(
          "needs an object, keypoints, goal and jointVelocities, liftThreshold and goalTolerance "
          "above 0, and goalBonus, goalProgressScale and liftBonus at least 0");
      return nullptr;
    }
    auto progress = std::make_unique<GraspProgress>();
    progress->_params = p;
    progress->_object = ctx.Feature(names::FeatureOf(p.object, names::kTranslationFromBase));
    progress->_keypoints = ctx.Feature(p.keypoints);
    progress->_goalFeature = ctx.Feature(p.goal);
    for (std::string const& feature : p.jointVelocities) {
      progress->_jointVelocities.push_back(ctx.Feature(feature));
    }
    progress->_gravity = ctx.Feature(names::kGravityFromBase);
    progress->_approachOut = ctx.Output("approach", 1);
    progress->_liftedOut = ctx.Output("lifted", 1);
    progress->_liftOut = ctx.Output("lift", 1);
    progress->_goalProgressOut = ctx.Output("goal_progress", 1);
    progress->_nearGoalOut = ctx.Output("near_goal", 1);
    progress->_goalDistanceOut = ctx.Output("goal_distance", 1);
    progress->_liftHeightOut = ctx.Output("lift_height", 1);
    progress->_jointVelocityL1Out = ctx.Output("joint_velocity_l1", 1);
    return ctx.Failed() ? nullptr : std::move(progress);
  }

  void Reset(StepContext& ctx) override {
    Vec3 const object = ReadAt(ctx.Feature(_object), 0);
    mochi::Span<float const> const keypoints = ctx.Feature(_keypoints);
    if (keypoints.empty() || keypoints.size() % 3 != 0) {
      ctx.Fail("keypoints must be 3 values per keypoint");
      return;
    }
    _closestKeypoint.resize(keypoints.size() / 3);
    for (std::size_t k = 0; k < _closestKeypoint.size(); ++k) {
      _closestKeypoint[k] = Distance(ReadAt(keypoints, k), object);
    }
    Vec3 const gravity = ReadAt(ctx.Feature(_gravity), 0);
    double const g = std::sqrt(Dot(gravity, gravity));
    _up = g > 0.0 ? Vec3{-gravity[0] / g, -gravity[1] / g, -gravity[2] / g} : Vec3{0.0, 0.0, 1.0};
    _startHeight = Dot(object, _up);
    _lifted = false;
    _goal = ReadAt(ctx.Feature(_goalFeature), 0);
    _closestGoal = Distance(object, _goal);
    Write(ctx, 0.0, 0.0, object);
  }

  void Sense(StepContext& ctx) override {
    Vec3 const object = ReadAt(ctx.Feature(_object), 0);
    mochi::Span<float const> const keypoints = ctx.Feature(_keypoints);
    if (keypoints.size() != 3 * _closestKeypoint.size()) {
      ctx.Fail("keypoints changed width");
      return;
    }
    double const height = Dot(object, _up) - _startHeight;
    bool const wasLifted = _lifted;
    _lifted = _lifted || height > *_params.liftThreshold;
    double const lift = _lifted ? (wasLifted ? 0.0 : *_params.liftBonus)
                                : std::clamp(height, 0.0, *_params.liftThreshold);
    double approach = 0.0;
    for (std::size_t k = 0; k < _closestKeypoint.size(); ++k) {
      double const d = Distance(ReadAt(keypoints, k), object);
      approach += std::clamp(_closestKeypoint[k] - d, 0.0, 10.0);
      _closestKeypoint[k] = std::min(_closestKeypoint[k], d);
    }
    if (_lifted) {
      approach = 0.0;
    }

    Vec3 const goal = ReadAt(ctx.Feature(_goalFeature), 0);
    double const goalDistance = Distance(object, goal);
    if (goal != _goal) {
      _goal = goal;
      _closestGoal = goalDistance;
    }
    double progress = *_params.goalProgressScale * std::max(_closestGoal - goalDistance, 0.0);
    if (goalDistance < *_params.goalTolerance) {
      progress += *_params.goalBonus;
    }
    _closestGoal = std::min(_closestGoal, goalDistance);
    Write(ctx, approach, progress, object);
    ctx.Output(_liftOut)[0] = static_cast<float>(lift);
  }

 private:
  void Write(StepContext& ctx, double approach, double goalProgress, Vec3 const& object) const {
    double const goalDistance = Distance(object, _goal);
    ctx.Output(_approachOut)[0] = static_cast<float>(approach);
    ctx.Output(_liftedOut)[0] = _lifted ? 1.0f : 0.0f;
    ctx.Output(_goalProgressOut)[0] = static_cast<float>(goalProgress);
    ctx.Output(_nearGoalOut)[0] = goalDistance < *_params.goalTolerance ? 1.0f : 0.0f;
    ctx.Output(_goalDistanceOut)[0] = static_cast<float>(goalDistance);
    ctx.Output(_liftHeightOut)[0] = static_cast<float>(Dot(object, _up) - _startHeight);
    double l1 = 0.0;
    for (int const feature : _jointVelocities) {
      for (float const v : ctx.Feature(feature)) {
        l1 += std::abs(v);
      }
    }
    ctx.Output(_jointVelocityL1Out)[0] = static_cast<float>(l1);
  }

  dexhand::GraspProgressParams _params;
  int _object = -1;
  int _keypoints = -1;
  int _goalFeature = -1;
  std::vector<int> _jointVelocities;
  int _gravity = -1;
  int _approachOut = -1;
  int _liftedOut = -1;
  int _liftOut = -1;
  int _goalProgressOut = -1;
  int _nearGoalOut = -1;
  int _goalDistanceOut = -1;
  int _liftHeightOut = -1;
  int _jointVelocityL1Out = -1;
  // This episode's state.
  std::vector<double> _closestKeypoint;
  Vec3 _up{0.0, 0.0, 1.0};
  double _startHeight = 0.0;
  bool _lifted = false;
  Vec3 _goal{};
  double _closestGoal = 0.0;
};

} // namespace

void RegisterDexhandGraspKinds(LabKinds& kinds) {
  kinds.Register(ComponentKind{.name = kGraspProgress, .make = &GraspProgress::Make});
}

} // namespace superdex::lab
