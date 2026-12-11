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

// Portions adapted from mjlab_hand (https://github.com/ruoyiqiao/mjlab_hand, commit 28427c4),
// src/mjlab_hand/tasks_common/tracker.py (DexPBTTaskCommand), tasks_common/mdp.py
// (tolerance_curriculum, joint_vel_l1) and tasks_common/keypoints.py, licensed under the Apache
// License, Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0).
// mjlab_hand's NOTICE: "mjlab_hand, Copyright 2026 Ruoyi Qiao".
// Modified by Meta Platforms, Inc. and affiliates.
// mjlab_hand's tracker follows DexPBT as published in IsaacGymEnvs
// (https://github.com/isaac-sim/IsaacGymEnvs, commit aeed298, BSD-3-Clause); that logic is
// re-implemented here, not copied.
// IsaacGymEnvs: Copyright (c) 2018-2023, NVIDIA Corporation. All rights reserved.

#include "dexhand_dexpbt.h"

#include <superdex_lab/component.h>
#include <superdex_lab/lab_kinds.h>
#include <superdex_lab/names.h>
#include <superdex_lab/term.h>

#include <superdex_robotics/domain_randomization/random.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace superdex::lab {

namespace {

constexpr std::string_view kDexpbtGoal = "dexpbt_goal";
constexpr std::string_view kToleranceCurriculum = "dexpbt_tolerance_curriculum";
constexpr std::string_view kGoalKey = "goal";
constexpr std::string_view kPlaceKey = "place";

using Vec3 = std::array<double, 3>;
/* A rotation as a unit quaternion (x, y, z, w). */
using Quat = std::array<double, 4>;

Vec3 Read3(mochi::Span<float const> v, std::size_t first = 0) {
  return {v[first], v[first + 1], v[first + 2]};
}
Vec3 Add(Vec3 const& a, Vec3 const& b) {
  return {a[0] + b[0], a[1] + b[1], a[2] + b[2]};
}
Vec3 Sub(Vec3 const& a, Vec3 const& b) {
  return {a[0] - b[0], a[1] - b[1], a[2] - b[2]};
}
Vec3 Scaled(Vec3 const& a, double s) {
  return {a[0] * s, a[1] * s, a[2] * s};
}
double Dot(Vec3 const& a, Vec3 const& b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}
Vec3 Cross(Vec3 const& a, Vec3 const& b) {
  return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}
double Norm(Vec3 const& a) {
  return std::sqrt(Dot(a, a));
}
Quat Normalized(Quat q) {
  double const n = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
  for (double& v : q) {
    v /= n;
  }
  return q;
}
/* `q` applied to `v`. */
Vec3 Rotate(Quat const& q, Vec3 const& v) {
  Vec3 const u{q[0], q[1], q[2]};
  Vec3 const t = Scaled(Cross(u, v), 2.0);
  return Add(Add(v, Scaled(t, q[3])), Cross(u, t));
}
/* a * b. */
Quat Multiply(Quat const& a, Quat const& b) {
  return {
      a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
      a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
      a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
      a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2]};
}
Quat Conjugate(Quat const& q) {
  return {-q[0], -q[1], -q[2], q[3]};
}
/* The angle (rad, in [0, pi]) between two unit rotations (keypoints.py quat_angle_error). */
double AngleBetween(Quat const& a, Quat const& b) {
  double const dot = std::abs(a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]);
  return 2.0 * std::acos(std::min(dot, 1.0));
}
bool AnyWithin(mochi::Span<float const> v, double distance) {
  return std::any_of(v.begin(), v.end(), [distance](float x) { return x <= distance; });
}
void Write3(mochi::Span<float> out, std::size_t first, Vec3 const& v) {
  for (std::size_t i = 0; i < 3; ++i) {
    out[first + i] = static_cast<float>(v[i]);
  }
}
float Flag(bool b) {
  return b ? 1.0f : 0.0f;
}
/* "needs a, b (required, no defaults)" naming each key whose flag is false, or empty. */
std::string MissingKeys(std::initializer_list<std::pair<bool, std::string_view>> keys) {
  std::string names;
  for (auto const& [given, name] : keys) {
    if (!given) {
      names += names.empty() ? "" : ", ";
      names += name;
    }
  }
  return names.empty() ? names : "needs " + names + " (required, no defaults)";
}

} // namespace

namespace dexhand {
namespace {

/* dexpbt_goal's params (see dexhand_dexpbt.h). */
struct DexpbtGoalParams {
  std::string object;
  std::optional<std::array<double, 3>> objectSize;
  std::optional<std::vector<std::array<double, 3>>> keypoints;
  std::optional<double> keypointScale;
  std::vector<std::string> tips;
  std::string handDistance;
  std::vector<std::string> tipDistances;
  std::optional<double> contactDistance;
  std::optional<int> thumb;
  std::optional<double> tableTop;
  std::optional<double> dropBelow;
  std::optional<std::array<std::array<double, 2>, 3>> goalBox;
  std::optional<bool> goalOrientation;
  std::optional<double> posTolerance;
  std::optional<double> angTolerance;
  std::optional<double> angTolExponent;
  std::optional<std::string> toleranceScale;
  std::optional<double> holdS;
  std::optional<double> liftClearance;
  std::optional<double> liftShapingMax;
  std::optional<double> tipProgressMax;
  std::optional<double> keypointProgressMax;
  std::optional<bool> liftRequiresGrasp;
  std::optional<bool> holdRequiresGrasp;
  std::optional<std::string> replacePoseClass;
  std::optional<std::string> palm;
  std::optional<std::string> goalFrom;
  std::optional<std::string> successFrom;

  MOCHI_STRUCT_BEGIN(superdex::lab::dexhand::DexpbtGoalParams)
  MOCHI_FIELD(object)
  MOCHI_FIELD(objectSize)
  MOCHI_FIELD(keypoints)
  MOCHI_FIELD(keypointScale)
  MOCHI_FIELD(tips)
  MOCHI_FIELD(handDistance)
  MOCHI_FIELD(tipDistances)
  MOCHI_FIELD(contactDistance)
  MOCHI_FIELD(thumb)
  MOCHI_FIELD(tableTop)
  MOCHI_FIELD(dropBelow)
  MOCHI_FIELD(goalBox)
  MOCHI_FIELD(goalOrientation)
  MOCHI_FIELD(posTolerance)
  MOCHI_FIELD(angTolerance)
  MOCHI_FIELD(angTolExponent)
  MOCHI_FIELD(toleranceScale)
  MOCHI_FIELD(holdS)
  MOCHI_FIELD(liftClearance)
  MOCHI_FIELD(liftShapingMax)
  MOCHI_FIELD(tipProgressMax)
  MOCHI_FIELD(keypointProgressMax)
  MOCHI_FIELD(liftRequiresGrasp)
  MOCHI_FIELD(holdRequiresGrasp)
  MOCHI_FIELD(replacePoseClass)
  MOCHI_FIELD(palm)
  MOCHI_FIELD(goalFrom)
  MOCHI_FIELD(successFrom)
  MOCHI_STRUCT_END()
};

/* dexpbt_tolerance_curriculum's params. */
struct ToleranceCurriculumParams {
  std::string successes;
  std::optional<double> minMeanSuccesses;
  std::optional<int64_t> intervalSteps;
  std::optional<double> shrink;
  std::optional<double> min;

  MOCHI_STRUCT_BEGIN(superdex::lab::dexhand::ToleranceCurriculumParams)
  MOCHI_FIELD(successes)
  MOCHI_FIELD(minMeanSuccesses)
  MOCHI_FIELD(intervalSteps)
  MOCHI_FIELD(shrink)
  MOCHI_FIELD(min)
  MOCHI_STRUCT_END()
};

} // namespace
} // namespace dexhand

namespace {

class DexpbtGoal final : public Component {
 public:
  static std::unique_ptr<Component> Make(BindContext& ctx) {
    auto const p = ctx.Params<dexhand::DexpbtGoalParams>();
    if (ctx.Failed()) {
      return nullptr;
    }
    std::string const missing = MissingKeys({
        {p.objectSize.has_value(), "objectSize"},
        {p.keypoints.has_value(), "keypoints"},
        {p.keypointScale.has_value(), "keypointScale"},
        {p.contactDistance.has_value(), "contactDistance"},
        {p.thumb.has_value(), "thumb"},
        {p.tableTop.has_value(), "tableTop"},
        {p.dropBelow.has_value(), "dropBelow"},
        {p.goalBox.has_value(), "goalBox"},
        {p.goalOrientation.has_value(), "goalOrientation"},
        {p.posTolerance.has_value(), "posTolerance"},
        {p.angTolerance.has_value(), "angTolerance"},
        {p.angTolExponent.has_value(), "angTolExponent"},
        {p.holdS.has_value(), "holdS"},
        {p.liftClearance.has_value(), "liftClearance"},
        {p.liftShapingMax.has_value(), "liftShapingMax"},
        {p.tipProgressMax.has_value(), "tipProgressMax"},
        {p.keypointProgressMax.has_value(), "keypointProgressMax"},
        {p.liftRequiresGrasp.has_value(), "liftRequiresGrasp"},
        {p.holdRequiresGrasp.has_value(), "holdRequiresGrasp"},
    });
    if (!missing.empty()) {
      ctx.Fail(missing);
      return nullptr;
    }
    bool const sizes =
        std::all_of(p.objectSize->begin(), p.objectSize->end(), [](double s) { return s > 0.0; });
    bool const box = std::all_of(
        p.goalBox->begin(), p.goalBox->end(), [](auto const& r) { return r[0] <= r[1]; });
    if (p.object.empty() || p.tips.empty() || p.handDistance.empty() || p.keypoints->empty() ||
        !sizes || !box || !(*p.keypointScale > 0.0) || !(*p.posTolerance > 0.0) ||
        !(*p.angTolerance > 0.0) || !(*p.holdS >= 0.0)) {
      ctx.Fail(
          "needs an object, tips, a handDistance and keypoints; objectSize, keypointScale and the "
          "tolerances above 0, goalBox ranges [lo, hi] with lo <= hi and holdS of at least 0");
      return nullptr;
    }
    if (!p.tipDistances.empty() &&
        (*p.thumb < 0 || *p.thumb >= static_cast<int>(p.tipDistances.size()))) {
      ctx.Fail("thumb must index tipDistances");
      return nullptr;
    }
    if ((*p.liftRequiresGrasp || *p.holdRequiresGrasp) && p.tipDistances.size() < 2) {
      ctx.Fail("liftRequiresGrasp and holdRequiresGrasp need tipDistances for 2 or more tips");
      return nullptr;
    }

    auto goal = std::make_unique<DexpbtGoal>();
    goal->_p = p;
    std::array<double, 3> const& size = *p.objectSize;
    for (auto const& k : *p.keypoints) {
      goal->_offsets.push_back(
          {k[0] * size[0] * *p.keypointScale / 2.0,
           k[1] * size[1] * *p.keypointScale / 2.0,
           k[2] * size[2] * *p.keypointScale / 2.0});
    }
    std::size_t const nKeypoints = goal->_offsets.size();
    std::size_t const nTips = p.tips.size();
    goal->_translation = ctx.Feature(names::FeatureOf(p.object, names::kTranslationFromBase));
    goal->_rotation = ctx.Feature(names::FeatureOf(p.object, names::kRotationFromBaseQuat));
    goal->_gravity = ctx.Feature(names::kGravityFromBase);
    for (std::string const& tip : p.tips) {
      goal->_tips.push_back(ctx.Feature(tip));
    }
    goal->_handDistance = ctx.Feature(p.handDistance);
    for (std::string const& distance : p.tipDistances) {
      goal->_tipDistances.push_back(ctx.Feature(distance));
    }
    if (p.toleranceScale) {
      goal->_scale = ctx.Feature("global." + *p.toleranceScale);
    }
    if (p.palm) {
      goal->_palm = ctx.Feature(*p.palm);
    }
    if (p.goalFrom) {
      goal->_goalFrom = ctx.Feature(*p.goalFrom);
    }
    if (p.successFrom) {
      goal->_successFrom = ctx.Feature(*p.successFrom);
    }
    if (p.replacePoseClass) {
      goal->_object = ctx.Object(p.object);
      if (goal->_object >= 0) {
        goal->_poseClass = ctx.PoseClass(goal->_object, *p.replacePoseClass);
      }
      goal->_placeKey = ctx.Random(kPlaceKey);
    }
    goal->_goalKey = ctx.Random(kGoalKey);

    goal->_tipProgressOut = ctx.Output("tip_progress", 1);
    goal->_liftShapingOut = ctx.Output("lift_shaping", 1);
    goal->_graspOut = ctx.Output("grasp", 1);
    goal->_liftBonusOut = ctx.Output("lift_bonus", 1);
    goal->_keypointProgressOut = ctx.Output("keypoint_progress", 1);
    goal->_nearGoalOut = ctx.Output("near_goal", 1);
    goal->_successOut = ctx.Output("success", 1);
    goal->_liftedOut = ctx.Output("lifted", 1);
    goal->_successesOut = ctx.Output("successes", 1);
    goal->_posErrorOut = ctx.Output("pos_error", 1);
    goal->_angErrorOut = ctx.Output("ang_error", 1);
    goal->_keypointDistanceOut = ctx.Output("keypoint_distance", 1);
    goal->_clearanceOut = ctx.Output("clearance", 1);
    goal->_holdTimeOut = ctx.Output("hold_time", 1);
    goal->_goalTimeOut = ctx.Output("goal_time", 1);
    goal->_tipMaxDistanceOut = ctx.Output("tip_max_distance", 1);
    goal->_contactOut = ctx.Output("contact", 1);
    goal->_droppedOut = ctx.Output("dropped", 1);
    goal->_toleranceScaleOut = ctx.Output("tolerance_scale", 1);
    goal->_keypointsOut = ctx.Output("keypoints", static_cast<int>(3 * nKeypoints));
    goal->_keypointsFromGoalOut =
        ctx.Output("keypoints_from_goal", static_cast<int>(3 * nKeypoints));
    goal->_rotationFromGoalOut = ctx.Output("rotation_from_goal", 4);
    goal->_progressOut = ctx.Output("progress", static_cast<int>(nTips + 4));
    if (p.palm) {
      goal->_keypointsFromPalmOut =
          ctx.Output("keypoints_from_palm", static_cast<int>(3 * nKeypoints));
      goal->_tipsFromPalmOut = ctx.Output("tips_from_palm", static_cast<int>(3 * nTips));
    }
    goal->_goalOut = ctx.Output("goal", 7, /*isPose*/ true);
    goal->_bestTip.assign(nTips, -1.0);
    goal->_tipDistance.assign(nTips, 0.0);
    return ctx.Failed() ? nullptr : std::move(goal);
  }

  void Reset(StepContext& ctx) override {
    _goalIndex = 0;
    _successes = 0;
    _lifted = false;
    _successNow = false;
    std::fill(_bestTip.begin(), _bestTip.end(), -1.0);
    DrawGoal(ctx);
    ClearGoalState();
    Observe(ctx);
    WriteState(ctx);
  }

  /* DexPBTTaskCommand.update: the step's task state, after its physics. */
  void Sense(StepContext& ctx) override {
    dexhand::DexpbtGoalParams const& p = _p;
    double const dt = ctx.Dt();
    Observe(ctx);

    double const contactDistance = *p.contactDistance;
    int const thumb = *p.thumb;
    bool const contact = AnyWithin(ctx.Feature(_handDistance), contactDistance);
    bool grasp = false;
    if (_tipDistances.size() >= 2) {
      int others = 0;
      for (std::size_t i = 0; i < _tipDistances.size(); ++i) {
        if (static_cast<int>(i) != thumb &&
            AnyWithin(ctx.Feature(_tipDistances[i]), contactDistance)) {
          ++others;
        }
      }
      grasp = AnyWithin(ctx.Feature(_tipDistances[thumb]), contactDistance) && others >= 1;
    }

    double tipDelta = 0.0;
    for (std::size_t i = 0; i < _bestTip.size(); ++i) {
      if (_bestTip[i] < 0.0) {
        _bestTip[i] = _tipDistance[i];
      }
      tipDelta += std::clamp(_bestTip[i] - _tipDistance[i], 0.0, *p.tipProgressMax);
      _bestTip[i] = std::min(_bestTip[i], _tipDistance[i]);
    }
    bool const liftedBefore = _lifted;
    double liftShaping = liftedBefore ? 0.0 : std::clamp(_clearance, 0.0, *p.liftShapingMax);
    bool liftNow = _clearance > *p.liftClearance;
    if (*p.liftRequiresGrasp) {
      liftShaping = grasp ? liftShaping : 0.0;
      liftNow = liftNow && grasp;
    }
    _lifted = liftNow || liftedBefore;

    if (_bestKeypoint < 0.0) {
      _bestKeypoint = _keypointDistance;
    }
    double const keypointDelta =
        _lifted ? std::clamp(_bestKeypoint - _keypointDistance, 0.0, *p.keypointProgressMax) : 0.0;
    _bestKeypoint = std::min(_bestKeypoint, _keypointDistance);

    double const scale = ToleranceScale(ctx);
    bool nearGoal = _posError <= *p.posTolerance * scale;
    if (*p.goalOrientation) {
      nearGoal = nearGoal && _angError <= *p.angTolerance * std::pow(scale, *p.angTolExponent);
    }
    nearGoal = nearGoal && _lifted && contact && (!*p.holdRequiresGrasp || grasp);
    _holdTime = nearGoal ? _holdTime + dt : 0.0;
    _successNow = _successFrom >= 0 ? ctx.Feature(_successFrom)[0] >= 0.5f
                                    : nearGoal && _holdTime >= *p.holdS - 1e-6;
    _goalTime += dt;
    ++_goalSteps;

    ctx.Output(_tipProgressOut)[0] = static_cast<float>(liftedBefore ? 0.0 : tipDelta);
    ctx.Output(_liftShapingOut)[0] = static_cast<float>(liftShaping);
    ctx.Output(_graspOut)[0] = Flag(grasp && !liftedBefore);
    ctx.Output(_liftBonusOut)[0] = Flag(_lifted && !liftedBefore);
    ctx.Output(_keypointProgressOut)[0] = static_cast<float>(keypointDelta);
    ctx.Output(_nearGoalOut)[0] = Flag(nearGoal);
    ctx.Output(_successOut)[0] = Flag(_successNow);
    ctx.Output(_contactOut)[0] = Flag(contact);
    WriteState(ctx);
  }

  /* DexPBTTaskCommand._update_command: a reached goal is counted and replaced. */
  void Update(StepContext& ctx) override {
    if (!_successNow) {
      return;
    }
    ++_successes;
    _successNow = false;
    ++_goalIndex;
    if (_poseClass >= 0) {
      ctx.Place(_object, _poseClass, ctx.Random(_placeKey, _goalIndex));
      _lifted = false;
      std::fill(_bestTip.begin(), _bestTip.end(), -1.0);
    }
    DrawGoal(ctx);
    ClearGoalState();
    ctx.Output(_tipProgressOut)[0] = 0.0f;
    ctx.Output(_liftShapingOut)[0] = 0.0f;
    ctx.Output(_graspOut)[0] = 0.0f;
    ctx.Output(_liftBonusOut)[0] = 0.0f;
    ctx.Output(_keypointProgressOut)[0] = 0.0f;
    ctx.Output(_nearGoalOut)[0] = 0.0f;
    ctx.Output(_successOut)[0] = 0.0f;
    Observe(ctx);
    WriteState(ctx);
  }

 private:
  [[nodiscard]] double ToleranceScale(StepContext& ctx) const {
    return _scale >= 0 ? static_cast<double>(ctx.Feature(_scale)[0]) : 1.0;
  }

  void DrawGoal(StepContext& ctx) {
    if (_goalFrom >= 0) {
      ReadGoal(ctx);
      return;
    }
    uint64_t state = ctx.Random(_goalKey, _goalIndex);
    for (std::size_t i = 0; i < 3; ++i) {
      _goalPosition[i] = robotics::Uniform(state, (*_p.goalBox)[i][0], (*_p.goalBox)[i][1]);
    }
    if (*_p.goalOrientation) {
      std::array<double, 4> const q = robotics::UniformQuat(state);
      _goalRotation = {q[0], q[1], q[2], q[3]};
    } else {
      _goalRotation = {0.0, 0.0, 0.0, 1.0};
    }
  }

  void ClearGoalState() {
    _bestKeypoint = -1.0;
    _holdTime = 0.0;
    _goalTime = 0.0;
    _goalSteps = 0;
  }

  /* The goal another component holds (goalFrom): a pose, translation then (x, y, z, w). */
  void ReadGoal(StepContext& ctx) {
    mochi::Span<float const> const g = ctx.Feature(_goalFrom);
    _goalPosition = {g[0], g[1], g[2]};
    _goalRotation = Normalized({g[3], g[4], g[5], g[6]});
  }

  /* The geometry of the step: distances, errors, clearance and the observation outputs. */
  void Observe(StepContext& ctx) {
    if (_goalFrom >= 0) {
      ReadGoal(ctx);
    }
    Vec3 const position = Read3(ctx.Feature(_translation));
    mochi::Span<float const> const r = ctx.Feature(_rotation);
    Quat const rotation = Normalized({r[0], r[1], r[2], r[3]});

    Vec3 const gravity = Read3(ctx.Feature(_gravity));
    double const g = Norm(gravity);
    Vec3 const up = g > 0.0 ? Scaled(gravity, -1.0 / g) : Vec3{0.0, 0.0, 1.0};
    // The box's lowest point below its center: sum_j |up . axis_j| * half size_j.
    double lowest = 0.0;
    for (std::size_t j = 0; j < 3; ++j) {
      Vec3 axis{};
      axis[j] = 1.0;
      lowest += std::abs(Dot(up, Rotate(rotation, axis))) * (*_p.objectSize)[j] / 2.0;
    }
    _clearance = Dot(up, position) - lowest - *_p.tableTop;
    ctx.Output(_droppedOut)[0] = Flag(Dot(up, position) < *_p.tableTop - *_p.dropBelow);

    double tipMax = 0.0;
    for (std::size_t i = 0; i < _tips.size(); ++i) {
      _tipDistance[i] = Norm(Sub(Read3(ctx.Feature(_tips[i])), position));
      tipMax = std::max(tipMax, _tipDistance[i]);
    }

    std::optional<Vec3> const palm =
        _palm >= 0 ? std::optional<Vec3>{Read3(ctx.Feature(_palm))} : std::nullopt;
    mochi::Span<float> const keypoints = ctx.Output(_keypointsOut);
    mochi::Span<float> const fromGoal = ctx.Output(_keypointsFromGoalOut);
    _keypointDistance = 0.0;
    for (std::size_t k = 0; k < _offsets.size(); ++k) {
      Vec3 const object = Add(position, Rotate(rotation, _offsets[k]));
      Vec3 const target = Add(_goalPosition, Rotate(_goalRotation, _offsets[k]));
      Vec3 const d = Sub(object, target);
      _keypointDistance = std::max(_keypointDistance, Norm(d));
      Write3(keypoints, 3 * k, object);
      Write3(fromGoal, 3 * k, d);
      if (palm) {
        Write3(ctx.Output(_keypointsFromPalmOut), 3 * k, Sub(object, *palm));
      }
    }
    if (palm) {
      for (std::size_t i = 0; i < _tips.size(); ++i) {
        Write3(ctx.Output(_tipsFromPalmOut), 3 * i, Sub(Read3(ctx.Feature(_tips[i])), *palm));
      }
    }
    _posError = Norm(Sub(position, _goalPosition));
    _angError = AngleBetween(rotation, _goalRotation);
    Quat const relative = Multiply(rotation, Conjugate(_goalRotation));
    mochi::Span<float> const rel = ctx.Output(_rotationFromGoalOut);
    for (std::size_t i = 0; i < 4; ++i) {
      rel[i] = static_cast<float>(relative[i]);
    }
    ctx.Output(_tipMaxDistanceOut)[0] = static_cast<float>(tipMax);
    ctx.Output(_toleranceScaleOut)[0] = static_cast<float>(ToleranceScale(ctx));

    mochi::Span<float> const goal = ctx.Output(_goalOut);
    Write3(goal, 0, _goalPosition);
    for (std::size_t i = 0; i < 4; ++i) {
      goal[3 + i] = static_cast<float>(_goalRotation[i]);
    }
  }

  /* The state outputs and the progress observation. */
  void WriteState(StepContext& ctx) {
    ctx.Output(_liftedOut)[0] = Flag(_lifted);
    ctx.Output(_successesOut)[0] = static_cast<float>(_successes + (_successNow ? 1 : 0));
    ctx.Output(_posErrorOut)[0] = static_cast<float>(_posError);
    ctx.Output(_angErrorOut)[0] = static_cast<float>(_angError);
    ctx.Output(_keypointDistanceOut)[0] = static_cast<float>(_keypointDistance);
    ctx.Output(_clearanceOut)[0] = static_cast<float>(_clearance);
    ctx.Output(_holdTimeOut)[0] = static_cast<float>(_holdTime);
    ctx.Output(_goalTimeOut)[0] = static_cast<float>(_goalTime);

    // mdp.py task_progress: best distances (the current ones until a step sets them), lifted,
    // log(goal steps / 10 + 1), log(successes + 1).
    mochi::Span<float> const progress = ctx.Output(_progressOut);
    progress[0] = static_cast<float>(_bestKeypoint < 0.0 ? _keypointDistance : _bestKeypoint);
    for (std::size_t i = 0; i < _bestTip.size(); ++i) {
      progress[1 + i] = static_cast<float>(_bestTip[i] < 0.0 ? _tipDistance[i] : _bestTip[i]);
    }
    std::size_t const n = _bestTip.size();
    progress[n + 1] = Flag(_lifted);
    progress[n + 2] = static_cast<float>(std::log(static_cast<double>(_goalSteps) / 10.0 + 1.0));
    progress[n + 3] = static_cast<float>(std::log(static_cast<double>(_successes) + 1.0));
  }

  dexhand::DexpbtGoalParams _p;
  std::vector<Vec3> _offsets;
  int _translation = -1;
  int _rotation = -1;
  int _gravity = -1;
  std::vector<int> _tips;
  int _handDistance = -1;
  std::vector<int> _tipDistances;
  int _scale = -1;
  int _palm = -1;
  int _goalFrom = -1;
  int _successFrom = -1;
  int _object = -1;
  int _poseClass = -1;
  int _placeKey = -1;
  int _goalKey = -1;

  int _tipProgressOut = -1;
  int _liftShapingOut = -1;
  int _graspOut = -1;
  int _liftBonusOut = -1;
  int _keypointProgressOut = -1;
  int _nearGoalOut = -1;
  int _successOut = -1;
  int _liftedOut = -1;
  int _successesOut = -1;
  int _posErrorOut = -1;
  int _angErrorOut = -1;
  int _keypointDistanceOut = -1;
  int _clearanceOut = -1;
  int _holdTimeOut = -1;
  int _goalTimeOut = -1;
  int _tipMaxDistanceOut = -1;
  int _contactOut = -1;
  int _droppedOut = -1;
  int _toleranceScaleOut = -1;
  int _keypointsOut = -1;
  int _keypointsFromGoalOut = -1;
  int _rotationFromGoalOut = -1;
  int _progressOut = -1;
  int _keypointsFromPalmOut = -1;
  int _tipsFromPalmOut = -1;
  int _goalOut = -1;

  // This episode's state.
  int64_t _goalIndex = 0;
  int64_t _successes = 0;
  bool _lifted = false;
  bool _successNow = false;
  std::vector<double> _bestTip;
  std::vector<double> _tipDistance;
  double _bestKeypoint = -1.0;
  double _keypointDistance = 0.0;
  double _holdTime = 0.0;
  double _goalTime = 0.0;
  int64_t _goalSteps = 0;
  double _clearance = 0.0;
  double _posError = 0.0;
  double _angError = 0.0;
  Vec3 _goalPosition{};
  Quat _goalRotation{0.0, 0.0, 0.0, 1.0};
};

class ToleranceCurriculum final : public Curriculum {
 public:
  static std::unique_ptr<Curriculum> Make(TermBind& bind) {
    auto const p = bind.Params<dexhand::ToleranceCurriculumParams>();
    if (bind.Failed()) {
      return nullptr;
    }
    std::string const missing = MissingKeys({
        {p.minMeanSuccesses.has_value(), "minMeanSuccesses"},
        {p.intervalSteps.has_value(), "intervalSteps"},
        {p.shrink.has_value(), "shrink"},
        {p.min.has_value(), "min"},
    });
    if (!missing.empty()) {
      bind.Fail(missing);
      return nullptr;
    }
    if (p.successes.empty() || *p.intervalSteps < 0 || std::isnan(*p.shrink) || *p.shrink <= 0.0 ||
        *p.shrink >= 1.0 || std::isnan(*p.min) || *p.min <= 0.0) {
      bind.Fail(
          "needs successes, intervalSteps of at least 0, a shrink in (0, 1) and a min above 0");
      return nullptr;
    }
    auto term = std::make_unique<ToleranceCurriculum>();
    term->_successes = bind.Feature(p.successes, 1);
    term->_minMean = *p.minMeanSuccesses;
    term->_interval = *p.intervalSteps;
    term->_shrink = *p.shrink;
    term->_min = *p.min;
    return bind.Failed() ? nullptr : std::move(term);
  }

  /* An ended episode contributes its successes less minMeanSuccesses, plus a margin that makes a
     window averaging exactly minMeanSuccesses count and a window with no ended episode not. */
  [[nodiscard]] double Contribution(TermView const& ended, mochi::Span<float> /*state*/)
      const override {
    return static_cast<double>(ended.Feature(_successes)[0]) - _minMean + kMargin;
  }

  /* The runtime binds a fresh curriculum for each Pool, so the gate is stateless: only a window
     that crosses a multiple of intervalSteps on the common clock may shrink the scale. */
  [[nodiscard]] double Pool(
      double value,
      mochi::Span<double const> stepSums,
      WindowProgress const& progress) const override {
    if (value <= _min ||
        !CrossesInterval(progress.commonStep, static_cast<int64_t>(stepSums.size()), _interval)) {
      return value;
    }
    double total = 0.0;
    for (double const sum : stepSums) {
      total += sum;
    }
    return total > 0.0 ? std::max(_min, value * _shrink) : value;
  }

 private:
  static constexpr double kMargin = 1e-3;

  /* Whether the window of `steps` decisions per env that ended at common step `step` crossed a
     multiple of `interval` (every window does for an interval of 0 or 1). */
  static bool CrossesInterval(int64_t step, int64_t steps, int64_t interval) {
    if (interval <= 1) {
      return true;
    }
    auto const floorDiv = [interval](int64_t a) {
      return a >= 0 ? a / interval : -((-a + interval - 1) / interval);
    };
    return floorDiv(step) > floorDiv(step - steps);
  }

  int _successes = -1;
  double _minMean = 3.0;
  int64_t _interval = 3000;
  double _shrink = 0.9;
  double _min = 1.0;
};

} // namespace

void RegisterDexpbtKinds(LabKinds& kinds) {
  kinds.Register(ComponentKind{.name = kDexpbtGoal, .make = &DexpbtGoal::Make});
  kinds.Register(CurriculumKind{.name = kToleranceCurriculum, .make = &ToleranceCurriculum::Make});
  RegisterFeatureL1(kinds);
}

} // namespace superdex::lab
