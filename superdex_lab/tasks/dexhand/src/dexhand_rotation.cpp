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
// src/mjlab_hand/in_hand_rotation/mdp/rewards.py (rotation_alignment_reward, reach_goal_bonus),
// licensed under the Apache License, Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0).
// mjlab_hand's NOTICE: "mjlab_hand, Copyright 2026 Ruoyi Qiao".
// Modified by Meta Platforms, Inc. and affiliates.

#include "dexhand_rotation.h"

#include <superdex_lab/component.h>
#include <superdex_lab/lab_kinds.h>
#include <superdex_lab/names.h>
#include <superdex_lab/term.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <memory>
#include <optional>
#include <string>
#include <string_view>

namespace superdex::lab {

namespace {

constexpr std::string_view kRotationAlignment = "rotation_alignment";
constexpr std::string_view kLiveRotationAlignment = "live_rotation_alignment";
constexpr std::string_view kLiveReachGoalBonus = "live_reach_goal_bonus";
constexpr std::string_view kPoseOutput = "pose";
constexpr std::string_view kFixedPoint = "fixed_point";

struct RotationAlignmentParams {
  std::string feature;
  std::optional<double> rotEps;

  MOCHI_STRUCT_BEGIN(superdex::lab::RotationAlignmentParams)
  MOCHI_FIELD(feature)
  MOCHI_FIELD(rotEps)
  MOCHI_STRUCT_END()
};

class RotationAlignment final : public Term {
 public:
  static std::unique_ptr<Term> Make(TermBind& bind) {
    auto const p = bind.Params<RotationAlignmentParams>();
    if (!bind.Failed() && (p.feature.empty() || !p.rotEps || !(*p.rotEps > 0.0))) {
      bind.Fail("needs a feature and a positive rotEps (no default)");
    }
    if (bind.Failed()) {
      return nullptr;
    }
    auto term = std::make_unique<RotationAlignment>();
    term->_rotEps = *p.rotEps;
    term->_error = bind.Feature(p.feature, 1);
    return term;
  }

  [[nodiscard]] double Value(TermView const& view, mochi::Span<float> /*state*/) const override {
    return 1.0 / (std::abs(static_cast<double>(view.Feature(_error)[0])) + _rotEps);
  }

 private:
  int _error = -1;
  double _rotEps = 0.1;
};

struct LiveRotationParams {
  std::string object;
  std::string command;
  std::optional<double> rotEps;
  std::optional<double> tolerance;

  MOCHI_STRUCT_BEGIN(superdex::lab::LiveRotationParams)
  MOCHI_FIELD(object)
  MOCHI_FIELD(command)
  MOCHI_FIELD(rotEps)
  MOCHI_FIELD(tolerance)
  MOCHI_STRUCT_END()
};

/* mjlab's quat_error_magnitude of two (x, y, z, w) rotations: the angle of q1 q2*. */
double QuatErrorMagnitude(mochi::Span<float const> q1, mochi::Span<float const> q2) {
  double const ax = q1[0], ay = q1[1], az = q1[2], aw = q1[3];
  double const bx = -q2[0], by = -q2[1], bz = -q2[2], bw = q2[3];
  double const w = aw * bw - ax * bx - ay * by - az * bz;
  double const x = aw * bx + ax * bw + ay * bz - az * by;
  double const y = aw * by - ax * bz + ay * bw + az * bx;
  double const z = aw * bz + ax * by - ay * bx + az * bw;
  return 2.0 * std::atan2(std::sqrt(x * x + y * y + z * z), std::abs(w));
}

/* The live angle between an object's rotation and a command's goal pose, scored as an alignment
   (1 / (angle + rotEps)) or as a bonus (angle within tolerance). */
class LiveRotation final : public Term {
 public:
  static std::unique_ptr<Term> Alignment(TermBind& bind) {
    return Make(bind, /*bonus*/ false);
  }
  static std::unique_ptr<Term> Bonus(TermBind& bind) {
    return Make(bind, /*bonus*/ true);
  }

  [[nodiscard]] double Value(TermView const& view, mochi::Span<float> /*state*/) const override {
    mochi::Span<float const> const goal = view.Feature(_goal);
    double const angle =
        QuatErrorMagnitude(view.Feature(_object), {goal.data() + 3, std::size_t{4}});
    if (_bonus) {
      return angle <= _tolerance ? 1.0 : 0.0;
    }
    return 1.0 / (angle + _rotEps);
  }

 private:
  static std::unique_ptr<Term> Make(TermBind& bind, bool bonus) {
    auto const p = bind.Params<LiveRotationParams>();
    std::optional<double> const scale = bonus ? p.tolerance : p.rotEps;
    std::optional<double> const unused = bonus ? p.rotEps : p.tolerance;
    if (!bind.Failed() &&
        (p.object.empty() || p.command.empty() || !scale || !(*scale > 0.0) || unused)) {
      bind.Fail(
          bonus
              ? "needs an object, a command and a positive tolerance (no default), and no rotEps"
              : "needs an object, a command and a positive rotEps (no default), and no tolerance");
    }
    if (bind.Failed()) {
      return nullptr;
    }
    auto term = std::make_unique<LiveRotation>();
    term->_bonus = bonus;
    term->_rotEps = p.rotEps.value_or(0.0);
    term->_tolerance = p.tolerance.value_or(0.0);
    term->_object = bind.Feature(names::FeatureOf(p.object, names::kRotationFromBaseQuat), 4);
    term->_goal = bind.Feature(names::FeatureOf(p.command, kPoseOutput), 7);
    return term;
  }

  bool _bonus = false;
  int _object = -1;
  int _goal = -1;
  double _rotEps = 0.1;
  double _tolerance = 0.1;
};

struct FixedPointParams {
  std::optional<std::array<double, 3>> point;

  MOCHI_STRUCT_BEGIN(superdex::lab::FixedPointParams)
  MOCHI_FIELD(point)
  MOCHI_STRUCT_END()
};

/* A fixed point in the base frame, as a pose output (identity rotation) written at reset, so that
   live pose features can measure from it, e.g. `<object>.distance_from_<name>.point` for mjlab_hand
   rotation's drop check (`object_dropped`: the object's distance from the goal point). */
class FixedPoint final : public Component {
 public:
  static std::unique_ptr<Component> Make(BindContext& ctx) {
    auto const p = ctx.Params<FixedPointParams>();
    if (!ctx.Failed() && !p.point) {
      ctx.Fail("needs a point [x, y, z] in the base frame (no default)");
    }
    if (ctx.Failed()) {
      return nullptr;
    }
    auto point = std::make_unique<FixedPoint>();
    point->_point = *p.point;
    point->_pose = ctx.Output("point", 7, /*isPose*/ true);
    return ctx.Failed() ? nullptr : std::move(point);
  }
  void Reset(StepContext& ctx) override {
    mochi::Span<float> const pose = ctx.Output(_pose);
    for (int i = 0; i < 3; ++i) {
      pose[i] = static_cast<float>(_point[i]);
    }
    pose[3] = pose[4] = pose[5] = 0.0f;
    pose[6] = 1.0f;
  }

 private:
  std::array<double, 3> _point{};
  int _pose = -1;
};

} // namespace

void RegisterDexhandRotationKinds(LabKinds& kinds) {
  kinds.Register(TermKind{.name = kRotationAlignment, .make = &RotationAlignment::Make});
  kinds.Register(TermKind{.name = kLiveRotationAlignment, .make = &LiveRotation::Alignment});
  kinds.Register(TermKind{.name = kLiveReachGoalBonus, .make = &LiveRotation::Bonus});
  kinds.Register(ComponentKind{.name = kFixedPoint, .make = &FixedPoint::Make});
}

} // namespace superdex::lab
