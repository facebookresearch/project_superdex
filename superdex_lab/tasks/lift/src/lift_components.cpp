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

// The position command follows mjlab 1.6.0's LiftingCommand (https://github.com/mujocolab/mjlab,
// src/mjlab/tasks/manipulation/mdp/commands.py), licensed under the Apache License, Version 2.0
// (http://www.apache.org/licenses/LICENSE-2.0).
// Copyright 2025, The mjlab Developers.
// Modified by Meta Platforms, Inc. and affiliates.

#include "lift_components.h"
#include "lift_names.h"

#include <superdex_lab/lab_kinds.h>
#include <superdex_lab/names.h>

#include <superdex_robotics/domain_randomization/random.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <optional>
#include <string>
#include <utility>

namespace superdex::lab {

namespace {

constexpr std::string_view kPositionCommand = "position_command";
// position_command's random streams.
constexpr std::string_view kTargetKey = "target";
constexpr std::string_view kPeriodKey = "period";
constexpr std::string_view kPlaceKey = "place";

} // namespace

namespace lift {
namespace {

/* position_command's params (see lift_components.h). */
struct PositionCommandParams {
  std::string object;
  std::string frame;
  std::optional<std::array<std::array<double, 2>, 3>> targetBox;
  std::array<double, 2> periodS{8.0, 12.0};
  std::optional<std::string> replacePoseClass;
  std::optional<std::array<std::array<double, 2>, 3>> placeBox;
  std::optional<std::array<double, 2>> placeYaw;
  double successM = 0.05;
  bool fromObject = false;

  MOCHI_STRUCT_BEGIN(superdex::lab::lift::PositionCommandParams)
  MOCHI_FIELD(object)
  MOCHI_FIELD(frame)
  MOCHI_FIELD(targetBox)
  MOCHI_FIELD(periodS)
  MOCHI_FIELD(replacePoseClass)
  MOCHI_FIELD(placeBox)
  MOCHI_FIELD(placeYaw)
  MOCHI_FIELD(successM)
  MOCHI_FIELD(fromObject)
  MOCHI_STRUCT_END()
};

} // namespace
} // namespace lift

namespace {

using Range = std::array<double, 2>;

class PositionCommand final : public Component {
 public:
  static std::unique_ptr<Component> Make(BindContext& ctx) {
    auto const p = ctx.Params<lift::PositionCommandParams>();
    auto const fits = [](Range const& r) { return r[0] <= r[1]; };
    bool const boxFits = p.targetBox && std::ranges::all_of(*p.targetBox, fits);
    bool const placeFits = (!p.placeBox || std::ranges::all_of(*p.placeBox, fits)) &&
        (!p.placeYaw || (p.placeBox && fits(*p.placeYaw)));
    if (ctx.Failed()) {
      return nullptr;
    }
    if (p.object.empty() == p.frame.empty() ||
        (!p.frame.empty() && (p.replacePoseClass || p.placeBox)) ||
        (p.replacePoseClass && p.placeBox) || !boxFits || !placeFits || !(p.periodS[0] > 0.0) ||
        p.periodS[0] > p.periodS[1] || !(p.successM >= 0.0)) {
      ctx.Fail(
          "needs an object or a frame (not both; replacePoseClass and placeBox need an object, "
          "and exclude each other), a targetBox of three [lo, hi] ranges, a placeBox likewise with "
          "an optional placeYaw range, a periodS range above 0 and a successM of at least 0");
      return nullptr;
    }
    auto command = std::make_unique<PositionCommand>();
    command->_box = *p.targetBox;
    command->_place = p.placeBox;
    command->_yaw = p.placeYaw.value_or(Range{0.0, 0.0});
    command->_period = p.periodS;
    command->_successM = p.successM;
    command->_fromObject = p.fromObject;
    if (!p.object.empty()) {
      command->_object = ctx.Object(p.object);
    }
    command->_position = ctx.Feature(
        names::FeatureOf(p.object.empty() ? p.frame : p.object, names::kTranslationFromBase));
    if (p.replacePoseClass) {
      command->_poseClass = ctx.PoseClass(command->_object, *p.replacePoseClass);
    }
    command->_target = ctx.Output(lift::kTargetOutput, 7, /*isPose*/ true, p.frame);
    command->_error = ctx.Output(lift::kErrorOutput, 1);
    command->_success = ctx.Output(lift::kSuccessOutput, 1);
    command->_targetKey = ctx.Random(kTargetKey);
    command->_periodKey = ctx.Random(kPeriodKey);
    command->_placeKey = ctx.Random(kPlaceKey);
    return ctx.Failed() ? nullptr : std::move(command);
  }

  void Reset(StepContext& ctx) override {
    _command = 0;
    PlaceInBox(ctx);
    Draw(ctx);
    Measure(ctx);
  }

  void Update(StepContext& ctx) override {
    if (Measure(ctx) < _successM) {
      ctx.Output(_success)[0] = 1.0f;
    }
    _timeLeft -= ctx.Dt();
    // As lift_cube_env.py's _make_observation, which resamples once at most 1 µs is left.
    if (_timeLeft > 1e-6) {
      return;
    }
    ++_command;
    if (_poseClass >= 0) {
      ctx.Place(_object, _poseClass, ctx.Random(_placeKey, _command));
    }
    PlaceInBox(ctx);
    Draw(ctx);
    Measure(ctx);
  }

 private:
  /* With a placeBox, puts the object at rest at a position drawn in it and a yaw drawn in placeYaw,
     both in the base frame, as mjlab_manipulation's LiftingCommand places its object. */
  void PlaceInBox(StepContext& ctx) const {
    if (!_place) {
      return;
    }
    uint64_t random = ctx.Random(_placeKey, _command);
    mochi::Real3 translation{};
    for (int i = 0; i < 3; ++i) {
      translation[i] =
          static_cast<mochi::real>(robotics::Uniform(random, (*_place)[i][0], (*_place)[i][1]));
    }
    double const yaw = robotics::Uniform(random, _yaw[0], _yaw[1]);
    ctx.Place(
        _object,
        mochi::TransformRT{
            mochi::Quaternion::FromRotationVector(
                mochi::Real3{mochi::real{0}, mochi::real{0}, static_cast<mochi::real>(yaw)}),
            translation});
  }

  /* Draws command `_command`'s target (about the object's position with fromObject) and period,
     and clears the success. */
  void Draw(StepContext& ctx) {
    uint64_t target = ctx.Random(_targetKey, _command);
    mochi::Span<float> const position = ctx.Output(_target);
    mochi::Span<float const> const object = ctx.Feature(_position);
    for (int i = 0; i < 3; ++i) {
      position[i] = static_cast<float>(
          robotics::Uniform(target, _box[i][0], _box[i][1]) + (_fromObject ? object[i] : 0.0));
    }
    uint64_t period = ctx.Random(_periodKey, _command);
    _timeLeft = robotics::Uniform(period, _period[0], _period[1]);
    ctx.Output(_success)[0] = 0.0f;
  }

  /* Writes and returns the object's distance to the target. */
  float Measure(StepContext& ctx) {
    mochi::Span<float const> const object = ctx.Feature(_position);
    mochi::Span<float> const target = ctx.Output(_target);
    double squared = 0.0;
    for (int i = 0; i < 3; ++i) {
      double const d = static_cast<double>(target[i]) - static_cast<double>(object[i]);
      squared += d * d;
    }
    auto const error = static_cast<float>(std::sqrt(squared));
    ctx.Output(_error)[0] = error;
    return error;
  }

  std::array<Range, 3> _box{};
  std::optional<std::array<Range, 3>> _place;
  Range _yaw{};
  Range _period{};
  double _successM = 0.0;
  bool _fromObject = false;
  int _poseClass = -1;
  int _object = -1;
  int _position = -1;
  int _target = -1;
  int _error = -1;
  int _success = -1;
  int _targetKey = -1;
  int _periodKey = -1;
  int _placeKey = -1;
  /// This episode's commands so far, the first being 0.
  int64_t _command = 0;
  double _timeLeft = 0.0;
};

} // namespace

void RegisterLiftComponents(LabKinds& kinds) {
  kinds.Register(ComponentKind{.name = kPositionCommand, .make = &PositionCommand::Make});
}

} // namespace superdex::lab
