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

#include "reorient_components.h"
#include "reorient_math.h"
#include "reorient_names.h"

#include <superdex_lab/lab_kinds.h>
#include <superdex_lab/names.h>

#include <superdex_robotics/domain_randomization/random.h>

#include <mochi_core/utils/quaternion_utils.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <numbers>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace superdex::lab {

namespace {

// The reorientation components.
constexpr std::string_view kOrientationGoal = "orientation_goal";
constexpr std::string_view kInGraspOrientationGoal = "in_grasp_orientation_goal";
constexpr std::string_view kIntervalPush = "interval_push";
constexpr std::string_view kPalmTilt = "palm_tilt";
constexpr std::string_view kObjectSupportFadeout = "object_support_fadeout";
constexpr std::string_view kPoseFromStart = "pose_from_start";
constexpr std::string_view kConstraintScale = "constraint_scale";
// Their random streams.
constexpr std::string_view kGoalKey = "goal";
constexpr std::string_view kPushKey = "push";
constexpr std::string_view kPitchKey = "pitch";
// interval_push's and palm_tilt's outputs.
constexpr std::string_view kDirectionOutput = "direction";
constexpr std::string_view kVelocityOutput = "velocity";
constexpr std::string_view kPitchOutput = "pitch";
constexpr std::string_view kAngleOutput = "angle";
constexpr std::string_view kRotationOutput = "rotation";
// object_support_fadeout's output.
constexpr std::string_view kFractionOutput = "fraction";
// constraint_scale's output.
constexpr std::string_view kScaleOutput = "scale";
// pose_from_start's outputs.
constexpr std::string_view kTranslationOutput = "translation";
// in_grasp_orientation_goal's own outputs.
constexpr std::string_view kDisplayPoseOutput = "display_pose";
constexpr std::string_view kGatedErrorOutput = "gated_error";
constexpr std::string_view kHolderOutput = "holder";
constexpr std::string_view kPinchOutput = "pinch";
constexpr std::string_view kTouchOutput = "touch";
constexpr std::string_view kObjectInGraspOutput = "object_in_grasp";
constexpr std::string_view kErrorRotationOutput = "error_rotation";
constexpr std::string_view kNearestDistanceOutput = "nearest_distance";
constexpr std::string_view kAloneOutput = "alone";
constexpr std::string_view kHandoverOutput = "handover";
constexpr std::string_view kApproachOutput = "approach";
constexpr std::string_view kBothPinchOutput = "both_pinch";
constexpr std::string_view kHoverOutput = "hover";
constexpr std::string_view kNamedDistanceOutput = "named_distance";

} // namespace

namespace reorient {
namespace {

/* The reorientation components' params (see reorient_components.h). */
struct OrientationGoalParams {
  std::string object;
  double threshold = 0.2;
  int holdSteps = 5;
  int switchDelay = 20;
  bool updateInSense = false;

  MOCHI_STRUCT_BEGIN(superdex::lab::reorient::OrientationGoalParams)
  MOCHI_FIELD(object)
  MOCHI_FIELD(threshold)
  MOCHI_FIELD(holdSteps)
  MOCHI_FIELD(switchDelay)
  MOCHI_FIELD(updateInSense)
  MOCHI_STRUCT_END()
};

struct InGraspOrientationGoalParams {
  std::string object;
  double threshold = 0.2;
  int holdSteps = 5;
  int switchDelay = 20;
  std::vector<std::string> tcps;
  std::vector<std::array<double, 7>> firstFromBase;
  std::vector<std::string> fingers;
  std::array<double, 2> holdBand{0.39, 0.59};
  double holdDistance = 0.03;
  std::vector<std::array<int, 2>> relativeGrasps;
  double approachScale = 0.1;
  double releaseAngle = 0.25;
  double releaseDistance = 0.06;
  int firstHolder = 1;
  bool updateInSense = false;

  MOCHI_STRUCT_BEGIN(superdex::lab::reorient::InGraspOrientationGoalParams)
  MOCHI_FIELD(object)
  MOCHI_FIELD(threshold)
  MOCHI_FIELD(holdSteps)
  MOCHI_FIELD(switchDelay)
  MOCHI_FIELD(tcps)
  MOCHI_FIELD(firstFromBase)
  MOCHI_FIELD(fingers)
  MOCHI_FIELD(holdBand)
  MOCHI_FIELD(holdDistance)
  MOCHI_FIELD(relativeGrasps)
  MOCHI_FIELD(approachScale)
  MOCHI_FIELD(releaseAngle)
  MOCHI_FIELD(releaseDistance)
  MOCHI_FIELD(firstHolder)
  MOCHI_FIELD(updateInSense)
  MOCHI_STRUCT_END()
};

struct IntervalPushParams {
  std::string object;
  std::array<double, 2> intervalS{0.6, 1.8};
  double startS = 3.0;
  double minSpeed = 0.05;
  double maxSpeedIncrease = 0.10;
  std::optional<std::string> ramp;
  std::optional<std::string> scale;

  MOCHI_STRUCT_BEGIN(superdex::lab::reorient::IntervalPushParams)
  MOCHI_FIELD(object)
  MOCHI_FIELD(intervalS)
  MOCHI_FIELD(startS)
  MOCHI_FIELD(minSpeed)
  MOCHI_FIELD(maxSpeedIncrease)
  MOCHI_FIELD(ramp)
  MOCHI_FIELD(scale)
  MOCHI_STRUCT_END()
};

struct PalmTiltParams {
  std::array<double, 2> pitch{-0.4, 0.1};
  std::array<double, 3> axis{1.0, 0.0, 0.0};
  double gravity = 9.81;
  std::optional<std::string> scale;
  std::string object;
  std::optional<std::array<double, 3>> pivot;
  std::array<double, 4> root{0.0, 0.0, 0.0, 1.0};
  bool keepOnRestore = false;
  std::string restoredBy = "demo_start";

  MOCHI_STRUCT_BEGIN(superdex::lab::reorient::PalmTiltParams)
  MOCHI_FIELD(pitch)
  MOCHI_FIELD(axis)
  MOCHI_FIELD(gravity)
  MOCHI_FIELD(scale)
  MOCHI_FIELD(object)
  MOCHI_FIELD(pivot)
  MOCHI_FIELD(root)
  MOCHI_FIELD(keepOnRestore) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_FIELD(restoredBy) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_STRUCT_END()
};

struct PoseFromStartParams {
  std::string object;

  MOCHI_STRUCT_BEGIN(superdex::lab::reorient::PoseFromStartParams)
  MOCHI_FIELD(object)
  MOCHI_STRUCT_END()
};

struct ObjectSupportFadeoutParams {
  std::string object;
  int steps = 10;

  MOCHI_STRUCT_BEGIN(superdex::lab::reorient::ObjectSupportFadeoutParams)
  MOCHI_FIELD(object)
  MOCHI_FIELD(steps)
  MOCHI_STRUCT_END()
};

struct ConstraintScaleParams {
  std::string object;
  std::string scale;

  MOCHI_STRUCT_BEGIN(superdex::lab::reorient::ConstraintScaleParams)
  MOCHI_FIELD(object)
  MOCHI_FIELD(scale)
  MOCHI_STRUCT_END()
};

} // namespace
} // namespace reorient

namespace {

using namespace reorient;

void WriteVec3(mochi::Span<float> out, mochi::Real3 const& v) {
  for (int i = 0; i < 3; ++i) {
    out[i] = static_cast<float>(v[i]);
  }
}

mochi::Real3 ReadVec3(mochi::Span<float const> v, std::size_t first = 0) {
  return {v[first], v[first + 1], v[first + 2]};
}

/* A task object's pose, from its translation and quaternion features. */
mochi::TransformRT ReadPose(StepContext& ctx, int translation, int rotation) {
  mochi::Span<float const> const q = ctx.Feature(rotation);
  return mochi::TransformRT{
      mochi::Quaternion(q[0], q[1], q[2], q[3]), ReadVec3(ctx.Feature(translation))};
}

class OrientationGoal final : public Component {
 public:
  explicit OrientationGoal(GoalTracker tracker) : _tracker{tracker} {}

  static std::unique_ptr<Component> Make(BindContext& ctx) {
    auto const p = ctx.Params<OrientationGoalParams>();
    if (!ctx.Failed() && (p.object.empty() || p.holdSteps < 1 || p.switchDelay < 1)) {
      ctx.Fail("needs an object, and holdSteps and switchDelay of at least 1");
    }
    if (ctx.Failed()) {
      return nullptr;
    }
    auto goal =
        std::make_unique<OrientationGoal>(GoalTracker{p.threshold, p.holdSteps, p.switchDelay});
    goal->_holdSteps = p.holdSteps;
    goal->_switchDelay = p.switchDelay;
    goal->_inSense = p.updateInSense;
    goal->_translation = ctx.Feature(names::FeatureOf(p.object, names::kTranslationFromBase));
    goal->_rotation = ctx.Feature(names::FeatureOf(p.object, names::kRotationFromBaseQuat));
    goal->_step = ctx.Feature(names::kEpisodeStep);
    goal->_random = ctx.Random(kGoalKey);
    goal->_pose = ctx.Output(kPoseOutput, 7, /*isPose*/ true, p.object);
    goal->_error = ctx.Output(kErrorOutput, 1);
    goal->_holdProgress = ctx.Output(kHoldProgressOutput, 1);
    goal->_windowProgress = ctx.Output(kWindowProgressOutput, 1);
    goal->_reachCount = ctx.Output(kReachCountOutput, 1);
    goal->_inWindow = ctx.Output(kInSuccessWindowOutput, 1);
    goal->_within = ctx.Output(kWithinThresholdOutput, 1);
    goal->_holdCounter = ctx.Output(kRewardHoldCounterOutput, 1);
    goal->_goalTimer = ctx.Output(kGoalTimerOutput, 1);
    return ctx.Failed() ? nullptr : std::move(goal);
  }

  void Reset(StepContext& ctx) override {
    _tracker.Reset();
    NewGoal(ctx, 0);
    mochi::TransformRT const object = ReadPose(ctx, _translation, _rotation);
    WriteGoal(ctx, object);
    ctx.Output(_error)[0] = static_cast<float>(RotationAngle(object.GetRotation(), _goal));
    WriteTracker(ctx);
  }

  void Sense(StepContext& ctx) override {
    if (_inSense) {
      Score(ctx);
    }
  }

  void Update(StepContext& ctx) override {
    // With updateInSense, the update after a reset, which advances no time, still runs here.
    if (!_inSense || ctx.Dt() <= 0.0) {
      Score(ctx);
    }
  }

 private:
  /* Scores the object against the goal, draws the next goal when the window ends, and writes the
     outputs. */
  void Score(StepContext& ctx) {
    mochi::TransformRT const object = ReadPose(ctx, _translation, _rotation);
    double const error = RotationAngle(object.GetRotation(), _goal);
    ctx.Output(_error)[0] = static_cast<float>(error);
    if (_tracker.Update(error)) {
      NewGoal(ctx, static_cast<int64_t>(ctx.Feature(_step)[0]));
    }
    WriteGoal(ctx, object);
    WriteTracker(ctx);
  }

  void NewGoal(StepContext& ctx, int64_t index) {
    uint64_t state = ctx.Random(_random, index);
    _goal = UniformRotation(state);
  }

  void WriteGoal(StepContext& ctx, mochi::TransformRT const& object) {
    mochi::Span<float> const pose = ctx.Output(_pose);
    WriteVec3(pose, object.GetTranslation());
    pose[3] = static_cast<float>(_goal.data[0]);
    pose[4] = static_cast<float>(_goal.data[1]);
    pose[5] = static_cast<float>(_goal.data[2]);
    pose[6] = static_cast<float>(_goal.data[3]);
  }

  void WriteTracker(StepContext& ctx) {
    ctx.Output(_holdProgress)[0] = static_cast<float>(_tracker.HoldCounter()) / _holdSteps;
    ctx.Output(_windowProgress)[0] = static_cast<float>(_tracker.WindowTimer()) / _switchDelay;
    ctx.Output(_reachCount)[0] = static_cast<float>(_tracker.ReachCount());
    ctx.Output(_inWindow)[0] = _tracker.InSuccessWindow() ? 1.0f : 0.0f;
    ctx.Output(_within)[0] = _tracker.WithinThreshold() ? 1.0f : 0.0f;
    ctx.Output(_holdCounter)[0] = static_cast<float>(_tracker.RewardHoldCounter());
    ctx.Output(_goalTimer)[0] = static_cast<float>(_tracker.GoalTimer());
  }

  GoalTracker _tracker;
  int _holdSteps = 1;
  int _switchDelay = 1;
  bool _inSense = false;
  int _translation = -1;
  int _rotation = -1;
  int _step = -1;
  int _random = -1;
  int _pose = -1;
  int _error = -1;
  int _holdProgress = -1;
  int _windowProgress = -1;
  int _reachCount = -1;
  int _inWindow = -1;
  int _within = -1;
  int _holdCounter = -1;
  int _goalTimer = -1;
  mochi::Quaternion _goal{};
};

/* The 24 rotations that map the axes onto signed axes (a cube's face-aligned orientations). */
std::vector<mochi::Quaternion> FaceAlignedRotations() {
  std::vector<mochi::Quaternion> out;
  for (int x = 0; x < 6; ++x) {
    for (int z = 0; z < 6; ++z) {
      if (x / 2 == z / 2) {
        continue;
      }
      mochi::Matrix3x3r m{};
      mochi::Real3 ax{};
      mochi::Real3 az{};
      ax[x / 2] = x % 2 == 0 ? 1.0f : -1.0f;
      az[z / 2] = z % 2 == 0 ? 1.0f : -1.0f;
      mochi::Real3 const ay{
          az[1] * ax[2] - az[2] * ax[1],
          az[2] * ax[0] - az[0] * ax[2],
          az[0] * ax[1] - az[1] * ax[0]};
      for (int r = 0; r < 3; ++r) {
        m[r][0] = ax[r];
        m[r][1] = ay[r];
        m[r][2] = az[r];
      }
      out.push_back(mochi::QuaternionFromMatrix(m));
    }
  }
  return out;
}

/* The rotation whose columns are signed axes x and z (indices 1..3, sign the direction) and z x x.
 */
mochi::Quaternion SignedAxesRotation(int x, int z) {
  mochi::Real3 ax{};
  mochi::Real3 az{};
  ax[std::abs(x) - 1] = x > 0 ? 1.0f : -1.0f;
  az[std::abs(z) - 1] = z > 0 ? 1.0f : -1.0f;
  mochi::Real3 const ay{
      az[1] * ax[2] - az[2] * ax[1], az[2] * ax[0] - az[0] * ax[2], az[0] * ax[1] - az[1] * ax[0]};
  mochi::Matrix3x3r m{};
  for (int r = 0; r < 3; ++r) {
    m[r][0] = ax[r];
    m[r][1] = ay[r];
    m[r][2] = az[r];
  }
  return mochi::QuaternionFromMatrix(m);
}

/* Rows 0 and 1 of `q`'s matrix, row-major. */
void WriteRotationRows(mochi::Span<float> out, mochi::Quaternion const& q) {
  mochi::Matrix3x3r const m = mochi::ToMatrix3x3(q);
  for (int r = 0; r < 2; ++r) {
    for (int c = 0; c < 3; ++c) {
      out[3 * r + c] = static_cast<float>(m[r][c]);
    }
  }
}

class InGraspOrientationGoal final : public Component {
 public:
  explicit InGraspOrientationGoal(GoalTracker tracker) : _tracker{tracker} {}

  static std::unique_ptr<Component> Make(BindContext& ctx) {
    auto const p = ctx.Params<InGraspOrientationGoalParams>();
    if (!ctx.Failed() &&
        (p.object.empty() || p.holdSteps < 1 || p.switchDelay < 1 || p.tcps.size() != 2 ||
         p.firstFromBase.size() != 2 || p.fingers.size() != 2 || p.firstHolder < 0 ||
         p.firstHolder > 1 || !(p.holdDistance > 0.0) || !(p.holdBand[0] <= p.holdBand[1]) ||
         !(p.approachScale > 0.0) || !(p.releaseAngle < p.holdBand[0]) ||
         !(p.releaseDistance >= p.holdDistance))) {
      ctx.Fail(
          "needs an object, holdSteps and switchDelay of at least 1, two tcps, firstFromBase and "
          "fingers (one per holder), firstHolder 0 or 1, a positive holdDistance and "
          "approachScale, a holdBand [low, high], a releaseAngle under the band and a "
          "releaseDistance of at least holdDistance");
    }
    if (ctx.Failed()) {
      return nullptr;
    }
    auto goal = std::make_unique<InGraspOrientationGoal>(
        GoalTracker{p.threshold, p.holdSteps, p.switchDelay});
    goal->_holdSteps = p.holdSteps;
    goal->_switchDelay = p.switchDelay;
    goal->_firstHolder = p.firstHolder;
    goal->_inSense = p.updateInSense;
    goal->_holdBand = p.holdBand;
    goal->_holdDistance = p.holdDistance;
    goal->_releaseAngle = p.releaseAngle;
    goal->_releaseDistance = p.releaseDistance;
    goal->_approachScale = p.approachScale;
    for (std::array<int, 2> const& g : p.relativeGrasps) {
      if (std::abs(g[0]) < 1 || std::abs(g[0]) > 3 || std::abs(g[1]) < 1 || std::abs(g[1]) > 3 ||
          std::abs(g[0]) == std::abs(g[1])) {
        ctx.Fail("relativeGrasps: each [x, z] names two different signed axes 1..3");
        return nullptr;
      }
      goal->_relative.push_back(SignedAxesRotation(g[0], g[1]));
    }
    goal->_goals = FaceAlignedRotations();
    (void)ctx.Object(p.object); // Refuses a robot's part, which may be in another frame.
    goal->_translation = ctx.Feature(names::FeatureOf(p.object, names::kTranslationFromBase));
    goal->_rotation = ctx.Feature(names::FeatureOf(p.object, names::kRotationFromBaseQuat));
    for (int h = 0; h < 2; ++h) {
      Holder& holder = goal->_holders[h];
      holder.translation = ctx.Feature(names::FeatureOf(p.tcps[h], names::kTranslationFromBase));
      holder.rotation = ctx.Feature(names::FeatureOf(p.tcps[h], names::kRotationFromBaseQuat));
      std::array<double, 7> const& f = p.firstFromBase[h];
      holder.firstFromBase = mochi::TransformRT{
          mochi::Quaternion(
              static_cast<mochi::real>(f[3]),
              static_cast<mochi::real>(f[4]),
              static_cast<mochi::real>(f[5]),
              static_cast<mochi::real>(f[6])),
          mochi::Real3{
              static_cast<mochi::real>(f[0]),
              static_cast<mochi::real>(f[1]),
              static_cast<mochi::real>(f[2])}};
      holder.fingers = ctx.Feature(p.fingers[h]);
    }
    goal->_step = ctx.Feature(names::kEpisodeStep);
    goal->_random = ctx.Random(kGoalKey);
    goal->_pose = ctx.Output(kPoseOutput, 7, /*isPose*/ true);
    goal->_displayPose = ctx.Output(kDisplayPoseOutput, 7, /*isPose*/ true);
    goal->_error = ctx.Output(kErrorOutput, 1);
    goal->_gatedError = ctx.Output(kGatedErrorOutput, 1);
    goal->_holder = ctx.Output(kHolderOutput, 2);
    goal->_pinchOut = ctx.Output(kPinchOutput, 2);
    goal->_touchOut = ctx.Output(kTouchOutput, 2);
    goal->_inGrasp = ctx.Output(kObjectInGraspOutput, 18);
    goal->_errorRotation = ctx.Output(kErrorRotationOutput, 6);
    goal->_nearest = ctx.Output(kNearestDistanceOutput, 1);
    goal->_alone = ctx.Output(kAloneOutput, 1);
    goal->_handover = ctx.Output(kHandoverOutput, 1);
    goal->_approach = ctx.Output(kApproachOutput, 1);
    goal->_bothPinch = ctx.Output(kBothPinchOutput, 1);
    goal->_hover = ctx.Output(kHoverOutput, 1);
    goal->_namedDistance = ctx.Output(kNamedDistanceOutput, 1);
    goal->_holdProgress = ctx.Output(kHoldProgressOutput, 1);
    goal->_windowProgress = ctx.Output(kWindowProgressOutput, 1);
    goal->_reachCount = ctx.Output(kReachCountOutput, 1);
    goal->_inWindow = ctx.Output(kInSuccessWindowOutput, 1);
    goal->_within = ctx.Output(kWithinThresholdOutput, 1);
    goal->_holdCounter = ctx.Output(kRewardHoldCounterOutput, 1);
    goal->_goalTimer = ctx.Output(kGoalTimerOutput, 1);
    return ctx.Failed() ? nullptr : std::move(goal);
  }

  void Reset(StepContext& ctx) override {
    _tracker.Reset();
    _named = _firstHolder;
    _handedOver = false;
    NewGoal(ctx, 0);
    Score(ctx);
    WriteTracker(ctx);
  }

  void Sense(StepContext& ctx) override {
    if (_inSense) {
      Track(ctx);
    }
  }

  void Update(StepContext& ctx) override {
    // With updateInSense, the update after a reset, which advances no time, still runs here.
    if (!_inSense || ctx.Dt() <= 0.0) {
      Track(ctx);
    }
  }

 private:
  /* Scores the step, hands the goal to the other holder when the window ends, and writes the
     tracker's outputs. */
  void Track(StepContext& ctx) {
    if (_tracker.Update(Score(ctx))) {
      _named = 1 - _named;
      _handedOver = false;
      NewGoal(ctx, static_cast<int64_t>(ctx.Feature(_step)[0]));
      Score(ctx);
    }
    WriteTracker(ctx);
  }

  struct Holder {
    int translation = -1;
    int rotation = -1;
    mochi::TransformRT firstFromBase{};
    int fingers = -1;
  };

  /* Draws the next goal: with relativeGrasps, one a single pass reaches from the object's
     face-aligned orientation in the current holder's (the other's) grasp, R^T O for a relative
     grasp R (the named holder's TCP in the current holder's TCP frame); else any of the 24. */
  void NewGoal(StepContext& ctx, int64_t index) {
    uint64_t const state = ctx.Random(_random, index);
    if (_relative.empty()) {
      _goal = _goals[state % _goals.size()];
      return;
    }
    Holder const& current = _holders[1 - _named];
    mochi::TransformRT const tcp =
        current.firstFromBase * ReadPose(ctx, current.translation, current.rotation);
    mochi::Quaternion const inGrasp =
        (mochi::Invert(tcp) * ReadPose(ctx, _translation, _rotation)).GetRotation();
    mochi::Quaternion snapped = _goals.front();
    double best = 1e9;
    for (mochi::Quaternion const& q : _goals) {
      double const angle = RotationAngle(inGrasp, q);
      if (angle < best) {
        best = angle;
        snapped = q;
      }
    }
    _goal = _relative[state % _relative.size()].GetConjugate() * snapped;
  }

  /* Writes the step's holder state and goal outputs; returns the error the tracker scores: the
     object's rotation error in the named holder's TCP frame while it alone holds the object,
     else pi. A gripper holds the object when it lies within holdDistance of its TCP and every
     finger angle is within holdBand (closed on the object, short of closed on nothing); it has
     let go when every finger angle is under releaseAngle or the object lies beyond
     releaseDistance. Contact features are record-phase only, so a command reads this geometry. */
  double Score(StepContext& ctx) {
    mochi::TransformRT const object = ReadPose(ctx, _translation, _rotation);
    std::array<mochi::TransformRT, 2> tcp{};
    std::array<bool, 2> pinch{};
    std::array<bool, 2> touch{};
    mochi::Span<float> const inGrasp = ctx.Output(_inGrasp);
    for (int h = 0; h < 2; ++h) {
      Holder const& holder = _holders[h];
      tcp[h] = holder.firstFromBase * ReadPose(ctx, holder.translation, holder.rotation);
      mochi::TransformRT const rel = mochi::Invert(tcp[h]) * object;
      mochi::Real3 const off = rel.GetTranslation();
      double const distance =
          std::sqrt(static_cast<double>(off[0] * off[0] + off[1] * off[1] + off[2] * off[2]));
      mochi::Span<float const> const angles = ctx.Feature(holder.fingers);
      bool inBand = !angles.empty();
      bool open = true;
      for (float const a : angles) {
        double const closed = std::abs(static_cast<double>(a));
        inBand = inBand && closed >= _holdBand[0] && closed <= _holdBand[1];
        open = open && closed < _releaseAngle;
      }
      pinch[h] = distance < _holdDistance && inBand;
      touch[h] = !open && distance <= _releaseDistance;
      WriteVec3(inGrasp.subspan(9 * h, 3), rel.GetTranslation());
      WriteRotationRows(inGrasp.subspan(9 * h + 3, 6), rel.GetRotation());
      ctx.Output(_holder)[h] = h == _named ? 1.0f : 0.0f;
      ctx.Output(_pinchOut)[h] = pinch[h] ? 1.0f : 0.0f;
      ctx.Output(_touchOut)[h] = touch[h] ? 1.0f : 0.0f;
    }
    std::array<double, 2> distance{};
    for (int h = 0; h < 2; ++h) {
      mochi::Real3 const d = object.GetTranslation() - tcp[h].GetTranslation();
      distance[h] = std::sqrt(static_cast<double>(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]));
    }
    ctx.Output(_nearest)[0] = static_cast<float>(std::min(distance[0], distance[1]));
    ctx.Output(_namedDistance)[0] = static_cast<float>(distance[_named]);
    mochi::Quaternion const inNamed = (mochi::Invert(tcp[_named]) * object).GetRotation();
    double const error = RotationAngle(inNamed, _goal);
    bool const alone = pinch[_named] && !touch[1 - _named];
    ctx.Output(_alone)[0] = alone ? 1.0f : 0.0f;
    ctx.Output(_handover)[0] = alone && !_handedOver ? 1.0f : 0.0f;
    _handedOver = _handedOver || alone;
    float const approach =
        alone ? 0.0f : static_cast<float>(1.0 - std::tanh(distance[_named] / _approachScale));
    ctx.Output(_approach)[0] = approach;
    ctx.Output(_bothPinch)[0] = pinch[0] && pinch[1] ? 1.0f : 0.0f;
    ctx.Output(_hover)[0] = approach > 0.5f ? 1.0f : 0.0f;
    double const gated = alone ? error : std::numbers::pi;
    ctx.Output(_error)[0] = static_cast<float>(error);
    ctx.Output(_gatedError)[0] = static_cast<float>(gated);
    WriteRotationRows(ctx.Output(_errorRotation), inNamed * _goal.GetConjugate());
    mochi::Quaternion const target = tcp[_named].GetRotation() * _goal;
    // The pose the reorientation terms score against: the target while the named holder alone
    // holds the object, else half a turn from the object's own rotation (error pi).
    mochi::Quaternion const halfTurn(1.0f, 0.0f, 0.0f, 0.0f);
    WritePose(
        ctx.Output(_pose),
        object.GetTranslation(),
        alone ? target : object.GetRotation() * halfTurn);
    WritePose(ctx.Output(_displayPose), tcp[_named].GetTranslation(), target);
    return gated;
  }

  static void WritePose(mochi::Span<float> out, mochi::Real3 const& t, mochi::Quaternion const& q) {
    WriteVec3(out, t);
    for (int i = 0; i < 4; ++i) {
      out[3 + i] = static_cast<float>(q.data[i]);
    }
  }

  void WriteTracker(StepContext& ctx) {
    ctx.Output(_holdProgress)[0] = static_cast<float>(_tracker.HoldCounter()) / _holdSteps;
    ctx.Output(_windowProgress)[0] = static_cast<float>(_tracker.WindowTimer()) / _switchDelay;
    ctx.Output(_reachCount)[0] = static_cast<float>(_tracker.ReachCount());
    ctx.Output(_inWindow)[0] = _tracker.InSuccessWindow() ? 1.0f : 0.0f;
    ctx.Output(_within)[0] = _tracker.WithinThreshold() ? 1.0f : 0.0f;
    ctx.Output(_holdCounter)[0] = static_cast<float>(_tracker.RewardHoldCounter());
    ctx.Output(_goalTimer)[0] = static_cast<float>(_tracker.GoalTimer());
  }

  GoalTracker _tracker;
  int _holdSteps = 1;
  int _switchDelay = 1;
  int _firstHolder = 1;
  bool _inSense = false;
  std::array<double, 2> _holdBand{};
  double _holdDistance = 0.0;
  double _releaseAngle = 0.0;
  double _releaseDistance = 0.0;
  double _approachScale = 0.1;
  std::vector<mochi::Quaternion> _relative;
  bool _handedOver = false;
  int _named = 1;
  std::vector<mochi::Quaternion> _goals;
  std::array<Holder, 2> _holders{};
  int _translation = -1;
  int _rotation = -1;
  int _step = -1;
  int _random = -1;
  int _pose = -1;
  int _displayPose = -1;
  int _error = -1;
  int _gatedError = -1;
  int _holder = -1;
  int _pinchOut = -1;
  int _touchOut = -1;
  int _inGrasp = -1;
  int _errorRotation = -1;
  int _nearest = -1;
  int _alone = -1;
  int _handover = -1;
  int _approach = -1;
  int _bothPinch = -1;
  int _hover = -1;
  int _namedDistance = -1;
  int _holdProgress = -1;
  int _windowProgress = -1;
  int _reachCount = -1;
  int _inWindow = -1;
  int _within = -1;
  int _holdCounter = -1;
  int _goalTimer = -1;
  mochi::Quaternion _goal{};
};

class IntervalPush final : public Component {
 public:
  static std::unique_ptr<Component> Make(BindContext& ctx) {
    auto const p = ctx.Params<IntervalPushParams>();
    if (!ctx.Failed() && p.object.empty()) {
      ctx.Fail("needs an object");
    }
    if (p.intervalS[0] <= 0.0 || p.intervalS[0] > p.intervalS[1]) {
      ctx.Fail("intervalS must be [lo, hi] with 0 < lo <= hi");
    }
    if (ctx.Failed()) {
      return nullptr;
    }
    auto push = std::make_unique<IntervalPush>();
    push->_object = ctx.Object(p.object);
    push->_interval = p.intervalS;
    push->_startS = p.startS;
    push->_minSpeed = p.minSpeed;
    push->_maxIncrease = p.maxSpeedIncrease;
    for (auto [name, feature] :
         {std::pair{&p.ramp, &push->_ramp}, std::pair{&p.scale, &push->_scale}}) {
      if (*name) {
        *feature = ctx.Feature(**name);
      }
    }
    push->_dt = ctx.ControlDt();
    push->_step = ctx.Feature(names::kEpisodeStep);
    push->_random = ctx.Random(kPushKey);
    push->_direction = ctx.Output(kDirectionOutput, 3);
    push->_velocity = ctx.Output(kVelocityOutput, 6);
    return ctx.Failed() ? nullptr : std::move(push);
  }

  void Reset(StepContext& ctx) override {
    uint64_t state = ctx.Random(_random, 0);
    _timer = robotics::Uniform(state, _interval[0], _interval[1]);
    WriteVec3(ctx.Output(_direction), {});
    mochi::Span<float> const velocity = ctx.Output(_velocity);
    std::fill(velocity.begin(), velocity.end(), 0.0f);
  }

  void Advance(StepContext& ctx) override {
    _timer -= _dt;
    if (_timer > 1e-6) {
      return;
    }
    int const step = static_cast<int>(ctx.Feature(_step)[0]);
    uint64_t state = ctx.Random(_random, step);
    _timer = robotics::Uniform(state, _interval[0], _interval[1]);
    if (step * _dt < _startS) {
      return;
    }
    double const ramp = _ramp >= 0 ? ctx.Feature(_ramp)[0] : 1.0;
    double const scale = _scale >= 0 ? ctx.Feature(_scale)[0] : 1.0;
    double const curriculum = ramp * scale;
    double const maxSpeed = _minSpeed + _maxIncrease;
    std::array<double, 3> direction{
        robotics::Normal(state), robotics::Normal(state), robotics::Normal(state)};
    double const norm = std::max(
        std::sqrt(
            direction[0] * direction[0] + direction[1] * direction[1] +
            direction[2] * direction[2]),
        1e-9);
    double const speed = curriculum * robotics::Uniform(state, _minSpeed, maxSpeed);
    mochi::Span<float> const directionOut = ctx.Output(_direction);
    mochi::Span<float> const velocityOut = ctx.Output(_velocity);
    for (int i = 0; i < 3; ++i) {
      directionOut[i] = static_cast<float>(direction[i] / norm);
      velocityOut[i] = static_cast<float>(direction[i] / norm * speed);
    }
    if (speed != 0.0) {
      ctx.Push(_object, ReadVec3(velocityOut));
    }
  }

 private:
  int _object = -1;
  std::array<double, 2> _interval{};
  double _startS = 0.0;
  double _minSpeed = 0.0;
  double _maxIncrease = 0.0;
  int _ramp = -1;
  int _scale = -1;
  double _dt = 0.0;
  int _step = -1;
  int _random = -1;
  int _direction = -1;
  int _velocity = -1;
  double _timer = 0.0;
};

class PalmTilt final : public Component {
 public:
  static std::unique_ptr<Component> Make(BindContext& ctx) {
    auto const p = ctx.Params<PalmTiltParams>();
    std::array<double, 3> const& axis = p.axis;
    double const norm = std::sqrt(axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]);
    if (ctx.Failed()) {
      return nullptr;
    }
    if (!(norm > 0.0) || p.object.empty() == p.pivot.has_value() || p.pitch[0] > p.pitch[1]) {
      ctx.Fail("needs a nonzero axis, pitch [lo, hi] and both or neither of object and pivot");
      return nullptr;
    }
    auto tilt = std::make_unique<PalmTilt>();
    tilt->_pitch = p.pitch;
    tilt->_gravity = p.gravity;
    auto const r = [&p](int k) { return static_cast<mochi::real>(p.root[k]); };
    tilt->_root = mochi::ToMatrix3x3(mochi::Normalize(mochi::Quaternion(r(0), r(1), r(2), r(3))));
    for (int i = 0; i < 3; ++i) {
      tilt->_axis[i] = static_cast<mochi::real>(axis[i] / norm);
    }
    if (p.pivot) {
      tilt->_object = ctx.Object(p.object);
      tilt->_translation = ctx.Feature(names::FeatureOf(p.object, names::kTranslationFromBase));
      tilt->_rotation = ctx.Feature(names::FeatureOf(p.object, names::kRotationFromBaseQuat));
      tilt->_pivot = {
          static_cast<mochi::real>((*p.pivot)[0]),
          static_cast<mochi::real>((*p.pivot)[1]),
          static_cast<mochi::real>((*p.pivot)[2])};
    }
    if (p.scale) {
      tilt->_scale = ctx.Feature(*p.scale);
    }
    tilt->_down = ctx.Feature(names::kGravityFromBase);
    if (p.keepOnRestore) {
      // The restoring event's output: it binds only when that event is listed before this one.
      (void)ctx.Feature(p.restoredBy + ".time");
      tilt->_keepOnRestore = true;
    }
    tilt->_random = ctx.Random(kPitchKey);
    tilt->_pitchOut = ctx.Output(kPitchOutput, 1);
    tilt->_rotationOut = ctx.Output(kRotationOutput, 6);
    return ctx.Failed() ? nullptr : std::move(tilt);
  }

  void Reset(StepContext& ctx) override {
    // The reset restored the scene's own gravity.
    mochi::Real3 const down = ReadVec3(ctx.Feature(_down));
    if (_keepOnRestore && ctx.Restored()) {
      KeepRecorded(ctx, down);
      return;
    }
    uint64_t state = ctx.Random(_random, 0);
    double const pitch = robotics::Uniform(state, _pitch[0], _pitch[1]);
    mochi::Matrix3x3r const rotation = AxisAngleMatrix(_axis, pitch);

    double const length = std::sqrt(down[0] * down[0] + down[1] * down[1] + down[2] * down[2]);
    double const magnitude = _scale >= 0 ? _gravity * ctx.Feature(_scale)[0] : _gravity;
    double const scale = magnitude / std::max(length, 1e-12);
    mochi::Real3 gravity = mochi::DotVecMat(down, rotation);
    for (mochi::real& g : gravity) {
      g = static_cast<mochi::real>(g * scale);
    }
    ctx.SetGravity(gravity);

    if (_object >= 0) {
      mochi::TransformRT pose = ReadPose(ctx, _translation, _rotation);
      mochi::Real3 const offset = mochi::DotVecMat(pose.GetTranslation() - _pivot, rotation);
      pose.SetTranslation(offset + _pivot);
      ctx.Place(_object, pose);
    }

    WriteOutputs(ctx, pitch, rotation);
  }

 private:
  /* A restored episode's tilt: the recorded gravity, and the outputs of the pitch that turns the
     scene's own gravity direction `down` into it; the restored object stays as it is. */
  void KeepRecorded(StepContext& ctx, mochi::Real3 const& down) {
    std::optional<mochi::Real3> const recorded = ctx.RestoredGravity();
    if (!recorded) {
      ctx.Fail(
          "keepOnRestore needs the restored episode's recorded gravity (the recording's "
          "scene.gravity property, written by superdex_record_episodes); re-record its bank");
      return;
    }
    ctx.SetGravity(*recorded);
    // Gravity is R(axis, pitch)ᵀ down: the pitch turns the recorded direction into down, about
    // the axis (both taken in the plane normal to it).
    auto const inPlane = [this](mochi::Real3 const& v) {
      double const along = v[0] * _axis[0] + v[1] * _axis[1] + v[2] * _axis[2];
      return mochi::Real3{
          static_cast<mochi::real>(v[0] - along * _axis[0]),
          static_cast<mochi::real>(v[1] - along * _axis[1]),
          static_cast<mochi::real>(v[2] - along * _axis[2])};
    };
    mochi::Real3 const g = inPlane(*recorded);
    mochi::Real3 const d = inPlane(down);
    mochi::Real3 const cross{
        g[1] * d[2] - g[2] * d[1], g[2] * d[0] - g[0] * d[2], g[0] * d[1] - g[1] * d[0]};
    double const sine = cross[0] * _axis[0] + cross[1] * _axis[1] + cross[2] * _axis[2];
    double const cosine = g[0] * d[0] + g[1] * d[1] + g[2] * d[2];
    double const pitch = std::atan2(sine, cosine);
    WriteOutputs(ctx, pitch, AxisAngleMatrix(_axis, pitch));
  }

  void WriteOutputs(StepContext& ctx, double pitch, mochi::Matrix3x3r const& rotation) const {
    ctx.Output(_pitchOut)[0] = static_cast<float>(pitch);
    mochi::Span<float> const rows = ctx.Output(_rotationOut);
    for (int r = 1; r < 3; ++r) {
      for (int c = 0; c < 3; ++c) {
        double v = 0.0;
        for (int k = 0; k < 3; ++k) {
          v += _root[r][k] * rotation[k][c];
        }
        rows[3 * (r - 1) + c] = static_cast<float>(v);
      }
    }
  }

  std::array<double, 2> _pitch{};
  mochi::Real3 _axis{};
  mochi::Matrix3x3r _root{};
  double _gravity = 0.0;
  int _object = -1;
  int _translation = -1;
  int _rotation = -1;
  mochi::Real3 _pivot{};
  int _scale = -1;
  int _down = -1;
  int _random = -1;
  int _pitchOut = -1;
  int _rotationOut = -1;
  bool _keepOnRestore = false;
};

class ObjectSupportFadeout final : public Component {
 public:
  static std::unique_ptr<Component> Make(BindContext& ctx) {
    auto const p = ctx.Params<ObjectSupportFadeoutParams>();
    if (ctx.Failed()) {
      return nullptr;
    }
    if (p.steps < 1) {
      ctx.Fail("steps must be at least 1");
      return nullptr;
    }
    auto support = std::make_unique<ObjectSupportFadeout>();
    support->_object = ctx.Object(p.object);
    support->_steps = p.steps;
    support->_fraction = ctx.Output(kFractionOutput, 1);
    return ctx.Failed() ? nullptr : std::move(support);
  }

  void Reset(StepContext& ctx) override {
    _step = 0;
    Hold(ctx);
  }

  void Advance(StepContext& ctx) override {
    if (_step < _steps) {
      ++_step;
      Hold(ctx);
    }
  }

 private:
  /* Holds up the fraction of the object's weight left after `_step` of `_steps` steps. */
  void Hold(StepContext& ctx) {
    double const fraction = 1.0 - static_cast<double>(_step) / _steps;
    ctx.Support(_object, fraction);
    ctx.Output(_fraction)[0] = static_cast<float>(fraction);
  }

  int _object = -1;
  int _steps = 1;
  int _fraction = -1;
  int _step = 0;
};

class ConstraintScale final : public Component {
 public:
  static std::unique_ptr<Component> Make(BindContext& ctx) {
    auto const p = ctx.Params<ConstraintScaleParams>();
    if (ctx.Failed()) {
      return nullptr;
    }
    auto scale = std::make_unique<ConstraintScale>();
    scale->_object = ctx.Object(p.object);
    scale->_scale = ctx.Feature(p.scale);
    scale->_scaleOut = ctx.Output(kScaleOutput, 1);
    return ctx.Failed() ? nullptr : std::move(scale);
  }

  void Reset(StepContext& ctx) override {
    float const scale = ctx.Feature(_scale)[0];
    ctx.ScaleConstraints(_object, scale);
    ctx.Output(_scaleOut)[0] = scale;
  }

 private:
  int _object = -1;
  int _scale = -1;
  int _scaleOut = -1;
};

class PoseFromStart final : public Component {
 public:
  static std::unique_ptr<Component> Make(BindContext& ctx) {
    auto const p = ctx.Params<PoseFromStartParams>();
    if (!ctx.Failed() && p.object.empty()) {
      ctx.Fail("needs an object");
    }
    if (ctx.Failed()) {
      return nullptr;
    }
    auto pose = std::make_unique<PoseFromStart>();
    // The task root's frame is the world.
    std::string const root{names::kTaskRoot};
    pose->_translation =
        ctx.Feature(names::FeatureOf(p.object, std::string{names::kTranslationInPrefix} + root));
    pose->_rotation = ctx.Feature(
        names::FeatureOf(p.object, std::string{names::kRotationInPrefix} + root + ".quat"));
    pose->_translationOut = ctx.Output(kTranslationOutput, 3);
    pose->_rotationOut = ctx.Output(kRotationOutput, 6);
    pose->_angleOut = ctx.Output(kAngleOutput, 1);
    return ctx.Failed() ? nullptr : std::move(pose);
  }

  void Reset(StepContext& ctx) override {
    _start = ReadPose(ctx, _translation, _rotation);
    _capture = true;
    Sense(ctx);
  }

  void Update(StepContext& ctx) override {
    if (_capture) {
      _start = ReadPose(ctx, _translation, _rotation);
      _capture = false;
      Sense(ctx);
    }
  }

  void Sense(StepContext& ctx) override {
    mochi::TransformRT const now = ReadPose(ctx, _translation, _rotation);
    WriteVec3(ctx.Output(_translationOut), now.GetTranslation() - _start.GetTranslation());
    mochi::Quaternion const turn = _start.GetRotation().GetConjugate() * now.GetRotation();
    mochi::Matrix3x3r const relative = mochi::ToMatrix3x3(turn);
    mochi::Span<float> const rows = ctx.Output(_rotationOut);
    for (int r = 1; r < 3; ++r) {
      for (int c = 0; c < 3; ++c) {
        rows[3 * (r - 1) + c] = static_cast<float>(relative[r][c]);
      }
    }
    double const sine = std::sqrt(
        turn.data[0] * turn.data[0] + turn.data[1] * turn.data[1] + turn.data[2] * turn.data[2]);
    ctx.Output(_angleOut)[0] = static_cast<float>(2.0 * std::atan2(sine, std::abs(turn.data[3])));
  }

 private:
  int _translation = -1;
  int _rotation = -1;
  int _translationOut = -1;
  int _rotationOut = -1;
  int _angleOut = -1;
  mochi::TransformRT _start{};
  bool _capture = false;
};

} // namespace

void RegisterReorientComponents(LabKinds& kinds) {
  kinds.Register(ComponentKind{.name = kOrientationGoal, .make = &OrientationGoal::Make});
  kinds.Register(
      ComponentKind{.name = kInGraspOrientationGoal, .make = &InGraspOrientationGoal::Make});
  kinds.Register(
      ComponentKind{.name = kIntervalPush, .make = &IntervalPush::Make, /*event*/ .event = true});
  kinds.Register(
      ComponentKind{.name = kPalmTilt, .make = &PalmTilt::Make, /*event*/ .event = true});
  kinds.Register(ComponentKind{kObjectSupportFadeout, &ObjectSupportFadeout::Make, /*event*/ true});
  kinds.Register(ComponentKind{kPoseFromStart, &PoseFromStart::Make, /*event*/ true});
  kinds.Register(ComponentKind{kConstraintScale, &ConstraintScale::Make, /*event*/ true});
}

} // namespace superdex::lab
