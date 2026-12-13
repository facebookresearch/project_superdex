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

// Portions adapted from wuji-mjlab (https://github.com/wuji-technology/wuji-mjlab, release
// v2026.9.27), src/wuji_mjlab/tasks/reorient/mdp/rewards.py, cage.py and curriculums.py
// (tolerance_linear, the action-rate and high-frequency action penalties, the cage escape rule,
// and the adaptive-episode, success and linear-progress curricula), licensed under the Apache
// License, Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0).
// Copyright 2026 Wuji Technology Co., Ltd.
// Modified by Meta Platforms, Inc. and affiliates. wuji-mjlab's NOTICE is in
// superdex_lab/thirdparty_licenses/wuji-mjlab/NOTICE.

#include "reorient_terms.h"
#include "reorient_names.h"

#include <superdex_lab/lab_kinds.h>
#include <superdex_lab/names.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <memory>
#include <numbers>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace superdex::lab {

namespace {

// The reorientation terms and curricula.
constexpr std::string_view kOrientationAlignment = "orientation_alignment";
constexpr std::string_view kHandPosePenalty = "hand_pose_penalty";
constexpr std::string_view kActionRateCombined = "action_rate_combined";
constexpr std::string_view kActionHighFreqPenalty = "action_high_freq_penalty";
constexpr std::string_view kTorquePenalty = "torque_penalty";
constexpr std::string_view kTipSlidePenalty = "tip_slide_penalty";
constexpr std::string_view kCageEscapePenalty = "cage_escape_penalty";
constexpr std::string_view kPositionHingePenalty = "position_hinge_penalty";
constexpr std::string_view kFingerSelfCollisionPenalty = "finger_self_collision_penalty";
constexpr std::string_view kHoldEscalation = "hold_escalation";
constexpr std::string_view kPalmDetachReward = "palm_detach_reward";
constexpr std::string_view kPalmDetachFrequency = "palm_detach_frequency";
constexpr std::string_view kCurriculumProgress = "curriculum_progress";
constexpr std::string_view kCageEscapeFrequency = "cage_escape_frequency";
constexpr std::string_view kActionDeltaRms = "action_delta_rms";
constexpr std::string_view kCubeSurvivalSteps = "cube_survival_steps";
constexpr std::string_view kFingerCollisionFrequency = "finger_collision_frequency";
constexpr std::string_view kFingertipContactCount = "fingertip_contact_count";
constexpr std::string_view kJointVelRms = "joint_vel_rms";
constexpr std::string_view kSuccessInterval = "success_interval";
constexpr std::string_view kCubeHeightAbovePalm = "cube_height_above_palm";
constexpr std::string_view kAdaptiveEpisodeCurriculum = "adaptive_episode_curriculum";
constexpr std::string_view kReorientSuccessCurriculum = "reorient_success_curriculum";
constexpr std::string_view kLinearProgress = "linear_progress";

} // namespace

namespace reorient {
namespace {

/* The reorientation terms' params (see reorient_terms.h). */
struct OrientationAlignmentParams {
  std::string object;
  std::string command;
  double bound = 0.2;
  double margin = std::numbers::pi;

  MOCHI_STRUCT_BEGIN(superdex::lab::reorient::OrientationAlignmentParams)
  MOCHI_FIELD(object)
  MOCHI_FIELD(command)
  MOCHI_FIELD(bound)
  MOCHI_FIELD(margin)
  MOCHI_STRUCT_END()
};

struct JointsParams {
  std::string joints;

  MOCHI_STRUCT_BEGIN(superdex::lab::reorient::JointsParams)
  MOCHI_FIELD(joints)
  MOCHI_STRUCT_END()
};

struct TipSlidePenaltyParams {
  std::string tips;
  std::string object;
  std::vector<std::string> contacts;
  double contactThreshold = 0.0;

  MOCHI_STRUCT_BEGIN(superdex::lab::reorient::TipSlidePenaltyParams)
  MOCHI_FIELD(tips)
  MOCHI_FIELD(object)
  MOCHI_FIELD(contacts)
  MOCHI_FIELD(contactThreshold)
  MOCHI_STRUCT_END()
};

struct PositionHingePenaltyParams {
  std::string feature;
  std::array<double, 3> nominal{0.0, 0.0, 0.0};
  double deadband = 0.0;

  MOCHI_STRUCT_BEGIN(superdex::lab::reorient::PositionHingePenaltyParams)
  MOCHI_FIELD(feature)
  MOCHI_FIELD(nominal) MOCHI_ATTRIBUTE(Units("m"));
  MOCHI_FIELD(deadband) MOCHI_ATTRIBUTE(Units("m"));
  MOCHI_STRUCT_END()
};

struct CageEscapePenaltyParams {
  std::string object;
  std::string links;
  std::optional<int> upAxis;
  double margin = 0.01;
  double upMargin = 0.03;
  double maxOutsideSteps = 10.0;
  double dropScale = 4.0;
  double counterDecayRate = 0.5;
  double maxCount = 15.0;

  MOCHI_STRUCT_BEGIN(superdex::lab::reorient::CageEscapePenaltyParams)
  MOCHI_FIELD(object)
  MOCHI_FIELD(links)
  MOCHI_FIELD(upAxis)
  MOCHI_FIELD(margin)
  MOCHI_FIELD(upMargin)
  MOCHI_FIELD(maxOutsideSteps)
  MOCHI_FIELD(dropScale)
  MOCHI_FIELD(counterDecayRate)
  MOCHI_FIELD(maxCount)
  MOCHI_STRUCT_END()
};

struct ContactsParams {
  std::vector<std::string> contacts;

  MOCHI_STRUCT_BEGIN(superdex::lab::reorient::ContactsParams)
  MOCHI_FIELD(contacts)
  MOCHI_STRUCT_END()
};

struct CommandParams {
  std::string command;

  MOCHI_STRUCT_BEGIN(superdex::lab::reorient::CommandParams)
  MOCHI_FIELD(command)
  MOCHI_STRUCT_END()
};

struct PalmDetachParams {
  std::string palm;
  std::string distal;

  MOCHI_STRUCT_BEGIN(superdex::lab::reorient::PalmDetachParams)
  MOCHI_FIELD(palm)
  MOCHI_FIELD(distal)
  MOCHI_STRUCT_END()
};

struct CounterParams {
  std::string counter;

  MOCHI_STRUCT_BEGIN(superdex::lab::reorient::CounterParams)
  MOCHI_FIELD(counter)
  MOCHI_STRUCT_END()
};

struct CubeHeightAbovePalmParams {
  std::string object;
  std::optional<int> upAxis;

  MOCHI_STRUCT_BEGIN(superdex::lab::reorient::CubeHeightAbovePalmParams)
  MOCHI_FIELD(object)
  MOCHI_FIELD(upAxis)
  MOCHI_STRUCT_END()
};

struct AdaptiveEpisodeParams {
  double targetSteps = 800.0;
  double incRate = 0.1;
  double decRate = 0.2;
  double minScale = 0.05;
  double dropGamma = 1.0;
  std::optional<std::array<double, 2>> floorSteps;

  MOCHI_STRUCT_BEGIN(superdex::lab::reorient::AdaptiveEpisodeParams)
  MOCHI_FIELD(targetSteps)
  MOCHI_FIELD(incRate)
  MOCHI_FIELD(decRate)
  MOCHI_FIELD(minScale)
  MOCHI_FIELD(dropGamma)
  MOCHI_FIELD(floorSteps)
  MOCHI_STRUCT_END()
};

struct ReorientSuccessParams {
  std::string command;
  double countThreshold = 3.0;
  double deltaPerLoop = 0.01;

  MOCHI_STRUCT_BEGIN(superdex::lab::reorient::ReorientSuccessParams)
  MOCHI_FIELD(command)
  MOCHI_FIELD(countThreshold)
  MOCHI_FIELD(deltaPerLoop)
  MOCHI_STRUCT_END()
};

struct LinearProgressParams {
  int64_t warmupSteps = 0;
  int64_t rampupSteps = 0;

  MOCHI_STRUCT_BEGIN(superdex::lab::reorient::LinearProgressParams)
  MOCHI_FIELD(warmupSteps)
  MOCHI_FIELD(rampupSteps)
  MOCHI_STRUCT_END()
};

} // namespace
} // namespace reorient

namespace {

using namespace reorient;

/* Whether `axis` is set to 0, 1 or 2. */
bool IsAxis(std::optional<int> axis) {
  return axis && *axis >= 0 && *axis <= 2;
}

/* The features `names` names, each `width` wide; fails the bind for none. */
std::vector<int> FeatureList(TermBind& bind, std::vector<std::string> const& names, int width) {
  std::vector<int> ids;
  ids.reserve(names.size());
  for (std::string const& name : names) {
    ids.push_back(bind.Feature(name, width));
  }
  if (ids.empty()) {
    bind.Fail("needs \"contacts\": a list of features");
  }
  return ids;
}

using mochi::Span;

double SquaredNorm(Span<float const> v) {
  double sum = 0.0;
  for (float x : v) {
    sum += static_cast<double>(x) * x;
  }
  return sum;
}

double Rms(Span<float const> v) {
  return v.empty() ? 0.0 : std::sqrt(SquaredNorm(v) / static_cast<double>(v.size()));
}

/* mjlab's quat_error_magnitude of two (x, y, z, w) rotations: the angle of q1 q2*. */
double QuatErrorMagnitude(Span<float const> q1, Span<float const> q2) {
  double const ax = q1[0], ay = q1[1], az = q1[2], aw = q1[3];
  double const bx = -q2[0], by = -q2[1], bz = -q2[2], bw = q2[3];
  double const w = aw * bw - ax * bx - ay * by - az * bz;
  double const x = aw * bx + ax * bw + ay * bz - az * by;
  double const y = aw * by - ax * bz + ay * bw + az * bx;
  double const z = aw * bz + ax * by - ay * bx + az * bw;
  return 2.0 * std::atan2(std::sqrt(x * x + y * y + z * z), std::abs(w));
}

/* wuji-mjlab's tolerance_linear over bounds (0, bound). */
double ToleranceLinear(double value, double bound, double margin) {
  bool const inside = value >= 0.0 && value <= bound;
  if (margin <= 0.0) {
    return inside ? 1.0 : 0.0;
  }
  double const d = std::max({0.0 - value, value - bound, 0.0});
  return inside ? 1.0 : std::max(1.0 - d / margin, 0.0);
}

class OrientationAlignment final : public Term {
 public:
  static std::unique_ptr<Term> Make(TermBind& bind) {
    auto const p = bind.Params<OrientationAlignmentParams>();
    if (!bind.Failed() && (p.object.empty() || p.command.empty())) {
      bind.Fail("needs an object and a command");
    }
    if (bind.Failed()) {
      return nullptr;
    }
    auto term = std::make_unique<OrientationAlignment>();
    term->_bound = p.bound;
    term->_margin = p.margin;
    term->_object = bind.Feature(names::FeatureOf(p.object, names::kRotationFromBaseQuat), 4);
    term->_goal = bind.Feature(names::FeatureOf(p.command, kPoseOutput), 7);
    return term;
  }
  [[nodiscard]] double Value(TermView const& view, Span<float> /*state*/) const override {
    Span<float const> const goal = view.Feature(_goal);
    double const error =
        QuatErrorMagnitude(view.Feature(_object), {goal.data() + 3, std::size_t{4}});
    return ToleranceLinear(error, _bound, _margin);
  }

 private:
  int _object = -1;
  int _goal = -1;
  double _bound = 0.0;
  double _margin = 0.0;
};

/* The sum of the squares of one feature's values. */
class SumOfSquares final : public Term {
 public:
  static std::unique_ptr<Term> HandPose(TermBind& bind) {
    return Of(bind, names::kJointsFromInitial);
  }
  static std::unique_ptr<Term> Torque(TermBind& bind) {
    return Of(bind, names::kEffort);
  }
  [[nodiscard]] double Value(TermView const& view, Span<float> /*state*/) const override {
    return SquaredNorm(view.Feature(_feature));
  }

 private:
  /* The joints' feature `feature`. */
  static std::unique_ptr<Term> Of(TermBind& bind, std::string_view feature) {
    auto const p = bind.Params<JointsParams>();
    if (!bind.Failed() && p.joints.empty()) {
      bind.Fail("needs joints");
    }
    if (bind.Failed()) {
      return nullptr;
    }
    auto term = std::make_unique<SumOfSquares>();
    term->_feature = bind.Feature(names::FeatureOf(p.joints, feature));
    return term;
  }
  int _feature = -1;
};

class ActionRateCombined final : public Term {
 public:
  static std::unique_ptr<Term> Make(TermBind& bind) {
    auto term = std::make_unique<ActionRateCombined>();
    term->_action = bind.Feature(names::kAction, &term->_width);
    bind.State(2 * term->_width);
    return term;
  }
  [[nodiscard]] double Value(TermView const& view, Span<float> state) const override {
    Span<float const> const action = view.Feature(_action);
    float* const prev = state.data();
    float* const prevPrev = state.data() + _width;
    double first = 0.0;
    double second = 0.0;
    for (int i = 0; i < _width; ++i) {
      double const d1 = static_cast<double>(action[i]) - prev[i];
      double const d2 = static_cast<double>(action[i]) - 2.0 * prev[i] + prevPrev[i];
      first += d1 * d1;
      second += d2 * d2;
      prevPrev[i] = prev[i];
      prev[i] = action[i];
    }
    return first + second;
  }

 private:
  int _action = -1;
  int _width = 0;
};

class ActionHighFreqPenalty final : public Term {
 public:
  static std::unique_ptr<Term> Make(TermBind& bind) {
    auto const p = bind.Params<JointsParams>();
    if (!bind.Failed() && p.joints.empty()) {
      bind.Fail("needs joints");
    }
    if (bind.Failed()) {
      return nullptr;
    }
    auto term = std::make_unique<ActionHighFreqPenalty>();
    term->_targets = bind.Feature(names::FeatureOf(p.joints, names::kJointTarget), &term->_width);
    bind.State(2 * term->_width + 1);
    return term;
  }
  [[nodiscard]] double Value(TermView const& view, Span<float> state) const override {
    Span<float const> const c = view.Feature(_targets);
    float* const c1 = state.data();
    float* const c2 = state.data() + _width;
    float& age = state[2 * _width];
    double penalty = 0.0;
    for (int i = 0; i < _width; ++i) {
      double const jerk = static_cast<double>(c[i]) - 2.0 * c1[i] + c2[i];
      penalty += jerk * jerk;
      c2[i] = c1[i];
      c1[i] = c[i];
    }
    bool const kept = age >= 2.0f;
    age += 1.0f;
    return kept ? penalty : 0.0;
  }

 private:
  int _targets = -1;
  int _width = 0;
};

class TipSlidePenalty final : public Term {
 public:
  static std::unique_ptr<Term> Make(TermBind& bind) {
    auto const p = bind.Params<TipSlidePenaltyParams>();
    if (!bind.Failed() && (p.tips.empty() || p.object.empty())) {
      bind.Fail("needs tips and an object");
    }
    auto term = std::make_unique<TipSlidePenalty>();
    term->_threshold = p.contactThreshold;
    term->_contacts = FeatureList(bind, p.contacts, 1);
    if (bind.Failed()) {
      return nullptr;
    }
    term->_tips = bind.Feature(
        names::FeatureOf(p.tips, names::kLinearVelocityFromBase),
        3 * static_cast<int>(term->_contacts.size()));
    term->_object = bind.Feature(names::FeatureOf(p.object, names::kLinearVelocityFromBase), 3);
    return term;
  }
  [[nodiscard]] double Value(TermView const& view, Span<float> /*state*/) const override {
    Span<float const> const tips = view.Feature(_tips);
    Span<float const> const object = view.Feature(_object);
    double sum = 0.0;
    for (std::size_t f = 0; f < _contacts.size(); ++f) {
      if (!(view.Feature(_contacts[f])[0] > _threshold)) {
        continue;
      }
      double squared = 0.0;
      for (std::size_t i = 0; i < 3; ++i) {
        double const d = static_cast<double>(tips[3 * f + i]) - object[i];
        squared += d * d;
      }
      sum += std::sqrt(squared);
    }
    return sum;
  }

 private:
  int _tips = -1;
  int _object = -1;
  std::vector<int> _contacts;
  double _threshold = 0.0;
};

/* wuji-mjlab's `_compute_cage_aabb_escape_in_palm`: how far `point` lies outside the box around
   the (x, y, z) triples of `bodies`, `margin` wider on every side but the top of `upAxis`, which
   ends `upMargin` above the highest body. */
double CageEscape(
    Span<float const> point,
    Span<float const> bodies,
    double margin,
    int upAxis,
    double upMargin) {
  double escape = 0.0;
  for (std::size_t i = 0; i < 3; ++i) {
    double lo = bodies[i];
    double hi = bodies[i];
    for (std::size_t b = i; b < bodies.size(); b += 3) {
      lo = std::min(lo, static_cast<double>(bodies[b]));
      hi = std::max(hi, static_cast<double>(bodies[b]));
    }
    lo -= margin;
    hi += static_cast<int>(i) == upAxis ? upMargin : margin;
    escape += std::max(lo - point[i], 0.0) + std::max(point[i] - hi, 0.0);
  }
  return escape;
}

/* How far a 3-vector feature (e.g. "cube.translation_from_base", the cube's position in the palm
   frame) lies from `nominal` beyond a `deadband` ball: max(0, ||feature - nominal|| - deadband), in
   the feature's units; 0 inside the ball. A penalty with a negative weight. */
class PositionHingePenalty final : public Term {
 public:
  static std::unique_ptr<Term> Make(TermBind& bind) {
    auto const p = bind.Params<PositionHingePenaltyParams>();
    if (!bind.Failed() && (p.feature.empty() || !(p.deadband >= 0.0))) {
      bind.Fail("needs a feature and a deadband >= 0");
    }
    if (bind.Failed()) {
      return nullptr;
    }
    auto term = std::make_unique<PositionHingePenalty>();
    term->_feature = bind.Feature(p.feature, 3);
    term->_nominal = p.nominal;
    term->_deadband = p.deadband;
    return bind.Failed() ? nullptr : std::move(term);
  }

  [[nodiscard]] double Value(TermView const& view, Span<float> /*state*/) const override {
    Span<float const> const f = view.Feature(_feature);
    double sum = 0.0;
    for (std::size_t i = 0; i < 3; ++i) {
      double const d = static_cast<double>(f[i]) - _nominal[i];
      sum += d * d;
    }
    return std::max(std::sqrt(sum) - _deadband, 0.0);
  }

 private:
  int _feature = -1;
  std::array<double, 3> _nominal{0.0, 0.0, 0.0};
  double _deadband = 0.0;
};

class CageEscapePenalty final : public Term {
 public:
  static std::unique_ptr<Term> Make(TermBind& bind) {
    auto const p = bind.Params<CageEscapePenaltyParams>();
    if (!bind.Failed() && (p.object.empty() || p.links.empty() || !IsAxis(p.upAxis))) {
      bind.Fail("needs an object, links and an upAxis 0, 1 or 2");
    }
    auto term = std::make_unique<CageEscapePenalty>();
    term->_upAxis = p.upAxis.value_or(0);
    term->_margin = p.margin;
    term->_upMargin = p.upMargin;
    term->_maxOutsideSteps = std::max(p.maxOutsideSteps, 1.0);
    term->_dropScale = p.dropScale;
    term->_decay = p.counterDecayRate;
    term->_maxCount = p.maxCount;
    if (term->_maxCount < term->_maxOutsideSteps) {
      bind.Fail("maxCount below maxOutsideSteps: the counter could never reach the drop limit");
    }
    if (bind.Failed()) {
      return nullptr;
    }
    term->_object = bind.Feature(names::FeatureOf(p.object, names::kTranslationFromBase), 3);
    int width = 0;
    // A link glob, or a link set's feature (e.g. a hand's "end_effector.groups.cage").
    std::string const set =
        p.links.starts_with("end_effector.") ? p.links : std::string{names::kLinksPrefix} + p.links;
    term->_links = bind.Feature(names::FeatureOf(set, names::kTranslationFromBase), &width);
    if (width < 3) {
      bind.Fail("the cage needs at least one link");
    }
    bind.State(1);
    return term;
  }
  [[nodiscard]] double Value(TermView const& view, Span<float> state) const override {
    bool const outside =
        CageEscape(view.Feature(_object), view.Feature(_links), _margin, _upAxis, _upMargin) > 0.0;
    double counter = state[0];
    counter = std::min(outside ? counter + 1.0 : std::max(counter - _decay, 0.0), _maxCount);
    state[0] = static_cast<float>(counter);
    return outside ? counter / _maxOutsideSteps * _dropScale : 0.0;
  }

 private:
  int _object = -1;
  int _links = -1;
  int _upAxis = 0;
  double _margin = 0.0;
  double _upMargin = 0.0;
  double _maxOutsideSteps = 1.0;
  double _dropScale = 0.0;
  double _decay = 0.0;
  double _maxCount = 0.0;
};

/* Terms over a list of contact features: their sum, whether any is above 0, how many are. */
class Contacts final : public Term {
 public:
  enum class Reduce : uint8_t { Sum, Any, Count };
  template <Reduce R>
  static std::unique_ptr<Term> Make(TermBind& bind) {
    auto const p = bind.Params<ContactsParams>();
    auto term = std::make_unique<Contacts>();
    term->_reduce = R;
    term->_contacts = FeatureList(bind, p.contacts, 1);
    return bind.Failed() ? nullptr : std::move(term);
  }
  [[nodiscard]] double Value(TermView const& view, Span<float> /*state*/) const override {
    double sum = 0.0;
    int count = 0;
    for (int id : _contacts) {
      double const value = view.Feature(id)[0];
      sum += value;
      count += value > 0.0 ? 1 : 0;
    }
    switch (_reduce) {
      case Reduce::Sum:
        return sum;
      case Reduce::Any:
        return count > 0 ? 1.0 : 0.0;
      case Reduce::Count:
        return count;
    }
    return 0.0;
  }

 private:
  Reduce _reduce = Reduce::Sum;
  std::vector<int> _contacts;
};

class HoldEscalation final : public Term {
 public:
  static std::unique_ptr<Term> Make(TermBind& bind) {
    auto const p = bind.Params<CommandParams>();
    if (!bind.Failed() && p.command.empty()) {
      bind.Fail("needs a command");
    }
    if (bind.Failed()) {
      return nullptr;
    }
    auto term = std::make_unique<HoldEscalation>();
    term->_window = bind.Feature(names::FeatureOf(p.command, kInSuccessWindowOutput), 1);
    term->_within = bind.Feature(names::FeatureOf(p.command, kWithinThresholdOutput), 1);
    term->_counter = bind.Feature(names::FeatureOf(p.command, kRewardHoldCounterOutput), 1);
    return term;
  }
  [[nodiscard]] double Value(TermView const& view, Span<float> /*state*/) const override {
    bool const held = view.Feature(_window)[0] > 0.0f && view.Feature(_within)[0] > 0.0f;
    return held ? view.Feature(_counter)[0] : 0.0;
  }

 private:
  int _window = -1;
  int _within = -1;
  int _counter = -1;
};

class PalmDetach final : public Term {
 public:
  static std::unique_ptr<Term> Make(TermBind& bind) {
    auto const p = bind.Params<PalmDetachParams>();
    if (!bind.Failed() && (p.palm.empty() || p.distal.empty())) {
      bind.Fail("needs a palm and a distal feature");
    }
    if (bind.Failed()) {
      return nullptr;
    }
    auto term = std::make_unique<PalmDetach>();
    term->_palm = bind.Feature(p.palm, 1);
    term->_distal = bind.Feature(p.distal, 1);
    return term;
  }
  [[nodiscard]] double Value(TermView const& view, Span<float> /*state*/) const override {
    return !(view.Feature(_palm)[0] > 0.0f) && view.Feature(_distal)[0] > 0.0f ? 1.0 : 0.0;
  }

 private:
  int _palm = -1;
  int _distal = -1;
};

/* A one-wide feature's value, optionally reduced to whether it is above 0. */
class Scalar final : public Term {
 public:
  static std::unique_ptr<Term> ReachCount(TermBind& bind) {
    return Of(bind, bind.Params<CommandParams>().command, kReachCountOutput, false);
  }
  static std::unique_ptr<Term> GoalTimer(TermBind& bind) {
    return Of(bind, bind.Params<CommandParams>().command, kGoalTimerOutput, false);
  }
  static std::unique_ptr<Term> CageEscapeFrequency(TermBind& bind) {
    return Of(bind, bind.Params<CounterParams>().counter, "", true);
  }
  [[nodiscard]] double Value(TermView const& view, Span<float> /*state*/) const override {
    double const value = view.Feature(_feature)[0];
    return _positive ? (value > 0.0 ? 1.0 : 0.0) : value;
  }

 private:
  /* Feature `name`, or output `output` of component `name`; `name`, the kind's one param, is
     required. */
  static std::unique_ptr<Term>
  Of(TermBind& bind, std::string const& name, std::string_view output, bool positive) {
    if (!bind.Failed() && name.empty()) {
      bind.Fail("needs its one param");
    }
    if (bind.Failed()) {
      return nullptr;
    }
    auto term = std::make_unique<Scalar>();
    term->_feature = bind.Feature(output.empty() ? name : names::FeatureOf(name, output), 1);
    term->_positive = positive;
    return term;
  }
  int _feature = -1;
  bool _positive = false;
};

class ActionDeltaRms final : public Term {
 public:
  static std::unique_ptr<Term> Make(TermBind& bind) {
    auto term = std::make_unique<ActionDeltaRms>();
    int width = 0;
    term->_action = bind.Feature(names::kAction, &width);
    term->_previous = bind.Feature(names::kActionPrevious, width);
    return term;
  }
  [[nodiscard]] double Value(TermView const& view, Span<float> /*state*/) const override {
    Span<float const> const action = view.Feature(_action);
    Span<float const> const previous = view.Feature(_previous);
    double sum = 0.0;
    for (std::size_t i = 0; i < action.size(); ++i) {
      double const d = static_cast<double>(action[i]) - previous[i];
      sum += d * d;
    }
    return action.empty() ? 0.0 : std::sqrt(sum / static_cast<double>(action.size()));
  }

 private:
  int _action = -1;
  int _previous = -1;
};

class CubeSurvivalSteps final : public Term {
 public:
  static std::unique_ptr<Term> Make(TermBind& /*bind*/) {
    return std::make_unique<CubeSurvivalSteps>();
  }
  [[nodiscard]] double Value(TermView const& view, Span<float> /*state*/) const override {
    return view.Steps();
  }
};

class JointVelRms final : public Term {
 public:
  static std::unique_ptr<Term> Make(TermBind& bind) {
    auto const p = bind.Params<JointsParams>();
    if (!bind.Failed() && p.joints.empty()) {
      bind.Fail("needs joints");
    }
    if (bind.Failed()) {
      return nullptr;
    }
    auto term = std::make_unique<JointVelRms>();
    term->_velocities = bind.Feature(names::FeatureOf(p.joints, names::kJointVelocities));
    return term;
  }
  [[nodiscard]] double Value(TermView const& view, Span<float> /*state*/) const override {
    return Rms(view.Feature(_velocities));
  }

 private:
  int _velocities = -1;
};

class CubeHeightAbovePalm final : public Term {
 public:
  static std::unique_ptr<Term> Make(TermBind& bind) {
    auto const p = bind.Params<CubeHeightAbovePalmParams>();
    if (!bind.Failed() && (p.object.empty() || !IsAxis(p.upAxis))) {
      bind.Fail("needs an object and an upAxis 0, 1 or 2");
    }
    if (bind.Failed()) {
      return nullptr;
    }
    auto term = std::make_unique<CubeHeightAbovePalm>();
    term->_axis = *p.upAxis;
    term->_object = bind.Feature(names::FeatureOf(p.object, names::kTranslationFromBase), 3);
    return term;
  }
  [[nodiscard]] double Value(TermView const& view, Span<float> /*state*/) const override {
    return view.Feature(_object)[_axis];
  }

 private:
  int _object = -1;
  int _axis = 0;
};

/* Pools per-step sums of per-env deltas as mjlab's reset-time curricula: each step's sum over the
   env count, the value kept within [lo, hi]. */
double PoolDeltas(double value, Span<double const> stepSums, int64_t envs, double lo, double hi) {
  double const count = static_cast<double>(std::max<int64_t>(envs, 1));
  for (double sum : stepSums) {
    value = std::clamp(value + sum / count, lo, hi);
  }
  return value;
}

class AdaptiveEpisode final : public Curriculum {
 public:
  static std::unique_ptr<Curriculum> Make(TermBind& bind) {
    auto const p = bind.Params<AdaptiveEpisodeParams>();
    auto term = std::make_unique<AdaptiveEpisode>();
    term->_targetSteps = std::max(std::floor(p.targetSteps), 1.0);
    term->_inc = p.incRate;
    term->_dec = p.decRate;
    term->_min = p.minScale;
    term->_gamma = p.dropGamma;
    if (p.floorSteps && !((*p.floorSteps)[0] < (*p.floorSteps)[1])) {
      bind.Fail("floorSteps must be [start, end] with start < end");
    }
    term->_floor = p.floorSteps;
    return bind.Failed() ? nullptr : std::move(term);
  }
  [[nodiscard]] double Contribution(TermView const& ended, Span<float> /*state*/) const override {
    double const steps = ended.Steps();
    bool const reached = steps >= _targetSteps;
    TaskOutcome const outcome = ended.Outcome();
    bool const terminated = outcome != TaskOutcome::Running && outcome != TaskOutcome::TimeLimit;
    double const progress = std::clamp(steps / _targetSteps, 0.0, 1.0);
    double const inc = reached ? _inc : 0.0;
    double const pen = terminated && !reached ? std::pow(1.0 - progress, _gamma) * _dec : 0.0;
    return inc - pen;
  }
  [[nodiscard]] double
  Pool(double value, Span<double const> stepSums, WindowProgress const& progress) const override {
    double lo = _min;
    if (_floor) {
      double const rise =
          (static_cast<double>(progress.commonStep) - (*_floor)[0]) / ((*_floor)[1] - (*_floor)[0]);
      lo = std::max(lo, std::clamp(rise, 0.0, 1.0));
    }
    return PoolDeltas(value, stepSums, progress.envs, lo, 1.0);
  }

 private:
  std::optional<std::array<double, 2>> _floor;
  double _targetSteps = 1.0;
  double _inc = 0.0;
  double _dec = 0.0;
  double _min = 0.0;
  double _gamma = 1.0;
};

class ReorientSuccess final : public Curriculum {
 public:
  static std::unique_ptr<Curriculum> Make(TermBind& bind) {
    auto const p = bind.Params<ReorientSuccessParams>();
    if (!bind.Failed() && p.command.empty()) {
      bind.Fail("needs a command");
    }
    if (bind.Failed()) {
      return nullptr;
    }
    auto term = std::make_unique<ReorientSuccess>();
    term->_threshold = p.countThreshold;
    term->_delta = p.deltaPerLoop;
    term->_count = bind.Feature(names::FeatureOf(p.command, kReachCountOutput), 1);
    return term;
  }
  [[nodiscard]] double Contribution(TermView const& ended, Span<float> /*state*/) const override {
    return ended.Feature(_count)[0] >= _threshold ? _delta : -_delta;
  }
  [[nodiscard]] double
  Pool(double value, Span<double const> stepSums, WindowProgress const& progress) const override {
    return PoolDeltas(value, stepSums, progress.envs, 0.0, 1.0);
  }

 private:
  int _count = -1;
  double _threshold = 0.0;
  double _delta = 0.0;
};

class LinearProgress final : public Curriculum {
 public:
  static std::unique_ptr<Curriculum> Make(TermBind& bind) {
    auto const p = bind.Params<LinearProgressParams>();
    if (p.warmupSteps < 0 || p.rampupSteps <= p.warmupSteps) {
      bind.Fail("params: needs 0 <= warmupSteps < rampupSteps");
    }
    auto term = std::make_unique<LinearProgress>();
    term->_warmup = static_cast<double>(p.warmupSteps);
    term->_rampup = static_cast<double>(p.rampupSteps);
    return bind.Failed() ? nullptr : std::move(term);
  }
  [[nodiscard]] double Pool(
      double /*value*/,
      Span<double const> /*stepSums*/,
      WindowProgress const& progress) const override {
    auto const step = static_cast<double>(progress.commonStep);
    if (step <= _warmup) {
      return 0.0;
    }
    if (step >= _rampup) {
      return 1.0;
    }
    return (step - _warmup) / std::max(_rampup - _warmup, 1.0);
  }

 private:
  double _warmup = 0.0;
  double _rampup = 0.0;
};

} // namespace

void RegisterReorientTerms(LabKinds& kinds) {
  kinds.Register(TermKind{.name = kOrientationAlignment, .make = &OrientationAlignment::Make});
  kinds.Register(TermKind{.name = kHandPosePenalty, .make = &SumOfSquares::HandPose});
  kinds.Register(TermKind{.name = kActionRateCombined, .make = &ActionRateCombined::Make});
  kinds.Register(TermKind{.name = kActionHighFreqPenalty, .make = &ActionHighFreqPenalty::Make});
  kinds.Register(TermKind{.name = kTorquePenalty, .make = &SumOfSquares::Torque});
  RegisterSquaredNorm(kinds);
  kinds.Register(TermKind{.name = kTipSlidePenalty, .make = &TipSlidePenalty::Make});
  kinds.Register(TermKind{.name = kCageEscapePenalty, .make = &CageEscapePenalty::Make});
  kinds.Register(TermKind{.name = kPositionHingePenalty, .make = &PositionHingePenalty::Make});
  kinds.Register(
      TermKind{
          .name = kFingerSelfCollisionPenalty, .make = &Contacts::Make<Contacts::Reduce::Sum>});
  kinds.Register(TermKind{.name = kHoldEscalation, .make = &HoldEscalation::Make});
  kinds.Register(TermKind{.name = kPalmDetachReward, .make = &PalmDetach::Make});
  kinds.Register(TermKind{.name = kPalmDetachFrequency, .make = &PalmDetach::Make});
  kinds.Register(TermKind{.name = kCurriculumProgress, .make = &Scalar::ReachCount});
  kinds.Register(TermKind{.name = kCageEscapeFrequency, .make = &Scalar::CageEscapeFrequency});
  kinds.Register(TermKind{.name = kActionDeltaRms, .make = &ActionDeltaRms::Make});
  kinds.Register(TermKind{.name = kCubeSurvivalSteps, .make = &CubeSurvivalSteps::Make});
  kinds.Register(
      TermKind{.name = kFingerCollisionFrequency, .make = &Contacts::Make<Contacts::Reduce::Any>});
  kinds.Register(
      TermKind{.name = kFingertipContactCount, .make = &Contacts::Make<Contacts::Reduce::Count>});
  kinds.Register(TermKind{.name = kJointVelRms, .make = &JointVelRms::Make});
  kinds.Register(TermKind{.name = kSuccessInterval, .make = &Scalar::GoalTimer});
  kinds.Register(TermKind{.name = kCubeHeightAbovePalm, .make = &CubeHeightAbovePalm::Make});
  kinds.Register(
      CurriculumKind{.name = kAdaptiveEpisodeCurriculum, .make = &AdaptiveEpisode::Make});
  kinds.Register(
      CurriculumKind{.name = kReorientSuccessCurriculum, .make = &ReorientSuccess::Make});
  kinds.Register(CurriculumKind{.name = kLinearProgress, .make = &LinearProgress::Make});
}

} // namespace superdex::lab
