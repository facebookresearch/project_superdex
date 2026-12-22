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

// The lift terms follow mjlab 1.6.0's manipulation rewards, curricula and LiftingCommand metrics
// (https://github.com/mujocolab/mjlab, src/mjlab/tasks/manipulation/mdp/rewards.py and commands.py,
// src/mjlab/envs/mdp/rewards.py and curriculums.py), licensed under the Apache License, Version
// 2.0 (http://www.apache.org/licenses/LICENSE-2.0).
// Copyright 2025, The mjlab Developers.
// Modified by Meta Platforms, Inc. and affiliates.

#include "lift_terms.h"
#include "lift_names.h"

#include <superdex_lab/lab_kinds.h>
#include <superdex_lab/names.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace superdex::lab {

namespace {

// The lift terms and curricula.
constexpr std::string_view kStagedPositionReward = "staged_position_reward";
constexpr std::string_view kBringObjectReward = "bring_object_reward";
constexpr std::string_view kObjectEeDistance = "object_ee_distance";
constexpr std::string_view kObjectIsLifted = "object_is_lifted";
constexpr std::string_view kObjectGoalDistance = "object_goal_distance";
constexpr std::string_view kActionRateL2 = "action_rate_l2";
constexpr std::string_view kJointPosLimits = "joint_pos_limits";
constexpr std::string_view kJointVelocityHingePenalty = "joint_velocity_hinge_penalty";
constexpr std::string_view kObjectHeight = "object_height";
constexpr std::string_view kAtGoal = "at_goal";
constexpr std::string_view kObjectTargetDistance = "object_target_distance";
constexpr std::string_view kObjectAtTarget = "object_at_target";
constexpr std::string_view kRewardCurriculum = "reward_curriculum";

} // namespace

namespace lift {
namespace {

/* The lift terms' params (see lift_terms.h). */
struct StagedPositionRewardParams {
  std::string object;
  std::string command;
  std::string site;
  double reachingStd = 0.0;
  double bringingStd = 0.0;

  MOCHI_STRUCT_BEGIN(superdex::lab::lift::StagedPositionRewardParams)
  MOCHI_FIELD(object)
  MOCHI_FIELD(command)
  MOCHI_FIELD(site)
  MOCHI_FIELD(reachingStd)
  MOCHI_FIELD(bringingStd)
  MOCHI_STRUCT_END()
};

struct BringObjectRewardParams {
  std::string object;
  std::string command;
  double stdDev = 0.0;
  std::string kernel{"gaussian"};

  MOCHI_STRUCT_BEGIN(superdex::lab::lift::BringObjectRewardParams)
  MOCHI_FIELD(object)
  MOCHI_FIELD(command)
  MOCHI_FIELD_NAME(stdDev, "std")
  MOCHI_FIELD(kernel)
  MOCHI_STRUCT_END()
};

struct JointsParams {
  std::string joints;

  MOCHI_STRUCT_BEGIN(superdex::lab::lift::JointsParams)
  MOCHI_FIELD(joints)
  MOCHI_STRUCT_END()
};

struct JointVelocityHingePenaltyParams {
  std::string joints;
  std::optional<double> maxVel;

  MOCHI_STRUCT_BEGIN(superdex::lab::lift::JointVelocityHingePenaltyParams)
  MOCHI_FIELD(joints)
  MOCHI_FIELD(maxVel)
  MOCHI_STRUCT_END()
};

struct ObjectEeDistanceParams {
  std::string object;
  std::string site;
  double stdDev = 0.0;
  std::string stdScaleFeature;
  double clamp = 1.0;

  MOCHI_STRUCT_BEGIN(superdex::lab::lift::ObjectEeDistanceParams)
  MOCHI_FIELD(object)
  MOCHI_FIELD(site)
  MOCHI_FIELD_NAME(stdDev, "std")
  MOCHI_FIELD(stdScaleFeature) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_FIELD(clamp)
  MOCHI_STRUCT_END()
};

/* object_is_lifted's params, and object_goal_distance's with a command and a std. */
struct ObjectLiftedParams {
  std::string object;
  std::string site;
  std::string contact;
  double graspM = 0.06;
  std::string graspScaleFeature;
  std::optional<double> minHeightM;
  std::string minHeightScaleFeature;
  std::string command;
  double stdDev = 0.0;
  std::string stdScaleFeature;

  MOCHI_STRUCT_BEGIN(superdex::lab::lift::ObjectLiftedParams)
  MOCHI_FIELD(object)
  MOCHI_FIELD(site)
  MOCHI_FIELD(contact)
  MOCHI_FIELD(graspM)
  MOCHI_FIELD(graspScaleFeature) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_FIELD(minHeightM)
  MOCHI_FIELD(minHeightScaleFeature) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_FIELD(command)
  MOCHI_FIELD_NAME(stdDev, "std")
  MOCHI_FIELD(stdScaleFeature) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_STRUCT_END()
};

struct ObjectHeightParams {
  std::string object;
  double offset = 0.0;
  std::string offsetScaleFeature;

  MOCHI_STRUCT_BEGIN(superdex::lab::lift::ObjectHeightParams)
  MOCHI_FIELD(object)
  MOCHI_FIELD(offset)
  MOCHI_FIELD(offsetScaleFeature) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_STRUCT_END()
};

struct AtGoalParams {
  std::string command;
  std::vector<std::string> commands;
  double threshold = 0.05;
  std::string thresholdScaleFeature;

  MOCHI_STRUCT_BEGIN(superdex::lab::lift::AtGoalParams)
  MOCHI_FIELD(command)
  MOCHI_FIELD(commands)
  MOCHI_FIELD(threshold)
  MOCHI_FIELD(thresholdScaleFeature) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_STRUCT_END()
};

struct ObjectTargetParams {
  std::string command;
  std::string object;
  double threshold = 0.05;
  std::string thresholdScaleFeature;

  MOCHI_STRUCT_BEGIN(superdex::lab::lift::ObjectTargetParams)
  MOCHI_FIELD(command)
  MOCHI_FIELD(object)
  MOCHI_FIELD(threshold)
  MOCHI_FIELD(thresholdScaleFeature) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_STRUCT_END()
};

struct RewardStage {
  std::optional<double> step;
  std::optional<double> weight;

  MOCHI_STRUCT_BEGIN(superdex::lab::lift::RewardStage)
  MOCHI_FIELD(step)
  MOCHI_FIELD(weight)
  MOCHI_STRUCT_END()
};

struct RewardCurriculumParams {
  std::vector<RewardStage> stages;

  MOCHI_STRUCT_BEGIN(superdex::lab::lift::RewardCurriculumParams)
  MOCHI_FIELD(stages)
  MOCHI_STRUCT_END()
};

} // namespace
} // namespace lift

namespace {

using mochi::Span;

double SquaredNorm(Span<float const> v) {
  double sum = 0.0;
  for (float x : v) {
    sum += static_cast<double>(x) * x;
  }
  return sum;
}

/* exp(-|v|² / std²). */
double Kernel(Span<float const> v, double std) {
  return std::exp(-SquaredNorm(v) / (std * std));
}

/* 1 - tanh(|v| / std). */
double TanhKernel(Span<float const> v, double std) {
  return 1.0 - std::tanh(std::sqrt(SquaredNorm(v)) / std);
}

/* Multiplies `base` by a bound width-1 scale feature, returning NaN when the scale is non-finite.
 */
double Scaled(double base, int scaleFeature, TermView const& view) {
  if (scaleFeature < 0) {
    return base;
  }
  double const scale = static_cast<double>(view.Feature(scaleFeature)[0]);
  return std::isfinite(scale) ? base * scale : std::numeric_limits<double>::quiet_NaN();
}

class StagedPositionReward final : public Term {
 public:
  static std::unique_ptr<Term> Make(TermBind& bind) {
    auto const p = bind.Params<lift::StagedPositionRewardParams>();
    if (!bind.Failed() &&
        (p.object.empty() || p.command.empty() || p.site.empty() || !(p.reachingStd > 0.0) ||
         !(p.bringingStd > 0.0))) {
      bind.Fail("needs an object, a command, a site, and reachingStd and bringingStd above 0");
    }
    if (bind.Failed()) {
      return nullptr;
    }
    auto term = std::make_unique<StagedPositionReward>();
    term->_reachingStd = p.reachingStd;
    term->_bringingStd = p.bringingStd;
    term->_reach = bind.Feature(names::TranslationFrom(p.object, p.site), 3);
    term->_bring = bind.Feature(
        names::TranslationFrom(names::FeatureOf(p.command, lift::kTargetOutput), p.object), 3);
    return term;
  }
  [[nodiscard]] double Value(TermView const& view, Span<float> /*state*/) const override {
    double const reaching = Kernel(view.Feature(_reach), _reachingStd);
    return reaching * (1.0 + Kernel(view.Feature(_bring), _bringingStd));
  }

 private:
  int _reach = -1;
  int _bring = -1;
  double _reachingStd = 1.0;
  double _bringingStd = 1.0;
};

class BringObjectReward final : public Term {
 public:
  static std::unique_ptr<Term> Make(TermBind& bind) {
    auto const p = bind.Params<lift::BringObjectRewardParams>();
    if (!bind.Failed() && (p.object.empty() || p.command.empty() || !(p.stdDev > 0.0))) {
      bind.Fail("needs an object, a command and a std above 0");
    }
    if (!bind.Failed() && p.kernel != "gaussian" && p.kernel != "tanh") {
      bind.Fail("takes \"kernel\" gaussian or tanh");
    }
    if (bind.Failed()) {
      return nullptr;
    }
    auto term = std::make_unique<BringObjectReward>();
    term->_std = p.stdDev;
    term->_tanh = p.kernel == "tanh";
    term->_bring = bind.Feature(
        names::TranslationFrom(names::FeatureOf(p.command, lift::kTargetOutput), p.object), 3);
    return term;
  }
  [[nodiscard]] double Value(TermView const& view, Span<float> /*state*/) const override {
    return _tanh ? TanhKernel(view.Feature(_bring), _std) : Kernel(view.Feature(_bring), _std);
  }

 private:
  int _bring = -1;
  double _std = 1.0;
  bool _tanh = false;
};

/* The features of mjlab_manipulation's lift rewards: the object's offset from the site (a robot
   frame such as the TCP), and its contact force from the surface it rests on. */
struct LiftFeatures {
  int reach = -1;
  int contact = -1;
  double graspM = 0.06;
  int graspScale = -1;
  /* The object's position in the task root's frame, bound only with a minHeightM. */
  int height = -1;
  double minHeightM = 0.0;
  int minHeightScale = -1;

  /* Binds p's object, site and contact, and with a minHeightM the object's height; fails unless
     all are given, graspM is above 0 and any minHeightM is finite. */
  static LiftFeatures Bind(TermBind& bind, lift::ObjectLiftedParams const& p) {
    LiftFeatures f;
    if (!bind.Failed() &&
        (p.object.empty() || p.site.empty() || p.contact.empty() || !(p.graspM > 0.0))) {
      bind.Fail("needs an object, a site, a contact feature and a graspM above 0");
    }
    if (!bind.Failed() && p.minHeightM && !std::isfinite(*p.minHeightM)) {
      bind.Fail("needs a finite minHeightM");
    }
    if (!bind.Failed() && !p.minHeightScaleFeature.empty() && !p.minHeightM) {
      bind.Fail("minHeightScaleFeature requires minHeightM");
    }
    if (bind.Failed()) {
      return f;
    }
    f.graspM = p.graspM;
    f.reach = bind.Feature(names::TranslationFrom(p.object, p.site), 3);
    f.contact = bind.Feature(p.contact, 1);
    if (!p.graspScaleFeature.empty()) {
      f.graspScale = bind.Feature(p.graspScaleFeature, 1);
    }
    if (p.minHeightM) {
      f.minHeightM = *p.minHeightM;
      f.height = bind.Feature(names::TranslationFrom(p.object, names::kTaskRoot), 3);
      if (!p.minHeightScaleFeature.empty()) {
        f.minHeightScale = bind.Feature(p.minHeightScaleFeature, 1);
      }
    }
    return f;
  }

  /* 1 while the object touches nothing through `contact`, the site is within graspM of it and, with
     a minHeightM, the object is at least that high. */
  [[nodiscard]] double Lifted(TermView const& view) const {
    double const effGrasp = Scaled(graspM, graspScale, view);
    double const effMinHeight = height >= 0 ? Scaled(minHeightM, minHeightScale, view) : minHeightM;
    if (!std::isfinite(effGrasp) || !std::isfinite(effMinHeight)) {
      return std::numeric_limits<double>::quiet_NaN();
    }
    return view.Feature(contact)[0] <= 0.0f &&
            std::sqrt(SquaredNorm(view.Feature(reach))) < effGrasp &&
            (height < 0 || view.Feature(height)[2] >= effMinHeight)
        ? 1.0
        : 0.0;
  }
};

class ObjectEeDistance final : public Term {
 public:
  static std::unique_ptr<Term> Make(TermBind& bind) {
    auto const p = bind.Params<lift::ObjectEeDistanceParams>();
    if (!bind.Failed() && (p.object.empty() || p.site.empty() || !(p.stdDev > 0.0))) {
      bind.Fail("needs an object, a site and a std above 0");
    }
    if (bind.Failed()) {
      return nullptr;
    }
    auto term = std::make_unique<ObjectEeDistance>();
    term->_std = p.stdDev;
    term->_clamp = p.clamp;
    term->_reach = bind.Feature(names::TranslationFrom(p.object, p.site), 3);
    if (!p.stdScaleFeature.empty()) {
      term->_stdScale = bind.Feature(p.stdScaleFeature, 1);
    }
    return term;
  }
  double Value(TermView const& view, Span<float> /*state*/) const override {
    double const effStd = Scaled(_std, _stdScale, view);
    if (!std::isfinite(effStd) || !(effStd > 0.0)) {
      return std::numeric_limits<double>::quiet_NaN();
    }
    return std::min(TanhKernel(view.Feature(_reach), effStd), _clamp);
  }

 private:
  int _reach = -1;
  int _stdScale = -1;
  double _std = 1.0;
  double _clamp = 1.0;
};

class ObjectIsLifted final : public Term {
 public:
  static std::unique_ptr<Term> Make(TermBind& bind) {
    auto const p = bind.Params<lift::ObjectLiftedParams>();
    if (!bind.Failed() && (!p.command.empty() || p.stdDev != 0.0 || !p.stdScaleFeature.empty())) {
      bind.Fail("takes no command, std, or stdScaleFeature");
    }
    auto term = std::make_unique<ObjectIsLifted>();
    term->_lift = LiftFeatures::Bind(bind, p);
    return bind.Failed() ? nullptr : std::move(term);
  }
  double Value(TermView const& view, Span<float> /*state*/) const override {
    return _lift.Lifted(view);
  }

 private:
  LiftFeatures _lift;
};

class ObjectGoalDistance final : public Term {
 public:
  static std::unique_ptr<Term> Make(TermBind& bind) {
    auto const p = bind.Params<lift::ObjectLiftedParams>();
    if (!bind.Failed() && (p.command.empty() || !(p.stdDev > 0.0))) {
      bind.Fail("needs a command and a std above 0");
    }
    auto term = std::make_unique<ObjectGoalDistance>();
    term->_lift = LiftFeatures::Bind(bind, p);
    if (bind.Failed()) {
      return nullptr;
    }
    term->_std = p.stdDev;
    if (!p.stdScaleFeature.empty()) {
      term->_stdScale = bind.Feature(p.stdScaleFeature, 1);
    }
    term->_bring = bind.Feature(
        names::TranslationFrom(names::FeatureOf(p.command, lift::kTargetOutput), p.object), 3);
    return term;
  }
  double Value(TermView const& view, Span<float> /*state*/) const override {
    double const effStd = Scaled(_std, _stdScale, view);
    if (!std::isfinite(effStd) || !(effStd > 0.0)) {
      return std::numeric_limits<double>::quiet_NaN();
    }
    return _lift.Lifted(view) * TanhKernel(view.Feature(_bring), effStd);
  }

 private:
  LiftFeatures _lift;
  int _bring = -1;
  int _stdScale = -1;
  double _std = 1.0;
};

class ActionRateL2 final : public Term {
 public:
  static std::unique_ptr<Term> Make(TermBind& bind) {
    auto term = std::make_unique<ActionRateL2>();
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
    return sum;
  }

 private:
  int _action = -1;
  int _previous = -1;
};

class JointPosLimits final : public Term {
 public:
  static std::unique_ptr<Term> Make(TermBind& bind) {
    auto const p = bind.Params<lift::JointsParams>();
    if (!bind.Failed() && p.joints.empty()) {
      bind.Fail("needs joints");
    }
    if (bind.Failed()) {
      return nullptr;
    }
    auto term = std::make_unique<JointPosLimits>();
    term->_violation = bind.Feature(names::FeatureOf(p.joints, names::kJointsSoftLimitViolation));
    return term;
  }
  [[nodiscard]] double Value(TermView const& view, Span<float> /*state*/) const override {
    double sum = 0.0;
    for (float v : view.Feature(_violation)) {
      sum += v;
    }
    return sum;
  }

 private:
  int _violation = -1;
};

class JointVelocityHingePenalty final : public Term {
 public:
  static std::unique_ptr<Term> Make(TermBind& bind) {
    auto const p = bind.Params<lift::JointVelocityHingePenaltyParams>();
    if (!bind.Failed() && (p.joints.empty() || !p.maxVel || !(*p.maxVel >= 0.0))) {
      bind.Fail("needs joints and a maxVel of at least 0");
    }
    if (bind.Failed()) {
      return nullptr;
    }
    auto term = std::make_unique<JointVelocityHingePenalty>();
    term->_maxVel = *p.maxVel;
    term->_velocities = bind.Feature(names::FeatureOf(p.joints, names::kJointVelocities));
    return term;
  }
  [[nodiscard]] double Value(TermView const& view, Span<float> /*state*/) const override {
    double sum = 0.0;
    for (float v : view.Feature(_velocities)) {
      double const excess = std::max(std::abs(static_cast<double>(v)) - _maxVel, 0.0);
      sum += excess * excess;
    }
    return sum;
  }

 private:
  int _velocities = -1;
  double _maxVel = 0.0;
};

class ObjectHeight final : public Term {
 public:
  static std::unique_ptr<Term> Make(TermBind& bind) {
    auto const p = bind.Params<lift::ObjectHeightParams>();
    if (!bind.Failed() && p.object.empty()) {
      bind.Fail("needs an object");
    }
    if (bind.Failed()) {
      return nullptr;
    }
    auto term = std::make_unique<ObjectHeight>();
    term->_offset = p.offset;
    term->_position = bind.Feature(names::TranslationFrom(p.object, names::kTaskRoot), 3);
    if (!p.offsetScaleFeature.empty()) {
      term->_offsetScale = bind.Feature(p.offsetScaleFeature, 1);
    }
    return term;
  }
  [[nodiscard]] double Value(TermView const& view, Span<float> /*state*/) const override {
    double const effOffset = Scaled(_offset, _offsetScale, view);
    if (!std::isfinite(effOffset)) {
      return std::numeric_limits<double>::quiet_NaN();
    }
    return view.Feature(_position)[2] - effOffset;
  }

 private:
  double _offset = 0.0;
  int _position = -1;
  int _offsetScale = -1;
};

class AtGoal final : public Term {
 public:
  static std::unique_ptr<Term> Make(TermBind& bind) {
    auto p = bind.Params<lift::AtGoalParams>();
    if (!bind.Failed() && p.command.empty() == p.commands.empty()) {
      bind.Fail("needs a command or a list of commands");
    }
    if (bind.Failed()) {
      return nullptr;
    }
    if (!p.command.empty()) {
      p.commands.push_back(p.command);
    }
    auto term = std::make_unique<AtGoal>();
    term->_threshold = p.threshold;
    if (!p.thresholdScaleFeature.empty()) {
      term->_thresholdScale = bind.Feature(p.thresholdScaleFeature, 1);
    }
    for (std::string const& command : p.commands) {
      term->_errors.push_back(bind.Feature(names::FeatureOf(command, lift::kErrorOutput), 1));
    }
    return term;
  }
  [[nodiscard]] double Value(TermView const& view, Span<float> /*state*/) const override {
    double const effThreshold = Scaled(_threshold, _thresholdScale, view);
    if (!std::isfinite(effThreshold)) {
      return std::numeric_limits<double>::quiet_NaN();
    }
    return std::all_of(
               _errors.begin(),
               _errors.end(),
               [effThreshold, &view](int error) { return view.Feature(error)[0] < effThreshold; })
        ? 1.0
        : 0.0;
  }

 private:
  std::vector<int> _errors;
  double _threshold = 0.0;
  int _thresholdScale = -1;
};

/* An object's distance to a position command's target, or whether it is within `threshold` of it
   (`atTarget`): at_goal's measure for any object, e.g. a robot's registry TCP where the command's
   error reads a pose controller's measured tool. */
class ObjectTarget final : public Term {
 public:
  static std::unique_ptr<Term> MakeDistance(TermBind& bind) {
    return Make(bind, false);
  }
  static std::unique_ptr<Term> MakeAtTarget(TermBind& bind) {
    return Make(bind, true);
  }
  [[nodiscard]] double Value(TermView const& view, Span<float> /*state*/) const override {
    Span<float const> const offset = view.Feature(_offset);
    double const distance = std::sqrt(
        static_cast<double>(offset[0]) * offset[0] + static_cast<double>(offset[1]) * offset[1] +
        static_cast<double>(offset[2]) * offset[2]);
    if (!_atTarget) {
      return distance;
    }
    double const effThreshold = Scaled(_threshold, _thresholdScale, view);
    if (!std::isfinite(effThreshold)) {
      return std::numeric_limits<double>::quiet_NaN();
    }
    return distance < effThreshold ? 1.0 : 0.0;
  }

 private:
  static std::unique_ptr<Term> Make(TermBind& bind, bool atTarget) {
    auto const p = bind.Params<lift::ObjectTargetParams>();
    if (!bind.Failed() && (p.command.empty() || p.object.empty() || !(p.threshold > 0.0))) {
      bind.Fail("needs a command, an object and a threshold above 0");
    }
    if (bind.Failed()) {
      return nullptr;
    }
    auto term = std::make_unique<ObjectTarget>();
    term->_atTarget = atTarget;
    term->_threshold = p.threshold;
    if (!p.thresholdScaleFeature.empty()) {
      term->_thresholdScale = bind.Feature(p.thresholdScaleFeature, 1);
    }
    term->_offset = bind.Feature(
        names::TranslationFrom(names::FeatureOf(p.command, lift::kTargetOutput), p.object), 3);
    return term;
  }

  int _offset = -1;
  bool _atTarget = false;
  double _threshold = 0.0;
  int _thresholdScale = -1;
};

class RewardCurriculum final : public Curriculum {
 public:
  static std::unique_ptr<Curriculum> Make(TermBind& bind) {
    auto const p = bind.Params<lift::RewardCurriculumParams>();
    auto term = std::make_unique<RewardCurriculum>();
    for (lift::RewardStage const& stage : p.stages) {
      if (!stage.step || !stage.weight ||
          (!term->_stages.empty() && *stage.step < term->_stages.back().first)) {
        break;
      }
      term->_stages.emplace_back(*stage.step, *stage.weight);
    }
    if (bind.Failed()) {
      return nullptr;
    }
    if (term->_stages.empty() || term->_stages.size() != p.stages.size()) {
      bind.Fail(R"(needs "stages": a list of {"step", "weight"} in nondecreasing step order)");
      return nullptr;
    }
    return term;
  }
  [[nodiscard]] double Pool(
      double value,
      Span<double const> /*stepSums*/,
      WindowProgress const& progress) const override {
    for (auto const& [step, weight] : _stages) {
      if (static_cast<double>(progress.commonStep) >= step) {
        value = weight;
      }
    }
    return value;
  }

 private:
  std::vector<std::pair<double, double>> _stages;
};

} // namespace

void RegisterLiftTerms(LabKinds& kinds) {
  kinds.Register(TermKind{.name = kStagedPositionReward, .make = &StagedPositionReward::Make});
  kinds.Register(TermKind{.name = kBringObjectReward, .make = &BringObjectReward::Make});
  kinds.Register(TermKind{kObjectEeDistance, &ObjectEeDistance::Make});
  kinds.Register(TermKind{kObjectIsLifted, &ObjectIsLifted::Make});
  kinds.Register(TermKind{kObjectGoalDistance, &ObjectGoalDistance::Make});
  kinds.Register(TermKind{.name = kActionRateL2, .make = &ActionRateL2::Make});
  kinds.Register(TermKind{.name = kJointPosLimits, .make = &JointPosLimits::Make});
  kinds.Register(
      TermKind{.name = kJointVelocityHingePenalty, .make = &JointVelocityHingePenalty::Make});
  kinds.Register(TermKind{.name = kObjectHeight, .make = &ObjectHeight::Make});
  kinds.Register(TermKind{.name = kAtGoal, .make = &AtGoal::Make});
  kinds.Register(TermKind{.name = kObjectTargetDistance, .make = &ObjectTarget::MakeDistance});
  kinds.Register(TermKind{.name = kObjectAtTarget, .make = &ObjectTarget::MakeAtTarget});
  kinds.Register(CurriculumKind{.name = kRewardCurriculum, .make = &RewardCurriculum::Make});
}

} // namespace superdex::lab
