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

// Portions adapted from PolicyIK (https://arxiv.org/abs/2611.05372, commit 22f3a5c),
// simulation/policyik_sim/tasks/mdp.py (keypoint_error_tanh, backslide_penalty, potential_shaping,
// dwell_reward, improvement_reward, joint_margin_cost), licensed under the Apache License, Version
// 2.0 (http://www.apache.org/licenses/LICENSE-2.0).
// PolicyIK builds on openarm_isaac_lab (https://github.com/enactic/openarm_isaac_lab, commit
// bad82e23), also licensed under the Apache License, Version 2.0.
// openarm_isaac_lab: Copyright 2025 Enactic, Inc.
// Modified by Meta Platforms, Inc. and affiliates.

#include "pose_terms.h"

#include <superdex_lab/lab_kinds.h>
#include <superdex_lab/names.h>
#include <superdex_lab/params.h>
#include <superdex_lab/task_env_config.h>

#include <mochi_core/utils/quaternion_utils.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <optional>
#include <string>
#include <string_view>

namespace superdex::lab {

namespace pose {
namespace {

/* The pose terms' params (see pose_terms.h); a required number defaults to 0, which fails. */
struct PoseKeypointRewardParams {
  std::string command;
  std::string frame;
  double stdDev = 0.0;
  double size = 0.45;
  bool centred = true;

  MOCHI_STRUCT_BEGIN(superdex::lab::pose::PoseKeypointRewardParams)
  MOCHI_FIELD(command)
  MOCHI_FIELD(frame)
  MOCHI_FIELD_NAME(stdDev, "std")
  MOCHI_FIELD(size)
  MOCHI_FIELD(centred)
  MOCHI_STRUCT_END()
};

struct ToleranceBackslideParams {
  std::string command;
  double cap = 3.0;
  std::string toleranceScale;

  MOCHI_STRUCT_BEGIN(superdex::lab::pose::ToleranceBackslideParams)
  MOCHI_FIELD(command)
  MOCHI_FIELD(cap)
  MOCHI_FIELD(toleranceScale)
  MOCHI_STRUCT_END()
};

struct TolerancePotentialParams {
  std::string command;
  double gamma = 0.0;
  double cap = 50.0;

  MOCHI_STRUCT_BEGIN(superdex::lab::pose::TolerancePotentialParams)
  MOCHI_FIELD(command)
  MOCHI_FIELD(gamma)
  MOCHI_FIELD(cap)
  MOCHI_STRUCT_END()
};

struct ToleranceDwellParams {
  std::string command;
  double rhoMax = 1.0;
  std::string toleranceScale;

  MOCHI_STRUCT_BEGIN(superdex::lab::pose::ToleranceDwellParams)
  MOCHI_FIELD(command)
  MOCHI_FIELD(rhoMax)
  MOCHI_FIELD(toleranceScale)
  MOCHI_STRUCT_END()
};

struct ToleranceImprovementParams {
  std::string command;
  double beta = 0.5;
  std::string toleranceScale;

  MOCHI_STRUCT_BEGIN(superdex::lab::pose::ToleranceImprovementParams)
  MOCHI_FIELD(command)
  MOCHI_FIELD(beta)
  MOCHI_FIELD(toleranceScale)
  MOCHI_STRUCT_END()
};

struct ToleranceCurriculumParams {
  std::string command;
  std::string toleranceScale;
  double threshold = 0.5;
  double shrink = 0.7;
  double min = 1.0;

  MOCHI_STRUCT_BEGIN(superdex::lab::pose::ToleranceCurriculumParams)
  MOCHI_FIELD(command)
  MOCHI_FIELD(toleranceScale)
  MOCHI_FIELD(threshold)
  MOCHI_FIELD(shrink)
  MOCHI_FIELD(min)
  MOCHI_STRUCT_END()
};

struct JointMarginParams {
  std::string joints;
  std::string command;
  double epsilon = 0.05;
  double rhoGate = 10.0;

  MOCHI_STRUCT_BEGIN(superdex::lab::pose::JointMarginParams)
  MOCHI_FIELD(joints)
  MOCHI_FIELD(command)
  MOCHI_FIELD(epsilon)
  MOCHI_FIELD(rhoGate)
  MOCHI_STRUCT_END()
};

struct NormHingeParams {
  std::string feature;
  int first = 0;
  std::optional<int> count;
  double deadband = 0.0;
  std::string reduce{"squared"};
  std::optional<std::string> gate;
  int gateFirst = 0;
  std::optional<int> gateCount;
  std::optional<double> gateBelow;

  MOCHI_STRUCT_BEGIN(superdex::lab::pose::NormHingeParams)
  MOCHI_FIELD(feature)
  MOCHI_FIELD(first)
  MOCHI_FIELD(count)
  MOCHI_FIELD(deadband)
  MOCHI_FIELD(reduce)
  MOCHI_FIELD(gate)
  MOCHI_FIELD(gateFirst)
  MOCHI_FIELD(gateCount)
  MOCHI_FIELD(gateBelow)
  MOCHI_STRUCT_END()
};

} // namespace
} // namespace pose

namespace {

using mochi::Span;

/* Fails the bind with `message` unless the params read and `fits`; whether the term may be made. */
bool Fits(TermBind& bind, bool fits, std::string const& message) {
  if (!bind.Failed() && !fits) {
    bind.Fail(message);
  }
  return !bind.Failed();
}

/* The tolerance state of `command` a term reads, and the global its tolerance scale is read from
   (`toleranceScale`), if any. */
struct Tolerance {
  int rho = -1;
  int rhoBefore = -1;
  int bestBefore = -1;
  int newGoal = -1;
  int scale = -1;

  static Tolerance Bind(TermBind& bind, std::string const& command, std::string const& scale = {}) {
    return {
        bind.Feature(names::FeatureOf(command, "rho"), 1),
        bind.Feature(names::FeatureOf(command, "rho_before"), 1),
        bind.Feature(names::FeatureOf(command, "best_before"), 1),
        bind.Feature(names::FeatureOf(command, "new_goal"), 1),
        scale.empty() ? -1 : bind.Feature(std::string{kGlobalPrefix} + scale, 1)};
  }
  [[nodiscard]] static double Read(TermView const& view, int id) {
    return view.Feature(id)[0];
  }
  /* Feature `id`, an error in units of the strict tolerance, in units of the scaled tolerance:
     divided by the scale (at least 1). */
  [[nodiscard]] double Scaled(TermView const& view, int id) const {
    return scale < 0 ? Read(view, id) : Read(view, id) / std::max(1.0, Read(view, scale));
  }
  [[nodiscard]] bool NewGoal(TermView const& view) const {
    return Read(view, newGoal) != 0.0;
  }
};

class PoseKeypointReward final : public Term {
 public:
  static std::unique_ptr<Term> Make(TermBind& bind) {
    auto const p = bind.Params<pose::PoseKeypointRewardParams>();
    if (!Fits(
            bind,
            !p.command.empty() && !p.frame.empty() && p.stdDev > 0.0 && p.size > 0.0,
            "needs a command, a frame and std and size above 0")) {
      return nullptr;
    }
    auto term = std::make_unique<PoseKeypointReward>();
    term->_std = p.stdDev;
    for (int i = 0; i < 3; ++i) {
      for (int k = 0; k < 3; ++k) {
        term->_keypoints[i][k] = static_cast<mochi::real>(
            p.size * ((i == k ? 1.0 : 0.0) - (p.centred ? 1.0 / 3.0 : 0.0)));
      }
    }
    term->_position = bind.Feature(names::FeatureOf(p.frame, names::kTranslationFromBase), 3);
    term->_rotation = bind.Feature(names::FeatureOf(p.frame, names::kRotationFromBaseQuat), 4);
    term->_target = bind.Feature(names::FeatureOf(p.command, "target"), 7);
    return term;
  }

  double Value(TermView const& view, Span<float> /*state*/) const override {
    Span<float const> const p = view.Feature(_position);
    Span<float const> const q = view.Feature(_rotation);
    Span<float const> const goal = view.Feature(_target);
    mochi::Matrix3x3r const r = RotationOf(q[0], q[1], q[2], q[3]);
    mochi::Matrix3x3r const rGoal = RotationOf(goal[3], goal[4], goal[5], goal[6]);
    double sum = 0.0;
    for (mochi::Real3 const& k : _keypoints) {
      mochi::Real3 const a = Apply(r, k);
      mochi::Real3 const b = Apply(rGoal, k);
      double squared = 0.0;
      for (int i = 0; i < 3; ++i) {
        double const d = (static_cast<double>(p[i]) + a[i]) - (static_cast<double>(goal[i]) + b[i]);
        squared += d * d;
      }
      sum += std::sqrt(squared);
    }
    return 1.0 - std::tanh(sum / 3.0 / _std);
  }

 private:
  /* The rotation matrix of quaternion (x, y, z, w), normalized first. */
  [[nodiscard]] static mochi::Matrix3x3r RotationOf(float x, float y, float z, float w) {
    mochi::real const n = std::sqrt(
        mochi::real{x} * x + mochi::real{y} * y + mochi::real{z} * z + mochi::real{w} * w);
    return mochi::ToMatrix3x3(mochi::Quaternion(x / n, y / n, z / n, w / n));
  }
  [[nodiscard]] static mochi::Real3 Apply(mochi::Matrix3x3r const& m, mochi::Real3 const& v) {
    return {
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2]};
  }

  std::array<mochi::Real3, 3> _keypoints{};
  double _std = 1.0;
  int _position = -1;
  int _rotation = -1;
  int _target = -1;
};

class ToleranceBackslide final : public Term {
 public:
  static std::unique_ptr<Term> Make(TermBind& bind) {
    auto const p = bind.Params<pose::ToleranceBackslideParams>();
    if (!Fits(bind, !p.command.empty() && p.cap > 0.0, "needs a command and a cap above 0")) {
      return nullptr;
    }
    auto term = std::make_unique<ToleranceBackslide>();
    term->_cap = p.cap;
    term->_tolerance = Tolerance::Bind(bind, p.command, p.toleranceScale);
    return term;
  }
  double Value(TermView const& view, Span<float> /*state*/) const override {
    if (_tolerance.NewGoal(view)) {
      return 0.0;
    }
    double const slide =
        _tolerance.Scaled(view, _tolerance.rho) - _tolerance.Scaled(view, _tolerance.bestBefore);
    return -std::min(_cap, std::max(slide, 0.0));
  }

 private:
  Tolerance _tolerance;
  double _cap = 3.0;
};

class TolerancePotential final : public Term {
 public:
  static std::unique_ptr<Term> Make(TermBind& bind) {
    auto const p = bind.Params<pose::TolerancePotentialParams>();
    if (!Fits(
            bind,
            !p.command.empty() && p.gamma > 0.0 && p.cap > 0.0,
            "needs a command, and gamma and cap above 0")) {
      return nullptr;
    }
    auto term = std::make_unique<TolerancePotential>();
    term->_gamma = p.gamma;
    term->_cap = p.cap;
    term->_tolerance = Tolerance::Bind(bind, p.command);
    return term;
  }
  double Value(TermView const& view, Span<float> /*state*/) const override {
    if (_tolerance.NewGoal(view)) {
      return 0.0;
    }
    double const now = -std::min(_cap, Tolerance::Read(view, _tolerance.rho));
    double const before = -std::min(_cap, Tolerance::Read(view, _tolerance.rhoBefore));
    return _gamma * now - before;
  }

 private:
  Tolerance _tolerance;
  double _gamma = 1.0;
  double _cap = 50.0;
};

class ToleranceDwell final : public Term {
 public:
  static std::unique_ptr<Term> Make(TermBind& bind) {
    auto const p = bind.Params<pose::ToleranceDwellParams>();
    if (!Fits(bind, !p.command.empty() && p.rhoMax > 0.0, "needs a command and a rhoMax above 0")) {
      return nullptr;
    }
    auto term = std::make_unique<ToleranceDwell>();
    term->_rhoMax = p.rhoMax;
    term->_tolerance = Tolerance::Bind(bind, p.command, p.toleranceScale);
    return term;
  }
  double Value(TermView const& view, Span<float> /*state*/) const override {
    return !_tolerance.NewGoal(view) && _tolerance.Scaled(view, _tolerance.rho) <= _rhoMax ? 1.0
                                                                                           : 0.0;
  }

 private:
  Tolerance _tolerance;
  double _rhoMax = 1.0;
};

class ToleranceImprovement final : public Term {
 public:
  static std::unique_ptr<Term> Make(TermBind& bind) {
    auto const p = bind.Params<pose::ToleranceImprovementParams>();
    if (!Fits(bind, !p.command.empty() && p.beta > 0.0, "needs a command and a beta above 0")) {
      return nullptr;
    }
    auto term = std::make_unique<ToleranceImprovement>();
    term->_beta = p.beta;
    term->_tolerance = Tolerance::Bind(bind, p.command, p.toleranceScale);
    return term;
  }
  double Value(TermView const& view, Span<float> /*state*/) const override {
    if (_tolerance.NewGoal(view)) {
      return 0.0;
    }
    double const gain = U(_tolerance.Scaled(view, _tolerance.rho)) -
        U(_tolerance.Scaled(view, _tolerance.bestBefore));
    return std::max(gain, 0.0);
  }

 private:
  [[nodiscard]] double U(double rho) const {
    return 0.5 * (1.0 + std::tanh((1.0 - rho) / _beta));
  }

  Tolerance _tolerance;
  double _beta = 0.5;
};

class JointMargin final : public Term {
 public:
  static std::unique_ptr<Term> Make(TermBind& bind) {
    auto const p = bind.Params<pose::JointMarginParams>();
    if (!Fits(
            bind,
            !p.joints.empty() && !p.command.empty() && p.epsilon > 0.0 && p.rhoGate > 0.0,
            "needs joints, a command, and epsilon and rhoGate above 0")) {
      return nullptr;
    }
    auto term = std::make_unique<JointMargin>();
    term->_epsilon = p.epsilon;
    term->_rhoGate = p.rhoGate;
    term->_normalized = bind.Feature(names::FeatureOf(p.joints, names::kJointsNormalized));
    term->_rho = bind.Feature(names::FeatureOf(p.command, "rho"), 1);
    return term;
  }
  double Value(TermView const& view, Span<float> /*state*/) const override {
    if (!(view.Feature(_rho)[0] > _rhoGate)) {
      return 0.0;
    }
    double margin = 0.5;
    // A joint normalized to n in [-1, 1] over its limits lies (1 - |n|) / 2 of its range from the
    // nearer one.
    for (float const n : view.Feature(_normalized)) {
      margin = std::min(margin, 0.5 * (1.0 - std::abs(static_cast<double>(n))));
    }
    return std::clamp(1.0 - margin / _epsilon, 0.0, 1.0);
  }

 private:
  int _normalized = -1;
  int _rho = -1;
  double _epsilon = 0.05;
  double _rhoGate = 10.0;
};

/* A hinge regulariser: the norm n of a slice of a feature beyond a deadband, optionally only
   while the norm of a slice of a gate feature is below a threshold. */
class NormHinge final : public Term {
 public:
  static std::unique_ptr<Term> Make(TermBind& bind) {
    auto const p = bind.Params<pose::NormHingeParams>();
    if (!Fits(bind, !p.feature.empty(), "needs a feature")) {
      return nullptr;
    }
    auto term = std::make_unique<NormHinge>();
    term->_feature = bind.Feature(p.feature, &term->_width);
    if (bind.Failed()) {
      return nullptr;
    }
    if (p.gate) {
      term->_gate = bind.Feature(*p.gate, &term->_gateWidth);
      if (bind.Failed()) {
        return nullptr;
      }
    }
    int const n = p.count.value_or(term->_width - p.first);
    int const gn = p.gateCount.value_or(term->_gateWidth - p.gateFirst);
    if (!Fits(
            bind,
            p.deadband >= 0.0 && Slice(p.first, n, term->_width) &&
                (p.reduce == "squared" || p.reduce == "indicator" || p.reduce == "norm") &&
                p.gate.has_value() == p.gateBelow.has_value() &&
                (!p.gate || (*p.gateBelow > 0.0 && Slice(p.gateFirst, gn, term->_gateWidth))),
            "needs a deadband >= 0, first and count picking values within the feature, a reduce "
            "squared, indicator or norm, and with a gate a gateBelow > 0 and gateFirst and "
            "gateCount picking values within the gate feature")) {
      return nullptr;
    }
    term->_deadband = p.deadband;
    term->_first = p.first;
    term->_count = n;
    term->_reduce = p.reduce;
    term->_gateFirst = p.gateFirst;
    term->_gateCount = gn;
    term->_gateBelow = p.gateBelow.value_or(0.0);
    return term;
  }

  double Value(TermView const& view, Span<float> /*state*/) const override {
    if (_gate >= 0 && Norm(view.Feature(_gate), _gateFirst, _gateCount) >= _gateBelow) {
      return 0.0;
    }
    double const excess = Norm(view.Feature(_feature), _first, _count) - _deadband;
    if (excess <= 0.0) {
      return 0.0;
    }
    return _reduce == "indicator" ? 1.0 : _reduce == "norm" ? excess : excess * excess;
  }

 private:
  static bool Slice(int first, int count, int width) {
    return first >= 0 && count >= 1 && first + count <= width;
  }

  static double Norm(Span<float const> values, int first, int count) {
    double squares = 0.0;
    for (int i = first; i < first + count; ++i) {
      squares += static_cast<double>(values[i]) * values[i];
    }
    return std::sqrt(squares);
  }

  int _feature = -1;
  int _width = 0;
  int _first = 0;
  int _count = 1;
  double _deadband = 0.0;
  std::string _reduce;
  int _gate = -1;
  int _gateWidth = 0;
  int _gateFirst = 0;
  int _gateCount = 1;
  double _gateBelow = 0.0;
};

class ToleranceCurriculum final : public Curriculum {
 public:
  static std::unique_ptr<Curriculum> Make(TermBind& bind) {
    auto const p = bind.Params<pose::ToleranceCurriculumParams>();
    if (!Fits(
            bind,
            !p.command.empty() && !p.toleranceScale.empty() && p.threshold > 0.0 &&
                p.threshold <= 1.0 && p.shrink > 0.0 && p.shrink < 1.0 && p.min >= 1.0,
            "needs a command, a toleranceScale, a threshold in (0, 1], a shrink in (0, 1) and a "
            "min of at least 1")) {
      return nullptr;
    }
    auto term = std::make_unique<ToleranceCurriculum>();
    term->_threshold = p.threshold;
    term->_shrink = p.shrink;
    term->_min = p.min;
    term->_best = bind.Feature(names::FeatureOf(p.command, "best"), 1);
    term->_scale = bind.Feature(std::string{kGlobalPrefix} + p.toleranceScale, 1);
    return term;
  }
  double Contribution(TermView const& ended, Span<float> /*state*/) const override {
    bool const entered =
        ended.Feature(_best)[0] <= std::max(1.0, static_cast<double>(ended.Feature(_scale)[0]));
    return 1.0 + (entered ? kEntered : 0.0);
  }
  [[nodiscard]] double Pool(
      double value,
      Span<double const> stepSums,
      WindowProgress const& /*progress*/) const override {
    double total = 0.0;
    for (double const sum : stepSums) {
      total += sum;
    }
    double const entered = std::floor(total / kEntered);
    double const ended = total - entered * kEntered;
    if (ended < 0.5 || entered < _threshold * ended) {
      return value;
    }
    return std::max(_min, value * _shrink);
  }

 private:
  /* An episode contributes 1, plus kEntered when it entered, so a window's sum carries both counts:
     2^23 is the largest base whose contribution stays exact as a float, and the window's sum (in
     doubles) is exact below 2^23 ended episodes. */
  static constexpr double kEntered = 8388608.0;

  int _best = -1;
  int _scale = -1;
  double _threshold = 0.5;
  double _shrink = 0.7;
  double _min = 1.0;
};

} // namespace

void RegisterPoseTerms(LabKinds& kinds) {
  kinds.Register(TermKind{"pose_keypoint_reward", &PoseKeypointReward::Make});
  kinds.Register(TermKind{"tolerance_backslide", &ToleranceBackslide::Make});
  kinds.Register(TermKind{"tolerance_potential", &TolerancePotential::Make});
  kinds.Register(TermKind{"tolerance_dwell", &ToleranceDwell::Make});
  kinds.Register(TermKind{"tolerance_improvement", &ToleranceImprovement::Make});
  kinds.Register(TermKind{"joint_margin", &JointMargin::Make});
  kinds.Register(TermKind{"norm_hinge", &NormHinge::Make});
  kinds.Register(CurriculumKind{"tolerance_curriculum", &ToleranceCurriculum::Make});
}

} // namespace superdex::lab
