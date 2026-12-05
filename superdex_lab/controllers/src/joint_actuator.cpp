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

#include <superdex_lab/controllers/joint_actuator.h>

#include <algorithm>
#include <limits>
// std::regex, as the open-source build has no RE2: the expressions are short bot-file patterns,
// matched when an actuator is built.
// @lint-ignore-every CLANGTIDY facebook-hte-StdRegexIsAwful
// @lint-ignore CLANGTIDY facebook-hte-BadInclude-regex
#include <regex>
#include <string>

using namespace mochi;
using namespace superdex::robotics;

namespace {

/* The value of a per-joint array for joint @p i: its own, the one shared value, or @p fallback when
 * the array is empty. */
real PerJoint(DynamicArray<real> const& values, int i, real fallback) {
  if (values.empty()) {
    return fallback;
  }
  return values.size() == 1 ? values[0] : values[i];
}

bool TakesPdGains(JointActuatorType type) {
  switch (type) {
    case JointActuatorType::Motor:
      return false;
    case JointActuatorType::Position:
    case JointActuatorType::Pd:
    case JointActuatorType::IdealPd:
      return true;
  }
  return false;
}

/* Whether the joint's viscous damping carries kd, for the solver to apply implicitly. */
bool HasImplicitDamping(JointActuatorType type) {
  return type == JointActuatorType::Position || type == JointActuatorType::Pd;
}

} // namespace

JointActuatorEffort superdex::robotics::ComputeJointActuatorEffort(
    JointActuatorType type,
    JointActuatorGains const& gains,
    JointActuatorTargets const& targets,
    real position,
    real velocity) {
  real const limit =
      gains.effortLimit < 0_r ? std::numeric_limits<real>::infinity() : gains.effortLimit;
  real const spring = gains.stiffness * (targets.position - position);
  switch (type) {
    case JointActuatorType::Motor: {
      real const effort = gains.gear * Clamp(targets.effort, -limit, limit);
      return {.applied = effort, .net = effort};
    }
    case JointActuatorType::IdealPd: {
      real const effort = Clamp(
          spring + gains.damping * (targets.velocity - velocity) + targets.effort, -limit, limit);
      return {.applied = effort, .net = effort};
    }
    case JointActuatorType::Position:
    case JointActuatorType::Pd: {
      real const drive = type == JointActuatorType::Pd
          ? spring + gains.damping * targets.velocity + targets.effort
          : spring;
      real const damping = gains.damping * velocity;
      real const applied = Clamp(drive, -limit + damping, limit + damping);
      return {.applied = applied, .net = applied - damping};
    }
  }
  return {};
}

namespace {

/* @p expression as an ECMAScript regular expression; empty when it is not one. std::regex throws
 * on an invalid expression and on one too complex to match; both inputs are short (an expression
 * from a bot file and a joint name). */
std::optional<std::regex> CompileJointExpression(std::string const& expression) {
  try {
    return std::regex{expression, std::regex::ECMAScript};
  } catch (std::regex_error const&) {
    return std::nullopt;
  }
}

/* Whether @p expression matches all of @p name; empty when it is too complex to match. */
std::optional<bool> MatchesAll(std::regex const& expression, char const* name) {
  try {
    return std::regex_match(name, expression);
  } catch (std::regex_error const&) {
    return std::nullopt;
  }
}

} // namespace

std::optional<bool> superdex::robotics::MatchJointName(
    std::string const& expression,
    std::string const& name) {
  std::optional<std::regex> const compiled = CompileJointExpression(expression);
  return compiled ? MatchesAll(*compiled, name.c_str()) : std::nullopt;
}

DynamicArray<int> superdex::robotics::MatchJointActuatorJoints(
    Span<DynamicString const> expressions,
    Span<DynamicString const> jointNames,
    Span<int const> dofCounts,
    Error& error) {
  DynamicArray<int> matches;
  MOCHI_ERROR_IF(
      dofCounts.size() != jointNames.size(), error, "JointActuator needs a DOF count per joint");
  MOCHI_ERROR_RETURN(error, matches);
  for (DynamicString const& expression : expressions) {
    // Compiled once for all the joints.
    std::optional<std::regex> const compiled = CompileJointExpression(expression.c_str());
    if (!compiled) {
      MOCHI_LOG("JointActuator: '%s' is not a regular expression", expression.c_str());
      MOCHI_ERROR_SET(error, "JointActuator: a joint expression is not a regular expression");
      return matches;
    }
    bool matched = false;
    for (int joint = 0; joint < isize(jointNames); ++joint) {
      if (dofCounts[joint] == 0) {
        continue;
      }
      std::optional<bool> const match = MatchesAll(*compiled, jointNames[joint].c_str());
      if (!match) {
        MOCHI_LOG(
            "JointActuator: '%s' is too complex to match joint %s",
            expression.c_str(),
            jointNames[joint].c_str());
        MOCHI_ERROR_SET(error, "JointActuator: a joint expression is too complex to match");
        return matches;
      }
      if (!*match) {
        continue;
      }
      matched = true;
      bool const twice = std::find(matches.begin(), matches.end(), joint) != matches.end();
      bool const notOneDof = dofCounts[joint] != 1;
      if (twice || notOneDof) {
        MOCHI_LOG("JointActuator: joint %s", jointNames[joint].c_str());
      }
      MOCHI_ERROR_IF(twice, error, "JointActuator matches a joint twice");
      MOCHI_ERROR_IF(notOneDof, error, "JointActuator: a matched joint does not have one DOF");
      MOCHI_ERROR_RETURN(error, matches);
      matches.push_back(joint);
    }
    if (!matched) {
      MOCHI_LOG("JointActuator: '%s' matches no joint", expression.c_str());
    }
    MOCHI_ERROR_IF(!matched, error, "JointActuator: a joint expression matches no joint");
    MOCHI_ERROR_RETURN(error, matches);
  }
  return matches;
}

JointActuator::JointActuator(Actor* actor, JointActuatorParams const& params, Error& error)
    : ActuatorBase(actor, error), _type{params.type} {
  MOCHI_ERROR_RETURN(error);
  MOCHI_ERROR_IF(
      actor->GetType() != ActorType::Articulated,
      error,
      "JointActuator needs an articulated actor");
  MOCHI_ERROR_IF(params.joints.empty(), error, "JointActuator needs joints");
  MOCHI_ERROR_RETURN(error);
  ArticulatedShapeInfo const shape = actor->GetArticulatedShapeInfo(error);
  MOCHI_ERROR_RETURN(error);
  DynamicArray<DynamicString> names;
  DynamicArray<int> dofCounts;
  for (int joint = 0; joint < isize(shape.jointNames); ++joint) {
    names.push_back(shape.jointNames[joint]);
    dofCounts.push_back(shape.dofInfo[joint].GetSize());
  }
  _joints = MatchJointActuatorJoints(params.joints, names, dofCounts, error);
  MOCHI_ERROR_RETURN(error);
  for (int const joint : _joints) {
    _dofs.push_back(shape.dofInfo[joint].offset);
    _jointNames.push_back(shape.jointNames[joint]);
  }
  int const n = isize(_joints);
  for (DynamicArray<real> const* values :
       {&params.stiffness,
        &params.damping,
        &params.effortLimit,
        &params.gear,
        &params.armature,
        &params.frictionloss,
        &params.viscousDamping}) {
    MOCHI_ERROR_IF(
        values->size() > 1 && isize(*values) != n,
        error,
        "JointActuator: give one value per matched joint or one value");
    for (real const value : *values) {
      MOCHI_ERROR_IF(
          !IsFinite(value) || (value < 0_r && values != &params.effortLimit),
          error,
          "JointActuator: gains and joint parameters must be finite and not negative");
    }
  }
  bool const pd = TakesPdGains(_type);
  MOCHI_ERROR_IF(
      pd && params.stiffness.empty(), error, "JointActuator: a PD actuator needs a stiffness");
  MOCHI_ERROR_IF(
      !pd && (!params.stiffness.empty() || !params.damping.empty()),
      error,
      "JointActuator: a motor takes no stiffness or damping");
  MOCHI_ERROR_IF(
      _type != JointActuatorType::Motor && !params.gear.empty(),
      error,
      "JointActuator: only a motor takes a gear");
  MOCHI_ERROR_RETURN(error);

  _gains.resize(n);
  for (int i = 0; i < n; ++i) {
    _gains[i] = {
        .stiffness = PerJoint(params.stiffness, i, 0_r),
        .damping = PerJoint(params.damping, i, 0_r),
        .effortLimit = PerJoint(params.effortLimit, i, kEffortUnbounded),
        .gear = PerJoint(params.gear, i, 1_r)};
  }
  Span<ArticulatedJointFrictionParams const> const friction =
      actor->GetArticulatedJointFrictionParams(error);
  MOCHI_ERROR_RETURN(error);
  DynamicArray<ArticulatedJointFrictionParams> edited(friction.begin(), friction.end());
  _naturalDamping.resize(n);
  for (int i = 0; i < n; ++i) {
    _naturalDamping[i] = PerJoint(params.viscousDamping, i, friction[_joints[i]].viscous);
    if (!params.frictionloss.empty()) {
      // mjlab's frictionloss is plain dry friction, without stiction.
      edited[_joints[i]].coulomb = PerJoint(params.frictionloss, i, 0_r);
      edited[_joints[i]].stictionExtra = 0_r;
      edited[_joints[i]].stribeckVel = 0_r;
    }
  }
  if (!params.frictionloss.empty()) {
    actor->SetArticulatedJointFrictionParams(edited, error);
  }
  if (!params.armature.empty()) {
    Span<real const> const current = actor->GetArticulatedJointInertiaParams(error);
    MOCHI_ERROR_RETURN(error);
    DynamicArray<real> inertia(current.begin(), current.end());
    for (int i = 0; i < n; ++i) {
      inertia[_joints[i]] = PerJoint(params.armature, i, 0_r);
    }
    actor->SetArticulatedJointInertiaParams(inertia, error);
  }
  _netEfforts.resize(n);
  std::fill(_netEfforts.begin(), _netEfforts.end(), 0_r);
  WriteViscousDamping(error);
}

JointActuator::~JointActuator() = default;

void JointActuator::Reset() {
  ErrorLog error;
  WriteViscousDamping(error);
}

Span<DynamicString const> JointActuator::GetJointNames() const {
  return _jointNames;
}

Span<int const> JointActuator::GetDofs() const {
  return _dofs;
}

Span<JointActuatorGains const> JointActuator::GetGains() const {
  return _gains;
}

Span<real const> JointActuator::GetNaturalDamping() const {
  return _naturalDamping;
}

void JointActuator::SetGains(Span<JointActuatorGains const> gains, Error& error) {
  MOCHI_ERROR_IF(
      gains.size() != _gains.size(), error, "JointActuator::SetGains needs one gain per joint");
  for (JointActuatorGains const& g : gains) {
    MOCHI_ERROR_IF(
        !IsFinite(g.stiffness) || !IsFinite(g.damping) || !IsFinite(g.effortLimit) ||
            !IsFinite(g.gear) || g.stiffness < 0_r || g.damping < 0_r || g.gear < 0_r,
        error,
        "JointActuator::SetGains: gains must be finite and not negative");
  }
  MOCHI_ERROR_RETURN(error);
  _gains.assign(gains.begin(), gains.end());
  WriteViscousDamping(error);
}

void JointActuator::SetNaturalDamping(Span<real const> damping, Error& error) {
  MOCHI_ERROR_IF(
      damping.size() != _naturalDamping.size(),
      error,
      "JointActuator::SetNaturalDamping needs one value per joint");
  for (real const d : damping) {
    MOCHI_ERROR_IF(
        !IsFinite(d) || d < 0_r,
        error,
        "JointActuator::SetNaturalDamping: damping must be finite and not negative");
  }
  MOCHI_ERROR_RETURN(error);
  _naturalDamping.assign(damping.begin(), damping.end());
  WriteViscousDamping(error);
}

void JointActuator::Compute(
    Span<JointActuatorTargets const> targets,
    Span<real const> positions,
    Span<real const> velocities,
    Span<real> efforts,
    Error& error) {
  MOCHI_ERROR_RETURN(error);
  MOCHI_ERROR_IF(
      targets.size() != positions.size() || velocities.size() != positions.size() ||
          efforts.size() != positions.size(),
      error,
      "JointActuator::Compute needs targets, positions, velocities and efforts per DOF");
  MOCHI_ERROR_RETURN(error);
  for (int i = 0; i < isize(_dofs); ++i) {
    int const d = _dofs[i];
    MOCHI_ERROR_IF(d >= isize(positions), error, "JointActuator::Compute: too few DOFs");
    MOCHI_ERROR_RETURN(error);
    JointActuatorEffort const effort =
        ComputeJointActuatorEffort(_type, _gains[i], targets[d], positions[d], velocities[d]);
    efforts[d] = effort.applied;
    _netEfforts[i] = effort.net;
  }
}

Span<real const> JointActuator::GetNetEfforts() const {
  return _netEfforts;
}

void JointActuator::WriteViscousDamping(Error& error) {
  Actor* const actor = GetActor();
  MOCHI_ERROR_IF(actor == nullptr, error, "JointActuator: its actor is gone");
  MOCHI_ERROR_RETURN(error);
  Span<ArticulatedJointFrictionParams const> const current =
      actor->GetArticulatedJointFrictionParams(error);
  MOCHI_ERROR_RETURN(error);
  DynamicArray<ArticulatedJointFrictionParams> friction(current.begin(), current.end());
  bool const implicit = HasImplicitDamping(_type);
  for (int i = 0; i < isize(_joints); ++i) {
    friction[_joints[i]].viscous = _naturalDamping[i] + (implicit ? _gains[i].damping : 0_r);
  }
  actor->SetArticulatedJointFrictionParams(friction, error);
}
