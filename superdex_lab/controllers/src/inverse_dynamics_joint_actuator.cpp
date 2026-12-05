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

#include <superdex_lab/controllers/inverse_dynamics_joint_actuator.h>

#include <superdex/control/robot_model.h>

#include <Eigen/Geometry>

#include <fstream>
#include <optional>
#include <sstream>
#include <string>
#include <utility>

using namespace mochi;
using namespace superdex::robotics;

namespace {

real PerJoint(DynamicArray<real> const& values, int i) {
  return values.size() == 1 ? values[0] : values[i];
}

std::optional<std::string> ReadFile(std::string const& path) {
  std::ifstream file{path};
  if (!file) {
    return std::nullopt;
  }
  std::stringstream text;
  text << file.rdbuf();
  return text.str();
}

} // namespace

struct InverseDynamicsJointActuator::Impl {
  Actor* actor = nullptr;
  bool explicitLaw = false;
  bool gravityPd = false;
  bool velocityFeedForward = true;
  bool accelerationFeedForward = true;
  std::unique_ptr<JointActuator> joints;
  std::shared_ptr<superdex::control::RobotModel const> model;
  std::unique_ptr<superdex::control::ModelWorkspace> workspace;
  DynamicArray<InverseDynamicsJointActuatorGains> law;
  // Per-step buffers, kept to avoid allocating in Compute.
  superdex::control::RobotState state;
  Eigen::VectorXd pdAcceleration;
  Eigen::VectorXd referenceAcceleration;
  Eigen::VectorXd effort;
  DynamicArray<JointActuatorGains> gains;
  DynamicArray<JointActuatorTargets> targets;
  /* The targets per DOF of the actor, which the joints' actuator reads. */
  DynamicArray<JointActuatorTargets> dofTargets;

  /* The joints' pd gains: GravityPd's are the law's (an ideal pd's when explicit); the implicit
     law's are set at every Compute, and the explicit law's motor only clips. */
  void WriteJointGains(Error& error) {
    DynamicArray<JointActuatorGains> written(joints->GetGains().begin(), joints->GetGains().end());
    for (std::size_t i = 0; i < written.size(); ++i) {
      written[i].effortLimit = law[i].effortLimit;
      if (gravityPd) {
        written[i].stiffness = law[i].kp;
        written[i].damping = law[i].kd;
      }
    }
    joints->SetGains(written, error);
  }

  void ReadGravity() {
    Real3 const g = actor->GetScene()->GetGravity();
    Real4 const q = actor->GetRootTransform().GetRotation().ToReal4();
    Eigen::Quaterniond const worldFromRoot{q[3], q[0], q[1], q[2]};
    workspace->SetGravity(worldFromRoot.conjugate() * Eigen::Vector3d{g[0], g[1], g[2]});
  }
};

InverseDynamicsJointActuator::InverseDynamicsJointActuator(
    Actor* actor,
    InverseDynamicsJointActuatorParams const& params,
    Error& error)
    : ActuatorBase(actor, error), _impl{std::make_unique<Impl>()} {
  MOCHI_ERROR_RETURN(error);
  Impl& s = *_impl;
  s.actor = actor;
  s.explicitLaw = params.explicitLaw;
  s.gravityPd = params.law == InverseDynamicsLaw::GravityPd;
  s.velocityFeedForward = params.velocityFeedForward;
  s.accelerationFeedForward = params.accelerationFeedForward;
  JointActuatorParams joints;
  joints.type = !params.explicitLaw ? JointActuatorType::Pd
      : s.gravityPd                 ? JointActuatorType::IdealPd
                                    : JointActuatorType::Motor;
  joints.joints = params.joints;
  joints.effortLimit = params.effortLimit;
  joints.armature = params.armature;
  joints.frictionloss = params.frictionloss;
  joints.viscousDamping = params.viscousDamping;
  if (joints.type != JointActuatorType::Motor) {
    joints.stiffness = {0_r};
    joints.damping = {0_r};
  }
  s.joints = std::make_unique<JointActuator>(actor, joints, error);
  MOCHI_ERROR_RETURN(error);
  int const n = isize(s.joints->GetDofs());
  for (DynamicArray<real> const* gains : {&params.kp, &params.kd}) {
    MOCHI_ERROR_IF(
        gains->empty() || (gains->size() > 1 && isize(*gains) != n),
        error,
        "InverseDynamicsJointActuator: give kp and kd, one value per joint or one value");
    for (real const value : *gains) {
      MOCHI_ERROR_IF(
          !IsFinite(value) || value < 0_r,
          error,
          "InverseDynamicsJointActuator: kp and kd must be finite and not negative");
    }
  }
  MOCHI_ERROR_RETURN(error);
  for (int i = 0; i < n; ++i) {
    s.law.push_back(
        {.kp = PerJoint(params.kp, i),
         .kd = PerJoint(params.kd, i),
         .effortLimit = s.joints->GetGains()[i].effortLimit});
  }

  std::optional<std::string> urdf = ReadFile(params.modelPath.c_str());
  MOCHI_ERROR_IF(!urdf, error, "InverseDynamicsJointActuator could not read modelPath");
  MOCHI_ERROR_RETURN(error);
  // The model's rotor inertia is the simulated joints' (after the armature overrides).
  ArticulatedShapeInfo const shape = actor->GetArticulatedShapeInfo(error);
  Span<real const> const inertia = actor->GetArticulatedJointInertiaParams(error);
  MOCHI_ERROR_RETURN(error);
  superdex::control::RobotModelConfig config;
  config.urdf = *std::move(urdf);
  config.armature.resize(n);
  for (int i = 0; i < n; ++i) {
    DynamicString const& name = s.joints->GetJointNames()[i];
    config.controlledJoints.emplace_back(name.c_str());
    for (int joint = 0; joint < isize(shape.jointNames); ++joint) {
      if (shape.jointNames[joint] == name) {
        config.armature[i] = inertia[joint];
      }
    }
  }
  config.gravityCompensation = params.gravityCompensation
      ? superdex::control::GravityCompensation::Full
      : superdex::control::GravityCompensation::None;
  std::string modelError;
  s.model = superdex::control::RobotModel::Create(config, modelError);
  if (s.model == nullptr) {
    MOCHI_LOG_ERROR("InverseDynamicsJointActuator: %s", modelError.c_str());
  }
  MOCHI_ERROR_IF(
      s.model == nullptr || s.model->PassiveCount() != 0,
      error,
      "InverseDynamicsJointActuator rejects its model (it needs the matched joints, no passive "
      "joints)");
  MOCHI_ERROR_RETURN(error);
  s.workspace = std::make_unique<superdex::control::ModelWorkspace>(s.model);
  s.state.q.setZero(n);
  s.state.dq.setZero(n);
  s.state.qPassive.setZero(0);
  s.state.dqPassive.setZero(0);
  s.pdAcceleration.setZero(n);
  s.referenceAcceleration.setZero(n);
  s.effort.setZero(n);
  s.gains.resize(n);
  s.targets.resize(n);
  s.ReadGravity();
  if (s.gravityPd) {
    s.WriteJointGains(error);
  }
}

InverseDynamicsJointActuator::~InverseDynamicsJointActuator() = default;

void InverseDynamicsJointActuator::Reset() {
  _impl->joints->Reset();
  _impl->ReadGravity();
}

void InverseDynamicsJointActuator::RefreshGravity() {
  _impl->ReadGravity();
}

Span<DynamicString const> InverseDynamicsJointActuator::GetJointNames() const {
  return _impl->joints->GetJointNames();
}

Span<int const> InverseDynamicsJointActuator::GetDofs() const {
  return _impl->joints->GetDofs();
}

Span<real const> InverseDynamicsJointActuator::GetNetEfforts() const {
  return _impl->joints->GetNetEfforts();
}

Span<InverseDynamicsJointActuatorGains const> InverseDynamicsJointActuator::GetGains() const {
  return _impl->law;
}

Span<real const> InverseDynamicsJointActuator::GetNaturalDamping() const {
  return _impl->joints->GetNaturalDamping();
}

void InverseDynamicsJointActuator::SetGains(
    Span<InverseDynamicsJointActuatorGains const> gains,
    Error& error) {
  MOCHI_ERROR_RETURN(error);
  Impl& s = *_impl;
  MOCHI_ERROR_IF(
      gains.size() != s.law.size(),
      error,
      "InverseDynamicsJointActuator::SetGains needs one entry per joint");
  for (InverseDynamicsJointActuatorGains const& g : gains) {
    MOCHI_ERROR_IF(
        !IsFinite(g.kp) || !IsFinite(g.kd) || !IsFinite(g.effortLimit) || g.kp < 0_r || g.kd < 0_r,
        error,
        "InverseDynamicsJointActuator::SetGains: gains must be finite, Kp and Kd not negative");
  }
  MOCHI_ERROR_RETURN(error);
  s.law.assign(gains.begin(), gains.end());
  s.WriteJointGains(error);
}

void InverseDynamicsJointActuator::SetNaturalDamping(Span<real const> damping, Error& error) {
  _impl->joints->SetNaturalDamping(damping, error);
}

void InverseDynamicsJointActuator::Compute(
    Span<JointActuatorTargets const> targets,
    Span<real const> accelerations,
    Span<real const> positions,
    Span<real const> velocities,
    Span<real> efforts,
    Error& error) {
  MOCHI_ERROR_RETURN(error);
  Impl& s = *_impl;
  Span<int const> const dofs = s.joints->GetDofs();
  int const n = isize(dofs);
  for (int i = 0; i < n; ++i) {
    int const d = dofs[i];
    s.state.q[i] = positions[d];
    s.state.dq[i] = velocities[d];
    if (s.gravityPd) {
      continue;
    }
    real const referenceVelocity = s.velocityFeedForward ? targets[d].velocity : 0_r;
    s.pdAcceleration[i] = s.law[i].kp * (targets[d].position - positions[d]) +
        s.law[i].kd * (referenceVelocity - velocities[d]);
    s.referenceAcceleration[i] =
        s.accelerationFeedForward && !accelerations.empty() ? accelerations[d] : 0.0;
  }
  MOCHI_ERROR_IF(
      s.workspace->Update(s.state) != superdex::control::Status::Ok,
      error,
      "InverseDynamicsJointActuator: the model rejects the joints' state");
  MOCHI_ERROR_RETURN(error);
  if (s.gravityPd) {
    Eigen::VectorXd const& gravity = s.workspace->Gravity();
    for (int i = 0; i < n; ++i) {
      s.targets[i] = {
          .position = targets[dofs[i]].position, .effort = static_cast<real>(gravity[i])};
    }
  } else {
    Eigen::MatrixXd const& mass = s.workspace->MassMatrix();
    // Bias(): Coriolis, centrifugal and gravity efforts (gravity compensated in full).
    s.effort.noalias() = mass * s.referenceAcceleration;
    s.effort += s.workspace->Bias();
    if (s.explicitLaw) {
      s.effort.noalias() += mass * s.pdAcceleration;
      for (int i = 0; i < n; ++i) {
        s.targets[i] = {.effort = static_cast<real>(s.effort[i])};
      }
    } else {
      // Only diag(M) goes into the per-joint implicit PD (the joints' viscous damping is per
      // joint); the cross terms of M are explicit in the effort target.
      for (int i = 0; i < n; ++i) {
        double coupling = 0.0;
        for (int j = 0; j < n; ++j) {
          if (j != i) {
            coupling += mass(i, j) * s.pdAcceleration[j];
          }
        }
        real const inertia = static_cast<real>(mass(i, i));
        s.gains[i] = {
            .stiffness = inertia * s.law[i].kp,
            .damping = inertia * s.law[i].kd,
            .effortLimit = s.law[i].effortLimit};
        int const d = dofs[i];
        s.targets[i] = {
            .position = targets[d].position,
            .velocity = s.velocityFeedForward ? targets[d].velocity : 0_r,
            .effort = static_cast<real>(s.effort[i] + coupling)};
      }
      s.joints->SetGains(s.gains, error);
      MOCHI_ERROR_RETURN(error);
    }
  }
  s.dofTargets.resize(targets.size());
  for (int i = 0; i < n; ++i) {
    s.dofTargets[dofs[i]] = s.targets[i];
  }
  s.joints->Compute(s.dofTargets, positions, velocities, efforts, error);
}
