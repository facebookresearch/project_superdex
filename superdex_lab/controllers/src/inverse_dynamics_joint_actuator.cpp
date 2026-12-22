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
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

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
  bool gravityCompensation = true;
  bool velocityFeedForward = true;
  bool accelerationFeedForward = true;
  std::unique_ptr<JointActuator> joints;
  std::shared_ptr<superdex::control::RobotModel const> model;
  std::unique_ptr<superdex::control::ModelWorkspace> workspace;
  std::optional<mochi::TransformRT> nominalWorldFromRoot;
  std::vector<int> passiveDofs;
  bool hasExplicitEffortScale = false;
  std::vector<real> effortScale;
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

  /* Validates and installs an immutable shared RobotModel and its passive DOF mapping. Never reads
   * live actor joint inertia parameters. Synchronizes effort clipping with the model's limits. */
  void BindSharedModel(
      std::shared_ptr<superdex::control::RobotModel const> sharedModel,
      std::vector<int> passiveDofIndices,
      real effortLimitScale,
      Error& error) {
    MOCHI_ERROR_RETURN(error);
    MOCHI_ERROR_IF(
        sharedModel == nullptr, error, "InverseDynamicsJointActuator: sharedModel is null");
    MOCHI_ERROR_IF(
        !IsFinite(effortLimitScale) || effortLimitScale <= 0_r || effortLimitScale > 1_r,
        error,
        "InverseDynamicsJointActuator: effortLimitScale must be in (0, 1]");
    MOCHI_ERROR_RETURN(error);
    superdex::control::GravityCompensation const expectedGrav = gravityCompensation
        ? superdex::control::GravityCompensation::Full
        : superdex::control::GravityCompensation::None;
    MOCHI_ERROR_IF(
        sharedModel->GetGravityCompensation() != expectedGrav,
        error,
        "InverseDynamicsJointActuator: sharedModel gravityCompensation must be Full (when "
        "gravityCompensation is true) or None (when false); ExcludeActuatorModel is unsupported");
    int const n = isize(joints->GetDofs());
    MOCHI_ERROR_IF(
        sharedModel->ControlledCount() != n,
        error,
        "InverseDynamicsJointActuator: sharedModel controlled joint count does not match actuator");
    MOCHI_ERROR_RETURN(error);
    std::vector<std::string> const& modelJoints = sharedModel->ControlledJointNames();
    Span<DynamicString const> const actJoints = joints->GetJointNames();
    for (int i = 0; i < n; ++i) {
      MOCHI_ERROR_IF(
          modelJoints[static_cast<std::size_t>(i)] != actJoints[i].c_str(),
          error,
          "InverseDynamicsJointActuator: sharedModel controlled joints do not match actuator");
    }
    MOCHI_ERROR_RETURN(error);

    int const nPassive = sharedModel->PassiveCount();
    int const totalDofs = actor->GetNumDofs();
    MOCHI_ERROR_IF(
        static_cast<int>(passiveDofIndices.size()) != nPassive,
        error,
        "InverseDynamicsJointActuator: passiveDofIndices size does not match model passive count");
    MOCHI_ERROR_RETURN(error);
    if (nPassive > 0) {
      ArticulatedShapeInfo const shape = actor->GetArticulatedShapeInfo(error);
      MOCHI_ERROR_RETURN(error);
      std::vector<std::string_view> dofJointName;
      dofJointName.reserve(static_cast<std::size_t>(totalDofs));
      for (int joint = 0; joint < isize(shape.dofInfo); ++joint) {
        int const count = shape.dofInfo[joint].GetSize();
        std::string_view const jName = shape.jointNames[joint];
        for (int k = 0; k < count; ++k) {
          dofJointName.push_back(jName);
        }
      }
      MOCHI_ERROR_IF(
          static_cast<int>(dofJointName.size()) != totalDofs,
          error,
          "InverseDynamicsJointActuator: actor shape DOF count does not match actor->GetNumDofs()");
      MOCHI_ERROR_RETURN(error);

      std::unordered_set<int> controlledDofs(joints->GetDofs().begin(), joints->GetDofs().end());
      std::unordered_set<int> seenPassive;
      std::vector<std::string> const& passiveNames = sharedModel->PassiveJointNames();
      for (int i = 0; i < nPassive; ++i) {
        int const d = passiveDofIndices[static_cast<std::size_t>(i)];
        MOCHI_ERROR_IF(
            d < 0 || d >= totalDofs,
            error,
            "InverseDynamicsJointActuator: passiveDofIndices contains an out-of-range DOF");
        MOCHI_ERROR_RETURN(error);
        MOCHI_ERROR_IF(
            controlledDofs.contains(d),
            error,
            "InverseDynamicsJointActuator: passiveDofIndices overlaps a controlled joint DOF");
        MOCHI_ERROR_IF(
            !seenPassive.insert(d).second,
            error,
            "InverseDynamicsJointActuator: passiveDofIndices contains a duplicate DOF");
        MOCHI_ERROR_IF(
            dofJointName[static_cast<std::size_t>(d)] != passiveNames[static_cast<std::size_t>(i)],
            error,
            "InverseDynamicsJointActuator: passiveDofIndices entry does not match sharedModel "
            "passive joint name");
        MOCHI_ERROR_RETURN(error);
      }
    }

    auto newWorkspace = std::make_unique<superdex::control::ModelWorkspace>(sharedModel);
    Eigen::VectorXd const& modelEffort = sharedModel->Limits().effort;
    std::vector<real> newEffortLimits;
    newEffortLimits.reserve(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) {
      double const lim = modelEffort[i];
      MOCHI_ERROR_IF(
          !std::isfinite(lim) || lim <= 0.0,
          error,
          "InverseDynamicsJointActuator: sharedModel effort limit must be finite and positive");
      MOCHI_ERROR_RETURN(error);
      MOCHI_ERROR_IF(
          !IsFinite(effortLimitScale) || effortLimitScale <= 0_r || effortLimitScale > 1_r,
          error,
          "InverseDynamicsJointActuator: effortLimitScale must be finite and in (0, 1]");
      MOCHI_ERROR_RETURN(error);
      real resolvedScale = effortLimitScale;
      if (hasExplicitEffortScale && static_cast<std::size_t>(i) < effortScale.size()) {
        real const actorScale = effortScale[static_cast<std::size_t>(i)];
        MOCHI_ERROR_IF(
            effortLimitScale != 1_r && std::abs(effortLimitScale - actorScale) > 1e-5_r,
            error,
            "InverseDynamicsJointActuator: conflicting actuator effortScale and BindSharedModel "
            "effortLimitScale");
        MOCHI_ERROR_RETURN(error);
        resolvedScale = actorScale;
      }
      newEffortLimits.push_back(static_cast<real>(lim) * resolvedScale);
    }
    for (int i = 0; i < n; ++i) {
      law[i].effortLimit = newEffortLimits[static_cast<std::size_t>(i)];
    }
    model = std::move(sharedModel);
    workspace = std::move(newWorkspace);
    passiveDofs = std::move(passiveDofIndices);
    state.q.setZero(n);
    state.dq.setZero(n);
    state.qPassive.setZero(nPassive);
    state.dqPassive.setZero(nPassive);
    WriteJointGains(error);
    MOCHI_ERROR_RETURN(error);
    ReadGravity();
  }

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
    if (workspace == nullptr) {
      return;
    }
    // A real robot does not know its mount DR error: on composed slots, rotate world gravity into
    // the controller root frame using the nominal parentFromBot orientation rather than live DR.
    Real3 const g = actor->GetScene()->GetGravity();
    Quaternion const rot = nominalWorldFromRoot ? nominalWorldFromRoot->GetRotation()
                                                : actor->GetRootTransform().GetRotation();
    Real4 const q = rot.ToReal4();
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
  s.gravityCompensation = params.gravityCompensation;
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
  MOCHI_ERROR_IF(
      !params.effortScale.empty() && params.effortScale.size() != 1 &&
          isize(params.effortScale) != n,
      error,
      "InverseDynamicsJointActuator: effortScale needs one value or one per joint");
  for (real const sc : params.effortScale) {
    MOCHI_ERROR_IF(
        !IsFinite(sc) || sc <= 0_r || sc > 1_r,
        error,
        "InverseDynamicsJointActuator: effortScale must be finite and in (0, 1]");
  }
  MOCHI_ERROR_RETURN(error);
  s.hasExplicitEffortScale = !params.effortScale.empty();
  s.effortScale.assign(static_cast<std::size_t>(n), 1_r);
  for (int i = 0; i < n; ++i) {
    if (!params.effortScale.empty()) {
      s.effortScale[static_cast<std::size_t>(i)] = PerJoint(params.effortScale, i);
    }
    real eff = s.joints->GetGains()[i].effortLimit;
    if (eff >= 0_r) {
      eff *= s.effortScale[static_cast<std::size_t>(i)];
    }
    s.law.push_back(
        {.kp = PerJoint(params.kp, i), .kd = PerJoint(params.kd, i), .effortLimit = eff});
  }
  if (!params.effortScale.empty() && params.sharedModel == nullptr) {
    s.WriteJointGains(error);
    MOCHI_ERROR_RETURN(error);
  }

  if (params.sharedModel != nullptr) {
    // Composed / opted-in path: use the immutable shared controller model directly without reading
    // live actor joint inertia (zero plant DR leak), and bind any passive DOFs.
    s.BindSharedModel(
        params.sharedModel, params.passiveDofIndices, params.sharedEffortLimitScale, error);
    MOCHI_ERROR_RETURN(error);
  } else if (params.deferSharedModel) {
    // Composed slot path: caller binds an immutable shared RobotModel via SetSharedModel before
    // Compute; never touch modelPath or write a URDF to disk.
    s.WriteJointGains(error);
    MOCHI_ERROR_RETURN(error);
  } else {
    // Legacy concrete-bot path: unchanged byte-for-byte.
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
    s.ReadGravity();
  }
  s.pdAcceleration.setZero(n);
  s.referenceAcceleration.setZero(n);
  s.effort.setZero(n);
  s.gains.resize(n);
  s.targets.resize(n);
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

void InverseDynamicsJointActuator::SetSharedModel(
    std::shared_ptr<superdex::control::RobotModel const> sharedModel,
    std::vector<int> passiveDofIndices,
    Error& error,
    real effortLimitScale) {
  _impl->BindSharedModel(
      std::move(sharedModel), std::move(passiveDofIndices), effortLimitScale, error);
}

void InverseDynamicsJointActuator::SetNominalWorldFromRoot(
    std::optional<mochi::TransformRT> nominalWorldFromRoot) {
  _impl->nominalWorldFromRoot = nominalWorldFromRoot;
  if (_impl->workspace != nullptr) {
    _impl->ReadGravity();
  }
}

std::shared_ptr<superdex::control::RobotModel const> InverseDynamicsJointActuator::GetModel()
    const {
  return _impl->model;
}

bool InverseDynamicsJointActuator::IsModelBound() const {
  return _impl->workspace != nullptr;
}

Span<int const> InverseDynamicsJointActuator::GetPassiveDofs() const {
  return {_impl->passiveDofs.data(), _impl->passiveDofs.size()};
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
  MOCHI_ERROR_IF(
      s.workspace == nullptr,
      error,
      "InverseDynamicsJointActuator: deferred sharedModel was not bound before Compute");
  MOCHI_ERROR_RETURN(error);
  Span<int const> const dofs = s.joints->GetDofs();
  int const n = isize(dofs);
  for (int i = 0; i < n; ++i) {
    int const d = dofs[i];
    MOCHI_ERROR_IF(
        d < 0 || d >= isize(positions) || d >= isize(velocities) || d >= isize(targets) ||
            (!accelerations.empty() && d >= isize(accelerations)),
        error,
        "InverseDynamicsJointActuator::Compute: controlled DOF out of range for input spans");
    MOCHI_ERROR_RETURN(error);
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
  for (std::size_t i = 0; i < s.passiveDofs.size(); ++i) {
    int const d = s.passiveDofs[i];
    MOCHI_ERROR_IF(
        d < 0 || d >= isize(positions) || d >= isize(velocities),
        error,
        "InverseDynamicsJointActuator::Compute: passive DOF out of range for state spans");
    MOCHI_ERROR_RETURN(error);
    s.state.qPassive[static_cast<Eigen::Index>(i)] = positions[d];
    s.state.dqPassive[static_cast<Eigen::Index>(i)] = velocities[d];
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
