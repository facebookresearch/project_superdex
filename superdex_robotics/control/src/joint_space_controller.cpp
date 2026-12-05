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

#include <superdex/control/joint_space_controller.h>

#include <cmath>
#include <utility>

namespace superdex::control {

namespace {

bool IsPositiveJointVector(Eigen::VectorXd const& value, Eigen::Index joints) {
  return value.size() == joints && value.allFinite() && (value.array() > 0.0).all();
}

// The rules for the live-tunable gains of law, shared by Create and ApplyTuning. Allocation-free.
bool AreValidGains(
    JointFeedbackLaw law,
    JointSpaceControllerConfig const& config,
    Eigen::Index joints) {
  switch (law) {
    case JointFeedbackLaw::FixedGain:
      return IsPositiveJointVector(config.stiffness, joints) &&
          IsPositiveJointVector(config.damping, joints);
    case JointFeedbackLaw::InverseDynamics:
      return IsPositiveJointVector(config.kp, joints) && IsPositiveJointVector(config.kd, joints);
  }
  return false;
}

std::string ValidateConfig(JointSpaceControllerConfig const& config, RobotModel const& model) {
  Eigen::Index const joints = model.ControlledCount();
  bool const inverseDynamics = config.feedbackLaw == JointFeedbackLaw::InverseDynamics;
  if (!AreValidGains(config.feedbackLaw, config, joints)) {
    return inverseDynamics
        ? "InverseDynamics needs kp and kd with one finite, positive value per controlled joint"
        : "FixedGain needs stiffness and damping with one finite, positive value per controlled "
          "joint";
  }
  if ((inverseDynamics ? config.stiffness.size() + config.damping.size()
                       : config.kp.size() + config.kd.size()) != 0) {
    return inverseDynamics ? "InverseDynamics uses kp and kd; stiffness and damping must be empty"
                           : "FixedGain uses stiffness and damping; kp and kd must be empty";
  }
  if (config.accelerationFeedForward && !config.velocityFeedForward) {
    // Law 1 would track with a kd dq_ref lag, and Law 2 would lose the PD+ structure.
    return "accelerationFeedForward needs velocityFeedForward";
  }
  if (config.mode == CommandMode::Position) {
    return "JointSpaceController supports Effort and Impedance modes";
  }
  if (config.mode == CommandMode::Impedance && (inverseDynamics || config.qp)) {
    // An actuator's joint impedance cannot apply M kp and M kd.
    return "Impedance mode is only available for FixedGain without qp";
  }
  if (config.ik && !config.setpointMode) {
    return "ik streams the reference, so it needs setpointMode";
  }
  if (config.qp && !inverseDynamics) {
    return "qp solves the InverseDynamics law; FixedGain cannot use it";
  }
  if (config.qp) {
    return ValidateQpSettings(*config.qp, model);
  }
  return {};
}

QpDimensions Dimensions(RobotModel const& model) {
  return {.jointCount = model.ControlledCount(), .taskDimension = model.ControlledCount()};
}

} // namespace

std::unique_ptr<JointSpaceController> JointSpaceController::Create(
    std::shared_ptr<RobotModel const> model,
    JointSpaceControllerConfig const& config,
    std::string& error) {
  if (model == nullptr) {
    error = "JointSpaceController needs a robot model";
    return nullptr;
  }
  Eigen::Index const joints = model->ControlledCount();
  if (!IsValid(config.base, *model)) {
    error = "Invalid base configuration: effort limits, effortLimitScale, or hold gains";
    return nullptr;
  }
  if (error = ValidateConfig(config, *model); !error.empty()) {
    return nullptr;
  }
  // Setpoint mode never filters, so its spec may leave the limits out.
  bool const unfiltered = config.setpointMode && config.filter.maxVelocity.size() == 0 &&
      config.filter.maxAcceleration.size() == 0 && config.filter.maxJerk.size() == 0;
  std::unique_ptr<JointTrajectoryFilter> filter;
  if (!unfiltered) {
    filter = JointTrajectoryFilter::Create(config.filter);
    if (filter == nullptr || config.filter.maxVelocity.size() != joints) {
      error = "Filter limits need one finite, positive value per controlled joint";
      return nullptr;
    }
  }
  std::unique_ptr<IkReferenceGenerator> ik;
  if (config.ik) {
    ik = IkReferenceGenerator::Create(model, *config.ik, error);
    if (ik == nullptr) {
      return nullptr;
    }
  }
  auto controller = std::unique_ptr<JointSpaceController>(
      new JointSpaceController(std::move(model), config, std::move(filter), std::move(ik)));
  // The task is the joint acceleration itself, with nothing beside it.
  if (config.qp && controller->_qp != nullptr &&
      controller->_qp->Configure(
          *config.qp, Eigen::VectorXd::Ones(joints), Eigen::VectorXd::Zero(joints)) != Status::Ok) {
    error = "QP configuration rejected (check weights, margins, and velocity limits)";
    return nullptr;
  }
  return controller;
}

JointSpaceController::JointSpaceController(
    std::shared_ptr<RobotModel const> model,
    JointSpaceControllerConfig config,
    std::unique_ptr<JointTrajectoryFilter> filter,
    std::unique_ptr<IkReferenceGenerator> ik)
    : ControllerBase(model, config.base),
      _config(std::move(config)),
      _filter(std::move(filter)),
      _ik(std::move(ik)) {
  Eigen::Index const joints = model->ControlledCount();
  _reference = {
      .position = Eigen::VectorXd::Zero(joints),
      .velocity = Eigen::VectorXd::Zero(joints),
      .acceleration = Eigen::VectorXd::Zero(joints),
      .trajectoryId = {}};
  _referenceRecord.reference = _reference;
  _referenceVelocity.setZero(joints);
  _acceleration.setZero(joints);
  if (!_config.qp) {
    return;
  }
  _qp = std::make_unique<ControllerQp>(Dimensions(*model), *_config.qp, *model, EffortLimit());
  QpInput& task = _qp->Task();
  task.jacobian.setIdentity();
  task.jacobianBias.setZero();
  task.secondaryMatrix.setZero();
  task.secondaryTarget.setZero();
  SetClampCountTolerance(_config.qp->solver.constraintViolationTolerance);
}

JointSpaceController::~JointSpaceController() = default;

QpDiagnostics const& JointSpaceController::LastQpDiagnostics() const {
  static QpDiagnostics const kNoQp;
  return _qp != nullptr ? _qp->Output().diagnostics : kNoQp;
}

Status JointSpaceController::SetControlPeriod(double period) {
  if (_qp == nullptr || !_config.qp) {
    return std::isfinite(period) && period > 0.0 ? Status::Ok : Status::InvalidConfig;
  }
  Status const status = _qp->SetControlPeriod(period);
  if (status == Status::Ok) {
    _config.qp->controlPeriod = period;
  }
  return status;
}

Status JointSpaceController::ApplyTuning(JointSpaceControllerConfig const& tuning) {
  bool const tuneIk = _ik != nullptr && tuning.ik && !tuning.ik->ik.tasks.empty();
  double const ikGain = tuneIk ? tuning.ik->ik.tasks[0].gain : 0.0;
  if (!AreValidGains(_config.feedbackLaw, tuning, Model().ControlledCount()) ||
      (tuning.accelerationFeedForward && !tuning.velocityFeedForward) ||
      (tuneIk && (!std::isfinite(ikGain) || ikGain <= 0.0)) ||
      (_filter != nullptr && _filter->SetLimits(tuning.filter) != Status::Ok)) {
    return Status::InvalidConfig;
  }
  if (tuneIk) {
    if (!_config.ik) {
      return Status::InvalidConfig;
    }
    Status const status = _ik->SetGain(ikGain);
    if (status != Status::Ok) {
      return status;
    }
    for (DiffIkTaskConfig& task : _config.ik->ik.tasks) {
      task.gain = ikGain;
    }
  }
  if (_config.feedbackLaw == JointFeedbackLaw::FixedGain) {
    _config.stiffness = tuning.stiffness;
    _config.damping = tuning.damping;
  } else {
    _config.kp = tuning.kp;
    _config.kd = tuning.kd;
  }
  if (_filter != nullptr) {
    _config.filter = tuning.filter;
  }
  _config.velocityFeedForward = tuning.velocityFeedForward;
  _config.accelerationFeedForward = tuning.accelerationFeedForward;
  return Status::Ok;
}

Status JointSpaceController::SetTaskGoal(int32_t task, pinocchio::SE3 const& pose, double time) {
  if (_ik == nullptr) {
    return Status::InvalidConfig;
  }
  Status const status = _ik->SetTaskGoal(task, pose, time);
  if (PosePlanRecord const* plan = _ik->TaskPlan(task); status == Status::Ok && plan != nullptr) {
    Log().Push(*plan);
  }
  return status;
}

Status JointSpaceController::SetGoal(Eigen::VectorXd const& targetPosition, double time) {
  if (_ik != nullptr) {
    return Status::InvalidConfig;
  }
  if (!_config.setpointMode) {
    Status const status = _filter->SetGoal(targetPosition, time);
    if (status == Status::Ok) {
      Log().Push(_filter->ActivePlan());
    }
    return status;
  }
  if (targetPosition.size() != Model().ControlledCount() || !targetPosition.allFinite()) {
    return Status::InvalidGoal;
  }
  _reference.position = targetPosition;
  _reference.velocity.setZero();
  _reference.acceleration.setZero();
  _reference.trajectoryId = _setpointIds.Next();
  return Status::Ok;
}

Status JointSpaceController::SetReference(JointReference const& reference) {
  Eigen::Index const joints = Model().ControlledCount();
  if (!_config.setpointMode || _ik != nullptr) {
    return Status::InvalidConfig;
  }
  if (reference.position.size() != joints || reference.velocity.size() != joints ||
      reference.acceleration.size() != joints || !reference.position.allFinite() ||
      !reference.velocity.allFinite() || !reference.acceleration.allFinite()) {
    return Status::InvalidGoal;
  }
  _reference.position = reference.position;
  _reference.velocity = reference.velocity;
  _reference.acceleration = reference.acceleration;
  _reference.trajectoryId = reference.trajectoryId;
  return Status::Ok;
}

void JointSpaceController::OnReset(RobotState const& measured) {
  _reference.position = measured.q;
  _reference.acceleration.setZero();
  if (_ik != nullptr) {
    // Cannot fail: ControllerBase::Reset has validated measured against the model.
    (void)_ik->Reset(measured);
    _reference.velocity.setZero();
    for (int32_t task = 0; task < _ik->Ik().TaskCount(); ++task) {
      if (PosePlanRecord const* plan = _ik->TaskPlan(task); plan != nullptr) {
        Log().Push(*plan);
      }
    }
  } else if (_config.setpointMode) {
    _reference.velocity.setZero();
    _reference.trajectoryId = _setpointIds.Next();
  } else {
    _reference.velocity = measured.dq;
    _filter->Reset(_reference, measured.time);
    Log().Push(_filter->ActivePlan());
  }
  if (_qp != nullptr) {
    _qp->Reset();
  }
}

Status JointSpaceController::ComputeCommand(RobotState const& state, RobotCommand& command) {
  if (_ik != nullptr) {
    if (Status const status = _ik->Update(state, _reference); status != Status::Ok) {
      return status;
    }
  } else if (!_config.setpointMode) {
    _filter->Sample(state.time, _reference);
  }
  ModelWorkspace& model = Workspace();
  double const velocityGain = _config.velocityFeedForward ? 1.0 : 0.0;
  double const accelerationGain = _config.accelerationFeedForward ? 1.0 : 0.0;
  _referenceVelocity = velocityGain * _reference.velocity;
  command.position = _reference.position;
  command.velocity = _referenceVelocity;

  if (_config.feedbackLaw == JointFeedbackLaw::InverseDynamics) {
    _acceleration = accelerationGain * _reference.acceleration +
        _config.kp.cwiseProduct(_reference.position - state.q) +
        _config.kd.cwiseProduct(_referenceVelocity - state.dq);
    if (_qp != nullptr) {
      _qp->Task().desiredTaskAcceleration = _acceleration;
      if (Status const status = _qp->Solve(model, state); status != Status::Ok) {
        return status;
      }
      _qpDeviation = (_qp->Output().acceleration - _acceleration).norm();
      command.effort = _qp->Output().effort;
      command.acceleration = _qp->Output().acceleration;
    } else {
      // Bias is C(q, dq) dq plus the owned gravity.
      command.effort.noalias() = model.MassMatrix() * _acceleration;
      command.effort += model.Bias();
      command.acceleration = _acceleration;
    }
  } else {
    command.effort = model.Gravity();
    command.acceleration = accelerationGain * _reference.acceleration;
    if (_config.accelerationFeedForward) {
      command.effort.noalias() += model.MassMatrix() * _reference.acceleration;
    }
    if (_config.velocityFeedForward) {
      // PD+: C times the reference velocity, not the measured one, keeps the tracking error
      // dynamics passive (dM/dt - 2C is skew-symmetric).
      model.UpdateCoriolis();
      command.effort.noalias() += model.CoriolisMatrix() * _reference.velocity;
      command.effort += model.PassiveCoriolisEffort();
    }
    if (_config.mode == CommandMode::Impedance) {
      command.stiffness = _config.stiffness;
      command.damping = _config.damping;
    } else {
      command.effort += _config.stiffness.cwiseProduct(_reference.position - state.q) +
          _config.damping.cwiseProduct(_referenceVelocity - state.dq);
    }
  }
  command.AddTrajectoryId(_reference.trajectoryId);

  if (Log().Enabled()) {
    _referenceRecord.time = state.time;
    _referenceRecord.reference = _reference;
    Log().Push(_referenceRecord);
  }
  return Status::Ok;
}

} // namespace superdex::control
