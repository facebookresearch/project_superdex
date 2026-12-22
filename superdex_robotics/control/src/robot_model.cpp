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

#include <superdex/control/robot_model.h>

SUPERDEX_CONTROL_PINOCCHIO_INCLUDES_BEGIN
#include <pinocchio/algorithm/compute-all-terms.hpp>
#include <pinocchio/algorithm/frames.hpp>
#include <pinocchio/algorithm/jacobian.hpp>
#include <pinocchio/algorithm/joint-configuration.hpp>
#include <pinocchio/algorithm/kinematics.hpp>
#include <pinocchio/algorithm/model.hpp>
#include <pinocchio/algorithm/rnea.hpp>
#include <pinocchio/config.hpp>
#include <pinocchio/parsers/urdf.hpp>
SUPERDEX_CONTROL_PINOCCHIO_INCLUDES_END

#include <Eigen/Eigenvalues>

#include <algorithm>
#include <cmath>
#include <exception>
#include <limits>
#include <utility>

namespace superdex::control {
namespace {

constexpr double kPlacementTolerance = 1e-9;

/* Columns of each named joint's local Jacobian at the neutral configuration: its motion (revolute
 * or prismatic, and the axis) in its own frame. */
Matrix6Xd LocalMotion(pinocchio::Model const& model, std::vector<std::string> const& names) {
  pinocchio::Data data(model);
  pinocchio::computeJointJacobians(model, data, pinocchio::neutral(model));
  Matrix6Xd motion(6, static_cast<Eigen::Index>(names.size()));
  Matrix6Xd jacobian = Matrix6Xd::Zero(6, model.nv);
  for (size_t index = 0; index < names.size(); ++index) {
    pinocchio::JointIndex const joint = model.getJointId(names[index]);
    jacobian.setZero();
    pinocchio::getJointJacobian(model, data, joint, pinocchio::LOCAL, jacobian);
    motion.col(static_cast<Eigen::Index>(index)) = jacobian.col(model.idx_vs.at(joint));
  }
  return motion;
}

/* Pinocchio 4 split the symmetric limits into lower/upper; Pinocchio 3 only has the symmetric
 * ones. */
Eigen::VectorXd const& MaxVelocity(pinocchio::Model const& model) {
#if PINOCCHIO_VERSION_AT_LEAST(4, 0, 0)
  return model.upperVelocityLimit;
#else
  return model.velocityLimit;
#endif
}

Eigen::VectorXd const& MaxEffort(pinocchio::Model const& model) {
#if PINOCCHIO_VERSION_AT_LEAST(4, 0, 0)
  return model.upperEffortLimit;
#else
  return model.effortLimit;
#endif
}

bool IsScalarJoint(pinocchio::Model const& model, pinocchio::JointIndex joint) {
  return model.joints.at(joint).nq() == 1 && model.joints.at(joint).nv() == 1;
}

/* Parses urdf and locks every movable joint not listed in keep. */
bool BuildReducedModel(
    std::string const& urdf,
    std::vector<std::string> const& keep,
    pinocchio::Model& reduced,
    std::string& error) {
  pinocchio::Model raw;
  try {
    pinocchio::urdf::buildModelFromXML(urdf, raw);
  } catch (std::exception const& exception) {
    error = std::string("URDF parsing failed: ") + exception.what();
    return false;
  }
  for (std::string const& name : keep) {
    if (!raw.existJointName(name)) {
      error = "URDF has no joint '" + name + "'";
      return false;
    }
    if (!IsScalarJoint(raw, raw.getJointId(name))) {
      error = "Joint '" + name + "' must have one position and one velocity coordinate";
      return false;
    }
  }
  std::vector<pinocchio::JointIndex> lock;
  for (pinocchio::JointIndex joint = 1; joint < static_cast<pinocchio::JointIndex>(raw.njoints);
       ++joint) {
    bool const kept = std::ranges::find(keep, raw.names[joint]) != keep.end();
    if (!kept && raw.joints[joint].nq() > 0) {
      lock.push_back(joint);
    }
  }
  try {
    reduced = pinocchio::buildReducedModel(raw, lock, pinocchio::neutral(raw));
  } catch (std::exception const& exception) {
    error = std::string("Model reduction failed: ") + exception.what();
    return false;
  }
  return true;
}

void MapJoints(
    pinocchio::Model const& model,
    std::vector<std::string> const& names,
    std::vector<Eigen::Index>& qIndices,
    std::vector<Eigen::Index>& vIndices) {
  qIndices.clear();
  vIndices.clear();
  for (std::string const& name : names) {
    auto const& joint = model.joints.at(model.getJointId(name));
    qIndices.push_back(joint.idx_q());
    vIndices.push_back(joint.idx_v());
  }
}

/* A rigid body's principal moments are non-negative and none exceeds the sum of the other two. */
bool IsPhysicalInertia(Eigen::Matrix3d const& inertia) {
  if (!inertia.allFinite() || !inertia.isApprox(inertia.transpose())) {
    return false;
  }
  Eigen::Vector3d const moments =
      Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d>(inertia, Eigen::EigenvaluesOnly).eigenvalues();
  double const tolerance = 1e-12 + 1e-9 * moments.cwiseAbs().sum();
  return moments.minCoeff() >= -tolerance && 2.0 * moments.maxCoeff() <= moments.sum() + tolerance;
}

bool AddLumpedLoad(pinocchio::Model& model, LumpedLoad const& load, std::string& error) {
  if (!model.existFrame(load.frame)) {
    error = "Actuator model has no load frame '" + load.frame + "'";
    return false;
  }
  if (!std::isfinite(load.mass) || load.mass <= 0.0 || !load.centerOfMass.allFinite() ||
      !IsPhysicalInertia(load.inertia)) {
    error =
        "Lumped load needs positive mass, finite center of mass, and a physical inertia "
        "(symmetric, principal moments non-negative and satisfying the triangle inequality)";
    return false;
  }
  pinocchio::Frame const& frame = model.frames.at(model.getFrameId(load.frame));
  model.appendBodyToJoint(
      frame.parentJoint,
      pinocchio::Inertia(load.mass, load.centerOfMass, pinocchio::Symmetric3(load.inertia)),
      frame.placement);
  return true;
}

bool AddFrames(
    pinocchio::Model& model,
    std::vector<FrameConfig> const& frames,
    std::string& error) {
  for (FrameConfig const& config : frames) {
    if (model.existFrame(config.name)) {
      error = "Frame '" + config.name + "' already exists";
      return false;
    }
    if (!model.existFrame(config.parentFrame)) {
      error = "Frame '" + config.name + "' has unknown parent '" + config.parentFrame + "'";
      return false;
    }
    FrameId const parentId = model.getFrameId(config.parentFrame);
    pinocchio::Frame const& parent = model.frames.at(parentId);
    model.addFrame(
        pinocchio::Frame(
            config.name,
            parent.parentJoint,
            parentId,
            parent.placement * config.placement,
            pinocchio::OP_FRAME),
        /*append_inertia=*/false);
  }
  return true;
}

/* Replaces each model limit with its override when one is given. When enforceSubsetOnVelEffort is
 * true (structured golden RobotDescription), velocity and effort overrides must also lie inside
 * the golden mechanical limits whenever the golden model specifies a finite positive limit. */
bool ApplyLimitOverrides(
    JointLimits const& overrides,
    JointLimits& limits,
    bool enforceSubsetOnVelEffort,
    std::string& error) {
  Eigen::Index const count = limits.positionLower.size();
  auto sizeOk = [count](Eigen::VectorXd const& value) {
    return value.size() == 0 || value.size() == count;
  };
  if (!sizeOk(overrides.positionLower) || !sizeOk(overrides.positionUpper) ||
      !sizeOk(overrides.velocity) || !sizeOk(overrides.effort) ||
      overrides.positionLower.size() != overrides.positionUpper.size()) {
    error =
        "Limit overrides must be empty or match the controlled joints; position bounds come in pairs";
    return false;
  }
  if (overrides.positionLower.size() == count) {
    if (!overrides.positionLower.allFinite() || !overrides.positionUpper.allFinite() ||
        (overrides.positionLower.array() >= overrides.positionUpper.array()).any()) {
      error = "Position limit overrides must be ordered and inside the URDF limits";
      return false;
    }
    for (Eigen::Index index = 0; index < count; ++index) {
      bool const bounded =
          std::isfinite(limits.positionLower[index]) && std::isfinite(limits.positionUpper[index]);
      bool const legacySentinel =
          limits.positionLower[index] == 0.0 && limits.positionUpper[index] == 0.0;
      if (bounded && !legacySentinel &&
          (overrides.positionLower[index] < limits.positionLower[index] ||
           overrides.positionUpper[index] > limits.positionUpper[index])) {
        error = "Position limit overrides must be ordered and inside the URDF limits";
        return false;
      }
    }
    limits.positionLower = overrides.positionLower;
    limits.positionUpper = overrides.positionUpper;
  }
  for (auto [requested, limit] :
       {std::pair{&overrides.velocity, &limits.velocity},
        std::pair{&overrides.effort, &limits.effort}}) {
    if (requested->size() == 0) {
      continue;
    }
    if (!requested->allFinite() || (requested->array() <= 0.0).any()) {
      error = "Velocity and effort limit overrides must be finite and positive";
      return false;
    }
    if (enforceSubsetOnVelEffort) {
      for (Eigen::Index index = 0; index < count; ++index) {
        double const golden = (*limit)[index];
        double const tol = std::max(1e-6, 1e-6 * std::max(golden, 0.0));
        if (std::isfinite(golden) && (golden <= 0.0 || (*requested)[index] > golden + tol)) {
          error = "Velocity/effort limit override exceeds the golden mechanical limit";
          return false;
        }
      }
    }
    *limit = *requested;
  }
  VelocityEnvelope const& envelope = overrides.velocityEnvelope;
  bool const sized = envelope.gain.size() == count && envelope.offset.size() == count &&
      envelope.positionLower.size() == count && envelope.positionUpper.size() == count;
  bool const empty = envelope.gain.size() == 0 && envelope.offset.size() == 0 &&
      envelope.positionLower.size() == 0 && envelope.positionUpper.size() == 0;
  if (!empty) {
    if (!sized || !envelope.gain.allFinite() || !envelope.offset.allFinite() ||
        !envelope.positionLower.allFinite() || !envelope.positionUpper.allFinite() ||
        (envelope.gain.array() <= 0.0).any() || (envelope.offset.array() < 0.0).any() ||
        (envelope.positionLower.array() >= envelope.positionUpper.array()).any()) {
      error =
          "The velocity envelope needs one finite value per controlled joint in each vector, "
          "positive gains, nonnegative offsets, and ordered positions";
      return false;
    }
    limits.velocityEnvelope = envelope;
  }
  return true;
}

} // namespace

double VelocityUpper(JointLimits const& limits, Eigen::Index joint, double q) {
  double const v = limits.velocity[joint];
  VelocityEnvelope const& envelope = limits.velocityEnvelope;
  if (envelope.Empty()) {
    return v;
  }
  double const room = envelope.gain[joint] * (envelope.positionUpper[joint] - q);
  return std::min(v, std::max(0.0, -envelope.offset[joint] + std::sqrt(std::max(0.0, room))));
}

double VelocityLower(JointLimits const& limits, Eigen::Index joint, double q) {
  double const v = limits.velocity[joint];
  VelocityEnvelope const& envelope = limits.velocityEnvelope;
  if (envelope.Empty()) {
    return -v;
  }
  double const room = envelope.gain[joint] * (q - envelope.positionLower[joint]);
  return std::max(-v, std::min(0.0, envelope.offset[joint] - std::sqrt(std::max(0.0, room))));
}

std::shared_ptr<RobotModel const> RobotModel::Create(
    RobotModelConfig const& config,
    std::string& error) {
  if (config.controlledJoints.empty()) {
    error = "At least one controlled joint is required";
    return nullptr;
  }
  std::vector<std::string> kept = config.controlledJoints;
  kept.insert(kept.end(), config.passiveJoints.begin(), config.passiveJoints.end());
  std::vector<std::string> sorted = kept;
  std::ranges::sort(sorted);
  if (std::ranges::adjacent_find(sorted) != sorted.end()) {
    error = "Controlled and passive joint names must be unique";
    return nullptr;
  }

  if (!config.urdf.empty() && config.description.has_value()) {
    error = "RobotModelConfig must specify either urdf or description, not both";
    return nullptr;
  }
  if (!config.actuator.urdf.empty() && config.actuator.description.has_value()) {
    error = "ActuatorModelConfig must specify either urdf or description, not both";
    return nullptr;
  }

  std::shared_ptr<RobotModel> model{new RobotModel()};
  bool const built = config.description
      ? BuildPinocchioModelFromDescription(*config.description, kept, model->_model, error)
      : BuildReducedModel(config.urdf, kept, model->_model, error);
  if (!built || !AddFrames(model->_model, config.frames, error)) {
    return nullptr;
  }
  model->_controlledNames = config.controlledJoints;
  model->_passiveNames = config.passiveJoints;
  MapJoints(model->_model, config.controlledJoints, model->_controlledQ, model->_controlledV);
  MapJoints(model->_model, config.passiveJoints, model->_passiveQ, model->_passiveV);

  auto const count = static_cast<Eigen::Index>(config.controlledJoints.size());
  if (config.armature.size() != 0) {
    if (config.armature.size() != count || !config.armature.allFinite() ||
        (config.armature.array() < 0.0).any()) {
      error = "Armature must be empty or one finite, nonnegative value per controlled joint";
      return nullptr;
    }
    if (config.description) {
      for (Eigen::Index index = 0; index < count; ++index) {
        std::string const& jname = config.controlledJoints[static_cast<size_t>(index)];
        for (JointDescription const& jd : config.description->joints) {
          if (jd.name == jname && jd.manufacturerArmature &&
              config.armature[index] >
                  *jd.manufacturerArmature + std::max(1e-6, 1e-6 * *jd.manufacturerArmature)) {
            error = "Armature on joint '" + jname + "' exceeds golden manufacturerArmature (" +
                std::to_string(*jd.manufacturerArmature) + ")";
            return nullptr;
          }
        }
      }
    }
    for (Eigen::Index index = 0; index < count; ++index) {
      model->_model.armature[model->_controlledV[index]] = config.armature[index];
    }
  }

  if (config.description) {
    for (std::string const& jname : config.controlledJoints) {
      for (JointDescription const& jd : config.description->joints) {
        if (jd.name == jname && jd.effortLimit == 0.0) {
          error = "Controlled joint '" + jname + "' has zero effortLimit (non-actuated)";
          return nullptr;
        }
      }
    }
  }
  JointLimits& limits = model->_limits;
  limits.positionLower.resize(count);
  limits.positionUpper.resize(count);
  limits.velocity.resize(count);
  limits.effort.resize(count);
  for (Eigen::Index index = 0; index < count; ++index) {
    limits.positionLower[index] = model->_model.lowerPositionLimit[model->_controlledQ[index]];
    limits.positionUpper[index] = model->_model.upperPositionLimit[model->_controlledQ[index]];
    limits.velocity[index] = MaxVelocity(model->_model)[model->_controlledV[index]];
    limits.effort[index] = MaxEffort(model->_model)[model->_controlledV[index]];
  }
  if (!ApplyLimitOverrides(config.limitOverrides, limits, config.description.has_value(), error)) {
    return nullptr;
  }

  for (JointCoupling const& c : config.couplings) {
    if (c.first < 0 || c.first >= count || c.second < 0 || c.second >= count ||
        c.first == c.second || !std::isfinite(c.intercept) || !std::isfinite(c.slope) ||
        c.slope <= 0.0 || !std::isfinite(c.margin) || c.margin < 0.0 || c.intercept <= c.margin ||
        !std::isfinite(c.influence) || c.influence <= c.margin ||
        !std::isfinite(c.maxApproachSpeed) || c.maxApproachSpeed <= 0.0) {
      error =
          "Invalid joint coupling entry on RobotModelConfig (needs distinct joints, positive "
          "slope/max_approach_speed, and 0 <= margin < influence, margin < intercept)";
      return nullptr;
    }
  }
  model->_couplings = config.couplings;
  model->_sourceConfig = config;

  model->_gravityCompensation = config.gravityCompensation;
  bool const hasActuator = !config.actuator.urdf.empty() || config.actuator.description.has_value();
  if (config.gravityCompensation == GravityCompensation::ExcludeActuatorModel && !hasActuator) {
    error = "ExcludeActuatorModel needs an actuator model";
    return nullptr;
  }
  if (config.gravityCompensation == GravityCompensation::Full && hasActuator) {
    error = "Full gravity compensation means the actuator adds none; drop the actuator model";
    return nullptr;
  }
  if (config.actuator.load && !hasActuator) {
    error = "A lumped load needs an actuator model";
    return nullptr;
  }
  if (hasActuator) {
    pinocchio::Model actuator;
    bool const builtActuator = config.actuator.description
        ? BuildPinocchioModelFromDescription(
              *config.actuator.description, config.controlledJoints, actuator, error)
        : BuildReducedModel(config.actuator.urdf, config.controlledJoints, actuator, error);
    if (!builtActuator) {
      error = "Actuator model: " + error;
      return nullptr;
    }
    if (config.actuator.load && !AddLumpedLoad(actuator, *config.actuator.load, error)) {
      return nullptr;
    }
    // Gravity from a model with different kinematics would be subtracted from the wrong joints.
    Matrix6Xd const fullMotion = LocalMotion(model->_model, config.controlledJoints);
    Matrix6Xd const ownedMotion = LocalMotion(actuator, config.controlledJoints);
    for (size_t index = 0; index < config.controlledJoints.size(); ++index) {
      std::string const& name = config.controlledJoints[index];
      pinocchio::JointIndex const fullJoint = model->_model.getJointId(name);
      pinocchio::JointIndex const ownedJoint = actuator.getJointId(name);
      auto const column = static_cast<Eigen::Index>(index);
      if (!model->_model.jointPlacements[fullJoint].isApprox(
              actuator.jointPlacements[ownedJoint], kPlacementTolerance) ||
          model->_model.names[model->_model.parents[fullJoint]] !=
              actuator.names[actuator.parents[ownedJoint]] ||
          !fullMotion.col(column).isApprox(ownedMotion.col(column), kPlacementTolerance)) {
        error = "Actuator model joint '" + name +
            "' differs from the robot model (placement, "
            "parent, or motion)";
        return nullptr;
      }
    }
    MapJoints(actuator, config.controlledJoints, model->_actuatorQ, model->_actuatorV);
    model->_actuatorModel = std::move(actuator);
  }
  return model;
}

Eigen::VectorXd RobotModel::ControlledArmature() const {
  Eigen::VectorXd out(static_cast<Eigen::Index>(_controlledV.size()));
  for (Eigen::Index i = 0; i < out.size(); ++i) {
    out[i] = _model.armature[_controlledV[static_cast<size_t>(i)]];
  }
  return out;
}

std::optional<FrameId> RobotModel::FindFrame(std::string_view name) const {
  std::string const key{name};
  if (!_model.existFrame(key)) {
    return std::nullopt;
  }
  return _model.getFrameId(key);
}

ModelWorkspace::ActuatorCache::ActuatorCache(pinocchio::Model actuatorModel)
    : model(std::move(actuatorModel)), data(model), q(pinocchio::neutral(model)) {}

ModelWorkspace::ModelWorkspace(std::shared_ptr<RobotModel const> model)
    : _model(std::move(model)),
      _pinModel(_model->_model),
      _data(_pinModel),
      _q(pinocchio::neutral(_pinModel)),
      _v(Eigen::VectorXd::Zero(_pinModel.nv)),
      _zeroAcceleration(Eigen::VectorXd::Zero(_pinModel.nv)),
      _fullJacobian(Matrix6Xd::Zero(6, _pinModel.nv)),
      _massMatrix(Eigen::MatrixXd::Zero(_model->ControlledCount(), _model->ControlledCount())),
      _bias(Eigen::VectorXd::Zero(_model->ControlledCount())),
      _gravity(Eigen::VectorXd::Zero(_model->ControlledCount())),
      _actuatorGravity(Eigen::VectorXd::Zero(_model->ControlledCount())),
      _coriolisData(_pinModel),
      _coriolis(Eigen::MatrixXd::Zero(_model->ControlledCount(), _model->ControlledCount())),
      _passiveCoriolisEffort(Eigen::VectorXd::Zero(_model->ControlledCount())) {
  if (std::optional<pinocchio::Model> const& actuator = _model->_actuatorModel) {
    _actuator.emplace(*actuator);
  }
}

void ModelWorkspace::SetGravity(Eigen::Vector3d const& gravityInRoot) {
  _pinModel.gravity.linear() = gravityInRoot;
  if (_actuator) {
    _actuator->model.gravity.linear() = gravityInRoot;
  }
}

Status ModelWorkspace::Update(RobotState const& state) {
  RobotModel const& model = *_model;
  int const controlled = model.ControlledCount();
  int const passive = model.PassiveCount();
  if (state.q.size() != controlled || state.dq.size() != controlled ||
      state.qPassive.size() != passive || state.dqPassive.size() != passive ||
      !state.q.allFinite() || !state.dq.allFinite() || !state.qPassive.allFinite() ||
      !state.dqPassive.allFinite()) {
    return Status::InvalidState;
  }
  for (int index = 0; index < controlled; ++index) {
    _q[model._controlledQ[index]] = state.q[index];
    _v[model._controlledV[index]] = state.dq[index];
  }
  for (int index = 0; index < passive; ++index) {
    _q[model._passiveQ[index]] = state.qPassive[index];
    _v[model._passiveV[index]] = state.dqPassive[index];
  }

  // One pass: placements, velocities, zero-acceleration bias accelerations, joint Jacobians,
  // mass matrix (upper triangle, armature included), nonlinear effects, and gravity.
  pinocchio::computeAllTerms(_pinModel, _data, _q, _v);
  pinocchio::updateFramePlacements(_pinModel, _data);

  for (int row = 0; row < controlled; ++row) {
    Eigen::Index const vRow = model._controlledV[row];
    for (int col = 0; col < controlled; ++col) {
      Eigen::Index const vCol = model._controlledV[col];
      _massMatrix(row, col) = _data.M(std::min(vRow, vCol), std::max(vRow, vCol));
    }
  }

  if (_actuator) {
    ActuatorCache& actuator = *_actuator;
    for (int index = 0; index < controlled; ++index) {
      actuator.q[model._actuatorQ[index]] = state.q[index];
    }
    pinocchio::computeGeneralizedGravity(actuator.model, actuator.data, actuator.q);
    for (int index = 0; index < controlled; ++index) {
      _actuatorGravity[index] = actuator.data.g[model._actuatorV[index]];
    }
  }

  for (int index = 0; index < controlled; ++index) {
    Eigen::Index const v = model._controlledV[index];
    switch (model._gravityCompensation) {
      case GravityCompensation::Full:
        _gravity[index] = _data.g[v];
        break;
      case GravityCompensation::None:
        _gravity[index] = 0.0;
        break;
      case GravityCompensation::ExcludeActuatorModel:
        _gravity[index] = _data.g[v] - _actuatorGravity[index];
        break;
    }
    _bias[index] = _data.nle[v] - _data.g[v] + _gravity[index];
  }
  if (!_massMatrix.allFinite() || !_bias.allFinite()) {
    return Status::ModelFailure;
  }
  return Status::Ok;
}

Status ModelWorkspace::UpdateKinematics(RobotState const& state) {
  RobotModel const& model = *_model;
  int const controlled = model.ControlledCount();
  int const passive = model.PassiveCount();
  if (state.q.size() != controlled || state.dq.size() != controlled ||
      state.qPassive.size() != passive || state.dqPassive.size() != passive ||
      !state.q.allFinite() || !state.dq.allFinite() || !state.qPassive.allFinite() ||
      !state.dqPassive.allFinite()) {
    return Status::InvalidState;
  }
  for (int index = 0; index < controlled; ++index) {
    _q[model._controlledQ[index]] = state.q[index];
    _v[model._controlledV[index]] = state.dq[index];
  }
  for (int index = 0; index < passive; ++index) {
    _q[model._passiveQ[index]] = state.qPassive[index];
    _v[model._passiveV[index]] = state.dqPassive[index];
  }
  pinocchio::forwardKinematics(_pinModel, _data, _q, _v, _zeroAcceleration);
  pinocchio::computeJointJacobians(_pinModel, _data);
  pinocchio::updateFramePlacements(_pinModel, _data);
  return Status::Ok;
}

void ModelWorkspace::UpdateCoriolis() {
  RobotModel const& model = *_model;
  pinocchio::computeCoriolisMatrix(_pinModel, _coriolisData, _q, _v);
  for (int row = 0; row < model.ControlledCount(); ++row) {
    Eigen::Index const vRow = model._controlledV[row];
    for (int col = 0; col < model.ControlledCount(); ++col) {
      _coriolis(row, col) = _coriolisData.C(vRow, model._controlledV[col]);
    }
    double passive = 0.0;
    for (int index = 0; index < model.PassiveCount(); ++index) {
      Eigen::Index const vPassive = model._passiveV[index];
      passive += _coriolisData.C(vRow, vPassive) * _v[vPassive];
    }
    _passiveCoriolisEffort[row] = passive;
  }
}

pinocchio::SE3 const& ModelWorkspace::FramePose(FrameId frame) const {
  return _data.oMf[frame];
}

Vector6d ModelWorkspace::FrameVelocity(FrameId frame) const {
  return pinocchio::getFrameVelocity(_pinModel, _data, frame, pinocchio::LOCAL_WORLD_ALIGNED)
      .toVector();
}

Vector6d ModelWorkspace::FrameBiasAcceleration(FrameId frame) const {
  return pinocchio::getFrameClassicalAcceleration(
             _pinModel, _data, frame, pinocchio::LOCAL_WORLD_ALIGNED)
      .toVector();
}

void ModelWorkspace::FrameJacobian(FrameId frame, Eigen::Ref<Matrix6Xd> out) {
  _fullJacobian.setZero();
  pinocchio::getFrameJacobian(
      _pinModel, _data, frame, pinocchio::LOCAL_WORLD_ALIGNED, _fullJacobian);
  RobotModel const& model = *_model;
  for (int index = 0; index < model.ControlledCount(); ++index) {
    out.col(index) = _fullJacobian.col(model._controlledV[index]);
  }
}

void ModelWorkspace::FrameJacobian(
    FrameId frame,
    Eigen::Ref<Matrix6Xd> controlled,
    Eigen::Ref<Matrix6Xd> passive) {
  FrameJacobian(frame, controlled);
  RobotModel const& model = *_model;
  for (int index = 0; index < model.PassiveCount(); ++index) {
    passive.col(index) = _fullJacobian.col(model._passiveV[index]);
  }
}

} // namespace superdex::control
