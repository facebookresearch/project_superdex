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

#include <superdex_robotics/controllers/joint_space_ik_controller.h>
#include <superdex_robotics/utils/file_utils.h>

#include "ik_diagnostics.h"

#include <mochi_core/utils/transform_rt_utils.h>

#include <superdex/control/controller_setup.h>
#include <superdex/control/controller_spec.h>
#include <superdex/control/ik_reference.h>
#include <superdex/control/joint_space_controller.h>
#include <superdex/control/robot_description.h>

#include <Eigen/Geometry>

#include <algorithm>
#include <array>
#include <chrono>
#include <fstream>
#include <optional>
#include <sstream>
#include <utility>
#include <variant>

using namespace mochi;
using namespace superdex::robotics;

namespace {

namespace control = superdex::control;

constexpr int kCollisionRowValues = 10;

std::string ToString(DynamicString const& value) {
  return {value.data(), value.size()};
}

std::vector<std::string> ToStrings(DynamicArray<DynamicString> const& values) {
  std::vector<std::string> result;
  result.reserve(values.size());
  for (DynamicString const& value : values) {
    result.push_back(ToString(value));
  }
  return result;
}

Eigen::Vector3d ToEigen(Real3 const& value) {
  return {
      static_cast<double>(value[0]), static_cast<double>(value[1]), static_cast<double>(value[2])};
}

pinocchio::SE3 ToPinocchio(TransformRT const& transform) {
  Matrix3x3r const rotation = GetRotationMatrix(transform);
  Eigen::Matrix3d result;
  for (int row = 0; row < 3; ++row) {
    for (int col = 0; col < 3; ++col) {
      result(row, col) = static_cast<double>(rotation[row][col]);
    }
  }
  // Single-precision rotations are re-orthonormalized so that DiffIk accepts them.
  Eigen::Quaterniond const unit = Eigen::Quaterniond(result).normalized();
  return {unit.toRotationMatrix(), ToEigen(transform.GetTranslation())};
}

TransformRT FromPinocchio(pinocchio::SE3 const& pose) {
  Eigen::Quaterniond const rotation(pose.rotation());
  Eigen::Vector3d const& translation = pose.translation();
  return TransformRT(
      Quaternion(
          static_cast<real>(rotation.x()),
          static_cast<real>(rotation.y()),
          static_cast<real>(rotation.z()),
          static_cast<real>(rotation.w())),
      Real3{
          static_cast<real>(translation.x()),
          static_cast<real>(translation.y()),
          static_cast<real>(translation.z())});
}

std::optional<std::string> ReadFile(std::string const& path) {
  std::ifstream file(path);
  if (!file) {
    return std::nullopt;
  }
  std::ostringstream contents;
  contents << file.rdbuf();
  return contents.str();
}

/* Checks the host's own fields; the spec checks the rest. */
void ValidateParams(JointSpaceIkControllerParams const& params, Error& error) {
  MOCHI_ERROR_RETURN(error);
  MOCHI_ERROR_IF(
      params.controlledJoints.empty() || params.taskFrames.empty(),
      error,
      "JointSpaceIkController needs controlled joints and task frames");
  MOCHI_ERROR_IF(
      !IsFinite(params.controlDt) || params.controlDt <= 0_r,
      error,
      "JointSpaceIkController controlDt must be positive");
  std::string const gravity = ToString(params.gravityCompensation);
  MOCHI_ERROR_IF(
      gravity != "full" && gravity != "none",
      error,
      "JointSpaceIkController gravityCompensation must be full or none");
  std::string const faultPolicy = ToString(params.faultPolicy);
  MOCHI_ERROR_IF(
      faultPolicy != "return_error" && faultPolicy != "hold_position" && faultPolicy != "brake",
      error,
      "JointSpaceIkController faultPolicy must be return_error, hold_position or brake");
}

/* The spec after overrides, which must be a pose-driven jsc spec; logs why when it is not. */
std::optional<control::ControllerSpec> LoadSpec(
    JointSpaceIkControllerParams const& params,
    Error& error) {
  MOCHI_ERROR_RETURN(error, std::nullopt);
  std::optional<std::string> const text = ReadFile(ToString(params.specPath));
  if (!text) {
    MOCHI_ERROR_SET(error, "JointSpaceIkController could not read specPath");
    return std::nullopt;
  }
  std::string specError;
  std::optional<std::string> const json =
      control::MergeControllerSpec(*text, ToString(params.specOverrides), specError);
  std::optional<control::ControllerSpec> spec = json
      ? control::ParseControllerSpec(*json, isize(params.controlledJoints), specError)
      : std::nullopt;
  if (!spec) {
    MOCHI_LOG_ERROR("JointSpaceIkController %s", specError.c_str());
    MOCHI_ERROR_SET(error, "JointSpaceIkController rejected its controller spec");
    return std::nullopt;
  }
  auto const* jsc = std::get_if<control::JointSpaceControllerConfig>(&spec->controller);
  MOCHI_ERROR_IF(
      jsc == nullptr || !jsc->ik,
      error,
      "JointSpaceIkController needs a jsc controller spec with an ik section");
  MOCHI_ERROR_IF(
      jsc != nullptr && jsc->ik &&
          static_cast<double>(params.controlDt) * jsc->ik->ik.solveRate > 1.0 + 1e-9,
      error,
      "JointSpaceIkController needs controlDt at most 1 / the spec's ik solve_rate");
  MOCHI_ERROR_RETURN(error, std::nullopt);
  return spec;
}

control::ControllerBinding MakeBindingBase(
    JointSpaceIkControllerParams const& params,
    control::ControllerSpec const& spec,
    control::CollisionGeometry const* explicitCollisionGeometry,
    Error& error) {
  MOCHI_ERROR_RETURN(error, {});
  control::ControllerBinding binding;
  binding.model.controlledJoints = ToStrings(params.controlledJoints);
  binding.model.passiveJoints = ToStrings(params.passiveJoints);
  binding.model.gravityCompensation = ToString(params.gravityCompensation) == "none"
      ? control::GravityCompensation::None
      : control::GravityCompensation::Full;
  binding.taskFrames = ToStrings(params.taskFrames);
  binding.faultPolicy = ToString(params.faultPolicy) == "hold_position"
      ? control::FaultPolicy::HoldPosition
      : ToString(params.faultPolicy) == "brake" ? control::FaultPolicy::Brake
                                                : control::FaultPolicy::ReturnError;
  binding.controlPeriod = static_cast<double>(params.controlDt);
  if (explicitCollisionGeometry != nullptr) {
    MOCHI_ERROR_IF(
        !spec.collisionGeometry.empty(),
        error,
        "JointSpaceIkController received both composed collisionGeometry and spec "
        "collision_geometry");
    MOCHI_ERROR_RETURN(error, {});
    binding.collisionGeometry = *explicitCollisionGeometry;
  } else {
    std::string geometryError;
    binding.collisionGeometry =
        control::LoadSpecCollisionGeometry(spec, ToString(params.specPath), geometryError);
    if (!geometryError.empty()) {
      MOCHI_LOG_ERROR("JointSpaceIkController %s", geometryError.c_str());
      MOCHI_ERROR_SET(error, "JointSpaceIkController could not load the spec's collision geometry");
    }
  }
  return binding;
}

} // namespace

struct JointSpaceIkController::Impl {
  JointSpaceIkControllerParams params;
  control::ControllerSetup setup;
  std::unique_ptr<control::ControllerBase> ownedController;
  control::JointSpaceController* controller = nullptr;
  control::RobotState state;
  control::RobotCommand command;
  DynamicArray<real> efforts;
  DynamicArray<real> referencePositions;
  JointSpaceIkDiagnostics diagnostics;
  DynamicArray<real> collisionRows;
  int collisionRowCount = 0;
  std::vector<pinocchio::SE3> targets;
  std::vector<bool> hasTarget;
  std::vector<int> unplannedUpdates; // per task: in a row, up to now
  control::Status lastStatus = control::Status::Ok;
  double computeSeconds = 0.0;
  bool needsReset = true;

  [[nodiscard]] control::IkReferenceGenerator const& Ik() const {
    return *controller->Ik();
  }

  void ReadObservation(JointSpaceIkControllerObsv const& obsv) {
    for (Eigen::Index index = 0; index < state.q.size(); ++index) {
      state.q[index] = static_cast<double>(obsv.positions[index]);
      state.dq[index] = static_cast<double>(obsv.velocities[index]);
    }
    for (Eigen::Index index = 0; index < state.qPassive.size(); ++index) {
      state.qPassive[index] = static_cast<double>(obsv.passivePositions[index]);
      state.dqPassive[index] = static_cast<double>(obsv.passiveVelocities[index]);
    }
    pinocchio::SE3 const worldFromRoot = ToPinocchio(obsv.worldFromRoot);
    controller->Workspace().SetGravity(
        worldFromRoot.rotation().transpose() * ToEigen(params.worldGravity));
  }

  /* Restarts the IK and the law at the observed state, holding every task's current pose. */
  void ResetFromObservation(Error& error) {
    MOCHI_ERROR_RETURN(error);
    lastStatus = controller->Reset(state);
    MOCHI_ERROR_IF(
        lastStatus != control::Status::Ok,
        error,
        "JointSpaceIkController reset failed (invalid state)");
    MOCHI_ERROR_RETURN(error);
    hasTarget.assign(hasTarget.size(), false);
    std::ranges::fill(unplannedUpdates, 0);
    needsReset = false;
  }

  /* Passes every changed target to the IK. */
  void ApplyTargets(DynamicArray<TransformRT> const& targetPoses, Error& error) {
    MOCHI_ERROR_RETURN(error);
    for (int task = 0; task < Ik().Ik().TaskCount(); ++task) {
      pinocchio::SE3 const target = ToPinocchio(targetPoses[task]);
      if (hasTarget.at(task) && target == targets.at(task)) {
        unplannedUpdates.at(task) = 0;
        continue;
      }
      control::Status const status = controller->SetTaskGoal(task, target, state.time);
      if (status == control::Status::PlanningFailed) {
        // The task's last plan stays active, and the next update tries this target again.
        if (CountUnplannedUpdate(unplannedUpdates.at(task))) {
          MOCHI_LOG_WARNING(
              "JointSpaceIkController found no path to task %d's target in %d updates in a row; the "
              "task follows its last plan",
              task,
              kUnplannedUpdatesToReport);
        }
        continue;
      }
      MOCHI_ERROR_IF(
          status != control::Status::Ok, error, "JointSpaceIkController rejected a target");
      MOCHI_ERROR_RETURN(error);
      targets.at(task) = target;
      hasTarget.at(task) = true;
      unplannedUpdates.at(task) = 0;
    }
  }

  void RecordIkDiagnostics() {
    control::DiffIk const& ik = Ik().Ik();
    diagnostics = ToJointSpaceIkDiagnostics(ik.Diagnostics());
    auto const& rows = ik.CollisionRows();
    int const outputCapacity = isize(collisionRows) / kCollisionRowValues;
    collisionRowCount = std::clamp(
        ik.Diagnostics().collision.activePairs, 0, std::min(isize(rows), outputCapacity));
    for (int row = 0; row < collisionRowCount; ++row) {
      control::DiffIkCollisionRow const& entry = rows.at(row);
      std::array<double, kCollisionRowValues> const values = {
          static_cast<double>(entry.pair),
          entry.distance.distance,
          entry.witnessA.x(),
          entry.witnessA.y(),
          entry.witnessA.z(),
          entry.witnessB.x(),
          entry.witnessB.y(),
          entry.witnessB.z(),
          entry.lower,
          entry.rate.dot(ik.Velocity()) - entry.lower};
      for (int value = 0; value < kCollisionRowValues; ++value) {
        collisionRows[kCollisionRowValues * row + value] = static_cast<real>(values[value]);
      }
    }
  }
  static std::unique_ptr<Impl> Build(
      JointSpaceIkControllerParams const& params,
      control::ControllerBinding binding,
      control::ControllerSpec spec,
      Error& error) {
    auto impl = std::make_unique<Impl>();
    impl->params = params;
    impl->setup.binding = std::move(binding);
    impl->setup.spec = std::move(spec);

    std::string controlError;
    impl->ownedController = control::CreateController(impl->setup, controlError);
    impl->controller = dynamic_cast<control::JointSpaceController*>(impl->ownedController.get());
    if (impl->controller == nullptr) {
      MOCHI_LOG_ERROR("JointSpaceIkController %s", controlError.c_str());
      MOCHI_ERROR_SET(error, "JointSpaceIkController rejected its configuration");
      return nullptr;
    }

    int const joints = isize(params.controlledJoints);
    int const passive = isize(params.passiveJoints);
    int const tasks = isize(params.taskFrames);
    impl->state.q.setZero(joints);
    impl->state.dq.setZero(joints);
    impl->state.qPassive.setZero(passive);
    impl->state.dqPassive.setZero(passive);
    impl->command = control::RobotCommand{joints};
    impl->efforts.resize(joints);
    std::fill(impl->efforts.begin(), impl->efforts.end(), 0_r);
    impl->referencePositions.resize(joints);
    std::fill(impl->referencePositions.begin(), impl->referencePositions.end(), 0_r);
    impl->collisionRows.resize(kCollisionRowValues * isize(impl->Ik().Ik().CollisionRows()));
    impl->targets.resize(tasks);
    impl->hasTarget.assign(tasks, false);
    impl->unplannedUpdates.assign(tasks, 0);
    return impl;
  }
};

JointSpaceIkController::JointSpaceIkController() = default;
JointSpaceIkController::~JointSpaceIkController() = default;
JointSpaceIkController::JointSpaceIkController(JointSpaceIkController&&) noexcept = default;
JointSpaceIkController& JointSpaceIkController::operator=(JointSpaceIkController&&) noexcept =
    default;

JointSpaceIkController superdex::robotics::CreateJointSpaceIkController(
    JointSpaceIkControllerParams const& params,
    Error& error) {
  JointSpaceIkController result;
  ValidateParams(params, error);
  std::optional<control::ControllerSpec> spec = LoadSpec(params, error);
  if (!spec) {
    return result;
  }
  std::optional<std::string> urdf = ReadFile(ToString(params.modelPath));
  if (!urdf) {
    MOCHI_ERROR_SET(error, "JointSpaceIkController could not read modelPath");
    return result;
  }
  control::ControllerBinding binding = MakeBindingBase(params, *spec, nullptr, error);
  MOCHI_ERROR_RETURN(error, result);
  binding.model.urdf = *std::move(urdf);
  result._impl =
      JointSpaceIkController::Impl::Build(params, std::move(binding), *std::move(spec), error);
  return result;
}

JointSpaceIkController superdex::robotics::CreateJointSpaceIkControllerWithModel(
    JointSpaceIkControllerParams const& params,
    control::RobotDescription const& description,
    control::CollisionGeometry const* collisionGeometry,
    Error& error) {
  JointSpaceIkController result;
  ValidateParams(params, error);
  std::optional<control::ControllerSpec> spec = LoadSpec(params, error);
  if (!spec) {
    return result;
  }
  control::ControllerBinding binding = MakeBindingBase(params, *spec, collisionGeometry, error);
  MOCHI_ERROR_RETURN(error, result);
  binding.model.description = description;
  result._impl =
      JointSpaceIkController::Impl::Build(params, std::move(binding), *std::move(spec), error);
  return result;
}

JointSpaceIkControllerParams JointSpaceIkController::GetParams() const {
  return _impl != nullptr ? _impl->params : JointSpaceIkControllerParams{};
}

Span<real const> JointSpaceIkController::ComputeOutput(
    JointSpaceIkControllerObsv const& obsv,
    DynamicArray<TransformRT> const& targets,
    Error& error) {
  MOCHI_ERROR_RETURN(error, {});
  if (_impl == nullptr) {
    MOCHI_ERROR_SET(error, "JointSpaceIkController was not created");
    return {};
  }
  Impl& impl = *_impl;
  auto const start = std::chrono::steady_clock::now();
  control::RobotState& state = impl.state;
  MOCHI_ERROR_IF(
      isize(obsv.positions) != state.q.size() || isize(obsv.velocities) != state.q.size() ||
          isize(obsv.passivePositions) != state.qPassive.size() ||
          isize(obsv.passiveVelocities) != state.qPassive.size() ||
          isize(targets) != impl.Ik().Ik().TaskCount(),
      error,
      "JointSpaceIkController observations or targets do not match the configured joints and tasks");
  MOCHI_ERROR_RETURN(error, {});
  impl.ReadObservation(obsv);
  if (impl.needsReset) {
    impl.ResetFromObservation(error);
  } else {
    impl.ApplyTargets(targets, error);
  }
  MOCHI_ERROR_RETURN(error, {});

  impl.lastStatus = impl.controller->Update(state, impl.command);
  impl.RecordIkDiagnostics();
  Eigen::VectorXd const& reference = impl.controller->Reference().position;
  for (Eigen::Index index = 0; index < state.q.size(); ++index) {
    impl.efforts[index] = static_cast<real>(impl.command.effort[index]);
    impl.referencePositions[index] = static_cast<real>(reference[index]);
  }
  state.time += static_cast<double>(impl.params.controlDt);
  impl.computeSeconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  return impl.efforts;
}

void JointSpaceIkController::Reset() {
  if (_impl != nullptr) {
    _impl->needsReset = true;
    _impl->state.time = 0.0;
    _impl->lastStatus = control::Status::Ok;
    _impl->diagnostics = {};
    _impl->collisionRowCount = 0;
    std::fill(_impl->efforts.begin(), _impl->efforts.end(), 0_r);
  }
}

void JointSpaceIkController::SetControlDt(real dt, Error& error) {
  MOCHI_ERROR_RETURN(error);
  if (_impl == nullptr) {
    MOCHI_ERROR_SET(error, "JointSpaceIkController was not created");
    return;
  }
  MOCHI_ERROR_IF(
      !IsFinite(dt) || dt <= 0_r ||
          static_cast<double>(dt) * _impl->Ik().Config().ik.solveRate > 1.0 + 1e-9,
      error,
      "JointSpaceIkController needs 0 < controlDt <= 1 / the spec's ik solve_rate");
  MOCHI_ERROR_RETURN(error);
  _impl->params.controlDt = dt;
  // Cannot fail for a positive, finite step.
  (void)_impl->controller->SetControlPeriod(static_cast<double>(dt));
  _impl->setup.binding.controlPeriod = static_cast<double>(dt);
}

int JointSpaceIkController::GetLastStatus() const {
  return _impl != nullptr ? static_cast<int>(_impl->lastStatus) : 0;
}

int JointSpaceIkController::GetLastIkStatus() const {
  return _impl != nullptr ? static_cast<int>(_impl->Ik().IkStatus()) : 0;
}

bool JointSpaceIkController::DidLastUpdateFail() const {
  return _impl != nullptr &&
      (_impl->lastStatus != control::Status::Ok || _impl->Ik().IkStatus() != control::Status::Ok);
}

Span<real const> JointSpaceIkController::GetLastReferencePositions() const {
  return _impl != nullptr ? Span<real const>(_impl->referencePositions) : Span<real const>();
}

TransformRT JointSpaceIkController::GetIkTaskPose(int task) const {
  if (_impl == nullptr || task < 0 || task >= _impl->Ik().Ik().TaskCount()) {
    return TransformRT::Identity();
  }
  return FromPinocchio(_impl->Ik().Ik().TaskPose(task));
}

JointSpaceIkDiagnostics JointSpaceIkController::GetIkDiagnostics() const {
  return _impl != nullptr ? _impl->diagnostics : JointSpaceIkDiagnostics{};
}

Span<real const> JointSpaceIkController::GetIkCollisionRows() const {
  if (_impl == nullptr) {
    return {};
  }
  return {
      _impl->collisionRows.data(),
      static_cast<size_t>(kCollisionRowValues * _impl->collisionRowCount)};
}

uint64_t JointSpaceIkController::GetEffortClampedTicks() const {
  return _impl != nullptr ? _impl->controller->Diagnostics().effortClampedTicks : 0;
}

double JointSpaceIkController::GetLastComputeSeconds() const {
  return _impl != nullptr ? _impl->computeSeconds : 0.0;
}

DynamicString JointSpaceIkController::GetSetupJson() const {
  return _impl != nullptr ? DynamicString(control::SerializeControllerSetup(_impl->setup))
                          : DynamicString();
}

JointSpaceIkControllerParams JointSpaceIkControllerParams::LoadFromFile(
    std::string_view path,
    Error& error) {
  return LoadParamsFromFile<JointSpaceIkControllerParams>(path, error);
}

void JointSpaceIkControllerParams::SaveToFile(std::string_view path, Error& error) const {
  SaveParamsToFile(*this, path, error);
}
