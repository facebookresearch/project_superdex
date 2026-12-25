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

#include <superdex_robotics/controllers/controller_osc_v3.h>

#include <superdex_robotics/control_lowering.h>
#include <superdex_robotics/superdex_robotics.h>
#include <superdex_robotics/utils/file_utils.h>
#include "controllers/pose_input.h"
#include "ik_diagnostics.h"

#include <mochi_core/utils/time.h>
#include <mochi_core/utils/transform_rt_utils.h>

#include <superdex/control/controller_log.h>
#include <superdex/control/controller_setup.h>
#include <superdex/control/controller_spec.h>
#include <superdex/control/joint_space_controller.h>
#include <superdex/control/osc_qp_controller.h>

#include <pinocchio/spatial/explog.hpp>
#include <Eigen/Geometry>

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <optional>
#include <sstream>
#include <utility>
#include <variant>
#include <vector>

using namespace mochi;
using namespace superdex::robotics;

namespace control = superdex::control;

namespace {

constexpr char const* kTaskFrameName = "osc_v3_task";
/* Tolerance on the root-to-base transform agreement between the Mochi actor and the URDF. */
constexpr double kBasePlacementTolerance = 1e-4;

std::string UnqualifiedName(std::string_view name) {
  size_t const slash = name.rfind('/');
  return std::string(slash == std::string_view::npos ? name : name.substr(slash + 1));
}

std::string ToString(DynamicString const& value) {
  return {value.data(), value.size()};
}

Eigen::Vector3d ToEigen(Real3 const& value) {
  return {
      static_cast<double>(value[0]), static_cast<double>(value[1]), static_cast<double>(value[2])};
}

Eigen::VectorXd ToEigen(DynamicArray<real> const& values) {
  Eigen::VectorXd result(isize(values));
  for (int index = 0; index < isize(values); ++index) {
    result[index] = static_cast<double>(values[index]);
  }
  return result;
}

pinocchio::SE3 ToPinocchio(TransformRT const& transform) {
  Matrix3x3r const rotation = GetRotationMatrix(transform);
  Eigen::Matrix3d result;
  for (int row = 0; row < 3; ++row) {
    for (int col = 0; col < 3; ++col) {
      result(row, col) = static_cast<double>(rotation[row][col]);
    }
  }
  // Single-precision rotations are re-orthonormalized so that DiffIk accepts them as goals.
  Eigen::Quaterniond const unit = Eigen::Quaterniond(result).normalized();
  return {unit.toRotationMatrix(), ToEigen(transform.GetTranslation())};
}

Real3 ToReal3(Eigen::Ref<Eigen::Vector3d const> value) {
  return Real3{
      static_cast<real>(value.x()), static_cast<real>(value.y()), static_cast<real>(value.z())};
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

} // namespace

struct ControllerOscV3::Impl {
  Impl(
      std::unique_ptr<control::ControllerBase> owned,
      control::FrameId base,
      control::ControllerSetup setupValue,
      std::string taskFrame = kTaskFrameName)
      : controller(std::move(owned)),
        osc(dynamic_cast<control::OscQpController*>(controller.get())),
        jsc(dynamic_cast<control::JointSpaceController*>(controller.get())),
        baseFrame(base),
        taskFrameName(std::move(taskFrame)),
        setup(std::move(setupValue)) {}

  static std::unique_ptr<Impl> Create(
      std::unique_ptr<control::ControllerBase> owned,
      std::string const& baseFrameName,
      control::ControllerSetup setupValue,
      std::string taskFrame,
      int controlledJoints,
      int passiveJoints,
      bool emulateActuator,
      Error& error) {
    std::optional<control::FrameId> const base = owned->Model().FindFrame(baseFrameName);
    if (!base) {
      MOCHI_ERROR_SET(error, "ControllerOscV3 model has no frame for the base link");
      return nullptr;
    }
    auto impl = std::make_unique<Impl>(
        std::move(owned), *base, std::move(setupValue), std::move(taskFrame));
    impl->state.q.setZero(controlledJoints);
    impl->state.dq.setZero(controlledJoints);
    impl->state.qPassive.setZero(passiveJoints);
    impl->state.dqPassive.setZero(passiveJoints);
    impl->command = control::RobotCommand{controlledJoints};
    impl->jointGoal.setZero(controlledJoints);
    impl->stream = {
        .position = Eigen::VectorXd::Zero(controlledJoints),
        .velocity = Eigen::VectorXd::Zero(controlledJoints),
        .acceleration = Eigen::VectorXd::Zero(controlledJoints),
        .trajectoryId = impl->streamIds.Next()};
    impl->emulateActuatorGravity = emulateActuator;
    return impl;
  }

  static std::unique_ptr<Impl> CreateFromSetup(
      Params const& params,
      bool specPathIsInline,
      control::ControllerSetup& setup,
      std::shared_ptr<control::RobotModel const> sharedModel,
      std::string const& baseFrameName,
      std::string taskFrameName,
      int controlledJoints,
      int passiveJoints,
      Error& error) {
    MOCHI_ERROR_RETURN(error, nullptr);
    if (!setup.spec.collisionGeometry.empty()) {
      if (params.specPath.empty() || specPathIsInline) {
        MOCHI_ERROR_SET(
            error,
            "ControllerOscV3::SetParamsWithModel needs a file specPath to load collision_geometry");
        return nullptr;
      }
      std::string geometryError;
      setup.binding.collisionGeometry =
          control::LoadSpecCollisionGeometry(setup.spec, ToString(params.specPath), geometryError);
      if (!geometryError.empty()) {
        MOCHI_LOG_ERROR("ControllerOscV3 %s", geometryError.c_str());
        MOCHI_ERROR_SET(error, "ControllerOscV3 could not load the spec's collision geometry");
        return nullptr;
      }
    }

    std::string controllerError;
    std::unique_ptr<control::ControllerBase> controller = sharedModel != nullptr
        ? control::CreateController(setup, std::move(sharedModel), controllerError)
        : control::CreateController(setup, controllerError);
    if (controller == nullptr) {
      MOCHI_LOG_ERROR("ControllerOscV3 %s", controllerError.c_str());
    }
    MOCHI_ERROR_IF(controller == nullptr, error, "ControllerOscV3 rejected its configuration");
    MOCHI_ERROR_RETURN(error, nullptr);

    return Create(
        std::move(controller),
        baseFrameName,
        std::move(setup),
        std::move(taskFrameName),
        controlledJoints,
        passiveJoints,
        params.emulateActuatorGravity,
        error);
  }

  /* Joint goals for jsc without ik; pose goals otherwise. */
  [[nodiscard]] bool PoseDriven() const {
    return jsc == nullptr || jsc->Ik() != nullptr;
  }

  [[nodiscard]] control::QpDiagnostics QpDiagnostics() const {
    if (osc != nullptr) {
      return osc->LastQpDiagnostics();
    }
    return jsc != nullptr ? jsc->LastQpDiagnostics() : control::QpDiagnostics{};
  }

  /* Cannot fail for a positive, finite period. */
  void SetControlPeriod(double period) {
    if (osc != nullptr) {
      (void)osc->SetControlPeriod(period);
    } else if (jsc != nullptr) {
      (void)jsc->SetControlPeriod(period);
    }
    setup.binding.controlPeriod = period;
  }

  /* Hands target to the controller when it changed since the last update. */
  [[nodiscard]] control::Status ApplyTarget(Target const& target, Eigen::Index joints) {
    if (PoseDriven()) {
      if (lastTarget && *lastTarget == target.rootFromTargetEE) {
        return control::Status::Ok;
      }
      pinocchio::SE3 const pose = ToPinocchio(target.rootFromTargetEE);
      control::Status const status = controller->SetTaskGoal(0, pose, state.time);
      if (status == control::Status::Ok) {
        lastTarget = target.rootFromTargetEE;
      }
      return status;
    }
    bool const streamed = !target.jointVelocities.empty();
    bool const sized = isize(target.jointPositions) == joints &&
        (!streamed || isize(target.jointVelocities) == joints) &&
        (target.jointAccelerations.empty() ||
         (streamed && isize(target.jointAccelerations) == joints));
    if (!sized || (streamed && !jsc->Config().setpointMode)) {
      return control::Status::InvalidGoal;
    }
    if (streamed) {
      return StreamReference(target, joints);
    }
    for (Eigen::Index index = 0; index < joints; ++index) {
      jointGoal[index] = static_cast<double>(target.jointPositions[index]);
    }
    if (hasJointGoal && jointGoal == lastJointGoal) {
      return control::Status::Ok;
    }
    control::Status const status = jsc->SetGoal(jointGoal, state.time);
    if (status == control::Status::Ok) {
      lastJointGoal = jointGoal;
      hasJointGoal = true;
    }
    return status;
  }

  /* Tracks the target's joint positions, velocities and accelerations as given. */
  [[nodiscard]] control::Status StreamReference(Target const& target, Eigen::Index joints) {
    for (Eigen::Index index = 0; index < joints; ++index) {
      stream.position[index] = static_cast<double>(target.jointPositions[index]);
      stream.velocity[index] = static_cast<double>(target.jointVelocities[index]);
      stream.acceleration[index] = target.jointAccelerations.empty()
          ? 0.0
          : static_cast<double>(target.jointAccelerations[index]);
    }
    hasJointGoal = false;
    control::Status const status = jsc->SetReference(stream);
    if (status == control::Status::Ok) {
      lastJointGoal = stream.position;
    }
    return status;
  }

  std::unique_ptr<control::ControllerBase> controller;
  /* The spec selects the controller: one of these is set, or neither for an extension controller.
   */
  control::OscQpController* osc;
  control::JointSpaceController* jsc;
  control::FrameId baseFrame;
  std::string taskFrameName;
  control::RobotState state;
  /* The model's kinematics at the encoders' reading, for the tool pose under measurement offsets
     (see GetCurrentInput); made on first use. */
  std::unique_ptr<control::ModelWorkspace> readingWorkspace;
  control::RobotState readingState;
  control::RobotCommand command;
  bool needsReset = true;
  /* Since the last reset, an update took a target: lastTarget or lastJointGoal. */
  bool hasOutput = false;
  std::optional<TransformRT> lastTarget;
  int unplannedUpdates = 0; // in a row, up to now
  Eigen::VectorXd jointGoal;
  Eigen::VectorXd lastJointGoal;
  bool hasJointGoal = false;
  /* The streamed reference, one trajectory from each reset. */
  control::JointReference stream;
  control::TrajectoryIdGenerator streamIds;
  control::Status lastStatus = control::Status::Ok;
  bool emulateActuatorGravity = false;
  /* What the controller was built from; its control period follows SetControlDt. */
  control::ControllerSetup setup;
};

namespace {

/* Tolerance on spec-vs-sharedModel parameter agreement in SetParamsWithModel. */
constexpr double kSpecModelTolerance = 1e-6;
/* Tolerance on EELinkFromEE agreement against the sharedModel task frame (covers float32
 * TransformRT precision). */
constexpr double kTaskFrameTolerance = 1e-5;

/* The IK solve rate of a pose-driven jsc spec; zero otherwise. */
double IkSolveRate(control::ControllerSpec const& spec) {
  auto const* jsc = std::get_if<control::JointSpaceControllerConfig>(&spec.controller);
  return jsc != nullptr && jsc->ik ? jsc->ik->ik.solveRate : 0.0;
}

std::optional<control::GravityCompensation> ParseGravityCompensation(std::string_view value) {
  if (value == "full") {
    return control::GravityCompensation::Full;
  }
  if (value == "none") {
    return control::GravityCompensation::None;
  }
  if (value == "exclude_actuator_model") {
    return control::GravityCompensation::ExcludeActuatorModel;
  }
  return std::nullopt;
}

std::optional<control::FaultPolicy> ParseFaultPolicy(std::string_view value) {
  if (value == "return_error") {
    return control::FaultPolicy::ReturnError;
  }
  if (value == "hold_position") {
    return control::FaultPolicy::HoldPosition;
  }
  if (value == "brake") {
    return control::FaultPolicy::Brake;
  }
  return std::nullopt;
}

bool VectorsAgree(Eigen::VectorXd const& a, Eigen::VectorXd const& b, double tol) {
  return a.size() == b.size() && (a.size() == 0 || (a - b).lpNorm<Eigen::Infinity>() <= tol);
}

void CheckSpecMatchesSharedModel(
    control::ControllerSpec const& spec,
    control::RobotModel const& model,
    Error& error) {
  MOCHI_ERROR_RETURN(error);
  auto const checkVec =
      [&](Eigen::VectorXd const& a, Eigen::VectorXd const& b, char const* errLiteral) {
        if (a.size() > 0 && !VectorsAgree(a, b, kSpecModelTolerance)) {
          MOCHI_LOG_ERROR("%s", errLiteral);
          error.SetFirstError(errLiteral, __FILE__, __LINE__);
        }
      };
  control::JointLimits const& ml = model.Limits();
  checkVec(
      spec.armature,
      model.ControlledArmature(),
      "ControllerOscV3::SetParamsWithModel spec 'armature' disagrees with sharedModel");
  checkVec(
      spec.limits.effort,
      ml.effort,
      "ControllerOscV3::SetParamsWithModel spec 'effort_limits' disagrees with sharedModel");
  checkVec(
      spec.limits.velocity,
      ml.velocity,
      "ControllerOscV3::SetParamsWithModel spec 'velocity_limits' disagrees with sharedModel");
  checkVec(
      spec.limits.positionLower,
      ml.positionLower,
      "ControllerOscV3::SetParamsWithModel spec 'position_lower' disagrees with sharedModel");
  checkVec(
      spec.limits.positionUpper,
      ml.positionUpper,
      "ControllerOscV3::SetParamsWithModel spec 'position_upper' disagrees with sharedModel");
  MOCHI_ERROR_RETURN(error);
  if (!spec.limits.velocityEnvelope.Empty()) {
    control::VelocityEnvelope const& se = spec.limits.velocityEnvelope;
    control::VelocityEnvelope const& me = ml.velocityEnvelope;
    if (me.Empty() || !VectorsAgree(se.positionLower, me.positionLower, kSpecModelTolerance) ||
        !VectorsAgree(se.positionUpper, me.positionUpper, kSpecModelTolerance) ||
        !VectorsAgree(se.gain, me.gain, kSpecModelTolerance) ||
        !VectorsAgree(se.offset, me.offset, kSpecModelTolerance)) {
      MOCHI_LOG_ERROR(
          "ControllerOscV3::SetParamsWithModel spec 'velocity_envelope' disagrees with "
          "sharedModel");
      MOCHI_ERROR_SET(
          error,
          "ControllerOscV3::SetParamsWithModel spec 'velocity_envelope' disagrees with "
          "sharedModel");
    }
  }
}

void CheckCommonParams(ControllerOscV3Params const& params, int eeLinkIndex, Error& error) {
  std::string const gravity = ToString(params.gravityCompensation);
  std::string const faultPolicy = ToString(params.faultPolicy);
  MOCHI_ERROR_IF(eeLinkIndex < 0, error, "ControllerOscV3::Initialize must be called first");
  MOCHI_ERROR_IF(
      !params.loadInertia.empty() && isize(params.loadInertia) != 6,
      error,
      "ControllerOscV3 loadInertia must be empty or six entries");
  MOCHI_ERROR_IF(
      (params.loadMass != 0_r || !params.loadInertia.empty()) && params.loadFrame.empty(),
      error,
      "ControllerOscV3 loadMass and loadInertia require a non-empty loadFrame");
  MOCHI_ERROR_IF(
      !ParseGravityCompensation(gravity).has_value(),
      error,
      "ControllerOscV3 gravityCompensation must be full, none, or exclude_actuator_model");
  MOCHI_ERROR_IF(
      !ParseFaultPolicy(faultPolicy).has_value(),
      error,
      "ControllerOscV3 faultPolicy must be return_error, hold_position or brake");
  MOCHI_ERROR_IF(
      !IsFinite(params.controlDt) || params.controlDt <= 0_r,
      error,
      "ControllerOscV3 controlDt must be positive");
}

std::vector<std::string> CollectJointNames(
    DynamicArray<int> const& dofs,
    std::vector<std::string> const& jointNames) {
  std::vector<std::string> out;
  out.reserve(static_cast<size_t>(isize(dofs)));
  for (int const dof : dofs) {
    out.push_back(jointNames[dof]);
  }
  return out;
}

template <typename RejectFn>
std::optional<control::ControllerSpec> ParseAndCheckSpec(
    ControllerOscV3Params const& params,
    int joints,
    bool allowInlineSpec,
    std::string_view typeName,
    RejectFn&& rejectSpec,
    bool& outSpecPathIsInline,
    Error& error) {
  MOCHI_ERROR_RETURN(error, std::nullopt);
  outSpecPathIsInline = allowInlineSpec && !params.specPath.empty() &&
      IsInlineJson(std::string_view(params.specPath));
  std::string specError;
  std::optional<std::string> specJson;
  if (!params.specPath.empty()) {
    std::optional<std::string> specText = outSpecPathIsInline
        ? std::optional<std::string>(ToString(params.specPath))
        : ReadFile(ToString(params.specPath));
    if (!specText) {
      MOCHI_ERROR_SET(error, "ControllerOscV3 could not read specPath");
      return std::nullopt;
    }
    specJson = control::MergeControllerSpec(*specText, ToString(params.specOverrides), specError);
  } else if (allowInlineSpec && !params.specOverrides.empty()) {
    specJson = ToString(params.specOverrides);
  } else {
    MOCHI_ERROR_SET(
        error, "ControllerOscV3::SetParamsWithModel requires specPath or inline specOverrides");
    return std::nullopt;
  }

  std::optional<control::ControllerSpec> spec;
  if (specJson) {
    spec = control::ParseControllerSpec(*specJson, joints, specError);
  }
  if (!spec) {
    MOCHI_LOG_ERROR("ControllerOscV3 %s", specError.c_str());
    MOCHI_ERROR_SET(error, "ControllerOscV3 rejected its controller spec");
    return std::nullopt;
  }
  double const effortLimitScale =
      std::visit([](auto const& config) { return config.base.effortLimitScale; }, spec->controller);
  MOCHI_ERROR_IF(
      !std::isfinite(effortLimitScale) || effortLimitScale <= 0.0 || effortLimitScale > 1.0,
      error,
      "ControllerOscV3 effort_limit_scale must be in (0, 1]");
  MOCHI_ERROR_RETURN(error, std::nullopt);
  if (std::string_view const rejection = rejectSpec(*spec); !rejection.empty()) {
    MOCHI_LOG_ERROR(
        "%.*s %.*s",
        static_cast<int>(typeName.size()),
        typeName.data(),
        static_cast<int>(rejection.size()),
        rejection.data());
    MOCHI_ERROR_SET(
        error, "ControllerOscV3 or ControllerJscV3 got a spec for the other controller");
    return std::nullopt;
  }
  MOCHI_ERROR_IF(
      IkSolveRate(*spec) * static_cast<double>(params.controlDt) > 1.0 + 1e-9,
      error,
      "ControllerJscV3 needs controlDt at most 1 / the spec's ik solve_rate");
  MOCHI_ERROR_RETURN(error, std::nullopt);
  return spec;
}

} // namespace

ControllerOscV3::ControllerOscV3(BotPrefab const* prefab, Actor* robot, Error& error)
    : ControllerBase(prefab, robot, error) {
  MOCHI_ERROR_RETURN(error);
  if (Actor* const actor = GetActor()) {
    _efforts.Resize(actor->GetNumDofs());
    _efforts.SetZero();
    _measurementOffsets.resize(actor->GetNumDofs(), 0_r);
  }
}

ControllerOscV3::~ControllerOscV3() = default;

void ControllerOscV3::Initialize(
    std::string_view baseLinkName,
    std::string_view eeLinkName,
    Error& error) {
  Actor* const actor = GetActor();
  Scene* const scene = GetScene();
  if (actor == nullptr || scene == nullptr) {
    MOCHI_ERROR_SET(error, "ControllerOscV3::Initialize requires a live articulated actor");
    return;
  }

  _impl.reset();
  _sharedModel.reset();
  Span<ActorHandle const> const& links = actor->GetNestedLinkActors(error);
  ArticulatedShapeInfo const shapeInfo = actor->GetArticulatedShapeInfo(error);
  MOCHI_ERROR_RETURN(error);

  int baseLinkIndex = -1;
  int eeLinkIndex = -1;
  bool ambiguous = false;
  for (int index = 0; index < isize(links); ++index) {
    Actor* const link = scene->GetActor(links[index]);
    char const* const name = link != nullptr ? link->GetName() : nullptr;
    if (name != nullptr && baseLinkName == name) {
      ambiguous |= baseLinkIndex >= 0;
      baseLinkIndex = index;
    }
    if (name != nullptr && eeLinkName == name) {
      ambiguous |= eeLinkIndex >= 0;
      eeLinkIndex = index;
    }
  }
  MOCHI_ERROR_IF(baseLinkIndex < 0, error, "ControllerOscV3 could not find the base link");
  MOCHI_ERROR_IF(eeLinkIndex < 0, error, "ControllerOscV3 could not find the end-effector link");
  MOCHI_ERROR_IF(
      ambiguous, error, "ControllerOscV3 base or end-effector link name matches several links");
  MOCHI_ERROR_RETURN(error);

  // Links from the base to the EE, walked up through the parent links.
  DynamicArray<int> chain;
  for (int link = eeLinkIndex; link >= 0; link = shapeInfo.parents[link]) {
    chain.emplace_back(link);
    if (link == baseLinkIndex) {
      break;
    }
  }
  MOCHI_ERROR_IF(
      chain.empty() || chain.back() != baseLinkIndex,
      error,
      "ControllerOscV3 base link must be an ancestor of the end-effector link");
  MOCHI_ERROR_RETURN(error);
  std::ranges::reverse(chain);

  // Every articulated DOF becomes a model joint: chain DOFs are controlled, the rest passive.
  _dofIndices.clear();
  _passiveDofIndices.clear();
  _jointNames.clear();
  int dof = 0;
  for (int link = 0; link < isize(shapeInfo.dofInfo); ++link) {
    int const dofCount = shapeInfo.dofInfo[link].GetSize();
    MOCHI_ERROR_IF(dofCount > 1, error, "ControllerOscV3 supports only scalar joints");
    MOCHI_ERROR_RETURN(error);
    if (dofCount == 0) {
      continue;
    }
    _jointNames.emplace_back(shapeInfo.jointNames[link].data(), shapeInfo.jointNames[link].size());
    bool const onChain = std::ranges::find(chain, link) != chain.end();
    (onChain ? _dofIndices : _passiveDofIndices).emplace_back(dof);
    ++dof;
  }
  MOCHI_ERROR_IF(
      dof != actor->GetNumDofs() || _dofIndices.empty(),
      error,
      "ControllerOscV3 could not map the actor DOFs to a controlled chain");
  MOCHI_ERROR_RETURN(error);

  _linkIndices = chain;
  _baseLinkIndex = baseLinkIndex;
  _eeLinkIndex = eeLinkIndex;
  _baseLinkHandle = links[baseLinkIndex];
  _eeLinkHandle = links[eeLinkIndex];
  _modelBaseFrameName = UnqualifiedName(baseLinkName);
  _modelEEFrameName = UnqualifiedName(eeLinkName);
}

ControllerOscV3::Params ControllerOscV3::GetParams() const {
  return _params;
}

void ControllerOscV3::CheckParams(Params const& params, Error& error) const {
  CheckCommonParams(params, _eeLinkIndex, error);
  std::string const gravity = ToString(params.gravityCompensation);
  std::string const source = ToString(params.modelSource);
  MOCHI_ERROR_IF(
      !source.empty() && source != "urdf" && source != "scene_bot",
      error,
      "ControllerOscV3 modelSource must be urdf or scene_bot");
  MOCHI_ERROR_IF(
      source != "scene_bot" && params.modelPath.empty(),
      error,
      "ControllerOscV3 modelPath must not be empty");
  MOCHI_ERROR_IF(
      source == "scene_bot" && (!params.modelPath.empty() || GetBotPrefab() == nullptr),
      error,
      "ControllerOscV3 scene_bot requires a composed bot prefab and no modelPath");
  MOCHI_ERROR_IF(params.specPath.empty(), error, "ControllerOscV3 specPath must not be empty");
  MOCHI_ERROR_IF(
      gravity == "exclude_actuator_model" && params.actuatorModelPath.empty(),
      error,
      "ControllerOscV3 exclude_actuator_model needs actuatorModelPath");
  MOCHI_ERROR_IF(
      params.emulateActuatorGravity && params.actuatorModelPath.empty(),
      error,
      "ControllerOscV3 emulateActuatorGravity needs actuatorModelPath");
}

void ControllerOscV3::SetParams(Params const& params, Error& error) {
  if (_sharedModel != nullptr) {
    SetParamsWithModel(params, _sharedModel, error);
    return;
  }

  CheckParams(params, error);
  MOCHI_ERROR_RETURN(error);

  int const joints = isize(_dofIndices);
  bool specPathIsInline = false;
  std::optional<control::ControllerSpec> spec = ParseAndCheckSpec(
      params,
      joints,
      /*allowInlineSpec=*/false,
      GetTypeName(),
      [this](control::ControllerSpec const& s) { return RejectSpec(s); },
      specPathIsInline,
      error);
  MOCHI_ERROR_RETURN(error);

  control::ControllerSetup setup{.spec = std::move(*spec), .binding = {}};
  control::ControllerBinding& binding = setup.binding;
  control::RobotModelConfig& modelConfig = binding.model;
  if (ToString(params.modelSource) == "scene_bot") {
    BotPrefab const& prefab = *GetBotPrefab();
    modelConfig.description = DescribeForControl(prefab, error, prefab.abstract);
    MOCHI_ERROR_RETURN(error);
  } else {
    std::optional<std::string> urdf = ReadFile(ToString(params.modelPath));
    if (!urdf) {
      MOCHI_ERROR_SET(error, "ControllerOscV3 could not read modelPath");
      return;
    }
    modelConfig.urdf = std::move(*urdf);
  }
  modelConfig.controlledJoints = CollectJointNames(_dofIndices, _jointNames);
  modelConfig.passiveJoints = CollectJointNames(_passiveDofIndices, _jointNames);
  modelConfig.frames = {{kTaskFrameName, _modelEEFrameName, ToPinocchio(params.EELinkFromEE)}};
  modelConfig.gravityCompensation =
      ParseGravityCompensation(ToString(params.gravityCompensation)).value();
  if (!params.actuatorModelPath.empty()) {
    std::optional<std::string> const actuatorUrdf = ReadFile(ToString(params.actuatorModelPath));
    if (!actuatorUrdf) {
      MOCHI_ERROR_SET(error, "ControllerOscV3 could not read actuatorModelPath");
      return;
    }
    modelConfig.actuator.urdf = *actuatorUrdf;
    if (!params.loadFrame.empty()) {
      Eigen::VectorXd const inertia =
          params.loadInertia.empty() ? Eigen::VectorXd::Zero(6) : ToEigen(params.loadInertia);
      Eigen::Matrix3d inertiaMatrix;
      inertiaMatrix << inertia[0], inertia[3], inertia[4], inertia[3], inertia[1], inertia[5],
          inertia[4], inertia[5], inertia[2];
      modelConfig.actuator.load = control::LumpedLoad{
          .frame = ToString(params.loadFrame),
          .mass = static_cast<double>(params.loadMass),
          .centerOfMass = ToEigen(params.loadCenterOfMass),
          .inertia = inertiaMatrix};
    }
  }
  binding.taskFrames = {kTaskFrameName};
  binding.faultPolicy = ParseFaultPolicy(ToString(params.faultPolicy)).value();
  binding.controlPeriod = static_cast<double>(params.controlDt);
  auto impl = Impl::CreateFromSetup(
      params,
      /*specPathIsInline=*/false,
      setup,
      /*sharedModel=*/nullptr,
      _modelBaseFrameName,
      kTaskFrameName,
      joints,
      isize(_passiveDofIndices),
      error);
  MOCHI_ERROR_RETURN(error);
  _impl = std::move(impl);
  _params = params;
}

void ControllerOscV3::SetParamsWithModel(
    Params const& params,
    std::shared_ptr<control::RobotModel const> sharedModel,
    Error& error) {
  MOCHI_ERROR_RETURN(error);
  MOCHI_ERROR_IF(
      sharedModel == nullptr, error, "ControllerOscV3::SetParamsWithModel requires a RobotModel");
  CheckCommonParams(params, _eeLinkIndex, error);
  MOCHI_ERROR_IF(
      !params.modelSource.empty(),
      error,
      "ControllerOscV3 SetParamsWithModel supplies its own model; leave modelSource unset");
  MOCHI_ERROR_RETURN(error);

  std::string const gravityStr = ToString(params.gravityCompensation);
  if (ParseGravityCompensation(gravityStr).value() != sharedModel->GetGravityCompensation()) {
    MOCHI_LOG_ERROR(
        "ControllerOscV3::SetParamsWithModel gravityCompensation '%s' disagrees with sharedModel",
        gravityStr.c_str());
    MOCHI_ERROR_SET(
        error,
        "ControllerOscV3::SetParamsWithModel gravityCompensation does not match sharedModel");
    return;
  }
  MOCHI_ERROR_IF(
      params.emulateActuatorGravity && !sharedModel->HasActuatorModel(),
      error,
      "ControllerOscV3::SetParamsWithModel emulateActuatorGravity requires sharedModel to have an "
      "actuator model");
  MOCHI_ERROR_IF(
      params.loadMass != 0_r || !params.loadInertia.empty() || !params.loadFrame.empty(),
      error,
      "ControllerOscV3::SetParamsWithModel does not apply params loadMass/loadInertia/loadFrame "
      "overrides; bake lumped loads into the shared RobotModel instead");
  MOCHI_ERROR_RETURN(error);

  int const joints = isize(_dofIndices);
  std::vector<std::string> expectedControlled = CollectJointNames(_dofIndices, _jointNames);
  std::vector<std::string> expectedPassive = CollectJointNames(_passiveDofIndices, _jointNames);
  MOCHI_ERROR_IF(
      sharedModel->ControlledJointNames() != expectedControlled ||
          sharedModel->PassiveJointNames() != expectedPassive,
      error,
      "ControllerOscV3::SetParamsWithModel sharedModel joints do not match the actor");
  MOCHI_ERROR_RETURN(error);
  if (GetTypeName() == ControllerOscV3::TypeName() && !sharedModel->Couplings().empty()) {
    MOCHI_LOG_ERROR(
        "ControllerOscV3: sharedModel carries %zu joint coupling(s), which OSC_V3 does not "
        "support",
        sharedModel->Couplings().size());
    MOCHI_ERROR_SET(error, "ControllerOscV3: coupling not supported by osc_v3");
    return;
  }

  bool specPathIsInline = false;
  std::optional<control::ControllerSpec> spec = ParseAndCheckSpec(
      params,
      joints,
      /*allowInlineSpec=*/true,
      GetTypeName(),
      [this](control::ControllerSpec const& s) { return RejectSpec(s); },
      specPathIsInline,
      error);
  MOCHI_ERROR_RETURN(error);

  CheckSpecMatchesSharedModel(*spec, *sharedModel, error);
  MOCHI_ERROR_RETURN(error);

  std::string taskFrameName;
  std::optional<control::FrameId> const eeFrame = sharedModel->FindFrame(_modelEEFrameName);
  std::optional<control::FrameId> const taskFrame = sharedModel->FindFrame(kTaskFrameName);
  pinocchio::SE3 const expectedEELinkFromEE = ToPinocchio(params.EELinkFromEE);
  if (taskFrame.has_value()) {
    if (!eeFrame.has_value()) {
      MOCHI_ERROR_SET(
          error, "ControllerOscV3::SetParamsWithModel sharedModel has no frame for the EE link");
      return;
    }
    pinocchio::Model const& pinModel = sharedModel->PinocchioModel();
    pinocchio::Frame const& eePinFrame = pinModel.frames.at(*eeFrame);
    pinocchio::Frame const& taskPinFrame = pinModel.frames.at(*taskFrame);
    if (taskPinFrame.parentJoint != eePinFrame.parentJoint) {
      MOCHI_LOG_ERROR(
          "ControllerOscV3::SetParamsWithModel '%s' frame is not rigidly attached to EE link '%s'",
          kTaskFrameName,
          _modelEEFrameName.c_str());
      MOCHI_ERROR_SET(
          error,
          "ControllerOscV3::SetParamsWithModel osc_v3_task frame is not rigidly attached to EE "
          "link");
      return;
    }
    pinocchio::SE3 const actualEELinkFromEE = eePinFrame.placement.actInv(taskPinFrame.placement);
    double const frameErr =
        pinocchio::log6(actualEELinkFromEE.actInv(expectedEELinkFromEE)).toVector().norm();
    if (frameErr > kTaskFrameTolerance) {
      MOCHI_LOG_ERROR(
          "ControllerOscV3::SetParamsWithModel params.EELinkFromEE disagrees with '%s' frame "
          "(se(3) error = %g)",
          kTaskFrameName,
          frameErr);
      MOCHI_ERROR_SET(
          error,
          "ControllerOscV3::SetParamsWithModel EELinkFromEE disagrees with sharedModel "
          "osc_v3_task frame");
      return;
    }
    taskFrameName = kTaskFrameName;
  } else if (
      eeFrame.has_value() &&
      pinocchio::log6(expectedEELinkFromEE).toVector().norm() <= kTaskFrameTolerance) {
    taskFrameName = _modelEEFrameName;
  } else {
    MOCHI_ERROR_SET(
        error,
        "ControllerOscV3::SetParamsWithModel sharedModel must define osc_v3_task or the EE link "
        "frame with identity EELinkFromEE");
    return;
  }

  control::ControllerSetup setup{.spec = std::move(*spec), .binding = {}};
  control::ControllerBinding& binding = setup.binding;
  control::RobotModelConfig& modelConfig = binding.model;
  modelConfig = sharedModel->SourceConfig();
  modelConfig.controlledJoints = std::move(expectedControlled);
  modelConfig.passiveJoints = std::move(expectedPassive);
  modelConfig.gravityCompensation = sharedModel->GetGravityCompensation();
  if (taskFrameName == kTaskFrameName &&
      std::ranges::none_of(modelConfig.frames, [&](control::FrameConfig const& f) {
        return f.name == kTaskFrameName;
      })) {
    modelConfig.frames.push_back({kTaskFrameName, _modelEEFrameName, expectedEELinkFromEE});
  }
  binding.taskFrames = {taskFrameName};
  binding.faultPolicy = ParseFaultPolicy(ToString(params.faultPolicy)).value();
  binding.controlPeriod = static_cast<double>(params.controlDt);
  std::shared_ptr<control::RobotModel const> retainedModel = sharedModel;
  auto impl = Impl::CreateFromSetup(
      params,
      specPathIsInline,
      setup,
      std::move(sharedModel),
      _modelBaseFrameName,
      std::move(taskFrameName),
      joints,
      isize(_passiveDofIndices),
      error);
  MOCHI_ERROR_RETURN(error);
  _impl = std::move(impl);
  _params = params;
  _sharedModel = std::move(retainedModel);
}

void ControllerOscV3::ConfigureFromSceneEntry(
    std::string_view paramArgs,
    std::string_view initArgs,
    Error& error) {
  auto const args =
      LoadParamsFromPathOrJson<ControllerOscV3InitArgs>(initArgs, error, /*allowPartial=*/true);
  MOCHI_ERROR_RETURN(error);
  MOCHI_ERROR_IF(args.baseLinkName.empty(), error, "ControllerOscV3 requires baseLinkName");
  MOCHI_ERROR_IF(args.eeLinkName.empty(), error, "ControllerOscV3 requires eeLinkName");
  MOCHI_ERROR_IF(
      !args.floatInput.empty() && args.floatInput != "joint_positions" &&
          args.floatInput != "reference",
      error,
      "ControllerOscV3 floatInput is \"joint_positions\" or \"reference\"");
  MOCHI_ERROR_RETURN(error);
  _referenceInput = args.floatInput == "reference";
  Initialize(
      QualifiedLinkName(ToString(args.baseLinkName)),
      QualifiedLinkName(ToString(args.eeLinkName)),
      error);
  MOCHI_ERROR_RETURN(error);

  if (paramArgs.empty()) {
    return;
  }
  std::string baseDirectory;
  auto params =
      LoadParamsFromPathOrJson<Params>(paramArgs, error, /*allowPartial=*/false, &baseDirectory);
  MOCHI_ERROR_RETURN(error);
  auto resolve = [&baseDirectory](DynamicString& path) {
    std::filesystem::path const value(ToString(path));
    if (!path.empty() && !baseDirectory.empty() && value.is_relative()) {
      path = DynamicString((std::filesystem::path(baseDirectory) / value).generic_string());
    }
  };
  resolve(params.modelPath);
  resolve(params.specPath);
  resolve(params.actuatorModelPath);
  SetParams(params, error);
  MOCHI_ERROR_RETURN(error);
  MOCHI_ERROR_IF(
      _referenceInput && (_impl->PoseDriven() || !_impl->jsc->Config().setpointMode),
      error,
      "ControllerOscV3 floatInput \"reference\" needs a jsc spec in setpoint mode without ik");
}

int ControllerOscV3::GetInputSize() const {
  if (_impl == nullptr) {
    return 0;
  }
  if (_impl->PoseDriven()) {
    return kPoseInputSize;
  }
  return (_referenceInput ? 3 : 1) * isize(_dofIndices);
}

ControllerInputKind ControllerOscV3::GetInputKind() const {
  if (_impl == nullptr) {
    return ControllerInputKind::None;
  }
  if (_impl->PoseDriven()) {
    return ControllerInputKind::Pose;
  }
  return _referenceInput ? ControllerInputKind::Custom : ControllerInputKind::JointPositions;
}

void ControllerOscV3::GetCurrentInput(Span<real> input, Error& error) {
  MOCHI_ERROR_RETURN(error);
  MOCHI_ERROR_IF(
      _impl == nullptr, error, "ControllerOscV3::GetCurrentInput needs Initialize and SetParams");
  MOCHI_ERROR_RETURN(error);
  if (_impl->PoseDriven()) {
    bool const offset = std::any_of(_dofIndices.begin(), _dofIndices.end(), [this](int dof) {
      return _measurementOffsets[dof] != 0_r;
    });
    if (offset) {
      WriteToolPoseAtReading(input, error);
      return;
    }
    Actor* const robot = GetActor();
    Actor* const eeLink = robot != nullptr ? GetScene()->GetActor(_eeLinkHandle) : nullptr;
    WriteToolPoseInput(robot, eeLink, _params.EELinkFromEE, input, error);
    return;
  }
  MOCHI_ERROR_IF(
      isize(input) != GetInputSize(),
      error,
      "ControllerOscV3: the input is not GetInputSize() wide");
  MOCHI_ERROR_RETURN(error);
  Obsv const obsv = GetCurrentObservationsFromMochi(error);
  MOCHI_ERROR_RETURN(error);
  std::fill(input.begin(), input.end(), 0_r);
  for (int index = 0; index < isize(_dofIndices); ++index) {
    input[index] = obsv.dofPositions[_dofIndices[index]];
  }
}

void ControllerOscV3::ComputeOutputFromInput(
    Span<real const> input,
    real dt,
    Span<real> efforts,
    Error& error) {
  MOCHI_ERROR_RETURN(error);
  MOCHI_ERROR_IF(
      _impl == nullptr,
      error,
      "ControllerOscV3::ComputeOutputFromInput needs Initialize and SetParams");
  MOCHI_ERROR_RETURN(error);
  if (dt != _params.controlDt) {
    SetControlDt(dt, error);
    MOCHI_ERROR_RETURN(error);
  }
  if (_impl->PoseDriven()) {
    ComputeOscOutputFromPoseInput(*this, input, efforts, error);
    return;
  }
  MOCHI_ERROR_IF(
      isize(input) != GetInputSize(),
      error,
      "ControllerOscV3: the input is not GetInputSize() wide");
  MOCHI_ERROR_RETURN(error);
  Obsv const obsv = GetCurrentObservationsFromMochi(error);
  MOCHI_ERROR_RETURN(error);
  MOCHI_ERROR_IF(
      isize(efforts) != isize(obsv.dofPositions), error, "Efforts take one value per actor DOF");
  MOCHI_ERROR_RETURN(error);
  int const joints = isize(_dofIndices);
  Target target;
  target.jointPositions.assign(input.begin(), input.begin() + joints);
  if (_referenceInput) {
    target.jointVelocities.assign(input.begin() + joints, input.begin() + 2 * joints);
    target.jointAccelerations.assign(input.begin() + 2 * joints, input.end());
  }
  Span<real const> const output = ComputeOutput(obsv, target, error);
  MOCHI_ERROR_RETURN(error);
  std::copy(output.begin(), output.end(), efforts.begin());
}

Span<int const> ControllerOscV3::GetControlledDofs() const {
  return _dofIndices;
}

Span<int const> ControllerOscV3::GetControlledLinks() {
  return _linkIndices;
}

int ControllerOscV3::GetEELinkIndex() const {
  return _eeLinkIndex;
}

ControllerOscV3::Obsv ControllerOscV3::GetCurrentObservationsFromMochi(Error& error) {
  Actor* const actor = GetActor();
  if (actor == nullptr) {
    MOCHI_ERROR_SET(error, "ControllerOscV3 actor has been destroyed");
    return {};
  }
  Obsv obsv;
  obsv.dofPositions.resize(actor->GetNumDofs());
  obsv.dofVelocities.resize(actor->GetNumDofs());
  actor->GetArticulatedPose(obsv.dofPositions, error);
  actor->GetArticulatedJointVelocities(obsv.dofVelocities, error);
  for (int dof = 0; dof < isize(obsv.dofPositions) && dof < isize(_measurementOffsets); ++dof) {
    // A zero offset leaves the reading bit-identical.
    if (_measurementOffsets[dof] != 0_r) {
      obsv.dofPositions[dof] += _measurementOffsets[dof];
    }
  }
  obsv.worldFromRoot = actor->GetRootTransform();
  return obsv;
}

void ControllerOscV3::SetMeasurementOffsets(
    Span<int const> dofs,
    Span<real const> offsets,
    Error& error) {
  MOCHI_ERROR_RETURN(error);
  MOCHI_ERROR_IF(
      dofs.size() != offsets.size(),
      error,
      "ControllerOscV3: measurement offsets need one value per DOF");
  MOCHI_ERROR_IF(
      !std::all_of(
          dofs.begin(),
          dofs.end(),
          [this](int dof) { return dof >= 0 && dof < isize(_measurementOffsets); }),
      error,
      "ControllerOscV3: a measurement offset names a DOF the robot lacks");
  MOCHI_ERROR_IF(
      !std::all_of(offsets.begin(), offsets.end(), [](real o) { return std::isfinite(o); }),
      error,
      "ControllerOscV3: a measurement offset is not finite");
  MOCHI_ERROR_RETURN(error);
  for (std::size_t i = 0; i < dofs.size(); ++i) {
    _measurementOffsets[dofs[i]] = offsets[i];
  }
}

Span<real const> ControllerOscV3::GetMeasurementOffsets() const {
  return _measurementOffsets;
}

void ControllerOscV3::WriteToolPoseAtReading(Span<real> input, Error& error) {
  MOCHI_ERROR_IF(isize(input) != kPoseInputSize, error, "A pose input has 7 values");
  MOCHI_ERROR_RETURN(error);
  Obsv const obsv = GetCurrentObservationsFromMochi(error);
  MOCHI_ERROR_RETURN(error);
  Impl& impl = *_impl;
  if (impl.readingWorkspace == nullptr) {
    // The controller owns the model and outlives the workspace (both are the Impl's).
    impl.readingWorkspace =
        std::make_unique<control::ModelWorkspace>(std::shared_ptr<control::RobotModel const>{
            std::shared_ptr<void>{}, &impl.controller->Model()});
    impl.readingState = impl.state;
  }
  for (int index = 0; index < isize(_dofIndices); ++index) {
    impl.readingState.q[index] = static_cast<double>(obsv.dofPositions[_dofIndices[index]]);
  }
  for (int index = 0; index < isize(_passiveDofIndices); ++index) {
    impl.readingState.qPassive[index] =
        static_cast<double>(obsv.dofPositions[_passiveDofIndices[index]]);
  }
  std::optional<control::FrameId> const task =
      impl.controller->Model().FindFrame(impl.taskFrameName);
  MOCHI_ERROR_IF(
      !task || impl.readingWorkspace->UpdateKinematics(impl.readingState) != control::Status::Ok,
      error,
      "ControllerOscV3: its model cannot place the tool at the reading");
  MOCHI_ERROR_RETURN(error);
  // The model's root is the actor's root, the pose input's frame.
  pinocchio::SE3 const& rootFromTool = impl.readingWorkspace->FramePose(*task);
  Eigen::Quaterniond const rotation{rootFromTool.rotation()};
  for (int i = 0; i < 3; ++i) {
    input[i] = static_cast<real>(rootFromTool.translation()[i]);
  }
  input[3] = static_cast<real>(rotation.x());
  input[4] = static_cast<real>(rotation.y());
  input[5] = static_cast<real>(rotation.z());
  input[6] = static_cast<real>(rotation.w());
}

Span<real const>
ControllerOscV3::ComputeOutput(Obsv const& obsv, Target const& target, Error& error) {
  Actor* const actor = GetActor();
  Scene* const scene = GetScene();
  if (_impl == nullptr || actor == nullptr || scene == nullptr) {
    MOCHI_ERROR_SET(error, "ControllerOscV3 needs Initialize, SetParams, and a live actor");
    return {};
  }
  MOCHI_ERROR_IF(
      isize(obsv.dofPositions) != actor->GetNumDofs() ||
          isize(obsv.dofVelocities) != actor->GetNumDofs(),
      error,
      "ControllerOscV3 observations do not match the actor DOF count");
  MOCHI_ERROR_RETURN(error, {});

  Impl& impl = *_impl;
  control::RobotState& state = impl.state;
  for (int index = 0; index < isize(_dofIndices); ++index) {
    state.q[index] = static_cast<double>(obsv.dofPositions[_dofIndices[index]]);
    state.dq[index] = static_cast<double>(obsv.dofVelocities[_dofIndices[index]]);
  }
  for (int index = 0; index < isize(_passiveDofIndices); ++index) {
    state.qPassive[index] = static_cast<double>(obsv.dofPositions[_passiveDofIndices[index]]);
    state.dqPassive[index] = static_cast<double>(obsv.dofVelocities[_passiveDofIndices[index]]);
  }
  pinocchio::SE3 const worldFromRoot = ToPinocchio(obsv.worldFromRoot);
  control::ModelWorkspace& model = impl.controller->Workspace();
  model.SetGravity(worldFromRoot.rotation().transpose() * ToEigen(_params.worldGravity));

  if (impl.needsReset) {
    impl.lastStatus = impl.controller->Reset(state);
    MOCHI_ERROR_IF(impl.lastStatus != control::Status::Ok, error, "ControllerOscV3 reset failed");
    MOCHI_ERROR_RETURN(error, {});
    impl.needsReset = false;
    impl.lastTarget.reset();
    impl.hasJointGoal = false;
    impl.unplannedUpdates = 0;
    impl.stream.trajectoryId = impl.streamIds.Next();

    // The URDF root must be the actor root and place the base link where Mochi does.
    Actor* const baseLink = scene->GetActor(_baseLinkHandle);
    if (baseLink == nullptr) {
      MOCHI_ERROR_SET(error, "ControllerOscV3 base link has been destroyed");
      return {};
    }
    pinocchio::SE3 const rootFromBase =
        worldFromRoot.actInv(ToPinocchio(baseLink->GetRootTransform()));
    // Absolute: a base at the root makes the expected translation zero, which a relative
    // comparison (isApprox) only matches exactly, not to the actor poses' float precision.
    MOCHI_ERROR_IF(
        pinocchio::log6(model.FramePose(impl.baseFrame).actInv(rootFromBase)).toVector().norm() >
            kBasePlacementTolerance,
        error,
        "ControllerOscV3 URDF and Mochi disagree on the root-to-base transform");
    MOCHI_ERROR_RETURN(error, {});
  }

  // After PlanningFailed the last plan stays active, and the next update tries the target again.
  control::Status const targetStatus = impl.ApplyTarget(target, isize(_dofIndices));
  MOCHI_ERROR_IF(
      targetStatus != control::Status::Ok && targetStatus != control::Status::PlanningFailed,
      error,
      "ControllerOscV3 rejected the target (a pose for osc_qp and jsc with ik; controlled-DOF "
      "positions otherwise, with velocities and accelerations only for setpoint specs)");
  MOCHI_ERROR_RETURN(error, {});
  if (targetStatus == control::Status::Ok) {
    impl.unplannedUpdates = 0;
  } else if (CountUnplannedUpdate(impl.unplannedUpdates)) {
    MOCHI_LOG_WARNING(
        "ControllerOscV3 found no path to its target in %d updates in a row; the arm follows its "
        "last plan",
        kUnplannedUpdatesToReport);
  }

  impl.lastStatus = impl.controller->Update(state, impl.command);
  _efforts.SetZero();
  for (int index = 0; index < isize(_dofIndices); ++index) {
    double effort = impl.command.effort[index];
    if (impl.emulateActuatorGravity) {
      effort += model.ActuatorGravity()[index];
    }
    _efforts(_dofIndices[index]) = static_cast<real>(effort);
  }
  state.time += static_cast<double>(_params.controlDt);
  impl.hasOutput = impl.hasOutput || targetStatus == control::Status::Ok;
  return _efforts;
}

void ControllerOscV3::SetControlDt(real dt, Error& error) {
  MOCHI_ERROR_IF(
      !IsFinite(dt) || dt <= 0_r, error, "ControllerOscV3 control step must be positive");
  MOCHI_ERROR_IF(
      _impl != nullptr && IkSolveRate(_impl->setup.spec) * static_cast<double>(dt) > 1.0 + 1e-9,
      error,
      "ControllerJscV3 needs a control step of at most 1 / the spec's ik solve_rate");
  MOCHI_ERROR_RETURN(error);
  _params.controlDt = dt;
  if (_impl != nullptr) {
    _impl->SetControlPeriod(static_cast<double>(dt));
  }
}

void ControllerOscV3::ConfigureRecording(ControllerRecordingSink& sink, Error& error) const {
  if (_impl == nullptr) {
    return;
  }
  if (_impl->PoseDriven()) {
    sink.WriteConstantTransform("ee_link_from_ee", _params.EELinkFromEE, error);
  } else {
    std::vector<real> const targetDofs(_dofIndices.begin(), _dofIndices.end());
    sink.WriteConstantScalars("target_dof_indices", targetDofs, error);
  }
}

void ControllerOscV3::Record(ControllerRecordingSink& sink, Error& error) const {
  if (_impl == nullptr || !_impl->hasOutput) {
    return;
  }
  ControllerScalarValues const efforts{"joint_effort_output", _efforts};
  if (_impl->PoseDriven()) {
    sink.WriteTransform("target", *_impl->lastTarget, error);
    sink.WriteScalars("output", {&efforts, 1}, error);
    return;
  }
  std::vector<real> target(_efforts.size(), 0_r);
  for (int index = 0; index < isize(_dofIndices); ++index) {
    target[_dofIndices[index]] = static_cast<real>(_impl->lastJointGoal[index]);
  }
  std::array<ControllerScalarValues, 2> const fields{{{"joint_position_target", target}, efforts}};
  sink.WriteScalars("state", fields, error);
}

void ControllerOscV3::Reset() {
  _efforts.SetZero();
  if (_impl != nullptr) {
    _impl->needsReset = true;
    _impl->hasOutput = false;
    _impl->lastStatus = control::Status::Ok;
    _impl->state.time = 0.0;
  }
}

int ControllerOscV3::GetLastStatus() const {
  return _impl != nullptr ? static_cast<int>(_impl->lastStatus) : 0;
}

bool ControllerOscV3::DidLastUpdateFail() const {
  return _impl != nullptr && _impl->lastStatus != control::Status::Ok;
}

int ControllerOscV3::GetLastQpIterations() const {
  return _impl != nullptr ? _impl->QpDiagnostics().iterations : 0;
}

real ControllerOscV3::GetLastQpPrimalResidual() const {
  return _impl != nullptr ? static_cast<real>(_impl->QpDiagnostics().primalResidual) : 0_r;
}

real ControllerOscV3::GetLastQpDualResidual() const {
  return _impl != nullptr ? static_cast<real>(_impl->QpDiagnostics().dualResidual) : 0_r;
}

real ControllerOscV3::GetLastMaxConstraintViolation() const {
  return _impl != nullptr ? static_cast<real>(_impl->QpDiagnostics().maxConstraintViolation) : 0_r;
}

bool ControllerOscV3::GetLastEffortLimitActive() const {
  return _impl != nullptr && _impl->QpDiagnostics().effortLimitActive;
}

bool ControllerOscV3::GetLastVelocityLimitActive() const {
  return _impl != nullptr && _impl->QpDiagnostics().velocityLimitActive;
}

bool ControllerOscV3::GetLastPositionLimitActive() const {
  return _impl != nullptr && _impl->QpDiagnostics().positionLimitActive;
}

double ControllerOscV3::GetLastComputeSeconds() const {
  return _impl != nullptr ? _impl->controller->Diagnostics().computeSeconds : 0.0;
}

TransformRT ControllerOscV3::GetLastReferencePose() const {
  if (_impl == nullptr) {
    return TransformRT::Identity();
  }
  if (_impl->osc != nullptr) {
    if (_impl->osc->TaskCount() == 0) {
      return TransformRT::Identity();
    }
    return FromPinocchio(_impl->osc->TaskReference(0).pose);
  }
  if (_impl->jsc == nullptr) {
    return TransformRT::Identity();
  }
  control::IkReferenceGenerator const* ik = _impl->jsc->Ik();
  return ik != nullptr && ik->Ik().TaskCount() > 0 ? FromPinocchio(ik->Ik().TaskPose(0))
                                                   : TransformRT::Identity();
}

ControllerOscV3FilterReference ControllerOscV3::GetLastFilterReference() const {
  ControllerOscV3FilterReference out;
  if (_impl == nullptr || _impl->needsReset) {
    return out;
  }
  control::FrameReference const* reference = nullptr;
  control::PosePlanRecord const* plan = nullptr;
  if (_impl->osc != nullptr) {
    if (_impl->osc->TaskCount() == 0) {
      return out;
    }
    reference = &_impl->osc->TaskReference(0);
    plan = &_impl->osc->TaskPlan(0);
  } else if (_impl->jsc != nullptr) {
    if (control::IkReferenceGenerator const* ik = _impl->jsc->Ik();
        ik != nullptr && ik->Ik().TaskCount() > 0) {
      reference = ik->FilteredTaskReference(0);
      plan = ik->TaskPlan(0);
    }
  }
  if (reference == nullptr || plan == nullptr) {
    return out;
  }
  out.pose = FromPinocchio(reference->pose);
  out.linearVelocity = ToReal3(reference->twist.head<3>());
  out.angularVelocity = ToReal3(reference->twist.tail<3>());
  out.linearAcceleration = ToReal3(reference->acceleration.head<3>());
  out.angularAcceleration = ToReal3(reference->acceleration.tail<3>());
  out.goal = FromPinocchio(plan->targetPose);
  out.valid = true;
  return out;
}

DynamicString ControllerOscV3::GetActivePlanJson() const {
  if (_impl == nullptr || _impl->needsReset) {
    return {};
  }
  control::PosePlanRecord const* plan = nullptr;
  if (_impl->osc != nullptr) {
    if (_impl->osc->TaskCount() == 0) {
      return {};
    }
    plan = &_impl->osc->TaskPlan(0);
  } else if (_impl->jsc != nullptr) {
    control::IkReferenceGenerator const* ik = _impl->jsc->Ik();
    if (ik != nullptr && ik->Ik().TaskCount() > 0) {
      plan = ik->TaskPlan(0);
    }
  }
  if (plan == nullptr) {
    return {};
  }
  return DynamicString(control::SerializePosePlanRecord(*plan));
}

DynamicString ControllerOscV3::GetActiveTrajectoryId() const {
  if (_impl == nullptr) {
    return {};
  }
  if (_impl->osc != nullptr) {
    return _impl->osc->TaskCount() > 0
        ? DynamicString(_impl->osc->TaskReference(0).trajectoryId.ToString())
        : DynamicString();
  }
  return _impl->jsc != nullptr ? DynamicString(_impl->jsc->Reference().trajectoryId.ToString())
                               : DynamicString();
}

std::string_view ControllerOscV3::RejectSpec(control::ControllerSpec const& spec) const {
  return std::holds_alternative<control::OscQpControllerConfig>(spec.controller)
      ? std::string_view{}
      : std::string_view{"needs an osc_qp controller spec (use JSC_V3 for jsc specs)"};
}

control::JointSpaceController const* ControllerOscV3::JointSpace() const {
  return _impl != nullptr ? _impl->jsc : nullptr;
}

DynamicString ControllerOscV3::GetSetupJson() const {
  return _impl != nullptr ? DynamicString(control::SerializeControllerSetup(_impl->setup))
                          : DynamicString();
}

ControllerOscV3Params ControllerOscV3Params::LoadFromFile(std::string_view path, Error& error) {
  return LoadParamsFromFile<ControllerOscV3Params>(path, error);
}

void ControllerOscV3Params::SaveToFile(std::string_view path, Error& error) const {
  SaveParamsToFile(*this, path, error);
}

ControllerJscV3::ControllerJscV3(BotPrefab const* prefab, Actor* robot, Error& error)
    : ControllerOscV3(prefab, robot, error) {}

ControllerJscV3::~ControllerJscV3() = default;

std::string_view ControllerJscV3::RejectSpec(control::ControllerSpec const& spec) const {
  return std::holds_alternative<control::JointSpaceControllerConfig>(spec.controller)
      ? std::string_view{}
      : std::string_view{"needs a jsc controller spec (use OSC_V3 for osc_qp specs)"};
}

Span<real const> ControllerJscV3::GetLastReferencePositions() {
  control::JointSpaceController const* jsc = JointSpace();
  if (jsc == nullptr) {
    return {};
  }
  Eigen::VectorXd const& position = jsc->Reference().position;
  _referencePositions.resize(position.size());
  for (Eigen::Index index = 0; index < position.size(); ++index) {
    _referencePositions[index] = static_cast<real>(position[index]);
  }
  return _referencePositions;
}

int ControllerJscV3::GetLastIkStatus() const {
  control::JointSpaceController const* jsc = JointSpace();
  return jsc != nullptr && jsc->Ik() != nullptr ? static_cast<int>(jsc->Ik()->IkStatus()) : 0;
}

JointSpaceIkDiagnostics ControllerJscV3::GetIkDiagnostics() const {
  control::JointSpaceController const* jsc = JointSpace();
  return jsc != nullptr && jsc->Ik() != nullptr
      ? ToJointSpaceIkDiagnostics(jsc->Ik()->Ik().Diagnostics())
      : JointSpaceIkDiagnostics{};
}
