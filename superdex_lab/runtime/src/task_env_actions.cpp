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

// TaskEnv::Impl: robot units and their action slices, filters and shared IK.
#include "task_env_impl.h"

namespace superdex::lab {

using robotics::BotEntry;
using robotics::SlotEntry;

namespace {

// A joint PD part's controller type (see robot_setup.h).
constexpr std::string_view kJointPdType = "LAB_JOINT_PD";

// The gap a joint_qp filter keeps between each pair of its collision geometry [m].
constexpr double kSafetyDistance = kJointQpSafetyDistance;

pinocchio::SE3 PinocchioPose(TransformRT const& pose) {
  Real3 const p = pose.GetTranslation();
  Real4 const q = pose.GetRotation().ToReal4();
  return {
      Eigen::Quaterniond{q[3], q[0], q[1], q[2]}.normalized().toRotationMatrix(),
      Eigen::Vector3d{p[0], p[1], p[2]}};
}

bool VerifyControlledDofOrder(
    Actor const& robot,
    std::vector<int> const& dofs,
    std::vector<std::string> const& expectedNames,
    std::size_t expectedOffset,
    std::string_view prefix,
    std::string& error,
    bool requireExactCount = true) {
  if ((requireExactCount && (expectedOffset != 0 || dofs.size() != expectedNames.size())) ||
      expectedOffset + dofs.size() > expectedNames.size()) {
    error = "controlled DOF count (" + std::to_string(dofs.size()) +
        ") disagrees with controller RobotModel (" + std::to_string(expectedNames.size()) + ")";
    return false;
  }
  Error status;
  ArticulatedShapeInfo const shape = robot.GetArticulatedShapeInfo(status);
  if (!status.IsOK()) {
    error = std::string{"cannot read articulated shape info for controlled joints: "} +
        status.GetDescription();
    return false;
  }
  std::map<int, std::string> jointByDof;
  for (std::size_t j = 0; j < shape.jointNames.size() && j < shape.dofInfo.size(); ++j) {
    if (shape.dofInfo[j].GetSize() == 1) {
      jointByDof.emplace(shape.dofInfo[j].offset, std::string{View(shape.jointNames[j])});
    }
  }
  for (std::size_t i = 0; i < dofs.size(); ++i) {
    auto const it = jointByDof.find(dofs[i]);
    std::string const actual = it == jointByDof.end() ? ("<dof " + std::to_string(dofs[i]) + ">")
                                                      : (std::string{prefix} + it->second);
    std::string const& expected = expectedNames[expectedOffset + i];
    if (actual != expected) {
      error = "controlled DOF order mismatch at index " + std::to_string(i) + ": actor has '" +
          actual + "', controller RobotModel expects '" + expected + "'";
      return false;
    }
  }
  return true;
}

bool CheckIkSolveRate(
    double solveRate,
    int physicsHz,
    std::string_view consumer,
    std::string& error) {
  double const solves = static_cast<double>(physicsHz) / solveRate;
  if (!(solves >= 1.0) || std::abs(solves - std::round(solves)) > 1e-9) {
    error = std::string{consumer} + " solves at " + std::to_string(solveRate) +
        " Hz, which the physics rate must be a multiple of";
    return false;
  }
  return true;
}

} // namespace

bool ResolvePassiveDofs(
    Actor const& robot,
    control::RobotModel const& model,
    std::vector<int>& passiveDofs,
    std::string& error) {
  passiveDofs.clear();
  if (model.PassiveCount() <= 0) {
    return true;
  }
  Error status;
  ArticulatedShapeInfo const shape = robot.GetArticulatedShapeInfo(status);
  if (!status.IsOK()) {
    error = std::string{"cannot read articulated shape info for passive joints: "} +
        status.GetDescription();
    return false;
  }
  passiveDofs.reserve(model.PassiveJointNames().size());
  for (std::string const& passiveName : model.PassiveJointNames()) {
    int foundDof = -1;
    for (std::size_t j = 0; j < shape.jointNames.size() && j < shape.dofInfo.size(); ++j) {
      if (std::string_view{shape.jointNames[j]} == passiveName && shape.dofInfo[j].GetSize() == 1) {
        foundDof = shape.dofInfo[j].offset;
        break;
      }
    }
    if (foundDof < 0) {
      error = "actor is missing passive joint '" + passiveName +
          "' declared by the controller RobotModel";
      return false;
    }
    passiveDofs.push_back(foundDof);
  }
  return true;
}

void TaskEnv::Impl::ResetControllers() {
  for (RobotUnit* unit : units) {
    unit->controllers->Reset();
  }
  for (HeldBot& bot : held) {
    bot.controllers->Reset();
  }
}

std::optional<ActionSlice> TaskEnv::Impl::MakeSlice(
    RobotUnit const& unit,
    ActionSpec const& actionSpec,
    int c,
    std::string& error) const {
  RobotControllers::Controller const& controller = unit.controllers->Controllers()[c];
  std::string const& kind = unit.inputKinds[c];
  std::string const at =
      "the action slice of controller " + controller.name + " (" + kind + " input): ";
  bool const pose = kind == kPose;
  bool const joints = kind == kJointPositions || kind == kJointReference;
  bool const closure = kind == kClosure;
  if (!pose && !joints && !closure) {
    error = at + "the lab drives JointPositions, Pose and Closure inputs";
    return std::nullopt;
  }
  bool const measuredPose = pose && actionSpec.deltaFrom == names::kDeltaFromMeasured;
  std::string_view const clamp = JointTargetClampOf(actionSpec);
  // The deprecated clampToLimits, which every slice of an old resolved dump sets, stays inert
  // off joint deltas.
  bool const clamps = clamp == names::kJointTargetClampSoftLimits ||
      (clamp == names::kJointTargetClampLimits && !actionSpec.clampToLimits);
  if ((!joints && (clamps || (actionSpec.ema && !measuredPose) || actionSpec.warmupS != 0.0)) ||
      (!pose && !actionSpec.maxStep.empty()) || (closure && !actionSpec.maxLead.empty()) ||
      (pose && actionSpec.offset != names::kOffsetInitial &&
       (actionSpec.deltaFrom.empty() || OffsetOutputOf(actionSpec).empty()))) {
    error = at +
        "jointTargetClamp, ema and warmupS are for joint inputs (ema also for pose deltas from "
        "measured), maxStep for pose inputs, maxLead for pose and joint inputs, offset for joint "
        "and closure inputs";
    return std::nullopt;
  }
  if (actionSpec.noiseStd != 0 && !joints && !measuredPose &&
      !(pose && actionSpec.deltaFrom == names::kDeltaFromTarget)) {
    error = at + "noiseStd is for joint inputs and pose deltas";
    return std::nullopt;
  }
  if (measuredPose && actionSpec.ema && !config.legacyParity) {
    error = at + "a pose delta's ema is for legacyParity labs only";
    return std::nullopt;
  }
  ActionSlice::Params params;
  params.pose = pose;
  // A reference input's slice writes its positions.
  params.inputWidth = pose ? 7
      : joints             ? static_cast<int>(controller.dofs.size())
                           : controller.width;
  bool const anchored = actionSpec.deltaFrom == names::kDeltaFromFilter ||
      actionSpec.deltaFrom == names::kDeltaFromStop;
  if (anchored) {
    ActionFilter const* const filter = unit.actionManager.FilterOf(c);
    if (!joints || filter == nullptr || !filter->Ruckig()) {
      error = at + "deltaFrom \"" + actionSpec.deltaFrom +
          "\" is for joint inputs with a ruckig filter on the controller";
      return std::nullopt;
    }
  }
  params.from = SliceFrom(actionSpec);
  if (actionSpec.translationOnly && !pose) {
    error = at + "translationOnly is for pose inputs";
    return std::nullopt;
  }
  params.translationOnly = actionSpec.translationOnly;
  params.square = actionSpec.actionMap == "square";
  params.clip = actionSpec.clip;
  params.clipEach = actionSpec.clipEach;
  params.ema = actionSpec.ema;
  params.noiseStd = actionSpec.noiseStd;
  params.warmupSteps = static_cast<int>(std::ceil(actionSpec.warmupS * config.controlHz - 1e-9));
  if (!actionSpec.maxStep.empty()) {
    params.maxStepTranslation = actionSpec.maxStep[0];
    params.maxStepRotation = actionSpec.maxStep[1];
  }
  std::size_t const leads = actionSpec.maxLead.size();
  if (leads != 0 &&
      (pose ? leads != 2 : leads != 1 && std::cmp_not_equal(leads, params.inputWidth))) {
    error = at +
        (pose ? std::string{"maxLead is [translation, rotation]"}
              : "maxLead takes 1 or " + std::to_string(params.inputWidth) + " values");
    return std::nullopt;
  }
  if (pose && leads != 0) {
    params.maxLeadTranslation = actionSpec.maxLead[0];
    params.maxLeadRotation = actionSpec.maxLead[1];
  }
  if (joints && leads != 0) {
    for (int i = 0; i < params.inputWidth; ++i) {
      params.maxLead.push_back(actionSpec.maxLead[leads == 1 ? 0 : i]);
    }
  }
  if (!actionSpec.frame.empty() || !actionSpec.workspace.empty() || actionSpec.maxTilt) {
    if (!pose || params.from != ActionSlice::From::Target || actionSpec.translationOnly ||
        !actionSpec.maxStep.empty() || !actionSpec.maxLead.empty()) {
      error = at +
          "frame, workspace and maxTilt are for pose deltas from the target, without "
          "translationOnly, maxStep or maxLead";
      return std::nullopt;
    }
    // The world's axes in the pose input's frame (the articulation root's, which stays put).
    params.anchored = true;
    params.inputFromFrame = actionSpec.frame == names::kWorldFrame
        ? unit.robot->GetRootTransform().GetRotation().GetConjugate()
        : Quaternion{};
    constexpr real kUnbounded = std::numeric_limits<real>::max();
    for (int i = 0; i < 3; ++i) {
      params.workspace[i] = actionSpec.workspace.empty()
          ? kUnbounded
          : actionSpec.workspace[actionSpec.workspace.size() == 1 ? 0 : i];
    }
    params.maxTilt = actionSpec.maxTilt.value_or(kUnbounded);
  }
  if (actionSpec.offset == names::kOffsetInitial) {
    // A reference input's positions; a pose input's is empty.
    std::vector<real> const& initial = unit.initialInputs[c];
    params.offset.assign(
        initial.begin(),
        initial.begin() + std::min<std::ptrdiff_t>(std::ssize(initial), params.inputWidth));
  } else if (actionSpec.offset == names::kOffsetMidRange) {
    if (!joints) {
      error = at + "offset \"mid_range\" is for joint inputs";
      return std::nullopt;
    }
    std::vector<Real2> limits(unit.robot->GetNumDofs());
    unit.robot->GetArticulatedDofLimits(Span<Real2>{limits.data(), limits.size()}, ErrorAssert{});
    params.offset.clear();
    params.offset.reserve(controller.dofs.size());
    for (int const d : controller.dofs) {
      if (!std::isfinite(limits[d][0]) || !std::isfinite(limits[d][1])) {
        error = at + "offset \"mid_range\" needs finite joint limits, which " +
            JointOfDof(*unit.robot, static_cast<std::size_t>(d)) + " lacks";
        return std::nullopt;
      }
      params.offset.push_back(0.5_r * (limits[d][0] + limits[d][1]));
    }
  } else {
    params.offset.assign(params.inputWidth, 0_r);
    // CheckOffsetOutputs checks the output's width once the components are bound.
    if (std::string_view const output = OffsetOutputOf(actionSpec); !output.empty()) {
      params.offsetOutput = ComponentOutput(std::string{output});
    }
  }
  if (closure) {
    params.lower.assign(controller.width, 0_r);
    params.upper.assign(controller.width, 1_r);
  }
  if (!actionSpec.closureMode.empty()) {
    if (!closure) {
      error = at + "closureMode is for closure inputs";
      return std::nullopt;
    }
    params.closureMode = actionSpec.closureMode == names::kClosureBinary
        ? ActionSlice::ClosureMode::Binary
        : ActionSlice::ClosureMode::Signed;
    params.closureCenter = actionSpec.closureCenter.value_or(params.closureCenter);
  }
  if (!actionSpec.gainCommand.empty()) {
    if (!joints) {
      error = at + "gainCommand is for joint inputs";
      return std::nullopt;
    }
    // The command's errors at the decision: the observation's. CheckGainCommands checks the
    // outputs once the components, bound after the actions, are.
    params.gain = [this,
                   command = actionSpec.gainCommand,
                   min = actionSpec.gainMin,
                   position = actionSpec.gainPositionRamp,
                   rotation = actionSpec.gainRotationRampDeg] {
      Outputs const& outputs = components->Values();
      auto const ramp = [min](double e, double lo, double hi) {
        return min + (1.0 - min) * std::clamp((e - lo) / (hi - lo), 0.0, 1.0);
      };
      double const ep = outputs.Read(outputs.Find(command + ".error"))[0];
      double const er =
          outputs.Read(outputs.Find(command + ".rotation_error"))[0] * 180.0 / std::numbers::pi;
      return std::max(ramp(ep, position[0], position[1]), ramp(er, rotation[0], rotation[1]));
    };
  }
  if (joints && clamp != names::kJointTargetClampNone) {
    std::vector<Real2> limits(unit.robot->GetNumDofs());
    unit.robot->GetArticulatedDofLimits(Span<Real2>{limits.data(), limits.size()}, ErrorAssert{});
    real const factor = static_cast<real>(unit.robotChoice.softLimitFactor);
    for (int const d : controller.dofs) {
      if (clamp == names::kJointTargetClampSoftLimits) {
        real const center = 0.5_r * (limits[d][0] + limits[d][1]);
        real const half = factor * 0.5_r * (limits[d][1] - limits[d][0]);
        params.lower.push_back(center - half);
        params.upper.push_back(center + half);
      } else {
        params.lower.push_back(limits[d][0]);
        params.upper.push_back(limits[d][1]);
      }
    }
  }
  if (actionSpec.targetConstraints &&
      (!joints || unit.targetConstraints.empty() ||
       !TargetFloors(unit, controller, params.floors, error))) {
    if (error.empty()) {
      error = "targetConstraints is for the joint inputs of a registry hand with target couplings";
    }
    error = at + error;
    return std::nullopt;
  }
  auto const width = static_cast<std::size_t>(ActionSlice::Width(params));
  if (actionSpec.scale.size() != 1 && actionSpec.scale.size() != width) {
    error = at + "needs 1 or " + std::to_string(width) + " scales";
    return std::nullopt;
  }
  params.scale = actionSpec.scale.size() == 1 ? std::vector<real>(width, actionSpec.scale[0])
                                              : actionSpec.scale;
  if (!actionSpec.clipEach.empty() && actionSpec.clipEach.size() != width) {
    error = at + "clipEach takes " + std::to_string(width) + " values, one per action value";
    return std::nullopt;
  }
  return ActionSlice{std::move(params)};
}

bool TaskEnv::Impl::TargetFloors(
    RobotUnit const& unit,
    RobotControllers::Controller const& controller,
    std::vector<ActionSlice::Params::Floor>& floors,
    std::string& error) {
  Error status;
  ArticulatedShapeInfo const shape = unit.robot->GetArticulatedShapeInfo(status);
  if (!status.IsOK()) {
    error = std::string{"the robot's joints cannot be read: "} + status.GetDescription();
    return false;
  }
  auto const valueOf = [&](std::string const& joint) {
    for (std::size_t j = 0; j < shape.dofInfo.size(); ++j) {
      if (std::string_view{shape.jointNames[j]} == joint) {
        auto const found =
            std::find(controller.dofs.begin(), controller.dofs.end(), shape.dofInfo[j].offset);
        return found == controller.dofs.end() ? -1
                                              : static_cast<int>(found - controller.dofs.begin());
      }
    }
    return -1;
  };
  for (JointTargetFloor const& coupling : unit.targetConstraints) {
    int const joint = valueOf(coupling.joint);
    int const reference = valueOf(coupling.reference);
    if (joint < 0 || reference < 0) {
      error = "targetConstraints couples " + coupling.joint + " and " + coupling.reference +
          ", which controller " + controller.name + " does not both drive";
      return false;
    }
    floors.push_back(
        {.joint = joint,
         .reference = reference,
         .slope = static_cast<real>(coupling.slope),
         .offset = static_cast<real>(coupling.offset)});
  }
  return true;
}

bool TaskEnv::Impl::TakesJointCommands(RobotControllers::Controller const& controller) {
  auto const* const part = dynamic_cast<LabJointActuators const*>(controller.controller);
  if (part == nullptr || controller.kind != kJointReference) {
    return false;
  }
  return std::all_of(
      part->Actuators().begin(),
      part->Actuators().end(),
      [](std::unique_ptr<robotics::JointActuator> const& actuator) {
        return actuator->GetType() == robotics::JointActuatorType::Pd ||
            actuator->GetType() == robotics::JointActuatorType::IdealPd;
      });
}

bool TaskEnv::Impl::AddFilter(
    ActionFilterSpec const& filterSpec,
    ObjectPoses const& objectPoses,
    std::string& error) {
  std::string_view controllerName;
  RobotUnit* const unit = UnitOf(filterSpec.controller, controllerName);
  int const c = unit != nullptr ? unit->controllers->Find(controllerName) : -1;
  if (unit == nullptr || c < 0) {
    error =
        "an action filter shapes controller '" + filterSpec.controller + "', which the robot lacks";
    return false;
  }
  RobotControllers::Controller const& controller = unit->controllers->Controllers()[c];
  if (controller.type == kJscV3Type && !(unit->armStreams && controllerName == kArmController)) {
    error =
        "an action filter streams into a JSC_V3 only on a registry robot's arm (\"arm\": "
        "\"jsc_v3\"), which the env then runs in setpoint mode";
    return false;
  }
  std::unique_ptr<ActionFilter> filter = filterSpec.kind == "diff_ik"
      ? DiffIkFilter(*unit, filterSpec, c, error)
      : filterSpec.kind == "joint_qp"
      ? JointQpFilter(filterSpec, c, unit->filterMargins[c], objectPoses, error)
      : RuckigFilter(filterSpec, c, error);
  if (!filter) {
    return false;
  }
  int const dofs = static_cast<int>(controller.dofs.size());
  unit->actionManager.AddFilter(
      c,
      filterSpec.kind == "diff_ik" ? kPoseWidth : dofs,
      dofs,
      controller.width,
      std::move(filter));
  std::vector<Real2> limits(unit->robot->GetNumDofs());
  unit->robot->GetArticulatedDofLimits(Span<Real2>{limits.data(), limits.size()}, ErrorAssert{});
  std::vector<std::array<double, 2>> positionLimits;
  for (int const dof : controller.dofs) {
    Real2 const& limit = limits[static_cast<std::size_t>(dof)];
    positionLimits.push_back({static_cast<double>(limit[0]), static_cast<double>(limit[1])});
  }
  unit->actionManager.SetPositionLimits(c, controller.dofs, std::move(positionLimits));
  if (!filterSpec.seedCommand.empty()) {
    unit->filterSeeds.emplace_back(c, filterSpec.seedCommand + ".reset_seed");
  }
  return true;
}

std::unique_ptr<ActionFilter>
TaskEnv::Impl::RuckigFilter(ActionFilterSpec const& filterSpec, int c, std::string& error) const {
  RobotControllers::Controller const& controller = controllers->Controllers()[c];
  control::JointTrajectoryFilterConfig limits;
  if (!FilterLimits(filterSpec, controller, limits, error)) {
    return nullptr;
  }
  if ((controller.kind != kJointPositions && controller.kind != kJointReference) ||
      (controller.type != kActuatorPartType && controller.type != kJointPdType &&
       controller.type != kJscV3Type)) {
    error =
        "a ruckig filter shapes the joint positions of a LAB_JOINT_PD, a JSC_V3 or an "
        "actuator part, not " +
        controller.name + ", a " + controller.type + " with a " + controller.kind + " input";
    return nullptr;
  }
  std::unique_ptr<control::JointTrajectoryFilter> filter =
      control::JointTrajectoryFilter::Create(limits);
  if (!filter) {
    error = "the action filter on " + controller.name + " needs finite, positive limits";
    return nullptr;
  }
  return MakeRuckigFilter(std::move(filter), controller.dofs);
}

bool TaskEnv::Impl::FilterLimits(
    ActionFilterSpec const& filterSpec,
    RobotControllers::Controller const& controller,
    control::JointTrajectoryFilterConfig& limits,
    std::string& error) const {
  std::size_t const width = controller.dofs.size();
  bool const defaulted = filterSpec.maxVelocity.empty() && filterSpec.maxAcceleration.empty() &&
      filterSpec.maxJerk.empty();
  if (defaulted &&
      !(filterSpec.controller == prefix + std::string{kArmController} && armJointFilter)) {
    error = "the " + filterSpec.kind + " filter on " + controller.name +
        " needs limits; only a registry robot's arm defaults to its spec's";
    return false;
  }
  if (defaulted) {
    limits = *armJointFilter;
  }
  using Limit = std::pair<std::vector<real> const*, Eigen::VectorXd*>;
  for (auto [values, out] : defaulted ? std::vector<Limit>{}
                                      : std::vector<Limit>{
                                            {&filterSpec.maxVelocity, &limits.maxVelocity},
                                            {&filterSpec.maxAcceleration, &limits.maxAcceleration},
                                            {&filterSpec.maxJerk, &limits.maxJerk}}) {
    if (values->size() != 1 && values->size() != width) {
      error = "the action filter on " + controller.name + " needs 1 or " + std::to_string(width) +
          " values per limit";
      return false;
    }
    out->resize(static_cast<Eigen::Index>(width));
    for (std::size_t i = 0; i < width; ++i) {
      (*out)[static_cast<Eigen::Index>(i)] = (*values)[values->size() == 1 ? 0 : i];
    }
  }
  return true;
}

std::unique_ptr<ActionFilter> TaskEnv::Impl::JointQpFilter(
    ActionFilterSpec const& filterSpec,
    int c,
    std::vector<double>& margins,
    ObjectPoses const& objectPoses,
    std::string& error) const {
  RobotControllers::Controller const& controller = controllers->Controllers()[c];
  lab::ArmJointQp const& arm = armJointQp;
  auto const width = static_cast<Eigen::Index>(controller.dofs.size());
  if ((controller.kind != kJointPositions && controller.kind != kJointReference) ||
      (controller.type != kActuatorPartType && controller.type != kJscV3Type) ||
      arm.model == nullptr || arm.model->ControlledCount() != width) {
    error =
        "joint_qp drives a registry robot's arm, an actuator part or a JSC_V3 (\"arm\": "
        "\"idc_jsc\", \"actuator\" or \"jsc_v3\")";
    return nullptr;
  }
  control::JointTrajectoryFilterConfig limits;
  if (!FilterLimits(filterSpec, controller, limits, error)) {
    return nullptr;
  }
  control::JointQpConfig qpConfig;
  qpConfig.solveRate = static_cast<double>(physicsHz);
  qpConfig.maxVelocity = limits.maxVelocity;
  qpConfig.maxAcceleration = limits.maxAcceleration;
  qpConfig.maxJerk = limits.maxJerk;
  auto const* jsc = std::get_if<control::JointSpaceControllerConfig>(&arm.spec.controller);
  if (filterSpec.positionMargin.empty() && (jsc == nullptr || !jsc->qp)) {
    error = "joint_qp needs a positionMargin, or a JSC_V3 QP on the arm to take its margin";
    return nullptr;
  }
  if (filterSpec.positionMargin.empty()) {
    qpConfig.positionMargin = jsc->qp->positionMargin;
  } else if (
      filterSpec.positionMargin.size() == 1 || std::ssize(filterSpec.positionMargin) == width) {
    qpConfig.positionMargin.resize(width);
    for (Eigen::Index i = 0; i < width; ++i) {
      qpConfig.positionMargin[i] = filterSpec.positionMargin[static_cast<std::size_t>(
          filterSpec.positionMargin.size() == 1 ? 0 : i)];
    }
  } else {
    error = "joint_qp's positionMargin needs 1 or " + std::to_string(width) + " values";
    return nullptr;
  }
  double const scale = std::visit(
      [](auto const& value) { return value.base.effortLimitScale; }, arm.spec.controller);
  Eigen::VectorXd const bound = scale * arm.spec.limits.effort;
  qpConfig.effort.lower = -bound;
  qpConfig.effort.upper = bound;
  if (!filterSpec.effortInfeasible.empty() && bound.size() == 0) {
    error = "joint_qp's effortInfeasible needs effort rows, and the arm spec has no effort limits";
    return nullptr;
  }
  qpConfig.effortInfeasible = filterSpec.effortInfeasible == "fault"
      ? control::JointQpEffortInfeasible::Fault
      : control::JointQpEffortInfeasible::Drop;
  if (!VerifyControlledDofOrder(
          *robot,
          controller.dofs,
          arm.model->ControlledJointNames(),
          /*expectedOffset=*/0,
          "",
          error)) {
    error = "joint_qp on " + controller.name + ": " + error;
    return nullptr;
  }
  control::CollisionGeometry const* composedCollision = nullptr;
  bool composedRowPerLinkPair = true;
  bool composedCullByLinkSpheres = true;
  if (auto const smIt = composed.slotModels.find(slot);
      smIt != composed.slotModels.end() && smIt->second.collisionGeometry.has_value()) {
    composedCollision = &*smIt->second.collisionGeometry;
    composedRowPerLinkPair = smIt->second.collisionRowPerLinkPair;
    composedCullByLinkSpheres = smIt->second.collisionCullByLinkSpheres;
  }
  if (!filterSpec.collisionGeometry.empty() && composedCollision != nullptr) {
    error = "joint_qp: filter collisionGeometry conflicts with composed collisionPolicy";
    return nullptr;
  }
  if (!filterSpec.collisionGeometry.empty() || composedCollision != nullptr) {
    if (!arm.rootFromBase.isApprox(pinocchio::SE3::Identity(), 1e-9)) {
      error =
          "joint_qp's collision geometry puts \"world\" at the arm's base, which must be "
          "its model's root";
      return nullptr;
    }
    control::DiffIkCollisionConfig& collision = qpConfig.collision;
    if (!filterSpec.collisionGeometry.empty()) {
      std::ifstream file{filterSpec.collisionGeometry};
      if (!file) {
        error = filterSpec.collisionGeometry + ": joint_qp cannot open its collision geometry";
        return nullptr;
      }
      std::stringstream text;
      text << file.rdbuf();
      std::string geometryError;
      std::optional<control::CollisionGeometry> geometry =
          control::ParseCollisionGeometry(text.str(), geometryError);
      if (!geometry) {
        error = filterSpec.collisionGeometry + ": " + geometryError;
        return nullptr;
      }
      collision.maxActivePairs = static_cast<int>(geometry->pairs.size());
      collision.geometry = *std::move(geometry);
    } else {
      collision.rowPerFramePair = composedRowPerLinkPair;
      collision.cullByFrameSpheres = composedCullByLinkSpheres;
      if (composedCollision == nullptr) {
        Refuse(error, "joint_qp: missing pre-lowered composed collision geometry");
        return nullptr;
      }
      collision.maxActivePairs = static_cast<int>(composedCollision->pairs.size());
      collision.geometry = *composedCollision;
    }
    collision.mode = control::DiffIkCollisionMode::Damper;
    collision.safetyDistance = kSafetyDistance;
    collision.influenceDistance = kSafetyDistance + 0.1;
    qpConfig.collisionRelaxation = filterSpec.collisionRelaxation == "minimum_violation"
        ? control::JointQpCollisionRelaxation::MinimumViolation
        : control::JointQpCollisionRelaxation::BrakeEveryJoint;
    if (filterSpec.obstacleInfeasible == "brake") {
      qpConfig.collisionInfeasible = control::JointQpCollisionInfeasible::Brake;
      // The lab requires both keys with "brake" (CheckActionFilters).
      qpConfig.maxConsecutiveBrakes = filterSpec.obstacleMaxBrakes.value_or(0);
      qpConfig.tailFloorSlack = filterSpec.obstacleFloorSlackM.value_or(0.0);
    } else if (filterSpec.obstacleInfeasible == "fault") {
      qpConfig.collisionInfeasible = control::JointQpCollisionInfeasible::Fault;
    }
    qpConfig.startInsideSafety = filterSpec.startInsideSafety == "fault"
        ? control::JointQpStartInsideSafety::Fault
        : control::JointQpStartInsideSafety::HoldGap;
  }
  if (filterSpec.collisionRelaxation == "brake") {
    MOCHI_LOG_WARNING_ONCE(
        R"(TaskEnv: joint_qp collisionRelaxation "brake" is renamed "brake_every_joint", the same BrakeEveryJoint)");
  }
  qpConfig.solveFailure = filterSpec.solveFailure == "fault"
      ? control::JointQpSolveFailure::Fault
      : control::JointQpSolveFailure::BrakeAndFault;
  std::string qpError;
  std::unique_ptr<control::JointQp> qp = control::JointQp::Create(arm.model, qpConfig, qpError);
  if (!qp) {
    error = "joint_qp on " + controller.name + ": " + qpError;
    return nullptr;
  }
  std::vector<JointQpBody> bodies;
  for (auto const& entry : filterSpec.collisionObjects) {
    std::string const& bodyName = entry.first;
    std::string const& objectName = entry.second;
    std::optional<int32_t> const body = qp->FindCollisionBody(bodyName);
    if (!body) {
      error = "joint_qp's collisionObjects names body '" + bodyName +
          "', which is no body on \"world\" of its collision geometry";
      return nullptr;
    }
    auto const object = std::find_if(objectPoses.begin(), objectPoses.end(), [&](auto const& o) {
      return o.first == objectName;
    });
    if (object == objectPoses.end()) {
      error =
          "joint_qp's collisionObjects names object '" + objectName + "', which is no task object";
      return nullptr;
    }
    bodies.push_back(JointQpBody{.body = *body, .pose = [base = baseLink, world = object->second] {
                                   return PinocchioPose(
                                       RelativePose(base->GetRootTransform(), world()));
                                 }});
  }
  std::vector<int> resolvedPassive = passiveDofs;
  if (resolvedPassive.size() != static_cast<std::size_t>(arm.model->PassiveCount()) &&
      !ResolvePassiveDofs(*robot, *arm.model, resolvedPassive, error)) {
    error = "joint_qp on " + controller.name + ": " + error;
    return nullptr;
  }
  margins.assign(
      qpConfig.positionMargin.data(),
      qpConfig.positionMargin.data() + qpConfig.positionMargin.size());
  std::unique_ptr<ActionFilter> filter = MakeJointQpFilter(
      std::move(qp),
      controller.dofs,
      std::move(bodies),
      filterSpec.faultOnPredictedOverlap,
      std::move(resolvedPassive));
  if (!filter) {
    error =
        "joint_qp on " + controller.name + ": controlled or passive DOF count disagrees with model";
  }
  return filter;
}

std::unique_ptr<ActionFilter> TaskEnv::Impl::DiffIkFilter(
    RobotUnit& unit,
    ActionFilterSpec const& filterSpec,
    int c,
    std::string& error) {
  RobotControllers::Controller const& controller = unit.controllers->Controllers()[c];
  std::string unused;
  Actor const* const tcpLink =
      unit.registryTcp ? unit.FindRobotLink(unit.registryTcp->link, unused) : nullptr;
  bool const mjlab = filterSpec.solver == names::kDiffIkMjlabSolver;
  if ((controller.type != kActuatorPartType && controller.type != kJscV3Type) ||
      (!mjlab && !unit.armIk.ik) || tcpLink == nullptr) {
    error =
        "diff_ik drives a registry robot's arm, an actuator part or a JSC_V3 (\"arm\": "
        "\"actuator\" or \"jsc_v3\")";
    return nullptr;
  }
  bool const multiSlotCrossArm = units.size() > 1 && composed.collisionPolicy.has_value() &&
      std::ranges::find(composed.collisionPolicy->include, "cross_arm") !=
          composed.collisionPolicy->include.end();
  if (mjlab) {
    if (multiSlotCrossArm) {
      error = "diff_ik solver 'mjlab' does not support composed collisionPolicy 'cross_arm'";
      return nullptr;
    }
    unit.ikArm = c;
    unit.ikTcpLink = tcpLink;
    unit.inputKinds[c] = std::string{kPose};
    unit.inputs[c] = {0, 0, 0, 0, 0, 0, 1};
    return MjlabDiffIk(unit, filterSpec, controller.dofs);
  }
  if (!CheckIkSolveRate(unit.armIk.ik->Config().ik.solveRate, physicsHz, "diff_ik", error)) {
    return nullptr;
  }
  unit.ikArm = c;
  unit.ikTcpLink = tcpLink;
  unit.inputKinds[c] = std::string{kPose};
  unit.inputs[c] = {0, 0, 0, 0, 0, 0, 1};
  // The input is in the articulation root frame, the IK's goal in its model's root frame.
  TransformRT const baseFromRoot =
      RelativePose(unit.baseLink->GetRootTransform(), unit.robot->GetRootTransform());
  pinocchio::SE3 const modelFromInput = unit.armIk.rootFromBase * PinocchioPose(baseFromRoot);
  unit.diffIk = unit.armIk.ik.get();

  if (multiSlotCrossArm) {
    std::vector<DiffIkActorSlice> slices;
    std::size_t activeIdx = 0;
    std::size_t passiveOffset = 0;
    for (std::size_t i = 0; i < units.size(); ++i) {
      RobotUnit* const u = units[i];
      int const armIdx = u->controllers->Find(kArmController);
      if (armIdx < 0) {
        error = "diff_ik cross_arm: slot '" + u->slot + "' lacks an 'arm' controller";
        return nullptr;
      }
      std::vector<int> const& uDofs =
          u->controllers->Controllers()[static_cast<std::size_t>(armIdx)].dofs;
      DiffIkActorSlice slice;
      std::string const prefix = u->slot + "_real_";
      if (u == &unit) {
        activeIdx = i;
        if (unit.armIk.model != nullptr &&
            !VerifyControlledDofOrder(
                *u->robot,
                uDofs,
                unit.armIk.model->ControlledJointNames(),
                /*expectedOffset=*/0,
                prefix,
                error)) {
          error = "diff_ik on " + u->slot + "." + controller.name + ": " + error;
          return nullptr;
        }
        slice.dofs = uDofs;
        slice.passiveDofs = u->passiveDofs;
      } else {
        slice.passiveDofs.reserve(uDofs.size() + u->passiveDofs.size());
        slice.passiveDofs.insert(slice.passiveDofs.end(), uDofs.begin(), uDofs.end());
        slice.passiveDofs.insert(
            slice.passiveDofs.end(), u->passiveDofs.begin(), u->passiveDofs.end());
        slice.readJoints = [u] { return u->ReadJointsUnconditional(); };
      }
      if (unit.armIk.model != nullptr &&
          !VerifyControlledDofOrder(
              *u->robot,
              slice.passiveDofs,
              unit.armIk.model->PassiveJointNames(),
              passiveOffset,
              prefix,
              error,
              /*requireExactCount=*/false)) {
        error = "diff_ik on " + u->slot + "." + controller.name + ": " + error;
        return nullptr;
      }
      passiveOffset += slice.passiveDofs.size();
      slices.push_back(std::move(slice));
    }
    if (unit.armIk.model != nullptr &&
        passiveOffset != unit.armIk.model->PassiveJointNames().size()) {
      error = "diff_ik on " + controller.name + ": passive DOF count (" +
          std::to_string(passiveOffset) + ") disagrees with controller RobotModel (" +
          std::to_string(unit.armIk.model->PassiveJointNames().size()) + ")";
      return nullptr;
    }
    std::unique_ptr<ActionFilter> filter = MakeDiffIkFilter(
        std::move(unit.armIk.ik),
        modelFromInput,
        std::move(slices),
        activeIdx,
        unit.armIk.model,
        unit.armIk.tcpFrame);
    if (!filter) {
      error = "diff_ik on " + controller.name + ": multi-slot DOF counts disagree with model";
    }
    return filter;
  }

  if (unit.armIk.model != nullptr &&
      !VerifyControlledDofOrder(
          *unit.robot,
          controller.dofs,
          unit.armIk.model->ControlledJointNames(),
          /*expectedOffset=*/0,
          "",
          error)) {
    error = "diff_ik on " + controller.name + ": " + error;
    return nullptr;
  }
  std::vector<int> resolvedPassive = unit.passiveDofs;
  if (unit.armIk.model != nullptr &&
      resolvedPassive.size() != static_cast<std::size_t>(unit.armIk.model->PassiveCount()) &&
      !ResolvePassiveDofs(*unit.robot, *unit.armIk.model, resolvedPassive, error)) {
    error = "diff_ik on " + controller.name + ": " + error;
    return nullptr;
  }
  std::unique_ptr<ActionFilter> filter = MakeDiffIkFilter(
      std::move(unit.armIk.ik),
      modelFromInput,
      controller.dofs,
      unit.armIk.model,
      unit.armIk.tcpFrame,
      std::move(resolvedPassive));
  if (!filter) {
    error =
        "diff_ik on " + controller.name + ": controlled or passive DOF count disagrees with model";
  }
  return filter;
}

std::unique_ptr<ActionFilter> TaskEnv::Impl::MjlabDiffIk(
    RobotUnit const& unit,
    ActionFilterSpec const& filterSpec,
    std::vector<int> dofs) {
  std::vector<Real2> limits(unit.robot->GetNumDofs());
  unit.robot->GetArticulatedDofLimits(Span<Real2>{limits.data(), limits.size()}, ErrorAssert{});
  std::vector<double> lower;
  std::vector<double> upper;
  double const factor = unit.robotChoice.softLimitFactor;
  for (int const dof : dofs) {
    double const middle = 0.5 * (limits[dof][0] + limits[dof][1]);
    double const half = 0.5 * factor * (limits[dof][1] - limits[dof][0]);
    lower.push_back(middle - half);
    upper.push_back(middle + half);
  }
  TcpKinematics kinematics = [unitPtr = &unit, dofs](
                                 Eigen::Vector3d& tcp, Eigen::Matrix3Xd& jacobian) {
    TransformRT const worldFromRoot = unitPtr->robot->GetRootTransform();
    TransformRT const worldFromLink = unitPtr->ikTcpLink->GetRootTransform();
    TransformRT const worldFromTcp =
        worldFromLink * TransformRT{unitPtr->registryTcp->rotation, unitPtr->registryTcp->offset};
    Real3 const tcpWorld = worldFromTcp.GetTranslation();
    Real3 const linkWorld = worldFromLink.GetTranslation();
    Real3 const tcpRoot = RelativePose(worldFromRoot, worldFromTcp).GetTranslation();
    tcp = {tcpRoot[0], tcpRoot[1], tcpRoot[2]};
    // Rows: linear velocity of the link's center of mass, then angular velocity, in world axes.
    Span<real const> const j = unitPtr->ikTcpLink->GetArticulatedJacobian(ErrorAssert{});
    std::size_t const width = j.size() / 6;
    Real3 const lever{
        tcpWorld[0] - linkWorld[0], tcpWorld[1] - linkWorld[1], tcpWorld[2] - linkWorld[2]};
    for (std::size_t k = 0; k < dofs.size(); ++k) {
      auto const at = [&](int row) { return j[row * width + dofs[k]]; };
      Real3 const w{at(3), at(4), at(5)};
      Real3 const world{
          at(0) + w[1] * lever[2] - w[2] * lever[1],
          at(1) + w[2] * lever[0] - w[0] * lever[2],
          at(2) + w[0] * lever[1] - w[1] * lever[0]};
      Real3 const root = worldFromRoot.TransformDirectionInverse(world);
      jacobian.col(static_cast<Eigen::Index>(k)) = Eigen::Vector3d{root[0], root[1], root[2]};
    }
  };
  return MakeMjlabDiffIkFilter(
      std::move(kinematics),
      std::move(dofs),
      std::move(lower),
      std::move(upper),
      filterSpec.damping,
      filterSpec.maxDq,
      filterSpec.jointLimitWeight);
}

void TaskEnv::Impl::ApplyControl(Error& error) {
  if (sharedIk) {
    StepSharedIk(error);
    MOCHI_ERROR_RETURN(error);
  } else {
    for (RobotUnit* unit : units) {
      unit->StepControl(physicsDt, error);
      MOCHI_ERROR_RETURN(error);
    }
  }
  if (deskLoadLink != nullptr) {
    CarryDeskLoad(error);
  }
}

void TaskEnv::Impl::StepSharedIk(Error& error) {
  stepInputs.clear();
  std::vector<Span<real const>> poses;
  for (RobotUnit* unit : units) {
    Span<std::vector<real> const> const in = unit->ControlInputs(physicsDt);
    std::vector<real> const& pose =
        in[static_cast<std::size_t>(unit->controllers->Find(kArmController))];
    stepInputs.push_back(in);
    poses.emplace_back(pose.data(), pose.size());
  }
  sharedIk->Step({poses.data(), poses.size()}, error);
  MOCHI_ERROR_RETURN(error);
  for (std::size_t u = 0; u < units.size(); ++u) {
    units[u]->controllers->Step(stepInputs[u], physicsDt, error);
    MOCHI_ERROR_RETURN(error);
  }
  for (HeldBot& bot : held) {
    bot.controllers->Step({bot.inputs.data(), bot.inputs.size()}, physicsDt, error);
    MOCHI_ERROR_RETURN(error);
  }
}

bool TaskEnv::Impl::BindSharedIk(BotScenePrefab const& scenePrefab, std::string& error) {
  std::string resolvedOverrides;
  if (!ResolveSimSolveRate(config.sharedIk.specOverrides, physicsHz, resolvedOverrides, error)) {
    return Refuse(error, "sharedIk: " + error);
  }
  robotics::JointSpaceIkControllerParams params;
  params.specPath = DynamicString{config.sharedIk.spec.c_str()};
  params.gravityCompensation = DynamicString{config.sharedIk.gravityCompensation.c_str()};
  params.worldGravity = scene->GetGravity();
  params.controlDt = static_cast<real>(physicsDt);
  params.faultPolicy = DynamicString{"hold_position"};
  std::vector<SharedArmIkArm> arms;
  auto const findSharedArm = [&](RobotUnit* unit) -> LabSharedIkArm* {
    int const c = unit->controllers->Find(kArmController);
    auto* const arm = c < 0
        ? nullptr
        : dynamic_cast<LabSharedIkArm*>(unit->controllers->Controllers()[c].controller);
    if (arm == nullptr) {
      Refuse(error, "sharedIk: slot " + unit->slot + "'s arm is not shared_ik");
    }
    return arm;
  };
  if (!composed.slotModels.empty()) {
    if (!composed.sharedDescription) {
      return Refuse(error, "sharedIk: missing pre-merged composed sharedDescription");
    }
    std::vector<control::RobotModel const*> slotModels;
    for (RobotUnit* unit : units) {
      auto const smIt = composed.slotModels.find(unit->slot);
      if (!unit->registryTcp || smIt == composed.slotModels.end() ||
          smIt->second.model == nullptr) {
        return Refuse(
            error, "sharedIk: composed slot " + unit->slot + " needs a registry robot and model");
      }
      ComposedSlotModel const& sm = smIt->second;
      if (!sm.nominalWorldFromRoot) {
        return Refuse(
            error, "sharedIk: composed slot " + unit->slot + " lacks nominalWorldFromRoot");
      }
      std::string const prefix = unit->slot + "_real_";
      slotModels.push_back(sm.model.get());
      LabSharedIkArm* const arm = findSharedArm(unit);
      if (arm == nullptr) {
        return false;
      }
      Span<int const> const armDofs = arm->GetControlledDofs();
      std::vector<int> controlledDofs(armDofs.begin(), armDofs.end());
      if (!VerifyControlledDofOrder(
              *unit->robot, controlledDofs, sm.model->ControlledJointNames(), 0, "", error)) {
        return Refuse(error, "sharedIk: slot " + unit->slot + ": " + error);
      }
      for (std::string const& jn : sm.model->ControlledJointNames()) {
        params.controlledJoints.push_back(DynamicString{(prefix + jn).c_str()});
      }
      std::vector<int> passiveDofs = unit->passiveDofs;
      if (passiveDofs.size() != static_cast<std::size_t>(sm.model->PassiveCount()) &&
          !ResolvePassiveDofs(*unit->robot, *sm.model, passiveDofs, error)) {
        return Refuse(error, "sharedIk: slot " + unit->slot + ": " + error);
      }
      for (std::string const& jn : sm.model->PassiveJointNames()) {
        params.passiveJoints.push_back(DynamicString{(prefix + jn).c_str()});
      }
      params.taskFrames.push_back(DynamicString{(prefix + unit->registryTcp->link).c_str()});
      std::string tcpErr;
      Actor* const tcpLink = unit->FindRobotLink(unit->registryTcp->link, tcpErr);
      if (tcpLink == nullptr) {
        return Refuse(error, "sharedIk: slot " + unit->slot + ": " + tcpErr);
      }
      arms.push_back(
          SharedArmIkArm{
              .controller = arm,
              .robot = unit->robot,
              .tcpLink = tcpLink,
              .linkFromTcp = TransformRT{unit->registryTcp->rotation, unit->registryTcp->offset},
              .controlledDofs = std::move(controlledDofs),
              .passiveDofs = std::move(passiveDofs),
              .controllers = unit->controllers.get(),
              .nominalWorldFromRoot = sm.nominalWorldFromRoot});
    }
    std::ifstream specFile{config.sharedIk.spec};
    if (!specFile) {
      return Refuse(error, config.sharedIk.spec + ": sharedIk cannot open spec file");
    }
    std::stringstream specStream;
    specStream << specFile.rdbuf();
    std::string const baseSpecText = specStream.str();
    std::string const baseOverrides =
        IkTargetFilterOverrides(resolvedOverrides, config.sharedIk.targetFilter);
    if (!ValidateSharedModelVelocityEnvelopes(slotModels, error)) {
      return Refuse(error, "sharedIk: " + error);
    }
    SharedModelSpecSync const sync = MakeSharedModelSpecSync(slotModels);
    std::string syncedOverrides;
    if (!SyncSpecPatchWithSharedModel(
            baseOverrides,
            config.sharedIk.specOverrides,
            baseSpecText,
            sync,
            true,
            true,
            syncedOverrides,
            error)) {
      return Refuse(error, "sharedIk: " + error);
    }
    std::string specErr;
    std::optional<std::string> const mergedSpecJson =
        control::MergeControllerSpec(baseSpecText, syncedOverrides, specErr);
    std::optional<control::ControllerSpec> const parsedSpec = mergedSpecJson
        ? control::ParseControllerSpec(
              *mergedSpecJson, static_cast<int>(params.controlledJoints.size()), specErr)
        : std::nullopt;
    auto const* jsc = parsedSpec
        ? std::get_if<control::JointSpaceControllerConfig>(&parsedSpec->controller)
        : nullptr;
    if (jsc == nullptr || !jsc->ik) {
      return Refuse(
          error,
          config.sharedIk.spec + ": sharedIk needs a jsc spec with an ik section" +
              (specErr.empty() ? "" : " (" + specErr + ")"));
    }
    if (!CheckIkSolveRate(jsc->ik->ik.solveRate, physicsHz, "sharedIk", error)) {
      return Refuse(error, error);
    }
    // float32(1/physicsHz) can round 1 ULP above 1/solveRate (e.g. 1/160); step down 1 ULP (< 1e-9
    // s < kPeriodSlack) so solve_rate: "sim" passes controlDt * solveRate <= 1.
    if (static_cast<double>(params.controlDt) * jsc->ik->ik.solveRate > 1.0 + 1e-9) {
      params.controlDt = std::nextafter(params.controlDt, 0_r);
    }
    if (!ValidateSpecMatchesSharedModel(*parsedSpec, sync, "sharedIk", error)) {
      return false;
    }
    auto const patchJscIkCollision = [&error](
                                         std::string& overridesJson, auto const& patch) -> bool {
      picojson::value ovVal{picojson::object{}};
      std::string ovErr;
      if (!overridesJson.empty()) {
        picojson::parse(ovVal, overridesJson.begin(), overridesJson.end(), &ovErr);
        if (!ovErr.empty() || !ovVal.is<picojson::object>()) {
          return Refuse(
              error,
              "sharedIk: invalid specOverrides JSON" + (ovErr.empty() ? "" : (": " + ovErr)));
        }
      }
      picojson::object* cur = &ovVal.get<picojson::object>();
      for (char const* key : {"jsc", "ik", "collision"}) {
        picojson::value& v = (*cur)[key];
        if (!v.is<picojson::object>()) {
          v = picojson::value{picojson::object{}};
        }
        cur = &v.get<picojson::object>();
      }
      patch(*cur);
      overridesJson = ovVal.serialize();
      return true;
    };
    control::CollisionGeometry const* composedCol = nullptr;
    if (composed.collisionPolicy) {
      if (!parsedSpec->collisionGeometry.empty()) {
        return Refuse(
            error,
            config.sharedIk.spec +
                ": sharedIk spec collision_geometry conflicts with composed collisionPolicy");
      }
      if (jsc->ik->ik.collision.mode == control::DiffIkCollisionMode::Off) {
        return Refuse(
            error,
            config.sharedIk.spec +
                ": sharedIk composed collisionPolicy requires jsc.ik.collision.mode != \"off\" in "
                "spec");
      }
      if (!composed.sharedCollisionGeometry) {
        return Refuse(
            error, "sharedIk: missing pre-lowered sharedCollisionGeometry for collisionPolicy");
      }
      composedCol = &composed.sharedCollisionGeometry.value();
      if (!patchJscIkCollision(syncedOverrides, [&](picojson::object& col) {
            col.try_emplace(
                "row_per_link_pair", picojson::value{composed.sharedCollisionRowPerLinkPair});
            col.try_emplace(
                "cull_by_link_spheres", picojson::value{composed.sharedCollisionCullByLinkSpheres});
          })) {
        return false;
      }
    } else if (composed.collisionPolicyDisabled) {
      if (!patchJscIkCollision(syncedOverrides, [](picojson::object& col) {
            col["mode"] = picojson::value{"off"};
          })) {
        return false;
      }
    }
    params.specOverrides = DynamicString{syncedOverrides.c_str()};
    // NOLINTBEGIN(facebook-hte-NullableDereference) -- composedCollision is optional
    sharedIk = SharedArmIk::Create(
        params, std::move(arms), error, &composed.sharedDescription.value(), composedCol);
    // NOLINTEND(facebook-hte-NullableDereference)
    return sharedIk != nullptr;
  }
  if (composed.isComposed) {
    return Refuse(
        error,
        "sharedIk: composed lab is missing shared slotModels; refusing legacy URDF cache fallback");
  }
  BotScenePrefab model = scenePrefab;
  model.scene = {};
  model.sensors.clear();
  model.bots.clear();
  model.slots.clear();
  for (RobotUnit const* unit : units) {
    auto const* const entry =
        std::find_if(scenePrefab.bots.begin(), scenePrefab.bots.end(), [unit](BotEntry const& e) {
          return View(e.name) == unit->robotChoice.bot;
        });
    if (entry == scenePrefab.bots.end() || !unit->registryTcp) {
      return Refuse(error, "sharedIk: slot " + unit->slot + " needs a registry robot");
    }
    model.bots.push_back(*entry);
    SlotEntry slot;
    slot.name = DynamicString{unit->slot.c_str()};
    slot.controlledBots.push_back(entry->name);
    model.slots.push_back(std::move(slot));
  }
  std::string modelPath;
  if (!SharedIkModel(
          model, std::filesystem::path{config.botScene}.parent_path().string(), modelPath, error)) {
    return false;
  }
  std::ifstream file{modelPath};
  std::string const urdf{std::istreambuf_iterator<char>{file}, std::istreambuf_iterator<char>{}};
  params.modelPath = DynamicString{modelPath.c_str()};
  if (static_cast<double>(params.controlDt) * static_cast<double>(physicsHz) > 1.0 + 1e-9) {
    params.controlDt = std::nextafter(params.controlDt, 0_r);
  }
  params.specOverrides = DynamicString{
      IkTargetFilterOverrides(resolvedOverrides, config.sharedIk.targetFilter).c_str()};
  for (RobotUnit* unit : units) {
    std::string const prefix = unit->slot + "_real_";
    LabSharedIkArm* const arm = findSharedArm(unit);
    if (arm == nullptr) {
      return false;
    }
    std::string unused;
    SharedArmIkArm bound{
        .controller = arm,
        .robot = unit->robot,
        .tcpLink = unit->FindRobotLink(unit->registryTcp->link, unused),
        .linkFromTcp = TransformRT{unit->registryTcp->rotation, unit->registryTcp->offset},
        .controllers = unit->controllers.get()};
    Error status;
    ArticulatedShapeInfo const shape = unit->robot->GetArticulatedShapeInfo(status);
    if (!status.IsOK()) {
      return Refuse(error, std::string{"sharedIk: "} + status.GetDescription());
    }
    Span<int const> const armDofs = arm->GetControlledDofs();
    for (std::size_t j = 0; j < shape.dofInfo.size(); ++j) {
      ArticulatedDofInfo const& info = shape.dofInfo[j];
      if (info.GetSize() == 0) {
        continue;
      }
      std::string const name = prefix + std::string{View(shape.jointNames[j])};
      bool const controlled =
          std::find(armDofs.begin(), armDofs.end(), info.offset) != armDofs.end();
      bool const inModel = urdf.find("<joint name=\"" + name + "\"") != std::string::npos;
      if (info.GetSize() != 1 || (controlled && !inModel)) {
        return Refuse(
            error, "sharedIk: joint " + name + " is not a one-DOF joint of the shared model");
      }
      if (controlled) {
        bound.controlledDofs.push_back(info.offset);
        params.controlledJoints.push_back(DynamicString{name.c_str()});
      } else if (inModel) {
        bound.passiveDofs.push_back(info.offset);
        params.passiveJoints.push_back(DynamicString{name.c_str()});
      }
    }
    params.taskFrames.push_back(DynamicString{(prefix + unit->registryTcp->link).c_str()});
    arms.push_back(std::move(bound));
  }
  sharedIk = SharedArmIk::Create(params, std::move(arms), error);
  if (!sharedIk) {
    return false;
  }
  std::string setupErr;
  if (auto const setup =
          control::ParseControllerSetup(sharedIk->Controller().GetSetupJson().c_str(), setupErr)) {
    if (auto const* jsc = std::get_if<control::JointSpaceControllerConfig>(&setup->spec.controller);
        jsc != nullptr && jsc->ik &&
        !CheckIkSolveRate(jsc->ik->ik.solveRate, physicsHz, "sharedIk", error)) {
      sharedIk.reset();
      return Refuse(error, error);
    }
  }
  return true;
}

bool TaskEnv::Impl::BindDeskLoad(RobotRoles const& roles, std::string& error) {
  deskLoadLink = FindRobotLink(roles.toolLink, error);
  Real3 const g = scene->GetGravity();
  auto const mass = static_cast<real>(config.deskLoad.mass);
  std::array<double, 3> const& center = config.deskLoad.center;
  deskLoadForce = Real3{-mass * g[0], -mass * g[1], -mass * g[2]};
  deskLoadPoint = Real3{
      static_cast<real>(center[0]), static_cast<real>(center[1]), static_cast<real>(center[2])};
  deskLoadDofs.resize(static_cast<std::size_t>(robot->GetNumDofs()));
  std::iota(deskLoadDofs.begin(), deskLoadDofs.end(), 0);
  deskLoadEfforts.resize(deskLoadDofs.size());
  return deskLoadLink != nullptr;
}

void TaskEnv::Impl::CarryDeskLoad(Error& error) {
  Real3 const point = deskLoadLink->GetRootTransform().TransformPoint(deskLoadPoint);
  Real3 const com = deskLoadLink->GetCenterOfMassTransform(error).GetTranslation();
  Span<real const> const jacobian = deskLoadLink->GetArticulatedJacobian(error);
  Span<real> const efforts{deskLoadEfforts.data(), deskLoadEfforts.size()};
  robot->GetExternalForces(efforts, error);
  MOCHI_ERROR_RETURN(error);
  AddPointForceTorques(jacobian, com, point, deskLoadForce, efforts);
  robot->SetExternalForcesOnDofs(
      {deskLoadDofs.data(), deskLoadDofs.size()}, {efforts.data(), efforts.size()}, error);
}

void TaskEnv::Impl::ClearLimits(Error& error) {
  for (RobotUnit* unit : units) {
    unit->controllers->ClearLimits(error);
  }
}

bool TaskEnv::Impl::TargetsAreFinite() const {
  return std::all_of(
      units.begin(), units.end(), [](RobotUnit const* u) { return u->TargetsAreFinite(); });
}

std::string TaskEnv::Impl::NonFiniteTarget() const {
  for (RobotUnit const* unit : units) {
    if (std::string text = unit->NonFiniteTarget(); !text.empty()) {
      return text;
    }
  }
  return {};
}

void TaskEnv::Impl::SetInitialInputs() {
  for (RobotUnit* unit : units) {
    unit->SetInitialInputs();
  }
  // A held bot holds where the reset or restore left it.
  for (HeldBot& bot : held) {
    for (std::size_t c = 0; c < bot.inputs.size(); ++c) {
      bot.controllers->CurrentInput(static_cast<int>(c), bot.inputs[c], ErrorAssert{});
    }
  }
}

void TaskEnv::Impl::ResetActions() {
  for (RobotUnit* unit : units) {
    SeedFilters(*unit);
    unit->ResetActions();
  }
}

void TaskEnv::Impl::SeedFilters(RobotUnit& unit) const {
  if (components == nullptr) {
    return;
  }
  Outputs const& outputs = components->Values();
  for (auto const& [controller, name] : unit.filterSeeds) {
    int const slot = outputs.Find(name);
    Span<float const> const base = slot < 0 ? Span<float const>{} : outputs.Read(slot);
    std::size_t const n = unit.controllers->Controllers()[controller].dofs.size();
    if (base.size() != n + 19 || unit.baseIsRoot) {
      unit.actionManager.SetResetSeed(controller, base);
      continue;
    }
    std::vector<float> seed(base.begin(), base.end());
    TransformRT const rootFromBase =
        RelativePose(unit.robot->GetRootTransform(), unit.baseLink->GetRootTransform());
    std::array<real, 7> pose{};
    std::copy(base.begin() + n, base.begin() + n + 7, pose.begin());
    std::array<real, 7> input{};
    WritePoseInput(rootFromBase * PoseFromInput({pose.data(), pose.size()}), {input.data(), 7});
    std::copy(input.begin(), input.end(), seed.begin() + n);
    for (std::size_t v = n + 7; v + 3 <= seed.size(); v += 3) {
      Real3 const turned =
          rootFromBase.TransformDirection(Real3{base[v], base[v + 1], base[v + 2]});
      for (std::size_t i = 0; i < 3; ++i) {
        seed[v + i] = static_cast<float>(turned[static_cast<int>(i)]);
      }
    }
    unit.actionManager.SetResetSeed(controller, {seed.data(), seed.size()});
  }
}

bool TaskEnv::Impl::SetUpUnits(BotScenePrefab const& scenePrefab, std::string& error) {
  units.clear();
  slotUnits.clear();
  bool const several = config.slots.size() > 1;
  bool const named = NamesSlots(config);
  for (SlotEntry const& entry : scenePrefab.slots) {
    auto const choice = config.slots.find(std::string{View(entry.name)});
    if (choice == config.slots.end()) {
      continue;
    }
    RobotUnit* unit = this;
    if (!units.empty()) {
      slotUnits.push_back(std::make_unique<RobotUnit>());
      unit = slotUnits.back().get();
    }
    unit->slot = choice->first;
    unit->prefix = named ? choice->first + "." : "";
    unit->robotChoice = choice->second;
    if (several && !composed.isComposed &&
        (!unit->robotChoice.taskFrame.empty() ||
         unit->robotChoice.taskFrameRotation != Quaternion{})) {
      return Refuse(
          error, "slots." + unit->slot + ": a lab of several slots keeps each robot's base frame");
    }
    unit->delay = &actionDelay;
    units.push_back(unit);
  }
  if (several) {
    bool const fieldEvents =
        std::any_of(config.events.begin(), config.events.end(), [](EventSpec const& e) {
          return e.kind == kRandomizeField;
        });
    bool const allowedMultiSlotFilters = composed.isComposed &&
        std::all_of(config.actionFilters.begin(),
                    config.actionFilters.end(),
                    [](ActionFilterSpec const& f) { return f.kind == "diff_ik"; });
    char const* const unsupported = (!config.actionFilters.empty() && !allowedMultiSlotFilters)
        ? "actionFilters"
        : (!composed.isComposed && fieldEvents)                          ? "randomize_field events"
        : (!composed.isComposed && !config.resetValidity.object.empty()) ? "resetValidity"
                                                                         : nullptr;
    if (unsupported != nullptr) {
      return Refuse(error, std::string{"a lab of several slots takes no "} + unsupported + " yet");
    }
  }
  return true;
}

RobotUnit* TaskEnv::Impl::UnitOf(std::string_view name, std::string_view& rest) const {
  for (RobotUnit* unit : units) {
    if (name.starts_with(unit->prefix)) {
      rest = name.substr(unit->prefix.size());
      return unit;
    }
  }
  return nullptr;
}

void TaskEnv::Impl::ProcessAction(Span<float const> action) {
  for (RobotUnit* unit : units) {
    unit->ProcessAction(unit->ActionOf(action), result.steps);
  }
}

void TaskEnv::Impl::ReapplyEachSubstep(int decision, int substep) {
  for (RobotUnit* unit : units) {
    unit->ReapplyEachSubstep(
        unit->ActionOf({lastAction.data(), lastAction.size()}), decision, substep);
  }
}

} // namespace superdex::lab
