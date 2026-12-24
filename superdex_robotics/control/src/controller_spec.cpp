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

#include <superdex/control/controller_spec.h>

#include "extension_controllers.h"
#include "json_fields.h"

#include <array>
#include <cmath>
#include <functional>
#include <type_traits>
#include <utility>
#include <variant>

namespace superdex::control {
namespace {

using detail::Fields;
using detail::Json;
using detail::SpecError;

Vector6d ReadVector6(Fields& fields, std::string_view key) {
  return fields.Fixed(key, 6);
}

Eigen::Vector3d ReadVector3(Fields& fields, std::string_view key) {
  return fields.Fixed(key, 3);
}

/* A solver object over `defaults`: every key is optional. Only constraint_violation_tolerance is
 * still read by a solve; the others were OSQP's and are accepted unused until they are removed. */
QpSolverSettings ReadSolver(Fields solver, QpSolverSettings defaults) {
  QpSolverSettings settings = defaults;
  if (solver.Has("eps_abs")) {
    settings.epsAbs = solver.Number("eps_abs");
  }
  if (solver.Has("eps_rel")) {
    settings.epsRel = solver.Number("eps_rel");
  }
  if (solver.Has("rho")) {
    settings.rho = solver.Number("rho");
  }
  if (solver.Has("max_iterations")) {
    settings.maxIterations = solver.Integer("max_iterations");
  }
  if (solver.Has("adaptive_rho")) {
    settings.adaptiveRho = solver.Bool("adaptive_rho");
  }
  if (solver.Has("inaccurate_residual_tolerance")) {
    settings.inaccurateResidualTolerance = solver.Number("inaccurate_residual_tolerance");
  }
  if (solver.Has("constraint_violation_tolerance")) {
    settings.constraintViolationTolerance = solver.Number("constraint_violation_tolerance");
  }
  solver.Finish();
  return settings;
}

/* active_set_solver: true, the only solver, is accepted; false (OSQP) is refused. */
void ReadActiveSetSolver(Fields& fields) {
  if (fields.Has("active_set_solver") && !fields.Bool("active_set_solver")) {
    throw SpecError(
        "active_set_solver false is no longer supported: the dense active-set QP is the only "
        "solver");
  }
}

/* The QpSettings keys, the same under osc_qp and jsc.qp. */
QpSettings ReadQpSettings(Fields& fields, Eigen::Index joints) {
  QpSettings settings;
  settings.accelerationWeights = fields.PerJoint("acceleration_weights", joints);
  settings.effortWeights = fields.PerJoint("effort_weights", joints);
  settings.effortSmoothing = fields.PerJoint("effort_smoothing", joints);
  settings.positionMargin = fields.PerJoint("position_margin", joints);
  settings.velocityMargin = fields.PerJoint("velocity_margin", joints);
  settings.positionPreview = fields.Number("position_preview");
  if (fields.Has("velocity_horizon")) {
    settings.velocityHorizon = fields.Number("velocity_horizon");
  }
  settings.maxEffortRate = fields.OptionalPerJoint("max_effort_rate", joints);
  ReadActiveSetSolver(fields);
  if (fields.Has("solver")) {
    settings.solver = ReadSolver(fields.Object("solver"), settings.solver);
  }
  return settings;
}

PoseTrajectoryFilterConfig ReadPoseFilter(Fields filter) {
  PoseTrajectoryFilterConfig config{
      .maxLinearVelocity = ReadVector3(filter, "max_linear_velocity"),
      .maxLinearAcceleration = ReadVector3(filter, "max_linear_acceleration"),
      .maxLinearJerk = ReadVector3(filter, "max_linear_jerk"),
      .maxAngularVelocity = ReadVector3(filter, "max_angular_velocity"),
      .maxAngularAcceleration = ReadVector3(filter, "max_angular_acceleration"),
      .maxAngularJerk = ReadVector3(filter, "max_angular_jerk")};
  filter.Finish();
  return config;
}

OscQpControllerConfig ReadOscQp(Fields osc, Eigen::Index joints) {
  OscQpControllerConfig config;

  Fields task = osc.Object("task");
  OscTaskConfig taskConfig;
  taskConfig.stiffness = ReadVector6(task, "stiffness");
  taskConfig.damping = ReadVector6(task, "damping");
  taskConfig.weight = ReadVector6(task, "weights");
  Fields feedForward = task.Object("feed_forward");
  taskConfig.feedForward = {
      .linearVelocity = feedForward.Number("linear_velocity"),
      .angularVelocity = feedForward.Number("angular_velocity"),
      .linearAcceleration = feedForward.Number("linear_acceleration"),
      .angularAcceleration = feedForward.Number("angular_acceleration")};
  feedForward.Finish();
  taskConfig.filter = ReadPoseFilter(task.Object("filter"));
  task.Finish();
  config.tasks = {taskConfig};

  Fields posture = osc.Object("posture");
  config.posture = {
      .target = posture.PerJoint("target", joints),
      .stiffness = posture.PerJoint("stiffness", joints),
      .damping = posture.PerJoint("damping", joints),
      .weight = posture.PerJoint("weights", joints)};
  posture.Finish();

  config.nullspaceRegularization = osc.Number("nullspace_regularization");
  config.qp = ReadQpSettings(osc, joints);
  osc.Finish();
  return config;
}

/* The value names maps to the string under key. */
template <typename Enum, size_t Count>
Enum ReadEnum(
    Fields& fields,
    std::string_view key,
    std::array<std::pair<Enum, std::string_view>, Count> const& names) {
  std::string const name = fields.String(key);
  for (auto const& [value, candidate] : names) {
    if (candidate == name) {
      return value;
    }
  }
  throw SpecError("unknown " + std::string(key) + " '" + name + "'");
}

template <typename Enum, size_t Count>
std::string_view EnumName(
    Enum value,
    std::array<std::pair<Enum, std::string_view>, Count> const& names) {
  for (auto const& [candidate, name] : names) {
    if (candidate == value) {
      return name;
    }
  }
  return {};
}

constexpr std::array<std::pair<DiffIkVelocityHold, std::string_view>, 2> kHoldNames{{
    {DiffIkVelocityHold::FirstOrder, "first_order"},
    {DiffIkVelocityHold::ZeroOrder, "zero_order"},
}};
constexpr std::array<std::pair<DiffIkJointLimitMode, std::string_view>, 2> kJointLimitModeNames{{
    {DiffIkJointLimitMode::Damper, "damper"},
    {DiffIkJointLimitMode::OneStep, "one_step"},
}};
constexpr std::array<std::pair<DiffIkFormulation, std::string_view>, 2> kFormulationNames{{
    {DiffIkFormulation::Velocity, "velocity"},
    {DiffIkFormulation::Jerk, "jerk"},
}};
constexpr std::array<std::pair<DiffIkCollisionMode, std::string_view>, 3> kCollisionModeNames{{
    {DiffIkCollisionMode::Off, "off"},
    {DiffIkCollisionMode::Damper, "damper"},
    {DiffIkCollisionMode::OneStep, "one_step"},
}};

DiffIkJointLimitConfig ReadIkJointLimits(Fields limits, Eigen::Index joints) {
  DiffIkJointLimitConfig config;
  config.mode = ReadEnum(limits, "mode", kJointLimitModeNames);
  config.margin = limits.PerJoint("margin", joints);
  config.influence = limits.PerJoint("influence", joints);
  config.stopDistance = limits.Number("stop_distance");
  if (limits.Has("one_step_gain")) {
    config.oneStepGain = limits.Number("one_step_gain");
  }
  config.maxAcceleration = limits.OptionalPerJoint("max_acceleration", joints);
  if (limits.Has("couplings")) {
    for (Fields& fields : limits.Objects("couplings")) {
      DiffIkJointCoupling& coupling = config.couplings.emplace_back();
      coupling.first = fields.Integer("first");
      coupling.second = fields.Integer("second");
      coupling.intercept = fields.Number("intercept");
      coupling.slope = fields.Number("slope");
      coupling.margin = fields.Number("margin");
      coupling.influence = fields.Number("influence");
      coupling.maxApproachSpeed = fields.Number("max_approach_speed");
      fields.Finish();
    }
  }
  limits.Finish();
  return config;
}

/* The optional groups of jsc.ik that are absent keep DiffIkConfig's defaults (off). */
void ReadIkOptions(Fields& ik, JointSpaceIkConfig& ikConfig, Eigen::Index joints) {
  DiffIkConfig& config = ikConfig.ik;
  if (ik.Has("posture")) {
    Fields posture = ik.Object("posture");
    config.posture.weight = posture.PerJoint("weight", joints);
    config.posture.gain = posture.Number("gain");
    if (posture.Has("while_rows_active")) {
      config.posture.whileRowsActive = posture.Bool("while_rows_active");
    }
    ikConfig.postureTarget = posture.OptionalPerJoint("target", joints);
    if (posture.Has("target_speed")) {
      ikConfig.postureTargetSpeed = posture.Number("target_speed");
    }
    if (posture.Has("engage_distance")) {
      ikConfig.postureEngageDistance = posture.Number("engage_distance");
    }
    posture.Finish();
  }
  if (ik.Has("error_cap")) {
    Fields cap = ik.Object("error_cap");
    if (cap.Has("translation")) {
      config.errorCap.translation = cap.Number("translation");
    }
    if (cap.Has("rotation")) {
      config.errorCap.rotation = cap.Number("rotation");
    }
    cap.Finish();
  }
  if (ik.Has("singularity")) {
    Fields singularity = ik.Object("singularity");
    config.singularity = {
        .threshold = singularity.Number("threshold"), .damping = singularity.Number("damping")};
    singularity.Finish();
  }
  if (ik.Has("collision")) {
    Fields collision = ik.Object("collision");
    config.collision.mode = ReadEnum(collision, "mode", kCollisionModeNames);
    config.collision.safetyDistance = collision.Number("safety_distance");
    config.collision.influenceDistance = collision.Number("influence_distance");
    config.collision.maxApproachSpeed = collision.Number("max_approach_speed");
    config.collision.maxActivePairs = collision.Integer("max_active_pairs");
    if (collision.Has("row_per_link_pair")) {
      config.collision.rowPerFramePair = collision.Bool("row_per_link_pair");
    }
    if (collision.Has("cull_by_link_spheres")) {
      config.collision.cullByFrameSpheres = collision.Bool("cull_by_link_spheres");
    }
    if (collision.Has("measured_rows")) {
      config.collision.rowsAtMeasured = collision.Bool("measured_rows");
    }
    if (collision.Has("fast_approach_rows")) {
      config.collision.fastApproachRows = collision.Bool("fast_approach_rows");
    }
    if (collision.Has("fast_approach_distance")) {
      config.collision.fastApproachDistance = collision.Number("fast_approach_distance");
    }
    collision.Finish();
  }
  if (ik.Has("solver")) {
    config.solver = ReadSolver(ik.Object("solver"), config.solver);
  }
  ReadActiveSetSolver(ik);
  if (ik.Has("formulation")) {
    config.formulation = ReadEnum(ik, "formulation", kFormulationNames);
  }
  if (ik.Has("velocity_scale")) {
    config.velocityScale = ik.Number("velocity_scale");
  }
  if (ik.Has("jerk")) {
    Fields fields = ik.Object("jerk");
    DiffIkJerkConfig& jerk = config.jerk;
    jerk.maxJerk = fields.PerJoint("max_jerk", joints);
    jerk.maxAcceleration = fields.PerJoint("max_acceleration", joints);
    for (auto [key, value] : std::array<std::pair<char const*, double*>, 8>{{
             {"task_frequency", &jerk.taskFrequency},
             {"limit_damping", &jerk.limitDamping},
             {"target_acceleration_gain", &jerk.targetAccelerationGain},
             {"posture_frequency", &jerk.postureFrequency},
             {"jerk_weight", &jerk.jerkWeight},
             {"acceleration_weight", &jerk.accelerationWeight},
             {"braking_scale", &jerk.brakingScale},
             {"reanchor_threshold", &jerk.reanchorThreshold},
         }}) {
      if (fields.Has(key)) {
        *value = fields.Number(key);
      }
    }
    if (fields.Has("braking_activation")) {
      jerk.brakingActivation = fields.Bool("braking_activation");
    }
    if (fields.Has("fast_approach_margin")) {
      jerk.fastApproachMargin = fields.Number("fast_approach_margin");
    }
    if (fields.Has("fast_approach_reach")) {
      jerk.fastApproachReach = fields.Number("fast_approach_reach");
    }
    if (fields.Has("close_pair_rows")) {
      jerk.closePairRows = fields.Bool("close_pair_rows");
    }
    fields.Finish();
  }
}

JointSpaceIkConfig ReadIk(Fields ik, Eigen::Index joints) {
  JointSpaceIkConfig config;
  DiffIkConfig& diff = config.ik;
  DiffIkTaskConfig task;
  task.positionWeight = ReadVector3(ik, "position_weight");
  task.orientationWeight = ReadVector3(ik, "orientation_weight");
  task.gain = ik.Number("gain");
  diff.tasks = {task};
  diff.solveRate = ik.Number("solve_rate");
  diff.velocityHold = ReadEnum(ik, "velocity_hold", kHoldNames);
  diff.damping = ik.Number("damping");
  diff.jointLimits = ReadIkJointLimits(ik.Object("joint_limits"), joints);
  ReadIkOptions(ik, config, joints);
  config.referenceVelocityCutoff = ik.Number("reference_velocity_cutoff");
  if (ik.Has("target_filter")) {
    config.targetFilter = ReadPoseFilter(ik.Object("target_filter"));
  }
  ik.Finish();
  return config;
}

JointFeedbackLaw ReadFeedbackLaw(Fields& jsc) {
  std::string const law = jsc.String("feedback_law");
  if (law == "fixed_gain") {
    return JointFeedbackLaw::FixedGain;
  }
  if (law == "inverse_dynamics") {
    return JointFeedbackLaw::InverseDynamics;
  }
  throw SpecError("unknown jsc.feedback_law '" + law + "'");
}

JointSpaceControllerConfig ReadJointSpace(Fields jsc, Eigen::Index joints) {
  JointSpaceControllerConfig config;
  config.feedbackLaw = ReadFeedbackLaw(jsc);
  // Only the active law's gains are read, so the other law's keys fail as unknown.
  if (config.feedbackLaw == JointFeedbackLaw::FixedGain) {
    config.stiffness = jsc.PerJoint("stiffness", joints);
    config.damping = jsc.PerJoint("damping", joints);
  } else {
    config.kp = jsc.PerJoint("kp", joints);
    config.kd = jsc.PerJoint("kd", joints);
    if (jsc.Has("qp")) {
      Fields qp = jsc.Object("qp");
      config.qp = ReadQpSettings(qp, joints);
      qp.Finish();
    }
  }
  config.velocityFeedForward = jsc.Bool("velocity_feed_forward");
  config.accelerationFeedForward = jsc.Bool("acceleration_feed_forward");
  config.setpointMode = jsc.Bool("setpoint_mode");
  if (jsc.Has("ik")) {
    config.ik = ReadIk(jsc.Object("ik"), joints);
  }
  // Setpoint mode does not filter, so its filter limits are optional.
  if (!config.setpointMode || jsc.Has("filter")) {
    Fields filter = jsc.Object("filter");
    config.filter = {
        .maxVelocity = filter.PerJoint("max_velocity", joints),
        .maxAcceleration = filter.PerJoint("max_acceleration", joints),
        .maxJerk = filter.PerJoint("max_jerk", joints)};
    filter.Finish();
  }
  config.mode = CommandMode::Effort;
  jsc.Finish();
  return config;
}

ControllerSpec ReadSpec(Json const& json, Eigen::Index joints) {
  Fields fields(json, "");
  fields.Skip("description");
  ControllerSpec spec;
  if (fields.Has("collision_geometry")) {
    spec.collisionGeometry = fields.String("collision_geometry");
  }
  spec.armature = fields.PerJoint("armature", joints);
  spec.limits.effort = fields.PerJoint("effort_limits", joints);
  spec.limits.velocity = fields.PerJoint("velocity_limits", joints);
  spec.limits.positionLower = fields.OptionalPerJoint("position_lower", joints);
  spec.limits.positionUpper = fields.OptionalPerJoint("position_upper", joints);
  if (fields.Has("velocity_envelope")) {
    Fields envelope = fields.Object("velocity_envelope");
    spec.limits.velocityEnvelope = {
        .positionLower = envelope.PerJoint("position_lower", joints),
        .positionUpper = envelope.PerJoint("position_upper", joints),
        .gain = envelope.PerJoint("gain", joints),
        .offset = envelope.PerJoint("offset", joints)};
    envelope.Finish();
  }

  ControllerBaseConfig base;
  base.holdStiffness = fields.PerJoint("hold_stiffness", joints);
  base.holdDamping = fields.PerJoint("hold_damping", joints);
  base.effortLimitScale = fields.Number("effort_limit_scale");
  if (!std::isfinite(base.effortLimitScale) || base.effortLimitScale <= 0.0 ||
      base.effortLimitScale > 1.0) {
    throw SpecError("effort_limit_scale must be finite and in (0, 1]");
  }

  detail::ExtensionController const* extension = nullptr;
  int sections = (fields.Has("osc_qp") ? 1 : 0) + (fields.Has("jsc") ? 1 : 0);
  for (detail::ExtensionController const& candidate : detail::ExtensionControllers()) {
    if (fields.Has(candidate.section)) {
      extension = &candidate;
      ++sections;
    }
  }
  if (sections != 1) {
    throw SpecError("exactly one of osc_qp and jsc is required");
  }
  if (extension != nullptr) {
    extension->check(fields.Object(extension->section), joints);
    spec.controller = ExtensionControllerConfig{
        .base = base,
        .section = std::string(extension->section),
        .json = fields.Raw(extension->section).dump()};
  } else if (fields.Has("osc_qp")) {
    OscQpControllerConfig osc = ReadOscQp(fields.Object("osc_qp"), joints);
    osc.base = base;
    spec.controller = std::move(osc);
  } else {
    JointSpaceControllerConfig jsc = ReadJointSpace(fields.Object("jsc"), joints);
    jsc.base = base;
    spec.controller = std::move(jsc);
  }
  fields.Finish();
  return spec;
}

Json Numbers(Eigen::Ref<Eigen::VectorXd const> values) {
  return Json(std::vector<double>(values.begin(), values.end()));
}

ControllerBaseConfig const& BaseOf(ControllerSpec const& spec) {
  return std::visit(
      [](auto const& config) -> ControllerBaseConfig const& { return config.base; },
      spec.controller);
}

Json WriteSolver(QpSolverSettings const& solver) {
  return {
      {"eps_abs", solver.epsAbs},
      {"eps_rel", solver.epsRel},
      {"rho", solver.rho},
      {"adaptive_rho", solver.adaptiveRho},
      {"max_iterations", solver.maxIterations},
      {"inaccurate_residual_tolerance", solver.inaccurateResidualTolerance},
      {"constraint_violation_tolerance", solver.constraintViolationTolerance}};
}

void WriteQpSettings(QpSettings const& settings, Json& json) {
  json["acceleration_weights"] = Numbers(settings.accelerationWeights);
  json["effort_weights"] = Numbers(settings.effortWeights);
  json["effort_smoothing"] = Numbers(settings.effortSmoothing);
  json["position_margin"] = Numbers(settings.positionMargin);
  json["velocity_margin"] = Numbers(settings.velocityMargin);
  json["position_preview"] = settings.positionPreview;
  json["velocity_horizon"] = settings.velocityHorizon;
  if (!settings.activeSetSolver) {
    json["active_set_solver"] = false;
  }
  json["solver"] = WriteSolver(settings.solver);
  if (settings.maxEffortRate.size() != 0) {
    json["max_effort_rate"] = Numbers(settings.maxEffortRate);
  }
}

Json WritePoseFilter(PoseTrajectoryFilterConfig const& filter) {
  return {
      {"max_linear_velocity", Numbers(filter.maxLinearVelocity)},
      {"max_linear_acceleration", Numbers(filter.maxLinearAcceleration)},
      {"max_linear_jerk", Numbers(filter.maxLinearJerk)},
      {"max_angular_velocity", Numbers(filter.maxAngularVelocity)},
      {"max_angular_acceleration", Numbers(filter.maxAngularAcceleration)},
      {"max_angular_jerk", Numbers(filter.maxAngularJerk)}};
}

Json WriteIk(JointSpaceIkConfig const& config) {
  DiffIkConfig const& ik = config.ik;
  DiffIkTaskConfig const& task = ik.tasks.at(0);
  DiffIkJointLimitConfig const& limits = ik.jointLimits;
  Json json = {
      {"solve_rate", ik.solveRate},
      {"velocity_hold", EnumName(ik.velocityHold, kHoldNames)},
      {"gain", task.gain},
      {"position_weight", Numbers(task.positionWeight)},
      {"orientation_weight", Numbers(task.orientationWeight)},
      {"damping", ik.damping},
      {"joint_limits",
       {{"mode", EnumName(limits.mode, kJointLimitModeNames)},
        {"margin", Numbers(limits.margin)},
        {"influence", Numbers(limits.influence)},
        {"stop_distance", limits.stopDistance},
        {"one_step_gain", limits.oneStepGain}}},
      {"solver", WriteSolver(ik.solver)},
      {"reference_velocity_cutoff", config.referenceVelocityCutoff}};
  if (!ik.activeSetSolver) {
    json["active_set_solver"] = false;
  }
  if (limits.maxAcceleration.size() != 0) {
    json["joint_limits"]["max_acceleration"] = Numbers(limits.maxAcceleration);
  }
  for (DiffIkJointCoupling const& coupling : limits.couplings) {
    json["joint_limits"]["couplings"].push_back(
        {{"first", coupling.first},
         {"second", coupling.second},
         {"intercept", coupling.intercept},
         {"slope", coupling.slope},
         {"margin", coupling.margin},
         {"influence", coupling.influence},
         {"max_approach_speed", coupling.maxApproachSpeed}});
  }
  if (ik.formulation != DiffIkFormulation::Velocity) {
    json["formulation"] = EnumName(ik.formulation, kFormulationNames);
  }
  if (ik.velocityScale != 1.0) {
    json["velocity_scale"] = ik.velocityScale;
  }
  if (ik.jerk.maxJerk.size() != 0 && ik.jerk.maxAcceleration.size() != 0) {
    DiffIkJerkConfig const& jerk = ik.jerk;
    json["jerk"] = {
        {"max_jerk", Numbers(jerk.maxJerk)},
        {"max_acceleration", Numbers(jerk.maxAcceleration)},
        {"task_frequency", jerk.taskFrequency},
        {"target_acceleration_gain", jerk.targetAccelerationGain},
        {"limit_damping", jerk.limitDamping},
        {"posture_frequency", jerk.postureFrequency},
        {"jerk_weight", jerk.jerkWeight},
        {"acceleration_weight", jerk.accelerationWeight},
        {"braking_scale", jerk.brakingScale},
        {"braking_activation", jerk.brakingActivation},
        {"fast_approach_margin", jerk.fastApproachMargin},
        {"fast_approach_reach", jerk.fastApproachReach}};
    if (std::isfinite(jerk.reanchorThreshold)) {
      json["jerk"]["reanchor_threshold"] = jerk.reanchorThreshold;
    }
    if (jerk.closePairRows) {
      json["jerk"]["close_pair_rows"] = true;
    }
  }
  if (ik.posture.weight.size() != 0) {
    json["posture"] = {{"weight", Numbers(ik.posture.weight)}, {"gain", ik.posture.gain}};
    if (ik.posture.whileRowsActive) {
      json["posture"]["while_rows_active"] = true;
    }
    if (config.postureTarget.size() != 0) {
      json["posture"]["target"] = Numbers(config.postureTarget);
    }
    if (config.postureTargetSpeed > 0.0) {
      json["posture"]["target_speed"] = config.postureTargetSpeed;
    }
    if (config.postureEngageDistance > 0.0) {
      json["posture"]["engage_distance"] = config.postureEngageDistance;
    }
  }
  if (ik.errorCap.translation || ik.errorCap.rotation) {
    Json cap = Json::object();
    if (ik.errorCap.translation) {
      cap["translation"] = *ik.errorCap.translation;
    }
    if (ik.errorCap.rotation) {
      cap["rotation"] = *ik.errorCap.rotation;
    }
    json["error_cap"] = std::move(cap);
  }
  if (ik.singularity.threshold > 0.0 || ik.singularity.damping > 0.0) {
    json["singularity"] = {
        {"threshold", ik.singularity.threshold}, {"damping", ik.singularity.damping}};
  }
  if (ik.collision.mode != DiffIkCollisionMode::Off) {
    json["collision"] = {
        {"mode", EnumName(ik.collision.mode, kCollisionModeNames)},
        {"safety_distance", ik.collision.safetyDistance},
        {"influence_distance", ik.collision.influenceDistance},
        {"max_approach_speed", ik.collision.maxApproachSpeed},
        {"max_active_pairs", ik.collision.maxActivePairs}};
    if (ik.collision.rowPerFramePair) {
      json["collision"]["row_per_link_pair"] = true;
    }
    if (ik.collision.cullByFrameSpheres) {
      json["collision"]["cull_by_link_spheres"] = true;
    }
    if (ik.collision.rowsAtMeasured) {
      json["collision"]["measured_rows"] = true;
    }
    if (ik.collision.fastApproachRows) {
      json["collision"]["fast_approach_rows"] = true;
      json["collision"]["fast_approach_distance"] = ik.collision.fastApproachDistance;
    }
  }
  if (config.targetFilter) {
    json["target_filter"] = WritePoseFilter(*config.targetFilter);
  }
  return json;
}

Json WriteOscQp(OscQpControllerConfig const& config) {
  OscTaskConfig const& task = config.tasks.at(0);
  return {
      {"task",
       {{"stiffness", Numbers(task.stiffness)},
        {"damping", Numbers(task.damping)},
        {"weights", Numbers(task.weight)},
        {"feed_forward",
         {{"linear_velocity", task.feedForward.linearVelocity},
          {"angular_velocity", task.feedForward.angularVelocity},
          {"linear_acceleration", task.feedForward.linearAcceleration},
          {"angular_acceleration", task.feedForward.angularAcceleration}}},
        {"filter", WritePoseFilter(task.filter)}}},
      {"posture",
       {{"target", Numbers(config.posture.target)},
        {"stiffness", Numbers(config.posture.stiffness)},
        {"damping", Numbers(config.posture.damping)},
        {"weights", Numbers(config.posture.weight)}}},
      {"nullspace_regularization", config.nullspaceRegularization}};
}

Json WriteJointSpace(JointSpaceControllerConfig const& config) {
  Json json = {
      {"velocity_feed_forward", config.velocityFeedForward},
      {"acceleration_feed_forward", config.accelerationFeedForward},
      {"setpoint_mode", config.setpointMode}};
  if (config.filter.maxVelocity.size() != 0) {
    json["filter"] = {
        {"max_velocity", Numbers(config.filter.maxVelocity)},
        {"max_acceleration", Numbers(config.filter.maxAcceleration)},
        {"max_jerk", Numbers(config.filter.maxJerk)}};
  }
  if (config.feedbackLaw == JointFeedbackLaw::FixedGain) {
    json["feedback_law"] = "fixed_gain";
    json["stiffness"] = Numbers(config.stiffness);
    json["damping"] = Numbers(config.damping);
  } else {
    json["feedback_law"] = "inverse_dynamics";
    json["kp"] = Numbers(config.kp);
    json["kd"] = Numbers(config.kd);
  }
  if (config.qp) {
    Json qp = Json::object();
    WriteQpSettings(*config.qp, qp);
    json["qp"] = std::move(qp);
  }
  if (config.ik) {
    json["ik"] = WriteIk(*config.ik);
  }
  return json;
}

/* One live-tunable value: its spec path, size (0 = one per controlled joint), and accessor. */
template <typename Config>
struct Tunable {
  std::string_view path;
  Eigen::Index size = 0;
  std::function<Eigen::VectorXd(Config const&)> get;
  std::function<void(Config&, Eigen::VectorXd const&)> set;
};

/* access(config) returns a reference to the vector or scalar the tunable reads and writes. */
template <typename Config, typename Access>
Tunable<Config> MakeTunable(std::string_view path, Eigen::Index size, Access access) {
  if constexpr (std::is_same_v<std::decay_t<decltype(access(std::declval<Config&>()))>, double>) {
    return {
        path,
        1,
        [access](Config const& config) { return Eigen::VectorXd::Constant(1, access(config)); },
        [access](Config& config, Eigen::VectorXd const& value) { access(config) = value[0]; }};
  } else {
    return {
        path,
        size,
        [access](Config const& config) -> Eigen::VectorXd { return access(config); },
        [access](Config& config, Eigen::VectorXd const& value) { access(config) = value; }};
  }
}

// Exactly the fields OscQpController::ApplyTuning and JointSpaceController::ApplyTuning copy.
std::vector<Tunable<OscQpControllerConfig>> const& OscQpTunables() {
  using C = OscQpControllerConfig;
  static std::vector<Tunable<C>> const tunables = {
      MakeTunable<C>(
          "osc_qp.task.stiffness", 6, [](auto& c) -> auto& { return c.tasks[0].stiffness; }),
      MakeTunable<C>("osc_qp.task.damping", 6, [](auto& c) -> auto& { return c.tasks[0].damping; }),
      MakeTunable<C>("osc_qp.task.weights", 6, [](auto& c) -> auto& { return c.tasks[0].weight; }),
      MakeTunable<C>(
          "osc_qp.task.feed_forward.linear_velocity",
          1,
          [](auto& c) -> auto& { return c.tasks[0].feedForward.linearVelocity; }),
      MakeTunable<C>(
          "osc_qp.task.feed_forward.angular_velocity",
          1,
          [](auto& c) -> auto& { return c.tasks[0].feedForward.angularVelocity; }),
      MakeTunable<C>(
          "osc_qp.task.feed_forward.linear_acceleration",
          1,
          [](auto& c) -> auto& { return c.tasks[0].feedForward.linearAcceleration; }),
      MakeTunable<C>(
          "osc_qp.task.feed_forward.angular_acceleration",
          1,
          [](auto& c) -> auto& { return c.tasks[0].feedForward.angularAcceleration; }),
      MakeTunable<C>(
          "osc_qp.task.filter.max_linear_velocity",
          3,
          [](auto& c) -> auto& { return c.tasks[0].filter.maxLinearVelocity; }),
      MakeTunable<C>(
          "osc_qp.task.filter.max_linear_acceleration",
          3,
          [](auto& c) -> auto& { return c.tasks[0].filter.maxLinearAcceleration; }),
      MakeTunable<C>(
          "osc_qp.task.filter.max_linear_jerk",
          3,
          [](auto& c) -> auto& { return c.tasks[0].filter.maxLinearJerk; }),
      MakeTunable<C>(
          "osc_qp.task.filter.max_angular_velocity",
          3,
          [](auto& c) -> auto& { return c.tasks[0].filter.maxAngularVelocity; }),
      MakeTunable<C>(
          "osc_qp.task.filter.max_angular_acceleration",
          3,
          [](auto& c) -> auto& { return c.tasks[0].filter.maxAngularAcceleration; }),
      MakeTunable<C>(
          "osc_qp.task.filter.max_angular_jerk",
          3,
          [](auto& c) -> auto& { return c.tasks[0].filter.maxAngularJerk; }),
      MakeTunable<C>("osc_qp.posture.target", 0, [](auto& c) -> auto& { return c.posture.target; }),
      MakeTunable<C>(
          "osc_qp.posture.stiffness", 0, [](auto& c) -> auto& { return c.posture.stiffness; }),
      MakeTunable<C>(
          "osc_qp.posture.damping", 0, [](auto& c) -> auto& { return c.posture.damping; }),
      MakeTunable<C>(
          "osc_qp.posture.weights", 0, [](auto& c) -> auto& { return c.posture.weight; }),
      MakeTunable<C>(
          "osc_qp.acceleration_weights",
          0,
          [](auto& c) -> auto& { return c.qp.accelerationWeights; }),
      MakeTunable<C>(
          "osc_qp.effort_weights", 0, [](auto& c) -> auto& { return c.qp.effortWeights; }),
      MakeTunable<C>(
          "osc_qp.effort_smoothing", 0, [](auto& c) -> auto& { return c.qp.effortSmoothing; }),
  };
  return tunables;
}

/* A feed-forward flag as a 0/1 scalar: nonzero turns it on. */
Tunable<JointSpaceControllerConfig> FeedForwardTunable(
    std::string_view path,
    bool JointSpaceControllerConfig::* flag) {
  return {
      .path = path,
      .size = 1,
      .get =
          [flag](JointSpaceControllerConfig const& config) {
            return Eigen::VectorXd::Constant(1, config.*flag ? 1.0 : 0.0);
          },
      .set = [flag](
                 JointSpaceControllerConfig& config,
                 Eigen::VectorXd const& value) { config.*flag = value[0] != 0.0; }};
}

/* The active law's gains and both feed-forward flags are tunable, the filter limits when the spec
 * has a filter, and the IK gain when it has ik. */
std::vector<Tunable<JointSpaceControllerConfig>> const&
JointSpaceTunables(JointFeedbackLaw law, bool filtered, bool ik) {
  using C = JointSpaceControllerConfig;
  auto withFeedForward = [](std::vector<Tunable<C>> tunables) {
    tunables.push_back(FeedForwardTunable("jsc.velocity_feed_forward", &C::velocityFeedForward));
    tunables.push_back(
        FeedForwardTunable("jsc.acceleration_feed_forward", &C::accelerationFeedForward));
    return tunables;
  };
  auto withFilter = [](std::vector<Tunable<C>> tunables) {
    tunables.push_back(MakeTunable<C>("jsc.filter.max_velocity", 0, [](auto& c) -> auto& {
      return c.filter.maxVelocity;
    }));
    tunables.push_back(MakeTunable<C>("jsc.filter.max_acceleration", 0, [](auto& c) -> auto& {
      return c.filter.maxAcceleration;
    }));
    tunables.push_back(MakeTunable<C>("jsc.filter.max_jerk", 0, [](auto& c) -> auto& {
      return c.filter.maxJerk;
    }));
    return tunables;
  };
  static std::vector<Tunable<C>> const fixedGain = withFeedForward({
      MakeTunable<C>("jsc.stiffness", 0, [](auto& c) -> auto& { return c.stiffness; }),
      MakeTunable<C>("jsc.damping", 0, [](auto& c) -> auto& { return c.damping; }),
  });
  static std::vector<Tunable<C>> const inverseDynamics = withFeedForward({
      MakeTunable<C>("jsc.kp", 0, [](auto& c) -> auto& { return c.kp; }),
      MakeTunable<C>("jsc.kd", 0, [](auto& c) -> auto& { return c.kd; }),
  });
  auto withIk = [](std::vector<Tunable<C>> tunables) {
    tunables.push_back(
        MakeTunable<C>("jsc.ik.gain", 1, [](auto& c) -> auto& { return c.ik->ik.tasks[0].gain; }));
    return tunables;
  };
  static std::vector<Tunable<C>> const fixedGainFiltered = withFilter(fixedGain);
  static std::vector<Tunable<C>> const inverseDynamicsFiltered = withFilter(inverseDynamics);
  static std::vector<Tunable<C>> const fixedGainIk = withIk(fixedGain);
  static std::vector<Tunable<C>> const inverseDynamicsIk = withIk(inverseDynamics);
  static std::vector<Tunable<C>> const fixedGainFilteredIk = withIk(fixedGainFiltered);
  static std::vector<Tunable<C>> const inverseDynamicsFilteredIk = withIk(inverseDynamicsFiltered);
  if (law == JointFeedbackLaw::FixedGain) {
    if (ik) {
      return filtered ? fixedGainFilteredIk : fixedGainIk;
    }
    return filtered ? fixedGainFiltered : fixedGain;
  }
  if (ik) {
    return filtered ? inverseDynamicsFilteredIk : inverseDynamicsIk;
  }
  return filtered ? inverseDynamicsFiltered : inverseDynamics;
}

std::vector<Tunable<JointSpaceControllerConfig>> const& JointSpaceTunables(
    JointSpaceControllerConfig const& config) {
  return JointSpaceTunables(
      config.feedbackLaw,
      config.filter.maxVelocity.size() != 0,
      config.ik.has_value() && !config.ik->ik.tasks.empty());
}

} // namespace

#ifndef SUPERDEX_CONTROL_EXTENSION_CONTROLLERS
std::span<detail::ExtensionController const> detail::ExtensionControllers() {
  return {};
}
#endif

std::string SerializeControllerSpec(ControllerSpec const& spec) {
  ControllerBaseConfig const& base = BaseOf(spec);
  Json json = {
      {"armature", Numbers(spec.armature)},
      {"effort_limits", Numbers(spec.limits.effort)},
      {"velocity_limits", Numbers(spec.limits.velocity)},
      {"effort_limit_scale", base.effortLimitScale},
      {"hold_stiffness", Numbers(base.holdStiffness)},
      {"hold_damping", Numbers(base.holdDamping)}};
  if (!spec.collisionGeometry.empty()) {
    json["collision_geometry"] = spec.collisionGeometry;
  }
  if (spec.limits.positionLower.size() != 0) {
    json["position_lower"] = Numbers(spec.limits.positionLower);
    json["position_upper"] = Numbers(spec.limits.positionUpper);
  }
  if (VelocityEnvelope const& envelope = spec.limits.velocityEnvelope; !envelope.Empty()) {
    json["velocity_envelope"] = {
        {"position_lower", Numbers(envelope.positionLower)},
        {"position_upper", Numbers(envelope.positionUpper)},
        {"gain", Numbers(envelope.gain)},
        {"offset", Numbers(envelope.offset)}};
  }
  if (auto const* osc = std::get_if<OscQpControllerConfig>(&spec.controller)) {
    json["osc_qp"] = WriteOscQp(*osc);
    WriteQpSettings(osc->qp, json["osc_qp"]);
  } else if (auto const* jsc = std::get_if<JointSpaceControllerConfig>(&spec.controller)) {
    json["jsc"] = WriteJointSpace(*jsc);
  } else {
    auto const& extension = std::get<ExtensionControllerConfig>(spec.controller);
    json[extension.section] = Json::parse(extension.json);
  }
  return json.dump(2);
}

std::vector<TunableValue> TunableValues(ControllerSpec const& spec) {
  std::vector<TunableValue> values;
  std::visit(
      [&values](auto const& config) {
        using Config = std::decay_t<decltype(config)>;
        if constexpr (std::is_same_v<Config, OscQpControllerConfig>) {
          for (auto const& tunable : OscQpTunables()) {
            values.push_back({std::string(tunable.path), tunable.get(config)});
          }
        } else if constexpr (std::is_same_v<Config, JointSpaceControllerConfig>) {
          for (auto const& tunable : JointSpaceTunables(config)) {
            values.push_back({std::string(tunable.path), tunable.get(config)});
          }
        }
      },
      spec.controller);
  return values;
}

bool SetTunableValue(ControllerSpec& spec, std::string_view path, Eigen::VectorXd const& value) {
  Eigen::Index const joints = spec.armature.size();
  auto set = [&](auto& config, auto const& tunables) {
    for (auto const& tunable : tunables) {
      if (tunable.path == path) {
        if (value.size() != (tunable.size == 0 ? joints : tunable.size)) {
          return false;
        }
        tunable.set(config, value);
        return true;
      }
    }
    return false;
  };
  if (auto* osc = std::get_if<OscQpControllerConfig>(&spec.controller)) {
    return set(*osc, OscQpTunables());
  }
  if (auto* jsc = std::get_if<JointSpaceControllerConfig>(&spec.controller)) {
    return set(*jsc, JointSpaceTunables(*jsc));
  }
  return false;
}

std::optional<std::string>
MergeControllerSpec(std::string_view json, std::string_view overrides, std::string& error) {
  try {
    Json spec = Json::parse(json);
    if (!overrides.empty()) {
      Json const patch = Json::parse(overrides);
      if (!patch.is_object()) {
        error = "controller spec overrides must be a JSON object";
        return std::nullopt;
      }
      spec.merge_patch(patch);
    }
    return spec.dump(2);
  } catch (Json::exception const& exception) {
    error = std::string("controller spec is not valid JSON: ") + exception.what();
  }
  return std::nullopt;
}

std::optional<ControllerSpec>
ParseControllerSpec(std::string_view json, int controlledJoints, std::string& error) {
  if (controlledJoints <= 0) {
    error = "controller spec needs at least one controlled joint";
    return std::nullopt;
  }
  try {
    return ReadSpec(Json::parse(json), controlledJoints);
  } catch (SpecError const& exception) {
    error = std::string("controller spec: ") + exception.what();
  } catch (Json::exception const& exception) {
    error = std::string("controller spec is not valid JSON: ") + exception.what();
  }
  return std::nullopt;
}

void ApplyControllerSpec(ControllerSpec const& spec, RobotModelConfig& config) {
  if (spec.armature.size() > 0) {
    config.armature = spec.armature;
  }
  if (spec.limits.positionLower.size() > 0) {
    config.limitOverrides.positionLower = spec.limits.positionLower;
  }
  if (spec.limits.positionUpper.size() > 0) {
    config.limitOverrides.positionUpper = spec.limits.positionUpper;
  }
  if (spec.limits.velocity.size() > 0) {
    config.limitOverrides.velocity = spec.limits.velocity;
  }
  if (spec.limits.effort.size() > 0) {
    config.limitOverrides.effort = spec.limits.effort;
  }
  if (spec.limits.velocityEnvelope.positionLower.size() > 0 ||
      spec.limits.velocityEnvelope.positionUpper.size() > 0 ||
      spec.limits.velocityEnvelope.gain.size() > 0 ||
      spec.limits.velocityEnvelope.offset.size() > 0) {
    config.limitOverrides.velocityEnvelope = spec.limits.velocityEnvelope;
  }
}

} // namespace superdex::control
