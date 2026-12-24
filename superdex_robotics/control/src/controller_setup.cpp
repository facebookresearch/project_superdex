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

#include <superdex/control/controller_setup.h>

#include <superdex/control/joint_space_controller.h>
#include <superdex/control/osc_qp_controller.h>

#include "extension_controllers.h"
#include "json_fields.h"

#include <array>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <utility>
#include <variant>

namespace superdex::control {
namespace {

using detail::Fields;
using detail::Json;
using detail::SpecError;

constexpr std::array<std::pair<GravityCompensation, std::string_view>, 3> kGravityNames{{
    {GravityCompensation::Full, "full"},
    {GravityCompensation::None, "none"},
    {GravityCompensation::ExcludeActuatorModel, "exclude_actuator_model"},
}};
constexpr std::array<std::pair<FaultPolicy, std::string_view>, 3> kFaultPolicyNames{{
    {FaultPolicy::ReturnError, "return_error"},
    {FaultPolicy::HoldPosition, "hold_position"},
    {FaultPolicy::Brake, "brake"},
}};

template <typename Enum, size_t Count>
std::string_view NameOf(
    Enum value,
    std::array<std::pair<Enum, std::string_view>, Count> const& names) {
  for (auto const& [candidate, name] : names) {
    if (candidate == value) {
      return name;
    }
  }
  return {};
}

template <typename Enum, size_t Count>
Enum ValueOf(
    std::string const& name,
    std::array<std::pair<Enum, std::string_view>, Count> const& names,
    std::string_view key) {
  for (auto const& [value, candidate] : names) {
    if (candidate == name) {
      return value;
    }
  }
  throw SpecError("unknown " + std::string(key) + " '" + name + "'");
}

Json Numbers(Eigen::Ref<Eigen::VectorXd const> values) {
  return Json(std::vector<double>(values.begin(), values.end()));
}

/* A 3x3 matrix as nine numbers in row-major order. */
Json RowMajor(Eigen::Matrix3d const& matrix) {
  Eigen::Matrix<double, 9, 1> values;
  for (int row = 0; row < 3; ++row) {
    values.segment<3>(3 * row) = matrix.row(row).transpose();
  }
  return Numbers(values);
}

Eigen::Matrix3d ReadRowMajor(Fields& fields, std::string_view key) {
  Eigen::VectorXd const values = fields.Fixed(key, 9);
  Eigen::Matrix3d matrix;
  for (int row = 0; row < 3; ++row) {
    matrix.row(row) = values.segment<3>(3 * row).transpose();
  }
  return matrix;
}

/* Load inertia as [ixx, iyy, izz, ixy, ixz, iyz], as in the host configurations. */
Json Inertia(Eigen::Matrix3d const& inertia) {
  Vector6d values;
  values << inertia(0, 0), inertia(1, 1), inertia(2, 2), inertia(0, 1), inertia(0, 2),
      inertia(1, 2);
  return Numbers(values);
}

Eigen::Matrix3d ReadInertia(Fields& fields, std::string_view key) {
  Eigen::VectorXd const i = fields.Fixed(key, 6);
  Eigen::Matrix3d inertia;
  inertia << i[0], i[3], i[4], i[3], i[1], i[5], i[4], i[5], i[2];
  return inertia;
}

Json WriteBinding(ControllerBinding const& binding) {
  RobotModelConfig const& model = binding.model;
  Json frames = Json::array();
  for (FrameConfig const& frame : model.frames) {
    frames.push_back(
        {{"name", frame.name},
         {"parent", frame.parentFrame},
         {"translation", Numbers(frame.placement.translation())},
         {"rotation", RowMajor(frame.placement.rotation())}});
  }
  Json json = {
      {"urdf", model.urdf},
      {"controlled_joints", model.controlledJoints},
      {"passive_joints", model.passiveJoints},
      {"frames", frames},
      {"gravity_compensation", NameOf(model.gravityCompensation, kGravityNames)},
      {"task_frames", binding.taskFrames},
      {"fault_policy", NameOf(binding.faultPolicy, kFaultPolicyNames)},
      {"control_period", binding.controlPeriod},
      {"log_capacity", binding.logCapacity},
      {"qp_capture_capacity", binding.qpCaptureCapacity}};
  if (!binding.taskFilterFrames.empty()) {
    Json filterFrames = Json::array();
    for (Eigen::Matrix3d const& rotation : binding.taskFilterFrames) {
      filterFrames.push_back({{"rotation", RowMajor(rotation)}});
    }
    json["task_filter_frames"] = filterFrames;
  }
  if (binding.collisionGeometry) {
    json["collision_geometry"] =
        Json::parse(SerializeCollisionGeometry(*binding.collisionGeometry));
  }
  if (model.description) {
    json["description"] = Json::parse(SerializeRobotDescription(*model.description));
  }
  if (model.armature.size() > 0) {
    json["armature"] = Numbers(model.armature);
  }
  if (!model.couplings.empty()) {
    Json couplings = Json::array();
    for (JointCoupling const& c : model.couplings) {
      couplings.push_back(
          {{"first", c.first},
           {"second", c.second},
           {"intercept", c.intercept},
           {"slope", c.slope},
           {"margin", c.margin},
           {"influence", c.influence},
           {"max_approach_speed", c.maxApproachSpeed}});
    }
    json["couplings"] = couplings;
  }
  if (model.limitOverrides.positionLower.size() > 0 ||
      model.limitOverrides.positionUpper.size() > 0 || model.limitOverrides.velocity.size() > 0 ||
      model.limitOverrides.effort.size() > 0 || !model.limitOverrides.velocityEnvelope.Empty()) {
    Json lim = Json::object();
    if (model.limitOverrides.positionLower.size() > 0) {
      lim["position_lower"] = Numbers(model.limitOverrides.positionLower);
    }
    if (model.limitOverrides.positionUpper.size() > 0) {
      lim["position_upper"] = Numbers(model.limitOverrides.positionUpper);
    }
    if (model.limitOverrides.velocity.size() > 0) {
      lim["velocity"] = Numbers(model.limitOverrides.velocity);
    }
    if (model.limitOverrides.effort.size() > 0) {
      lim["effort"] = Numbers(model.limitOverrides.effort);
    }
    if (!model.limitOverrides.velocityEnvelope.Empty()) {
      VelocityEnvelope const& e = model.limitOverrides.velocityEnvelope;
      lim["velocity_envelope"] = {
          {"position_lower", Numbers(e.positionLower)},
          {"position_upper", Numbers(e.positionUpper)},
          {"gain", Numbers(e.gain)},
          {"offset", Numbers(e.offset)}};
    }
    json["limit_overrides"] = lim;
  }
  if (!model.actuator.urdf.empty() || model.actuator.description) {
    Json actuator = Json::object();
    if (!model.actuator.urdf.empty()) {
      actuator["urdf"] = model.actuator.urdf;
    }
    if (model.actuator.description) {
      actuator["description"] = Json::parse(SerializeRobotDescription(*model.actuator.description));
    }
    if (model.actuator.load) {
      LumpedLoad const& load = *model.actuator.load;
      actuator["load"] = {
          {"frame", load.frame},
          {"mass", load.mass},
          {"center_of_mass", Numbers(load.centerOfMass)},
          {"inertia", Inertia(load.inertia)}};
    }
    json["actuator"] = actuator;
  }
  return json;
}

ControllerBinding ReadBinding(Fields binding, Json const& document) {
  ControllerBinding result;
  RobotModelConfig& model = result.model;
  model.urdf = binding.Has("urdf") ? binding.String("urdf") : std::string{};
  if (binding.Has("description")) {
    std::string descErr;
    auto parsed = ParseRobotDescriptionJson(binding.Raw("description").dump(), descErr);
    if (!parsed) {
      throw SpecError("binding.description: " + descErr);
    }
    model.description = std::move(*parsed);
  }
  if (binding.Has("armature")) {
    model.armature = binding.Vector("armature");
  }
  if (binding.Has("couplings")) {
    for (Fields c : binding.Objects("couplings")) {
      model.couplings.push_back(
          JointCoupling{
              .first = static_cast<int32_t>(c.Integer("first")),
              .second = static_cast<int32_t>(c.Integer("second")),
              .intercept = c.Number("intercept"),
              .slope = c.Number("slope"),
              .margin = c.Number("margin"),
              .influence = c.Number("influence"),
              .maxApproachSpeed = c.Number("max_approach_speed")});
      c.Finish();
    }
  }
  if (binding.Has("limit_overrides")) {
    Fields lim = binding.Object("limit_overrides");
    if (lim.Has("position_lower")) {
      model.limitOverrides.positionLower = lim.Vector("position_lower");
    }
    if (lim.Has("position_upper")) {
      model.limitOverrides.positionUpper = lim.Vector("position_upper");
    }
    if (lim.Has("velocity")) {
      model.limitOverrides.velocity = lim.Vector("velocity");
    }
    if (lim.Has("effort")) {
      model.limitOverrides.effort = lim.Vector("effort");
    }
    if (lim.Has("velocity_envelope")) {
      Fields e = lim.Object("velocity_envelope");
      model.limitOverrides.velocityEnvelope.positionLower = e.Vector("position_lower");
      model.limitOverrides.velocityEnvelope.positionUpper = e.Vector("position_upper");
      model.limitOverrides.velocityEnvelope.gain = e.Vector("gain");
      model.limitOverrides.velocityEnvelope.offset = e.Vector("offset");
      e.Finish();
    }
    lim.Finish();
  }
  model.controlledJoints = binding.Strings("controlled_joints");
  model.passiveJoints = binding.Strings("passive_joints");
  for (Fields frame : binding.Objects("frames")) {
    model.frames.push_back(
        {frame.String("name"),
         frame.String("parent"),
         pinocchio::SE3(
             ReadRowMajor(frame, "rotation"), Eigen::Vector3d(frame.Fixed("translation", 3)))});
    frame.Finish();
  }
  model.gravityCompensation =
      ValueOf(binding.String("gravity_compensation"), kGravityNames, "gravity_compensation");
  if (binding.Has("actuator")) {
    Fields actuator = binding.Object("actuator");
    if (actuator.Has("urdf")) {
      model.actuator.urdf = actuator.String("urdf");
    }
    if (actuator.Has("description")) {
      std::string descErr;
      auto parsed = ParseRobotDescriptionJson(actuator.Raw("description").dump(), descErr);
      if (!parsed) {
        throw SpecError("binding.actuator.description: " + descErr);
      }
      model.actuator.description = std::move(*parsed);
    }
    if (actuator.Has("load")) {
      Fields load = actuator.Object("load");
      model.actuator.load = LumpedLoad{
          .frame = load.String("frame"),
          .mass = load.Number("mass"),
          .centerOfMass = Eigen::Vector3d(load.Fixed("center_of_mass", 3)),
          .inertia = ReadInertia(load, "inertia")};
      load.Finish();
    }
    actuator.Finish();
  }
  // Setups logged before multi-task bindings name one "task_frame".
  result.taskFrames = binding.Has("task_frame")
      ? std::vector<std::string>{binding.String("task_frame")}
      : binding.Strings("task_frames");
  if (binding.Has("task_filter_frames")) {
    for (Fields frame : binding.Objects("task_filter_frames")) {
      result.taskFilterFrames.push_back(ReadRowMajor(frame, "rotation"));
      frame.Finish();
    }
  }
  if (binding.Has("collision_geometry")) {
    (void)binding.Object("collision_geometry");
    std::string geometryError;
    result.collisionGeometry =
        ParseCollisionGeometry(document.at("collision_geometry").dump(), geometryError);
    if (!result.collisionGeometry) {
      throw SpecError("binding." + geometryError);
    }
  }
  result.faultPolicy = ValueOf(binding.String("fault_policy"), kFaultPolicyNames, "fault_policy");
  result.controlPeriod = binding.Number("control_period");
  result.logCapacity = static_cast<size_t>(binding.NonnegativeInteger("log_capacity"));
  result.qpCaptureCapacity = static_cast<size_t>(binding.NonnegativeInteger("qp_capture_capacity"));
  binding.Finish();
  return result;
}

std::unique_ptr<ControllerBase> CreateExtensionController(
    ExtensionControllerConfig const& config,
    ControllerBinding const& binding,
    std::shared_ptr<RobotModel const> model,
    std::string& error) {
  if (binding.taskFrames.size() != 1) {
    error = "the " + config.section + " controller needs one task frame";
    return nullptr;
  }
  try {
    Json const contents = Json::parse(config.json);
    for (detail::ExtensionController const& extension : detail::ExtensionControllers()) {
      if (extension.section == config.section) {
        return extension.create(
            std::move(model),
            config.base,
            binding.taskFrames.front(),
            Fields(contents, config.section),
            error);
      }
    }
    error = "this build has no controller for a " + config.section + " spec";
  } catch (SpecError const& exception) {
    error = exception.what();
  } catch (Json::exception const& exception) {
    error = config.section + " is not valid JSON: " + exception.what();
  }
  return nullptr;
}

} // namespace

std::shared_ptr<RobotModel const> CreateRobotModel(
    ControllerSetup const& setup,
    std::string& error) {
  RobotModelConfig modelConfig = setup.binding.model;
  ApplyControllerSpec(setup.spec, modelConfig);
  return RobotModel::Create(modelConfig, error);
}

std::unique_ptr<ControllerBase> CreateController(ControllerSetup const& setup, std::string& error) {
  std::shared_ptr<RobotModel const> model = CreateRobotModel(setup, error);
  return model == nullptr ? nullptr : CreateController(setup, std::move(model), error);
}

std::unique_ptr<ControllerBase> CreateController(
    ControllerSetup const& setup,
    std::shared_ptr<RobotModel const> model,
    std::string& error) {
  if (model == nullptr) {
    error = "CreateController needs a robot model";
    return nullptr;
  }
  ControllerBinding const& binding = setup.binding;
  if (!binding.taskFilterFrames.empty() &&
      binding.taskFilterFrames.size() != binding.taskFrames.size()) {
    error = "the binding needs one task filter frame per task frame, or none";
    return nullptr;
  }
  auto bind = [&binding](ControllerBaseConfig& base) {
    base.faultPolicy = binding.faultPolicy;
    base.logCapacity = binding.logCapacity;
  };
  if (auto const* spec = std::get_if<OscQpControllerConfig>(&setup.spec.controller)) {
    OscQpControllerConfig config = *spec;
    bind(config.base);
    if (binding.taskFrames.size() != config.tasks.size()) {
      error = "the OSC needs one task frame";
      return nullptr;
    }
    config.tasks.at(0).frame = binding.taskFrames.at(0);
    if (!binding.taskFilterFrames.empty()) {
      config.tasks.at(0).filterFrame = binding.taskFilterFrames.at(0);
    }
    config.qp.controlPeriod = binding.controlPeriod;
    config.qp.captureCapacity = binding.qpCaptureCapacity;
    return OscQpController::Create(std::move(model), config, error);
  }
  if (auto const* spec = std::get_if<ExtensionControllerConfig>(&setup.spec.controller)) {
    ExtensionControllerConfig config = *spec;
    bind(config.base);
    return CreateExtensionController(config, binding, std::move(model), error);
  }
  JointSpaceControllerConfig config = std::get<JointSpaceControllerConfig>(setup.spec.controller);
  bind(config.base);
  if (config.ik) {
    BindIkTasks(*config.ik, binding.taskFrames);
    config.ik->targetFilterFrames = binding.taskFilterFrames;
    if (config.ik->ik.collision.mode != DiffIkCollisionMode::Off) {
      if (!binding.collisionGeometry) {
        error = "the spec's IK keeps bodies apart but the binding has no collision geometry";
        return nullptr;
      }
      config.ik->ik.collision.geometry = *binding.collisionGeometry;
    }
  }
  if (config.qp) {
    config.qp->controlPeriod = binding.controlPeriod;
    config.qp->captureCapacity = binding.qpCaptureCapacity;
  }
  return JointSpaceController::Create(std::move(model), config, error);
}

std::optional<CollisionGeometry> LoadSpecCollisionGeometry(
    ControllerSpec const& spec,
    std::string const& specPath,
    std::string& error) {
  error.clear();
  if (spec.collisionGeometry.empty()) {
    return std::nullopt;
  }
  std::filesystem::path const path =
      std::filesystem::path(specPath).parent_path() / spec.collisionGeometry;
  std::ifstream file(path);
  if (!file) {
    error = "could not read the collision geometry " + path.string();
    return std::nullopt;
  }
  std::ostringstream text;
  text << file.rdbuf();
  return ParseCollisionGeometry(text.str(), error);
}

std::string SerializeControllerSetup(ControllerSetup const& setup) {
  Json const json = {
      {"spec", Json::parse(SerializeControllerSpec(setup.spec))},
      {"binding", WriteBinding(setup.binding)}};
  return json.dump(2);
}

std::optional<ControllerSetup> ParseControllerSetup(std::string_view json, std::string& error) {
  try {
    Json const document = Json::parse(json);
    Fields fields(document, "");
    Fields binding = fields.Object("binding");
    ControllerSetup setup;
    setup.binding = ReadBinding(binding, document.at("binding"));
    fields.Object("spec"); // Marks the key as read; the spec parser checks its contents.
    fields.Finish();
    std::optional<ControllerSpec> spec = ParseControllerSpec(
        document.at("spec").dump(),
        static_cast<int>(setup.binding.model.controlledJoints.size()),
        error);
    if (!spec) {
      return std::nullopt;
    }
    setup.spec = *std::move(spec);
    return setup;
  } catch (SpecError const& exception) {
    error = std::string("controller setup: ") + exception.what();
  } catch (Json::exception const& exception) {
    error = std::string("controller setup is not valid JSON: ") + exception.what();
  }
  return std::nullopt;
}

} // namespace superdex::control
