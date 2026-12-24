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

#include "robot_setup.h"

#include <superdex_lab/controllers/lab_joint_actuators.h>

#include <superdex_lab/controllers/lab_joint_pd.h>

#include <superdex/control/controller_setup.h>
#include <superdex_robotics/controllers/controller_basic_jsc_pd.h>
#include <superdex_robotics/controllers/controller_osc_v3.h>
#include <superdex_robotics/utils/file_utils.h>

#include <mochi_core/utils/json_utils.h>
#include <mochi_core/utils/log.h>
#include <mochi_core/utils/reflection.h>

#include <picojson/picojson.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <map>
#include <optional>
#include <random>
#include <sstream>
#include <string_view>
#include <system_error>
#include <tuple>
#include <type_traits>
#include <variant>
#include <vector>

namespace superdex::lab {

using namespace superdex::robotics;

namespace {

namespace fs = std::filesystem;

// The lab controllers (superdex_lab/controllers) the entries name; the runtime names them
// by type only.
constexpr char const* kLabJointPd = "LAB_JOINT_PD";
constexpr char const* kLabJointActuators = "LAB_JOINT_ACTUATORS";
constexpr char const* kLabSharedIkArm = "LAB_SHARED_IK_ARM";

bool Refuse(std::string& error, std::string message) {
  error = std::move(message);
  return false;
}

/* A joint_pd.json spec: per joint, the PD gains, effort limit and armature. */
struct JointPdSpec {
  std::string description;
  std::vector<std::string> joints;
  std::vector<double> stiffness;
  std::vector<double> damping;
  std::vector<double> effortLimits;
  std::vector<double> armature;

  MOCHI_STRUCT_BEGIN(superdex::lab::JointPdSpec)
  MOCHI_FIELD(description)
  MOCHI_FIELD(joints)
  MOCHI_FIELD(stiffness)
  MOCHI_FIELD(damping)
  MOCHI_FIELD_NAME(effortLimits, "effort_limits")
  MOCHI_FIELD(armature)
  MOCHI_STRUCT_END()
};

bool ReadJointPd(std::string const& path, JointPdSpec& spec, std::string& error) {
  mochi::Error readError;
  picojson::value const root = mochi::ParseJsonFromFile(path, readError);
  if (!readError.IsOK() || !root.is<picojson::object>()) {
    return Refuse(
        error, path + ": " + (readError.IsOK() ? "not a JSON object" : readError.GetDescription()));
  }
  int issues = 0;
  try {
    std::vector<SReflect::IssueReport> reports;
    SReflect::FromJsonString(spec, root.serialize(), SReflect::DeserializeFlags::Default, &reports);
    issues += static_cast<int>(reports.size());
  } catch (std::exception const& e) {
    return Refuse(error, path + ": a value does not fit its field: " + e.what());
  }
  std::size_t const n = spec.joints.size();
  if (issues > 0 || spec.stiffness.size() != n || spec.damping.size() != n ||
      spec.effortLimits.size() != n || spec.armature.size() != n) {
    return Refuse(error, path + ": give one gain, limit and armature per joint");
  }
  return true;
}

/* The first DOF of each joint of `prefab` with DOFs, by name, and its DOF count; for joint
   controllers' per-DOF gains, which LoadBotScene creates the controllers with. */
bool JointDofs(
    BotPrefab const& prefab,
    std::map<std::string, std::pair<int, int>>& dofs,
    std::string& error) {
  int offset = 0;
  for (int const j : prefab._dofIndices) {
    BotJointPrefab const& joint = prefab.joints[j];
    int size = 0;
    switch (joint.type) {
      case ArticulatedJointType::Revolute:
      case ArticulatedJointType::Prismatic:
        size = 1;
        break;
      case ArticulatedJointType::Spherical:
        size = 3;
        break;
      case ArticulatedJointType::Invalid:
      case ArticulatedJointType::Hard:
      case ArticulatedJointType::Free:
      case ArticulatedJointType::Cycle:
        break;
    }
    if (size == 0) {
      return Refuse(
          error,
          "joint " + std::string{joint.name.c_str()} +
              " has DOFs of a kind registry controllers do not map");
    }
    dofs[std::string{joint.name.c_str()}] = {offset, size};
    offset += size;
  }
  if (offset != prefab._numDofs) {
    return Refuse(error, "the bot's DOFs do not add up to its joints'");
  }
  return true;
}

template <typename T>
std::string ToJson(T const& value) {
  return std::string{SReflect::ToJsonString(value, false).c_str()};
}

template <typename T>
picojson::value JsonArray(T const& values) {
  picojson::array array;
  for (auto const& value : values) {
    if constexpr (std::is_arithmetic_v<std::decay_t<decltype(value)>>) {
      array.emplace_back(static_cast<double>(value));
    } else {
      array.emplace_back(value);
    }
  }
  return picojson::value{array};
}

/* LAB_JOINT_PD's params: BASIC_JSC_PD's gains. */
std::string LabJointPdParamsJson(ControllerBasicJscPdParams const& params) {
  picojson::object json;
  json["Kp"] = JsonArray(params.Kp);
  json["Kd"] = JsonArray(params.Kd);
  json["saturation"] = JsonArray(params.saturation);
  json["deadband"] = JsonArray(params.deadband);
  return picojson::value{json}.serialize();
}

/* LAB_JOINT_PD's init args: its joints, and the closure postures over their DOFs when given. */
std::string LabJointPdArgs(
    std::vector<std::string> const& joints,
    std::vector<double> const& open = {},
    std::vector<double> const& closed = {}) {
  picojson::object args;
  args["joints"] = JsonArray(joints);
  if (!open.empty()) {
    picojson::object closure;
    closure["open"] = JsonArray(open);
    closure["closed"] = JsonArray(closed);
    args["closure"] = picojson::value{closure};
  }
  return picojson::value{args}.serialize();
}

/* The joints' friction cleared and armature set on `prefab`, as the joint PD on `joints` from
   `specPath` needs them, so the solver's implicit damping is the spec's alone. */
bool JointPdPrefab(
    std::string const& specPath,
    std::vector<std::string> const& joints,
    BotPrefab& prefab,
    std::string& error) {
  JointPdSpec spec;
  if (!ReadJointPd(specPath, spec, error)) {
    return false;
  }
  for (std::size_t i = 0; i < spec.joints.size(); ++i) {
    for (BotJointPrefab& joint : prefab.joints) {
      if (joint.name.c_str() == spec.joints[i] &&
          std::find(joints.begin(), joints.end(), spec.joints[i]) != joints.end()) {
        joint.friction = {};
        joint.inertia = static_cast<real>(spec.armature[i]);
      }
    }
  }
  return true;
}

/* The joint PD on `joints` from `specPath`: a LAB_JOINT_PD (its damping implicit), in closure
   mode over a gripper's width command `width` when given. It drives every joint of `prefab` outside
   `armJoints`, the others with zero gains (and zero closure postures), so they stay passive. */
bool JointPd(
    std::string const& name,
    std::string const& specPath,
    std::vector<std::string> const& joints,
    std::vector<std::string> const& armJoints,
    std::optional<WidthCommand> const& width,
    BotPrefab const& prefab,
    ControllerEntry& entry,
    std::string& error) {
  JointPdSpec spec;
  if (!ReadJointPd(specPath, spec, error)) {
    return false;
  }
  if (spec.joints != joints) {
    return Refuse(error, specPath + " lists other joints than the " + name + " commands");
  }
  std::map<std::string, std::pair<int, int>> dofs;
  if (!JointDofs(prefab, dofs, error)) {
    return false;
  }
  ControllerBasicJscPdParams params;
  for (DynamicArray<real>* gains : {&params.Kp, &params.Kd, &params.saturation, &params.deadband}) {
    gains->resize(prefab._numDofs);
    std::fill(gains->begin(), gains->end(), 0_r);
  }
  for (std::size_t i = 0; i < joints.size(); ++i) {
    auto const [first, size] = dofs.at(joints[i]);
    for (int d = first; d < first + size; ++d) {
      params.Kp[d] = static_cast<real>(spec.stiffness[i]);
      params.Kd[d] = static_cast<real>(spec.damping[i]);
      params.saturation[d] = static_cast<real>(spec.effortLimits[i]);
    }
  }
  // The driven joints in DOF order, which LAB_JOINT_PD's closure postures follow.
  std::vector<std::pair<int, std::string>> driven;
  for (auto const& [joint, range] : dofs) {
    if (std::find(armJoints.begin(), armJoints.end(), joint) == armJoints.end()) {
      driven.emplace_back(range.first, joint);
    }
  }
  std::sort(driven.begin(), driven.end());
  std::vector<std::string> drivenJoints;
  std::vector<double> open;
  std::vector<double> closed;
  for (auto const& [first, joint] : driven) {
    drivenJoints.push_back(joint);
    if (!width) {
      continue;
    }
    auto const actuated = std::find(width->actuated.begin(), width->actuated.end(), joint);
    std::size_t const k = actuated - width->actuated.begin();
    for (int d = 0; d < dofs.at(joint).second; ++d) {
      open.push_back(actuated != width->actuated.end() ? width->open[k] : 0.0);
      closed.push_back(actuated != width->actuated.end() ? width->closedTarget[k] : 0.0);
    }
  }
  entry.type = DynamicString{kLabJointPd};
  entry.name = DynamicString{name.c_str()};
  entry.params = DynamicString{LabJointPdParamsJson(params).c_str()};
  entry.initArgs = DynamicString{LabJointPdArgs(drivenJoints, open, closed).c_str()};
  return true;
}

/* A zero-gain LAB_JOINT_PD, "passive", on `prefab`'s joints outside `taken`, so they stay passive
   while every DOF has one controller; `entry` keeps no name when there are none. */
bool PassiveJointPd(
    std::vector<std::string> const& taken,
    BotPrefab const& prefab,
    ControllerEntry& entry,
    std::string& error) {
  std::map<std::string, std::pair<int, int>> dofs;
  if (!JointDofs(prefab, dofs, error)) {
    return false;
  }
  std::vector<std::pair<int, std::string>> passive;
  for (auto const& [joint, range] : dofs) {
    if (std::find(taken.begin(), taken.end(), joint) == taken.end()) {
      passive.emplace_back(range.first, joint);
    }
  }
  if (passive.empty()) {
    return true;
  }
  std::sort(passive.begin(), passive.end());
  std::vector<std::string> joints;
  for (auto const& [first, joint] : passive) {
    joints.push_back(joint);
  }
  ControllerBasicJscPdParams params;
  for (DynamicArray<real>* gains : {&params.Kp, &params.Kd, &params.saturation, &params.deadband}) {
    gains->resize(prefab._numDofs);
    std::fill(gains->begin(), gains->end(), 0_r);
  }
  entry.type = DynamicString{kLabJointPd};
  entry.name = DynamicString{"passive"};
  entry.params = DynamicString{LabJointPdParamsJson(params).c_str()};
  entry.initArgs = DynamicString{LabJointPdArgs(joints).c_str()};
  return true;
}

/* A LAB_JOINT_PD on `joints` with the BASIC_JSC_PD params file at `specPath`, whose gains are given
   for every DOF of the bot (a station's file) or for `joints` alone, as BASIC_JSC_PD maps them. */
bool BasicJscPd(
    std::string const& name,
    std::string const& specPath,
    std::vector<std::string> const& joints,
    BotPrefab const& prefab,
    ControllerEntry& entry,
    std::string& error) {
  superdex::Error status;
  ControllerBasicJscPdParams params = ControllerBasicJscPdParams::LoadFromFile(specPath, status);
  if (!status.IsOK()) {
    return Refuse(error, "cannot load " + specPath + ": " + status.GetDescription());
  }
  std::map<std::string, std::pair<int, int>> dofs;
  if (!JointDofs(prefab, dofs, error)) {
    return false;
  }
  std::vector<int> owned;
  for (std::string const& joint : joints) {
    auto const [first, size] = dofs.at(joint);
    for (int d = first; d < first + size; ++d) {
      owned.push_back(d);
    }
  }
  for (DynamicArray<real>* gains : {&params.Kp, &params.Kd, &params.saturation, &params.deadband}) {
    if (static_cast<int>(gains->size()) == prefab._numDofs) {
      continue;
    }
    if (gains->size() != owned.size()) {
      return Refuse(
          error,
          specPath + " gives " + std::to_string(gains->size()) + " gains; expected " +
              std::to_string(prefab._numDofs) + " (every DOF) or " + std::to_string(owned.size()) +
              " (the " + name + ")");
    }
    DynamicArray<real> all;
    all.resize(prefab._numDofs);
    std::fill(all.begin(), all.end(), 0_r);
    for (std::size_t i = 0; i < owned.size(); ++i) {
      all[owned[i]] = (*gains)[i];
    }
    *gains = std::move(all);
  }
  entry.type = DynamicString{kLabJointPd};
  entry.name = DynamicString{name.c_str()};
  entry.params = DynamicString{LabJointPdParamsJson(params).c_str()};
  entry.initArgs = DynamicString{LabJointPdArgs(joints).c_str()};
  return true;
}

uint64_t Fnv1a(std::string const& text) {
  uint64_t hash = 14695981039346656037ULL;
  for (unsigned char const c : text) {
    hash = (hash ^ c) * 1099511628211ULL;
  }
  return hash;
}

/* Writes `text` to `path`, which names the text's hash, unless the file there holds it already. A
   file only ever appears there whole (written to a private temporary file, then linked or renamed
   into place). An existing file is never replaced: on Windows a rename cannot replace a file
   another env has open, and an env opening the file while it is replaced can fail. So a file with
   other bytes (cut short, or an older build's) is refused, naming the file to delete. */
bool WriteOnce(fs::path const& path, std::string const& text, std::string& error) {
  auto const holds = [&path, &text] {
    std::ifstream in{path, std::ios::binary};
    return in && std::string{std::istreambuf_iterator<char>{in}, {}} == text;
  };
  auto const present = [&path] {
    std::error_code unknown;
    return fs::exists(path, unknown);
  };
  if (present()) {
    return holds() || Refuse(error, path.string() + " does not hold the model it names: delete it");
  }
  std::error_code status;
  fs::create_directories(path.parent_path(), status);
  fs::path const temporary =
      path.parent_path() / (".tmp" + std::to_string(std::random_device{}()) + ".urdf");
  {
    // Binary: Windows text mode would write CRLF.
    std::ofstream out{temporary, std::ios::binary};
    out << text;
    out.close();
    if (!out) {
      fs::remove(temporary, status);
      return Refuse(error, "cannot write " + temporary.string());
    }
  }
  // A hard link puts the file in place only where none is yet; a file system without hard links
  // gets a rename.
  fs::create_hard_link(temporary, path, status);
  if (status && !present()) {
    fs::rename(temporary, path, status);
  }
  fs::remove(temporary, status);
  return holds() || Refuse(error, "cannot write " + path.string());
}

/* The URDF the arm's model-based controller loads (see SetUpRegistryControllers). */
bool ControllerModel(
    RobotRoles const& robot,
    BotPrefab const& prefab,
    std::string& path,
    std::string& error) {
  std::string const& model = robot.controllerModel;
  if (fs::path{model}.extension() == ".urdf") {
    path = model;
    MOCHI_LOG("TaskEnv: controller model %s (the registry robot's URDF)", path.c_str());
    return true;
  }
  superdex::Error status;
  BotPrefab loaded;
  if (!model.empty()) {
    loaded = LoadBotPrefabFromFile(model, status);
  }
  std::string const urdf =
      BoundedUrdf(std::string{SaveToUrdfString(model.empty() ? prefab : loaded, status).c_str()});
  if (!status.IsOK()) {
    return Refuse(
        error, "cannot export the controller model: " + std::string{status.GetDescription()});
  }
  char hash[17];
  std::snprintf(hash, sizeof(hash), "%016llx", static_cast<unsigned long long>(Fnv1a(urdf)));
  fs::path const file = fs::path{ControllerModelCache()} / "models" / hash / "robot.urdf";
  if (!WriteOnce(file, urdf, error)) {
    return false;
  }
  path = file.string();
  MOCHI_LOG(
      "TaskEnv: controller model %s (exported from %s)",
      path.c_str(),
      model.empty() ? "the scene's bot prefab" : model.c_str());
  return true;
}

/* `patch` composed onto the merge patch `into`, so that applying the result is applying `into`
   then `patch` (RFC 7386): objects merge key by key; anything else, null included, replaces. */
void ComposePatch(picojson::object& into, picojson::object const& patch) {
  for (auto const& [key, value] : patch) {
    auto const existing = into.find(key);
    if (value.is<picojson::object>() && existing != into.end() &&
        existing->second.is<picojson::object>()) {
      ComposePatch(existing->second.get<picojson::object>(), value.get<picojson::object>());
    } else {
      into[key] = value;
    }
  }
}

/* The robot's actuator types by lab file name. */
std::map<std::string, JointActuatorType, std::less<>> const kActuatorTypes{
    {"motor", JointActuatorType::Motor},
    {"position", JointActuatorType::Position},
    {"pd", JointActuatorType::Pd},
    {"ideal_pd", JointActuatorType::IdealPd},
};

/* Reads a number, or a list of numbers, into `field`; false for anything else or an empty list. */
bool ReadReals(picojson::value const& v, DynamicArray<real>& field) {
  field.clear();
  if (v.is<double>()) {
    field.push_back(static_cast<real>(v.get<double>()));
    return true;
  }
  if (!v.is<picojson::array>() || v.get<picojson::array>().empty()) {
    return false;
  }
  for (picojson::value const& item : v.get<picojson::array>()) {
    if (!item.is<double>()) {
      return false;
    }
    field.push_back(static_cast<real>(item.get<double>()));
  }
  return true;
}

/* The actuator type of each law an entry may name in place of its type. */
std::map<std::string, std::string, std::less<>> const kLawTypes{
    {"position", "position"},
    {"pd", "pd"},
    {"inverse_dynamics", "idc_jsc"},
    {"gravity_pd", "pd_gravity_comp"},
    {"motor", "motor"},
};

/* Whether `v` is a number or list of numbers that are all at least `low` (above it when not
   `inclusive`), read into `field`. */
bool ReadBound(picojson::value const& v, DynamicArray<real>& field, real low, bool inclusive) {
  return ReadReals(v, field) && std::all_of(field.begin(), field.end(), [&](real x) {
           return inclusive ? x >= low : x > low;
         });
}

/* Reads an actuator's "constraints" (see ParseActuators) into `actuator`. */
bool ReadConstraints(picojson::value const& v, RobotActuator& actuator) {
  RobotActuatorConstraints& constraints = actuator.constraints.emplace();
  if (v.is<std::string>()) {
    actuator.constraintsFromSpec = v.get<std::string>() == "spec";
    return actuator.constraintsFromSpec;
  }
  if (!v.is<picojson::object>()) {
    return false;
  }
  for (auto const& [key, value] : v.get<picojson::object>()) {
    if (!value.is<picojson::object>() || (key != "position" && key != "velocity")) {
      return false;
    }
    for (auto const& [field, number] : value.get<picojson::object>()) {
      bool ok = false;
      if (key == "position" && field == "margin") {
        ok = ReadBound(number, constraints.positionMargin, 0_r, true);
      } else if (key == "position" && field == "preview") {
        ok = number.is<double>() && number.get<double>() >= 0.0;
        constraints.positionPreview = static_cast<real>(ok ? number.get<double>() : 0.0);
      } else if (key == "velocity" && field == "limit") {
        ok = ReadBound(number, constraints.velocityLimit, 0_r, false);
      } else if (key == "velocity" && field == "margin") {
        ok = ReadBound(number, constraints.velocityMargin, 0_r, true);
      }
      if (!ok) {
        return false;
      }
    }
  }
  return true;
}

/* Makes one actuator's law explicit (see ExplicitActuators). */
void MakeExplicit(JointActuatorParams& params, std::optional<RobotInverseDynamics>& law) {
  if (law) {
    law->explicitLaw = true;
    return;
  }
  switch (params.type) {
    case JointActuatorType::Position:
    case JointActuatorType::Pd:
      params.type = JointActuatorType::IdealPd;
      break;
    case JointActuatorType::Motor:
    case JointActuatorType::IdealPd:
      break;
  }
}

/* With `explicitLaws`, logs that joint controller `name` keeps its native damping. */
void WarnNativeDamping(bool explicitLaws, std::string const& name) {
  if (explicitLaws) {
    MOCHI_LOG_WARNING(
        "explicitActuators: controller %s keeps its native damping, through its joints' implicit "
        "viscous friction",
        name.c_str());
  }
}

/* An actuator as a lab controller's LabActuatorSpec JSON (see lab_joint_actuators.h), clipping at
   `effortScale` of its effort limits (empty for 1). */
picojson::value ActuatorSpec(
    std::string const& name,
    std::string const& label,
    JointActuatorParams const& params,
    DynamicArray<real> const& effortScale) {
  picojson::object spec;
  spec["name"] = picojson::value{name};
  spec["label"] = picojson::value{label};
  for (auto const& [typeName, type] : kActuatorTypes) {
    if (type == params.type) {
      spec["type"] = picojson::value{typeName};
    }
  }
  std::vector<std::string> joints;
  for (DynamicString const& joint : params.joints) {
    joints.emplace_back(joint.c_str());
  }
  spec["joints"] = JsonArray(joints);
  spec["stiffness"] = JsonArray(params.stiffness);
  spec["damping"] = JsonArray(params.damping);
  spec["effortLimit"] = JsonArray(params.effortLimit);
  spec["gear"] = JsonArray(params.gear);
  spec["armature"] = JsonArray(params.armature);
  spec["frictionloss"] = JsonArray(params.frictionloss);
  spec["viscousDamping"] = JsonArray(params.viscousDamping);
  if (!effortScale.empty()) {
    spec["effortScale"] = JsonArray(effortScale);
  }
  return picojson::value{spec};
}

/* Actuators as ParseActuators reads them, each with its JSON object, whose numbers keep their full
   precision, and how errors name it. */
struct Actuators {
  std::vector<JointActuatorParams> params;
  /// An idc_jsc actuator's law (see RobotActuator).
  std::vector<std::optional<RobotInverseDynamics>> inverseDynamics;
  std::vector<picojson::object> json;
  std::vector<std::string> labels;
  /// Their names (see RobotActuator).
  std::vector<std::string> names;
  /// Their effort scales, laws and constraints (see RobotActuator).
  std::vector<DynamicArray<real>> effortScale;
  std::vector<bool> effortScaleFromSpec;
  std::vector<bool> fromLaw;
  std::vector<std::optional<RobotActuatorConstraints>> constraints;
  std::vector<bool> constraintsFromSpec;
};

/* Value `i` of a per-joint array (see JointActuatorParams): its own or the one shared value. */
real PerJoint(DynamicArray<real> const& values, std::size_t i) {
  return values.size() == 1 ? values[0] : values[i];
}

/* Whether actuator `a`'s effort scale and constraints have one value or one per joint of
   `matched`; sets `error`, naming the actuator `where`, when not. */
bool PerJointFits(
    Actuators const& actuators,
    std::size_t a,
    DynamicArray<int> const& matched,
    std::string const& where,
    std::string& error) {
  auto const fits = [&matched](DynamicArray<real> const& field) {
    return field.size() <= 1 || field.size() == matched.size();
  };
  std::string const joints = " one value or one per joint (" + std::to_string(matched.size()) + ")";
  if (!fits(actuators.effortScale[a])) {
    return Refuse(error, where + ": effortScale needs" + joints);
  }
  if (!fits(actuators.params[a].effortLimit)) {
    return Refuse(error, where + ": effortLimit needs" + joints);
  }
  if (!fits(actuators.params[a].stiffness)) {
    return Refuse(error, where + ": stiffness needs" + joints);
  }
  if (!fits(actuators.params[a].damping)) {
    return Refuse(error, where + ": damping needs" + joints);
  }
  if (!fits(actuators.params[a].armature)) {
    return Refuse(error, where + ": armature needs" + joints);
  }
  if (!fits(actuators.params[a].frictionloss)) {
    return Refuse(error, where + ": frictionloss needs" + joints);
  }
  if (!fits(actuators.params[a].viscousDamping)) {
    return Refuse(error, where + ": viscousDamping needs" + joints);
  }
  if (actuators.inverseDynamics[a] &&
      (!fits(actuators.inverseDynamics[a]->kp) || !fits(actuators.inverseDynamics[a]->kd))) {
    return Refuse(error, where + ": inverse_dynamics kp/kd need" + joints);
  }
  if (std::optional<RobotActuatorConstraints> const& limits = actuators.constraints[a]; limits &&
      (!fits(limits->positionMargin) || !fits(limits->velocityLimit) ||
       !fits(limits->velocityMargin))) {
    return Refuse(error, where + ": constraints need" + joints);
  }
  if (std::optional<RobotActuatorConstraints> const& limits = actuators.constraints[a];
      limits && !limits->velocityLimit.empty() && !limits->velocityMargin.empty()) {
    std::size_t const count = std::max(limits->velocityLimit.size(), limits->velocityMargin.size());
    for (std::size_t j = 0; j < count; ++j) {
      if (PerJoint(limits->velocityMargin, j) >= PerJoint(limits->velocityLimit, j)) {
        return Refuse(error, where + ": constraints' velocity margin must be below its limit");
      }
    }
  }
  return true;
}

/* Appends the actuators of `json`, a list (see ParseActuators) whose errors name it `name`, to
   `out`; with `actuated` set, only those that fit a part's controller: the motors when a controller
   drives it (false), the others when it is an actuator part (true). */
bool ReadActuators(
    std::string const& json,
    std::string const& name,
    std::optional<bool> actuated,
    Actuators& out,
    std::string& error) {
  std::vector<RobotActuator> all;
  if (!ParseActuators(json, all, error)) {
    return false;
  }
  picojson::value root;
  if (!json.empty()) {
    std::string ignored;
    picojson::parse(root, json.begin(), json.end(), &ignored);
  }
  for (std::size_t a = 0; a < all.size(); ++a) {
    if (!actuated || (all[a].params.type == JointActuatorType::Motor) != *actuated) {
      out.names.push_back(all[a].name);
      out.params.push_back(std::move(all[a].params));
      out.inverseDynamics.push_back(std::move(all[a].inverseDynamics));
      out.effortScale.push_back(std::move(all[a].effortScale));
      out.effortScaleFromSpec.push_back(all[a].effortScaleFromSpec);
      out.fromLaw.push_back(all[a].fromLaw);
      out.constraints.push_back(std::move(all[a].constraints));
      out.constraintsFromSpec.push_back(all[a].constraintsFromSpec);
      out.json.push_back(root.get<picojson::array>()[a].get<picojson::object>());
      out.labels.push_back(name + "[" + std::to_string(a) + "]");
    }
  }
  return true;
}

/* The joints of `prefab` each of `actuators` matches, as JointActuator matches them on the bot:
   indices into the prefab's joints. */
bool MatchedJoints(
    Actuators const& actuators,
    BotPrefab const& prefab,
    std::vector<DynamicArray<int>>& matched,
    std::string& error) {
  DynamicArray<DynamicString> names;
  DynamicArray<int> dofCounts;
  for (int j = 0; j < static_cast<int>(prefab.joints.size()); ++j) {
    BotJointPrefab const& joint = prefab.joints[j];
    bool const hasDofs = std::find(prefab._dofIndices.begin(), prefab._dofIndices.end(), j) !=
        prefab._dofIndices.end();
    int const size = joint.type == ArticulatedJointType::Spherical ? 3 : 1;
    names.push_back(joint.name);
    dofCounts.push_back(hasDofs ? size : 0);
  }
  matched.clear();
  for (std::size_t a = 0; a < actuators.params.size(); ++a) {
    superdex::Error status;
    matched.push_back(
        MatchJointActuatorJoints(actuators.params[a].joints, names, dofCounts, status));
    if (!status.IsOK()) {
      return Refuse(
          error, actuators.labels[a] + " does not fit the bot: " + status.GetDescription());
    }
  }
  return true;
}

/* Actuator `a`'s ActuatorLimits, `matched` its joints. */
ActuatorLimits LimitsOf(
    Actuators const& actuators,
    std::size_t a,
    DynamicArray<int> const& matched,
    BotPrefab const& prefab,
    bool motor) {
  ActuatorLimits limits{
      .name = actuators.names[a], .constraints = actuators.constraints[a], .motor = motor};
  DynamicArray<real> const& effortLimit = actuators.params[a].effortLimit;
  DynamicArray<real> const& scale = actuators.effortScale[a];
  for (std::size_t i = 0; i < matched.size(); ++i) {
    limits.joints.emplace_back(prefab.joints[matched[i]].name.c_str());
    if (motor) {
      real const limit = effortLimit.empty() ? -1_r : PerJoint(effortLimit, i);
      real const s = scale.empty() ? 1_r : PerJoint(scale, i);
      limits.motorEffortLimit.push_back(limit < 0_r ? limit : limit * s);
    }
  }
  return limits;
}

/* Writes `actuators`' armature, dry friction and natural damping overrides onto `prefab`'s joints,
   as JointActuator writes them on the bot's actor. */
void WriteJointParameters(
    std::vector<JointActuatorParams> const& actuators,
    std::vector<DynamicArray<int>> const& matched,
    BotPrefab& prefab) {
  for (std::size_t a = 0; a < actuators.size(); ++a) {
    JointActuatorParams const& actuator = actuators[a];
    for (std::size_t i = 0; i < matched[a].size(); ++i) {
      BotJointPrefab& joint = prefab.joints[matched[a][i]];
      if (!actuator.armature.empty()) {
        joint.inertia = PerJoint(actuator.armature, i);
      }
      if (!actuator.frictionloss.empty()) {
        joint.friction.coulomb = PerJoint(actuator.frictionloss, i);
        joint.friction.stictionExtra = 0_r;
        joint.friction.stribeckVel = 0_r;
      }
      if (!actuator.viscousDamping.empty()) {
        joint.friction.viscous = PerJoint(actuator.viscousDamping, i);
      }
    }
  }
}

/* The arm joints' values of `key` (a per-joint number or list) of `motors`, from their JSON at full
   precision, in the arm's joint order, when every arm joint has one that `keep` accepts; null
   otherwise. */
picojson::value ArmValues(
    RobotRoles const& robot,
    BotPrefab const& prefab,
    Actuators const& motors,
    std::vector<DynamicArray<int>> const& matched,
    std::string const& key,
    bool (*keep)(double)) {
  picojson::array values;
  for (std::string const& armJoint : robot.armJoints) {
    bool found = false;
    for (std::size_t a = 0; a < motors.params.size() && !found; ++a) {
      auto const field = motors.json[a].find(key);
      if (field == motors.json[a].end()) {
        continue;
      }
      for (std::size_t i = 0; i < matched[a].size() && !found; ++i) {
        if (prefab.joints[matched[a][i]].name.c_str() != armJoint) {
          continue;
        }
        double value = 0.0;
        if (field->second.is<double>()) {
          value = field->second.get<double>();
        } else if (field->second.is<picojson::array>()) {
          auto const& arr = field->second.get<picojson::array>();
          if (arr.size() == 1 && arr[0].is<double>()) {
            value = arr[0].get<double>();
          } else if (i < arr.size() && arr[i].is<double>()) {
            value = arr[i].get<double>();
          } else {
            return {};
          }
        } else {
          return {};
        }
        if (keep(value)) {
          values.emplace_back(value);
          found = true;
        }
      }
    }
    if (!found) {
      return {};
    }
  }
  return picojson::value{values};
}

/* The arm's JSC spec (jsc_v3, else ik_jsc) with `armSpecOverrides`, in setpoint mode without its
   IK and filter, and its path in `path`; null when the arm has neither (with `error` set) or the
   spec does not parse (with the parse error in `specError`). */
std::optional<control::ControllerSpec> ArmJscSpec(
    RobotRoles const& robot,
    std::string const& armSpecOverrides,
    std::string& path,
    std::string& specError,
    std::string& error) {
  auto spec = robot.armControllers.find("jsc_v3");
  if (spec == robot.armControllers.end()) {
    spec = robot.armControllers.find("ik_jsc");
  }
  if (spec == robot.armControllers.end()) {
    Refuse(error, "robot " + robot.name + "'s arm has no jsc_v3 or ik_jsc spec");
    return std::nullopt;
  }
  path = spec->second;
  picojson::object jsc;
  jsc["ik"] = picojson::value{};
  jsc["filter"] = picojson::value{};
  jsc["setpoint_mode"] = picojson::value{true};
  picojson::object overrides;
  overrides["jsc"] = picojson::value{jsc};
  if (!armSpecOverrides.empty()) {
    picojson::value patch;
    std::string parseError;
    picojson::parse(patch, armSpecOverrides.begin(), armSpecOverrides.end(), &parseError);
    if (!parseError.empty() || !patch.is<picojson::object>()) {
      Refuse(error, "robot " + robot.name + "'s armSpecOverrides is not an object");
      return std::nullopt;
    }
    ComposePatch(overrides, patch.get<picojson::object>());
  }
  std::ifstream file{path};
  if (!file) {
    Refuse(error, path + ": cannot open arm JSC spec");
    return std::nullopt;
  }
  std::stringstream text;
  text << file.rdbuf();
  std::optional<std::string> const json =
      control::MergeControllerSpec(text.str(), picojson::value{overrides}.serialize(), specError);
  return json
      ? control::ParseControllerSpec(*json, static_cast<int>(robot.armJoints.size()), specError)
      : std::nullopt;
}

/* Whether every one of `matched` (prefab joint indices) is an arm joint; sets `error` naming the
   first that is not. */
bool DrivesArmJoints(
    RobotRoles const& robot,
    BotPrefab const& prefab,
    DynamicArray<int> const& matched,
    std::string const& what,
    std::string& error) {
  for (int const joint : matched) {
    if (std::find(
            robot.armJoints.begin(), robot.armJoints.end(), prefab.joints[joint].name.c_str()) ==
        robot.armJoints.end()) {
      return Refuse(
          error,
          what + " drives arm joints, not " + std::string{prefab.joints[joint].name.c_str()});
    }
  }
  return true;
}

/* Fills actuator `a`'s effort scale and constraints from the arm's JSC spec (see ArmJscSpec), each
   joint's by its arm joint's index, `matched` its joints. Its "spec" values need arm joints and an
   arm spec; on arm joints of an arm with one, a law entry's unset effort scale, and the unset
   constraints of a law entry or of the lab's constraints, come from the spec too: its QP's position
   margin and preview, its velocity limits and its QP's velocity margin (none without a QP). */
bool SpecDefaults(
    RobotRoles const& robot,
    std::string const& armSpecOverrides,
    BotPrefab const& prefab,
    DynamicArray<int> const& matched,
    Actuators& actuators,
    std::size_t a,
    std::string& error) {
  bool const scaleFromSpec = actuators.effortScaleFromSpec[a];
  bool const constraintsFromSpec = actuators.constraintsFromSpec[a];
  bool const fromLaw = actuators.fromLaw[a];
  std::optional<RobotActuatorConstraints>& constraints = actuators.constraints[a];
  bool const required = scaleFromSpec || constraintsFromSpec;
  if (!required && !fromLaw && !constraints) {
    return true;
  }
  std::string armError;
  bool const onArm = DrivesArmJoints(
      robot,
      prefab,
      matched,
      std::string{"an actuator with "} + (scaleFromSpec ? "effortScale" : "constraints") +
          " \"spec\"",
      armError);
  bool const hasSpec =
      robot.armControllers.contains("jsc_v3") || robot.armControllers.contains("ik_jsc");
  if (!onArm || !hasSpec) {
    return !required ||
        Refuse(
            error,
            onArm ? "robot " + robot.name + "'s arm has no jsc_v3 or ik_jsc spec" : armError);
  }
  std::string path;
  std::string specError;
  std::optional<control::ControllerSpec> const parsed =
      ArmJscSpec(robot, armSpecOverrides, path, specError, error);
  if (!parsed) {
    return error.empty() ? Refuse(error, path + ": " + specError) : false;
  }
  if (scaleFromSpec || (fromLaw && actuators.effortScale[a].empty())) {
    double const scale = std::visit(
        [](auto const& config) { return config.base.effortLimitScale; }, parsed->controller);
    actuators.effortScale[a] = {static_cast<real>(scale)};
  }
  auto const* config = std::get_if<control::JointSpaceControllerConfig>(&parsed->controller);
  bool const qp = config != nullptr && config->qp.has_value();
  if (constraintsFromSpec && !qp) {
    return Refuse(error, path + ": constraints \"spec\" need a jsc spec with a QP");
  }
  if (qp && (constraints || fromLaw)) {
    RobotActuatorConstraints& limits = constraints ? *constraints : constraints.emplace();
    control::QpSettings const& settings = *config->qp;
    bool const margin = limits.positionMargin.empty();
    bool const limit = limits.velocityLimit.empty();
    bool const velocityMargin = limits.velocityMargin.empty();
    for (int const joint : matched) {
      auto const i = static_cast<Eigen::Index>(
          std::find(
              robot.armJoints.begin(), robot.armJoints.end(), prefab.joints[joint].name.c_str()) -
          robot.armJoints.begin());
      if (margin) {
        limits.positionMargin.push_back(static_cast<real>(settings.positionMargin[i]));
      }
      if (limit) {
        limits.velocityLimit.push_back(static_cast<real>(parsed->limits.velocity[i]));
      }
      if (velocityMargin) {
        limits.velocityMargin.push_back(static_cast<real>(settings.velocityMargin[i]));
      }
    }
    limits.positionPreview =
        limits.positionPreview.value_or(static_cast<real>(settings.positionPreview));
  }
  actuators.effortScaleFromSpec[a] = false;
  actuators.constraintsFromSpec[a] = false;
  return true;
}

/* Fills an idc_jsc actuator's unset values (`params`, `law`) from the arm's JSC spec (see
   ArmJscSpec), each joint's by its arm joint's index, `matched` its joints: the gains, the
   feed-forward flags, the effort limits in full (its effortScale scales them, not
   effort_limit_scale) and the armature. */
bool InverseDynamicsDefaults(
    RobotRoles const& robot,
    std::string const& armSpecOverrides,
    BotPrefab const& prefab,
    DynamicArray<int> const& matched,
    JointActuatorParams& params,
    RobotInverseDynamics& law,
    std::string& error) {
  std::string path;
  std::string specError;
  std::optional<control::ControllerSpec> const parsed =
      ArmJscSpec(robot, armSpecOverrides, path, specError, error);
  if (!parsed && !error.empty()) {
    return Refuse(error, error + " for idc_jsc");
  }
  auto const* config =
      parsed ? std::get_if<control::JointSpaceControllerConfig>(&parsed->controller) : nullptr;
  if (config == nullptr || config->feedbackLaw != control::JointFeedbackLaw::InverseDynamics) {
    return Refuse(
        error,
        path + ": idc_jsc follows a jsc spec with the inverse_dynamics law" +
            (specError.empty() ? "" : " (" + specError + ")"));
  }
  bool const gains = law.kp.empty() && law.kd.empty();
  bool const limits = params.effortLimit.empty();
  bool const armature = params.armature.empty();
  for (int const joint : matched) {
    auto const arm = std::find(
        robot.armJoints.begin(), robot.armJoints.end(), prefab.joints[joint].name.c_str());
    if (arm == robot.armJoints.end()) {
      return Refuse(
          error,
          "an idc_jsc actuator drives arm joints, not " +
              std::string{prefab.joints[joint].name.c_str()});
    }
    auto const i = static_cast<Eigen::Index>(arm - robot.armJoints.begin());
    if (gains) {
      law.kp.push_back(static_cast<real>(config->kp[i]));
      law.kd.push_back(static_cast<real>(config->kd[i]));
    }
    if (limits) {
      params.effortLimit.push_back(static_cast<real>(parsed->limits.effort[i]));
    }
    if (armature) {
      params.armature.push_back(static_cast<real>(parsed->armature[i]));
    }
  }
  law.velocityFeedForward = law.velocityFeedForward.value_or(config->velocityFeedForward);
  law.accelerationFeedForward =
      law.accelerationFeedForward.value_or(config->accelerationFeedForward);
  return true;
}

/* For actuatorMode "explicit": turns `actuators`' inverse_dynamics laws, `matched` their joints,
   into motors on the same joints, and writes what they set for the arm's JSC_V3 into `law`, a merge
   patch on its spec: their gains and feed-forward flags, and their constraints as its QP's
   position margin, preview and velocity margin and its velocity limits (a value not set for every
   arm joint keeps the spec's). Their effort limits, armature and effort scale stay on the motors,
   which give them to the JSC_V3. `law` stays empty when no actuator has the law. Returns false and
   sets `error` unless the law drives every arm joint with one set of feed-forward flags and one
   preview. */
bool ExplicitArm(
    RobotRoles const& robot,
    BotPrefab const& prefab,
    std::vector<DynamicArray<int>> const& matched,
    Actuators& actuators,
    picojson::object& law,
    std::string& error) {
  std::size_t const joints = robot.armJoints.size();
  std::vector<bool> covered(joints, false);
  // Per arm joint: kp, kd, position margin, velocity limit, velocity margin.
  std::array<std::vector<std::optional<double>>, 5> values;
  values.fill(std::vector<std::optional<double>>(joints));
  std::optional<bool> velocityFeedForward;
  std::optional<bool> accelerationFeedForward;
  std::optional<double> preview;
  bool converted = false;
  for (std::size_t a = 0; a < actuators.params.size(); ++a) {
    std::optional<RobotInverseDynamics>& inverseDynamics = actuators.inverseDynamics[a];
    if (!inverseDynamics || inverseDynamics->law != robotics::InverseDynamicsLaw::InverseDynamics) {
      continue;
    }
    RobotInverseDynamics const& gains = *inverseDynamics;
    std::optional<RobotActuatorConstraints> const& limits = actuators.constraints[a];
    for (std::size_t k = 0; k < matched[a].size(); ++k) {
      auto const i = static_cast<std::size_t>(
          std::find(
              robot.armJoints.begin(),
              robot.armJoints.end(),
              prefab.joints[matched[a][k]].name.c_str()) -
          robot.armJoints.begin());
      covered[i] = true;
      auto const at = [k](DynamicArray<real> const& field) -> std::optional<double> {
        return field.empty() ? std::nullopt : std::optional<double>{PerJoint(field, k)};
      };
      values[0][i] = at(gains.kp);
      values[1][i] = at(gains.kd);
      if (limits) {
        values[2][i] = at(limits->positionMargin);
        values[3][i] = at(limits->velocityLimit);
        values[4][i] = at(limits->velocityMargin);
      }
    }
    bool const velocity = gains.velocityFeedForward.value_or(true);
    bool const acceleration = gains.accelerationFeedForward.value_or(true);
    if ((velocityFeedForward && *velocityFeedForward != velocity) ||
        (accelerationFeedForward && *accelerationFeedForward != acceleration) ||
        (preview && limits && limits->positionPreview && *preview != *limits->positionPreview)) {
      return Refuse(
          error,
          "actuatorMode explicit: the arm's inverse_dynamics actuators disagree on their "
          "feed-forward flags or preview");
    }
    velocityFeedForward = velocity;
    accelerationFeedForward = acceleration;
    if (limits && limits->positionPreview) {
      preview = static_cast<double>(*limits->positionPreview);
    }
    actuators.params[a].type = JointActuatorType::Motor;
    inverseDynamics.reset();
    actuators.json[a]["type"] = picojson::value{"motor"};
    actuators.json[a].erase("law");
    converted = true;
  }
  if (!converted) {
    return true;
  }
  if (std::find(covered.begin(), covered.end(), false) != covered.end()) {
    return Refuse(
        error,
        "actuatorMode explicit runs an inverse_dynamics arm as the arm's JSC_V3, so its "
        "inverse_dynamics actuators must drive every arm joint");
  }
  // A value for every arm joint, or null.
  auto const all = [](std::vector<std::optional<double>> const& field) {
    picojson::array out;
    for (std::optional<double> const& v : field) {
      if (!v) {
        return picojson::value{};
      }
      out.emplace_back(*v);
    }
    return picojson::value{out};
  };
  picojson::object jsc;
  picojson::object qp;
  for (auto const& [object, key, field] :
       {std::tuple{&jsc, "kp", 0},
        std::tuple{&jsc, "kd", 1},
        std::tuple{&qp, "position_margin", 2},
        std::tuple{&qp, "velocity_margin", 4}}) {
    if (picojson::value v = all(values[field]); !v.is<picojson::null>()) {
      (*object)[key] = std::move(v);
    }
  }
  if (picojson::value v = all(values[3]); !v.is<picojson::null>()) {
    law["velocity_limits"] = std::move(v);
  }
  jsc["velocity_feed_forward"] = picojson::value{velocityFeedForward.value_or(true)};
  jsc["acceleration_feed_forward"] = picojson::value{accelerationFeedForward.value_or(true)};
  if (preview && !(*preview > 0.0)) {
    return Refuse(
        error, "actuatorMode explicit: the JSC_V3's QP needs a positive position preview");
  }
  if (preview) {
    qp["position_preview"] = picojson::value{*preview};
  }
  if (!qp.empty()) {
    jsc["qp"] = picojson::value{qp};
  }
  law["jsc"] = picojson::value{jsc};
  return true;
}

bool PopulateArmMotorOverrides(
    RobotRoles const& robot,
    Actuators const& motors,
    BotPrefab const& prefab,
    char const* controllerLabel,
    picojson::object& overrides,
    std::string& error) {
  std::vector<DynamicArray<int>> matched;
  if (!MatchedJoints(motors, prefab, matched, error)) {
    return false;
  }
  picojson::value const armature =
      ArmValues(robot, prefab, motors, matched, "armature", [](double) { return true; });
  picojson::value const effortLimits = ArmValues(
      robot, prefab, motors, matched, "effortLimit", [](double limit) { return limit >= 0.0; });
  if (!armature.is<picojson::null>()) {
    overrides["armature"] = armature;
  }
  if (!effortLimits.is<picojson::null>()) {
    overrides["effort_limits"] = effortLimits;
  }
  // The motors' effort scale is the controller's, so that its torque stays inside their clip; from
  // their JSON at full precision, as the effort limits ("spec" keeps the spec's own).
  std::optional<double> scale;
  for (picojson::object const& motor : motors.json) {
    auto const field = motor.find("effortScale");
    if (field == motor.end() || field->second.is<std::string>()) {
      continue;
    }
    std::vector<double> values;
    if (field->second.is<double>()) {
      values = {field->second.get<double>()};
    } else if (field->second.is<picojson::array>()) {
      for (picojson::value const& value : field->second.get<picojson::array>()) {
        if (!value.is<double>()) {
          return Refuse(error, "arm motor effortScale array must contain numbers");
        }
        values.push_back(value.get<double>());
      }
    } else {
      return Refuse(error, "arm motor effortScale must be a number, string, or number array");
    }
    for (double const s : values) {
      if (scale && *scale != s) {
        return Refuse(
            error,
            std::string{controllerLabel} + " arm's motors take one effortScale for every joint");
      }
      scale = s;
    }
  }
  if (scale) {
    overrides["effort_limit_scale"] = picojson::value{*scale};
  }
  return true;
}

bool ApplyArmSpecOverrides(
    RobotRoles const& robot,
    std::string const& armSpecOverrides,
    picojson::object& overrides,
    std::string& error) {
  if (armSpecOverrides.empty()) {
    return true;
  }
  picojson::value patch;
  std::string parseError;
  picojson::parse(patch, armSpecOverrides.begin(), armSpecOverrides.end(), &parseError);
  if (!parseError.empty() || !patch.is<picojson::object>()) {
    return Refuse(error, "robot " + robot.name + "'s armSpecOverrides is not an object");
  }
  ComposePatch(overrides, patch.get<picojson::object>());
  return true;
}

/* The arm's JSC_V3: with the spec's filter, or with `armFilter` "none" in setpoint mode without
   one; with `motors`' armature, effort limits and effort scale (see SetUpRegistryControllers), then
   `law` (an explicit-mode arm's, see ExplicitArm); then `armSpecOverrides`, a merge patch on the
   spec. On a failed update it holds position with the spec's hold gains until reset: the failure is
   the `arm.fault` signal, which ends the episode through a lab termination or under
   LabConfig::faultPolicy "end_episode". With `streams`, it takes the streamed reference (init arg
   floatInput "reference"). `gravity` is its gravity compensation. Writes its model's URDF, spec
   file, merge patch and gravity compensation to `binding`. */
bool JscV3(
    RobotRoles const& robot,
    std::string const& armFilter,
    std::string const& armSpecOverrides,
    Actuators const& motors,
    bool streams,
    BotPrefab const& prefab,
    picojson::object const& law,
    std::string const& gravity,
    ControllerEntry& entry,
    ArmJscV3Binding& binding,
    std::string& error,
    bool deferSharedModel = false) {
  auto const spec = robot.armControllers.find("jsc_v3");
  auto const ik = robot.armControllers.find("ik_jsc");
  ControllerOscV3Params params;
  picojson::object overrides;
  if (spec != robot.armControllers.end()) {
    params.specPath = DynamicString{spec->second.c_str()};
  } else if (ik != robot.armControllers.end()) {
    params.specPath = DynamicString{ik->second.c_str()};
    picojson::object jsc;
    jsc["ik"] = picojson::value{};
    if (robot.jointFilter.size() == 3) {
      picojson::object filter;
      filter["max_velocity"] = picojson::value{robot.jointFilter[0]};
      filter["max_acceleration"] = picojson::value{robot.jointFilter[1]};
      filter["max_jerk"] = picojson::value{robot.jointFilter[2]};
      jsc["filter"] = picojson::value{filter};
      jsc["setpoint_mode"] = picojson::value{false};
    }
    overrides["jsc"] = picojson::value{jsc};
  } else {
    return Refuse(error, "robot " + robot.name + "'s arm has no jsc_v3 or ik_jsc spec");
  }
  if (armFilter == "none") {
    picojson::object jsc =
        overrides.contains("jsc") ? overrides["jsc"].get<picojson::object>() : picojson::object{};
    jsc["filter"] = picojson::value{};
    jsc["setpoint_mode"] = picojson::value{true};
    overrides["jsc"] = picojson::value{jsc};
  }
  if (!PopulateArmMotorOverrides(robot, motors, prefab, "a JSC_V3", overrides, error)) {
    return false;
  }
  ComposePatch(overrides, law);
  if (!ApplyArmSpecOverrides(robot, armSpecOverrides, overrides, error)) {
    return false;
  }
  if (!deferSharedModel && !ControllerModel(robot, prefab, binding.model, error)) {
    return false;
  }
  binding.specPath = params.specPath.c_str();
  binding.specPatch = picojson::value{overrides}.serialize();
  binding.gravity = gravity;
  params.modelPath = DynamicString{binding.model.c_str()};
  params.specOverrides = DynamicString{binding.specPatch.c_str()};
  params.gravityCompensation = DynamicString{gravity.c_str()};
  params.faultPolicy = DynamicString{"hold_position"};
  picojson::object args;
  args["baseLinkName"] = picojson::value{robot.baseLink};
  args["eeLinkName"] = picojson::value{robot.toolLink};
  if (streams) {
    args["floatInput"] = picojson::value{"reference"};
  }
  entry.type = DynamicString{ControllerJscV3::TypeName()};
  entry.name = DynamicString{"arm"};
  if (deferSharedModel) {
    binding.deferredParamsJson = ToJson(params);
    entry.params = DynamicString{};
  } else {
    entry.params = DynamicString{ToJson(params).c_str()};
  }
  entry.initArgs = DynamicString{picojson::value{args}.serialize().c_str()};
  return true;
}

/* The arm's OSC_V3, using the arm's "osc_v3" spec in .superdex_robots: with `motors`' armature,
   effort limits and effort scale, then `armSpecOverrides` (a merge patch on the spec). Its task
   frame follows the robot's registry TCP frame (`robot.tcp`, defaulting to `robot.toolLink`). */
bool OscV3(
    RobotRoles const& robot,
    std::string const& armSpecOverrides,
    Actuators const& motors,
    BotPrefab const& prefab,
    std::string const& gravity,
    ControllerEntry& entry,
    ArmJscV3Binding& binding,
    std::string& error,
    bool deferSharedModel = false) {
  auto const spec = robot.armControllers.find("osc_v3");
  if (spec == robot.armControllers.end()) {
    return Refuse(error, "robot " + robot.name + "'s arm has no osc_v3 spec");
  }
  ControllerOscV3Params params;
  params.specPath = DynamicString{spec->second.c_str()};
  picojson::object overrides;
  if (!PopulateArmMotorOverrides(robot, motors, prefab, "an OSC_V3", overrides, error) ||
      !ApplyArmSpecOverrides(robot, armSpecOverrides, overrides, error)) {
    return false;
  }
  if (!deferSharedModel && !ControllerModel(robot, prefab, binding.model, error)) {
    return false;
  }
  binding.specPath = params.specPath.c_str();
  binding.specPatch = picojson::value{overrides}.serialize();
  binding.gravity = gravity;
  params.modelPath = DynamicString{binding.model.c_str()};
  params.specOverrides = DynamicString{binding.specPatch.c_str()};
  params.gravityCompensation = DynamicString{gravity.c_str()};
  params.faultPolicy = DynamicString{"hold_position"};
  RobotFrame const tcp = robot.tcp.value_or(RobotFrame{.link = robot.toolLink});
  params.EELinkFromEE = TransformRT{tcp.rotation, tcp.offset};
  picojson::object args;
  args["baseLinkName"] = picojson::value{robot.baseLink};
  args["eeLinkName"] = picojson::value{tcp.link};
  entry.type = DynamicString{ControllerOscV3::TypeName()};
  entry.name = DynamicString{"arm"};
  if (deferSharedModel) {
    binding.deferredParamsJson = ToJson(params);
    entry.params = DynamicString{};
  } else {
    entry.params = DynamicString{ToJson(params).c_str()};
  }
  entry.initArgs = DynamicString{picojson::value{args}.serialize().c_str()};
  return true;
}

} // namespace

std::optional<double> ActuatorsArmSpecEffortScale(
    RobotRoles const& robot,
    std::string const& armSpecOverrides,
    std::string const& actuators,
    BotPrefab const& prefab) {
  Actuators listed;
  std::vector<DynamicArray<int>> matched;
  std::string error;
  if (!(robot.armControllers.contains("jsc_v3") || robot.armControllers.contains("ik_jsc")) ||
      !ReadActuators(
          actuators.empty() ? robot.armActuators : actuators,
          "actuators",
          std::nullopt,
          listed,
          error) ||
      !MatchedJoints(listed, prefab, matched, error)) {
    return std::nullopt;
  }
  for (std::size_t a = 0; a < listed.params.size(); ++a) {
    if ((listed.effortScaleFromSpec[a] || (listed.fromLaw[a] && listed.effortScale[a].empty())) &&
        DrivesArmJoints(robot, prefab, matched[a], {}, error)) {
      std::string path;
      std::string specError;
      std::optional<control::ControllerSpec> const parsed =
          ArmJscSpec(robot, armSpecOverrides, path, specError, error);
      if (!parsed) {
        return std::nullopt;
      }
      return std::visit(
          [](auto const& config) { return config.base.effortLimitScale; }, parsed->controller);
    }
  }
  return std::nullopt;
}

std::string ControllerModelCache() {
  auto const variable = [](char const* name) -> char const* {
    char const* const value = std::getenv(name);
    return value != nullptr && *value != '\0' ? value : nullptr;
  };
  if (char const* const root = variable("SUPERDEX_LAB_CACHE")) {
    return root;
  }
#if defined(_WIN32)
  if (char const* const root = variable("LOCALAPPDATA")) {
    return (fs::path{root} / "superdex_lab").string();
  }
#elif defined(__APPLE__)
  if (char const* const home = variable("HOME")) {
    return (fs::path{home} / "Library" / "Caches" / "superdex_lab").string();
  }
#else
  // The XDG spec has a relative XDG_CACHE_HOME ignored.
  if (char const* const root = variable("XDG_CACHE_HOME"); root && fs::path{root}.is_absolute()) {
    return (fs::path{root} / "superdex_lab").string();
  }
  if (char const* const home = variable("HOME")) {
    return (fs::path{home} / ".cache" / "superdex_lab").string();
  }
#endif
  return (fs::temp_directory_path() / "superdex_lab").string();
}

std::string ResolveAuthorityArtifactPath(
    std::string const& rawPath,
    std::string const& anchorFile,
    std::string const& fallbackDir) {
  if (rawPath.empty()) {
    return {};
  }
  if (rawPath.rfind("//", 0) == 0) {
    std::string const rel = rawPath.substr(2);
    for (std::string const& start : {anchorFile, fallbackDir}) {
      if (start.empty()) {
        continue;
      }
      fs::path cur = fs::path(start);
      std::error_code ec;
      if (fs::is_regular_file(cur, ec)) {
        cur = cur.parent_path();
      }
      cur = fs::weakly_canonical(cur, ec);
      while (!cur.empty()) {
        fs::path const cand = (cur / rel).lexically_normal();
        if (fs::is_regular_file(cand, ec)) {
          return cand.generic_string();
        }
        fs::path const parent = cur.parent_path();
        if (parent == cur) {
          break;
        }
        cur = parent;
      }
    }
  }
  fs::path const p(rawPath);
  if (p.is_absolute()) {
    return p.lexically_normal().generic_string();
  }
  if (!anchorFile.empty()) {
    fs::path const base =
        fs::is_regular_file(anchorFile) ? fs::path(anchorFile).parent_path() : fs::path(anchorFile);
    fs::path const cand = (base / p).lexically_normal();
    std::error_code ec;
    if (fs::exists(cand, ec)) {
      return cand.generic_string();
    }
  }
  if (!fallbackDir.empty()) {
    return (fs::path(fallbackDir) / p).lexically_normal().generic_string();
  }
  return p.lexically_normal().generic_string();
}

std::string NominalModelPath(BotPrefab const& nominal, std::string& error) {
  superdex::Error status;
  std::string const urdf = BoundedUrdf(std::string{SaveToUrdfString(nominal, status).c_str()});
  if (!status.IsOK()) {
    error = "cannot export its model: " + std::string{status.GetDescription()};
    return {};
  }
  char hash[17];
  std::snprintf(hash, sizeof(hash), "%016llx", static_cast<unsigned long long>(Fnv1a(urdf)));
  fs::path const file = fs::path{ControllerModelCache()} / "models" / hash / "robot.urdf";
  if (!WriteOnce(file, urdf, error)) {
    return {};
  }
  return file.string();
}

std::string BoundedUrdf(std::string const& urdf) {
  std::string out;
  out.reserve(urdf.size());
  std::size_t at = 0;
  while (true) {
    std::size_t const open = urdf.find("<joint", at);
    if (open == std::string::npos) {
      break;
    }
    std::size_t const tagEnd = urdf.find('>', open);
    std::size_t const close = urdf.find("</joint>", open);
    if (tagEnd == std::string::npos || close == std::string::npos) {
      break;
    }
    std::string tag = urdf.substr(open, tagEnd - open + 1);
    std::size_t const type = tag.find("type=\"continuous\"");
    out += urdf.substr(at, open - at);
    if (type == std::string::npos) {
      out += urdf.substr(open, close - open);
    } else {
      tag.replace(type, 17, "type=\"revolute\"");
      out += tag;
      out += urdf.substr(tagEnd + 1, close - tagEnd - 1);
      out += R"(<limit effort="-1" velocity="1" lower="-6.283185307179586" )"
             R"(upper="6.283185307179586"/>)";
    }
    at = close;
  }
  out += urdf.substr(at);
  return out;
}

bool SharedIkModel(
    BotScenePrefab const& scene,
    std::string const& rootPath,
    std::string& path,
    std::string& error) {
  superdex::Error status;
  // The spec gives the controlled joints' velocity limits; the model's are placeholders.
  SceneUrdfOptions options;
  options.requireVelocityLimits = false;
  std::string const urdf =
      BoundedUrdf(std::string{SaveBotSceneToUrdfString(scene, rootPath, options, status).c_str()});
  if (!status.IsOK()) {
    return Refuse(
        error, "cannot export the shared IK's model: " + std::string{status.GetDescription()});
  }
  char hash[17];
  std::snprintf(hash, sizeof(hash), "%016llx", static_cast<unsigned long long>(Fnv1a(urdf)));
  fs::path const file = fs::path{ControllerModelCache()} / "models" / hash / "shared_ik.urdf";
  if (!WriteOnce(file, urdf, error)) {
    return false;
  }
  path = file.string();
  MOCHI_LOG("TaskEnv: the shared IK's model %s (the slots' bots, exported together)", path.c_str());
  return true;
}

namespace {

/* The arm part's controller type in `controllers`; empty when the lab names none. */
std::string ArmType(std::unordered_map<std::string, std::string> const& controllers) {
  auto const found = controllers.find("arm");
  return found != controllers.end() ? found->second : std::string{};
}

/* The scene entry's controller that "arm": "scene:<controller>" gives the arm; empty for any other
   arm type. */
std::string SceneArm(std::unordered_map<std::string, std::string> const& controllers) {
  constexpr std::string_view kScene = "scene:";
  std::string const arm = ArmType(controllers);
  return arm.starts_with(kScene) ? arm.substr(kScene.size()) : std::string{};
}

/* The controller type of an end-effector spec key: the key itself, or the part before ':' of
   "<type>:<name>", a further spec of that type in the registry's end effector. */
std::string_view SpecType(std::string const& key) {
  return std::string_view{key}.substr(0, key.find(':'));
}

/* The part types `controllers` choose (see SetUpRegistryControllers): false with `error` set for
   an unknown part or a "scene" given for some parts only; `scene` when the entry keeps its own. */
bool ChooseTypes(
    RobotRoles const& robot,
    std::unordered_map<std::string, std::string> const& controllers,
    bool& scene,
    std::string& effectorType,
    std::string& error) {
  std::string const where = "robot " + robot.name + ": ";
  int scenes = 0;
  for (auto const& [part, type] : controllers) {
    if (part != "arm" && part != "end_effector") {
      return Refuse(
          error, where + "controllers name part '" + part + "'; parts are arm and end_effector");
    }
    scenes += type == "scene" ? 1 : 0;
  }
  scene = scenes > 0;
  if (scene) {
    if (scenes != static_cast<int>(controllers.size()) ||
        (!robot.endEffector.empty() && controllers.size() != 2)) {
      return Refuse(
          error,
          where + "\"scene\" takes all of the scene entry's controllers; give it for every part");
    }
    return true;
  }
  // A robot without an arm (a hand on its mount) has only its end effector's part.
  bool const hasArm = !robot.arm.empty();
  std::string const arm = ArmType(controllers);
  if (!hasArm && !arm.empty()) {
    return Refuse(error, where + "the robot has no arm for an arm controller");
  }
  if (hasArm && arm != "jsc_v3" && arm != "osc_v3" && arm != "actuator" && arm != "idc_jsc" &&
      arm != "shared_ik" && SceneArm(controllers).empty()) {
    return Refuse(
        error,
        where +
            "the arm's controller must be jsc_v3, osc_v3, actuator, idc_jsc, shared_ik, \"scene\" "
            "or \"scene:<controller>\"");
  }
  if (robot.endEffector.empty()) {
    return true;
  }
  std::map<std::string, std::string> const& specs = robot.endEffectorControllers;
  auto const chosen = controllers.find("end_effector");
  effectorType = chosen != controllers.end() ? chosen->second : "";
  if (effectorType.empty()) {
    for (char const* kind : {"width", "joint_pd", "basic_jsc_pd"}) {
      if (specs.contains(kind) && (std::string{kind} == "width") == robot.width.has_value()) {
        effectorType = kind;
        break;
      }
    }
  }
  if (effectorType == "actuator") {
    if (!SceneArm(controllers).empty()) {
      return Refuse(error, where + "an actuator end effector needs a registry arm controller");
    }
    return true;
  }
  if (!specs.contains(effectorType)) {
    return Refuse(error, where + "the end effector has no '" + effectorType + "' controller spec");
  }
  std::string_view const type = SpecType(effectorType);
  if ((type == "width" || type == "joint_pd") && (type == "width") != robot.width.has_value()) {
    return Refuse(error, where + "width drives a gripper and joint_pd a hand");
  }
  if (type != "width" && type != "joint_pd" && !(type == "basic_jsc_pd" && !robot.width)) {
    return Refuse(
        error,
        where + "the end effector's controller '" + effectorType +
            "' must be width, joint_pd, basic_jsc_pd or actuator, or a spec \"<type>:<name>\" of "
            "type width, joint_pd or basic_jsc_pd");
  }
  return true;
}

/* Clears the armature, dry friction and natural damping overrides of `actuators` on the end
   effector's joints, so that those joints keep the bot's own. Returns false and sets `error` when
   an actuator drives both end-effector and other joints. */
bool KeepBotEndEffectorJoints(
    RobotRoles const& robot,
    BotPrefab const& prefab,
    std::vector<DynamicArray<int>> const& matched,
    std::vector<JointActuatorParams>& actuators,
    std::string& error) {
  std::vector<std::string> const& effector = robot.EndEffectorJoints();
  for (std::size_t a = 0; a < actuators.size(); ++a) {
    std::size_t const onEffector =
        static_cast<std::size_t>(std::count_if(matched[a].begin(), matched[a].end(), [&](int j) {
          std::string_view const name{prefab.joints[j].name};
          return std::find(effector.begin(), effector.end(), name) != effector.end();
        }));
    if (onEffector == 0) {
      continue;
    }
    if (onEffector != matched[a].size()) {
      error = "endEffectorJoints \"bot\": actuator " + std::to_string(a) +
          " drives end-effector and other joints";
      return false;
    }
    actuators[a].armature.clear();
    actuators[a].frictionloss.clear();
    actuators[a].viscousDamping.clear();
  }
  return true;
}

/* The robot's actuators (see SetUpRegistryControllers) for its parts' types, with their idc_jsc
   defaults, and the joints of `prefab` each matches. */
bool ChooseActuators(
    RobotRoles const& robot,
    std::unordered_map<std::string, std::string> const& controllers,
    std::string const& effectorType,
    std::string const& armSpecOverrides,
    std::string const& labActuators,
    bool botEndEffectorJoints,
    bool explicitLaws,
    BotPrefab const& prefab,
    Actuators& actuators,
    std::vector<DynamicArray<int>>& matched,
    std::string& error,
    bool skipSharedArmActuators = false) {
  std::string const where = "robot " + robot.name + ": ";
  // An idc_jsc arm is an actuator part on idc_jsc actuators: the registry arm's motors, which
  // carry its effort limits and armature, with the rest from the arm's spec. A shared_ik arm's
  // joints take the same actuators' joint parameters, which no actuator part then drives (skipped
  // on composed slots whose plant joint parameters come from the composed Fitted bot).
  bool const skipArm = skipSharedArmActuators && ArmType(controllers) == "shared_ik";
  bool const inverseDynamics =
      ArmType(controllers) == "idc_jsc" || (!skipArm && ArmType(controllers) == "shared_ik");
  if (!labActuators.empty()) {
    if (!ReadActuators(labActuators, "actuators", std::nullopt, actuators, error)) {
      return false;
    }
  } else {
    if (!skipArm &&
        !ReadActuators(
            robot.armActuators,
            "the arm's actuators",
            ArmType(controllers) == "actuator",
            actuators,
            error)) {
      return Refuse(error, where + error);
    }
    if (inverseDynamics) {
      for (std::size_t a = 0; a < actuators.params.size(); ++a) {
        actuators.params[a].type = JointActuatorType::Pd;
        actuators.inverseDynamics[a].emplace();
      }
    }
    if (!robot.endEffector.empty() &&
        !ReadActuators(
            robot.endEffectorActuators,
            "the end effector's actuators",
            effectorType == "actuator",
            actuators,
            error)) {
      return Refuse(error, where + error);
    }
    if (!robot.endEffector.empty() && effectorType != "actuator") {
      Actuators unused;
      std::string ignored;
      if (ReadActuators(
              robot.endEffectorActuators, "the end effector's actuators", true, unused, ignored) &&
          !unused.params.empty()) {
        MOCHI_LOG_WARNING_ONCE(
            "TaskEnv: robot %s's registry end-effector actuator rows (%zu besides motors) apply "
            "only with \"end_effector\": \"actuator\"; its end effector runs the %s controller",
            robot.name.c_str(),
            unused.params.size(),
            effectorType.c_str());
      }
    }
  }
  if (inverseDynamics &&
      std::none_of(
          actuators.inverseDynamics.begin(), actuators.inverseDynamics.end(), [](auto const& law) {
            return law.has_value();
          })) {
    return Refuse(
        error, where + R"("arm": ")" + ArmType(controllers) + R"(" needs an idc_jsc actuator)");
  }
  if (!MatchedJoints(actuators, prefab, matched, error)) {
    return Refuse(error, where + error);
  }
  if (botEndEffectorJoints &&
      !KeepBotEndEffectorJoints(robot, prefab, matched, actuators.params, error)) {
    return Refuse(error, where + error);
  }
  for (std::size_t a = 0; a < actuators.names.size(); ++a) {
    if (actuators.names[a].empty()) {
      actuators.names[a] = "actuator" + std::to_string(a);
    }
    for (std::size_t b = 0; b < a; ++b) {
      if (actuators.names[b] == actuators.names[a]) {
        return Refuse(error, where + "two actuators are named " + actuators.names[a]);
      }
    }
  }
  for (std::size_t a = 0; a < actuators.params.size(); ++a) {
    if (actuators.inverseDynamics[a] &&
        !InverseDynamicsDefaults(
            robot,
            armSpecOverrides,
            prefab,
            matched[a],
            actuators.params[a],
            *actuators.inverseDynamics[a],
            error)) {
      return Refuse(error, where + error);
    }
    if (!SpecDefaults(robot, armSpecOverrides, prefab, matched[a], actuators, a, error)) {
      return Refuse(error, where + error);
    }
    if (!PerJointFits(actuators, a, matched[a], actuators.labels[a], error)) {
      return Refuse(error, where + error);
    }
    if (explicitLaws) {
      MakeExplicit(actuators.params[a], actuators.inverseDynamics[a]);
    }
  }
  return true;
}

/* The registry's controller of `robot`'s end effector, named "end_effector", for its type
   `effectorType`: width, joint_pd or basic_jsc_pd, or a spec "<type>:<name>" of one of them. */
bool EndEffectorController(
    RobotRoles const& robot,
    std::string const& effectorType,
    BotPrefab const& prefab,
    ControllerEntry& effector,
    std::string& error) {
  std::string const& spec = robot.endEffectorControllers.at(effectorType);
  std::string_view const type = SpecType(effectorType);
  if (type == "width" || type == "joint_pd") {
    return JointPd(
        "end_effector",
        spec,
        robot.EndEffectorJoints(),
        robot.armJoints,
        robot.width,
        prefab,
        effector,
        error);
  }
  return BasicJscPd("end_effector", spec, robot.handJoints, prefab, effector, error);
}

/* The controllers of a robot whose arm runs `entry`'s controller `name` ("arm": "scene:<name>"):
   that one, named "arm", in place of all of the entry's, and the registry's end-effector
   controller of type `effectorType`. */
bool SceneArmControllers(
    RobotRoles const& robot,
    std::string const& name,
    std::string const& effectorType,
    BotPrefab const& prefab,
    BotEntry& entry,
    std::string& error) {
  auto const found =
      std::find_if(entry.controllers.begin(), entry.controllers.end(), [&name](auto const& c) {
        return c.name.c_str() == name;
      });
  if (found == entry.controllers.end()) {
    return Refuse(
        error,
        "robot " + robot.name + ": \"scene:" + name + "\" names no controller of " +
            entry.name.c_str());
  }
  DynamicArray<ControllerEntry> entries;
  entries.push_back(*found);
  entries.back().name = DynamicString{"arm"};
  if (!robot.endEffector.empty()) {
    ControllerEntry effector;
    if (!EndEffectorController(robot, effectorType, prefab, effector, error)) {
      return false;
    }
    entries.push_back(std::move(effector));
  }
  entry.controllers = std::move(entries);
  return true;
}

} // namespace

bool EditRegistryPrefab(
    RobotRoles const& robot,
    std::unordered_map<std::string, std::string> const& controllers,
    std::string const& armSpecOverrides,
    std::string const& labActuators,
    bool botEndEffectorJoints,
    BotPrefab& prefab,
    std::string& error) {
  bool scene = false;
  std::string effectorType;
  if (!ChooseTypes(robot, controllers, scene, effectorType, error)) {
    return false;
  }
  if (scene) {
    return true;
  }
  bool const sceneArm = !SceneArm(controllers).empty();
  std::string_view const type = SpecType(effectorType);
  if ((type == "width" || type == "joint_pd") &&
      !JointPdPrefab(
          robot.endEffectorControllers.at(effectorType),
          robot.EndEffectorJoints(),
          prefab,
          error)) {
    return false;
  }
  // A scene arm keeps the bot's own joint parameters, as "scene" does.
  if (sceneArm) {
    return true;
  }
  Actuators actuators;
  std::vector<DynamicArray<int>> matched;
  if (!ChooseActuators(
          robot,
          controllers,
          effectorType,
          armSpecOverrides,
          labActuators,
          botEndEffectorJoints,
          /*explicitLaws=*/false,
          prefab,
          actuators,
          matched,
          error)) {
    return false;
  }
  WriteJointParameters(actuators.params, matched, prefab);
  return true;
}

std::map<std::string, std::string> RegistryControllerSources(
    RobotRoles const& robot,
    std::unordered_map<std::string, std::string> const& controllers) {
  bool scene = false;
  std::string effectorType;
  std::string ignored;
  std::map<std::string, std::string> sources;
  if (!ChooseTypes(robot, controllers, scene, effectorType, ignored)) {
    return sources;
  }
  if (scene) {
    sources["arm"] = sources["end_effector"] = "scene";
    return sources;
  }
  if (!robot.arm.empty()) {
    std::string const arm = ArmType(controllers);
    sources["arm"] = arm.empty()        ? std::string{"registry default: jsc_v3"}
        : SceneArm(controllers).empty() ? "lab: " + arm
                                        : "lab: " + arm + " (the scene entry's controller)";
  }
  if (!robot.endEffector.empty()) {
    std::string source =
        (controllers.contains("end_effector") ? "lab: " : "registry default: ") + effectorType;
    if (auto const spec = robot.endEffectorControllers.find(effectorType);
        spec != robot.endEffectorControllers.end()) {
      source += ", spec " + spec->second;
    }
    sources["end_effector"] = std::move(source);
  }
  return sources;
}

bool NominalModel(
    RobotRoles const* robot,
    BotPrefab const& prefab,
    std::string& path,
    std::string& error) {
  MOCHI_LOG("TaskEnv: the robot driver's gravity model, from the robot as built:");
  return ControllerModel(robot != nullptr ? *robot : RobotRoles{}, prefab, path, error);
}

bool SetUpRegistryControllers(
    RobotRoles const& robot,
    std::unordered_map<std::string, std::string> const& controllers,
    std::string const& armFilter,
    std::string const& armSpecOverrides,
    std::string const& actuators,
    std::set<std::string> const& referenceParts,
    bool botEndEffectorJoints,
    bool explicitLaws,
    bool explicitMode,
    std::string const& driverModel,
    BotPrefab const& prefab,
    BotEntry& entry,
    std::vector<ActuatorLimits>& limits,
    ArmJscV3Binding& armBinding,
    std::string& error,
    bool skipSharedArmActuators,
    bool deferSharedModel) {
  limits.clear();
  armBinding = {};
  bool scene = false;
  std::string effectorType;
  if (!ChooseTypes(robot, controllers, scene, effectorType, error)) {
    return false;
  }
  if (scene) {
    return true;
  }
  if (std::string const sceneArm = SceneArm(controllers); !sceneArm.empty()) {
    return SceneArmControllers(robot, sceneArm, effectorType, prefab, entry, error);
  }
  // An idc_jsc arm is an actuator part on idc_jsc actuators.
  std::string const armType = ArmType(controllers);
  bool armPart = armType == "actuator" || armType == "idc_jsc";
  // A shared_ik arm is the lab's shared IK's (see SharedIk): its actuators only set its joints'
  // parameters (EditRegistryPrefab).
  bool const sharedArm = armType == "shared_ik";
  bool const effectorPart = effectorType == "actuator";
  // Each joint's part, for the actuators.
  std::map<std::string, std::string> partOf;
  for (std::string const& joint : robot.armJoints) {
    partOf[joint] = "arm";
  }
  if (!robot.endEffector.empty()) {
    for (std::string const& joint : robot.EndEffectorJoints()) {
      partOf[joint] = "end_effector";
    }
  }
  auto const isActuatorPart = [&](std::string const& part) {
    return (part == "arm" && armPart) || (part == "end_effector" && effectorPart);
  };
  Actuators chosen;
  std::vector<DynamicArray<int>> matched;
  if (!ChooseActuators(
          robot,
          controllers,
          effectorType,
          armSpecOverrides,
          actuators,
          botEndEffectorJoints,
          explicitLaws,
          prefab,
          chosen,
          matched,
          error,
          skipSharedArmActuators)) {
    return false;
  }
  // An explicit-mode inverse_dynamics arm is the arm's JSC_V3 in setpoint mode, on motors.
  picojson::object armLaw;
  if (explicitMode && armPart && !ExplicitArm(robot, prefab, matched, chosen, armLaw, error)) {
    return Refuse(error, "robot " + robot.name + ": " + error);
  }
  bool const explicitArm = !armLaw.empty();
  armPart = armPart && !explicitArm;
  Actuators motors;
  std::map<std::string, picojson::array> partActuators;
  std::map<std::string, std::string> actuatorOf;
  for (std::size_t a = 0; a < chosen.params.size(); ++a) {
    std::string const& where = chosen.labels[a];
    bool const motor = chosen.params[a].type == JointActuatorType::Motor;
    DynamicArray<real> const& gear = chosen.params[a].gear;
    if (motor && std::any_of(gear.begin(), gear.end(), [](real g) { return g != 1_r; })) {
      return Refuse(
          error,
          where +
              ": a motor only sets up a jsc_v3 arm's effort limits and armature; no stage "
              "applies a gear other than 1");
    }
    if (sharedArm && std::all_of(matched[a].begin(), matched[a].end(), [&](int j) {
          auto const owner = partOf.find(prefab.joints[j].name.c_str());
          return owner != partOf.end() && owner->second == "arm";
        })) {
      continue;
    }
    std::string part;
    for (int const j : matched[a]) {
      std::string const joint{prefab.joints[j].name.c_str()};
      if (auto const other = actuatorOf.find(joint); other != actuatorOf.end()) {
        return Refuse(error, where + " and " + other->second + " both drive joint " + joint);
      }
      actuatorOf[joint] = where;
      auto const owner = partOf.find(joint);
      if (owner == partOf.end()) {
        return Refuse(error, where + " drives joint " + joint + ", which no controller drives");
      }
      if (!part.empty() && owner->second != part) {
        return Refuse(error, where + " drives joints of both the arm and the end effector");
      }
      part = owner->second;
      if (motor && part != "arm") {
        return Refuse(
            error,
            where + ": a motor sets up a jsc_v3 arm; joint " + joint + " belongs to the " + part);
      }
      if (motor && armPart) {
        return Refuse(
            error,
            where + ": a motor sets up a jsc_v3 arm, but joint " + joint +
                " belongs to actuator part arm");
      }
      if (!motor && !isActuatorPart(part)) {
        return Refuse(
            error,
            where +
                ": a position, pd, ideal_pd or idc_jsc actuator takes its targets directly; give "
                "joint " +
                joint + "'s part the controller type actuator");
      }
    }
    limits.push_back(LimitsOf(chosen, a, matched[a], prefab, motor));
    if (motor) {
      motors.params.push_back(chosen.params[a]);
      motors.json.push_back(chosen.json[a]);
      motors.labels.push_back(where);
      motors.names.push_back(chosen.names[a]);
    } else {
      picojson::value spec =
          ActuatorSpec(chosen.names[a], where, chosen.params[a], chosen.effortScale[a]);
      if (std::optional<RobotInverseDynamics> const& law = chosen.inverseDynamics[a]) {
        std::string model;
        if (!deferSharedModel && !ControllerModel(robot, prefab, model, error)) {
          return false;
        }
        picojson::object& fields = spec.get<picojson::object>();
        fields["type"] = picojson::value{
            law->law == robotics::InverseDynamicsLaw::GravityPd ? "pd_gravity_comp" : "idc_jsc"};
        fields.erase("stiffness");
        fields.erase("damping");
        fields.erase("gear");
        fields["kp"] = JsonArray(law->kp);
        fields["kd"] = JsonArray(law->kd);
        fields["velocityFeedForward"] = picojson::value{law->velocityFeedForward.value_or(true)};
        fields["accelerationFeedForward"] =
            picojson::value{law->accelerationFeedForward.value_or(true)};
        fields["explicitLaw"] = picojson::value{law->explicitLaw};
        fields["gravityCompensation"] = picojson::value{driverModel.empty()};
        fields["modelPath"] =
            picojson::value{deferSharedModel ? std::string(kDeferredSharedModelPath) : model};
      }
      partActuators[part].push_back(std::move(spec));
    }
  }
  for (auto const& [joint, part] : partOf) {
    if (isActuatorPart(part) && !actuatorOf.contains(joint)) {
      return Refuse(
          error,
          "joint " + joint + " of actuator part " + part +
              " needs a position, pd, ideal_pd or idc_jsc actuator");
    }
  }
  // An actuator part: a LAB_JOINT_ACTUATORS on its joints with its actuators.
  auto const actuatorPart = [&](std::string const& part, std::vector<std::string> const& joints) {
    picojson::object args;
    args["joints"] = JsonArray(joints);
    args["actuators"] = picojson::value{partActuators[part]};
    if (referenceParts.contains(part)) {
      args["floatInput"] = picojson::value{"reference"};
    }
    ControllerEntry partEntry;
    partEntry.type = DynamicString{kLabJointActuators};
    partEntry.name = DynamicString{part.c_str()};
    partEntry.initArgs = DynamicString{picojson::value{args}.serialize().c_str()};
    return partEntry;
  };
  DynamicArray<ControllerEntry> entries;
  if (armPart) {
    entries.push_back(actuatorPart("arm", robot.armJoints));
  } else if (sharedArm) {
    picojson::object args;
    args["joints"] = JsonArray(robot.armJoints);
    ControllerEntry arm;
    arm.type = DynamicString{kLabSharedIkArm};
    arm.name = DynamicString{"arm"};
    arm.initArgs = DynamicString{picojson::value{args}.serialize().c_str()};
    entries.push_back(std::move(arm));
  } else if (!robot.arm.empty()) {
    ControllerEntry arm;
    if (armType == "osc_v3") {
      if (!OscV3(
              robot,
              armSpecOverrides,
              motors,
              prefab,
              driverModel.empty() ? std::string{"full"} : std::string{"none"},
              arm,
              armBinding,
              error,
              deferSharedModel)) {
        return false;
      }
    } else if (!JscV3(
                   robot,
                   explicitArm ? std::string{"none"} : armFilter,
                   armSpecOverrides,
                   motors,
                   referenceParts.contains("arm") && (explicitArm || armFilter == "none"),
                   prefab,
                   armLaw,
                   driverModel.empty() ? std::string{"full"} : std::string{"none"},
                   arm,
                   armBinding,
                   error,
                   deferSharedModel)) {
      return false;
    }
    entries.push_back(std::move(arm));
  }
  if (effectorPart) {
    entries.push_back(actuatorPart("end_effector", robot.EndEffectorJoints()));
    std::vector<std::string> taken = robot.armJoints;
    for (std::string const& joint : robot.EndEffectorJoints()) {
      taken.push_back(joint);
    }
    ControllerEntry passive;
    if (!PassiveJointPd(taken, prefab, passive, error)) {
      return false;
    }
    if (!passive.name.empty()) {
      entries.push_back(std::move(passive));
    }
  } else if (!robot.endEffector.empty()) {
    ControllerEntry effector;
    if (!EndEffectorController(robot, effectorType, prefab, effector, error)) {
      return false;
    }
    WarnNativeDamping(explicitLaws, "end_effector");
    entries.push_back(std::move(effector));
  }
  entry.controllers = std::move(entries);
  return true;
}

bool ExplicitJscV3Arm(
    std::unordered_map<std::string, std::string> const& controllers,
    std::string const& actuatorMode,
    std::string const& actuators) {
  auto const arm = controllers.find("arm");
  if (actuatorMode != "explicit" || arm == controllers.end()) {
    return false;
  }
  if (arm->second == "idc_jsc") {
    return true;
  }
  std::vector<RobotActuator> parsed;
  std::string ignored;
  return arm->second == "actuator" && ParseActuators(actuators, parsed, ignored) &&
      std::any_of(parsed.begin(), parsed.end(), [](RobotActuator const& a) {
           return a.inverseDynamics &&
               a.inverseDynamics->law == robotics::InverseDynamicsLaw::InverseDynamics;
         });
}

bool SetUpSceneActuatorParts(
    std::unordered_map<std::string, std::string> const& controllers,
    std::string const& actuators,
    std::set<std::string> const& referenceParts,
    bool explicitLaws,
    BotPrefab const& prefab,
    BotEntry& entry,
    std::vector<ActuatorLimits>& limits,
    std::string& error) {
  limits.clear();
  std::map<std::string, std::pair<int, int>> dofs;
  if (!JointDofs(prefab, dofs, error)) {
    return false;
  }
  // Each part's scene entry and joints, and each joint's part.
  std::map<std::string, ControllerEntry*> partEntries;
  std::map<std::string, std::vector<std::string>> partJoints;
  std::map<std::string, std::string> partOf;
  for (auto const& [part, type] : controllers) {
    // "actuator" binds the scene controller of the part's name; "actuator:<name>" that one.
    constexpr std::string_view kRenamed = "actuator:";
    if (type != "actuator" && !(type.starts_with(kRenamed) && type.size() > kRenamed.size())) {
      return Refuse(
          error,
          "controllers." + part +
              ": without a robots registry, a scene controller can only become an actuator part");
    }
    std::string const sceneName = type == "actuator" ? part : type.substr(kRenamed.size());
    auto const named = [&entry](std::string const& name) {
      return std::find_if(
          entry.controllers.begin(), entry.controllers.end(), [&name](ControllerEntry& c) {
            return c.name.c_str() == name;
          });
    };
    auto const found = named(sceneName);
    if (found == entry.controllers.end()) {
      return Refuse(
          error,
          "slot controllers name " + sceneName + ", which is not a controller of " +
              entry.name.c_str());
    }
    if (sceneName != part && named(part) != entry.controllers.end()) {
      return Refuse(
          error,
          "controllers." + part + ": " + entry.name.c_str() + " already has a controller " + part);
    }
    if (std::string_view{found->type.c_str()} != kLabJointPd) {
      return Refuse(
          error,
          std::string{entry.name.c_str()} + "'s controller " + part + " is a " +
              found->type.c_str() + "; only a " + std::string{kLabJointPd} +
              " can become an actuator part");
    }
    std::vector<std::string>& joints = partJoints[part];
    if (!found->initArgs.empty()) {
      superdex::Error status;
      auto const args =
          robotics::LoadParamsFromPathOrJson<LabJointPdInitArgs>(found->initArgs.c_str(), status);
      if (!status.IsOK()) {
        return Refuse(error, part + "'s init args: " + status.GetDescription());
      }
      if (!args.closure.open.empty() || !args.closure.closed.empty()) {
        return Refuse(error, part + " takes a closure, so it cannot become an actuator part");
      }
      for (DynamicString const& joint : args.joints) {
        joints.emplace_back(joint.c_str());
      }
    }
    if (joints.empty()) {
      for (auto const& [joint, range] : dofs) {
        joints.push_back(joint);
      }
    }
    for (std::string const& joint : joints) {
      if (auto const other = partOf.find(joint); other != partOf.end()) {
        return Refuse(
            error, "actuator parts " + other->second + " and " + part + " share " + joint);
      }
      partOf[joint] = part;
    }
    partEntries[part] = &*found;
  }
  Actuators chosen;
  std::vector<DynamicArray<int>> matched;
  if (!ReadActuators(actuators, "actuators", std::nullopt, chosen, error) ||
      !MatchedJoints(chosen, prefab, matched, error)) {
    return false;
  }
  std::map<std::string, picojson::array> partActuators;
  std::set<std::string> names;
  std::set<std::string> driven;
  for (std::size_t a = 0; a < chosen.params.size(); ++a) {
    std::string const& where = chosen.labels[a];
    std::string const name =
        chosen.names[a].empty() ? "actuator" + std::to_string(a) : chosen.names[a];
    if (!names.insert(name).second) {
      return Refuse(error, "two actuators are named " + name);
    }
    if (chosen.params[a].type == JointActuatorType::Motor) {
      return Refuse(
          error, where + ": a motor takes a controller's effort, not an actuator part's targets");
    }
    if (chosen.inverseDynamics[a]) {
      return Refuse(error, where + ": an idc_jsc actuator needs a robots registry's arm model");
    }
    if (chosen.effortScaleFromSpec[a]) {
      return Refuse(error, where + ": effortScale \"spec\" needs a registry robot's arm spec");
    }
    if (chosen.constraintsFromSpec[a]) {
      return Refuse(error, where + ": constraints \"spec\" needs a registry robot's arm spec");
    }
    if (!PerJointFits(chosen, a, matched[a], where, error)) {
      return false;
    }
    if (explicitLaws) {
      MakeExplicit(chosen.params[a], chosen.inverseDynamics[a]);
    }
    std::string part;
    for (int const j : matched[a]) {
      std::string const joint{prefab.joints[j].name.c_str()};
      auto const owner = partOf.find(joint);
      if (owner == partOf.end()) {
        return Refuse(error, where + " drives joint " + joint + ", which no actuator part holds");
      }
      if (!part.empty() && owner->second != part) {
        return Refuse(error, where + " drives joints of two actuator parts");
      }
      if (!driven.insert(joint).second) {
        return Refuse(error, where + " and another actuator both drive joint " + joint);
      }
      part = owner->second;
    }
    if (!part.empty()) {
      partActuators[part].push_back(
          ActuatorSpec(name, where, chosen.params[a], chosen.effortScale[a]));
      limits.push_back(LimitsOf(chosen, a, matched[a], prefab, /*motor=*/false));
      limits.back().name = name;
    }
  }
  for (auto const& [joint, part] : partOf) {
    if (!driven.contains(joint)) {
      return Refuse(
          error,
          "joint " + joint + " of actuator part " + part +
              " needs a position, pd, ideal_pd or idc_jsc actuator");
    }
  }
  for (auto const& [part, partEntry] : partEntries) {
    picojson::object args;
    args["joints"] = JsonArray(partJoints[part]);
    args["actuators"] = picojson::value{partActuators[part]};
    if (referenceParts.contains(part)) {
      args["floatInput"] = picojson::value{"reference"};
    }
    partEntry->name = DynamicString{part.c_str()};
    partEntry->type = DynamicString{kLabJointActuators};
    partEntry->params = DynamicString{};
    partEntry->initArgs = DynamicString{picojson::value{args}.serialize().c_str()};
  }
  for (ControllerEntry const& controller : entry.controllers) {
    if (std::string_view{controller.type.c_str()} != kLabJointActuators) {
      WarnNativeDamping(explicitLaws, controller.name.c_str());
    }
  }
  return true;
}

bool EditScenePrefab(std::string const& actuators, BotPrefab& prefab, std::string& error) {
  Actuators chosen;
  std::vector<DynamicArray<int>> matched;
  if (!ReadActuators(actuators, "actuators", std::nullopt, chosen, error) ||
      !MatchedJoints(chosen, prefab, matched, error)) {
    return false;
  }
  for (std::size_t a = 0; a < chosen.params.size(); ++a) {
    if (!PerJointFits(chosen, a, matched[a], "actuators", error)) {
      return false;
    }
  }
  WriteJointParameters(chosen.params, matched, prefab);
  return true;
}

bool ParseActuators(
    std::string const& json,
    std::vector<RobotActuator>& actuators,
    std::string& error) {
  actuators.clear();
  if (json.empty()) {
    return true;
  }
  picojson::value root;
  std::string parseError;
  picojson::parse(root, json.begin(), json.end(), &parseError);
  if (!parseError.empty() || !root.is<picojson::array>()) {
    return Refuse(error, "actuators must be a list of actuators");
  }
  for (picojson::value const& entry : root.get<picojson::array>()) {
    std::string const where = "actuators[" + std::to_string(actuators.size()) + "]";
    if (!entry.is<picojson::object>()) {
      return Refuse(error, where + " must be an object");
    }
    RobotActuator actuator;
    JointActuatorParams& params = actuator.params;
    picojson::object const& object = entry.get<picojson::object>();
    auto const typeField = object.find("type");
    auto const lawField = object.find("law");
    if (typeField != object.end() && lawField != object.end()) {
      return Refuse(error, where + " takes a law or a type, not both");
    }
    std::string lawType;
    if (lawField != object.end()) {
      auto const typed = lawField->second.is<std::string>()
          ? kLawTypes.find(lawField->second.get<std::string>())
          : kLawTypes.end();
      if (typed == kLawTypes.end()) {
        return Refuse(
            error, where + "'s law must be position, pd, inverse_dynamics, gravity_pd or motor");
      }
      lawType = typed->second;
      actuator.fromLaw = true;
    }
    std::string const typeName = typeField != object.end() && typeField->second.is<std::string>()
        ? typeField->second.get<std::string>()
        : lawType;
    bool const gravityPd = typeName == "pd_gravity_comp";
    bool const inverseDynamics = typeName == "idc_jsc" || gravityPd;
    RobotInverseDynamics law;
    bool typed = inverseDynamics;
    for (auto const& [key, value] : object) {
      std::map<std::string_view, DynamicArray<real>*> reals{
          {"effortLimit", &params.effortLimit},
          {"armature", &params.armature},
          {"frictionloss", &params.frictionloss},
          {"viscousDamping", &params.viscousDamping}};
      if (gravityPd) {
        reals.insert({{"stiffness", &law.kp}, {"damping", &law.kd}});
      } else if (inverseDynamics) {
        reals.insert({{"kp", &law.kp}, {"kd", &law.kd}});
      } else {
        reals.insert(
            {{"stiffness", &params.stiffness},
             {"damping", &params.damping},
             {"gear", &params.gear}});
      }
      std::map<std::string_view, std::function<void(bool)>> const flags{
          {"velocityFeedForward", [&law](bool v) { law.velocityFeedForward = v; }},
          {"accelerationFeedForward", [&law](bool v) { law.accelerationFeedForward = v; }},
          {"explicit", [&law](bool v) { law.explicitLaw = v; }}};
      bool fits = false;
      if (key == "name" && value.is<std::string>()) {
        fits = true;
        actuator.name = value.get<std::string>();
      } else if (key == "joints" && value.is<picojson::array>()) {
        fits = true;
        for (picojson::value const& joint : value.get<picojson::array>()) {
          fits = fits && joint.is<std::string>();
          if (fits) {
            params.joints.push_back(DynamicString{joint.get<std::string>().c_str()});
          }
        }
      } else if ((key == "type" || key == "law") && value.is<std::string>()) {
        auto const kind = kActuatorTypes.find(key == "law" ? lawType : value.get<std::string>());
        fits = true;
        if (kind != kActuatorTypes.end()) {
          typed = true;
          params.type = kind->second;
        }
      } else if (auto const field = reals.find(key); field != reals.end()) {
        fits = ReadReals(value, *field->second);
      } else if (key == "constraints") {
        fits = ReadConstraints(value, actuator);
      } else if (key == "effortScale") {
        if (value.is<std::string>()) {
          fits = value.get<std::string>() == "spec";
          actuator.effortScaleFromSpec = fits;
        } else {
          fits = ReadReals(value, actuator.effortScale) &&
              std::all_of(actuator.effortScale.begin(), actuator.effortScale.end(), [](real s) {
                   return s > 0_r && s <= 1_r;
                 });
        }
      } else if (auto const flag = flags.find(key); inverseDynamics && flag != flags.end()) {
        fits = value.is<bool>();
        if (fits) {
          flag->second(value.get<bool>());
        }
      } else {
        return Refuse(error, where + "." + key + ": unknown key");
      }
      if (!fits) {
        return Refuse(error, where + "." + key + ": does not fit");
      }
    }
    if (params.joints.empty() || !typed) {
      return Refuse(
          error,
          where +
              " needs joints and a type: motor, position, pd, ideal_pd, idc_jsc or pd_gravity_comp");
    }
    if (gravityPd) {
      if (law.kp.empty() || law.kd.empty()) {
        return Refuse(error, where + ": a pd_gravity_comp actuator needs stiffness and damping");
      }
      law.law = robotics::InverseDynamicsLaw::GravityPd;
    }
    if (inverseDynamics) {
      params.type = JointActuatorType::Pd;
      actuator.inverseDynamics = std::move(law);
    }
    actuators.push_back(std::move(actuator));
  }
  return true;
}

std::vector<RobotActuator> ExplicitActuators(std::vector<RobotActuator> actuators) {
  for (RobotActuator& actuator : actuators) {
    MakeExplicit(actuator.params, actuator.inverseDynamics);
  }
  return actuators;
}

bool ArmJointFilter(
    RobotRoles const& robot,
    std::string const& armSpecOverrides,
    control::JointTrajectoryFilterConfig& out,
    std::string& error) {
  auto const spec = robot.armControllers.find("jsc_v3");
  auto const ik = robot.armControllers.find("ik_jsc");
  picojson::object overrides;
  std::string path;
  if (spec != robot.armControllers.end()) {
    path = spec->second;
  } else if (ik != robot.armControllers.end() && robot.jointFilter.size() == 3) {
    path = ik->second;
    picojson::object filter;
    filter["max_velocity"] = picojson::value{robot.jointFilter[0]};
    filter["max_acceleration"] = picojson::value{robot.jointFilter[1]};
    filter["max_jerk"] = picojson::value{robot.jointFilter[2]};
    picojson::object jsc;
    jsc["ik"] = picojson::value{};
    jsc["filter"] = picojson::value{filter};
    jsc["setpoint_mode"] = picojson::value{false};
    overrides["jsc"] = picojson::value{jsc};
  } else {
    return Refuse(
        error,
        "robot " + robot.name + "'s arm has no joint trajectory filter limits to default to");
  }
  if (!armSpecOverrides.empty()) {
    picojson::value patch;
    std::string parseError;
    picojson::parse(patch, armSpecOverrides.begin(), armSpecOverrides.end(), &parseError);
    if (!parseError.empty() || !patch.is<picojson::object>()) {
      return Refuse(error, "robot " + robot.name + "'s armSpecOverrides is not an object");
    }
    ComposePatch(overrides, patch.get<picojson::object>());
  }
  std::ifstream file{path};
  if (!file) {
    return Refuse(error, path + ": cannot open arm JSC spec");
  }
  std::stringstream text;
  text << file.rdbuf();
  std::string specError;
  std::optional<std::string> const json =
      control::MergeControllerSpec(text.str(), picojson::value{overrides}.serialize(), specError);
  std::optional<control::ControllerSpec> const parsed = json
      ? control::ParseControllerSpec(*json, static_cast<int>(robot.armJoints.size()), specError)
      : std::nullopt;
  auto const* jsc =
      parsed ? std::get_if<control::JointSpaceControllerConfig>(&parsed->controller) : nullptr;
  if (jsc == nullptr || jsc->filter.maxVelocity.size() == 0) {
    return Refuse(error, path + ": no joint trajectory filter to default to (" + specError + ")");
  }
  out = jsc->filter;
  return true;
}

namespace {

/* Sets `set`'s values on the entries of `list` (a JSON actuator list, empty for none) that drive
   arm joints of `robot`, one per arm joint each drives, in arm order. */
bool ArmatureOnArmActuators(
    RobotRoles const& robot,
    std::vector<double> const& set,
    std::string& list,
    std::string& error) {
  if (list.empty()) {
    return true;
  }
  picojson::value parsed;
  std::string parseError;
  picojson::parse(parsed, list.begin(), list.end(), &parseError);
  if (!parseError.empty() || !parsed.is<picojson::array>()) {
    return Refuse(error, "actuators must be a JSON list");
  }
  for (picojson::value& entry : parsed.get<picojson::array>()) {
    if (!entry.is<picojson::object>()) {
      continue;
    }
    picojson::object& actuator = entry.get<picojson::object>();
    auto const joints = actuator.find("joints");
    if (joints == actuator.end() || !joints->second.is<picojson::array>()) {
      continue;
    }
    picojson::array values;
    for (std::size_t i = 0; i < robot.armJoints.size(); ++i) {
      for (picojson::value const& pattern : joints->second.get<picojson::array>()) {
        if (!pattern.is<std::string>()) {
          continue;
        }
        std::optional<bool> const match =
            superdex::robotics::MatchJointName(pattern.get<std::string>(), robot.armJoints[i]);
        if (!match) {
          return Refuse(
              error, "actuators: '" + pattern.get<std::string>() + "' is not a regular expression");
        }
        if (*match) {
          values.emplace_back(set[i]);
          break;
        }
      }
    }
    if (!values.empty()) {
      actuator["armature"] = picojson::value{values};
    }
  }
  list = parsed.serialize();
  return true;
}

} // namespace

bool PinArmature(
    RobotRoles& robot,
    std::string const& name,
    bool named,
    BotPrefab& prefab,
    std::vector<std::string*> const& specOverrides,
    std::string& error) {
  auto const set = robot.armatures.find(name);
  if (set == robot.armatures.end()) {
    return Refuse(error, "robot " + robot.name + "'s arm has no armature " + name);
  }
  for (std::size_t i = 0; i < robot.armJoints.size(); ++i) {
    for (BotJointPrefab& joint : prefab.joints) {
      if (robot.armJoints[i] == joint.name.c_str()) {
        joint.inertia = static_cast<real>(set->second[i]);
      }
    }
  }
  if (!ArmatureOnArmActuators(robot, set->second, robot.armActuators, error)) {
    return false;
  }
  for (std::string* const overrides : named ? specOverrides : std::vector<std::string*>{}) {
    picojson::value parsed{picojson::object{}};
    std::string parseError;
    if (!overrides->empty()) {
      picojson::parse(parsed, overrides->begin(), overrides->end(), &parseError);
    }
    if (!parseError.empty() || !parsed.is<picojson::object>()) {
      return Refuse(error, "a spec override must be a JSON object");
    }
    picojson::object& patch = parsed.get<picojson::object>();
    if (patch.contains("armature")) {
      return Refuse(error, "robot.armature " + name + " and a spec override both set the armature");
    }
    picojson::array values(set->second.begin(), set->second.end());
    patch["armature"] = picojson::value{values};
    *overrides = picojson::value{patch}.serialize();
  }
  return true;
}

bool PinFriction(
    RobotRoles const& robot,
    std::string const& name,
    BotPrefab& prefab,
    std::string& error) {
  auto const set = robot.frictions.find(name);
  if (set == robot.frictions.end()) {
    return Refuse(error, "robot " + robot.name + "'s arm has no friction " + name);
  }
  for (std::size_t i = 0; i < robot.armJoints.size(); ++i) {
    for (BotJointPrefab& joint : prefab.joints) {
      if (robot.armJoints[i] == joint.name.c_str()) {
        joint.friction.coulomb = static_cast<real>(set->second.coulomb[i]);
        joint.friction.viscous = static_cast<real>(set->second.viscous[i]);
      }
    }
  }
  return true;
}

namespace {

bool EigenToJsonArray(
    Eigen::VectorXd const& v,
    std::string_view fieldName,
    picojson::value& out,
    std::string& error) {
  picojson::array arr;
  arr.reserve(static_cast<std::size_t>(v.size()));
  for (Eigen::Index i = 0; i < v.size(); ++i) {
    if (!std::isfinite(v[i])) {
      return Refuse(
          error,
          "non-finite value in '" + std::string{fieldName} + "' (joint " + std::to_string(i) +
              ") cannot be serialized to controller spec JSON");
    }
    arr.emplace_back(v[i]);
  }
  out = picojson::value{arr};
  return true;
}

bool CouplingsToJsonArray(
    std::vector<control::JointCoupling> const& couplings,
    picojson::value& out,
    std::string& error) {
  picojson::array arr;
  arr.reserve(couplings.size());
  for (std::size_t i = 0; i < couplings.size(); ++i) {
    control::JointCoupling const& c = couplings[i];
    if (!std::isfinite(c.intercept) || !std::isfinite(c.slope) || !std::isfinite(c.margin) ||
        !std::isfinite(c.influence) || !std::isfinite(c.maxApproachSpeed)) {
      return Refuse(
          error,
          "non-finite value in 'couplings[" + std::to_string(i) +
              "]' cannot be serialized to controller spec JSON");
    }
    arr.emplace_back(
        picojson::object{
            {"first", picojson::value{static_cast<double>(c.first)}},
            {"second", picojson::value{static_cast<double>(c.second)}},
            {"intercept", picojson::value{c.intercept}},
            {"slope", picojson::value{c.slope}},
            {"margin", picojson::value{c.margin}},
            {"influence", picojson::value{c.influence}},
            {"max_approach_speed", picojson::value{c.maxApproachSpeed}}});
  }
  out = picojson::value{arr};
  return true;
}

bool VectorsClose(Eigen::VectorXd const& a, Eigen::VectorXd const& b, double tol = 1e-6) {
  if (a.size() != b.size()) {
    return false;
  }
  for (Eigen::Index i = 0; i < a.size(); ++i) {
    if (a[i] == b[i]) {
      continue; // Exact match, including +inf == +inf and -inf == -inf (never NaN).
    }
    if (!std::isfinite(a[i]) || !std::isfinite(b[i]) || std::abs(a[i] - b[i]) > tol) {
      return false;
    }
  }
  return true;
}

void AppendCouplings(
    std::vector<control::JointCoupling> const& src,
    int32_t jointOffset,
    std::vector<control::DiffIkJointCoupling>& dst) {
  for (control::JointCoupling const& c : src) {
    dst.push_back(
        control::DiffIkJointCoupling{
            .first = c.first + jointOffset,
            .second = c.second + jointOffset,
            .intercept = c.intercept,
            .slope = c.slope,
            .margin = c.margin,
            .influence = c.influence,
            .maxApproachSpeed = c.maxApproachSpeed});
  }
}

struct ArmIkBuildInput {
  std::shared_ptr<control::RobotModel const> model;
  std::string baseLinkName;
  std::string tcpFrameName;
  std::string modelLabel;
  std::vector<control::JointCoupling> couplings;
  control::CollisionGeometry const* composedCollision = nullptr;
  bool collisionRowPerLinkPair = false;
  bool collisionCullByLinkSpheres = false;
  std::string modelError;
};

bool HasNestedCouplings(picojson::object const& obj) {
  auto const jIt = obj.find("jsc");
  if (jIt == obj.end() || !jIt->second.is<picojson::object>()) {
    return false;
  }
  auto const& jObj = jIt->second.get<picojson::object>();
  auto const iIt = jObj.find("ik");
  if (iIt == jObj.end() || !iIt->second.is<picojson::object>()) {
    return false;
  }
  auto const& iObj = iIt->second.get<picojson::object>();
  auto const jlIt = iObj.find("joint_limits");
  return jlIt != iObj.end() && jlIt->second.is<picojson::object>() &&
      jlIt->second.get<picojson::object>().contains("couplings");
}

bool HasNestedCouplingsJson(std::string_view text) {
  if (text.empty()) {
    return false;
  }
  picojson::value doc;
  std::string err;
  picojson::parse(doc, text.begin(), text.end(), &err);
  return err.empty() && doc.is<picojson::object>() &&
      HasNestedCouplings(doc.get<picojson::object>());
}

bool BuildArmIk(
    RobotRoles const& roles,
    std::string const& specOverrides,
    int physicsHz,
    int jointCount,
    SharedModelSpecSync const* sync,
    std::function<bool(control::ControllerSpec const&, ArmIkBuildInput&, std::string&)> const&
        makeModel,
    ArmIk& out,
    std::string& error) {
  auto const path = roles.armControllers.find("ik_jsc");
  if (path == roles.armControllers.end()) {
    return Refuse(error, "robot " + roles.name + "'s arm has no ik_jsc spec, which diff_ik needs");
  }
  std::string overrides;
  if (!ResolveSimSolveRate(specOverrides, physicsHz, overrides, error)) {
    return false;
  }
  std::ifstream file{path->second};
  if (!file) {
    return Refuse(error, path->second + ": diff_ik cannot open the arm's spec");
  }
  std::stringstream text;
  text << file.rdbuf();
  std::string const baseSpecText = text.str();
  if (sync != nullptr &&
      !SyncSpecPatchWithSharedModel(
          overrides, specOverrides, baseSpecText, *sync, true, true, overrides, error)) {
    return false;
  }
  std::string specError;
  std::optional<std::string> const json =
      control::MergeControllerSpec(baseSpecText, overrides, specError);
  std::optional<control::ControllerSpec> spec =
      json ? control::ParseControllerSpec(*json, jointCount, specError) : std::nullopt;
  auto const* jsc =
      spec ? std::get_if<control::JointSpaceControllerConfig>(&spec->controller) : nullptr;
  if (jsc == nullptr || !jsc->ik) {
    return Refuse(
        error,
        path->second + ": diff_ik needs a jsc spec with an ik section" +
            (specError.empty() ? "" : " (" + specError + ")"));
  }
  if (sync != nullptr && !ValidateSpecMatchesSharedModel(*spec, *sync, "diff_ik", error)) {
    return false;
  }
  ArmIkBuildInput in;
  if (!makeModel(*spec, in, error)) {
    return false;
  }
  std::optional<control::FrameId> const base =
      in.model ? in.model->FindFrame(in.baseLinkName) : std::nullopt;
  if (!base) {
    return Refuse(
        error,
        in.modelLabel + ": diff_ik's model is rejected or lacks base link " + in.baseLinkName +
            " (" + in.modelError + ")");
  }
  control::JointSpaceIkConfig ik = *jsc->ik;
  // When sync != nullptr, SyncSpecPatchWithSharedModel already applied user -> base -> model
  // coupling precedence; only inject model couplings here for the non-synced path when neither
  // user overrides nor the base spec authored jsc.ik.joint_limits.couplings.
  if (sync == nullptr && ik.ik.jointLimits.couplings.empty() && !in.couplings.empty() &&
      !HasNestedCouplingsJson(specOverrides) && !HasNestedCouplingsJson(baseSpecText)) {
    AppendCouplings(in.couplings, /*jointOffset=*/0, ik.ik.jointLimits.couplings);
  }
  control::BindIkTasks(ik, {in.tcpFrameName});
  std::string ikError;
  if (in.composedCollision != nullptr) {
    if (!spec->collisionGeometry.empty()) {
      return Refuse(
          error,
          path->second +
              ": diff_ik spec collision_geometry conflicts with composed collisionPolicy");
    }
    if (ik.ik.collision.mode == control::DiffIkCollisionMode::Off) {
      return Refuse(
          error,
          path->second +
              ": diff_ik composed collisionPolicy requires ik.collision.mode != \"off\" in spec");
    }
    ik.ik.collision.geometry = *in.composedCollision;
    ik.ik.collision.rowPerFramePair = in.collisionRowPerLinkPair;
    ik.ik.collision.cullByFrameSpheres = in.collisionCullByLinkSpheres;
  } else if (ik.ik.collision.mode != control::DiffIkCollisionMode::Off) {
    std::optional<control::CollisionGeometry> geometry =
        control::LoadSpecCollisionGeometry(*spec, path->second, ikError);
    if (!geometry) {
      return Refuse(error, path->second + ": " + ikError);
    }
    ik.ik.collision.geometry = *std::move(geometry);
  }
  out.ik = control::IkReferenceGenerator::Create(in.model, ik, ikError);
  if (!out.ik) {
    return Refuse(error, path->second + ": diff_ik rejects the spec's IK: " + ikError);
  }
  control::ModelWorkspace workspace{in.model};
  control::RobotState neutral;
  neutral.q = Eigen::VectorXd::Zero(in.model->ControlledCount());
  neutral.dq = neutral.q;
  neutral.qPassive = Eigen::VectorXd::Zero(in.model->PassiveCount());
  neutral.dqPassive = neutral.qPassive;
  (void)workspace.UpdateKinematics(neutral);
  out.rootFromBase = workspace.FramePose(*base);
  out.model = std::move(in.model);
  out.tcpFrame = out.model->FindFrame(in.tcpFrameName).value_or(*base);
  return true;
}

} // namespace

bool ResolveSimSolveRate(
    std::string const& specOverrides,
    int physicsHz,
    std::string& overridesOut,
    std::string& error) {
  overridesOut = specOverrides;
  if (specOverrides.empty()) {
    return true;
  }
  picojson::value parsedOverrides;
  std::string parseError;
  picojson::parse(parsedOverrides, specOverrides.begin(), specOverrides.end(), &parseError);
  if (!parseError.empty() || !parsedOverrides.is<picojson::object>()) {
    return true;
  }
  picojson::object patch = parsedOverrides.get<picojson::object>();
  picojson::value* rate = nullptr;
  picojson::object* at = &patch;
  for (char const* key : {"jsc", "ik", "solve_rate"}) {
    auto const field = at->find(key);
    if (field == at->end()) {
      break;
    }
    if (field->second.is<picojson::object>()) {
      at = &field->second.get<picojson::object>();
    } else {
      rate = &field->second;
      break;
    }
  }
  if (rate != nullptr && rate->is<std::string>() && rate->get<std::string>() == "sim") {
    if (physicsHz <= 0) {
      return Refuse(error, "solve_rate \"sim\" needs the lab's physicsHz");
    }
    *rate = picojson::value{static_cast<double>(physicsHz)};
    overridesOut = picojson::value{patch}.serialize();
  }
  return true;
}

SharedModelSpecSync MakeSharedModelSpecSync(control::RobotModel const& model) {
  return SharedModelSpecSync{
      .armature = model.ControlledArmature(),
      .limits = model.Limits(),
      .couplings = model.Couplings()};
}

bool ValidateSharedModelVelocityEnvelopes(
    std::vector<control::RobotModel const*> const& models,
    std::string& error) {
  bool anyEnvelope = false;
  bool allEnvelope = !models.empty();
  for (control::RobotModel const* const m : models) {
    bool const hasEnv = !m->Limits().velocityEnvelope.Empty();
    anyEnvelope = anyEnvelope || hasEnv;
    allEnvelope = allEnvelope && hasEnv;
  }
  if (anyEnvelope && !allEnvelope) {
    error = "every slot's arm needs a velocity envelope, or none does";
    return false;
  }
  return true;
}

SharedModelSpecSync MakeSharedModelSpecSync(std::vector<control::RobotModel const*> const& models) {
  if (models.size() == 1) {
    return MakeSharedModelSpecSync(*models.front());
  }
  Eigen::Index total = 0;
  bool anyEffort = false;
  bool anyVelocity = false;
  bool anyPosLower = false;
  bool anyPosUpper = false;
  bool allEnvelope = !models.empty();
  for (control::RobotModel const* m : models) {
    total += m->ControlledCount();
    control::JointLimits const& l = m->Limits();
    anyEffort = anyEffort || l.effort.size() > 0;
    anyVelocity = anyVelocity || l.velocity.size() > 0;
    anyPosLower = anyPosLower || l.positionLower.size() > 0;
    anyPosUpper = anyPosUpper || l.positionUpper.size() > 0;
    allEnvelope = allEnvelope && !l.velocityEnvelope.Empty();
  }
  SharedModelSpecSync out;
  out.armature.setZero(total);
  if (anyEffort) {
    out.limits.effort.setConstant(total, std::numeric_limits<double>::infinity());
  }
  if (anyVelocity) {
    out.limits.velocity.setConstant(total, std::numeric_limits<double>::infinity());
  }
  if (anyPosLower) {
    out.limits.positionLower.setConstant(total, -std::numeric_limits<double>::infinity());
  }
  if (anyPosUpper) {
    out.limits.positionUpper.setConstant(total, std::numeric_limits<double>::infinity());
  }
  if (allEnvelope) {
    out.limits.velocityEnvelope.positionLower.resize(total);
    out.limits.velocityEnvelope.positionUpper.resize(total);
    out.limits.velocityEnvelope.gain.resize(total);
    out.limits.velocityEnvelope.offset.resize(total);
  }
  Eigen::Index off = 0;
  for (control::RobotModel const* m : models) {
    Eigen::Index const n = m->ControlledCount();
    out.armature.segment(off, n) = m->ControlledArmature();
    control::JointLimits const& l = m->Limits();
    if (anyEffort && l.effort.size() == n) {
      out.limits.effort.segment(off, n) = l.effort;
    }
    if (anyVelocity && l.velocity.size() == n) {
      out.limits.velocity.segment(off, n) = l.velocity;
    }
    if (anyPosLower && l.positionLower.size() == n) {
      out.limits.positionLower.segment(off, n) = l.positionLower;
    }
    if (anyPosUpper && l.positionUpper.size() == n) {
      out.limits.positionUpper.segment(off, n) = l.positionUpper;
    }
    if (allEnvelope) {
      out.limits.velocityEnvelope.positionLower.segment(off, n) = l.velocityEnvelope.positionLower;
      out.limits.velocityEnvelope.positionUpper.segment(off, n) = l.velocityEnvelope.positionUpper;
      out.limits.velocityEnvelope.gain.segment(off, n) = l.velocityEnvelope.gain;
      out.limits.velocityEnvelope.offset.segment(off, n) = l.velocityEnvelope.offset;
    }
    for (control::JointCoupling c : m->Couplings()) {
      c.first += static_cast<int32_t>(off);
      c.second += static_cast<int32_t>(off);
      out.couplings.push_back(c);
    }
    off += n;
  }
  return out;
}

bool SyncSpecPatchWithSharedModel(
    std::string const& existingPatch,
    std::string const& userPatchJson,
    std::string const& baseSpecJson,
    SharedModelSpecSync const& sync,
    bool includePositionLimits,
    bool includeCouplings,
    std::string& out,
    std::string& error) {
  auto const parseObj = [&](std::string const& text, char const* label, picojson::object& obj) {
    obj.clear();
    if (text.empty()) {
      return true;
    }
    picojson::value parsed;
    std::string parseErr;
    picojson::parse(parsed, text.begin(), text.end(), &parseErr);
    if (!parseErr.empty()) {
      return Refuse(error, std::string(label) + ": invalid JSON (" + parseErr + ")");
    }
    if (!parsed.is<picojson::object>()) {
      return Refuse(error, std::string(label) + ": expected a JSON object");
    }
    obj = parsed.get<picojson::object>();
    return true;
  };
  picojson::object patch;
  picojson::object baseSpecKeys;
  picojson::object userKeys;
  if (!parseObj(existingPatch, "controller specPatch", patch) ||
      !parseObj(baseSpecJson, "controller base spec", baseSpecKeys) ||
      !parseObj(userPatchJson, "controller specOverrides", userKeys)) {
    return false;
  }

  auto const shouldSync = [&](char const* key) -> bool {
    if (userKeys.contains(key)) {
      return false;
    }
    if (auto const bIt = baseSpecKeys.find(key);
        bIt != baseSpecKeys.end() && !bIt->second.is<picojson::null>()) {
      patch.erase(key);
      return false;
    }
    return true;
  };
  auto const syncVec = [&](char const* key, Eigen::VectorXd const& vec, bool required) -> bool {
    if (!shouldSync(key) || (!required && (vec.size() == 0 || !vec.array().isFinite().all()))) {
      return true;
    }
    picojson::value val;
    if (!EigenToJsonArray(vec, key, val, error)) {
      return false;
    }
    patch[key] = val;
    return true;
  };

  if (!syncVec("armature", sync.armature, /*required=*/true)) {
    return false;
  }
  control::JointLimits const& lim = sync.limits;
  if (!syncVec("effort_limits", lim.effort, /*required=*/false) ||
      !syncVec("velocity_limits", lim.velocity, /*required=*/false)) {
    return false;
  }
  if (includePositionLimits &&
      (!syncVec("position_lower", lim.positionLower, /*required=*/false) ||
       !syncVec("position_upper", lim.positionUpper, /*required=*/false))) {
    return false;
  }
  if (shouldSync("velocity_envelope")) {
    if (lim.velocityEnvelope.Empty()) {
      patch["velocity_envelope"] = picojson::value{};
    } else {
      picojson::value lo;
      picojson::value hi;
      picojson::value gain;
      picojson::value offset;
      if (!EigenToJsonArray(
              lim.velocityEnvelope.positionLower, "velocity_envelope.position_lower", lo, error) ||
          !EigenToJsonArray(
              lim.velocityEnvelope.positionUpper, "velocity_envelope.position_upper", hi, error) ||
          !EigenToJsonArray(lim.velocityEnvelope.gain, "velocity_envelope.gain", gain, error) ||
          !EigenToJsonArray(
              lim.velocityEnvelope.offset, "velocity_envelope.offset", offset, error)) {
        return false;
      }
      patch["velocity_envelope"] = picojson::value{picojson::object{
          {"position_lower", std::move(lo)},
          {"position_upper", std::move(hi)},
          {"gain", std::move(gain)},
          {"offset", std::move(offset)}}};
    }
  }
  if (includeCouplings && !sync.couplings.empty() && !HasNestedCouplings(userKeys) &&
      !HasNestedCouplings(baseSpecKeys)) {
    picojson::value couplingsVal;
    if (!CouplingsToJsonArray(sync.couplings, couplingsVal, error)) {
      return false;
    }
    picojson::object jsc = patch.contains("jsc") && patch["jsc"].is<picojson::object>()
        ? patch["jsc"].get<picojson::object>()
        : picojson::object{};
    picojson::object ik = jsc.contains("ik") && jsc["ik"].is<picojson::object>()
        ? jsc["ik"].get<picojson::object>()
        : picojson::object{};
    picojson::object jl = ik.contains("joint_limits") && ik["joint_limits"].is<picojson::object>()
        ? ik["joint_limits"].get<picojson::object>()
        : picojson::object{};
    jl["couplings"] = couplingsVal;
    ik["joint_limits"] = picojson::value{jl};
    jsc["ik"] = picojson::value{ik};
    patch["jsc"] = picojson::value{jsc};
  }
  out = picojson::value{patch}.serialize();
  return true;
}

bool ValidateSpecMatchesSharedModel(
    control::ControllerSpec const& spec,
    SharedModelSpecSync const& sync,
    std::string_view consumer,
    std::string& error) {
  auto const checkVec = [&](Eigen::VectorXd const& a,
                            Eigen::VectorXd const& b,
                            char const* fieldName) {
    if (a.size() > 0 && !VectorsClose(a, b)) {
      return Refuse(
          error, std::string{consumer} + ": spec '" + fieldName + "' disagrees with sharedModel");
    }
    return true;
  };
  control::JointLimits const& ml = sync.limits;
  if (!checkVec(spec.armature, sync.armature, "armature") ||
      !checkVec(spec.limits.effort, ml.effort, "effort_limits") ||
      !checkVec(spec.limits.velocity, ml.velocity, "velocity_limits") ||
      !checkVec(spec.limits.positionLower, ml.positionLower, "position_lower") ||
      !checkVec(spec.limits.positionUpper, ml.positionUpper, "position_upper")) {
    return false;
  }
  if (!spec.limits.velocityEnvelope.Empty()) {
    control::VelocityEnvelope const& se = spec.limits.velocityEnvelope;
    control::VelocityEnvelope const& me = ml.velocityEnvelope;
    if (me.Empty() || !VectorsClose(se.positionLower, me.positionLower) ||
        !VectorsClose(se.positionUpper, me.positionUpper) || !VectorsClose(se.gain, me.gain) ||
        !VectorsClose(se.offset, me.offset)) {
      return Refuse(
          error, std::string{consumer} + ": spec 'velocity_envelope' disagrees with sharedModel");
    }
  }
  return true;
}

bool CreateArmIk(
    RobotRoles const& robot,
    BotPrefab const& prefab,
    std::string const& specOverrides,
    int physicsHz,
    ArmIk& out,
    std::string& error,
    std::shared_ptr<control::RobotModel const> sharedModel,
    control::CollisionGeometry const* composedCollision,
    bool collisionRowPerLinkPair,
    bool collisionCullByLinkSpheres) {
  std::optional<SharedModelSpecSync> sync = sharedModel != nullptr
      ? std::optional<SharedModelSpecSync>{MakeSharedModelSpecSync(*sharedModel)}
      : std::nullopt;
  return BuildArmIk(
      robot,
      specOverrides,
      physicsHz,
      static_cast<int>(robot.armJoints.size()),
      sync ? &*sync : nullptr,
      [&](control::ControllerSpec const& spec, ArmIkBuildInput& in, std::string& err) {
        in.baseLinkName = robot.baseLink;
        in.composedCollision = composedCollision;
        in.collisionRowPerLinkPair = collisionRowPerLinkPair;
        in.collisionCullByLinkSpheres = collisionCullByLinkSpheres;
        RobotFrame const tcp = robot.tcp.value_or(RobotFrame{.link = robot.toolLink});
        if (sharedModel != nullptr) {
          in.model = sharedModel;
          in.modelLabel = "sharedModel";
          in.couplings = sharedModel->Couplings();
          if (sharedModel->FindFrame("osc_v3_task")) {
            in.tcpFrameName = "osc_v3_task";
          } else if (sharedModel->FindFrame("superdex_lab_tcp")) {
            in.tcpFrameName = "superdex_lab_tcp";
          } else {
            bool const hasOffset = std::abs(tcp.offset[0]) > 1e-9 ||
                std::abs(tcp.offset[1]) > 1e-9 || std::abs(tcp.offset[2]) > 1e-9;
            Eigen::Quaterniond const q{
                tcp.rotation.data[3],
                tcp.rotation.data[0],
                tcp.rotation.data[1],
                tcp.rotation.data[2]};
            bool const hasRot = q.squaredNorm() > 0.0 &&
                Eigen::AngleAxisd{q.normalized().toRotationMatrix()}.angle() > 1e-6;
            if (hasOffset || hasRot) {
              return Refuse(
                  err,
                  "diff_ik: sharedModel lacks TCP frame 'osc_v3_task' or 'superdex_lab_tcp' for "
                  "non-identity TCP offset/rotation on '" +
                      tcp.link + "'");
            }
            if (sharedModel->FindFrame(tcp.link)) {
              in.tcpFrameName = tcp.link;
            } else {
              return Refuse(
                  err, "diff_ik: sharedModel lacks TCP frame 'osc_v3_task' or '" + tcp.link + "'");
            }
          }
          return true;
        }
        std::string model;
        if (!ControllerModel(robot, prefab, model, err)) {
          return false;
        }
        in.modelLabel = model;
        in.tcpFrameName = "superdex_lab_tcp";
        std::ifstream urdf{model};
        std::stringstream urdfText;
        urdfText << urdf.rdbuf();
        control::ControllerSetup setup;
        setup.binding.model.urdf = urdfText.str();
        setup.binding.model.controlledJoints = robot.armJoints;
        setup.binding.model.gravityCompensation = control::GravityCompensation::None;
        setup.binding.model.frames = {
            {in.tcpFrameName,
             tcp.link,
             pinocchio::SE3{
                 Eigen::Quaterniond{
                     tcp.rotation.data[3],
                     tcp.rotation.data[0],
                     tcp.rotation.data[1],
                     tcp.rotation.data[2]}
                     .normalized()
                     .toRotationMatrix(),
                 Eigen::Vector3d{tcp.offset[0], tcp.offset[1], tcp.offset[2]}}}};
        setup.spec = spec;
        in.model = control::CreateRobotModel(setup, in.modelError);
        return true;
      },
      out,
      error);
}

bool CreateMultiSlotArmIk(
    control::RobotDescription const& mergedDescription,
    std::vector<MultiSlotArmIkSlot> const& slots,
    std::size_t activeSlotIndex,
    std::string const& specOverrides,
    int physicsHz,
    control::CollisionGeometry const& composedCollision,
    bool collisionRowPerLinkPair,
    bool collisionCullByLinkSpheres,
    ArmIk& out,
    std::string& error) {
  if (slots.empty() || activeSlotIndex >= slots.size() || slots[activeSlotIndex].roles == nullptr ||
      slots[activeSlotIndex].model == nullptr) {
    return Refuse(error, "diff_ik: invalid multi-slot configuration");
  }
  MultiSlotArmIkSlot const& active = slots[activeSlotIndex];
  SharedModelSpecSync const activeSync = MakeSharedModelSpecSync(*active.model);
  return BuildArmIk(
      *active.roles,
      specOverrides,
      physicsHz,
      active.model->ControlledCount(),
      &activeSync,
      [&](control::ControllerSpec const&, ArmIkBuildInput& in, std::string& err) {
        control::RobotModelConfig modelCfg;
        modelCfg.description = mergedDescription;
        modelCfg.gravityCompensation = control::GravityCompensation::None;
        in.tcpFrameName = active.prefix + "osc_v3_task";
        in.baseLinkName = active.prefix + active.roles->baseLink;
        in.modelLabel = "mergedModel";
        in.couplings = activeSync.couplings;
        in.composedCollision = &composedCollision;
        in.collisionRowPerLinkPair = collisionRowPerLinkPair;
        in.collisionCullByLinkSpheres = collisionCullByLinkSpheres;
        for (std::size_t i = 0; i < slots.size(); ++i) {
          MultiSlotArmIkSlot const& slot = slots[i];
          if (slot.roles == nullptr || slot.model == nullptr) {
            return Refuse(err, "diff_ik: multi-slot entry lacks roles or slot model");
          }
          auto& dst = i == activeSlotIndex ? modelCfg.controlledJoints : modelCfg.passiveJoints;
          for (std::string const& jn : slot.model->ControlledJointNames()) {
            dst.push_back(slot.prefix + jn);
          }
          for (std::string const& jn : slot.model->PassiveJointNames()) {
            modelCfg.passiveJoints.push_back(slot.prefix + jn);
          }
          if (i == activeSlotIndex) {
            modelCfg.frames.push_back(
                control::FrameConfig{
                    .name = in.tcpFrameName,
                    .parentFrame = slot.prefix + slot.tcp.link,
                    .placement = pinocchio::SE3{
                        Eigen::Quaterniond{
                            slot.tcp.rotation.data[3],
                            slot.tcp.rotation.data[0],
                            slot.tcp.rotation.data[1],
                            slot.tcp.rotation.data[2]}
                            .normalized()
                            .toRotationMatrix(),
                        Eigen::Vector3d{
                            slot.tcp.offset[0], slot.tcp.offset[1], slot.tcp.offset[2]}}});
          }
        }
        modelCfg.armature = activeSync.armature;
        modelCfg.limitOverrides = activeSync.limits;
        modelCfg.couplings = activeSync.couplings;
        in.model = control::RobotModel::Create(modelCfg, in.modelError);
        if (in.model == nullptr) {
          return Refuse(err, "diff_ik: multi-slot RobotModel::Create failed: " + in.modelError);
        }
        return true;
      },
      out,
      error);
}

bool CreateArmJointQp(
    RobotRoles const& robot,
    BotPrefab const& prefab,
    std::string const& armSpecOverrides,
    ArmJscV3Binding const& binding,
    ArmJointQp& out,
    std::string& error,
    std::shared_ptr<control::RobotModel const> sharedModel) {
  std::string path = binding.specPath;
  std::string model = binding.model;
  std::string specError;
  std::optional<control::ControllerSpec> spec;
  std::optional<SharedModelSpecSync> sync = sharedModel != nullptr
      ? std::optional<SharedModelSpecSync>{MakeSharedModelSpecSync(*sharedModel)}
      : std::nullopt;
  control::GravityCompensation gravity = control::GravityCompensation::Full;
  if (!path.empty()) {
    if (binding.gravity == "exclude_actuator_model") {
      return Refuse(error, "joint_qp does not model a JSC_V3 that excludes an actuator model");
    }
    if (binding.gravity == "none") {
      gravity = control::GravityCompensation::None;
    }
    std::ifstream file{path};
    if (!file) {
      return Refuse(error, path + ": joint_qp cannot open the arm's spec");
    }
    std::stringstream text;
    text << file.rdbuf();
    std::string const baseSpecText = text.str();
    std::string patch = binding.specPatch;
    if (sync.has_value() &&
        !SyncSpecPatchWithSharedModel(
            patch,
            armSpecOverrides,
            baseSpecText,
            *sync,
            /*includePositionLimits=*/true,
            /*includeCouplings=*/false,
            patch,
            error)) {
      return false;
    }
    std::optional<std::string> const json =
        control::MergeControllerSpec(baseSpecText, patch, specError);
    spec = json
        ? control::ParseControllerSpec(*json, static_cast<int>(robot.armJoints.size()), specError)
        : std::nullopt;
  } else {
    std::string overrides = armSpecOverrides;
    if (sync.has_value()) {
      auto baseSpecIt = robot.armControllers.find("jsc_v3");
      if (baseSpecIt == robot.armControllers.end()) {
        baseSpecIt = robot.armControllers.find("ik_jsc");
      }
      if (baseSpecIt == robot.armControllers.end()) {
        return Refuse(error, "robot " + robot.name + "'s arm has no jsc_v3 or ik_jsc spec");
      }
      std::ifstream baseFile{baseSpecIt->second};
      if (!baseFile) {
        return Refuse(error, baseSpecIt->second + ": joint_qp cannot open the arm's spec");
      }
      std::stringstream baseStream;
      baseStream << baseFile.rdbuf();
      if (!SyncSpecPatchWithSharedModel(
              overrides,
              armSpecOverrides,
              baseStream.str(),
              *sync,
              /*includePositionLimits=*/true,
              /*includeCouplings=*/false,
              overrides,
              error)) {
        return false;
      }
    }
    spec = ArmJscSpec(robot, overrides, path, specError, error);
    if (!spec && !error.empty()) {
      return false;
    }
    if (sharedModel == nullptr && !ControllerModel(robot, prefab, model, error)) {
      return false;
    }
  }
  if (!spec) {
    return Refuse(error, path + ": joint_qp cannot read the arm's spec (" + specError + ")");
  }
  std::shared_ptr<control::RobotModel const> robotModel;
  std::string modelLabel = "sharedModel";
  if (sharedModel != nullptr) {
    if (!ValidateSpecMatchesSharedModel(*spec, *sync, "joint_qp", error)) {
      return false;
    }
    robotModel = sharedModel;
  } else {
    modelLabel = model;
    std::ifstream urdf{model};
    if (!urdf) {
      return Refuse(error, model + ": joint_qp cannot open the arm's model");
    }
    std::stringstream urdfText;
    urdfText << urdf.rdbuf();
    control::ControllerSetup setup;
    setup.binding.model.urdf = urdfText.str();
    setup.binding.model.controlledJoints = robot.armJoints;
    setup.binding.model.gravityCompensation = gravity;
    setup.spec = *spec;
    robotModel = control::CreateRobotModel(setup, specError);
  }
  std::optional<control::FrameId> const base =
      robotModel ? robotModel->FindFrame(robot.baseLink) : std::nullopt;
  if (!base) {
    return Refuse(
        error,
        modelLabel + ": joint_qp's model is rejected or lacks base link " + robot.baseLink + " (" +
            specError + ")");
  }
  control::ModelWorkspace workspace{robotModel};
  control::RobotState neutral;
  neutral.q = Eigen::VectorXd::Zero(robotModel->ControlledCount());
  neutral.dq = neutral.q;
  neutral.qPassive = Eigen::VectorXd::Zero(robotModel->PassiveCount());
  neutral.dqPassive = neutral.qPassive;
  (void)workspace.UpdateKinematics(neutral);
  out.model = robotModel;
  out.spec = *std::move(spec);
  out.rootFromBase = workspace.FramePose(*base);
  return true;
}

} // namespace superdex::lab
