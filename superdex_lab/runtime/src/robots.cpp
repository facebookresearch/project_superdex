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

#include <superdex_lab/robots.h>

#include "robot_setup.h"

#include <superdex_robotics/scene/bot_scene.h>

#include <mochi_core/utils/reflection.h>

#include <mochi_core/utils/json_utils.h>
#include <picojson/picojson.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <exception>
#include <filesystem>
#include <map>
#include <unordered_map>
#include <utility>
#include <vector>

namespace superdex::lab {

namespace {

namespace fs = std::filesystem;

/* A frame as the file gives it: a link, an offset in its frame and a rotation {x, y, z, w}. */
struct FileQuaternion {
  double x = 0.0;
  double y = 0.0;
  double z = 0.0;
  double w = 1.0;

  MOCHI_STRUCT_BEGIN(superdex::lab::FileQuaternion)
  MOCHI_FIELD(x)
  MOCHI_FIELD(y)
  MOCHI_FIELD(z)
  MOCHI_FIELD(w)
  MOCHI_STRUCT_END()
};

struct FileFrame {
  std::string link;
  std::array<double, 3> offset{0.0, 0.0, 0.0};
  FileQuaternion rotation;

  MOCHI_STRUCT_BEGIN(superdex::lab::FileFrame)
  MOCHI_FIELD(link)
  MOCHI_FIELD(offset)
  MOCHI_FIELD(rotation)
  MOCHI_STRUCT_END()
};

/* One side of an arm as the file gives it. */
struct ArmSide {
  std::string bot;
  std::vector<std::string> joints;
  std::string baseLink;
  std::string toolLink;
  std::vector<std::string> collisionLinks;
  std::unordered_map<std::string, std::string> controllers;
  std::string actuators;

  MOCHI_STRUCT_BEGIN(superdex::lab::ArmSide)
  MOCHI_FIELD(bot)
  MOCHI_FIELD(joints)
  MOCHI_FIELD(baseLink)
  MOCHI_FIELD(toolLink)
  MOCHI_FIELD(collisionLinks)
  MOCHI_FIELD(controllers)
  MOCHI_FIELD(actuators) MOCHI_ATTRIBUTE(JsonString);
  MOCHI_STRUCT_END()
};

/* A named joint friction set as the file gives it (see ArmFriction). */
struct FileFriction {
  std::vector<double> coulomb;
  std::vector<double> viscous;

  MOCHI_STRUCT_BEGIN(superdex::lab::FileFriction)
  MOCHI_FIELD(coulomb)
  MOCHI_FIELD(viscous)
  MOCHI_STRUCT_END()
};

struct Arm {
  std::string name;
  std::unordered_map<std::string, ArmSide> sides;
  std::unordered_map<std::string, std::string> controllers;
  std::vector<double> jointFilter;
  std::string actuators;
  /// The FR3's configuration-dependent velocity limits; OSC controllers read them.
  std::string velocityLimits;
  /// Named rotor inertia and joint friction sets, and the arm's default of each (see RobotRoles).
  std::unordered_map<std::string, std::vector<double>> armatures;
  std::string armature;
  std::unordered_map<std::string, FileFriction> frictions;
  std::string friction;

  MOCHI_STRUCT_BEGIN(superdex::lab::Arm)
  MOCHI_FIELD(name)
  MOCHI_FIELD(sides)
  MOCHI_FIELD(controllers)
  MOCHI_FIELD(jointFilter)
  MOCHI_FIELD(actuators) MOCHI_ATTRIBUTE(JsonString);
  MOCHI_FIELD(velocityLimits)
  MOCHI_FIELD(armatures) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_FIELD(armature) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_FIELD(frictions) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_FIELD(friction) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_STRUCT_END()
};

struct FileWidth {
  std::vector<std::string> actuated;
  std::vector<double> open;
  std::vector<double> closed;
  std::vector<double> closedTarget;

  MOCHI_STRUCT_BEGIN(superdex::lab::FileWidth)
  MOCHI_FIELD(actuated)
  MOCHI_FIELD(open)
  MOCHI_FIELD(closed)
  MOCHI_FIELD(closedTarget)
  MOCHI_STRUCT_END()
};

struct FileFinger {
  std::string base;
  std::string tip;
  std::vector<std::string> surfaces;
  std::unordered_map<std::string, std::vector<std::string>> linkGroups;

  MOCHI_STRUCT_BEGIN(superdex::lab::FileFinger)
  MOCHI_FIELD(base)
  MOCHI_FIELD(tip)
  MOCHI_FIELD(surfaces)
  MOCHI_FIELD(linkGroups)
  MOCHI_STRUCT_END()
};

struct EndEffector {
  std::string name;
  std::string kind;
  std::unordered_map<std::string, std::string> bots;
  std::string mountLink;
  FileFrame tcp;
  std::optional<FileWidth> width;
  std::vector<std::string> joints;
  std::vector<std::string> graspSurfaces;
  std::unordered_map<std::string, FileFinger> fingers;
  std::string palmLink;
  std::unordered_map<std::string, std::vector<std::string>> linkGroups;
  std::unordered_map<std::string, std::string> controllers;
  std::string actuators;
  /// Hands' joint target couplings, which joint actions apply; Reach reads none.
  std::string targetConstraints;

  MOCHI_STRUCT_BEGIN(superdex::lab::EndEffector)
  MOCHI_FIELD(name)
  MOCHI_FIELD(kind)
  MOCHI_FIELD(bots)
  MOCHI_FIELD(mountLink)
  MOCHI_FIELD(tcp)
  MOCHI_FIELD(width)
  MOCHI_FIELD(joints)
  MOCHI_FIELD(graspSurfaces)
  MOCHI_FIELD(fingers)
  MOCHI_FIELD(palmLink)
  MOCHI_FIELD(linkGroups)
  MOCHI_FIELD(controllers)
  MOCHI_FIELD(actuators) MOCHI_ATTRIBUTE(JsonString);
  MOCHI_FIELD(targetConstraints) MOCHI_ATTRIBUTE(JsonString);
  MOCHI_STRUCT_END()
};

struct FileRobot {
  std::string name;
  std::string arm;
  std::string side{"right"};
  std::string endEffector;
  std::vector<std::string> bots;
  std::optional<FileFrame> tcp;
  std::string controllerModel;
  bool firmwareCompensatesEndEffector = false;

  MOCHI_STRUCT_BEGIN(superdex::lab::FileRobot)
  MOCHI_FIELD(name)
  MOCHI_FIELD(arm)
  MOCHI_FIELD(side)
  MOCHI_FIELD(endEffector)
  MOCHI_FIELD(bots)
  MOCHI_FIELD(tcp)
  MOCHI_FIELD(controllerModel)
  MOCHI_FIELD(firmwareCompensatesEndEffector)
  MOCHI_STRUCT_END()
};

/* A .superdex_robots file as it is written. */
struct RegistryFile {
  robotics::BotSceneMetadata metadata;
  std::string assetsRoot;
  std::vector<Arm> arms;
  std::vector<EndEffector> endEffectors;
  std::vector<FileRobot> robots;

  MOCHI_STRUCT_BEGIN(superdex::lab::RegistryFile)
  MOCHI_FIELD(metadata)
  MOCHI_FIELD(assetsRoot)
  MOCHI_FIELD(arms)
  MOCHI_FIELD(endEffectors)
  MOCHI_FIELD(robots)
  MOCHI_STRUCT_END()
};

/* Reads every entry of the map `key` of `object` afresh into `out`: Simple Reflection reads every
   entry of a map into one value, so an entry would keep the keys it lacks from the entry before
   it. */
template <typename T>
void ReadMapEntries(
    picojson::value const& object,
    std::string const& key,
    std::unordered_map<std::string, T>& out,
    int& issues) {
  picojson::object const& fields = object.get<picojson::object>();
  auto const found = fields.find(key);
  if (found == fields.end()) {
    return;
  }
  out.clear();
  for (auto const& [name, value] : found->second.get<picojson::object>()) {
    T entry;
    try {
      std::vector<SReflect::IssueReport> reports;
      SReflect::FromJsonString(
          entry, value.serialize(), SReflect::DeserializeFlags::Default, &reports);
      issues += static_cast<int>(reports.size());
    } catch (std::exception const&) {
      ++issues;
    }
    out.emplace(name, std::move(entry));
  }
}

/* `groups` ordered by name. */
std::map<std::string, std::vector<std::string>> Ordered(
    std::unordered_map<std::string, std::vector<std::string>> const& groups) {
  return {groups.begin(), groups.end()};
}

/* The frame of `file`, its rotation normalized; none with a zero rotation or no link. */
std::optional<RobotFrame> Frame(FileFrame const& file) {
  FileQuaternion const& q = file.rotation;
  double const norm = std::sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
  if (file.link.empty() || !(norm > 0.0)) {
    return std::nullopt;
  }
  auto const r = [](double v) { return static_cast<mochi::real>(v); };
  return RobotFrame{
      .link = file.link,
      .offset = mochi::Real3{r(file.offset[0]), r(file.offset[1]), r(file.offset[2])},
      .rotation = mochi::Quaternion(r(q.x / norm), r(q.y / norm), r(q.z / norm), r(q.w / norm))};
}

/* An asset path of the file: relative to the assets root, absolute and normalized. */
std::string Asset(fs::path const& root, std::string const& path) {
  fs::path const p{path};
  return (p.is_relative() ? root / p : p).lexically_normal().string();
}

/* `path` made comparable with another path to the same file. */
std::string Canonical(std::string const& path) {
  std::error_code ignored;
  fs::path const canonical = fs::weakly_canonical(fs::path{path}, ignored);
  return (canonical.empty() ? fs::path{path} : canonical).lexically_normal().string();
}

/* The width command of `file`; a missing closed target is the closed position. */
bool ReadWidth(FileWidth const& file, WidthCommand& command, std::string& error) {
  std::size_t const n = file.actuated.size();
  if (n == 0 || file.open.size() != n || file.closed.size() != n ||
      !(file.closedTarget.empty() || file.closedTarget.size() == n)) {
    error = "a width command needs an open, a closed and any closed target per actuated joint";
    return false;
  }
  command = {
      .actuated = file.actuated,
      .open = file.open,
      .closed = file.closed,
      .closedTarget = file.closedTarget.empty() ? file.closed : file.closedTarget};
  return true;
}

bool CheckEndEffector(EndEffector const& effector, std::string& error) {
  bool const gripper = effector.kind == "gripper" && effector.width && effector.joints.empty();
  bool const hand = effector.kind == "hand" && !effector.width && !effector.joints.empty();
  if (!gripper && !hand) {
    error = "end effector " + effector.name +
        ": a gripper needs a width command and no joints, a hand joints and no width command";
    return false;
  }
  if (!Frame(effector.tcp)) {
    error = "end effector " + effector.name + ": its tcp needs a link and a rotation";
    return false;
  }
  auto const hasEmpty =
      [](std::unordered_map<std::string, std::vector<std::string>> const& groups) {
        return std::any_of(
            groups.begin(), groups.end(), [](auto const& g) { return g.second.empty(); });
      };
  bool empty = hasEmpty(effector.linkGroups);
  for (auto const& [name, finger] : effector.fingers) {
    empty = empty || hasEmpty(finger.linkGroups);
  }
  if (empty) {
    error = "end effector " + effector.name + ": each of its linkGroups needs a link";
    return false;
  }
  return true;
}

std::vector<RobotFinger> ReadFingers(EndEffector const& effector) {
  std::vector<std::string> names;
  names.reserve(effector.fingers.size());
  for (auto const& [name, finger] : effector.fingers) {
    names.push_back(name);
  }
  std::sort(names.begin(), names.end());
  std::vector<RobotFinger> fingers;
  fingers.reserve(names.size());
  for (std::string const& name : names) {
    FileFinger const& finger = effector.fingers.at(name);
    fingers.push_back(
        {.name = name,
         .base = finger.base,
         .tip = finger.tip,
         .surfaces = finger.surfaces,
         .linkGroups = Ordered(finger.linkGroups)});
  }
  return fingers;
}

/* A file joint target floor (see JointTargetFloor). */
struct FileFloor {
  std::string joint;
  std::string reference;
  double slope = 0.0;
  double offset = 0.0;

  MOCHI_STRUCT_BEGIN(superdex::lab::FileFloor)
  MOCHI_FIELD(joint)
  MOCHI_FIELD(reference)
  MOCHI_FIELD(slope)
  MOCHI_FIELD(offset)
  MOCHI_STRUCT_END()
};

/* A hand's targetConstraints, a JSON list of floors on its joints, into `floors`. */
bool ReadTargetConstraints(
    EndEffector const& effector,
    std::vector<JointTargetFloor>& floors,
    std::string& error) {
  if (effector.targetConstraints.empty()) {
    return true;
  }
  picojson::value list;
  std::string parseError;
  picojson::parse(
      list, effector.targetConstraints.begin(), effector.targetConstraints.end(), &parseError);
  if (!parseError.empty() || !list.is<picojson::array>()) {
    error = "targetConstraints must be a list";
    return false;
  }
  auto const isJoint = [&effector](std::string const& name) {
    return std::find(effector.joints.begin(), effector.joints.end(), name) != effector.joints.end();
  };
  for (picojson::value const& entry : list.get<picojson::array>()) {
    FileFloor floor;
    int issues = 0;
    try {
      std::vector<SReflect::IssueReport> reports;
      SReflect::FromJsonString(
          floor, entry.serialize(), SReflect::DeserializeFlags::Default, &reports);
      issues += static_cast<int>(reports.size());
    } catch (std::exception const&) {
      ++issues;
    }
    if (issues > 0 || !entry.is<picojson::object>() || entry.get<picojson::object>().size() != 4 ||
        !isJoint(floor.joint) || !isJoint(floor.reference) || !std::isfinite(floor.slope) ||
        !std::isfinite(floor.offset)) {
      error =
          "each targetConstraints entry takes a joint and a reference among the hand's joints and "
          "a finite slope and offset";
      return false;
    }
    floors.push_back(
        {.joint = floor.joint,
         .reference = floor.reference,
         .slope = floor.slope,
         .offset = floor.offset});
  }
  return true;
}

/* The roles of robot entry `file` from the file's arms and end effectors. */
bool ReadRobot(
    FileRobot const& file,
    fs::path const& root,
    std::unordered_map<std::string, Arm const*> const& arms,
    std::unordered_map<std::string, EndEffector const*> const& effectors,
    RobotRoles& robot,
    std::string& error) {
  robot.name = file.name;
  auto const where = [&robot](std::string const& problem) {
    return "robot " + robot.name + ": " + problem;
  };
  if (file.arm.empty() && file.endEffector.empty()) {
    error = where("names neither an arm nor an end effector");
    return false;
  }
  if (file.bots.empty()) {
    error = where("lists no bot files");
    return false;
  }
  robot.side = file.side;
  if (!file.arm.empty()) {
    auto const arm = arms.find(file.arm);
    if (arm == arms.end()) {
      error = where("no arm '" + file.arm + "'");
      return false;
    }
    auto const armSide = arm->second->sides.find(file.side);
    if (armSide == arm->second->sides.end()) {
      error = where("arm " + file.arm + " has no " + file.side + " side");
      return false;
    }
    robot.arm = file.arm;
    ArmSide const& s = armSide->second;
    robot.armJoints = s.joints;
    robot.baseLink = s.baseLink;
    robot.toolLink = s.toolLink;
    robot.collisionLinks = s.collisionLinks;
    for (auto const* controllers : {&s.controllers, &arm->second->controllers}) {
      for (auto const& [kind, path] : *controllers) {
        robot.armControllers.emplace(kind, Asset(root, path));
      }
    }
    robot.jointFilter = arm->second->jointFilter;
    robot.armActuators = s.actuators.empty() ? arm->second->actuators : s.actuators;
    robot.armatures = {arm->second->armatures.begin(), arm->second->armatures.end()};
    robot.armature = arm->second->armature;
    for (auto const& [set, values] : arm->second->frictions) {
      robot.frictions[set] = ArmFriction{.coulomb = values.coulomb, .viscous = values.viscous};
    }
    robot.friction = arm->second->friction;
    for (auto const& [set, values] : robot.frictions) {
      if (values.coulomb.size() != robot.armJoints.size()) {
        error = where("arm " + file.arm + "'s friction " + set + " needs one value per arm joint");
        return false;
      }
    }
    for (auto const& [set, values] : robot.armatures) {
      if (values.size() != robot.armJoints.size()) {
        error = where("arm " + file.arm + "'s armature " + set + " needs one value per arm joint");
        return false;
      }
    }
  }
  if (!file.endEffector.empty()) {
    auto const found = effectors.find(file.endEffector);
    if (found == effectors.end()) {
      error = where("no end effector '" + file.endEffector + "'");
      return false;
    }
    EndEffector const& effector = *found->second;
    if (file.arm.empty() && !effector.bots.contains(file.side)) {
      error = where("end effector " + file.endEffector + " has no " + file.side + " side");
      return false;
    }
    robot.endEffector = file.endEffector;
    robot.endEffectorKind = effector.kind;
    robot.mountLink = effector.mountLink;
    robot.tcp = Frame(effector.tcp);
    if (effector.width) {
      WidthCommand command;
      if (!ReadWidth(*effector.width, command, error)) {
        error = where(error);
        return false;
      }
      robot.width = std::move(command);
    }
    robot.handJoints = effector.joints;
    robot.graspSurfaces = effector.graspSurfaces;
    robot.fingers = ReadFingers(effector);
    robot.palmLink = effector.palmLink;
    robot.linkGroups = Ordered(effector.linkGroups);
    if (file.arm.empty()) {
      robot.baseLink = effector.mountLink;
    }
    for (auto const& [kind, path] : effector.controllers) {
      robot.endEffectorControllers.emplace(kind, Asset(root, path));
    }
    robot.endEffectorActuators = effector.actuators;
    if (!ReadTargetConstraints(effector, robot.targetConstraints, error)) {
      error = where(error);
      return false;
    }
  }
  if (file.tcp) {
    robot.tcp = Frame(*file.tcp);
    if (!robot.tcp) {
      error = where("its tcp needs a link and a rotation");
      return false;
    }
  }
  if (!robot.tcp && !robot.toolLink.empty()) {
    robot.tcp = RobotFrame{.link = robot.toolLink};
  }
  robot.controllerModel =
      file.controllerModel.empty() ? std::string{} : Asset(root, file.controllerModel);
  robot.firmwareCompensatesEndEffector = file.firmwareCompensatesEndEffector;
  for (std::string const& bot : file.bots) {
    robot.bots.push_back(Asset(root, bot));
  }
  return true;
}

/* A one-DOF joint's limits along its axis, as Mochi stores them; none when unlimited. */
std::optional<std::pair<double, double>> ScalarLimits(robotics::BotJointPrefab const& joint) {
  if (!joint.minLimit || !joint.maxLimit) {
    return std::nullopt;
  }
  double lower = 0.0;
  double upper = 0.0;
  for (int i = 0; i < 3; ++i) {
    lower += static_cast<double>((*joint.minLimit)[i]) * joint.axis[i];
    upper += static_cast<double>((*joint.maxLimit)[i]) * joint.axis[i];
  }
  return std::pair{lower, upper};
}

std::string Join(std::vector<std::string> const& names) {
  std::string out;
  for (std::string const& name : names) {
    out += (out.empty() ? "" : ", ") + name;
  }
  return out;
}

} // namespace

std::vector<double> WidthCommand::Targets(double closure) const {
  double const c = std::clamp(closure, 0.0, 1.0);
  std::vector<double> targets(open.size());
  for (std::size_t i = 0; i < open.size(); ++i) {
    targets[i] = open[i] + c * (closedTarget[i] - open[i]);
  }
  return targets;
}

double WidthCommand::Closure(std::vector<double> const& positions) const {
  double along = 0.0;
  double stroke = 0.0;
  for (std::size_t i = 0; i < open.size(); ++i) {
    double const d = closedTarget[i] - open[i];
    along += (positions[i] - open[i]) * d;
    stroke += d * d;
  }
  return stroke > 0.0 ? std::clamp(along / stroke, 0.0, 1.0) : 0.0;
}

std::vector<std::string> const& RobotRoles::EndEffectorJoints() const {
  return width ? width->actuated : handJoints;
}

std::set<std::string> RobotRoles::Capabilities() const {
  std::set<std::string> capabilities{"tcp"};
  if (!endEffector.empty()) {
    if (!fingers.empty()) {
      capabilities.insert("fingers");
    }
    if (!graspSurfaces.empty()) {
      capabilities.insert("grasp_surfaces");
    }
    if (width) {
      capabilities.insert("closure");
    }
  }
  if (!collisionLinks.empty()) {
    capabilities.insert("collision_links");
  }
  return capabilities;
}

RobotRoles const* RobotRegistry::Find(std::string_view name) const {
  auto const found = std::find_if(
      robots.begin(), robots.end(), [name](RobotRoles const& robot) { return robot.name == name; });
  return found == robots.end() ? nullptr : &*found;
}

std::vector<RobotRoles const*> RobotRegistry::ForBot(std::string const& bot) const {
  std::string const target = Canonical(bot);
  std::vector<RobotRoles const*> fits;
  for (RobotRoles const& robot : robots) {
    if (std::any_of(robot.bots.begin(), robot.bots.end(), [&target](std::string const& own) {
          return Canonical(own) == target;
        })) {
      fits.push_back(&robot);
    }
  }
  return fits;
}

bool LoadRobotRegistry(std::string const& path, RobotRegistry& registry, std::string& error) {
  error.clear();
  mochi::Error readError;
  picojson::value const root = mochi::ParseJsonFromFile(path, readError);
  if (!readError.IsOK() || !root.is<picojson::object>()) {
    error = path + ": " + (readError.IsOK() ? "not a JSON object" : readError.GetDescription());
    return false;
  }
  // Simple Reflection parses the text itself: its picojson takes integers as int64.
  RegistryFile file;
  int issues = 0;
  try {
    std::vector<SReflect::IssueReport> reports;
    SReflect::FromJsonString(file, root.serialize(), SReflect::DeserializeFlags::Default, &reports);
    issues += static_cast<int>(reports.size());
  } catch (std::exception const& e) {
    error = path + ": a value does not fit its field: " + e.what();
    return false;
  }
  picojson::object const& fields = root.get<picojson::object>();
  if (auto const arms = fields.find("arms"); arms != fields.end()) {
    for (std::size_t a = 0; a < file.arms.size(); ++a) {
      ReadMapEntries(arms->second.get<picojson::array>()[a], "sides", file.arms[a].sides, issues);
    }
  }
  if (auto const effectors = fields.find("endEffectors"); effectors != fields.end()) {
    for (std::size_t e = 0; e < file.endEffectors.size(); ++e) {
      picojson::value const& effector = effectors->second.get<picojson::array>()[e];
      ReadMapEntries(effector, "fingers", file.endEffectors[e].fingers, issues);
      ReadMapEntries(effector, "linkGroups", file.endEffectors[e].linkGroups, issues);
      picojson::object const& entry = effector.get<picojson::object>();
      if (auto const fingers = entry.find("fingers"); fingers != entry.end()) {
        for (auto const& [name, finger] : fingers->second.get<picojson::object>()) {
          ReadMapEntries(
              finger, "linkGroups", file.endEffectors[e].fingers[name].linkGroups, issues);
        }
      }
    }
  }
  if (issues > 0) {
    error = path + ": " + std::to_string(issues) + " values do not fit the registry's fields";
    return false;
  }
  fs::path const assets =
      (fs::path{path}.parent_path() / fs::path{file.assetsRoot}).lexically_normal();
  std::string problem;
  std::vector<RobotActuator> actuators;
  std::unordered_map<std::string, Arm const*> arms;
  for (Arm const& arm : file.arms) {
    if (arm.name.empty() || arms.contains(arm.name) ||
        !(arm.jointFilter.empty() || arm.jointFilter.size() == 3)) {
      error = path + ": an arm without a unique name or a bad joint filter";
      return false;
    }
    if (!ParseActuators(arm.actuators, actuators, problem)) {
      error = path + ": arm " + arm.name + "'s " + problem;
      return false;
    }
    auto const valid = [](std::vector<double> const& values) {
      return !values.empty() && std::all_of(values.begin(), values.end(), [](double x) {
        return std::isfinite(x) && x >= 0.0;
      });
    };
    bool const sets = std::all_of(
                          arm.armatures.begin(),
                          arm.armatures.end(),
                          [&valid](auto const& set) { return valid(set.second); }) &&
        std::all_of(arm.frictions.begin(), arm.frictions.end(), [&valid](auto const& set) {
                        return valid(set.second.coulomb) &&
                            set.second.viscous.size() == set.second.coulomb.size() &&
                            valid(set.second.viscous);
                      });
    if (!sets || (!arm.armature.empty() && !arm.armatures.contains(arm.armature)) ||
        (!arm.friction.empty() && !arm.frictions.contains(arm.friction))) {
      error = path + ": arm " + arm.name +
          "'s armatures or frictions are not finite non-negative values (a friction set's "
          "viscous one per coulomb), or its armature or friction names none of them";
      return false;
    }
    for (auto const& [side, s] : arm.sides) {
      if (!ParseActuators(s.actuators, actuators, problem)) {
        error = path + ": arm " + arm.name + "'s " + side + " side's " + problem;
        return false;
      }
    }
    arms.emplace(arm.name, &arm);
  }
  std::unordered_map<std::string, EndEffector const*> effectors;
  for (EndEffector const& effector : file.endEffectors) {
    if (effector.name.empty() || effectors.contains(effector.name)) {
      error = path + ": an end effector without a unique name";
      return false;
    }
    if (!CheckEndEffector(effector, problem)) {
      error = path + ": " + problem;
      return false;
    }
    if (!ParseActuators(effector.actuators, actuators, problem)) {
      error = path + ": end effector " + effector.name + "'s " + problem;
      return false;
    }
    effectors.emplace(effector.name, &effector);
  }
  RobotRegistry loaded;
  for (EndEffector const& effector : file.endEffectors) {
    loaded.endEffectorLinkGroups.emplace(
        effector.name,
        EndEffectorLinkGroups{
            .linkGroups = Ordered(effector.linkGroups), .fingers = ReadFingers(effector)});
  }
  for (FileRobot const& entry : file.robots) {
    RobotRoles robot;
    if (!ReadRobot(entry, assets, arms, effectors, robot, problem)) {
      error = path + ": " + problem;
      return false;
    }
    if (robot.name.empty() || loaded.Find(robot.name) != nullptr) {
      error = path + ": robot names must be unique and not empty";
      return false;
    }
    loaded.robots.push_back(std::move(robot));
  }
  loaded.source = path;
  registry = std::move(loaded);
  return true;
}

RobotRoles const* InferRobot(
    RobotRegistry const& registry,
    std::string const& bot,
    std::string const& name,
    std::string& error) {
  std::vector<RobotRoles const*> const fits = registry.ForBot(bot);
  if (!name.empty()) {
    RobotRoles const* const named = registry.Find(name);
    if (named == nullptr) {
      error = registry.source + " has no robot '" + name + "'";
      return nullptr;
    }
    if (std::find(fits.begin(), fits.end(), named) == fits.end()) {
      error = "robot " + name + " does not simulate " + bot + " (" + registry.source + ")";
      return nullptr;
    }
    return named;
  }
  if (fits.size() != 1) {
    std::vector<std::string> names;
    for (RobotRoles const* robot : fits) {
      names.push_back(robot->name);
    }
    error = fits.empty() ? "no robot of " + registry.source + " simulates " + bot
                         : "robots " + Join(names) + " all simulate " + bot + "; name one";
    return nullptr;
  }
  return fits.front();
}

bool CheckRobotRoles(
    RobotRoles const& robot,
    robotics::BotPrefab const& prefab,
    std::string& error) {
  auto const fail = [&](std::string const& problem) {
    error = "robot " + robot.name + ": " + problem;
    return false;
  };
  std::unordered_map<std::string, int> linkIndex;
  for (std::size_t l = 0; l < prefab.links.size(); ++l) {
    linkIndex.emplace(std::string{prefab.links[l].name.c_str()}, static_cast<int>(l));
  }
  std::vector<std::string> links{robot.baseLink};
  if (!robot.arm.empty()) {
    links.push_back(robot.toolLink);
  }
  links.insert(links.end(), robot.collisionLinks.begin(), robot.collisionLinks.end());
  for (auto const& [group, members] : robot.linkGroups) {
    links.insert(links.end(), members.begin(), members.end());
  }
  if (!robot.endEffector.empty()) {
    links.push_back(robot.mountLink);
    links.insert(links.end(), robot.graspSurfaces.begin(), robot.graspSurfaces.end());
    if (!robot.palmLink.empty()) {
      links.push_back(robot.palmLink);
    }
    for (RobotFinger const& finger : robot.fingers) {
      links.push_back(finger.base);
      links.push_back(finger.tip);
      links.insert(links.end(), finger.surfaces.begin(), finger.surfaces.end());
      for (auto const& [group, members] : finger.linkGroups) {
        links.insert(links.end(), members.begin(), members.end());
      }
    }
  }
  if (robot.tcp) {
    links.push_back(robot.tcp->link);
  }
  std::set<std::string> missing;
  for (std::string const& link : links) {
    if (!linkIndex.contains(link)) {
      missing.insert(link);
    }
  }
  if (!missing.empty()) {
    return fail("no links " + Join({missing.begin(), missing.end()}));
  }
  auto const below = [&](int link, int ancestor) {
    for (int l = link; l >= 0; l = prefab.links[l].parentLink) {
      if (l == ancestor) {
        return true;
      }
    }
    return false;
  };
  for (RobotFinger const& finger : robot.fingers) {
    if (!below(linkIndex.at(finger.tip), linkIndex.at(finger.base))) {
      return fail("finger " + finger.name + "'s tip " + finger.tip + " is not below its base");
    }
  }
  std::set<std::string> chain;
  int const base = linkIndex.at(robot.baseLink);
  for (int l = robot.arm.empty() ? -1 : linkIndex.at(robot.toolLink); l >= 0;
       l = prefab.links[l].parentLink) {
    chain.insert(std::string{prefab.links[l].name.c_str()});
    if (l == base) {
      break;
    }
  }
  std::vector<std::string> offChain;
  for (std::string const& link : robot.collisionLinks) {
    if (!chain.contains(link)) {
      offChain.push_back(link);
    }
  }
  if (!offChain.empty()) {
    return fail("collision links " + Join(offChain) + " are not on the arm's chain");
  }
  std::unordered_map<std::string, int> dofJoints;
  for (int const j : prefab._dofIndices) {
    if (j > 0) {
      dofJoints.emplace(std::string{prefab.joints[j].name.c_str()}, j);
    }
  }
  std::set<std::string> arm{robot.armJoints.begin(), robot.armJoints.end()};
  std::vector<std::string> const& effectorJoints = robot.EndEffectorJoints();
  std::set<std::string> effector{effectorJoints.begin(), effectorJoints.end()};
  std::vector<std::string> noDof;
  std::vector<std::string> both;
  for (std::string const& joint : robot.armJoints) {
    if (!dofJoints.contains(joint)) {
      noDof.push_back(joint);
    }
    if (effector.contains(joint)) {
      both.push_back(joint);
    }
  }
  for (std::string const& joint : effectorJoints) {
    if (!dofJoints.contains(joint)) {
      noDof.push_back(joint);
    }
  }
  if (!noDof.empty()) {
    return fail("no DOF joints " + Join(noDof));
  }
  if (!both.empty()) {
    return fail("joints " + Join(both) + " are in both parts");
  }
  std::vector<std::string> uncovered;
  for (auto const& [joint, index] : dofJoints) {
    if (!arm.contains(joint) && !effector.contains(joint)) {
      uncovered.push_back(joint);
    }
  }
  std::sort(uncovered.begin(), uncovered.end());
  if (!uncovered.empty() && !robot.width) {
    return fail("joints " + Join(uncovered) + " belong to no part");
  }
  if (robot.width) {
    WidthCommand const& command = *robot.width;
    for (std::size_t i = 0; i < command.actuated.size(); ++i) {
      std::optional<std::pair<double, double>> const limits =
          ScalarLimits(prefab.joints[dofJoints.at(command.actuated[i])]);
      if (!limits) {
        continue;
      }
      for (double const position : {command.open[i], command.closed[i]}) {
        if (position < limits->first - 1e-6 || position > limits->second + 1e-6) {
          return fail(
              command.actuated[i] + " command " + std::to_string(position) + " outside [" +
              std::to_string(limits->first) + ", " + std::to_string(limits->second) + "]");
        }
      }
    }
  }
  return true;
}

std::vector<std::string> MissingCapabilities(
    RobotRoles const& robot,
    std::vector<std::string> const& required) {
  std::set<std::string> const capabilities = robot.Capabilities();
  std::vector<std::string> missing;
  for (std::string const& capability : required) {
    if (!capabilities.contains(capability)) {
      missing.push_back(capability);
    }
  }
  return missing;
}

} // namespace superdex::lab
