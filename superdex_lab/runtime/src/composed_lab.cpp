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

#include <superdex_lab/composed_lab.h>
#include <superdex_lab/run_config.h>

#include "dr/apply.h"

#include "robot_setup.h"

#include <superdex_lab/controllers/lab_joint_pd.h>
#include <superdex_lab/robots.h>

#include <superdex_robotics/control_lowering.h>
#include <superdex_robotics/core/loader.h>
#include <superdex_robotics/scene/bot_scene.h>
#include <superdex_robotics/utils/bot_overrides.h>
#include <superdex_robotics/utils/bot_utils.h>
#include <superdex_robotics/utils/file_utils.h>

#include <mochi_core/utils/defer.h>
#include <mochi_core/utils/error.h>
#include <mochi_core/utils/file_utils.h>
#include <mochi_physics/utils/mochi_path_remap.h>
#include <mochi_physics/utils/mochi_prefab.h>
#include <simple_reflection/simple_reflection.h>

#include <picojson/picojson.h>

#define XXH_INLINE_ALL
#include <xxhash.h>

#include <Eigen/Geometry>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <mutex>
#include <unordered_set>
#if defined(__linux__)
#include <fcntl.h>
#include <linux/fs.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif
#include <filesystem>
#include <fstream>
#include <functional>
#include <set>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

namespace superdex::lab {
namespace {

using namespace mochi;
using namespace superdex::robotics;
namespace fs = std::filesystem;

bool Refuse(std::string& error, std::string message) {
  error = std::move(message);
  return false;
}

std::string ToStdString(DynamicString const& s) {
  return {s.c_str(), s.size()};
}

DynamicString ToDynamicString(std::string_view s) {
  return DynamicString{s.data(), s.size()};
}

bool IsFiniteNumber(picojson::value const& v) {
  return v.is<double>() && std::isfinite(v.get<double>());
}

bool ParseJsonText(std::string_view text, picojson::value& out, std::string& error) {
  std::string err;
  picojson::parse(out, text.begin(), text.end(), &err);
  if (!err.empty()) {
    return Refuse(error, "JSON parse error: " + err);
  }
  return true;
}

pinocchio::SE3 TransformRtToPinocchioSE3(TransformRT const& xf) {
  Real4 const q = xf.GetRotation().ToReal4();
  Eigen::Quaterniond const eq(
      static_cast<double>(q[3]),
      static_cast<double>(q[0]),
      static_cast<double>(q[1]),
      static_cast<double>(q[2]));
  Eigen::Vector3d const t(
      static_cast<double>(xf.GetTranslation()[0]),
      static_cast<double>(xf.GetTranslation()[1]),
      static_cast<double>(xf.GetTranslation()[2]));
  return {eq.normalized().toRotationMatrix(), t};
}

pinocchio::SE3 RobotFrameToPinocchioSE3(RobotFrame const& frame) {
  Real4 const q = frame.rotation.ToReal4();
  Eigen::Quaterniond const eq(
      static_cast<double>(q[3]),
      static_cast<double>(q[0]),
      static_cast<double>(q[1]),
      static_cast<double>(q[2]));
  Eigen::Vector3d const t(
      static_cast<double>(frame.offset[0]),
      static_cast<double>(frame.offset[1]),
      static_cast<double>(frame.offset[2]));
  return {eq.normalized().toRotationMatrix(), t};
}

bool ParseControllerCalibration(
    std::string const& json,
    control::ControllerInertialCalibration& out,
    std::string& error,
    std::string const& anchorFile = {},
    std::string const& fallbackDir = {}) {
  out = {};
  if (json.empty()) {
    return Refuse(error, "controllerCalibration is required on composed slots");
  }
  picojson::value root;
  if (!ParseJsonText(json, root, error)) {
    return Refuse(error, "controllerCalibration: " + error);
  }
  if (!root.is<picojson::object>()) {
    return Refuse(error, "controllerCalibration must be a JSON object");
  }
  picojson::object const& obj = root.get<picojson::object>();
  auto const modeIt = obj.find("mode");
  if (modeIt == obj.end() || !modeIt->second.is<std::string>()) {
    return Refuse(error, "controllerCalibration.mode must be a string");
  }
  out.mode = modeIt->second.get<std::string>();
  if (out.mode == "fitted_nominal") {
    return Refuse(
        error,
        "controllerCalibration.mode 'fitted_nominal' is removed; use \"vetted_calibration\" or "
        "\"zero\"");
  }
  if (out.mode != "vetted_calibration" && out.mode != "zero") {
    return Refuse(error, R"(controllerCalibration.mode must be "vetted_calibration" or "zero")");
  }
  for (auto const& [k, v] : obj) {
    if (k == "mode") {
      continue;
    }
    if (k == "source") {
      if (!v.is<std::string>()) {
        return Refuse(error, "controllerCalibration.source must be a string");
      }
      out.source = v.get<std::string>();
    } else if (k == "authorityArtifact") {
      if (!v.is<std::string>() || v.get<std::string>().empty()) {
        return Refuse(error, "controllerCalibration.authorityArtifact must be a non-empty string");
      }
      out.authorityArtifact =
          ResolveAuthorityArtifactPath(v.get<std::string>(), anchorFile, fallbackDir);
    } else if (k == "authorityHash") {
      if (!v.is<std::string>() || v.get<std::string>().empty()) {
        return Refuse(error, "controllerCalibration.authorityHash must be a non-empty string");
      }
      out.authorityHash = v.get<std::string>();
    } else if (k == "authorityVersion") {
      if (!v.is<std::string>() || v.get<std::string>().empty()) {
        return Refuse(error, "controllerCalibration.authorityVersion must be a non-empty string");
      }
      out.authorityVersion = v.get<std::string>();
    } else if (k == "apparentArmature") {
      if (!v.is<picojson::object>()) {
        return Refuse(error, "controllerCalibration.apparentArmature must be an object");
      }
      for (auto const& [jn, av] : v.get<picojson::object>()) {
        if (!IsFiniteNumber(av) || av.get<double>() < 0.0) {
          return Refuse(
              error,
              "controllerCalibration.apparentArmature." + jn + " must be finite and non-negative");
        }
        out.apparentArmature[jn] = av.get<double>();
      }
    } else {
      return Refuse(error, "controllerCalibration: unknown key '" + k + "'");
    }
  }
  return true;
}

bool ParseEigenVectorField(
    picojson::object const& obj,
    char const* key,
    Eigen::VectorXd& dst,
    std::string& error) {
  auto const it = obj.find(key);
  if (it == obj.end() || !it->second.is<picojson::array>()) {
    return Refuse(error, std::string("velocityEnvelope.") + key + " must be a numeric array");
  }
  picojson::array const& arr = it->second.get<picojson::array>();
  dst.resize(static_cast<Eigen::Index>(arr.size()));
  for (std::size_t i = 0; i < arr.size(); ++i) {
    if (!IsFiniteNumber(arr[i])) {
      return Refuse(error, std::string("velocityEnvelope.") + key + " contains non-finite value");
    }
    dst[static_cast<Eigen::Index>(i)] = arr[i].get<double>();
  }
  return true;
}

bool ParseControllerLimits(
    std::string const& json,
    control::ControllerLimits& out,
    std::string& error) {
  out = {};
  if (json.empty()) {
    return true;
  }
  picojson::value root;
  if (!ParseJsonText(json, root, error)) {
    return Refuse(error, "controllerLimits: " + error);
  }
  if (!root.is<picojson::object>()) {
    return Refuse(error, "controllerLimits must be a JSON object");
  }
  picojson::object const& obj = root.get<picojson::object>();
  if (obj.contains("velocityEnvelope") && obj.contains("velocity_envelope")) {
    return Refuse(error, "controllerLimits sets both velocityEnvelope and velocity_envelope");
  }
  for (auto const& [k, v] : obj) {
    if (k == "positionBounds") {
      if (!v.is<picojson::object>()) {
        return Refuse(error, "controllerLimits.positionBounds must be an object");
      }
      for (auto const& [jn, bv] : v.get<picojson::object>()) {
        if (!bv.is<picojson::array>() || bv.get<picojson::array>().size() != 2 ||
            !IsFiniteNumber(bv.get<picojson::array>()[0]) ||
            !IsFiniteNumber(bv.get<picojson::array>()[1])) {
          return Refuse(error, "controllerLimits.positionBounds." + jn + " must be [lo, hi]");
        }
        double const lo = bv.get<picojson::array>()[0].get<double>();
        double const hi = bv.get<picojson::array>()[1].get<double>();
        if (lo >= hi) {
          return Refuse(
              error,
              "controllerLimits.positionBounds." + jn + " must have strictly ordered lo < hi");
        }
        out.positionBounds[jn] = {lo, hi};
      }
    } else if (k == "velocityLimits") {
      if (!v.is<picojson::object>()) {
        return Refuse(error, "controllerLimits.velocityLimits must be an object");
      }
      for (auto const& [jn, vv] : v.get<picojson::object>()) {
        if (!IsFiniteNumber(vv) || vv.get<double>() <= 0.0) {
          return Refuse(
              error, "controllerLimits.velocityLimits." + jn + " must be finite and positive");
        }
        out.velocityLimits[jn] = vv.get<double>();
      }
    } else if (k == "effortLimits") {
      if (!v.is<picojson::object>()) {
        return Refuse(error, "controllerLimits.effortLimits must be an object");
      }
      for (auto const& [jn, ev] : v.get<picojson::object>()) {
        if (!IsFiniteNumber(ev) || ev.get<double>() <= 0.0) {
          return Refuse(
              error, "controllerLimits.effortLimits." + jn + " must be finite and positive");
        }
        out.effortLimits[jn] = ev.get<double>();
      }
    } else if (k == "velocityEnvelope" || k == "velocity_envelope") {
      if (!v.is<picojson::object>()) {
        return Refuse(error, "controllerLimits.velocityEnvelope must be an object");
      }
      auto const& evo = v.get<picojson::object>();
      if (evo.contains("position_lower") && evo.contains("positionLower")) {
        return Refuse(
            error, "controllerLimits.velocityEnvelope sets both positionLower and position_lower");
      }
      if (evo.contains("position_upper") && evo.contains("positionUpper")) {
        return Refuse(
            error, "controllerLimits.velocityEnvelope sets both positionUpper and position_upper");
      }
      char const* const loKey = evo.contains("position_lower") ? "position_lower" : "positionLower";
      char const* const hiKey = evo.contains("position_upper") ? "position_upper" : "positionUpper";
      if (!ParseEigenVectorField(evo, loKey, out.velocityEnvelope.positionLower, error) ||
          !ParseEigenVectorField(evo, hiKey, out.velocityEnvelope.positionUpper, error) ||
          !ParseEigenVectorField(evo, "gain", out.velocityEnvelope.gain, error) ||
          !ParseEigenVectorField(evo, "offset", out.velocityEnvelope.offset, error)) {
        return false;
      }
    } else if (k == "couplings") {
      if (!v.is<picojson::array>()) {
        return Refuse(error, "controllerLimits.couplings must be an array");
      }
      for (picojson::value const& item : v.get<picojson::array>()) {
        if (!item.is<picojson::object>()) {
          return Refuse(error, "controllerLimits.couplings entries must be objects");
        }
        auto const& co = item.get<picojson::object>();
        control::DiffIkJointCoupling c;
        auto const readNum = [&co](char const* name, double& dst) -> bool {
          auto const it = co.find(name);
          if (it == co.end() || !IsFiniteNumber(it->second)) {
            return false;
          }
          dst = it->second.get<double>();
          return true;
        };
        auto const readIndex = [&](char const* name, int& dst) -> bool {
          double raw = 0.0;
          if (!readNum(name, raw) || raw < 0.0 || std::trunc(raw) != raw ||
              raw > static_cast<double>(std::numeric_limits<int>::max())) {
            return false;
          }
          dst = static_cast<int>(raw);
          return true;
        };
        if (!readIndex("first", c.first) || !readIndex("second", c.second) ||
            !readNum("intercept", c.intercept) || !readNum("slope", c.slope) ||
            !readNum("margin", c.margin) || !readNum("influence", c.influence)) {
          return Refuse(
              error,
              "controllerLimits.couplings entry requires non-negative integer first/second and "
              "finite intercept, slope, margin, influence");
        }
        auto const readOptionalPositive = [&](char const* key) -> int {
          auto const it = co.find(key);
          if (it == co.end()) {
            return 0;
          }
          if (!IsFiniteNumber(it->second) || it->second.get<double>() <= 0.0) {
            return -1;
          }
          c.maxApproachSpeed = it->second.get<double>();
          return 1;
        };
        int const camelSpeed = readOptionalPositive("maxApproachSpeed");
        int const snakeSpeed = readOptionalPositive("max_approach_speed");
        if (camelSpeed < 0 || snakeSpeed < 0) {
          return Refuse(
              error,
              "controllerLimits.couplings maxApproachSpeed must be a positive finite number");
        }
        if (camelSpeed > 0 && snakeSpeed > 0) {
          return Refuse(
              error,
              "controllerLimits.couplings entry sets both maxApproachSpeed and max_approach_speed");
        }
        out.couplings.push_back(c);
      }
    } else {
      return Refuse(error, "controllerLimits: unknown key '" + k + "'");
    }
  }
  return true;
}

bool LowerSceneCollisionEntries(
    Span<SceneColliderEntry const> entries,
    control::SceneCollisionSet& out,
    std::string& error) {
  out.bodies.clear();
  std::set<std::string> seenNames;
  for (SceneColliderEntry const& e : entries) {
    std::string const name = ToStdString(e.name);
    if (name.empty()) {
      return Refuse(error, "sceneCollision entry missing required 'name'");
    }
    if (!seenNames.insert(name).second) {
      return Refuse(error, "sceneCollision duplicate body name '" + name + "'");
    }
    std::string const shape = ToStdString(e.shape);
    if (shape != "box" && shape != "sphere" && shape != "capsule") {
      return Refuse(
          error, "sceneCollision." + name + R"(.shape must be "box", "sphere", or "capsule")");
    }
    control::SceneCollisionBody b;
    b.name = name;
    b.group = e.group.empty() ? std::string("scene") : ToStdString(e.group);
    b.shape = shape;
    b.pose = TransformRtToPinocchioSE3(e.pose);
    b.halfExtents = Eigen::Vector3d(
        static_cast<double>(e.halfExtents[0]),
        static_cast<double>(e.halfExtents[1]),
        static_cast<double>(e.halfExtents[2]));
    b.p0 = Eigen::Vector3d(
        static_cast<double>(e.p0[0]), static_cast<double>(e.p0[1]), static_cast<double>(e.p0[2]));
    b.p1 = Eigen::Vector3d(
        static_cast<double>(e.p1[0]), static_cast<double>(e.p1[1]), static_cast<double>(e.p1[2]));
    b.radius = static_cast<double>(e.radius);
    if (shape == "box") {
      if (!(b.halfExtents.allFinite() && (b.halfExtents.array() > 0.0).all())) {
        return Refuse(
            error, "sceneCollision." + name + " box requires positive finite halfExtents");
      }
    } else {
      if (!std::isfinite(b.radius) || b.radius <= 0.0) {
        return Refuse(error, "sceneCollision." + name + " requires positive finite radius");
      }
      if (shape == "capsule" && (!b.p0.allFinite() || !b.p1.allFinite())) {
        return Refuse(error, "sceneCollision." + name + " capsule requires finite p0/p1");
      }
    }
    out.bodies.push_back(std::move(b));
  }
  return true;
}

bool CollectEncoderZeroOffsetEntries(
    Span<EncoderZeroOffsetEntry const> entries,
    std::string const& botName,
    std::map<std::string, double>& out,
    std::string& error) {
  out.clear();
  for (EncoderZeroOffsetEntry const& e : entries) {
    std::string const jn = ToStdString(e.joint);
    if (jn.empty()) {
      return Refuse(error, "bots." + botName + ".encoderZeroOffsets: empty joint name");
    }
    if (!std::isfinite(e.value)) {
      return Refuse(
          error, "bots." + botName + ".encoderZeroOffsets." + jn + ": value must be finite");
    }
    if (!out.emplace(jn, e.value).second) {
      return Refuse(error, "bots." + botName + ".encoderZeroOffsets: duplicate joint '" + jn + "'");
    }
  }
  return true;
}

bool BuildSlotModel(
    std::string const& slotName,
    SlotBot const& choice,
    RobotRegistry const* registry,
    control::RobotDescription description,
    ComposedSlotModel& out,
    std::string& error,
    std::string const& anchorFile = {},
    std::string const& fallbackDir = {}) {
  out = {};
  out.slot = slotName;
  out.bot = choice.bot;
  out.description = std::move(description);

  if (!ParseControllerCalibration(
          choice.controllerCalibration, out.calibration, error, anchorFile, fallbackDir)) {
    return Refuse(error, "slots." + slotName + ": " + error);
  }
  if (choice.controllerLimits.empty()) {
    return Refuse(error, "slots." + slotName + ": controllerLimits is required on composed slots");
  }
  if (!ParseControllerLimits(choice.controllerLimits, out.limits, error)) {
    return Refuse(error, "slots." + slotName + ": " + error);
  }
  if (auto const armIt = choice.controllers.find("arm"); armIt != choice.controllers.end() &&
      armIt->second == "osc_v3" && !out.limits.couplings.empty()) {
    return Refuse(error, "slots." + slotName + ": joint coupling not supported by osc_v3");
  }

  RobotRoles const* roles = nullptr;
  if (registry != nullptr && !choice.robot.empty()) {
    roles = registry->Find(choice.robot);
    if (roles == nullptr) {
      return Refuse(
          error,
          "slots." + slotName + ": robot '" + choice.robot + "' not found in " + registry->source);
    }
  }

  std::map<std::string, control::JointDescription const*> jointsByName;
  std::vector<std::string> movableInOrder;
  for (control::JointDescription const& jd : out.description.joints) {
    jointsByName[jd.name] = &jd;
    if (jd.kind != control::JointKind::Fixed) {
      movableInOrder.push_back(jd.name);
    }
  }

  std::vector<std::string> controlledJoints;
  std::vector<std::string> passiveJoints;
  if (roles != nullptr && !roles->armJoints.empty()) {
    std::unordered_set<std::string> controlledSet(roles->armJoints.begin(), roles->armJoints.end());
    for (std::string const& name : movableInOrder) {
      if (controlledSet.contains(name)) {
        controlledJoints.push_back(name);
      } else {
        passiveJoints.push_back(name);
      }
    }
    if (controlledJoints.size() != roles->armJoints.size()) {
      return Refuse(
          error,
          "slots." + slotName + ": RobotDescription is missing one or more arm joints of robot '" +
              roles->name + "'");
    }
  } else {
    controlledJoints = movableInOrder;
  }

  int const nCtrl = static_cast<int>(controlledJoints.size());
  control::RobotModelConfig modelCfg;
  modelCfg.description = out.description;
  modelCfg.controlledJoints = controlledJoints;
  modelCfg.passiveJoints = passiveJoints;
  modelCfg.gravityCompensation = (choice.gravityCompensated || choice.driver.gravity != "none")
      ? control::GravityCompensation::None
      : control::GravityCompensation::Full;

  // Armature strictly from ControllerInertialCalibration ("vetted_calibration" or "zero" only).
  Error armStatus;
  modelCfg.armature = robotics::ResolveControllerArmature(
      out.description, out.calibration, controlledJoints, armStatus);
  if (!armStatus.IsOK()) {
    return Refuse(error, "slots." + slotName + ": " + armStatus.GetDescription());
  }

  std::set<std::string> const controlledJointSet(controlledJoints.begin(), controlledJoints.end());
  for (auto const& [jn, _] : out.limits.positionBounds) {
    if (!controlledJointSet.contains(jn)) {
      return Refuse(
          error,
          "slots." + slotName +
              ": controllerLimits.positionBounds names unknown controlled joint '" + jn + "'");
    }
  }
  for (auto const& [jn, _] : out.limits.velocityLimits) {
    if (!controlledJointSet.contains(jn)) {
      return Refuse(
          error,
          "slots." + slotName +
              ": controllerLimits.velocityLimits names unknown controlled joint '" + jn + "'");
    }
  }
  for (control::DiffIkJointCoupling const& c : out.limits.couplings) {
    if (c.first < 0 || c.first >= nCtrl || c.second < 0 || c.second >= nCtrl ||
        c.first == c.second) {
      return Refuse(
          error,
          "slots." + slotName + ": controllerLimits.couplings indices (" + std::to_string(c.first) +
              ", " + std::to_string(c.second) + ") out of range for controlled DOF count " +
              std::to_string(nCtrl));
    }
  }
  for (auto const& [jn, _] : out.limits.effortLimits) {
    if (!controlledJointSet.contains(jn)) {
      return Refuse(
          error,
          "slots." + slotName + ": controllerLimits.effortLimits names unknown controlled joint '" +
              jn + "'");
    }
  }
  if (!out.limits.positionBounds.empty()) {
    modelCfg.limitOverrides.positionLower.resize(nCtrl);
    modelCfg.limitOverrides.positionUpper.resize(nCtrl);
    for (int i = 0; i < nCtrl; ++i) {
      std::string const& jn = controlledJoints[static_cast<std::size_t>(i)];
      auto const it = out.limits.positionBounds.find(jn);
      if (it != out.limits.positionBounds.end()) {
        modelCfg.limitOverrides.positionLower[i] = it->second[0];
        modelCfg.limitOverrides.positionUpper[i] = it->second[1];
      } else {
        control::JointDescription const* jd = jointsByName.at(jn);
        modelCfg.limitOverrides.positionLower[i] = jd->posLower;
        modelCfg.limitOverrides.positionUpper[i] = jd->posUpper;
      }
    }
  }
  if (!out.limits.velocityLimits.empty()) {
    modelCfg.limitOverrides.velocity.resize(nCtrl);
    for (int i = 0; i < nCtrl; ++i) {
      std::string const& jn = controlledJoints[static_cast<std::size_t>(i)];
      auto const it = out.limits.velocityLimits.find(jn);
      if (it != out.limits.velocityLimits.end()) {
        modelCfg.limitOverrides.velocity[i] = it->second;
      } else {
        double const goldenVel = jointsByName.at(jn)->velocityLimit;
        modelCfg.limitOverrides.velocity[i] = goldenVel > 0.0 ? goldenVel : 1e6;
      }
    }
  }
  if (!out.limits.effortLimits.empty()) {
    modelCfg.limitOverrides.effort.resize(nCtrl);
    for (int i = 0; i < nCtrl; ++i) {
      std::string const& jn = controlledJoints[static_cast<std::size_t>(i)];
      auto const it = out.limits.effortLimits.find(jn);
      if (it != out.limits.effortLimits.end()) {
        modelCfg.limitOverrides.effort[i] = it->second;
      } else {
        double const goldenEff = jointsByName.at(jn)->effortLimit;
        modelCfg.limitOverrides.effort[i] = goldenEff > 0.0 ? goldenEff : 1e6;
      }
    }
  }
  if (!out.limits.velocityEnvelope.Empty()) {
    modelCfg.limitOverrides.velocityEnvelope = out.limits.velocityEnvelope;
  }

  modelCfg.couplings.reserve(out.limits.couplings.size());
  for (control::DiffIkJointCoupling const& c : out.limits.couplings) {
    modelCfg.couplings.push_back(
        control::JointCoupling{
            .first = c.first,
            .second = c.second,
            .intercept = c.intercept,
            .slope = c.slope,
            .margin = c.margin,
            .influence = c.influence,
            .maxApproachSpeed = c.maxApproachSpeed});
  }

  if (roles != nullptr) {
    RobotFrame tcp = choice.tcpFrame == "flange"
        ? RobotFrame{.link = roles->toolLink}
        : roles->tcp.value_or(RobotFrame{.link = roles->toolLink});
    if (!tcp.link.empty()) {
      bool const hasLink = std::any_of(
          out.description.links.begin(),
          out.description.links.end(),
          [&tcp](control::LinkDescription const& l) { return l.name == tcp.link; });
      if (hasLink) {
        modelCfg.frames.push_back(
            control::FrameConfig{
                .name = "osc_v3_task",
                .parentFrame = tcp.link,
                .placement = RobotFrameToPinocchioSE3(tcp)});
      }
    }
  }

  std::string modelErr;
  out.model = control::RobotModel::Create(modelCfg, modelErr);
  if (out.model == nullptr) {
    return Refuse(error, "slots." + slotName + ": RobotModel::Create failed: " + modelErr);
  }
  if (modelCfg.gravityCompensation == control::GravityCompensation::Full) {
    out.gravityModel = out.model;
  } else {
    control::RobotModelConfig gravCfg = modelCfg;
    gravCfg.gravityCompensation = control::GravityCompensation::Full;
    std::string gravErr;
    out.gravityModel = control::RobotModel::Create(gravCfg, gravErr);
    if (out.gravityModel == nullptr) {
      return Refuse(error, "slots." + slotName + ": gravity RobotModel::Create failed: " + gravErr);
    }
  }
  return true;
}

bool InjectTaskSpawnablePrefabs(
    LabConfig const& config,
    BotScenePrefab& scenePrefab,
    std::string& error) {
  if (config.taskSpawnablePrefabs.empty()) {
    return true;
  }
  picojson::value root;
  if (!ParseJsonText(config.taskSpawnablePrefabs, root, error)) {
    return Refuse(error, "taskSpawnablePrefabs: " + error);
  }
  fs::path const baseDir{superdex::lab::LabDirectory(config)};
  std::set<std::string> existing;
  for (PrefabEntry const& e : scenePrefab.scene.spawnablePrefabs) {
    existing.insert(ToStdString(e.name));
  }
  auto const addOne = [&](std::string const& name, std::string path) -> bool {
    if (name.empty() || path.empty()) {
      return Refuse(error, "taskSpawnablePrefabs entries require non-empty name and path");
    }
    if (!existing.insert(name).second) {
      return Refuse(error, "taskSpawnablePrefabs duplicates spawnable name '" + name + "'");
    }
    if (!path.starts_with(robotics::kRootPrefix) && !path.starts_with(robotics::kTagPrefix) &&
        fs::path{path}.is_relative() && !baseDir.empty()) {
      path = (baseDir / path).lexically_normal().string();
    }
    PrefabEntry entry;
    entry.name = ToDynamicString(name);
    entry.path = ToDynamicString(path);
    scenePrefab.scene.spawnablePrefabs.push_back(std::move(entry));
    return true;
  };

  if (root.is<picojson::array>()) {
    for (picojson::value const& elem : root.get<picojson::array>()) {
      if (!elem.is<picojson::object>()) {
        return Refuse(error, "taskSpawnablePrefabs array entries must be objects");
      }
      auto const& o = elem.get<picojson::object>();
      if (!o.contains("name") || !o.at("name").is<std::string>() || !o.contains("path") ||
          !o.at("path").is<std::string>()) {
        return Refuse(error, "taskSpawnablePrefabs entry requires string name and path");
      }
      if (!addOne(o.at("name").get<std::string>(), o.at("path").get<std::string>())) {
        return false;
      }
    }
    return true;
  }
  if (root.is<picojson::object>()) {
    for (auto const& [name, val] : root.get<picojson::object>()) {
      if (!val.is<std::string>()) {
        return Refuse(error, "taskSpawnablePrefabs." + name + " must be a path string");
      }
      if (!addOne(name, val.get<std::string>())) {
        return false;
      }
    }
    return true;
  }
  return Refuse(error, "taskSpawnablePrefabs must be a JSON array or object");
}

bool ValidateHeldBotControllers(
    LabConfig const& config,
    ComposedLabResolution const& resolved,
    std::string& error) {
  auto const lookup = resolved.BotLookup();
  for (std::string const& heldName : config.heldBots) {
    for (BotEntry const& entry : resolved.scenePrefab.bots) {
      if (ToStdString(entry.name) != heldName || !entry.controllers.empty()) {
        continue;
      }
      BotPrefab const* bp = lookup(std::string_view{entry.path.c_str(), entry.path.size()});
      if (bp != nullptr && bp->_numDofs > 0) {
        return Refuse(
            error,
            "heldBots entry '" + heldName +
                "' has movable DOFs but declares no controller on its scene BotEntry (author an "
                "explicit hold controller instead of relying on guessed gains)");
      }
    }
  }
  return true;
}

} // namespace

namespace {

bool ParseAndAssignCollisionPolicy(
    LabConfig const& config,
    ComposedLabResolution& out,
    std::string& error) {
  if (config.collisionPolicy.empty() && config.dynamicObstacles.empty()) {
    return true;
  }
  control::CollisionPolicy pol;
  if (!ParseLabCollisionPolicy(config.collisionPolicy, config.dynamicObstacles, pol, error)) {
    return false;
  }
  if (!pol.include.empty() || !pol.dynamicObstacles.empty()) {
    out.collisionPolicy = std::move(pol);
  } else {
    out.collisionPolicyDisabled = true;
  }
  return true;
}

bool LoadOptionalRobotRegistry(
    LabConfig const& config,
    std::optional<RobotRegistry>& registry,
    std::string& error) {
  if (config.robots.empty()) {
    return true;
  }
  std::string regErr;
  RobotRegistry reg;
  if (!LoadRobotRegistry(config.robots, reg, regErr)) {
    return Refuse(error, "robots registry '" + config.robots + "': " + regErr);
  }
  registry = std::move(reg);
  return true;
}

bool HasCrossArmCollisionPolicy(ComposedLabResolution const& out) {
  return out.collisionPolicy.has_value() &&
      std::find(
          out.collisionPolicy->include.begin(), out.collisionPolicy->include.end(), "cross_arm") !=
      out.collisionPolicy->include.end();
}

// Fail-closed check for a scene-defined controller `ctrlName` on slot `slotName`'s bot:
// - If no controller named `ctrlName` exists on the bot in `scenePrefab`, returns false (not a
//   scene-defined controller on this slot).
// - If the controller explicitly lists a non-empty `joints` array (top-level or in `actuators[]`)
//   and NONE of those joints belong to the slot's arm `ControlledJointNames()`, returns false
//   (hand/gripper controller).
// - Otherwise (e.g. `OSC_V1`/`V2`/`V3`/`*_SDC`/`JSC_V3`/`BASIC_OSC_PD` taking only link names,
//   `BASIC_JSC_PD` with empty args, or any controller whose listed joints overlap the arm), fails
//   closed and returns true so cross_arm without sharedIk is refused.
bool SceneControllerDrivesSlotArmJoints(
    std::string const& slotName,
    std::string const& botName,
    std::string_view ctrlName,
    BotScenePrefab const& scenePrefab,
    ComposedLabResolution const& out) {
  std::set<std::string> armJointSet;
  if (auto const modelIt = out.slotModels.find(slotName);
      modelIt != out.slotModels.end() && modelIt->second.model != nullptr) {
    std::vector<std::string> const& armJoints = modelIt->second.model->ControlledJointNames();
    armJointSet.insert(armJoints.begin(), armJoints.end());
  }
  for (BotEntry const& entry : scenePrefab.bots) {
    if (std::string_view(entry.name) != botName) {
      continue;
    }
    for (ControllerEntry const& c : entry.controllers) {
      if (std::string_view(c.name) != ctrlName) {
        continue;
      }
      if (c.initArgs.empty()) {
        return true; // e.g. BASIC_JSC_PD drives all joints
      }
      picojson::value root;
      std::string err;
      std::string const args(c.initArgs.c_str(), c.initArgs.size());
      picojson::parse(root, args.begin(), args.end(), &err);
      if (!err.empty() || !root.is<picojson::object>()) {
        return true; // fail closed on unparseable initArgs
      }
      auto const& obj = root.get<picojson::object>();
      bool listedAnyJoint = false;
      bool overlappedArm = false;
      auto const inspectJointArray = [&](picojson::array const& arr) {
        for (picojson::value const& elem : arr) {
          if (elem.is<std::string>()) {
            listedAnyJoint = true;
            if (armJointSet.contains(elem.get<std::string>())) {
              overlappedArm = true;
            }
          }
        }
      };
      if (auto const jIt = obj.find("joints");
          jIt != obj.end() && jIt->second.is<picojson::array>()) {
        inspectJointArray(jIt->second.get<picojson::array>());
      }
      if (auto const aIt = obj.find("actuators");
          aIt != obj.end() && aIt->second.is<picojson::array>()) {
        for (picojson::value const& act : aIt->second.get<picojson::array>()) {
          if (act.is<picojson::object>()) {
            auto const& ao = act.get<picojson::object>();
            if (auto const ajIt = ao.find("joints");
                ajIt != ao.end() && ajIt->second.is<picojson::array>()) {
              inspectJointArray(ajIt->second.get<picojson::array>());
            }
          }
        }
      }
      // Only exempt a scene controller when it explicitly lists joints and none are arm joints.
      if (listedAnyJoint && !overlappedArm && !armJointSet.empty()) {
        return false;
      }
      return true;
    }
  }
  return false;
}

// Count distinct slots whose arm role is driven across actions and actionFilters (after mapping,
// variant selection, and overrides), whether through the standard `<slot>.arm` controller or any
// scene-defined controller that fails closed as an arm driver (anything except a controller
// explicitly listing only non-arm joints). Refuse >= 2 driven arm slots when collisionPolicy
// enables cross_arm without sharedIk.spec.
bool CheckCrossArmRequiresSharedIk(
    LabConfig const& config,
    BotScenePrefab const& scenePrefab,
    ComposedLabResolution const& out,
    std::string& error) {
  if (!HasCrossArmCollisionPolicy(out) || !config.sharedIk.spec.empty()) {
    return true;
  }
  std::set<std::string> drivenArmSlots;
  auto const recordController = [&](std::string const& ctrl) {
    std::size_t const dot = ctrl.find('.');
    if (dot == std::string::npos) {
      return;
    }
    std::string const slotName = ctrl.substr(0, dot);
    std::string_view const part = std::string_view(ctrl).substr(dot + 1);
    auto const sIt = config.slots.find(slotName);
    if (sIt == config.slots.end()) {
      return;
    }
    if (part == "arm" ||
        SceneControllerDrivesSlotArmJoints(slotName, sIt->second.bot, part, scenePrefab, out)) {
      drivenArmSlots.insert(slotName);
    }
  };
  for (ActionSpec const& action : config.actions) {
    recordController(action.controller);
  }
  for (ActionFilterSpec const& filter : config.actionFilters) {
    recordController(filter.controller);
  }
  if (drivenArmSlots.size() >= 2) {
    return Refuse(
        error,
        "collisionPolicy enables cross_arm with " + std::to_string(drivenArmSlots.size()) +
            " independently driven arm slots; sharedIk.spec is required");
  }
  return true;
}

// One-directional containment: drop an inherited deviation ONLY when it sits at or under an
// already-audited narrower-or-equal scope write (`candidate` at or under `c`), never when a
// narrower write sits under a broader inherited record.
bool IsCoveredByAnyPath(std::string_view candidate, std::set<std::string> const& covered) {
  for (std::string const& c : covered) {
    if (IsPathAtOrUnder(candidate, c)) {
      return true;
    }
  }
  return false;
}

std::string Xxh3Hex(std::string_view data) {
  XXH64_hash_t const h = XXH3_64bits(data.data(), data.size());
  std::array<char, 17> buf{};
  std::snprintf(buf.data(), buf.size(), "%016" PRIx64, h);
  return {buf.data()};
}

bool WriteTextFile(fs::path const& path, std::string_view text, std::string& error) {
  std::error_code ec;
  if (path.has_parent_path()) {
    fs::create_directories(path.parent_path(), ec);
    if (ec) {
      return Refuse(error, "failed to create directory '" + path.parent_path().string() + "'");
    }
  }
  static std::atomic<uint64_t> s_tmpCounter{0};
  uint64_t const seq = s_tmpCounter.fetch_add(1, std::memory_order_relaxed);
  fs::path const tmpPath = path.string() + ".tmp." + std::to_string(seq) + "." + Xxh3Hex(text);
  std::ofstream out(tmpPath, std::ios::binary | std::ios::trunc);
  if (!out) {
    return Refuse(error, "failed to open '" + path.string() + "' for writing");
  }
  if (!text.empty()) {
    out.write(text.data(), static_cast<std::streamsize>(text.size()));
  }
  out.flush();
  out.close();
  if (!out) {
    std::error_code rmEc;
    fs::remove(tmpPath, rmEc);
    return Refuse(error, "failed to write/flush '" + path.string() + "'");
  }
  fs::rename(tmpPath, path, ec);
  if (ec) {
    std::error_code rmEc;
    fs::remove(tmpPath, rmEc);
    return Refuse(error, "failed to commit '" + path.string() + "': " + ec.message());
  }
  return true;
}

bool ReadTextFile(fs::path const& path, std::string& out, std::string& error) {
  Error err;
  out = mochi::ReadFileString(path, err);
  if (!err.IsOK()) {
    return Refuse(error, "failed to read '" + path.string() + "': " + err.GetDescription());
  }
  return true;
}

picojson::value SerializeTransformRt(TransformRT const& xf) {
  Real3 const t = xf.GetTranslation();
  Real4 const q = xf.GetRotation().ToReal4();
  picojson::array ta{
      picojson::value{static_cast<double>(t[0])},
      picojson::value{static_cast<double>(t[1])},
      picojson::value{static_cast<double>(t[2])}};
  picojson::array qa{
      picojson::value{static_cast<double>(q[0])},
      picojson::value{static_cast<double>(q[1])},
      picojson::value{static_cast<double>(q[2])},
      picojson::value{static_cast<double>(q[3])}};
  return picojson::value{
      picojson::object{{"translation", picojson::value{ta}}, {"rotation", picojson::value{qa}}}};
}

bool ParseTransformRt(picojson::value const& v, TransformRT& out, std::string& error) {
  if (!v.is<picojson::object>()) {
    return Refuse(error, "nominalWorldFromRoot must be an object");
  }
  auto const& o = v.get<picojson::object>();
  auto const tIt = o.find("translation");
  auto const rIt = o.find("rotation");
  if (tIt == o.end() || !tIt->second.is<picojson::array>() ||
      tIt->second.get<picojson::array>().size() != 3 || rIt == o.end() ||
      !rIt->second.is<picojson::array>() || rIt->second.get<picojson::array>().size() != 4) {
    return Refuse(error, "nominalWorldFromRoot requires translation[3] and rotation[4]");
  }
  auto const& ta = tIt->second.get<picojson::array>();
  auto const& qa = rIt->second.get<picojson::array>();
  for (int i = 0; i < 3; ++i) {
    if (!IsFiniteNumber(ta[static_cast<std::size_t>(i)])) {
      return Refuse(error, "nominalWorldFromRoot.translation contains non-finite value");
    }
  }
  for (int i = 0; i < 4; ++i) {
    if (!IsFiniteNumber(qa[static_cast<std::size_t>(i)])) {
      return Refuse(error, "nominalWorldFromRoot.rotation contains non-finite value");
    }
  }
  out = TransformRT(
      Quaternion(
          static_cast<real>(qa[0].get<double>()),
          static_cast<real>(qa[1].get<double>()),
          static_cast<real>(qa[2].get<double>()),
          static_cast<real>(qa[3].get<double>())),
      Real3{
          static_cast<real>(ta[0].get<double>()),
          static_cast<real>(ta[1].get<double>()),
          static_cast<real>(ta[2].get<double>())});
  return true;
}

picojson::value SerializeCalibrationJson(control::ControllerInertialCalibration const& cal) {
  picojson::object o;
  o["mode"] = picojson::value{cal.mode};
  if (!cal.source.empty()) {
    o["source"] = picojson::value{cal.source};
  }
  if (!cal.authorityArtifact.empty()) {
    o["authorityArtifact"] = picojson::value{cal.authorityArtifact};
  }
  if (!cal.authorityHash.empty()) {
    o["authorityHash"] = picojson::value{cal.authorityHash};
  }
  if (!cal.authorityVersion.empty()) {
    o["authorityVersion"] = picojson::value{cal.authorityVersion};
  }
  if (!cal.apparentArmature.empty()) {
    picojson::object arm;
    for (auto const& [k, v] : cal.apparentArmature) {
      arm[k] = picojson::value{v};
    }
    o["apparentArmature"] = picojson::value{arm};
  }
  return picojson::value{o};
}

picojson::value SerializeLimitsJson(control::ControllerLimits const& lim) {
  picojson::object o;
  if (!lim.positionBounds.empty()) {
    picojson::object pb;
    for (auto const& [k, b] : lim.positionBounds) {
      pb[k] = picojson::value{picojson::array{picojson::value{b[0]}, picojson::value{b[1]}}};
    }
    o["positionBounds"] = picojson::value{pb};
  }
  if (!lim.velocityLimits.empty()) {
    picojson::object vl;
    for (auto const& [k, v] : lim.velocityLimits) {
      vl[k] = picojson::value{v};
    }
    o["velocityLimits"] = picojson::value{vl};
  }
  if (!lim.effortLimits.empty()) {
    picojson::object el;
    for (auto const& [k, v] : lim.effortLimits) {
      el[k] = picojson::value{v};
    }
    o["effortLimits"] = picojson::value{el};
  }
  if (!lim.velocityEnvelope.Empty()) {
    auto const toArr = [](Eigen::VectorXd const& vec) {
      picojson::array arr;
      arr.reserve(static_cast<size_t>(vec.size()));
      for (double const v : vec) {
        arr.emplace_back(v);
      }
      return picojson::value{arr};
    };
    picojson::object ev;
    ev["positionLower"] = toArr(lim.velocityEnvelope.positionLower);
    ev["positionUpper"] = toArr(lim.velocityEnvelope.positionUpper);
    ev["gain"] = toArr(lim.velocityEnvelope.gain);
    ev["offset"] = toArr(lim.velocityEnvelope.offset);
    o["velocityEnvelope"] = picojson::value{ev};
  }
  if (!lim.couplings.empty()) {
    picojson::array cs;
    for (control::DiffIkJointCoupling const& c : lim.couplings) {
      cs.emplace_back(
          picojson::object{
              {"first", picojson::value{static_cast<double>(c.first)}},
              {"second", picojson::value{static_cast<double>(c.second)}},
              {"intercept", picojson::value{c.intercept}},
              {"slope", picojson::value{c.slope}},
              {"margin", picojson::value{c.margin}},
              {"influence", picojson::value{c.influence}},
              {"maxApproachSpeed", picojson::value{c.maxApproachSpeed}}});
    }
    o["couplings"] = picojson::value{cs};
  }
  return picojson::value{o};
}

bool IsSameOrAncestorPath(fs::path const& dir, fs::path const& target);

bool CopyBundledFile(
    fs::path const& srcPath,
    fs::path const& bundleAssetsDir,
    fs::path const& forbiddenOutDir,
    std::string& outBundleRef,
    std::string& error) {
  std::error_code ec;
  if (!fs::is_regular_file(srcPath, ec)) {
    return Refuse(error, "CompileLabBundle: asset file not found: '" + srcPath.string() + "'");
  }
  if (IsSameOrAncestorPath(forbiddenOutDir, srcPath)) {
    return Refuse(
        error,
        "CompileLabBundle: outputDir '" + forbiddenOutDir.string() +
            "' must not alias or contain transitive input '" + srcPath.string() + "'");
  }
  Error readErr;
  DynamicArray<char> const bytes = mochi::ReadFileBytes(srcPath, readErr);
  if (!readErr.IsOK()) {
    return Refuse(
        error,
        "CompileLabBundle: failed to read '" + srcPath.string() + "': " + readErr.GetDescription());
  }
  std::string const hash = Xxh3Hex(std::string_view(bytes.data(), bytes.size()));
  std::string const bundledName = hash + "_" + srcPath.filename().generic_string();
  fs::path const dstPath = bundleAssetsDir / bundledName;
  bool alreadyIntact = false;
  if (fs::is_regular_file(dstPath, ec) && !ec && fs::file_size(dstPath, ec) == bytes.size() &&
      !ec) {
    Error existingErr;
    DynamicArray<char> const existing = mochi::ReadFileBytes(dstPath, existingErr);
    if (existingErr.IsOK() && Xxh3Hex(std::string_view(existing.data(), existing.size())) == hash) {
      alreadyIntact = true;
    }
  }
  if (!alreadyIntact) {
    if (!WriteTextFile(dstPath, std::string_view(bytes.data(), bytes.size()), error)) {
      return false;
    }
  }
  outBundleRef = "//assets/" + bundledName;
  return true;
}

// Bundles a controller JSON spec (both registry controller specs and sharedIk.spec) along with any
// relative companion files (e.g. collision_geometry); refuses unsupported relative companions
// rather than byte-copying dangling references. Returns "//assets/<hash>_<filename>".
bool BundleControllerSpecJson(
    fs::path const& srcSpec,
    fs::path const& assetsDir,
    fs::path const& forbiddenOutDir,
    std::string& outBundleRef,
    std::string& error) {
  if (IsSameOrAncestorPath(forbiddenOutDir, srcSpec)) {
    return Refuse(
        error,
        "CompileLabBundle: outputDir '" + forbiddenOutDir.string() +
            "' must not alias or contain controller spec '" + srcSpec.string() + "'");
  }
  std::string rawText;
  if (!ReadTextFile(srcSpec, rawText, error)) {
    return false;
  }
  picojson::value doc;
  if (!ParseJsonText(rawText, doc, error) || !doc.is<picojson::object>()) {
    return CopyBundledFile(srcSpec, assetsDir, forbiddenOutDir, outBundleRef, error);
  }
  auto& obj = doc.get<picojson::object>();
  bool modified = false;
  if (auto const cgIt = obj.find("collision_geometry"); cgIt != obj.end() &&
      cgIt->second.is<std::string>() && !cgIt->second.get<std::string>().empty()) {
    fs::path const cgRaw(cgIt->second.get<std::string>());
    fs::path const cgAbs = cgRaw.is_absolute() ? cgRaw : (srcSpec.parent_path() / cgRaw);
    std::string cgRef;
    if (!CopyBundledFile(cgAbs, assetsDir, forbiddenOutDir, cgRef, error)) {
      return false;
    }
    constexpr std::string_view kAssetsPrefix = "//assets/";
    std::string const cgName =
        cgRef.starts_with(kAssetsPrefix) ? cgRef.substr(kAssetsPrefix.size()) : cgRef;
    cgIt->second = picojson::value{cgName};
    modified = true;
  }
  for (char const* unsupportedKey : {"urdf_path", "mesh_dir"}) {
    if (auto const uIt = obj.find(unsupportedKey); uIt != obj.end() &&
        uIt->second.is<std::string>() && !uIt->second.get<std::string>().empty()) {
      return Refuse(
          error,
          "CompileLabBundle: controller spec '" + srcSpec.string() +
              "' references unsupported external companion '" + unsupportedKey + "'");
    }
  }
  if (!modified) {
    return CopyBundledFile(srcSpec, assetsDir, forbiddenOutDir, outBundleRef, error);
  }
  std::string const rewrittenText = doc.serialize(/*prettify=*/true);
  std::string const digest = Xxh3Hex(rewrittenText);
  std::string const fname = digest + "_" + srcSpec.filename().generic_string();
  if (!WriteTextFile(assetsDir / fname, rewrittenText, error)) {
    return false;
  }
  outBundleRef = "//assets/" + fname;
  return true;
}

// Recursively bundles a .mochi_scene, .mochi_prefab, .superdex_task, or .superdex_robots JSON file
// and every existing file referenced by its string fields into `bundleAssetsDir`. When
// `explicitDstPath` is non-null (a bundle-root file like compiled.superdex_task), child refs use
// "assets/<bundledName>"; otherwise the file itself is written into `bundleAssetsDir`, its child
// refs use prefab-relative "./<bundledName>" (resolved uniformly by prefab::GetPrefabFullPath for
// base scenes, spawnable prefabs, and arbitrarily nested prefabs), and `outBundleRef` returns
// "//assets/<bundledName>".
bool BundleMochiJsonAssetImpl(
    fs::path const& srcPath,
    fs::path const& bundleAssetsDir,
    fs::path const& forbiddenOutDir,
    std::string& outBundleRef,
    std::string& error,
    std::unordered_set<std::string>& activeStack,
    fs::path const& prefabRoot,
    fs::path const* explicitDstPath,
    std::string* outSerialized) {
  std::error_code ec;
  if (!fs::is_regular_file(srcPath, ec)) {
    return Refuse(
        error, "CompileLabBundle: scene/prefab asset not found: '" + srcPath.string() + "'");
  }
  if (IsSameOrAncestorPath(forbiddenOutDir, srcPath)) {
    return Refuse(
        error,
        "CompileLabBundle: outputDir '" + forbiddenOutDir.string() +
            "' must not alias or contain transitive input '" + srcPath.string() + "'");
  }
  std::error_code canonEc;
  fs::path const canonPath = fs::weakly_canonical(srcPath, canonEc);
  std::string const canonKey = (canonEc ? srcPath.lexically_normal() : canonPath).generic_string();
  if (!activeStack.insert(canonKey).second) {
    return Refuse(error, "CompileLabBundle: circular asset reference: '" + canonKey + "'");
  }
  struct ActiveStackGuard {
    std::unordered_set<std::string>& stack;
    std::string const& key;
    ActiveStackGuard(std::unordered_set<std::string>& s, std::string const& k) : stack(s), key(k) {}
    ActiveStackGuard(ActiveStackGuard const&) = delete;
    ActiveStackGuard& operator=(ActiveStackGuard const&) = delete;
    ActiveStackGuard(ActiveStackGuard&&) = delete;
    ActiveStackGuard& operator=(ActiveStackGuard&&) = delete;
    ~ActiveStackGuard() {
      stack.erase(key);
    }
  } activeGuard{activeStack, canonKey};

  std::string const childRefPrefix = (explicitDstPath != nullptr) ? "assets/" : "./";
  std::string raw;
  if (!ReadTextFile(srcPath, raw, error)) {
    return false;
  }
  picojson::value root;
  std::string parseErr;
  picojson::parse(root, raw.begin(), raw.end(), &parseErr);
  if (!parseErr.empty()) {
    return Refuse(
        error, "CompileLabBundle: invalid JSON in '" + srcPath.string() + "': " + parseErr);
  }
  fs::path srcDir = srcPath.parent_path();
  std::string const srcExt = srcPath.extension().string();
  bool const isMochiPrefab =
      (srcExt == ".mochi_scene" || srcExt == ".mochi_prefab" || srcExt == ".superdex_prefab");
  bool const isRobotsRegistry = (srcExt == ".superdex_robots");
  if (isRobotsRegistry && root.is<picojson::object>()) {
    auto& ro = root.get<picojson::object>();
    if (auto const ar = ro.find("assetsRoot");
        ar != ro.end() && ar->second.is<std::string>() && !ar->second.get<std::string>().empty()) {
      srcDir = (srcPath.parent_path() / fs::path{ar->second.get<std::string>()}).lexically_normal();
      ar->second = picojson::value{"."};
    }
  }

  auto const bundleSingleRef = [&](fs::path const& cand, picojson::value& val) -> bool {
    std::string nestedRef;
    std::string const ext = cand.extension().string();
    bool ok = false;
    if (ext == ".mochi_scene" || ext == ".mochi_prefab" || ext == ".superdex_prefab") {
      ok = BundleMochiJsonAssetImpl(
          cand,
          bundleAssetsDir,
          forbiddenOutDir,
          nestedRef,
          error,
          activeStack,
          prefabRoot,
          /*explicitDstPath=*/nullptr,
          /*outSerialized=*/nullptr);
    } else if (isRobotsRegistry && ext == ".json") {
      ok = BundleControllerSpecJson(cand, bundleAssetsDir, forbiddenOutDir, nestedRef, error);
    } else {
      ok = CopyBundledFile(cand, bundleAssetsDir, forbiddenOutDir, nestedRef, error);
    }
    if (!ok) {
      return false;
    }
    std::string const kPrefix = "//assets/";
    if (nestedRef.starts_with(kPrefix)) {
      val = picojson::value{childRefPrefix + nestedRef.substr(kPrefix.size())};
    } else {
      val = picojson::value{nestedRef};
    }
    return true;
  };

  if (isMochiPrefab) {
    // Walk only reflected FilePath fields of mochi::prefab::ScenePrefab and resolve every path
    // with mochi::prefab::GetPrefabFullPath so `./` resolves beside the declaring prefab while
    // bare relatives stay anchored at the scene root (`prefabRoot`). Missing files fail loudly.
    auto rewritePrefabTyped =
        [&](auto&& self, SReflect::TypeInfo const& type, picojson::value& val) -> bool {
      using SReflect::CoreType;
      if (type._coreType == CoreType::CT_optional) {
        if (!val.is<picojson::null>()) {
          return self(
              self, *static_cast<SReflect::OptionalTypeInfo const&>(type)._innerTypeInfo, val);
        }
        return true;
      }
      if (type._coreType == CoreType::CT_array && val.is<picojson::array>()) {
        auto const& arr = static_cast<SReflect::ArrayTypeInfo const&>(type);
        for (picojson::value& elem : val.get<picojson::array>()) {
          if (!self(self, *arr._innerTypeInfo, elem)) {
            return false;
          }
        }
        return true;
      }
      if (type._coreType == CoreType::CT_map && val.is<picojson::object>()) {
        auto const& map = static_cast<SReflect::MapTypeInfo const&>(type);
        for (auto& [_, elem] : val.get<picojson::object>()) {
          if (!self(self, *map._valueTypeInfo, elem)) {
            return false;
          }
        }
        return true;
      }
      if (type._coreType != CoreType::CT_struct || !val.is<picojson::object>()) {
        return true;
      }
      auto const& st = static_cast<SReflect::StructTypeInfo const&>(type);
      auto& obj = val.get<picojson::object>();
      for (SReflect::FieldTypeInfo const* field : st._fields) {
        auto it = obj.find(field->_name);
        if (it == obj.end()) {
          continue;
        }
        auto const* filePathAttr = field->_innerTypeInfo->_coreType == CoreType::CT_string
            ? field->GetAttribute<mochi::attribute::FilePath>()
            : nullptr;
        if (filePathAttr != nullptr) {
          if (!it->second.is<std::string>()) {
            continue;
          }
          std::string const& s = it->second.get<std::string>();
          if (s.empty() || (filePathAttr->_allowsInlineJson && robotics::IsInlineJson(s))) {
            continue;
          }
          fs::path cand;
          if (s.starts_with("//") || s[0] == '@') {
            Error resErr;
            cand = robotics::ResolveBotPath(s, srcPath, robotics::kBotPathMaxParentDepth, resErr);
            if (!resErr.IsOK()) {
              return Refuse(
                  error,
                  "CompileLabBundle: cannot resolve asset path '" + s + "' in '" +
                      srcPath.string() + "': " + resErr.GetDescription());
            }
          } else {
            DynamicString const full = mochi::prefab::GetPrefabFullPath(
                s, prefabRoot.generic_string(), srcPath.generic_string());
            cand = fs::path{std::string(full.c_str(), full.size())}.lexically_normal();
          }
          std::error_code fEc;
          if (cand.empty() || !fs::is_regular_file(cand, fEc)) {
            return Refuse(
                error,
                "CompileLabBundle: referenced asset '" + s + "' (resolved to '" + cand.string() +
                    "') not found for '" + srcPath.string() + "'");
          }
          if (!bundleSingleRef(cand, it->second)) {
            return false;
          }
        } else if (!self(self, *field->_innerTypeInfo, it->second)) {
          return false;
        }
      }
      return true;
    };
    if (!rewritePrefabTyped(
            rewritePrefabTyped, SReflect::GetTypeInfo<mochi::prefab::ScenePrefab>(), root)) {
      return false;
    }
  } else {
    std::function<bool(picojson::value&)> rewrite = [&](picojson::value& val) -> bool {
      if (val.is<picojson::object>()) {
        for (auto& [k, v] : val.get<picojson::object>()) {
          if (isRobotsRegistry && k == "assetsRoot") {
            continue;
          }
          if (!rewrite(v)) {
            return false;
          }
        }
      } else if (val.is<picojson::array>()) {
        for (auto& el : val.get<picojson::array>()) {
          if (!rewrite(el)) {
            return false;
          }
        }
      } else if (val.is<std::string>()) {
        std::string const& s = val.get<std::string>();
        if (s.empty() || s.find('\n') != std::string::npos || robotics::IsInlineJson(s)) {
          return true;
        }
        if (isRobotsRegistry && fs::path{s}.extension() != ".json") {
          // Only bundle controller JSON specs from the shared robot registry; bot files are already
          // materialized under bots/<bot>.superdex_bot.
          return true;
        }
        Error resErr;
        fs::path cand = fs::path{s};
        if (cand.is_relative() && !s.starts_with("//") && s[0] != '@') {
          cand = (srcDir / cand).lexically_normal();
        } else {
          cand = robotics::ResolveBotPath(s, srcPath, robotics::kBotPathMaxParentDepth, resErr);
        }
        std::error_code fEc;
        if (resErr.IsOK() && !cand.empty() && fs::is_regular_file(cand, fEc)) {
          if (!bundleSingleRef(cand, val)) {
            return false;
          }
        }
      }
      return true;
    };
    if (!rewrite(root)) {
      return false;
    }
  }
  std::string const serialized = root.serialize(true);
  if (outSerialized != nullptr) {
    *outSerialized = serialized;
  }
  if (explicitDstPath != nullptr) {
    if (!WriteTextFile(*explicitDstPath, serialized, error)) {
      return false;
    }
    outBundleRef = explicitDstPath->filename().generic_string();
    return true;
  }
  std::string const hash = Xxh3Hex(serialized);
  std::string const bundledName = hash + "_" + srcPath.filename().generic_string();
  if (!WriteTextFile(bundleAssetsDir / bundledName, serialized, error)) {
    return false;
  }
  outBundleRef = "//assets/" + bundledName;
  return true;
}

bool BundleMochiJsonAsset(
    fs::path const& srcPath,
    fs::path const& bundleAssetsDir,
    fs::path const& forbiddenOutDir,
    std::string& outBundleRef,
    std::string& error,
    fs::path const* explicitDstPath = nullptr,
    std::string* outSerialized = nullptr,
    fs::path const* explicitPrefabRoot = nullptr) {
  std::unordered_set<std::string> activeStack;
  return BundleMochiJsonAssetImpl(
      srcPath,
      bundleAssetsDir,
      forbiddenOutDir,
      outBundleRef,
      error,
      activeStack,
      (explicitPrefabRoot != nullptr && !explicitPrefabRoot->empty()) ? *explicitPrefabRoot
                                                                      : srcPath.parent_path(),
      explicitDstPath,
      outSerialized);
}

// Portable component-based containment check (never uses rel.native().starts_with(".."), which
// fails on Windows wide paths and misclassifies filenames like "..name").
bool IsStrictlyContainedRelativePath(fs::path const& rel) {
  if (rel.empty() || rel.is_absolute()) {
    return false;
  }
  for (fs::path const& part : rel) {
    if (part.empty() || part == fs::path(".") || part == fs::path("..")) {
      return false;
    }
  }
  return true;
}

bool IsSameOrAncestorPath(fs::path const& dir, fs::path const& target) {
  if (dir.empty() || target.empty()) {
    return false;
  }
  std::error_code ec;
  fs::path const cDir = fs::weakly_canonical(dir, ec);
  if (ec) {
    return false;
  }
  fs::path const cTarget = fs::weakly_canonical(target, ec);
  if (ec) {
    return false;
  }
  if (cTarget == cDir) {
    return true;
  }
  return IsStrictlyContainedRelativePath(cTarget.lexically_relative(cDir));
}

bool HashBinaryFile(fs::path const& path, std::string& digestOut, std::string& error) {
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs.is_open()) {
    return Refuse(error, "failed to open binary artifact '" + path.string() + "'");
  }
  std::ostringstream oss;
  oss << ifs.rdbuf();
  if (!ifs.good() && !ifs.eof()) {
    return Refuse(error, "failed to read binary artifact '" + path.string() + "'");
  }
  std::string const bytes = oss.str();
  digestOut = "xxh3_64:" + Xxh3Hex(bytes);
  return true;
}

// Single mandatory complete-inventory bundle-manifest validator shared by reload verification and
// existing-output ownership checks. Requires run_config.json with schema == "superdex_run/2" and an
// object artifacts map whose normalized contained-path entries all exist as regular non-symlink
// files, match their xxh3_64 binary digests, and account for every regular file in bundleDir.
bool VerifyBundleManifest(fs::path const& bundleDir, std::string& error) {
  std::error_code ec;
  fs::path const runCfgPath = bundleDir / "run_config.json";
  if (!fs::is_regular_file(runCfgPath, ec) || fs::is_symlink(runCfgPath, ec)) {
    return Refuse(
        error,
        "bundle directory '" + bundleDir.string() +
            "' is missing required run_config.json (superdex_run/2) manifest");
  }
  std::string runText;
  picojson::value runDoc;
  if (!ReadTextFile(runCfgPath, runText, error) || !ParseJsonText(runText, runDoc, error) ||
      !runDoc.is<picojson::object>()) {
    return Refuse(
        error, "bundle directory '" + bundleDir.string() + "' has invalid run_config.json JSON");
  }
  auto const& runObj = runDoc.get<picojson::object>();
  auto const schIt = runObj.find("schema");
  auto const artIt = runObj.find("artifacts");
  if (schIt == runObj.end() || !schIt->second.is<std::string>() ||
      schIt->second.get<std::string>() != "superdex_run/2" || artIt == runObj.end() ||
      !artIt->second.is<picojson::object>()) {
    return Refuse(
        error,
        "bundle directory '" + bundleDir.string() +
            "' run_config.json must declare schema 'superdex_run/2' and an 'artifacts' object");
  }
  auto const& artifacts = artIt->second.get<picojson::object>();
  for (auto const& [relStr, hashVal] : artifacts) {
    fs::path const relPath(relStr);
    if (!IsStrictlyContainedRelativePath(relPath) || relPath.generic_string() != relStr) {
      return Refuse(
          error,
          "bundle manifest contains invalid or non-contained artifact path '" + relStr + "'");
    }
    if (!hashVal.is<std::string>()) {
      return Refuse(error, "bundle manifest has non-string artifact hash for '" + relStr + "'");
    }
    std::string const& expected = hashVal.get<std::string>();
    if (expected.size() != 8 + 16 || !expected.starts_with("xxh3_64:")) {
      return Refuse(error, "bundle manifest has malformed xxh3_64 digest for '" + relStr + "'");
    }
    fs::path const fullPath = bundleDir / relPath;
    if (fs::is_symlink(fullPath, ec) || !fs::is_regular_file(fullPath, ec)) {
      return Refuse(error, "bundle manifest artifact missing or non-regular: '" + relStr + "'");
    }
    std::string actual;
    if (!HashBinaryFile(fullPath, actual, error)) {
      return false;
    }
    if (actual != expected) {
      return Refuse(
          error,
          "bundle artifact digest mismatch for '" + relStr + "' (expected " + expected +
              ", actual " + actual + ")");
    }
  }
  for (auto const& entry : fs::recursive_directory_iterator(bundleDir, ec)) {
    if (ec) {
      return Refuse(error, "failed inspecting bundle directory '" + bundleDir.string() + "'");
    }
    if (entry.is_symlink(ec)) {
      return Refuse(
          error, "refusing bundle directory containing symlink '" + entry.path().string() + "'");
    }
    if (!entry.is_regular_file(ec)) {
      continue;
    }
    std::string const rel = fs::relative(entry.path(), bundleDir, ec).generic_string();
    if (ec) {
      return Refuse(error, "failed computing relative path in '" + bundleDir.string() + "'");
    }
    if (rel != ".superdex_root" && rel != "run_config.json" && !artifacts.contains(rel)) {
      return Refuse(
          error,
          "refusing non-empty directory '" + bundleDir.string() + "': contains unowned file '" +
              rel + "'");
    }
  }
  return true;
}

std::string
ResolveRelativeToDir(fs::path const& dir, std::string_view raw, bool fallbackCwd = true) {
  if (raw.empty() || dir.empty()) {
    return std::string(raw);
  }
  fs::path const p{std::string(raw)};
  if (!p.is_relative()) {
    return std::string(raw);
  }
  fs::path const joined = (dir / p).lexically_normal();
  if (!fallbackCwd) {
    return joined.generic_string();
  }
  std::error_code ec;
  if (fs::exists(joined, ec) || !fs::exists(p, ec)) {
    return joined.generic_string();
  }
  return std::string(raw);
}

fs::path LabDir(LabConfig const& config) {
  if (!config.directory.empty()) {
    return {config.directory};
  }
  return !config.source.empty() ? fs::path(config.source).parent_path() : fs::path{};
}

std::string CalibrationAnchor(LabConfig const& config, std::string_view scenePath) {
  if (!config.controlBaseSource.empty()) {
    return config.controlBaseSource;
  }
  if (!config.source.empty()) {
    return config.source;
  }
  return std::string(scenePath);
}

bool ResolveBundleReload(LabConfig& config, ComposedLabResolution& out, std::string& error) {
  out.isComposed = true;
  out.isBundleReload = true;
  if (config.botScene.empty()) {
    return Refuse(error, "ResolveComposedLab(golden_bundle): scene path is required");
  }
  fs::path const configDir = LabDir(config);
  auto const resolveRel = [&](std::string& p) { p = ResolveRelativeToDir(configDir, p); };
  resolveRel(config.botScene);
  resolveRel(config.task);
  resolveRel(config.robots);
  resolveRel(config.sharedIk.spec);
  for (ActionFilterSpec& filter : config.actionFilters) {
    resolveRel(filter.collisionGeometry);
  }
  if (!config.sceneOverrides.empty()) {
    return Refuse(
        error, "ResolveComposedLab(golden_bundle): live sceneOverrides are unsupported on bundles");
  }
  if (!ParseAndAssignCollisionPolicy(config, out, error)) {
    return false;
  }
  Error sceneErr;
  robotics::BotSceneComposeResults sceneComposeRes;
  out.scenePrefab = ComposeBotScenePrefab(config.botScene, &sceneComposeRes, sceneErr);
  if (!sceneErr.IsOK()) {
    return Refuse(
        error,
        "ResolveComposedLab(golden_bundle): failed to load scene '" + config.botScene +
            "': " + sceneErr.GetDescription());
  }
  Error sceneSpawnErr;
  std::string sceneSpawnDetail;
  CheckSpawnable(sceneComposeRes, sceneSpawnDetail, sceneSpawnErr);
  if (!sceneSpawnErr.IsOK()) {
    return Refuse(
        error,
        "ResolveComposedLab(golden_bundle): scene '" + config.botScene + "' is not spawnable: " +
            (sceneSpawnDetail.empty() ? std::string(sceneSpawnErr.GetDescription())
                                      : sceneSpawnDetail));
  }
  fs::path const bundleDir = fs::path{config.botScene}.parent_path();
  out.botsRoot = bundleDir.string();
  // Require complete bundle inventory on disk (every regular file inside bundleDir must appear in
  // run_config.json's artifacts map and match its binary xxh3_64 digest; no symlinks or unlisted
  // files may bypass verification).
  if (!VerifyBundleManifest(bundleDir, error)) {
    return false;
  }
  out.inputFiles.push_back((bundleDir / "run_config.json").generic_string());

  std::optional<RobotRegistry> registry;
  if (!LoadOptionalRobotRegistry(config, registry, error)) {
    return false;
  }

  for (auto const& [slotName, choice] : config.slots) {
    if (choice.controllerModelSource != "golden_bundle") {
      return Refuse(
          error,
          "slots." + slotName + ": cannot mix controllerModelSource '" +
              choice.controllerModelSource + "' with golden_bundle slots in one lab");
    }
    if (choice.controllerBundle.empty()) {
      return Refuse(
          error, "slots." + slotName + ": controllerBundle is required for golden_bundle");
    }
    if (!choice.botOverrides.empty()) {
      return Refuse(
          error, "slots." + slotName + ": live botOverrides are unsupported in golden_bundle mode");
    }
    fs::path const bundlePath(
        ResolveRelativeToDir(bundleDir, choice.controllerBundle, /*fallbackCwd=*/false));
    std::string text;
    if (!ReadTextFile(bundlePath, text, error)) {
      return false;
    }
    out.inputFiles.push_back(bundlePath.generic_string());
    picojson::value root;
    if (!ParseJsonText(text, root, error) || !root.is<picojson::object>()) {
      return Refuse(error, "controllerBundle '" + bundlePath.string() + "' must be a JSON object");
    }
    auto const& obj = root.get<picojson::object>();
    if (!obj.contains("schema") || !obj.at("schema").is<std::string>() ||
        obj.at("schema").get<std::string>() != "superdex_controller_bundle/1") {
      return Refuse(
          error,
          "controllerBundle '" + bundlePath.string() +
              "' missing or unsupported schema (expected 'superdex_controller_bundle/1')");
    }
    if (!obj.contains("slot") || !obj.at("slot").is<std::string>() ||
        obj.at("slot").get<std::string>() != slotName) {
      return Refuse(
          error,
          "controllerBundle '" + bundlePath.string() + "' slot mismatch for slot '" + slotName +
              "'");
    }
    if (!obj.contains("bot") || !obj.at("bot").is<std::string>() ||
        obj.at("bot").get<std::string>() != choice.bot) {
      return Refuse(
          error,
          "controllerBundle '" + bundlePath.string() + "' bot mismatch (expected '" + choice.bot +
              "')");
    }
    if (!obj.contains("description") || !obj.at("description").is<picojson::object>()) {
      return Refuse(error, "controllerBundle missing description object");
    }
    std::string descErr;
    std::optional<control::RobotDescription> desc =
        control::ParseRobotDescriptionJson(obj.at("description").serialize(), descErr);
    if (!desc.has_value()) {
      return Refuse(error, "controllerBundle invalid RobotDescription: " + descErr);
    }

    SlotBot effectiveChoice = choice;
    if (!obj.contains("calibration") || !obj.at("calibration").is<picojson::object>()) {
      return Refuse(
          error,
          "slots." + slotName + ": controllerBundle '" + bundlePath.string() +
              "' is missing required calibration object");
    }
    effectiveChoice.controllerCalibration = obj.at("calibration").serialize();
    if (!obj.contains("limits") || !obj.at("limits").is<picojson::object>()) {
      return Refuse(
          error,
          "slots." + slotName + ": controllerBundle '" + bundlePath.string() +
              "' is missing required limits object");
    }
    effectiveChoice.controllerLimits = obj.at("limits").serialize();

    ComposedSlotModel slotModel;
    if (!BuildSlotModel(
            slotName,
            effectiveChoice,
            registry ? &*registry : nullptr,
            std::move(*desc),
            slotModel,
            error,
            bundlePath.string(),
            bundleDir.string())) {
      return false;
    }
    if (!slotModel.calibration.authorityArtifact.empty()) {
      out.inputFiles.push_back(slotModel.calibration.authorityArtifact);
    }
    if (obj.contains("nominalWorldFromRoot")) {
      TransformRT xf;
      if (!ParseTransformRt(obj.at("nominalWorldFromRoot"), xf, error)) {
        return false;
      }
      slotModel.nominalWorldFromRoot = xf;
    }
    if (obj.contains("collisionGeometry")) {
      if (!obj.at("collisionGeometry").is<picojson::object>()) {
        return Refuse(error, "controllerBundle collisionGeometry must be a JSON object");
      }
      std::string colErr;
      std::optional<control::CollisionGeometry> col =
          control::ParseCollisionGeometry(obj.at("collisionGeometry").serialize(), colErr);
      if (!col.has_value()) {
        return Refuse(error, "controllerBundle invalid collisionGeometry: " + colErr);
      }
      slotModel.collisionGeometry = std::move(*col);
    } else if (
        out.collisionPolicy.has_value() &&
        (!out.collisionPolicy->include.empty() || !out.collisionPolicy->dynamicObstacles.empty()) &&
        !HasCrossArmCollisionPolicy(out)) {
      return Refuse(
          error,
          "slots." + slotName + ": controllerBundle '" + bundlePath.string() +
              "' is missing required collisionGeometry for active collisionPolicy");
    }
    if (obj.contains("collisionRowPerLinkPair")) {
      if (!obj.at("collisionRowPerLinkPair").is<bool>()) {
        return Refuse(error, "controllerBundle collisionRowPerLinkPair must be a bool");
      }
      slotModel.collisionRowPerLinkPair = obj.at("collisionRowPerLinkPair").get<bool>();
    }
    if (obj.contains("collisionCullByLinkSpheres")) {
      if (!obj.at("collisionCullByLinkSpheres").is<bool>()) {
        return Refuse(error, "controllerBundle collisionCullByLinkSpheres must be a bool");
      }
      slotModel.collisionCullByLinkSpheres = obj.at("collisionCullByLinkSpheres").get<bool>();
    }
    if (!obj.contains("encoderZeroOffsets") ||
        !obj.at("encoderZeroOffsets").is<picojson::array>()) {
      return Refuse(
          error,
          "slots." + slotName + ": controllerBundle '" + bundlePath.string() +
              "' is missing required encoderZeroOffsets array");
    }
    {
      DynamicArray<EncoderZeroOffsetEntry> entries;
      std::string const encJson = obj.at("encoderZeroOffsets").serialize();
      if (!SReflect::FromJsonString(entries, encJson)) {
        return Refuse(error, "controllerBundle invalid encoderZeroOffsets array");
      }
      std::map<std::string, double> offsets;
      if (!CollectEncoderZeroOffsetEntries(MakeConstSpan(entries), choice.bot, offsets, error)) {
        return false;
      }
      if (!offsets.empty()) {
        out.botNominalEncoderOffsets[choice.bot] = std::move(offsets);
      }
    }
    out.slotModels.emplace(slotName, std::move(slotModel));
  }

  if (!CheckCrossArmRequiresSharedIk(config, out.scenePrefab, out, error)) {
    return false;
  }

  fs::path const sharedPath = bundleDir / "controller_bundle" / "shared.json";
  std::error_code ec;
  bool const needsShared =
      !config.sharedIk.spec.empty() || (config.slots.size() > 1 && HasCrossArmCollisionPolicy(out));
  if (fs::is_regular_file(sharedPath, ec)) {
    std::string text;
    if (!ReadTextFile(sharedPath, text, error)) {
      return false;
    }
    out.inputFiles.push_back(sharedPath.generic_string());
    picojson::value root;
    if (!ParseJsonText(text, root, error) || !root.is<picojson::object>()) {
      return Refuse(error, "controller_bundle/shared.json must be a JSON object");
    }
    auto const& obj = root.get<picojson::object>();
    if (!obj.contains("schema") || !obj.at("schema").is<std::string>() ||
        obj.at("schema").get<std::string>() != "superdex_controller_bundle_shared/1") {
      return Refuse(
          error,
          "controller_bundle/shared.json missing or unsupported schema (expected "
          "'superdex_controller_bundle_shared/1')");
    }
    if (!obj.contains("sharedDescription") || !obj.at("sharedDescription").is<picojson::object>()) {
      return Refuse(error, "shared.json is missing required sharedDescription object");
    }
    {
      std::string descErr;
      std::optional<control::RobotDescription> sd =
          control::ParseRobotDescriptionJson(obj.at("sharedDescription").serialize(), descErr);
      if (!sd.has_value()) {
        return Refuse(error, "shared.json invalid sharedDescription: " + descErr);
      }
      out.sharedDescription = std::move(*sd);
    }
    if (obj.contains("sharedCollisionGeometry")) {
      if (!obj.at("sharedCollisionGeometry").is<picojson::object>()) {
        return Refuse(error, "shared.json sharedCollisionGeometry must be a JSON object");
      }
      std::string colErr;
      std::optional<control::CollisionGeometry> sc =
          control::ParseCollisionGeometry(obj.at("sharedCollisionGeometry").serialize(), colErr);
      if (!sc.has_value()) {
        return Refuse(error, "shared.json invalid sharedCollisionGeometry: " + colErr);
      }
      out.sharedCollisionGeometry = std::move(*sc);
    } else if (HasCrossArmCollisionPolicy(out)) {
      return Refuse(
          error,
          "shared.json is missing required sharedCollisionGeometry for active cross_arm "
          "collisionPolicy");
    }
    if (obj.contains("sharedCollisionRowPerLinkPair")) {
      if (!obj.at("sharedCollisionRowPerLinkPair").is<bool>()) {
        return Refuse(error, "shared.json sharedCollisionRowPerLinkPair must be a bool");
      }
      out.sharedCollisionRowPerLinkPair = obj.at("sharedCollisionRowPerLinkPair").get<bool>();
    }
    if (obj.contains("sharedCollisionCullByLinkSpheres")) {
      if (!obj.at("sharedCollisionCullByLinkSpheres").is<bool>()) {
        return Refuse(error, "shared.json sharedCollisionCullByLinkSpheres must be a bool");
      }
      out.sharedCollisionCullByLinkSpheres = obj.at("sharedCollisionCullByLinkSpheres").get<bool>();
    }
  } else if (needsShared) {
    return Refuse(
        error,
        "ResolveComposedLab(golden_bundle): missing required controller_bundle/shared.json for "
        "sharedIk or multi-slot cross_arm collision");
  }
  // Complete-inventory manifest verification already verified every regular file inside bundleDir;
  // also verify that no consumed input escapes outside bundleDir.
  auto const requireInsideBundle = [&](std::string const& pathStr) -> bool {
    if (pathStr.empty()) {
      return true;
    }
    if (!IsSameOrAncestorPath(bundleDir, fs::path(pathStr))) {
      return Refuse(
          error,
          "ResolveComposedLab(golden_bundle): consumed file '" + pathStr +
              "' escapes bundle directory '" + bundleDir.string() + "'");
    }
    return true;
  };
  for (std::string const& p :
       {config.source, config.botScene, config.robots, config.task, config.sharedIk.spec}) {
    if (!requireInsideBundle(p)) {
      return false;
    }
  }
  for (ActionFilterSpec const& filter : config.actionFilters) {
    if (!requireInsideBundle(filter.collisionGeometry)) {
      return false;
    }
  }
  for (std::string const& inp : out.inputFiles) {
    if (!requireInsideBundle(inp)) {
      return false;
    }
  }
  return true;
}

bool ApplyLabSceneOverrides(
    robotics::BotScenePrefab& scenePrefab,
    mochi::Span<robotics::BotOverrideEntry const> overrides,
    std::string_view declaringFile,
    bool reportOverrides,
    robotics::BotSceneComposeResults& sceneComposeRes,
    robotics::ComposeBotResults& sceneOvRes,
    std::string& errorOut) {
  std::unordered_map<std::string, std::string> botPathsBefore;
  for (robotics::BotEntry const& b : scenePrefab.bots)
    botPathsBefore.emplace(std::string(b.name), std::string(b.path));
  sceneOvRes.reportOverrides = reportOverrides;
  mochi::Error ovErr;
  robotics::ApplyOverrides(
      scenePrefab,
      overrides,
      declaringFile,
      &sceneOvRes,
      ovErr,
      robotics::MakeBotSceneOverrideOptions(declaringFile));
  if (!ovErr.IsOK()) {
    errorOut = ovErr.GetDescription();
    return false;
  }
  std::set<std::string> unresolvedSet;
  for (mochi::DynamicString const& u : sceneComposeRes.unresolvedAbstractPaths)
    unresolvedSet.emplace(u.c_str(), u.size());
  auto const satisfy = [&](mochi::Span<mochi::DynamicString const> batch) {
    robotics::details::UpdateAbstractCoverage(
        &scenePrefab,
        SReflect::GetTypeInfo<robotics::BotScenePrefab>(),
        batch,
        unresolvedSet,
        sceneComposeRes.pendingAbstractLeaves);
  };
  satisfy(mochi::MakeConstSpan(sceneOvRes.appliedPaths));
  for (robotics::BotEntry const& b : scenePrefab.bots) {
    auto const it = botPathsBefore.find(std::string(b.name));
    if (it != botPathsBefore.end() && it->second != std::string(b.path)) {
      mochi::DynamicString const rp("bots/" + std::string(b.name) + "/path");
      satisfy(mochi::MakeSingletonConstSpan(rp));
    }
  }
  sceneComposeRes.unresolvedAbstractPaths.clear();
  for (std::string const& u : unresolvedSet)
    sceneComposeRes.unresolvedAbstractPaths.push_back(mochi::DynamicString(u));
  scenePrefab._hasUnresolvedAbstractPaths = !sceneComposeRes.unresolvedAbstractPaths.empty();
  return true;
}

bool LoadAndOverrideComposedScene(
    LabConfig const& config,
    bool reportSceneOverrides,
    BotScenePrefab& scenePrefab,
    control::SceneCollisionSet& sceneCollision,
    ComposedLabResolution& out,
    std::string& error) {
  Error sceneErr;
  BotSceneComposeResults sceneComposeRes;
  sceneComposeRes.reportOverrides = reportSceneOverrides;
  scenePrefab = ComposeBotScenePrefab(config.botScene, &sceneComposeRes, sceneErr);
  for (BotComposeIssue& issue : sceneComposeRes.issues) {
    out.sceneOverrideIssues.push_back(std::move(issue));
  }
  if (!sceneErr.IsOK()) {
    return Refuse(
        error,
        "ResolveComposedLab: failed to load scene '" + config.botScene +
            "': " + sceneErr.GetDescription());
  }
  out.inputFiles.push_back(config.botScene);

  std::set<std::string> labSceneApplied;
  if (!config.sceneOverrides.empty()) {
    std::string_view const declaringFile =
        config.source.empty() ? std::string_view(config.botScene) : std::string_view(config.source);
    ComposeBotResults sceneOvRes;
    std::string ovErrMsg;
    bool const ok = ApplyLabSceneOverrides(
        scenePrefab,
        MakeConstSpan(config.sceneOverrides),
        declaringFile,
        reportSceneOverrides,
        sceneComposeRes,
        sceneOvRes,
        ovErrMsg);
    for (BotComposeIssue& issue : sceneOvRes.issues) {
      out.sceneOverrideIssues.push_back(std::move(issue));
    }
    out.sceneOverrideEntries = std::move(sceneOvRes.overrideEntries);
    if (!ok) {
      if (!out.sceneOverrideIssues.empty()) {
        ovErrMsg += ": " + FormatBotComposeIssue(out.sceneOverrideIssues.back());
      }
      return Refuse(error, "sceneOverrides failed: " + ovErrMsg);
    }
    Error ovErr;
    robotics::details::ResolveSceneBotEntryOverrideValueFilePaths(
        scenePrefab, MakeConstSpan(sceneOvRes.appliedPaths), declaringFile, ovErr);
    if (!ovErr.IsOK()) {
      return Refuse(
          error,
          "sceneOverrides file path resolution failed: " + std::string(ovErr.GetDescription()));
    }
    for (DynamicString const& applied : sceneOvRes.appliedPaths) {
      labSceneApplied.insert(ToStdString(applied));
    }
    out.goldenOverrides.push_back(
        GoldenOverrideRecord{
            .scope = "scene",
            .target = config.botScene,
            .patchJson = SReflect::ToJsonString(config.sceneOverrides)});
  }

  // Record independent inherited scene goldenDeviations not already overlapped (by path prefix) by
  // lab sceneOverrides or by per-bot station overrides audited under `station:<bot>`.
  if (!sceneComposeRes.goldenDeviations.empty()) {
    std::set<std::string> stationBotOverridePaths;
    for (BotEntry const& b : scenePrefab.bots) {
      bool const hasFieldOv =
          std::any_of(b.overrides.begin(), b.overrides.end(), [](BotOverrideEntry const& e) {
            return e.enabled && !e.at.empty();
          });
      if (hasFieldOv) {
        stationBotOverridePaths.insert("bots/" + ToStdString(b.name) + "/overrides");
      }
    }
    picojson::array inheritedScenePaths;
    for (DynamicString const& p : sceneComposeRes.goldenDeviations) {
      std::string const pathStr = ToStdString(p);
      if (!IsCoveredByAnyPath(pathStr, labSceneApplied) &&
          !IsCoveredByAnyPath(pathStr, stationBotOverridePaths)) {
        inheritedScenePaths.emplace_back(pathStr);
      }
    }
    if (!inheritedScenePaths.empty()) {
      out.goldenOverrides.push_back(
          GoldenOverrideRecord{
              .scope = "scene_inherited",
              .target = config.botScene,
              .patchJson = picojson::value{inheritedScenePaths}.serialize()});
    }
  }

  Error sceneSpawnErr;
  std::string sceneSpawnDetail;
  CheckSpawnable(sceneComposeRes, sceneSpawnDetail, sceneSpawnErr);
  if (!sceneSpawnErr.IsOK()) {
    return Refuse(
        error,
        "ResolveComposedLab: scene '" + config.botScene + "' is not spawnable: " +
            (sceneSpawnDetail.empty() ? std::string(sceneSpawnErr.GetDescription())
                                      : sceneSpawnDetail));
  }

  if (!InjectTaskSpawnablePrefabs(config, scenePrefab, error)) {
    return false;
  }
  if (!scenePrefab.sceneCollision.empty()) {
    if (!LowerSceneCollisionEntries(
            MakeConstSpan(scenePrefab.sceneCollision), sceneCollision, error)) {
      return false;
    }
  }
  return ParseAndAssignCollisionPolicy(config, out, error);
}

struct ComposedBotsState {
  std::map<std::string, BotEntry const*> botEntryByName;
  std::map<std::string, std::string> origBotPathByName;
  std::map<std::string, BotPrefab const*> composedBotByName;
  std::map<std::string, BotPrefab> controllerBotByName;
  std::map<std::string, ComposeBotResults> ctrlComposeResultsByName;
  std::map<std::string, DynamicArray<DynamicString>> declaredAbstractPathsByName;
};

// Derive the stable owning arm family (e.g. "fr3_v2", "tianji_m6") from the golden/base bot file
// owning the arm links (via `/arms/<family>/` or the owning collision-source bot stem stripped of
// `_left`/`_right`), never from combo/slot display names.
std::string DeriveArmRobotFamily(
    ComposeBotResults const& ctrlRes,
    control::RobotDescription const& desc,
    std::string_view origBotPath) {
  auto const extractFamily = [](std::string_view rawPath) -> std::string {
    std::string norm(rawPath);
    std::replace(norm.begin(), norm.end(), '\\', '/');
    constexpr std::string_view kMarker = "/arms/";
    size_t const pos = norm.find(kMarker);
    if (pos != std::string::npos) {
      size_t const start = pos + kMarker.size();
      size_t const end = norm.find('/', start);
      if (end != std::string::npos && end > start) {
        return norm.substr(start, end - start);
      }
    }
    return {};
  };
  auto const stemToFamily = [](std::string_view rawPath) -> std::string {
    std::string stem = fs::path(std::string(rawPath)).stem().string();
    for (std::string_view suffix : {"_left", "_right"}) {
      if (stem.size() > suffix.size() && stem.ends_with(suffix)) {
        stem.resize(stem.size() - suffix.size());
        break;
      }
    }
    return stem;
  };
  for (robotics::BotCollisionSource const& src : ctrlRes.controllerCollisionSources) {
    if (std::string fam = extractFamily(ToStdString(src.botPath)); !fam.empty()) {
      return fam;
    }
  }
  for (robotics::BotPartLineage const& part : ctrlRes.partLineage) {
    if (std::string fam = extractFamily(ToStdString(part.file)); !fam.empty()) {
      return fam;
    }
  }
  if (std::string fam = extractFamily(origBotPath); !fam.empty()) {
    return fam;
  }
  // Match the collision-source bot owning the first movable joint's child link (the arm base).
  std::string firstMovableChild;
  for (control::JointDescription const& j : desc.joints) {
    if (j.kind != control::JointKind::Fixed) {
      firstMovableChild = j.childLink;
      break;
    }
  }
  if (!firstMovableChild.empty()) {
    for (robotics::BotCollisionSource const& src : ctrlRes.controllerCollisionSources) {
      for (auto const& kv : src.linkMap) {
        if (ToStdString(kv.to) == firstMovableChild) {
          return stemToFamily(ToStdString(src.botPath));
        }
      }
    }
  }
  return {};
}

bool ComposeComposedLabBots(
    LabConfig const& config,
    BotScenePrefab& scenePrefab,
    ComposedLabResolution& out,
    ComposedBotsState& state,
    std::string& error) {
  std::map<std::string, std::pair<std::string, SlotBot const*>> botToSlot;
  for (auto const& [slotName, choice] : config.slots) {
    if (!choice.bot.empty()) {
      if (auto const existing = botToSlot.find(choice.bot); existing != botToSlot.end()) {
        if (!choice.botOverrides.empty() || !existing->second.second->botOverrides.empty()) {
          return Refuse(
              error,
              "slots." + slotName + " and slots." + existing->second.first + " share bot '" +
                  choice.bot + "' with botOverrides");
        }
      }
      botToSlot[choice.bot] = {slotName, &choice};
    }
  }

  FileBotLoader loader;
  for (BotEntry& entry : scenePrefab.bots) {
    std::string const botName = ToStdString(entry.name);
    std::string const origPath = ToStdString(entry.path);
    out.inputFiles.push_back(origPath);

    if (!entry.encoderZeroOffsets.empty()) {
      std::map<std::string, double> offsets;
      if (!CollectEncoderZeroOffsetEntries(
              MakeConstSpan(entry.encoderZeroOffsets), botName, offsets, error)) {
        return false;
      }
      if (!offsets.empty()) {
        out.botNominalEncoderOffsets[botName] = std::move(offsets);
      }
    }

    // Compose ONCE via ComposeBotEntry (handles BotEntry::overrides replace/with, globs, field
    // overrides, and weldRoot in a single authoritative pass).
    Error composeErr;
    ComposeBotResults composeRes;
    BotPrefab composed =
        ComposeBotEntry(entry, config.botScene, loader, /*validate=*/true, &composeRes, composeErr);
    if (!composeErr.IsOK()) {
      return Refuse(
          error,
          "ResolveComposedLab: ComposeBotEntry failed for bot '" + botName + "' ('" + origPath +
              "'): " + composeErr.GetDescription());
    }

    // Compose the controller view with fit blocks skipped so fitted plant parameters never reach
    // the controller model while golden values and plain station/slot overrides do.
    ComposeBotResults ctrlComposeRes;
    ctrlComposeRes.skipFitBlocks = true;
    Error ctrlComposeErr;
    BotPrefab ctrlComposed = ComposeBotEntry(
        entry, config.botScene, loader, /*validate=*/true, &ctrlComposeRes, ctrlComposeErr);
    if (!ctrlComposeErr.IsOK()) {
      return Refuse(
          error,
          "ResolveComposedLab: controller ComposeBotEntry(skipFitBlocks) failed for bot '" +
              botName + "' ('" + origPath + "'): " + ctrlComposeErr.GetDescription());
    }

    bool const hasStationFieldOverride =
        std::any_of(entry.overrides.begin(), entry.overrides.end(), [](BotOverrideEntry const& e) {
          return e.enabled && !e.at.empty();
        });
    std::set<std::string> stationAppliedPaths;
    if (hasStationFieldOverride) {
      out.goldenOverrides.push_back(
          GoldenOverrideRecord{
              .scope = "station:" + botName,
              .target = botName,
              .patchJson = SReflect::ToJsonString(entry.overrides)});
      for (DynamicString const& p : composeRes.appliedPaths) {
        stationAppliedPaths.insert(ToStdString(p));
      }
    }
    // Independently record inherited bot goldenDeviations that do not overlap (by path prefix)
    // station-applied overrides so station edits never mask unrelated inherited bot deviations.
    if (!composeRes.goldenDeviations.empty()) {
      picojson::array independentBotPaths;
      for (DynamicString const& p : composeRes.goldenDeviations) {
        std::string const pathStr = ToStdString(p);
        if (!IsCoveredByAnyPath(pathStr, stationAppliedPaths)) {
          independentBotPaths.emplace_back(pathStr);
        }
      }
      if (!independentBotPaths.empty()) {
        out.goldenOverrides.push_back(
            GoldenOverrideRecord{
                .scope = "bot",
                .target = botName,
                .patchJson = picojson::value{independentBotPaths}.serialize()});
      }
    }

    // Apply slot-level typed botOverrides (if any) before spawn completeness & control checks.
    auto const slotIt = botToSlot.find(botName);
    if (slotIt != botToSlot.end() && !slotIt->second.second->botOverrides.empty()) {
      std::string const& slotName = slotIt->second.first;
      auto const& botOv = slotIt->second.second->botOverrides;
      std::string_view const ovFile =
          config.source.empty() ? std::string_view(origPath) : std::string_view(config.source);
      Error ovErr;
      ComposeBotResults slotOvRes;
      ApplyBotOverrides(
          composed,
          MakeConstSpan(botOv),
          ovFile,
          &slotOvRes,
          ovErr,
          {},
          nullptr,
          composeRes.declaredAbstractPaths);
      if (!ovErr.IsOK()) {
        return Refuse(
            error, "slots." + slotName + ".botOverrides failed: " + ovErr.GetDescription());
      }
      {
        std::set<std::string> unresolvedBotSet;
        for (DynamicString const& u : composeRes.unresolvedAbstractPaths) {
          unresolvedBotSet.emplace(u.c_str(), u.size());
        }
        std::map<std::string, std::set<std::string>> pendingBotLeaves =
            composeRes.pendingAbstractLeaves;
        robotics::details::UpdateAbstractCoverage(
            &composed,
            SReflect::GetTypeInfo<BotPrefab>(),
            mochi::MakeConstSpan(slotOvRes.appliedPaths),
            unresolvedBotSet,
            pendingBotLeaves);
        composeRes.pendingAbstractLeaves = std::move(pendingBotLeaves);
        composeRes.unresolvedAbstractPaths.clear();
        for (std::string const& u : unresolvedBotSet) {
          composeRes.unresolvedAbstractPaths.push_back(DynamicString(u));
        }
        composed._hasUnresolvedAbstractPaths = !composeRes.unresolvedAbstractPaths.empty();
      }
      RebuildBotData(composed, ovErr);
      if (!ovErr.IsOK()) {
        return Refuse(
            error,
            "slots." + slotName +
                ": RebuildBotData failed after botOverrides: " + ovErr.GetDescription());
      }
      ApplyBotOverrides(
          ctrlComposed,
          MakeConstSpan(botOv),
          ovFile,
          nullptr,
          ovErr,
          {},
          nullptr,
          composeRes.declaredAbstractPaths);
      if (ovErr.IsOK()) {
        RebuildBotData(ctrlComposed, ovErr);
      }
      if (!ovErr.IsOK()) {
        return Refuse(
            error,
            "controller slots." + slotName + ".botOverrides failed: " + ovErr.GetDescription());
      }
      out.goldenOverrides.push_back(
          GoldenOverrideRecord{
              .scope = "slot:" + slotName,
              .target = botName,
              .patchJson = SReflect::ToJsonString(botOv)});
    }

    Error spawnErr;
    std::string spawnDetail;
    CheckSpawnable(composeRes, spawnDetail, spawnErr);
    if (!spawnErr.IsOK()) {
      return Refuse(
          error,
          "ResolveComposedLab: bot '" + botName + "' is not spawnable: " +
              (spawnDetail.empty() ? std::string(spawnErr.GetDescription()) : spawnDetail));
    }

    // Key per-entry so two BotEntries sharing a file can carry distinct slot botOverrides cleanly.
    std::string const entryKey = "composed://" + botName;
    entry.path = ToDynamicString(entryKey);
    auto [insertedIt, _] = out.composedBots.emplace(entryKey, std::move(composed));
    state.composedBotByName[botName] = &insertedIt->second;
    state.origBotPathByName[botName] = origPath;
    state.controllerBotByName.emplace(botName, std::move(ctrlComposed));
    state.ctrlComposeResultsByName.emplace(botName, std::move(ctrlComposeRes));
    state.declaredAbstractPathsByName.emplace(botName, std::move(composeRes.declaredAbstractPaths));
    state.botEntryByName[botName] = &entry;
  }
  for (auto const& [botName, slotPair] : botToSlot) {
    if (!slotPair.second->botOverrides.empty() && !state.composedBotByName.contains(botName)) {
      return Refuse(
          error,
          "slots." + slotPair.first + ".botOverrides: bot '" + botName + "' not found in scene '" +
              config.botScene + "'");
    }
  }
  return true;
}

bool BuildComposedSlotModels(
    LabConfig const& config,
    control::SceneCollisionSet const& sceneCollision,
    ComposedBotsState const& state,
    ComposedLabResolution& out,
    std::map<std::string, pinocchio::SE3>& slotWorldFromRoot,
    std::map<std::string, control::GoldenCollisionSet>& slotGoldenCollisions,
    std::string& error) {
  std::optional<RobotRegistry> registry;
  if (!LoadOptionalRobotRegistry(config, registry, error)) {
    return false;
  }

  bool const collisionActive = out.collisionPolicy.has_value() &&
      (!out.collisionPolicy->include.empty() || !out.collisionPolicy->dynamicObstacles.empty());
  bool const hasCrossArm = HasCrossArmCollisionPolicy(out);
  bool const forJointQp = std::any_of(
      config.actionFilters.begin(), config.actionFilters.end(), [](ActionFilterSpec const& f) {
        return f.kind == "joint_qp";
      });

  for (auto const& [slotName, choice] : config.slots) {
    if (choice.controllerModelSource != "golden_ir") {
      continue;
    }
    auto const botIt = state.composedBotByName.find(choice.bot);
    auto const entryIt = state.botEntryByName.find(choice.bot);
    if (botIt == state.composedBotByName.end() || entryIt == state.botEntryByName.end()) {
      return Refuse(
          error,
          "slots." + slotName + ": bot '" + choice.bot + "' not found in scene '" +
              config.botScene + "'");
    }

    Error descErr;
    control::RobotDescription desc = DescribeForControl(
        state.controllerBotByName.at(choice.bot),
        descErr,
        MakeConstSpan(state.declaredAbstractPathsByName.at(choice.bot)));
    if (!descErr.IsOK()) {
      return Refuse(
          error, "slots." + slotName + ": DescribeForControl failed: " + descErr.GetDescription());
    }
    if (std::string const family = DeriveArmRobotFamily(
            state.ctrlComposeResultsByName.at(choice.bot),
            desc,
            state.origBotPathByName.at(choice.bot));
        !family.empty()) {
      desc.robotFamily = family;
    }

    std::string const calAnchor = CalibrationAnchor(config, config.botScene);
    ComposedSlotModel slotModel;
    if (!BuildSlotModel(
            slotName,
            choice,
            registry ? &*registry : nullptr,
            std::move(desc),
            slotModel,
            error,
            calAnchor,
            config.directory)) {
      return false;
    }
    if (!slotModel.calibration.authorityArtifact.empty()) {
      out.inputFiles.push_back(slotModel.calibration.authorityArtifact);
    }
    slotModel.nominalWorldFromRoot = entryIt->second->parentFromBot;
    pinocchio::SE3 const worldFromRoot = TransformRtToPinocchioSE3(entryIt->second->parentFromBot);
    slotWorldFromRoot.emplace(slotName, worldFromRoot);

    if (collisionActive) {
      // Verify retained collision sources against the FINAL post-slot-override controller and plant
      // views instead of re-composing the pre-edit entry from disk.
      Error colErr;
      std::optional<control::GoldenCollisionSet> gcol = LoadGoldenCollisionForComposedBot(
          state.controllerBotByName.at(choice.bot),
          state.ctrlComposeResultsByName.at(choice.bot),
          choice.bot,
          colErr);
      if (colErr.IsOK() && gcol.has_value()) {
        (void)LoadGoldenCollisionForComposedBot(
            *state.composedBotByName.at(choice.bot),
            state.ctrlComposeResultsByName.at(choice.bot),
            choice.bot,
            colErr);
      }
      if (!colErr.IsOK()) {
        return Refuse(
            error,
            "slots." + slotName +
                ": LoadGoldenCollisionForComposedBot failed: " + colErr.GetDescription());
      }
      if (!gcol.has_value()) {
        return Refuse(
            error,
            "slots." + slotName + ": collisionPolicy requires controllerCollision on bot '" +
                choice.bot + "'");
      }
      if (!hasCrossArm) {
        bool const hasPassive = !slotModel.model->PassiveJointNames().empty();
        std::string compErr;
        std::optional<control::CollisionGeometry> lowered = control::ComposeCollisionGeometry(
            slotModel.description,
            *gcol,
            sceneCollision,
            worldFromRoot,
            *out.collisionPolicy,
            hasPassive,
            forJointQp,
            compErr,
            slotModel.model->ControlledJointNames());
        if (!lowered.has_value()) {
          return Refuse(
              error, "slots." + slotName + ": ComposeCollisionGeometry failed: " + compErr);
        }
        slotModel.collisionGeometry = std::move(*lowered);
        slotModel.collisionRowPerLinkPair = out.collisionPolicy->rowPerLinkPair;
        slotModel.collisionCullByLinkSpheres = out.collisionPolicy->cullByLinkSpheres;
      }
      slotGoldenCollisions.emplace(slotName, std::move(*gcol));
    }

    out.slotModels.emplace(slotName, std::move(slotModel));
  }
  return true;
}

bool BuildComposedSharedModel(
    LabConfig const& config,
    BotScenePrefab const& scenePrefab,
    control::SceneCollisionSet const& sceneCollision,
    std::map<std::string, pinocchio::SE3> const& slotWorldFromRoot,
    std::map<std::string, control::GoldenCollisionSet> const& slotGoldenCollisions,
    ComposedLabResolution& out,
    std::string& error) {
  bool const usesSharedIk = !config.sharedIk.spec.empty();
  bool const collisionActive = out.collisionPolicy.has_value() &&
      (!out.collisionPolicy->include.empty() || !out.collisionPolicy->dynamicObstacles.empty());
  bool const policyNeedsMultiSlot = collisionActive &&
      std::find(
          out.collisionPolicy->include.begin(), out.collisionPolicy->include.end(), "cross_arm") !=
          out.collisionPolicy->include.end();
  if (out.slotModels.empty() || (!usesSharedIk && !policyNeedsMultiSlot)) {
    return true;
  }

  std::vector<control::SlotRobotDescriptionInput> descInputs;
  std::vector<control::SlotCollisionInput> colInputs;
  std::vector<std::string> allActiveJoints;
  std::vector<std::string> orderedSlots;
  for (robotics::SlotEntry const& slotEntry : scenePrefab.slots) {
    std::string const sn = ToStdString(slotEntry.name);
    if (out.slotModels.contains(sn)) {
      orderedSlots.push_back(sn);
    }
  }
  for (auto const& [sn, _] : out.slotModels) {
    if (std::find(orderedSlots.begin(), orderedSlots.end(), sn) == orderedSlots.end()) {
      orderedSlots.push_back(sn);
    }
  }
  for (std::string const& slotName : orderedSlots) {
    ComposedSlotModel const& sm = out.slotModels.at(slotName);
    std::string const prefix = slotName + "_real_";
    descInputs.push_back(
        control::SlotRobotDescriptionInput{
            .prefix = prefix,
            .description = sm.description,
            .worldFromRoot = slotWorldFromRoot.at(slotName)});
    bool const slotActiveIk = usesSharedIk ||
        std::any_of(config.actionFilters.begin(),
                    config.actionFilters.end(),
                    [&](ActionFilterSpec const& f) {
                      return f.kind == "diff_ik" &&
                          (f.controller == slotName + ".arm" ||
                           (config.slots.size() == 1 && f.controller == "arm"));
                    });
    if (slotActiveIk) {
      for (std::string const& jn : sm.model->ControlledJointNames()) {
        allActiveJoints.push_back(prefix + jn);
      }
    }
    if (auto const gcIt = slotGoldenCollisions.find(slotName); gcIt != slotGoldenCollisions.end()) {
      colInputs.push_back(
          control::SlotCollisionInput{
              .slotName = slotName,
              .framePrefix = prefix,
              .collision = &gcIt->second,
              .hasPassiveFingers = !sm.model->PassiveJointNames().empty()});
    }
  }

  std::string mergeErr;
  std::optional<control::RobotDescription> merged =
      control::MergeMultiSlotRobotDescriptions(descInputs, mergeErr);
  if (!merged.has_value()) {
    return Refuse(error, "MergeMultiSlotRobotDescriptions failed: " + mergeErr);
  }
  out.sharedDescription = std::move(*merged);

  if (collisionActive && colInputs.size() == out.slotModels.size()) {
    std::string compErr;
    std::optional<control::CollisionGeometry> sharedCol = control::ComposeCollisionGeometry(
        *out.sharedDescription,
        colInputs,
        &sceneCollision,
        *out.collisionPolicy,
        compErr,
        /*forJointQp=*/false,
        allActiveJoints);
    if (!sharedCol.has_value()) {
      return Refuse(error, "multi-slot ComposeCollisionGeometry failed: " + compErr);
    }
    out.sharedCollisionGeometry = std::move(*sharedCol);
    out.sharedCollisionRowPerLinkPair = out.collisionPolicy->rowPerLinkPair;
    out.sharedCollisionCullByLinkSpheres = out.collisionPolicy->cullByLinkSpheres;
  }
  return true;
}

} // namespace

bool ResolveComposedLab(LabConfig& config, ComposedLabResolution& out, std::string& error) {
  bool const reportSceneOverrides = out.reportSceneOverrides;
  out = {};
  out.reportSceneOverrides = reportSceneOverrides;
  if (!IsComposedLab(config)) {
    return true;
  }

  out.isComposed = true;
  // Case B: pre-compiled offline bundle reload ("golden_bundle").
  bool const hasBundleSlot =
      std::any_of(config.slots.begin(), config.slots.end(), [](auto const& kv) {
        return kv.second.controllerModelSource == "golden_bundle";
      });
  if (hasBundleSlot) {
    return ResolveBundleReload(config, out, error);
  }

  if (config.botScene.empty()) {
    return Refuse(error, "ResolveComposedLab: scene (.superdex_scene) path is required");
  }

  BotScenePrefab scenePrefab;
  control::SceneCollisionSet sceneCollision;
  if (!LoadAndOverrideComposedScene(
          config, reportSceneOverrides, scenePrefab, sceneCollision, out, error)) {
    return false;
  }

  ComposedBotsState botsState;
  if (!ComposeComposedLabBots(config, scenePrefab, out, botsState, error)) {
    return false;
  }

  std::map<std::string, pinocchio::SE3> slotWorldFromRoot;
  std::map<std::string, control::GoldenCollisionSet> slotGoldenCollisions;
  if (!BuildComposedSlotModels(
          config, sceneCollision, botsState, out, slotWorldFromRoot, slotGoldenCollisions, error)) {
    return false;
  }
  if (!CheckCrossArmRequiresSharedIk(config, scenePrefab, out, error)) {
    return false;
  }
  if (!BuildComposedSharedModel(
          config,
          scenePrefab,
          sceneCollision,
          slotWorldFromRoot,
          slotGoldenCollisions,
          out,
          error)) {
    return false;
  }

  out.scenePrefab = std::move(scenePrefab);
  return ValidateHeldBotControllers(config, out, error);
}

namespace {

bool IsSafeBundlePathComponent(std::string_view name) {
  return !name.empty() && name != "." && name != ".." && name.find('/') == std::string_view::npos &&
      name.find('\\') == std::string_view::npos && name.find(':') == std::string_view::npos;
}

bool BundleCompiledSceneAndBots(
    LabConfig& config,
    ComposedLabResolution const& resolved,
    fs::path const& outDir,
    fs::path const& assetsDir,
    fs::path const& forbiddenOutDir,
    picojson::object& artifactHashes,
    std::string& error) {
  BotScenePrefab flatScene = resolved.scenePrefab;
  flatScene.base.clear();
  flatScene.overrides.clear();
  flatScene.abstract.clear();

  for (BotEntry& entry : flatScene.bots) {
    std::string const botName = ToStdString(entry.name);
    BotPrefab const* composedPtr =
        resolved.BotLookup()(std::string_view{entry.path.c_str(), entry.path.size()});
    if (composedPtr == nullptr) {
      return Refuse(error, "CompileLabBundle: missing composed BotPrefab for '" + botName + "'");
    }
    BotPrefab bundledBot = *composedPtr;
    bundledBot.abstract.clear();
    bundledBot.controllerCollision.clear();
    bool copyOk = true;
    robotics::ForEachFilePath(
        bundledBot, [&](DynamicString& filePath, SReflect::FieldTypeInfo const&, void const*) {
          if (!copyOk || filePath.empty()) {
            return;
          }
          std::string ref;
          if (!CopyBundledFile(
                  fs::path{ToStdString(filePath)}, assetsDir, forbiddenOutDir, ref, error)) {
            copyOk = false;
            return;
          }
          filePath = ToDynamicString(ref);
        });
    if (!copyOk) {
      return false;
    }
    std::string const botJson = SReflect::ToJsonString(bundledBot);
    std::string const relBotPath = "bots/" + botName + ".superdex_bot";
    if (!WriteTextFile(outDir / relBotPath, botJson, error)) {
      return false;
    }
    artifactHashes[relBotPath] = picojson::value{"xxh3_64:" + Xxh3Hex(botJson)};
    entry.path = ToDynamicString(relBotPath);
    entry.overrides.clear();
    // Bundle any file-backed controller params on this bot entry so bundles stay closed.
    for (robotics::ControllerEntry& ctrl : entry.controllers) {
      if (!ctrl.params.empty() &&
          !robotics::IsInlineJson(std::string_view{ctrl.params.c_str(), ctrl.params.size()})) {
        std::string ref;
        if (!BundleMochiJsonAsset(
                fs::path{ToStdString(ctrl.params)}, assetsDir, forbiddenOutDir, ref, error)) {
          return false;
        }
        ctrl.params = ToDynamicString(ref);
      }
    }
  }
  // Bundle any file-backed scene sensor params so bundles stay closed after source deletion.
  for (robotics::SceneSensorEntry& sensor : flatScene.sensors) {
    if (!sensor.params.empty() &&
        !robotics::IsInlineJson(std::string_view{sensor.params.c_str(), sensor.params.size()})) {
      std::string ref;
      if (!BundleMochiJsonAsset(
              fs::path{ToStdString(sensor.params)}, assetsDir, forbiddenOutDir, ref, error)) {
        return false;
      }
      sensor.params = ToDynamicString(ref);
    }
  }

  if (!flatScene.scene.baseScene.empty()) {
    std::string ref;
    fs::path const baseRoot{
        robotics::GetBotSceneBaseRoot(config.botScene, ToStdString(flatScene.scene.baseScene))};
    if (!BundleMochiJsonAsset(
            fs::path{ToStdString(flatScene.scene.baseScene)},
            assetsDir,
            forbiddenOutDir,
            ref,
            error,
            nullptr,
            nullptr,
            &baseRoot)) {
      return false;
    }
    flatScene.scene.baseScene = ToDynamicString(ref);
  }
  for (PrefabEntry& sp : flatScene.scene.spawnablePrefabs) {
    if (!sp.path.empty()) {
      std::string ref;
      if (!BundleMochiJsonAsset(
              fs::path{ToStdString(sp.path)}, assetsDir, forbiddenOutDir, ref, error)) {
        return false;
      }
      sp.path = ToDynamicString(ref);
    }
  }

  std::string const sceneJson = SReflect::ToJsonString(flatScene);
  if (!WriteTextFile(outDir / "compiled.superdex_scene", sceneJson, error)) {
    return false;
  }
  artifactHashes["compiled.superdex_scene"] = picojson::value{"xxh3_64:" + Xxh3Hex(sceneJson)};

  if (!config.task.empty()) {
    fs::path const dst = outDir / "compiled.superdex_task";
    std::string ref;
    std::string taskText;
    if (!BundleMochiJsonAsset(
            fs::path{config.task}, assetsDir, forbiddenOutDir, ref, error, &dst, &taskText)) {
      return false;
    }
    artifactHashes["compiled.superdex_task"] = picojson::value{"xxh3_64:" + Xxh3Hex(taskText)};
    config.task = "compiled.superdex_task";
  }
  if (!config.robots.empty()) {
    fs::path const dst = outDir / "compiled.superdex_robots";
    std::string ref;
    std::string robotsText;
    if (!BundleMochiJsonAsset(
            fs::path{config.robots}, assetsDir, forbiddenOutDir, ref, error, &dst, &robotsText)) {
      return false;
    }
    artifactHashes["compiled.superdex_robots"] = picojson::value{"xxh3_64:" + Xxh3Hex(robotsText)};
    config.robots = "compiled.superdex_robots";
  }
  auto const stripAssetsRef = [](std::string const& ref) -> std::string {
    constexpr std::string_view kPrefix = "//assets/";
    return ref.starts_with(kPrefix) ? ("assets/" + ref.substr(kPrefix.size())) : ref;
  };
  if (!config.sharedIk.spec.empty()) {
    std::string ref;
    if (!BundleControllerSpecJson(
            fs::path{config.sharedIk.spec}, assetsDir, forbiddenOutDir, ref, error)) {
      return false;
    }
    config.sharedIk.spec = stripAssetsRef(ref);
  }
  for (ActionFilterSpec& filter : config.actionFilters) {
    if (!filter.collisionGeometry.empty()) {
      std::string ref;
      if (!CopyBundledFile(
              fs::path{filter.collisionGeometry}, assetsDir, forbiddenOutDir, ref, error)) {
        return false;
      }
      filter.collisionGeometry = stripAssetsRef(ref);
    }
  }
  return true;
}

bool BundleSlotControllersAndShared(
    LabConfig& config,
    ComposedLabResolution const& resolved,
    fs::path const& ctrlDir,
    picojson::object& artifactHashes,
    std::string& error) {
  for (auto const& [slotName, sm] : resolved.slotModels) {
    picojson::object bo;
    bo["schema"] = picojson::value{"superdex_controller_bundle/1"};
    bo["slot"] = picojson::value{slotName};
    bo["bot"] = picojson::value{sm.bot};
    picojson::value descVal;
    if (!ParseJsonText(control::SerializeRobotDescription(sm.description), descVal, error)) {
      return false;
    }
    bo["description"] = descVal;
    control::ControllerInertialCalibration bundledCal = sm.calibration;
    if (!bundledCal.authorityArtifact.empty()) {
      fs::path const srcAuth{bundledCal.authorityArtifact};
      std::string authBytes;
      if (!ReadTextFile(srcAuth, authBytes, error)) {
        return false;
      }
      std::string const digest = Xxh3Hex(authBytes);
      std::string const fname = digest + "_" + srcAuth.filename().string();
      fs::path const dstAuth = ctrlDir / "calibrations" / fname;
      if (!WriteTextFile(dstAuth, authBytes, error)) {
        return false;
      }
      artifactHashes["controller_bundle/calibrations/" + fname] =
          picojson::value{"xxh3_64:" + digest};
      bundledCal.authorityArtifact = "calibrations/" + fname;
    }
    bo["calibration"] = SerializeCalibrationJson(bundledCal);
    bo["limits"] = SerializeLimitsJson(sm.limits);
    if (sm.nominalWorldFromRoot.has_value()) {
      bo["nominalWorldFromRoot"] = SerializeTransformRt(*sm.nominalWorldFromRoot);
    }
    if (sm.collisionGeometry.has_value()) {
      picojson::value colVal;
      if (!ParseJsonText(
              control::SerializeCollisionGeometry(*sm.collisionGeometry), colVal, error)) {
        return false;
      }
      bo["collisionGeometry"] = colVal;
    }
    bo["collisionRowPerLinkPair"] = picojson::value{sm.collisionRowPerLinkPair};
    bo["collisionCullByLinkSpheres"] = picojson::value{sm.collisionCullByLinkSpheres};
    picojson::array oa;
    if (auto const offIt = resolved.botNominalEncoderOffsets.find(sm.bot);
        offIt != resolved.botNominalEncoderOffsets.end()) {
      for (auto const& [jn, v] : offIt->second) {
        oa.emplace_back(
            picojson::object{{"joint", picojson::value{jn}}, {"value", picojson::value{v}}});
      }
    }
    bo["encoderZeroOffsets"] = picojson::value{oa};

    std::string const relBundle = "controller_bundle/" + slotName + ".json";
    std::string const bundleText = picojson::value{bo}.serialize(/*prettify=*/true);
    if (!WriteTextFile(ctrlDir / (slotName + ".json"), bundleText, error)) {
      return false;
    }
    artifactHashes[relBundle] = picojson::value{"xxh3_64:" + Xxh3Hex(bundleText)};

    SlotBot& slotCfg = config.slots.at(slotName);
    slotCfg.controllerModelSource = "golden_bundle";
    slotCfg.controllerBundle = relBundle;
    slotCfg.botOverrides.clear();
  }

  if (resolved.sharedDescription.has_value()) {
    picojson::object so;
    so["schema"] = picojson::value{"superdex_controller_bundle_shared/1"};
    picojson::value sdVal;
    if (!ParseJsonText(
            control::SerializeRobotDescription(*resolved.sharedDescription), sdVal, error)) {
      return false;
    }
    so["sharedDescription"] = sdVal;
    if (resolved.sharedCollisionGeometry.has_value()) {
      picojson::value scVal;
      if (!ParseJsonText(
              control::SerializeCollisionGeometry(*resolved.sharedCollisionGeometry),
              scVal,
              error)) {
        return false;
      }
      so["sharedCollisionGeometry"] = scVal;
    }
    so["sharedCollisionRowPerLinkPair"] = picojson::value{resolved.sharedCollisionRowPerLinkPair};
    so["sharedCollisionCullByLinkSpheres"] =
        picojson::value{resolved.sharedCollisionCullByLinkSpheres};
    std::string const sharedText = picojson::value{so}.serialize(/*prettify=*/true);
    if (!WriteTextFile(ctrlDir / "shared.json", sharedText, error)) {
      return false;
    }
    artifactHashes["controller_bundle/shared.json"] =
        picojson::value{"xxh3_64:" + Xxh3Hex(sharedText)};
  } else {
    // Recompiling a single-slot lab into a reused outputDir must not leave a stale shared.json
    // that ResolveBundleReload would pick up.
    std::error_code rmEc;
    fs::remove(ctrlDir / "shared.json", rmEc);
    if (rmEc) {
      error = "CompileLabBundle: failed to remove stale '" + (ctrlDir / "shared.json").string() +
          "': " + rmEc.message();
      return false;
    }
  }
  return true;
}

bool WriteCompiledLabAndRunConfig(
    LabConfig& config,
    ComposedLabResolution const& resolved,
    fs::path const& outDir,
    picojson::object& artifactHashes,
    std::string& resolvedLabOut,
    std::string& runConfigOut,
    std::string& error) {
  std::string const bundledSharedSpec = config.sharedIk.spec;
  std::vector<std::string> bundledFilterGeoms;
  bundledFilterGeoms.reserve(config.actionFilters.size());
  for (ActionFilterSpec const& filter : config.actionFilters) {
    bundledFilterGeoms.push_back(filter.collisionGeometry);
  }
  config.taskSpawnablePrefabs.clear();
  config.botScene = (outDir / "compiled.superdex_scene").generic_string();
  if (!config.task.empty()) {
    config.task = (outDir / "compiled.superdex_task").generic_string();
  }
  if (!config.robots.empty()) {
    config.robots = (outDir / "compiled.superdex_robots").generic_string();
  }
  config.sceneOverrides.clear();
  config.source.clear();
  config.directory = outDir.generic_string();
  config.baseSource.clear();
  config.sharedBaseSource.clear();
  config.embodimentBaseSource.clear();
  config.controlBaseSource.clear();
  config.multiAxis = false;

  picojson::value labDoc;
  if (!ParseJsonText(DumpLabConfig(config), labDoc, error) || !labDoc.is<picojson::object>()) {
    return Refuse(error, "CompileLabBundle: internal error dumping LabConfig");
  }
  auto& labObj = labDoc.get<picojson::object>();
  for (char const* k :
       {"directory", "source", "base", "embodimentBase", "controlBase", "taskSpawnablePrefabs"}) {
    labObj.erase(k);
  }
  labObj["scene"] = picojson::value{"compiled.superdex_scene"};
  if (!config.task.empty()) {
    labObj["task"] = picojson::value{"compiled.superdex_task"};
  }
  if (!config.robots.empty()) {
    labObj["robots"] = picojson::value{"compiled.superdex_robots"};
  }
  // Keep bundled sharedIk.spec and actionFilters[].collisionGeometry relative to the bundle dir
  // (DumpLabConfig may absolutize relative paths against CWD).
  if (!bundledSharedSpec.empty()) {
    if (auto it = labObj.find("sharedIk");
        it != labObj.end() && it->second.is<picojson::object>()) {
      it->second.get<picojson::object>()["spec"] = picojson::value{bundledSharedSpec};
    }
  }
  if (auto it = labObj.find("actionFilters");
      it != labObj.end() && it->second.is<picojson::array>()) {
    auto& arr = it->second.get<picojson::array>();
    for (std::size_t i = 0; i < arr.size() && i < bundledFilterGeoms.size(); ++i) {
      if (!bundledFilterGeoms[i].empty() && arr[i].is<picojson::object>()) {
        arr[i].get<picojson::object>()["collisionGeometry"] =
            picojson::value{bundledFilterGeoms[i]};
      }
    }
  }
  std::string const resolvedLabText = labDoc.serialize(/*prettify=*/true);
  fs::path const resolvedLabPath = outDir / "compiled.resolved.superdex_lab";
  if (!WriteTextFile(resolvedLabPath, resolvedLabText, error)) {
    return false;
  }
  artifactHashes["compiled.resolved.superdex_lab"] =
      picojson::value{"xxh3_64:" + Xxh3Hex(resolvedLabText)};

  // Record every staged file in run_config.json's artifacts manifest so reload verification and
  // bundle-ownership checks cover 100% of copied assets/bots/controllers.
  {
    std::error_code walkEc;
    for (auto const& entry : fs::recursive_directory_iterator(outDir, walkEc)) {
      if (walkEc) {
        return Refuse(error, "CompileLabBundle: failed scanning staged bundle directory");
      }
      if (!entry.is_regular_file(walkEc)) {
        continue;
      }
      std::string const rel = fs::relative(entry.path(), outDir, walkEc).generic_string();
      if (rel == ".superdex_root" || rel == "run_config.json" || artifactHashes.contains(rel)) {
        continue;
      }
      std::string digest;
      if (!HashBinaryFile(entry.path(), digest, error)) {
        return false;
      }
      artifactHashes[rel] = picojson::value{digest};
    }
  }

  picojson::array overridesArr;
  for (GoldenOverrideRecord const& rec : resolved.goldenOverrides) {
    overridesArr.emplace_back(
        picojson::object{
            {"scope", picojson::value{rec.scope}},
            {"target", picojson::value{rec.target}},
            {"patchJson", picojson::value{rec.patchJson}}});
  }
  picojson::object runCfg{
      {"schema", picojson::value{"superdex_run/2"}},
      {"artifacts", picojson::value{artifactHashes}},
      {"goldenOverrides", picojson::value{overridesArr}}};
  std::string const runCfgText = picojson::value{runCfg}.serialize(/*prettify=*/true);
  fs::path const runCfgPath = outDir / "run_config.json";
  if (!WriteTextFile(runCfgPath, runCfgText, error)) {
    return false;
  }

  resolvedLabOut = resolvedLabPath.generic_string();
  runConfigOut = runCfgPath.generic_string();
  return true;
}

} // namespace

bool CompileLabBundle(
    std::string const& labPath,
    std::string const& outputDir,
    std::string& resolvedLabOut,
    std::string& runConfigOut,
    std::string& error) {
  LabConfig config;
  if (!LoadLabFile(labPath, config, error)) {
    return false;
  }
  ComposedLabResolution resolved;
  if (!ResolveComposedLab(config, resolved, error)) {
    return false;
  }
  if (!resolved.isComposed) {
    return Refuse(error, "CompileLabBundle: '" + labPath + "' is not a composed lab");
  }

  // Validate all slot and bot names before creating outputDir or writing any bundle file.
  for (auto const& [slotName, sm] : resolved.slotModels) {
    (void)sm;
    if (slotName == "shared" || !IsSafeBundlePathComponent(slotName)) {
      return Refuse(
          error,
          "CompileLabBundle: slot name '" + slotName +
              "' is reserved or contains a path separator");
    }
  }
  for (BotEntry const& entry : resolved.scenePrefab.bots) {
    std::string const botName = ToStdString(entry.name);
    if (!IsSafeBundlePathComponent(botName)) {
      return Refuse(
          error,
          "CompileLabBundle: bot name '" + botName + "' is invalid or contains a path separator");
    }
  }

  fs::path const outDir = fs::absolute(fs::path(outputDir)).lexically_normal();
  fs::path const parentDir = outDir.parent_path();
  std::error_code ec;

  // Reject symlinks, regular files, and any destination aliasing or containing an input source.
  fs::file_status const symStatus = fs::symlink_status(outDir, ec);
  if (!ec && fs::is_symlink(symStatus)) {
    return Refuse(
        error, "CompileLabBundle: refusing symlink destination '" + outDir.string() + "'");
  }
  bool const hadExisting = fs::exists(outDir, ec);
  if (hadExisting && !fs::is_directory(outDir, ec)) {
    return Refuse(
        error, "CompileLabBundle: refusing non-directory destination '" + outDir.string() + "'");
  }
  auto const checkNotInputAncestor = [&](std::string const& inputPathStr) -> bool {
    if (!inputPathStr.empty() && IsSameOrAncestorPath(outDir, fs::path(inputPathStr))) {
      return Refuse(
          error,
          "CompileLabBundle: outputDir '" + outDir.string() +
              "' must not alias or contain input '" + inputPathStr + "'");
    }
    return true;
  };
  for (std::string const& topInp :
       {labPath, config.botScene, config.robots, config.task, config.sharedIk.spec}) {
    if (!checkNotInputAncestor(topInp)) {
      return false;
    }
  }
  for (ActionFilterSpec const& filter : config.actionFilters) {
    if (!checkNotInputAncestor(filter.collisionGeometry)) {
      return false;
    }
  }
  for (std::string const& inp : resolved.inputFiles) {
    if (!checkNotInputAncestor(inp)) {
      return false;
    }
  }
  // Never overwrite or recursively delete a non-empty directory unless every single file inside it
  // is strictly accounted for AND digest-verified against a valid prior superdex_run/2 manifest.
  bool const hadNonEmptyExisting = hadExisting && !fs::is_empty(outDir, ec);
  if (hadNonEmptyExisting) {
    if (!VerifyBundleManifest(outDir, error)) {
      return false;
    }
#if !defined(__linux__) || !defined(SYS_renameat2) || !defined(RENAME_EXCHANGE)
    return Refuse(
        error,
        "CompileLabBundle: refusing non-empty directory replacement on platform without atomic "
        "directory exchange; compile into a new output directory");
#endif
  }

  if (!parentDir.empty()) {
    fs::create_directories(parentDir, ec);
    if (ec) {
      return Refuse(error, "CompileLabBundle: failed to create parent of '" + outputDir + "'");
    }
  }
  // Exclusively reserve a sibling staging directory (create_directory fails if it already exists)
  // so concurrent compilers cannot collide and mid-run failure leaves outDir untouched.
  static std::atomic<uint64_t> sStageSeq{0};
  fs::path stageDir;
  std::string uniqueSuffix;
  bool stageReserved = false;
  for (int attempt = 0; attempt < 64; ++attempt) {
    uniqueSuffix =
        std::to_string(
            static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count())) +
        "_" + std::to_string(++sStageSeq);
    stageDir = parentDir / (".bundle_stage_" + outDir.filename().string() + "_" + uniqueSuffix);
    ec.clear();
    if (fs::create_directory(stageDir, ec) && !ec) {
      stageReserved = true;
      break;
    }
  }
  if (!stageReserved) {
    return Refuse(
        error,
        "CompileLabBundle: failed to exclusively reserve staging dir under '" + parentDir.string() +
            "'");
  }
  auto cleanupStage = mochi::Defer([&]() {
    std::error_code rmEc;
    fs::remove_all(stageDir, rmEc);
  });
  if (!WriteTextFile(stageDir / ".superdex_root", "{}\n", error)) {
    return false;
  }

  picojson::object artifactHashes;
  if (!BundleCompiledSceneAndBots(
          config, resolved, stageDir, stageDir / "assets", outDir, artifactHashes, error)) {
    return false;
  }
  if (!BundleSlotControllersAndShared(
          config, resolved, stageDir / "controller_bundle", artifactHashes, error)) {
    return false;
  }
  std::string stagedLab;
  std::string stagedRunCfg;
  if (!WriteCompiledLabAndRunConfig(
          config, resolved, stageDir, artifactHashes, stagedLab, stagedRunCfg, error)) {
    return false;
  }
  // Publish staged generation into outDir atomically:
  // - New destination: single atomic rename(stageDir -> outDir).
  // - Existing verified destination on Linux: single atomic renameat2(RENAME_EXCHANGE) swapping
  //   stageDir <-> outDir with zero missing-directory window (cleanupStage then removes the old
  //   generation now residing at stageDir).
  if (hadExisting) {
#if defined(__linux__) && defined(SYS_renameat2) && defined(RENAME_EXCHANGE)
    if (::syscall(
            SYS_renameat2, AT_FDCWD, stageDir.c_str(), AT_FDCWD, outDir.c_str(), RENAME_EXCHANGE) !=
        0) {
      return Refuse(
          error,
          "CompileLabBundle: atomic exchange into '" + outDir.string() +
              "' failed (errno=" + std::to_string(errno) + ")");
    }
#else
    if (!fs::remove(outDir, ec) || ec) {
      return Refuse(
          error,
          "CompileLabBundle: failed removing empty destination '" + outDir.string() +
              "': " + ec.message());
    }
    fs::rename(stageDir, outDir, ec);
    if (ec) {
      return Refuse(
          error,
          "CompileLabBundle: failed to publish bundle into '" + outDir.string() +
              "': " + ec.message());
    }
#endif
  } else {
    fs::rename(stageDir, outDir, ec);
    if (ec) {
      return Refuse(
          error,
          "CompileLabBundle: failed to publish bundle into '" + outDir.string() +
              "': " + ec.message());
    }
  }
  resolvedLabOut = (fs::path(outputDir) / "compiled.resolved.superdex_lab").generic_string();
  runConfigOut = (fs::path(outputDir) / "run_config.json").generic_string();
  return true;
}

namespace {

std::string_view TrimAscii(std::string_view s) {
  while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front())))
    s.remove_prefix(1);
  while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back())))
    s.remove_suffix(1);
  return s;
}

bool VerificationPatternMatches(std::string_view pat, std::string_view path) {
  return !pat.empty() && !path.empty() &&
      (pat == path || dr::GlobMatch(pat, path) ||
       (path.size() > pat.size() && path.starts_with(pat) && path[pat.size()] == '/'));
}

// Conservative descendant match used ONLY for `placeholder` revocations (e.g.
// `bots/*/parentFromBot/translation` revoking `bots/hand/parentFromBot`).
bool IsDescendantPattern(std::string_view pat, std::string_view path) {
  if (pat.size() > path.size() && pat.starts_with(path) && pat[path.size()] == '/')
    return true;
  if (pat.find_first_of("*?") == std::string_view::npos)
    return false;
  auto const targetSlashes = std::count(path.begin(), path.end(), '/');
  std::size_t pos = 0;
  for (std::ptrdiff_t seen = 0;; ++seen) {
    pos = pat.find('/', pos);
    if (pos == std::string_view::npos)
      return false;
    if (seen == targetSlashes)
      return dr::GlobMatch(pat.substr(0, pos), path);
    ++pos;
  }
}

std::string HashBytes(std::string_view s) {
  char buf[25];
  std::snprintf(
      buf,
      sizeof(buf),
      "xxh3_64:%016llx",
      static_cast<unsigned long long>(XXH3_64bits(s.data(), s.size())));
  return buf;
}

std::string CanonicalJsonText(std::string_view raw) {
  std::string_view const t = TrimAscii(raw);
  if (t.empty())
    return {};
  picojson::value v;
  std::string err;
  picojson::parse(v, t.begin(), t.end(), &err);
  return err.empty() ? v.serialize() : std::string(t);
}

bool LooksLikeAbsolutePath(std::string_view s) {
  if (s.empty()) {
    return false;
  }
  if (s.front() == '/') {
    return true;
  }
  return s.size() >= 3 && std::isalpha(static_cast<unsigned char>(s[0])) && s[1] == ':' &&
      (s[2] == '\\' || s[2] == '/');
}

using FileHashCache = std::unordered_map<std::string, std::string>;

// Resolves a file path once (preferring already-resolved CWD/absolute paths before joining
// `baseDir`) and returns `"file:xxh3_64:..."` of its content bytes, or empty if unreadable.
std::string HashExistingFile(
    std::string_view rawPath,
    fs::path const& baseDir,
    FileHashCache* cache = nullptr) {
  if (rawPath.empty()) {
    return {};
  }
  fs::path p{std::string(rawPath)};
  std::error_code ec;
  if (!fs::is_regular_file(p, ec) && p.is_relative() && !baseDir.empty()) {
    p = (baseDir / p).lexically_normal();
  }
  if (!fs::is_regular_file(p, ec)) {
    return {};
  }
  std::string const key = p.lexically_normal().generic_string();
  if (cache != nullptr) {
    if (auto const it = cache->find(key); it != cache->end()) {
      return it->second;
    }
  }
  std::string digest;
  if (std::ifstream in(p, std::ios::binary); in) {
    digest = "file:" + HashBytes(std::string(std::istreambuf_iterator<char>(in), {}));
  }
  if (cache != nullptr) {
    cache->emplace(key, digest);
  }
  return digest;
}

std::string ShortDisplayPath(std::string_view p);

std::string NormalizePathForHash(
    std::string_view raw,
    fs::path const& baseDir,
    FileHashCache* cache = nullptr) {
  if (raw.empty()) {
    return {};
  }
  fs::path const p = fs::path(std::string(raw)).lexically_normal();
  if (!LooksLikeAbsolutePath(raw)) {
    return p.generic_string();
  }
  std::string generic = p.generic_string();
  if (std::string shortened = ShortDisplayPath(generic); shortened != generic) {
    return shortened;
  }
  if (!baseDir.empty()) {
    std::error_code ec;
    fs::path const rel = fs::relative(p, baseDir, ec);
    if (!ec && IsStrictlyContainedRelativePath(rel)) {
      return rel.generic_string();
    }
    fs::path const parent = baseDir.parent_path();
    if (!parent.empty() && parent != parent.root_path() && fs::exists(p, ec)) {
      fs::path const parentRel = fs::relative(p, parent, ec);
      if (!ec && IsStrictlyContainedRelativePath(parentRel)) {
        return (".." / parentRel).generic_string();
      }
    }
  }
  if (std::string h = HashExistingFile(raw, {}, cache); !h.empty()) {
    return h;
  }
  return generic;
}

void NormalizeJsonPaths(
    picojson::value& v,
    fs::path const& baseDir,
    FileHashCache* cache = nullptr) {
  if (v.is<picojson::object>()) {
    for (auto& [k, child] : v.get<picojson::object>()) {
      if (k == "at") {
        continue;
      }
      NormalizeJsonPaths(child, baseDir, cache);
    }
  } else if (v.is<picojson::array>()) {
    for (picojson::value& child : v.get<picojson::array>()) {
      NormalizeJsonPaths(child, baseDir, cache);
    }
  } else if (v.is<std::string>()) {
    std::string const& s = v.get<std::string>();
    if (LooksLikeAbsolutePath(s)) {
      v = picojson::value{NormalizePathForHash(s, baseDir, cache)};
    } else if (!s.empty() && (s.front() == '{' || s.front() == '[')) {
      picojson::value nested;
      std::string err;
      picojson::parse(nested, s.begin(), s.end(), &err);
      if (err.empty()) {
        NormalizeJsonPaths(nested, baseDir, cache);
        v = picojson::value{nested.serialize()};
      }
    }
  }
}

std::string PortableJsonString(
    std::string_view rawJson,
    fs::path const& baseDir,
    FileHashCache* cache = nullptr) {
  picojson::value v;
  std::string err;
  picojson::parse(v, rawJson.begin(), rawJson.end(), &err);
  if (!err.empty()) {
    return std::string(rawJson);
  }
  NormalizeJsonPaths(v, baseDir, cache);
  return v.serialize();
}

robotics::BotOverrideEntry PortableOverrideEntry(
    robotics::BotOverrideEntry const& ov,
    fs::path const& baseDir,
    FileHashCache* cache = nullptr) {
  robotics::BotOverrideEntry norm = ov;
  if (!norm.replace.empty()) {
    norm.replace = mochi::DynamicString(NormalizePathForHash(norm.replace, baseDir, cache));
  }
  if (!norm.with.empty()) {
    norm.with = mochi::DynamicString(NormalizePathForHash(norm.with, baseDir, cache));
  }
  return norm;
}

std::string PortableOverridesJson(
    mochi::DynamicArray<robotics::BotOverrideEntry> const& overrides,
    fs::path const& baseDir,
    FileHashCache* cache = nullptr) {
  mochi::DynamicArray<robotics::BotOverrideEntry> norm;
  norm.reserve(overrides.size());
  for (robotics::BotOverrideEntry const& ov : overrides) {
    norm.push_back(PortableOverrideEntry(ov, baseDir, cache));
  }
  return PortableJsonString(SReflect::ToJsonString(norm), baseDir, cache);
}

std::string HashBotFileTransitiveImpl(
    std::string_view rawPath,
    fs::path const& baseDir,
    std::unordered_set<std::string>& visiting) {
  if (rawPath.empty()) {
    return {};
  }
  std::string const pathStr = ResolveRelativeToDir(baseDir, rawPath, /*fallbackCwd=*/false);
  std::string const key = robotics::CanonicalBotFileKey(pathStr);
  if (!visiting.insert(key).second) {
    return {};
  }
  std::string acc = HashExistingFile(pathStr, {});
  if (acc.empty()) {
    visiting.erase(key);
    return {};
  }
  fs::path const p{pathStr};
  if (p.extension() != ".superdex_bot_archive") {
    robotics::FileBotLoader const loader;
    mochi::Error typeErr;
    robotics::BotFileType const botType = loader.GetBotFileType(pathStr, typeErr);
    if (!typeErr.IsOK()) {
      visiting.erase(key);
      return {};
    }
    if (botType == robotics::BotFileType::ModBotPrefab) {
      mochi::Error loadErr;
      robotics::ModBotPrefab const mod = loader.LoadModBotPrefab(pathStr, loadErr);
      if (!loadErr.IsOK()) {
        visiting.erase(key);
        return {};
      }
      fs::path const curDir = p.parent_path();
      for (std::string const& dep : robotics::GetReferencedBotFiles(mod)) {
        std::string const depH = HashBotFileTransitiveImpl(dep, curDir, visiting);
        if (depH.empty()) {
          visiting.erase(key);
          return {};
        }
        acc += "|dep:" + depH;
      }
    }
  }
  visiting.erase(key);
  return acc.find("|dep:") == std::string::npos ? acc : "bot:" + HashBytes(acc);
}

std::string HashBotFileTransitive(std::string_view rawPath, fs::path const& baseDir) {
  std::unordered_set<std::string> visiting;
  return HashBotFileTransitiveImpl(rawPath, baseDir, visiting);
}

std::string ShortDisplayPath(std::string_view p) {
  constexpr std::string_view kAssets = "arvr/projects/superdex/assets/";
  size_t const pos = p.find(kAssets);
  return pos == std::string_view::npos ? std::string(p)
                                       : std::string(p.substr(pos + kAssets.size()));
}

struct DiscoveredValue {
  std::string path, defaultFile, valueHash;
};

struct ResolvedBotOverrideInfo {
  std::string composedHash;
  std::vector<std::string> appliedPaths;
};

std::string HashJsonKeys(
    picojson::object const& obj,
    std::string_view keyCsv,
    std::string_view extra = {},
    fs::path const& baseDir = {},
    FileHashCache* cache = nullptr) {
  std::string buf(extra);
  for (size_t pos = 0; pos <= keyCsv.size();) {
    size_t const comma = keyCsv.find(',', pos);
    std::string const k(keyCsv.substr(pos, comma - pos));
    buf.push_back('\x1f');
    if (auto const it = obj.find(k); it != obj.end()) {
      picojson::value val = it->second;
      NormalizeJsonPaths(val, baseDir, cache);
      buf += val.is<std::string>() ? CanonicalJsonText(val.get<std::string>()) : val.serialize();
    }
    if (comma == std::string_view::npos) {
      break;
    }
    pos = comma + 1;
  }
  return HashBytes(buf);
}

std::string ResolveSlotBotName(
    robotics::BotScenePrefab const& scene,
    std::string_view slotName,
    SlotBot const& s) {
  if (!s.bot.empty()) {
    return s.bot;
  }
  for (robotics::SlotEntry const& ss : scene.slots) {
    if (std::string_view(ss.name) == slotName && !ss.controlledBots.empty()) {
      return std::string(ss.controlledBots[0]);
    }
  }
  return {};
}

void ResolveSlotBotOverrides(
    LabConfig const& config,
    robotics::BotScenePrefab const& scene,
    fs::path const& sceneDir,
    FileHashCache& fileHashCache,
    std::unordered_map<std::string, ResolvedBotOverrideInfo>& out,
    std::vector<std::pair<std::string, std::string>>& errors) {
  std::string_view const decl =
      !config.source.empty() ? std::string_view(config.source) : std::string_view(config.botScene);
  for (auto const& [slotName, slot] : config.slots) {
    if (slot.botOverrides.empty())
      continue;
    std::string const botName = ResolveSlotBotName(scene, slotName, slot),
                      key = "slots/" + slotName + "/botOverrides";
    int shared = 0;
    for (auto const& [sn, s] : config.slots) {
      shared += (!botName.empty() && ResolveSlotBotName(scene, sn, s) == botName) ? 1 : 0;
    }
    auto const bIt = std::find_if(scene.bots.begin(), scene.bots.end(), [&](auto const& b) {
      return !botName.empty() && std::string_view(b.name) == botName;
    });
    fs::path botFile = bIt != scene.bots.end() ? fs::path(std::string(bIt->path)) : fs::path{};
    std::error_code fec;
    if (!fs::is_regular_file(botFile, fec) && botFile.is_relative())
      botFile = (sceneDir / botFile).lexically_normal();
    if (bIt == scene.bots.end() || shared > 1 || bIt->path.empty() ||
        !fs::is_regular_file(botFile, fec)) {
      errors.emplace_back(
          key,
          bIt == scene.bots.end() ? "bot '" + botName + "' not found in scene"
              : shared > 1        ? "bot '" + botName + "' is shared across multiple slots"
                                  : "bot file not found: '" + std::string(bIt->path) + "'");
      continue;
    }
    mochi::Error bErr, ovErr;
    robotics::ComposeBotResults bRes, ovRes;
    robotics::FileBotLoader const loader;
    robotics::BotPrefab composed =
        robotics::ComposeBotEntry(*bIt, config.botScene, loader, false, &bRes, bErr);
    if (!bErr.IsOK()) {
      errors.emplace_back(key, bErr.GetDescription());
      continue;
    }
    robotics::ApplyBotOverrides(
        composed, mochi::MakeConstSpan(slot.botOverrides), decl, &ovRes, ovErr);
    if (!ovErr.IsOK()) {
      std::string d = ovErr.GetDescription();
      if (!ovRes.issues.empty())
        d += ": " + std::string(ovRes.issues.front().message);
      errors.emplace_back(key, std::move(d));
      continue;
    }
    if (!ovRes.appliedPaths.empty()) {
      ResolvedBotOverrideInfo info{
          HashBytes(PortableJsonString(SReflect::ToJsonString(composed), sceneDir, &fileHashCache)),
          {}};
      for (mochi::DynamicString const& ap : ovRes.appliedPaths)
        info.appliedPaths.emplace_back(ap);
      out.emplace(botName, std::move(info));
    }
  }
}

void DiscoverStationValues(
    LabConfig const& config,
    robotics::BotScenePrefab const* scene,
    std::vector<robotics::VerificationEntry> const& entries,
    std::vector<DiscoveredValue>& out,
    std::vector<std::pair<std::string, std::string>>& botOverrideErrors) {
  fs::path const labDir = LabDir(config);
  std::string const scenePath =
      !config.botScene.empty() ? ResolveRelativeToDir(labDir, config.botScene) : std::string{};
  fs::path const sceneDir = !scenePath.empty() ? fs::path(scenePath).parent_path() : labDir;
  std::string const calAnchor = CalibrationAnchor(config, scenePath);
  std::string const ctrlFile = ShortDisplayPath(
      !config.controlBaseSource.empty() ? config.controlBaseSource : config.source);
  std::string const embFile = ShortDisplayPath(
      !config.embodimentBaseSource.empty() ? config.embodimentBaseSource : config.source);

  auto const emit =
      [&](std::string path, std::string const& file, std::string h, bool active = true) {
        if (!active)
          active = std::any_of(entries.begin(), entries.end(), [&](auto const& e) {
            std::string_view const st = TrimAscii(std::string_view(e.status));
            return std::string_view(e.at) == path && (st == "measured" || st == "golden") &&
                TrimAscii(std::string_view(e.hash)) != h;
          });
        if (active)
          out.push_back({std::move(path), file, std::move(h)});
      };
  auto const hJson = [](auto const& obj) { return HashBytes(SReflect::ToJsonString(obj)); };

  using FileHasher = std::string (*)(std::string_view, fs::path const&);
  FileHashCache fileHashCache;
  auto const requireFile = [&](std::string_view rawPath,
                               fs::path const& baseDir,
                               std::string const& ownerPath,
                               FileHasher hasher = nullptr) -> std::string {
    if (rawPath.empty()) {
      return {};
    }
    std::string h = hasher != nullptr ? hasher(rawPath, baseDir)
                                      : HashExistingFile(rawPath, baseDir, &fileHashCache);
    if (h.empty()) {
      botOverrideErrors.emplace_back(
          ownerPath, "referenced file not found: '" + std::string(rawPath) + "'");
    }
    return h;
  };
  std::string const robotsHash = !config.robots.empty()
      ? requireFile(config.robots, labDir, "embodiment/robots")
      : std::string{};
  bool const robotsMissing = !config.robots.empty() && robotsHash.empty();

  for (auto const& [slotName, s] : config.slots) {
    std::string const p = "slots/" + slotName, sJson = SReflect::ToJsonString(s);
    picojson::value sv;
    std::string perr;
    picojson::parse(sv, sJson.begin(), sJson.end(), &perr);
    picojson::object const& sObj = sv.get<picojson::object>();
    std::string const modelHash = !s.controllerModel.empty()
        ? requireFile(s.controllerModel, labDir, p + "/controllerCalibration")
        : std::string{};
    bool const modelMissing = !s.controllerModel.empty() && modelHash.empty();
    std::string bundleHash;
    bool bundleMissing = false;
    if (!s.controllerBundle.empty()) {
      std::string const bundlePath =
          ResolveRelativeToDir(sceneDir, s.controllerBundle, /*fallbackCwd=*/false);
      bundleHash = requireFile(bundlePath, {}, p + "/controllerCalibration");
      bundleMissing = bundleHash.empty();
    }
    std::string authorityHash;
    bool authorityMissing = false;
    if (!s.controllerCalibration.empty()) {
      picojson::value calV;
      std::string calErr;
      picojson::parse(
          calV, s.controllerCalibration.begin(), s.controllerCalibration.end(), &calErr);
      if (calErr.empty() && calV.is<picojson::object>()) {
        auto const& calObj = calV.get<picojson::object>();
        if (auto const aIt = calObj.find("authorityArtifact"); aIt != calObj.end() &&
            aIt->second.is<std::string>() && !aIt->second.get<std::string>().empty()) {
          std::string const resolvedAuth = ResolveAuthorityArtifactPath(
              aIt->second.get<std::string>(), calAnchor, config.directory);
          authorityHash = requireFile(resolvedAuth, {}, p + "/controllerCalibration");
          authorityMissing = authorityHash.empty();
        }
      }
    }
    std::string goldenBotHash;
    bool goldenBotMissing = false;
    if (s.controllerModelSource == "golden_ir") {
      if (scene == nullptr) {
        goldenBotMissing = true;
        botOverrideErrors.emplace_back(
            p + "/controllerCalibration",
            "golden_ir slot bot '" + s.bot + "' requires a valid scene");
      } else {
        std::string const slotBotName = ResolveSlotBotName(*scene, slotName, s);
        auto const* const bIt =
            std::find_if(scene->bots.begin(), scene->bots.end(), [&](auto const& b) {
              return !slotBotName.empty() && std::string_view(b.name) == slotBotName;
            });
        if (bIt != scene->bots.end() && !bIt->path.empty()) {
          goldenBotHash =
              requireFile(bIt->path, sceneDir, p + "/controllerCalibration", HashBotFileTransitive);
          goldenBotMissing = goldenBotHash.empty();
        } else {
          goldenBotMissing = true;
          botOverrideErrors.emplace_back(
              p + "/controllerCalibration",
              "golden_ir slot bot '" + slotBotName + "' missing or has empty path in scene");
        }
      }
    }
    std::string ctrls = robotsHash + "|" + modelHash;
    if (!bundleHash.empty()) {
      ctrls += "|bundle=" + bundleHash;
    }
    if (!authorityHash.empty()) {
      ctrls += "|auth=" + authorityHash;
    }
    if (!goldenBotHash.empty()) {
      ctrls += "|bot=" + goldenBotHash;
    }
    for (auto const& [k, v] :
         std::map<std::string, std::string>(s.controllers.begin(), s.controllers.end())) {
      ctrls += "|" + k + "=" + v;
    }
    auto const armIt = s.controllers.find("arm");
    std::string const arm = armIt != s.controllers.end() ? armIt->second : std::string{};
    auto const eeIt = s.controllers.find("end_effector");
    std::string const ee = eeIt != s.controllers.end() ? eeIt->second : std::string{};
    std::string const limitsExtra =
        bundleHash.empty() ? robotsHash : robotsHash + "|bundle=" + bundleHash;
    std::string const actuatorsExtra =
        ee.empty() ? robotsHash + "|" + arm : robotsHash + "|" + arm + "|ee=" + ee;
    struct SlotGroup {
      char const* suffix;
      std::string const& file;
      char const* keys;
      std::string extra;
      bool active;
      bool missingRef;
    };
    SlotGroup const groups[] = {
        {"/controllerCalibration",
         ctrlFile,
         "controllerCalibration,controllerModelSource,controllerBundle,armFilter,armFeedForward,"
         "armSpecOverrides,armature,friction,jointInputsAtReset,pinnedRoot,baseLink,tcpFrame",
         ctrls,
         !s.controllerCalibration.empty() || !s.controllerModel.empty() ||
             !s.controllerBundle.empty() || !s.controllers.empty() || !s.armature.empty() ||
             !s.friction.empty(),
         modelMissing || bundleMissing || authorityMissing || goldenBotMissing || robotsMissing},
        {"/controllerLimits",
         ctrlFile,
         "controllerLimits,armEffortLimitScale,armEffortLimitFactor,softLimitFactor",
         limitsExtra,
         !s.controllerLimits.empty() || !s.controllerBundle.empty() || s.armEffortLimitScale ||
             s.armEffortLimitFactor || s.softLimitFactor != 1.0,
         robotsMissing || bundleMissing},
        {"/driver",
         embFile,
         "driver,gravityCompensated,endEffectorGravity",
         robotsHash,
         (!s.driver.gravity.empty() && s.driver.gravity != "none") ||
             !s.driver.totalLimit.empty() || s.hasExplicitGravityCompensated ||
             s.hasExplicitEndEffectorGravity,
         robotsMissing},
        {"/actuators",
         embFile,
         "actuators,actuatorMode,explicitActuators,endEffectorJoints",
         actuatorsExtra,
         !s.actuators.empty() || s.explicitActuators || s.actuatorMode != "builtin" ||
             !ee.empty() || arm == "idc_jsc" || arm == "actuator" || arm.starts_with("actuator:"),
         robotsMissing}};
    for (SlotGroup const& g : groups) {
      emit(
          p + g.suffix,
          g.file,
          g.missingRef ? std::string{}
                       : HashJsonKeys(sObj, g.keys, g.extra, labDir, &fileHashCache),
          g.active);
    }
  }
  if (!config.sharedIk.spec.empty()) {
    std::string const specH = requireFile(config.sharedIk.spec, labDir, "control/sharedIk");
    auto norm = config.sharedIk;
    norm.spec = specH;
    emit("control/sharedIk", ctrlFile, specH.empty() ? std::string{} : hJson(norm));
  }
  if (scene == nullptr)
    return;

  std::unordered_map<std::string, ResolvedBotOverrideInfo> resolvedBotOv;
  ResolveSlotBotOverrides(
      config, *scene, sceneDir, fileHashCache, resolvedBotOv, botOverrideErrors);

  std::string const sf = ShortDisplayPath(config.botScene);
  if (!scene->scene.baseScene.empty()) {
    std::string const bh = requireFile(scene->scene.baseScene, sceneDir, "scene/baseScene");
    emit("scene/baseScene", sf, bh.empty() ? std::string{} : HashBytes(bh));
  }
  emit("scene/taskRoot", sf, hJson(scene->scene.taskRoot), scene->scene.taskRoot.has_value());
  for (robotics::BotEntry const& b : scene->bots) {
    std::string const bName(b.name), p = "bots/" + bName;
    auto const rIt = resolvedBotOv.find(bName);
    std::string const weld = !b.weldRoot ? "u" : (*b.weldRoot ? "1" : "0"),
                      gStr = b.hasGravity ? "1" : "0",
                      slotH = rIt != resolvedBotOv.end() ? rIt->second.composedHash : "",
                      pathH = requireFile(b.path, sceneDir, p + "/path", HashBotFileTransitive);
    std::string const botH = pathH.empty()
        ? std::string{}
        : HashBytes(
              pathH + "|" + gStr + "|" + weld + "|" +
              PortableOverridesJson(b.overrides, sceneDir, &fileHashCache) + "|" + slotH);
    emit(p + "/path", sf, botH);
    emit(p + "/parentFromBot", sf, hJson(b.parentFromBot));
    emit(p + "/hasGravity", sf, HashBytes(gStr), !b.hasGravity);
    emit(p + "/weldRoot", sf, HashBytes(weld), b.weldRoot.has_value());
    emit(p + "/initialPose", sf, hJson(b.initialPose), !b.initialPose.empty());
    emit(p + "/encoderZeroOffsets", sf, hJson(b.encoderZeroOffsets), !b.encoderZeroOffsets.empty());
    for (robotics::BotOverrideEntry const& ov : b.overrides) {
      if (!ov.enabled)
        continue;
      if (!ov.replace.empty()) {
        std::string const stem = fs::path(std::string(ov.with)).stem().string();
        std::string const rp = p + "/overrides/replace/" + stem;
        std::string const wh = requireFile(ov.with, sceneDir, rp, HashBotFileTransitive);
        std::string const rh = NormalizePathForHash(ov.replace, sceneDir, &fileHashCache);
        emit(rp, sf, wh.empty() ? std::string{} : HashBytes(rh + "->" + wh));
      } else if (!ov.at.empty()) {
        std::string const ovAt(ov.at);
        std::string hIn = PortableJsonString(
            SReflect::ToJsonString(PortableOverrideEntry(ov, sceneDir, &fileHashCache)),
            sceneDir,
            &fileHashCache);
        if (rIt != resolvedBotOv.end())
          for (std::string const& ap : rIt->second.appliedPaths)
            if (ap == ovAt ||
                (ap.size() > ovAt.size() && ap.starts_with(ovAt) && ap[ovAt.size()] == '/')) {
              hIn += "|" + slotH;
              break;
            }
        emit(p + "/overrides/" + ovAt, sf, HashBytes(hIn));
      }
    }
    if (rIt != resolvedBotOv.end()) {
      std::string const srcFile = ShortDisplayPath(config.source);
      for (std::string const& ap : rIt->second.appliedPaths) {
        std::string const full = p + "/overrides/" + ap;
        bool const covered = std::any_of(out.begin(), out.end(), [&](DiscoveredValue const& dv) {
          return dv.path == full ||
              (full.size() > dv.path.size() && full.starts_with(dv.path) &&
               full[dv.path.size()] == '/');
        });
        if (!covered)
          emit(full, srcFile, HashBytes(ap + "|" + slotH));
      }
    }
  }
  for (robotics::SceneSensorEntry const& s : scene->sensors) {
    std::string const sp = "sensors/" + std::string(s.name);
    emit(sp + "/parentFromSensor", sf, hJson(s.parentFromSensor));
    std::string_view const pTrim = TrimAscii(std::string_view(s.params));
    bool const fileParams = !pTrim.empty() && pTrim.front() != '{';
    std::string const pVal =
        fileParams ? requireFile(pTrim, sceneDir, sp + "/params") : CanonicalJsonText(pTrim);
    emit(
        sp + "/params",
        sf,
        (fileParams && pVal.empty()) ? std::string{} : HashBytes(std::string(s.type) + "|" + pVal));
  }
  for (robotics::SceneColliderEntry const& c : scene->sceneCollision) {
    emit(
        "sceneCollision/" + std::string(c.name),
        sf,
        HashBytes(PortableJsonString(SReflect::ToJsonString(c), sceneDir, &fileHashCache)));
  }
}

std::string VerificationConfigMemoKey(LabConfig const& config) {
  std::string buf = CanonicalJsonText(SReflect::ToJsonString(config)) + "|" + config.source + "|" +
      config.baseSource + "|" + config.sharedBaseSource + "|" + config.controlBaseSource + "|" +
      config.embodimentBaseSource + "|" + (config.multiAxis ? "1" : "0");
  std::map<std::string, SlotBot const*> orderedSlots;
  for (auto const& [name, slot] : config.slots) {
    orderedSlots.emplace(name, &slot);
  }
  for (auto const& [name, slot] : orderedSlots) {
    buf += "|" + name + "=" + (slot->hasExplicitGravityCompensated ? "1" : "0") +
        (slot->hasExplicitEndEffectorGravity ? "1" : "0");
  }
  return HashBytes(buf);
}

// Keeps seen configs and warnings under one lock. Uses std::mutex because this target ships to OSS
// and cannot depend on xplat/tsa.
class VerificationLogMemo {
 public:
  bool MarkConfigSeen(std::string const& key) {
    std::scoped_lock const lock{mu_};
    return seenConfigs_.insert(key).second;
  }

  bool MarkWarningSeen(std::string const& key) {
    std::scoped_lock const lock{mu_};
    return seenWarnings_.insert(key).second;
  }

 private:
  std::mutex mu_;
  std::unordered_set<std::string> seenConfigs_;
  std::unordered_set<std::string> seenWarnings_;
};

} // namespace

LabVerificationReport EvaluateLabVerification(LabConfig const& config) {
  LabVerificationReport report;
  robotics::BotScenePrefab loadedScene;
  robotics::BotScenePrefab const* scene = nullptr;
  std::string sceneComposeError;
  std::set<std::string> unresolvedAbstract;
  fs::path const labDir = LabDir(config);
  std::string const resolvedScenePath =
      !config.botScene.empty() ? ResolveRelativeToDir(labDir, config.botScene) : std::string{};
  if (!resolvedScenePath.empty()) {
    mochi::Error err;
    robotics::BotSceneComposeResults res;
    loadedScene = robotics::ComposeBotScenePrefab(resolvedScenePath, &res, err);
    if (!err.IsOK()) {
      sceneComposeError = err.GetDescription();
    } else {
      bool sceneOk = true;
      if (!config.sceneOverrides.empty()) {
        std::string_view const decl = !config.source.empty() ? std::string_view(config.source)
                                                             : std::string_view(resolvedScenePath);
        robotics::ComposeBotResults ovRes;
        sceneOk = ApplyLabSceneOverrides(
            loadedScene,
            mochi::MakeConstSpan(config.sceneOverrides),
            decl,
            false,
            res,
            ovRes,
            sceneComposeError);
        if (sceneOk) {
          mochi::Error pathErr;
          robotics::details::ResolveSceneBotEntryOverrideValueFilePaths(
              loadedScene, mochi::MakeConstSpan(ovRes.appliedPaths), decl, pathErr);
          if (!pathErr.IsOK()) {
            sceneOk = false;
            sceneComposeError = pathErr.GetDescription();
          }
        }
      }
      if (sceneOk) {
        for (mochi::DynamicString const& u : res.unresolvedAbstractPaths)
          unresolvedAbstract.emplace(u.c_str(), u.size());
        scene = &loadedScene;
      }
    }
  }

  std::vector<robotics::VerificationEntry> entries;
  if (scene != nullptr)
    entries.insert(entries.end(), scene->verification.begin(), scene->verification.end());
  for (robotics::VerificationEntry e : config.verification) {
    if (e._sourceFile.empty())
      e._sourceFile = mochi::DynamicString(config.source);
    entries.push_back(std::move(e));
  }
  std::vector<DiscoveredValue> discovered;
  std::vector<std::pair<std::string, std::string>> extraErrors;
  DiscoverStationValues(config, scene, entries, discovered, extraErrors);

  // Deduplicate error diagnostics by owner path (preserving first error) so a missing referenced
  // file replaces the discovered row in place instead of emitting two rows with the same path.
  std::unordered_map<std::string, std::string> errorByPath;
  for (auto const& [errPath, errMsg] : extraErrors)
    errorByPath.emplace(errPath, errMsg);

  report.hasStation = IsComposedLab(config) || !config.verification.empty() ||
      !sceneComposeError.empty() || !errorByPath.empty() || !unresolvedAbstract.empty() ||
      (scene != nullptr &&
       (!scene->slots.empty() || !scene->sceneCollision.empty() || !scene->verification.empty()));
  report.hasTags = !entries.empty();
  report.station = (scene != nullptr && !scene->metadata.name.empty())
      ? std::string(scene->metadata.name)
      : (!config.botScene.empty() ? fs::path(config.botScene).stem().string()
                                  : std::string(config.metadata.name));

  std::string const sceneFile = ShortDisplayPath(config.botScene);
  std::string const labFile = ShortDisplayPath(config.source);
  auto const pushVal = [&](VerifiedValue v) {
    ++report.total;
    ++(v.status == "golden" ? report.golden
                            : (v.status == "measured" ? report.measured : report.placeholder));
    report.values.push_back(std::move(v));
  };
  auto const diag = [&](std::string path,
                        char const* raw,
                        char const* reason,
                        std::string const& file,
                        std::string note) {
    pushVal(
        VerifiedValue{
            std::move(path), "placeholder", raw, "", reason, file, "", "", std::move(note)});
  };
  if (!sceneComposeError.empty())
    diag(
        "embodiment/scene",
        "error",
        "scene could not be composed",
        sceneFile,
        "scene compose failed: " + sceneComposeError);

  std::set<std::string> matchedAbstract;
  for (DiscoveredValue const& dv : discovered) {
    if (auto const errIt = errorByPath.find(dv.path); errIt != errorByPath.end()) {
      diag(dv.path, "error", "verification input error", dv.defaultFile, errIt->second);
      errorByPath.erase(errIt);
      continue;
    }
    VerifiedValue v{
        dv.path,
        "placeholder",
        "untagged",
        dv.valueHash,
        "",
        dv.defaultFile,
        "",
        "",
        "untagged (defaults to placeholder)"};
    for (robotics::VerificationEntry const& e : entries) {
      std::string_view const pat(e.at);
      std::string const raw(TrimAscii(std::string_view(e.status)));
      bool const direct = VerificationPatternMatches(pat, dv.path);
      bool const descRevoke = !direct && raw == "placeholder" && IsDescendantPattern(pat, dv.path);
      if (!direct && !descRevoke)
        continue;
      v.status = "placeholder";
      v.rawStatus = raw;
      v.downgradeReason.clear();
      v.sourceFile = !e._sourceFile.empty() ? ShortDisplayPath(e._sourceFile) : dv.defaultFile;
      v.data = std::string(TrimAscii(std::string_view(e.data)));
      v.report = std::string(TrimAscii(std::string_view(e.report)));
      v.note = std::string(e.note);
      std::string_view const tagH = TrimAscii(std::string_view(e.hash));
      if (v.rawStatus == "measured" || v.rawStatus == "golden") {
        if (dv.valueHash.empty())
          v.downgradeReason = "referenced file not found";
        else if (pat != dv.path)
          v.downgradeReason = "measured/golden requires an exact path and value hash";
        else if (tagH.empty())
          v.downgradeReason = "measured/golden requires value hash";
        else if (tagH != dv.valueHash)
          v.downgradeReason = "value changed since it was verified";
        else if (v.rawStatus == "golden" && !v.data.empty() && !v.report.empty())
          v.status = "golden";
        else if (!v.data.empty()) {
          v.status = "measured";
          if (v.rawStatus == "golden")
            v.downgradeReason = "golden requires a report link";
        } else {
          v.downgradeReason = v.rawStatus == "golden" ? "golden requires data and report links"
                                                      : "measured requires a data link";
        }
      } else if (v.rawStatus != "placeholder") {
        v.downgradeReason = "unknown status '" + v.rawStatus + "'";
      }
    }
    for (std::string const& openPath : unresolvedAbstract) {
      if (VerificationPatternMatches(openPath, v.path) ||
          VerificationPatternMatches(v.path, openPath)) {
        matchedAbstract.insert(openPath);
        v.status = "placeholder";
        v.rawStatus = "abstract";
        v.downgradeReason = "unresolved abstract path";
        v.data.clear();
        v.report.clear();
        v.note = "abstract (open per-unit value; not yet filled)";
      }
    }
    pushVal(std::move(v));
  }
  for (auto const& [errPath, errMsg] : extraErrors) {
    if (auto const it = errorByPath.find(errPath); it != errorByPath.end()) {
      diag(errPath, "error", "verification input error", labFile, it->second);
      errorByPath.erase(it);
    }
  }
  for (std::string const& openPath : unresolvedAbstract)
    if (!matchedAbstract.contains(openPath))
      diag(
          openPath,
          "abstract",
          "unresolved abstract path",
          sceneFile,
          "abstract (open per-unit value; not yet filled)");
  return report;
}

std::string FormatVerificationWarning(LabVerificationReport const& r, std::string_view labPath) {
  int const n = r.total - r.golden;
  if (!r.hasStation || !r.hasTags || n <= 0)
    return {};
  std::string ex;
  int shown = 0;
  for (VerifiedValue const& v : r.values) {
    if (v.status == "golden")
      continue;
    ex += (shown ? ", " : "") + v.path + " (" + v.status + ")";
    if (++shown >= 4)
      break;
  }
  return "station " + r.station + ": " + std::to_string(n) + " of " + std::to_string(r.total) +
      " station values aren't golden (" + std::to_string(r.placeholder) + " placeholder, " +
      std::to_string(r.measured) + " measured, " + std::to_string(r.golden) +
      " golden). Results may change when these values are verified. Examples: " + ex +
      ". List all: superdex_lab_cli status --lab " +
      (labPath.empty() ? std::string("<lab.superdex_lab>") : std::string(labPath));
}

std::string FormatVerificationJson(
    LabVerificationReport const& r,
    std::string_view labPath,
    bool includeValues) {
  std::string const cmd = "superdex_lab_cli status --lab " +
      (labPath.empty() ? std::string("<lab.superdex_lab>") : std::string(labPath));
  auto const num = [](int n) { return picojson::value{static_cast<double>(n)}; };
  picojson::object o{
      {"station", picojson::value{r.station}},
      {"hasStation", picojson::value{r.hasStation}},
      {"total", num(r.total)},
      {"golden", num(r.golden)},
      {"measured", num(r.measured)},
      {"placeholder", num(r.placeholder)},
      {"summary", picojson::value{FormatVerificationWarning(r, labPath)}},
      {"listCommand", picojson::value{cmd}}};
  if (includeValues) {
    picojson::array arr;
    for (VerifiedValue const& v : r.values) {
      picojson::object it{
          {"path", picojson::value{v.path}},
          {"status", picojson::value{v.status}},
          {"rawStatus", picojson::value{v.rawStatus}},
          {"file", picojson::value{v.sourceFile}},
          {"note", picojson::value{v.note}}};
      for (auto const& [k, val] : std::initializer_list<std::pair<char const*, std::string_view>>{
               {"hash", v.valueHash},
               {"downgradeReason", v.downgradeReason},
               {"data", v.data},
               {"report", v.report}})
        if (!val.empty())
          it[k] = picojson::value{std::string(val)};
      arr.emplace_back(std::move(it));
    }
    o["values"] = picojson::value{std::move(arr)};
  }
  return picojson::value{o}.serialize();
}

std::string FormatVerificationTable(LabVerificationReport const& r, std::string_view labPath) {
  std::string out = "Station: " + r.station + "  |  " + std::to_string(r.golden) + " golden, " +
      std::to_string(r.measured) + " measured, " + std::to_string(r.placeholder) +
      " placeholder  (" + std::to_string(r.total) + " values)\n" +
      (labPath.empty() ? "" : "Lab: " + std::string(labPath) + "\n") +
      "\nSTATUS       HASH                      PATH                                                          NOTE\n"
      "-----------  ------------------------  ------------------------------------------------------------  ----\n";
  for (VerifiedValue const& v : r.values) {
    std::string s = v.status, h = v.valueHash, p = v.path, note = v.note;
    s.resize(std::max<size_t>(s.size(), 11), ' ');
    h.resize(std::max<size_t>(h.size(), 24), ' ');
    p.resize(std::max<size_t>(p.size(), 60), ' ');
    if (!v.downgradeReason.empty())
      note = "[downgraded: " + v.downgradeReason + "] " + note;
    if (!v.data.empty())
      note += " [data: " + v.data + "]";
    if (!v.report.empty())
      note += " [report: " + v.report + "]";
    out += s + "  " + h + "  " + p + "  " + note + "\n";
  }
  return out;
}

void LogVerificationOnce(LabConfig const& config) {
  static VerificationLogMemo memo;
  if (!mochi::IsPathRemapActive() && !memo.MarkConfigSeen(VerificationConfigMemoKey(config))) {
    return;
  }
  std::string const w = FormatVerificationWarning(EvaluateLabVerification(config), config.source);
  if (w.empty() || !memo.MarkWarningSeen(config.source + "|" + w)) {
    return;
  }
  MOCHI_LOG("superdex_lab: %s", w.c_str());
}

} // namespace superdex::lab
