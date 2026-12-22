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

#include <superdex_lab/controllers/lab_joint_pd.h>
#include <superdex_lab/robots.h>

#include <superdex_robotics/control_lowering.h>
#include <superdex_robotics/core/loader.h>
#include <superdex_robotics/scene/bot_scene.h>
#include <superdex_robotics/utils/bot_overrides.h>
#include <superdex_robotics/utils/bot_utils.h>
#include <superdex_robotics/utils/file_utils.h>

#include <mochi_core/utils/error.h>
#include <simple_reflection/simple_reflection.h>

#include <picojson/picojson.h>

#include <Eigen/Geometry>

#include <algorithm>
#include <cmath>
#include <filesystem>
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
    std::unordered_map<std::string, std::string> botPathsBefore;
    for (BotEntry const& b : scenePrefab.bots) {
      botPathsBefore.emplace(ToStdString(b.name), ToStdString(b.path));
    }
    ComposeBotResults sceneOvRes;
    sceneOvRes.reportOverrides = reportSceneOverrides;
    Error ovErr;
    ApplyOverrides(
        scenePrefab,
        MakeConstSpan(config.sceneOverrides),
        declaringFile,
        &sceneOvRes,
        ovErr,
        MakeBotSceneOverrideOptions(declaringFile));
    for (BotComposeIssue& issue : sceneOvRes.issues) {
      out.sceneOverrideIssues.push_back(std::move(issue));
    }
    out.sceneOverrideEntries = std::move(sceneOvRes.overrideEntries);
    if (!ovErr.IsOK()) {
      std::string detail = ovErr.GetDescription();
      if (!out.sceneOverrideIssues.empty()) {
        detail += ": " + FormatBotComposeIssue(out.sceneOverrideIssues.back());
      }
      return Refuse(error, "sceneOverrides failed: " + detail);
    }
    robotics::details::ResolveSceneBotEntryOverrideValueFilePaths(
        scenePrefab, MakeConstSpan(sceneOvRes.appliedPaths), declaringFile, ovErr);
    if (!ovErr.IsOK()) {
      return Refuse(
          error,
          "sceneOverrides file path resolution failed: " + std::string(ovErr.GetDescription()));
    }
    std::set<std::string> unresolvedSet;
    for (DynamicString const& u : sceneComposeRes.unresolvedAbstractPaths) {
      unresolvedSet.emplace(u.c_str(), u.size());
    }
    std::map<std::string, std::set<std::string>> pendingLeaves =
        sceneComposeRes.pendingAbstractLeaves;
    auto const satisfySceneAbstractBatch = [&](Span<DynamicString const> appliedBatch) {
      robotics::details::UpdateAbstractCoverage(
          &scenePrefab,
          SReflect::GetTypeInfo<BotScenePrefab>(),
          appliedBatch,
          unresolvedSet,
          pendingLeaves);
    };
    auto const satisfySceneAbstract = [&](std::string_view written) {
      DynamicString const ds(written);
      satisfySceneAbstractBatch(mochi::MakeSingletonConstSpan(ds));
    };
    for (DynamicString const& applied : sceneOvRes.appliedPaths) {
      labSceneApplied.insert(ToStdString(applied));
    }
    satisfySceneAbstractBatch(mochi::MakeConstSpan(sceneOvRes.appliedPaths));
    for (BotEntry const& b : scenePrefab.bots) {
      auto const it = botPathsBefore.find(ToStdString(b.name));
      if (it != botPathsBefore.end() && it->second != ToStdString(b.path)) {
        satisfySceneAbstract("bots/" + ToStdString(b.name) + "/path");
      }
    }
    sceneComposeRes.unresolvedAbstractPaths.clear();
    for (std::string const& u : unresolvedSet) {
      sceneComposeRes.unresolvedAbstractPaths.push_back(DynamicString(u));
    }
    scenePrefab._hasUnresolvedAbstractPaths = !sceneComposeRes.unresolvedAbstractPaths.empty();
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

    std::string const calAnchor = !config.controlBaseSource.empty()
        ? config.controlBaseSource
        : (!config.source.empty() ? config.source : config.botScene);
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

} // namespace superdex::lab
