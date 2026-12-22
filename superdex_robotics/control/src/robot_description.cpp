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

#include <superdex/control/robot_description.h>

SUPERDEX_CONTROL_PINOCCHIO_INCLUDES_BEGIN
#include <pinocchio/algorithm/joint-configuration.hpp>
#include <pinocchio/algorithm/model.hpp>
#include <pinocchio/multibody/joint/joint-generic.hpp>
SUPERDEX_CONTROL_PINOCCHIO_INCLUDES_END

#include <nlohmann/json.hpp>
#include <Eigen/Geometry>

#include <algorithm>
#include <cmath>
#include <limits>
#include <ranges>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace superdex::control {
namespace {

constexpr double kAlignedAxisTol = 1e-12;

std::string_view JointKindName(JointKind kind) {
  switch (kind) {
    case JointKind::Fixed:
      return "fixed";
    case JointKind::Revolute:
      return "revolute";
    case JointKind::Continuous:
      return "continuous";
    case JointKind::Prismatic:
      return "prismatic";
  }
  return "fixed";
}

std::optional<JointKind> ParseJointKind(std::string_view name) {
  if (name == "fixed" || name == "Hard") {
    return JointKind::Fixed;
  }
  if (name == "revolute" || name == "Revolute") {
    return JointKind::Revolute;
  }
  if (name == "continuous") {
    return JointKind::Continuous;
  }
  if (name == "prismatic" || name == "Prismatic") {
    return JointKind::Prismatic;
  }
  return std::nullopt;
}

Eigen::Matrix3d Symmetric6ToMatrix(std::array<double, 6> const& m) {
  Eigen::Matrix3d out;
  out << m[0], m[1], m[2], m[1], m[3], m[4], m[2], m[4], m[5];
  return out;
}

std::array<double, 6> MatrixToSymmetric6(Eigen::Matrix3d const& m) {
  return {m(0, 0), m(0, 1), m(0, 2), m(1, 1), m(1, 2), m(2, 2)};
}

bool ReadDoubleArray(nlohmann::json const& arr, size_t n, double* out) {
  if (!arr.is_array() || arr.size() != n) {
    return false;
  }
  for (size_t i = 0; i < n; ++i) {
    if (!arr[i].is_number()) {
      return false;
    }
    double const v = arr[i].get<double>();
    if (!std::isfinite(v)) {
      return false;
    }
    out[i] = v;
  }
  return true;
}

bool ParseTransformRT(nlohmann::json const& obj, pinocchio::SE3& out, std::string& error) {
  if (!obj.is_object()) {
    error = "transform must be a JSON object";
    return false;
  }
  Eigen::Vector3d t = Eigen::Vector3d::Zero();
  if (obj.contains("translation")) {
    double vals[3];
    if (!ReadDoubleArray(obj["translation"], 3, vals)) {
      error = "transform translation must be a finite 3-element array";
      return false;
    }
    t = {vals[0], vals[1], vals[2]};
  }
  Eigen::Quaterniond q = Eigen::Quaterniond::Identity();
  if (obj.contains("rotation")) {
    double vals[4];
    if (!ReadDoubleArray(obj["rotation"], 4, vals)) {
      error = "transform rotation must be a finite 4-element [x,y,z,w] array";
      return false;
    }
    Eigen::Quaterniond rawQ(vals[3], vals[0], vals[1], vals[2]);
    if (rawQ.norm() <= 1e-12) {
      error = "transform rotation quaternion has zero norm";
      return false;
    }
    q = rawQ.normalized();
  }
  out = pinocchio::SE3(q.toRotationMatrix(), t);
  return true;
}

nlohmann::json SerializeTransformRT(pinocchio::SE3 const& xf) {
  Eigen::Quaterniond const q(xf.rotation());
  Eigen::Vector3d const& t = xf.translation();
  return {
      {"translation", {t.x(), t.y(), t.z()}},
      {"rotation", {q.x(), q.y(), q.z(), q.w()}},
  };
}

nlohmann::json SerializeMaybeInf(double v) {
  if (std::isinf(v)) {
    return v > 0.0 ? nlohmann::json("inf") : nlohmann::json("-inf");
  }
  return nlohmann::json(v);
}

bool ParseMaybeInf(nlohmann::json const& v, double& out) {
  if (v.is_number()) {
    out = v.get<double>();
    return !std::isnan(out);
  }
  if (v.is_string()) {
    std::string const s = v.get<std::string>();
    if (s == "inf" || s == "+inf") {
      out = std::numeric_limits<double>::infinity();
      return true;
    }
    if (s == "-inf") {
      out = -std::numeric_limits<double>::infinity();
      return true;
    }
  }
  return false;
}

pinocchio::JointIndex AddScalarJoint(
    pinocchio::Model& model,
    pinocchio::JointIndex parentJointId,
    JointKind kind,
    Eigen::Vector3d const& unitAxis,
    pinocchio::SE3 const& jointPlacement,
    std::string const& name,
    Eigen::Matrix<double, 1, 1> const& maxEffort,
    Eigen::Matrix<double, 1, 1> const& maxVel,
    Eigen::Matrix<double, 1, 1> const& lowerPos,
    Eigen::Matrix<double, 1, 1> const& upperPos) {
  bool const isX = unitAxis.isApprox(Eigen::Vector3d::UnitX(), kAlignedAxisTol);
  bool const isY = unitAxis.isApprox(Eigen::Vector3d::UnitY(), kAlignedAxisTol);
  bool const isZ = unitAxis.isApprox(Eigen::Vector3d::UnitZ(), kAlignedAxisTol);
  auto add = [&](auto const& jointModel) {
    return model.addJoint(
        parentJointId, jointModel, jointPlacement, name, maxEffort, maxVel, lowerPos, upperPos);
  };
  if (kind == JointKind::Prismatic) {
    if (isX) {
      return add(pinocchio::JointModelPX());
    }
    if (isY) {
      return add(pinocchio::JointModelPY());
    }
    if (isZ) {
      return add(pinocchio::JointModelPZ());
    }
    return add(pinocchio::JointModelPrismaticUnaligned(unitAxis));
  }
  if (isX) {
    return add(pinocchio::JointModelRX());
  }
  if (isY) {
    return add(pinocchio::JointModelRY());
  }
  if (isZ) {
    return add(pinocchio::JointModelRZ());
  }
  return add(pinocchio::JointModelRevoluteUnaligned(unitAxis));
}

} // namespace

std::optional<RobotDescription> MergeMultiSlotRobotDescriptions(
    std::vector<SlotRobotDescriptionInput> const& slots,
    std::string& error) {
  error.clear();
  auto fail = [&](std::string msg) -> std::nullopt_t {
    error = "MergeMultiSlotRobotDescriptions: " + std::move(msg);
    return std::nullopt;
  };
  if (slots.empty()) {
    return fail("slots must not be empty");
  }
  RobotDescription merged{.name = "bimanual_station", .rootLink = "world"};
  merged.links.push_back(LinkDescription{.name = "world"});
  std::unordered_set<std::string> prefixes;
  std::unordered_set<std::string> allLinks = {"world"};
  std::unordered_set<std::string> allJoints;

  for (SlotRobotDescriptionInput const& slot : slots) {
    if (slot.prefix.empty()) {
      return fail("slot prefix must be non-empty");
    }
    if (!prefixes.insert(slot.prefix).second) {
      return fail("duplicate slot prefix '" + slot.prefix + "'");
    }
    if (slot.description.links.empty()) {
      return fail("slot '" + slot.prefix + "' has no links");
    }
    Eigen::Matrix3d const& rot = slot.worldFromRoot.rotation();
    if (!slot.worldFromRoot.translation().allFinite() || !rot.allFinite() ||
        (rot.transpose() * rot - Eigen::Matrix3d::Identity()).norm() > 1e-5 ||
        rot.determinant() <= 0.0) {
      return fail("slot '" + slot.prefix + "' has invalid worldFromRoot SE(3)");
    }
    std::string const& slotRoot = slot.description.rootLink.empty()
        ? slot.description.links.front().name
        : slot.description.rootLink;
    std::unordered_set<std::string> slotLinks;
    for (LinkDescription link : slot.description.links) {
      if (link.name.empty()) {
        return fail("slot '" + slot.prefix + "' has a link with an empty name");
      }
      slotLinks.insert(link.name);
      link.name = slot.prefix + link.name;
      if (!allLinks.insert(link.name).second) {
        return fail("duplicate prefixed link '" + link.name + "'");
      }
      merged.links.push_back(std::move(link));
    }
    if (!slotLinks.contains(slotRoot)) {
      return fail("slot '" + slot.prefix + "' rootLink '" + slotRoot + "' not found in links");
    }
    std::string const mountName = slot.prefix + "world_mount";
    if (!allJoints.insert(mountName).second) {
      return fail("duplicate prefixed joint '" + mountName + "'");
    }
    merged.joints.push_back(
        JointDescription{
            .name = mountName,
            .parentLink = "world",
            .childLink = slot.prefix + slotRoot,
            .kind = JointKind::Fixed,
            .parentFromJoint = slot.worldFromRoot});
    for (JointDescription joint : slot.description.joints) {
      if (joint.name.empty()) {
        return fail("slot '" + slot.prefix + "' has a joint with an empty name");
      }
      if (!slotLinks.contains(joint.parentLink) || !slotLinks.contains(joint.childLink)) {
        return fail("slot '" + slot.prefix + "' joint '" + joint.name + "' names unknown link");
      }
      joint.name = slot.prefix + joint.name;
      joint.parentLink = slot.prefix + joint.parentLink;
      joint.childLink = slot.prefix + joint.childLink;
      if (!allJoints.insert(joint.name).second) {
        return fail("duplicate prefixed joint '" + joint.name + "'");
      }
      merged.joints.push_back(std::move(joint));
    }
  }
  return merged;
}

bool BuildPinocchioModelFromDescription(
    RobotDescription const& description,
    std::vector<std::string> const& keep,
    pinocchio::Model& reduced,
    std::string& error) {
  if (description.links.empty()) {
    error = "RobotDescription has no links";
    return false;
  }
  std::string const rootName =
      description.rootLink.empty() ? description.links.front().name : description.rootLink;

  std::unordered_map<std::string, LinkDescription const*> linkMap;
  for (LinkDescription const& link : description.links) {
    if (link.name.empty()) {
      error = "RobotDescription has a link with an empty name";
      return false;
    }
    if (!std::isfinite(link.mass) || link.mass < 0.0) {
      error = "Link '" + link.name + "' has invalid (NaN, infinite, or negative) mass";
      return false;
    }
    if (!link.centerOfMass.allFinite() || !link.inertia.allFinite()) {
      error = "Link '" + link.name + "' has non-finite centerOfMass or inertia";
      return false;
    }
    if (!linkMap.emplace(link.name, &link).second) {
      error = "RobotDescription has duplicate link '" + link.name + "'";
      return false;
    }
  }
  if (!linkMap.contains(rootName)) {
    error = "RobotDescription rootLink '" + rootName + "' not found in links";
    return false;
  }

  // Group outgoing joints by parent link for DFS pre-order traversal from rootName.
  // Pinocchio's CRBA/Coriolis algorithms require every joint's subtree to occupy contiguous joint
  // indices, which DFS pre-order guarantees on branched trees (e.g. bimanual arms or multi-finger
  // hands).
  std::unordered_map<std::string, std::vector<JointDescription const*>> childrenOf;
  std::unordered_set<std::string> jointNames;
  for (JointDescription const& joint : description.joints) {
    if (joint.name.empty()) {
      error = "RobotDescription has a joint with an empty name";
      return false;
    }
    if (!jointNames.insert(joint.name).second) {
      error = "RobotDescription has duplicate joint '" + joint.name + "'";
      return false;
    }
    if (!linkMap.contains(joint.parentLink) || !linkMap.contains(joint.childLink)) {
      error = "Joint '" + joint.name + "' references unknown parent or child link";
      return false;
    }
    if (!joint.parentFromJoint.translation().allFinite() ||
        !joint.parentFromJoint.rotation().allFinite()) {
      error = "Joint '" + joint.name + "' has non-finite parentFromJoint transform";
      return false;
    }
    if (std::isnan(joint.velocityLimit) || joint.velocityLimit < 0.0 ||
        std::isnan(joint.effortLimit) || joint.effortLimit < 0.0) {
      error = "Joint '" + joint.name + "' has invalid velocityLimit or effortLimit";
      return false;
    }
    if (joint.manufacturerArmature &&
        (!std::isfinite(*joint.manufacturerArmature) || *joint.manufacturerArmature < 0.0)) {
      error = "Joint '" + joint.name + "' has invalid manufacturerArmature";
      return false;
    }
    childrenOf[joint.parentLink].push_back(&joint);
  }

  pinocchio::Model raw;
  raw.name = description.name;
  raw.gravity = pinocchio::Motion(Eigen::Vector3d(0.0, 0.0, -9.81), Eigen::Vector3d::Zero());

  // Add root link frame and optional inertia attached to universe (joint 0).
  pinocchio::FrameIndex const rootFrameId =
      raw.addBodyFrame(rootName, 0, pinocchio::SE3::Identity(), 0);
  LinkDescription const& rootLink = *linkMap.at(rootName);
  if (rootLink.mass > 0.0) {
    raw.appendBodyToJoint(
        0,
        pinocchio::Inertia(
            rootLink.mass, rootLink.centerOfMass, pinocchio::Symmetric3(rootLink.inertia)),
        pinocchio::SE3::Identity());
  }

  std::unordered_set<std::string_view> const keepSet(keep.begin(), keep.end());

  std::unordered_map<std::string, pinocchio::FrameIndex> linkFrames;
  linkFrames[rootName] = rootFrameId;

  std::vector<std::pair<std::string, JointDescription const*>> stack;
  auto pushChildren = [&](std::string const& parent) {
    auto const it = childrenOf.find(parent);
    if (it == childrenOf.end()) {
      return;
    }
    for (JointDescription const* child : std::ranges::reverse_view(it->second)) {
      stack.emplace_back(parent, child);
    }
  };
  pushChildren(rootName);
  while (!stack.empty()) {
    auto const [current, j] = stack.back();
    stack.pop_back();
    if (linkFrames.contains(j->childLink)) {
      error = "RobotDescription contains a cycle at link '" + j->childLink + "'";
      return false;
    }
    pinocchio::FrameIndex const parentFrameId = linkFrames.at(current);
    pinocchio::Frame const& parentFrame = raw.frames.at(parentFrameId);
    pinocchio::JointIndex const parentJointId = parentFrame.parentJoint;
    pinocchio::SE3 const jointPlacement = parentFrame.placement * j->parentFromJoint;
    LinkDescription const& childLink = *linkMap.at(j->childLink);

    if (j->kind == JointKind::Fixed) {
      pinocchio::FrameIndex const fixedJointFrame = raw.addFrame(
          pinocchio::Frame(
              j->name, parentJointId, parentFrameId, jointPlacement, pinocchio::FIXED_JOINT),
          /*append_inertia=*/false);
      pinocchio::FrameIndex const childBodyFrame = raw.addBodyFrame(
          j->childLink, parentJointId, jointPlacement, static_cast<int>(fixedJointFrame));
      if (childLink.mass > 0.0) {
        raw.appendBodyToJoint(
            parentJointId,
            pinocchio::Inertia(
                childLink.mass, childLink.centerOfMass, pinocchio::Symmetric3(childLink.inertia)),
            jointPlacement);
      }
      linkFrames[j->childLink] = childBodyFrame;
    } else {
      double const axisNorm = j->axis.norm();
      if (!j->axis.allFinite() || axisNorm <= 1e-12) {
        error = "Joint '" + j->name + "' has an invalid zero/non-finite axis";
        return false;
      }
      Eigen::Vector3d const unitAxis = j->axis / axisNorm;
      Eigen::Matrix<double, 1, 1> maxEffort;
      Eigen::Matrix<double, 1, 1> maxVel;
      Eigen::Matrix<double, 1, 1> lowerPos;
      Eigen::Matrix<double, 1, 1> upperPos;
      if (std::isnan(j->effortLimit) || j->effortLimit < 0.0) {
        error = "Joint '" + j->name + "' has invalid negative or NaN effortLimit";
        return false;
      }
      if (std::isnan(j->velocityLimit) || j->velocityLimit <= 0.0) {
        error = "Joint '" + j->name + "' has invalid non-positive or NaN velocityLimit";
        return false;
      }
      maxEffort[0] = j->effortLimit;
      maxVel[0] = j->velocityLimit;
      if (j->kind == JointKind::Continuous) {
        lowerPos[0] = -std::numeric_limits<double>::infinity();
        upperPos[0] = std::numeric_limits<double>::infinity();
      } else {
        bool const isKept = keepSet.contains(j->name);
        if (std::isnan(j->posLower) || std::isnan(j->posUpper) ||
            (isKept && (!std::isfinite(j->posLower) || !std::isfinite(j->posUpper)))) {
          error = "Joint '" + j->name + "' has non-finite position bounds";
          return false;
        }
        if (isKept ? (j->posLower >= j->posUpper) : (j->posLower > j->posUpper)) {
          error = "Joint '" + j->name + "' must have strictly ordered posLower < posUpper";
          return false;
        }
        lowerPos[0] = j->posLower;
        upperPos[0] = j->posUpper;
      }

      pinocchio::JointIndex const jid = AddScalarJoint(
          raw,
          parentJointId,
          j->kind,
          unitAxis,
          jointPlacement,
          j->name,
          maxEffort,
          maxVel,
          lowerPos,
          upperPos);
      pinocchio::FrameIndex const jointFrameId =
          raw.addJointFrame(jid, static_cast<int>(parentFrameId));
      pinocchio::FrameIndex const childBodyFrame = raw.addBodyFrame(
          j->childLink, jid, pinocchio::SE3::Identity(), static_cast<int>(jointFrameId));
      if (childLink.mass > 0.0) {
        raw.appendBodyToJoint(
            jid,
            pinocchio::Inertia(
                childLink.mass, childLink.centerOfMass, pinocchio::Symmetric3(childLink.inertia)),
            pinocchio::SE3::Identity());
      }
      linkFrames[j->childLink] = childBodyFrame;
    }
    pushChildren(j->childLink);
  }

  if (linkFrames.size() != description.links.size()) {
    for (LinkDescription const& link : description.links) {
      if (!linkFrames.contains(link.name)) {
        error = "RobotDescription has unreachable link '" + link.name + "' (not connected to '" +
            rootName + "')";
        return false;
      }
    }
  }

  for (std::string const& name : keep) {
    if (!raw.existJointName(name)) {
      error = "RobotDescription has no joint '" + name + "'";
      return false;
    }
    pinocchio::JointIndex const jid = raw.getJointId(name);
    if (raw.joints.at(jid).nq() != 1 || raw.joints.at(jid).nv() != 1) {
      error = "Joint '" + name + "' must have one position and one velocity coordinate";
      return false;
    }
  }

  std::vector<pinocchio::JointIndex> lock;
  for (pinocchio::JointIndex jid = 1; jid < static_cast<pinocchio::JointIndex>(raw.njoints);
       ++jid) {
    bool const kept = std::ranges::find(keep, raw.names[jid]) != keep.end();
    if (!kept && raw.joints[jid].nq() > 0) {
      lock.push_back(jid);
    }
  }
  try {
    reduced = pinocchio::buildReducedModel(raw, lock, pinocchio::neutral(raw));
  } catch (std::exception const& ex) {
    error = std::string("Model reduction failed: ") + ex.what();
    return false;
  }
  return true;
}

std::string SerializeRobotDescription(RobotDescription const& description) {
  nlohmann::json out;
  out["name"] = description.name;
  if (!description.robotFamily.empty()) {
    out["robotFamily"] = description.robotFamily;
  }
  out["rootLink"] = description.rootLink;
  out["links"] = nlohmann::json::array();
  for (LinkDescription const& l : description.links) {
    auto const m = MatrixToSymmetric6(l.inertia);
    out["links"].push_back({
        {"name", l.name},
        {"mass", l.mass},
        {"centerOfMass", {l.centerOfMass.x(), l.centerOfMass.y(), l.centerOfMass.z()}},
        {"momentOfInertia", {m[0], m[1], m[2], m[3], m[4], m[5]}},
    });
  }
  out["joints"] = nlohmann::json::array();
  for (JointDescription const& j : description.joints) {
    nlohmann::json entry = {
        {"name", j.name},
        {"parentLink", j.parentLink},
        {"childLink", j.childLink},
        {"kind", std::string(JointKindName(j.kind))},
        {"parentFromJoint", SerializeTransformRT(j.parentFromJoint)},
        {"axis", {j.axis.x(), j.axis.y(), j.axis.z()}},
        {"posLower", SerializeMaybeInf(j.posLower)},
        {"posUpper", SerializeMaybeInf(j.posUpper)},
        {"velocityLimit", SerializeMaybeInf(j.velocityLimit)},
        {"effortLimit", SerializeMaybeInf(j.effortLimit)},
    };
    if (j.manufacturerArmature) {
      entry["manufacturerArmature"] = *j.manufacturerArmature;
    }
    out["joints"].push_back(std::move(entry));
  }
  return out.dump(2);
}

std::optional<RobotDescription> ParseRobotDescriptionJson(
    std::string_view json,
    std::string& error) {
  nlohmann::json doc;
  try {
    doc = nlohmann::json::parse(json);
  } catch (std::exception const& ex) {
    error = std::string("RobotDescription JSON parse failed: ") + ex.what();
    return std::nullopt;
  }
  if (!doc.is_object() || !doc.contains("links") || !doc["links"].is_array() ||
      !doc.contains("joints") || !doc["joints"].is_array()) {
    error = "RobotDescription JSON must be an object with 'links' and 'joints' arrays";
    return std::nullopt;
  }
  RobotDescription desc;
  if (doc.contains("name") && doc["name"].is_string()) {
    desc.name = doc["name"].get<std::string>();
  }
  if (doc.contains("robotFamily") && doc["robotFamily"].is_string()) {
    desc.robotFamily = doc["robotFamily"].get<std::string>();
  }
  if (doc.contains("rootLink") && doc["rootLink"].is_string()) {
    desc.rootLink = doc["rootLink"].get<std::string>();
  }
  for (auto const& l : doc["links"]) {
    if (!l.is_object() || !l.contains("name") || !l["name"].is_string()) {
      error = "RobotDescription link must be an object with string 'name'";
      return std::nullopt;
    }
    LinkDescription ld;
    ld.name = l["name"].get<std::string>();
    if (l.contains("mass")) {
      if (!l["mass"].is_number()) {
        error = "Link '" + ld.name + "' mass must be a number";
        return std::nullopt;
      }
      ld.mass = l["mass"].get<double>();
    }
    if (l.contains("centerOfMass")) {
      double vals[3];
      if (!ReadDoubleArray(l["centerOfMass"], 3, vals)) {
        error = "Link '" + ld.name + "' centerOfMass must be a finite 3-element array";
        return std::nullopt;
      }
      ld.centerOfMass = {vals[0], vals[1], vals[2]};
    }
    if (l.contains("momentOfInertia")) {
      double vals[6];
      if (!ReadDoubleArray(l["momentOfInertia"], 6, vals)) {
        error = "Link '" + ld.name + "' momentOfInertia must be a finite 6-element array";
        return std::nullopt;
      }
      ld.inertia = Symmetric6ToMatrix({vals[0], vals[1], vals[2], vals[3], vals[4], vals[5]});
    }
    desc.links.push_back(std::move(ld));
  }
  for (auto const& j : doc["joints"]) {
    if (!j.is_object() || !j.contains("name") || !j["name"].is_string() ||
        !j.contains("parentLink") || !j["parentLink"].is_string() || !j.contains("childLink") ||
        !j["childLink"].is_string() || !j.contains("kind") || !j["kind"].is_string()) {
      error = "RobotDescription joint missing required string fields";
      return std::nullopt;
    }
    JointDescription jd;
    jd.name = j["name"].get<std::string>();
    jd.parentLink = j["parentLink"].get<std::string>();
    jd.childLink = j["childLink"].get<std::string>();
    auto const k = ParseJointKind(j["kind"].get<std::string>());
    if (!k) {
      error = "Unknown joint kind on '" + jd.name + "'";
      return std::nullopt;
    }
    jd.kind = *k;
    if (j.contains("parentFromJoint")) {
      if (!ParseTransformRT(j["parentFromJoint"], jd.parentFromJoint, error)) {
        error = "Joint '" + jd.name + "' parentFromJoint: " + error;
        return std::nullopt;
      }
    }
    if (j.contains("axis")) {
      double vals[3];
      if (!ReadDoubleArray(j["axis"], 3, vals)) {
        error = "Joint '" + jd.name + "' axis must be a finite 3-element array";
        return std::nullopt;
      }
      jd.axis = {vals[0], vals[1], vals[2]};
    }
    if (j.contains("posLower") && !ParseMaybeInf(j["posLower"], jd.posLower)) {
      error = "Joint '" + jd.name + "' has invalid posLower";
      return std::nullopt;
    }
    if (j.contains("posUpper") && !ParseMaybeInf(j["posUpper"], jd.posUpper)) {
      error = "Joint '" + jd.name + "' has invalid posUpper";
      return std::nullopt;
    }
    if (j.contains("velocityLimit") && !ParseMaybeInf(j["velocityLimit"], jd.velocityLimit)) {
      error = "Joint '" + jd.name + "' velocityLimit must be a number or inf";
      return std::nullopt;
    }
    if (j.contains("effortLimit") && !ParseMaybeInf(j["effortLimit"], jd.effortLimit)) {
      error = "Joint '" + jd.name + "' effortLimit must be a number or inf";
      return std::nullopt;
    }
    if (j.contains("manufacturerArmature") && !j["manufacturerArmature"].is_null()) {
      if (!j["manufacturerArmature"].is_number()) {
        error = "Joint '" + jd.name + "' manufacturerArmature must be a number";
        return std::nullopt;
      }
      jd.manufacturerArmature = j["manufacturerArmature"].get<double>();
    }
    desc.joints.push_back(std::move(jd));
  }
  return desc;
}

} // namespace superdex::control
