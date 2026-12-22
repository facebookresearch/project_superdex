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

#pragma once

#include <superdex/control/detail/pinocchio_warnings.h>
#include <superdex/control/robot_types.h>

SUPERDEX_CONTROL_PINOCCHIO_INCLUDES_BEGIN
#include <pinocchio/multibody/model.hpp>
#include <pinocchio/spatial/se3.hpp>
SUPERDEX_CONTROL_PINOCCHIO_INCLUDES_END

#include <Eigen/Core>

#include <array>
#include <cstdint>
#include <limits>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace superdex::control {

/* @brief Kinematic joint type in a Mochi-free RobotDescription. */
enum class JointKind : uint8_t {
  Fixed,
  Revolute,
  Continuous,
  Prismatic,
};

/* @brief Rigid-body inertial description of one link (zero friction or contact fields). */
struct LinkDescription {
  std::string name;
  /* Mass [kg]; 0 marks a massless frame/mount link. */
  double mass = 0.0;
  /* Center of mass in the link frame [m]. */
  Eigen::Vector3d centerOfMass = Eigen::Vector3d::Zero();
  /* 3x3 symmetric inertia tensor about the CoM in link-frame axes [kg m^2]. */
  Eigen::Matrix3d inertia = Eigen::Matrix3d::Zero();
};

/* @brief One kinematic joint connecting parentLink to childLink. */
struct JointDescription {
  std::string name;
  std::string parentLink;
  std::string childLink;
  JointKind kind = JointKind::Fixed;
  /* Transform from joint/child-link frame into parent-link frame. */
  pinocchio::SE3 parentFromJoint = pinocchio::SE3::Identity();
  /* Joint axis expressed in the joint/child-link frame (normalized on build). */
  Eigen::Vector3d axis = Eigen::Vector3d::UnitZ();
  /* Mechanical position bounds [rad or m]; +/-inf means unbounded/unset. */
  double posLower = -std::numeric_limits<double>::infinity();
  double posUpper = std::numeric_limits<double>::infinity();
  /* Mechanical velocity limit [rad/s or m/s]; +inf means unbounded/unset. Must be > 0. */
  double velocityLimit = std::numeric_limits<double>::infinity();
  /* Hardware rated effort limit [Nm or N]; +inf means unbounded/unset, 0 means non-actuated. */
  double effortLimit = std::numeric_limits<double>::infinity();
  /* Optional datasheet rotor reflected inertia N^2 * I_rotor [kg m^2]; upper-bound validator ONLY.
   */
  std::optional<double> manufacturerArmature;
};

/* @brief Mochi-free, friction-free kinematic and inertial tree shared by sim and real robots. */
struct RobotDescription {
  std::string name;
  // Stable owning arm family provenance (e.g. "fr3_v2", "tianji_m6"), distinct from combo/instance
  // display names; used to bind pinned controller calibration artifacts to the intended robot.
  std::string robotFamily;
  std::string rootLink;
  std::vector<LinkDescription> links;
  std::vector<JointDescription> joints;
};

/* @brief Explicit frozen closed-loop inertial calibration (e.g. Tianji/Franka apparent armature).
 * Mode is required: "vetted_calibration" or "zero". */
struct ControllerInertialCalibration {
  std::string mode;
  std::map<std::string, double> apparentArmature;
  std::string source;
  // Independently pinned, versioned calibration artifact path and immutable xxh3_64 content digest
  // required for missing-OEM joints under mode == "vetted_calibration". Never bypasses OEM
  // manufacturerArmature when present on RobotDescription.
  std::string authorityArtifact;
  std::string authorityHash;
  std::string authorityVersion;
};

/* @brief Linear coupled joint limit |q_second| <= intercept - slope * |q_first| carried on a
 * RobotModel (matches DiffIkJointCoupling field-for-field without cyclic header dependencies). */
struct JointCoupling {
  int first = -1;
  int second = -1;
  double intercept = 0.0;
  double slope = 0.0;
  double margin = 0.0;
  double influence = 0.1;
  double maxApproachSpeed = 1.0;

  bool operator==(JointCoupling const&) const = default;
};

/* @brief One slot's RobotDescription and world-frame base mount pose for multi-slot merging. */
struct SlotRobotDescriptionInput {
  std::string prefix; /* e.g. "left_real_" or "right_real_" */
  RobotDescription description;
  pinocchio::SE3 worldFromRoot = pinocchio::SE3::Identity();
};

/* @brief Merges one or more slot RobotDescriptions into a single world-rooted RobotDescription
 * ("bimanual_station", massless root link "world"), prefixing every link and joint name with each
 * slot's prefix and mounting each slot's root link to "world" via a Fixed joint named
 * "<prefix>world_mount" with parentFromJoint = worldFromRoot. */
[[nodiscard]] std::optional<RobotDescription> MergeMultiSlotRobotDescriptions(
    std::vector<SlotRobotDescriptionInput> const& slots,
    std::string& error);

/* @brief Builds a reduced Pinocchio model directly from a RobotDescription (zero XML parsing).
 * Locks every movable joint not listed in keep at zero, matching BuildReducedModel(urdf, ...). */
[[nodiscard]] bool BuildPinocchioModelFromDescription(
    RobotDescription const& description,
    std::vector<std::string> const& keep,
    pinocchio::Model& reduced,
    std::string& error);

/* @brief Serializes a RobotDescription as self-contained JSON (for controller_bundle archives). */
[[nodiscard]] std::string SerializeRobotDescription(RobotDescription const& description);

/* @brief Parses JSON written by SerializeRobotDescription. */
[[nodiscard]] std::optional<RobotDescription> ParseRobotDescriptionJson(
    std::string_view json,
    std::string& error);

} // namespace superdex::control
