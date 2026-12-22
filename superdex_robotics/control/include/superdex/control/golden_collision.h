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

#include <superdex/control/collision_geometry.h>
#include <superdex/control/robot_description.h>

#include <array>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace superdex::control {

/* @brief One link-local collision primitive (sphere or capsule) in a golden bot collision set. */
struct GoldenCollisionPrimitive {
  std::string name;
  std::string link;
  /* Semantic group: "fixed" | "arm" | "palm" | "finger" | "mount" | "scene" | "stand" | "dynamic".
   */
  std::string group;
  /* Primitive shape: "sphere" | "capsule". */
  std::string shape;
  /* Capsule endpoints [m] in link frame; for "sphere", p0 == p1 == center. */
  Eigen::Vector3d p0 = Eigen::Vector3d::Zero();
  Eigen::Vector3d p1 = Eigen::Vector3d::Zero();
  double radius = 0.0; /* [m], positive */

  bool operator==(GoldenCollisionPrimitive const&) const = default;
};

/* @brief Per-link shape and render mesh transforms recorded at fit time for staleness checks
 * (scale [x,y,z], unit quaternion [x,y,z,w], translation [x,y,z]). */
struct LinkTransformRecord {
  Eigen::Vector3d shapeScale = Eigen::Vector3d::Ones();
  Eigen::Vector4d shapeRotation = Eigen::Vector4d(0.0, 0.0, 0.0, 1.0);
  Eigen::Vector3d shapeTranslation = Eigen::Vector3d::Zero();
  Eigen::Vector3d renderModelScale = Eigen::Vector3d::Ones();
  Eigen::Vector4d renderModelRotation = Eigen::Vector4d(0.0, 0.0, 0.0, 1.0);
  Eigen::Vector3d renderModelTranslation = Eigen::Vector3d::Zero();

  bool operator==(LinkTransformRecord const&) const = default;
};

/* @brief Provenance linking compiled primitives back to their source golden bot meshes and link
 * transforms. */
struct GoldenCollisionProvenance {
  std::string generatorVersion;
  std::string goldenBot;
  std::string goldenBotHash;
  /* Link name -> mesh hash (e.g. "xxh3_64:<hex>" or raw hex). */
  std::map<std::string, std::string> sourceMeshHash;
  /* Optional link name -> shape/render mesh transforms applied by the fitter. */
  std::map<std::string, LinkTransformRecord> linkTransforms;

  bool operator==(GoldenCollisionProvenance const&) const = default;
};

/* @brief Fixed-joint child link whose collision geometry was baked into its ancestor link frame. */
struct MergedCollisionLink {
  std::string parent;
  pinocchio::SE3 parentFromChild = pinocchio::SE3::Identity();

  bool operator==(MergedCollisionLink const&) const = default;
};

/* @brief Layer-1 golden controller collision document (*.golden_collision.json). */
struct GoldenCollisionSet {
  std::string schemaVersion = "golden_collision/1";
  std::string goldenBot;
  /* Opaque offline fitter recipe JSON (e.g. method, linkOverrides, exclusionReasons). */
  std::string recipeJson;
  GoldenCollisionProvenance provenance;
  std::vector<GoldenCollisionPrimitive> bodies;
  /* Intra-bot self-exclusion mode: "pairs" (default) or "all" (skip all intra-bot pairs). */
  std::string selfExclusionMode = "pairs";
  /* Canonical symmetric link-pair self-exclusions. */
  std::vector<std::array<std::string, 2>> selfExclusions;
  /* Sub-bot link groups whose intra-group pairs are excluded (populated when merging a sub-bot
   * with selfExclusionMode == "all"). */
  std::vector<std::vector<std::string>> selfExcludedGroups;
  /* Optional fixed-joint links merged into ancestor collision bodies: child link -> parent + pose.
   */
  std::map<std::string, MergedCollisionLink> mergedLinks;
  /* Optional links intentionally omitted from collision fitting: link name -> non-empty reason. */
  std::map<std::string, std::string> omittedLinks;

  bool operator==(GoldenCollisionSet const&) const = default;
};

/* @brief Layer-2 static station collider authored in station world coordinates. */
struct SceneCollisionBody {
  std::string name;
  std::string group = "scene";
  /* Primitive shape: "box" | "sphere" | "capsule". */
  std::string shape;
  /* Station world pose for "box" (center + orientation) or "sphere" center. */
  pinocchio::SE3 pose = pinocchio::SE3::Identity();
  Eigen::Vector3d halfExtents = Eigen::Vector3d::Zero(); /* [m], positive for "box" */
  /* Capsule endpoints or sphere center [m] in station world coordinates. */
  Eigen::Vector3d p0 = Eigen::Vector3d::Zero();
  Eigen::Vector3d p1 = Eigen::Vector3d::Zero();
  double radius = 0.0; /* [m], positive for "sphere" | "capsule" */
};

/* @brief Collection of static station world colliders from a golden scene. */
struct SceneCollisionSet {
  std::vector<SceneCollisionBody> bodies;
};

/* @brief Pre-declared "world" collider slot updated at runtime via SetCollisionBodyPose. */
struct DynamicObstacleSlot {
  std::string name;
  /* Primitive shape: "sphere" | "capsule" | "box". */
  std::string shape;
  std::string group = "dynamic";
  double radius = 0.0; /* [m], positive for "sphere" | "capsule" */
  double length = 0.0; /* [m], positive for "capsule" */
  Eigen::Vector3d halfExtents = Eigen::Vector3d::Zero(); /* [m], positive for "box" */

  bool operator==(DynamicObstacleSlot const&) const = default;
};

/* @brief Layer-3 declarative collision pair policy replacing hardcoded pair allow-lists. */
struct CollisionPolicy {
  /* Subset of {"self", "cross_arm", "scene"}; "cross_arm" requires multi-slot composition. */
  std::vector<std::string> include;
  /* "auto" | "true" | "false"; "auto" includes finger bodies iff live passive hand DOFs exist. */
  std::string includeFingers = "auto";
  /* Group/link-glob pair exclusions, e.g. ["arm:Link1_*,Link2_*", "stand"]. */
  std::vector<std::array<std::string, 2>> excludeGroupPairs;
  std::vector<DynamicObstacleSlot> dynamicObstacles;
  bool rowPerLinkPair = true;
  bool cullByLinkSpheres = true;

  bool operator==(CollisionPolicy const&) const = default;
};

/* @brief Strictly parses a *.golden_collision.json document, rejecting unknown keys, invalid
 * shapes/groups, non-finite numbers, non-positive radii, and conflicting top-level vs recipe
 * selfExclusionMode/selfExclusions. Keeps recipe as opaque JSON while extracting selfExclusions
 * and selfExclusionMode. */
[[nodiscard]] std::optional<GoldenCollisionSet> ParseGoldenCollisionJson(
    std::string_view json,
    std::string& error);

/* @brief Strictly parses a CollisionPolicy JSON document (flat or {"collisionPolicy",
 * "dynamicObstacles"} wrapper), rejecting unknown keys and invalid selectors/dimensions. */
[[nodiscard]] std::optional<CollisionPolicy> ParseCollisionPolicyJson(
    std::string_view json,
    std::string& error);

/* @brief Strictly parses a SceneCollisionSet JSON array, rejecting unknown keys and invalid
 * poses/extents. */
[[nodiscard]] std::optional<SceneCollisionSet> ParseSceneCollisionJson(
    std::string_view json,
    std::string& error);

/* @brief Merges an attached sub-bot's GoldenCollisionSet (e.g. hand) onto a base set (e.g. arm).
 * Prefixes every attached body name, link, selfExclusion link, selfExcludedGroups link,
 * sourceMeshHash key, and linkTransforms key with prefix; preserves both sub-bots' exclusions and
 * converts any selfExclusionMode == "all" sub-bot into a selfExcludedGroups entry so cross-subbot
 * pairs stay active. Rigidly connected boundary pairs are omitted geometrically during
 * ComposeCollisionGeometry. Sets error and returns an empty set on failure. */
[[nodiscard]] GoldenCollisionSet MergeComboGoldenCollisions(
    GoldenCollisionSet const& base,
    GoldenCollisionSet const& attached,
    std::string_view prefix,
    std::string& error);

/* @brief One slot's golden collision input for multi-slot ComposeCollisionGeometry. */
struct SlotCollisionInput {
  std::string slotName; /* e.g. "left", "right" */
  std::string framePrefix; /* e.g. "left_real_", "right_real_" */
  GoldenCollisionSet const* collision = nullptr;
  bool hasPassiveFingers = false;
};

/* @brief Lowers golden bot, station scene, and declarative policy directly into the existing
 * superdex::control::CollisionGeometry consumed by DiffIk, JerkDiffIk, and JointQp. When
 * activeJointNames is non-empty, only non-Fixed joints in activeJointNames separate kinematic
 * groups (Fixed, passive, and uncommanded joints collapse into their parent's group); when empty,
 * every non-Fixed joint separates groups. Skips same-group robot pairs (zero active joints on
 * their relative chain), skips root/static-group robot bodies against world/scene bodies, skips
 * selfExclusionMode=="all" / selfExcludedGroups intra-group pairs, refuses "cross_arm"
 * (single-slot only), and enforces upfront solver invariants (validating activeJointNames against
 * robot.joints and checking only active joints for JointQp). */
[[nodiscard]] std::optional<CollisionGeometry> ComposeCollisionGeometry(
    RobotDescription const& robot,
    GoldenCollisionSet const& botCollisions,
    SceneCollisionSet const& sceneCollision,
    pinocchio::SE3 const& worldFromRoot,
    CollisionPolicy const& policy,
    bool hostStreamsPassiveHandDofs,
    bool forJointQp,
    std::string& error,
    std::vector<std::string> const& activeJointNames = {});

/* @brief Multi-slot overload for a world-rooted merged RobotDescription (e.g. from
 * MergeMultiSlotRobotDescriptions). Accepts "self", "cross_arm", and "scene" in policy.include,
 * maps each slot's bodies onto slot.framePrefix + link (body name slot.framePrefix + name), keeps
 * scene bodies in "world" frame with identity transform, applies the same activeJointNames
 * kinematic-group collapsing (skipping passive-only, uncommanded-only, and static/uncommanded-vs-
 * scene pairs while keeping cross-arm pairs that cross active joints), preserves per-slot
 * self-exclusions and passive-finger gating, and enforces the same upfront solver invariants. */
[[nodiscard]] std::optional<CollisionGeometry> ComposeCollisionGeometry(
    RobotDescription const& mergedWorldRobot,
    std::vector<SlotCollisionInput> const& slots,
    SceneCollisionSet const* scene,
    CollisionPolicy const& policy,
    std::string& error,
    bool forJointQp = false,
    std::vector<std::string> const& activeJointNames = {});

} // namespace superdex::control
