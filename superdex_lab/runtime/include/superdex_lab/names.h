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

#include <string>
#include <string_view>

/// The names lab files, kinds and the runtime share: the feature grammar's (see FeatureScene) and
/// the action slice settings (see ActionSpec). A feature of an owner (a pose, a joint group, a link
/// set or a component) is "<owner>.<feature>" (FeatureOf).
namespace superdex::lab::names {

// Features of the env.
inline constexpr std::string_view kAction = "action";
inline constexpr std::string_view kActionPrevious = "action.previous";
inline constexpr std::string_view kEpisodeStep = "episode.step";
inline constexpr std::string_view kEpisodeProgress = "episode.progress";
inline constexpr std::string_view kGravityFromBase = "gravity_from_base";
inline constexpr std::string_view kDr = "dr";
/// One DR entry's values, all of them as drawn, are "dr.<entry name>" (dr::NameOf: its key, its
/// `<key>@<target>` name, or a `randomize_field` event's name).
inline constexpr std::string_view kDrEntryPrefix = "dr.";
/// A link set's features are "links:<glob>.<feature>".
inline constexpr std::string_view kLinksPrefix = "links:";

// Poses besides the task objects and the components' pose outputs: each pose input's controller
// has "<controller>.tcp" (the live tool pose) and "<controller>.tcp_target" (its held input).
inline constexpr std::string_view kTcp = "tcp";
inline constexpr std::string_view kTcpTarget = "tcp_target";
inline constexpr std::string_view kTaskRoot = "task_root";
/// The episode's station α (LabConfig::station).
inline constexpr std::string_view kStationAlpha = "station.alpha";
/// The episode's offset of the first robot's mount (LabConfig::basePose): translation (m) and
/// rotation vector (rad), world axes.
inline constexpr std::string_view kBasePoseOffset = "base_pose.offset";

// A pose's features.
inline constexpr std::string_view kTranslationFromBase = "translation_from_base";
inline constexpr std::string_view kRotationFromBaseQuat = "rotation_from_base.quat";
inline constexpr std::string_view kRotationFromBaseQuatUnique = "rotation_from_base.quat_unique";
inline constexpr std::string_view kRotationFromBaseRot6d = "rotation_from_base.rot6d";
inline constexpr std::string_view kLinearVelocityFromBase = "linear_velocity_from_base";
inline constexpr std::string_view kAngularVelocityFromBase = "angular_velocity_from_base";
// A dynamic task object's kinetic energy (see KineticEnergy).
inline constexpr std::string_view kKineticEnergyTranslation = "kinetic_energy.translation";
inline constexpr std::string_view kKineticEnergySpin = "kinetic_energy.spin";
inline constexpr std::string_view kKineticEnergyWobble = "kinetic_energy.wobble";
/// "translation_from_<pose>", "rotation_error_to_<pose>[.rot6d_mjlab]", "yaw_from_<pose>[.sincos]".
inline constexpr std::string_view kTranslationFromPrefix = "translation_from_";
// A pose in another pose's frame: "<pose>.translation_in_<frame>",
// "<pose>.rotation_in_<frame>.quat" or "<pose>.rotation_in_<frame>.rot6d".
inline constexpr std::string_view kTranslationInPrefix = "translation_in_";
inline constexpr std::string_view kRotationInPrefix = "rotation_in_";
inline constexpr std::string_view kRotationErrorToPrefix = "rotation_error_to_";
inline constexpr std::string_view kRot6dMjlabSuffix = ".rot6d_mjlab";
inline constexpr std::string_view kYawFromPrefix = "yaw_from_";
inline constexpr std::string_view kSinCosSuffix = ".sincos";
// A pose's distances: "<pose>.distance_from_<frame>", "<pose>.horizontal_distance_from_<frame>",
// "<pose>.horizontal_offset_from_<frame>" and "<pose>.displacement".
inline constexpr std::string_view kDistanceFromPrefix = "distance_from_";
inline constexpr std::string_view kHorizontalDistanceFromPrefix = "horizontal_distance_from_";
inline constexpr std::string_view kHorizontalOffsetFromPrefix = "horizontal_offset_from_";
inline constexpr std::string_view kDisplacement = "displacement";
// A link set's distances of its links' centers of mass from a pose:
// "links:<glob>.center_of_mass.mean_distance_from_<frame>" and
// "links:<glob>.center_of_mass.centroid_distance_from_<frame>".
inline constexpr std::string_view kCenterOfMassPrefix = "center_of_mass.";
inline constexpr std::string_view kMeanDistanceFromPrefix = "mean_distance_from_";
inline constexpr std::string_view kCentroidDistanceFromPrefix = "centroid_distance_from_";
// A link set's angular momentum about its center of mass, world axes:
// "links:<glob>.angular_momentum".
inline constexpr std::string_view kAngularMomentum = "angular_momentum";
// A link set's signed distances of its links' surfaces from an entity's surface:
// "links:<glob>.surface_distance_to_<entity>".
inline constexpr std::string_view kSurfaceDistanceToPrefix = "surface_distance_to_";

// A joint group's features.
inline constexpr std::string_view kJoints = "joints";
inline constexpr std::string_view kJointsFromInitial = "joints.from_initial";
inline constexpr std::string_view kJointsSoftLimitViolation = "joints.soft_limit_violation";
inline constexpr std::string_view kJointsNormalized = "joints.normalized";
inline constexpr std::string_view kJointsSinCos = "joints.sincos";
inline constexpr std::string_view kJointVelocities = "joint_velocities";
inline constexpr std::string_view kEffort = "effort";
inline constexpr std::string_view kEffortRatio = "effort_ratio";
inline constexpr std::string_view kJointTarget = "target";
inline constexpr std::string_view kTargetErrorNormalized = "target_error.normalized";
inline constexpr std::string_view kTargetOffset = "target_offset";
inline constexpr std::string_view kReferenceOffset = "reference_offset";
inline constexpr std::string_view kClipRatio = "clip_ratio";
inline constexpr std::string_view kEffortVsRating = "effort_vs_rating";
inline constexpr std::string_view kPoseTrackingError = "pose_tracking_error";

// A link set's contact features, "contact.<...>", "contact_force.<...>" and
// "contact_force_from_base.<...>".
inline constexpr std::string_view kContactPrefix = "contact.";
inline constexpr std::string_view kContactForcePrefix = "contact_force.";
inline constexpr std::string_view kContactForceFromBasePrefix = "contact_force_from_base.";

// The recording property that holds an episode's DR values (see TaskEnv::DrValues).
inline constexpr std::string_view kDrValuesProperty = "lab.dr_values";
// The recording property that holds the scene's gravity after an episode's reset, m/s² in world
// axes, as a JSON array [x, y, z] (see StepContext::RestoredGravity).
inline constexpr std::string_view kGravityProperty = "scene.gravity";
// The recording property that holds the robot's encoder offsets after an episode's reset (each
// controller's measurement offsets, RobotControllers::MeasurementOffset), as a JSON object of joint
// name to its DOFs' offsets, rad or m, every joint with DOFs, zeros included (see
// TaskEnv::EncoderOffsetsJson): a restore shifts the recorded joint targets by this episode's
// offsets less these.
inline constexpr std::string_view kEncoderOffsetsProperty = "robot.encoder_offsets";

// Action slice settings (see ActionSpec).
inline constexpr std::string_view kDeltaFromTarget = "target";
inline constexpr std::string_view kDeltaFromMeasured = "measured";
inline constexpr std::string_view kDeltaFromFilter = "filter";
inline constexpr std::string_view kDeltaFromStop = "stop";
inline constexpr std::string_view kOffsetInitial = "initial";
inline constexpr std::string_view kOffsetZero = "zero";
inline constexpr std::string_view kOffsetMidRange = "mid_range";
inline constexpr std::string_view kJointTargetClampNone = "none";
inline constexpr std::string_view kJointTargetClampLimits = "limits";
inline constexpr std::string_view kJointTargetClampSoftLimits = "soft_limits";
inline constexpr std::string_view kBaseFrame = "base";
inline constexpr std::string_view kWorldFrame = "world";
inline constexpr std::string_view kCommandVelocity = "velocity";
inline constexpr std::string_view kCommandEffort = "effort";
inline constexpr std::string_view kClosureBinary = "binary";
inline constexpr std::string_view kClosureSigned = "signed";

// Action filter and physics settings (see ActionFilterSpec and LabConfig::integrationMethod).
inline constexpr std::string_view kDiffIkSpecSolver = "spec";
inline constexpr std::string_view kDiffIkMjlabSolver = "mjlab";
inline constexpr std::string_view kBackwardEuler = "backward_euler";
inline constexpr std::string_view kBdf2 = "bdf2";
// The range joints.normalized maps to [-1, 1] (see FeatureSpec::normalizedLimits).
inline constexpr std::string_view kSoftLimits = "soft";
inline constexpr std::string_view kHardLimits = "hard";
// When a lab checks its task's criteria (see LabConfig::taskCriteriaAt).
inline constexpr std::string_view kTaskCriteriaAtSubstep = "substep";
inline constexpr std::string_view kTaskCriteriaAtDecision = "decision";
// What an arm's failed update does to the episode (see LabConfig::faultPolicy).
inline constexpr std::string_view kFaultHoldPosition = "hold_position";
inline constexpr std::string_view kFaultEndEpisode = "end_episode";
// The base physics profiles (see LabConfig::basePhysicsProfile).
inline constexpr std::string_view kSuperDex202612 = "superdex_2026_12";
inline constexpr std::string_view kSuperDexPre202612 = "superdex_pre_2026_12";
// The physics profiles a lab may name (see LabConfig::physicsProfile).
inline constexpr std::string_view kMochiRecommended202611 = "mochi_recommended_2026_11";
// When records and terminations read the components' Sense outputs (see LabConfig::senseTiming).
inline constexpr std::string_view kSenseTimingPrevious = "previous";
inline constexpr std::string_view kSenseTimingLive = "live";

/// "<owner>.<feature>".
[[nodiscard]] inline std::string FeatureOf(std::string_view owner, std::string_view feature) {
  std::string name{owner};
  name += '.';
  name += feature;
  return name;
}

/// "<pose>.translation_from_<frame>": pose `pose`'s translation from pose `frame`.
[[nodiscard]] inline std::string TranslationFrom(std::string_view pose, std::string_view frame) {
  return FeatureOf(pose, std::string{kTranslationFromPrefix} + std::string{frame});
}

} // namespace superdex::lab::names
