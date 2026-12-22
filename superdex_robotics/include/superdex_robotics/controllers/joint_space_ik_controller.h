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

#include <superdex_physics.h>

#include <mochi_core/utils/dynamic_array.h>
#include <mochi_core/utils/dynamic_string.h>
#include <mochi_core/utils/reflection.h>
#include <mochi_core/utils/span.h>
#include <mochi_core/utils/transform_rt.h>

#include <cstdint>
#include <limits>
#include <memory>
#include <string_view>

namespace superdex::control {
struct CollisionGeometry;
struct RobotDescription;
} // namespace superdex::control

namespace superdex::robotics {

/* @brief Parameters for JointSpaceIkController.
 *
 * Its behavior comes from specPath: a superdex::control spec with a jsc section in setpoint mode
 * and an ik section (superdex::control::JointSpaceIkConfig documents the IK settings and the
 * evidence for them). When the IK keeps bodies apart, the spec's collision_geometry, relative to
 * the spec, gives them. These fields bind it to a host. */
struct JointSpaceIkControllerParams {
  /* URDF with every controlled and passive joint under one root, e.g. two arms and their hands. */
  DynamicString modelPath;
  /* Joints the controller commands, in the order of observations and efforts. */
  DynamicArray<DynamicString> controlledJoints;
  /* Joints entered at their measured state but not commanded (e.g. the hands). */
  DynamicArray<DynamicString> passiveJoints;
  /* One IK task per frame; targets come in this order. */
  DynamicArray<DynamicString> taskFrames;
  DynamicString specPath;
  /* Optional JSON merge patch applied to the spec. */
  DynamicString specOverrides;
  /* Gravity the controller commands: "full" (default) or "none". */
  DynamicString gravityCompensation = DynamicString("full");
  /* Gravity acceleration in the world frame [m/s^2]. */
  Real3 worldGravity = {0_r, 0_r, -9.81_r};
  /* Control step [s]: how far each ComputeOutput advances the controller clock. At most one IK
   * solve period. */
  real controlDt = 0.001_r;
  /* "return_error" (default), "hold_position" or "brake" (see control::FaultPolicy). */
  DynamicString faultPolicy = DynamicString("return_error");

  static MOCHI_API JointSpaceIkControllerParams
  LoadFromFile(std::string_view path, superdex::Error& error);
  MOCHI_API void SaveToFile(std::string_view path, superdex::Error& error) const;

  MOCHI_STRUCT_BEGIN(superdex::robotics::JointSpaceIkControllerParams)
  MOCHI_FIELD(modelPath)
  MOCHI_FIELD(controlledJoints)
  MOCHI_FIELD(passiveJoints)
  MOCHI_FIELD(taskFrames)
  MOCHI_FIELD(specPath)
  MOCHI_FIELD(specOverrides)
  MOCHI_FIELD(gravityCompensation)
  MOCHI_FIELD(worldGravity) MOCHI_ATTRIBUTE(Units("m/s^2"));
  MOCHI_FIELD(controlDt) MOCHI_ATTRIBUTE(Units("s"));
  MOCHI_FIELD(faultPolicy)
  MOCHI_STRUCT_END()
};

/* @brief The last IK solve's outcome; see superdex::control::DiffIkDiagnostics. */
struct JointSpaceIkDiagnostics {
  uint64_t solves = 0;
  int iterations = 0;
  /* Largest task error at the commanded configuration [m], [rad]. */
  real maxPositionError = 0_r;
  real maxOrientationError = 0_r;
  /* |q_d - q| [rad]. */
  real commandDeviation = 0_r;
  /* A joint velocity or position bound was active. */
  bool jointBoundActive = false;
  /* Smallest singular value over the tasks, when the spec's ik.singularity.threshold is positive.
   */
  real minSingularValue = std::numeric_limits<real>::max();
  /* Smallest gap over the collision pairs [m], below the safety distance when marginViolated. */
  real minCollisionDistance = std::numeric_limits<real>::max();
  bool collisionMarginViolated = false;
  /* Collision rows in use, and pairs within the influence distance left without one. */
  int activePairs = 0;
  int pairsDropped = 0;
  /* The factor in (0, 1] the velocity was scaled toward zero by to meet the collision rows. */
  real collisionScale = 1_r;
  /* Pairs left without a row although already closer than the safety distance. */
  int droppedBelowSafety = 0;
  /* Largest distance between any collision body at the commanded and at the measured configuration
   * [m], and whether it exceeds the safety distance. */
  real trackingError = 0_r;
  bool trackingExceedsSafety = false;
  /* Wall time of the last solve's collision work and of its QP [s]. */
  real collisionSeconds = 0_r;
  real qpSeconds = 0_r;
};

/* @brief Measured state, in the order of JointSpaceIkControllerParams' joint lists. */
struct JointSpaceIkControllerObsv {
  DynamicArray<real> positions;
  DynamicArray<real> velocities;
  DynamicArray<real> passivePositions;
  DynamicArray<real> passiveVelocities;
  /* Pose of the model root in the world, for the direction of gravity. */
  TransformRT worldFromRoot = TransformRT::Identity();
};

/* @brief Differential IK streaming into the shared joint-space controller, over one robot model.
 *
 * Every task frame follows its target pose through superdex::control::DiffIk, whose joint
 * reference drives superdex::control::JointSpaceController. Both use the same RobotModel, so a
 * model with several arms (and their hands as passive joints) is one plant: one IK problem and one
 * controller for all of them. It is not tied to a Mochi actor: the host maps state from and efforts
 * to however many actors carry the joints. */
class MOCHI_API JointSpaceIkController {
 public:
  JointSpaceIkController();
  ~JointSpaceIkController();
  JointSpaceIkController(JointSpaceIkController const&) = delete;
  JointSpaceIkController& operator=(JointSpaceIkController const&) = delete;
  JointSpaceIkController(JointSpaceIkController&&) noexcept;
  JointSpaceIkController& operator=(JointSpaceIkController&&) noexcept;

  [[nodiscard]] JointSpaceIkControllerParams GetParams() const;

  /* @brief Efforts for the controlled joints, and advances the controller clock by controlDt.
   * targets holds one task-frame pose per task, in the model root frame. A controller or IK failure
   * is not an error: the efforts are then the fault-policy command and DidLastUpdateFail reports
   * it. */
  Span<real const> ComputeOutput(
      JointSpaceIkControllerObsv const& obsv,
      DynamicArray<TransformRT> const& targets,
      superdex::Error& error);

  /* @brief Restart from the next observed state: q_d jumps to it and the fault latch clears. That
   * update ignores its targets, so every task holds its current pose (read it with GetIkTaskPose);
   * targets apply from the update after. */
  void Reset();
  void SetControlDt(real dt, superdex::Error& error);

  /* @brief superdex::control::Status integers of the last update; 0 is Ok. */
  [[nodiscard]] int GetLastStatus() const;
  [[nodiscard]] int GetLastIkStatus() const;
  [[nodiscard]] bool DidLastUpdateFail() const;
  /* @brief Joint reference of the last update, in controlled-joint order. */
  [[nodiscard]] Span<real const> GetLastReferencePositions() const;
  /* @brief Task frame pose at the IK's commanded configuration, in the model root frame. */
  [[nodiscard]] TransformRT GetIkTaskPose(int task) const;
  [[nodiscard]] JointSpaceIkDiagnostics GetIkDiagnostics() const;
  /* @brief The collision rows of the last IK solve, 10 values each: pair index (in the geometry's
   * pair order), gap [m], witness points on the first and second body (model root frame) [m],
   * the bound on a'v [m/s], and the slack a'v - bound [m/s] of the solve's velocity (zero when the
   * row binds). */
  [[nodiscard]] Span<real const> GetIkCollisionRows() const;
  [[nodiscard]] uint64_t GetEffortClampedTicks() const;
  [[nodiscard]] double GetLastComputeSeconds() const;
  /* @brief The joint-space controller's setup as self-contained JSON (see
   * superdex::control::SerializeControllerSetup). */
  [[nodiscard]] DynamicString GetSetupJson() const;

 private:
  friend MOCHI_API JointSpaceIkController
  CreateJointSpaceIkController(JointSpaceIkControllerParams const& params, superdex::Error& error);
#ifndef SUPERDEX_ROBOTICS_WITHOUT_CONTROL
  friend MOCHI_API JointSpaceIkController CreateJointSpaceIkControllerWithModel(
      JointSpaceIkControllerParams const& params,
      superdex::control::RobotDescription const& description,
      superdex::control::CollisionGeometry const* collisionGeometry,
      superdex::Error& error);
#endif

  struct Impl;
  std::unique_ptr<Impl> _impl;
};

/* @brief Builds the robot model, the joint-space controller, and the differential IK from params.
 * Returns an empty controller and sets error when any of them is rejected. */
MOCHI_API JointSpaceIkController
CreateJointSpaceIkController(JointSpaceIkControllerParams const& params, superdex::Error& error);

#ifndef SUPERDEX_ROBOTICS_WITHOUT_CONTROL
/* @brief Builds the controller directly from an in-memory RobotDescription and optional composed
 * CollisionGeometry (no URDF file I/O). Refuses conflicting spec collision_geometry when
 * collisionGeometry is provided. */
MOCHI_API JointSpaceIkController CreateJointSpaceIkControllerWithModel(
    JointSpaceIkControllerParams const& params,
    superdex::control::RobotDescription const& description,
    superdex::control::CollisionGeometry const* collisionGeometry,
    superdex::Error& error);
#endif

} // namespace superdex::robotics
