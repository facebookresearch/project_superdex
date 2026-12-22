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

#include <superdex_lab/controllers/lab_shared_ik_arm.h>

#include <superdex_robotics/controllers/joint_space_ik_controller.h>

#include <mochi_core/utils/dynamic_array.h>
#include <mochi_core/utils/error.h>
#include <mochi_core/utils/span.h>
#include <mochi_core/utils/transform_rt.h>

#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace mochi {
class Actor;
} // namespace mochi

namespace superdex::control {
struct CollisionGeometry;
struct RobotDescription;
class RobotModel;
} // namespace superdex::control

namespace superdex::lab {

class RobotControllers;

/// One arm of a SharedArmIk, as the lab binds it.
struct SharedArmIkArm {
  /// The arm's LAB_SHARED_IK_ARM and its robot's articulation.
  LabSharedIkArm* controller = nullptr;
  mochi::Actor* robot = nullptr;
  /// The link of its TCP (the IK task's frame) and the TCP in that link's frame.
  mochi::Actor* tcpLink = nullptr;
  mochi::TransformRT linkFromTcp = mochi::TransformRT::Identity();
  /// The robot's DOFs the model's controlled joints are, in the controller's DOF order, and the
  /// DOFs of the model's passive joints of this robot.
  std::vector<int> controlledDofs;
  std::vector<int> passiveDofs;
  /// The robot's controllers, whose measurement offsets its joints are read with (see
  /// RobotControllers::MeasurementOffset); none reads the true positions.
  RobotControllers const* controllers = nullptr;
  /// For composed slots, the scene's nominal world-from-root placement (`parentFromBot`); nullopt
  /// on legacy concrete scenes (which use the live actor root transform).
  std::optional<mochi::TransformRT> nominalWorldFromRoot;
};

/// The lab's shared IK (LabConfig::sharedIk): one superdex::robotics::JointSpaceIkController over a
/// model of several robots, whose arms are LAB_SHARED_IK_ARMs. Each physics step, Step reads every
/// robot's joints, takes each arm's pose input (its TCP pose in its robot's root frame) to the
/// model root frame (the world), solves once and hands each arm its efforts, which the arms' robots
/// then apply when they step their controllers. It reads each joint as its encoder does, the true
/// position plus the measurement offset of the robot's controller that drives it, so the model's
/// kinematics, dynamics and gravity are all at that reading.
class SharedArmIk final : public LabSharedIkArm::Host {
 public:
  /// Builds the controller from `params` (its model's root is the world; its controlled joints
  /// are the arms' controlledDofs in arm order, and its passive joints their passiveDofs) and binds
  /// the arms. When `description` is non-null, builds directly from the structured RobotDescription
  /// and optional composed `collisionGeometry` with zero URDF I/O. Null with `error` set when the
  /// controller rejects its params or an arm is unbound.
  [[nodiscard]] static std::unique_ptr<SharedArmIk> Create(
      robotics::JointSpaceIkControllerParams const& params,
      std::vector<SharedArmIkArm> arms,
      std::string& error,
      control::RobotDescription const* description = nullptr,
      control::CollisionGeometry const* collisionGeometry = nullptr);
  ~SharedArmIk() override;
  SharedArmIk(SharedArmIk const&) = delete;
  SharedArmIk& operator=(SharedArmIk const&) = delete;
  SharedArmIk(SharedArmIk&&) = delete;
  SharedArmIk& operator=(SharedArmIk&&) = delete;

  /// Solves for the coming physics step: `poses[a]` is arm a's pose input (7 values, its rotation
  /// normalized here). Sets every arm's efforts and fault.
  void Step(mochi::Span<mochi::Span<mochi::real const> const> poses, mochi::Error& error);

  /// Arm `arm`'s tool pose as its encoders read it: with every joint of the arm read with a zero
  /// offset, the simulator's; otherwise the model's forward kinematics at the reading, as the
  /// robot reports it.
  void CurrentPose(int arm, mochi::Span<mochi::real> pose, mochi::Error& error) override;
  void RequestReset() override;

  [[nodiscard]] int Arms() const;
  [[nodiscard]] robotics::JointSpaceIkController const& Controller() const;
  [[nodiscard]] control::RobotModel const* Model() const;

 private:
  SharedArmIk();
  struct Kinematics;

  robotics::JointSpaceIkController _controller;
  std::vector<SharedArmIkArm> _arms;
  robotics::JointSpaceIkControllerObsv _obsv;
  mochi::DynamicArray<mochi::TransformRT> _targets;
  std::vector<std::vector<mochi::real>> _positions;
  std::vector<std::vector<mochi::real>> _velocities;
  bool _resetRequested = true;
  std::unique_ptr<Kinematics> _kinematics;
};

} // namespace superdex::lab
