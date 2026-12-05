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

#include <superdex_robotics/controllers/controller_base.h>

#include <mochi_core/utils/dynamic_array.h>
#include <mochi_core/utils/dynamic_string.h>
#include <mochi_core/utils/error.h>
#include <mochi_core/utils/reflection.h>
#include <mochi_core/utils/span.h>

#include <string_view>
#include <vector>

namespace superdex::lab {

/// LAB_SHARED_IK_ARM's scene-entry init args; an unknown key is an error.
struct LabSharedIkArmInitArgs {
  /// The arm joints whose DOFs it drives.
  mochi::DynamicArray<mochi::DynamicString> joints;

  MOCHI_STRUCT_BEGIN(superdex::lab::LabSharedIkArmInitArgs)
  MOCHI_FIELD(joints)
  MOCHI_STRUCT_END()
};

/// LAB_SHARED_IK_ARM: one arm of a controller that drives several robots' arms as one plant (the
/// lab's shared IK, one JointSpaceIkController over every arm). Its input is the arm's tool pose in
/// the robot's root frame (Pose); its host reads the inputs of every arm it drives, solves once per
/// physics step and hands each arm its efforts (SetEfforts) before the robots step their
/// controllers. Without a host it drives nothing and refuses to step.
class LabSharedIkArm final : public robotics::ControllerBase {
 public:
  /// What the lab's shared IK gives each of its arms.
  class Host {
   public:
    virtual ~Host() = default;
    /// Arm `arm`'s live tool pose in its robot's root frame: x, y, z, then qx, qy, qz, qw.
    virtual void CurrentPose(int arm, mochi::Span<mochi::real> pose, mochi::Error& error) = 0;
    /// Restarts the shared controller from the next observed state (any arm's Reset asks).
    virtual void RequestReset() = 0;
  };

  static constexpr std::string_view TypeName() {
    return "LAB_SHARED_IK_ARM";
  }

  /// RoboticsContext::RegisterController's constructor.
  LabSharedIkArm(robotics::BotPrefab const* prefab, mochi::Actor* robot, mochi::Error& error);

  [[nodiscard]] std::string_view GetTypeName() const override;
  /// LabSharedIkArmInitArgs; it takes no params.
  void ConfigureFromSceneEntry(
      std::string_view paramArgs,
      std::string_view initArgs,
      mochi::Error& error) override;
  /// Asks the host to restart the shared controller, and clears its efforts and fault.
  void Reset() override;

  /// 7: the tool pose.
  [[nodiscard]] int GetInputSize() const override;
  [[nodiscard]] robotics::ControllerInputKind GetInputKind() const override;
  /// The arm joints' DOFs, ascending.
  [[nodiscard]] mochi::Span<int const> GetControlledDofs() const override;
  /// The host's live tool pose.
  void GetCurrentInput(mochi::Span<mochi::real> input, mochi::Error& error) override;
  /// The efforts the host last set, on the arm's DOFs; the input is the host's to read.
  void ComputeOutputFromInput(
      mochi::Span<mochi::real const> input,
      mochi::real dt,
      mochi::Span<mochi::real> efforts,
      mochi::Error& error) override;

  /// Binds the host, which names this arm `arm`.
  void SetHost(Host* host, int arm);
  /// The efforts on the arm's DOFs (GetControlledDofs order) for the coming physics step, and
  /// whether the shared controller's update failed.
  void SetEfforts(mochi::Span<mochi::real const> efforts, bool failed, mochi::Error& error);
  /// Whether the shared controller's last update failed (its fault-policy command then drives).
  [[nodiscard]] bool DidLastUpdateFail() const;
  /// Sets the measurement offset of each DOF in `dofs` (its robot's DOF indices; only its own
  /// arm's): the host reads those joints as the true position plus the offset, as an encoder offset
  /// does (the lab's `dr/robot/joint_encoder_offset`). Errors on a size mismatch, a DOF it does not
  /// drive or a non-finite offset.
  void SetMeasurementOffsets(
      mochi::Span<int const> dofs,
      mochi::Span<mochi::real const> offsets,
      mochi::Error& error);
  /// Its reading's offset per robot DOF (see SetMeasurementOffsets), 0 by default.
  [[nodiscard]] mochi::Span<mochi::real const> MeasurementOffsets() const;

 private:
  ~LabSharedIkArm() override = default;

  std::vector<int> _dofs;
  std::vector<mochi::real> _efforts;
  std::vector<mochi::real> _measurementOffsets;
  bool _failed = false;
  Host* _host = nullptr;
  int _arm = -1;
};

} // namespace superdex::lab
