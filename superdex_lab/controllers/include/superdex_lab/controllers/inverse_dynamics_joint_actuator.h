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

#include <superdex_lab/controllers/joint_actuator.h>

#include <superdex_robotics/actuators/actuator_base.h>
#include <superdex_robotics/superdex_robotics.h>

#include <memory>
#include <optional>
#include <string_view>
#include <vector>

namespace superdex::control {
class RobotModel;
} // namespace superdex::control

namespace superdex::robotics {

/* @brief One joint's law gains: Kp [1/s^2], Kd [1/s] (with @ref InverseDynamicsLaw::GravityPd, the
 * joint's stiffness [N m/rad or N/m] and damping [N m s/rad or N s/m]) and the effort limit [N m or
 * N] (negative: unbounded). */
struct InverseDynamicsJointActuatorGains {
  real kp = 0_r;
  real kd = 0_r;
  real effortLimit = kEffortUnbounded;
};

/* @brief An @ref InverseDynamicsJointActuator's control law. */
enum class InverseDynamicsLaw {
  /* JSC's inverse_dynamics law: τ = M(q) a + b(q, q̇). */
  InverseDynamics,
  /* A pd actuator (mjlab's BuiltinPdActuator) with constant joint gains and gravity compensation:
   * τ = kp (q* - q) - kd q̇ + g(q), g the gravity efforts of the same model pass, without velocity
   * targets, reference accelerations, Coriolis efforts or M(q). */
  GravityPd,
};

/* @brief An @ref InverseDynamicsJointActuator's parameters. */
struct InverseDynamicsJointActuatorParams {
  /* The arm joints (as JointActuatorParams::joints matches them), the effort limit [N m or N], and
   * the joints' armature, dry friction and natural damping overrides, as for a JointActuator. */
  DynamicArray<DynamicString> joints;
  DynamicArray<real> effortLimit;
  /* Optional per-joint (or scalar) effort scale preserved across shared-model bindings. */
  DynamicArray<real> effortScale;
  DynamicArray<real> armature;
  DynamicArray<real> frictionloss;
  DynamicArray<real> viscousDamping;
  InverseDynamicsLaw law = InverseDynamicsLaw::InverseDynamics;
  /* Acceleration gains, one value or one per joint: Kp [1/s^2] and Kd [1/s]; GravityPd's joint
   * stiffness and damping. */
  DynamicArray<real> kp;
  DynamicArray<real> kd;
  /* Whether the law uses the reference velocity and acceleration (a JSC spec's
   * velocity_feed_forward and acceleration_feed_forward). */
  bool velocityFeedForward = true;
  bool accelerationFeedForward = true;
  /* All explicit (τ = M a + b clipped, JSC's law exactly), instead of the matched joints' own
   * inertia's share of the PD implicit (see @ref InverseDynamicsJointActuator). With GravityPd, an
   * ideal pd (kp and kd explicit) in place of the pd with implicit damping. */
  bool explicitLaw = false;
  /* Whether the law includes the model's gravity effort g(q). False when the robot's driver adds
   * gravity after the actuator (e.g. Tianji's firmware): b and GravityPd's effort target then lack
   * it, and the effort limit bounds the rest. */
  bool gravityCompensation = true;
  /* The URDF of the robot model (e.g. the controller model a JSC loads), whose joints include the
   * matched joints by name; its other movable joints are locked at their neutral positions. */
  DynamicString modelPath;
  /* Optional shared immutable controller RobotModel (composed / opted-in slots). When non-null,
   * used directly instead of reading modelPath or live actor joint inertia (zero plant DR leak),
   * and any passive joints declared by the model are read from the live actor every Compute. */
  std::shared_ptr<superdex::control::RobotModel const> sharedModel;
  /* Explicit actor DOF indices for each passive joint in sharedModel->PassiveJointNames() order.
   * Must match sharedModel->PassiveCount() when sharedModel is set. */
  std::vector<int> passiveDofIndices;
  /* Scale factor in (0, 1] applied to sharedModel->Limits().effort when sharedModel is set. */
  real sharedEffortLimitScale = 1_r;
  /* When true and sharedModel is null, skip reading modelPath during construction so composed labs
   * can bind an in-memory shared RobotModel via SetSharedModel without ever writing a URDF. */
  bool deferSharedModel = false;
};

/* @brief Inverse-dynamics joint-space control as an actuator on a group of joints (an arm), after
 * JSC's inverse_dynamics law: a = q̈* + Kp (q* - q) + Kd (q̇* - q̇) and τ = M(q) a + b(q, q̇), b the
 * Coriolis, centrifugal and gravity efforts, from one model pass per Compute over all its joints.
 *
 * By default it is a pd JointActuator (see ComputeJointActuatorEffort) with each joint's own
 * inertia's share of the PD implicit: joint i's gains are kp_i = M_ii Kp_i and kd_i = M_ii Kd_i
 * (kd_i the joint's implicit viscous damping, beside its natural damping), and its effort target
 * the rest of τ_i, explicit: sum_{j != i} M_ij a_pd_j + (M q̈*)_i + b_i, a_pd = Kp e + Kd ė. The pd
 * clip then bounds the whole torque by the effort limit. With explicitLaw, τ is applied explicitly,
 * clipped to the effort limit. With @ref InverseDynamicsLaw::GravityPd, the pd joint gains are the
 * law's, constant, and the effort target is the model's gravity effort g(q) alone; with explicitLaw
 * too, the joints are an ideal pd, τ = clip(kp e - kd q̇ + g(q)) all explicit. No position or
 * velocity limits are enforced. */
// NOLINTNEXTLINE(cppcoreguidelines-virtual-class-destructor)
class InverseDynamicsJointActuator final : public ActuatorBase {
 public:
  static constexpr std::string_view TypeName() {
    return "INVERSE_DYNAMICS_JOINT_ACTUATOR";
  }

  /* @brief Loads the model and binds the joints on @p actor.
   * @param[in,out] error Set when the joints do not fit (see JointActuator), the model cannot be
   * read or lacks a matched joint, a gain is negative or of the wrong size, or GravityPd is
   * explicit. */
  InverseDynamicsJointActuator(
      Actor* actor,
      InverseDynamicsJointActuatorParams const& params,
      superdex::Error& error);
  ~InverseDynamicsJointActuator() override;

  [[nodiscard]] std::string_view GetTypeName() const override {
    return TypeName();
  }

  /* @brief Rewrites the joints' damping and reads the scene's gravity into the model. */
  void Reset() override;

  /* @brief Reads the scene's gravity into the model again, as one changed after Reset (a reset
   * event's) needs. */
  void RefreshGravity();

  [[nodiscard]] Span<DynamicString const> GetJointNames() const;
  [[nodiscard]] Span<int const> GetDofs() const;

  /* @brief Writes each joint's applied effort into @p efforts.
   * @param[in] targets, accelerations, positions, velocities Per DOF of the actor; @p accelerations
   * are the reference accelerations, empty for zeros.
   * @param[out] efforts Per DOF of the actor; only the actuator's DOFs are written. */
  void Compute(
      Span<JointActuatorTargets const> targets,
      Span<real const> accelerations,
      Span<real const> positions,
      Span<real const> velocities,
      Span<real> efforts,
      superdex::Error& error);

  /* @brief The net effort of each joint at the last @ref Compute. */
  [[nodiscard]] Span<real const> GetNetEfforts() const;

  /* @brief Each joint's law gains, and its natural viscous damping (as JointActuator's). */
  [[nodiscard]] Span<InverseDynamicsJointActuatorGains const> GetGains() const;
  [[nodiscard]] Span<real const> GetNaturalDamping() const;

  /* @brief Replaces each joint's law gains, from the next @ref Compute.
   * @param[in,out] error Set, and nothing changed, unless there is one entry per joint with finite
   * values and Kp and Kd not negative. */
  void SetGains(Span<InverseDynamicsJointActuatorGains const> gains, superdex::Error& error);

  /* @brief Replaces each joint's natural viscous damping (see JointActuator::SetNaturalDamping). */
  void SetNaturalDamping(Span<real const> damping, superdex::Error& error);

  /* @brief Injects a shared immutable @ref control::RobotModel (composed / opted-in slots), never
   * reading live actor joint inertia. @p passiveDofIndices must match
   * `sharedModel->PassiveCount()` in `sharedModel->PassiveJointNames()` order. Synchronizes the
   * actuator's effort clip with `sharedModel->Limits().effort * effortLimitScale` (refusing
   * non-finite or non-positive model effort limits) and validates gravity compensation consistency.
   */
  void SetSharedModel(
      std::shared_ptr<superdex::control::RobotModel const> sharedModel,
      std::vector<int> passiveDofIndices,
      superdex::Error& error,
      real effortLimitScale = 1_r);

  /* @brief Sets the nominal world-from-root placement (`parentFromBot`) used when rotating world
   * gravity into the controller model's root frame (composed slots). A real robot does not know its
   * mount DR error, so composed slots pass their nominal placement rather than reading live actor
   * root rotation; nullopt keeps the legacy live-actor behavior. */
  void SetNominalWorldFromRoot(std::optional<mochi::TransformRT> nominalWorldFromRoot);

  [[nodiscard]] std::shared_ptr<superdex::control::RobotModel const> GetModel() const;
  [[nodiscard]] bool IsModelBound() const;
  [[nodiscard]] Span<int const> GetPassiveDofs() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> _impl;
};

} // namespace superdex::robotics
