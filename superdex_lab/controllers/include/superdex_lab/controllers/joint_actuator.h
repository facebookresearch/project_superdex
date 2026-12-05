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

#include <superdex_robotics/actuators/actuator_base.h>
#include <superdex_robotics/superdex_robotics.h>

#include <optional>
#include <string>
#include <string_view>

namespace superdex::robotics {

/* @brief The control law of a @ref JointActuator, after mjlab's actuators. */
enum class JointActuatorType {
  /* Effort pass-through (mjlab's BuiltinMotorActuator): gear * clamp(u, +-limit). */
  Motor,
  /* Position servo (mjlab's BuiltinPositionActuator): an explicit spring, its damping implicit. */
  Position,
  /* PD with velocity and effort targets (mjlab's BuiltinPdActuator), its damping implicit. */
  Pd,
  /* Explicit PD with velocity and effort targets (mjlab's IdealPdActuator). */
  IdealPd,
};

/* @brief A @ref JointActuator's parameters. Each per-joint array holds one value per matched joint,
 * in match order, or one value for all of them. */
struct JointActuatorParams {
  JointActuatorType type = JointActuatorType::Motor;
  /* Regular expressions (ECMAScript) matching whole joint names, each joint matched once: the
   * joints of the first expression in DOF order, then the new joints of the next. Joints without
   * DOFs (welds) are never matched; every expression must match a joint, and the joints must have
   * one DOF. */
  DynamicArray<DynamicString> joints;
  /* PD gains [N m/rad, N m s/rad or N/m, N s/m]: Position, Pd and IdealPd only. */
  DynamicArray<real> stiffness;
  DynamicArray<real> damping;
  /* Saturation of the actuator's effort [N m or N]; negative or empty for none. */
  DynamicArray<real> effortLimit;
  /* Motor gear ratio; empty for 1. Motor only. */
  DynamicArray<real> gear;
  /* Joint armature [kg m^2 or kg], dry friction [N m or N] and natural viscous damping [N m s/rad
   * or N s/m]; empty keeps the joint's own. Dry friction replaces the joint's dry friction model:
   * its Coulomb friction, with no stiction. */
  DynamicArray<real> armature;
  DynamicArray<real> frictionloss;
  DynamicArray<real> viscousDamping;
};

/* @brief One joint's gains. */
struct JointActuatorGains {
  real stiffness = 0_r;
  real damping = 0_r;
  real effortLimit = kEffortUnbounded;
  real gear = 1_r;
};

/* @brief One joint's command: what a controller or policy asks of the actuator. */
struct JointActuatorTargets {
  real position = 0_r;
  real velocity = 0_r;
  real effort = 0_r;
};

/* @brief The effort an actuator puts on its joint for one physics step. */
struct JointActuatorEffort {
  /* What is applied to the joint as an external effort. */
  real applied = 0_r;
  /* The actuator's net effort: @ref applied less the implicit damping's add-back (see
   * @ref ComputeJointActuatorEffort), within the effort limit. */
  real net = 0_r;
};

/* @brief One joint's actuator effort, with q the joint position and qd its velocity at the start of
 * the step, L the effort limit:
 * - Motor: gear * clamp(u, -L, L), u the effort target.
 * - IdealPd: clamp(kp (q* - q) + kd (qd* - qd) + u, -L, L).
 * - Pd: the solver applies -kd qd' implicitly (the joint's viscous damping carries kd, qd' the end
 *   of step velocity), so the applied effort is clamp(kp (q* - q) + kd qd* + u, -L + kd qd,
 *   L + kd qd) and the net effort, applied - kd qd, stays within the limit: the damping is not
 *   clipped away from the spring, its saturation evaluated with the start of step velocity.
 * - Position: Pd without velocity and effort targets.
 * The joint's natural viscous damping never enters the clip. */
[[nodiscard]] JointActuatorEffort ComputeJointActuatorEffort(
    JointActuatorType type,
    JointActuatorGains const& gains,
    JointActuatorTargets const& targets,
    real position,
    real velocity);

/* @brief Whether @p expression, an ECMAScript regular expression, matches all of @p name
 * (`std::regex_match`).
 * @return Empty when @p expression is not a regular expression, or is too complex to match. */
[[nodiscard]] std::optional<bool> MatchJointName(
    std::string const& expression,
    std::string const& name);

/* @brief The joints @p expressions match, as @ref JointActuatorParams::joints matches them.
 * @param[in] jointNames, dofCounts Each joint's name and DOF count, in DOF order.
 * @return Indices into @p jointNames, in match order.
 * @param[in,out] error Set for an invalid or unmatched expression, a joint matched twice, or a
 * matched joint with more than one DOF. */
[[nodiscard]] DynamicArray<int> MatchJointActuatorJoints(
    Span<DynamicString const> expressions,
    Span<DynamicString const> jointNames,
    Span<int const> dofCounts,
    superdex::Error& error);

/* @brief mjlab-style actuators on joints of an articulated actor: each physics step, the effort of
 * each joint from its command (see @ref ComputeJointActuatorEffort).
 *
 * The actuator owns its joints' viscous damping: the natural damping (the joint's own at
 * construction, or @ref JointActuatorParams::viscousDamping) plus kd for Position and Pd, written
 * at construction, @ref SetGains, @ref SetNaturalDamping and @ref Reset. Its armature and dry
 * friction overrides are written once, at construction. */
// NOLINTNEXTLINE(cppcoreguidelines-virtual-class-destructor)
class JointActuator final : public ActuatorBase {
 public:
  static constexpr std::string_view TypeName() {
    return "JOINT_ACTUATOR";
  }

  /* @brief Resolves @p params' joints on @p actor and writes their joint parameters.
   * @param[in,out] error Set for an unmatched expression, a joint matched twice or without one DOF,
   * a per-joint array of the wrong size, a negative gain, or gains the type does not take. */
  JointActuator(Actor* actor, JointActuatorParams const& params, superdex::Error& error);
  ~JointActuator() override;

  [[nodiscard]] std::string_view GetTypeName() const override {
    return TypeName();
  }

  /* @brief Rewrites the joints' viscous damping, which other writers may have changed. */
  void Reset() override;

  [[nodiscard]] JointActuatorType GetType() const {
    return _type;
  }
  /* @brief The matched joints, in match order; the other per-joint spans follow it. */
  [[nodiscard]] Span<DynamicString const> GetJointNames() const;
  [[nodiscard]] Span<int const> GetDofs() const;
  [[nodiscard]] Span<JointActuatorGains const> GetGains() const;
  [[nodiscard]] Span<real const> GetNaturalDamping() const;

  /* @brief Replaces the gains (e.g. for randomization), one per joint, and rewrites the damping. */
  void SetGains(Span<JointActuatorGains const> gains, superdex::Error& error);
  /* @brief Replaces the natural viscous damping, one per joint, and rewrites the damping. */
  void SetNaturalDamping(Span<real const> damping, superdex::Error& error);

  /* @brief Writes each joint's applied effort into @p efforts.
   * @param[in] targets, positions, velocities Per DOF of the actor.
   * @param[out] efforts Per DOF of the actor; only the actuator's DOFs are written. */
  void Compute(
      Span<JointActuatorTargets const> targets,
      Span<real const> positions,
      Span<real const> velocities,
      Span<real> efforts,
      superdex::Error& error);

  /* @brief The net effort of each joint at the last @ref Compute (see
   * @ref JointActuatorEffort::net). */
  [[nodiscard]] Span<real const> GetNetEfforts() const;

 private:
  void WriteViscousDamping(superdex::Error& error);

  JointActuatorType _type = JointActuatorType::Motor;
  DynamicArray<DynamicString> _jointNames;
  /* Joint indices into the actor's joint parameter arrays, and the joints' DOFs. */
  DynamicArray<int> _joints;
  DynamicArray<int> _dofs;
  DynamicArray<JointActuatorGains> _gains;
  DynamicArray<real> _naturalDamping;
  DynamicArray<real> _netEfforts;
};

} // namespace superdex::robotics
