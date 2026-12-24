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

#include <superdex/control/joint_space_controller.h>
#include <superdex/control/osc_qp_controller.h>
#include <superdex/control/robot_model.h>

#include <Eigen/Core>

#include <array>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace superdex::control {

/* @brief Explicit controller software/coupled limits (QP/filter constraint rows, never clamps). */
struct ControllerLimits {
  std::map<std::string, std::array<double, 2>> positionBounds;
  std::map<std::string, double> velocityLimits;
  std::map<std::string, double> effortLimits;
  std::vector<DiffIkJointCoupling> couplings;
  VelocityEnvelope velocityEnvelope;
};

/* @brief A pose-driven controller that a build adds to the library (see
 * src/extension_controllers.h), selected by a spec section of its own. The library as published has
 * none. */
struct ExtensionControllerConfig {
  ControllerBaseConfig base;
  std::string section;
  /* The section's contents, as JSON. */
  std::string json;
};

/* @brief Everything that defines a controller's behavior, shared by every host that runs it.
 *
 * The simulator and the robot load the same spec document unchanged. Hosts add only how the
 * controller is bound to them: the URDF, joint names, frames, gravity ownership, the fault policy,
 * the control period, and logging. */
struct ControllerSpec {
  /* Controlled-joint rotor inertia and limits; ApplyControllerSpec writes them into the model. */
  Eigen::VectorXd armature;
  JointLimits limits;
  /* The selected controller, with the spec's hold gains and effort-limit scale in its base. The
   * host sets the rest: fault policy, logging, task frame, control period, and QP captures. */
  std::variant<OscQpControllerConfig, JointSpaceControllerConfig, ExtensionControllerConfig>
      controller;
  /* Path of a collision geometry document (see ParseCollisionGeometry), relative to the spec;
   * empty when the spec names none. */
  std::string collisionGeometry;
};

/* @brief Applies overrides, a JSON merge patch (RFC 7386), to a spec document and returns the
 * result as JSON. Empty overrides return the spec unchanged. Returns nullopt and sets error when
 * either document is not valid JSON or overrides is not an object. */
[[nodiscard]] std::optional<std::string>
MergeControllerSpec(std::string_view json, std::string_view overrides, std::string& error);

/* @brief Parses a spec document for controlledJoints controlled joints.
 *
 * "Per joint" values are an array with one entry per controlled joint, or one number for all of
 * them. Every key is required unless marked optional, and unknown keys are errors.
 *
 *   description                 optional free text
 *   collision_geometry          optional path of a collision geometry document, relative to the
 *                               spec, for hosts that keep bodies apart (e.g. differential IK)
 *   armature                    per joint: rotor inertia written into the model [kg m^2]
 *   effort_limits               per joint [Nm]
 *   velocity_limits             per joint [rad/s]
 *   position_lower, _upper      optional, per joint, inside the URDF limits [rad]
 *   velocity_envelope           optional: position_lower, position_upper [rad], gain [rad/s^2] and
 *                               offset [rad/s], per joint; velocity limits that shrink toward each
 *                               end of the range, as VelocityEnvelope (libfranka's FR3 form)
 *   effort_limit_scale          fraction of the effort limits the controller may use, (0, 1]
 *   hold_stiffness, _damping    per joint: the hold_position fault hold [1/s^2], [1/s]
 *   osc_qp | jsc                exactly one, selecting the controller:
 *
 *   osc_qp
 *     task
 *       stiffness, damping      [linear; angular], 6 entries [1/s^2], [1/s]
 *       weights                 6 entries
 *       feed_forward            linear_velocity, angular_velocity, linear_acceleration,
 *                               angular_acceleration: gains on the filtered reference, 0 = off
 *       filter                  max_{linear,angular}_{velocity,acceleration,jerk}, 3 entries each
 *     posture                   target [rad], stiffness [1/s^2], damping [1/s], weights; per joint
 *     acceleration_weights, effort_weights                                per joint
 *     effort_smoothing          per joint, penalty per second on the change from the previous
 *                               command [s]; divided by the control period, so the smoothing
 *                               lasts the same time at any control rate
 *     position_margin [rad], velocity_margin [rad/s]                      per joint
 *     max_effort_rate           optional, per joint [Nm/s]
 *     position_preview [s], nullspace_regularization
 *     velocity_horizon [s]      optional, 0 by default: the horizon over which a velocity past its
 *                               limit must be brought back, at least one control period
 *     active_set_solver         optional, only true: the exact active-set QP is the only solver
 *                               (a failed solve brakes); false is refused
 *     solver                    optional, each key optional: constraint_violation_tolerance;
 *                               eps_abs, eps_rel, rho, adaptive_rho, max_iterations and
 *                               inaccurate_residual_tolerance (OSQP's) are accepted unused
 *
 *   jsc                         see JointSpaceController for both laws
 *     feedback_law              "fixed_gain" or "inverse_dynamics"
 *     stiffness [Nm/rad], damping [Nms/rad]       per joint; fixed_gain only
 *     kp [1/s^2], kd [1/s]      per joint; inverse_dynamics only
 *     velocity_feed_forward, acceleration_feed_forward
 *                               true uses the reference velocity / acceleration in the law
 *     setpoint_mode             true holds each goal as the reference instead of filtering it
 *     ik                        optional, needs setpoint_mode: pose goals through differential IK
 *                               (see DiffIk and IkReferenceGenerator); the host names the task
 *                               frames
 *       solve_rate [Hz], velocity_hold ("first_order" or "zero_order"), damping
 *       gain [1/s], position_weight, orientation_weight (3 entries each): every task's
 *       joint_limits            mode ("damper" or "one_step"), margin [rad] and influence [rad]
 *                               per joint, stop_distance [rad], optional one_step_gain, optional
 *                               max_acceleration per joint [rad/s^2]
 *       reference_velocity_cutoff
 *                               low-pass on the reference velocity before the law [Hz]; 0 = off
 *       posture                 optional: weight per joint, gain [1/s], optional target per
 *                               joint [rad] (the configuration at reset otherwise), optional
 *                               while_rows_active (false: only after a solve with active rows),
 *                               optional target_speed (peak joint speed [rad/s] of the move from
 *                               the configuration at reset to target; 0 = at once), optional
 *                               engage_distance (start that move once a task goal is this far
 *                               from its pose at reset [m]; 0 = at reset)
 *       error_cap               optional: translation [m], rotation [rad], each optional
 *       singularity             optional: threshold, damping
 *       collision               optional: mode ("off", "damper", or "one_step"), safety_distance
 *                               [m], influence_distance [m], max_approach_speed [m/s],
 *                               max_active_pairs, optional row_per_link_pair (one row per pair
 *                               of frames), cull_by_link_spheres (skip pairs whose frames'
 *                               bounding spheres are beyond influence_distance) and
 *                               measured_rows (each row's gap the smaller of the commanded and
 *                               measured configurations'), fast_approach_rows (rows also for
 *                               pairs out to fast_approach_distance [m], 0.3 by default, that
 *                               approach faster than the damper allows there), all false by
 *                               default; the bodies come from collision_geometry
 *       solver                  optional, as in osc_qp (DiffIk's defaults otherwise)
 *       active_set_solver       optional, only true (a failed solve holds the command); false
 *                               is refused
 *       formulation             optional: "velocity" (default) or "jerk" (JerkDiffIk)
 *       velocity_scale          optional, 1 by default, in (0, 1]: the fraction of the velocity
 *                               limits (the envelope's, where given) the IK may use
 *       jerk                    with formulation "jerk": max_jerk, max_acceleration per joint;
 *                               optional task_frequency (20), target_acceleration_gain,
 *                               limit_damping, posture_frequency, jerk_weight,
 *                               acceleration_weight, braking_scale, reanchor_threshold,
 *                               braking_activation (true), fast_approach_margin [m] (0.01),
 *                               fast_approach_reach [m] (0.5), close_pair_rows (false: with
 *                               row_per_link_pair, a row for each body pair within
 *                               influence_distance, after each link pair's closest)
 *       target_filter           optional: as osc_qp.task.filter; shapes every goal before the IK
 *     filter                    max_velocity, max_acceleration, max_jerk; per joint. Optional in
 *                               setpoint_mode, which does not filter
 *     qp                        optional, inverse_dynamics only: solve the law under the hard
 *                               limits. acceleration_weights, effort_weights, effort_smoothing,
 *                               position_margin, velocity_margin, position_preview, and
 *                               optional solver, max_effort_rate, velocity_horizon and
 *                               active_set_solver,
 *                               as in osc_qp; zero
 * weights keep the law exact while no limit binds
 *
 * Value ranges are checked when the model and controller are created. Returns nullopt and sets
 * error, naming the offending key, when the document does not match this schema. */
[[nodiscard]] std::optional<ControllerSpec>
ParseControllerSpec(std::string_view json, int controlledJoints, std::string& error);

/* @brief Writes the spec's rotor inertia and limits into a model configuration. */
void ApplyControllerSpec(ControllerSpec const& spec, RobotModelConfig& config);

/* @brief Writes spec as a spec document, with every per-joint value as a full array.
 * ParseControllerSpec reads it back unchanged. */
[[nodiscard]] std::string SerializeControllerSpec(ControllerSpec const& spec);

/* @brief A value that can change while the controller runs, named by its path in the spec
 * document, e.g. "osc_qp.task.stiffness". Scalars have one entry. */
struct TunableValue {
  std::string path;
  Eigen::VectorXd value;
};

/* @brief The live-tunable values of spec's controller: exactly the fields
 * OscQpController::ApplyTuning or JointSpaceController::ApplyTuning applies. */
[[nodiscard]] std::vector<TunableValue> TunableValues(ControllerSpec const& spec);

/* @brief Sets one live-tunable value. Returns false and changes nothing when path is not tunable
 * for spec's controller or value has the wrong size. Ranges are checked by ApplyTuning. */
[[nodiscard]] bool
SetTunableValue(ControllerSpec& spec, std::string_view path, Eigen::VectorXd const& value);

} // namespace superdex::control
