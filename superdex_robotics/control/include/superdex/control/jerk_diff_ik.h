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

#include <superdex/control/diff_ik.h>
#include <superdex/control/reference.h>
#include <superdex/control/robot_model.h>

#include <Eigen/Core>

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace superdex::control {

/* @brief A constant-jerk segment of the command: q, v, a at its start and the jerk held over it. */
struct JerkSegment {
  double time = 0.0;
  Eigen::VectorXd position;
  Eigen::VectorXd velocity;
  Eigen::VectorXd acceleration;
  Eigen::VectorXd jerk;
};

/* @brief The segment tau after its start, by exact constant-jerk integration:
 * q = q0 + v0 tau + a0 tau^2 / 2 + j tau^3 / 6, v = v0 + a0 tau + j tau^2 / 2, a = a0 + j tau. */
void SampleJerkSegment(
    JerkSegment const& segment,
    double tau,
    Eigen::VectorXd& position,
    Eigen::VectorXd& velocity,
    Eigen::VectorXd& acceleration);

/* @brief The farthest a joint at velocity v and acceleration a still moves in +q, and the highest
 * velocity it reaches, while it brakes in constant-jerk steps of period dt: each step takes the
 * most negative jerk within maxJerk that keeps a >= -maxAcceleration, until a = -maxAcceleration
 * (then held) or it stops moving in +q (v <= 0 and a <= 0). For the -q direction pass (-v, -a). */
struct JerkBrakingExtent {
  double distance = 0.0;
  double peakVelocity = 0.0;
};
[[nodiscard]] JerkBrakingExtent BrakingExtent(
    double velocity,
    double acceleration,
    double maxAcceleration,
    double maxJerk,
    double period);

/* @brief The jerk of one braking step for a joint at velocity v and acceleration a: brake toward
 * -maxAcceleration in the direction of motion, and ramp a back to zero once that stops v (v <= a^2
 * / 2 maxJerk). Zero for a joint at rest (v = a = 0). Repeated, it slows a joint to a small
 * residual motion, not exactly to rest: the stopping test is the continuous-time one. */
[[nodiscard]] double BrakingJerk(
    double velocity,
    double acceleration,
    double maxAcceleration,
    double maxJerk,
    double period);

// clang-format off
/* @brief Jerk-limited differential IK (DiffIkFormulation::Jerk), behind DiffIk.
 *
 * It keeps the command state (q, v, a), not the measured one, and every solve period dt picks the
 * jerk j held until the next solve, so the streamed reference is the exact cubic and is the very
 * trajectory the solve checked; nothing downstream reshapes it:
 *     q+ = q + v dt + a dt^2/2 + j c3,  v+ = v + a dt + j c2,  a+ = a + j dt,
 *     c3 = dt^3/6, c2 = dt^2/2.
 *
 * Cost (each task i with its weight W_i, as in DiffIk's), with e_i and nu_i, nu_dot_i the task
 * error, the target's twist and its rate, and J_i, Jdot_i v the frame Jacobian and bias acceleration
 * at the command state:
 *     sum_i || J_i a+ + Jdot_i v - a_i* ||^2_{W_i} + || N (a+ - a_p*) ||^2_{W_p}
 *       + w_j ||j||^2 + w_a ||a+||^2 + lambda ||a+ + 2 omega v+||^2,
 *     a_i* = g nu_dot_i + 2 omega (nu_i - J_i v+) + omega^2 (e_i - J_i (q+ - q))   (critical damping,
 *     g = DiffIkJerkConfig::targetAccelerationGain),
 *     a_p* = omega_p^2 (q_post - q+) - 2 omega_p v+,
 * with q+, v+ in a_i* linearized in j, N DiffIk's nullspace projector of the task rows, and lambda
 * DiffIk's damping, here bringing the velocity the tasks leave free to rest (omega of task 0),
 * raised per joint near a margin by DiffIkJerkConfig::limitDamping.
 *
 * Constraints, per controlled joint, each a box on j (so with j = 0 always inside the jerk box,
 * the QP is infeasible only when the boxes do not intersect):
 *     |j| <= j_max,  |a+| <= a_max,
 *     within the margins and |v| <= v_max throughout the step, and after it while braking
 *     (BrakingExtent with beta a_max, beta j_max, toward each limit).
 * The braking certificate is itself a sequence of admissible steps, so every state the constraints
 * admit has an admissible next step (recursive feasibility); its extent grows with j, so each
 * bound on j is found by bisection.
 *
 * Each side's certificate admits its own braking jerk; both together assume a joint range wider
 * than about two braking distances, true of arm joints. Each bound is found allowing only the
 * roundoff the state is already past a bound by, so a step never adds to it; the viability tests'
 * roundoff tolerance (1e-9) only rescues a state for which even braking fails that. An Update off
 * the solve grid (later than a whole number of periods, counted in DiffIkDiagnostics::lateSolves)
 * advances the command state by the whole periods only, so a late tick never samples the cubic
 * past the period the limits cover; past one period without a solve the cubic is not covered.
 *
 * When a joint's bounds leave no jerk (Status::Infeasible, counted in DiffIkDiagnostics), its box
 * is that side's hardest braking jerk, and the QP still solves the other joints with every
 * collision row. Only when the QP itself fails does each joint make the time-optimal stop its jerk
 * and acceleration bounds allow, without rows; the reference stays the cubic it streams. The
 * command state re-anchors to the measured state when a joint trails it by more than
 * DiffIkJerkConfig::reanchorThreshold.
 *
 * Collision (DiffIkCollisionMode::Damper, DiffIk's geometry and pairs): the rows are selected as
 * DiffIk's (CollisionPairs: the closest first, up to maxActivePairs, dropped pairs counted), with
 * far pairs always admitted while they approach fast enough to need braking early
 * (DiffIkJerkConfig::brakingActivation), and a pair that holds a row keeping it while it still
 * closes. With rowPerFramePair and DiffIkJerkConfig::closePairRows, a frame pair's other body
 * pairs within phi_i also get rows of their own, after every frame pair's closest has one, in the
 * rows left (at least the largest frame pair's body pairs, at most maxActivePairs). Each gets a
 * second-order row at the command state, with
 * phi_dot = a'v + b as in DiffIk and
 * phi_ddot = a'a + n'(Jdot_A - Jdot_B) qdot (+ |P_n v_rel|^2 / D between two spheres' centers
 * D apart) at the closest core points: the classical bias accelerations, and the normal's
 * turning, which a sliding closest point (capsule, box) would overstate and so is left out,
 *     phi_ddot+ + 2 w phi_dot+ + w^2 (phi+ - phi_s) >= 0,   w = xi / (phi_i - phi_s),
 * which keeps phi_dot + w (phi - phi_s) >= 0: DiffIk's damper, one derivative up. The rows are
 * hard; only when the jerk and acceleration bounds leave no jerk that meets them is the solve
 * repeated with a nonnegative slack on every row, whose cost dominates the tasks', so the rows
 * give way as little as possible (counted in DiffIkDiagnostics::collisionSlackSolves and
 * collisionRowsRelaxed). No heap allocation after Create. */
// clang-format on
class JerkDiffIk {
 public:
  /* @brief Returns null and sets error when the configuration does not fit the model. */
  [[nodiscard]] static std::unique_ptr<JerkDiffIk>
  Create(std::shared_ptr<RobotModel const> model, DiffIkConfig const& config, std::string& error);

  ~JerkDiffIk();
  JerkDiffIk(JerkDiffIk const&) = delete;
  JerkDiffIk& operator=(JerkDiffIk const&) = delete;
  JerkDiffIk(JerkDiffIk&&) = delete;
  JerkDiffIk& operator=(JerkDiffIk&&) = delete;

  /* @brief The command state jumps to measured q with zero velocity and acceleration; every task
   * holds its frame's current pose, the posture target is measured q. */
  [[nodiscard]] Status Reset(RobotState const& measured);
  /* @brief As Reset, with the command state moving at velocity and acceleration (per controlled
   * joint) instead of at rest: a reset in mid-motion. Returns InvalidState, changing nothing, when
   * measured, velocity or acceleration does not fit the model or is not finite. */
  [[nodiscard]] Status Reset(
      RobotState const& measured,
      Eigen::VectorXd const& velocity,
      Eigen::VectorXd const& acceleration);
  [[nodiscard]] Status SetTarget(
      int32_t task,
      pinocchio::SE3 const& pose,
      Vector6d const& twist,
      Vector6d const& acceleration);
  [[nodiscard]] Status SetPostureTarget(Eigen::VectorXd const& position);
  [[nodiscard]] Status SetGain(double gain);
  /* @brief The command state becomes (position, velocity, acceleration) and the next Update solves
   * from it at its time, as after Reset but keeping the targets, posture target and collision
   * normals: for a host whose streamed reference left the cubic (e.g. one that stopped along a
   * published braking tail). The locked joints' jerk is zero in every solve until the next restart
   * or Reset, so with zero velocity and acceleration they stay put and collision rows move only the
   * others: joints that do not follow the command. Returns InvalidState, changing nothing, before
   * Reset or when a vector does not fit. */
  [[nodiscard]] Status RestartCommand(
      Eigen::VectorXd const& position,
      Eigen::VectorXd const& velocity,
      Eigen::VectorXd const& acceleration,
      Eigen::Array<bool, Eigen::Dynamic, 1> const& locked);
  /* @brief Solves when a period has passed, and writes the segment's cubic at measured.time.
   * Returns Status::Infeasible when a joint's limits left it no admissible jerk (that joint brakes
   * and the others still meet the collision rows; see the class comment), and InvalidState when
   * measured does not fit or precedes the last update. */
  [[nodiscard]] Status Update(RobotState const& measured, JointReference& out);

  [[nodiscard]] DiffIkDiagnostics const& Diagnostics() const;
  [[nodiscard]] DiffIkConfig const& Config() const;
  [[nodiscard]] int32_t TaskCount() const;
  /* @brief Task frame pose at the command configuration of the last solve. */
  [[nodiscard]] pinocchio::SE3 const& TaskPose(int32_t task) const;
  /* @brief The command state at the last solve, and the jerk streamed since. */
  [[nodiscard]] JerkSegment const& Segment() const;
  [[nodiscard]] Eigen::VectorXd const& PreviousVelocity() const;
  /* @brief The last solve's collision rows, rate'j + slack >= lower (the first
   * Diagnostics().collision.activePairs). */
  [[nodiscard]] std::vector<DiffIkCollisionRow> const& CollisionRows() const;
  /* @brief The index of collision body `name` for SetCollisionBodyPose when it is on "world";
   * nullopt for an unknown body or one on a model frame. */
  [[nodiscard]] std::optional<int32_t> FindCollisionBody(std::string_view name) const;
  /* @brief Places world collision body `body` (FindCollisionBody) at `pose` in the model root
   * frame, as its geometry declares it: the declared coordinates are taken in the pose's frame.
   * It holds until the next call. InvalidConfig, changing nothing, for any other index or a pose
   * that is not finite. Real-time safe. */
  [[nodiscard]] Status SetCollisionBodyPose(int32_t body, pinocchio::SE3 const& pose);
  /* @brief Per row, phi_ddot - rate'a at the command state [m/s^2] (class comment). */
  [[nodiscard]] std::vector<double> const& CollisionBiasAccelerations() const;

 private:
  struct Impl;
  explicit JerkDiffIk(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> _impl;
};

/* @brief The jerk formulation's admission of a closing far pair (gap = phi - phi_s, closing speed
 * > 0, w = xi / (phi_i - phi_s)) from an estimate of its rate r with |r_j - estimate_j| <=
 * 1e-12 scale_j: true when its braking distance, from half of beta sum_j |r_j| a_max_j and the same
 * for jerk, reaches the gap for every r so bounded, false when it reaches it for none, by a margin
 * of 1e-6 relative and 1e-9 m; otherwise empty. */
[[nodiscard]] std::optional<bool> BoundedBrakingAdmission(
    Eigen::VectorXd const& estimate,
    Eigen::VectorXd const& scale,
    double gap,
    double closing,
    double w,
    DiffIkJerkConfig const& jerk);

} // namespace superdex::control
