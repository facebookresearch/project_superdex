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
#include <superdex/control/jerk_diff_ik.h>
#include <superdex/control/reference.h>
#include <superdex/control/robot_model.h>
#include <superdex/control/status.h>

#include <Eigen/Core>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace superdex::control {

/* @brief How collision rows that admit no command together give way, so that they never fault. */
enum class JointQpCollisionRelaxation : uint8_t {
  /* Every row relaxes to the normal jerk of braking every joint, which meets them all. */
  BrakeEveryJoint,
  /* The rows give way by the least total squared shortfall the boxes allow, each row's shortfall in
   * its reach (sum_j |r_j| j_max_j): rows that do not conflict keep their bounds. The command then
   * tracks the plan within that relaxation. Should that QP find no command, the rows relax to
   * braking every joint (counted in JointQpDiagnostics::relaxationFallbacks). */
  MinimumViolation,
};

/* @brief What a solve does when a pair's certificate goes unmet or the collision rows admit no
 * command together (JointQpConfig::collisionInfeasible). */
enum class JointQpCollisionInfeasible : uint8_t {
  /* The unmet pair's row asks for the hardest braking along its normal the boxes allow, and rows
   * that admit no command together relax (JointQpConfig::collisionRelaxation). */
  Relax,
  /* No collision row relaxes or weakens: the solve brakes instead, playing back the next period of
   * the braking tail the last accepted solve certified (JointQpTail, and JointQp's class comment).
   */
  Brake,
  /* No collision row relaxes or weakens, and no tail plays: the solve returns Status::Infeasible,
   * its cause recorded as for any infeasible solve (JointQpDiagnostics::failure; counted in
   * unsafePairFaults or collisionConflictFaults), and JointQpConfig::solveFailure decides the
   * reference. Needs collision rows; collisionRelaxation is unused. */
  Fault,
};

/* @brief What a solve that returns a status other than Ok does (JointQpConfig::solveFailure): one
 * whose QP fails for any reason, whose boxes do not intersect, or whose model update fails. */
enum class JointQpSolveFailure : uint8_t {
  /* Today's behaviour. JointQpCollisionInfeasible::Relax and Fault: the reference brakes each joint
   * on its own as hard as its limits allow (BrakingJerk), the plan is redone at the next solve,
   * and the solve returns its status. JointQpCollisionInfeasible::Brake: the solve is a brake step,
   * which plays the stored tail back and keeps its status. */
  BrakeAndFault,
  /* JointQpCollisionInfeasible::Relax and Fault: no braking. The reference streams zero jerk from
   * the command state (its velocity and acceleration as the segment had them), the plan is redone
   * at the next solve, and the solve returns its status, for the caller to treat as a fault (the
   * reference is not a stop). JointQpCollisionInfeasible::Brake: as BrakeAndFault. */
  Fault,
};

/* @brief What a solve does when its effort rows leave it no command (JointQpConfig::
 * effortInfeasible). */
enum class JointQpEffortInfeasible : uint8_t {
  /* Today's behaviour: the rows are dropped and the QP is solved again without them (counted in
   * JointQpDiagnostics::effortDroppedSolves); the tracking controller's own effort limits still
   * apply. */
  Drop,
  /* The rows stay. The QP is solved again without them only to find the cause: a solve that has a
   * command only without them returns Status::Infeasible (JointQpFailure::Effort; counted in
   * effortFaults), and JointQpConfig::solveFailure decides the reference. When the collision rows
   * admit no command even without them, the effort rows are set again for the collision rows'
   * handling (collisionInfeasible), and a relaxation that then finds no command is an effort fault
   * too (braking every joint meets every relaxed row inside the boxes). effortDroppedSolves stays
   * 0. Needs effort rows. */
  Fault,
};

/* @brief What the first solve after a reset does with a collision pair already inside the safety
 * distance (JointQpConfig::startInsideSafety). Either way it counts in JointQpDiagnostics::
 * startInsideSafetySolves. */
enum class JointQpStartInsideSafety : uint8_t {
  /* Today's behaviour: the pair's floor becomes its gap then, less 1e-6 m, so that it may not
   * close further but need not open. */
  HoldGap,
  /* Nothing holds the gap: every floor stays the safety distance, and that solve returns
   * Status::Infeasible (JointQpFailure::StartInsideSafety) without running the QP, so
   * JointQpConfig::solveFailure decides the reference. JointQpCollisionInfeasible::Brake stores no
   * reset tail, so the solve is a brake step with no tail stored (Status::SolverFailed). Needs
   * collision rows. */
  Fault,
};

/* @brief The number of control::Status enumerators (FaultLatched is the last): one entry each in
 * JointQpDiagnostics::failedSolves. */
inline constexpr std::size_t kJointQpStatusCount =
    static_cast<std::size_t>(Status::FaultLatched) + 1;

/* @brief Why a solve left no admissible command (JointQpDiagnostics::failure). */
enum class JointQpFailure : uint8_t {
  None,
  /* A joint's own bounds (position, velocity, acceleration, jerk) do not intersect. */
  Box,
  /* The collision rows admit no command inside the boxes. */
  Collision,
  /* The effort rows admit no command together with the boxes and the collision rows, which admit
   * one without them (JointQpEffortInfeasible::Fault). */
  Effort,
  /* A collision pair was inside the safety distance at the first solve after the reset
   * (JointQpStartInsideSafety::Fault). */
  StartInsideSafety,
};

/* @brief Rows on the nominal model's effort at the command state: lower <= M(q) a+ + b(q, v) <=
 * upper, b the bias (Coriolis and the gravity the model commands, see GravityCompensation). With
 * JointQpEffortInfeasible::Drop the rows give way to the certificates and the collision rows: a
 * solve they leave without a command is repeated without them (counted in
 * JointQpDiagnostics::effortDroppedSolves); the tracking controller's own effort limits still
 * apply. With JointQpEffortInfeasible::Fault such a solve returns Status::Infeasible instead. */
struct JointQpEffortConfig {
  /* Per controlled joint [Nm]; both empty disables the rows. */
  Eigen::VectorXd lower;
  Eigen::VectorXd upper;
};

struct JointQpConfig {
  /* Solves per second [Hz]; call Update at a whole multiple of it. */
  double solveRate = 1000.0;
  /* v_max, a_max, j_max per controlled joint [rad/s, rad/s^2, rad/s^3], positive: the reference's
   * limits and Ruckig's. */
  Eigen::VectorXd maxVelocity;
  Eigen::VectorXd maxAcceleration;
  Eigen::VectorXd maxJerk;
  /* m per controlled joint [rad], kept free inside the model's position limits; empty is zero. */
  Eigen::VectorXd positionMargin;
  /* beta in (0, 1]: the braking certificates brake at beta a_max (and beta j_max). */
  double brakingScale = 0.9;
  /* The certificates keep |v| under v_max (1 + this): Ruckig reaches v_max ramping its
   * acceleration down at j_max, which braking at beta j_max overshoots by up to
   * (a_max^2 / 2 j_max) (1 / beta - 1), and a solve can start braking only at a step's start. */
  double velocityTolerance = 0.02;
  /* omega [rad/s] of the PD law the objective falls back to while Ruckig has no plan. */
  double pdFrequency = 20.0;
  /* Weight on j, relative to the tracking terms, positive. */
  double smoothingWeight = 1e-6;
  JointQpEffortConfig effort;
  /* Robot-environment collision rows: Off or Damper, with DiffIk's geometry, pairs and selection
   * (pairs within influenceDistance get a row). The rows are braking certificates along each
   * pair's normal, given to every pair out to fastApproachReach. Each pair keeps the safety
   * distance, or the gap it had at the reset when smaller (startInsideSafety); under it, the pair
   * may not close. */
  DiffIkCollisionConfig collision;
  /* [m]: the farthest gap at which a pair gets a row (the closest maxActivePairs frame pairs). A
   * pair closing at u needs about u^2 / (2 a_n) of it, a_n its assumed normal braking: 2 m covers
   * the arm speeds Ruckig's limits allow. */
  double fastApproachReach = 2.0;
  /* How collision rows that admit no command together give way. */
  JointQpCollisionRelaxation collisionRelaxation = JointQpCollisionRelaxation::BrakeEveryJoint;
  /* What a solve does when a pair's certificate goes unmet or the collision rows admit no command
   * together; Brake and Fault need collision rows (and leave collisionRelaxation unused). */
  JointQpCollisionInfeasible collisionInfeasible = JointQpCollisionInfeasible::Relax;
  /* JointQpCollisionInfeasible::Brake: the brake that makes this many in a row faults (the solve
   * returns Status::SolverFailed); positive. */
  int32_t maxConsecutiveBrakes = 10;
  /* JointQpCollisionInfeasible::Brake [m]: how far below its floor a pair may be at a period
   * boundary of a checked tail, for the rows' prediction error (they keep the gap to the floor
   * less 1e-6 m, predicted to first order at the command state), though never below 0 (nor below
   * the floor, where that is lower); finite, at least 0 (strict) and below the safety distance.
   * Between boundaries the check keeps every pair at or above 0 (its floor, where that is lower)
   * whatever the slack. */
  double tailFloorSlack = 0.0;
  /* What a solve that returns a status other than Ok does (JointQpSolveFailure). */
  JointQpSolveFailure solveFailure = JointQpSolveFailure::BrakeAndFault;
  /* What a solve does when its effort rows leave it no command (JointQpEffortInfeasible); Fault
   * needs effort rows. */
  JointQpEffortInfeasible effortInfeasible = JointQpEffortInfeasible::Drop;
  /* What the first solve after a reset does with a pair inside the safety distance
   * (JointQpStartInsideSafety); Fault needs collision rows. */
  JointQpStartInsideSafety startInsideSafety = JointQpStartInsideSafety::HoldGap;
};

/* @brief JointQpCollisionInfeasible::Brake's stored tail: the braking profile the last accepted
 * solve certified, one column per period: the command state at the period's start and the jerk
 * streamed over it. A brake step sets the command state to column `next` and streams its jerk,
 * then advances `next`; once `next` reaches `periods`, the reference rests at column `periods`
 * (zero velocity and acceleration). An accepted solve's tail starts with its own step (column 0,
 * next 1); the reset's starts at the reset state (next 0). */
struct JointQpTail {
  /* Whether a tail is stored: none after Reset until the first solve, nor when the reset state's
   * own braking failed its check. */
  bool stored = false;
  int32_t periods = 0;
  int32_t next = 0;
  /* periods + 1 columns used [rad, rad/s, rad/s^2]. */
  Eigen::MatrixXd position;
  Eigen::MatrixXd velocity;
  Eigen::MatrixXd acceleration;
  /* periods columns used [rad/s^3]. */
  Eigen::MatrixXd jerk;
};

/* @brief The last solve's outcome, and counts since the last Reset. */
struct JointQpDiagnostics {
  Status status = Status::Ok;
  uint64_t solves = 0;
  int32_t iterations = 0;
  /* Wall time of the last solve and of its QP [s]. */
  double solveSeconds = 0.0;
  double qpSeconds = 0.0;
  /* The last solve's command sat on a bound its position or velocity certificate set (not the plain
   * jerk or acceleration limit), on an effort row, or on a collision row. */
  bool positionActive = false;
  bool effortActive = false;
  bool collisionActive = false;
  /* JointQpEffortInfeasible::Drop: the last solve's effort rows had to be dropped; and the count.
   * JointQpEffortInfeasible::Fault: the solves that returned Status::Infeasible because of the
   * effort rows (JointQpFailure::Effort), where Drop drops them; effortDroppedSolves stays 0. */
  bool effortDropped = false;
  uint64_t effortDroppedSolves = 0;
  uint64_t effortFaults = 0;
  /* The solves that found a collision pair inside the safety distance at the reset (the first
   * solve after it, so at most one per reset), in either JointQpStartInsideSafety mode. */
  uint64_t startInsideSafetySolves = 0;
  DiffIkCollisionDiagnostics collision;
  /* Solves in which a pair's certificate went unmet and its row asked for braking every joint, and
   * solves whose collision rows admitted no command together and relaxed to that braking; whether
   * the last solve relaxed them. */
  uint64_t unsafePairSolves = 0;
  uint64_t collisionRelaxedSolves = 0;
  bool collisionRelaxed = false;
  /* JointQpCollisionInfeasible::Fault: the solves that returned Status::Infeasible because a pair's
   * certificate went unmet, and because the collision rows admitted no command together (where
   * Relax counts unsafePairSolves and collisionRelaxedSolves, which stay 0). */
  uint64_t unsafePairFaults = 0;
  uint64_t collisionConflictFaults = 0;
  /* The last solve's collision rows' shortfall below their bounds before relaxing, each in its
   * row's reach, squared and summed (0 unless they relaxed); and the
   * JointQpCollisionRelaxation::MinimumViolation solves that fell back to braking every joint. */
  double collisionViolation = 0.0;
  uint64_t relaxationFallbacks = 0;
  /* Solves without an admissible command (each then brakes), and the first one's cause and time. */
  uint64_t infeasibleSolves = 0;
  JointQpFailure failure = JointQpFailure::None;
  double failureTime = 0.0;
  /* Plans made, and plans Ruckig refused (the previous plan is kept; with none, the PD law tracks
   * the target). */
  uint64_t replans = 0;
  uint64_t planFailures = 0;
  /* JointQpCollisionInfeasible::Brake: brake steps (each played back the stored tail's next
   * period, or rest after its end), those in a row up to the last solve, and whether the last solve
   * braked; brake steps that faulted (the maxConsecutiveBrakes-th in a row, or one with no tail
   * stored); and the solves whose tail check measured the pairs past the first state, with the
   * pair-distance evaluations all checks took (the cost of the check). */
  uint64_t brakeSolves = 0;
  int32_t consecutiveBrakes = 0;
  bool braked = false;
  uint64_t brakeFaults = 0;
  uint64_t tailChecks = 0;
  uint64_t tailEvaluations = 0;
  /* Per control::Status (indexed by its value), the Updates that returned it: every status other
   * than Ok an Update returns, a refusal before any solve included (InvalidState: not reset, a
   * measured state that does not fit the model, or time going back), in either
   * JointQpCollisionInfeasible mode, a brake step's SolverFailed included; Ok's entry stays 0.
   * Counts only. */
  std::array<uint64_t, kJointQpStatusCount> failedSolves{};
};

// clang-format off
/* @brief A constrained joint-space reference: each solve period it tracks a joint target in joint
 * space under the joints' position, velocity, acceleration, jerk and effort limits and the robot's
 * distance to its environment. It generates references and never commands torque.
 *
 * With the command state (q, v, a) at t_k, period h and the decision j held over it:  q+ = q + h v + h^2/2 a + h^3/6 j,  v+ = v + h a + h^2/2 j,  a+ = a + h j.
 * Objective (Ruckig): the end state closest to Ruckig's plan to the target one period ahead,
 * (q^, v^, a^), each residual in jerk units: sum_i (j_i - ja_i)^2 + fv (j_i - jv_i)^2 + fq (j_i -
 * jq_i)^2 + s ||j||^2 (s the smoothing weight), with ja = (a^ - a) / h, jv = (v^ - v+(0)) / (h^2/2), jq = (q^ - q+(0)) /
 * (h^3/6), the weights fv = w h - (w h)^2 / 2 on jv and fq = (w h)^2 / 6 on jq: matching the plan's
 * acceleration keeps a+ within the plan's limits, and the residuals pull the reference back onto the
 * plan critically damped at w = 40 rad/s. The plan is made again from the command state when the
 * target changes or the last solve was constrained, and sampled otherwise, as JointTrajectoryFilter
 * samples its plan between goals. Without a plan (Ruckig refused one), a PD law at pdFrequency tracks
 * the target instead.
 * Constraints, each joint a box on j: |j| <= j_max, |a+| <= a_max, and over the step and while
 * braking after it (BrakingExtent at beta a_max, beta j_max) the joint stays within its limits less
 * the margin and under v_max (1 + velocityTolerance): JerkDiffIk's certificates, so the boxes
 * alone never empty (recursive feasibility). Rows: the effort, lower - M a - b <= h M j <= upper -
 * M a - b at the command state; and per active collision pair the same certificate on its gap phi
 * along the normal: with phi_dot = r'v + b_p and phi_ddot = r'a + bias, the normal jerk r'j must
 * leave phi, over the step and while braking after it at half of beta sum_j |r_j| a_max_j (and
 * j_max_j, JerkDiffIk's assumed braking along a pair), above the pair's floor: r'j >= s_min, s_min
 * by bisection within the boxes. Unlike a second-order damper, it never demands more than that
 * braking at once. A pair no jerk in the boxes certifies brakes as hard as they allow along its
 * normal (counted in JointQpDiagnostics::unsafePairSolves).
 *
 * The effort rows give way first, entirely (JointQpEffortInfeasible::Drop; with Fault, a solve
 * that has a command only without them returns Status::Infeasible). Collision rows that then admit
 * no command together relax to braking every joint, which meets them all, or by the least squared
 * shortfall (collisionRelaxation). A solve with no admissible command left returns Status::Infeasible and records why: the
 * reference then brakes each joint as hard as its limits allow (BrakingJerk), or, with JointQpSolveFailure::Fault,
 * streams zero jerk for the caller to fault on (any other failed solve likewise). Kinematics and dynamics are the
 * model's at the command state; the measured state enters at Reset and in the collision tracking
 * monitor. No heap allocation after Create.
 *
 * JointQpCollisionInfeasible::Fault keeps every collision row hard and stores no tail: a solve with
 * an unmet certificate, or with rows that admit no command together, returns Status::Infeasible
 * (unsafePairFaults, collisionConflictFaults), and JointQpConfig::solveFailure decides the
 * reference.
 *
 * JointQpCollisionInfeasible::Brake keeps every collision row hard. The rows' braking model (one
 * scalar normal braking per pair, half of beta sum_j |r_j| a_max_j) is not a brake any command
 * executes: braking each joint on its own does not bound a pair's closing by it (one joint closing,
 * another opening, the opener stopping first closes the pair). So each solve the QP accepts is
 * rolled out, its step then every joint braking as BrakingJerk does at its full limits until it
 * lands exactly at rest within its jerk and acceleration limits (repeated BrakingJerk alone never
 * stops a joint), and the rollout is checked on the raw pair distances: at or above each pair's
 * floor less tailFloorSlack (not below 0) at every period boundary, and (by a travel bound) not
 * overlapping between them. A rollout that passes is stored (JointQpTail) and is the certified
 * profile, jerk-limited to its end. A solve with an unmet certificate,
 * rows that admit no command together, or a rollout that fails is a brake step, and so is every
 * other solve without a command (boxes that do not intersect, a QP that fails for any reason): it
 * plays the stored tail's next period back exactly, computes no new stop, and keeps its status
 * (Ok for the collision causes). The maxConsecutiveBrakes-th brake step in a row returns
 * Status::SolverFailed; so does a brake step with no tail stored, which has no certified profile
 * and brakes each joint on its own (BrakingJerk). Playback takes one solve per period, as Update
 * called at the solve rate gives (an Update later than a period plays the next period from its
 * stored state). */
// clang-format on
class JointQp {
 public:
  /* @brief Returns null and sets error when the configuration does not fit the model. */
  [[nodiscard]] static std::unique_ptr<JointQp>
  Create(std::shared_ptr<RobotModel const> model, JointQpConfig const& config, std::string& error);

  ~JointQp();
  JointQp(JointQp const&) = delete;
  JointQp& operator=(JointQp const&) = delete;
  JointQp(JointQp&&) = delete;
  JointQp& operator=(JointQp&&) = delete;

  /* @brief The command state jumps to the measured q and dq with zero acceleration, the target to
   * the measured q; the counts restart. InvalidState, changing nothing, when measured does not fit
   * the model or is not finite. */
  [[nodiscard]] Status Reset(RobotState const& measured);
  /* @brief The joint target from the next solve. InvalidState unless it fits and is finite. */
  [[nodiscard]] Status SetTarget(Eigen::VectorXd const& target);
  /* @brief Solves when a period has passed (and first after Reset), then writes the reference at
   * measured.time. Returns Infeasible, with the braking reference written, when the solve found
   * no admissible command, and InvalidState when measured does not fit or precedes the last solve.
   */
  [[nodiscard]] Status Update(RobotState const& measured, JointReference& out);

  /* @brief The reference at time, at or after the last solve (the streamed segment extended). */
  void Sample(double time, JointReference& out) const;
  /* @brief Where the reference at time would come to rest braking at once, each joint on its own
   * as fast as a_max and j_max allow (RuckigPlanner::Stop, as JointTrajectoryFilter::StopPosition).
   * stop has one entry per controlled joint. */
  [[nodiscard]] Status StopPosition(double time, Eigen::Ref<Eigen::VectorXd> stop) const;
  /* @brief The time left at time on the plan the objective tracks; 0 without a plan. */
  [[nodiscard]] double TimeToGo(double time) const;

  [[nodiscard]] JointQpDiagnostics const& Diagnostics() const;
  [[nodiscard]] JointQpConfig const& Config() const;
  [[nodiscard]] Eigen::VectorXd const& Target() const;
  /* @brief The command state at the last solve and the jerk streamed since. */
  [[nodiscard]] JerkSegment const& Segment() const;
  /* @brief The last solve's collision rows (the first Diagnostics().collision.activePairs). */
  [[nodiscard]] std::vector<DiffIkCollisionRow> const& CollisionRows() const;
  /* @brief JointQpCollisionInfeasible::Brake's stored tail; none stored in Relax. */
  [[nodiscard]] JointQpTail const& Tail() const;
  /* @brief The index of collision body `name` for SetCollisionBodyPose when it is on "world";
   * nullopt for an unknown body or one on a model frame. */
  [[nodiscard]] std::optional<int32_t> FindCollisionBody(std::string_view name) const;
  /* @brief Places world collision body `body` (FindCollisionBody) at `pose` in the model root
   * frame, as its geometry declares it: the declared coordinates are taken in the pose's frame.
   * It holds until the next call. The pair floors are taken at the first solve after Reset, so
   * place the bodies before it. InvalidConfig, changing nothing, for any other index or a pose
   * that is not finite. Real-time safe. */
  [[nodiscard]] Status SetCollisionBodyPose(int32_t body, pinocchio::SE3 const& pose);
  /* @brief Each collision pair's signed distance [m] at configuration q (one value per controlled
   * joint), in CollisionPairNames' order: every pair measured with the rows' own placement and
   * primitives, none culled, world bodies where SetCollisionBodyPose last put them, passive joints
   * as the last Reset or Update measured them (zero before either). For tools such as a goal
   * bank's clearance check; the solve's state is unchanged. InvalidState, changing nothing, unless
   * q fits and is finite. Allocates only to grow out. */
  [[nodiscard]] Status CollisionDistances(Eigen::VectorXd const& q, std::vector<double>& out);
  /* @brief The collision pairs as their bodies' names (first, second), in the geometry's order;
   * empty without collision rows. */
  [[nodiscard]] std::vector<std::pair<std::string, std::string>> CollisionPairNames() const;

 private:
  struct Impl;
  explicit JointQp(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> _impl;
};

} // namespace superdex::control
