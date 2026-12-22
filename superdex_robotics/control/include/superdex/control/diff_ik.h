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

#include <superdex/control/acceleration_qp.h>
#include <superdex/control/collision_geometry.h>
#include <superdex/control/reference.h>
#include <superdex/control/robot_model.h>

#include <Eigen/Core>

#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace superdex::control {

/* @brief One differential-IK task: bring a model frame to a target pose. */
struct DiffIkTaskConfig {
  /* Any model frame; add offset frames (e.g. a tool point) through RobotModelConfig::frames. */
  std::string frame;
  /* W, per axis, nonnegative. [1/m^2], [1/rad^2] up to a common scale */
  Eigen::Vector3d positionWeight = Eigen::Vector3d::Ones();
  Eigen::Vector3d orientationWeight = Eigen::Vector3d::Ones();
  /* alpha [1/s], positive: with the task fully achieved, its error decays as exp(-alpha t). */
  double gain = 1.0;
};

/* @brief How v slows down toward a position limit. */
enum class DiffIkJointLimitMode {
  /* The bound on v falls linearly to zero over the influence distance. */
  Damper,
  /* q_d may cover a fixed fraction of the remaining range per solve. */
  OneStep,
};

/* @brief How the streamed reference moves between solves. */
enum class DiffIkVelocityHold {
  /* dq_ref ramps from the previous solve's v to the new one over a solve period. */
  FirstOrder,
  /* dq_ref is the last solve's v. */
  ZeroOrder,
};

/* @brief Whether collision rows keep body pairs apart, and how they bound the approach. */
enum class DiffIkCollisionMode {
  Off,
  /* The approach speed falls linearly to zero between the influence and safety distances. */
  Damper,
  /* Each solve may close a pair's gap down to the safety distance. */
  OneStep,
};

/* @brief Which differential-IK formulation turns the targets into the joint reference. */
enum class DiffIkFormulation {
  /* A velocity per solve, held between solves (this class's comment). */
  Velocity,
  /* A jerk per solve on the command state (q, v, a), streamed as the exact cubic between solves,
   * with the jerk, acceleration, velocity and braking limits inside the QP (JerkDiffIk). */
  Jerk,
};

/* @brief The jerk formulation's settings (DiffIkFormulation::Jerk); see JerkDiffIk. */
struct DiffIkJerkConfig {
  /* j_max and a_max per controlled joint [rad/s^3], [rad/s^2]; required with the jerk
   * formulation. */
  Eigen::VectorXd maxJerk;
  Eigen::VectorXd maxAcceleration;
  /* omega [rad/s] of each task's critically damped error dynamics; 0 uses the task's gain. */
  double taskFrequency = 20.0;
  /* In [0, 1]: how much of the target's acceleration the tasks feed forward. Below 1 the
   * reference follows the target through the critically damped error dynamics. The target's twist
   * is still fed forward, so jitter the target carries well above omega (teleop jitter at frequency
   * W [rad/s]) is attenuated to first order, |X_ref / X_target| ~ 2 omega / W, at the cost of lag.
   */
  double targetAccelerationGain = 1.0;
  /* omega_p [rad/s] of the posture's in the tasks' nullspace; 0 uses the posture gain. */
  double postureFrequency = 0.0;
  /* Regularisers on j and on a+ (relative to the tasks' acceleration residuals). */
  double jerkWeight = 1e-8;
  double accelerationWeight = 1e-4;
  /* lambda_l >= 0: within DiffIkJointLimitConfig::influence of a margin, a joint's velocity is
   * damped as lambda ||a+ + 2 omega v+||^2 is, with weight lambda_l ((d_i - d) / d_i)^2 at gap d,
   * steering the tasks onto the other joints as DiffIk's damper does; 0 is off. */
  double limitDamping = 0.0;
  /* beta in (0, 1]: the braking certificates use beta a_max and beta j_max. */
  double brakingScale = 0.9;
  /* The command state jumps to the measured state (and the jump is counted) when a controlled
   * joint trails its command by more than this [rad]; infinity never re-anchors. */
  double reanchorThreshold = std::numeric_limits<double>::infinity();
  /* With DiffIkCollisionConfig::fastApproachRows, which far pairs get a row. True: those within
   * the distance their braking needs to reach the damper's line, v^2 / (2 a_b) + v a_b / (2 j_b) +
   * a_b / (2 w^2) + fastApproachMargin, v the closing speed at the command state and a_b, j_b the
   * braking the jerk and acceleration bounds allow along the pair (half of beta sum_j |r_j|
   * a_max_j, the same with j_max), w = xi / (phi_i - phi_s). False: those with phi_dot + w (phi -
   * phi_s) < xi (a constant margin of xi on the damper). */
  bool brakingActivation = true;
  /* [m] added to the braking distance. */
  double fastApproachMargin = 0.01;
  /* [m]: the farthest gap at which a far pair is measured and can be admitted (at least phi_i). It
   * bounds the collision work; 0.5 m covers the braking distance of pairs closing at about 2 m/s.
   */
  double fastApproachReach = 0.5;
  /* With DiffIkCollisionConfig::rowPerFramePair, also give each frame pair's other body pairs
   * within phi_i a row of their own, in the rows every frame pair's closest leaves free: a
   * second-order row holds its pair's gap only if it constrains that pair at every solve. */
  bool closePairRows = false;
};

/* @brief The posture pursued in the tasks' nullspace. */
struct DiffIkPostureConfig {
  /* W_p per controlled joint, nonnegative; empty is zero (no posture term). It pulls the
   * redundancy toward the posture target in the tasks' nullspace only, so it never biases a task;
   * without it, a redundant arm can drift along its nullspace over long motions. */
  Eigen::VectorXd weight;
  double gain = 1.0; /* alpha_p [1/s], nonnegative */
  /* Apply the term only on solves that follow one with collision rows active, so commands with no
   * row active stay those without a posture term; the pull then helps an arm steered by the rows
   * keep away from the joint limits it would lock up on. */
  bool whileRowsActive = false;
};

/* @brief A limit on two joints together, slope |q_first| + |q_second| <= intercept (the CCS-696
 * wrist: Link7 meets Link5 beyond it, and its driver walls it off). Its distance is
 * h = intercept - slope |q_first| - |q_second| [rad of q_second]; one QP row keeps h >= margin, its
 * approach slowed within influence of the line as a collision row's (DiffIkCollisionConfig: the
 * damper, or the jerk formulation's second-order row with a slack). */
struct DiffIkJointCoupling {
  int32_t first = 0; /* controlled-joint indices, distinct */
  int32_t second = 1;
  double intercept = 0.0; /* [rad], above margin */
  double slope = 1.0; /* positive */
  double margin = 0.0; /* [rad], nonnegative: h kept free */
  double influence = 0.1; /* [rad], above margin: the rate is bounded below this h */
  double maxApproachSpeed =
      1.0; /* [rad/s], positive: the largest dh/dt toward the line, at h = influence */
};

/* @brief A coupling's distance at q and its gradient on its two joints, each joint's side taken
 * from q, or from v where q is zero. */
struct JointCouplingState {
  double distance = 0.0;
  double firstRate = 0.0;
  double secondRate = 0.0;
};

[[nodiscard]] JointCouplingState EvaluateJointCoupling(
    DiffIkJointCoupling const& coupling,
    Eigen::VectorXd const& position,
    Eigen::VectorXd const& velocity);

/* @brief Why couplings do not fit a model with joints controlled joints; empty when they do. */
[[nodiscard]] std::string ValidateJointCouplings(
    std::vector<DiffIkJointCoupling> const& couplings,
    Eigen::Index joints);

/* @brief How v is kept inside the position limits. */
struct DiffIkJointLimitConfig {
  DiffIkJointLimitMode mode = DiffIkJointLimitMode::Damper;
  /* m per controlled joint [rad], kept free inside the model position limits; empty is zero. */
  Eigen::VectorXd margin;
  /* d_infl per controlled joint [rad]: with Damper, v slows down within this distance of the
   * margin. Empty is 0.1 on every joint. */
  Eigen::VectorXd influence;
  /* d_stop [rad], nonnegative and below every d_infl: with Damper, q_d stops this short of the
   * margin. */
  double stopDistance = 0.0025;
  /* k_lim in (0, 1]: with OneStep, the fraction of the remaining range allowed per solve. */
  double oneStepGain = 0.5;
  /* a_max per controlled joint [rad/s^2]; empty disables it. Bounds the change of v between solves
   * and the speed toward a limit (v^2 / 2a + v dt <= d, so the joint can stop inside the margin).
   * Needs the zero-order hold and no collision rows: its step bound can exclude v = 0. */
  Eigen::VectorXd maxAcceleration;
  /* Limits on pairs of joints, a QP row each; empty is none. */
  std::vector<DiffIkJointCoupling> couplings;
};

/* @brief Collision rows between pairs of spheres and capsules. */
struct DiffIkCollisionConfig {
  DiffIkCollisionMode mode = DiffIkCollisionMode::Off;
  /* Evaluated at q_d with the passive joints at their measured positions. */
  CollisionGeometry geometry;
  /* phi_s [m]: the gap the rows keep. */
  double safetyDistance = 0.02;
  /* phi_i [m], above phi_s: pairs closer than this get a row. */
  double influenceDistance = 0.10;
  /* xi [m/s], positive: with Damper, the largest approach speed, reached at phi_i. */
  double maxApproachSpeed = 0.5;
  /* Rows reserved: one per pair (one per frame pair with rowPerFramePair); when more are within
   * phi_i, the closest keep a row. */
  int32_t maxActivePairs = 16;
  /* Give each pair of frames one row, filled by the closest body pair between them, instead of one
   * row per body pair: more bodies on a link then tighten its geometry without taking more rows.
   * With DiffIkJerkConfig::closePairRows the jerk formulation also gives the frame pair's other
   * body pairs within phi_i rows of their own (see JerkDiffIk). */
  bool rowPerFramePair = false;
  /* Before measuring a pair, bound its gap from below by the bounding spheres of its bodies' frames
   * (each encloses every sphere and capsule on its frame), or for a pair with a box by the distance
   * from the other frame's sphere to the box: a pair bounded at phi_i or more cannot get a row and
   * is not measured. Diagnostics' minDistance then covers the measured pairs only. */
  bool cullByFrameSpheres = false;
  /* Also measure every pair at the measured configuration (measured passive joints in both) and
   * give its row the smaller of the two gaps, with q_d's witness points, normal and Jacobian: the
   * safety distance grows by how much closer the trailing robot is than q_d. */
  bool rowsAtMeasured = false;
  /* Extend the damper past phi_i: a pair between phi_i and fastApproachDistance also gets a row
   * when it approaches faster than the damper's bound extended there, xi (phi - phi_s) /
   * (phi_i - phi_s), so the arm starts slowing earlier and more gently. Its approach speed is taken
   * at q_d's current velocity. Such pairs compete for rows with the others, closest first. Damper
   * mode only. */
  bool fastApproachRows = false;
  /* [m], above phi_i: the farthest gap fastApproachRows considers (and culling keeps measuring). */
  double fastApproachDistance = 0.3;
};

/* @brief Optional caps on every task's error: when e_p or e_R exceeds its cap, both are scaled by
 * the same factor, which keeps the direction of motion. */
struct DiffIkErrorCap {
  std::optional<double> translation; /* [m] */
  std::optional<double> rotation; /* [rad] */
};

/* @brief Singularity-adaptive damping. When the smallest singular value sigma of a task's weighted
 * Jacobian W^1/2 J (over its weighted rows) is below threshold eps, lambda_max (1 - (sigma/eps)^2)
 * is added to the damping of the joints that move the task frame. */
struct DiffIkSingularityDamping {
  /* eps; sigma is reported whenever it is positive. */
  double threshold = 0.0;
  /* lambda_max; zero disables the damping. */
  double damping = 0.0;
};

struct DiffIkConfig {
  DiffIkFormulation formulation = DiffIkFormulation::Velocity;
  DiffIkJerkConfig jerk;
  std::vector<DiffIkTaskConfig> tasks;
  /* Solves per second [Hz]. Call Update at a whole multiple of this rate: the bounds assume each
   * solve interval is 1 / solveRate. */
  double solveRate = 200.0;
  DiffIkVelocityHold velocityHold = DiffIkVelocityHold::FirstOrder;
  /* lambda >= 0, Tikhonov on v. Must be positive unless every posture weight is. */
  double damping = 1e-6;
  DiffIkPostureConfig posture;
  DiffIkJointLimitConfig jointLimits;
  /* In (0, 1]: the IK keeps its velocities within this fraction of the model's velocity limits,
   * the position-dependent ones (JointLimits::velocityEnvelope) where the model has them, so a
   * torque loop tracking the reference with some overshoot still stays inside them. */
  double velocityScale = 1.0;
  DiffIkCollisionConfig collision;
  DiffIkErrorCap errorCap;
  DiffIkSingularityDamping singularity;
  /* The active-set solve reads only constraintViolationTolerance; the rest are OSQP's, used only by
   * the offline reference (activeSetSolver false). OSQP's are looser than
   * the shared default (1e-7): with near-parallel collision rows active, as when the arms press
   * together, 1e-7 costs thousands of iterations for about 1e-3 rad/s in v. epsAbs must be at
   * least 10x below constraintViolationTolerance. */
  QpSolverSettings solver{.epsAbs = 1e-6, .epsRel = 1e-6};
  /* The exact dense active-set method (DenseActiveSetQp), the controllers' only solver: controller
   * specs refuse false. A solve it cannot finish fails and the IK holds its command; nothing falls
   * back to OSQP. False solves with OSQP, kept only as an offline reference for tests and tools. */
  bool activeSetSolver = true;
};

struct DiffIkCollisionDiagnostics {
  /* Smallest gap over the pairs [m]. */
  double minDistance = std::numeric_limits<double>::infinity();
  /* minDistance is below the safety distance. */
  bool marginViolated = false;
  /* Pairs (frame pairs with rowPerFramePair) with a row. */
  int32_t activePairs = 0;
  /* Pairs (frame pairs) within the influence distance left without a row. */
  int32_t pairsDropped = 0;
  /* Of those, the ones already closer than the safety distance: close pairs the rows do not hold.
   */
  int32_t droppedBelowSafety = 0;
  /* The tracking monitor: the largest distance between any collision body's core end points at q_d
   * and at the measured configuration [m], and whether it exceeds the safety distance (when it
   * does, rows evaluated at q_d alone no longer bound the robot's gaps). */
  double trackingError = 0.0;
  bool trackingExceedsSafety = false;
  /* Wall time of the last solve's collision work (placing bodies, measuring pairs, building rows)
   * [s]. */
  double seconds = 0.0;
  /* A pair's cores touched, so its normal is the previous one or the direction between the body
   * frames. */
  bool degenerateNormal = false;
  /* Rows given to pairs beyond phi_i by fastApproachRows. */
  int32_t fastApproachPairs = 0;
  /* The last solve's collision work: exact pair distances evaluated (at q_d and, with
   * rowsAtMeasured, at the measured configuration), pairs left unmeasured because a lower bound
   * proves another pair of their frame pair closer, frame Jacobians formed, and point Jacobians
   * formed. */
  int32_t distancesEvaluated = 0;
  int32_t pairsBounded = 0;
  int32_t frameJacobians = 0;
  int32_t pointJacobians = 0;
  /* The factor in (0, 1] v was scaled toward zero by to meet the rows, when the solver stopped
   * short of them; 1 when it met them. */
  double scale = 1.0;
};

/* @brief The last solve's outcome. */
struct DiffIkDiagnostics {
  Status status = Status::Ok;
  QpSolveQuality quality = QpSolveQuality::Solved;
  int32_t iterations = 0;
  double primalResidual = 0.0;
  double dualResidual = 0.0;
  /* Wall time of the last solve's QP [s]. */
  double qpSeconds = 0.0;
  /* Always false: nothing falls back to OSQP. */
  bool osqpFallback = false;
  uint64_t solves = 0;
  /* Total solve attempts executed (both succeeded and failed; excludes held substeps and
   * pre-solve InvalidState rejections). */
  uint64_t solveAttempts = 0;
  /* Time since the previous solve [s]; above 1 / solveRate when Update is not called at a multiple
   * of the solve rate. */
  double solveInterval = 0.0;
  /* Largest task error at the commanded configuration [m], [rad]. */
  double maxPositionError = 0.0;
  double maxOrientationError = 0.0;
  /* |q_d - q| [rad]: how far the measured joints trail the command. */
  double commandDeviation = 0.0;
  /* v is at a joint-limit or velocity bound. */
  bool jointBoundActive = false;
  /* A joint could not meet the acceleration limit without leaving its position or velocity bounds,
   * which took precedence. */
  bool accelerationLimitOverridden = false;
  /* Smallest sigma over the tasks; see DiffIkSingularityDamping. */
  double minSingularValue = std::numeric_limits<double>::infinity();
  DiffIkCollisionDiagnostics collision;
  /* Jerk formulation: solves whose limits left a joint no admissible jerk (that joint then braked
   * as hard as its bounds allow, and the solve reported Status::Infeasible unless the QP failed
   * too), and jumps of the command state to the measured state. */
  uint64_t infeasibleSolves = 0;
  uint64_t reanchors = 0;
  /* Jerk formulation: collision rows the solve relaxed (positive slack) because the jerk and
   * acceleration bounds left no jerk that met them. */
  uint64_t collisionRowsRelaxed = 0;
  /* Jerk formulation: solves whose hard collision or coupling rows had no admissible jerk, solved
   * again with a slack on every row (collisionRowsRelaxed and couplingRowsRelaxed count the rows
   * that gave way). */
  uint64_t collisionSlackSolves = 0;
  uint64_t couplingRowsRelaxed = 0;
  /* Jerk formulation: solves more than a period after the last. The command state advances by
   * whole periods only; the cubic past one period is not covered by the limits the solve checked,
   * so call Update at least once a period. */
  uint64_t lateSolves = 0;
};

/* @brief One collision row of the last solve: a'v >= lower, with phi_dot = a'v + b. */
struct DiffIkCollisionRow {
  int32_t pair = 0; /* index into DiffIkCollisionConfig::geometry.pairs */
  /* The row's gap is the measured configuration's (rowsAtMeasured); its witness points, normal
   * and rate stay q_d's. */
  bool atMeasured = false;
  PrimitiveDistance distance;
  /* p_A = c_A - r_A n and p_B = c_B + r_B n, the closest surface points [m]. */
  Eigen::Vector3d witnessA = Eigen::Vector3d::Zero();
  Eigen::Vector3d witnessB = Eigen::Vector3d::Zero();
  Eigen::VectorXd rate; /* a */
  double passiveRate = 0.0; /* b */
  double lower = 0.0;
};

// clang-format off
/* @brief Velocity-level, multi-task differential IK (Pink's weighted-task QP) that turns pose
 * targets into a streamed joint reference. It generates references and never commands torque.
 *
 * Every solve period dt = 1 / solveRate it solves, for the joint velocity v_k,
 *
 *     min_v  sum_i ||J_i v - (alpha_i e_i + nu_i)||^2_{W_i}
 *            + ||N (v - alpha_p (q_post - q_d))||^2_{W_p} + lambda ||v||^2
 *     s.t.   joint-limit bounds, |v| <= v_max, and one row per close collision pair
 *
 * with e_i = [p_ref - p; Log(R_ref R^T)] and J_i the frame Jacobian in LOCAL_WORLD_ALIGNED (the
 * OscQpController conventions), nu_i the target's feed-forward twist, and N = I - Jt^T (Jt Jt^T +
 * lambda I)^-1 Jt the projector onto the nullspace of the tasks' rows with a nonzero weight.
 *
 * Joint limits, with d+ = q_max - m - q_d and d- = q_d - q_min - m:
 *     Damper    v <= v_max s(d+),  v >= -v_max s(d-),  s(d) = clamp((d - d_stop) / (d_infl - d_stop), 0, 1)
 *     OneStep   v <= min(v_max, k_lim d+ / dt), and symmetric;
 *               with the first-order hold, v_k <= 2 k_lim d+ / dt - v_k-1
 *
 * Collision rows, for a pair with gap phi, normal n, and witness points p_A = c_A - r_A n and
 * p_B = c_B + r_B n: with the point Jacobians J_P = J_v - [p - p_frame]x J_w split into controlled
 * and passive columns, a = n'(J_PA - J_PB) and b = n'(J_PA - J_PB)_passive dq_passive, so
 * phi_dot = a'v + b. The closest maxActivePairs pairs within phi_i get a row (with
 * rowPerFramePair, frame pairs, each filled by its closest body pair):
 *     Damper    a'v >= min(0, -xi max(phi - phi_s, 0) / (phi_i - phi_s) - b)
 *     OneStep   a'v >= min(0, (phi_s - phi) / dt - b);
 *               with the first-order hold, a'v_k >= min(0, 2 (phi_s - phi) / dt - a'v_k-1 - 2b)
 *
 * Every joint bound and row admits v = 0, so the QP is always feasible (the acceleration limit is
 * the one exception, and it is rejected with collision rows).
 *
 * Kinematics are evaluated at the commanded q_d, with the passive joints at their measured values,
 * and q_d integrates the reference; the measured controlled joints enter only at Reset. Between
 * solves, with tau = t - t_k:
 *     FirstOrder   dq_ref = v_k-1 + (v_k - v_k-1) tau / dt,  ddq_ref = (v_k - v_k-1) / dt,
 *                  q_ref = q_d + v_k-1 tau + (v_k - v_k-1) tau^2 / 2 dt  (then v_k after tau = dt)
 *     ZeroOrder    dq_ref = v_k,  q_ref = q_d + v_k tau,  ddq_ref = 0
 * so q_d advances by the trapezoid rule (first order) or Euler (zero order). Feed the reference to
 * JointSpaceController::SetReference in setpoint mode with velocity feed-forward on. No heap
 * allocation after Create. */
// clang-format on
class JerkDiffIk;

class DiffIk {
 public:
  /* @brief Returns null and sets error when the configuration does not fit the model. */
  [[nodiscard]] static std::unique_ptr<DiffIk>
  Create(std::shared_ptr<RobotModel const> model, DiffIkConfig const& config, std::string& error);
  ~DiffIk();
  DiffIk(DiffIk const&) = delete;
  DiffIk& operator=(DiffIk const&) = delete;
  DiffIk(DiffIk&&) = delete;
  DiffIk& operator=(DiffIk&&) = delete;

  /* @brief q_d = measured q and v_k = v_k-1 = 0; every target holds its frame's current pose (with
   * no twist), the posture target is the measured q, and the warm start and collision rows clear.
   * Returns InvalidState, changing nothing, when measured does not fit the model. */
  [[nodiscard]] Status Reset(RobotState const& measured);
  /* @brief As Reset, with the command state moving at velocity and acceleration (per controlled
   * joint): JerkDiffIk::Reset. Returns InvalidConfig for the velocity formulation. */
  [[nodiscard]] Status Reset(
      RobotState const& measured,
      Eigen::VectorXd const& velocity,
      Eigen::VectorXd const& acceleration);

  /* @brief Target pose of task in the model root frame, with an optional feed-forward twist
   * [linear; angular] (LOCAL_WORLD_ALIGNED at the frame origin), and its rate, which only the jerk
   * formulation uses. They apply until the next SetTarget; the target does not move with them. */
  [[nodiscard]] Status SetTarget(
      int32_t task,
      pinocchio::SE3 const& pose,
      Vector6d const& twist = Vector6d::Zero(),
      Vector6d const& acceleration = Vector6d::Zero());
  [[nodiscard]] Status SetPostureTarget(Eigen::VectorXd const& position);
  /* @brief Every task's gain (alpha_p [1/s]), from the next solve. Returns InvalidConfig, changing
   * nothing, unless gain is finite and positive. Real-time safe. */
  [[nodiscard]] Status SetGain(double gain);
  /* @brief Jerk formulation only (JerkDiffIk::RestartCommand); InvalidConfig with the velocity
   * formulation. */
  [[nodiscard]] Status RestartCommand(
      Eigen::VectorXd const& position,
      Eigen::VectorXd const& velocity,
      Eigen::VectorXd const& acceleration,
      Eigen::Array<bool, Eigen::Dynamic, 1> const& locked);

  /* @brief Call at a multiple of the solve rate. Solves once a solve period has passed since the
   * last solve (and first after Reset), then writes the reference at measured.time. On a failed
   * solve v = 0 (q_d holds), the warm start clears, and the status is returned. */
  [[nodiscard]] Status Update(RobotState const& measured, JointReference& out);

  [[nodiscard]] DiffIkDiagnostics const& Diagnostics() const;
  [[nodiscard]] DiffIkConfig const& Config() const;
  [[nodiscard]] int32_t TaskCount() const;
  /* @brief Task frame pose at the commanded configuration of the last solve (identity before the
   * first Reset). */
  [[nodiscard]] pinocchio::SE3 const& TaskPose(int32_t task) const;
  /* @brief q_d, v_k, and v_k-1 at the last solve. */
  [[nodiscard]] Eigen::VectorXd const& CommandedPosition() const;
  [[nodiscard]] Eigen::VectorXd const& Velocity() const;
  [[nodiscard]] Eigen::VectorXd const& PreviousVelocity() const;
  /* @brief The collision rows of the last solve; the first Diagnostics().collision.activePairs are
   * in use. */
  [[nodiscard]] std::vector<DiffIkCollisionRow> const& CollisionRows() const;
  /* @brief The index of collision body `name` for SetCollisionBodyPose when it is on "world";
   * nullopt for an unknown body or one on a model frame. */
  [[nodiscard]] std::optional<int32_t> FindCollisionBody(std::string_view name) const;
  /* @brief Places world collision body `body` (FindCollisionBody) at `pose` in the model root
   * frame, as its geometry declares it: the declared coordinates are taken in the pose's frame.
   * It holds until the next call. InvalidConfig, changing nothing, for any other index or a pose
   * that is not finite. Real-time safe. */
  [[nodiscard]] Status SetCollisionBodyPose(int32_t body, pinocchio::SE3 const& pose);
  /* @brief The jerk formulation's solver, or null with the velocity formulation. */
  [[nodiscard]] JerkDiffIk const* Jerk() const {
    return _jerk.get();
  }

 private:
  struct Impl;
  explicit DiffIk(std::unique_ptr<Impl> impl);
  explicit DiffIk(std::unique_ptr<JerkDiffIk> jerk);

  std::unique_ptr<Impl> _impl;
  /* Set instead of _impl with DiffIkFormulation::Jerk; every method delegates to it. */
  std::unique_ptr<JerkDiffIk> _jerk;
};

} // namespace superdex::control
