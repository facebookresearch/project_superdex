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

#include <superdex/control/jerk_diff_ik.h>

#include "collision_pairs.h"

#include <superdex/control/dense_qp.h>

#include <superdex/control/trajectory_id.h>

SUPERDEX_CONTROL_PINOCCHIO_INCLUDES_BEGIN
#include <pinocchio/spatial/explog.hpp>
#include <pinocchio/spatial/skew.hpp>
SUPERDEX_CONTROL_PINOCCHIO_INCLUDES_END

#include <Eigen/Cholesky>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <optional>
#include <set>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace superdex::control {
namespace {

// A solve is due once this little short of a full period has passed: more than the rounding of
// epoch timestamps (2.4e-7 s at 1.8e9 s), less than any control step.
constexpr double kPeriodSlack = 1e-6;
// A bound counts as active in diagnostics when j is this close to it, relative to j_max.
constexpr double kActiveFraction = 1e-6;
// Floor on the regularization of the task Gram matrix in the posture projector (as in DiffIk).
constexpr double kProjectorRegularization = 1e-9;
// Roundoff the viability tests allow a state already on a bound [rad], [rad/s]: without it, a
// joint resting exactly on a bound, whose velocity rounds to +1e-16, would find no admissible jerk.
// The bounds themselves are found allowing only the state's own excess (SetBounds), so a step never
// spends it.
constexpr double kViabilityTolerance = 1e-9;
// joint_limits.influence when it is empty [rad] (as DiffIk).
constexpr double kDefaultInfluence = 0.1;
// Cost of a collision row's slack, per unit of phi_ddot violation squared, relative to a unit task
// weight: rows give way only where the jerk and acceleration bounds leave no admissible jerk.
constexpr double kCollisionSlackWeight = 1e5;
// The scaled slacks' cost over a task's at j_max (see the constructor).
constexpr double kSlackDominance = 100.0;
// A slack above this [m/s^3] counts as a relaxed row in diagnostics.
constexpr double kSlackTolerance = 1e-6;
// Below this core distance [m] the normal's turning rate is not defined (as the kernels' 1e-9).
constexpr double kCoreDistanceFloor = 1e-9;
// Halvings of a joint's jerk interval (at most 2 j_max wide) when bounding it: 2^-50 j_max.
constexpr int32_t kBisectionIterations = 50;
// BoundedBrakingAdmission's margins: on the rate estimate, relative to its scale (both rates round
// within a few 1e-16 of it), and on the braking distance, relative and absolute [m].
constexpr double kRateTolerance = 1e-12;
constexpr double kDecideTolerance = 1e-6;
constexpr double kDecideFloor = 1e-9;

bool IsPositive(double value) {
  return std::isfinite(value) && value > 0.0;
}

bool IsNonnegative(double value) {
  return std::isfinite(value) && value >= 0.0;
}

bool IsPositiveJointVector(Eigen::VectorXd const& value, Eigen::Index joints) {
  return value.size() == joints && value.allFinite() && (value.array() > 0.0).all();
}

Eigen::VectorXd PerJoint(Eigen::VectorXd const& value, Eigen::Index joints, double fallback) {
  return value.size() == 0 ? Eigen::VectorXd::Constant(joints, fallback) : value;
}

bool IsValidPose(pinocchio::SE3 const& pose) {
  Eigen::Matrix3d const& rotation = pose.rotation();
  return pose.translation().allFinite() && rotation.allFinite() &&
      (rotation.transpose() * rotation - Eigen::Matrix3d::Identity()).norm() < 1e-6 &&
      rotation.determinant() > 0.0;
}

/* DiffIk's rules for the bodies and pairs: unique names, positive sizes, unit box rotations, at
 * least one pair, and no pair of two boxes (BodyDistance has no box-box kernel). */
std::string ValidateGeometry(CollisionGeometry const& geometry) {
  std::set<std::string, std::less<>> names;
  std::set<std::string, std::less<>> boxes;
  for (CollisionBody const& body : geometry.bodies) {
    bool const box = body.shape == CollisionShape::Box;
    bool const sized = box ? body.halfExtents.allFinite() && body.halfExtents.minCoeff() > 0.0 &&
            std::abs(body.rotation.norm() - 1.0) <= 1e-6 && body.start == body.end
                           : IsPositive(body.radius);
    if (!sized || !body.start.allFinite() || !body.end.allFinite() ||
        !names.insert(body.name).second) {
      return "DiffIk collision body '" + body.name +
          "' needs a unique name, finite points, and a positive radius (a box: positive half "
          "extents and a unit rotation)";
    }
    if (box) {
      boxes.insert(body.name);
    }
  }
  if (geometry.pairs.empty()) {
    return "DiffIk collision needs at least one pair";
  }
  for (CollisionPair const& pair : geometry.pairs) {
    if (boxes.count(pair.first) != 0 && boxes.count(pair.second) != 0) {
      return "DiffIk collision pair (" + pair.first + ", " + pair.second +
          ") has two boxes; box-box distance is not supported";
    }
  }
  return {};
}

std::string ValidateConfig(DiffIkConfig const& config, RobotModel const& model) {
  Eigen::Index const joints = model.ControlledCount();
  DiffIkJerkConfig const& jerk = config.jerk;
  if (!IsPositive(config.solveRate)) {
    return "DiffIk solve_rate must be finite and positive";
  }
  if (config.tasks.empty()) {
    return "DiffIk needs at least one task";
  }
  for (DiffIkTaskConfig const& task : config.tasks) {
    if (!task.positionWeight.allFinite() || !task.orientationWeight.allFinite() ||
        (task.positionWeight.array() < 0.0).any() || (task.orientationWeight.array() < 0.0).any() ||
        !IsPositive(task.gain)) {
      return "DiffIk task weights must be finite and nonnegative, and gains positive";
    }
  }
  if (!IsPositiveJointVector(jerk.maxJerk, joints) ||
      !IsPositiveJointVector(jerk.maxAcceleration, joints)) {
    return "the jerk formulation needs max_jerk and max_acceleration, one finite, positive value "
           "per controlled joint";
  }
  if (!std::isfinite(jerk.targetAccelerationGain) || jerk.targetAccelerationGain < 0.0 ||
      jerk.targetAccelerationGain > 1.0) {
    return "jerk target_acceleration_gain must be in [0, 1]";
  }
  if (!IsNonnegative(jerk.limitDamping)) {
    return "jerk limit_damping must be finite and nonnegative";
  }
  if (!IsNonnegative(jerk.taskFrequency) || !IsNonnegative(jerk.postureFrequency) ||
      !IsNonnegative(jerk.jerkWeight) || !IsNonnegative(jerk.accelerationWeight) ||
      !IsNonnegative(config.damping)) {
    return "jerk task_frequency, posture_frequency and the weights must be finite and nonnegative";
  }
  if (!std::isfinite(jerk.brakingScale) || jerk.brakingScale <= 0.0 || jerk.brakingScale > 1.0) {
    return "jerk braking_scale must be in (0, 1]";
  }
  if (std::isnan(jerk.reanchorThreshold) || jerk.reanchorThreshold <= 0.0) {
    return "jerk reanchor_threshold must be positive";
  }
  if (!std::isfinite(jerk.fastApproachReach) || !(jerk.fastApproachMargin >= 0.0)) {
    return "Jerk DiffIk needs a finite fast-approach reach and a nonnegative fast-approach margin";
  }
  if (jerk.jerkWeight <= 0.0 && jerk.accelerationWeight <= 0.0) {
    return "the jerk formulation needs a positive jerk_weight or acceleration_weight";
  }
  DiffIkPostureConfig const& posture = config.posture;
  if (posture.weight.size() != 0 &&
      (posture.weight.size() != joints || !posture.weight.allFinite() ||
       (posture.weight.array() < 0.0).any() || !IsNonnegative(posture.gain))) {
    return "DiffIk posture weight must be empty or one nonnegative value per joint, and its gain "
           "nonnegative";
  }
  Eigen::VectorXd const& margin = config.jointLimits.margin;
  JointLimits const& limits = model.Limits();
  if (margin.size() != 0 &&
      (margin.size() != joints || !margin.allFinite() || (margin.array() < 0.0).any() ||
       ((limits.positionLower + margin).array() >= (limits.positionUpper - margin).array())
           .any())) {
    return "DiffIk joint-limit margin must be empty or one nonnegative value per joint that "
           "leaves part of each position range free";
  }
  Eigen::VectorXd const& influence = config.jointLimits.influence;
  if (influence.size() != 0 &&
      (influence.size() != joints || !influence.allFinite() || (influence.array() <= 0.0).any())) {
    return "DiffIk joint-limit influence must be empty or one positive value per joint";
  }
  if (!limits.velocity.allFinite() || (limits.velocity.array() <= 0.0).any()) {
    return "the jerk formulation needs finite, positive model velocity limits";
  }
  if (std::string error = ValidateJointCouplings(config.jointLimits.couplings, joints);
      !error.empty()) {
    return error;
  }
  if (!std::isfinite(config.velocityScale) || config.velocityScale <= 0.0 ||
      config.velocityScale > 1.0) {
    return "DiffIk velocity scale must be in (0, 1]";
  }
  DiffIkCollisionConfig const& collision = config.collision;
  if (collision.mode == DiffIkCollisionMode::OneStep) {
    return "the jerk formulation's collision rows are second order: collision mode must be off "
           "or damper";
  }
  if (collision.mode == DiffIkCollisionMode::Damper &&
      (!IsPositive(collision.safetyDistance) ||
       !(collision.influenceDistance > collision.safetyDistance) ||
       !std::isfinite(collision.influenceDistance) || !IsPositive(collision.maxApproachSpeed) ||
       collision.maxActivePairs <= 0)) {
    return "DiffIk collision needs 0 < safety_distance < influence_distance, a positive "
           "max_approach_speed and max_active_pairs";
  }
  if (collision.mode != DiffIkCollisionMode::Off) {
    if (std::string const geometry = ValidateGeometry(collision.geometry); !geometry.empty()) {
      return geometry;
    }
  }
  if ((config.errorCap.translation && !IsPositive(*config.errorCap.translation)) ||
      (config.errorCap.rotation && !IsPositive(*config.errorCap.rotation))) {
    return "DiffIk error caps must be finite and positive";
  }
  return {};
}

/* A dense QP with a box on every variable and up to a fixed number of dense rows:
 * min 1/2 x'Hx + g'x s.t. lower <= x <= upper and r_k'x >= b_k for the rows in use (the others
 * are cleared), solved exactly by a dual active-set method in scaled variables x = D y. */
class RowQp {
 public:
  struct Result {
    Status status = Status::Ok;
    QpSolveQuality quality = QpSolveQuality::Failed;
    int32_t iterations = 0;
    double primalResidual = 0.0;
    double dualResidual = 0.0;
  };

  RowQp(Eigen::Index variables, Eigen::Index rows)
      : _n(variables),
        _rowCount(rows),
        _qp(variables, 2 * variables + rows),
        _lower(Eigen::VectorXd::Zero(variables)),
        _upper(Eigen::VectorXd::Zero(variables)),
        _rows(Eigen::MatrixXd::Zero(rows, variables)),
        _rowLower(Eigen::VectorXd::Constant(rows, -kUnbounded)),
        _solution(Eigen::VectorXd::Zero(variables)),
        _hessian(Eigen::MatrixXd::Zero(variables, variables)),
        _gradient(Eigen::VectorXd::Zero(variables)),
        _scale(Eigen::VectorXd::Ones(variables)) {
    // Columns: y >= lower / D, then -y >= -upper / D, then the rows.
    _qp.Constraints().setZero();
    _qp.Constraints().leftCols(variables).setIdentity();
    _qp.Constraints().middleCols(variables, variables) =
        -Eigen::MatrixXd::Identity(variables, variables);
    _qp.DeclareBoxColumns();
  }

  Eigen::MatrixXd& Hessian() {
    return _hessian;
  }
  Eigen::VectorXd& Gradient() {
    return _gradient;
  }

  void SetBox(Eigen::VectorXd const& lower, Eigen::VectorXd const& upper) {
    _lower = lower;
    _upper = upper;
  }

  /* D: positive, the size each variable is expected to take. */
  void SetScale(Eigen::VectorXd const& scale) {
    _scale = scale;
  }

  /* Row k: coefficients'x >= lower. */
  void SetRow(Eigen::Index row, Eigen::Ref<Eigen::VectorXd const> coefficients, double lower) {
    _rows.row(row) = coefficients.transpose();
    _rowLower[row] = lower;
  }

  /* Row k imposes nothing. */
  void ClearRow(Eigen::Index row) {
    _rows.row(row).setZero();
    _rowLower[row] = -kUnbounded;
  }

  /* The minimizer of the last successful Solve, inside the box. */
  [[nodiscard]] Eigen::VectorXd const& Solution() const {
    return _solution;
  }

  [[nodiscard]] Result Solve() {
    Result result;
    // In y = D^-1 x: H_y = D H D, g_y = D g, box / D, rows R D; normalized by the cost scale.
    Eigen::MatrixXd& hessian = _qp.Hessian();
    hessian.noalias() = _scale.asDiagonal() * _hessian * _scale.asDiagonal();
    double const costScale = std::max(
        hessian.diagonal().maxCoeff(), _scale.cwiseProduct(_gradient).cwiseAbs().maxCoeff());
    if (!(costScale > 0.0) || !std::isfinite(costScale)) {
      result.status = Status::InvalidState;
      return result;
    }
    hessian /= costScale;
    _qp.Gradient() = _scale.cwiseProduct(_gradient) / costScale;
    _qp.Bounds().head(_n) = _lower.cwiseQuotient(_scale);
    _qp.Bounds().segment(_n, _n) = -_upper.cwiseQuotient(_scale);
    _qp.Constraints().rightCols(_rowCount).noalias() = (_rows * _scale.asDiagonal()).transpose();
    _qp.Bounds().tail(_rowCount) = _rowLower;
    DenseActiveSetQp::Result const solved = _qp.Solve();
    result.iterations = solved.iterations;
    result.status = solved.status;
    if (result.status != Status::Ok) {
      return result;
    }
    result.quality = QpSolveQuality::Solved;
    _solution = _scale.cwiseProduct(_qp.Solution()).cwiseMax(_lower).cwiseMin(_upper);
    return result;
  }

 private:
  static constexpr double kUnbounded = std::numeric_limits<double>::infinity();

  Eigen::Index _n;
  Eigen::Index _rowCount;
  DenseActiveSetQp _qp;
  Eigen::VectorXd _lower;
  Eigen::VectorXd _upper;
  Eigen::MatrixXd _rows;
  Eigen::VectorXd _rowLower;
  Eigen::VectorXd _solution;
  Eigen::MatrixXd _hessian;
  Eigen::VectorXd _gradient;
  Eigen::VectorXd _scale;
};

/* q(t) - q(0) of a constant-jerk segment. */
double Displacement(double v, double a, double j, double t) {
  return t * (v + t * (a / 2.0 + t * j / 6.0));
}

struct SegmentExtent {
  double distance = 0.0;
  double peakVelocity = 0.0;
};

/* The largest displacement (at least 0) and velocity over [0, period] of a constant-jerk segment:
 * at its ends, where v crosses zero, and where a does. */
SegmentExtent SegmentPeaks(double v, double a, double j, double period) {
  SegmentExtent extent{
      .distance = std::max(0.0, Displacement(v, a, j, period)),
      .peakVelocity = std::max(v, v + period * (a + period * j / 2.0))};
  auto const consider = [&](double t) {
    if (t > 0.0 && t < period) {
      extent.distance = std::max(extent.distance, Displacement(v, a, j, t));
    }
  };
  if (j == 0.0) {
    if (a != 0.0) {
      consider(-v / a);
    }
    return extent;
  }
  double const turn = -a / j;
  if (turn > 0.0 && turn < period) {
    extent.peakVelocity = std::max(extent.peakVelocity, v + turn * (a + turn * j / 2.0));
  }
  double const discriminant = a * a - 2.0 * j * v;
  if (discriminant >= 0.0) {
    double const root = std::sqrt(discriminant);
    consider((-a - root) / j);
    consider((-a + root) / j);
  }
  return extent;
}

/* One side's velocity bound along a joint's path, in that side's coordinates (x the displacement
 * toward the side's end of the range from the step's start, velocities positive toward it):
 * scale min(v, max(0, -offset + sqrt(gain (room - x)))), room the distance to the envelope's end
 * position; scale v without an envelope (JointLimits::velocityEnvelope). */
struct SideEnvelope {
  double cap = 0.0; /* scale v */
  double scale = 1.0;
  bool shaped = false;
  double gain = 0.0;
  double offset = 0.0;
  double room = 0.0;

  [[nodiscard]] double Bound(double x) const {
    if (!shaped) {
      return cap;
    }
    double const curve = -offset + std::sqrt(std::max(0.0, gain * (room - x)));
    return std::min(cap, scale * std::max(0.0, curve));
  }

  /* Whether braking at constant deceleration A from velocity v at x keeps within the bound until it
   * stops, as the per-step test sees it: each step of period dt from velocity u must have u under
   * the bound one step ahead, at s(u) + u dt, which is past the step's farthest point, with s(u) =
   * x + (v^2 - u^2) / 2A where the braking passes u. Tested for every u in [0, v], not only at the
   * step grid, so a later solve's test of its own step and tail, a part of this one, passes too
   * (recursive feasibility). With u <= scale (sqrt(gain (room - s(u) - u dt)) - offset), squared,
   * that is h(u) = alpha u^2 + b u + c0 <= 0, alpha = 1 / scale^2 - gain / 2A, b = 2 offset / scale
   * + gain dt, c0 = offset^2 - gain (room - x) + gain v^2 / 2A: a quadratic whose largest value on
   * [0, v] is at an end or, when alpha < 0, at its vertex. */
  [[nodiscard]] bool
  TailWithin(double x, double v, double deceleration, double period, double tolerance) const {
    if (v <= 0.0) {
      return true;
    }
    if (v > cap + tolerance) {
      return false;
    }
    if (!shaped) {
      return true;
    }
    double const alpha = 1.0 / (scale * scale) - gain / (2.0 * deceleration);
    double const b = 2.0 * offset / scale + gain * period;
    double const c0 = offset * offset - gain * (room - x) + gain * v * v / (2.0 * deceleration);
    auto const h = [&](double u) { return (alpha * u + b) * u + c0; };
    double worst = std::max(h(0.0), h(v));
    if (alpha < 0.0) {
      double const vertex = -b / (2.0 * alpha);
      if (vertex > 0.0 && vertex < v) {
        worst = std::max(worst, h(vertex));
      }
    }
    return worst <= tolerance;
  }
};

/* Whether a joint at x with velocity v and acceleration a (side coordinates) stays within the
 * envelope while it brakes as BrakingExtent does: each constant-jerk step's peak velocity against
 * the bound at the step's farthest point (the bound falls with x), then the constant-deceleration
 * tail with the same one-step look-ahead (SideEnvelope::TailWithin). */
bool BrakingWithin(
    SideEnvelope const& envelope,
    double x,
    double velocity,
    double acceleration,
    double maxAcceleration,
    double maxJerk,
    double period,
    double tolerance) {
  double v = velocity;
  double a = acceleration;
  int32_t const steps =
      2 + static_cast<int32_t>(std::ceil(std::max(a + maxAcceleration, 0.0) / (maxJerk * period)));
  for (int32_t step = 0; step < steps && (v > 0.0 || a > 0.0); ++step) {
    if (a <= -maxAcceleration) {
      break;
    }
    double const reach = (-maxAcceleration - a) / period;
    double const jerk = std::max(-maxJerk, reach);
    SegmentExtent const segment = SegmentPeaks(v, a, jerk, period);
    if (segment.peakVelocity > envelope.Bound(x + segment.distance) + tolerance) {
      return false;
    }
    x += Displacement(v, a, jerk, period);
    v += period * (a + period * jerk / 2.0);
    a = jerk == reach ? -maxAcceleration : a + period * jerk;
  }
  return envelope.TailWithin(x, v, maxAcceleration, period, tolerance);
}

struct Task {
  FrameId frame;
  pinocchio::SE3 target = pinocchio::SE3::Identity();
  Vector6d twist = Vector6d::Zero();
  Vector6d acceleration = Vector6d::Zero();
  pinocchio::SE3 pose = pinocchio::SE3::Identity();
};

} // namespace

std::optional<bool> BoundedBrakingAdmission(
    Eigen::VectorXd const& estimate,
    Eigen::VectorXd const& scale,
    double gap,
    double closing,
    double w,
    DiffIkJerkConfig const& jerk) {
  // |r_j| lies in [|e_j| - t s_j, |e_j| + t s_j], and the braking acceleration and jerk, half of
  // beta sum_j |r_j| a_max_j (j_max_j), in the sums of the ends.
  double aLow = 0.0;
  double aHigh = 0.0;
  double jLow = 0.0;
  double jHigh = 0.0;
  for (Eigen::Index joint = 0; joint < estimate.size(); ++joint) {
    double const slack = kRateTolerance * scale[joint];
    double const low = std::max(std::abs(estimate[joint]) - slack, 0.0);
    double const high = std::abs(estimate[joint]) + slack;
    aLow += low * jerk.maxAcceleration[joint];
    aHigh += high * jerk.maxAcceleration[joint];
    jLow += low * jerk.maxJerk[joint];
    jHigh += high * jerk.maxJerk[joint];
  }
  double const half = 0.5 * jerk.brakingScale;
  aLow *= half;
  aHigh *= half;
  jLow *= half;
  jHigh *= half;
  if (!(closing > 0.0) || !(aLow > 0.0) || !(jLow > 0.0)) {
    return std::nullopt;
  }
  // Admitted's distance falls with a in its first term and rises in the others, and falls with j.
  double const farthest = closing * closing / (2.0 * aLow) + closing * aHigh / (2.0 * jLow) +
      aHigh / (2.0 * w * w) + jerk.fastApproachMargin;
  double const nearest = closing * closing / (2.0 * aHigh) + closing * aLow / (2.0 * jHigh) +
      aLow / (2.0 * w * w) + jerk.fastApproachMargin;
  if (gap > farthest * (1.0 + kDecideTolerance) + kDecideFloor) {
    return false;
  }
  if (gap < nearest * (1.0 - kDecideTolerance) - kDecideFloor) {
    return true;
  }
  return std::nullopt;
}

void SampleJerkSegment(
    JerkSegment const& segment,
    double tau,
    Eigen::VectorXd& position,
    Eigen::VectorXd& velocity,
    Eigen::VectorXd& acceleration) {
  double const tau2 = tau * tau;
  position = segment.position + tau * segment.velocity + (tau2 / 2.0) * segment.acceleration +
      (tau2 * tau / 6.0) * segment.jerk;
  velocity = segment.velocity + tau * segment.acceleration + (tau2 / 2.0) * segment.jerk;
  acceleration = segment.acceleration + tau * segment.jerk;
}

JerkBrakingExtent BrakingExtent(
    double velocity,
    double acceleration,
    double maxAcceleration,
    double maxJerk,
    double period) {
  JerkBrakingExtent extent{.distance = 0.0, .peakVelocity = velocity};
  double q = 0.0;
  double v = velocity;
  double a = acceleration;
  // Each step brings a closer to -maxAcceleration by maxJerk period or reaches it.
  int32_t const steps =
      2 + static_cast<int32_t>(std::ceil(std::max(a + maxAcceleration, 0.0) / (maxJerk * period)));
  for (int32_t step = 0; step < steps && (v > 0.0 || a > 0.0); ++step) {
    if (a <= -maxAcceleration) {
      break;
    }
    double const reach = (-maxAcceleration - a) / period;
    double const jerk = std::max(-maxJerk, reach);
    SegmentExtent const segment = SegmentPeaks(v, a, jerk, period);
    extent.distance = std::max(extent.distance, q + segment.distance);
    extent.peakVelocity = std::max(extent.peakVelocity, segment.peakVelocity);
    q += Displacement(v, a, jerk, period);
    v += period * (a + period * jerk / 2.0);
    // A step that reaches -maxAcceleration lands on it exactly, not a rounding short of it.
    a = jerk == reach ? -maxAcceleration : a + period * jerk;
  }
  // Holding -maxAcceleration (or less) from here stops within v^2 / 2A.
  extent.distance = std::max(extent.distance, q + std::max(v, 0.0) * v / (2.0 * maxAcceleration));
  return extent;
}

double BrakingJerk(
    double velocity,
    double acceleration,
    double maxAcceleration,
    double maxJerk,
    double period) {
  if (velocity == 0.0 && acceleration == 0.0) {
    return 0.0;
  }
  double const side =
      velocity != 0.0 ? std::copysign(1.0, velocity) : std::copysign(1.0, acceleration);
  double const v0 = side * velocity;
  double const a0 = side * acceleration;
  double const j0 = a0 < 0.0 && v0 <= a0 * a0 / (2.0 * maxJerk)
      ? std::min(maxJerk, -a0 / period)
      : std::max(-maxJerk, (-maxAcceleration - a0) / period);
  return side * j0;
}

struct JerkDiffIk::Impl {
  Impl(
      std::shared_ptr<RobotModel const> const& model,
      DiffIkConfig configValue,
      std::vector<Task> t,
      CollisionPairs collisionPairs)
      : workspace(model),
        config(std::move(configValue)),
        measuredWorkspace(model),
        tasks(std::move(t)),
        collisions(std::move(collisionPairs)),
        joints(model->ControlledCount()),
        period(1.0 / config.solveRate),
        margin(PerJoint(config.jointLimits.margin, joints, 0.0)),
        influence(PerJoint(config.jointLimits.influence, joints, kDefaultInfluence)),
        postureWeight(PerJoint(config.posture.weight, joints, 0.0)),
        hasPosture((postureWeight.array() > 0.0).any()),
        rowCount(collisions.RowCount()),
        couplingCount(static_cast<Eigen::Index>(config.jointLimits.couplings.size())),
        slackCount(rowCount + couplingCount),
        qp(joints + slackCount, slackCount) {
    Eigen::Index const passive = model->PassiveCount();
    auto const taskRows = static_cast<Eigen::Index>(6 * tasks.size());
    commandState.q.setZero(joints);
    commandState.dq.setZero(joints);
    commandState.qPassive.setZero(passive);
    commandState.dqPassive.setZero(passive);
    segment.position.setZero(joints);
    segment.velocity.setZero(joints);
    segment.acceleration.setZero(joints);
    segment.jerk.setZero(joints);
    sampledPosition.setZero(joints);
    sampledVelocity.setZero(joints);
    sampledAcceleration.setZero(joints);
    previousVelocity.setZero(joints);
    freePosition.setZero(joints);
    freeVelocity.setZero(joints);
    postureTarget.setZero(joints);
    lower.setZero(joints + slackCount);
    upper.setZero(joints + slackCount);
    lower.tail(slackCount).setZero();
    upper.tail(slackCount).setConstant(std::numeric_limits<double>::infinity());
    rowCoefficients.setZero(joints + slackCount);
    // Jerks of order j_max; slacks scaled so that their cost is kSlackDominance times a task's at
    // j_max (the solve normalizes by the largest entry, which must not bury the tasks).
    double const dt = period;
    double const taskOmega = TaskFrequency(0);
    double const taskStep = dt + taskOmega * dt * dt + taskOmega * taskOmega * dt * dt * dt / 6.0;
    double const jerkCost = std::pow(taskStep * config.jerk.maxJerk.maxCoeff(), 2.0);
    if (rowCount > 0) {
      DiffIkCollisionConfig const& collision = config.collision;
      double const w =
          collision.maxApproachSpeed / (collision.influenceDistance - collision.safetyDistance);
      slackHessian = SlackHessian(w);
    }
    couplingSlackHessian.resize(couplingCount);
    for (Eigen::Index coupling = 0; coupling < couplingCount; ++coupling) {
      DiffIkJointCoupling const& row = config.jointLimits.couplings[coupling];
      couplingSlackHessian[coupling] =
          SlackHessian(row.maxApproachSpeed / (row.influence - row.margin));
    }
    Eigen::VectorXd scale(joints + slackCount);
    scale << config.jerk.maxJerk,
        Eigen::VectorXd::Constant(rowCount, std::sqrt(kSlackDominance * jerkCost / slackHessian)),
        (kSlackDominance * jerkCost / couplingSlackHessian.array()).sqrt().matrix();
    qp.SetScale(scale);
    effectiveUpper.setZero(joints);
    effectiveLower.setZero(joints);
    lockedJoints.setConstant(joints, false);
    jacobian.setZero(6, joints);
    weightedJacobian.setZero(6, joints);
    stackedJacobian.setZero(taskRows, joints);
    gram.setZero(taskRows, taskRows);
    gramFactorization = Eigen::LDLT<Eigen::MatrixXd>(taskRows);
    gramSolution.setZero(taskRows, joints);
    nullspace.setZero(joints, joints);
    postureScratch.setZero(joints, joints);
    postureMetric.setZero(joints, joints);
    postureAcceleration.setZero(joints);
    residual.setZero(joints);
    rows.resize(static_cast<size_t>(rowCount));
    for (DiffIkCollisionRow& row : rows) {
      row.rate.setZero(joints);
    }
    rowBias.resize(rows.size());
    approachRate.setZero(joints);
    rateEstimate.setZero(joints);
    rateScale.setZero(joints);
    slotUsed.assign(static_cast<size_t>(rowCount), false);
    pointJacobianA.setZero(3, joints);
    pointJacobianB.setZero(3, joints);
    passivePointJacobianA.setZero(3, passive);
    passivePointJacobianB.setZero(3, passive);
  }

  [[nodiscard]] bool FitsModel(RobotState const& state) const {
    RobotModel const& model = workspace.Model();
    return state.q.size() == model.ControlledCount() &&
        state.dq.size() == model.ControlledCount() &&
        state.qPassive.size() == model.PassiveCount() &&
        state.dqPassive.size() == model.PassiveCount() && state.q.allFinite() &&
        state.dq.allFinite() && state.qPassive.allFinite() && state.dqPassive.allFinite() &&
        std::isfinite(state.time);
  }

  [[nodiscard]] Status Reset(
      RobotState const& measured,
      Eigen::VectorXd const& velocity,
      Eigen::VectorXd const& acceleration) {
    if (!FitsModel(measured) || velocity.size() != joints || acceleration.size() != joints ||
        !velocity.allFinite() || !acceleration.allFinite()) {
      return Status::InvalidState;
    }
    isReset = false;
    Anchor(measured.q, velocity, measured.time);
    segment.acceleration = acceleration;
    commandState.q = measured.q;
    commandState.dq = velocity;
    commandState.qPassive = measured.qPassive;
    commandState.dqPassive = measured.dqPassive;
    commandState.time = measured.time;
    if (Status const status = workspace.UpdateKinematics(commandState); status != Status::Ok) {
      diagnostics.status = status;
      return status;
    }
    postureTarget = measured.q;
    for (Task& task : tasks) {
      task.pose = workspace.FramePose(task.frame);
      task.target = task.pose;
      task.twist.setZero();
      task.acceleration.setZero();
    }
    previousVelocity = velocity;
    lockedJoints.setConstant(false);
    collisions.ForgetNormals();
    collisions.ForgetSlots();
    diagnostics = DiffIkDiagnostics{};
    trajectoryId = ids.Next();
    solvePending = true;
    isReset = true;
    return Status::Ok;
  }

  /* The segment restarts at (position, velocity) with zero acceleration and jerk, and the braking
   * certificates restart from it. */
  void Anchor(Eigen::VectorXd const& position, Eigen::VectorXd const& velocity, double time) {
    segment.time = time;
    segment.position = position;
    segment.velocity = velocity;
    segment.acceleration.setZero();
    segment.jerk.setZero();
    effectiveUpper.setConstant(std::numeric_limits<double>::infinity());
    effectiveLower.setConstant(-std::numeric_limits<double>::infinity());
  }

  [[nodiscard]] Status RestartCommand(
      Eigen::VectorXd const& position,
      Eigen::VectorXd const& velocity,
      Eigen::VectorXd const& acceleration,
      Eigen::Array<bool, Eigen::Dynamic, 1> const& locked) {
    if (!isReset || position.size() != joints || velocity.size() != joints ||
        acceleration.size() != joints || locked.size() != joints || !position.allFinite() ||
        !velocity.allFinite() || !acceleration.allFinite()) {
      return Status::InvalidState;
    }
    Anchor(position, velocity, segment.time);
    segment.acceleration = acceleration;
    lockedJoints = locked;
    previousVelocity = velocity;
    solvePending = true;
    return Status::Ok;
  }

  [[nodiscard]] Status Update(RobotState const& measured, JointReference& out) {
    if (!isReset || !FitsModel(measured) || measured.time < segment.time) {
      return Status::InvalidState;
    }
    Status status = Status::Ok;
    if (solvePending || measured.time - segment.time + kPeriodSlack >= period) {
      status = Solve(measured);
    }
    SampleJerkSegment(
        segment, measured.time - segment.time, out.position, out.velocity, out.acceleration);
    out.trajectoryId = trajectoryId;
    return status;
  }

  /* Advances the command state along the streamed cubic to measured.time (or keeps the reset
   * state), re-anchors it when the arm trails it too far, and picks the next jerk. */
  [[nodiscard]] Status Solve(RobotState const& measured) {
    diagnostics.solveInterval = measured.time - segment.time;
    if (!solvePending && diagnostics.solveInterval > period + kPeriodSlack) {
      ++diagnostics.lateSolves;
    }
    if (solvePending) {
      segment.time = measured.time;
    } else {
      // An Update off the solve grid (a 6 ms tick of a 1 ms loop) advances the segment by whole
      // periods, not past the period its limits cover; the reference is then sampled from the new
      // segment, up to a period into it.
      double const periods =
          std::max(1.0, std::floor((diagnostics.solveInterval + kPeriodSlack) / period));
      bool const offGrid = diagnostics.solveInterval > periods * period + kPeriodSlack;
      double const advance = offGrid ? periods * period : diagnostics.solveInterval;
      SampleJerkSegment(segment, advance, sampledPosition, sampledVelocity, sampledAcceleration);
      previousVelocity = segment.velocity;
      segment.position = sampledPosition;
      segment.velocity = sampledVelocity;
      segment.acceleration = sampledAcceleration;
      segment.time = offGrid ? segment.time + advance : measured.time;
    }
    segment.jerk.setZero();
    solvePending = false;
    diagnostics.commandDeviation = (segment.position - measured.q).norm();
    if ((segment.position - measured.q).cwiseAbs().maxCoeff() > config.jerk.reanchorThreshold) {
      Anchor(measured.q, measured.dq, measured.time);
      ++diagnostics.reanchors;
    }
    commandState.q = segment.position;
    commandState.dq = segment.velocity;
    commandState.qPassive = measured.qPassive;
    commandState.dqPassive = measured.dqPassive;
    commandState.time = measured.time;
    Status status = workspace.UpdateKinematics(commandState);
    bool solved = false;
    bool boxesFeasible = true;
    if (status == Status::Ok) {
      double const dt = period;
      freeVelocity = segment.velocity + dt * segment.acceleration;
      freePosition =
          segment.position + dt * segment.velocity + (dt * dt / 2.0) * segment.acceleration;
      AddTaskCosts();
      AddPostureCost();
      AddRegularisers();
      // A joint whose bounds leave no jerk has its box collapsed to its hardest braking jerk
      // (SetBounds); the QP still solves the others with every collision row, and the solve
      // reports Infeasible.
      boxesFeasible = SetBounds();
      bool feasible = true;
      if (rowCount > 0) {
        status = measuredWorkspace.UpdateKinematics(measured);
        feasible = status == Status::Ok;
      }
      if (feasible) {
        // The rows are hard: their slacks are held at zero. Only when no jerk meets them are the
        // slacks freed (their cost dominates the tasks'), and the fallback is counted.
        upper.tail(slackCount).setZero();
        qp.SetBox(lower, upper);
        if (rowCount > 0) {
          auto const start = std::chrono::steady_clock::now();
          UpdateCollisionRows();
          diagnostics.collision.seconds =
              std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        }
        UpdateCouplingRows();
        auto const start = std::chrono::steady_clock::now();
        RowQp::Result result = qp.Solve();
        if (result.status == Status::Infeasible &&
            (diagnostics.collision.activePairs > 0 || couplingCount > 0)) {
          upper.tail(slackCount).setConstant(std::numeric_limits<double>::infinity());
          qp.SetBox(lower, upper);
          result = qp.Solve();
          ++diagnostics.collisionSlackSolves;
        }
        diagnostics.qpSeconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        diagnostics.quality = result.quality;
        diagnostics.iterations = result.iterations;
        diagnostics.primalResidual = result.primalResidual;
        diagnostics.dualResidual = result.dualResidual;
        status = result.status;
        if (status == Status::Ok) {
          segment.jerk = qp.Solution().head(joints);
          CountRelaxedRows();
          solved = true;
          if (!boxesFeasible) {
            status = Status::Infeasible;
          }
        }
      }
    }
    if (!solved) {
      collisions.ForgetSlots();
      Brake();
    }
    if (!boxesFeasible || status == Status::Infeasible) {
      ++diagnostics.infeasibleSolves;
    }
    diagnostics.status = status;
    diagnostics.jointBoundActive = JerkBoundActive();
    ++diagnostics.solveAttempts;
    ++diagnostics.solves;
    return status;
  }

  /* Each joint decelerates toward rest as hard as its jerk and acceleration bounds allow: the
   * fallback when the QP fails. */
  void Brake() {
    for (Eigen::Index joint = 0; joint < joints; ++joint) {
      segment.jerk[joint] = BrakingJerk(
          segment.velocity[joint],
          segment.acceleration[joint],
          config.jerk.maxAcceleration[joint],
          config.jerk.maxJerk[joint],
          period);
    }
  }

  [[nodiscard]] bool JerkBoundActive() const {
    for (Eigen::Index joint = 0; joint < joints; ++joint) {
      double const tolerance = kActiveFraction * config.jerk.maxJerk[joint];
      if (segment.jerk[joint] - lower[joint] <= tolerance ||
          upper[joint] - segment.jerk[joint] <= tolerance) {
        return true;
      }
    }
    return false;
  }

  /* omega of task index's critically damped error dynamics. */
  [[nodiscard]] double TaskFrequency(size_t index) const {
    return config.jerk.taskFrequency > 0.0 ? config.jerk.taskFrequency
                                           : config.tasks.at(index).gain;
  }

  /* H = sum s^2 J'WJ and g = sum s J'W r0, with the task residual s J j + r0 (see the class
   * comment): s = dt + 2 omega c2 + omega^2 c3 and r0 = J a + Jdot v - a*(j = 0). */
  void AddTaskCosts() {
    Eigen::MatrixXd& hessian = qp.Hessian();
    Eigen::VectorXd& gradient = qp.Gradient();
    hessian.setZero();
    gradient.setZero();
    double const dt = period;
    double const c2 = dt * dt / 2.0;
    double const c3 = dt * dt * dt / 6.0;
    diagnostics.maxPositionError = 0.0;
    diagnostics.maxOrientationError = 0.0;
    for (size_t index = 0; index < tasks.size(); ++index) {
      Task& task = tasks[index];
      DiffIkTaskConfig const& taskConfig = config.tasks.at(index);
      task.pose = workspace.FramePose(task.frame);
      Vector6d error;
      error << task.target.translation() - task.pose.translation(),
          pinocchio::log3(task.target.rotation() * task.pose.rotation().transpose());
      diagnostics.maxPositionError = std::max(diagnostics.maxPositionError, error.head<3>().norm());
      diagnostics.maxOrientationError =
          std::max(diagnostics.maxOrientationError, error.tail<3>().norm());
      error *= ErrorScale(error);
      Vector6d weight;
      weight << taskConfig.positionWeight, taskConfig.orientationWeight;
      double const omega = TaskFrequency(index);
      double const kp = omega * omega;
      double const kd = 2.0 * omega;
      double const s = dt + kd * c2 + kp * c3;
      workspace.FrameJacobian(task.frame, jacobian);
      // The linearized error and velocity error at the free state (j = 0) after one period.
      Vector6d const predictedError =
          error - (jacobian * freePosition - jacobian * segment.position);
      Vector6d const desired = config.jerk.targetAccelerationGain * task.acceleration +
          kd * (task.twist - jacobian * freeVelocity) + kp * predictedError;
      Vector6d const offset =
          jacobian * segment.acceleration + workspace.FrameBiasAcceleration(task.frame) - desired;
      weightedJacobian.noalias() = weight.asDiagonal() * jacobian;
      hessian.topLeftCorner(joints, joints).noalias() +=
          (s * s) * jacobian.transpose() * weightedJacobian;
      gradient.head(joints).noalias() += s * weightedJacobian.transpose() * offset;
      stackedJacobian.middleRows<6>(static_cast<Eigen::Index>(6 * index)).noalias() =
          (weight.array() > 0.0).cast<double>().matrix().asDiagonal() * jacobian;
    }
  }

  /* The common factor that brings both parts of a task error within the error caps (as DiffIk). */
  [[nodiscard]] double ErrorScale(Vector6d const& error) const {
    DiffIkErrorCap const& cap = config.errorCap;
    double const positionError = error.head<3>().norm();
    double const orientationError = error.tail<3>().norm();
    double scale = 1.0;
    if (cap.translation && positionError > *cap.translation) {
      scale = *cap.translation / positionError;
    }
    if (cap.rotation && orientationError > *cap.rotation) {
      scale = std::min(scale, *cap.rotation / orientationError);
    }
    return scale;
  }

  /* ||N (a+ - a_p*)||^2_{W_p}, with a_p* = omega_p^2 (q_post - q+) - 2 omega_p v+ at the free
   * state: adds dt^2 N'W_pN to H and dt N'W_pN (a - a_p*) to g. */
  void AddPostureCost() {
    if (!hasPosture) {
      return;
    }
    gram.noalias() = stackedJacobian * stackedJacobian.transpose();
    gram.diagonal().array() += std::max(config.damping, kProjectorRegularization);
    gramFactorization.compute(gram);
    gramSolution = stackedJacobian;
    gramFactorization.solveInPlace(gramSolution);
    nullspace.setIdentity();
    nullspace.noalias() -= stackedJacobian.transpose() * gramSolution;
    postureScratch.noalias() = postureWeight.asDiagonal() * nullspace;
    postureMetric.noalias() = nullspace.transpose() * postureScratch;
    double const omega =
        config.jerk.postureFrequency > 0.0 ? config.jerk.postureFrequency : config.posture.gain;
    postureAcceleration =
        omega * omega * (postureTarget - freePosition) - 2.0 * omega * freeVelocity;
    residual = segment.acceleration - postureAcceleration;
    qp.Hessian().topLeftCorner(joints, joints) += (period * period) * postureMetric;
    qp.Gradient().head(joints).noalias() += period * postureMetric * residual;
  }

  /* w_j ||j||^2 + w_a ||a+||^2 + sum_k lambda_k (a+_k + 2 omega v+_k)^2: the last, DiffIk's
   * damping in acceleration form, brings the velocity the tasks leave free to rest at rate
   * 2 omega, with lambda_k = lambda plus the limit damping of a joint near a margin. */
  void AddRegularisers() {
    double const dt = period;
    double const c2 = dt * dt / 2.0;
    double const kd = 2.0 * TaskFrequency(0);
    double const damped = dt + kd * c2;
    DiffIkJerkConfig const& jerk = config.jerk;
    JointLimits const& limits = workspace.Model().Limits();
    for (Eigen::Index joint = 0; joint < joints; ++joint) {
      double weight = config.damping;
      if (jerk.limitDamping > 0.0 && influence[joint] > 0.0) {
        double const q = segment.position[joint];
        double const gap = std::min(
            limits.positionUpper[joint] - margin[joint] - q,
            q - limits.positionLower[joint] - margin[joint]);
        double const depth = std::clamp((influence[joint] - gap) / influence[joint], 0.0, 1.0);
        weight += jerk.limitDamping * depth * depth;
      }
      qp.Hessian()(joint, joint) +=
          jerk.jerkWeight + jerk.accelerationWeight * dt * dt + weight * damped * damped;
      qp.Gradient()[joint] += jerk.accelerationWeight * dt * segment.acceleration[joint] +
          weight * damped * (segment.acceleration[joint] + kd * freeVelocity[joint]);
    }
  }

  void CountRelaxedRows() {
    for (Eigen::Index slot = 0; slot < diagnostics.collision.activePairs; ++slot) {
      diagnostics.collisionRowsRelaxed += qp.Solution()[joints + slot] > kSlackTolerance ? 1 : 0;
    }
    for (Eigen::Index slot = rowCount; slot < slackCount; ++slot) {
      diagnostics.couplingRowsRelaxed += qp.Solution()[joints + slot] > kSlackTolerance ? 1 : 0;
    }
  }

  /* kCollisionSlackWeight per unit of the row's phi_ddot violation squared, for a row with rate w.
   */
  [[nodiscard]] double SlackHessian(double w) const {
    double const dt = period;
    double const rowStep = dt + w * dt * dt + w * w * dt * dt * dt / 6.0;
    return kCollisionSlackWeight * rowStep * rowStep;
  }

  /* One row per joint coupling after the collision slots: FillCollisionRow's second-order row on
   * h, which is linear in q between sign changes (no bias, no passive rate). */
  void UpdateCouplingRows() {
    double const dt = period;
    double const c2 = dt * dt / 2.0;
    double const c3 = dt * dt * dt / 6.0;
    for (Eigen::Index index = 0; index < couplingCount; ++index) {
      DiffIkJointCoupling const& coupling = config.jointLimits.couplings[index];
      JointCouplingState const state =
          EvaluateJointCoupling(coupling, segment.position, segment.velocity);
      auto const along = [&](Eigen::VectorXd const& value) {
        return state.firstRate * value[coupling.first] + state.secondRate * value[coupling.second];
      };
      double const w = coupling.maxApproachSpeed / (coupling.influence - coupling.margin);
      double const phiDot = along(freeVelocity);
      double const phi = state.distance + along(freePosition) - along(segment.position);
      double const required =
          -along(segment.acceleration) - 2.0 * w * phiDot - w * w * (phi - coupling.margin);
      Eigen::Index const slot = rowCount + index;
      rowCoefficients.setZero();
      rowCoefficients[coupling.first] = state.firstRate;
      rowCoefficients[coupling.second] = state.secondRate;
      rowCoefficients[joints + slot] = 1.0;
      qp.SetRow(slot, rowCoefficients, required / (dt + 2.0 * w * c2 + w * w * c3));
      qp.Hessian()(joints + slot, joints + slot) = couplingSlackHessian[index];
    }
  }

  /* Measures every pair (CollisionPairs, as DiffIk), admits the far pairs that need a row early
   * (DiffIkJerkConfig::brakingActivation), selects the rows as DiffIk does, and gives each a
   * second-order row (class comment); clears the other rows. */
  void UpdateCollisionRows() {
    collisions.Measure(workspace, measuredWorkspace, diagnostics.collision);
    for (int32_t const index : collisions.FarPairs()) {
      CollisionPairs::Pair const& pair = collisions.PairAt(index);
      Eigen::Vector3d witnessA;
      Eigen::Vector3d witnessB;
      collisions.Witnesses(pair, witnessA, witnessB);
      Eigen::Vector3d const& normal = pair.distance.normal;
      // phi_dot = r'v + b from the frames' twists; the rate r (two point Jacobians) is formed only
      // for a closing pair, which needs it for its braking bound.
      double const rate = normal.dot(
          collisions.PointVelocity(workspace, pair.first, witnessA) -
          collisions.PointVelocity(workspace, pair.second, witnessB));
      if (rate >= 0.0) {
        collisions.Admit(index, rate, false);
        continue;
      }
      // A far pair keeps its row while it still closes, so braking that slows it below the
      // admission threshold does not hand the row back and forth.
      if (collisions.HadRow(index)) {
        collisions.Admit(index, rate, true);
        continue;
      }
      if (std::optional<bool> const decided = DecideAdmission(pair, witnessA, witnessB, rate)) {
        collisions.Admit(index, rate, *decided);
        continue;
      }
      collisions.PointJacobian(workspace, pair.first, witnessA, pointJacobianA);
      collisions.PointJacobian(workspace, pair.second, witnessB, pointJacobianB);
      approachRate.noalias() = pointJacobianA.transpose() * normal;
      approachRate.noalias() -= pointJacobianB.transpose() * normal;
      collisions.Admit(index, rate, Admitted(pair.gap, -rate));
    }
    std::vector<CollisionPairs::Selected> const& selected =
        collisions.Select(diagnostics.collision);
    slotUsed.assign(slotUsed.size(), false);
    for (size_t index = 0; index < selected.size(); ++index) {
      CollisionPairs::Selected const& choice = selected[index];
      auto const slot = static_cast<Eigen::Index>(choice.slot);
      slotUsed.at(static_cast<size_t>(choice.slot)) = true;
      DiffIkCollisionRow& row = rows.at(index);
      row.pair = choice.pair;
      FillCollisionRow(collisions.PairAt(choice.pair), slot, row, rowBias.at(index));
      rowCoefficients.head(joints) = row.rate;
      rowCoefficients.tail(slackCount).setZero();
      rowCoefficients[joints + slot] = 1.0;
      qp.SetRow(slot, rowCoefficients, row.lower);
    }
    for (Eigen::Index slot = 0; slot < rowCount; ++slot) {
      if (!slotUsed.at(static_cast<size_t>(slot))) {
        qp.ClearRow(slot);
        qp.Hessian()(joints + slot, joints + slot) = slackHessian;
      }
    }
    collisions.ReportWork(diagnostics.collision);
  }

  /* Admitted's answer for a closing far pair from its rate r formed from the frame Jacobians'
   * columns (CollisionPairs::AddNormalRate) instead of two point Jacobians, when the rounding
   * between the two cannot change it (BoundedBrakingAdmission); empty when it can. */
  [[nodiscard]] std::optional<bool> DecideAdmission(
      CollisionPairs::Pair const& pair,
      Eigen::Vector3d const& witnessA,
      Eigen::Vector3d const& witnessB,
      double rate) {
    if (!config.jerk.brakingActivation) {
      return std::nullopt;
    }
    Eigen::Vector3d const& normal = pair.distance.normal;
    rateEstimate.setZero();
    rateScale.setZero();
    collisions.AddNormalRate(workspace, pair.first, witnessA, normal, rateEstimate, rateScale);
    collisions.AddNormalRate(workspace, pair.second, witnessB, -normal, rateEstimate, rateScale);
    DiffIkCollisionConfig const& collision = config.collision;
    return BoundedBrakingAdmission(
        rateEstimate,
        rateScale,
        pair.gap - collision.safetyDistance,
        -rate,
        collision.maxApproachSpeed / (collision.influenceDistance - collision.safetyDistance),
        config.jerk);
  }

  /* Whether a far pair at gap phi closing at speed v gets a row now: within the distance its
   * braking needs to reach the damper's line (or, without brakingActivation, within xi of the
   * damper's bound). The braking along the pair is a conservative bound from the joint limits:
   * half of beta sum_j |r_j| a_max_j, with r the pair's rate (approachRate), and the same for jerk.
   */
  [[nodiscard]] bool Admitted(double phi, double closing) const {
    if (closing <= 0.0) {
      return false;
    }
    DiffIkCollisionConfig const& collision = config.collision;
    double const band = collision.influenceDistance - collision.safetyDistance;
    double const w = collision.maxApproachSpeed / band;
    double const gap = phi - collision.safetyDistance;
    DiffIkJerkConfig const& jerk = config.jerk;
    if (!jerk.brakingActivation) {
      return -closing + w * gap < collision.maxApproachSpeed;
    }
    double const scale = 0.5 * jerk.brakingScale;
    double const aBrake = scale * approachRate.cwiseAbs().dot(jerk.maxAcceleration);
    double const jBrake = scale * approachRate.cwiseAbs().dot(jerk.maxJerk);
    if (!(aBrake > 0.0) || !(jBrake > 0.0)) {
      return true;
    }
    double const distance = closing * closing / (2.0 * aBrake) + closing * aBrake / (2.0 * jBrake) +
        aBrake / (2.0 * w * w) + jerk.fastApproachMargin;
    return gap <= distance;
  }

  /* The row rate'j + slack >= lower that keeps phi_ddot + 2 w phi_dot + w^2 (phi - phi_s) >= 0 at
   * the step's end, w = xi / (phi_i - phi_s), and its slack's cost. */
  void FillCollisionRow(
      CollisionPairs::Pair const& pair,
      Eigen::Index slot,
      DiffIkCollisionRow& row,
      double& bias) {
    PrimitiveDistance const& distance = pair.distance;
    Eigen::Vector3d const& normal = distance.normal;
    row.distance = distance;
    row.distance.distance = pair.gap;
    row.atMeasured = pair.atMeasured;
    collisions.Witnesses(pair, row.witnessA, row.witnessB);
    Eigen::VectorXd const& passiveVelocity = commandState.dqPassive;
    // At the closest core points (the rate is the witnesses', as omega x n is normal to n).
    Eigen::Vector3d const biasA = collisions.PointKinematics(
        workspace,
        pair.first,
        distance.closestA,
        commandState.dq,
        passiveVelocity,
        pointJacobianA,
        passivePointJacobianA);
    Eigen::Vector3d const biasB = collisions.PointKinematics(
        workspace,
        pair.second,
        distance.closestB,
        commandState.dq,
        passiveVelocity,
        pointJacobianB,
        passivePointJacobianB);
    row.rate.noalias() = pointJacobianA.transpose() * normal;
    row.rate.noalias() -= pointJacobianB.transpose() * normal;
    row.passiveRate = normal.dot(passivePointJacobianA * passiveVelocity) -
        normal.dot(passivePointJacobianB * passiveVelocity);
    bias = normal.dot(biasA - biasB);
    // Between two spheres' centers n turns with the relative velocity, so phi_ddot gains
    // |v_rel, normal to n|^2 / D. Where a closest point slides (a capsule or a box) the gap's
    // curvature is at most this, so it is left out (conservatively).
    double const coreDistance = (distance.closestA - distance.closestB).norm();
    if (collisions.IsSphere(pair.first) && collisions.IsSphere(pair.second) &&
        coreDistance > kCoreDistanceFloor) {
      Eigen::Vector3d const relative = (pointJacobianA - pointJacobianB) * commandState.dq +
          (passivePointJacobianA - passivePointJacobianB) * passiveVelocity;
      double const along = normal.dot(relative);
      bias += (relative.squaredNorm() - along * along) / coreDistance;
    }
    DiffIkCollisionConfig const& collision = config.collision;
    double const w =
        collision.maxApproachSpeed / (collision.influenceDistance - collision.safetyDistance);
    double const dt = period;
    double const c2 = dt * dt / 2.0;
    double const c3 = dt * dt * dt / 6.0;
    // phi and phi_dot at the step's end, to second order (the bias acts over the step too).
    double const phiDot = row.rate.dot(freeVelocity) + row.passiveRate + bias * dt;
    double const phi =
        pair.gap + row.rate.dot(freePosition - segment.position) + row.passiveRate * dt + bias * c2;
    double const required = -(row.rate.dot(segment.acceleration) + bias) - 2.0 * w * phiDot -
        w * w * (phi - collision.safetyDistance);
    row.lower = required / (dt + 2.0 * w * c2 + w * w * c3);
    // Its slack costs kCollisionSlackWeight per (m/s^2 of phi_ddot)^2.
    qp.Hessian()(joints + slot, joints + slot) = slackHessian;
  }

  /* The box on each joint's jerk: the jerk and acceleration bounds, and the largest (smallest) jerk
   * that keeps the joint able to stop inside its margin and below v_max (class comment). False when
   * a joint's bounds do not intersect; its box is then the single jerk its failing side was
   * tightened toward, that side's hardest braking. */
  [[nodiscard]] bool SetBounds() {
    JointLimits const& limits = workspace.Model().Limits();
    DiffIkJerkConfig const& jerk = config.jerk;
    double const dt = period;
    bool feasible = true;
    for (Eigen::Index joint = 0; joint < joints; ++joint) {
      if (lockedJoints[joint]) {
        lower[joint] = 0.0;
        upper[joint] = 0.0;
        continue;
      }
      double const jMax = jerk.maxJerk[joint];
      double const aMax = jerk.maxAcceleration[joint];
      double const aBrake = jerk.brakingScale * aMax;
      double const jBrake = jerk.brakingScale * jMax;
      double const q = segment.position[joint];
      double const v = segment.velocity[joint];
      double const a = segment.acceleration[joint];
      // Braking from now always fits inside the effective limits, so some jerk is admissible.
      effectiveUpper[joint] = std::max(
          limits.positionUpper[joint] - margin[joint],
          std::min(effectiveUpper[joint], q + BrakingExtent(v, a, aBrake, jBrake, dt).distance));
      effectiveLower[joint] = std::min(
          limits.positionLower[joint] + margin[joint],
          std::max(effectiveLower[joint], q - BrakingExtent(-v, -a, aBrake, jBrake, dt).distance));
      double const upperLimit = effectiveUpper[joint];
      double const lowerLimit = effectiveLower[joint];
      SideEnvelope const upperEnvelope = Envelope(limits, joint, q, 1.0);
      SideEnvelope const lowerEnvelope = Envelope(limits, joint, q, -1.0);
      // Whether jerk j keeps the joint inside the bounds on side s (+1 upper, -1 lower), give or
      // take tolerance, over the step and while braking after it.
      auto const viable = [&](double j, double side, double tolerance) {
        double const v0 = side * v;
        double const a0 = side * a;
        double const j0 = side * j;
        double const gap = (side > 0.0 ? upperLimit - q : q - lowerLimit) + tolerance;
        SideEnvelope const& envelope = side > 0.0 ? upperEnvelope : lowerEnvelope;
        SegmentExtent const step = SegmentPeaks(v0, a0, j0, dt);
        if (step.distance > gap || step.peakVelocity > envelope.Bound(step.distance) + tolerance) {
          return false;
        }
        double const v1 = v0 + dt * (a0 + dt * j0 / 2.0);
        double const a1 = a0 + dt * j0;
        double const x1 = Displacement(v0, a0, j0, dt);
        JerkBrakingExtent const braking = BrakingExtent(v1, a1, aBrake, jBrake, dt);
        return x1 + braking.distance <= gap &&
            BrakingWithin(envelope, x1, v1, a1, aBrake, jBrake, dt, tolerance);
      };
      // Each bound is found allowing only the roundoff the state is already past a bound by (at
      // most the tolerance), so a step keeps that excess and adds none; the full tolerance only
      // rescues a state for which even the hardest braking jerk fails that test.
      auto const excess = [&](double side) {
        double const room = side > 0.0 ? upperLimit - q : q - lowerLimit;
        SideEnvelope const& envelope = side > 0.0 ? upperEnvelope : lowerEnvelope;
        return std::min(
            kViabilityTolerance, std::max({0.0, -room, side * v - envelope.Bound(0.0)}));
      };
      auto const tighten = [&](double from, double& bound, double side) {
        double exact = bound;
        double const allowance = excess(side);
        if (TightenBound(from, exact, [&](double j) { return viable(j, side, allowance); })) {
          bound = exact;
          return true;
        }
        return TightenBound(
            from, bound, [&](double j) { return viable(j, side, kViabilityTolerance); });
      };
      double lo = std::max(-jMax, (-aMax - a) / dt);
      double hi = std::min(jMax, (aMax - a) / dt);
      bool const upperOk = tighten(lo, hi, 1.0);
      bool const lowerOk = tighten(hi, lo, -1.0);
      if (!upperOk || !lowerOk || lo > hi) {
        feasible = false;
        hi = std::max(lo, hi);
        lo = std::min(lo, hi);
      }
      lower[joint] = lo;
      upper[joint] = hi;
    }
    return feasible;
  }

  /* Side s's (+1 upper, -1 lower) velocity bound for joint at command position q. */
  [[nodiscard]] SideEnvelope
  Envelope(JointLimits const& limits, Eigen::Index joint, double q, double side) const {
    double const scale = config.velocityScale;
    SideEnvelope envelope{.cap = scale * limits.velocity[joint], .scale = scale};
    VelocityEnvelope const& shape = limits.velocityEnvelope;
    if (!shape.Empty()) {
      envelope.shaped = true;
      envelope.gain = shape.gain[joint];
      envelope.offset = shape.offset[joint];
      envelope.room = side > 0.0 ? shape.positionUpper[joint] - q : q - shape.positionLower[joint];
    }
    return envelope;
  }

  /* Moves bound toward from to the last value that satisfies the predicate, which holds on the
   * from side of a threshold. False when it fails at from too. */
  template <typename Predicate>
  [[nodiscard]] static bool TightenBound(double from, double& bound, Predicate const& admissible) {
    if (admissible(bound)) {
      return true;
    }
    if (!admissible(from)) {
      bound = from;
      return false;
    }
    double good = from;
    double bad = bound;
    for (int32_t iteration = 0; iteration < kBisectionIterations; ++iteration) {
      double const middle = 0.5 * (good + bad);
      (admissible(middle) ? good : bad) = middle;
    }
    bound = good;
    return true;
  }

  ModelWorkspace workspace;
  DiffIkConfig config;
  ModelWorkspace measuredWorkspace; /* at the measured state, for the tracking monitor and rows */
  std::vector<Task> tasks;
  CollisionPairs collisions;
  /* A far pair's rate r (phi_dot = r'v + b) while it is tested for admission, and bounds on |r_j|
   * (DecideAdmission). */
  Eigen::VectorXd approachRate;
  Eigen::VectorXd rateEstimate;
  Eigen::VectorXd rateScale;
  /* The largest and smallest a_max_j / j_max_j. */
  std::vector<bool> slotUsed;
  /* The first diagnostics.collision.activePairs are this solve's rows: rate'j >= lower. */
  std::vector<DiffIkCollisionRow> rows;
  /* Per row, n'(Jdot_A - Jdot_B) qdot at the command state [m/s^2]. */
  std::vector<double> rowBias;
  /* A row of the QP: the collision row's rate on the jerks and 1 on its slack. */
  Eigen::VectorXd rowCoefficients;
  Eigen::Matrix3Xd pointJacobianA;
  Eigen::Matrix3Xd pointJacobianB;
  Eigen::Matrix3Xd passivePointJacobianA;
  Eigen::Matrix3Xd passivePointJacobianB;
  Eigen::Index joints;
  double period;
  Eigen::VectorXd margin;
  Eigen::VectorXd influence;
  Eigen::VectorXd postureWeight;
  bool hasPosture;
  /* Collision rows then joint-coupling rows, each with its slack variable after the joints' jerks,
   * and the slacks' cost. */
  Eigen::Index rowCount;
  Eigen::Index couplingCount;
  Eigen::Index slackCount;
  double slackHessian = 1.0;
  Eigen::VectorXd couplingSlackHessian;
  RowQp qp;
  RobotState commandState;
  JerkSegment segment;
  Eigen::VectorXd sampledPosition;
  Eigen::VectorXd sampledVelocity;
  Eigen::VectorXd sampledAcceleration;
  Eigen::VectorXd previousVelocity;
  Eigen::VectorXd freePosition;
  Eigen::VectorXd freeVelocity;
  Eigen::VectorXd postureTarget;
  Eigen::VectorXd lower;
  Eigen::VectorXd upper;
  /* Per joint, the limit the braking certificates keep to: the margin, or past it where the
   * command state is (after a reset or re-anchor there), ratcheting back as the joint returns. */
  Eigen::VectorXd effectiveUpper;
  Eigen::VectorXd effectiveLower;
  /* Joints whose jerk stays zero until the next RestartCommand or Reset. */
  Eigen::Array<bool, Eigen::Dynamic, 1> lockedJoints;
  Matrix6Xd jacobian;
  Matrix6Xd weightedJacobian;
  Eigen::MatrixXd stackedJacobian;
  Eigen::MatrixXd gram;
  Eigen::LDLT<Eigen::MatrixXd> gramFactorization;
  Eigen::MatrixXd gramSolution;
  Eigen::MatrixXd nullspace;
  Eigen::MatrixXd postureScratch;
  Eigen::MatrixXd postureMetric;
  Eigen::VectorXd postureAcceleration;
  Eigen::VectorXd residual;
  DiffIkDiagnostics diagnostics;
  TrajectoryIdGenerator ids;
  TrajectoryId trajectoryId;
  bool solvePending = true;
  bool isReset = false;
};

std::unique_ptr<JerkDiffIk> JerkDiffIk::Create(
    std::shared_ptr<RobotModel const> model,
    DiffIkConfig const& config,
    std::string& error) {
  if (model == nullptr) {
    error = "DiffIk needs a robot model";
    return nullptr;
  }
  if (error = ValidateConfig(config, *model); !error.empty()) {
    return nullptr;
  }
  std::vector<Task> tasks;
  for (DiffIkTaskConfig const& task : config.tasks) {
    std::optional<FrameId> const frame = model->FindFrame(task.frame);
    if (!frame) {
      error = "Unknown DiffIk task frame '" + task.frame + "'";
      return nullptr;
    }
    tasks.push_back({*frame});
  }
  // Its rows act on the acceleration, so far pairs approaching fast need theirs early: the jerk
  // formulation always admits them (DiffIkJerkConfig::brakingActivation), out to its reach.
  DiffIkConfig jerkConfig = config;
  jerkConfig.collision.fastApproachRows = true;
  jerkConfig.collision.fastApproachDistance =
      std::max(config.jerk.fastApproachReach, config.collision.influenceDistance);
  CollisionPairs collisions;
  if (error = CollisionPairs::Resolve(
          jerkConfig.collision, *model, collisions, config.jerk.closePairRows);
      !error.empty()) {
    return nullptr;
  }
  auto impl = std::make_unique<Impl>(model, jerkConfig, std::move(tasks), std::move(collisions));
  return std::unique_ptr<JerkDiffIk>(new JerkDiffIk(std::move(impl)));
}

JerkDiffIk::JerkDiffIk(std::unique_ptr<Impl> impl) : _impl(std::move(impl)) {}

JerkDiffIk::~JerkDiffIk() = default;

Status JerkDiffIk::Reset(RobotState const& measured) {
  Eigen::VectorXd const zero = Eigen::VectorXd::Zero(_impl->joints);
  return _impl->Reset(measured, zero, zero);
}

Status JerkDiffIk::Reset(
    RobotState const& measured,
    Eigen::VectorXd const& velocity,
    Eigen::VectorXd const& acceleration) {
  return _impl->Reset(measured, velocity, acceleration);
}

Status JerkDiffIk::SetTarget(
    int32_t task,
    pinocchio::SE3 const& pose,
    Vector6d const& twist,
    Vector6d const& acceleration) {
  if (task < 0 || task >= TaskCount() || !IsValidPose(pose) || !twist.allFinite() ||
      !acceleration.allFinite()) {
    return Status::InvalidGoal;
  }
  Task& target = _impl->tasks[task];
  target.target = pose;
  target.twist = twist;
  target.acceleration = acceleration;
  _impl->trajectoryId = _impl->ids.Next();
  return Status::Ok;
}

Status JerkDiffIk::SetPostureTarget(Eigen::VectorXd const& position) {
  if (position.size() != _impl->joints || !position.allFinite()) {
    return Status::InvalidGoal;
  }
  _impl->postureTarget = position;
  return Status::Ok;
}

Status JerkDiffIk::SetGain(double gain) {
  if (!IsPositive(gain)) {
    return Status::InvalidConfig;
  }
  for (DiffIkTaskConfig& task : _impl->config.tasks) {
    task.gain = gain;
  }
  return Status::Ok;
}

Status JerkDiffIk::RestartCommand(
    Eigen::VectorXd const& position,
    Eigen::VectorXd const& velocity,
    Eigen::VectorXd const& acceleration,
    Eigen::Array<bool, Eigen::Dynamic, 1> const& locked) {
  return _impl->RestartCommand(position, velocity, acceleration, locked);
}

Status JerkDiffIk::Update(RobotState const& measured, JointReference& out) {
  return _impl->Update(measured, out);
}

DiffIkDiagnostics const& JerkDiffIk::Diagnostics() const {
  return _impl->diagnostics;
}

DiffIkConfig const& JerkDiffIk::Config() const {
  return _impl->config;
}

int32_t JerkDiffIk::TaskCount() const {
  return static_cast<int32_t>(_impl->tasks.size());
}

pinocchio::SE3 const& JerkDiffIk::TaskPose(int32_t task) const {
  return _impl->tasks.at(task).pose;
}

JerkSegment const& JerkDiffIk::Segment() const {
  return _impl->segment;
}

Eigen::VectorXd const& JerkDiffIk::PreviousVelocity() const {
  return _impl->previousVelocity;
}

std::vector<DiffIkCollisionRow> const& JerkDiffIk::CollisionRows() const {
  return _impl->rows;
}

std::optional<int32_t> JerkDiffIk::FindCollisionBody(std::string_view name) const {
  std::optional<int32_t> const body = _impl->collisions.FindBody(name);
  if (!body || _impl->collisions.BodyAt(*body).frame) {
    return std::nullopt;
  }
  return body;
}

Status JerkDiffIk::SetCollisionBodyPose(int32_t body, pinocchio::SE3 const& pose) {
  return _impl->collisions.SetBodyPose(body, pose) ? Status::Ok : Status::InvalidConfig;
}

std::vector<double> const& JerkDiffIk::CollisionBiasAccelerations() const {
  return _impl->rowBias;
}

} // namespace superdex::control
