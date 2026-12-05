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

#include <superdex/control/joint_qp.h>

#include "collision_pairs.h"
#include "ruckig_planner.h"

#include <superdex/control/dense_qp.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <set>
#include <utility>

namespace superdex::control {
namespace {

// A solve is due once this little short of a full period has passed (as JerkDiffIk).
constexpr double kPeriodSlack = 1e-6;
// Roundoff allowed in the viability tests [rad], [rad/s] (as JerkDiffIk).
constexpr double kViabilityTolerance = 1e-9;
// Halvings of a joint's interval when bounding it (as JerkDiffIk).
constexpr int32_t kBisectionIterations = 50;
// A command counts as on a bound or a row within this fraction of the variable's scale.
constexpr double kActiveFraction = 1e-6;
// A command this far off its unconstrained optimum, relative to the variable's scale, has left
// Ruckig's plan: the next solve replans.
constexpr double kReplanFraction = 1e-3;
// Ruckig objective: the bandwidth [rad/s] at which the velocity and position
// residuals' weights (relative to the acceleration's, each in jerk units) pull the reference back
// onto the plan, critically damped (PlanWeights). Matching the plan's acceleration keeps a+ inside
// the plan's own limits; the residuals take back the drift a constant jerk leaves where the plan
// switches jerk within a step, or a constrained step left.
constexpr double kPlanBandwidth = 40.0;
// Below this core distance [m] the normal's turning rate is not defined (as JerkDiffIk).
constexpr double kCoreDistanceFloor = 1e-9;
// A pair that starts inside the safety distance keeps its gap at the reset less this [m].
constexpr double kFloorSlack = 1e-6;
/* [m] The room a pair's certificate keeps below its gap once the gap is at or under its floor:
 * there the pair may not close further, and the room absorbs the gap's prediction error. */
constexpr double kGapTolerance = 1e-6;
constexpr double kInfinity = std::numeric_limits<double>::infinity();
// JointQpCollisionRelaxation::MinimumViolation: the weight, in scaled variables, of the pull toward
// braking every joint that picks one command among those with the least shortfall.
constexpr double kRelaxationRegularization = 1e-6;
/* JointQpCollisionInfeasible::Brake: periods a rollout may take past the slowest joint's stop from
 * its velocity cap v_c = v_max (1 + velocityTolerance), ceil((v_c / a_max + 4 a_max / j_max) / h)
 * periods and its landing pulse (JointLanding), before its check fails. */
constexpr int32_t kTailSlackPeriods = 16;
/* Halvings of a rollout period whose measured ends leave its middle unproven by the travel bound,
 * each measuring the halves' shared point, before the check fails. */
constexpr int32_t kTailBisections = 4;

bool IsPositive(double value) {
  return std::isfinite(value) && value > 0.0;
}

bool IsPositiveJointVector(Eigen::VectorXd const& value, Eigen::Index joints) {
  return value.size() == joints && value.allFinite() && (value.array() > 0.0).all();
}

Eigen::VectorXd PerJoint(Eigen::VectorXd const& value, Eigen::Index joints, double fallback) {
  return value.size() == 0 ? Eigen::VectorXd::Constant(joints, fallback) : value;
}

/* q(t) - q(0) of a constant-jerk segment. */
double Displacement(double v, double a, double j, double t) {
  return t * (v + t * (a / 2.0 + t * j / 6.0));
}

struct SegmentExtent {
  double distance = 0.0;
  double peakVelocity = 0.0;
};

/* The largest displacement (at least 0) and velocity over [0, period] of a constant-jerk segment:
 * at its ends, where v crosses zero, and where a does (as JerkDiffIk). */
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

/* The Ruckig objective's residual weights (kPlanBandwidth) at period h. With the acceleration's
 * residual matched within the step, the reference's error to the plan, e, then follows
 * e'' + 2 w e' + w^2 e = 0 (w the bandwidth): the position weight w^2 h^2 / 6 and the velocity
 * weight w h - w^2 h^2 / 2. */
struct PlanWeights {
  double velocity = 0.0;
  double position = 0.0;
};
PlanWeights PlanWeightsAt(double h) {
  double const w = kPlanBandwidth;
  return {.velocity = w * h - w * w * h * h / 2.0, .position = w * w * h * h / 6.0};
}

/* Moves bound toward from to the last value that satisfies the predicate, which holds on the from
 * side of a threshold. False when it fails at from too (as JerkDiffIk). */
template <typename Predicate>
bool TightenBound(double from, double& bound, Predicate const& admissible) {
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

/* A dense QP with a box on every variable and a fixed number of dense rows, solved exactly by the
 * dual active-set method in scaled variables x = D y (as JerkDiffIk's): min 1/2 x'Hx + g'x s.t.
 * lower <= x <= upper and r_k'x >= b_k for the rows in use. */
class RowQp {
 public:
  RowQp(Eigen::Index variables, Eigen::Index rows)
      : _n(variables),
        _rowCount(rows),
        _qp(variables, 2 * variables + rows),
        _lower(Eigen::VectorXd::Zero(variables)),
        _upper(Eigen::VectorXd::Zero(variables)),
        _rows(Eigen::MatrixXd::Zero(rows, variables)),
        _rowLower(Eigen::VectorXd::Constant(rows, -kInfinity)),
        _solution(Eigen::VectorXd::Zero(variables)),
        _hessian(Eigen::MatrixXd::Zero(variables, variables)),
        _gradient(Eigen::VectorXd::Zero(variables)),
        _scale(Eigen::VectorXd::Ones(variables)) {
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
  void SetScale(Eigen::VectorXd const& scale) {
    _scale = scale;
  }
  void SetRow(Eigen::Index row, Eigen::Ref<Eigen::VectorXd const> coefficients, double lower) {
    _rows.row(row) = coefficients.transpose();
    _rowLower[row] = lower;
  }
  void ClearRow(Eigen::Index row) {
    _rows.row(row).setZero();
    _rowLower[row] = -kInfinity;
  }
  [[nodiscard]] double RowSlack(Eigen::Index row, Eigen::VectorXd const& x) const {
    return _rows.row(row).dot(x) - _rowLower[row];
  }
  [[nodiscard]] Eigen::VectorXd const& Solution() const {
    return _solution;
  }

  [[nodiscard]] DenseActiveSetQp::Result Solve() {
    Eigen::MatrixXd& hessian = _qp.Hessian();
    hessian.noalias() = _scale.asDiagonal() * _hessian * _scale.asDiagonal();
    double const costScale = std::max(
        hessian.diagonal().maxCoeff(), _scale.cwiseProduct(_gradient).cwiseAbs().maxCoeff());
    if (!(costScale > 0.0) || !std::isfinite(costScale)) {
      return {.status = Status::InvalidState};
    }
    hessian /= costScale;
    _qp.Gradient() = _scale.cwiseProduct(_gradient) / costScale;
    _qp.Bounds().head(_n) = _lower.cwiseQuotient(_scale);
    _qp.Bounds().segment(_n, _n) = -_upper.cwiseQuotient(_scale);
    _qp.Constraints().rightCols(_rowCount).noalias() = (_rows * _scale.asDiagonal()).transpose();
    _qp.Bounds().tail(_rowCount) = _rowLower;
    DenseActiveSetQp::Result const solved = _qp.Solve();
    if (solved.status == Status::Ok) {
      _solution = _scale.cwiseProduct(_qp.Solution()).cwiseMax(_lower).cwiseMin(_upper);
    }
    return solved;
  }

 private:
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

/* DiffIk's rules for the bodies and pairs: unique names, positive sizes, unit box rotations, at
 * least one pair, and no pair of two boxes. */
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
      return "JointQp collision body '" + body.name +
          "' needs a unique name, finite points, and a positive radius (a box: positive half "
          "extents and a unit rotation)";
    }
    if (box) {
      boxes.insert(body.name);
    }
  }
  if (geometry.pairs.empty()) {
    return "JointQp collision needs at least one pair";
  }
  for (CollisionPair const& pair : geometry.pairs) {
    if (boxes.count(pair.first) != 0 && boxes.count(pair.second) != 0) {
      return "JointQp collision pair (" + pair.first + ", " + pair.second + ") has two boxes";
    }
  }
  return {};
}

std::string ValidateConfig(JointQpConfig const& config, RobotModel const& model) {
  Eigen::Index const joints = model.ControlledCount();
  if (!IsPositive(config.solveRate)) {
    return "JointQp solve rate must be positive";
  }
  if (!IsPositiveJointVector(config.maxVelocity, joints) ||
      !IsPositiveJointVector(config.maxAcceleration, joints) ||
      !IsPositiveJointVector(config.maxJerk, joints)) {
    return "JointQp needs a finite, positive max velocity, acceleration and jerk per controlled "
           "joint";
  }
  JointLimits const& limits = model.Limits();
  Eigen::VectorXd const margin = PerJoint(config.positionMargin, joints, 0.0);
  if (margin.size() != joints || !margin.allFinite() || (margin.array() < 0.0).any() ||
      ((limits.positionUpper - limits.positionLower - 2.0 * margin).array() <= 0.0).any()) {
    return "JointQp position margins must be nonnegative and leave every joint a range";
  }
  if (!(config.brakingScale > 0.0) || !(config.brakingScale <= 1.0)) {
    return "JointQp braking scale must be in (0, 1]";
  }
  if (!IsPositive(config.pdFrequency) || !IsPositive(config.smoothingWeight)) {
    return "JointQp PD frequency and smoothing weight must be finite and positive";
  }
  JointQpEffortConfig const& effort = config.effort;
  if (effort.lower.size() != 0 || effort.upper.size() != 0) {
    if (effort.lower.size() != joints || effort.upper.size() != joints ||
        !effort.lower.allFinite() || !effort.upper.allFinite() ||
        (effort.lower.array() >= effort.upper.array()).any()) {
      return "JointQp effort bounds need lower < upper per controlled joint";
    }
  }
  DiffIkCollisionConfig const& collision = config.collision;
  if (collision.mode == DiffIkCollisionMode::OneStep) {
    return "JointQp collision mode must be off or damper";
  }
  if (collision.mode == DiffIkCollisionMode::Damper) {
    if (!IsPositive(collision.safetyDistance) ||
        !(collision.influenceDistance > collision.safetyDistance) ||
        !std::isfinite(collision.influenceDistance) || !IsPositive(collision.maxApproachSpeed) ||
        collision.maxActivePairs <= 0 || !std::isfinite(config.fastApproachReach)) {
      return "JointQp collision needs 0 < safety distance < influence distance, a positive max "
             "approach speed and max active pairs, and a finite fast-approach reach";
    }
    if (std::string const geometry = ValidateGeometry(collision.geometry); !geometry.empty()) {
      return geometry;
    }
  }
  if (config.collisionInfeasible == JointQpCollisionInfeasible::Fault &&
      collision.mode != DiffIkCollisionMode::Damper) {
    return "JointQp fault mode needs collision rows";
  }
  if (config.collisionInfeasible == JointQpCollisionInfeasible::Brake &&
      (collision.mode != DiffIkCollisionMode::Damper || config.maxConsecutiveBrakes <= 0 ||
       !std::isfinite(config.tailFloorSlack) || config.tailFloorSlack < 0.0 ||
       config.tailFloorSlack >= collision.safetyDistance)) {
    return "JointQp brake mode needs collision rows, a positive max consecutive brakes, and a "
           "finite tail floor slack of at least 0, below the safety distance";
  }
  if (config.effortInfeasible == JointQpEffortInfeasible::Fault && effort.lower.size() == 0) {
    return "JointQp effort fault mode needs effort rows";
  }
  if (config.startInsideSafety == JointQpStartInsideSafety::Fault &&
      collision.mode != DiffIkCollisionMode::Damper) {
    return "JointQp start-inside-safety fault mode needs collision rows";
  }
  return {};
}

/* JointQpCollisionInfeasible::Brake's travel bound: per pair (row) and controlled joint (column),
 * how far [m] any point of the pair's two bodies moves per unit of that joint's motion, in any
 * configuration (L_pj, sum of the two bodies'). A revolute joint turning by dq moves a point by at
 * most its distance from the joint's axis times |dq| (a chord is shorter than its arc), and that
 * distance is at most the point's distance from the joint's origin: at most the joint placements'
 * offsets down the chain to the body's frame (each joint turns about its own origin), the frame's
 * offset from its joint, and the body's farthest point from its frame's origin. A prismatic joint
 * between adds its range; one that carries the body moves every point by its own travel (1). World
 * bodies do not move. An error for a joint of another type on the way. */
std::string PairLeverArms(
    CollisionPairs const& collisions,
    size_t pairCount,
    RobotModel const& model,
    Eigen::MatrixXd& out) {
  pinocchio::Model const& pin = model.PinocchioModel();
  std::vector<std::string> const& names = model.ControlledJointNames();
  auto const prismatic = [&](pinocchio::JointIndex joint) {
    std::string const name = pin.joints[joint].shortname();
    return name == "JointModelPX" || name == "JointModelPY" || name == "JointModelPZ" ||
        name == "JointModelPrismaticUnaligned";
  };
  auto const revolute = [&](pinocchio::JointIndex joint) {
    return pin.joints[joint].shortname().starts_with("JointModelR");
  };
  auto const lever = [&](CollisionPairs::Body const& body, pinocchio::JointIndex controlled) {
    if (!body.frame) {
      return 0.0;
    }
    pinocchio::Frame const& frame = pin.frames[*body.frame];
    std::vector<pinocchio::JointIndex> const& support = pin.supports[frame.parentJoint];
    if (std::ranges::find(support, controlled) == support.end()) {
      return 0.0;
    }
    if (prismatic(controlled)) {
      return 1.0;
    }
    if (!revolute(controlled)) {
      return kInfinity;
    }
    double reach = body.localBox
        ? body.localBox->center.norm() + body.localBox->halfExtents.norm()
        : std::max(body.local.start.norm(), body.local.end.norm()) + body.local.radius;
    reach += frame.placement.translation().norm();
    for (pinocchio::JointIndex joint = frame.parentJoint; joint != controlled;
         joint = pin.parents[joint]) {
      reach += pin.jointPlacements[joint].translation().norm();
      if (prismatic(joint)) {
        auto const at = static_cast<Eigen::Index>(pin.joints[joint].idx_q());
        reach +=
            std::max(std::abs(pin.lowerPositionLimit[at]), std::abs(pin.upperPositionLimit[at]));
      } else if (!revolute(joint)) {
        return kInfinity;
      }
    }
    return reach;
  };
  out.setZero(static_cast<Eigen::Index>(pairCount), static_cast<Eigen::Index>(names.size()));
  for (size_t pair = 0; pair < pairCount; ++pair) {
    CollisionPairs::Pair const& bodies = collisions.PairAt(static_cast<int32_t>(pair));
    for (size_t column = 0; column < names.size(); ++column) {
      pinocchio::JointIndex const joint = pin.getJointId(names[column]);
      double const value = lever(collisions.BodyAt(bodies.first), joint) +
          lever(collisions.BodyAt(bodies.second), joint);
      if (!std::isfinite(value)) {
        return "JointQp brake mode needs revolute or bounded prismatic joints between the "
               "controlled joints and the collision bodies";
      }
      out(static_cast<Eigen::Index>(pair), static_cast<Eigen::Index>(column)) = value;
    }
  }
  return {};
}

} // namespace

struct JointQp::Impl {
  Impl(
      std::shared_ptr<RobotModel const> const& model,
      JointQpConfig configValue,
      CollisionPairs collisionPairs,
      Eigen::MatrixXd pairLeverArms)
      : workspace(model),
        measuredWorkspace(model),
        queryWorkspace(model),
        config(std::move(configValue)),
        collisions(std::move(collisionPairs)),
        joints(model->ControlledCount()),
        period(1.0 / config.solveRate),
        margin(PerJoint(config.positionMargin, joints, 0.0)),
        effortRows(config.effort.lower.size() == joints ? 2 * joints : 0),
        rowCount(collisions.RowCount()),
        planner(
            detail::KinematicLimits{config.maxVelocity, config.maxAcceleration, config.maxJerk}),
        qp(joints, rowCount + effortRows),
        relaxQp(joints + rowCount, rowCount) {
    Eigen::Index const passive = model->PassiveCount();
    commandState.q.setZero(joints);
    commandState.dq.setZero(joints);
    commandState.qPassive.setZero(passive);
    commandState.dqPassive.setZero(passive);
    queryState.q.setZero(joints);
    queryState.dq.setZero(joints);
    queryState.qPassive.setZero(passive);
    queryState.dqPassive.setZero(passive);
    segment.position.setZero(joints);
    segment.velocity.setZero(joints);
    segment.acceleration.setZero(joints);
    segment.jerk.setZero(joints);
    target.setZero(joints);
    planTarget.setZero(joints);
    for (Eigen::VectorXd* vector : {&sampledPosition,
                                    &sampledVelocity,
                                    &sampledAcceleration,
                                    &freePosition,
                                    &freeVelocity,
                                    &planPosition,
                                    &planVelocity,
                                    &planAcceleration,
                                    &lower,
                                    &upper,
                                    &unconstrained,
                                    &plainLower,
                                    &plainUpper,
                                    &effectiveUpper,
                                    &effectiveLower,
                                    &effectiveCap,
                                    &massTerm,
                                    &coefficients,
                                    &negated,
                                    &stopPosition,
                                    &stopVelocity,
                                    &stopAcceleration,
                                    &brakingCommand}) {
      vector->setZero(joints);
    }
    for (Eigen::VectorXd* vector : {&relaxLower, &relaxUpper, &relaxScale, &relaxCoefficients}) {
      vector->setZero(joints + rowCount);
    }
    rowTarget.setZero(rowCount);
    upperTightened.assign(static_cast<size_t>(joints), false);
    lowerTightened.assign(static_cast<size_t>(joints), false);
    JointLimits const& limits = model->Limits();
    boundUpper = limits.positionUpper - margin;
    boundLower = limits.positionLower + margin;
    qp.SetScale(config.maxJerk);
    rows.resize(static_cast<size_t>(rowCount));
    for (DiffIkCollisionRow& row : rows) {
      row.rate.setZero(joints);
    }
    rowBias.assign(rows.size(), 0.0);
    rowSlots.assign(rows.size(), 0);
    slotUsed.assign(static_cast<size_t>(rowCount), false);
    pairFloor.assign(config.collision.geometry.pairs.size(), config.collision.safetyDistance);
    pointJacobianA.setZero(3, joints);
    pointJacobianB.setZero(3, joints);
    passivePointJacobianA.setZero(3, passive);
    passivePointJacobianB.setZero(3, passive);
    brakeMode = config.collisionInfeasible == JointQpCollisionInfeasible::Brake && rowCount > 0;
    if (brakeMode) {
      leverArms = std::move(pairLeverArms);
      double const h = period;
      double longest = 0.0;
      for (Eigen::Index joint = 0; joint < joints; ++joint) {
        double const aMax = config.maxAcceleration[joint];
        double const jMax = config.maxJerk[joint];
        double const cap = config.maxVelocity[joint] * (1.0 + config.velocityTolerance);
        // The landing's pulse stops at most the velocity its ramp leaves (JointLanding).
        double const left = aMax * aMax / jMax + 1.5 * aMax * h;
        double const half = std::max(
            {1.0, std::ceil(std::sqrt(left / (jMax * h * h))), std::ceil(left / (aMax * h))});
        longest = std::max(longest, std::ceil((cap / aMax + 4.0 * aMax / jMax) / h) + 2.0 * half);
      }
      tailCapacity = static_cast<int32_t>(longest) + kTailSlackPeriods;
      landings.assign(static_cast<size_t>(joints), JointLanding{});
      for (JointQpTail* stored : {&tail, &candidate}) {
        stored->position.setZero(joints, tailCapacity + 1);
        stored->velocity.setZero(joints, tailCapacity + 1);
        stored->acceleration.setZero(joints, tailCapacity + 1);
        stored->jerk.setZero(joints, tailCapacity);
      }
      rollUp.setZero(joints, tailCapacity);
      rollDown.setZero(joints, tailCapacity);
      suffixHigh.setZero(joints, tailCapacity + 1);
      suffixLow.setZero(joints, tailCapacity + 1);
      size_t const pairs = pairFloor.size();
      tailDistances.assign(pairs, 0.0);
      nextDistances.assign(pairs, 0.0);
      tailMargins.assign(pairs, 0.0);
      tailOpen.assign(pairs, 0);
      halfDistances.assign(static_cast<size_t>(kTailBisections), std::vector<double>(pairs, 0.0));
      halfPosition.setZero(joints);
      deviation.setZero(joints);
      excursion.setZero(joints);
      startDeviation.setZero(joints);
      endDeviation.setZero(joints);
    }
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

  [[nodiscard]] Status Reset(RobotState const& measured) {
    if (!FitsModel(measured)) {
      return Status::InvalidState;
    }
    segment.time = measured.time;
    segment.position = measured.q;
    segment.velocity = measured.dq;
    segment.acceleration.setZero();
    segment.jerk.setZero();
    commandState.q = measured.q;
    commandState.dq = measured.dq;
    commandState.qPassive = measured.qPassive;
    commandState.dqPassive = measured.dqPassive;
    commandState.time = measured.time;
    target = measured.q;
    effectiveUpper.setConstant(kInfinity);
    effectiveLower.setConstant(-kInfinity);
    effectiveCap.setConstant(kInfinity);
    hasPlan = false;
    replanPending = true;
    collisions.ForgetNormals();
    collisions.ForgetSlots();
    pairFloor.assign(pairFloor.size(), config.collision.safetyDistance);
    floorsPending = true;
    diagnostics = JointQpDiagnostics{};
    tail.stored = false;
    tail.periods = 0;
    tail.next = 0;
    tailPending = brakeMode;
    trajectoryId = ids.Next();
    solvePending = true;
    isReset = true;
    return Status::Ok;
  }

  [[nodiscard]] Status SetTarget(Eigen::VectorXd const& value) {
    if (value.size() != joints || !value.allFinite()) {
      return Status::InvalidState;
    }
    target = value;
    return Status::Ok;
  }

  [[nodiscard]] Status Update(RobotState const& measured, JointReference& out) {
    if (!isReset || !FitsModel(measured) || measured.time < segment.time) {
      ++diagnostics.failedSolves[static_cast<size_t>(Status::InvalidState)];
      return Status::InvalidState;
    }
    Status status = Status::Ok;
    if (solvePending || measured.time - segment.time + kPeriodSlack >= period) {
      status = Solve(measured);
    }
    Sample(measured.time, out);
    if (status != Status::Ok) {
      ++diagnostics.failedSolves[static_cast<size_t>(status)];
    }
    return status;
  }

  void Sample(double time, JointReference& out) const {
    out.position.resize(joints);
    out.velocity.resize(joints);
    out.acceleration.resize(joints);
    SampleJerkSegment(
        segment, std::max(0.0, time - segment.time), out.position, out.velocity, out.acceleration);
    out.trajectoryId = trajectoryId;
  }

  [[nodiscard]] Status StopPosition(double time, Eigen::Ref<Eigen::VectorXd> stop) const {
    if (stop.size() != joints) {
      return Status::InvalidGoal;
    }
    SampleJerkSegment(
        segment, std::max(0.0, time - segment.time), stopPosition, stopVelocity, stopAcceleration);
    return planner.Stop(stopPosition, stopVelocity, stopAcceleration, stop);
  }

  [[nodiscard]] double TimeToGo(double time) const {
    return hasPlan ? std::max(0.0, planner.StartTime() + planner.Duration() - time) : 0.0;
  }

  /* Advances the command state along the streamed segment to measured.time (or keeps the reset
   * state) and picks the next jerk. */
  [[nodiscard]] Status Solve(RobotState const& measured) {
    auto const solveStart = std::chrono::steady_clock::now();
    if (!solvePending) {
      SampleJerkSegment(
          segment,
          measured.time - segment.time,
          sampledPosition,
          sampledVelocity,
          sampledAcceleration);
      segment.position = sampledPosition;
      segment.velocity = sampledVelocity;
      segment.acceleration = sampledAcceleration;
    }
    segment.time = measured.time;
    segment.jerk.setZero();
    solvePending = false;
    commandState.q = segment.position;
    commandState.dq = segment.velocity;
    commandState.qPassive = measured.qPassive;
    commandState.dqPassive = measured.dqPassive;
    commandState.time = measured.time;
    Status status =
        effortRows > 0 ? workspace.Update(commandState) : workspace.UpdateKinematics(commandState);
    JointQpFailure failure = JointQpFailure::None;
    if (status == Status::Ok) {
      double const h = period;
      freeVelocity = segment.velocity + h * segment.acceleration;
      freePosition = segment.position + h * segment.velocity + (h * h / 2.0) * segment.acceleration;
      SetObjective();
      if (SetBounds()) {
        SetBrakingCommand();
      } else {
        status = Status::Infeasible;
        failure = JointQpFailure::Box;
      }
    }
    if (status == Status::Ok && rowCount > 0) {
      status = measuredWorkspace.UpdateKinematics(measured);
      if (status == Status::Ok) {
        UpdateCollisionRows();
        if (startInside && config.startInsideSafety == JointQpStartInsideSafety::Fault) {
          // Nothing holds the gap, so nothing certifies a reset tail either; the QP does not run.
          status = Status::Infeasible;
          failure = JointQpFailure::StartInsideSafety;
          tailPending = false;
          diagnostics.effortDropped = false;
        } else if (config.collisionInfeasible == JointQpCollisionInfeasible::Relax) {
          diagnostics.unsafePairSolves += unsafePair ? 1 : 0;
        } else if (tailPending) {
          StoreResetTail();
        }
      }
    }
    // JointQpCollisionInfeasible::Brake: whether this solve brakes (BrakeStep) instead of taking a
    // command.
    bool brake = status == Status::Ok && brakeMode && unsafePair;
    if (brake) {
      // The QP does not run.
      diagnostics.effortDropped = false;
    }
    // JointQpCollisionInfeasible::Fault: an unmet certificate makes the solve infeasible, and the
    // QP does not run.
    bool const faultMode = config.collisionInfeasible == JointQpCollisionInfeasible::Fault;
    if (status == Status::Ok && faultMode && unsafePair) {
      status = Status::Infeasible;
      failure = Classify();
      diagnostics.effortDropped = false;
      ++diagnostics.unsafePairFaults;
    }
    if (status == Status::Ok && !brake) {
      qp.SetBox(lower, upper);
      SetEffortRows();
      auto const start = std::chrono::steady_clock::now();
      DenseActiveSetQp::Result result = qp.Solve();
      diagnostics.effortDropped = false;
      diagnostics.collisionRelaxed = false;
      diagnostics.collisionViolation = 0.0;
      // JointQpEffortInfeasible::Fault: whether the effort rows are why the solve has no command.
      bool effortFault = false;
      if (result.status == Status::Infeasible && effortRows > 0) {
        // Without the effort rows. Drop takes that solve: the rows give way to the certificates
        // and the collision rows, and the tracking controller's own effort limits still apply.
        // Fault only learns from it whether they are the cause.
        ClearEffortRows();
        result = qp.Solve();
        if (config.effortInfeasible == JointQpEffortInfeasible::Drop) {
          diagnostics.effortDropped = true;
          ++diagnostics.effortDroppedSolves;
        } else if (result.status == Status::Ok) {
          effortFault = true;
        } else {
          // The collision rows admit no command even without them: the effort rows stay for the
          // collision rows' handling.
          SetEffortRows();
        }
      }
      if (result.status == Status::Infeasible && rowCount > 0 && brakeMode) {
        brake = true;
      } else if (result.status == Status::Infeasible && rowCount > 0 && faultMode) {
        // The rows that admit no command together stay as they are: the solve is infeasible.
        ++diagnostics.collisionConflictFaults;
      } else if (result.status == Status::Infeasible && rowCount > 0) {
        for (Eigen::Index index = 0; index < diagnostics.collision.activePairs; ++index) {
          rowTarget[index] = rows[static_cast<size_t>(index)].lower;
        }
        bool const minimum =
            config.collisionRelaxation == JointQpCollisionRelaxation::MinimumViolation;
        bool relaxed = minimum && RelaxCollisionRowsMinimally();
        if (relaxed) {
          result = qp.Solve();
          relaxed = result.status == Status::Ok;
        }
        if (!relaxed) {
          diagnostics.relaxationFallbacks += minimum ? 1 : 0;
          RelaxCollisionRows();
          result = qp.Solve();
        }
        diagnostics.collisionRelaxed = true;
        ++diagnostics.collisionRelaxedSolves;
        if (result.status == Status::Ok) {
          diagnostics.collisionViolation = Shortfall(qp.Solution());
        } else if (
            result.status == Status::Infeasible && effortRows > 0 &&
            config.effortInfeasible == JointQpEffortInfeasible::Fault) {
          // Braking every joint meets every relaxed row inside the boxes: the effort rows are why.
          effortFault = true;
        }
      }
      diagnostics.effortFaults += effortFault ? 1 : 0;
      diagnostics.qpSeconds =
          std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
      diagnostics.iterations = result.iterations;
      if (!brake) {
        status = effortFault ? Status::Infeasible : result.status;
        if (status == Status::Ok && brakeMode && !CheckTail(&qp.Solution())) {
          brake = true;
        } else if (status == Status::Ok) {
          Apply(qp.Solution());
          if (brakeMode) {
            AcceptTail();
          }
        } else if (status == Status::Infeasible) {
          failure = effortFault ? JointQpFailure::Effort : Classify();
        }
      }
    }
    if (brakeMode && (brake || status != Status::Ok)) {
      CountInfeasible(status, failure, measured.time);
      status = BrakeStep(status);
    } else if (status != Status::Ok) {
      collisions.ForgetSlots();
      // JointQpSolveFailure::Fault streams the zero jerk set above instead.
      if (config.solveFailure == JointQpSolveFailure::BrakeAndFault) {
        Brake();
      }
      replanPending = true;
      diagnostics.positionActive = false;
      diagnostics.effortActive = false;
      diagnostics.collisionActive = false;
      CountInfeasible(status, failure, measured.time);
    }
    diagnostics.status = status;
    ++diagnostics.solves;
    diagnostics.solveSeconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - solveStart).count();
    return status;
  }

  /* The tracking cost (class comment), diagonal; unconstrained holds its minimizer. */
  void SetObjective() {
    double const h = period;
    double const smoothing = config.smoothingWeight;
    Eigen::MatrixXd& hessian = qp.Hessian();
    Eigen::VectorXd& gradient = qp.Gradient();
    hessian.setZero();
    double const c2 = h * h / 2.0;
    double const c3 = h * h * h / 6.0;
    if (PlanAhead()) {
      // Each end-state residual in jerk units: the jerk that alone would remove it.
      PlanWeights const weights = PlanWeightsAt(h);
      hessian.diagonal().setConstant(1.0 + weights.velocity + weights.position + smoothing);
      gradient =
          -((planAcceleration - segment.acceleration) / h +
            weights.velocity * (planVelocity - freeVelocity) / c2 +
            weights.position * (planPosition - freePosition) / c3);
    } else {
      // Without a plan (Ruckig refused one), a PD law toward the target.
      double const omega = config.pdFrequency;
      double const s = h + 2.0 * omega * c2 + omega * omega * c3;
      hessian.diagonal().setConstant(1.0 + smoothing);
      gradient = (segment.acceleration - omega * omega * (target - freePosition) +
                  2.0 * omega * freeVelocity) /
          s;
    }
    unconstrained = -gradient.cwiseQuotient(hessian.diagonal());
  }

  /* Ruckig's plan one period ahead into planPosition, planVelocity and planAcceleration, replanned
   * from the command state when the target changed, the last solve was constrained, or there is no
   * plan. False without a plan. */
  [[nodiscard]] bool PlanAhead() {
    if (replanPending || !hasPlan || target != planTarget) {
      ++diagnostics.replans;
      if (planner.Plan(
              segment.position, segment.velocity, segment.acceleration, target, segment.time) ==
          Status::Ok) {
        hasPlan = true;
        planTarget = target;
        replanPending = false;
      } else {
        ++diagnostics.planFailures;
      }
    }
    if (!hasPlan) {
      return false;
    }
    planner.Sample(segment.time + period, planPosition, planVelocity, planAcceleration);
    return true;
  }

  /* Each joint's box (class comment); false when a joint's bounds do not intersect. */
  [[nodiscard]] bool SetBounds() {
    double const h = period;
    double const beta = config.brakingScale;
    bool feasible = true;
    for (Eigen::Index joint = 0; joint < joints; ++joint) {
      double const aMax = config.maxAcceleration[joint];
      double const aBrake = beta * aMax;
      double const q = segment.position[joint];
      double const v = segment.velocity[joint];
      double const a = segment.acceleration[joint];
      // A joint past its velocity cap after a reset keeps to its speed, ratcheting back down.
      double const velocityCap = config.maxVelocity[joint] * (1.0 + config.velocityTolerance);
      effectiveCap[joint] = std::max(velocityCap, std::min(effectiveCap[joint], std::abs(v)));
      double const cap = effectiveCap[joint];
      double const jMax = config.maxJerk[joint];
      double const jBrake = beta * jMax;
      // A joint past a bound after a reset keeps to where braking stops it, ratcheting back.
      effectiveUpper[joint] = std::max(
          boundUpper[joint],
          std::min(effectiveUpper[joint], q + BrakingExtent(v, a, aBrake, jBrake, h).distance));
      effectiveLower[joint] = std::min(
          boundLower[joint],
          std::max(effectiveLower[joint], q - BrakingExtent(-v, -a, aBrake, jBrake, h).distance));
      double const upperGap = effectiveUpper[joint] - q + kViabilityTolerance;
      double const lowerGap = q - effectiveLower[joint] + kViabilityTolerance;
      // Whether jerk j keeps the joint inside side s's bound (+1 upper, -1 lower) over the step
      // and while braking after it, under the velocity cap.
      auto const viable = [&](double j, double side) {
        double const v0 = side * v;
        double const a0 = side * a;
        double const j0 = side * j;
        double const gap = side > 0.0 ? upperGap : lowerGap;
        SegmentExtent const step = SegmentPeaks(v0, a0, j0, h);
        if (step.distance > gap || step.peakVelocity > cap + kViabilityTolerance) {
          return false;
        }
        double const v1 = v0 + h * (a0 + h * j0 / 2.0);
        double const a1 = a0 + h * j0;
        JerkBrakingExtent const braking = BrakingExtent(v1, a1, aBrake, jBrake, h);
        return Displacement(v0, a0, j0, h) + braking.distance <= gap &&
            braking.peakVelocity <= cap + kViabilityTolerance;
      };
      double lo = std::max(-jMax, (-aMax - a) / h);
      double hi = std::min(jMax, (aMax - a) / h);
      double const plainLo = lo;
      double const plainHi = hi;
      bool upperOk = TightenBound(lo, hi, [&](double j) { return viable(j, 1.0); });
      bool lowerOk = TightenBound(hi, lo, [&](double j) { return viable(j, -1.0); });
      // Only the certificates' tolerance can put a joint where no command keeps it inside one bound
      // or under its cap (they are recursively feasible); it then takes the hardest braking the
      // other side allows (TightenBound left the bound there). Both sides failing is a fault.
      if (upperOk != lowerOk) {
        upperOk = true;
        lowerOk = true;
      }
      upperTightened[static_cast<size_t>(joint)] = hi < plainHi;
      lowerTightened[static_cast<size_t>(joint)] = lo > plainLo;
      plainLower[joint] = plainLo;
      plainUpper[joint] = plainHi;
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

  /* The effort rows: lower - b - M a <= h M j <= upper - b - M a. */
  void SetEffortRows() {
    if (effortRows == 0) {
      return;
    }
    double const h = period;
    Eigen::MatrixXd const& mass = workspace.MassMatrix();
    Eigen::VectorXd const& bias = workspace.Bias();
    massTerm.noalias() = mass * segment.acceleration;
    for (Eigen::Index joint = 0; joint < joints; ++joint) {
      coefficients = h * mass.row(joint).transpose();
      negated = -coefficients;
      double const offset = bias[joint] + massTerm[joint];
      qp.SetRow(rowCount + 2 * joint, coefficients, config.effort.lower[joint] - offset);
      qp.SetRow(rowCount + 2 * joint + 1, negated, offset - config.effort.upper[joint]);
    }
  }

  void ClearEffortRows() {
    for (Eigen::Index row = rowCount; row < rowCount + effortRows; ++row) {
      qp.ClearRow(row);
    }
  }

  /* Why the last solve found no command (the effort rows already dropped, or with
   * JointQpEffortInfeasible::Fault not the cause): the collision rows when there were any, else
   * the boxes. */
  [[nodiscard]] JointQpFailure Classify() const {
    return diagnostics.collision.activePairs > 0 ? JointQpFailure::Collision : JointQpFailure::Box;
  }

  /* Takes the solution as the command and records which constraints held it. */
  void Apply(Eigen::VectorXd const& solution) {
    segment.jerk = solution;
    Eigen::VectorXd const& scale = config.maxJerk;
    bool position = false;
    bool moved = false;
    for (Eigen::Index joint = 0; joint < joints; ++joint) {
      double const tolerance = kActiveFraction * scale[joint];
      auto const at = static_cast<size_t>(joint);
      position = position || (upperTightened[at] && upper[joint] - solution[joint] <= tolerance) ||
          (lowerTightened[at] && solution[joint] - lower[joint] <= tolerance);
      // A clamp at the plain jerk, acceleration or velocity limit stays on the plan's course.
      double const reachable =
          std::clamp(unconstrained[joint], plainLower[joint], plainUpper[joint]);
      moved = moved || std::abs(solution[joint] - reachable) > kReplanFraction * scale[joint];
    }
    bool effort = false;
    for (Eigen::Index joint = 0; joint < effortRows / 2; ++joint) {
      double const tolerance = kActiveFraction *
          (1.0 + std::abs(config.effort.lower[joint]) + std::abs(config.effort.upper[joint]));
      effort = effort || qp.RowSlack(rowCount + 2 * joint, solution) <= tolerance ||
          qp.RowSlack(rowCount + 2 * joint + 1, solution) <= tolerance;
    }
    bool collision = false;
    for (Eigen::Index index = 0; index < diagnostics.collision.activePairs; ++index) {
      DiffIkCollisionRow const& row = rows[static_cast<size_t>(index)];
      collision = collision ||
          row.rate.dot(solution) - row.lower <= kActiveFraction * (1.0 + std::abs(row.lower));
    }
    diagnostics.positionActive = position;
    diagnostics.effortActive = effort;
    diagnostics.collisionActive = collision;
    // Off its unconstrained optimum, the command leaves Ruckig's plan: the next solve replans.
    replanPending = moved || effort || collision;
  }

  /* The jerk that decelerates the joint toward rest as hard as its limits allow. */
  [[nodiscard]] double BrakingCommand(Eigen::Index joint) const {
    return BrakingJerk(
        segment.velocity[joint],
        segment.acceleration[joint],
        config.maxAcceleration[joint],
        config.maxJerk[joint],
        period);
  }

  /* Each joint decelerates toward rest as hard as its limits allow. */
  void Brake() {
    for (Eigen::Index joint = 0; joint < joints; ++joint) {
      segment.jerk[joint] = BrakingCommand(joint);
    }
  }

  /* Braking every joint, inside the boxes: a command every relaxed collision row admits. */
  void SetBrakingCommand() {
    for (Eigen::Index joint = 0; joint < joints; ++joint) {
      brakingCommand[joint] = std::clamp(BrakingCommand(joint), lower[joint], upper[joint]);
    }
  }

  /* Each collision row asks for no more than braking every joint gives its pair, so the rows admit
   * brakingCommand together. */
  void RelaxCollisionRows() {
    Eigen::VectorXd const& scale = config.maxJerk;
    for (Eigen::Index index = 0; index < diagnostics.collision.activePairs; ++index) {
      auto const at = static_cast<size_t>(index);
      DiffIkCollisionRow& row = rows[at];
      double const tolerance = kActiveFraction * row.rate.cwiseAbs().dot(scale);
      row.lower = std::min(row.lower, row.rate.dot(brakingCommand) - tolerance);
      qp.SetRow(rowSlots[at], row.rate, row.lower);
    }
  }

  /* JointQpCollisionRelaxation::MinimumViolation: the command x and slacks s of least
   * sum_k (s_k / S_k)^2 + w ||(x - b) / D||^2 with r_k'x + s_k >= b_k, s >= 0 and x in the boxes
   * (S_k row k's reach, b the braking command, D the variables' scale, w
   * kRelaxationRegularization); each row then keeps r_k'x, or its own bound where x meets it.
   * False, changing no row, when that QP finds no solution. */
  [[nodiscard]] bool RelaxCollisionRowsMinimally() {
    Eigen::VectorXd const& scale = config.maxJerk;
    Eigen::MatrixXd& hessian = relaxQp.Hessian();
    Eigen::VectorXd& gradient = relaxQp.Gradient();
    hessian.setZero();
    gradient.setZero();
    relaxLower.head(joints) = lower;
    relaxUpper.head(joints) = upper;
    relaxScale.head(joints) = scale;
    for (Eigen::Index joint = 0; joint < joints; ++joint) {
      double const weight = kRelaxationRegularization / (scale[joint] * scale[joint]);
      hessian(joint, joint) = weight;
      gradient[joint] = -weight * brakingCommand[joint];
    }
    for (Eigen::Index slot = 0; slot < rowCount; ++slot) {
      Eigen::Index const slack = joints + slot;
      relaxLower[slack] = 0.0;
      relaxUpper[slack] = 0.0;
      relaxScale[slack] = 1.0;
      hessian(slack, slack) = 1.0;
      relaxQp.ClearRow(slot);
    }
    for (Eigen::Index index = 0; index < diagnostics.collision.activePairs; ++index) {
      DiffIkCollisionRow const& row = rows[static_cast<size_t>(index)];
      double const reach = row.rate.cwiseAbs().dot(scale);
      if (!std::isfinite(row.lower) || !(reach > 0.0)) {
        continue;
      }
      Eigen::Index const slack = joints + index;
      relaxUpper[slack] = kInfinity;
      relaxScale[slack] = reach;
      hessian(slack, slack) = 1.0 / (reach * reach);
      relaxCoefficients.head(joints) = row.rate;
      relaxCoefficients.tail(rowCount).setZero();
      relaxCoefficients[slack] = 1.0;
      relaxQp.SetRow(index, relaxCoefficients, row.lower);
    }
    relaxQp.SetBox(relaxLower, relaxUpper);
    relaxQp.SetScale(relaxScale);
    if (relaxQp.Solve().status != Status::Ok) {
      return false;
    }
    auto const command = relaxQp.Solution().head(joints);
    for (Eigen::Index index = 0; index < diagnostics.collision.activePairs; ++index) {
      auto const at = static_cast<size_t>(index);
      DiffIkCollisionRow& row = rows[at];
      double const tolerance = kActiveFraction * row.rate.cwiseAbs().dot(scale);
      row.lower = std::min(row.lower, row.rate.dot(command) - tolerance);
      qp.SetRow(rowSlots[at], row.rate, row.lower);
    }
    return true;
  }

  /* The collision rows' shortfall at x below their bounds before relaxing (rowTarget), each in its
   * row's reach, squared and summed. */
  [[nodiscard]] double Shortfall(Eigen::VectorXd const& x) const {
    Eigen::VectorXd const& scale = config.maxJerk;
    double total = 0.0;
    for (Eigen::Index index = 0; index < diagnostics.collision.activePairs; ++index) {
      DiffIkCollisionRow const& row = rows[static_cast<size_t>(index)];
      double const reach = row.rate.cwiseAbs().dot(scale);
      if (std::isfinite(rowTarget[index]) && reach > 0.0) {
        double const shortfall = std::max(0.0, rowTarget[index] - row.rate.dot(x)) / reach;
        total += shortfall * shortfall;
      }
    }
    return total;
  }

  /* Measures the pairs (CollisionPairs), sets each pair's floor at the first solve after a reset,
   * gives the far pairs a row, and fills a row per selected pair; clears the rest. */
  void UpdateCollisionRows() {
    collisions.Measure(workspace, measuredWorkspace, diagnostics.collision);
    unsafePair = false;
    // How long the arm takes to stop with every joint braking at beta a_max and beta j_max.
    stopTime = 0.0;
    double const beta = config.brakingScale;
    for (Eigen::Index joint = 0; joint < joints; ++joint) {
      stopTime = std::max(
          stopTime,
          std::abs(segment.acceleration[joint]) / (beta * config.maxJerk[joint]) +
              std::abs(segment.velocity[joint]) / (beta * config.maxAcceleration[joint]));
    }
    double const safety = config.collision.safetyDistance;
    startInside = false;
    if (floorsPending) {
      bool const holdGap = config.startInsideSafety == JointQpStartInsideSafety::HoldGap;
      for (size_t index = 0; index < pairFloor.size(); ++index) {
        double const gap = collisions.PairAt(static_cast<int32_t>(index)).gap;
        bool const inside = std::isfinite(gap) && gap < safety;
        startInside = startInside || inside;
        pairFloor[index] = inside && holdGap ? gap - kFloorSlack : safety;
      }
      diagnostics.startInsideSafetySolves += startInside ? 1 : 0;
      floorsPending = false;
    }
    AdmitFarPairs();
    std::vector<CollisionPairs::Selected> const& selected =
        collisions.Select(diagnostics.collision);
    slotUsed.assign(slotUsed.size(), false);
    for (size_t index = 0; index < selected.size(); ++index) {
      CollisionPairs::Selected const& choice = selected[index];
      auto const slot = static_cast<Eigen::Index>(choice.slot);
      slotUsed.at(static_cast<size_t>(choice.slot)) = true;
      DiffIkCollisionRow& row = rows.at(index);
      row.pair = choice.pair;
      rowSlots[index] = slot;
      FillCollisionRow(collisions.PairAt(choice.pair), row, rowBias.at(index));
      qp.SetRow(slot, row.rate, row.lower);
    }
    for (Eigen::Index slot = 0; slot < rowCount; ++slot) {
      if (!slotUsed.at(static_cast<size_t>(slot))) {
        qp.ClearRow(slot);
      }
    }
    collisions.ReportWork(diagnostics.collision);
  }

  /* Every pair out to fastApproachReach gets a row (the closest maxActivePairs frame pairs): its
   * certificate binds only once the pair is within its braking distance, and is redundant before,
   * so a pair never meets its row too late to brake. */
  void AdmitFarPairs() {
    for (int32_t const index : collisions.FarPairs()) {
      CollisionPairs::Pair const& pair = collisions.PairAt(index);
      Eigen::Vector3d witnessA;
      Eigen::Vector3d witnessB;
      collisions.Witnesses(pair, witnessA, witnessB);
      Eigen::Vector3d const& normal = pair.distance.normal;
      double const rate = normal.dot(
          collisions.PointVelocity(workspace, pair.first, witnessA) -
          collisions.PointVelocity(workspace, pair.second, witnessB));
      collisions.Admit(index, rate, true);
    }
  }

  /* The braking a pair's gap is assumed to have along its normal, from its rate r (phi_dot = r'v):
   * half of beta sum_j |r_j| a_max_j, and the same for the jerk (JerkDiffIk's admission). */
  struct NormalBraking {
    double acceleration = 0.0;
    double jerk = 0.0;
    /* The largest normal jerk the joints' jerk limits allow, sum_j |r_j| j_max_j. */
    double reach = 0.0;
  };
  [[nodiscard]] NormalBraking Braking(Eigen::VectorXd const& rate) const {
    double const scale = 0.5 * config.brakingScale;
    double const reach = rate.cwiseAbs().dot(config.maxJerk);
    return {
        .acceleration = scale * rate.cwiseAbs().dot(config.maxAcceleration),
        .jerk = scale * reach,
        .reach = reach};
  }

  /* The row that keeps the pair's gap: rate'j >= lower (JerkDiffIk's second-order damper at the
   * step's end). */
  void FillCollisionRow(CollisionPairs::Pair const& pair, DiffIkCollisionRow& row, double& bias) {
    PrimitiveDistance const& distance = pair.distance;
    Eigen::Vector3d const& normal = distance.normal;
    row.distance = distance;
    row.distance.distance = pair.gap;
    row.atMeasured = pair.atMeasured;
    collisions.Witnesses(pair, row.witnessA, row.witnessB);
    double const floor = pairFloor[static_cast<size_t>(row.pair)];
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
    double const coreDistance = (distance.closestA - distance.closestB).norm();
    if (collisions.IsSphere(pair.first) && collisions.IsSphere(pair.second) &&
        coreDistance > kCoreDistanceFloor) {
      Eigen::Vector3d const relative = (pointJacobianA - pointJacobianB) * commandState.dq +
          (passivePointJacobianA - passivePointJacobianB) * passiveVelocity;
      double const along = normal.dot(relative);
      bias += (relative.squaredNorm() - along * along) / coreDistance;
    }
    // The gap's braking certificate (class comment): the normal jerk s = r'j must leave the gap,
    // after the step and while braking along the normal after it, above the pair's floor. The
    // velocity-dependent part of the gap's acceleration (bias) acts over the step; while braking it
    // fades with the arm's speed, so it is the margin b+ T^2 / 4 instead (b+ its closing part, T
    // the arm's stopping time). The test is monotone in s, so its least admissible s is found by
    // bisection.
    double const h = period;
    double const closing = -(row.rate.dot(segment.velocity) + row.passiveRate);
    double const controlled = -row.rate.dot(segment.acceleration);
    double const stepAcceleration = controlled - bias;
    NormalBraking const braking = Braking(row.rate);
    if (!(braking.acceleration > 0.0) || !(braking.jerk > 0.0)) {
      row.lower = -kInfinity;
      return;
    }
    double const biasMargin = std::max(0.0, -bias) * stopTime * stopTime / 4.0;
    double const room = std::max(pair.gap - floor - biasMargin, 0.0) + kGapTolerance;
    auto const safe = [&](double s) {
      double const closingJerk = -s;
      if (SegmentPeaks(closing, stepAcceleration, closingJerk, h).distance > room) {
        return false;
      }
      double const u1 = closing + h * (stepAcceleration + h * closingJerk / 2.0);
      double const c1 = controlled + h * closingJerk;
      return Displacement(closing, stepAcceleration, closingJerk, h) +
          BrakingExtent(u1, c1, braking.acceleration, braking.jerk, h).distance <=
          room;
    };
    // The largest normal jerk the boxes allow.
    double const hardest =
        row.rate.cwiseProduct(upper).cwiseMax(row.rate.cwiseProduct(lower)).sum();
    double bound = -braking.reach;
    if (TightenBound(hardest, bound, safe)) {
      row.lower = bound;
    } else {
      // No jerk in the boxes meets the certificate: the hardest braking along the normal, just
      // inside the boxes, which spends the braking the certificate held back. Brake and Fault
      // modes take no command with it (unsafePair).
      row.lower = hardest - kActiveFraction * braking.reach;
      unsafePair = true;
    }
  }

  /* A solve without an admissible command: the first one's cause and time, and the count. */
  void CountInfeasible(Status status, JointQpFailure failure, double time) {
    if (status != Status::Infeasible) {
      return;
    }
    if (diagnostics.infeasibleSolves == 0) {
      diagnostics.failure = failure;
      diagnostics.failureTime = time;
    }
    ++diagnostics.infeasibleSolves;
  }

  /* JointQpCollisionInfeasible::Brake. The collision rows certify each pair on its own with a
   * scalar normal braking model (FillCollisionRow's safe() with Braking(): half of beta
   * sum_j |r_j| a_max_j, and the same for the jerk, along the pair's normal, plus the bias margin).
   * That model is not the brake any command executes. Brake() stops each joint on its own at its
   * full limits (BrakingJerk), unsynchronized, and braking each joint does not bound a pair's
   * closing by any normal braking: at closing speed 0, from one joint closing and one opening, the
   * model allows no further closing, while the joints' own stops close the pair by about
   * v^2/2 (1/a_close - 1/a_open) when the opening joint stops first, and the swept path bends
   * (JointQpTest.BrakingEachJointClosesWhatTheNormalModelHolds). So brake mode certifies the brake
   * it executes instead. CheckTail rolls out the step the QP accepted and then Brake()'s own jerks,
   * one per period at the full limits, until every joint rests (RollOut), and checks that profile
   * on the raw pair distances, DistancesAt as JointQp::CollisionDistances reports them; AcceptTail
   * stores it (JointQpTail). The stored, checked tail is the certified profile: a brake step
   * (BrakeStep) plays it back exactly (PlayTail) and never computes a new stop, so from one
   * accepted step to the next the reference follows a profile that keeps each pair at or above its
   * floor at every period boundary and at or above zero between them. The boundaries are measured
   * exactly; between them the check rests on the travel bound (PairLeverArms): two bodies' signed
   * distance changes by at most the largest displacement of their points, and a point moves by at
   * most sum_j L_pj |dq_j|. For the O1 labs' FR3 and 2F-85 capsules against a world sphere the
   * largest L_pj (joints 1 to 7, a fingertip capsule) are about 1.15, 1.15, 0.84, 0.76, 0.36, 0.36
   * and 0.28 m, so with every joint at its velocity cap (2.4, 2.4, 2.4, 2.4, 4.8, 3.8 and 4.8
   * rad/s) a point moves at most 13.9 m/s, 69 mm over a 200 Hz period; at 1 rad/s on joint 1
   * alone, 5.8 mm. A period whose measured ends leave its middle unproven is halved, up to
   * kTailBisections times. Not covered: a world body moved after the check (the check takes them as
   * static), passive joints (held as last measured), and the measured arm's tracking error (the
   * profile is the reference's). */

  /* At the first solve after Reset, the floors just set: at rest, the tail is rest at the reset
   * joints, which the floors certify; moving, every joint braking from the reset state, if that
   * passes CheckTail; else no tail is stored, and a brake step faults. */
  void StoreResetTail() {
    tailPending = false;
    if ((segment.velocity.array() == 0.0).all() && (segment.acceleration.array() == 0.0).all()) {
      tail.position.col(0) = segment.position;
      tail.velocity.col(0).setZero();
      tail.acceleration.col(0).setZero();
      tail.periods = 0;
      tail.next = 0;
      tail.stored = true;
    } else if (CheckTail(nullptr)) {
      SwapTails();
      tail.next = 0;
      tail.stored = true;
    }
  }

  /* The accepted solve's rollout (CheckTail's) becomes the stored tail, played from the period
   * after the accepted step; the brakes in a row end. */
  void AcceptTail() {
    SwapTails();
    tail.next = 1;
    tail.stored = true;
    diagnostics.consecutiveBrakes = 0;
    diagnostics.braked = false;
  }

  /* Exchanges the stored tail and the candidate rollout, without copying or allocating. */
  void SwapTails() {
    tail.position.swap(candidate.position);
    tail.velocity.swap(candidate.velocity);
    tail.acceleration.swap(candidate.acceleration);
    tail.jerk.swap(candidate.jerk);
    tail.periods = candidate.periods;
  }

  /* A brake step: plays back the stored tail's next period (PlayTail) and counts it. The
   * maxConsecutiveBrakes-th brake in a row returns SolverFailed; so does a brake with no tail
   * stored, which then brakes as the failure path does (Brake()). Otherwise returns status. */
  [[nodiscard]] Status BrakeStep(Status status) {
    collisions.ForgetSlots();
    replanPending = true;
    diagnostics.positionActive = false;
    diagnostics.effortActive = false;
    diagnostics.collisionActive = false;
    diagnostics.braked = true;
    ++diagnostics.brakeSolves;
    ++diagnostics.consecutiveBrakes;
    if (!tail.stored) {
      Brake();
      ++diagnostics.brakeFaults;
      return Status::SolverFailed;
    }
    PlayTail();
    if (diagnostics.consecutiveBrakes >= config.maxConsecutiveBrakes) {
      ++diagnostics.brakeFaults;
      return Status::SolverFailed;
    }
    return status;
  }

  /* The command state becomes the stored tail's next column and streams its jerk; past the tail's
   * end, the reference rests at its last column. One call per solve period: the columns are a
   * period apart. */
  void PlayTail() {
    int32_t const column = std::min(tail.next, tail.periods);
    segment.position = tail.position.col(column);
    if (tail.next < tail.periods) {
      segment.velocity = tail.velocity.col(column);
      segment.acceleration = tail.acceleration.col(column);
      segment.jerk = tail.jerk.col(column);
      ++tail.next;
    } else {
      segment.velocity.setZero();
      segment.acceleration.setZero();
      segment.jerk.setZero();
    }
  }

  /* A rollout joint's exact stop (RollOut). Repeated BrakingJerk never stops a joint: in discrete
   * time a period's braking (up to a_max h of speed) can step past its ramp's window (v <= a^2 / 2
   * j_max), and it ends in a chatter that never rests (at the O1 limits, a_max 9, j_max 4500 and h
   * 5 ms, the window is 0.009 rad/s wide and a period's braking 0.045 rad/s). So once the joint's
   * speed is at most a_max^2 / 2 j_max + a_max h, which a period's braking cannot step past zero,
   * it lands instead: a ramp at the jerk -a / (m h) for m = max(1, ceil(|a| / (j_max h))) periods
   * brings its acceleration a to 0, and the velocity v' it leaves (|v'| < a_max^2 / j_max + 1.5
   * a_max h) goes to 0 in a pulse of 2n periods, the jerk -v' / (n h)^2 for n of them and its
   * negative for n more, n = max(1, ceil(sqrt(|v'| / (j_max h^2))), ceil(|v'| / (a_max h))). Every
   * jerk is within j_max and every acceleration within a_max, and the joint ends at rest exactly,
   * to roundoff (whose own braking extent its last period's extents take in), with no jump in its
   * velocity or acceleration. */
  struct JointLanding {
    bool active = false;
    bool rested = false;
    int32_t ramp = 0;
    double rampJerk = 0.0;
    /* Periods left of the pulse; -1 until the ramp's end plans it. */
    int32_t pulse = -1;
    int32_t half = 0;
    double pulseJerk = 0.0;
  };

  /* Rolls the tail out into candidate from the command state: the first period at `first` (the
   * solve's command) or, without it, braking; then every joint braking as Brake() does, BrakingJerk
   * at its full limits, one jerk per period, until it lands exactly at rest (JointLanding). Per
   * period and joint, rollUp and rollDown hold how far the joint moves above and below the period's
   * starting position. False when the joints do not all rest within the capacity. */
  [[nodiscard]] bool RollOut(Eigen::VectorXd const* first) {
    double const h = period;
    candidate.position.col(0) = segment.position;
    candidate.velocity.col(0) = segment.velocity;
    candidate.acceleration.col(0) = segment.acceleration;
    std::fill(landings.begin(), landings.end(), JointLanding{});
    for (int32_t k = 0; k < tailCapacity; ++k) {
      bool moving = false;
      for (Eigen::Index joint = 0; joint < joints; ++joint) {
        double const v = candidate.velocity(joint, k);
        double const a = candidate.acceleration(joint, k);
        double const aMax = config.maxAcceleration[joint];
        double const jMax = config.maxJerk[joint];
        JointLanding& landing = landings[static_cast<size_t>(joint)];
        double const j =
            k == 0 && first != nullptr ? (*first)[joint] : TailJerk(joint, v, a, landing);
        candidate.jerk(joint, k) = j;
        rollUp(joint, k) = SegmentPeaks(v, a, j, h).distance;
        rollDown(joint, k) = SegmentPeaks(-v, -a, -j, h).distance;
        candidate.position(joint, k + 1) = candidate.position(joint, k) + Displacement(v, a, j, h);
        double velocity = v + h * (a + h * j / 2.0);
        double acceleration = a + h * j;
        if (landing.active && landing.ramp == 0 && landing.pulse < 0) {
          // The ramp has ended: the pulse that stops the velocity it left.
          double const left = std::abs(velocity);
          int32_t const n = std::max(
              {1,
               static_cast<int32_t>(std::ceil(std::sqrt(left / (jMax * h * h)))),
               static_cast<int32_t>(std::ceil(left / (aMax * h)))});
          landing.half = n;
          landing.pulse = velocity == 0.0 ? 0 : 2 * n;
          landing.pulseJerk = -velocity / (n * n * h * h);
        }
        if (landing.active && landing.ramp == 0 && landing.pulse == 0) {
          // Landed: the joint rests, and what roundoff left of its motion brakes within this
          // period's extents.
          rollUp(joint, k) += BrakingExtent(velocity, acceleration, aMax, jMax, h).distance;
          rollDown(joint, k) += BrakingExtent(-velocity, -acceleration, aMax, jMax, h).distance;
          velocity = 0.0;
          acceleration = 0.0;
          landing.active = false;
          landing.rested = true;
        }
        candidate.velocity(joint, k + 1) = velocity;
        candidate.acceleration(joint, k + 1) = acceleration;
        moving = moving || landing.active || velocity != 0.0 || acceleration != 0.0;
      }
      if (!moving) {
        candidate.periods = k + 1;
        return true;
      }
    }
    return false;
  }

  /* The tail's jerk for a joint at (v, a) after the accepted step: Brake()'s (BrakingJerk at its
   * full limits) until the joint is slow enough to land, then its landing's (JointLanding, whose
   * pulse RollOut plans when the ramp ends); zero at rest. */
  [[nodiscard]] double TailJerk(Eigen::Index joint, double v, double a, JointLanding& landing)
      const {
    if (landing.rested || (!landing.active && v == 0.0 && a == 0.0)) {
      return 0.0;
    }
    double const h = period;
    double const aMax = config.maxAcceleration[joint];
    double const jMax = config.maxJerk[joint];
    if (!landing.active) {
      if (std::abs(v) > aMax * aMax / (2.0 * jMax) + aMax * h) {
        return BrakingJerk(v, a, aMax, jMax, h);
      }
      landing.active = true;
      landing.ramp = std::max(1, static_cast<int32_t>(std::ceil(std::abs(a) / (jMax * h))));
      landing.rampJerk = -a / (landing.ramp * h);
    }
    if (landing.ramp > 0) {
      --landing.ramp;
      return landing.rampJerk;
    }
    double const jerk = landing.pulse > landing.half ? landing.pulseJerk : -landing.pulseJerk;
    --landing.pulse;
    return jerk;
  }

  /* Rolls the tail out (RollOut) and checks it on the raw pair distances: every pair at or above
   * its floor (pairFloor) less tailFloorSlack, but not below zero (nor below its floor, where that
   * is lower), at every period boundary, and at or above zero (its floor, where that is lower)
   * between them. A pair's distance falls from a measured state by at
   * most the travel bound sum_j L_pj max |q_j(t) - q_j(t_k)| (PairLeverArms), so the check
   * measures only where that bound outruns a pair's margin over its boundary floor; a pair whose
   * margin covers the rest of the rollout drops out, and when every pair's does at the first
   * state, the bound alone clears the tail. Cost: one DistancesAt (a forward kinematics pass and
   * every pair's distance) at the first state, which is all far from every floor; at worst one
   * per rollout state and 2^kTailBisections - 1 more inside each period, (tailCapacity + 1)
   * 2^kTailBisections in all: about 2100 at the O1 limits (129 periods at 200 Hz). */
  [[nodiscard]] bool CheckTail(Eigen::VectorXd const* first) {
    if (!RollOut(first)) {
      return false;
    }
    int32_t const periods = candidate.periods;
    // From each period's start to the rollout's end, each joint's highest and lowest position.
    suffixHigh.col(periods) = candidate.position.col(periods);
    suffixLow.col(periods) = candidate.position.col(periods);
    for (int32_t k = periods - 1; k >= 0; --k) {
      suffixHigh.col(k) =
          (candidate.position.col(k) + rollUp.col(k)).cwiseMax(suffixHigh.col(k + 1));
      suffixLow.col(k) =
          (candidate.position.col(k) - rollDown.col(k)).cwiseMin(suffixLow.col(k + 1));
    }
    std::fill(tailOpen.begin(), tailOpen.end(), char{1});
    if (!MeasureTail(candidate.position.col(0), tailDistances)) {
      return false;
    }
    int32_t anchor = 0;
    for (;;) {
      // Each open pair's margin over its floor at the anchor, the last measured state; a pair the
      // travel bound clears to the rollout's end drops out.
      excursion = (suffixHigh.col(anchor) - candidate.position.col(anchor))
                      .cwiseMax(candidate.position.col(anchor) - suffixLow.col(anchor));
      bool open = false;
      for (size_t pair = 0; pair < tailOpen.size(); ++pair) {
        if (tailOpen[pair] == 0) {
          continue;
        }
        // The slack never takes a boundary below what ClearBetween keeps between boundaries.
        double const boundaryFloor =
            std::max(pairFloor[pair] - config.tailFloorSlack, std::min(0.0, pairFloor[pair]));
        double const aboveFloor = tailDistances[pair] - boundaryFloor;
        if (!(aboveFloor >= 0.0)) {
          return false;
        }
        tailMargins[pair] = aboveFloor;
        tailOpen[pair] =
            leverArms.row(static_cast<Eigen::Index>(pair)).dot(excursion) > aboveFloor ? 1 : 0;
        open = open || tailOpen[pair] != 0;
      }
      if (!open) {
        return true;
      }
      diagnostics.tailChecks += anchor == 0 ? 1 : 0;
      // The periods from the anchor the open pairs' margins cover.
      deviation.setZero();
      int32_t k = anchor;
      for (; k < periods; ++k) {
        deviation =
            deviation
                .cwiseMax(
                    candidate.position.col(k) + rollUp.col(k) - candidate.position.col(anchor))
                .cwiseMax(
                    candidate.position.col(anchor) - candidate.position.col(k) + rollDown.col(k));
        if (!Covered(deviation)) {
          break;
        }
      }
      if (k == periods) {
        return true;
      }
      if (k > anchor) {
        // Boundary k is covered: measure there and go on from it.
        anchor = k;
        if (!MeasureTail(candidate.position.col(anchor), tailDistances)) {
          return false;
        }
        continue;
      }
      // Not even the anchor's own period: measure its end (its floors are checked as the next
      // anchor), and bound its middle from both ends.
      if (!MeasureTail(candidate.position.col(k + 1), nextDistances) ||
          !ClearBetween(k, 0.0, period, tailDistances, nextDistances, 0)) {
        return false;
      }
      std::swap(tailDistances, nextDistances);
      anchor = k + 1;
    }
  }

  /* Whether every open pair's travel bound over `spread` stays inside its margin at the anchor. */
  [[nodiscard]] bool Covered(Eigen::VectorXd const& spread) const {
    for (size_t pair = 0; pair < tailOpen.size(); ++pair) {
      if (tailOpen[pair] != 0 &&
          leverArms.row(static_cast<Eigen::Index>(pair)).dot(spread) > tailMargins[pair]) {
        return false;
      }
    }
    return true;
  }

  /* Whether every open pair stays at or above zero (its floor, where that is lower) over [t0, t1]
   * of rollout period k, from its distances d0 at t0 and d1 at t1: the first half bounded from d0
   * and the second from d1 by the travel bound; where that falls short, the halves' shared point is
   * measured and each half checked the same way, up to kTailBisections deep. */
  [[nodiscard]] bool ClearBetween(
      int32_t k,
      double t0,
      double t1,
      std::vector<double> const& d0,
      std::vector<double> const& d1,
      int32_t depth) {
    double const middle = 0.5 * (t0 + t1);
    // Each joint's largest deviation over the first half from its value at t0, and over the second
    // half from its value at t1.
    for (Eigen::Index joint = 0; joint < joints; ++joint) {
      double const j = candidate.jerk(joint, k);
      auto const spread = [&](double from, double to, bool fromEnd) {
        double const v = candidate.velocity(joint, k) + from * candidate.acceleration(joint, k) +
            from * from * j / 2.0;
        double const a = candidate.acceleration(joint, k) + from * j;
        double const up = SegmentPeaks(v, a, j, to - from).distance;
        double const down = SegmentPeaks(-v, -a, -j, to - from).distance;
        if (!fromEnd) {
          return std::max(up, down);
        }
        double const moved = Displacement(v, a, j, to - from);
        return std::max(up - moved, moved + down);
      };
      startDeviation[joint] = spread(t0, middle, false);
      endDeviation[joint] = spread(middle, t1, true);
    }
    bool clear = true;
    for (size_t pair = 0; pair < tailOpen.size() && clear; ++pair) {
      if (tailOpen[pair] == 0) {
        continue;
      }
      auto const row = leverArms.row(static_cast<Eigen::Index>(pair));
      double const lowest = std::min(0.0, pairFloor[pair]);
      clear = d0[pair] - row.dot(startDeviation) >= lowest &&
          d1[pair] - row.dot(endDeviation) >= lowest;
    }
    if (clear) {
      return true;
    }
    if (depth >= kTailBisections) {
      return false;
    }
    std::vector<double>& atMiddle = halfDistances[static_cast<size_t>(depth)];
    for (Eigen::Index joint = 0; joint < joints; ++joint) {
      halfPosition[joint] = candidate.position(joint, k) +
          Displacement(candidate.velocity(joint, k),
                       candidate.acceleration(joint, k),
                       candidate.jerk(joint, k),
                       middle);
    }
    return MeasureTail(halfPosition, atMiddle) &&
        ClearBetween(k, t0, middle, d0, atMiddle, depth + 1) &&
        ClearBetween(k, middle, t1, atMiddle, d1, depth + 1);
  }

  /* The pair distances with the controlled joints at q into out (DistancesAt, the passive joints
   * as last measured), counted in tailEvaluations. */
  [[nodiscard]] bool MeasureTail(Eigen::Ref<Eigen::VectorXd const> q, std::vector<double>& out) {
    queryState.q = q;
    queryState.qPassive = commandState.qPassive;
    if (queryWorkspace.UpdateKinematics(queryState) != Status::Ok) {
      return false;
    }
    collisions.DistancesAt(queryWorkspace, out);
    ++diagnostics.tailEvaluations;
    return true;
  }

  ModelWorkspace workspace;
  ModelWorkspace measuredWorkspace;
  /* CollisionDistances' configuration and kinematics, apart from the solve's. */
  ModelWorkspace queryWorkspace;
  JointQpConfig config;
  CollisionPairs collisions;
  Eigen::Index joints;
  double period;
  Eigen::VectorXd margin;
  Eigen::Index effortRows;
  Eigen::Index rowCount;
  detail::RuckigPlanner planner;
  RowQp qp;
  /* JointQpCollisionRelaxation::MinimumViolation's QP in the command and one slack per row slot,
   * with its box, scale and row coefficients; and each row's bound before relaxing. */
  RowQp relaxQp;
  Eigen::VectorXd relaxLower;
  Eigen::VectorXd relaxUpper;
  Eigen::VectorXd relaxScale;
  Eigen::VectorXd relaxCoefficients;
  Eigen::VectorXd rowTarget;
  RobotState commandState;
  RobotState queryState;
  JerkSegment segment;
  Eigen::VectorXd target;
  Eigen::VectorXd planTarget;
  bool hasPlan = false;
  bool replanPending = true;
  Eigen::VectorXd sampledPosition;
  Eigen::VectorXd sampledVelocity;
  Eigen::VectorXd sampledAcceleration;
  Eigen::VectorXd freePosition;
  Eigen::VectorXd freeVelocity;
  Eigen::VectorXd planPosition;
  Eigen::VectorXd planVelocity;
  Eigen::VectorXd planAcceleration;
  /* The box on the command and its unconstrained optimum. */
  Eigen::VectorXd lower;
  Eigen::VectorXd upper;
  Eigen::VectorXd unconstrained;
  /* The box before the certificates tightened it: the jerk and acceleration limits. */
  Eigen::VectorXd plainLower;
  Eigen::VectorXd plainUpper;
  std::vector<bool> upperTightened;
  std::vector<bool> lowerTightened;
  /* Per joint, the model limits less the margin, and the limits the certificates keep to: those,
   * or past them where the command state is after a reset, ratcheting back. */
  Eigen::VectorXd boundUpper;
  Eigen::VectorXd boundLower;
  Eigen::VectorXd effectiveUpper;
  Eigen::VectorXd effectiveLower;
  Eigen::VectorXd effectiveCap;
  Eigen::VectorXd massTerm;
  Eigen::VectorXd coefficients;
  Eigen::VectorXd negated;
  /* Collision rows: the first diagnostics.collision.activePairs are this solve's. */
  std::vector<DiffIkCollisionRow> rows;
  std::vector<double> rowBias;
  std::vector<Eigen::Index> rowSlots;
  std::vector<bool> slotUsed;
  /* Per pair, the gap its row keeps: the safety distance, or less for a pair that started inside
   * it (JointQpStartInsideSafety::HoldGap); and whether the floors were set at this solve with a
   * pair inside the safety distance. */
  std::vector<double> pairFloor;
  bool floorsPending = true;
  bool startInside = false;
  /* The arm's stopping time at the last solve [s], and whether a pair's row
   * asked for the hardest braking. */
  double stopTime = 0.0;
  bool unsafePair = false;
  /* SetBrakingCommand's. */
  Eigen::VectorXd brakingCommand;
  Eigen::Matrix3Xd pointJacobianA;
  Eigen::Matrix3Xd pointJacobianB;
  Eigen::Matrix3Xd passivePointJacobianA;
  Eigen::Matrix3Xd passivePointJacobianB;
  mutable Eigen::VectorXd stopPosition;
  mutable Eigen::VectorXd stopVelocity;
  mutable Eigen::VectorXd stopAcceleration;
  JointQpDiagnostics diagnostics;
  TrajectoryIdGenerator ids;
  TrajectoryId trajectoryId;
  bool solvePending = true;
  bool isReset = false;
  /* JointQpCollisionInfeasible::Brake (CountInfeasible's comment): whether it is on; the travel
   * bound's lever arms (PairLeverArms); the most periods a rollout may take; the stored tail and
   * the candidate rollout; per rollout period and joint, how far the joint moves above and below
   * its position at the period's start, and from each period's start to the rollout's end its
   * highest and lowest position; whether the reset's tail is still to be stored; the check's pair
   * distances at the last measured state and at the next, each pair's margin over its floor there,
   * the pairs the travel bound has not cleared, and the distances and joints ClearBetween measures
   * at a period's points; and per joint the deviation from the last measured state, the excursion
   * to the rollout's end, and a half period's deviations. */
  bool brakeMode = false;
  /* Per joint, RollOut's landing. */
  std::vector<JointLanding> landings;
  Eigen::MatrixXd leverArms;
  int32_t tailCapacity = 0;
  JointQpTail tail;
  JointQpTail candidate;
  Eigen::MatrixXd rollUp;
  Eigen::MatrixXd rollDown;
  Eigen::MatrixXd suffixHigh;
  Eigen::MatrixXd suffixLow;
  bool tailPending = false;
  std::vector<double> tailDistances;
  std::vector<double> nextDistances;
  std::vector<double> tailMargins;
  std::vector<char> tailOpen;
  std::vector<std::vector<double>> halfDistances;
  Eigen::VectorXd halfPosition;
  Eigen::VectorXd deviation;
  Eigen::VectorXd excursion;
  Eigen::VectorXd startDeviation;
  Eigen::VectorXd endDeviation;
};

std::unique_ptr<JointQp> JointQp::Create(
    std::shared_ptr<RobotModel const> model,
    JointQpConfig const& config,
    std::string& error) {
  if (model == nullptr) {
    error = "JointQp needs a robot model";
    return nullptr;
  }
  if (error = ValidateConfig(config, *model); !error.empty()) {
    return nullptr;
  }
  JointQpConfig resolved = config;
  // The rows act on the jerk, so a pair approaching fast needs its row while still far: every pair
  // out to the reach gets one.
  resolved.collision.fastApproachRows = true;
  resolved.collision.fastApproachDistance =
      std::max(config.fastApproachReach, config.collision.influenceDistance);
  CollisionPairs collisions;
  if (error = CollisionPairs::Resolve(resolved.collision, *model, collisions); !error.empty()) {
    return nullptr;
  }
  Eigen::MatrixXd leverArms;
  if (resolved.collisionInfeasible == JointQpCollisionInfeasible::Brake) {
    error = PairLeverArms(collisions, resolved.collision.geometry.pairs.size(), *model, leverArms);
    if (!error.empty()) {
      return nullptr;
    }
  }
  return std::unique_ptr<JointQp>(new JointQp(
      std::make_unique<Impl>(
          model, std::move(resolved), std::move(collisions), std::move(leverArms))));
}

JointQp::JointQp(std::unique_ptr<Impl> impl) : _impl(std::move(impl)) {}

JointQp::~JointQp() = default;

Status JointQp::Reset(RobotState const& measured) {
  return _impl->Reset(measured);
}

Status JointQp::SetTarget(Eigen::VectorXd const& target) {
  return _impl->SetTarget(target);
}

Status JointQp::Update(RobotState const& measured, JointReference& out) {
  return _impl->Update(measured, out);
}

void JointQp::Sample(double time, JointReference& out) const {
  _impl->Sample(time, out);
}

Status JointQp::StopPosition(double time, Eigen::Ref<Eigen::VectorXd> stop) const {
  return _impl->StopPosition(time, stop);
}

double JointQp::TimeToGo(double time) const {
  return _impl->TimeToGo(time);
}

JointQpDiagnostics const& JointQp::Diagnostics() const {
  return _impl->diagnostics;
}

JointQpConfig const& JointQp::Config() const {
  return _impl->config;
}

Eigen::VectorXd const& JointQp::Target() const {
  return _impl->target;
}

JerkSegment const& JointQp::Segment() const {
  return _impl->segment;
}

std::vector<DiffIkCollisionRow> const& JointQp::CollisionRows() const {
  return _impl->rows;
}

JointQpTail const& JointQp::Tail() const {
  return _impl->tail;
}

std::optional<int32_t> JointQp::FindCollisionBody(std::string_view name) const {
  std::optional<int32_t> const body = _impl->collisions.FindBody(name);
  if (!body || _impl->collisions.BodyAt(*body).frame) {
    return std::nullopt;
  }
  return body;
}

Status JointQp::SetCollisionBodyPose(int32_t body, pinocchio::SE3 const& pose) {
  return _impl->collisions.SetBodyPose(body, pose) ? Status::Ok : Status::InvalidConfig;
}

Status JointQp::CollisionDistances(Eigen::VectorXd const& q, std::vector<double>& out) {
  Impl& impl = *_impl;
  if (q.size() != impl.joints || !q.allFinite()) {
    return Status::InvalidState;
  }
  impl.queryState.q = q;
  impl.queryState.qPassive = impl.commandState.qPassive;
  Status const status = impl.queryWorkspace.UpdateKinematics(impl.queryState);
  if (status != Status::Ok) {
    return status;
  }
  impl.collisions.DistancesAt(impl.queryWorkspace, out);
  return Status::Ok;
}

std::vector<std::pair<std::string, std::string>> JointQp::CollisionPairNames() const {
  return _impl->collisions.PairNames();
}

} // namespace superdex::control
