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

#include <superdex/control/collision_geometry.h>
#include <superdex/control/diff_ik.h>
#include <superdex/control/robot_model.h>

#include <Eigen/Core>

#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace superdex::control {

/* @brief A DiffIk configuration's collision bodies and pairs on a model, shared by both IK
 * formulations: it places the bodies, measures the pairs (culled by frame spheres, and at the
 * measured configuration too with rowsAtMeasured), picks the closest frame pairs for the rows
 * with stable row slots, and gives the witness points' Jacobians. How a pair becomes a row is
 * the formulation's. No heap allocation after Resolve. */
class CollisionPairs {
 public:
  /* A collision body, placed in the world each solve. Its frame Jacobian is computed at most once
   * per solve, when a row first needs it. */
  struct Body {
    std::optional<FrameId> frame; // empty for the world
    SweptSphere local; // a box's center, radius 0
    SweptSphere world;
    std::optional<OrientedBox> localBox;
    std::optional<OrientedBox> worldBox;
    /* The geometry as the configuration declares it; a world body's local is it placed by its
     * last SetBodyPose. */
    SweptSphere declared;
    std::optional<OrientedBox> declaredBox;
    Eigen::Vector3d origin = Eigen::Vector3d::Zero();
    Matrix6Xd jacobian;
    Matrix6Xd passiveJacobian;
    bool jacobianCurrent = false;
    /* The frame origin's classical acceleration at zero joint acceleration and the frame's angular
     * velocity, for PointKinematics; computed at most once per solve. */
    Vector6d bias = Vector6d::Zero();
    Eigen::Vector3d angularVelocity = Eigen::Vector3d::Zero();
    bool biasCurrent = false;
    /* The frame's twist [v_origin; omega] (LOCAL_WORLD_ALIGNED), for PointVelocity. */
    Vector6d twist = Vector6d::Zero();
    bool twistCurrent = false;
    int32_t sphere = 0; /* its frame's bounding sphere */
    /* The passive columns its frame's Jacobian can have nonzero: [passiveBegin, passiveBegin +
     * passiveCount), from the frame's supporting joints. */
    int32_t passiveBegin = 0;
    int32_t passiveCount = 0;
    /* The same for the controlled columns. */
    int32_t controlledBegin = 0;
    int32_t controlledCount = 0;
    /* Per controlled column, the 1-norms of the frame Jacobian's J_v,j and J_w,j; computed at most
     * once per solve, for AddNormalRate. */
    Eigen::VectorXd linearNorms;
    Eigen::VectorXd angularNorms;
    bool normsCurrent = false;
    /* A capsule's half length plus its radius: every point of it lies within this of its
     * segment's midpoint. */
    double extent = 0.0;
  };

  struct Pair {
    int32_t first = 0;
    int32_t second = 0;
    int32_t framePair = 0;
    PrimitiveDistance distance; /* at q_d */
    bool hasNormal = false;
    /* The gap that selects and bounds the row: distance's, or with rowsAtMeasured the measured
     * configuration's when smaller (then atMeasured). */
    double gap = std::numeric_limits<double>::infinity();
    bool atMeasured = false;
    /* phi_dot when far, and whether the formulation admitted it (see FarPairs). */
    double approach = 0.0;
    bool admitted = false;
  };

  /* One row of this solve: the body pair that fills it and the QP row slot it holds. newSlot when
   * the slot changed hands this solve, so its warm start belongs to another pair. */
  struct Selected {
    int32_t pair = 0;
    int32_t slot = 0;
    bool newSlot = false;
  };

  /* The configuration's bodies, pairs and frame pairs on the model; an error message, or empty.
   * With the mode off there are none. With closePairRows, a frame pair (rowPerFramePair) also
   * fills rows with its other body pairs within phi_i, each with its own row and slot; its far
   * admitted pair is still its closest. These fill rows rank after every frame pair's closest, so
   * they take only rows no frame pair needs. Rows reserved stay one per frame pair, raised to the
   * largest frame pair's body pairs, and at most maxActivePairs. */
  [[nodiscard]] static std::string Resolve(
      DiffIkCollisionConfig const& config,
      RobotModel const& model,
      CollisionPairs& out,
      bool closePairRows = false);

  /* The work since the last Measure, for DiffIkCollisionDiagnostics. */
  struct WorkCounts {
    int32_t distances = 0;
    int32_t pairsBounded = 0;
    int32_t frameJacobians = 0;
    int32_t pointJacobians = 0;
  };
  /* Copies the work since the last Measure into diagnostics. */
  void ReportWork(DiffIkCollisionDiagnostics& diagnostics) const {
    diagnostics.distancesEvaluated = _work.distances;
    diagnostics.pairsBounded = _work.pairsBounded;
    diagnostics.frameJacobians = _work.frameJacobians;
    diagnostics.pointJacobians = _work.pointJacobians;
  }
  /* Rows reserved: at most maxActivePairs, and one per frame pair (per pair without
   * rowPerFramePair), but with closePairRows at least the largest frame pair's body pairs. */
  [[nodiscard]] Eigen::Index RowCount() const {
    return _rowCount;
  }

  /* Places the bodies at the commanded and the measured workspace and measures every pair. Sets
   * minDistance, marginViolated, degenerateNormal and the tracking monitor. */
  void Measure(
      ModelWorkspace const& commanded,
      ModelWorkspace const& measured,
      DiffIkCollisionDiagnostics& collision);

  /* With fastApproachRows, the body pairs (each its frame pair's closest) between phi_i and
   * fastApproachDistance after Measure. The formulation decides with Admit, before Select, which of
   * them get a row; a pair it does not admit gets none. */
  [[nodiscard]] std::vector<int32_t> const& FarPairs() const {
    return _farPairs;
  }
  /* Whether a pair's frame pair held a row in the last solve. */
  [[nodiscard]] bool HadRow(int32_t pair) const {
    return _framePairs[_pairs[pair].framePair].hadRow;
  }
  /* Admits a far pair to the selection, or not, with its phi_dot [m/s] at the command's current
   * velocity (negative when approaching). */
  void Admit(int32_t pair, double rate, bool admitted) {
    _pairs[pair].approach = rate;
    _pairs[pair].admitted = admitted;
  }

  /* The closest frame pairs within the influence distance, and with fastApproachRows the far
   * frame pairs the formulation admitted, at most RowCount rows, each frame pair filled by its
   * closest body pair, closest first; with closePairRows, then its other body pairs within phi_i
   * in the rows left, closest first. A row keeps its slot while it stays selected: a frame pair's,
   * or with closePairRows a body pair's. Sets activePairs (rows), pairsDropped, droppedBelowSafety
   * and fastApproachPairs. Slots freed this solve are in FreedSlots. */
  std::vector<Selected> const& Select(DiffIkCollisionDiagnostics& collision);
  [[nodiscard]] std::vector<int32_t> const& FreedSlots() const {
    return _freedSlots;
  }

  /* Frees every slot (after a failed solve or a reset). */
  void ForgetSlots();
  /* Forgets every pair's last normal, the fallback for touching cores (at reset). */
  void ForgetNormals();

  /* The index of the configuration's body `name`, or nullopt. */
  [[nodiscard]] std::optional<int32_t> FindBody(std::string_view name) const;
  /* Places world body `index` (one on "world") at `pose` in the model root frame: each point p of
   * the body as declared becomes pose * p, at the commanded and the measured configuration, and
   * the world's frame sphere follows. False, changing nothing, for a body on a model frame, an
   * index out of range or a pose that is not finite. No heap allocation. */
  [[nodiscard]] bool SetBodyPose(int32_t index, pinocchio::SE3 const& pose);
  /* Each pair's distance [m] with the bodies placed at `at`'s configuration, in the
   * configuration's pair order: every pair measured exactly (no culling, no frame pairs), world
   * bodies where SetBodyPose last put them. The solve's bodies, pairs and slots are unchanged.
   * Allocates only to grow `out`. */
  void DistancesAt(ModelWorkspace const& at, std::vector<double>& out);
  /* The configuration's pairs as their bodies' names (first, second), in pair order. */
  [[nodiscard]] std::vector<std::pair<std::string, std::string>> PairNames() const;

  [[nodiscard]] Pair const& PairAt(int32_t pair) const {
    return _pairs[pair];
  }
  [[nodiscard]] Body const& BodyAt(int32_t body) const {
    return _bodies[body];
  }
  /* A pair's closest surface points, on its first and second body. */
  void Witnesses(Pair const& pair, Eigen::Vector3d& first, Eigen::Vector3d& second) const;
  /* The point Jacobian of a body at a point at the commanded workspace, split into controlled and
   * passive columns. */
  void PointJacobian(
      ModelWorkspace& commanded,
      int32_t index,
      Eigen::Vector3d const& point,
      Eigen::Ref<Eigen::Matrix3Xd> controlled,
      Eigen::Ref<Eigen::Matrix3Xd> passive);
  /* PointJacobian's controlled columns only. */
  void PointJacobian(
      ModelWorkspace& commanded,
      int32_t index,
      Eigen::Vector3d const& point,
      Eigen::Ref<Eigen::Matrix3Xd> controlled);
  /* Adds direction' J_P,j, J_P the controlled point Jacobian at point, to rate per controlled
   * column, from the frame Jacobian's columns without forming J_P: direction' J_v,j -
   * J_w,j' (direction x (point - origin)). Adds |J_v,j|_1 + |J_w,j|_1 |point - origin| to scale,
   * which bounds both this and PointJacobian's products, so the two agree to a few roundings of
   * it. */
  void AddNormalRate(
      ModelWorkspace& commanded,
      int32_t index,
      Eigen::Vector3d const& point,
      Eigen::Vector3d const& direction,
      Eigen::Ref<Eigen::VectorXd> rate,
      Eigen::Ref<Eigen::VectorXd> scale);
  /* PointJacobian, and the point's classical acceleration at zero joint acceleration, at the
   * commanded workspace with the command's joint velocities. */
  Eigen::Vector3d PointKinematics(
      ModelWorkspace& commanded,
      int32_t index,
      Eigen::Vector3d const& point,
      Eigen::VectorXd const& velocity,
      Eigen::VectorXd const& passiveVelocity,
      Eigen::Ref<Eigen::Matrix3Xd> controlled,
      Eigen::Ref<Eigen::Matrix3Xd> passive);
  /* The velocity of a point fixed to a body at the commanded workspace (its frame's twist, passive
   * joints included): no Jacobian is formed. */
  Eigen::Vector3d
  PointVelocity(ModelWorkspace const& commanded, int32_t index, Eigen::Vector3d const& point);
  /* A sphere's closest point is its center, a material point; a capsule's or a box's slides. */
  [[nodiscard]] bool IsSphere(int32_t body) const {
    return !_bodies[body].worldBox && _bodies[body].local.start == _bodies[body].local.end;
  }

 private:
  /* A sphere enclosing every body on one frame, for cullByFrameSpheres. */
  struct FrameSphere {
    std::optional<FrameId> frame; // empty for the world
    Eigen::Vector3d center = Eigen::Vector3d::Zero(); /* in the frame */
    double radius = 0.0;
    Eigen::Vector3d world = Eigen::Vector3d::Zero();
  };

  /* The pairs sharing one row, which the closest of them fills: the body pairs between two
   * frames with rowPerFramePair, otherwise a single pair. */
  struct FramePair {
    int32_t closest = 0; /* index into the pairs */
    /* Whether one of its body pairs held a row in the last Select. */
    bool hadRow = false;
    int32_t pairCount = 0;
    /* Its pairs: _framePairPairs[begin, begin + pairCount). */
    int32_t begin = 0;
    /* During Measure: its pairs left by the cull, the one with the smallest lower bound (measured
     * first), and the smallest gap measured so far. */
    int32_t unculled = 0;
    int32_t first = -1;
    double best = std::numeric_limits<double>::infinity();
  };

  void PlaceBodies(
      ModelWorkspace const& at,
      std::vector<Body>& placed,
      std::vector<FrameSphere>& spheres) const;
  [[nodiscard]] static double
  CullBound(Body const& first, Body const& second, std::vector<FrameSphere> const& spheres);
  /* Measures one pair exactly at q_d (and the measured configuration with rowsAtMeasured). */
  void MeasurePair(Pair& pair, DiffIkCollisionDiagnostics& collision);
  [[nodiscard]] bool Candidate(int32_t framePair) const;
  /* What owns a row slot: the pair's frame pair, or with closePairRows the pair itself. */
  [[nodiscard]] int32_t RowKey(int32_t pair) const {
    return _closePairRows ? pair : _pairs[pair].framePair;
  }
  static std::vector<FrameSphere> FrameSpheres(std::vector<Body>& bodies);
  /* Refits frame sphere `index` to its bodies as FrameSpheres fits it, without allocating. */
  static void FitSphere(std::vector<Body> const& bodies, int32_t index, FrameSphere& sphere);

  DiffIkCollisionConfig _config;
  std::vector<Body> _bodies;
  std::vector<Body> _measuredBodies;
  std::vector<Pair> _pairs;
  std::vector<FramePair> _framePairs;
  std::vector<FrameSphere> _spheres;
  std::vector<FrameSphere> _measuredSpheres;
  /* DistancesAt's bodies and frame spheres, placed apart from the solve's. */
  std::vector<Body> _queryBodies;
  std::vector<FrameSphere> _querySpheres;
  bool _closePairRows = false;
  /* Each frame pair's pairs, contiguous. */
  std::vector<int32_t> _framePairPairs;
  /* Select's candidate pairs, closest first once sorted. */
  std::vector<int32_t> _candidates;
  /* Per row key, the slot it holds (or -1) and whether this Select picked it; per slot, its key
   * (or -1). A key keeps its slot while it stays selected, so the slot's warm-start multiplier
   * stays its own. */
  std::vector<int32_t> _keySlots;
  std::vector<char> _keySelected;
  std::vector<int32_t> _slotKeys;
  std::vector<Selected> _selected;
  std::vector<int32_t> _freedSlots;
  std::vector<int32_t> _farPairs;
  /* Measure's pairs that share their frame pair, with their lower bounds. */
  std::vector<int32_t> _shared;
  std::vector<double> _bounds;
  Eigen::Index _rowCount = 0;
  WorkCounts _work;
};

} // namespace superdex::control
