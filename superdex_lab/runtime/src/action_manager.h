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

#include "actions/action_slice.h"

#include <mochi_core/utils/span.h>
#include <superdex/control/ik_reference.h>
#include <superdex/control/joint_qp.h>
#include <superdex/control/joint_trajectory_filter.h>
#include <superdex/control/reference.h>
#include <superdex/control/robot_model.h>

#include <Eigen/Core>

#include <array>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace superdex::lab {

/// The robot's joint positions and velocities by DOF at the start of a physics step.
struct JointState {
  mochi::Span<mochi::real const> positions;
  mochi::Span<mochi::real const> velocities;
};

/// One controller's joint reference for a physics step, one value per DOF of the controller.
struct JointReferenceOut {
  mochi::Span<mochi::real> positions;
  mochi::Span<mochi::real> velocities;
  mochi::Span<mochi::real> accelerations;
};

/// A joint filter's state, for observations (`<controller>.filter.*`): the reference it last
/// wrote (positions, velocities, accelerations), one value per DOF of its controller; a Ruckig
/// filter's also its stop point (where the reference would come to rest if it braked now, see
/// control::JointTrajectoryFilter::StopPosition), empty for other filters. Each is valid until the
/// filter's next Reset, Apply or State.
struct ActionFilterState {
  mochi::Span<double const> positions;
  mochi::Span<double const> velocities;
  mochi::Span<double const> accelerations;
  mochi::Span<double const> stop;
};

/// A diff_ik filter's view of the arm's conditioning at its last physics step, for observations
/// (`<controller>.ik.*`), with J the TCP's 6 x n Jacobian at the measured joints and N = I - J⁺J
/// (pinv rcond 1e-6): `sigma` [σ_pos = σ₃(J_p), σ_w6 = σ_min(diag(1, 1, 1, √.05, √.05, √.05) J),
/// their rates over the last 0.02 s]; `nullSpeed` ‖N q̇‖ now and 0.02, 0.04, 0.08, 0.16, 0.32 and
/// 0.64 s ago; `selfMotion` ∫‖N q̇‖ dt over the last second; `velocity` the IK reference's joint
/// velocity; `postureOffset` the IK's posture target minus the nominal SetPostureOffset gives;
/// `margin` each joint's distance to its nearer position limit. Each is valid until the next Apply.
struct IkConditioning {
  mochi::Span<double const> sigma;
  mochi::Span<double const> nullSpeed;
  mochi::Span<double const> selfMotion;
  mochi::Span<double const> velocity;
  mochi::Span<double const> postureOffset;
  mochi::Span<double const> margin;
};

/// A diff_ik filter's Cartesian reference for its TCP, in its input's frame (`<controller>.filter.
/// tcp_*`): the pose (x, y, z, qx, qy, qz, qw, w >= 0), and the twist and the classical
/// acceleration of the TCP's origin ([linear, angular], in the frame's axes).
struct TcpReference {
  std::array<double, 7> pose{};
  std::array<double, 6> twist{};
  std::array<double, 6> acceleration{};
};

/// A filter's solves since its last Reset that gave up a collision certificate to keep a reference:
/// one pair's row braked as hard as the joints allow (`unsafePairs`), or the rows relaxed
/// (`relaxed`), and of those with a minimum-violation relaxation the ones that fell back to braking
/// every joint (`relaxationFallbacks`); and all its solves (`solves`). With obstacleInfeasible
/// "brake", which gives up no certificate: its brake steps since its last Reset (`brakes`), those
/// of them after which its reference one solve period later overlapped (`brakeOverlaps`), and the
/// brake steps in a row up to its last solve (`consecutiveBrakes`, a level, not a count: the
/// decision's is its last). With obstacleInfeasible "fault", which gives up no certificate either:
/// its solves since its last Reset that were infeasible because a pair's certificate went unmet
/// (`unsafePairFaults`) or because its collision rows admitted no command together
/// (`conflictFaults`). Its solves since its last Reset whose effort rows were dropped
/// (`effortDropped`, control::JointQpDiagnostics::effortDroppedSolves) and, with effortInfeasible
/// "fault", that were infeasible because of them (`effortFaults`); and its solves that found a pair
/// inside the safety distance at the reset (`startInsideSafety`, at most one per Reset). Per
/// control::Status, indexed by its value, its QP's updates since its last Reset that returned it, a
/// refusal before any solve included (`failedSolves`, control::JointQpDiagnostics::failedSolves;
/// Ok's entry stays 0).
struct ActionFilterFallbacks {
  uint64_t unsafePairs = 0;
  uint64_t relaxed = 0;
  uint64_t relaxationFallbacks = 0;
  uint64_t solves = 0;
  uint64_t brakes = 0;
  uint64_t brakeOverlaps = 0;
  uint64_t consecutiveBrakes = 0;
  uint64_t unsafePairFaults = 0;
  uint64_t conflictFaults = 0;
  uint64_t effortDropped = 0;
  uint64_t effortFaults = 0;
  uint64_t startInsideSafety = 0;
  std::array<uint64_t, superdex::control::kJointQpStatusCount> failedSolves{};

  friend bool operator==(ActionFilterFallbacks const&, ActionFilterFallbacks const&) = default;
};

/// What a joint delta slice from the target adds its scaled values to besides the held input
/// (ActionSpec::deltaFrom "filter" or "stop"), computed at the decision: its Ruckig filter's
/// reference now (`Filter`) or stop point, where the reference would come to rest if it braked now
/// (`Stop`).
enum class DeltaAnchor { Held, Filter, Stop };

/// Shapes one controller's held input, as the action slices write it, into the joint reference its
/// controller tracks (see ActionManager). A filter keeps its own clock, as the robot's controllers
/// do: zero at Reset, advanced by each Apply's step after it samples.
class ActionFilter {
 public:
  virtual ~ActionFilter() = default;
  /// Restarts from the controller's joints in `joints` toward `input`, as at an episode's start.
  virtual void Reset(mochi::Span<mochi::real const> input, JointState joints) = 0;
  /// A decision's input follows: the next Apply's is the decision's.
  virtual void Decide() {}
  /// Writes the reference at the start of the next physics step, `dt` long, toward `input`.
  virtual void Apply(
      mochi::Span<mochi::real const> input,
      JointState joints,
      double dt,
      JointReferenceOut out) = 0;
  /// The joint reference; a diff_ik filter's is its IK's (no stop point), empty for the mjlab
  /// diff_ik filter.
  [[nodiscard]] virtual ActionFilterState State() const {
    return {};
  }
  /// A diff_ik filter's Cartesian reference at its last Apply (see TcpReference): its IK's target
  /// filter's reference, which the IK followed, or without a target filter its model's TCP at the
  /// joint reference; none for other filters, and for a diff_ik filter with neither.
  [[nodiscard]] virtual std::optional<TcpReference> CartesianReference() const {
    return std::nullopt;
  }
  /// A diff_ik filter's conditioning (see IkConditioning); none for other filters.
  [[nodiscard]] virtual std::optional<IkConditioning> Conditioning() const {
    return std::nullopt;
  }
  /// A diff_ik filter with its model: writes its model's TCP pose at `joints` (a robot's DOFs) as
  /// its input (x, y, z, qx, qy, qz, qw, w >= 0) and returns true; false for other filters.
  virtual bool ToolPose(JointState /*joints*/, mochi::Span<mochi::real> /*pose*/) const {
    return false;
  }
  /// A diff_ik filter's mid-motion start for its next Reset: [the joints' accelerations (one per
  /// DOF), the TCP pose (x, y, z, qx, qy, qz, qw), its twist and acceleration (linear, angular)],
  /// all in its input's frame; empty restarts at rest. Other filters ignore it.
  virtual void SetResetSeed(mochi::Span<float const> /*seed*/) {}
  /// Sets the posture target of a diff_ik filter's IK to `nominal` plus `offset`, one value per
  /// DOF of its controller each; false for other filters and for an IK without a posture
  /// target.
  virtual bool SetPostureOffset(
      mochi::Span<mochi::real const> /*offset*/,
      mochi::Span<mochi::real const> /*nominal*/) {
    return false;
  }
  /// Whether the filter is a joint Ruckig filter, or a joint_qp filter, which give the Filter and
  /// Stop anchors.
  [[nodiscard]] virtual bool Ruckig() const {
    return false;
  }
  /// Whether the filter found no admissible reference since its last Reset (a joint_qp filter's
  /// failed solve, with faultOnPredictedOverlap a solve that predicted an overlap, or with
  /// obstacleInfeasible "brake" a brake step that faulted; `<controller>.filter.fault`); false for
  /// filters that cannot fail.
  [[nodiscard]] virtual bool Failed() const {
    return false;
  }
  /// Its fallback solves since its last Reset (`<controller>.filter.unsafe_pairs`,
  /// `<controller>.filter.relaxed`, `<controller>.filter.relaxation_fallbacks`), brake steps
  /// (`<controller>.filter.brakes`, `.filter.brake_overlaps`, `.filter.consecutive_brakes`),
  /// collision faults (`<controller>.filter.unsafe_pair_faults`, `.filter.conflict_faults`) and
  /// failed solves by status (`<controller>.filter.failed_solves_<status>`); zeros for filters
  /// without them.
  [[nodiscard]] virtual ActionFilterFallbacks Fallbacks() const {
    return {};
  }
  /// Its Fallbacks since its last Decide, the decision's so far (`<controller>.filter.*_share`);
  /// zeros after a Reset until it solves, and for filters without them.
  [[nodiscard]] virtual ActionFilterFallbacks DecisionFallbacks() const {
    return {};
  }
  /// A joint Ruckig filter's anchor (Filter or Stop) at its clock now, the next physics step's
  /// start, one value per DOF of its controller into `out`; false for other filters and anchors.
  virtual bool JointAnchor(DeltaAnchor /*anchor*/, mochi::Span<mochi::real> /*out*/) const {
    return false;
  }
  /// A joint_qp filter's QP, for tools (see TaskEnv::ArmJointQp); null for other filters.
  [[nodiscard]] virtual control::JointQp* Qp() {
    return nullptr;
  }
  /// A joint_qp filter with collision pairs: the smallest pair distance [m] at the joints its last
  /// Reset or Apply measured (control::JointQp::CollisionDistances); nullopt for other filters and
  /// for a joint_qp filter without a collision geometry.
  [[nodiscard]] virtual std::optional<double> MeasuredMinDistance() {
    return std::nullopt;
  }
  /// A joint_qp filter with collision pairs: the smallest pair distance [m], as
  /// MeasuredMinDistance's (no safety distance added), at its reference one solve period after its
  /// last solve, where that solve's jerk takes it (after a Reset, the reset's joints moving on at
  /// their velocities; while it holds after a faultOnPredictedOverlap fault, at the hold point);
  /// nullopt for other filters and for a joint_qp filter without a collision geometry.
  [[nodiscard]] virtual std::optional<double> PredictedMinDistance() {
    return std::nullopt;
  }
};

/// Ruckig (ActionFilterSpec "ruckig") on the joints `dofs`, as JSC_V3 runs its own joint trajectory
/// filter: it restarts at the measured joints (positions and velocities), replans from its
/// reference whenever the input changes (at the first step after a reset too), and samples at the
/// step's start; a plan that fails keeps the active trajectory.
std::unique_ptr<ActionFilter> MakeRuckigFilter(
    std::unique_ptr<superdex::control::JointTrajectoryFilter> filter,
    std::vector<int> dofs);
/// A world collision body of a joint_qp filter that a task object places: its index
/// (control::JointQp::FindCollisionBody) and the object's pose in the model's root frame now.
struct JointQpBody {
  int32_t body = 0;
  std::function<pinocchio::SE3()> pose;
};
/// JointQp (ActionFilterSpec "joint_qp") on the joints `dofs`, `qp`'s controlled joints in
/// order: it restarts at the measured joints (positions and velocities), takes each change of the
/// input as its target, and solves and samples at each step's start, the measured joints at the
/// filter's clock. Each Reset places each of `bodies` at its pose, before the QP's reset, and the
/// bodies stay there through the episode (the QP takes world bodies as static). Its State and
/// anchors are the Ruckig filter's (the stop point is Ruckig's brake from its reference); a solve
/// without an admissible reference, which brakes, or a pose the QP refuses (one that is not
/// finite), which leaves that body where it was, makes it Failed until the next Reset. With
/// `faultOnPredictedOverlap`, so does a solve that predicts an overlap: one that relaxed the
/// collision rows or braked a pair as hard as the joints allow (control::JointQpDiagnostics'
/// collisionRelaxedSolves and unsafePairSolves) and after which PredictedMinDistance, a raw pair
/// distance without the safety distance, is below 0; from that step until the next Reset the QP
/// solves no more, and the reference, State and anchors hold the joints measured at that step, at
/// rest. A QP in control::JointQpCollisionInfeasible::Brake faults it and holds the same way at a
/// brake step that faulted (its maxConsecutiveBrakes-th in a row, or one with no tail stored), and
/// at a brake step after which PredictedMinDistance is below 0 (counted in brakeOverlaps). That
/// hold drops the rest of the QP's certified tail: in sim the episode ends there, and on hardware
/// the tail should first play to rest (a follow-up). A QP whose config has
/// control::JointQpSolveFailure::Fault faults it and holds the same way at any update that does not
/// return Ok.
std::unique_ptr<ActionFilter> MakeJointQpFilter(
    std::unique_ptr<superdex::control::JointQp> qp,
    std::vector<int> dofs,
    std::vector<JointQpBody> bodies = {},
    bool faultOnPredictedOverlap = false,
    std::vector<int> passiveDofs = {});
/// One robot actor's DOF slice in a DiffIkFilter (1 entry for single-arm; N entries for bimanual
/// cross_arm diff_ik where partner arms' joints are passive and read at their live measured
/// states).
struct DiffIkActorSlice {
  std::vector<int> dofs;
  std::vector<int> passiveDofs;
  /// Empty for the active unit (which uses the JointState passed to Reset/Apply/ToolPose);
  /// for partner units, reads that unit's live (q, dq) with measurement offsets.
  std::function<JointState()> readJoints;
};

/// Differential IK (ActionFilterSpec "diff_ik"): the input is a TCP pose (see
/// PoseFromInput) in a frame at `modelFromInput` in the IK model's root frame, and `ik`'s
/// task 0 follows it; the reference is `ik`'s for the controller's joints, `dofs`, at the step's
/// start, as JSC_V3 runs its IK. The IK restarts at the measured joints. With
/// `model` and `tcp`, the IK's model and its TCP frame, it also reports the arm's conditioning
/// (Conditioning). Returns null when controlled/passive DOF counts do not fit the model.
std::unique_ptr<ActionFilter> MakeDiffIkFilter(
    std::unique_ptr<superdex::control::IkReferenceGenerator> ik,
    pinocchio::SE3 const& modelFromInput,
    std::vector<int> dofs,
    std::shared_ptr<superdex::control::RobotModel const> model = nullptr,
    superdex::control::FrameId tcp = 0,
    std::vector<int> passiveDofs = {});

/// Multi-slot bimanual DiffIkFilter overload: reads all units in `slices` (with partner arms'
/// joints as passive DOFs in the merged model), tracks `activeSlice`'s single TCP task, and slices
/// out `activeSlice`'s joint reference. Returns null when DOF counts do not fit the model.
std::unique_ptr<ActionFilter> MakeDiffIkFilter(
    std::unique_ptr<superdex::control::IkReferenceGenerator> ik,
    pinocchio::SE3 const& modelFromInput,
    std::vector<DiffIkActorSlice> slices,
    std::size_t activeSlice,
    std::shared_ptr<superdex::control::RobotModel const> model,
    superdex::control::FrameId tcp);

/// The TCP's position in the articulation root frame (a pose input's) and its position Jacobian
/// there, one column per joint of the filtered controller, read from the live robot.
using TcpKinematics = std::function<void(Eigen::Vector3d& tcp, Eigen::Matrix3Xd& jacobian)>;

/// mjlab's DifferentialIKAction, position only (ActionFilterSpec "diff_ik" with "solver"
/// "mjlab"): the input is a TCP pose in the articulation root frame, of which it follows the
/// position.
/// Each physics step one damped least-squares step from the live robot, dq = (JᵀJ + w² V + λ² I)⁻¹
/// (Jᵀ e + w² r), e the TCP's position error, r each joint's violation of its soft limits `lower`
/// and `upper` (V its indicator), w `jointLimitWeight` and λ `damping`, each |dq| clamped to
/// `maxDq`; the reference is q + dq at rest.
std::unique_ptr<ActionFilter> MakeMjlabDiffIkFilter(
    TcpKinematics kinematics,
    std::vector<int> dofs,
    std::vector<double> lower,
    std::vector<double> upper,
    double damping,
    double maxDq,
    double jointLimitWeight);

/// The env's action terms, as mjlab's ActionManager holds them, and the filters between them and
/// the controllers: the layer between the policy's action and the robot's controllers and
/// actuators. Each term turns its part of the action into targets once per decision (Process): an
/// action slice (see ActionSlice) into its controller's held input, or its reference input's
/// positions; a joint command into its reference input's velocities or efforts. A slice that takes
/// the action at every physics step (ActionSpec::substeps) does so again before each later physics
/// step of the decision (Substep). A filtered controller tracks its filter's joint reference
/// toward its held input instead (see ControllerInputs). With a hold probability, a decision may
/// keep every held input and target instead (see SetRandomness).
class ActionManager {
 public:
  /// Velocity or effort targets of a reference input's DOFs (mjlab's JointVelocityAction and
  /// JointEffortAction): each target is its scale times the action, which is first clamped to
  /// [-clip, clip] when `clip` is set, or value i to [-clipEach[i], clipEach[i]] when `clipEach`
  /// is.
  struct JointCommand {
    enum class Target { Velocity, Effort };
    Target target = Target::Velocity;
    /// The controller whose reference input takes the targets, and its DOF count.
    int controller = -1;
    int dofs = 0;
    /// One per DOF.
    std::vector<mochi::real> scale;
    std::optional<mochi::real> clip;
    /// Empty, or one per DOF.
    std::vector<mochi::real> clipEach;
  };
  /// Writes controller `c`'s current input into `input` (see RobotControllers::CurrentInput).
  using CurrentInputFn = std::function<void(int c, std::vector<mochi::real>& input)>;
  /// A pose_trajectory command's "stream" output, read now (see AddStream).
  using StreamFn = std::function<mochi::Span<float const>()>;
  /// A pose in the base link's frame in a pose input's frame.
  using ToInputFn = std::function<mochi::TransformRT(mochi::TransformRT const&)>;

  /// Adds a term after the others: `slice` driving controller `controller`, or `command`. With an
  /// `anchor` other than Held, the controller's held positions become its filter's anchor (see
  /// DeltaAnchor) just before the slice applies.
  void AddSlice(
      ActionSlice slice,
      int controller,
      bool substeps,
      DeltaAnchor anchor = DeltaAnchor::Held);
  void AddJointCommand(JointCommand command);
  /// Adds a term after the others that takes no action values (ActionSpec::stream): before every
  /// physics step of a decision it writes controller `controller`'s held input, a TCP pose, from
  /// `stream`: its grid step dt_g (s), then its poses (x, y, z, qx, qy, qz, qw, the base link's
  /// frame, which `toInput` maps into the input's) at the decision's time and every dt_g after it,
  /// enough to cover the decision. The input at the decision's i-th physics step, i `physicsDt`
  /// after it, is the last pose at or before that time, as a robot holds each streamed goal.
  void AddStream(int controller, StreamFn stream, ToInputFn toInput, double physicsDt);
  /// Adds a term after the others on the posture target of controller `controller`'s diff_ik
  /// filter (ActionSpec::posture): each decision Δ += scale a, or with `absolute` Δ = scale a, one
  /// value per DOF of the controller, unclipped, from 0 at each Reset. The filter's IK pursues
  /// `nominal` plus Δ (ActionFilter::SetPostureOffset), `nominal` a pose_trajectory's
  /// "posture_stream" (its grid step (s), then the target at the decision's time and at each grid
  /// step after it) interpolated linearly before every physics step of the decision, `physicsDt`
  /// apart; Δ moves only at decisions.
  void AddPosture(
      int controller,
      std::vector<mochi::real> scale,
      bool absolute,
      StreamFn nominal,
      double physicsDt);
  /// Adds a filter shaping the held input of controller `controller` (its first `inputWidth`
  /// values) into the joint reference of its `dofs` DOFs: the reference's positions are the first
  /// values of the controller's `width`-wide float input, and with a reference input (3 or 4
  /// values per DOF) its velocities and accelerations follow them.
  void AddFilter(
      int controller,
      int inputWidth,
      int dofs,
      int width,
      std::unique_ptr<ActionFilter> filter);
  /// Whether there are filters, which read the joints.
  [[nodiscard]] bool Filters() const {
    return !_filters.empty();
  }
  /// The anchor of the slice driving controller `controller` into `out`, as the next decision
  /// takes it (see DeltaAnchor): its held input's positions, or its filter's anchor; the held input
  /// without a slice driving it, or when the anchor can't be had.
  void Anchor(
      int controller,
      mochi::Span<std::vector<mochi::real> const> inputs,
      std::vector<mochi::real>& out) const;
  /// Hands controller `controller`'s filter its mid-motion start for the next Reset (see
  /// ActionFilter::SetResetSeed).
  void SetResetSeed(int controller, mochi::Span<float const> seed);
  /// The filter on controller `controller`, or null.
  [[nodiscard]] ActionFilter const* FilterOf(int controller) const;
  /// The joint positions controller `controller`'s filter wrote at the last physics step (the
  /// reference its controller tracks), one per DOF of the controller; empty without a filter or
  /// before its first step.
  [[nodiscard]] mochi::Span<mochi::real const> FilteredReference(int controller) const;
  /// The largest |jerk| of controller `controller`'s filtered reference over the physics steps
  /// since the decision began, one per DOF of the controller: each step's change of its
  /// acceleration targets over the step's length (zero acceleration before the first step after a
  /// reset); empty for a controller without a filter.
  [[nodiscard]] mochi::Span<double const> FilterJerk(int controller) const;
  /// How many of controller `controller`'s input values its slices' last Apply moved onto one of
  /// their bounds (see ActionSlice::Apply); 0 after a held decision (see Held).
  [[nodiscard]] int BoundTargets(int controller) const;
  /// Whether any action term drives controller `controller`.
  [[nodiscard]] bool Drives(int controller) const;
  /// Whether a term commands controller `controller`'s joint positions, tool pose or closure, not
  /// only velocities or efforts.
  [[nodiscard]] bool CommandsPositions(int controller) const;
  /// Whether one of controller `controller`'s slices takes the legacy action path
  /// (ActionSlice::Shaped), whose bounds BoundTargets does not count.
  [[nodiscard]] bool HasShapedSlice(int controller) const;
  /// The position limits ([lower, upper]) of controller `controller`'s filtered joints, `dofs`
  /// their indices in the robot's joints in the filter's order, for FilterLimitExcess.
  void SetPositionLimits(
      int controller,
      std::vector<int> dofs,
      std::vector<std::array<double, 2>> limits);
  /// How far controller `controller`'s joints went past their position limits (SetPositionLimits)
  /// over the physics steps since the decision began, one per DOF of the controller, read at each
  /// step's start (0 inside them); empty for a controller without a filter.
  [[nodiscard]] mochi::Span<double const> FilterLimitExcess(int controller) const;
  /// Turns on FilterMinDistance for controller `controller`'s filter (a feature that reads it does
  /// so when it binds; filters measure nothing otherwise). False, changing nothing, unless the
  /// filter measures collision pairs (ActionFilter::MeasuredMinDistance).
  bool TrackMinDistance(int controller);
  /// The smallest collision-pair distance [m] at the measured joints of controller `controller`'s
  /// filter over the physics steps since the decision began, read at each step's start, and at the
  /// reset's joints after a Reset; infinity unless TrackMinDistance turned it on. The joints a
  /// decision's last step ends at count in the next decision's value, so those an episode's last
  /// step ends at count in none.
  [[nodiscard]] double FilterMinDistance(int controller) const;
  /// Turns on FilterPredictedMinDistance for controller `controller`'s filter, as TrackMinDistance
  /// does FilterMinDistance. False, changing nothing, unless the filter predicts collision pairs
  /// (ActionFilter::PredictedMinDistance).
  bool TrackPredictedMinDistance(int controller);
  /// The smallest collision-pair distance [m] one solve period after the solves of controller
  /// `controller`'s filter (ActionFilter::PredictedMinDistance) over the physics steps since the
  /// decision began, read after each step's solve, and the reset's after a Reset; infinity unless
  /// TrackPredictedMinDistance turned it on.
  [[nodiscard]] double FilterPredictedMinDistance(int controller) const;
  /// The first filter's QP (a joint_qp filter's, ActionFilter::Qp), or null.
  [[nodiscard]] control::JointQp* ArmJointQp();

  /// Draws from streams keyed by `episodeSeed`, which the caller keeps current: each decision's
  /// slice noise (see ActionSlice::NoiseWidth) from "<prefix>action_noise", and whether a decision
  /// keeps every held input and target instead of taking the action, with probability
  /// `holdProbability`, from "action_hold", the same draw for every robot's manager. The first
  /// decision after a Reset is never held. Without this call, there is no hold and the streams'
  /// seed is 0.
  void
  SetRandomness(uint64_t const& episodeSeed, std::string const& prefix, double holdProbability);
  /// Whether the last Process kept the held inputs and targets.
  [[nodiscard]] bool Held() const {
    return _held;
  }
  /// Whether the next Process and Substep calls settle the scene before an episode (see
  /// LabConfig::resetSettleSteps) instead of taking its decisions: their `step` is the settle's
  /// step, and their noise and holds draw from streams of their own, "<prefix>settle_action_noise"
  /// and "settle_action_hold", apart from the decisions'.
  void SetSettling(bool settling) {
    _settling = settling;
  }

  /// Restarts each filter toward its controller's held input in `inputs` and anchors each anchored
  /// slice at it, as at an episode's start.
  void Reset(mochi::Span<std::vector<mochi::real> const> inputs, JointState joints);

  /// Applies each term to its part of `action`, in order, at decision `step` of the episode, into
  /// the controllers' held inputs `inputs`, unless the decision is held.
  void Process(
      mochi::Span<float const> action,
      int step,
      CurrentInputFn const& current,
      mochi::Span<std::vector<mochi::real>> inputs);
  /// Applies the slices that take the action at every physics step to their parts of `action`, from
  /// the controllers' inputs measured now, and the streams, before the decision's physics step
  /// `substep` (1 for the second), unless the decision is held.
  void Substep(
      mochi::Span<float const> action,
      int step,
      CurrentInputFn const& current,
      mochi::Span<std::vector<mochi::real>> inputs,
      int substep);
  /// Whether a term acts before every physics step (Substep): a slice with ActionSpec::substeps,
  /// a stream or a posture slice.
  [[nodiscard]] bool TakesSubsteps() const;
  /// From the next Reset on, keeps the plan of the terms that correct one: what each decision
  /// makes of a zero action without noise. The held inputs themselves don't change.
  void KeepPlan();
  /// Whether it keeps one: not without a term that corrects a plan.
  [[nodiscard]] bool KeepsPlan() const {
    return _keepsPlan;
  }
  /// The plan's input of controller `controller`, or null: no plan is kept, or its terms correct
  /// none.
  [[nodiscard]] std::vector<mochi::real> const* Plan(int controller) const;

  /// The inputs the controllers track over the next physics step, `dt` long: `inputs`, with each
  /// filtered controller's joint reference its filter's; a filtered controller whose held input is
  /// not its float input (a diff_ik arm's pose) has zero efforts. `decision` when `inputs` are a
  /// new decision's (see ActionFilter::Decide).
  mochi::Span<std::vector<mochi::real> const> ControllerInputs(
      mochi::Span<std::vector<mochi::real> const> inputs,
      JointState joints,
      double dt,
      bool decision = false);

 private:
  struct Stream {
    StreamFn read;
    ToInputFn toInput;
    double physicsDt = 0.0;
  };

  struct Posture {
    std::vector<mochi::real> scale;
    bool absolute = false;
    StreamFn nominal;
    double physicsDt = 0.0;
    /// Δ and the nominal target, one per DOF of the controller, and whether the filter has
    /// them.
    std::vector<mochi::real> offset;
    std::vector<mochi::real> target;
    bool sent = false;
  };

  struct Term {
    std::optional<ActionSlice> slice;
    std::optional<Stream> stream;
    std::optional<Posture> posture;
    int controller = -1;
    bool substeps = false;
    /// The term's place among the terms, which keys its noise draws.
    int place = 0;
    DeltaAnchor anchor = DeltaAnchor::Held;
    /// An anchored slice's episode-start input (see ActionSlice::Anchored).
    mochi::TransformRT start{};
    /// True only when Reset saw an empty/short input and deferred anchoring to Apply.
    bool needsAnchor = false;
    JointCommand command;
    int width = 0;
    /// How many input values the slice's last Apply moved onto a bound, for BoundTargets.
    int bound = 0;
    /// Whether the term's input is a component's output, plus the policy's part.
    [[nodiscard]] bool CorrectsPlan() const {
      return stream || (slice && slice->CorrectsPlan());
    }
  };

  struct Filter {
    int controller = 0;
    int inputWidth = 0;
    int dofs = 0;
    int width = 0;
    std::unique_ptr<ActionFilter> filter;
    std::vector<mochi::real> velocities;
    std::vector<mochi::real> accelerations;
    /// The accelerations it wrote at the last physics step, for FilterJerk; the joints' indices and
    /// position limits (SetPositionLimits) and their excess past them, for FilterLimitExcess.
    std::vector<double> lastAccelerations;
    std::vector<double> jerk;
    std::vector<int> jointDofs;
    std::vector<std::array<double, 2>> positionLimits;
    std::vector<double> limitExcess;
    /// Whether it measures its smallest collision-pair distance, and the decision's so far, for
    /// FilterMinDistance.
    bool trackMinDistance = false;
    double minDistance = std::numeric_limits<double>::infinity();
    /// The same one solve period after its solves, for FilterPredictedMinDistance.
    bool trackPredictedMinDistance = false;
    double predictedMinDistance = std::numeric_limits<double>::infinity();
  };

  /* The decision's or the substep's terms on `inputs`; with `plan`, only those that correct one,
     without noise. */
  void Apply(
      mochi::Span<float const> action,
      int step,
      CurrentInputFn const& current,
      mochi::Span<std::vector<mochi::real>> inputs,
      int substep,
      bool plan = false);
  void ApplyPlan(
      int step,
      CurrentInputFn const& current,
      mochi::Span<std::vector<mochi::real> const> inputs,
      int substep);
  /* Whether decision `step` is held (see SetRandomness). */
  [[nodiscard]] bool DrawHold(int step) const;
  /* `width` standard normal draws for the slice at `place` at decision `step`. */
  mochi::Span<mochi::real const> DrawNormals(int place, int step, int width);
  /* `term`'s anchor from its controller's filter into `out` (term.width values); false for a
     held anchor or one that can't be had. */
  bool FilterAnchor(Term const& term, std::vector<mochi::real>& out) const;
  /* Writes `stream`'s pose at physics step `substep` of the decision into `held`. */
  static void WriteStream(Stream const& stream, int substep, std::vector<mochi::real>& held);
  /* Moves `posture`'s Δ (at the decision, by `values`) and nominal target to physics step
     `substep` of the decision and hands them to controller `controller`'s filter when they
     changed. */
  void ApplyPosture(Posture& posture, int controller, mochi::Span<float const> values, int substep);

  std::vector<Term> _terms;
  std::vector<Filter> _filters;
  /// The controllers' inputs at the last ControllerInputs, when there are filters.
  std::vector<std::vector<mochi::real>> _filtered;
  /// Scratch for a controller's current input and a slice's anchor.
  std::vector<mochi::real> _current;
  /// See SetRandomness.
  uint64_t const* _episodeSeed = nullptr;
  std::string _noiseKey{"action_noise"};
  std::string _settleNoiseKey{"settle_action_noise"};
  double _holdProbability = 0.0;
  /// See SetSettling.
  bool _settling = false;
  /// Whether a decision has been taken since Reset, and whether the last one was held.
  bool _decided = false;
  bool _held = false;
  /// Whether to keep the plan (KeepPlan), its inputs, one per controller, and the action it takes.
  bool _keepsPlan = false;
  std::vector<std::vector<mochi::real>> _plan;
  std::vector<float> _zeroAction;
  /// Scratch for a slice's noise draws.
  std::vector<mochi::real> _normals;
  std::vector<mochi::real> _anchor;
};

} // namespace superdex::lab
