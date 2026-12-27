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

#include <superdex_lab/env.h>
#include <superdex_lab/math/pose.h>

#include <mochi_core/utils/error.h>
#include <mochi_core/utils/span.h>
#include <mochi_physics/cpp_api/mochi_handle.h>

#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace mochi {
class Actor;
class Scene;
} // namespace mochi

namespace superdex::robotics {
class Bot;
class BotScene;
class SensorCamera;
struct DREpisode;
} // namespace superdex::robotics

namespace superdex::recorder {
struct FrameBank;
} // namespace superdex::recorder

namespace superdex::control {
class IkReferenceGenerator;
class JointQp;
} // namespace superdex::control

namespace superdex::lab {

class LabKinds;
class Outputs;
struct LabConfig;
struct TerminationSpec;

/// Where a robot interpenetrates itself or the scene (TaskEnv::Interpenetrations): each pair as
/// "<link>|<link>" or "<link>|<scene actor>", and the deepest penetration of each kind (m, >= 0).
struct RobotInterpenetrations {
  std::vector<std::string> self;
  std::vector<std::string> scene;
  double deepestSelf = 0.0;
  double deepestScene = 0.0;
};

/// What the last reset's depenetration did (LabConfig::resetDepenetration); TaskEnv::Depenetration.
struct ResetDepenetrationStats {
  /// Draws of the reset: 1 + bodyRedraws + selfRedraws.
  int draws = 0;
  /// Redraws of the bodies' pose (and reset DR with redrawResetDr) after a failed full check.
  int bodyRedraws = 0;
  /// Redraws of the hand-joint reset draw after a self pair below the margin.
  int selfRedraws = 0;
  /// Draws the projection moved a body in, and its iterations over all draws.
  int projectedDraws = 0;
  int iterations = 0;
  /// The kept draw's projection shift, summed over its bodies [m].
  double shift = 0.0;
  /// Whether the cap ran out; then `pair` and `depth` name the kept draw's deepest failing pair.
  bool exhausted = false;
  std::string pair;
  double depth = 0.0;
  /// The kept draw's deepest body pair and self pair after the reset [m] (+inf without contact).
  /// A body pair here is a body against a counterpart; contacts between two bodies are pairMin.
  double bodyMin = 0.0;
  double selfMin = 0.0;
  /// The lab's body pairs (ResetDepenetration::bodyPairs); 0 without.
  int pairs = 0;
  /// Whether the kept draw's projection moved a body for a contact deeper than the tolerance
  /// (margin - trigger): against a counterpart, and between the two bodies of a listed pair.
  bool counterpartActed = false;
  bool pairActed = false;
  /// The kept draw's deepest body-counterpart and listed body-pair contact before its projection,
  /// and its deepest listed body-pair contact after the reset [m] (+inf without contact).
  double bodyMinBefore = 0.0;
  double pairMinBefore = 0.0;
  double pairMin = 0.0;
  /// Canary: self pairs first seen in the full check after a projection (expected 0).
  int selfAfterProjection = 0;
  /// Draws the push-through check stopped: the push clearly away from the body, or uncertain.
  int pushThroughStops = 0;
  int uncertainSideStops = 0;
  /// Draws stopped because a body-side-only overlap was deeper than its counterpart's maxDepth, by
  /// a pinch (the pushes cancel), or by maxShift.
  int maxDepthStops = 0;
  int pinchStops = 0;
  int maxShiftStops = 0;
  /// Full-check failures from the exact triangle test (bodyExact "box"), and self-check failures
  /// from the exact mesh test (selfExact "mesh").
  int boxStops = 0;
  int selfMeshStops = 0;
  /// The smallest push-direction cosine any check of the reset saw (+inf without a check).
  double minSideCosine = 0.0;
  /// The kept draw's body draw index and self attempt, and its projection (world, m).
  int bodyDraw = 0;
  int selfAttempt = 0;
  std::array<double, 3> shiftVector{};
};

/// An end effector where its robot's controllers are told to hold it (see
/// TaskEnv::CommandedEndEffectors), for recorders and viewers.
struct EndEffectorTarget {
  /// The robot's bot scene entry.
  std::string bot;
  /// Its links, parents before their children: first the one its arm carries, then all below it.
  std::vector<mochi::ActorHandle> links;
  /// Each link's parent, as an index into `links`; -1 for the first.
  std::vector<int> parents;
  /// The first link's pose in the world, and every other link's in its parent [m].
  std::vector<mochi::TransformRT> poses;
};

/// For tests: one depenetration body contact (TaskEnv::DepenetrationBodyContacts).
struct DepenetrationContactView {
  std::string pair;
  int sample = 0;
  double distance = 0.0;
  std::array<double, 3> out{};
};

/// An env built from files: a bot scene (the robot, station and cameras), a task (the objects
/// placed at each reset, when an episode succeeds or fails, the physics rate and the time limit),
/// and a lab file (how a policy sees and drives the robot; see LabConfig).
///
/// At construction it builds the bot the lab chooses for its slot (the robot) and the bots in no
/// slot (see LabConfig::slots), spawns every object of the task's reset state, lets the scene
/// settle and captures it. Each reset restores that state and places the objects from the episode's
/// randomization values; the episode then runs until the task's criteria decide it, an action, the
/// robot's or objects' state or the targets stop being finite or a termination's feature is NaN
/// (all NonFinite, Result().failure naming which), or the time limit. A non-finite action ends the
/// episode without stepping. Every controller of the robot's scene entry drives the DOFs it reports
/// toward the input its action slice holds (see RobotControllers, ActionSpec), starting each
/// episode from its initial input: the scene's initial pose for joint positions, 0 for a closure,
/// the live tool pose for a pose. A gravity-compensated robot's links carry no gravity, as the
/// FR3's firmware compensates it; the task's objects fall as usual.
///
/// Feature names may refer to the poses "<controller>.tcp" (the live tool pose of a controller with
/// a pose input, or a registry robot's tool center point on its arm) and "<controller>.tcp_target"
/// (its held input), each task object's (its first
/// actor's frame) and each pose output of a component, by name; joint groups are each controller
/// whose DOFs follow one another, by its scene entry name.
///
/// Each observation and critic feature is a chain of robotics sensors in one sensor graph, the
/// observation graph (see robotics::SensorGraph): a source reading it, then its noise, its outliers
/// and a window of its history, frames one control step apart, padded with the reset's sample.
/// Records read their features directly. The bot scene's own sensor graph, the measurement graph of
/// the sensors its scene and bot files declare, steps after every physics step. The observation
/// graph steps once a decision, after the components' Update, and at a reset, at the time and
/// physics step of the measurement graph's last step, so that its samples' capture steps are the
/// measurements'.
///
/// Steps and resets follow mjlab's ManagerBasedRlEnv. Each control step runs the physics substeps;
/// stops at an error of the measurement graph or at a non-finite action, targets or state, sampling
/// nothing more; samples the record features; stops at a termination's NaN feature; decides the
/// outcome (failing terminations or the task's failure criteria, then success terminations, then
/// the task's success criteria, then time-out terminations and the time limit; see
/// TerminationSpec); evaluates the terms (see WriteTerms); snapshots the record row (records and
/// component outputs); runs the components' Advance (interval events), also on the last step; runs
/// their Update (the commands' compute); and samples the observation and critic features. Each
/// reset restores the scene, places the objects, restores the components' outputs, writes the
/// episode's encoder offsets (reset `encoder.offset` entries, so that what follows reads the joints
/// as the controllers will), runs the reset events' Reset (custom resets, such as a restore of a
/// recorded frame), writes the DR, sets the
/// controllers' initial inputs (unless a restore set them), runs the commands' Reset, puts the
/// terms' states, runs the components' Update once (advancing no time), restarts the measurement
/// graph from the scene as it is (its random sensors drawing from the episode's seed), takes the
/// episode's start poses and samples every feature. Components change the world only through
/// effects the env applies at once (see Component).
///
/// The lab file's DR entries (LabConfig::dr) change its physics: startup entries are drawn
/// once, for the episode the env is built for, and written before the scene settles; reset entries
/// are drawn for each episode. Every entry is written at each reset, after the reset events, since
/// restoring the scene restores none of what they change. Besides dr::BuiltinKeys, an entry may
/// draw `dr/robot/joint_encoder_offset`, an alias of `encoder.offset` (targets
/// `bot/<bot>/joints/...`; one value per target DOF, or one for all), the encoders' offsets: the
/// bot's joint encoders in the measurement graph (SENSOR_JOINT_ENCODER, see
/// LabConfig::measurements) read the joints with them, and so do the LAB_JOINT_PDs,
/// LAB_JOINT_ACTUATORS, LAB_SHARED_IK_ARMs and other measurement-offset readers (JSC_V3s, OSC_V3s)
/// that drive those joints (see LabJointPd::SetMeasurementOffsets and
/// robotics::JointMeasurementOffsets; kinematics and dynamics alike), the shared IK (each joint
/// with its driving controller's offset), the action filters and the robot driver's gravity
/// (SlotBot::driver); an entry that targets a joint none of the controllers drives is refused. With
/// LabConfig::drValues the env takes each episode's values from there instead of drawing them.
///
/// Tasks whose reset state uses `PrefabSelection` are supported in both `PerEnv` mode (drawn once
/// at env build from the startup episode seed, zero extra actors) and `PerEpisode` mode (all
/// candidates pooled at startup, swapped per reset with inactive candidates parked out of bounds
/// and hidden from rendering, criteria, and recording). Objects with static actors cannot be
/// pose-randomized or pooled.
///
/// Not thread-safe: an env is created, stepped and destroyed on one thread.
class TaskEnv final : public Env {
 public:
  /// Builds an env from `config`, binding its components and terms from `kinds`. Returns null and
  /// sets `error` when the config does not fit its files or kinds: a bot scene or task that does
  /// not load, a feature, joint group, link, controller, pose class or surface color that the scene
  /// or config lacks, a component or term kind `kinds` lacks, an unknown params key (of a kind, or
  /// of a LAB_JOINT_PD's init args or params), a declared global nothing reads, or a task without a
  /// physics rate that is a multiple of the control rate, or without a time limit. The details,
  /// naming what is at fault, are logged.
  [[nodiscard]] static std::unique_ptr<TaskEnv> Create(
      mochi::Context* context,
      LabConfig const& config,
      LabKinds const& kinds,
      mochi::Error& error);
  /// Create for episode `startupEpisode`: its startup DR values are drawn from the episode's seed
  /// (the overload above builds for episode 0); those of keys that edit prefabs (a link's inertia
  /// or shape scale, an object's size) are written into the prefabs before the scene loads. An env
  /// with startup entries that are not constant carries episode state
  /// (EnvSpec::carriesEpisodeState), so an evaluation builds one for each episode.
  [[nodiscard]] static std::unique_ptr<TaskEnv> Create(
      mochi::Context* context,
      LabConfig const& config,
      LabKinds const& kinds,
      int64_t startupEpisode,
      mochi::Error& error);
  ~TaskEnv() override;
  TaskEnv(TaskEnv const&) = delete;
  TaskEnv& operator=(TaskEnv const&) = delete;
  TaskEnv(TaskEnv&&) = delete;
  TaskEnv& operator=(TaskEnv&&) = delete;

  /// Starts episode `episode` from the task's reset: its objects placed from the pose classes
  /// sampled for the episode, drawn again while the lab's reset rule refuses them (see
  /// ResetValidity). Sets `error` when its values do not resolve.
  ///
  /// Every fallible call does nothing when `error` is already set. After any error from a reset or
  /// a step the env refuses to step until a reset succeeds.
  void Reset(int64_t episode, mochi::Error& error) override;
  /// Takes one decision: applies `action` (Spec().action.Dim() values) and runs a control step. A
  /// non-finite action ends the episode (TaskOutcome::NonFinite) without stepping. Sets `error`
  /// for an action of the wrong size, a step without a successful reset, an episode already done,
  /// or a controller that fails.
  void Step(mochi::Span<float const> action, mochi::Error& error) override;
  [[nodiscard]] StepAppliedAction LastAppliedAction() const override;
  /// Writes the observation (Spec().observation.Dim() values) or record features
  /// (Spec().record.Dim() values).
  void WriteObservation(mochi::Span<float> out, mochi::Error& error) const override;
  void WriteRecord(mochi::Span<float> out, mochi::Error& error) const override;
  /// Writes the critic's observation (Spec().critic.Dim() values).
  void WriteCritic(mochi::Span<float> out, mochi::Error& error) const override;
  /// Writes the lab file's terms (see Env::WriteTerms and Terms): rewards and metrics are evaluated
  /// after each step's outcome, before the components' Advance and Update, so they read the state
  /// records read and the command state the previous step left; contributions at the episode's
  /// end. A feature "<term>.state" reads a term's state: a termination on it reads what the terms
  /// left the step before.
  void WriteTerms(
      mochi::Span<float> rewards,
      mochi::Span<float> metrics,
      mochi::Span<float> curricula,
      mochi::Error& error) const override;
  /// Sets the globals' values, one per Spec().globalNames name, at once, mid-episode too; until the
  /// first call they are the lab file's eval values. Terms and components read the new values in
  /// the next step; the feature "global.<name>" from the next step or reset on, so the current
  /// observation and record keep their sampled values.
  void SetGlobals(mochi::Span<float const> values, mochi::Error& error) override;
  /// Every component output ("<instance>.<output>"), for viewers and tests: as last written since
  /// the last reset, else its declared value (see Outputs::Clear).
  [[nodiscard]] Outputs const& ComponentOutputs() const;
  /// The base frame (the task frame, SlotBot::taskFrame) in world coordinates: pose outputs and
  /// "_from_base" features are in it.
  [[nodiscard]] mochi::TransformRT WorldFromBase() const;
  /// Slot `slot`'s robot's base frame in world coordinates: in a lab of several slots, each
  /// robot's pose outputs and "_from_base" features are in its own.
  [[nodiscard]] mochi::TransformRT WorldFromBase(std::string_view slot, mochi::Error& error) const;
  /// Starts episode `episode` from frame `frame` of episode `bankEpisode` of `bank`, as a reset
  /// event listed first that restores it (see StepContext::Restore): the task's reset, then the
  /// frame, then the lab's reset events, DR and commands. For tools and tests; training restores
  /// frames through reset events. Sets `error` when the bank does not fit the env (see
  /// BindContext::Frames; of its frames, only this one's joint positions are checked) or holds no
  /// such frame. Warns, once per bank in a process, when the bank episode was recorded with other
  /// startup DR values than this env's.
  void Reset(
      int64_t episode,
      recorder::FrameBank const& bank,
      int64_t bankEpisode,
      int64_t frame,
      mochi::Error& error);
  /// Like the above, silent about other startup DR values when `expectDifferentDr`.
  void Reset(
      int64_t episode,
      recorder::FrameBank const& bank,
      int64_t bankEpisode,
      int64_t frame,
      bool expectDifferentDr,
      mochi::Error& error);

  [[nodiscard]] bool Done() const override;
  [[nodiscard]] TaskEpisodeResult const& Result() const override;
  /// The env's features, rates and terms. The physics rate is the lab file's, or else the task's;
  /// maxSteps is the episode's length (the lab file's, or else the task's time limit) at the
  /// control rate, unless LabConfig::maxSteps replaces it. Record features are sampled at each
  /// control step: "task.outcome" is [success, failure] as the task's criteria have
  /// decided them so far; "task.success.criteria" and "task.failure.criteria" hold 1 for each
  /// criterion of that group that holds now, ignoring latches and the group's dwell.
  [[nodiscard]] EnvSpec const& Spec() const override;

  /// Privileged state, for scripted experts. `object` names a pose of the feature grammar (a task
  /// object, or a pose controller's "<controller>.tcp" or "<controller>.tcp_target"). Each sets
  /// `error` and returns a zero value for a name the env lacks. In a lab of several slots, a
  /// robot's controllers, joint groups and poses take "<slot>." first.
  [[nodiscard]] mochi::TransformRT PoseFromBase(std::string_view object, mochi::Error& error) const;
  /// The names PoseFromBase knows, sorted: the feature grammar's poses and the task objects.
  [[nodiscard]] std::vector<std::string> PoseNames() const;
  /// Whether the env can read feature `name`, as a record feature when `record` (some features,
  /// such as a group's efforts, are records only).
  [[nodiscard]] bool HasFeature(std::string_view name, bool record) const;
  /// The shared IK's controller setup (LabConfig::sharedIk; superdex::control's self-contained
  /// setup JSON, which superdex::control::CreateController rebuilds the controller from); empty
  /// without a shared IK.
  [[nodiscard]] std::string SharedIkSetupJson() const;
  /// A slot's arm effort scale from its JSC spec (see SlotBot::armEffortLimitScale): the fraction
  /// of its effort limits that its JSC_V3, a joint_qp filter on it, an actuator entry on its arm
  /// joints that takes the spec's effort scale, or the lab's shared IK lets commands use; where the
  /// value comes from: "lab" (armEffortLimitScale), "lab: armSpecOverrides", "lab: the actuators'
  /// effortScale" (the motors' of a JSC_V3), "spec" (the arm spec's own), "spec (explicit mode)"
  /// (the arm spec's own on an arm that runs on its JSC_V3 only in explicit mode), "spec (shared
  /// IK)" (the shared IK spec's own) or "lab: sharedIk.specOverrides"; and whether the slot's
  /// armEffortLimitScale may set it (not on a shared IK's arm, nor beside the motors' effortScale
  /// or an effort_limit_scale in armSpecOverrides).
  struct ArmEffortScale {
    std::string slot;
    double scale = 1.0;
    std::string source;
    bool settable = false;
    /// Where only a joint_qp filter's effort rows take the scale: the effort limit each arm DOF's
    /// actuator clips at (RobotControllers::EffortLimit, robotics::kEffortUnbounded for none), in
    /// the arm controller's DOF order; empty otherwise.
    std::vector<double> servoEffortLimits;
  };
  /// Each slot's ArmEffortScale, for the slots whose arm takes one, read from the controllers the
  /// env built (the JSC_V3's or the shared IK's spec, the joint_qp filter's) or, for actuator
  /// entries alone, the arm spec they take it from. A builtin arm without a JSC_V3, a joint_qp
  /// filter or an entry that takes the spec's scale takes none: its actuators clip at their own
  /// effortScale.
  [[nodiscard]] std::vector<ArmEffortScale> ArmEffortScales() const;
  /// A controller the env built on a slot's robot, as bound: its slot, name and type, where it
  /// comes from (`source`: a registry robot's RegistryControllerSources, e.g. "registry default:
  /// width, spec <file>", "lab: idc_jsc" or "scene", or "scene" for a scene bot's own controllers;
  /// action filters change none of them) and, per joint it drives, a LAB_JOINT_PD's stiffness,
  /// damping and effort limit (< 0: none), or a LAB_JOINT_ACTUATORS' actuators as JSON (`params`).
  struct BuiltController {
    std::string slot;
    std::string name;
    std::string type;
    std::string source;
    std::vector<std::string> joints;
    std::vector<double> stiffness;
    std::vector<double> damping;
    std::vector<double> effortLimit;
    std::string params;
  };
  /// Every slot robot's controllers, in slot and bot-entry order. TaskEnv::Create logs each once
  /// per process (see BuiltControllerLine).
  [[nodiscard]] std::vector<BuiltController> BuiltControllers() const;
  /// A key the lab sets that this env takes without effect: the lab field (`key`, e.g.
  /// "actions[2].clampToLimits") and why it does nothing here (`reason`).
  struct InertKey {
    std::string key;
    std::string reason;

    bool operator==(InertKey const&) const = default;
  };
  /// The lab's inert keys, in the lab's order, as one table of rules finds them: the deprecated
  /// clampToLimits on an absolute joint slice (no deltaFrom), which builds no clamp. The env warns
  /// of each once per process and lab, and EngineSettings lists each.
  [[nodiscard]] std::vector<InertKey> const& InertKeys() const;
  /// The draws of pose-class offsets the last reset took: 1 unless the lab's reset rule refused a
  /// draw (see ResetValidity), at most its retries + 1.
  [[nodiscard]] int ResetDraws() const;
  /// Whether the lab's reset rule refuses the robot's and the object's poses now; false without a
  /// rule.
  [[nodiscard]] bool ResetOverlaps() const;
  /// The last reset's depenetration counters; empty without LabConfig::resetDepenetration.
  [[nodiscard]] std::optional<ResetDepenetrationStats> Depenetration() const;
  /// The DR keys the depenetration's self redraw draws again (the hand-joint draw); empty without
  /// the block.
  [[nodiscard]] std::vector<std::string> DepenetrationHandKeys() const;
  /// For tests: the deepest distance over the depenetration's body pairs now (+inf without contact)
  /// [m]; empty without the block.
  [[nodiscard]] std::optional<double> DepenetrationBodyMin(mochi::Error& error);
  /// For tests only (not used outside test/): the exact checks' own geometry on the current state,
  /// whatever the lab's bodyExact and selfExact say. ExactBoxDepth: the deepest any counterpart
  /// triangle (separating axes, bisection) or collision plane (deepest corner) lies inside a
  /// box-shaped task-object body's box [m]. ExactSelfDepth: the deepest selfLinks pair the scene
  /// lets collide, by the exact mesh test [m]. 0 when none overlaps; empty without the block.
  [[nodiscard]] std::optional<double> DepenetrationExactBoxDepth(mochi::Error& error);
  [[nodiscard]] std::optional<double> DepenetrationExactSelfDepth(mochi::Error& error);
  /// For tests only (not used outside test/): the projection's push-through direction from the
  /// counterpart named `counterpart` (its last path component) toward the first body, in world
  /// coordinates; empty without the block or without such a counterpart.
  [[nodiscard]] std::optional<std::array<double, 3>> DepenetrationAwayFrom(
      std::string_view counterpart) const;
  /// For tests only (not used outside test/): the maxDepth the projection trusts for the
  /// counterpart named `counterpart` (its last path component); empty without the block or without
  /// such a counterpart.
  [[nodiscard]] std::optional<double> DepenetrationMaxDepth(std::string_view counterpart) const;
  /// For tests: the depenetration's body contacts now; empty without the block.
  [[nodiscard]] std::vector<DepenetrationContactView> DepenetrationBodyContacts(
      mochi::Error& error);
  /// A task object's pose at the episode's reset, in the base frame.
  [[nodiscard]] mochi::TransformRT ResetPoseFromBase(std::string_view object, mochi::Error& error)
      const;
  /// The joint positions of joint group `group` (a controller's name).
  [[nodiscard]] std::vector<mochi::real> Joints(std::string_view group, mochi::Error& error) const;
  /// The robot's encoder offsets now, as names::kEncoderOffsetsProperty holds them: each joint with
  /// DOFs, by name, its DOFs' measurement offsets (RobotControllers::MeasurementOffset), zeros
  /// included. superdex_record_episodes records it with each episode, and a frame bank restore of
  /// an episode that has it shifts the recorded joint targets by this episode's offsets less it.
  [[nodiscard]] std::string EncoderOffsetsJson() const;
  /// Puts joint controller `controller`'s joints at `positions`, at rest, and makes them its
  /// input, without stepping: a kinematic placement, as the joint_pool_reset event makes one.
  void SetJoints(
      std::string_view controller,
      mochi::Span<mochi::real const> positions,
      mochi::Error& error);
  /// Puts joint controller `controller`'s joints at `positions` and changes nothing else: its
  /// input, the controllers and the joint velocities stay. For kinematic queries that read only the
  /// links' poses (forward kinematics), at about half SetJoints' cost.
  void PoseJoints(
      std::string_view controller,
      mochi::Span<mochi::real const> positions,
      mochi::Error& error);
  /// Joint controller `controller`'s joint limits, [lo, hi] per joint (rad or m).
  [[nodiscard]] std::vector<std::array<double, 2>> JointLimits(
      std::string_view controller,
      mochi::Error& error) const;
  /// The robots' links that interpenetrate one another (links the scene lets touch: not adjacent
  /// ones) or another actor by more than `depth` (m) at the current poses, from Mochi's contact
  /// query without a step.
  [[nodiscard]] RobotInterpenetrations Interpenetrations(double depth, mochi::Error& error);
  /// Controller `controller`'s held input (see ActionSpec), as last commanded, and at
  /// each episode's start (empty for a pose input, which starts at the live tool pose).
  [[nodiscard]] std::vector<mochi::real> const& Input(
      std::string_view controller,
      mochi::Error& error) const;
  [[nodiscard]] std::vector<mochi::real> const& InitialInput(
      std::string_view controller,
      mochi::Error& error) const;
  /// The robots' end effectors where the inputs that their controllers took at the last physics
  /// step put them (after a reset, the inputs the episode starts with): after every clip and,
  /// under `action.delay`, as late as the controllers take them, but before an action filter's
  /// smoothing. Joints that no input places are where they are now. The inputs are in the
  /// controllers' readings, so a robot with encoder offsets settles that far from here.
  ///
  /// An end effector starts at the link that the robots registry mounts on the arm. In a robot of
  /// no registry, it starts at the last link of each arm that takes a tool pose, or without one, at
  /// the last link that carries every joint. Left out are a robot that no action gives a position
  /// (only velocities, efforts or nothing) and one whose bot is scaled. Returns none after a
  /// decision that ended the episode with inputs that are not finite, which no controller took, and
  /// when `error` is set; sets `error` when the physics refuses a read.
  [[nodiscard]] std::vector<EndEffectorTarget> CommandedEndEffectors(mochi::Error& error) const;
  /// The same for the plan that the policy corrects. An action that corrects a component's output
  /// (ActionSpec::offset) or streams one has the plan that this decision makes of a zero action
  /// without noise. A controller with a path of its own has that path (TargetSource). The robot's
  /// other controllers have none, and are where they're commanded. Only for robots with a plan, and
  /// only from the first reset after KeepPlan on. For viewers, too; it changes no episode.
  [[nodiscard]] std::vector<EndEffectorTarget> PlannedEndEffectors(mochi::Error& error) const;
  void KeepPlan();
  /// What the next decision's joint delta slice on controller `controller` adds to (its anchor,
  /// see ActionSpec::deltaFrom): the held input, or with deltaFrom "filter" or "stop" its Ruckig
  /// filter's reference now or stop point, one value per joint.
  [[nodiscard]] std::vector<mochi::real> Anchor(std::string_view controller, mochi::Error& error)
      const;
  /// Controller `controller`'s current input: the one that holds the robot where it is (its live
  /// joints, tool pose or closure).
  [[nodiscard]] std::vector<mochi::real> CurrentInput(
      std::string_view controller,
      mochi::Error& error) const;
  [[nodiscard]] LabConfig const& Config() const;
  /// The files a copy of the env elsewhere needs, absolute and sorted: a superset of what building,
  /// resetting and stepping it read. They are its lab file and base, its scene with its spawnables
  /// and the bots it loads (render models included), its task, its robots registry with every
  /// controller spec the registry gives its robots and their URDF controller models, the shared IK
  /// spec, the collision geometry those specs or the lab's patches to them name, action-filter
  /// collision geometry, the files its components name through BindContext::LabPath, and the root
  /// markers their bot paths resolve through (robotics::CollectRootMarkers). A file a component
  /// opens without LabPath is not listed, nor are the controller models the env writes to its
  /// cache. Fails if a file the scene or a bot names is missing.
  [[nodiscard]] std::vector<std::string> InputFiles(mochi::Error& error) const;
  /// The terminations Create bound that the config does not list, each with its rule in
  /// `autoBound`: under faultPolicy "end_episode", `<slot>_arm_fault` on the `<slot>.arm.fault` of
  /// each arm that can fail an update and that no lab termination reads. A run's resolved lab lists
  /// them (WithImplicitBinds).
  [[nodiscard]] std::vector<TerminationSpec> const& ImplicitTerminations() const;
  /// The defaults Create applied because the config sets none, each "<controller>: <key>=<value>".
  [[nodiscard]] std::vector<std::string> const& AppliedDefaults() const;
  /// The robot link poses are given in ("base"), and with a robots registry (LabConfig::robots)
  /// the link the robot's tool center point is fixed to; empty without one.
  [[nodiscard]] std::string const& BaseLink() const;
  [[nodiscard]] std::string const& TcpLink() const;
  /// The same of slot `slot`'s robot; empty for a slot the lab does not choose.
  [[nodiscard]] std::string const& BaseLink(std::string_view slot) const;
  [[nodiscard]] std::string const& TcpLink(std::string_view slot) const;

  /// The bot scene the env was built from: it declares every bot of the file, and holds the ones
  /// the env built.
  [[nodiscard]] robotics::BotScene const& Bots() const;
  /// The scene actor named `name` or ending in "/name"; null with `error` set when there is none.
  [[nodiscard]] mochi::Actor* FindActor(std::string_view name, mochi::Error& error) const;
  /// With LabConfig::cameras, the bot scene camera named `name` whose sensor entry has inputs (a
  /// capture clock), else null. The env runs it as an output of the bot scene's sensor graph, which
  /// steps after every physics step from zero at each reset, where it publishes the scene as it is;
  /// its latest sample is the scene capture to render (see robotics::SensorCamera).
  [[nodiscard]] robotics::SensorCamera const* Camera(std::string_view name) const;
  /// Whether the scene wires this camera to a clock, even if capture clocks are off.
  [[nodiscard]] bool HasCameraClock(std::string_view name) const;

  /// The env's physics scene and robot, and each task object's actors by object name, for
  /// recorders.
  [[nodiscard]] mochi::Scene& PhysicsScene();
  [[nodiscard]] robotics::Bot& Robot();
  /// The arm's joint_qp filter's QP, or null when the lab has none, for tools that query its
  /// collision geometry exactly as the filter's rows see it (control::JointQp::CollisionDistances,
  /// SetCollisionBodyPose), e.g. a goal bank's clearance check. Changing it changes the env's
  /// filter: a body placed here holds until the next reset places the lab's collisionObjects.
  [[nodiscard]] control::JointQp* ArmJointQp();
  /// The arm's diff_ik filter's IK reference generator (for `slot`, or the primary slot when
  /// empty), or null when that slot has no spec diff_ik filter.
  [[nodiscard]] control::IkReferenceGenerator const* ArmDiffIk(std::string_view slot = {}) const;
  /// The articulation of held bot `bot` (LabConfig::heldBots), or null.
  [[nodiscard]] mochi::Actor* HeldRobot(std::string_view bot) const;
  [[nodiscard]] std::vector<std::pair<mochi::ActorHandle, std::string>> TaskObjectActors() const;
  /// Handles of all currently inactive (parked) pooled task-object actors (empty when no task
  /// object uses PerEpisode PrefabSelection). Pass to PhysicsRecorderConfig::excludedActors so
  /// parked candidates are invisible to recordings.
  [[nodiscard]] std::vector<mochi::ActorHandle> InactiveTaskObjectActors() const;
  /// Active prefab name for each task object, keyed by SpawnEntry::name. Used by recorders to emit
  /// `scene.prefab.<spawn>` episode properties for rebuild.
  [[nodiscard]] std::map<std::string, std::string> ActiveObjectPrefabs() const;
  /// For recorders, so that a recording rebuilds the scene it ran in: the fields the env's build
  /// changed in each bot's and task object's prefab (gravity off, startup DR), as JSON by bot or
  /// object name (see robotics::DiffPrefab); prefabs it left alone are not listed.
  [[nodiscard]] std::map<std::string, std::string> const& BotEdits() const;
  /// The actors whose contact damping the env wrote from LabConfig::contactDamping or its physics
  /// profile's (actors whose own damping was 0), a skinned bot's skin by its articulated actor.
  [[nodiscard]] std::set<std::string> const& DampedActors() const;
  /// Original means the asset or the physics engine supplied the value. A randomization
  /// draw is the source even if it wrote the original value.
  enum class ContactSource { Original, LabDefault, Randomized };
  struct SmoothingSources {
    ContactSource width = ContactSource::Original;
    ContactSource threshold = ContactSource::Original;
  };
  /// Sources of this actor's smoothing half-distance and threshold in the live world.
  /// Pass an actor from PhysicsScene(); different instances may share a name.
  [[nodiscard]] SmoothingSources ContactSmoothingSources(mochi::Actor const& actor) const;
  [[nodiscard]] std::map<std::string, std::string> const& ObjectEdits() const;
  /// The current episode's DR values: the startup values, then the reset values and the objects'
  /// pose offsets. One entry of a robotics::DREpisodeList, as LabConfig::drValues takes them.
  [[nodiscard]] robotics::DREpisode const& DrValues() const;
  /// Unique in the process to this env, and to each of its resets (0 before the first): state kept
  /// per env (sensor pointers, actor handles, episode seeds) tells a rebuilt env, which may have
  /// the old one's address, and a new reset, whose episode number may repeat, from the env's next
  /// decision.
  [[nodiscard]] uint64_t Serial() const;
  [[nodiscard]] uint64_t ResetSerial() const;

 private:
  struct Impl;
  TaskEnv();
  [[nodiscard]] bool Build(
      mochi::Context* context,
      LabConfig const& labConfig,
      LabKinds const& kinds,
      int64_t startupEpisode,
      std::string& error);
  std::unique_ptr<Impl> _impl;
};

/// One line of `controller` for the setup log: "<slot> <name>: <type> (<source>)", then per joint
/// "<joint> kp <stiffness> kd <damping> effort <limit or none>" for a LAB_JOINT_PD, or its params
/// for a LAB_JOINT_ACTUATORS.
[[nodiscard]] std::string BuiltControllerLine(TaskEnv::BuiltController const& controller);

} // namespace superdex::lab
