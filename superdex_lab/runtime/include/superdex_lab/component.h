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

#include <superdex_lab/math/pose.h>
#include <superdex_lab/params.h>

#include <mochi_core/utils/span.h>

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace mochi {
struct ContactPairParamsOverride;
} // namespace mochi

namespace superdex::recorder {
struct FrameBank;
} // namespace superdex::recorder

namespace superdex::robotics {
class ControllerBase;
class SensorCamera;
} // namespace superdex::robotics

namespace superdex::lab {

class ComponentRunner;

/// Every component's outputs in one env: named float vectors that observations, records, other
/// components and the feature grammar read by name, "<instance>.<output>". A pose output holds 7
/// values, a pose in the env's base frame, or in another robot's (see BindContext::Output), as
/// translation then quaternion (x, y, z, w); it is also an object and a frame of the feature
/// grammar, as in "lift.target.translation_from_cube".
class Outputs {
 public:
  /// Declares output `name` of `width` values, zero (a pose output the identity) until written.
  /// Returns its slot, or -1 for a name already declared, a width below 1, or a pose output not 7
  /// wide.
  int Declare(std::string name, int width, bool isPose = false);
  /// Restores every output to its declared value, as each reset does first.
  void Clear();
  /// The slot of output `name`, or -1.
  [[nodiscard]] int Find(std::string_view name) const;
  [[nodiscard]] mochi::Span<float> Write(int slot);
  [[nodiscard]] mochi::Span<float const> Read(int slot) const;
  [[nodiscard]] std::string const& Name(int slot) const;
  [[nodiscard]] bool IsPose(int slot) const;
  [[nodiscard]] int Size() const {
    return static_cast<int>(_names.size());
  }

 private:
  /* Writes output `slot`'s declared value. */
  void Restore(int slot);

  std::vector<std::string> _names;
  std::vector<int> _offsets;
  std::vector<int> _widths;
  std::vector<bool> _poses;
  std::vector<float> _values;
};

/// What a component's `make` sees once, when its env is built: its params (see KindBind::Params),
/// and the names it uses resolved to ids. Any failure refuses the lab file, naming the component.
class BindContext : public KindBind {
 public:
  /// `params`: a JSON object as text (empty for none).
  BindContext(ComponentRunner& runner, std::string_view name, std::string params);

  /// `path`, a file a param names, relative to the lab file unless absolute (as given when the env
  /// was built from no file). The env lists it among the files it reads (TaskEnv::InputFiles).
  [[nodiscard]] std::string LabPath(std::string const& path);

  /// Task object `name`'s id for effects, or -1 after failing.
  [[nodiscard]] int Object(std::string_view name);
  /// The lab file's pose class `name`, checked to draw poses for task object `object`; its id for
  /// StepContext::Place, or -1 after failing.
  [[nodiscard]] int PoseClass(int object, std::string_view name);
  /// A feature the component reads, by its name in a lab file: a grammar or task feature,
  /// "global.<name>", or an output of a component listed before this one. Returns its id for
  /// StepContext::Feature, or -1 after failing.
  [[nodiscard]] int Feature(std::string_view feature);
  /// A feature the component reads in its Sense only, right after the step's physics and before
  /// anything moves the scene: any Feature, or a record-phase feature (a contact force, as the last
  /// physics solve found it), which no other hook may read: a debug build asserts it, an optimized
  /// build reads the last solve's value. A termination on an output derived from it reads this
  /// decision's under the lab's senseTiming "live" and the previous decision's under "previous"
  /// (see LabConfig::senseTiming). Returns its id for StepContext::Feature, or -1 after failing.
  [[nodiscard]] int SenseFeature(std::string_view feature);
  /// Declares output "<instance>.<name>" (see Outputs); returns its slot for StepContext::Output,
  /// or -1 after failing. A pose output made from pose `inFrameOf` is in the same base frame as
  /// `<inFrameOf>.translation_from_base`: its own robot's for a robot's part. Name it, or features
  /// that relate the output to another pose are wrong in a lab of several robots. A feature
  /// normalizes a pose output's quaternion, unless `isUnit` says that it always is one: a pose
  /// passed on then stays the same to the last bit.
  [[nodiscard]] int Output(
      std::string_view name,
      int width,
      bool isPose = false,
      std::string_view inFrameOf = {},
      bool isUnit = false);
  /// A joint controller of a robot's ("arm", or "<slot>.arm" in a lab of several slots), one
  /// taking joint position targets or a diff_ik arm, for StepContext::SetJoints: its id, and its
  /// joints' count in `width`; -1 after failing.
  [[nodiscard]] int JointGroup(std::string_view name, int& width);
  /// Joint group `group`'s (JointGroup) position limits, [low, high] per joint, as the simulated
  /// robot's articulated limits; empty after failing.
  [[nodiscard]] std::vector<std::array<double, 2>> JointLimits(int group);
  /// Joint group `group`'s action filter margins (rad), one per joint: how far inside JointLimits
  /// the controller's action filter keeps its joints (a joint_qp filter's position margin), 0
  /// where no filter does; empty after failing.
  [[nodiscard]] std::vector<double> FilterMargins(int group);
  /// A controller of a robot's by its scene entry name ("arm", or "<slot>.arm" in a lab of several
  /// slots), whatever its type and input, for StepContext::Controller: its id, or -1 after failing.
  [[nodiscard]] int Controller(std::string_view name);
  /// The bot scene's camera `name`, which needs a capture clock (see "Cameras: capture clocks" in
  /// the runtime README), for StepContext::Camera; the env then runs its clock. Its id, or -1 after
  /// failing.
  [[nodiscard]] int Camera(std::string_view name);
  /// A body whose contacts with another StepContext::SetContactPair overrides: task object `name`
  /// (each of its actors that collides: its rigid actors, an articulated object's links), or a
  /// robot's link, "link:<link name>" ("link:<slot>.<link name>" in a lab of several slots). Its
  /// id, or -1 after failing.
  [[nodiscard]] int ContactBody(std::string_view name);
  /// Articulated task object `object`'s link names, in the order of StepContext::LinkTransforms
  /// and SetLinkTransforms; empty after failing (an object that is not articulated).
  [[nodiscard]] std::vector<std::string> Links(int object);
  /// A random stream "<instance>/<key>" for StepContext::Random.
  [[nodiscard]] int Random(std::string_view key);
  /// The random stream "/rowKey/<key>" of row key `key` (a lab's "rowKey"), shared by every
  /// component of the env that names it, for StepContext::Random: at the same index they draw the
  /// same state. `draw` says what the component draws with it, such as "one of 400 rows at
  /// random"; fails when another component of the key said otherwise, since their draws would not
  /// correspond.
  [[nodiscard]] int SharedRandom(std::string_view key, std::string_view draw);
  /// Binds frame bank `bank` to this env for StepContext::Restore: its actors to the scene's, as
  /// superdex_recorder's EpisodeRestorer binds them, and each of the robot's controllers to the
  /// bank controller of its name on the robot. Fails when an actor does not bind, the bank does not
  /// restore the robot or a dynamic task object, a controller has no recorded target of its input's
  /// kind (a pose: target_translation_xyz and target_quaternion_xyzw; joint positions:
  /// joint_position_target over every robot DOF; a closure: closure_target), or a recorded joint
  /// position lies beyond its DOF's limits (checked once per bank in a process, against the first
  /// env that binds it). A restore warns, once per bank in a process, of an episode recorded with
  /// other startup DR values than the env's, unless `expectDifferentDr`. With `skipPoseDr`, a reset
  /// that restores one of its frames keeps the frame's placement: the lab's startup and reset DR of
  /// the pose fields (kPoseFields: a bot's root, a body, a joint, such as
  /// `dr/robot/hand_joint_offsets`) is not written (dr::Randomizer::ApplyResetKeeping); other DR
  /// applies as after any reset. The skipped entries' drawn values are still the episode's DR
  /// values (TaskEnv::DrValues, and so the `dr` feature), though not applied. Returns its id, or -1
  /// after failing.
  [[nodiscard]] int Frames(
      std::shared_ptr<recorder::FrameBank const> bank,
      bool expectDifferentDr = false,
      bool skipPoseDr = false);
  [[nodiscard]] double ControlDt() const;

 private:
  /// Feature or SenseFeature.
  [[nodiscard]] int BindFeature(std::string_view feature, bool senseOnly);

  ComponentRunner& _runner;
  std::string _name;
};

/// How StepContext::Place moves a task object.
struct PlaceOptions {
  /// Whether the object's static rigid actors arrive at rest, as a reset places them: moved, with
  /// no velocity, so the next physics step sees them still at the new pose. Off (the default), a
  /// static actor moves to the new pose during the next physics step, at the velocity that motion
  /// implies (Mochi's SetRootTransform on a static actor), and drags what rests on it or touches it
  /// along. Dynamic actors arrive at `velocity` either way. Mochi sets no velocity on a static
  /// articulated actor, so with this on, Place fails the step for an object that has one.
  bool staticAtRest = false;
  /// The velocity the object's dynamic actors start with, in base axes: its frame's origin's (m/s)
  /// and its angular velocity (rad/s). Its actors must all be rigid; static ones ignore it. At rest
  /// when unset.
  std::optional<Twist> velocity = std::nullopt;
};

/// What a component sees in Reset, Advance and Update.
class StepContext {
 public:
  StepContext(ComponentRunner& runner, double dt) : _runner{runner}, _dt{dt} {}

  /// Feature `id`, read now.
  [[nodiscard]] mochi::Span<float const> Feature(int id);
  [[nodiscard]] mochi::Span<float> Output(int slot);
  /// The state of random stream `key` at `index`: Derive(episode seed, "<instance>/<key>", index),
  /// so that a component's draws depend on no other component's; for a row key's stream
  /// (BindContext::SharedRandom), Derive(episode seed, "/rowKey/<key>", index).
  [[nodiscard]] uint64_t Random(int key, int64_t index) const;
  /// The current episode's id (TaskEnv::Reset's `episode`), for data indexed by episode, such as
  /// an eval's tasks.
  [[nodiscard]] int64_t Episode() const;
  /// Whether this reset restored a frame from a bank (Restore, or a TaskEnv::Reset from a bank), so
  /// far: a reset event after the restoring one, or a command, sees it. SetJoints is not a restore.
  [[nodiscard]] bool Restored() const;
  /// The restored bank episode's recorded gravity (m/s², base axes): its recording's
  /// `scene.gravity` property (names::kGravityProperty, written by superdex_record_episodes after
  /// the episode's reset); empty without a restore or when the episode has none.
  [[nodiscard]] std::optional<mochi::Real3> RestoredGravity() const;
  /// The time (s) the hook advances: the control step's, and 0 in the Update after a reset (as
  /// mjlab computes the commands of freshly reset envs with dt 0).
  [[nodiscard]] double Dt() const {
    return _dt;
  }

  /// The effects, in any hook: each applies at once. An effect given a value that is not finite
  /// does not apply; the env then ends the episode as non-finite at its next decision. Place moves
  /// a task object to `fromBase` (in the env's base frame), its dynamic actors (an articulated
  /// object's joints too) at rest, as a reset places them, or at `options`' velocity, and its
  /// static actors as `options` says (by default they sweep there during the next physics step; see
  /// PlaceOptions): its reset pose and the task's termination progress start afresh there.
  void Place(int object, mochi::TransformRT const& fromBase, PlaceOptions options = {});
  /// Place at a pose drawn from pose class `poseClass` as a reset draws one, from random state
  /// `random`.
  void Place(int object, int poseClass, uint64_t random, PlaceOptions options = {});
  /// Adds `velocityChange` (m/s, base axes) to a task object's linear velocity.
  void Push(int object, mochi::Real3 const& velocityChange);
  /// Adds `linear` (m/s) and `angular` (rad/s), world axes, to the velocity of the robot's free
  /// root (a floating base, such as a humanoid's pelvis): mjlab's push_by_setting_velocity. Fails
  /// the step for a robot whose root is not free.
  void PushRobot(mochi::Real3 const& linear, mochi::Real3 const& angular);
  /// Moves a task object, static actors included, up the world's z axis by `dz` (m) as one rigid
  /// body: its joints and velocities stay; its reset pose moves with it.
  void Raise(int object, double dz);
  /// The rotation (world axes) of task object `object`'s reset pose, with the sign of the pose the
  /// episode placed it at: its spawn or a Place's pose, or the restored bank frame's (a physics
  /// engine may hold the same rotation with the other sign); identity for an env without reset
  /// poses.
  [[nodiscard]] mochi::Quaternion ResetRotation(int object);
  /// Where the station randomization (LabConfig::station) moved this episode's task: the rigid
  /// transform of the world that takes the task as its scene places it to the episode's; identity
  /// without a station. A component holding world points of the task as authored (a table's
  /// corners) moves them with it.
  [[nodiscard]] mochi::TransformRT StationMove();
  /// Sets the scene's gravity (m/s², base axes) until the next reset restores the scene's own.
  void SetGravity(mochi::Real3 const& fromBase);
  /// Holds up `fraction` of a task object's weight (its mass times the scene's gravity now) with a
  /// constant force on it, until the next call or reset; 0 removes it.
  void Support(int object, double fraction);
  /// Sets the stiffness of each constraint between two of a task object's actors (an articulated
  /// object's links among them, such as a puzzle cube's detent springs) to `scale` (positive) times
  /// its stiffness at the env's first call (read then, before any scaling), until the next call.
  void ScaleConstraints(int object, double scale);
  /// Articulated task object `object`'s link transforms in the scene's world frame, in the order
  /// of BindContext::Links (the articulation's own), for SetLinkTransforms; empty after failing.
  [[nodiscard]] std::vector<mochi::TransformRT> LinkTransforms(int object);
  /// Puts articulated task object `object`'s links at `worldFromLinks` (world frame, one per link
  /// in the order of BindContext::Links), its joints at rest, such as a puzzle cube's corners
  /// turned to a scrambled state. Its reset pose and the task's termination progress are kept.
  void SetLinkTransforms(int object, mochi::Span<mochi::TransformRT const> worldFromLinks);
  /// Puts joint group `group`'s joints (BindContext::JointGroup) at `positions`, at rest or at
  /// `velocities` (one per joint) when given, and makes them its controller's input, the
  /// controllers reset to hold it, as a reset that starts there; a diff_ik arm's input (a TCP pose)
  /// becomes the TCP's pose there.
  void SetJoints(
      int group,
      mochi::Span<mochi::real const> positions,
      mochi::Span<mochi::real const> velocities = {});
  /// In a reset event's Reset only: puts the scene in frame `frame` of episode `episode` of bank
  /// `bank` (see BindContext::Frames), as a kinematic resume: each recorded actor's state, with the
  /// controllers reset and each holding its recorded target at that frame as its input (a pose
  /// with w >= 0), or its initial input where the target is not finite, such as at a recording's
  /// first frame. Nothing steps: the first decision's control applies the inputs, and until then
  /// the robot carries the bank's recorded efforts. The objects' reset poses and the task's
  /// termination progress start afresh there.
  void Restore(int bank, int64_t episode, int64_t frame);
  /// In a reset event's Reset only: the env applies `actions` (whole rows of the action's width,
  /// oldest first) in place of the policy's at this episode's first decisions, one row per
  /// decision, then the policy's again. The rows pass through the action pipeline as a policy's
  /// action does, so the observed last action and the joint targets follow them: after a Restore
  /// a few frames before a recorded hand-over, replaying the recorded actions up to it starts the
  /// policy with the observation history the recording had there. A later reset drops the rest.
  void ReplayActions(mochi::Span<float const> actions);
  /// Controller `id` (BindContext::Controller), the same object for the env's life, for a kind
  /// that drives a controller type of its own (it casts it). It steps toward the input the lab's
  /// action gives it at every physics step, as any controller. A reset resets it (its Reset) when
  /// the reset restores the scene, before any component's Reset; a SetJoints, a Restore and the end
  /// of a reset's settle (LabConfig::resetSettleSteps) reset it again. So a value a component sets
  /// on it in its Reset or in the reset's Update holds into the episode.
  [[nodiscard]] robotics::ControllerBase* Controller(int id);
  /// Camera `id` (BindContext::Camera). From Started on, its latest sample holds the world poses of
  /// the scene as the camera last captured it, not as it is now.
  [[nodiscard]] robotics::SensorCamera const& Camera(int id) const;
  /// The env's base frame in the world, now.
  [[nodiscard]] mochi::TransformRT WorldFromBase() const;
  /// Sets the fields `params` sets of the contact override of each actor pair of bodies `a` and `b`
  /// (BindContext::ContactBody; two bodies), keeping its other fields: a pair without an override
  /// takes one. At the start of the next reset, before any component's Reset and before the
  /// reset's DR, every pair a component of the env set or cleared returns to its state when the
  /// env was built (the lab's contactPairs value, or no override). A `pair_contact` DR entry on
  /// the pair writes its field at every reset, after the reset events. The state "when the env was
  /// built" is read at the env's first SetContactPair or ClearContactPair of the pair: on a pair a
  /// reset or interval `pair_contact` entry draws, it holds the draw of the episode of that first
  /// call, which a ClearContactPair in a later episode writes back for the rest of that episode.
  /// Mochi checks each field as it checks its ContactParams (penaltyCoefficient and
  /// preslidingDisplacement positive, the others not negative), as it does a `pair_contact` entry's
  /// values, and fails the reset or step with its own message. The change applies from the next
  /// physics step, also to bodies at rest (Mochi wakes the pair's bodies).
  void SetContactPair(int a, int b, mochi::ContactPairParamsOverride const& params);
  /// Returns each actor pair of bodies `a` and `b` to its contact override when the env was built
  /// (see SetContactPair), at once.
  void ClearContactPair(int a, int b);

  /// Fails the reset or step, naming the component; the first message is kept. The env then
  /// refuses to step until a reset succeeds.
  void Fail(std::string const& message);

 private:
  /* Whether an effect's values are `finite`; when not, the effect is skipped and the env ends the
     episode as non-finite (ComponentHost::RejectNonFinite). */
  bool Finite(bool finite, char const* effect);

  ComponentRunner& _runner;
  double const _dt = 0.0;
};

/// A component is per-env task logic: it draws its state at each reset, tracks each step, and
/// changes goals (its outputs) or the world only through named effects. It reads the world only
/// through features.
///
/// Each hook runs for every component in env-file order, where a step or a reset runs it (see
/// TaskEnv). The one rule for what a hook sees: features are read live and effects apply at once,
/// so each hook sees the world as every hook before it (in that order) left it.
class Component {
 public:
  virtual ~Component() = default;
  /// Draws this episode's state. Every output holds its declared value again (see Outputs::Clear).
  /// A reset restores the scene and resets the robot's controllers, returns the contact pairs the
  /// components set to their state when the env was built, runs the events' Reset (custom resets,
  /// such as a restore or a pose pool), then writes the lab's DR, then runs the commands' Reset,
  /// then every component's Update with Dt 0.
  virtual void Reset(StepContext& /*ctx*/) {}
  /// After a reset's settle (LabConfig::resetSettleSteps control steps of zero action), before the
  /// episode's first observation; not called after a reset without one. A command that anchors on
  /// the reset's scene, such as a rest point, takes it again here.
  virtual void Settled(StepContext& /*ctx*/) {}
  /// After a reset, once the scene's sensors have their first samples, before the episode's first
  /// observation: for a component that reads a camera.
  virtual void Started(StepContext& /*ctx*/) {}
  /// Derived state of the step's physics, after the physics and before the terms read it: a pose
  /// relative to the episode's start. Features read live, so Sense sees this step's physics. By
  /// default (LabConfig::senseTiming "live") Sense runs before the step's records and terminations
  /// are read, so they see this step's Sense outputs; under "previous" they see the previous
  /// step's.
  virtual void Sense(StepContext& /*ctx*/) {}
  /// An interval event, after the step's terms and record row: a push.
  virtual void Advance(StepContext& /*ctx*/) {}
  /// A command's compute, before the observation: tracks the step's result and resamples (a new
  /// goal, a re-placed object).
  virtual void Update(StepContext& /*ctx*/) {}
};

/// A command or event kind a lab file may name by `kind` (see LabKinds). `make` binds one instance,
/// or returns null after failing the context. `event`: whether the lab file lists it under
/// "events" (it acts at resets or at intervals, as mjlab's events), else under "commands".
struct ComponentKind {
  std::string_view name;
  std::unique_ptr<Component> (*make)(BindContext& ctx) = nullptr;
  bool event = false;
};

} // namespace superdex::lab
