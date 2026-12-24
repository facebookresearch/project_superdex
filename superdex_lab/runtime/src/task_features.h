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

#include "feature_reader.h"

#include <superdex_lab/math/pose.h>

#include <superdex_robotics/sensors/sensor_base.h>
#include <superdex_robotics/sensors/sensor_format.h>

#include "pose_features.h"

#include <mochi_core/utils/span.h>

#include <array>
#include <functional>
#include <map>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace mochi {
class Actor;
} // namespace mochi

namespace superdex::lab {

/// The joint names of a joint measurement's samples: its format's last axis's labels.
[[nodiscard]] mochi::Span<mochi::DynamicString const> MeasuredJoints(
    robotics::SensorFormat const& format);

/// The positions of a joint measurement's sample `values` of shape {2, joints} (positions, then
/// velocities), one per joint of `joints` (see MeasuredJoints); empty before the measurement's
/// first sample.
[[nodiscard]] mochi::Span<float const> MeasuredPositions(
    mochi::Span<float const> values,
    std::size_t joints);

/// The error a contact read starts from, so that it finds none until a step since the last reset
/// has `solved`: a restored scene still holds its last solve's contacts.
[[nodiscard]] mochi::Error SolveError(bool const* solved);

/// What an env's feature names refer to.
///
/// Observation features, where `<object>` and `<frame>` name poses, `<group>` a joint group,
/// `<link>` a link of the robot and `<actor>` an actor of the scene:
/// - `<group>.joints`: the group's joint positions. Each controller's joints are a group, named as
///   the controller, every joint of the robot is one named as its bot entry, and each of
///   LabConfig::jointGroups is a copy of one of those under another name.
/// - `<group>.joints.from_initial`: the group's joint positions minus their initial values, the
///   robot's pose in the scene file.
/// - `<group>.joints.sincos`: the sine and cosine of each of the group's joint positions, a sine
///   then a cosine per joint: a revolute joint's angle without its jump at a full turn (mjlab's
///   CartPole observes its pole so, cosine first).
/// - `<group>.joint_velocities`: the group's joint velocities.
/// - `<group>.joints.soft_limit_violation`: how far each joint lies outside its soft limits, the
///   middle of its range plus or minus `softLimitFactor` (FeatureOptions) of its half range; 0
///   within them.
/// - `<group>.joints.normalized`: each joint mapped to [-1, 1], (q - middle) / (half range + 1e-6),
///   by default from its soft limits (softLimitFactor of its half range about the middle) and
///   clamped to [-1, 1]; FeatureOptions::normalizedHardLimits maps its full range and
///   normalizedClip false leaves it unclamped (FeatureSpec::normalizedLimits and normalizedClip).
///   Readers made without options (terms, terminations and feature metrics) get the default map.
/// - `<group>.target_error.normalized`: the normalized joints minus the normalized targets, each
///   mapped as `joints.normalized` maps them under the same options.
/// - `<group>.target_offset`: the group's joint targets minus its joint positions (rad or m), e.g.
///   the reference a joint delta slice from the target keeps less the measured joints (PolicyIK's
///   z − q).
/// - `<group>.target_limit_excess`: how far each joint target lies past its joint's limits (rad or
///   m); 0 within them.
/// - `<group>.effort`: the net effort of the group's joint controller on each joint (its clipped
///   PD, N or Nm) at the last physics substep; record phase only.
/// - `<group>.effort_ratio`: each joint's `effort` over its actuator's effort limit, its magnitude
///   (1 at the limit); 0 for a joint without a limit. Record phase only.
/// - `<group>.target`: the group's joint targets.
/// - `<group>.filter.position`, `.velocity`, `.acceleration`: the reference of the joint action
///   filter on the group's controller (see ActionFilterSpec); `.filter.position.from_initial` less
///   the group's initial joints. A Ruckig filter's also `.filter.stop` (and `.from_initial`), where
///   its reference would come to rest if it braked now; zeros for other filters.
/// - `action`: the action of the decision that led here, zeros after a reset.
/// - `action.previous`: the action of the decision before that one, zeros after a reset and after
///   the episode's first decision.
/// - `episode.progress`: the episode's decisions so far over its most.
/// - `episode.step`: the episode's decisions so far.
/// - `gravity_from_base`: the scene's gravity in base axes (m/s²).
/// - `dr`: the mean of each of the feature object's `keys`' values drawn for the episode, a key
///   written `key[i]` its i-th value alone; 1 (a scale's nominal value) for a key the episode did
///   not draw, and 0 for the constant 0 (wuji-mjlab's `dr_params` ratios).
/// - `<link>.contact_force.<actor>`: the norm of the contact force on robot link `<link>` from
///   scene actor `<actor>` (N), as the last physics solve found it; record phase only, since an
///   observation is sampled after components may have moved the scene. `<link>` may be a link
///   set `links:<glob>`: one value per link.
/// - `<link>.contact_force_from_base.<actor>`: the same contact force as a vector in base axes (N,
///   x, y, z), 0 before the first solve; record phase only. A link set gives 3 values per link, and
///   a task object has it too, as `contact_force` (an articulated one's sums its links').
/// - `links:<glob>.contact_force_sum.<actor>|<actor>...`: the sum, over the set's links that can
///   touch and the named scene actors, of the norms of the contact forces between them (N), as the
///   last physics solve found them; record phase only. On a skinned robot, a `<glob>` that matches
///   the name `articulation` (`*` does) also counts the robot's articulation, on which Mochi books
///   the skin's contacts (see FeatureScene::skin): `links:*` covers the skin, and
///   `links:articulation` reads it alone. The links of bots that only hold count too (see
///   FeatureScene::heldLinks).
/// - `links:<glob>.contact_force_other_than.<actor>|<actor>...`: per link of the set that can
///   touch, the norm of its contact force from everything but the named scene actors (N), as the
///   last physics solve found them, 0 before the first; record phase only. An actor named twice is
///   refused. Held bots' links and a skinned robot's articulation count as for
///   `contact_force_sum`. On flat ground, `links:*` other than the ground is a robot's self
///   contact.
/// - `<links>.contact.any.<actor>`: 1 when any of the links feels a contact force from `<actor>`,
///   else 0; `<links>.contact.any.other_than.<actor>` and
///   `<links>.contact.count.other_than.<actor>`: whether any and how many of the links feel a
///   contact force (above 1 µN) from anything but `<actor>`. `<links>` is a robot link or a link
///   set `links:<glob>`; record phase only. A rigid task object has
///   `<object>.contact_force.<actor>` and `<object>.contact.*` features too, of its first actor;
///   an articulated task object has them of its links (`contact_force` sums them, `contact.any`
///   is 1 when any link feels the force). `<actor>` may name a task object: an articulated one's
///   contacts are those from any of its links.
///   On a skinned robot, `contact.any.<object>` of a task object also counts the skin's contact
///   points with it, each the contact of the link whose bone lies nearest (see
///   FeatureScene::skinBones), so links the skin covers report the touches it takes for them.
/// - `links:<glob>.<pose feature>`: a pose feature of each robot link whose name matches `<glob>`
///   (`*` matches any run of characters, `?` any one, `{a,b}` either), in the articulation's
///   order, concatenated.
/// - `<object>.translation_from_base`, `<object>.rotation_from_base.quat` (x, y, z, w),
///   `<object>.rotation_from_base.quat_unique` (the same with w >= 0, mjlab's `quat_unique`),
///   `<object>.rotation_from_base.rot6d`: the object's pose in the base frame (the task frame, see
///   SlotBot::taskFrame).
/// - `<object>.bbox_extents` (3: `[dx, dy, dz]` m), `<object>.bbox_x` / `.bbox_y` / `.bbox_z` /
///   `.bbox_max` (1 each, usable in relative thresholds & lift-term scale features),
///   `<object>.mass` (1, kg), `<object>.prefab_one_hot` (`K`), `<object>.descriptor` (`K + 4`:
///   `[one_hot, bbox_xyz, mass]`): Mochi-derived intrinsic object properties read from
///   `Actor::GetAabbLocal()` and `Actor::GetMass()` at build time.
/// - `<object>.translation_from_<frame>`: the object's position minus the frame's, in base axes.
/// - `<object>.translation_in_<frame>`, `<object>.rotation_in_<frame>.quat`,
///   `<object>.rotation_in_<frame>.rot6d`: the object's pose in the frame's frame, e.g. in the
///   world's (`task_root`) when the task's frame is a moving link.
/// - `<object>.yaw_from_<frame>.sincos<N>`: sine and cosine of N times the object's heading minus
///   the frame's, headings being the yaw of each x axis about base z (N-fold symmetric objects
///   look the same every 1/N turn).
/// - `<object>.linear_velocity_from_base`, `<object>.angular_velocity_from_base`: the velocity of
///   the point `translation_from_base` reports (m/s) and the angular velocity (rad/s), in base
///   axes, read from the simulator; for objects with a velocity function only (dynamic task
///   objects, the robot's links, and a registry arm's `arm.tcp` and `arm.registry_tcp`: the
///   registry TCP point on the simulated links).
/// - `<object>.kinetic_energy.translation`, `<object>.kinetic_energy.spin`,
///   `<object>.kinetic_energy.wobble`: the kinetic energy of a dynamic task object's bodies (J),
///   split as KineticEnergy splits it, spin about its first body's local z axis (a tool's shaft).
/// - `<object>.rotation_error_to_<pose>.rot6d_mjlab`: rows 2 and 3 of R(q g⁻¹), q and g the
///   object's and the pose's rotations in world axes, row-major: mjlab reorient's
///   `rotation_error_6d`. `<object>.rotation_error_to_<pose>.in_base.rot6d_mjlab`: the same in base
///   axes, so it does not depend on how the base is turned in the world, unless a pose is named
///   `<pose>.in_base`: that one is read, in world axes.
/// - `<object>.distance_from_<frame>`: the distance (m) between the object's and the frame's
///   origins. `<object>.horizontal_distance_from_<frame>`: the same over the two world axes most
///   perpendicular to gravity (the manipulation tasks' `horizontal_axes`), and
///   `<object>.horizontal_offset_from_<frame>`: the absolute offset (m) along each of those two
///   axes, the lower axis first (the manipulation tasks' `outside_box`).
/// - `<object>.displacement`: how far (m) the object's origin is from where it was at the end of
///   the episode's reset (the manipulation tasks' `displaced`); for envs that offer
///   `atEpisodeStart` only.
/// - `links:<glob>.center_of_mass.mean_distance_from_<frame>`: the mean of the distances (m) from
///   the frame's origin to the centers of mass of the robot links whose names match `<glob>` (the
///   manipulation tasks' `fingertip_distance`), and
///   `links:<glob>.center_of_mass.centroid_distance_from_<frame>`: the distance from it to their
///   centroid (`fingertip_centroid_beyond`).
/// - `links:<glob>.angular_momentum`: the angular momentum (kg m²/s, world axes) of the robot links
///   whose names match `<glob>` and that have mass, about their common center of mass: the sum of
///   each link's m (c - c̄) × (v - v̄) and R I Rᵀ ω (MuJoCo's subtreeangmom for a whole robot,
///   `links:*`, mjlab velocity's angular_momentum_penalty).
/// - `links:<glob>.surface_distance_to_<entity>`: for each robot link whose name matches `<glob>`,
///   the least signed distance (m) from the surface of entity `<entity>`'s actor (see
///   LabConfig::entities) of the link's surface points, negative inside it: every n/128-th of the
///   link's n surface-mesh vertices from the first, placed by the link's root frame (the
///   manipulation tasks' `fingertip_surface_points` and `fingertips_penetrate`); for envs that
///   offer `entity` only.
///
/// A measured feature (see FeatureOptions::measured) reads a group's joint positions from its
/// measurement (JointGroup::measurement), when it has one: the joint position features (`joints`,
/// `joints.from_initial`, `joints.sincos`, `joints.soft_limit_violation`, `joints.normalized`,
/// `target_error.normalized`, `target_offset`). Every other feature reads the simulation.
///
/// Names match the longest object, group or link name followed by '.', so object names may contain
/// dots; a name both a group and a pose names takes the group's features first.
/// Readers copy what they use, so the scene need not outlive them; the actors,
/// targets and whatever the pose functions read must.
struct FeatureScene {
  struct JointGroup {
    mochi::Actor const* actor = nullptr;
    /// The group's DOFs, indices into the actor's articulated pose, in the group's order.
    std::vector<int> dofs;
    /// The group's joint targets, for `<group>.target`; null when the group has none.
    std::vector<mochi::real> const* targets = nullptr;
    /// The group's joints in the robot's initial pose, for `<group>.joints.from_initial`; empty
    /// when the group has none.
    std::vector<mochi::real> initial;
    /// The net efforts of the group's joint controller on every DOF of the robot, for
    /// `<group>.effort`; null when it has none.
    std::function<mochi::Span<mochi::real const>()> efforts;
    /// The effort limit of the actuator on a DOF of the robot, for `<group>.effort_ratio`
    /// (negative for none); null when the group has no efforts.
    std::function<mochi::real(int dof)> effortLimit;
    /// The effort the group's controller clips at on a DOF of the robot, for
    /// `<group>.clip_ratio`: an actuator's limit as it stands, or a JSC_V3's or OSC_V3's spec
    /// effort limit times its effort_limit_scale; negative for none. Null when the group has no
    /// efforts.
    std::function<mochi::real(int dof)> effortClip;
    /// The rated effort limit on a DOF of the robot, for `<group>.effort_vs_rating`: an actuator's
    /// effortLimit before its effortScale, or a JSC_V3's or OSC_V3's spec effort limit; negative
    /// for none. Null when the group has no efforts.
    std::function<mochi::real(int dof)> effortRating;
    /// The joint reference the group's controller tracks, as its action filter (diff_ik, joint_qp
    /// or Ruckig) last wrote it, one value per joint of the group (empty before the first physics
    /// step), for `<group>.reference_offset`; null when no filter shapes it.
    std::function<mochi::Span<mochi::real const>()> reference;
    /// For a pose controller (an OSC; not a joint arm behind diff_ik, whose pose input the filter
    /// turns into joint targets), its tool pose's distance from its pose input, for
    /// `<group>.pose_tracking_error` ([position (m), rotation angle (rad)]) and its parts
    /// `.position` and `.rotation`; null otherwise.
    std::function<std::array<double, 2>()> poseError;
    /// The state of the action filter on the group's controller, for `<group>.filter.*`: its
    /// reference positions, velocities and accelerations and its stop point, one value per joint of
    /// the group each; null when no joint filter shapes it.
    std::function<std::array<mochi::Span<double const>, 4>()> filter;
    /// The sensor that measures the group's joints, whose latest sample holds each joint's
    /// position at its index in `measuredIndices` (see MeasuredPositions); null when none does.
    robotics::SensorBase const* measurement = nullptr;
    std::vector<int> measuredIndices;
  };

  /// The robot in whose base frame a pose is read, and that frame's pose in the world.
  struct PoseFrame {
    void const* robot = nullptr;
    std::function<mochi::TransformRT()> worldFromBase;
  };

  /// Each pose in the base frame (the task frame), by object name; a robot's in its own base frame.
  std::map<std::string, std::function<mochi::TransformRT()>, std::less<>> poses;
  /// The frames of the robots', objects' and entities' poses by name, and the robot whose base
  /// frame is the task's. A feature that relates two poses of different frames reads both in the
  /// task's. A component's pose output has no entry: it is related to another pose as it is.
  std::map<std::string, PoseFrame, std::less<>> poseFrames;
  void const* taskRobot = nullptr;
  /// The velocities of some of those poses in base axes (see Twist), by object name.
  std::map<std::string, std::function<Twist()>, std::less<>> velocities;
  /// The kinetic energy of the bodies of some of those objects, by object name.
  std::map<std::string, std::function<KineticEnergy()>, std::less<>> kineticEnergies;
  std::map<std::string, JointGroup, std::less<>> jointGroups;
  /// The robot's links by name, in the articulation's order, for link sets and contact features.
  std::vector<std::pair<std::string, mochi::Actor*>> links;
  /// Dynamic task objects' first actors by object name, for their contact features (not link sets).
  std::vector<std::pair<std::string, mochi::Actor*>> objects;
  /// The link actors of each articulated task object, by its articulated actor: contact features
  /// of the object read its links' contacts, and contact features that name it read the contacts
  /// from any of its links.
  std::map<mochi::Actor const*, std::vector<mochi::Actor*>, std::less<>> objectLinks;
  /// The links of the bots that only hold (LabConfig::heldBots), named "<bot>/<link>", and their
  /// articulations, "<bot>/articulation" (a held skinned hand books its contacts there):
  /// `links:<glob>.contact_force_sum` counts those `<glob>` matches too (`*` does), as the legacy
  /// stack sums contact over every robot's links.
  std::vector<std::pair<std::string, mochi::Actor*>> heldLinks;
  /// The scene's actor named `name` (see FeatureScene), or null; for contact features.
  std::function<mochi::Actor*(std::string_view name)> actor;
  /// A skinned robot's actor that its skin's contact points name (its articulation), or null
  /// without a skin; and the bones those points go to, the nearest: a segment from a link's origin
  /// to a child's, by the link, along every finger from the fingers' common base link to its tip
  /// link. Without bones (a robot whose fingers' tip links are unknown), links read only their own
  /// contacts.
  mochi::Actor* skin = nullptr;
  /// Whether a physics step has solved since the last reset, for contact features (see
  /// SolveError); null for always.
  bool const* solved = nullptr;
  std::vector<std::pair<mochi::Actor const*, mochi::Actor const*>> skinBones;
  /// With skinContactBones on a robot without fingers' tip links, the bones run along every link
  /// to each child, and the last skinBoneLeaves of them, each a (parent, leaf) pair, stand for the
  /// bones beyond the links with no child that aren't welded to their parent: from the leaf's
  /// origin on, along and as long as its parent's bone (a heuristic; the leaf's geometry isn't
  /// read). 0 otherwise.
  std::size_t skinBoneLeaves = 0;
  /// With the slot's skinContactBones (see SlotBot): per bone, the links the skin's points at it
  /// count for, the bone's link and those welded to it; and every link contact feature reads them.
  /// Empty without the key.
  std::vector<std::vector<mochi::Actor const*>> skinBoneLinks;
  /// The last decision's action, for `action`, and the one before it, for `action.previous`; null
  /// when the env offers none.
  std::vector<float> const* action = nullptr;
  std::vector<float> const* previousAction = nullptr;
  /// The base frame's pose in the world, for features in world axes.
  std::function<mochi::TransformRT()> worldFromBase;
  /// Each robot link actor's owning slot base frame in the world, for `contact_force_from_base`
  /// on multi-slot robots whose slots have different base rotations; falls back to `worldFromBase`.
  std::map<mochi::Actor const*, std::function<mochi::TransformRT()>, std::less<>> linkWorldFromBase;
  /// The episode's progress, for `episode.progress`, and its decisions so far, for
  /// `episode.step`; null when the env offers none.
  std::function<double()> progress;
  std::function<int()> steps;
  /// The scene's gravity in base axes, for `gravity_from_base`; null when the env offers none.
  std::function<mochi::Real3()> gravity;
  /// Named vector features the env computes (a diff_ik arm's `<group>.ik.*`): each one's width and
  /// its writer.
  std::map<std::string, std::pair<int, std::function<void(mochi::Span<float>)>>, std::less<>>
      vectors;
  /// The values drawn for DR key `key` this episode, empty when none were, for `dr`; null when the
  /// env offers none.
  std::function<mochi::Span<float const>(std::string_view key)> drValues;
  /// Every DR key the lab declares, startup keys a variant drops included, for `dr`.
  std::vector<std::string> drKeys;
  /// The width of each of those keys' draws, for `dr.<key>`.
  std::map<std::string, int, std::less<>> drWidths;
  /// From a pose function, a function that returns the pose as it was at the end of the current
  /// episode's reset, for `displacement`; null when the env offers none.
  std::function<std::function<mochi::TransformRT()>(std::function<mochi::TransformRT()>)>
      atEpisodeStart;
  /// The actor of entity role `role`, or null, for `surface_distance_to_`; null when the env offers
  /// none.
  std::function<mochi::Actor const*(std::string_view role)> entity;
};

/// What a feature object adds to its feature's name.
struct FeatureOptions {
  /// Whether the feature is sampled in the record phase, right after the physics step.
  bool record = false;
  /// The fraction of each joint's range about its middle that `<group>.joints.soft_limit_violation`
  /// allows.
  double softLimitFactor = 1.0;
  /// Whether the feature reads a mapped group's measured joint positions rather than the
  /// simulation's (see FeatureScene): the env's observation, critic and record features do; its
  /// terms, terminations and components do not.
  bool measured = false;
  /// The keys of `dr`.
  std::vector<std::string> keys{};
  /// `<group>.joints.normalized` and `<group>.target_error.normalized`: whether they clamp to
  /// [-1, 1], and whether they map each joint's full range rather than its soft limits
  /// (FeatureSpec::normalizedClip and normalizedLimits).
  bool normalizedClip = true;
  bool normalizedHardLimits = false;
};

/// The reader for feature `name`, or an empty one with `error` set.
[[nodiscard]] FeatureReader MakeFeatureReader(
    std::string_view name,
    FeatureScene const& scene,
    FeatureOptions const& options,
    std::string& error);

/// `text` as one float, read as std::from_chars reads it (no leading space or plus, no hexadecimal,
/// nothing after it) in the classic locale, whatever the process's locale; false when it is not.
[[nodiscard]] bool ParseFloat(std::string_view text, float& value);

} // namespace superdex::lab
