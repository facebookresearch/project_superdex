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

#include <superdex_robotics/domain_randomization/domain_randomization_episode.h>
#include <superdex_robotics/superdex_robotics.h>

#include <array>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <utility>

namespace mochi::prefab {
struct ScenePrefab;
} // namespace mochi::prefab

namespace superdex::robotics {
class BotScene;
class ControllerBase;
} // namespace superdex::robotics

/* Domain randomization appliers: turn DR values (DREpisode entries) into physics.
 *
 * An entry (mjlab's `randomize_field` event) names a model field by path, `<family>.<path>` (see
 * @ref BuiltinFields), a distribution, how its draw changes the field's nominal value, when it is
 * drawn and what it targets. A keyed entry of an env file's `dr` list names a registered key
 * instead, an alias of one field and operation (see @ref BuiltinKeys). Mochi's state restore
 * resets none of the parameters appliers write (contact, mass properties, joint parameters,
 * controller gains), so every declared entry is written at every reset. */
namespace superdex::lab::dr {

/* @brief When an entry is drawn: once per env at build (`Startup`), at every reset (`Reset`), or
 * during an episode at intervals (`Interval`, see @ref Randomizer::Advance). */
enum class Temporal { Startup, Reset, Interval };

/* @brief How a field entry's draw sets its field, always from the nominal value the field had at
 * @ref Randomizer::Bind, so draws never accumulate (mjlab's operations): the draw itself (`Abs`),
 * the nominal value times the draw (`Scale`) or plus it (`Add`). */
enum class Operation { Abs, Scale, Add };

/* @brief A sampling distribution, parsed from a spec tuple (`spec_tuple`), one of:
 *
 *   ["uniform", lo, hi]       ["uniform_vec", lo, hi, n]       ["uniform_box", [lo..], [hi..]]
 *   ["log_uniform", lo, hi]   ["log_uniform_vec", lo, hi, n]
 *   ["gaussian", mean, std]   ["gaussian_vec", [mean..], [std..]]
 *   ["constant", v]           ["gaussian", mean, std]          ["uniform_int", lo, hi]
 *
 * Any form may end with a modifier object {"power": p}: each component is raised to p after its
 * draw (e.g. a friction scale U(0.7, 1.3) squared). A negative power needs draws that exclude 0.
 * Uniform draws are in the closed interval [lo, hi]; log-uniform draws are exp(U(ln lo, ln hi));
 * gaussian draws are mean + std N(0, 1), not clipped (std >= 0; a power must be a non-negative
 * integer), so a key that needs a positive value refuses a non-positive draw, failing that reset.
 * A gaussian's modifier may also hold {"clipSigma": k} (k > 0): each normal draw is clamped to
 * [-k, k] first, so draws stay within mean ± k std (the power applies after).
 * uniform_int draws are integers in [lo, hi], both included.
 * Draws come from a SplitMix64 stream seeded with a @ref Derive sub-seed, components in order. */
class Distribution {
 public:
  /* @brief Parse a spec tuple from JSON. Unknown kinds, wrong arity, empty or inverted ranges and
   * unknown modifier keys are errors.
   * @param[in] spec JSON array, e.g. `["uniform", 0.3, 1.5]`.
   * @param[in,out] error Error status.
   * @param[out] unknown If given, set on failure to the unknown kind or modifier, if any.
   * @return The distribution, or a default (constant 0) on failure. */
  static Distribution
  Parse(std::string_view spec, superdex::Error& error, std::string* unknown = nullptr);

  /* @brief Number of values one draw yields. */
  [[nodiscard]] int32_t Width() const;

  /* @brief Whether draws are scalars (recorded with `DREpisodeEntry::scalar`). */
  [[nodiscard]] bool IsScalar() const;

  /* @brief Draw one value.
   * @param[in] subSeed Stream seed, e.g. `Derive(episodeSeed, key)`.
   * @param[out] out Resized to @ref Width and filled. */
  void Sample(uint64_t subSeed, DynamicArray<real>& out) const;

  /* @brief Whether @p other draws exactly the values this does from every stream seed. */
  [[nodiscard]] bool SameDraws(Distribution const& other) const;

  /* @brief Whether every draw is the same value, whatever the stream seed. */
  [[nodiscard]] bool IsConstant() const;

  /* @brief The largest value component @p component can draw: infinite for a Gaussian of nonzero
   * std. */
  [[nodiscard]] double Largest(int32_t component) const;

 private:
  enum class Kind { Uniform, LogUniform, Gaussian, UniformInt, Constant, UniformDirection };
  Kind _kind = Kind::Constant;
  bool _scalar = true;
  DynamicArray<double> _a = {0.0}; // per component: lo, the mean or the constant
  DynamicArray<double> _b = {0.0}; // per component: hi, the std or the constant
  double _power = 1.0;
  // A gaussian's bound on each normal draw's magnitude; infinite for none.
  double _clipSigma = std::numeric_limits<double>::infinity();
};

/* @brief One env-file DR entry. */
struct Entry {
  /* @brief The entry's name: a registered key, e.g. "dr/robot/fingertip_friction", which selects
   * its field (see @ref BuiltinKeys), or a field entry's own name. It names the entry's values in
   * the manifest and its random stream, unless @ref name does. */
  DynamicString key;
  Distribution distribution;
  Temporal temporal = Temporal::Reset;
  /* @brief What the entry changes, resolved once at @ref Randomizer::Bind:
   * `bot/<bot>/links/<glob>`, `bot/<bot>/joints/<glob>`, `bot/<bot>` (the bot's articulation, for
   * its root), `spawn/<glob>` (task objects spawned
   * with @ref BotScene::SpawnPrefabInstance), `spawn/<object>/links/<glob>` and
   * `spawn/<object>/joints/<glob>` (an articulated task object's links and joints, as a bot's),
   * `controller/<bot>/<name>`,
   * `actuator/<bot>/<name>` (an actuator of one of the bot's actuator parts, by name, see
   * LabJointActuators::GetParamsJson), `scene` (the
   * scene itself, for scene fields), `scene/<glob>` (the scene's fixtures: top-level rigid actors
   * that are neither bots nor task objects, by their names in the base scene), or
   * `pair/<selector>|<selector>` (every pair of an actor of each side, for pair fields), or
   * `filter/<controller>` (the diff_ik action filter on a controller, which its env builds; see
   * `filter.spec`). Globs match whole names with `*`, `?` and `{a,b,...}`. */
  DynamicString target;
  /* @brief A field entry's field, `<family>.<path>` (see @ref BuiltinFields); empty for a key,
   * whose alias sets it. */
  DynamicString field;
  Operation operation = Operation::Abs;
  /* @brief The components of a vector field the entry draws (e.g. {2} for gravity's z); empty for
   * all. The others keep their nominal values. */
  DynamicArray<int32_t> axes;
  /* @brief An interval entry's range [s] of the time between draws, drawn uniformly. */
  std::array<double, 2> intervalS{};
  /* @brief The random stream the entry draws from in place of its name's (@ref NameOf), so that
   * several entries draw one value (e.g. one stiffness scale for every controller's gains); empty
   * for its name's. Entries that draw from one stream, by their name or their stream, need the
   * same distribution and temporal, and none is an interval entry. */
  DynamicString stream;
  /* @brief What names the entry's values and random stream in place of its key: for a key that
   * several entries declare, `<key>@<target>` (see @ref NameEntries); empty for the key. */
  DynamicString name;
};

/* @brief Parse the env file's `"dr"` array: objects with exactly the fields "key" (string),
 * "distribution" (spec tuple), "temporal" ("startup" | "reset") and "target" (selector), and
 * optionally "stream" (see @ref Entry::stream).
 * @param[in] json JSON array of entries.
 * @param[in,out] error Error status.
 * @param[out] detail If given, set on failure to the entry at fault and the error, with the
 *   unknown field, temporal, distribution kind or modifier at fault, e.g. "entry 1
 *   'dr/robot/fingertip_friction' target 'bot/yam/links/x': DR entries: an entry has an unknown
 *   field ('tempral')"; logged otherwise.
 * @return The entries, or empty on failure. */
DynamicArray<Entry>
ParseEntries(std::string_view json, superdex::Error& error, std::string* detail = nullptr);

/* @brief Name each keyed entry (one with no field yet) whose key another keyed entry of @p entries
 * also declares: `<key>@<target>`, e.g. "dr/robot/hand_link_friction_scale@bot/left/links/{*pad*}",
 * so that each draws from its own stream and records its own value. Entries already named, field
 * entries and keys declared once are left as they are.
 * @param[in,out] entries The env file's entries. */
void NameEntries(Span<Entry> entries);

/* @brief What names @p entry's values and random stream: its @ref Entry::name, or its key. */
std::string_view NameOf(Entry const& entry);

/* @brief Parse a field entry: a `randomize_field` event's params, an object with the fields
 * "field" (`<family>.<path>`), "target" (selector), "distribution" (spec tuple), and optionally
 * "operation" ("abs", the default, "scale" or "add"), "axes" (component indices), "stream" (see
 * @ref Entry::stream) and, for an interval entry only, "intervalS" ([lo, hi] seconds,
 * 0 < lo <= hi).
 * @param[in] name The event's name: the entry's key.
 * @param[in] temporal When it draws (the event's `temporal`).
 * @param[in] params JSON object.
 * @param[out] problem Set to what is wrong (naming the field at fault), or cleared.
 * @return The entry; meaningless when @p problem is set. */
Entry ParseFieldEntry(
    std::string_view name,
    Temporal temporal,
    std::string_view params,
    std::string& problem);

/* @brief A resolved target selector. Links, joints and DOFs are in the bot's order; spawn actors in
 * instance order. */
struct Target {
  enum class Kind {
    Links,
    Joints,
    Bot,
    Spawn,
    Controller,
    Actuator,
    Scene,
    Fixtures,
    Pairs,
    Filter,
    Host
  };
  Kind kind = Kind::Links;
  /* @brief The bot (bot selectors). */
  robotics::Bot const* bot = nullptr;
  /* @brief The bot's articulated actor (bot and controller selectors). */
  Actor* articulated = nullptr;
  /* @brief Link actors (`links`), the actors of the selected spawns (`spawn`) or fixtures. */
  DynamicArray<Actor*> actors;
  /* @brief The actor pairs of a `pair` selector, each side's actors in its own order. */
  DynamicArray<std::pair<Actor*, Actor*>> pairs;
  /* @brief Joint indices with at least one DOF, and their DOF indices (`joints`). */
  DynamicArray<int32_t> joints;
  DynamicArray<int32_t> dofs;
  robotics::ControllerBase* controller = nullptr;
  /* @brief The bot's controllers (bot selectors). */
  DynamicArray<robotics::ControllerBase*> controllers;
  /* @brief The actuator's name (actuator selectors); `controller` is the LAB_JOINT_ACTUATORS
   * holding it. */
  std::string actuator;
  /* @brief The scene (every target). */
  Scene* scene = nullptr;
  /* @brief What the env resolved a selector of its own to (`host`, see @ref HostLookup), and the
   * selector. */
  void* host = nullptr;
  std::string_view selector;
};

/* @brief A target selector's parts. `root` is "bot", "spawn", "controller" or "actuator"; a
 * bot selector `bot/<bot>/<what>/<glob>` also has `bot` and `what` ("links" or "joints"), and
 * `bot/<bot>` has `bot` with `what` empty; `glob` is the rest (for a controller or an actuator,
 * "<bot>/<name>"). Views into the selector. */
struct Selector {
  std::string_view root;
  /* @brief The bot of a `bot/` selector, or the task object of a `spawn/<object>/{links,joints}/`
   * one. */
  std::string_view bot;
  std::string_view what;
  std::string_view glob;
};

/* @brief Split a target selector into its parts; no part is checked. */
Selector ParseSelector(std::string_view target);

/* @brief The env's object for a selector of its own (e.g. `robot`, `feature/<glob>`), which its
 * field families read (`host` targets); null for a selector it does not own. */
using HostLookup = std::function<void*(std::string_view selector)>;

/* @brief Whether all of `name` matches `pattern`, in which `*` matches any run of characters, `?`
 * any one character and `{a,b,...}` any one alternative (braces do not nest). Target selectors and
 * key patterns use it. */
bool GlobMatch(std::string_view pattern, std::string_view name);

/* @brief The actor pairs a `pair/<selector>|<selector>` target selects in @p world, as a
 * `pair_contact` entry's: each actor the first side selects with each the second selects.
 * @param[in] selector The target selector.
 * @param[in] world The loaded scene with its task objects spawned.
 * @param[in,out] error Error status; set when @p selector is no pair selector or a side selects
 *   no links, spawns or fixtures. */
DynamicArray<std::pair<Actor*, Actor*>>
ResolvePairs(std::string_view selector, robotics::BotScene const& world, superdex::Error& error);

/* @brief Whether @p name is `<slot>/links/<link>`. */
bool NamesLink(std::string_view name);

/* @brief The links a `bot/<bot>/links/<glob>` target selects in @p world. */
DynamicArray<Actor*>
ResolveLinks(std::string_view selector, robotics::BotScene const& world, superdex::Error& error);

/* @brief Write @p params as the contact override of the pair of @p a and @p b, or remove the pair's
 * override when @p params sets no field, as a `pair_contact` entry writes a pair (Mochi wakes the
 * pair's islands when its override changes).
 * @param[in,out] scene The pair's scene.
 * @param[in] a, b The pair's actors, in either order; each needs contact parameters.
 * @param[in] params The pair's whole override.
 * @param[in,out] error Error status; set when Mochi refuses the override. */
void WritePairOverride(
    Scene& scene,
    ActorHandle a,
    ActorHandle b,
    ContactPairParamsOverride const& params,
    superdex::Error& error);

/* @brief One field of a physical object an applier writes (`index`: a joint, DOF or axis, or -1 for
 * the whole field); two entries may not write the same one. */
struct Field {
  void const* object = nullptr;
  std::string_view name;
  int32_t index = -1;
};

/* @brief Writes one entry's value into the world. Created at bind, after it has read the nominal
 * values it scales, and writes from them, except `dr/robot/hand_joint_offsets`, which adds to the
 * current pose: a reset's apply must follow the restore of the world's state. */
class Applier {
 public:
  virtual ~Applier() = default;

  /* @brief Write a value.
   * @param[in] value One draw of the entry's distribution (its width is checked by the caller).
   * @param[in,out] error Error status. */
  virtual void Apply(Span<real const> value, superdex::Error& error) = 0;

  /* @brief Write the nominal values back: an interval entry's at each reset, before its first
   * draw of the episode.
   * @param[in,out] error Error status. */
  virtual void Restore(superdex::Error& /*error*/) {}

  /* @brief The fields @ref Apply writes. */
  [[nodiscard]] Span<Field const> Writes() const {
    return {_writes.data(), _writes.size()};
  }

 protected:
  DynamicArray<Field> _writes;
};

/* @brief A registered key: an alias of a field and an operation. Tables are explicit spans the
 * env-building binary concatenates; there is no static registration. */
struct KeyAlias {
  /* @brief The key, or a glob over keys. Exactly one alias of a table must match an entry's key. */
  std::string_view keyPattern;
  /* @brief The entry's field, `<family>.<path>`, and its operation. */
  std::string_view field;
  Operation operation = Operation::Abs;
};

/* @brief The built-in keys, each a field entry under the key's name (so its stream and manifest
 * value are the key's):
 * - `dr/robot/fingertip_friction`: `contact.coulombFrictionCoefficient`, abs.
 * - `dr/robot/hand_link_friction_scale`: `contact.coulombFrictionCoefficient`, scale.
 * - `dr/robot/skin_friction_scale`: `skin_contact.coulombFrictionCoefficient`, scale.
 * - `dr/contact/<name>_normal_damping` (e.g. `dr/contact/hand_normal_damping`):
 *   `contact.normalViscousDampingCoefficient`, abs [s/m]. Mochi damps a contact by the geometric
 *   mean of both sides' coefficients, so either side at 0 leaves it undamped.
 * - `dr/task/object_mass_com`: `body.mass_com`, abs.
 * - `dr/robot/stiffness_scale`, `dr/robot/damping_scale`: `controller.params.Kp` and `.Kd`, scale
 *   (positive).
 * - `dr/robot/actuator_stiffness_scale`, `actuator_damping_scale`, `actuator_effort_limit_scale`,
 *   `actuator_natural_damping_scale`: `actuator.stiffness`, `.damping`, `.effortLimit` and
 *   `.naturalDamping`, scale.
 * - `dr/robot/hand_joint_inertia_scale`: `joint.armature`, scale.
 * - `dr/robot/hand_joint_offsets`: `joint.position`, add.
 * - `dr/robot/link_pseudo_inertia`: `body.pseudo_inertia`, abs.
 * - `dr/robot/link_shape_scale`, `dr/task/object_size_scale`: `body.shape_scale`, abs.
 * - `dr/joint/coulomb_friction_scale`, `dr/joint/viscous_friction_scale`:
 *   `joint_friction.coulomb` and `.viscous`, scale: the dry and viscous friction of a bot's joints
 *   or of an articulated task object's (e.g. a puzzle cube's spherical corner joints). */
Span<KeyAlias const> BuiltinKeys();

/* @brief A family of model fields field entries address as `<name>.<path>`. */
struct FieldFamily {
  std::string_view name;
  /* @brief What is wrong with @p path for an entry of @p temporal, listing the family's fields; or
   * empty. A lab file is checked with it before any scene loads. */
  std::string (*check)(std::string_view path, Temporal temporal);
  /* @brief The applier of a checked entry, reading its targets' nominal values now. */
  std::unique_ptr<Applier> (*make)(
      Entry const& entry,
      std::string_view path,
      Target const& target,
      superdex::Error& error);
  /* @brief Optional, for a startup value Mochi cannot write at run time (a link's inertia or shape
   * scale): writes it into the target bot's prefab before the scene loads (see
   * @ref Randomizer::EditBotPrefab). @p context loads shapes to measure them. */
  void (*editBot)(
      Entry const& entry,
      std::string_view path,
      Span<real const> value,
      robotics::BotPrefab& prefab,
      mochi::Context& context,
      superdex::Error& error) = nullptr;
  /* @brief Optional, the same for a target task object's prefab before it spawns (see
   * @ref Randomizer::EditObjectPrefab). */
  void (*editObject)(
      Entry const& entry,
      std::string_view path,
      Span<real const> value,
      mochi::prefab::ScenePrefab& prefab,
      superdex::Error& error) = nullptr;
};

/* @brief The built-in field families. A field's draw has width 1 (every target and component), the
 * number of components it draws (each target alike) or targets times components (target-major);
 * scalar fields have one component.
 * - `contact.<field>` (links, spawn, fixtures): any number of Mochi's ContactParams, by its
 *   reflected name, e.g. `contact.penaltyCoefficient` (stiffness),
 *   `contact.penaltySmoothingHalfDistance`, `contact.coulombFrictionCoefficient`,
 *   `contact.normalViscousDampingCoefficient`. At startup on a skinned bot's links,
 *   `contact.normalViscousDampingCoefficient` also sets the skin's, which Mochi builds from the
 *   bot's prefab, so it takes one value there; the other fields change only the links.
 * - `skin_contact.<field>` (a skinned bot's links, startup only): one value of a ContactParams
 *   field of the bot's skin, from the skin's own value, written into the bot's prefab (e.g.
 *   `skin_contact.coulombFrictionCoefficient`, which `contact.<field>` on the links under the skin
 *   does not reach).
 * - `joint_friction.<field>` (joints): any number of Mochi's ArticulatedJointFrictionParams, e.g.
 *   `joint_friction.coulomb`, `joint_friction.stictionExtra`, `joint_friction.viscous`.
 * - `joint.armature` (joints): each joint's armature (Mochi's joint inertia coefficient).
 * - `joint.position` (joints, reset only, abs or add): each DOF's position, from the pose the reset
 *   restored rather than from a nominal value, clamped to its limits; one component per DOF.
 * - `body.density` (links, spawn, fixtures): each body's density, which scales its mass and inertia
 *   about its own (explicit or shape-derived) values, center of mass kept; `body.mass` the same as
 *   a mass [kg]. The bodies need a shape and must not be static.
 * - `body.mass_com` (spawn): [mass ratio, center of mass offset [m] (3)] of free rigid actors as
 *   one pseudo-inertia perturbation: mass and inertia scaled by the ratio, the center of mass moved
 *   in the actor frame; nominal [1, 0, 0, 0].
 * - `body.position` (fixtures): each fixture's position [m], world axes, 3 components (e.g. a
 *   table's height with `axes` [2] and `add`).
 * - `body.com_offset` (bot links, startup only, add): an offset [m] (3) of each link's center of
 *   mass in the link's axes, one for all or one per link, mass and inertia about it kept (mjlab's
 *   dr.body_com_offset).
 * - `body.pseudo_inertia` (bot links, startup only, abs): [alpha, d (3)] per link, a
 *   pseudo-inertia perturbation without shear or shift, written into the bot's prefab; the links
 *   need explicit mass properties.
 * - `body.shape_scale` (startup only, abs): on bot links, each link's shape scaled about its
 *   center (the center of its bounding box in the link frame), mass properties kept, written into
 *   the bot's prefab; on a spawn, one scale of its prefab of rigid actors (no constraints or
 *   controllers) about its origin, or three, one per prefab axis (each actor in the prefab's axes:
 *   no rotation, shapeRotation or renderModelRotation, and no explicit momentOfInertia), each
 *   actor keeping its mass, written into the task object's prefab.
 * - `pair_contact.<field>` (pairs): a field of Mochi's ContactPairParamsOverride for each pair:
 *   `penaltyCoefficient`, `frictionFalloffVel`, `viscousFrictionCoefficient`,
 *   `coulombFrictionCoefficient`, `normalViscousDampingCoefficient`. A pair without an override
 *   of the field has no nominal value, so it takes `abs` only; restoring it removes the override.
 * - `scene.gravity` (scene): the gravity vector [m/s²], world axes, 3 components.
 * - `actuator.<field>` (actuator): a robot actuator's per-joint `stiffness`, `damping`,
 *   `effortLimit` (an unbounded one stays unbounded unless set with `abs`) or `naturalDamping`;
 *   on an idc_jsc actuator its law's Kp, Kd and effort limit.
 * - `controller.params.<field>` (controller): a real or array field of a LAB_JOINT_PD's,
 *   BASIC_JSC_PD's or BASIC_OSC_PD's params (e.g. `Kp`, one component per
 *   DOF), through SetParams.
 * - `controller.spec.<json path>` (controller): a number or array of an OSC_V3's or JSC_V3's
 *   spec (after its specOverrides), e.g. `controller.spec.jsc.kp`, written as a merge patch on
 *   its specOverrides through SetParams, which rebuilds the controller (startup or reset;
 *   about 1.6 ms per rebuild of FR3's JSC_V3).
 * - `filter.spec.<json path>` (filter): the same of a diff_ik filter's ik_jsc spec, e.g.
 *   `filter.spec.jsc.ik.gain`, written by the env into the filter's specOverrides before it builds
 *   it (startup only); the randomizer writes nothing. */
Span<FieldFamily const> BuiltinFields();

/* @brief A field entry's values: @p nominal (targets times @p components, target-major) with the
 * drawn components replaced by @p draw as the entry's operation says (see @ref BuiltinFields for
 * the draw's width).
 * @param[out] out As many values as @p nominal.
 * @param[in,out] error Set for a value that is not finite. */
void FieldValue(
    Entry const& entry,
    int32_t components,
    Span<real const> nominal,
    Span<real const> draw,
    Span<real> out,
    superdex::Error& error);

/* @brief An applier for a field family of the env's own: `nominal` holds its targets' values
 * (targets times @p components, target-major), which it computes as @ref FieldValue does for each
 * draw (and writes back on @ref Applier::Restore) and gives to @p write; @p writes are the fields
 * @p write sets. */
std::unique_ptr<Applier> MakeFieldApplier(
    Entry const& entry,
    int32_t components,
    DynamicArray<real> nominal,
    std::function<void(Span<real const> values, superdex::Error& error)> write,
    DynamicArray<Field> writes);

/* @brief The numbers at dotted path @p path of JSON object text @p json: a number, or an array of
 * numbers (@p array). False for anything else. */
bool ReadJsonNumbers(
    std::string_view json,
    std::string_view path,
    DynamicArray<real>& out,
    bool& array);

/* @brief JSON merge patch @p overrides (empty for none) with @p path set to @p values (an array
 * if @p array, else its one number). */
std::string WithJsonNumbers(
    std::string_view overrides,
    std::string_view path,
    Span<real const> values,
    bool array);

/* @brief What is wrong with field entry @p entry's field for @p families, listing the families or
 * the family's fields; or empty. */
std::string CheckField(Entry const& entry, Span<FieldFamily const> families);

/* @brief The DR entries of one env: draws their values, writes them into its world, and records
 * them.
 *
 * Build: @ref Create, load the world and spawn task objects, @ref Bind, then
 * `ApplyStartup(Draw(Temporal::Startup, ...))` before settling and capturing the baseline.
 * Reset: `RestoreState(baseline)`, controllers' Reset, then
 * `ApplyReset(Draw(Temporal::Reset, ...))` before task objects are placed. Each entry draws from
 * its own stream, `Derive(episodeSeed, NameOf(entry))`, so adding an entry changes no other draw,
 * unless it names a shared one (@ref Entry::stream). */
class Randomizer {
 public:
  /* @brief Check the entries: each key matches exactly one alias of @p keys, each entry's field
   * is one of @p families' (see @ref CheckField), and no two entries share a name. A key several
   * entries declare names each one `<key>@<target>` (see @ref NameEntries), so it may target
   * other links or bots each time but not the same target twice; two entries that write one
   * field of one object, whatever their targets, are refused at @ref Bind.
   * @param[in] entries The env file's entries.
   * @param[in] keys Key aliases, e.g. @ref BuiltinKeys.
   * @param[in,out] error Error status.
   * @param[out] detail If given, set on failure to the entry at fault and the error, as in
   *   @ref ParseEntries; logged otherwise.
   * @param[in] families Field families, e.g. @ref BuiltinFields.
   * @return The randomizer, or nullptr on failure. */
  static std::unique_ptr<Randomizer> Create(
      Span<Entry const> entries,
      Span<KeyAlias const> keys,
      superdex::Error& error,
      std::string* detail = nullptr,
      Span<FieldFamily const> families = BuiltinFields());

  ~Randomizer();

  // Whether a draw has written this contact field since the nominal world was built.
  [[nodiscard]] bool WroteContact(Actor const* actor, std::string_view field) const;

  /* @brief Resolve every target and create every applier, which read their nominal values now:
   * call once, before anything modifies the world. Fails if two entries write the same field.
   * @param[in] world The loaded scene with its task objects spawned; must outlive the randomizer.
   * @param[in,out] error Error status.
   * @param[out] detail If given, set on failure to the entry at fault and the error, as in
   *   @ref ParseEntries; logged otherwise.
   * @param[in] hosts Finds the env's own selectors (`host` targets), tried before the others. */
  void Bind(
      robotics::BotScene& world,
      superdex::Error& error,
      std::string* detail = nullptr,
      HostLookup const& hosts = {});

  /* @brief Write the startup values of the entries whose family edits bots and whose target names
   * bot @p bot (`bot/<bot>/links/<glob>`) into its prefab, in entry order; links are selected in
   * prefab order. Call before the scene loads, once per bot.
   * @param[in] startup The startup values, e.g. `Draw(Temporal::Startup, ...)`.
   * @param[in] bot The bot's instance name in the bot scene.
   * @param[in,out] prefab The bot's prefab.
   * @param[in] context Loads shapes to measure them.
   * @param[in,out] error Error status. */
  void EditBotPrefab(
      robotics::DREpisode const& startup,
      std::string_view bot,
      robotics::BotPrefab& prefab,
      mochi::Context& context,
      superdex::Error& error) const;

  /* @brief The same for the entries whose family edits task objects and whose target
   * (`spawn/<glob>`) matches task object @p object; call before it spawns. */
  void EditObjectPrefab(
      robotics::DREpisode const& startup,
      std::string_view object,
      mochi::prefab::ScenePrefab& prefab,
      superdex::Error& error) const;

  /* @brief Whether @ref EditObjectPrefab changes task object @p object. */
  [[nodiscard]] bool EditsObject(std::string_view object) const;

  /* @brief Draw the values of every entry with @p temporal (not `Interval`).
   * @param[in] temporal Which entries.
   * @param[in] index Episode index recorded in the result.
   * @param[in] episodeSeed The episode's seed; each entry draws from its stream (see
   *   @ref Entry::stream).
   * @return The values, in entry order. */
  [[nodiscard]] robotics::DREpisode Draw(Temporal temporal, int64_t index, uint64_t episodeSeed)
      const;

  /* @brief Apply the startup entries' values and keep them for every reset; call once, after
   * @ref Bind. @p values must hold every startup entry with its distribution's width; other keys
   * are ignored. Every value is checked before any is written.
   * @param[in] values Startup values, e.g. `Draw(Temporal::Startup, ...)`.
   * @param[in,out] error Error status. */
  void ApplyStartup(robotics::DREpisode const& values, superdex::Error& error);

  /* @brief Write every declared entry: the kept startup values and @p values for reset entries,
   * in entry order, and interval entries' nominal values; then start the interval entries' clocks
   * for the episode of @p values' seed. @p values must hold every reset entry; startup entries take
   * the kept values, and other keys (such as spawn poses) are ignored. Every value is checked
   * before any is written. Call after
   * `RestoreState`: joint offsets add to the current pose, so two applies without a restore
   * between them add the offsets twice.
   * @param[in] values Reset values, e.g. `Draw(Temporal::Reset, ...)` or a recorded @ref Episode.
   * @param[in,out] error Error status. */
  void ApplyReset(robotics::DREpisode const& values, superdex::Error& error);

  /* @brief @ref ApplyReset, but writing no startup or reset entry of the fields @p kept, which
   * keep what the scene holds (e.g. the placement a frame restore set). Interval entries are not
   * affected. A kept entry's value is not looked up, so @p values may omit it or have it at a
   * wrong width. An empty @p kept is @ref ApplyReset.
   * @param[in] values Reset values, as @ref ApplyReset takes them.
   * @param[in] kept The fields not to write, e.g. superdex::lab::kPoseFields.
   * @param[in,out] error Error status. */
  void ApplyResetKeeping(
      robotics::DREpisode const& values,
      Span<std::string_view const> kept,
      superdex::Error& error);

  /* @brief Write only the reset entries of the fields @p only, from @p values, in entry order:
   * no startup, interval or other entry. @ref ApplyReset writes them again with the same values.
   * Every value is checked before any is written.
   * @param[in] values Reset values, as @ref ApplyReset takes them.
   * @param[in] only The fields to write, e.g. superdex::lab::kMeasurementFields.
   * @param[in,out] error Error status. */
  void ApplyResetOf(
      robotics::DREpisode const& values,
      Span<std::string_view const> only,
      superdex::Error& error);

  /* @brief Advance the interval entries' clocks by @p dt [s]: an entry whose time is up draws a
   * value and writes it, then draws its next interval (mjlab's interval events, per env). Its
   * k-th draw of an episode (k from 0) comes from `Derive(episodeSeed, name, k)` and the interval
   * before it from `Derive(episodeSeed, "<name>/interval", k)`, its name being @ref NameOf, so an
   * episode's draws depend on its seed alone.
   * @param[in] dt Time since the last call or reset [s].
   * @param[in,out] error Error status.
   * @return The values drawn now, in entry order (empty when none fired). */
  DynamicArray<robotics::DREpisodeEntry> Advance(double dt, superdex::Error& error);

  /* @brief Whether any entry is drawn at startup. */
  [[nodiscard]] bool HasStartup() const;

  /* @brief Whether a startup entry draws from a distribution that is not constant: such an env's
   * physics depend on the episode it was built for, so evaluation must build a fresh env per
   * episode (`carriesEpisodeState`). */
  [[nodiscard]] bool HasRandomStartup() const;

  /* @brief The startup values applied by @ref ApplyStartup. */
  [[nodiscard]] robotics::DREpisode const& Startup() const;

 private:
  struct Impl;
  explicit Randomizer(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> _impl;
};

} // namespace superdex::lab::dr
