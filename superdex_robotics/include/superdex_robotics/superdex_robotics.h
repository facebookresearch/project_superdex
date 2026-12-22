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

#include <mochi_physics/mochi_physics.h>
#include <mochi_physics/mochi_physics_experimental.h>
#include <mochi_physics/utils/mochi_prefab.h>
#include <superdex_physics.h>
#include <superdex_robotics/core/context.h>

#include <variant>

namespace superdex::robotics {

// Forwards:
struct IBotLoader;

// Constants:
constexpr int kIndexNone =
    -1; ///< Sentinel value indicating no valid index (e.g., a root link with no parent).
constexpr real kEffortUnbounded = -1_r; ///< Sentinel @ref BotJointPrefab::effortLimit value: the
                                        ///< joint's actuation effort is unbounded.

/**
 * @brief Type of content stored in a .superdex_bot file.
 */
enum class BotFileType {
  BotPrefab, ///< Flat bot parameters.
  ModBotPrefab, ///< Mod bot recipe that produces @ref BotPrefab.
  Count ///< Number of enum values.
};

/**
 * @brief Which of a bot's own link pairs collide by default, before its @ref
 * BotPrefab::contactOverrides.
 */
enum class SelfContactFilter {
  Mochi, ///< Mochi's rule: links joined directly, through hard joints or through links with no
         ///< shape do not collide.
  Mujoco, ///< MuJoCo's filterparent rule, with the bot's root as its own weld and cycle-joined
          ///< links excluded (see @ref MujocoFiltersSelfContact).
  Count ///< Number of enum values.
};

} // namespace superdex::robotics

// Reflected here, ahead of BotPrefab, whose reflection reads it.
MOCHI_ENUM_BEGIN(superdex::robotics::SelfContactFilter)
MOCHI_ENUM_ITEM(Mochi)
MOCHI_ENUM_ITEM(Mujoco)
MOCHI_ENUM_COUNT(Count)
MOCHI_ENUM_END()

#if MOCHI_USE_REFLECTION
namespace mochi::attribute {

/* @brief [Struct Attribute] Names the string member that keys elements of an array of this struct,
 * or two members forming an unordered pair key. Example: MOCHI_ATTRIBUTE(ArrayKey("name")) */
using ArrayKey = SReflect::Attribute_ArrayKey;

/* @brief [Field Attribute] A bot override (@ref superdex::robotics::Override) cannot set this
 * field. */
struct NotOverridable : Attribute {
  MOCHI_STRUCT_WITH_BASE(mochi::attribute::NotOverridable, mochi::Attribute);
};

/* @brief [Field Attribute] A bot override can set this field's members, but not the field as a
 * whole: not a keyed array's elements as a set, insert or remove, and not an optional's presence.
 */
struct OverrideMembersOnly : Attribute {
  MOCHI_STRUCT_WITH_BASE(mochi::attribute::OverrideMembersOnly, mochi::Attribute);
};

/* @brief [Field Attribute] A bot override can insert and remove elements of this keyed array. */
struct OverrideInsertable : Attribute {
  MOCHI_STRUCT_WITH_BASE(mochi::attribute::OverrideInsertable, mochi::Attribute);
};

/* @brief [Field Attribute] A bot override's set on a missing element of this pair-keyed array
 * creates it, and a remove deletes it; the array is not set whole. */
struct OverridePairKeyed : Attribute {
  MOCHI_STRUCT_WITH_BASE(mochi::attribute::OverridePairKeyed, mochi::Attribute);
};

/* @brief [Field Attribute] The default pose: a bot override sets it per joint, as
 * `defaultPose/<joint>`, never whole. */
struct OverridePerJoint : Attribute {
  MOCHI_STRUCT_WITH_BASE(mochi::attribute::OverridePerJoint, mochi::Attribute);
};

} // namespace mochi::attribute
#endif // MOCHI_USE_REFLECTION

namespace superdex::robotics {

/* @brief A JSON value of any kind, kept as its compact text so this header needs no JSON library
 * (Unreal includes it without one). Reflection reads and writes it as the value itself. Empty text
 * is an absent value, which reflection writes as null and bot file writers leave out; an explicit
 * null is "null". */
struct BotJsonValue {
  DynamicString text;

#if MOCHI_LANGUAGE_CPP20
  bool operator==(BotJsonValue const& rhs) const = default;
#endif
};

/* @brief What a @ref BotOverrideEntry does at its path. */
enum class BotOverrideOp {
  Set, ///< Replace the value (a struct value sets only the members it lists).
  Insert, ///< Add an element to a keyed array that allows it.
  Remove, ///< Remove an element from a keyed array that allows it.
  Count ///< Number of enum values.
};

#if MOCHI_USE_REFLECTION
namespace details {
/* @brief The reflection type of @ref BotJsonValue. */
MOCHI_API SReflect::TypeInfo const& GetBotJsonValueTypeInfo();
} // namespace details
#endif // MOCHI_USE_REFLECTION

} // namespace superdex::robotics

#if MOCHI_USE_REFLECTION
template <>
struct SReflectTypeTraits<superdex::robotics::BotJsonValue> {
  static constexpr SReflect::CoreType coreType = SReflect::CoreType::CT_other;
  static SReflect::TypeInfo const& GetTypeInfo() {
    return superdex::robotics::details::GetBotJsonValueTypeInfo();
  }
};
#endif // MOCHI_USE_REFLECTION

MOCHI_ENUM_BEGIN(superdex::robotics::BotOverrideOp)
MOCHI_ENUM_ITEM(Set)
MOCHI_ENUM_ITEM(Insert)
MOCHI_ENUM_ITEM(Remove)
MOCHI_ENUM_COUNT(Count)
MOCHI_ENUM_END()

namespace superdex::robotics {

/**
 * @brief Reference space for computed link transforms.
 */
enum class LinkTransformSpace {
  ParentFromLink, ///< Transform from each link to its parent link.
  RootFromParent, ///< Transform from each link to the root link.
  Count ///< Number of enum values.
};

/**
 * @brief Used to explicitly enable or disable contact between links in a bot. By default, all bots
 * will spawn with contact disabled between links and their first ancestor with a physics body not
 * connected via a Hard joint. This structure can be used to either reenable contact on those
 * pairs, or disable contact between links that are not strictly child-parent. A bot with a skin
 * also spawns with contact disabled between the skin and the links the bot had when the skin was
 * added, and enabled with links attached later (e.g., the arm a skinned hand is attached to). To
 * override contact between the skin and a link, set @ref linkA or @ref linkB to @ref
 * BotPrefab::name, which refers to the skin. Overrides are applied on bot actors after spawn using
 * @ref Scene::EnableActorContactSymmetric.
 *
 * @see BotPrefab::contactOverrides, Scene::EnableActorContactSymmetric
 */
struct BotContactOverride {
  DynamicString
      linkA; // The first link or nested soft actor in the pair, or BotPrefab::name for the skin.
  DynamicString linkB; // The second link or nested soft actor, or BotPrefab::name for the skin.
  bool enable = false; // Should contact between the pair be enabled?

#if MOCHI_LANGUAGE_CPP20
  bool operator==(BotContactOverride const& rhs) const = default;
#endif

  MOCHI_STRUCT_BEGIN(superdex::robotics::BotContactOverride)
  MOCHI_ATTRIBUTE(ArrayKey("linkA", "linkB"));
  MOCHI_FIELD(linkA)
  MOCHI_FIELD(linkB)
  MOCHI_FIELD(enable)
  MOCHI_STRUCT_END()
};

/**
 * @brief Parameters describing a single joint in a bot.
 */
struct BotJointPrefab : mochi::prefab::ArticulatedJointPrefab {
  /* @brief Maximum effort magnitude that may be applied to actuate this joint
   * [N·m for revolute, N for prismatic]. Interpreted by regime: a negative value (default
   * @ref kEffortUnbounded) is unbounded; @c 0 is non-actuated (no effort can be applied, though the
   * joint still moves freely within its range under external forces); a positive value is a finite
   * limit. This is advisory metadata — it is not copied into the physics articulation, so the sim
   * enforces nothing on its own; controllers may read it (e.g. to clamp their output). */
  real effortLimit = kEffortUnbounded;

  /* @brief Advisory joint velocity magnitude limit [rad/s for revolute, m/s for prismatic]. */
  std::optional<real> velocityLimit;

  /* @brief Manufacturer-specified reflected rotor inertia upper bound [kg*m^2 or kg] used to check
   * 0 <= fitted inertia <= manufacturerArmature. */
  std::optional<real> manufacturerArmature;

#if MOCHI_LANGUAGE_CPP20
  bool operator==(BotJointPrefab const& rhs) const = default;
#endif

  MOCHI_STRUCT_BEGIN(superdex::robotics::BotJointPrefab)
  MOCHI_ATTRIBUTE(ArrayKey("name"));
  MOCHI_BASE_CLASS(mochi::prefab::ArticulatedJointPrefab)
  MOCHI_FIELD(effortLimit) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_FIELD(velocityLimit) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_FIELD(manufacturerArmature) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_STRUCT_END()
};

/**
 * @brief Parameters describing a single sensor in a bot.
 */
struct BotSensorPrefab {
  /* Registered sensor type (e.g., "SENSOR_CAMERA"). */
  DynamicString type;

  /* Human-readable, findable identifier for this sensor instance. */
  DynamicString name;

  /* Sensor graph inputs: `./sensor` (same link), `../link/sensor` (same bot) or a complete name. */
  DynamicArray<DynamicString> inputs;

  /* Sensor pose relative to the associated link's actor (aFromB convention: maps sensor-frame
   * coordinates into the link frame). Chain to world via SensorBase::GetWorldTransform. */
  TransformRT parentFromSensor;

  /* Sensor parameters: a path to a .superdex_sensor JSON file or inline JSON. Empty uses
   * defaults. */
  DynamicString params;

  // --- LEGACY (remove once all .superdex_bot assets use `type`/`params`) ---
  // Older assets named these fields `typeName`/`paramsFile`. These capture the old keys on load;
  // ApplyLegacyBotSensorFields folds them into type/params and clears them (so re-saves omit them).
  // TODO(superdex): delete these fields, the MOCHI_FIELD_NAME lines, and
  // ApplyLegacyBotSensorFields.
  /* @brief Legacy key captured on load: older assets named this field @c typeName. Folded into
   * @c type by @ref ApplyLegacyBotSensorFields and cleared (so re-saves omit it). */
  DynamicString _legacyTypeName;
  /* @brief Legacy key captured on load: older assets named this field @c paramsFile. Folded into
   * @c params by @ref ApplyLegacyBotSensorFields and cleared (so re-saves omit it). */
  DynamicString _legacyParamsFile;

#if MOCHI_LANGUAGE_CPP20
  bool operator==(BotSensorPrefab const& rhs) const = default;
#endif

  MOCHI_STRUCT_BEGIN(superdex::robotics::BotSensorPrefab)
  MOCHI_ATTRIBUTE(ArrayKey("name"));
  MOCHI_FIELD(type)
  MOCHI_FIELD(name)
  MOCHI_FIELD(inputs) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_FIELD(parentFromSensor) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_FIELD(params)
  MOCHI_ATTRIBUTE(JsonString) MOCHI_ATTRIBUTE(NoSerializeDefaults) MOCHI_ATTRIBUTE(FilePath(true));
  MOCHI_FIELD_NAME(_legacyTypeName, "typeName")
  MOCHI_ATTRIBUTE(NoSerializeDefaults) MOCHI_ATTRIBUTE(NotOverridable);
  MOCHI_FIELD_NAME(_legacyParamsFile, "paramsFile")
  MOCHI_ATTRIBUTE(NoSerializeDefaults) MOCHI_ATTRIBUTE(FilePath) MOCHI_ATTRIBUTE(NotOverridable);
  MOCHI_STRUCT_END()
};

/**
 * @brief Parameters describing a single actuator in a bot.
 */
struct BotActuatorPrefab {
  /* Registered actuator type. */
  DynamicString type;

  /* Human-readable, findable identifier for this actuator instance. */
  DynamicString name;

  /* Actuator parameters: a path to a params JSON file or inline JSON. Empty uses defaults. */
  DynamicString params;

#if MOCHI_LANGUAGE_CPP20
  bool operator==(BotActuatorPrefab const& rhs) const = default;
#endif

  MOCHI_STRUCT_BEGIN(superdex::robotics::BotActuatorPrefab)
  MOCHI_ATTRIBUTE(ArrayKey("name"));
  MOCHI_FIELD(type)
  MOCHI_FIELD(name)
  MOCHI_FIELD(params)
  MOCHI_ATTRIBUTE(JsonString) MOCHI_ATTRIBUTE(NoSerializeDefaults) MOCHI_ATTRIBUTE(FilePath(true));
  MOCHI_STRUCT_END()
};

/**
 * @brief Parameters describing a single link (body) in a bot.
 */
struct BotLinkPrefab : mochi::prefab::ArticulatedLinkPrefab {
  /* Sensors attached to this link. Optional; may be empty. */
  DynamicArray<BotSensorPrefab> sensors;
  /* Actuators attached to this link. Optional; may be empty. */
  DynamicArray<BotActuatorPrefab> actuators;
  /// [Internal] Link index wrt owning bot; computed at runtime by @ref RebuildBotData; DO NOT
  /// TOUCH!
  int _index = 0;

  /// [Internal] Child link indices wrt owning bot; computed at runtime by @ref RebuildBotData; DO
  /// NOT TOUCH!
  DynamicArray<int> _childrenIndices;

  /// [Internal] Transform to parent link; computed at runtime by @ref RebuildBotData; DO NOT TOUCH!
  TransformRT _parentFromLink;

  /// [Internal] Transform to bot root; computed at runtime by @ref RebuildBotData; DO NOT TOUCH!
  TransformRT _rootFromLink;

#if MOCHI_LANGUAGE_CPP20
  bool operator==(BotLinkPrefab const& rhs) const = default;
#endif

  MOCHI_STRUCT_BEGIN(superdex::robotics::BotLinkPrefab)
  MOCHI_ATTRIBUTE(ArrayKey("name"));
  MOCHI_BASE_CLASS(mochi::prefab::ArticulatedLinkPrefab)
  MOCHI_FIELD(sensors) MOCHI_ATTRIBUTE(NoSerializeDefaults) MOCHI_ATTRIBUTE(OverrideInsertable);
  MOCHI_FIELD(actuators) MOCHI_ATTRIBUTE(NoSerializeDefaults) MOCHI_ATTRIBUTE(OverrideInsertable);
  MOCHI_STRUCT_END()
};

/**
 * @brief Common parameters for bot transmissions (linear transmissions and spatial tendons).
 *
 * @details Holds fields shared by transmission-like actuators that couple joint DOFs
 * via a displacement-control actuator. Provides the display name and inherits actuator tuning
 * parameters from @ref mochi::experimental::DisplacementControlActuatorParams.
 */
struct BotTransmissionPrefab : mochi::experimental::DisplacementControlActuatorParams {
  /* @brief Human-readable label (used by the editor UI; not consumed by the runtime API). */
  DynamicString name;

#if MOCHI_LANGUAGE_CPP20
  bool operator==(BotTransmissionPrefab const& rhs) const = default;
#endif

  MOCHI_STRUCT_BEGIN(superdex::robotics::BotTransmissionPrefab)
  MOCHI_BASE_CLASS(mochi::experimental::DisplacementControlActuatorParams)
  MOCHI_FIELD(name)
  MOCHI_STRUCT_END()
};

/**
 * @brief Parameters describing a single linear transmission attached to a bot.
 *
 * @details Mirrors @ref mochi::experimental::LinearTransmissionParams with an added
 * display @ref name field and SReflect markup so it can live inside @ref BotPrefab
 * and round-trip through the bot's JSON serialization. The three joint arrays
 * (@ref jointIndices, @ref jointCoefficients, @ref jointAxisDisps)
 * must always be the same length, with one entry
 * per joint the transmission traverses. The remaining fields are inherited from
 * @ref BotTransmissionPrefab which inherits
 * @ref mochi::experimental::DisplacementControlActuatorParams so that one
 * displacement-control actuator can be configured alongside each transmission.
 */
struct BotLinearTransmissionPrefab : BotTransmissionPrefab {
  /* @brief Indices into @ref BotPrefab::joints identifying which joints the
   * transmission traverses. */
  DynamicArray<int> jointIndices;

  /* @brief Transmission Jacobian entry at each joint [m / joint-DoF units for a
   * tendon, dimensionless for a gearbox]. Sign encodes direction: positive if
   * the transmission displacement increases with the joint DoF, negative if it
   * decreases. */
  DynamicArray<real> jointCoefficients;

  /* @brief Displacement along the joint axis [m] for the transmission attachment
   * point at each joint. This allows the transmission to be offset from the joint
   * origin along the axis. */
  DynamicArray<real> jointAxisDisps;

#if MOCHI_LANGUAGE_CPP20
  bool operator==(BotLinearTransmissionPrefab const& rhs) const = default;
#endif

  MOCHI_STRUCT_BEGIN(superdex::robotics::BotLinearTransmissionPrefab)
  MOCHI_ATTRIBUTE(ArrayKey("name"));
  MOCHI_BASE_CLASS(superdex::robotics::BotTransmissionPrefab)
  MOCHI_FIELD(jointIndices) MOCHI_ATTRIBUTE(IndexRef("joints"));
  MOCHI_FIELD(jointCoefficients)
  MOCHI_FIELD(jointAxisDisps)
  MOCHI_STRUCT_END()
};

/**
 * @brief Parameters describing a single spatial tendon attached to a bot.
 *
 * @details Mirrors @ref mochi::experimental::SpatialTendonParams with an added
 * display @ref name field and SReflect markup so it can live inside @ref BotPrefab
 * and round-trip through the bot's JSON serialization. The ordered
 * @ref routingElements list defines waypoint and linear-joint elements traversed by the
 * tendon. The remaining fields are inherited from @ref BotTransmissionPrefab which inherits
 * @ref mochi::experimental::DisplacementControlActuatorParams so that one
 * displacement-control actuator can be configured alongside each tendon.
 */
struct BotSpatialTendonPrefab : BotTransmissionPrefab {
  /* @brief Ordered routing elements defining the tendon path. Must contain at least
   * one element, and every waypoint must be adjacent to another waypoint. */
  DynamicArray<RoutingElement> routingElements;

#if MOCHI_LANGUAGE_CPP20
  bool operator==(BotSpatialTendonPrefab const& rhs) const = default;
#endif

  MOCHI_STRUCT_BEGIN(superdex::robotics::BotSpatialTendonPrefab)
  MOCHI_ATTRIBUTE(ArrayKey("name"));
  MOCHI_BASE_CLASS(superdex::robotics::BotTransmissionPrefab)
  MOCHI_FIELD(routingElements)
  MOCHI_STRUCT_END()
};

/**
 * @brief Complete parameter set for a bot.
 */
struct BotPrefab {
  /// Bot name.
  DynamicString name;

  /// Joint parameters for each joint in the articulation.
  DynamicArray<BotJointPrefab> joints;

  /// Link parameters for each link in the articulation.
  DynamicArray<BotLinkPrefab> links;

  /// Transform from the root link to the world frame.
  TransformRT worldFromRoot;

  /// [Experimental] Uniform scale applied when the bot is instantiated. Meant for sizing human
  /// hand bots to a tracked hand (XR teleoperation), not for robots.
  /// @details The asset stays in nominal units; @ref CreateBot builds an actor whose geometry,
  /// shapes, skin, sensor offsets, prismatic limits and default pose are scaled by it. Masses scale
  /// by scale^3 and rotational inertias by scale^5. Joint friction, joint inertia, joint limit
  /// stiffness/damping and cycle stiffness are scaled for dynamic similarity, so the scaled bot
  /// responds like the nominal one on the same time scale. Rotational limits are unchanged. Contact
  /// parameters are not scaled.
  /// Units: spawn poses and controller gains are nominal. Prefab-space utilities such as
  /// @ref ComputeLinkTransformsFromPose stay nominal, while @ref GetEffortLimitsPerDof and anything
  /// read from or sent to the live actor, such as pose-controller targets, are in scaled units.
  /// @note Must be positive and finite. Values other than 1 are rejected for bots with linear
  /// transmissions or spatial tendons, and for bots composed with mods.
  real scale = 1;

  /// Default pose (array of joint DOF angles/translations) used when spawning the bot.
  DynamicArray<real> defaultPose;

  /// Linear transmissions that couple multiple joint DOFs via per-joint coefficients. Each entry
  /// produces one @ref mochi::experimental::LinearTransmissionParams at instantiation time.
  DynamicArray<BotLinearTransmissionPrefab> linearTransmissions;

  /// Spatial tendons routed through waypoint and linear-joint elements. Each entry
  /// produces one @ref mochi::experimental::SpatialTendonParams at instantiation time.
  DynamicArray<BotSpatialTendonPrefab> spatialTendons;

  /// Contact overrides between pairs of links, or between the skin and a link.
  DynamicArray<BotContactOverride> contactOverrides;

  /// Cycle-closing joints for closed-loop mechanisms (e.g. four-bar linkages, parallel grippers).
  /// Each entry becomes one @ref mochi::ArticulatedActorParams::cycles entry at instantiation time.
  /// Link references (@ref mochi::ArticulatedCycleJointParams::parentLink /
  /// @ref mochi::ArticulatedCycleJointParams::childLink) are int indices into @ref links.
  DynamicArray<ArticulatedCycleJointParams> cycles;

  /// Optional deformable skin skinned over the articulation's links, acting as a contact collidee.
  /// When present, produces the @ref mochi::ArticulatedActorParams::skin at instantiation time.
  std::optional<mochi::prefab::ArticulatedSkinPrefab> skin;

  /// Nested soft actors, each moving with its link or its shape's skinning, and named, with a
  /// uniform scale and neither nodeDisplacements nor flowFile. When present, the bot is
  /// instantiated as a soft-skinned actor.
  DynamicArray<mochi::prefab::NestedSoftActorPrefab> nestedSoftActors;

  // [Internal] The number of DOFs; computed at runtime by RebuildBotData; DO NOT TOUCH!
  int _numDofs = 0;

  // [Internal] Joint indices that are DOFS; computed at runtime by RebuildBotData; DO NOT TOUCH!
  DynamicArray<int> _dofIndices;

  // [Internal] Unclamped defaultPose snapshot saved by RebuildBotData (paired with
  // _postClampDefaultPose so repeated RebuildBotData calls preserve the original pre-clamp value
  // until defaultPose is explicitly mutated). Used by ComputePhysicsBotHash so derived limit-clamp
  // values hash identically across float32 and double builds without collapsing distinct poses.
  DynamicArray<real> _preClampDefaultPose;
  DynamicArray<real> _postClampDefaultPose;

  // [Internal] Non-reflected producer-side spawnability proof stamped by ComposeBot when
  // unresolved abstract paths remain after composition (because ComposeBot clears `abstract` on
  // the flattened output). Travels with the composed BotPrefab across in-memory lookups.
  bool _hasUnresolvedAbstractPaths = false;

  // [Internal] For a bot with a skin, the composed link name each skin bone index binds to
  // (_skinBoneLinks[b] = link name for skin bone b). Empty means identity (bone b -> link b). Set
  // by ApplyMod when a skin (or skinned sub-bot) is attached so the skin's baked bone indices can
  // be remapped onto the reordered composed skeleton at instantiation time. Unlike
  // _numDofs/_dofIndices this is NOT recomputed by RebuildBotData -- it captures composition
  // history that cannot be reconstructed from a flattened bot, so it is serialized to survive a
  // save/load round-trip (e.g. a flattened combo exported to a new .superdex_bot, or the UE
  // importer's stored BotPrefab JSON). Empty for a base/standalone bot (NoSerializeDefaults omits
  // it). Populated by ApplyMod only; DO NOT set by hand.
  DynamicArray<DynamicString> _skinBoneLinks;

  // [Internal] For each of @ref nestedSoftActors without a link, the composed link name each of its
  // shape's skinning bones binds to, like _skinBoneLinks: empty for a bone that skins no node, and
  // an empty list for identity. Set when the nested soft actor is added (for the base, before mods)
  // or before links are removed, prefixed by AttachBot, and remapped by name at instantiation. DO
  // NOT set by hand.
  DynamicArray<DynamicArray<DynamicString>> _nestedSoftBoneLinks;

  /// Which of the bot's own link pairs collide before @ref contactOverrides: Mochi's rule or
  /// MuJoCo's (see @ref SelfContactFilter); unset spawns Mochi's. A combo has one rule: its base's,
  /// else the one an attached bot names; a base and an attached bot that name different rules
  /// refuse the combo.
  std::optional<SelfContactFilter> selfContactFilter;

  /* Path patterns (in Override glob syntax) that must be overridden before simulation/Lab spawn.
   * Empty means concrete. Studio opens, displays and edits any bot regardless of abstract paths;
   * spawn refusal is enforced only at Lab/runtime entry points. */
  DynamicArray<DynamicString> abstract;

  /* Optional path to a controller collision geometry file (`golden_collision/1`, FilePath). */
  DynamicString controllerCollision;

  MOCHI_STRUCT_BEGIN(superdex::robotics::BotPrefab)
  MOCHI_FIELD(name) MOCHI_ATTRIBUTE(NotOverridable);
  MOCHI_FIELD(joints) MOCHI_ATTRIBUTE(NoSerializeDefaults) MOCHI_ATTRIBUTE(OverrideMembersOnly);
  MOCHI_FIELD(links) MOCHI_ATTRIBUTE(NoSerializeDefaults) MOCHI_ATTRIBUTE(OverrideMembersOnly);
  MOCHI_FIELD(worldFromRoot) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_FIELD(scale) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_FIELD(defaultPose) MOCHI_ATTRIBUTE(NoSerializeDefaults) MOCHI_ATTRIBUTE(OverridePerJoint);
  MOCHI_FIELD(linearTransmissions)
  MOCHI_ATTRIBUTE(NoSerializeDefaults) MOCHI_ATTRIBUTE(OverrideInsertable);
  MOCHI_FIELD(spatialTendons)
  MOCHI_ATTRIBUTE(NoSerializeDefaults) MOCHI_ATTRIBUTE(OverrideInsertable);
  MOCHI_FIELD(contactOverrides)
  MOCHI_ATTRIBUTE(NoSerializeDefaults(/*recursive*/ false)) MOCHI_ATTRIBUTE(OverridePairKeyed);
  MOCHI_FIELD(cycles) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_FIELD(skin) MOCHI_ATTRIBUTE(NoSerializeDefaults) MOCHI_ATTRIBUTE(OverrideMembersOnly);
  MOCHI_FIELD(nestedSoftActors)
  MOCHI_ATTRIBUTE(NoSerializeDefaults) MOCHI_ATTRIBUTE(OverrideMembersOnly);
  MOCHI_FIELD_NAME(_skinBoneLinks, "skinBoneLinks")
  MOCHI_ATTRIBUTE(NoSerializeDefaults) MOCHI_ATTRIBUTE(NotOverridable);
  MOCHI_FIELD_NAME(_nestedSoftBoneLinks, "nestedSoftBoneLinks")
  MOCHI_ATTRIBUTE(NoSerializeDefaults) MOCHI_ATTRIBUTE(NotOverridable);
  MOCHI_FIELD(selfContactFilter) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_FIELD(abstract) MOCHI_ATTRIBUTE(NoSerializeDefaults) MOCHI_ATTRIBUTE(NotOverridable);
  MOCHI_FIELD(controllerCollision) MOCHI_ATTRIBUTE(NoSerializeDefaults) MOCHI_ATTRIBUTE(FilePath);
  MOCHI_STRUCT_END()
};

/**
 * @brief Base class for bot modifications.
 */
struct BotModBase {
  /// Name or description of the bot modification.
  DynamicString name;
  /// Whether to enable the modification or not.
  bool enabled = true;

#if MOCHI_LANGUAGE_CPP20
  bool operator==(BotModBase const& rhs) const = default;
#endif

  MOCHI_STRUCT_BEGIN(superdex::robotics::BotModBase)
  MOCHI_FIELD(name)
  MOCHI_FIELD(enabled)
  MOCHI_STRUCT_END()
};

/**
 * @brief Modification that attaches an external bot file to a parent link.
 */
struct AttachBot : BotModBase {
  /// Name of the parent link to attach to.
  DynamicString parentLinkName;

  /// Joint connecting the parent link to the attached bot's root.
  BotJointPrefab joint;

  /// Optional name prefix applied to the attached bot's links and joints.
  DynamicString prefix;

  /// File path to the .superdex_bot file to attach.
  DynamicString path;

  /* @brief Also attach the bot's linear transmissions, with their joint indices moved to the
   * attached joints. Off by default: without it the attached bot's linear transmissions are
   * dropped. Spatial tendons are dropped either way. */
  bool attachLinearTransmissions = false;

#if MOCHI_LANGUAGE_CPP20
  bool operator==(AttachBot const& rhs) const = default;
#endif

  MOCHI_STRUCT_BEGIN(superdex::robotics::AttachBot)
  MOCHI_BASE_CLASS(superdex::robotics::BotModBase)
  MOCHI_FIELD(parentLinkName)
  MOCHI_FIELD(joint) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_FIELD(prefix) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_FIELD(path) MOCHI_ATTRIBUTE(FilePath);
  MOCHI_FIELD(attachLinearTransmissions) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_STRUCT_END()
};

/**
 * @brief Modification that attaches a single link to a parent link.
 */
struct AttachLink : BotModBase {
  /// Name of the parent link to attach to.
  DynamicString parentLinkName;

  /// Joint connecting the parent link to the new link.
  BotJointPrefab joint;

  /// Parameters for the new link to attach.
  BotLinkPrefab link;

#if MOCHI_LANGUAGE_CPP20
  bool operator==(AttachLink const& rhs) const = default;
#endif

  MOCHI_STRUCT_BEGIN(superdex::robotics::AttachLink)
  MOCHI_BASE_CLASS(superdex::robotics::BotModBase)
  MOCHI_FIELD(parentLinkName)
  MOCHI_FIELD(joint) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_FIELD(link) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_STRUCT_END()
};

/**
 * @brief Modification that replaces a link and its descendants with a new link, preserving the
 * joint.
 */
struct ReplaceLink : BotModBase {
  /// Name of the link to replace.
  DynamicString linkToReplace;

  /// New link parameters.
  BotLinkPrefab link;

#if MOCHI_LANGUAGE_CPP20
  bool operator==(ReplaceLink const& rhs) const = default;
#endif

  MOCHI_STRUCT_BEGIN(superdex::robotics::ReplaceLink)
  MOCHI_BASE_CLASS(superdex::robotics::BotModBase)
  MOCHI_FIELD(linkToReplace)
  MOCHI_FIELD(link) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_STRUCT_END()
};

/**
 * @brief Modification that replaces a link and its descendants with an external bot, preserving the
 * joint.
 */
struct ReplaceLinkWithBot : BotModBase {
  /// Name of the link to replace.
  DynamicString linkToReplace;

  /// Name prefix applied to the replacement bot's links and joints.
  DynamicString prefix;

  /// File path to the .superdex_bot file used as the replacement.
  DynamicString path;

#if MOCHI_LANGUAGE_CPP20
  bool operator==(ReplaceLinkWithBot const& rhs) const = default;
#endif

  MOCHI_STRUCT_BEGIN(superdex::robotics::ReplaceLinkWithBot)
  MOCHI_BASE_CLASS(superdex::robotics::BotModBase)
  MOCHI_FIELD(linkToReplace)
  MOCHI_FIELD(prefix) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_FIELD(path) MOCHI_ATTRIBUTE(FilePath);
  MOCHI_STRUCT_END()
};

/**
 * @brief Modification that attaches a deformable skin to the bot.
 */
struct AttachSkin : BotModBase {
  /// The skin skinned over the bot's links (shape .mochi.h5 + render .glb).
  mochi::prefab::ArticulatedSkinPrefab skin;

#if MOCHI_LANGUAGE_CPP20
  bool operator==(AttachSkin const& rhs) const = default;
#endif

  MOCHI_STRUCT_BEGIN(superdex::robotics::AttachSkin)
  MOCHI_BASE_CLASS(superdex::robotics::BotModBase)
  MOCHI_FIELD(skin)
  MOCHI_STRUCT_END()
};

/**
 * @brief Modification that adds a nested soft actor, attached to existing links.
 */
struct AttachNestedSoftActor : BotModBase {
  /// The nested soft actor, posed in the frame of its link, or of the bot's articulation root
  /// without one.
  mochi::prefab::NestedSoftActorPrefab nestedSoftActor;

#if MOCHI_LANGUAGE_CPP20
  bool operator==(AttachNestedSoftActor const& rhs) const = default;
#endif

  MOCHI_STRUCT_BEGIN(superdex::robotics::AttachNestedSoftActor)
  MOCHI_BASE_CLASS(superdex::robotics::BotModBase)
  MOCHI_FIELD(nestedSoftActor) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_STRUCT_END()
};

/* @brief Provenance metadata attached to an @ref Override block produced by system identification.
 * When present on an Override, @ref method and @ref baseHash are required, @ref baseHash must match
 * @ref ComputePhysicsBotHash of the composed base bot, and every targeted field must write at least
 * one leaf at or under an unsatisfied abstract path declared by the base. */
struct BotFitProvenance {
  DynamicString baseHash;
  DynamicString method;
  DynamicString dataset;
  DynamicString fitDate;
  DynamicString fittedBy;
  DynamicString simulatorVersion;

#if MOCHI_LANGUAGE_CPP20
  bool operator==(BotFitProvenance const& rhs) const = default;
#endif

  MOCHI_STRUCT_BEGIN(superdex::robotics::BotFitProvenance)
  MOCHI_FIELD(baseHash) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_FIELD(method) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_FIELD(dataset) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_FIELD(fitDate) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_FIELD(fittedBy) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_FIELD(simulatorVersion) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_STRUCT_END()
};

/* @brief One edit of an @ref Override: a property path and what to do there. */
struct BotOverrideEntry {
  /* @brief Path of the property by JSON field names and element keys, e.g. `links/palm/mass`.
   * An unquoted key may be a glob of `*`, `?` and `{a,b}`. */
  DynamicString at;
  /* @brief The value to set or the element to insert; unused by @ref BotOverrideOp::Remove. */
  BotJsonValue value;
  BotOverrideOp op = BotOverrideOp::Set;
  bool enabled = true;
  DynamicString note;
  /* @brief The inherited value when the entry was written. Kept, not acted on. */
  BotJsonValue was;
  /* @brief A bot file that, while this file's bot is composed, loads @ref with instead wherever
   * the recipe references it (a base, an AttachBot or ReplaceLinkWithBot path, at any depth). Such
   * an entry has no @ref at, @ref value, @ref op or @ref was. */
  DynamicString replace;
  /* @brief The file loaded instead of @ref replace; a descendant of it through `base`. */
  DynamicString with;
  /* @brief Optional attachment scope (matching AttachBot / ReplaceLinkWithBot `name` or `prefix`)
   * restricting a `replace`/`with` entry to that specific attachment subtree. Empty = file-wide. */
  DynamicString scope;

#if MOCHI_LANGUAGE_CPP20
  bool operator==(BotOverrideEntry const& rhs) const = default;
#endif

  MOCHI_STRUCT_BEGIN(superdex::robotics::BotOverrideEntry)
  MOCHI_FIELD(at) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_FIELD(value)
  MOCHI_FIELD(op) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_FIELD(enabled) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_FIELD(note) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_FIELD(was)
  MOCHI_FIELD(replace) MOCHI_ATTRIBUTE(NoSerializeDefaults) MOCHI_ATTRIBUTE(FilePath);
  MOCHI_FIELD(with) MOCHI_ATTRIBUTE(NoSerializeDefaults) MOCHI_ATTRIBUTE(FilePath);
  MOCHI_FIELD(scope) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_STRUCT_END()
};

/* @brief Modification that overrides properties of the composed bot by path (see
 * @ref ApplyBotOverrides). At most one per mod bot, and it must be the last modification. */
struct Override : BotModBase {
  /* @brief The edits; their order does not matter. */
  DynamicArray<BotOverrideEntry> entries;
  /* @brief Optional system-identification provenance; when set, every entry must target a path at
   * or under an unsatisfied abstract path of the base, and @ref baseHash is checked against
   * @ref ComputePhysicsBotHash. */
  std::optional<BotFitProvenance> fit = std::nullopt;

#if MOCHI_LANGUAGE_CPP20
  bool operator==(Override const& rhs) const = default;
#endif

  MOCHI_STRUCT_BEGIN(superdex::robotics::Override)
  MOCHI_BASE_CLASS(superdex::robotics::BotModBase)
  MOCHI_FIELD(entries)
  MOCHI_FIELD(fit) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_STRUCT_END()
};

/* @brief Modification that removes a link, its descendants and their joints. Contact pairs and
 * skin link lists that name them lose those entries; cycles, linear transmissions and spatial
 * tendons that use them are dropped with a warning. */
struct RemoveLink : BotModBase {
  /* @brief The link to remove: not the root, and not a link the skin is bound to. */
  DynamicString link;

#if MOCHI_LANGUAGE_CPP20
  bool operator==(RemoveLink const& rhs) const = default;
#endif

  MOCHI_STRUCT_BEGIN(superdex::robotics::RemoveLink)
  MOCHI_BASE_CLASS(superdex::robotics::BotModBase)
  MOCHI_FIELD(link)
  MOCHI_STRUCT_END()
};

/* @brief One rename of a @ref RenameLinks. */
struct BotRename {
  /* @brief A link or joint name, or both when a link and a joint share it. */
  DynamicString from;
  /* @brief The new name: not empty, and no link's, joint's or the skin's name before the mod. */
  DynamicString to;

#if MOCHI_LANGUAGE_CPP20
  bool operator==(BotRename const& rhs) const = default;
#endif

  MOCHI_STRUCT_BEGIN(superdex::robotics::BotRename)
  MOCHI_FIELD(from)
  MOCHI_FIELD(to)
  MOCHI_STRUCT_END()
};

/* @brief Modification that renames links and joints, and every reference to the links: contact
 * pairs, skin link lists and bone bindings, and sensor inputs. */
struct RenameLinks : BotModBase {
  /* @brief The renames, applied together: no name is renamed twice or swapped. */
  DynamicArray<BotRename> renames;

#if MOCHI_LANGUAGE_CPP20
  bool operator==(RenameLinks const& rhs) const = default;
#endif

  MOCHI_STRUCT_BEGIN(superdex::robotics::RenameLinks)
  MOCHI_BASE_CLASS(superdex::robotics::BotModBase)
  MOCHI_FIELD(renames)
  MOCHI_STRUCT_END()
};

/**
 * @brief A bot modification action.
 */
using BotMod = std::variant<
    AttachBot,
    AttachLink,
    ReplaceLink,
    ReplaceLinkWithBot,
    AttachSkin,
    AttachNestedSoftActor,
    Override,
    RemoveLink,
    RenameLinks>;

/**
 * @brief An override of a link's flags on a composed bot, e.g. to let a skin mod collide and render
 * in place of links the bot inherits.
 */
struct BotLinkOverride {
  DynamicString link; /* Name of the link or nested soft actor in the composed bot. */
  std::optional<bool> isColliding; /* If set, the item's isColliding. */
  std::optional<bool> isRendered; /* If set, the link's ArticulatedLinkPrefab::isRendered. */

#if MOCHI_LANGUAGE_CPP20
  bool operator==(BotLinkOverride const& rhs) const = default;
#endif

  MOCHI_STRUCT_BEGIN(superdex::robotics::BotLinkOverride)
  MOCHI_ATTRIBUTE(ArrayKey("link"));
  MOCHI_FIELD(link)
  MOCHI_FIELD(isColliding)
  MOCHI_FIELD(isRendered)
  MOCHI_STRUCT_END()
};

/**
 * @brief Recipe for building a @ref BotPrefab by modifying a base bot.
 */
struct ModBotPrefab {
  /// Name for the resulting bot.
  DynamicString name;

  /// File path to the base .superdex_bot file.
  DynamicString base;

  /// Ordered list of modifications to apply to the base bot.
  DynamicArray<BotMod> modifications;

  /// Contact-filter overrides applied on top of the composed bot, after all modifications. Lets a
  /// mod bot opt specific link/skin pairs in or out even though its composed BotPrefab (and its
  /// contactOverrides) is regenerated on every build.
  DynamicArray<BotContactOverride> contactOverrides;

  /* Overrides of link flags applied on top of the composed bot, after all modifications. */
  DynamicArray<BotLinkOverride> linkOverrides;
  /* Path patterns (in Override glob syntax) that must be overridden before simulation/Lab spawn.
   * Empty means concrete. */
  DynamicArray<DynamicString> abstract;

  /* Optional path to a controller collision geometry file (`golden_collision/1`, FilePath). */
  DynamicString controllerCollision;

#if MOCHI_LANGUAGE_CPP20
  bool operator==(ModBotPrefab const& rhs) const = default;
#endif

  MOCHI_STRUCT_BEGIN(superdex::robotics::ModBotPrefab)
  MOCHI_FIELD(name)
  MOCHI_FIELD(base) MOCHI_ATTRIBUTE(FilePath);
  MOCHI_FIELD(modifications) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_FIELD(contactOverrides) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_FIELD(linkOverrides) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_FIELD(abstract) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_FIELD(controllerCollision) MOCHI_ATTRIBUTE(NoSerializeDefaults) MOCHI_ATTRIBUTE(FilePath);
  MOCHI_STRUCT_END()
};

/**
 * @brief Runtime interface to a bot instance in a @ref Scene.
 *
 * @details A @ref Bot wraps a single articulated @ref Actor with the controllers, sensors, and
 * actuators created for it. Bots are created via @ref CreateBot and destroyed via @ref DestroyBot.
 * The @ref RoboticsContext owns the bot memory allocated and deallocated by these functions,
 * respectively. The raw @ref Bot* returned by @ref CreateBot remains valid until @ref DestroyBot
 * is called or the @ref RoboticsContext is destroyed.
 *
 * @note Not thread-safe -- like the underlying @ref Scene, a @ref Bot must only be accessed
 * from the thread that owns its scene (usually in an async callback if using async scenes.)
 */
class MOCHI_API Bot {
 public:
  /** @brief Handle identifying this bot in its owning @ref RoboticsContext.
   * @return Handle identifying this bot. */
  [[nodiscard]] virtual BotHandle GetHandle() const = 0;

  /** @brief The Mochi @ref Context that owns this bot's scene.
   * @return Mochi context that owns this bot's scene. */
  [[nodiscard]] virtual Context* GetMochiContext() = 0;
  /** @copydoc GetMochiContext */
  [[nodiscard]] virtual Context const* GetMochiContext() const = 0;

  /** @brief The @ref RoboticsContext that owns this bot.
   * @return Robotics context that owns this bot. */
  [[nodiscard]] virtual RoboticsContext* GetBotContext() = 0;
  /** @copydoc GetBotContext */
  [[nodiscard]] virtual RoboticsContext const* GetBotContext() const = 0;

  /** @brief The @ref Scene in which this bot was created.
   * @return Owning scene, or nullptr if it no longer exists. */
  [[nodiscard]] virtual Scene* GetScene() = 0;
  /** @copydoc GetScene */
  [[nodiscard]] virtual Scene const* GetScene() const = 0;

  /** @brief Bot name (forwarded from @ref BotPrefab::name).
   * @return Null-terminated bot name. */
  [[nodiscard]] virtual char const* GetName() const = 0;

  /** @brief The @ref BotPrefab from which this bot was created.
   * @return Prefab used to create this bot. */
  [[nodiscard]] virtual BotPrefab const& GetBotPrefab() const = 0;

  /** @brief The underlying articulated @ref Actor that backs this bot in the scene.
   * @return Underlying articulated actor, or nullptr if it no longer exists. */
  [[nodiscard]] virtual Actor* GetArticulatedActor() const = 0;

  /**
   * @brief Create a controller of the given type and attach it to this bot.
   *
   * @param[in] typeName Registered controller type (e.g., @c "BASIC_OSC_PD", @c "BASIC_JSC_PD").
   * @param[in] name Instance name for the controller, used by @ref FindControllersByName. Names
   * need not be unique.
   * @param[in,out] error Error status. Check @ref Error::IsOK for success.
   * @return Pointer to the new controller, or nullptr on error.
   */
  [[nodiscard]] virtual ControllerBase*
  CreateController(std::string_view typeName, std::string_view name, superdex::Error& error) = 0;

  /**
   * @brief Get the handles of every controller this bot owns.
   *
   * @details Covers controllers created through @ref CreateController and those created on one of
   * this bot's actors with @ref RoboticsContext::CreateController — the owning bot is inferred from
   * the actor (see @ref RoboticsContext::GetBotContainingActor), so how a controller was created
   * makes no difference to whether it appears here. Mirrors @ref GetSensorHandles
   * "GetSensorHandles": the same set the bot-scoped finders draw from, and the same set
   * @ref DestroyBot tears down. Resolve each handle with @ref RoboticsContext::GetController.
   *
   * @return A snapshot of the bot's controller handles, in creation order.
   */
  [[nodiscard]] virtual DynamicArray<ControllerHandle> GetControllerHandles() const = 0;

  /**
   * @brief Resolve a controller handle to its underlying @ref ControllerBase.
   *
   * @details Unlike @ref RoboticsContext::GetController, which resolves any handle in the context,
   * this checks the controller belongs to this bot first — so a handle from another bot, or from a
   * standalone actor, is reported as an error rather than silently resolved.
   *
   * @param[in] controllerHandle Handle returned by @ref GetControllerHandles.
   * @param[in,out] error Error status. Set if the handle is invalid or does not belong to this bot.
   * @return Pointer to the controller, or nullptr on error.
   */
  [[nodiscard]] virtual ControllerBase* GetController(
      ControllerHandle controllerHandle,
      superdex::Error& error) const = 0;

  /**
   * @brief Create a sensor of the given type on one of this bot's links.
   *
   * @details The bot-level counterpart to declaring a @ref BotSensorPrefab in the @ref BotPrefab,
   * for sensors that are only known at runtime. The sensor joins @ref GetSensorHandles and is
   * destroyed with the bot, exactly like an auto-instantiated one.
   *
   * @param[in] typeName Registered sensor type (e.g. @c "SENSOR_CAMERA").
   * @param[in] linkName Name of the link (from @ref BotPrefab::links) to attach the sensor to.
   * @param[in] name Instance name, used by @ref FindSensorsByName. Names need not be unique.
   * @param[in] paramArgs Optional params file path or inline JSON; empty uses defaults.
   * @param[in,out] error Error status. Check @ref Error::IsOK for success.
   * @return Pointer to the new sensor, or nullptr on error.
   */
  [[nodiscard]] virtual SensorBase* CreateSensor(
      std::string_view typeName,
      std::string_view linkName,
      std::string_view name,
      std::string_view paramArgs,
      superdex::Error& error) = 0;

  /**
   * @brief Get the handles of every sensor this bot owns.
   *
   * @details Covers sensors declared per link in the @ref BotPrefab via @ref BotSensorPrefab and
   * instantiated by @ref CreateBot, those added afterwards via @ref CreateSensor, and those
   * created straight off one of this bot's actors with @ref RoboticsContext::CreateSensor — the
   * owning bot is inferred from the actor (see @ref RoboticsContext::GetBotContainingActor), so
   * how a sensor was created makes no difference to whether it appears here. This is the same set
   * the bot-scoped finders draw from, and the same set @ref DestroyBot tears down. Use
   * @ref RoboticsContext::GetSensor on each handle to obtain the underlying @ref SensorBase
   * pointer.
   *
   * @return A snapshot of the bot's sensor handles in creation order: the @ref BotPrefab::links
   * entries first (by link, then by per-link sensor index), followed by any later additions.
   */
  [[nodiscard]] virtual DynamicArray<SensorHandle> GetSensorHandles() const = 0;

  /**
   * @brief Resolve a sensor handle to its underlying @ref SensorBase.
   * @param[in] sensorHandle Handle returned by @ref GetSensorHandles.
   * @param[in,out] error Error status. Set if the handle is invalid or does not belong to this bot.
   * @return Pointer to the sensor, or nullptr on error.
   */
  [[nodiscard]] virtual SensorBase* GetSensor(SensorHandle sensorHandle, superdex::Error& error)
      const = 0;

  /**
   * @brief Get the name of the link to which the sensor is attached.
   * @param[in] sensorHandle Handle returned by @ref GetSensorHandles.
   * @param[in,out] error Error status. Set if the handle does not belong to this bot.
   * @return Link name, or nullptr on error.
   */
  [[nodiscard]] virtual char const* GetSensorLinkName(
      SensorHandle sensorHandle,
      superdex::Error& error) const = 0;

  /**
   * @brief Create an actuator of the given type on one of this bot's links. The actuator
   * counterpart to @ref CreateSensor, for actuators only known at runtime rather than declared as a
   * @ref BotActuatorPrefab. It joins @ref GetActuatorHandles and is destroyed with the bot.
   *
   * @param[in] typeName Registered actuator type.
   * @param[in] linkName Name of the link (from @ref BotPrefab::links) to attach the actuator to.
   * @param[in] name Instance name, used by @ref FindActuatorsByName. Names need not be unique.
   * @param[in] paramArgs Optional params file path or inline JSON; empty uses defaults.
   * @param[in,out] error Error status. Check @ref Error::IsOK for success.
   * @return Pointer to the new actuator, or nullptr on error.
   */
  [[nodiscard]] virtual ActuatorBase* CreateActuator(
      std::string_view typeName,
      std::string_view linkName,
      std::string_view name,
      std::string_view paramArgs,
      superdex::Error& error) = 0;

  /**
   * @brief Get the handles of every actuator this bot owns — its @ref BotPrefab link
   * @ref BotActuatorPrefab entries, any added afterwards via @ref CreateActuator, and any created
   * on one of this bot's actors through @ref RoboticsContext::CreateActuator. Destroyed with the
   * bot. Mirrors @ref GetSensorHandles exactly, ordering included.
   *
   * @return A snapshot of the bot's actuator handles in creation order.
   */
  [[nodiscard]] virtual DynamicArray<ActuatorHandle> GetActuatorHandles() const = 0;

  /**
   * @brief Resolve an actuator handle to its underlying @ref ActuatorBase.
   * @param[in] actuatorHandle Handle returned by @ref GetActuatorHandles.
   * @param[in,out] error Set if the handle is invalid or does not belong to this bot.
   * @return Pointer to the actuator, or nullptr on error.
   */
  [[nodiscard]] virtual ActuatorBase* GetActuator(
      ActuatorHandle actuatorHandle,
      superdex::Error& error) const = 0;

  /**
   * @brief Get the name of the link to which the actuator is attached.
   * @param[in] actuatorHandle Handle returned by @ref GetActuatorHandles.
   * @param[in,out] error Set if the handle does not belong to this bot.
   * @return Link name, or nullptr on error.
   */
  [[nodiscard]] virtual char const* GetActuatorLinkName(
      ActuatorHandle actuatorHandle,
      superdex::Error& error) const = 0;

  /** @brief Find controllers owned by this bot whose instance name equals @p name. Instance names
   * are not unique.
   * @param name Exact instance name to match.
   * @return Handles of every match in creation order; empty if none. */
  [[nodiscard]] virtual DynamicArray<ControllerHandle> FindControllersByName(
      std::string_view name) const = 0;

  /** @brief Find controllers owned by this bot whose registered type name equals @p typeName.
   * @param typeName Exact registered type name to match.
   * @return Handles of every match in creation order; empty if none. */
  [[nodiscard]] virtual DynamicArray<ControllerHandle> FindControllersByType(
      std::string_view typeName) const = 0;

  /** @brief Find sensors owned by this bot whose instance name equals @p name. Instance names are
   * not unique.
   * @param name Exact instance name to match.
   * @return Handles of every match in creation order; empty if none. */
  [[nodiscard]] virtual DynamicArray<SensorHandle> FindSensorsByName(
      std::string_view name) const = 0;

  /** @brief Find sensors owned by this bot whose registered type name equals @p typeName.
   * @param typeName Exact registered type name to match.
   * @return Handles of every match in creation order; empty if none. */
  [[nodiscard]] virtual DynamicArray<SensorHandle> FindSensorsByType(
      std::string_view typeName) const = 0;

  /** @brief Find actuators owned by this bot whose instance name equals @p name. Instance names are
   * not unique.
   * @param name Exact instance name to match.
   * @return Handles of every match in creation order; empty if none. */
  [[nodiscard]] virtual DynamicArray<ActuatorHandle> FindActuatorsByName(
      std::string_view name) const = 0;

  /** @brief Find actuators owned by this bot whose registered type name equals @p typeName.
   * @param typeName Exact registered type name to match.
   * @return Handles of every match in creation order; empty if none. */
  [[nodiscard]] virtual DynamicArray<ActuatorHandle> FindActuatorsByType(
      std::string_view typeName) const = 0;

 protected:
  virtual ~Bot() = default;
};

/**
 * @brief Create a new @ref RoboticsContext.
 *
 * @details The returned @ref RoboticsContext owns all bots, controllers, sensors, and actuators
 * created through it. Destroy with @ref DestroyRoboticsContext.
 *
 * @return Pointer to the new @ref RoboticsContext.
 */
MOCHI_API RoboticsContext* CreateRoboticsContext(); // NOLINT(readability-redundant-declaration)

/**
 * @brief Destroy a @ref RoboticsContext previously created by @ref CreateRoboticsContext.
 *
 * @details Destroys all bots, controllers, sensors, and actuators owned by the context. No-op if
 * @p ctx is null.
 *
 * @param[in] ctx Bots context to destroy.
 */
MOCHI_API void DestroyRoboticsContext(
    RoboticsContext* ctx); // NOLINT(readability-redundant-declaration)

/**
 * @brief Send this library's log output to @p callback.
 *
 * @details Mochi keeps its log callback in header-inline statics, so every shared library that
 * logs has its own copy, and redirecting mochi_physics' log (Unreal sends it to UE_LOG) does not
 * redirect this library's. A host that loads superdex_robotics as a shared library passes its
 * callback here too.
 *
 * @param[in] callback Logging callback; an empty one restores the default (stdout).
 */
MOCHI_API void SetLibraryLogCallback(mochi::LogFn const& callback);

/**
 * @brief Load bot parameters from a .superdex_bot file using the default file-based loader.
 * Automatically resolves @ref ModBotPrefab files by building the final @ref BotPrefab.
 *
 * If @p path is a `.superdex_bot_archive` file (see @ref ArchiveBot), the archive is
 * transparently extracted and cached into a temp directory and the embedded target bot is loaded.
 *
 * @param[in] path File path to the `.superdex_bot` or `.superdex_bot_archive` file.
 * @param[in,out] error Error status. Check @ref Error::IsOK for success.
 * @return Loaded or built @ref BotPrefab, or default-constructed on failure.
 */
MOCHI_API BotPrefab LoadBotPrefabFromFile(std::string_view path, superdex::Error& error);

/**
 * @brief Create a @ref Bot runtime object from a @ref BotPrefab. Builds the underlying
 * articulated actor in @p scene and seeds its default pose. The returned @ref Bot owns no
 * scene resources beyond the actor — destroy it with @ref DestroyBot. This must be in the scene
 * thread (i.e. in an async callback if using async scenes.)
 *
 * @param[in] scene Target scene in which to create the bot and its components.
 * @param[in] botPrefab Bot parameters describing the articulation.
 * @param[in] botsContext Bots context used for components created on the bot. Must
 * outlive the returned @ref Bot.
 * @param[in,out] error Error status. Check @ref Error::IsOK for success.
 * @return Pointer to the created @ref Bot.
 */
MOCHI_API Bot* CreateBot(
    Scene* scene,
    BotPrefab const& botPrefab,
    RoboticsContext* botsContext,
    superdex::Error& error);

/**
 * @brief Destroy a @ref Bot previously created by @ref CreateBot. Destroys the underlying
 * articulated actor in its owning scene and any controllers, sensors, and actuators the bot
 * created. This must be in the scene thread (i.e. in an async callback if using async scenes.)
 *
 * @param[in] scene Scene to remove the bot from. Must be the same scene used to create the bot.
 * @param[in] bot Pointer to the bot to be destroyed.
 */
MOCHI_API void DestroyBot(Scene* scene, Bot* bot);

} // namespace superdex::robotics

#if MOCHI_USE_REFLECTION
#include "utils/superdex_robotics_reflection.generated.h"
#endif
