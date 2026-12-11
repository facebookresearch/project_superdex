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

#include "dr/fields.h"

#include <superdex_lab/controllers/lab_joint_actuators.h>
#include <superdex_lab/controllers/lab_joint_pd.h>
#include <superdex_robotics/controllers/controller_basic_jsc_pd.h>
#include <superdex_robotics/controllers/controller_basic_osc_pd.h>
#include <superdex_robotics/controllers/controller_osc_v3.h>
#include "dr/inertia.h"
#if MOCHI_INTERNAL
#include "internal/controllers_internal.h"
#endif // MOCHI_INTERNAL

#include <mochi_core/utils/basic_utils.h>
#include <mochi_core/utils/log.h>
#include <mochi_core/utils/reflection.h>
#include <mochi_physics/mochi_physics.h>
#include <mochi_physics/utils/mochi_prefab.h>

#include <picojson/picojson.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace superdex::lab::dr {

using namespace superdex::robotics;

namespace {

/* An array of numbers, of exactly `size` when `size` is positive. */
bool ReadNumbers(picojson::value const& v, std::vector<double>& out, std::size_t size = 0) {
  if (!v.is<picojson::array>()) {
    return false;
  }
  out.clear();
  for (picojson::value const& x : v.get<picojson::array>()) {
    if (!x.is<double>()) {
      return false;
    }
    out.push_back(x.get<double>());
  }
  return size == 0 || out.size() == size;
}

std::string_view View(DynamicString const& s) {
  return {s.c_str(), s.size()};
}

/* The problem with `path` for a family of T's real fields, or empty. */
template <typename T>
std::string CheckRealField(std::string_view family, std::string_view path) {
  if (RealField<T>(path) != nullptr) {
    return {};
  }
  return std::string{family} + " has no number field '" + std::string{path} +
      "'; its fields: " + RealFieldNames<T>();
}

/* The problem with `path` for a family of the fields `names`, or empty. */
std::string CheckNamedField(
    std::string_view family,
    std::string_view path,
    std::initializer_list<std::string_view> names) {
  if (std::ranges::find(names, path) != names.end()) {
    return {};
  }
  std::string list;
  for (std::string_view const name : names) {
    list += (list.empty() ? "" : ", ") + std::string{name};
  }
  return std::string{family} + " has no field '" + std::string{path} + "'; its fields: " + list;
}

/* A field of the env's own (see MakeFieldApplier). */
class FunctionField final : public FieldApplier {
 public:
  FunctionField(
      Entry const& entry,
      int32_t components,
      DynamicArray<real> nominal,
      std::function<void(Span<real const>, Error&)> write,
      DynamicArray<Field> writes)
      : FieldApplier{entry, components, std::move(nominal)}, _write{std::move(write)} {
    for (Field const& field : writes) {
      Declare(field.object, field.name, field.index);
    }
  }

 private:
  void Write(Span<real const> values, Error& error) override {
    _write(values, error);
  }

  std::function<void(Span<real const>, Error&)> const _write;
};

/* An applier whose value is written before the world is built (a prefab edit, or `filter.spec` by
   its env), so it writes nothing itself. */
class Prebuilt final : public Applier {
 public:
  void Apply(Span<real const> /*value*/, Error& /*error*/) override {}
};

/* `contact.<field>`: a ContactParams field of actors. */
class ContactField final : public FieldApplier {
 public:
  ContactField(
      Entry const& entry,
      SReflect::FieldTypeInfo const& field,
      DynamicArray<Actor*> actors,
      DynamicArray<real> nominal)
      : FieldApplier{entry, 1, std::move(nominal)},
        _field{field},
        _actors{std::move(actors)},
        _name{"contact." + std::string{field._name}} {
    for (Actor const* const actor : _actors) {
      Declare(actor, _name);
    }
  }

 private:
  void Write(Span<real const> values, Error& error) override {
    for (std::size_t i = 0; i < _actors.size(); ++i) {
      ContactParams params = _actors[i]->GetContactParams(error);
      RealAt(_field, &params) = values[i];
      _actors[i]->SetContactParams(params, error);
    }
  }

  SReflect::FieldTypeInfo const& _field;
  DynamicArray<Actor*> const _actors;
  std::string const _name;
};

std::string CheckContact(std::string_view path, Temporal /*temporal*/) {
  return CheckRealField<ContactParams>("contact", path);
}

std::unique_ptr<Applier>
MakeContact(Entry const& entry, std::string_view path, Target const& target, Error& error) {
  CheckFieldTarget(
      entry,
      target,
      {Target::Kind::Links, Target::Kind::Spawn, Target::Kind::Fixtures},
      target.actors.size(),
      1,
      error);
  MOCHI_ERROR_RETURN(error, nullptr);
  SReflect::FieldTypeInfo const& field = *RealField<ContactParams>(path);
  DynamicArray<real> nominal;
  for (Actor const* const actor : target.actors) {
    ContactParams const params = actor->GetContactParams(error);
    nominal.push_back(RealAt(field, &params));
  }
  MOCHI_ERROR_RETURN(error, nullptr);
  return std::make_unique<ContactField>(entry, field, target.actors, std::move(nominal));
}

/* A startup `contact.normalViscousDampingCoefficient` on a bot's links also damps the bot's skin,
   which Mochi builds from the bot's prefab: an undamped skin would leave its contacts undamped. */
void EditSkinDamping(
    Entry const& entry,
    std::string_view path,
    Span<real const> value,
    BotPrefab& prefab,
    mochi::Context& /*context*/,
    Error& error) {
  if (!prefab.skin || path != "normalViscousDampingCoefficient") {
    return;
  }
  MOCHI_ERROR_IF(
      value.size() != 1, error, "DR: a contact damping on a skinned bot needs one damping");
  MOCHI_ERROR_RETURN(error);
  real& damping = prefab.skin->contact.normalViscousDampingCoefficient;
  real out = damping;
  FieldValue(entry, 1, {&damping, 1}, value, {&out, 1}, error);
  MOCHI_ERROR_IF(!(out >= 0_r), error, "DR: a contact damping on a skinned bot is negative");
  MOCHI_ERROR_RETURN(error);
  damping = out;
}

std::string CheckSkinContact(std::string_view path, Temporal temporal) {
  if (temporal != Temporal::Startup) {
    return "skin_contact." + std::string{path} +
        " is written into the bot's prefab before the scene loads, so it draws at startup";
  }
  return CheckRealField<ContactParams>("skin_contact", path);
}

/* `skin_contact.<field>`: checks the entry, whose one value EditSkinContact writes into the skin of
   the target links' bot before the scene loads. */
std::unique_ptr<Applier>
MakeSkinContact(Entry const& entry, std::string_view /*path*/, Target const& target, Error& error) {
  MOCHI_ERROR_IF(
      target.kind != Target::Kind::Links, error, "DR: skin_contact targets a skinned bot's links");
  MOCHI_ERROR_IF(
      entry.distribution.Width() != 1 || !entry.axes.empty(),
      error,
      "DR: skin_contact takes one value, for the whole skin");
  MOCHI_ERROR_RETURN(error, nullptr);
  return std::make_unique<Prebuilt>();
}

/* `skin_contact.<field>`: a ContactParams field of the bot's skin, from the skin's own value. Mochi
   builds the skin from the bot's prefab, and `contact.<field>` on the links under it changes only
   the links (their startup damping aside, see EditSkinDamping), so a skinned hand's friction DR
   needs this field to reach the skin's contacts. */
void EditSkinContact(
    Entry const& entry,
    std::string_view path,
    Span<real const> value,
    BotPrefab& prefab,
    mochi::Context& /*context*/,
    Error& error) {
  MOCHI_ERROR_IF(!prefab.skin, error, "DR: skin_contact needs a skinned bot");
  MOCHI_ERROR_IF(value.size() != 1, error, "DR: skin_contact takes one value, for the whole skin");
  MOCHI_ERROR_RETURN(error);
  real& field = RealAt(*RealField<ContactParams>(path), &prefab.skin->contact);
  real out = field;
  FieldValue(entry, 1, {&field, 1}, value, {&out, 1}, error);
  MOCHI_ERROR_RETURN(error);
  MOCHI_ERROR_IF(!(out >= 0_r), error, "DR: a skin contact value is negative");
  MOCHI_ERROR_RETURN(error);
  field = out;
}

/* `joint_friction.<field>`: an ArticulatedJointFrictionParams field of joints. */
class JointFrictionField final : public FieldApplier {
 public:
  JointFrictionField(
      Entry const& entry,
      SReflect::FieldTypeInfo const& field,
      Actor& articulated,
      DynamicArray<int32_t> joints,
      DynamicArray<real> nominal)
      : FieldApplier{entry, 1, std::move(nominal)},
        _field{field},
        _articulated{articulated},
        _joints{std::move(joints)},
        _name{"joint_friction." + std::string{field._name}} {
    for (int32_t const joint : _joints) {
      Declare(&articulated, _name, joint);
    }
  }

 private:
  void Write(Span<real const> values, Error& error) override {
    Span<ArticulatedJointFrictionParams const> const current =
        _articulated.GetArticulatedJointFrictionParams(error);
    MOCHI_ERROR_RETURN(error);
    DynamicArray<ArticulatedJointFrictionParams> friction(current.begin(), current.end());
    for (std::size_t k = 0; k < _joints.size(); ++k) {
      RealAt(_field, &friction[_joints[k]]) = values[k];
    }
    _articulated.SetArticulatedJointFrictionParams({friction.data(), friction.size()}, error);
  }

  SReflect::FieldTypeInfo const& _field;
  Actor& _articulated;
  DynamicArray<int32_t> const _joints;
  std::string const _name;
};

std::string CheckJointFriction(std::string_view path, Temporal /*temporal*/) {
  return CheckRealField<ArticulatedJointFrictionParams>("joint_friction", path);
}

std::unique_ptr<Applier>
MakeJointFriction(Entry const& entry, std::string_view path, Target const& target, Error& error) {
  CheckFieldTarget(entry, target, {Target::Kind::Joints}, target.joints.size(), 1, error);
  MOCHI_ERROR_IF(target.articulated == nullptr, error, "DR: a joints target has no bot");
  MOCHI_ERROR_RETURN(error, nullptr);
  SReflect::FieldTypeInfo const& field = *RealField<ArticulatedJointFrictionParams>(path);
  Span<ArticulatedJointFrictionParams const> const friction =
      target.articulated->GetArticulatedJointFrictionParams(error);
  MOCHI_ERROR_RETURN(error, nullptr);
  DynamicArray<real> nominal;
  for (int32_t const joint : target.joints) {
    nominal.push_back(RealAt(field, &friction[joint]));
  }
  return std::make_unique<JointFrictionField>(
      entry, field, *target.articulated, target.joints, std::move(nominal));
}

/* `joint.armature`: joints' armature. */
class JointArmature final : public FieldApplier {
 public:
  JointArmature(
      Entry const& entry,
      Actor& articulated,
      DynamicArray<int32_t> joints,
      DynamicArray<real> nominal)
      : FieldApplier{entry, 1, std::move(nominal)},
        _articulated{articulated},
        _joints{std::move(joints)} {
    for (int32_t const joint : _joints) {
      Declare(&articulated, "joint.armature", joint);
    }
  }

 private:
  void Write(Span<real const> values, Error& error) override {
    Span<real const> const current = _articulated.GetArticulatedJointInertiaParams(error);
    MOCHI_ERROR_RETURN(error);
    DynamicArray<real> armature(current.begin(), current.end());
    for (std::size_t k = 0; k < _joints.size(); ++k) {
      armature[_joints[k]] = values[k];
    }
    _articulated.SetArticulatedJointInertiaParams({armature.data(), armature.size()}, error);
  }

  Actor& _articulated;
  DynamicArray<int32_t> const _joints;
};

/* `joint.position`: DOFs' positions, set or offset from the pose the reset restored, clamped to
   their limits. */
class JointPosition final : public Applier {
 public:
  JointPosition(
      Entry const& entry,
      Actor& articulated,
      DynamicArray<int32_t> dofs,
      DynamicArray<Real2> limits)
      : _add{entry.operation == Operation::Add},
        _articulated{articulated},
        _dofs{std::move(dofs)},
        _limits{std::move(limits)},
        _pose(_limits.size()) {
    for (int32_t const dof : _dofs) {
      _writes.push_back({.object = &articulated, .name = "joint.position", .index = dof});
    }
  }

  void Apply(Span<real const> value, Error& error) override {
    _articulated.GetArticulatedPose({_pose.data(), _pose.size()}, error);
    MOCHI_ERROR_RETURN(error);
    for (std::size_t k = 0; k < _dofs.size(); ++k) {
      real const v = value[value.size() == 1 ? 0 : k];
      Real2 const& limits = _limits[_dofs[k]];
      _pose[_dofs[k]] = Clamp(_add ? _pose[_dofs[k]] + v : v, limits[0], limits[1]);
    }
    _articulated.SetArticulatedPoseFromJoints({_pose.data(), _pose.size()}, error);
  }

 private:
  bool const _add;
  Actor& _articulated;
  DynamicArray<int32_t> const _dofs;
  DynamicArray<Real2> const _limits;
  DynamicArray<real> _pose;
};

std::unique_ptr<Applier> MakeJointPosition(Entry const& entry, Target const& target, Error& error) {
  CheckFieldTarget(entry, target, {Target::Kind::Joints}, target.dofs.size(), 1, error);
  MOCHI_ERROR_IF(
      entry.operation == Operation::Scale,
      error,
      "DR: joint.position sets (abs) or offsets (add) the reset pose");
  MOCHI_ERROR_IF(target.articulated == nullptr, error, "DR: a joints target has no bot");
  MOCHI_ERROR_RETURN(error, nullptr);
  DynamicArray<Real2> limits(target.articulated->GetNumDofs());
  target.articulated->GetArticulatedDofLimits({limits.data(), limits.size()}, error);
  MOCHI_ERROR_RETURN(error, nullptr);
  return std::make_unique<JointPosition>(
      entry, *target.articulated, target.dofs, std::move(limits));
}

std::string CheckJoint(std::string_view path, Temporal temporal) {
  if (path == "position" && temporal != Temporal::Reset) {
    return "joint.position moves the reset pose, so it draws at reset";
  }
  return CheckNamedField("joint", path, {"armature", "position"});
}

std::unique_ptr<Applier>
MakeJoint(Entry const& entry, std::string_view path, Target const& target, Error& error) {
  if (path == "position") {
    return MakeJointPosition(entry, target, error);
  }
  CheckFieldTarget(entry, target, {Target::Kind::Joints}, target.joints.size(), 1, error);
  MOCHI_ERROR_IF(target.articulated == nullptr, error, "DR: a joints target has no bot");
  MOCHI_ERROR_RETURN(error, nullptr);
  Span<real const> const armature = target.articulated->GetArticulatedJointInertiaParams(error);
  MOCHI_ERROR_RETURN(error, nullptr);
  DynamicArray<real> nominal;
  for (int32_t const joint : target.joints) {
    nominal.push_back(armature[joint]);
  }
  return std::make_unique<JointArmature>(
      entry, *target.articulated, target.joints, std::move(nominal));
}

/* `body.density` and `body.mass`: bodies' mass through their density, which scales their mass and
   inertia about their own values. */
class BodyMass final : public FieldApplier {
 public:
  BodyMass(
      Entry const& entry,
      bool mass,
      DynamicArray<Actor*> actors,
      DynamicArray<real> nominal,
      DynamicArray<real> densityPerMass)
      : FieldApplier{entry, 1, std::move(nominal)},
        _actors{std::move(actors)},
        _densityPerMass{mass ? std::move(densityPerMass) : DynamicArray<real>{}} {
    for (Actor const* const actor : _actors) {
      Declare(actor, "body.mass");
    }
  }

 private:
  void Write(Span<real const> values, Error& error) override {
    for (std::size_t i = 0; i < _actors.size(); ++i) {
      _actors[i]->SetDensity(
          _densityPerMass.empty() ? values[i] : values[i] * _densityPerMass[i], error);
    }
  }

  DynamicArray<Actor*> const _actors;
  /* Each body's nominal density over its nominal mass (`body.mass`); empty for `body.density`. */
  DynamicArray<real> const _densityPerMass;
};

/* `body.mass_com`: [mass ratio, center of mass offset (3)] of free rigid actors as one
   pseudo-inertia perturbation of their mass properties at bind. */
class BodyMassCom final : public FieldApplier {
 public:
  BodyMassCom(Entry const& entry, DynamicArray<Actor*> actors, DynamicArray<MassProperties> bodies)
      : FieldApplier{entry, 4, Identity(actors.size())},
        _actors{std::move(actors)},
        _bodies{std::move(bodies)} {
    for (Actor const* const actor : _actors) {
      Declare(actor, "body.mass");
    }
  }

 private:
  static DynamicArray<real> Identity(std::size_t actors) {
    DynamicArray<real> nominal;
    for (std::size_t i = 0; i < actors; ++i) {
      for (real const v : {1_r, 0_r, 0_r, 0_r}) {
        nominal.push_back(v);
      }
    }
    return nominal;
  }

  void Write(Span<real const> values, Error& error) override {
    for (std::size_t i = 0; i < _actors.size(); ++i) {
      real const* const v = values.data() + 4 * i;
      MOCHI_ERROR_IF(!(v[0] > 0_r), error, "DR: a mass ratio is not positive");
      MOCHI_ERROR_RETURN(error);
      PseudoInertiaPerturbation perturbation;
      perturbation.alpha = 0.5 * std::log(static_cast<double>(v[0]));
      perturbation.t = {v[1], v[2], v[3]};
      MassProperties out;
      MOCHI_ERROR_IF(
          !Perturb(_bodies[i], perturbation, out),
          error,
          "DR: an actor's nominal mass properties are not physical");
      MOCHI_ERROR_RETURN(error);
      auto const r = [](double x) { return static_cast<real>(x); };
      _actors[i]->SetInertiaProperties(
          r(out.mass),
          Real3{r(out.com[0]), r(out.com[1]), r(out.com[2])},
          Real6{
              r(out.inertia[0]),
              r(out.inertia[1]),
              r(out.inertia[2]),
              r(out.inertia[3]),
              r(out.inertia[4]),
              r(out.inertia[5])},
          error);
    }
  }

  DynamicArray<Actor*> const _actors;
  DynamicArray<MassProperties> const _bodies;
};

std::unique_ptr<Applier> MakeBodyMassCom(Entry const& entry, Target const& target, Error& error) {
  CheckFieldTarget(entry, target, {Target::Kind::Spawn}, target.actors.size(), 4, error);
  MOCHI_ERROR_RETURN(error, nullptr);
  DynamicArray<MassProperties> bodies;
  for (Actor const* const actor : target.actors) {
    MOCHI_ERROR_IF(actor->IsStatic(), error, "DR: body.mass_com targets a static actor");
    MOCHI_ERROR_RETURN(error, nullptr);
    Real3 const com = actor->GetRigidCenterOfMassLocal(error);
    Real6 const inertia = actor->GetRigidMomentOfInertiaLocal(error);
    MassProperties body;
    body.mass = actor->GetMass(error);
    body.com = {com[0], com[1], com[2]};
    body.inertia = {inertia[0], inertia[1], inertia[2], inertia[3], inertia[4], inertia[5]};
    bodies.push_back(body);
  }
  MOCHI_ERROR_RETURN(error, nullptr);
  return std::make_unique<BodyMassCom>(entry, target.actors, std::move(bodies));
}

/* `body.position`: fixtures' positions, their rotations kept. */
class BodyPosition final : public FieldApplier {
 public:
  BodyPosition(Entry const& entry, DynamicArray<Actor*> actors, DynamicArray<real> nominal)
      : FieldApplier{entry, 3, std::move(nominal)}, _actors{std::move(actors)} {
    for (Actor const* const actor : _actors) {
      _rotations.push_back(actor->GetRootTransform().GetRotation());
      Declare(actor, "body.position");
    }
  }

 private:
  void Write(Span<real const> values, Error& error) override {
    for (std::size_t i = 0; i < _actors.size(); ++i) {
      _actors[i]->SetRootTransform(
          TransformRT{_rotations[i], Real3{values[3 * i], values[3 * i + 1], values[3 * i + 2]}},
          error);
    }
  }

  DynamicArray<Actor*> const _actors;
  DynamicArray<Quaternion> _rotations;
};

std::unique_ptr<Applier> MakeBodyPosition(Entry const& entry, Target const& target, Error& error) {
  CheckFieldTarget(entry, target, {Target::Kind::Fixtures}, target.actors.size(), 3, error);
  MOCHI_ERROR_RETURN(error, nullptr);
  DynamicArray<real> nominal;
  for (Actor const* const actor : target.actors) {
    for (real const v : actor->GetRootTransform().GetTranslation()) {
      nominal.push_back(v);
    }
  }
  return std::make_unique<BodyPosition>(entry, target.actors, std::move(nominal));
}

/* `body.pseudo_inertia` and `body.shape_scale`: checks the entry, whose value its family writes
   into a prefab before the scene loads (EditBodyPrefab, EditObjectPrefab). */
std::unique_ptr<Applier>
MakeBodyPrefab(Entry const& entry, std::string_view path, Target const& target, Error& error) {
  int32_t const perLink = path == "pseudo_inertia" ? 4 : 1;
  std::size_t const links = target.actors.size();
  std::initializer_list<Target::Kind> const kinds = path == "pseudo_inertia"
      ? std::initializer_list<Target::Kind>{Target::Kind::Links}
      : std::initializer_list<Target::Kind>{Target::Kind::Links, Target::Kind::Spawn};
  // A task object's prefab takes one scale, or one per prefab axis (EditObjectSize).
  bool const spawn = target.kind == Target::Kind::Spawn;
  CheckFieldTarget(entry, target, kinds, spawn ? 1 : links, spawn ? 3 : perLink, error);
  MOCHI_ERROR_IF(
      entry.operation != Operation::Abs || !entry.axes.empty() ||
          (perLink == 4 && entry.distribution.Width() != static_cast<int32_t>(4 * links)),
      error,
      "DR: a prefab body field takes abs, and body.pseudo_inertia [alpha, d (3)] per link");
  MOCHI_ERROR_RETURN(error, nullptr);
  return std::make_unique<Prebuilt>();
}

/* `body.com_offset`: checks the entry, whose value EditBodyPrefab adds to each selected link's
   center of mass before the scene loads. */
std::unique_ptr<Applier> MakeBodyComOffset(Entry const& entry, Target const& target, Error& error) {
  std::size_t const links = target.actors.size();
  CheckFieldTarget(entry, target, {Target::Kind::Links}, links, 3, error);
  int32_t const width = entry.distribution.Width();
  MOCHI_ERROR_IF(
      entry.operation != Operation::Add || !entry.axes.empty() ||
          (width != 3 && width != static_cast<int32_t>(3 * links)),
      error,
      "DR: body.com_offset takes add, and an offset (3) for all selected links or one per link");
  MOCHI_ERROR_RETURN(error, nullptr);
  return std::make_unique<Prebuilt>();
}

std::string CheckBody(std::string_view path, Temporal temporal) {
  if ((path == "pseudo_inertia" || path == "shape_scale" || path == "com_offset") &&
      temporal != Temporal::Startup) {
    return "body." + std::string{path} +
        " is written into a prefab before the scene loads, so it draws at startup";
  }
  return CheckNamedField(
      "body",
      path,
      {"density", "mass", "mass_com", "com_offset", "position", "pseudo_inertia", "shape_scale"});
}

std::unique_ptr<Applier>
MakeBody(Entry const& entry, std::string_view path, Target const& target, Error& error) {
  if (path == "pseudo_inertia" || path == "shape_scale") {
    return MakeBodyPrefab(entry, path, target, error);
  }
  if (path == "com_offset") {
    return MakeBodyComOffset(entry, target, error);
  }
  if (path == "mass_com") {
    return MakeBodyMassCom(entry, target, error);
  }
  if (path == "position") {
    return MakeBodyPosition(entry, target, error);
  }
  CheckFieldTarget(
      entry,
      target,
      {Target::Kind::Links, Target::Kind::Spawn, Target::Kind::Fixtures},
      target.actors.size(),
      1,
      error);
  MOCHI_ERROR_RETURN(error, nullptr);
  bool const mass = path == "mass";
  DynamicArray<real> nominal;
  DynamicArray<real> densityPerMass;
  for (Actor const* const actor : target.actors) {
    real const density = actor->GetDensity(error);
    real const bodyMass = actor->GetMass(error);
    MOCHI_ERROR_RETURN(error, nullptr);
    if (!(density > 0_r && bodyMass > 0_r)) {
      MOCHI_LOG_WARNING("DR: %s: body %s has no shape", entry.key.c_str(), actor->GetName());
      MOCHI_ERROR_SET(error, "DR: a body field targets a body without a shape or mass");
      return nullptr;
    }
    nominal.push_back(mass ? bodyMass : density);
    densityPerMass.push_back(density / bodyMass);
  }
  return std::make_unique<BodyMass>(
      entry, mass, target.actors, std::move(nominal), std::move(densityPerMass));
}

/* The fields of ContactPairParamsOverride by name. */
constexpr std::
    array<std::pair<std::string_view, std::optional<real> ContactPairParamsOverride::*>, 5>
        kPairFields{{
            {"penaltyCoefficient", &ContactPairParamsOverride::penaltyCoefficient},
            {"frictionFalloffVel", &ContactPairParamsOverride::frictionFalloffVel},
            {"viscousFrictionCoefficient", &ContactPairParamsOverride::viscousFrictionCoefficient},
            {"coulombFrictionCoefficient", &ContactPairParamsOverride::coulombFrictionCoefficient},
            {"normalViscousDampingCoefficient",
             &ContactPairParamsOverride::normalViscousDampingCoefficient},
        }};

/* `pair_contact.<field>`: a field of actor pairs' contact overrides. */
class PairContact final : public FieldApplier {
 public:
  PairContact(
      Entry const& entry,
      std::string_view path,
      std::optional<real> ContactPairParamsOverride::* field,
      Scene& scene,
      DynamicArray<std::pair<Actor*, Actor*>> pairs,
      DynamicArray<real> nominal,
      DynamicArray<bool> present)
      : FieldApplier{entry, 1, std::move(nominal)},
        _field{field},
        _scene{scene},
        _pairs{std::move(pairs)},
        _present{std::move(present)} {
    // A pair's override is a field of its lower actor named after the other actor.
    _names.reserve(_pairs.size());
    for (auto const& [a, b] : _pairs) {
      Actor const* const low = std::min(a, b);
      Actor const* const high = std::max(a, b);
      _names.push_back(
          "pair_contact." + std::string{path} + "/" +
          std::to_string(reinterpret_cast<std::uintptr_t>(high)));
      Declare(low, _names.back());
    }
  }

  void Restore(Error& error) override {
    for (std::size_t i = 0; i < _pairs.size(); ++i) {
      Set(i, _present[i] ? std::optional<real>{Nominal(i)} : std::nullopt, error);
    }
  }

 private:
  void Write(Span<real const> values, Error& error) override {
    for (std::size_t i = 0; i < _pairs.size(); ++i) {
      Set(i, values[i], error);
    }
  }

  /* Sets pair `i`'s field (or removes it), keeping its other fields. */
  void Set(std::size_t i, std::optional<real> value, Error& error) {
    ActorHandle const a = _pairs[i].first->GetHandle();
    ActorHandle const b = _pairs[i].second->GetHandle();
    ContactPairParamsOverride params = _scene.HasContactPairParamsOverride(a, b, error)
        ? _scene.GetContactPairParamsOverride(a, b, error)
        : ContactPairParamsOverride{};
    params.*_field = value;
    WritePairOverride(_scene, a, b, params, error);
  }

  std::optional<real> ContactPairParamsOverride::* const _field;
  Scene& _scene;
  DynamicArray<std::pair<Actor*, Actor*>> const _pairs;
  DynamicArray<bool> const _present;
  std::vector<std::string> _names;
};

std::string CheckPairContact(std::string_view path, Temporal /*temporal*/) {
  return CheckNamedField(
      "pair_contact",
      path,
      {"penaltyCoefficient",
       "frictionFalloffVel",
       "viscousFrictionCoefficient",
       "coulombFrictionCoefficient",
       "normalViscousDampingCoefficient"});
}

std::unique_ptr<Applier>
MakePairContact(Entry const& entry, std::string_view path, Target const& target, Error& error) {
  CheckFieldTarget(entry, target, {Target::Kind::Pairs}, target.pairs.size(), 1, error);
  MOCHI_ERROR_IF(target.scene == nullptr, error, "DR: a pair target has no scene");
  MOCHI_ERROR_RETURN(error, nullptr);
  auto const field =
      std::ranges::find(kPairFields, path, &decltype(kPairFields)::value_type::first)->second;
  DynamicArray<real> nominal;
  DynamicArray<bool> present;
  for (auto const& [a, b] : target.pairs) {
    std::optional<real> value;
    if (target.scene->HasContactPairParamsOverride(a->GetHandle(), b->GetHandle(), error)) {
      value =
          target.scene->GetContactPairParamsOverride(a->GetHandle(), b->GetHandle(), error).*field;
    }
    MOCHI_ERROR_RETURN(error, nullptr);
    if (!value && entry.operation != Operation::Abs) {
      MOCHI_LOG_WARNING(
          "DR: %s: a pair has no %.*s override to scale or add to",
          entry.key.c_str(),
          static_cast<int>(path.size()),
          path.data());
      MOCHI_ERROR_SET(error, "DR: a pair field without an override takes abs only");
      return nullptr;
    }
    nominal.push_back(value.value_or(0_r));
    present.push_back(value.has_value());
  }
  return std::make_unique<PairContact>(
      entry, path, field, *target.scene, target.pairs, std::move(nominal), std::move(present));
}

/* `actuator.<field>`: a robot actuator's per-joint gains or natural damping, written through its
   LAB_JOINT_ACTUATORS controller's params (see LabJointActuators::SetParamsJson), so that its
   joints' damping stays the natural damping plus kd. An unbounded (negative) effort limit stays
   unbounded unless set with `abs`. */
class ActuatorField final : public FieldApplier {
 public:
  static constexpr std::array<std::string_view, 4> kFields{
      "stiffness",
      "damping",
      "effortLimit",
      "naturalDamping"};

  ActuatorField(
      Entry const& entry,
      std::string_view field,
      LabJointActuators& controller,
      std::string actuator,
      Span<int32_t const> dofs,
      DynamicArray<real> nominal,
      std::string name)
      : FieldApplier{entry, 1, std::move(nominal)},
        _field{field},
        _controller{controller},
        _actuator{std::move(actuator)},
        _name{std::move(name)} {
    for (int32_t const dof : dofs) {
      Declare(&controller, _name, dof);
    }
  }

 private:
  void Write(Span<real const> values, Error& error) override {
    picojson::array written;
    for (std::size_t i = 0; i < values.size(); ++i) {
      bool const unbounded =
          _field == "effortLimit" && Nominal(i) < 0_r && GetOperation() != Operation::Abs;
      written.emplace_back(static_cast<double>(unbounded ? Nominal(i) : values[i]));
    }
    picojson::object entry;
    entry["name"] = picojson::value{_actuator};
    entry[std::string{_field}] = picojson::value{written};
    picojson::object root;
    root["actuators"] = picojson::value{picojson::array{picojson::value{entry}}};
    _controller.SetParamsJson(picojson::value{root}.serialize(), error);
  }

  std::string_view const _field;
  LabJointActuators& _controller;
  std::string const _actuator;
  std::string const _name;
};

std::string CheckActuator(std::string_view path, Temporal /*temporal*/) {
  return CheckNamedField(
      "actuator", path, {"stiffness", "damping", "effortLimit", "naturalDamping"});
}

std::unique_ptr<Applier>
MakeActuator(Entry const& entry, std::string_view path, Target const& target, Error& error) {
  auto* const controller = dynamic_cast<LabJointActuators*>(target.controller);
  MOCHI_ERROR_IF(
      target.kind != Target::Kind::Actuator || controller == nullptr,
      error,
      "DR: actuator fields target an actuator/<bot>/<name>");
  MOCHI_ERROR_RETURN(error, nullptr);
  CheckFieldTarget(entry, target, {Target::Kind::Actuator}, target.dofs.size(), 1, error);
  MOCHI_ERROR_RETURN(error, nullptr);
  auto const field = std::ranges::find(ActuatorField::kFields, path);
  MOCHI_ERROR_IF(field == ActuatorField::kFields.end(), error, "DR: unknown actuator field");
  MOCHI_ERROR_RETURN(error, nullptr);
  // The actuator's nominal values, from its controller's params.
  picojson::value params;
  std::string const json = controller->GetParamsJson();
  std::string parseError;
  picojson::parse(params, json.begin(), json.end(), &parseError);
  std::string const key{*field};
  DynamicArray<real> nominal;
  if (parseError.empty() && params.is<picojson::object>()) {
    auto const actuators = params.get<picojson::object>().find("actuators");
    if (actuators != params.get<picojson::object>().end() &&
        actuators->second.is<picojson::array>()) {
      for (picojson::value const& actuator : actuators->second.get<picojson::array>()) {
        if (!actuator.is<picojson::object>()) {
          continue;
        }
        picojson::object const& fields = actuator.get<picojson::object>();
        auto const name = fields.find("name");
        auto const values = fields.find(key);
        std::vector<double> read;
        if (name == fields.end() || name->second.to_str() != target.actuator ||
            values == fields.end() || !ReadNumbers(values->second, read)) {
          continue;
        }
        for (double const v : read) {
          nominal.push_back(static_cast<real>(v));
        }
      }
    }
  }
  MOCHI_ERROR_IF(
      nominal.size() != target.dofs.size(),
      error,
      "DR: the actuator's params do not give one value per joint for this field");
  MOCHI_ERROR_RETURN(error, nullptr);
  return std::make_unique<ActuatorField>(
      entry,
      *field,
      *controller,
      target.actuator,
      Span<int32_t const>{target.dofs.data(), target.dofs.size()},
      std::move(nominal),
      "actuator." + std::string{path});
}

/* `controller.spec.<json path>`: a number (or array) of an OSC_V3's or JSC_V3's spec, written as a
   merge patch on its specOverrides through SetParams, which rebuilds the controller; it then
   resets. */
class ControllerSpecField final : public FieldApplier {
 public:
  ControllerSpecField(
      Entry const& entry,
      ControllerOscV3& controller,
      std::string path,
      bool array,
      DynamicArray<real> nominal)
      : FieldApplier{entry, static_cast<int32_t>(nominal.size()), nominal},
        _controller{controller},
        _path{std::move(path)},
        _array{array},
        _name{"controller.spec." + _path} {
    Declare(&controller, _name);
  }

 private:
  void Write(Span<real const> values, Error& error) override {
    ControllerOscV3::Params params = _controller.GetParams();
    // Other spec entries may patch other paths: start from the live overrides.
    params.specOverrides =
        DynamicString{WithJsonNumbers(params.specOverrides.c_str(), _path, values, _array).c_str()};
    _controller.SetParams(params, error);
    _controller.Reset();
  }

  ControllerOscV3& _controller;
  std::string const _path;
  bool const _array;
  std::string const _name;
};

std::unique_ptr<Applier>
MakeControllerSpec(Entry const& entry, std::string_view path, Target const& target, Error& error) {
  auto& controller = static_cast<ControllerOscV3&>(*target.controller);
  picojson::value setup;
  std::string const json{controller.GetSetupJson().c_str()};
  std::string parseError;
  picojson::parse(setup, json.begin(), json.end(), &parseError);
  DynamicArray<real> nominal;
  bool array = false;
  if (!parseError.empty() || !setup.is<picojson::object>() || !setup.contains("spec") ||
      !ReadJsonNumbers(
          setup.get<picojson::object>().at("spec").serialize(), path, nominal, array)) {
    MOCHI_LOG_WARNING(
        "DR: %s: the controller's spec has no number or array of numbers at '%.*s'",
        entry.key.c_str(),
        static_cast<int>(path.size()),
        path.data());
    MOCHI_ERROR_SET(error, "DR: the controller's spec has no numbers at the path");
    return nullptr;
  }
  CheckFieldTarget(
      entry, target, {Target::Kind::Controller}, 1, static_cast<int32_t>(nominal.size()), error);
  MOCHI_ERROR_RETURN(error, nullptr);
  return std::make_unique<ControllerSpecField>(
      entry, controller, std::string{path}, array, std::move(nominal));
}

std::string CheckController(std::string_view path, Temporal temporal) {
  std::size_t const dot = path.find('.');
  std::string_view const kind = path.substr(0, dot);
  std::string_view const rest = dot == std::string_view::npos ? "" : path.substr(dot + 1);
  if (kind == "spec" && !rest.empty()) {
    return temporal == Temporal::Interval
        ? "controller.spec rebuilds the controller, so it draws at startup or reset"
        : std::string{};
  }
  if (kind == "params" &&
      (RealField<LabJointPdParams>(rest) || RealArrayField<LabJointPdParams>(rest) ||
       RealField<ControllerBasicJscPdParams>(rest) ||
       RealArrayField<ControllerBasicJscPdParams>(rest) ||
       RealField<ControllerBasicOscPdParams>(rest) ||
       RealArrayField<ControllerBasicOscPdParams>(rest))) {
    return {};
  }
#if MOCHI_INTERNAL
  if (kind == "params" && internal::IsControllerParamsField(rest)) {
    return {};
  }
#endif // MOCHI_INTERNAL
  std::string names = "LAB_JOINT_PD: " + RealFieldNames<LabJointPdParams>(true) +
      "; BASIC_JSC_PD: " + RealFieldNames<ControllerBasicJscPdParams>(true) +
      "; BASIC_OSC_PD: " + RealFieldNames<ControllerBasicOscPdParams>(true);
#if MOCHI_INTERNAL
  names += internal::ControllerParamsFieldNames();
#endif // MOCHI_INTERNAL
  return "controller has params.<field> (" + names +
      ") and spec.<json path> (OSC_V3, JSC_V3), not '" + std::string{path} + "'";
}

std::unique_ptr<Applier>
MakeController(Entry const& entry, std::string_view path, Target const& target, Error& error) {
  MOCHI_ERROR_IF(
      target.kind != Target::Kind::Controller || target.controller == nullptr,
      error,
      "DR: controller fields target a controller/<bot>/<name>");
  MOCHI_ERROR_RETURN(error, nullptr);
  std::string_view const type = target.controller->GetTypeName();
  bool const spec = path.starts_with("spec.");
  std::string_view const field = path.substr(path.find('.') + 1);
  if (spec && (type == ControllerOscV3::TypeName() || type == ControllerJscV3::TypeName())) {
    return MakeControllerSpec(entry, field, target, error);
  }
  // The legacy gain-scale keys keep the base's meaning: a LAB_JOINT_PD's gains only.
  std::string_view const key = View(entry.key);
  if ((key == "dr/robot/stiffness_scale" || key == "dr/robot/damping_scale") &&
      type != LabJointPd::TypeName()) {
    MOCHI_LOG_WARNING(
        "DR: %s: controller %s is a %s; gain scales need a LAB_JOINT_PD",
        entry.key.c_str(),
        std::string{target.controller->GetName()}.c_str(),
        std::string{type}.c_str());
    MOCHI_ERROR_SET(error, "DR: gain scales need a LAB_JOINT_PD controller");
    return nullptr;
  }
  if (!spec && type == LabJointPd::TypeName()) {
    return MakeControllerParams<LabJointPd>(entry, field, target, error);
  }
  if (!spec && type == ControllerBasicJscPd::TypeName()) {
    return MakeControllerParams<ControllerBasicJscPd>(entry, field, target, error);
  }
  if (!spec && type == ControllerBasicOscPd::TypeName()) {
    return MakeControllerParams<ControllerBasicOscPd>(entry, field, target, error);
  }
#if MOCHI_INTERNAL
  if (!spec) {
    if (std::unique_ptr<Applier> applier =
            internal::MakeControllerParams(entry, field, target, error);
        applier != nullptr || !error.IsOK()) {
      return applier;
    }
  }
#endif // MOCHI_INTERNAL
  MOCHI_LOG_WARNING(
      "DR: %s: a %s controller takes no %s field",
      entry.key.c_str(),
      std::string{type}.c_str(),
      spec ? "spec" : "params");
  MOCHI_ERROR_SET(
      error,
      "DR: controller.params takes LAB_JOINT_PD, BASIC_JSC_PD or BASIC_OSC_PD; controller.spec "
      "OSC_V3 or JSC_V3");
  return nullptr;
}

std::string CheckFilter(std::string_view path, Temporal temporal) {
  if (!path.starts_with("spec.") || path.size() == std::string_view{"spec."}.size()) {
    return "filter has spec.<json path> (a diff_ik filter's ik_jsc spec), not '" +
        std::string{path} + "'";
  }
  return temporal == Temporal::Startup ? std::string{}
                                       : "filter.spec is written before the filter is built, so "
                                         "it draws at startup";
}

std::unique_ptr<Applier>
MakeFilter(Entry const& entry, std::string_view /*path*/, Target const& target, Error& error) {
  CheckFieldTarget(entry, target, {Target::Kind::Filter}, 1, 1, error);
  MOCHI_ERROR_RETURN(error, nullptr);
  return std::make_unique<Prebuilt>();
}

/* `scene.gravity`: the scene's gravity vector. */
class SceneGravity final : public FieldApplier {
 public:
  SceneGravity(Entry const& entry, Scene& scene, DynamicArray<real> nominal)
      : FieldApplier{entry, 3, std::move(nominal)}, _scene{scene} {
    Declare(&scene, "scene.gravity");
  }

 private:
  void Write(Span<real const> values, Error& /*error*/) override {
    _scene.SetGravity(Real3{values[0], values[1], values[2]});
  }

  Scene& _scene;
};

std::string CheckScene(std::string_view path, Temporal /*temporal*/) {
  return CheckNamedField("scene", path, {"gravity"});
}

std::unique_ptr<Applier>
MakeScene(Entry const& entry, std::string_view /*path*/, Target const& target, Error& error) {
  CheckFieldTarget(entry, target, {Target::Kind::Scene}, 1, 3, error);
  MOCHI_ERROR_IF(target.scene == nullptr, error, "DR: a scene target has no scene");
  MOCHI_ERROR_RETURN(error, nullptr);
  Real3 const gravity = target.scene->GetGravity();
  return std::make_unique<SceneGravity>(
      entry, *target.scene, DynamicArray<real>{gravity[0], gravity[1], gravity[2]});
}

/* The links of a bot prefab an entry's `bot/<bot>/links/<glob>` target selects, in prefab order. */
std::vector<BotLinkPrefab*> PrefabLinks(Entry const& entry, BotPrefab& prefab) {
  std::string_view target{entry.target.c_str(), entry.target.size()};
  for (int i = 0; i < 3; ++i) {
    std::size_t const slash = target.find('/');
    target = slash == std::string_view::npos ? std::string_view{} : target.substr(slash + 1);
  }
  std::vector<BotLinkPrefab*> selected;
  for (BotLinkPrefab& link : prefab.links) {
    if (GlobMatch(target, {link.name.c_str(), link.name.size()})) {
      selected.push_back(&link);
    }
  }
  return selected;
}

/* `body.com_offset`: moves each selected link's center of mass by the offset (link axes, m), its
   mass and inertia about the center of mass kept (mjlab's dr.body_com_offset). */
void EditLinkComOffset(
    Entry const& entry,
    Span<real const> value,
    BotPrefab& prefab,
    Error& error) {
  std::vector<BotLinkPrefab*> const links = PrefabLinks(entry, prefab);
  MOCHI_ERROR_IF(
      value.size() != 3 && value.size() != 3 * links.size(),
      error,
      "DR: body.com_offset needs an offset (3) for all selected links or one per link");
  MOCHI_ERROR_RETURN(error);
  for (std::size_t i = 0; i < links.size(); ++i) {
    BotLinkPrefab& link = *links[i];
    if (!link.mass || !link.centerOfMass) {
      MOCHI_LOG_WARNING("DR: link %s has no explicit mass properties", link.name.c_str());
      MOCHI_ERROR_SET(error, "DR: a link of body.com_offset has no explicit center of mass");
      return;
    }
    std::size_t const at = value.size() == 3 ? 0 : 3 * i;
    mochi::Real3 com = *link.centerOfMass;
    for (int k = 0; k < 3; ++k) {
      com[k] += value[at + k];
    }
    link.centerOfMass = com;
  }
}

/* `body.pseudo_inertia`: perturbs each selected link's mass properties. */
void EditLinkInertia(
    Entry const& entry,
    Span<real const> value,
    BotPrefab& prefab,
    mochi::Context& /*context*/,
    Error& error) {
  std::vector<BotLinkPrefab*> const links = PrefabLinks(entry, prefab);
  MOCHI_ERROR_IF(
      value.size() != 4 * links.size(),
      error,
      "DR: body.pseudo_inertia needs [alpha, d (3)] for each selected link");
  MOCHI_ERROR_RETURN(error);
  for (std::size_t i = 0; i < links.size(); ++i) {
    BotLinkPrefab& link = *links[i];
    if (!link.mass || !link.centerOfMass || !link.momentOfInertia) {
      MOCHI_LOG_WARNING("DR: link %s has no explicit mass properties", link.name.c_str());
      MOCHI_ERROR_SET(error, "DR: a link of body.pseudo_inertia has no mass properties");
      return;
    }
    MassProperties body;
    body.mass = *link.mass;
    for (int k = 0; k < 3; ++k) {
      body.com[k] = (*link.centerOfMass)[k];
    }
    for (int k = 0; k < 6; ++k) {
      body.inertia[k] = (*link.momentOfInertia)[k];
    }
    PseudoInertiaPerturbation perturbation;
    perturbation.alpha = value[4 * i];
    for (int k = 0; k < 3; ++k) {
      perturbation.d[k] = value[4 * i + 1 + k];
    }
    MassProperties out;
    if (!Perturb(body, perturbation, out)) {
      MOCHI_LOG_WARNING(
          "DR: link %s's perturbed mass properties are not physical", link.name.c_str());
      MOCHI_ERROR_SET(error, "DR: body.pseudo_inertia makes a link unphysical");
      return;
    }
    auto const r = [](double v) { return static_cast<real>(v); };
    link.mass = r(out.mass);
    link.centerOfMass = mochi::Real3{r(out.com[0]), r(out.com[1]), r(out.com[2])};
    link.momentOfInertia = mochi::Real6{
        r(out.inertia[0]),
        r(out.inertia[1]),
        r(out.inertia[2]),
        r(out.inertia[3]),
        r(out.inertia[4]),
        r(out.inertia[5])};
  }
}

/* `body.shape_scale`: scales each selected link's shape about its center. */
void EditLinkShapeScale(
    Entry const& entry,
    Span<real const> value,
    BotPrefab& prefab,
    mochi::Context& context,
    Error& error) {
  std::vector<BotLinkPrefab*> const links = PrefabLinks(entry, prefab);
  MOCHI_ERROR_IF(
      links.empty() || (value.size() != 1 && value.size() != links.size()) ||
          !std::all_of(value.begin(), value.end(), [](real s) { return s > 0; }),
      error,
      "DR: body.shape_scale needs one positive scale or one for each selected link");
  MOCHI_ERROR_RETURN(error);
  for (std::size_t i = 0; i < links.size(); ++i) {
    BotLinkPrefab& link = *links[i];
    MOCHI_ERROR_IF(link.shapeFile.empty(), error, "DR: a link of body.shape_scale has no shape");
    MOCHI_ERROR_RETURN(error);
    mochi::ShapeHandle const shape = context.LoadShapeFromFile(
        std::string_view{link.shapeFile.c_str(), link.shapeFile.size()},
        link.shapeScale,
        mochi::TransformRT{link.shapeRotation, link.shapeTranslation},
        error);
    Span<real const> const nodes = context.GetShapeSurfaceMesh(shape, error).coordinates;
    MOCHI_ERROR_IF(nodes.empty(), error, "DR: a link of body.shape_scale has no surface");
    MOCHI_ERROR_RETURN(error);
    std::array<double, 3> lo{nodes[0], nodes[1], nodes[2]};
    std::array<double, 3> hi = lo;
    for (std::size_t n = 0; n + 2 < nodes.size(); n += 3) {
      for (std::size_t k = 0; k < 3; ++k) {
        lo[k] = std::min<double>(lo[k], nodes[n + k]);
        hi[k] = std::max<double>(hi[k], nodes[n + k]);
      }
    }
    // A link-frame point p of the shape moves to s p + (1 - s) c.
    double const s = value[value.size() == 1 ? 0 : i];
    for (std::size_t k = 0; k < 3; ++k) {
      double const c = 0.5 * (lo[k] + hi[k]);
      link.shapeScale[k] = static_cast<real>(s * link.shapeScale[k]);
      link.shapeTranslation[k] = static_cast<real>(s * link.shapeTranslation[k] + (1.0 - s) * c);
    }
  }
}

/* `body.shape_scale` with a scale per prefab axis: scales each rigid actor of a prefab along the
   prefab's axes about its origin, keeping its mass. An actor turned from the prefab's axes (its
   rotation, its shape's or its render model's), or with an explicit inertia, which a scale along
   axes would shear, refuses it. */
void EditObjectSizePerAxis(Real3 const& s, mochi::prefab::ScenePrefab& prefab, Error& error) {
  // Turned by more than about 2e-6 rad: a vector part that is not zero.
  auto const turned = [](Quaternion const& q) {
    constexpr real kTolerance = 1e-6_r;
    return std::abs(q.data[0]) > kTolerance || std::abs(q.data[1]) > kTolerance ||
        std::abs(q.data[2]) > kTolerance;
  };
  for (mochi::prefab::RigidActorPrefab const& actor : prefab.actors.rigid) {
    MOCHI_ERROR_IF(
        turned(actor.rotation) || turned(actor.shapeRotation) ||
            turned(actor.renderModelRotation) || actor.momentOfInertia,
        error,
        "DR: body.shape_scale with a scale per axis needs actors in the prefab's axes (no "
        "rotation, shapeRotation or renderModelRotation) and no explicit momentOfInertia");
  }
  MOCHI_ERROR_RETURN(error);
  for (mochi::prefab::RigidActorPrefab& actor : prefab.actors.rigid) {
    for (int k = 0; k < 3; ++k) {
      actor.scale[k] *= s[k];
      actor.shapeTranslation[k] *= s[k];
      actor.translation[k] *= s[k];
      actor.renderModelScale[k] *= s[k];
      actor.renderModelTranslation[k] *= s[k];
      if (actor.centerOfMass) {
        (*actor.centerOfMass)[k] *= s[k];
      }
    }
    if (!actor.mass) {
      *actor.density /= s[0] * s[1] * s[2];
    }
  }
}

/* `body.shape_scale`: scales a prefab of rigid actors about its origin, keeping each
   actor's mass: by one scale, or by one per prefab axis (EditObjectSizePerAxis). */
void EditObjectSize(
    Entry const& /*entry*/,
    Span<real const> value,
    mochi::prefab::ScenePrefab& prefab,
    Error& error) {
  mochi::prefab::ActorLists& actors = prefab.actors;
  mochi::prefab::ConstraintLists unconstrained;
  unconstrained.comment = prefab.constraints.comment;
  MOCHI_ERROR_IF(
      (value.size() != 1 && value.size() != 3) ||
          !std::all_of(value.begin(), value.end(), [](real s) { return s > 0; }),
      error,
      "DR: body.shape_scale needs one positive scale, or one per prefab axis");
  MOCHI_ERROR_IF(
      !actors.articulated.empty() || !actors.soft.empty() || !actors.softSkinned.empty() ||
          !actors.rod.empty() || !actors.shell.empty() || !prefab.prefabs.empty() ||
          !(prefab.constraints == unconstrained) || !prefab.controllers.empty(),
      error,
      "DR: body.shape_scale scales only a prefab of rigid actors, without constraints or "
      "controllers");
  MOCHI_ERROR_RETURN(error);
  for (mochi::prefab::RigidActorPrefab const& actor : actors.rigid) {
    MOCHI_ERROR_IF(
        !actor.mass && !actor.density,
        error,
        "DR: an actor of body.shape_scale has neither mass nor density");
  }
  MOCHI_ERROR_RETURN(error);
  if (value.size() == 3) {
    EditObjectSizePerAxis(Real3{value[0], value[1], value[2]}, prefab, error);
    return;
  }
  real const s = value[0];
  for (mochi::prefab::RigidActorPrefab& actor : actors.rigid) {
    for (int k = 0; k < 3; ++k) {
      actor.scale[k] *= s;
      actor.shapeTranslation[k] *= s;
      actor.translation[k] *= s;
      actor.renderModelScale[k] *= s;
      actor.renderModelTranslation[k] *= s;
      if (actor.centerOfMass) {
        (*actor.centerOfMass)[k] *= s;
      }
    }
    if (actor.momentOfInertia) {
      for (int k = 0; k < 6; ++k) {
        (*actor.momentOfInertia)[k] *= s * s;
      }
    }
    if (!actor.mass) {
      *actor.density /= s * s * s;
    }
  }
}

/* The body family's prefab fields on a bot's links. */
void EditBodyPrefab(
    Entry const& entry,
    std::string_view path,
    Span<real const> value,
    BotPrefab& prefab,
    mochi::Context& context,
    Error& error) {
  if (path == "pseudo_inertia") {
    EditLinkInertia(entry, value, prefab, context, error);
  } else if (path == "com_offset") {
    EditLinkComOffset(entry, value, prefab, error);
  } else if (path == "shape_scale") {
    EditLinkShapeScale(entry, value, prefab, context, error);
  }
}

/* `bot.root_position`: a bot's root position [m], world axes, set or offset from the root's
   position when the env was built on the entry's axes (all without `axes`); its other axes and its
   rotation kept, so that entries on different axes of one root compose (say, x and y per bot,
   then a shared table height in z). */
class BotRootPosition final : public FieldApplier {
 public:
  BotRootPosition(Entry const& entry, Actor& articulated, DynamicArray<real> nominal)
      : FieldApplier{entry, 3, std::move(nominal)},
        _articulated{articulated},
        _axes{entry.axes.empty() ? DynamicArray<int32_t>{0, 1, 2} : entry.axes} {
    for (int32_t const axis : _axes) {
      Declare(&articulated, "bot.root_position", axis);
    }
  }

 private:
  void Write(Span<real const> values, Error& error) override {
    TransformRT const root = _articulated.GetRootTransform();
    Real3 position = root.GetTranslation();
    for (int32_t const axis : _axes) {
      position[axis] = values[axis];
    }
    _articulated.SetRootTransform(TransformRT{root.GetRotation(), position}, error);
  }

  Actor& _articulated;
  DynamicArray<int32_t> const _axes;
};

/* `bot.root_rotation`: a bot's root turned by a rotation vector [rad] in world axes from the root's
   rotation when the env was built (the turn after the nominal rotation); its position kept. */
class BotRootRotation final : public Applier {
 public:
  explicit BotRootRotation(Actor& articulated)
      : _articulated{articulated}, _nominal{articulated.GetRootTransform().GetRotation()} {
    _writes.push_back({.object = &articulated, .name = "bot.root_rotation", .index = -1});
  }

  void Apply(Span<real const> value, Error& error) override {
    Real3 const turn = value.size() == 1 ? Real3{value[0], value[0], value[0]}
                                         : Real3{value[0], value[1], value[2]};
    _articulated.SetRootTransform(
        TransformRT{
            Quaternion::FromRotationVector(turn) * _nominal,
            _articulated.GetRootTransform().GetTranslation()},
        error);
  }

 private:
  Actor& _articulated;
  Quaternion const _nominal;
};

std::string CheckBot(std::string_view path, Temporal temporal) {
  std::string problem = CheckNamedField("bot", path, {"root_position", "root_rotation"});
  if (problem.empty() && temporal != Temporal::Reset) {
    problem = "bot." + std::string{path} +
        " moves the bot's root, which a reset restores, so it draws at reset";
  }
  return problem;
}

std::unique_ptr<Applier>
MakeBot(Entry const& entry, std::string_view path, Target const& target, Error& error) {
  CheckFieldTarget(entry, target, {Target::Kind::Bot}, 1, 3, error);
  bool const position = path == "root_position";
  MOCHI_ERROR_IF(
      entry.operation == Operation::Scale ||
          (!position && (entry.operation != Operation::Add || !entry.axes.empty())),
      error,
      "DR: bot.root_position sets (abs) or offsets (add) the root's position; bot.root_rotation "
      "turns the root (add), all its components");
  MOCHI_ERROR_RETURN(error, nullptr);
  if (!position) {
    return std::make_unique<BotRootRotation>(*target.articulated);
  }
  Real3 const translation = target.articulated->GetRootTransform().GetTranslation();
  return std::make_unique<BotRootPosition>(
      entry,
      *target.articulated,
      DynamicArray<real>{translation[0], translation[1], translation[2]});
}

/* The body family's prefab fields on a task object. */
void EditBodyObject(
    Entry const& entry,
    std::string_view path,
    Span<real const> value,
    mochi::prefab::ScenePrefab& prefab,
    Error& error) {
  if (path == "shape_scale") {
    EditObjectSize(entry, value, prefab, error);
  }
}

constexpr std::array kBuiltinFields{
    FieldFamily{
        .name = "contact",
        .check = &CheckContact,
        .make = &MakeContact,
        .editBot = &EditSkinDamping},
    FieldFamily{
        .name = "skin_contact",
        .check = &CheckSkinContact,
        .make = &MakeSkinContact,
        .editBot = &EditSkinContact},
    FieldFamily{.name = "joint_friction", .check = &CheckJointFriction, .make = &MakeJointFriction},
    FieldFamily{.name = "joint", .check = &CheckJoint, .make = &MakeJoint},
    FieldFamily{.name = "pair_contact", .check = &CheckPairContact, .make = &MakePairContact},
    FieldFamily{
        .name = "body",
        .check = &CheckBody,
        .make = &MakeBody,
        .editBot = &EditBodyPrefab,
        .editObject = &EditBodyObject},
    FieldFamily{.name = "scene", .check = &CheckScene, .make = &MakeScene},
    FieldFamily{.name = "actuator", .check = &CheckActuator, .make = &MakeActuator},
    FieldFamily{.name = "controller", .check = &CheckController, .make = &MakeController},
    FieldFamily{.name = "filter", .check = &CheckFilter, .make = &MakeFilter},
    FieldFamily{.name = "bot", .check = &CheckBot, .make = &MakeBot},
};

constexpr std::array kBuiltinKeys{
    KeyAlias{"dr/robot/fingertip_friction", "contact.coulombFrictionCoefficient"},
    KeyAlias{
        "dr/robot/hand_link_friction_scale",
        "contact.coulombFrictionCoefficient",
        Operation::Scale},
    KeyAlias{
        "dr/robot/skin_friction_scale",
        "skin_contact.coulombFrictionCoefficient",
        Operation::Scale},
    KeyAlias{"dr/contact/*normal_damping", "contact.normalViscousDampingCoefficient"},
    KeyAlias{"dr/task/object_mass_com", "body.mass_com"},
    KeyAlias{"dr/robot/stiffness_scale", "controller.params.Kp", Operation::Scale},
    KeyAlias{"dr/robot/damping_scale", "controller.params.Kd", Operation::Scale},
    KeyAlias{"dr/robot/actuator_stiffness_scale", "actuator.stiffness", Operation::Scale},
    KeyAlias{"dr/robot/actuator_damping_scale", "actuator.damping", Operation::Scale},
    KeyAlias{"dr/robot/actuator_effort_limit_scale", "actuator.effortLimit", Operation::Scale},
    KeyAlias{
        "dr/robot/actuator_natural_damping_scale",
        "actuator.naturalDamping",
        Operation::Scale},
    KeyAlias{"dr/robot/hand_joint_inertia_scale", "joint.armature", Operation::Scale},
    KeyAlias{"dr/robot/hand_joint_offsets", "joint.position", Operation::Add},
    KeyAlias{"dr/robot/link_pseudo_inertia", "body.pseudo_inertia"},
    KeyAlias{"dr/robot/link_shape_scale", "body.shape_scale"},
    KeyAlias{"dr/task/object_size_scale", "body.shape_scale"},
    KeyAlias{"dr/joint/coulomb_friction_scale", "joint_friction.coulomb", Operation::Scale},
    KeyAlias{"dr/joint/viscous_friction_scale", "joint_friction.viscous", Operation::Scale},
};

} // namespace

void WritePairOverride(
    Scene& scene,
    ActorHandle a,
    ActorHandle b,
    ContactPairParamsOverride const& params,
    Error& error) {
  if (params == ContactPairParamsOverride{}) {
    scene.ClearContactPairParamsOverride(a, b, error);
  } else {
    scene.SetContactPairParamsOverride(a, b, params, error);
  }
}

Span<FieldFamily const> BuiltinFields() {
  return {kBuiltinFields.data(), kBuiltinFields.size()};
}

Span<KeyAlias const> BuiltinKeys() {
  return {kBuiltinKeys.data(), kBuiltinKeys.size()};
}

std::string CheckField(Entry const& entry, Span<FieldFamily const> families) {
  std::string_view const field = View(entry.field);
  std::size_t const dot = field.find('.');
  std::string_view const name = field.substr(0, dot);
  auto const family = std::ranges::find(families, name, &FieldFamily::name);
  if (dot == std::string_view::npos || family == families.end()) {
    std::string list;
    for (FieldFamily const& f : families) {
      list += (list.empty() ? "" : ", ") + std::string{f.name};
    }
    return "field '" + std::string{field} + "' is not <family>.<path> of a family: " + list;
  }
  return family->check(field.substr(dot + 1), entry.temporal);
}

std::unique_ptr<Applier> MakeFieldApplier(
    Entry const& entry,
    int32_t components,
    DynamicArray<real> nominal,
    std::function<void(Span<real const> values, Error& error)> write,
    DynamicArray<Field> writes) {
  return std::make_unique<FunctionField>(
      entry, components, std::move(nominal), std::move(write), std::move(writes));
}

void FieldValue(
    Entry const& entry,
    int32_t components,
    Span<real const> nominal,
    Span<real const> draw,
    Span<real> out,
    Error& error) {
  std::size_t const c = static_cast<std::size_t>(components);
  DynamicArray<std::size_t> axes;
  for (std::size_t k = 0; k < c; ++k) {
    if (entry.axes.empty() ||
        std::ranges::find(entry.axes, static_cast<int32_t>(k)) != entry.axes.end()) {
      axes.push_back(k);
    }
  }
  std::copy(nominal.begin(), nominal.end(), out.begin());
  std::size_t const drawn = axes.size();
  for (std::size_t t = 0; t * c < nominal.size(); ++t) {
    for (std::size_t k = 0; k < drawn; ++k) {
      std::size_t const i = t * c + axes[k];
      real const v = draw[draw.size() == 1 ? 0 : draw.size() == drawn ? k : t * drawn + k];
      switch (entry.operation) {
        case Operation::Abs:
          out[i] = v;
          break;
        case Operation::Scale:
          out[i] = nominal[i] * v;
          break;
        case Operation::Add:
          out[i] = nominal[i] + v;
          break;
      }
      MOCHI_ERROR_IF(!IsFinite(out[i]), error, "DR: a field's value is not finite");
    }
  }
}

bool ReadJsonNumbers(
    std::string_view json,
    std::string_view path,
    DynamicArray<real>& out,
    bool& array) {
  picojson::value root;
  std::string parseError;
  picojson::parse(root, json.begin(), json.end(), &parseError);
  picojson::value const* at = &root;
  for (std::string_view rest = path; parseError.empty();) {
    std::size_t const dot = rest.find('.');
    std::string const key{rest.substr(0, dot)};
    if (!at->is<picojson::object>() || !at->contains(key)) {
      return false;
    }
    at = &at->get<picojson::object>().at(key);
    if (dot == std::string_view::npos) {
      break;
    }
    rest.remove_prefix(dot + 1);
  }
  out.clear();
  array = at->is<picojson::array>();
  if (!parseError.empty() || !(at->is<double>() || array)) {
    return false;
  }
  for (picojson::value const& v : array ? at->get<picojson::array>() : picojson::array{*at}) {
    if (!v.is<double>()) {
      return false;
    }
    out.push_back(static_cast<real>(v.get<double>()));
  }
  return !out.empty();
}

std::string WithJsonNumbers(
    std::string_view overrides,
    std::string_view path,
    Span<real const> values,
    bool array) {
  picojson::value root{picojson::object{}};
  if (!overrides.empty()) {
    std::string parseError;
    picojson::parse(root, overrides.begin(), overrides.end(), &parseError);
    if (!parseError.empty() || !root.is<picojson::object>()) {
      root = picojson::value{picojson::object{}};
    }
  }
  picojson::object* at = &root.get<picojson::object>();
  for (std::string_view rest = path;;) {
    std::size_t const dot = rest.find('.');
    std::string const key{rest.substr(0, dot)};
    if (dot == std::string_view::npos) {
      picojson::array numbers;
      for (real const v : values) {
        numbers.emplace_back(static_cast<double>(v));
      }
      (*at)[key] = array ? picojson::value{numbers} : numbers.front();
      break;
    }
    picojson::value& next = (*at)[key];
    if (!next.is<picojson::object>()) {
      next = picojson::value{picojson::object{}};
    }
    at = &next.get<picojson::object>();
    rest.remove_prefix(dot + 1);
  }
  return root.serialize();
}

Entry ParseFieldEntry(
    std::string_view name,
    Temporal temporal,
    std::string_view params,
    std::string& problem) {
  problem.clear();
  Entry entry{.key = DynamicString(name), .temporal = temporal};
  picojson::value root;
  std::string parseError;
  picojson::parse(root, params.begin(), params.end(), &parseError);
  if (!parseError.empty() || !root.is<picojson::object>()) {
    problem = "params must be an object";
    return entry;
  }
  picojson::object const& o = root.get<picojson::object>();
  for (auto const& [key, value] : o) {
    if (key != "field" && key != "target" && key != "distribution" && key != "operation" &&
        key != "axes" && key != "intervalS" && key != "stream") {
      problem = "unknown param '" + key +
          "' (field, target, distribution, operation, axes, intervalS, stream)";
      return entry;
    }
  }
  auto const text = [&o](char const* key) -> std::string {
    auto const found = o.find(key);
    return found != o.end() && found->second.is<std::string>() ? found->second.get<std::string>()
                                                               : std::string{};
  };
  entry.field = DynamicString(text("field"));
  entry.target = DynamicString(text("target"));
  entry.stream = DynamicString(text("stream"));
  if (o.contains("stream") && entry.stream.empty()) {
    problem = "\"stream\" is a non-empty string";
    return entry;
  }
  std::string const operation = o.contains("operation") ? text("operation") : "abs";
  auto const distribution = o.find("distribution");
  if (entry.field.empty() || entry.target.empty() || distribution == o.end()) {
    problem = R"(needs a "field" and a "target" (strings) and a "distribution")";
    return entry;
  }
  if (operation != "abs" && operation != "scale" && operation != "add") {
    problem = R"("operation" is "abs", "scale" or "add")";
    return entry;
  }
  entry.operation = operation == "abs" ? Operation::Abs
      : operation == "scale"           ? Operation::Scale
                                       : Operation::Add;
  superdex::Error error;
  entry.distribution = Distribution::Parse(distribution->second.serialize(), error);
  if (!error.IsOK()) {
    problem = std::string{"distribution: "} + error.GetDescription();
    return entry;
  }
  if (auto const axes = o.find("axes"); axes != o.end()) {
    std::vector<double> indices;
    bool const ok = ReadNumbers(axes->second, indices) && !indices.empty() &&
        std::ranges::all_of(indices, [](double i) { return i >= 0.0 && i == std::floor(i); });
    if (!ok) {
      problem = "\"axes\" is a non-empty list of component indices";
      return entry;
    }
    for (double const i : indices) {
      entry.axes.push_back(static_cast<int32_t>(i));
    }
  }
  auto const interval = o.find("intervalS");
  std::vector<double> range;
  bool const intervalOk = interval != o.end() && ReadNumbers(interval->second, range, 2) &&
      0.0 < range[0] && range[0] <= range[1];
  if (intervalOk) {
    entry.intervalS = {range[0], range[1]};
  }
  if ((temporal == Temporal::Interval) != (interval != o.end()) ||
      (interval != o.end() && !intervalOk)) {
    problem = "an interval event, and only it, has \"intervalS\": [lo, hi] with 0 < lo <= hi";
  }
  return entry;
}

} // namespace superdex::lab::dr
