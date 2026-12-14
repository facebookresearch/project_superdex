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

#include <superdex_lab/component.h>
#include <superdex_lab/lab_kinds.h>
#include <superdex_lab/task_env_config.h>

#include <superdex_recorder/frame_bank.h>
#include <superdex_robotics/controllers/controller_base.h>

#include <mochi_core/utils/reflection.h>
#include <mochi_physics/mochi_physics.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <vector>

/* The component kinds the component tests bind ("lifter", "outcome", "nan", "clock", "poison",
   "idle", "objectless", "aim", "height_sensor", "decision_counter", "restorer",
   "restoring_command", "restore_probe", "controller_probe", "pair_switch", "dr_reader",
   "sense_reader", "slider", "tilt", "replayer", "replaying_command") and their params. */
namespace superdex::lab::test {

/* Lifter's params. */
struct LifterParams {
  std::string object = "cube";
  double dz = 0.0;
  std::string read;
  int index = 0;

  MOCHI_STRUCT_BEGIN(superdex::lab::test::LifterParams)
  MOCHI_FIELD(object)
  MOCHI_FIELD(dz)
  MOCHI_FIELD(read)
  MOCHI_FIELD(index)
  MOCHI_STRUCT_END()
};

/* The params of a kind whose object has no default. */
struct AimParams {
  std::string object;

  MOCHI_STRUCT_BEGIN(superdex::lab::test::AimParams)
  MOCHI_FIELD(object)
  MOCHI_STRUCT_END()
};

/* Restorer's params. */
struct RestorerParams {
  bool skipPoseDr = false;

  MOCHI_STRUCT_BEGIN(superdex::lab::test::RestorerParams)
  MOCHI_FIELD(skipPoseDr)
  MOCHI_STRUCT_END()
};

/* ControllerProbe's params. */
struct ControllerProbeParams {
  std::string controller;

  MOCHI_STRUCT_BEGIN(superdex::lab::test::ControllerProbeParams)
  MOCHI_FIELD(controller)
  MOCHI_STRUCT_END()
};

/* PairSwitch's params. */
struct PairSwitchParams {
  std::string body = "cube";
  std::string other;
  int episode = 0;
  double friction = 0.25;
  bool clear = false;
  bool same = false;
  int decision = 0;

  MOCHI_STRUCT_BEGIN(superdex::lab::test::PairSwitchParams)
  MOCHI_FIELD(body)
  MOCHI_FIELD(other)
  MOCHI_FIELD(episode)
  MOCHI_FIELD(friction)
  MOCHI_FIELD(clear)
  MOCHI_FIELD(same)
  MOCHI_FIELD(decision)
  MOCHI_STRUCT_END()
};

/* Slider's params. */
struct SliderParams {
  std::string object = "cube";
  int decision = 1;
  double dx = 0.0;
  bool atRest = false;

  MOCHI_STRUCT_BEGIN(superdex::lab::test::SliderParams)
  MOCHI_FIELD(object)
  MOCHI_FIELD(decision)
  MOCHI_FIELD(dx)
  MOCHI_FIELD(atRest)
  MOCHI_STRUCT_END()
};

/* Tilt's params. */
struct TiltParams {
  std::vector<double> gravity;

  MOCHI_STRUCT_BEGIN(superdex::lab::test::TiltParams)
  MOCHI_FIELD(gravity)
  MOCHI_STRUCT_END()
};

/* DrReader's params. */
struct DrReaderParams {
  std::string feature;
  int width = 1;

  MOCHI_STRUCT_BEGIN(superdex::lab::test::DrReaderParams)
  MOCHI_FIELD(feature)
  MOCHI_FIELD(width)
  MOCHI_STRUCT_END()
};

using superdex::lab::Component;

/* A test component: counts its Resets, Updates and Advances over the env's life (in members, as a
   reset clears outputs), lifts `object` by `dz` in each Advance, publishes a goal pose 0.2 m above
   the object at each reset, and reports value `index` of feature "read" (when named) at each reset
   and after each Advance. */
class Lifter final : public Component {
 public:
  static std::unique_ptr<Component> Make(BindContext& ctx) {
    auto const p = ctx.Params<test::LifterParams>();
    auto lifter = std::make_unique<Lifter>();
    lifter->_object = ctx.Object(p.object);
    lifter->_translation = ctx.Feature(p.object + ".translation_from_base");
    lifter->_rotation = ctx.Feature(p.object + ".rotation_from_base.quat");
    lifter->_dz = static_cast<float>(p.dz);
    if (!p.read.empty()) {
      lifter->_read = ctx.Feature(p.read);
    }
    lifter->_index = p.index;
    lifter->_updates = ctx.Output("updates", 1);
    lifter->_advances = ctx.Output("advances", 1);
    lifter->_resets = ctx.Output("resets", 1);
    lifter->_readOut = ctx.Output("read", 1);
    lifter->_goal = ctx.Output("goal", 7, /*isPose*/ true);
    return ctx.Failed() ? nullptr : std::move(lifter);
  }

  void Reset(StepContext& ctx) override {
    ++_resetCount;
    WriteCounts(ctx);
    mochi::TransformRT const object = Read(ctx);
    mochi::Span<float> const goal = ctx.Output(_goal);
    for (int i = 0; i < 3; ++i) {
      goal[i] = static_cast<float>(object.GetTranslation()[i]) + (i == 2 ? 0.2f : 0.0f);
    }
    goal[3] = object.GetRotation().data[0];
    goal[4] = object.GetRotation().data[1];
    goal[5] = object.GetRotation().data[2];
    goal[6] = object.GetRotation().data[3];
    WriteRead(ctx);
  }

  void Update(StepContext& ctx) override {
    ++_updateCount;
    WriteCounts(ctx);
  }

  void Advance(StepContext& ctx) override {
    ++_advanceCount;
    WriteCounts(ctx);
    if (_dz > 0.0f) {
      mochi::TransformRT pose = Read(ctx);
      pose.SetTranslation(
          pose.GetTranslation() + mochi::Real3{0_r, 0_r, static_cast<mochi::real>(_dz)});
      ctx.Place(_object, pose);
    }
    WriteRead(ctx);
  }

  void WriteCounts(StepContext& ctx) const {
    ctx.Output(_resets)[0] = static_cast<float>(_resetCount);
    ctx.Output(_updates)[0] = static_cast<float>(_updateCount);
    ctx.Output(_advances)[0] = static_cast<float>(_advanceCount);
  }

  void WriteRead(StepContext& ctx) const {
    if (_read >= 0) {
      ctx.Output(_readOut)[0] = ctx.Feature(_read)[_index];
    }
  }

  mochi::TransformRT Read(StepContext& ctx) const {
    mochi::Span<float const> const p = ctx.Feature(_translation);
    mochi::Span<float const> const q = ctx.Feature(_rotation);
    return mochi::TransformRT{
        mochi::Quaternion(q[0], q[1], q[2], q[3]), mochi::Real3{p[0], p[1], p[2]}};
  }

 private:
  int _object = -1;
  int _translation = -1;
  int _rotation = -1;
  float _dz = 0.0f;
  int _read = -1;
  int _index = 0;
  int _updates = -1;
  int _advances = -1;
  int _resets = -1;
  int _readOut = -1;
  int _goal = -1;
  int _resetCount = 0;
  int _updateCount = 0;
  int _advanceCount = 0;
};

/* A test component: copies `task.outcome` into its output "seen" at each reset. */
class OutcomeReader final : public Component {
 public:
  static std::unique_ptr<Component> Make(BindContext& ctx) {
    auto reader = std::make_unique<OutcomeReader>();
    reader->_outcome = ctx.Feature("task.outcome");
    reader->_seen = ctx.Output("seen", 2);
    return ctx.Failed() ? nullptr : std::move(reader);
  }

  void Reset(StepContext& ctx) override {
    mochi::Span<float const> const outcome = ctx.Feature(_outcome);
    std::copy(outcome.begin(), outcome.end(), ctx.Output(_seen).begin());
  }

 private:
  int _outcome = -1;
  int _seen = -1;
};

/* A test component: adds each Update's time to its output "time", which it writes nowhere else. */
class Clock final : public Component {
 public:
  static std::unique_ptr<Component> Make(BindContext& ctx) {
    auto clock = std::make_unique<Clock>();
    clock->_time = ctx.Output("time", 1);
    return ctx.Failed() ? nullptr : std::move(clock);
  }

  void Update(StepContext& ctx) override {
    ctx.Output(_time)[0] += static_cast<float>(ctx.Dt());
  }

 private:
  int _time = -1;
};

/* A test component: writes NaN to its output "value" at each reset. */
class NanWriter final : public Component {
 public:
  static std::unique_ptr<Component> Make(BindContext& ctx) {
    auto writer = std::make_unique<NanWriter>();
    writer->_value = ctx.Output("value", 1);
    return ctx.Failed() ? nullptr : std::move(writer);
  }

  void Reset(StepContext& ctx) override {
    ctx.Output(_value)[0] = std::numeric_limits<float>::quiet_NaN();
  }

 private:
  int _value = -1;
};

/* Replayer's params. */
struct ReplayerParams {
  int width = 0;
  int rows = 2;

  MOCHI_STRUCT_BEGIN(superdex::lab::test::ReplayerParams)
  MOCHI_FIELD(width)
  MOCHI_FIELD(rows)
  MOCHI_STRUCT_END()
};

/* A test component: at each reset, queues `rows` replayed actions of `width` values each, row r
   holding 0.25 * (r + 1) everywhere (StepContext::ReplayActions). */
class Replayer final : public Component {
 public:
  static std::unique_ptr<Component> Make(BindContext& ctx) {
    auto const p = ctx.Params<test::ReplayerParams>();
    auto replayer = std::make_unique<Replayer>();
    for (int r = 0; r < p.rows; ++r) {
      replayer->_rows.insert(replayer->_rows.end(), p.width, 0.25f * static_cast<float>(r + 1));
    }
    return ctx.Failed() ? nullptr : std::move(replayer);
  }

  void Reset(StepContext& ctx) override {
    ctx.ReplayActions({_rows.data(), _rows.size()});
  }

 private:
  std::vector<float> _rows;
};

/* The bank Restorer binds, set before an env is built. */
inline std::shared_ptr<superdex::recorder::FrameBank const> gBank;

/* A test component: restores frame 0 of gBank at each reset, keeping the frame's placement over the
   pose DR with skipPoseDr. */
class Restorer final : public Component {
 public:
  static std::unique_ptr<Component> Make(BindContext& ctx) {
    auto const p = ctx.Params<test::RestorerParams>();
    auto restorer = std::make_unique<Restorer>();
    restorer->_bank = ctx.Frames(gBank, /*expectDifferentDr*/ false, p.skipPoseDr);
    return ctx.Failed() ? nullptr : std::move(restorer);
  }

  void Reset(StepContext& ctx) override {
    ctx.Restore(_bank, 0, 0);
  }

 private:
  int _bank = -1;
};

/* A test command: at each reset, outputs "restored" (1 when the reset restored a frame) and
   "gravity" (the restored episode's recorded gravity in base axes, or NaN when there is none). */
class RestoreProbe final : public Component {
 public:
  static std::unique_ptr<Component> Make(BindContext& ctx) {
    auto probe = std::make_unique<RestoreProbe>();
    probe->_restored = ctx.Output("restored", 1);
    probe->_gravity = ctx.Output("gravity", 3);
    return ctx.Failed() ? nullptr : std::move(probe);
  }

  void Reset(StepContext& ctx) override {
    ctx.Output(_restored)[0] = ctx.Restored() ? 1.0f : 0.0f;
    std::optional<mochi::Real3> const gravity = ctx.RestoredGravity();
    for (int i = 0; i < 3; ++i) {
      ctx.Output(_gravity)[i] =
          gravity ? static_cast<float>((*gravity)[i]) : std::numeric_limits<float>::quiet_NaN();
    }
  }

 private:
  int _restored = -1;
  int _gravity = -1;
};

/* A test component that pushes the cube with a NaN velocity in its Advance after decision 1. */
class Poison final : public Component {
 public:
  static std::unique_ptr<Component> Make(BindContext& ctx) {
    auto poison = std::make_unique<Poison>();
    poison->_cube = ctx.Object("cube");
    return ctx.Failed() ? nullptr : std::move(poison);
  }
  void Reset(StepContext& /*ctx*/) override {
    _decisions = 0;
  }
  void Advance(StepContext& ctx) override {
    if (++_decisions == 1) {
      ctx.Push(_cube, mochi::Real3{std::numeric_limits<mochi::real>::quiet_NaN(), 0_r, 0_r});
    }
  }

 private:
  int _cube = -1;
  int _decisions = 0;
};

/* A test component that does nothing. */
inline std::unique_ptr<Component> MakeIdle(BindContext& /*ctx*/) {
  return std::make_unique<Component>();
}

/* A test component that asks for a pose class without an object. */
inline std::unique_ptr<Component> MakeObjectless(BindContext& ctx) {
  (void)ctx.PoseClass(-1, "x");
  return ctx.Failed() ? nullptr : std::make_unique<Component>();
}

/* A component whose kind requires its `object` param. */
inline std::unique_ptr<Component> MakeAim(BindContext& ctx) {
  (void)ctx.Params<test::AimParams>({"object"});
  return ctx.Failed() ? nullptr : std::make_unique<Component>();
}

/* A test component: in Sense, publishes the cube's height as output "z". */
class HeightSensor final : public Component {
 public:
  static std::unique_ptr<Component> Make(BindContext& ctx) {
    auto sensor = std::make_unique<HeightSensor>();
    sensor->_translation = ctx.Feature("cube.translation_from_base");
    sensor->_z = ctx.Output("z", 1);
    return ctx.Failed() ? nullptr : std::move(sensor);
  }

  void Sense(StepContext& ctx) override {
    ctx.Output(_z)[0] = ctx.Feature(_translation)[2];
  }

 private:
  int _translation = -1;
  int _z = -1;
};

/* A test component that counts its episode's decisions: in Sense it adds one to its count and
   writes it to output "sensed", the decision's index from 1; in Update it writes the count to
   output "updated" (0 at a reset's Update); a reset writes 0 to both. It reads no physics, so a
   reader of either output shows exactly which decision's hook wrote what it read. */
class DecisionCounter final : public Component {
 public:
  static std::unique_ptr<Component> Make(BindContext& ctx) {
    auto counter = std::make_unique<DecisionCounter>();
    counter->_sensed = ctx.Output("sensed", 1);
    counter->_updated = ctx.Output("updated", 1);
    return ctx.Failed() ? nullptr : std::move(counter);
  }

  void Reset(StepContext& ctx) override {
    _count = 0;
    ctx.Output(_sensed)[0] = 0.0f;
    ctx.Output(_updated)[0] = 0.0f;
  }

  void Sense(StepContext& ctx) override {
    ctx.Output(_sensed)[0] = static_cast<float>(++_count);
  }

  void Update(StepContext& ctx) override {
    ctx.Output(_updated)[0] = static_cast<float>(_count);
  }

 private:
  int _sensed = -1;
  int _updated = -1;
  int _count = 0;
};

/* A test command: at each reset, outputs "dofs", the number of DOFs controller `controller` (by
   its scene entry name) drives. */
class ControllerProbe final : public Component {
 public:
  static std::unique_ptr<Component> Make(BindContext& ctx) {
    auto const p = ctx.Params<test::ControllerProbeParams>();
    auto probe = std::make_unique<ControllerProbe>();
    probe->_controller = ctx.Controller(p.controller);
    probe->_dofs = ctx.Output("dofs", 1);
    return ctx.Failed() ? nullptr : std::move(probe);
  }

  void Reset(StepContext& ctx) override {
    robotics::ControllerBase const* const controller = ctx.Controller(_controller);
    ctx.Output(_dofs)[0] =
        controller != nullptr ? static_cast<float>(controller->GetControlledDofs().size()) : -1.0f;
  }

 private:
  int _controller = -1;
  int _dofs = -1;
};

/* A test command: in the Reset of episode `episode` (with `decision` k > 0, in the Advance of the
   episode's k-th decision instead), sets the Coulomb friction of the contact pairs of `body` and
   `other` to `friction` and their friction falloff velocity to 0.001, then with `clear` clears
   them; with `same`, names `body` as both bodies. */
class PairSwitch final : public Component {
 public:
  static std::unique_ptr<Component> Make(BindContext& ctx) {
    auto const p = ctx.Params<test::PairSwitchParams>();
    auto pairs = std::make_unique<PairSwitch>();
    pairs->_body = ctx.ContactBody(p.body);
    pairs->_other = p.same ? pairs->_body : ctx.ContactBody(p.other);
    pairs->_episode = p.episode;
    pairs->_friction = static_cast<mochi::real>(p.friction);
    pairs->_clear = p.clear;
    pairs->_decision = p.decision;
    return ctx.Failed() ? nullptr : std::move(pairs);
  }

  void Reset(StepContext& ctx) override {
    _advances = 0;
    if (_decision == 0) {
      Switch(ctx);
    }
  }

  void Advance(StepContext& ctx) override {
    if (++_advances == _decision) {
      Switch(ctx);
    }
  }

 private:
  void Switch(StepContext& ctx) const {
    if (ctx.Episode() != _episode) {
      return;
    }
    mochi::ContactPairParamsOverride params;
    params.coulombFrictionCoefficient = _friction;
    params.frictionFalloffVel = 1e-3_r;
    ctx.SetContactPair(_body, _other, params);
    if (_clear) {
      ctx.ClearContactPair(_body, _other);
    }
  }

  int _body = -1;
  int _other = -1;
  int64_t _episode = 0;
  mochi::real _friction = 0;
  bool _clear = false;
  int _decision = 0;
  int _advances = 0;
};

/* A test command: in the Advance of the episode's `decision`-th decision, places task object
   `object` `dx` (m) along the base's x axis from where it is, with PlaceOptions::staticAtRest
   `atRest`. */
class Slider final : public Component {
 public:
  static std::unique_ptr<Component> Make(BindContext& ctx) {
    auto const p = ctx.Params<test::SliderParams>();
    auto slider = std::make_unique<Slider>();
    slider->_object = ctx.Object(p.object);
    slider->_translation = ctx.Feature(p.object + ".translation_from_base");
    slider->_rotation = ctx.Feature(p.object + ".rotation_from_base.quat");
    slider->_decision = p.decision;
    slider->_dx = static_cast<mochi::real>(p.dx);
    slider->_atRest = p.atRest;
    return ctx.Failed() ? nullptr : std::move(slider);
  }

  void Reset(StepContext& /*ctx*/) override {
    _advances = 0;
  }

  void Advance(StepContext& ctx) override {
    if (++_advances != _decision) {
      return;
    }
    mochi::Span<float const> const p = ctx.Feature(_translation);
    mochi::Span<float const> const q = ctx.Feature(_rotation);
    ctx.Place(
        _object,
        mochi::TransformRT{
            mochi::Quaternion(q[0], q[1], q[2], q[3]), mochi::Real3{p[0] + _dx, p[1], p[2]}},
        PlaceOptions{.staticAtRest = _atRest});
  }

 private:
  int _object = -1;
  int _translation = -1;
  int _rotation = -1;
  int _decision = 1;
  mochi::real _dx = 0;
  bool _atRest = false;
  int _advances = 0;
};

/* A test command: sets the scene's gravity to `gravity` (m/s², base axes) at each reset. */
class Tilt final : public Component {
 public:
  static std::unique_ptr<Component> Make(BindContext& ctx) {
    auto const p = ctx.Params<test::TiltParams>();
    if (p.gravity.size() != 3) {
      ctx.Fail("gravity takes 3 values");
    }
    auto tilt = std::make_unique<Tilt>();
    for (std::size_t i = 0; i < 3 && i < p.gravity.size(); ++i) {
      tilt->_gravity[static_cast<int>(i)] = static_cast<mochi::real>(p.gravity[i]);
    }
    return ctx.Failed() ? nullptr : std::move(tilt);
  }

  void Reset(StepContext& ctx) override {
    ctx.SetGravity(_gravity);
  }

 private:
  mochi::Real3 _gravity{};
};

/* A test event: at each reset, copies feature `feature` into its output "values", `width` wide. */
class DrReader final : public Component {
 public:
  static std::unique_ptr<Component> Make(BindContext& ctx) {
    auto const p = ctx.Params<test::DrReaderParams>();
    auto reader = std::make_unique<DrReader>();
    reader->_feature = ctx.Feature(p.feature);
    reader->_values = ctx.Output("values", p.width);
    return ctx.Failed() ? nullptr : std::move(reader);
  }

  void Reset(StepContext& ctx) override {
    mochi::Span<float const> const feature = ctx.Feature(_feature);
    mochi::Span<float> const values = ctx.Output(_values);
    std::copy_n(feature.begin(), std::min(feature.size(), values.size()), values.begin());
  }

 private:
  int _feature = -1;
  int _values = -1;
};

/* A test command: in each Sense, copies feature `feature`, read through SenseFeature (a record
   feature such as a contact force may be one), into its output "values", `width` wide (DrReader's
   params). */
class SenseReader final : public Component {
 public:
  static std::unique_ptr<Component> Make(BindContext& ctx) {
    auto const p = ctx.Params<test::DrReaderParams>();
    auto reader = std::make_unique<SenseReader>();
    reader->_feature = ctx.SenseFeature(p.feature);
    reader->_values = ctx.Output("values", p.width);
    return ctx.Failed() ? nullptr : std::move(reader);
  }

  void Sense(StepContext& ctx) override {
    mochi::Span<float const> const feature = ctx.Feature(_feature);
    mochi::Span<float> const values = ctx.Output(_values);
    std::copy_n(feature.begin(), std::min(feature.size(), values.size()), values.begin());
  }

 private:
  int _feature = -1;
  int _values = -1;
};

inline LabKinds const kTestKinds = [] {
  LabKinds kinds;
  kinds.Register(ComponentKind{.name = "lifter", .make = &Lifter::Make});
  kinds.Register(ComponentKind{.name = "outcome", .make = &OutcomeReader::Make});
  kinds.Register(ComponentKind{.name = "nan", .make = &NanWriter::Make});
  kinds.Register(ComponentKind{.name = "clock", .make = &Clock::Make});
  kinds.Register(ComponentKind{.name = "poison", .make = &Poison::Make});
  kinds.Register(ComponentKind{.name = "idle", .make = &MakeIdle});
  kinds.Register(ComponentKind{.name = "objectless", .make = &MakeObjectless});
  kinds.Register(ComponentKind{.name = "aim", .make = &MakeAim});
  kinds.Register(ComponentKind{.name = "height_sensor", .make = &HeightSensor::Make});
  kinds.Register(ComponentKind{.name = "decision_counter", .make = &DecisionCounter::Make});
  kinds.Register(
      ComponentKind{.name = "restorer", .make = &Restorer::Make, /*event*/ .event = true});
  kinds.Register(ComponentKind{.name = "restoring_command", .make = &Restorer::Make});
  kinds.Register(ComponentKind{.name = "restore_probe", .make = &RestoreProbe::Make});
  kinds.Register(ComponentKind{.name = "controller_probe", .make = &ControllerProbe::Make});
  kinds.Register(ComponentKind{.name = "pair_switch", .make = &PairSwitch::Make});
  kinds.Register(ComponentKind{.name = "dr_reader", .make = &DrReader::Make, .event = true});
  kinds.Register(ComponentKind{.name = "sense_reader", .make = &SenseReader::Make});
  kinds.Register(ComponentKind{.name = "slider", .make = &Slider::Make});
  kinds.Register(ComponentKind{.name = "tilt", .make = &Tilt::Make});
  kinds.Register(
      ComponentKind{.name = "replayer", .make = &Replayer::Make, /*event*/ .event = true});
  kinds.Register(ComponentKind{.name = "replaying_command", .make = &Replayer::Make});
  return kinds;
}();

inline CommandSpec Spec(std::string name, std::string kind, std::string params) {
  return {.name = std::move(name), .kind = std::move(kind), .params = std::move(params)};
}

} // namespace superdex::lab::test
