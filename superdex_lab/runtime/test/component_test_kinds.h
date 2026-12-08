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

#include <mochi_core/utils/reflection.h>
#include <mochi_physics/mochi_physics.h>

#include <cmath>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <vector>

/* The component kinds the component tests bind ("lifter", "outcome", "nan", "clock", "poison",
   "idle", "objectless", "aim", "height_sensor", "decision_counter", "restorer",
   "restoring_command", "restore_probe") and their params. */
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
  return kinds;
}();

inline CommandSpec Spec(std::string name, std::string kind, std::string params) {
  return {.name = std::move(name), .kind = std::move(kind), .params = std::move(params)};
}

} // namespace superdex::lab::test
