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

#include <superdex_robotics/sensors/sensor_base.h>
#include <superdex_robotics/sensors/sensor_random_params.h>

#include <cstdint>
#include <string_view>

namespace superdex::robotics {

struct SensorSceneStateParams {
  /* Actors to capture, by name: rigid actors and articulation links; an articulated actor stands
   * for its links. Empty captures every live rigid actor and articulation link in the scene. */
  DynamicArray<DynamicString> actors;

  /* Time between triggers [ms]; zero captures at every graph step. */
  double periodMs = 0.0;

  /* Time of the first trigger after the reset [ms], in [0, periodMs). */
  double phaseMs = 0.0;

  /* Draw the phase of each episode uniformly in [0, periodMs) from the episode seed and the node's
   * stream key (random.processKey, else its graph name), in place of phaseMs. */
  bool randomPhase = false;
  SensorRandomParams random;

  MOCHI_STRUCT_BEGIN(superdex::robotics::SensorSceneStateParams)
  MOCHI_FIELD(actors) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_FIELD(periodMs) MOCHI_ATTRIBUTE(Units("ms"));
  MOCHI_FIELD(phaseMs) MOCHI_ATTRIBUTE(Units("ms"));
  MOCHI_FIELD(randomPhase) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_FIELD(random) MOCHI_ATTRIBUTE(NoSerializeDefaults);
  MOCHI_STRUCT_END()
};

/* @brief The world poses of a scene's actors, sampled by a periodic trigger: a source for anything
 * that shows the scene later, such as a camera that renders it after a delay.
 *
 * Triggers fall at phase + k period of graph time, which starts at zero at the graph's reset.
 * The graph step that reaches a trigger (the first whose time is at or after it, within the
 * sensors' rounding tolerance) samples the scene. The capture time is the trigger's (at most
 * the graph step's time), and the publication time is the graph step's time. Both step fields
 * identify that graph step. The first step after a reset publishes the scene as it is. A trigger
 * period shorter than the graph step publishes the latest trigger of each step.
 *
 * The output is a PoseList `[actors, 7]`: each actor's GetRootTransform(), position then
 * quaternion (x, y, z, w). An all-actor capture refreshes on Build() or after
 * MarkSceneActorsChanged(). Old samples drop and new rows keep the trigger plan. Named actors
 * resolve at init and must stay live. */
class MOCHI_API SensorSceneState final : public SensorBase {
 public:
  using Params = SensorSceneStateParams;

  static constexpr std::string_view TypeName() {
    return "SENSOR_SCENE_STATE";
  }

  /* @brief Construct from @p paramArgs: a params file path or inline JSON; empty for the defaults.
   * The actor is ignored: the sensor reads its graph's scene. */
  SensorSceneState(Actor* actor, std::string_view paramArgs, superdex::Error& error);
  explicit SensorSceneState(Params const& params, superdex::Error& error);

  [[nodiscard]] std::string_view GetTypeName() const override {
    return TypeName();
  }

  [[nodiscard]] SensorStepResult Step(StepTime const& now, superdex::Error& error) override;

  /* @brief 1000 / periodMs, or zero (unknown) when it captures at every graph step. */
  [[nodiscard]] double GetPublicationFrequencyHzEstimate() const override;

  [[nodiscard]] Params const& GetParams() const {
    return _params;
  }

  /* @brief Set the params before the graph resets; the actors take effect at initialization. */
  void SetParams(Params const& params, superdex::Error& error);

 private:
  [[nodiscard]] SensorFormat InitSensor(SensorScope const& scope, superdex::Error& error) override;
  bool RefreshSceneActors(superdex::Error& error) override;
  void SetActors(Span<Actor const* const> actors);
  void ResetSensor() override;
  bool Publish(StepTime const& now, double triggerTime, superdex::Error& error);

  Params _params;
  Scene const* _scene = nullptr;
  DynamicArray<ActorHandle> _actors;
  DynamicArray<float> _values;
  double _phaseMs = 0.0;
  int64_t _lastTrigger = -1;
  bool _published = false;
};

} // namespace superdex::robotics
