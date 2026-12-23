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

#include <superdex_robotics/sensors/sensor_scene_state.h>

#include <superdex_robotics/domain_randomization/derive.h>
#include <superdex_robotics/domain_randomization/random.h>
#include <superdex_robotics/utils/file_utils.h>

#include <algorithm>
#include <cmath>
#include <string>

using namespace mochi;
using namespace superdex::robotics;

namespace {

/* Every rigid actor and articulation link of the scene, in the scene's order. */
DynamicArray<Actor const*> AllActors(Scene const& scene) {
  DynamicArray<Actor const*> actors;
  scene.ForEachActor([&](Actor const* actor) {
    if (actor->IsNestedLinkActor() || actor->GetType() == ActorType::Rigid) {
      actors.push_back(actor);
    }
  });
  return actors;
}

/* The named actors: rigid actors and links as themselves, an articulated actor as its links. */
DynamicArray<Actor const*>
NamedActors(Scene const& scene, Span<DynamicString const> names, Error& error) {
  DynamicArray<Actor const*> actors;
  for (DynamicString const& name : names) {
    Actor const* found = nullptr;
    scene.ForEachActor([&](Actor const* actor) {
      if (found == nullptr && name == actor->GetName()) {
        found = actor;
      }
    });
    if (found == nullptr) {
      MOCHI_LOG_ERROR("SensorSceneState: the scene has no actor '%s'", name.c_str());
      MOCHI_ERROR_SET(error, "SensorSceneState names an actor the scene lacks; see the log");
      return {};
    }
    if (found->GetType() == ActorType::Articulated && !found->IsNestedLinkActor()) {
      for (ActorHandle const link : found->GetNestedLinkActors(error)) {
        actors.push_back(scene.GetActor(link));
      }
    } else if (found->IsNestedLinkActor() || found->GetType() == ActorType::Rigid) {
      actors.push_back(found);
    } else {
      MOCHI_LOG_ERROR("SensorSceneState: '%s' is not rigid or articulated", name.c_str());
      MOCHI_ERROR_SET(error, "SensorSceneState captures rigid and articulated actors only");
      return {};
    }
  }
  return actors;
}

/* Build the row labels in the same order as the captured actor handles. */
SensorFormat MakePoseFormat(Span<Actor const* const> actors) {
  SensorAxis rows{.name = "actor"};
  for (Actor const* actor : actors) {
    rows.labels.emplace_back(actor->GetName());
  }
  return {
      .kind = DynamicString(kSensorFormatKindPoseList),
      .shape = {static_cast<SensorDimension>(actors.size()), kPoseListRowFloats},
      .axes =
          {std::move(rows),
           {.name = "pose_component",
            .labels = {"x", "y", "z", "qx", "qy", "qz", "qw"},
            .units = {"m", "m", "m", "1", "1", "1", "1"}}},
  };
}

/* Trigger slack [s] for graph time summed from dt: 1 ns plus 1e-7 of the time (a float dt drifts up
 * to 6e-8 of it). Tighter than kSensorTimeToleranceSec, so a trigger just after a step lands on the
 * next step, as the reference capture clock does. */
double TriggerTolerance(double t) {
  return 1e-9 + 1e-7 * std::abs(t);
}

} // namespace

SensorSceneState::SensorSceneState(Actor* actor, std::string_view paramArgs, Error& error)
    : SensorBase(actor, error) {
  SetParams(LoadParamsFromPathOrJson<Params>(paramArgs, error), error);
}

SensorSceneState::SensorSceneState(Params const& params, Error& error) : SensorBase(error) {
  SetParams(params, error);
}

void SensorSceneState::SetParams(Params const& params, Error& error) {
  MOCHI_ERROR_RETURN(error);
  MOCHI_ERROR_IF_NOT(
      std::isfinite(params.periodMs) && params.periodMs >= 0.0,
      error,
      "SensorSceneState periodMs must be finite and nonnegative");
  MOCHI_ERROR_IF_NOT(
      std::isfinite(params.phaseMs) && params.phaseMs >= 0.0 &&
          (params.phaseMs < params.periodMs || params.phaseMs == 0.0),
      error,
      "SensorSceneState phaseMs must lie in [0, periodMs)");
  MOCHI_ERROR_IF(
      params.randomPhase && params.periodMs == 0.0,
      error,
      "SensorSceneState randomPhase needs a positive periodMs");
  MOCHI_ERROR_RETURN(error);
  _params = params;
}

double SensorSceneState::GetPublicationFrequencyHzEstimate() const {
  return _params.periodMs > 0.0 ? 1000.0 / _params.periodMs : 0.0;
}

SensorFormat SensorSceneState::InitSensor(SensorScope const& scope, Error& error) {
  MOCHI_ERROR_IF_NOT(Inputs().empty(), error, "SensorSceneState takes no inputs");
  MOCHI_ERROR_IF(scope.scene == nullptr, error, "SensorSceneState needs its graph's scene");
  MOCHI_ERROR_RETURN(error, {});
  DynamicArray<Actor const*> const actors = _params.actors.empty()
      ? AllActors(*scope.scene)
      : NamedActors(*scope.scene, MakeConstSpan(_params.actors), error);
  MOCHI_ERROR_RETURN(error, {});
  _scene = scope.scene;
  SetActors(MakeConstSpan(actors));
  ResetSensor();
  return MakePoseFormat(MakeConstSpan(actors));
}

bool SensorSceneState::RefreshSceneActors(Error& error) {
  if (!_params.actors.empty()) {
    return false;
  }
  auto const actors = AllActors(*_scene);
  auto const& labels = GetFormat().axes[0].labels;
  bool sameLayout = actors.size() == _actors.size();
  for (std::size_t row = 0; sameLayout && row < actors.size(); ++row) {
    Actor const& actor = *actors[row];
    sameLayout = actor.GetHandle() == _actors[row] && labels[row] == actor.GetName();
  }
  if (sameLayout) {
    return false;
  }
  PrepareOutput(MakePoseFormat(MakeConstSpan(actors)), error);
  MOCHI_ERROR_RETURN(error, false);
  SetActors(MakeConstSpan(actors));
  return true;
}

void SensorSceneState::SetActors(Span<Actor const* const> actors) {
  _actors.clear();
  _actors.reserve(actors.size());
  for (Actor const* actor : actors) {
    _actors.push_back(actor->GetHandle());
  }
  _values.resize(actors.size() * kPoseListRowFloats);
}

void SensorSceneState::ResetSensor() {
  _lastTrigger = -1;
  _published = false;
  _phaseMs = _params.phaseMs;
  if (_params.randomPhase) {
    uint64_t state = Derive(
        EpisodeSeed(_params.random.episodeSeed), SensorStreamKey(_params.random, GraphName()));
    _phaseMs = Uniform(state, 0.0, _params.periodMs);
  }
}

bool SensorSceneState::Publish(StepTime const& now, double triggerTime, Error& error) {
  for (std::size_t a = 0; a < _actors.size(); ++a) {
    Actor const* const actor = _scene->GetActor(_actors[a]);
    MOCHI_ERROR_IF(
        actor == nullptr,
        error,
        "SensorSceneState: an actor it captures was destroyed; rebuild the graph");
    MOCHI_ERROR_RETURN(error, false);
    TransformRT const pose = actor->GetRootTransform();
    Real3 const p = pose.GetTranslation();
    Real4 const q = pose.GetRotation().ToReal4();
    float* const row = _values.data() + a * kPoseListRowFloats;
    for (int i = 0; i < 3; ++i) {
      row[i] = static_cast<float>(p[i]);
    }
    for (int i = 0; i < 4; ++i) {
      row[3 + i] = static_cast<float>(q[i]);
    }
  }
  SensorSample const captureIdentity{.captureStep = now.step, .captureTime = triggerTime};
  return PublishSample(now, MakeConstSpan(_values), error, &captureIdentity);
}

SensorStepResult SensorSceneState::Step(StepTime const& now, Error& error) {
  MOCHI_ERROR_RETURN(error, SensorStepResult::NoUpdate);
  double triggerTime = now.t;
  if (_params.periodMs > 0.0) {
    double const period = _params.periodMs / 1000.0;
    double const phase = _phaseMs / 1000.0;
    auto const trigger =
        static_cast<int64_t>(std::floor((now.t + TriggerTolerance(now.t) - phase) / period));
    bool const reached = trigger >= 0 && trigger > _lastTrigger;
    _lastTrigger = std::max(_lastTrigger, trigger);
    if (!reached && _published) {
      return SensorStepResult::NoUpdate;
    }
    if (reached) {
      triggerTime = std::min(phase + static_cast<double>(trigger) * period, now.t);
    }
  }
  _published = Publish(now, triggerTime, error);
  return _published ? SensorStepResult::Published : SensorStepResult::NoUpdate;
}
