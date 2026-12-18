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

#include "lab_scene.h"

#include "scene_context.h"

#include <superdex_lab/clip_recording.h>
#include <superdex_lab/lab_kinds.h>
#include <superdex_lab/policy/mlp_policy.h>
#include <superdex_lab/policy_check.h>
#include <superdex_lab/standard_kinds.h>
#include <superdex_lab/task_env.h>
#include <superdex_lab/task_env_config.h>
#include <superdex_replay/scene_table.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace superdex::web {

namespace {

// The time the viewer steps a lab by [s]; the env steps a decision at a time.
constexpr double kTimeStep = 1.0 / 60.0;

// The env, its policy, and the decisions taken so far.
struct LabSession {
  lab::LabKinds kinds;
  std::unique_ptr<lab::TaskEnv> env;
  // Null: zero actions.
  std::unique_ptr<lab::MlpPolicy> policy;
  std::vector<float> observation;
  std::vector<float> action;
  std::vector<float> scratch;
  int64_t decisions = 0;
  int64_t episode = 0;
  // Seconds to keep showing the final pose after a failure of that name (LabPlayback).
  std::map<std::string, double> failureHoldS;
  int64_t holdDecisions = 0;
  bool failed = false;

  // Takes the decisions that start before the scene's time plus a time step, starting the next
  // episode when one ends: the frames until the next step draw the physics steps around their
  // times.
  void Advance(TunerScene& scene) {
    double const decisionTime = env->Spec().controlDt;
    double const until = scene.GetSimulationTime() + scene.GetTimeStep();
    while (!failed && static_cast<double>(decisions) * decisionTime < until) {
      mochi::Error error;
      Decide(scene, static_cast<double>(decisions) * decisionTime, error);
      ++decisions;
      if (!error.IsOK()) {
        // The scene stops where it went wrong.
        std::printf("[viewer] the lab stopped: %s\n", error.ToString().c_str());
        failed = true;
      }
    }
  }

  void Decide(TunerScene& scene, double start, mochi::Error& error) {
    bool const reset = env->Done();
    if (reset) {
      // The episode's drag would pull on the next one, and the env restores its scene as it was.
      scene.ClearDrag();
      if (holdDecisions > 0) {
        // The stream's clock advances; the finished env does not step.
        --holdDecisions;
        scene.RecordSteps(start);
        return;
      }
      env->Reset(++episode, error);
      MOCHI_ERROR_RETURN(error);
    }
    scene.RecordSteps(start, reset);
    if (policy != nullptr) {
      env->WriteObservation(mochi::MakeSpan(observation), error);
      policy->Infer(mochi::MakeConstSpan(observation), mochi::MakeSpan(action), scratch, error);
      MOCHI_ERROR_RETURN(error);
    }
    env->Step(mochi::MakeConstSpan(action), error);
    MOCHI_ERROR_RETURN(error);
    holdDecisions = HoldDecisions();
  }

  // The decisions to keep the final pose for after this step: none unless it was a named failure.
  int64_t HoldDecisions() const {
    auto const& result = env->Result();
    if (result.outcome != lab::TaskOutcome::Failure) {
      return 0;
    }
    auto const hold = failureHoldS.find(result.failure);
    return hold == failureHoldS.end() ? 0 : std::llround(hold->second / env->Spec().controlDt);
  }
};

// The goal's lift for one episode (GoalLift).
struct GoalLift {
  int64_t episode = -1;
  mochi::Real3 offset{0_r, 0_r, 0_r};
};

// The offset superdex_record_episodes' GoalGhost draws a goal at for an episode, from its first
// pose, @p worldFromGhost, there: kGhostLift object sizes against gravity when the ghost starts
// within kGhostOverlap sizes of its object @p actor (a goal on the object itself, such as an
// in-hand reorientation's target orientation, which would hide inside it), else none.
mochi::Real3 GoalLiftOffset(
    mochi::Actor const& actor,
    mochi::TransformRT const& worldFromGhost,
    mochi::Real3 const& gravity) {
  constexpr mochi::real kGhostOverlap = 1;
  constexpr mochi::real kGhostLift = 2.5_r;
  mochi::Error error;
  mochi::Aabb const box = actor.GetAabbLocal(error);
  mochi::Real3 const extent = box.GetMax() - box.GetMin();
  mochi::real const size = std::max({extent[0], extent[1], extent[2]});
  mochi::Real3 const apart =
      worldFromGhost.GetTranslation() - actor.GetRootTransform().GetTranslation();
  if (!error.IsOK() || !(size > 0_r) ||
      std::sqrt(mochi::Dot(apart, apart)) >= kGhostOverlap * size) {
    return mochi::Real3{0_r, 0_r, 0_r};
  }
  int axis = 2;
  for (int i = 0; i < 3; ++i) {
    axis = std::abs(gravity[i]) > std::abs(gravity[axis]) ? i : axis;
  }
  mochi::Real3 up{0_r, 0_r, 0_r};
  up[axis] = gravity[axis] > 0_r ? -1_r : 1_r;
  return kGhostLift * size * up;
}

// Draws the lab's goal as superdex_record_episodes' GoalGhost records it for replays: a copy of the
// goal's object (DefaultGoalPoses), placed so that the object's pose is on the goal, lifted beside
// the object for an episode that starts with the goal on it (GoalLiftOffset, decided again when the
// lab starts the next episode), for an object that is a rigid body.
void SetGoal(
    std::shared_ptr<LabSession> const& session,
    std::vector<lab::CommandSpec> const& commands,
    TunerScene& scene) {
  lab::TaskEnv const& env = *session->env;
  std::vector<std::string> const known = env.PoseNames();
  auto const [goal, object] = lab::DefaultGoalPoses(commands, [&known](std::string const& name) {
    return std::binary_search(known.begin(), known.end(), name);
  });
  auto const actors = env.TaskObjectActors();
  auto const actor = std::find_if(actors.begin(), actors.end(), [&object](auto const& entry) {
    return entry.second == object;
  });
  auto const& bodies = scene.GetBodies();
  auto const body = std::find_if(bodies.begin(), bodies.end(), [&](TunerBody const& b) {
    return actor != actors.end() && b.actor == actor->first && b.link < 0;
  });
  if (goal.empty() || body == bodies.end()) {
    return;
  }
  scene.SetGoal(
      [session, goal, object, handle = actor->first, lift = std::make_shared<GoalLift>()](
          mochi::TransformRT& outPose) {
        lab::TaskEnv& env = *session->env;
        mochi::Actor const* objectActor = env.PhysicsScene().GetActor(handle);
        if (objectActor == nullptr) {
          return false;
        }
        mochi::Error error;
        mochi::TransformRT const worldFromBase = env.WorldFromBase();
        mochi::TransformRT const worldFromGhost = worldFromBase * env.PoseFromBase(goal, error) *
            mochi::Invert(worldFromBase * env.PoseFromBase(object, error)) *
            objectActor->GetRootTransform();
        if (!error.IsOK()) {
          return false;
        }
        if (lift->episode != session->episode) {
          lift->episode = session->episode;
          lift->offset =
              GoalLiftOffset(*objectActor, worldFromGhost, env.PhysicsScene().GetGravity());
        }
        outPose = mochi::TransformRT(
            worldFromGhost.GetRotation(), worldFromGhost.GetTranslation() + lift->offset);
        return true;
      },
      static_cast<int>(body - bodies.begin()));
}

// A mochi actor's id in recordings (superdex_recorder's UniqueActorId), which the scene table's
// hide prefixes name: its name with each '/' a '.', or for a task object its spawn's name, followed
// by that for a spawn of several actors.
std::string RecordedActorId(
    std::string name,
    std::string const& spawn,
    std::map<std::string, int> const& spawnActors) {
  std::replace(name.begin(), name.end(), '/', '.');
  if (spawn.empty()) {
    return name;
  }
  auto const count = spawnActors.find(spawn);
  return count != spawnActors.end() && count->second == 1 ? spawn : spawn + "." + name;
}

// Draws the render-only room that the scene table gives @p lab around the scene, as its replays are
// drawn (superdex_web/replay/README.md, "Scenes"; staged labs only): the table's own for @p name
// "auto", the scene of that name if the table stages the lab in it, none for "none". Hides the
// bodies the table says the room replaces. A page that does not carry the table and all its models
// draws no room, and says nothing.
void SetRoom(
    std::string const& lab,
    std::string const& name,
    lab::TaskEnv& env,
    TunerScene& scene) {
  namespace fs = std::filesystem;
  if (name == "none") {
    return;
  }
  std::string const path = fs::path(lab).lexically_normal().generic_string();
  // The assets folder: the lab's path up to its tasks/ folder.
  size_t const tasks = path.starts_with("tasks/") ? 0 : path.rfind("/tasks/");
  if (tasks == std::string::npos) {
    return;
  }
  fs::path const table =
      fs::path(path.substr(0, tasks == 0 ? 0 : tasks + 1)) / replay::kSceneTableInAssets;
  std::error_code ignored;
  if (!fs::is_regular_file(table, ignored)) {
    return;
  }
  replay::SceneTable entries;
  std::string error;
  if (!replay::LoadSceneTable(table.string(), entries, error)) {
    std::printf("[viewer] no room: %s\n", error.c_str());
    return;
  }
  auto const entry = std::find_if(entries.labs.begin(), entries.labs.end(), [&](auto const& e) {
    return replay::IsSceneLab(path, e.lab) && (name == "auto" || e.scene == name);
  });
  replay::SceneLab const* staging = entry != entries.labs.end() ? &*entry : nullptr;
  if (staging == nullptr || !staging->floorZ.has_value() || staging->roomOrigin.size() != 2) {
    if (name != "auto") {
      std::printf("[viewer] no room: the scene table does not stage the lab in %s\n", name.c_str());
    }
    return;
  }
  auto const spec =
      std::find_if(entries.scenes.begin(), entries.scenes.end(), [&](replay::SceneSpec const& s) {
        return s.name == staging->scene;
      });
  if (spec == entries.scenes.end()) {
    return;
  }
  fs::path const prefabPath = (table.parent_path() / spec->prefab).lexically_normal();
  replay::ScenePrefab prefab;
  if (!replay::LoadScenePrefab(prefabPath.string(), prefab, error)) {
    std::printf("[viewer] no room: %s\n", error.c_str());
    return;
  }
  mochi::Real3 const origin{
      static_cast<mochi::real>(staging->roomOrigin[0]),
      static_cast<mochi::real>(staging->roomOrigin[1]),
      static_cast<mochi::real>(*staging->floorZ + spec->floorAboveGround)};
  std::vector<replay::SceneModel> placed;
  if (!replay::PlaceSceneModels(
          spec->name,
          staging,
          prefab,
          table.parent_path().string(),
          prefabPath.parent_path().string(),
          origin,
          [](std::string const& file) {
            std::error_code ec;
            return fs::is_regular_file(file, ec);
          },
          placed,
          error)) {
    std::printf("[viewer] no room: %s\n", error.c_str());
    return;
  }
  std::vector<TunerRoomModel> models;
  models.reserve(placed.size());
  for (replay::SceneModel const& model : placed) {
    models.push_back(
        {model.id, model.file, model.pose, model.scale.value_or(mochi::Real3{1_r, 1_r, 1_r})});
  }
  auto const spawns = env.TaskObjectActors();
  std::map<std::string, int> spawnActors;
  for (auto const& spawned : spawns) {
    ++spawnActors[spawned.second];
  }
  std::vector<int> hidden;
  auto const& bodies = scene.GetBodies();
  for (int i = 0; i < static_cast<int>(bodies.size()); ++i) {
    mochi::Actor const* actor = env.PhysicsScene().GetActor(bodies[i].actor);
    if (actor == nullptr) {
      continue;
    }
    auto const spawn = std::find_if(spawns.begin(), spawns.end(), [&](auto const& entry) {
      return entry.first == bodies[i].actor;
    });
    std::string const id = RecordedActorId(
        actor->GetName(), spawn != spawns.end() ? spawn->second : std::string(), spawnActors);
    if (std::any_of(staging->hide.begin(), staging->hide.end(), [&id](std::string const& prefix) {
          return !prefix.empty() && id.starts_with(prefix);
        })) {
      hidden.push_back(i);
    }
  }
  scene.SetRoom(std::move(models), hidden);
}

} // namespace

std::unique_ptr<TunerScene> LoadLabScene(
    std::string const& lab,
    std::string const& policy,
    std::string const& variant,
    std::string& outError,
    std::string const& room,
    LabPlayback const& playback) {
  lab::LabConfig config;
  if (!lab::LoadLabFile(lab, variant, config, outError)) {
    return nullptr;
  }
  if (playback.physicsHz > 0) {
    config.physicsHz = playback.physicsHz;
  }
  auto session = std::make_shared<LabSession>();
  session->failureHoldS = playback.failureHoldS;
  if (!policy.empty()) {
    session->policy = lab::MlpPolicy::Load(policy, outError);
    if (session->policy == nullptr) {
      return nullptr;
    }
  }
  lab::RegisterStandardKinds(session->kinds);
  mochi::Error error;
  session->env = lab::TaskEnv::Create(GetSceneContext(), config, session->kinds, error);
  if (session->env != nullptr && session->env->Spec().carriesEpisodeState) {
    // Lab evaluates such an env with a fresh env for each episode.
    outError = lab + "'s " + variant +
        " variant carries state between episodes (EnvSpec::carriesEpisodeState): play another "
        "variant, such as play";
    return nullptr;
  }
  if (session->env != nullptr) {
    lab::EnvSpec const& spec = session->env->Spec();
    if (session->policy != nullptr) {
      lab::CheckPolicy(*session->policy, spec.observation, spec.action, error);
    }
    session->observation.resize(spec.observation.Dim());
    session->action.resize(spec.action.Dim());
    session->env->Reset(0, error);
  }
  if (!error.IsOK()) {
    outError = error.ToString();
    return nullptr;
  }
  std::unique_ptr<TunerScene> scene = TunerScene::Attach(
      session->env->Bots(), kTimeStep, [session](TunerScene& scene) { session->Advance(scene); });
  scene->SetStepAhead(session->env->Spec().controlDt);
  SetGoal(session, config.commands, *scene);
  SetRoom(lab, room, *session->env, *scene);
  // The camera follows the robot's root, which moves only when the robot walks.
  mochi::ActorHandle const robot = session->env->Robot().GetArticulatedActor()->GetHandle();
  auto const& bodies = scene->GetBodies();
  auto const root = std::find_if(bodies.begin(), bodies.end(), [&](TunerBody const& body) {
    return body.actor == robot && body.link == 0;
  });
  scene->SetFollowBody(root != bodies.end() ? static_cast<int>(root - bodies.begin()) : -1);
  return scene;
}

} // namespace superdex::web
