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

#include <algorithm>
#include <cstdint>
#include <cstdio>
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
    if (env->Done()) {
      // The episode's drag would pull on the next one, and the env restores its scene as it was.
      scene.ClearDrag();
      env->Reset(++episode, error);
      MOCHI_ERROR_RETURN(error);
    }
    scene.RecordSteps(start);
    if (policy != nullptr) {
      env->WriteObservation(mochi::MakeSpan(observation), error);
      policy->Infer(mochi::MakeConstSpan(observation), mochi::MakeSpan(action), scratch, error);
      MOCHI_ERROR_RETURN(error);
    }
    env->Step(mochi::MakeConstSpan(action), error);
  }
};

// Draws the lab's goal as superdex_record_episodes' GoalGhost records it for replays: a see-through
// copy of the goal's object (DefaultGoalPoses), placed so that the object's pose is on the goal,
// for an object that is a rigid body.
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
      [session, goal, object, handle = actor->first](mochi::TransformRT& outPose) {
        lab::TaskEnv& env = *session->env;
        mochi::Actor const* objectActor = env.PhysicsScene().GetActor(handle);
        if (objectActor == nullptr) {
          return false;
        }
        mochi::Error error;
        mochi::TransformRT const worldFromBase = env.WorldFromBase();
        outPose = worldFromBase * env.PoseFromBase(goal, error) *
            mochi::Invert(worldFromBase * env.PoseFromBase(object, error)) *
            objectActor->GetRootTransform();
        return error.IsOK();
      },
      static_cast<int>(body - bodies.begin()));
}

} // namespace

std::unique_ptr<TunerScene> LoadLabScene(
    std::string const& lab,
    std::string const& policy,
    std::string const& variant,
    std::string& outError) {
  lab::LabConfig config;
  if (!lab::LoadLabFile(lab, variant, config, outError)) {
    return nullptr;
  }
  auto session = std::make_shared<LabSession>();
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
  SetGoal(session, config.commands, *scene);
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
