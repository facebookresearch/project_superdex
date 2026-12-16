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

#include "simulation/mochi_async_scene.h"

#include "rendering/stats.h"

#include <mochi_core/mochi_init.h>
#include <mochi_core/utils/basic_utils.h>

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <future>

using namespace mochi;
using namespace superdex::studio;

TEST(MochiAsyncSceneTest, FailedActorSetupCleansUpAndCanBeRetried) {
  Initialize();
  MOCHI_DEFER(ShutDown());
  auto* context = CreateContext(1);
  ASSERT_NE(context, nullptr);
  MOCHI_DEFER(DestroyContext(context));

  bool rejectSetup = true;
  ActorHandle actor;
  int starts = 0;
  int stops = 0;
  int cleanups = 0;
  int preRegistrations = 0;
  int postRegistrations = 0;
  std::atomic<int> preSteps = 0;
  std::atomic<int> postSteps = 0;
  MochiAsyncScene simulation;
  simulation.Initialize(context, "startup_failure_test");
  PhysicsSettings settings;
  settings.studio.groundPlaneMode = GroundPlaneMode::Off;
  settings.scene.useFixedTimeStep = true;
  simulation.SetSettings(settings);
  simulation.onStartPhysics = [&]() { ++starts; };
  simulation.onStopPhysics = [&]() {
    ++stops;
    EXPECT_FALSE(simulation.IsSimulating());
    EXPECT_EQ(simulation.GetAsyncScene(), nullptr);
  };
  simulation.createPhysicsActors = [&](Scene* scene, Error& error) {
    MOCHI_ERROR_RETURN(error);
    RigidActorParams params;
    params.isStatic = true;
    params.shape = context->CreateSphereShape(Real3{}, 0.1_r, error);
    auto* created = scene->CreateRigidActor(params, error);
    MOCHI_ERROR_RETURN(error);
    actor = created->GetHandle();
    if (rejectSetup) {
      MOCHI_ERROR_SET(error, "Actor setup rejected after creating a partial actor.");
    }
  };
  simulation.destroyPhysicsActors = [&](Scene* scene) {
    ++cleanups;
    EXPECT_NE(scene->GetActor(actor), nullptr);
    scene->DestroyActor(actor);
    EXPECT_EQ(scene->GetActor(actor), nullptr);
    actor = {};
  };
  simulation.registerPreStepCallback = [&](AsyncScene* scene) {
    ++preRegistrations;
    return scene->RegisterPreStepCallback("startup_test_pre", [&](StepInfo const&) { ++preSteps; });
  };
  simulation.registerPostStepCallback = [&](AsyncScene* scene) {
    ++postRegistrations;
    return scene->RegisterPostStepCallback(
        "startup_test_post", [&](StepInfo const&) { ++postSteps; });
  };

  EXPECT_FALSE(simulation.RunStepsThenPause(1));
  EXPECT_FALSE(simulation.IsSimulating());
  EXPECT_EQ(simulation.GetAsyncScene(), nullptr);
  EXPECT_EQ(starts, 1);
  EXPECT_EQ(stops, 1);
  EXPECT_EQ(cleanups, 1);
  EXPECT_EQ(preRegistrations, 0);
  EXPECT_EQ(postRegistrations, 0);
  EXPECT_EQ(preSteps.load(), 0);
  EXPECT_EQ(postSteps.load(), 0);

  rejectSetup = false;
  ASSERT_TRUE(simulation.RunStepsThenPause(1));
  EXPECT_TRUE(simulation.IsSimulating());
  EXPECT_NE(simulation.GetAsyncScene(), nullptr);
  EXPECT_EQ(simulation.GetStepCount(), 1);
  EXPECT_EQ(starts, 2);
  EXPECT_EQ(preRegistrations, 1);
  EXPECT_EQ(postRegistrations, 1);
  EXPECT_EQ(preSteps.load(), 1);
  EXPECT_EQ(postSteps.load(), 1);
  simulation.DestroyMochiScene();
  EXPECT_FALSE(simulation.IsSimulating());
  EXPECT_EQ(simulation.GetAsyncScene(), nullptr);
  EXPECT_EQ(stops, 2);
  EXPECT_EQ(cleanups, 2);
  simulation.DestroyMochiScene();
  EXPECT_EQ(stops, 2);
  EXPECT_EQ(cleanups, 2);
}

TEST(MochiAsyncSceneTest, PlaybackSpeedChangesCadenceNotFixedTimeStep) {
  using Clock = std::chrono::steady_clock;
  constexpr double kStepSeconds = 0.02;
  Initialize();
  MOCHI_DEFER(ShutDown());
  Context* context = CreateContext(1);
  ASSERT_NE(context, nullptr);
  MOCHI_DEFER(DestroyContext(context));

  std::promise<Clock::duration> elapsed;
  std::future<Clock::duration> finished = elapsed.get_future();
  std::promise<void> slowStep;
  std::future<void> slowStepFinished = slowStep.get_future();
  MochiAsyncScene simulation;
  simulation.Initialize(context, "playback_speed_test");
  PhysicsSettings settings;
  settings.studio.groundPlaneMode = GroundPlaneMode::Off;
  settings.scene.useFixedTimeStep = true;
  settings.scene.fixedTimeStepSeconds = kStepSeconds;
  settings.scene.throttleToRealTime = true;
  simulation.SetSettings(settings);
  simulation.registerPostStepCallback = [&](AsyncScene* scene) {
    return scene->RegisterPostStepCallback(
        "MeasurePlaybackCadence",
        [&, steps = 0, first = Clock::time_point{}](StepInfo const& info) mutable {
          EXPECT_DOUBLE_EQ(info.timeStepSec, kStepSeconds);
          if (++steps == 1) {
            first = Clock::now();
          } else if (steps == 3) {
            simulation.Pause(true);
            elapsed.set_value(Clock::now() - first);
          } else if (steps == 5) {
            slowStep.set_value();
          }
        });
  };
  simulation.CreateScene("playback_speed_test", /*startPaused=*/true);
  ASSERT_TRUE(simulation.IsSimulating());
  simulation.SetPlaybackSpeed(0.1);
  EXPECT_TRUE(simulation.GetAsyncScene()->GetAsyncStepParams().useFixedTimeStep);
  simulation.Pause(false);
  ASSERT_EQ(finished.wait_for(std::chrono::seconds(5)), std::future_status::ready);
  // Two intervals at 0.1x target 400 ms, versus 40 ms without the multiplier.
  EXPECT_GE(finished.get(), std::chrono::milliseconds(300));
  EXPECT_TRUE(simulation.IsPaused());

  simulation.SetPlaybackSpeed(1000.0);
  ASSERT_TRUE(simulation.RunStepsThenPause(1));
  EXPECT_EQ(simulation.GetStepCount(), 4);

  // At this speed physics steps are 20 wall-clock seconds apart, but a synchronous scene
  // command (e.g. export or start recording) must not wait for the next step.
  simulation.SetPlaybackSpeed(0.001);
  simulation.Pause(false);
  ASSERT_EQ(slowStepFinished.wait_for(std::chrono::seconds(5)), std::future_status::ready);
  std::atomic<bool> commandExecuted = false;
  Clock::time_point const start = Clock::now();
  simulation.GetAsyncScene()->QueueCommand([&](Scene*) { commandExecuted = true; });
  simulation.WaitForQueuedCommands();
  EXPECT_TRUE(commandExecuted.load());
  EXPECT_LT(Clock::now() - start, std::chrono::seconds(5));
  simulation.Pause(true);
}

TEST(MochiAsyncSceneTest, VariablePlaybackScalesDeltaButNotSingleStep) {
  constexpr double kWallStep = 0.004;
  constexpr double kSingleStep = 0.02;
  Initialize();
  MOCHI_DEFER(ShutDown());
  Context* context = CreateContext(1);
  ASSERT_NE(context, nullptr);
  MOCHI_DEFER(DestroyContext(context));

  std::promise<double> played;
  std::future<double> delta = played.get_future();
  std::atomic<double> lastDelta = 0.0;
  MochiAsyncScene simulation;
  simulation.Initialize(context, "variable_speed_test");
  PhysicsSettings settings;
  settings.studio.groundPlaneMode = GroundPlaneMode::Off;
  settings.scene.fixedTimeStepSeconds = kSingleStep;
  simulation.SetSettings(settings);
  simulation.registerPostStepCallback = [&](AsyncScene* scene) {
    return scene->RegisterPostStepCallback(
        "MeasureVariableDelta", [&, steps = 0](StepInfo const& info) mutable {
          lastDelta = info.timeStepSec;
          if (++steps == 3) {
            played.set_value(info.timeStepSec);
          }
        });
  };
  simulation.CreateScene("variable_speed_test", /*startPaused=*/true);
  ASSERT_TRUE(simulation.IsSimulating());
  AsyncScene* scene = simulation.GetAsyncScene();
  AsyncStepParams params = scene->GetAsyncStepParams();
  // Set the minimum wall interval and the pre-scale clamp to the same value. This gives a
  // known unscaled delta after the first step without relying on precise thread wakeups.
  params.dynamicTimeStepMinSeconds = kWallStep;
  params.dynamicTimeStepMaxSeconds = kWallStep;
  ErrorLog error;
  scene->SetAsyncStepParams(params, error);
  ASSERT_TRUE(error.IsOK());

  simulation.SetPlaybackSpeed(0.5);
  EXPECT_FALSE(scene->GetAsyncStepParams().useFixedTimeStep);
  simulation.Pause(false);
  ASSERT_EQ(delta.wait_for(std::chrono::seconds(5)), std::future_status::ready);
  EXPECT_NEAR(delta.get(), kWallStep * 0.5, 1e-6);
  simulation.UpdateStats();
  PhysicsRateStats const playing = simulation.GetPhysicsRateStats();
  ASSERT_GT(playing.stepsPerSecond, 0.0f);
  ASSERT_TRUE(playing.stepsPerSimulatedSecond.has_value());
  EXPECT_DOUBLE_EQ(*playing.stepsPerSimulatedSecond, 2.0 * playing.stepsPerSecond);

  ASSERT_TRUE(simulation.RunStepsThenPause(1));
  EXPECT_DOUBLE_EQ(lastDelta.load(), kSingleStep);
  EXPECT_FALSE(simulation.GetPhysicsRateStats().stepsPerSimulatedSecond.has_value());
}

TEST(MochiAsyncSceneTest, SceneDefaultsReachTheNextRunOfAnOpenEditor) {
  Initialize();
  MOCHI_DEFER(ShutDown());
  Context* context = CreateContext(1);
  ASSERT_NE(context, nullptr);
  MOCHI_DEFER(DestroyContext(context));

  MochiAsyncScene simulation;
  simulation.Initialize(context, "scene_settings_test");
  PhysicsSettings settings;
  settings.studio.groundPlaneMode = GroundPlaneMode::Off;
  simulation.SetSettings(settings);

  // The asset is already open when the app's Scene defaults change.
  PhysicsSceneSettings defaults = settings.scene;
  defaults.useFixedTimeStep = true;
  defaults.fixedTimeStepSeconds = 0.02;
  simulation.UpdateSceneDefaults(defaults);
  simulation.CreateScene("scene_settings_test", /*startPaused=*/true);
  ASSERT_TRUE(simulation.IsSimulating());
  AsyncStepParams params = simulation.GetAsyncScene()->GetAsyncStepParams();
  EXPECT_TRUE(params.useFixedTimeStep);
  EXPECT_DOUBLE_EQ(params.fixedTimeStepSeconds, 0.02);

  // An editor override stays local. Changing the app defaults must not affect the current run.
  simulation.SetFixedTimeStepSeconds(0.03);
  defaults.useFixedTimeStep = false;
  defaults.fixedTimeStepSeconds = 0.04;
  simulation.UpdateSceneDefaults(defaults);
  EXPECT_TRUE(simulation.GetAsyncScene()->GetAsyncStepParams().useFixedTimeStep);

  simulation.CreateScene("scene_settings_test", /*startPaused=*/true);
  ASSERT_TRUE(simulation.IsSimulating());
  params = simulation.GetAsyncScene()->GetAsyncStepParams();
  EXPECT_FALSE(params.useFixedTimeStep);
  EXPECT_DOUBLE_EQ(params.fixedTimeStepSeconds, 0.03);
}
