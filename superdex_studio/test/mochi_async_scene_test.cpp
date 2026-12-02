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

#include <mochi_core/mochi_init.h>
#include <mochi_core/utils/basic_utils.h>

#include <gtest/gtest.h>

#include <atomic>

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
