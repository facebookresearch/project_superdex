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

#include "scene_simulation.h"

#include <mochi_core/test/mochi_test_helpers.h>

#include <gtest/gtest.h>

#include <cmath>
#include <memory>
#include <string>
#include <vector>

namespace superdex::web {
namespace {

using mochi::real;
using mochi::Real3;

// The kitchen sponge: a soft pad under a rigid grip, which the tuner file lifts 10 cm by 1 s.
std::string Sponge() {
  return mochi::test::GetAssetPath("prefabs/kitchen/sponge/tuning/lift.superdex_tuner");
}

std::unique_ptr<SceneSimulation> Simulate(bool loop, std::vector<std::string>* events = nullptr) {
  std::string error;
  std::unique_ptr<TunerScene> scene = TunerScene::Load(Sponge(), {}, error);
  EXPECT_NE(scene, nullptr) << error;
  if (scene == nullptr) {
    return nullptr;
  }
  return std::make_unique<SceneSimulation>(
      std::move(scene),
      SimulationOptions{Sponge(), {}, loop},
      [events](std::string const& type, std::string const& /*error*/) {
        if (events != nullptr) {
          events->push_back(type);
        }
      });
}

void StepFor(SceneSimulation& simulation, double duration) {
  long const steps = std::lround(duration / simulation.GetTimeStep());
  for (long i = 0; i < steps; ++i) {
    simulation.Step();
  }
}

real MeanHeight(std::vector<real> const& nodes) {
  real sum = 0_r;
  for (size_t i = 2; i < nodes.size(); i += 3) {
    sum += nodes[i];
  }
  return 3_r * sum / static_cast<real>(nodes.size());
}

// The bounds of a frame's drawn nodes of a soft actor.
mochi::Aabb Bounds(std::vector<real> const& nodes) {
  Real3 lo{nodes[0], nodes[1], nodes[2]};
  Real3 hi = lo;
  for (size_t i = 0; i + 2 < nodes.size(); i += 3) {
    lo = mochi::Min(lo, Real3{nodes[i], nodes[i + 1], nodes[i + 2]});
    hi = mochi::Max(hi, Real3{nodes[i], nodes[i + 1], nodes[i + 2]});
  }
  return mochi::Aabb(lo, hi);
}

// A view draws a soft actor from the frames: the pad hangs from the lifted grip.
TEST(SceneSimulation, FramesCarryEachPhysicsStepsSoftActorSurface) {
  std::unique_ptr<SceneSimulation> simulation = Simulate(false);
  ASSERT_NE(simulation, nullptr);
  ASSERT_EQ(simulation->GetDescription().deformables.size(), 1u);
  FrameQueue frames;
  simulation->SetFrameSink([&frames](SceneFrame&& frame) { frames.Push(std::move(frame)); });
  ASSERT_EQ(frames.GetSize(), 1u);
  std::vector<real> const rest = frames.GetNewest()->deformableNodes[0];
  ASSERT_FALSE(rest.empty());
  StepFor(*simulation, 1.2);
  // One frame per physics step, after the frame the scene loaded with.
  EXPECT_EQ(frames.GetSize(), std::lround(1.2 / simulation->GetTimeStep()) + 1u);
  SceneFrame const& frame = *frames.GetNewest();
  EXPECT_NEAR(frame.time, simulation->GetTime(), 1e-9);
  ASSERT_EQ(frame.deformableNodes[0].size(), rest.size());
  EXPECT_EQ(frame.deformableNormals[0].size(), rest.size());
  EXPECT_NEAR(MeanHeight(frame.deformableNodes[0]) - MeanHeight(rest), 0.1_r, 0.02_r);
}

// A loop loads the scene again: its own time starts over, and the frames' clock runs on.
TEST(SceneSimulation, LoopsOnAClockThatRunsOn) {
  std::vector<std::string> events;
  std::unique_ptr<SceneSimulation> simulation = Simulate(true, &events);
  ASSERT_NE(simulation, nullptr);
  FrameQueue frames;
  simulation->SetFrameSink([&frames](SceneFrame&& frame) { frames.Push(std::move(frame)); });
  double const duration = simulation->GetDescription().duration;
  ASSERT_GT(duration, 0.0);
  while (events.empty() && simulation->GetTime() < duration + 1.0) {
    simulation->Step();
  }
  EXPECT_EQ(events, std::vector<std::string>{"looped"});
  EXPECT_LE(simulation->GetSceneTime(), simulation->GetTimeStep() + 1e-9);
  EXPECT_GE(simulation->GetTime(), duration);
  SceneFrame const& frame = *frames.GetNewest();
  EXPECT_NEAR(frame.time, simulation->GetTime(), 1e-9);
  EXPECT_NEAR(frame.sceneTime, simulation->GetSceneTime(), 1e-9);
}

// A view's drag reaches the simulation as inputs: the pad, grabbed on its side, is lifted by the
// simulation node nearest where it was grabbed.
TEST(SceneSimulation, DragsASoftActorByTheNodeNearestWhereItWasGrabbed) {
  std::unique_ptr<SceneSimulation> simulation = Simulate(false);
  ASSERT_NE(simulation, nullptr);
  FrameQueue frames;
  simulation->SetFrameSink([&frames](SceneFrame&& frame) { frames.Push(std::move(frame)); });
  SceneInput script;
  script.kind = SceneInput::Kind::Script;
  script.on = false;
  simulation->Apply(script);
  StepFor(*simulation, 0.2);
  mochi::Aabb const pad = Bounds(frames.GetNewest()->deformableNodes[0]);
  SceneInput drag;
  drag.kind = SceneInput::Kind::DragDeformable;
  drag.index = 0;
  Real3 const grabbed{pad.GetCenter()[0], pad.GetMin()[1], pad.GetCenter()[2]};
  drag.point = grabbed;
  drag.target = grabbed + Real3{0_r, 0_r, 0.08_r};
  simulation->Apply(drag);
  StepFor(*simulation, 1.0);
  ASSERT_TRUE(frames.GetNewest()->hasDrag);
  EXPECT_GT(frames.GetNewest()->dragAttachment[2], grabbed[2] + 0.04_r);
  SceneInput clear;
  clear.kind = SceneInput::Kind::ClearDrag;
  simulation->Apply(clear);
  simulation->Step();
  EXPECT_FALSE(frames.GetNewest()->hasDrag);
}

// A view beside its simulation draws the frame of its time, and the frames before it go.
TEST(SceneSimulation, ALocalSourceDrawsTheFrameOfItsTime) {
  std::unique_ptr<SceneSource> source = CreateLocalSource(Simulate(false));
  for (int i = 0; i < 10; ++i) {
    source->Step();
    SceneFrame const* frame = source->FindFrame(source->GetTime());
    ASSERT_NE(frame, nullptr);
    EXPECT_NEAR(frame->time, source->GetTime(), 1e-9);
    EXPECT_EQ(source->FindFrame(0.0), frame);
  }
  EXPECT_NEAR(source->GetTime(), 10 * source->GetTimeStep(), 1e-9);
}

} // namespace
} // namespace superdex::web
