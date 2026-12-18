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

#include "scene_stream.h"

#include <mochi_core/test/log_suppression.h>
#include <mochi_core/test/mochi_test_helpers.h>

#include <gtest/gtest.h>

#include <cmath>
#include <deque>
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

std::unique_ptr<SceneSimulation> Simulate(std::string const& path) {
  std::string error;
  std::unique_ptr<TunerScene> scene = TunerScene::Load(path, {}, error);
  EXPECT_NE(scene, nullptr) << error;
  if (scene == nullptr) {
    return nullptr;
  }
  return std::make_unique<SceneSimulation>(
      std::move(scene), SimulationOptions{path, {}, false}, [](auto const&, auto const&) {});
}

void ExpectSamePoses(
    std::vector<mochi::TransformRT> const& a,
    std::vector<mochi::TransformRT> const& b) {
  ASSERT_EQ(a.size(), b.size());
  for (size_t i = 0; i < a.size(); ++i) {
    EXPECT_EQ(a[i].GetTranslation(), b[i].GetTranslation()) << i;
    for (int c = 0; c < 4; ++c) {
      EXPECT_EQ(a[i].GetRotation().data[c], b[i].GetRotation().data[c]) << i;
    }
  }
}

// A view in another instance draws with what the simulation describes: here a skinned hand's.
TEST(SceneStream, ADescriptionReadsAsItWasWritten) {
  // Outside Lab, the hand's Lab controllers are skipped with a warning.
  auto const quiet = mochi::test::SuppressLogWarning();
  std::string error;
  std::unique_ptr<TunerScene> scene = TunerScene::Load(
      mochi::test::GetAssetPath("tasks/wuji_reorient/wuji_reorient_skinned.superdex_scene"),
      {},
      error);
  ASSERT_NE(scene, nullptr) << error;
  SceneDescription const written = scene->Describe();
  ASSERT_EQ(written.skins.size(), 1u);
  SceneDescription read;
  ASSERT_TRUE(ReadDescription(mochi::MakeConstSpan(WriteDescription(written)), read));
  ASSERT_EQ(read.bodies.size(), written.bodies.size());
  for (size_t i = 0; i < read.bodies.size(); ++i) {
    EXPECT_EQ(read.bodies[i].name, written.bodies[i].name);
    EXPECT_EQ(read.bodies[i].renderModelFile, written.bodies[i].renderModelFile);
    EXPECT_EQ(read.bodies[i].collides, written.bodies[i].collides);
    EXPECT_EQ(read.collisionMeshes[i].positions, written.collisionMeshes[i].positions);
    EXPECT_EQ(read.collisionMeshes[i].triangles, written.collisionMeshes[i].triangles);
  }
  EXPECT_EQ(read.draggable, written.draggable);
  EXPECT_EQ(read.skins[0].boneLinks, written.skins[0].boneLinks);
  EXPECT_EQ(read.skins[0].triangles, written.skins[0].triangles);
  ExpectSamePoses(read.skins[0].rootFromBoneRest, written.skins[0].rootFromBoneRest);
  ExpectSamePoses({read.zUpFromWorld}, {written.zUpFromWorld});
  EXPECT_EQ(read.bounds.GetMin(), written.bounds.GetMin());
  EXPECT_EQ(read.timeStep, written.timeStep);
  EXPECT_EQ(read.duration, written.duration);
}

TEST(SceneStream, RefusesBytesThatAreNotWhatTheyShouldBe) {
  std::unique_ptr<SceneSimulation> simulation = Simulate(Sponge());
  ASSERT_NE(simulation, nullptr);
  std::vector<uint8_t> bytes = WriteDescription(simulation->GetDescription());
  SceneDescription description;
  std::vector<SceneFrame> frames;
  EXPECT_FALSE(ReadFrames(mochi::MakeConstSpan(bytes), frames));
  bytes.pop_back();
  EXPECT_FALSE(ReadDescription(mochi::MakeConstSpan(bytes), description));
  EXPECT_FALSE(ReadDescription({}, description));
}

// A view refuses frames that do not fit its scene: another scene's, such as those a load in flight
// leaves behind, or ones whose soft actor has fewer nodes than its surface reaches.
TEST(SceneStream, AStreamedViewRefusesFramesThatDoNotFitItsScene) {
  std::unique_ptr<SceneSimulation> sponge = Simulate(Sponge());
  std::unique_ptr<SceneSimulation> cups =
      Simulate(mochi::test::GetAssetPath("prefabs/paper_cups/tuning/stack.superdex_tuner"));
  ASSERT_NE(sponge, nullptr);
  ASSERT_NE(cups, nullptr);
  StreamSource view(sponge->GetDescription(), [](double) {}, [](auto const&) {});
  FrameQueue outgoing;
  cups->SetFrameSink([&outgoing](SceneFrame&& frame) { outgoing.Push(std::move(frame)); });
  EXPECT_FALSE(view.PushFrames(mochi::MakeConstSpan(WriteFrames(outgoing.Take()))));
  EXPECT_EQ(view.FindFrame(0.0), nullptr);
  sponge->SetFrameSink([&outgoing](SceneFrame&& frame) { outgoing.Push(std::move(frame)); });
  std::deque<SceneFrame> frames = outgoing.Take();
  ASSERT_EQ(frames.size(), 1u);
  std::vector<mochi::real>& pad = frames.front().deformableNodes.at(0);
  pad.resize(3 * (pad.size() / 6));
  EXPECT_FALSE(view.PushFrames(mochi::MakeConstSpan(WriteFrames(frames))));
  EXPECT_EQ(view.FindFrame(0.0), nullptr);
}

TEST(SceneStream, AContactPatchTravelsWithItsPhysicsFrame) {
  std::string error;
  auto scene = TunerScene::Load(
      mochi::test::GetAssetPath("prefabs/paper_cups/tuning/rest_pyramid.superdex_tuner"),
      {},
      error);
  ASSERT_NE(scene, nullptr) << error;
  mochi::Error queryError;
  scene->RecordContacts(queryError);
  ASSERT_TRUE(queryError.IsOK()) << queryError.ToString();
  FrameQueue queue;
  scene->SetFrameSink([&queue](SceneFrame&& frame) { queue.Push(std::move(frame)); });
  EXPECT_TRUE(queue.GetNewest()->contacts.empty());
  for (int i = 0; i < 60 && queue.GetNewest()->contacts.empty(); ++i) {
    scene->Step();
  }
  auto const frames = queue.Take();
  ASSERT_FALSE(frames.back().contacts.empty());
  StreamSource view(scene->Describe(), [](double) {}, [](auto const&) {});
  ASSERT_TRUE(view.PushFrames(mochi::MakeConstSpan(WriteFrames(frames))));
  EXPECT_TRUE(view.FindFrame(0.0)->contacts.empty());
  auto const& expected = frames.back().contacts;
  auto const& actual = view.FindFrame(frames.back().time)->contacts;
  ASSERT_EQ(actual.size(), expected.size());
  bool hasForce = false;
  for (size_t i = 0; i < expected.size(); ++i) {
    EXPECT_EQ(actual[i].position, expected[i].position);
    EXPECT_EQ(actual[i].force, expected[i].force);
    EXPECT_EQ(actual[i].velocity, expected[i].velocity);
    hasForce |= mochi::Dot(actual[i].force, actual[i].force) > 0_r;
  }
  EXPECT_TRUE(hasForce);
}

// The view's time moves only as far as the frames reach. When it waits although the simulation
// handed over all it asked for, it asks further ahead; while the simulation catches up, it does
// not.
TEST(SceneStream, AStreamedViewWaitsForItsFrames) {
  std::unique_ptr<SceneSimulation> simulation = Simulate(Sponge());
  ASSERT_NE(simulation, nullptr);
  double until = 0.0;
  StreamSource view(
      simulation->GetDescription(), [&until](double time) { until = time; }, [](auto const&) {});
  double const timeStep = view.GetTimeStep();
  // A tuner file steps one physics step at a time: the view asks for three ahead.
  EXPECT_NEAR(until, 3.0 * timeStep, 1e-12);
  // Before the first frame, it only asks.
  view.Step();
  EXPECT_EQ(view.GetTime(), 0.0);
  EXPECT_EQ(view.GetWaits(), 0);
  FrameQueue outgoing;
  simulation->SetFrameSink([&outgoing](SceneFrame&& frame) { outgoing.Push(std::move(frame)); });
  while (simulation->GetTime() + 1e-9 < until) {
    simulation->Step();
  }
  ASSERT_TRUE(view.PushFrames(mochi::MakeConstSpan(WriteFrames(outgoing.Take()))));
  for (int i = 0; i < 4; ++i) {
    view.Step();
  }
  EXPECT_NEAR(view.GetTime(), 3.0 * timeStep, 1e-12);
  EXPECT_EQ(view.GetWaits(), 1);
  EXPECT_GT(view.GetLead(), 3.5 * timeStep);
  EXPECT_NEAR(until, view.GetTime() + view.GetLead(), 1e-12);
  double const lead = view.GetLead();
  view.Step();
  EXPECT_EQ(view.GetWaits(), 2);
  EXPECT_EQ(view.GetLead(), lead);
}

// Streamed, a view draws the frames it would draw beside its simulation, and its drag reaches the
// simulation: the sponge's pad, grabbed from the side, is lifted.
TEST(SceneStream, AStreamedViewDrawsWhatTheSimulationRecordedAndDragsIt) {
  std::unique_ptr<SceneSimulation> simulation = Simulate(Sponge());
  ASSERT_NE(simulation, nullptr);
  FrameQueue recorded;
  FrameQueue outgoing;
  simulation->SetFrameSink([&](SceneFrame&& frame) {
    recorded.Push(frame);
    outgoing.Push(std::move(frame));
  });
  double until = 0.0;
  std::vector<std::vector<uint8_t>> inputs;
  StreamSource view(
      simulation->GetDescription(),
      [&until](double time) { until = time; },
      [&inputs](std::vector<uint8_t> const& input) { inputs.push_back(input); });
  // The simulation's side: steps to the time the view asks for, applies its inputs, and sends what
  // it recorded.
  auto const pump = [&] {
    for (std::vector<uint8_t> const& bytes : inputs) {
      SceneInput input;
      ASSERT_TRUE(ReadInput(mochi::MakeConstSpan(bytes), input));
      simulation->Apply(input);
    }
    inputs.clear();
    while (simulation->GetTime() + 1e-9 < until) {
      simulation->Step();
    }
    ASSERT_TRUE(view.PushFrames(mochi::MakeConstSpan(WriteFrames(outgoing.Take()))));
  };
  SceneInput script;
  script.kind = SceneInput::Kind::Script;
  script.on = false;
  view.Send(script);
  for (int i = 0; i < 60; ++i) {
    pump();
    view.Step();
    double const time = view.GetTime() + 0.5 * view.GetTimeStep();
    SceneFrame const* drawn = view.FindFrame(time);
    SceneFrame const* local = recorded.Find(time);
    ASSERT_NE(drawn, nullptr);
    ASSERT_NE(local, nullptr);
    EXPECT_EQ(drawn->time, local->time);
    ExpectSamePoses(drawn->bodies, local->bodies);
    EXPECT_EQ(drawn->deformableNodes, local->deformableNodes);
  }
  EXPECT_EQ(view.GetWaits(), 0);

  // A ray through the pad's middle, from the side.
  std::vector<real> const& nodes = view.FindFrame(view.GetTime())->deformableNodes[0];
  Real3 lo{nodes[0], nodes[1], nodes[2]};
  Real3 hi = lo;
  for (size_t i = 0; i + 2 < nodes.size(); i += 3) {
    lo = mochi::Min(lo, Real3{nodes[i], nodes[i + 1], nodes[i + 2]});
    hi = mochi::Max(hi, Real3{nodes[i], nodes[i + 1], nodes[i + 2]});
  }
  Real3 const middle{0.5_r * (lo[0] + hi[0]), lo[1], 0.5_r * (lo[2] + hi[2])};
  SceneInput drag;
  drag.kind = SceneInput::Kind::DragDeformable;
  drag.index = 0;
  drag.point = middle;
  drag.target = middle + Real3{0_r, 0_r, 0.08_r};
  view.Send(drag);
  long const steps = std::lround(1.0 / view.GetTimeStep());
  for (long i = 0; i < steps; ++i) {
    pump();
    view.Step();
  }
  SceneFrame const* frame = view.FindFrame(view.GetTime());
  ASSERT_TRUE(frame->hasDrag);
  EXPECT_GT(frame->dragAttachment[2], middle[2] + 0.04_r);
}

} // namespace
} // namespace superdex::web
