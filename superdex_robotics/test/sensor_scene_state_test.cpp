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

#include <mochi_core/test/log_suppression.h>
#include <mochi_core/test/mochi_test_helpers.h>
#include <mochi_physics/mochi_physics.h>
#include <superdex_robotics/sensors/sensor_camera.h>
#include <superdex_robotics/sensors/sensor_delay_line.h>
#include <superdex_robotics/sensors/sensor_graph.h>
#include <superdex_robotics/sensors/sensor_scene_state.h>

#include <gtest/gtest.h>

#include <optional>
#include <set>
#include <string>
#include <vector>

using namespace mochi;
using namespace superdex::robotics;
using namespace mochi::test;

namespace {

class SensorSceneStateTest : public testing::Test {
 protected:
  void SetUp() override {
    _context = mochi::CreateContext(0);
    _scene = _context->CreateScene("SensorSceneStateTest");
    _scene->SetGravity(Real3{0_r, 0_r, -9.81_r});
    auto&& [coordinates, connectivity] = CreateMinimalTetMeshUnitCube();
    _cube = _context->CreateTetMeshShape(
        Flatten(MakeSpan(coordinates)), Flatten(MakeSpan(connectivity)), ExpectOK{});
    RigidActorParams box;
    box.shape = _cube;
    box.name = "box";
    box.density = 1000_r;
    box.worldFromLocal = TransformRT{Real3{0_r, 0_r, 5_r}};
    _box = _scene->CreateRigidActor(box, ExpectOK{});
    ArticulatedActorParams robot;
    robot.name = "robot";
    robot.joints.resize(2);
    robot.links.resize(2);
    for (int i = 0; i < 2; ++i) {
      robot.joints[i].name = DynamicString("joint") + DynamicString(std::to_string(i));
      robot.joints[i].type = ArticulatedJointType::Revolute;
      robot.joints[i].axis = Real3{0_r, 0_r, 1_r};
      robot.links[i].name = DynamicString("link") + DynamicString(std::to_string(i));
      robot.links[i].parentLink = i - 1;
      robot.links[i].shape = _cube;
      robot.links[i].density = 1000_r;
    }
    robot.joints[1].parentLinkFromJoint = TransformRT{Real3{1_r, 0_r, 0_r}};
    _robot = _scene->CreateArticulatedActor(robot, ExpectOK{});
  }

  void TearDown() override {
    _context->DestroyScene(_scene);
    mochi::DestroyContext(_context);
  }

  /* A graph of `state` alone, built on the scene and reset. */
  void Build(SensorGraph& graph, SensorSceneState& state) {
    graph.Add("state", &state, ExpectOK{});
    graph.SetOutputEnabled("state", true, ExpectOK{});
    graph.Build({.scene = _scene}, ExpectOK{});
    graph.Reset(ExpectOK{});
  }

  std::vector<std::string> LinkNames() const {
    std::vector<std::string> names;
    for (ActorHandle const link : _robot->GetNestedLinkActors(ExpectOK{})) {
      names.emplace_back(_scene->GetActor(link)->GetName());
    }
    return names;
  }

  Context* _context = nullptr;
  Scene* _scene = nullptr;
  ShapeHandle _cube;
  Actor* _box = nullptr;
  Actor* _robot = nullptr;
};

std::vector<std::string> RowNames(SensorBase const& sensor) {
  std::vector<std::string> names;
  for (DynamicString const& label : sensor.GetFormat().axes[0].labels) {
    names.emplace_back(label.c_str());
  }
  return names;
}

/* The pose row of `actor` in `sample`, as the sensor's floats. */
void ExpectRowIsPose(SensorSample const& sample, int row, Actor const& actor) {
  TransformRT const pose = actor.GetRootTransform();
  Real3 const p = pose.GetTranslation();
  Real4 const q = pose.GetRotation().ToReal4();
  std::vector<float> const expected = {
      static_cast<float>(p[0]),
      static_cast<float>(p[1]),
      static_cast<float>(p[2]),
      static_cast<float>(q[0]),
      static_cast<float>(q[1]),
      static_cast<float>(q[2]),
      static_cast<float>(q[3])};
  Span<float const> const values = sample.Floats();
  std::vector<float> const actual(
      values.begin() + row * kPoseListRowFloats, values.begin() + (row + 1) * kPoseListRowFloats);
  EXPECT_EQ(actual, expected);
}

TEST_F(SensorSceneStateTest, CapturesEveryRigidActorAndLinkByDefault) {
  SensorSceneState state(SensorSceneState::Params{}, ExpectOK{});
  SensorGraph graph;
  Build(graph, state);
  graph.Step({.t = 0.0, .dt = 0.0, .step = 0}, ExpectOK{});

  std::vector<std::string> const names = RowNames(state);
  std::set<std::string> expected = {"box"};
  for (std::string const& link : LinkNames()) {
    expected.insert(link);
  }
  EXPECT_EQ(std::set<std::string>(names.begin(), names.end()), expected);
  EXPECT_EQ(names.size(), expected.size());
  EXPECT_EQ(state.GetFormat().kind, kSensorFormatKindPoseList);
  EXPECT_EQ(state.GetFormat().shape, (DynamicArray<SensorDimension>{3, kPoseListRowFloats}));
  for (std::size_t row = 0; row < names.size(); ++row) {
    Actor const* actor = nullptr;
    _scene->ForEachActor([&](Actor const* a) {
      if (names[row] == a->GetName()) {
        actor = a;
      }
    });
    ASSERT_NE(actor, nullptr);
    ExpectRowIsPose(state.Latest(), static_cast<int>(row), *actor);
  }
}

TEST_F(SensorSceneStateTest, AnArticulatedActorStandsForItsLinks) {
  SensorSceneState state({.actors = {"robot", "box"}}, ExpectOK{});
  SensorGraph graph;
  Build(graph, state);
  std::vector<std::string> expected = LinkNames();
  expected.emplace_back("box");
  EXPECT_EQ(RowNames(state), expected);
}

TEST_F(SensorSceneStateTest, AnActorTheSceneLacksFailsInitialization) {
  auto const quiet = SuppressLogError();
  SensorSceneState state({.actors = {"camera_mount"}}, ExpectOK{});
  SensorGraph graph;
  graph.Add("state", &state, ExpectOK{});
  graph.SetOutputEnabled("state", true, ExpectOK{});
  graph.Build({.scene = _scene}, ExpectNotOK{});
}

TEST_F(SensorSceneStateTest, RejectsInvalidParams) {
  for (SensorSceneState::Params const& params : {
           SensorSceneState::Params{.periodMs = -1.0},
           SensorSceneState::Params{.periodMs = 33.2, .phaseMs = 33.2},
           SensorSceneState::Params{.periodMs = 33.2, .phaseMs = -1.0},
           SensorSceneState::Params{.periodMs = 0.0, .phaseMs = 1.0},
           SensorSceneState::Params{.periodMs = 0.0, .randomPhase = true},
       }) {
    SensorSceneState state(params, ExpectNotOK{});
  }
}

/* Steps a graph at `rate` Hz through step `last` and returns each publication step and its
 * nominal trigger time. */
struct Trigger {
  int64_t step = 0;
  double seconds = 0.0;
};

std::vector<Trigger> Published(SensorGraph& graph, SensorSceneState& state, int rate, int last) {
  std::vector<Trigger> published;
  double const dt = 1.0 / rate;
  for (int64_t step = 0; step <= last; ++step) {
    int64_t const before = state.Latest().publishedStep;
    double const t = static_cast<double>(step) * dt;
    graph.Step({.t = t, .dt = step == 0 ? 0.0 : dt, .step = step}, ExpectOK{});
    SensorSample const sample = state.Latest();
    if (sample.publishedStep != before) {
      EXPECT_EQ(sample.publishedStep, step);
      EXPECT_EQ(sample.captureStep, step);
      EXPECT_DOUBLE_EQ(sample.publishedTime, t);
      published.push_back({step, sample.captureTime});
    }
  }
  return published;
}

/* Triggers at phase + 33.2 k ms, each sampled at the first step at or after it: steps are
 * ceil(t rate), computed in tenths of a millisecond so that the expectation is exact. The reset
 * step also publishes. */
std::vector<Trigger> ExpectedTriggers(int phaseTenths, int rate, int last) {
  std::vector<Trigger> expected = {{0, 0.0}};
  for (int64_t k = 0;; ++k) {
    int64_t const tenths = phaseTenths + 332 * k;
    int64_t const step = (tenths * rate + 9'999) / 10'000;
    if (step > last) {
      break;
    }
    if (step == 0) {
      continue;
    }
    expected.push_back({step, static_cast<double>(tenths) / 10'000.0});
  }
  return expected;
}

class SensorSceneStateTriggerTest : public SensorSceneStateTest,
                                    public testing::WithParamInterface<std::tuple<int, int>> {};

TEST_P(SensorSceneStateTriggerTest, SamplesAtTheFirstStepAtOrAfterEachTrigger) {
  auto const [rate, phaseTenths] = GetParam();
  SensorSceneState state(
      {.periodMs = 33.2, .phaseMs = static_cast<double>(phaseTenths) / 10.0}, ExpectOK{});
  SensorGraph graph;
  Build(graph, state);
  int const last = rate; // One second.

  std::vector<Trigger> const published = Published(graph, state, rate, last);
  std::vector<Trigger> const expected = ExpectedTriggers(phaseTenths, rate, last);
  ASSERT_EQ(published.size(), expected.size());
  for (std::size_t i = 0; i < expected.size(); ++i) {
    EXPECT_EQ(published[i].step, expected[i].step) << "trigger " << i;
    EXPECT_NEAR(published[i].seconds, expected[i].seconds, 1e-12) << "trigger " << i;
  }
}

INSTANTIATE_TEST_SUITE_P(
    PeriodsThatDoNotDivideTheStep,
    SensorSceneStateTriggerTest,
    testing::Combine(testing::Values(200, 240), testing::Values(0, 100, 331)));

/* Graph time adds up each step's dt, so a trigger on a step's time comes a little after it (here a
 * float dt: 0.005f is about 1e-10 s short of 5 ms); the step still reaches it, and the sample's
 * times do not pass the step's. */
TEST_F(SensorSceneStateTest, TriggersOnStepTimesSurviveAccumulatedRounding) {
  SensorSceneState state({.actors = {"box"}, .periodMs = 50.0}, ExpectOK{});
  SensorGraph graph;
  Build(graph, state);
  auto const dt = static_cast<double>(0.005F);
  double t = 0.0;
  graph.Step({.t = 0.0, .dt = 0.0, .step = 0}, ExpectOK{});
  std::vector<int64_t> missed;
  for (int64_t step = 1; step <= 200; ++step) {
    t += dt;
    graph.Step({.t = t, .dt = dt, .step = step}, ExpectOK{});
    SensorSample const sample = state.Latest();
    bool const due = step % 10 == 0;
    if (due != (sample.publishedStep == step) || sample.captureTime > t) {
      missed.push_back(step);
    }
  }
  EXPECT_EQ(missed, std::vector<int64_t>{});
}

TEST_F(SensorSceneStateTest, ZeroPeriodCapturesEveryStep) {
  SensorSceneState state(SensorSceneState::Params{}, ExpectOK{});
  SensorGraph graph;
  Build(graph, state);
  std::vector<Trigger> const published = Published(graph, state, 200, 5);
  ASSERT_EQ(published.size(), 6);
  EXPECT_EQ(published.back().step, 5);
  EXPECT_DOUBLE_EQ(published.back().seconds, 0.025);
}

TEST_F(SensorSceneStateTest, HoldsTheSampledPosesBetweenTriggers) {
  SensorSceneState state({.actors = {"box"}, .periodMs = 20.0}, ExpectOK{});
  SensorGraph graph;
  Build(graph, state);
  graph.Step({.t = 0.0, .dt = 0.0, .step = 0}, ExpectOK{});
  double const dt = 0.005;
  for (int64_t step = 1; step <= 4; ++step) {
    _scene->Step(static_cast<real>(dt));
    graph.Step({.t = static_cast<double>(step) * dt, .dt = dt, .step = step}, ExpectOK{});
  }
  // The trigger at 20 ms sampled the falling box at step 4.
  EXPECT_EQ(state.Latest().captureStep, 4);
  ExpectRowIsPose(state.Latest(), 0, *_box);
  float const sampledZ = state.Latest().Floats()[2];

  _scene->Step(static_cast<real>(dt));
  graph.Step({.t = 5 * dt, .dt = dt, .step = 5}, ExpectOK{});
  EXPECT_EQ(state.Latest().captureStep, 4);
  EXPECT_EQ(state.Latest().Floats()[2], sampledZ);
  EXPECT_LT(_box->GetRootTransform().GetTranslation()[2], sampledZ);
}

TEST_F(SensorSceneStateTest, PublishingAnActorDestroyedSinceInitializationFails) {
  SensorSceneState state({.actors = {"box"}}, ExpectOK{});
  SensorGraph graph;
  Build(graph, state);
  graph.Step({.t = 0.0, .dt = 0.0, .step = 0}, ExpectOK{});
  _scene->DestroyActor(_box);
  _box = nullptr;
  graph.Step({.t = 0.005, .dt = 0.005, .step = 1}, ExpectNotOK{});
}

/* The first step after a reset publishes the scene as it is, whatever its dt; a later step with
 * dt = 0 does not. */
TEST_F(SensorSceneStateTest, OnlyTheFirstStepAfterAResetPublishesOffTrigger) {
  SensorSceneState state({.actors = {"box"}, .periodMs = 20.0, .phaseMs = 10.0}, ExpectOK{});
  SensorGraph graph;
  Build(graph, state);
  graph.Step({.t = 0.005, .dt = 0.005, .step = 1}, ExpectOK{});
  EXPECT_EQ(state.Latest().publishedStep, 1);
  graph.Step({.t = 0.005, .dt = 0.0, .step = 2}, ExpectOK{});
  EXPECT_EQ(state.Latest().publishedStep, 1);
}

TEST_F(SensorSceneStateTest, ResetRestartsTheTriggers) {
  SensorSceneState state({.periodMs = 33.2, .phaseMs = 10.0}, ExpectOK{});
  SensorGraph graph;
  Build(graph, state);
  (void)Published(graph, state, 200, 40);

  graph.Reset(ExpectOK{});
  EXPECT_EQ(state.Latest().captureStep, -1);
  std::vector<Trigger> const published = Published(graph, state, 200, 10);
  std::vector<Trigger> const expected = ExpectedTriggers(100, 200, 10);
  ASSERT_EQ(published.size(), expected.size());
  for (std::size_t i = 0; i < expected.size(); ++i) {
    EXPECT_EQ(published[i].step, expected[i].step) << "trigger " << i;
    EXPECT_NEAR(published[i].seconds, expected[i].seconds, 1e-12) << "trigger " << i;
  }
}

TEST_F(SensorSceneStateTest, DrawsItsPhaseFromTheEpisodeSeed) {
  auto const phase = [this](uint64_t seed, std::string const& key) {
    SensorSceneState state(
        {.periodMs = 33.2,
         .randomPhase = true,
         .random = {.episodeSeed = seed, .processKey = DynamicString(key.c_str())}},
        ExpectOK{});
    SensorGraph graph;
    Build(graph, state);
    // The first trigger's sample, after the reset step's, is stamped with the phase.
    std::vector<Trigger> const published = Published(graph, state, 200, 7);
    EXPECT_GE(published.size(), 2);
    return published.at(1).seconds * 1000.0;
  };
  double const first = phase(7, "fixed");
  EXPECT_GE(first, 0.0);
  EXPECT_LT(first, 33.2);
  EXPECT_EQ(phase(7, "fixed"), first);
  EXPECT_NE(phase(8, "fixed"), first);
  EXPECT_NE(phase(7, "wrist"), first);
}

TEST_F(SensorSceneStateTest, RecycledActorHandleRefreshesItsPoseRowLabel) {
  SensorSceneState state({.periodMs = 40.0}, ExpectOK{});
  SensorGraph graph;
  Build(graph, state);
  graph.Step({.t = 0.0, .dt = 0.0, .step = 0}, ExpectOK{});
  uint64_t const originalRevision = state.GetFormatRevision();
  ActorHandle const originalHandle = _box->GetHandle();

  // Reuse the same slot until its entity generation wraps, without stepping the graph.
  RigidActorParams replacement;
  replacement.shape = _cube;
  replacement.name = "replacement";
  replacement.density = 1000_r;
  for (int i = 0; i < 4096; ++i) {
    _scene->DestroyActor(_box);
    _box = _scene->CreateRigidActor(replacement, ExpectOK{});
    ASSERT_NE(_box, nullptr);
    if (_box->GetHandle() == originalHandle) {
      break;
    }
  }
  ASSERT_EQ(_box->GetHandle(), originalHandle);

  graph.MarkSceneActorsChanged();
  graph.Step({.t = 0.01, .dt = 0.01, .step = 1}, ExpectOK{});
  auto const names = RowNames(state);
  auto const links = LinkNames();
  std::set<std::string> expected(links.begin(), links.end());
  expected.insert("replacement");
  EXPECT_EQ(std::set<std::string>(names.begin(), names.end()), expected);
  EXPECT_NE(state.GetFormatRevision(), originalRevision);
  EXPECT_EQ(state.Latest().captureStep, -1);
}

TEST_F(
    SensorSceneStateTest,
    DelayLineActivatedAfterLayoutChangePublishesItsFirstSampleImmediately) {
  SensorSceneState state({}, ExpectOK{});
  SensorDelayLine delay({.delayMs = 30.0, .bufferMs = 100.0}, ExpectOK{});
  SensorGraph graph;
  DynamicArray<DynamicString> const inputs = {"state"};
  graph.Add("state", &state, ExpectOK{});
  graph.Add("delay", &delay, inputs, ExpectOK{});
  graph.SetOutputEnabled("state", true, ExpectOK{});
  graph.Build({.scene = _scene}, ExpectOK{});
  graph.Reset(ExpectOK{});
  graph.Step({.t = 0.0, .dt = 0.0, .step = 0}, ExpectOK{});

  _scene->DestroyActor(_robot);
  graph.MarkSceneActorsChanged();
  graph.Step({.t = 0.01, .dt = 0.01, .step = 1}, ExpectOK{});
  EXPECT_EQ(RowNames(state), (std::vector<std::string>{"box"}));
  graph.AddOutputs(DynamicArray<DynamicString>{"delay"}, ExpectOK{});
  graph.Step({.t = 0.02, .dt = 0.01, .step = 2}, ExpectOK{});

  EXPECT_EQ(delay.Latest().captureStep, 2);
  EXPECT_EQ(delay.Latest().publishedStep, 2);
}

TEST_F(SensorSceneStateTest, ACameraBoundAfterCaptureStartsCanSeeItsLoadedLink) {
  SensorSceneState state({}, ExpectOK{});
  std::optional<SensorCamera> camera;
  SensorGraph graph;
  graph.Add("state", &state, ExpectOK{});
  DynamicArray<DynamicString> const input = {"state"};
  graph.AddNode("bot_b/camera", input, ExpectOK{});
  graph.SetOutputEnabled("state", true, ExpectOK{});
  graph.Build({.scene = _scene}, ExpectOK{});
  graph.Reset(ExpectOK{});
  graph.Step({.t = 0.0, .dt = 0.0, .step = 0}, ExpectOK{});
  ASSERT_EQ(graph.Find("bot_b/camera"), nullptr);
  ASSERT_EQ(state.Latest().captureStep, 0);

  ArticulatedActorParams bot;
  bot.name = "bot_b";
  bot.joints.resize(1);
  bot.links.resize(1);
  bot.joints[0].name = "joint";
  bot.joints[0].type = ArticulatedJointType::Revolute;
  bot.joints[0].axis = Real3{0_r, 0_r, 1_r};
  bot.links[0].name = "link";
  bot.links[0].parentLink = -1;
  bot.links[0].shape = _cube;
  bot.links[0].density = 1000_r;
  Actor* const loaded = _scene->CreateArticulatedActor(bot, ExpectOK{});
  ActorHandle const linkHandle = loaded->GetNestedLinkActors(ExpectOK{})[0];
  Actor* const link = _scene->GetActor(linkHandle);
  ASSERT_NE(link, nullptr);
  camera.emplace(link, SensorCameraParams{}, ExpectOK{});
  graph.BindNode({.name = "bot_b/camera", .sensor = &*camera, .inputs = {"state"}}, ExpectOK{});
  ASSERT_EQ(graph.Find("bot_b/camera"), &*camera);
  ASSERT_EQ(graph.LastStep()->step, 0);

  graph.SetOutputEnabled("bot_b/camera", true, ExpectOK{});
  superdex::Error error;
  auto const quiet = SuppressLogError();
  graph.Build({.scene = _scene}, error);
  ASSERT_TRUE(error.IsOK()) << "The newly bound camera must find its loaded link in the capture";
  graph.Step({.t = 0.01, .dt = 0.01, .step = 1}, ExpectOK{});
  EXPECT_EQ(camera->Latest().captureStep, 1);
}

TEST_F(SensorSceneStateTest, RebuildingAfterActorRemovalCapturesOnlySurvivingActors) {
  SensorSceneState state({}, ExpectOK{});
  SensorGraph graph;
  Build(graph, state);
  graph.Step({.t = 0.0, .dt = 0.0, .step = 0}, ExpectOK{});
  ASSERT_EQ(state.GetFormat().shape[0], 3);

  _scene->DestroyActor(_robot);
  _robot = nullptr;
  graph.Build({.scene = _scene}, ExpectOK{});
  ASSERT_EQ(graph.LastStep()->step, 0);

  superdex::Error error;
  auto const quiet = SuppressLogError();
  graph.Step({.t = 0.01, .dt = 0.01, .step = 1}, error);
  ASSERT_TRUE(error.IsOK())
      << "A rebuilt all-actor capture must discard the destroyed actor's links";
  EXPECT_EQ(state.GetFormat().shape[0], 1);
  EXPECT_EQ(RowNames(state), (std::vector<std::string>{"box"}));
  EXPECT_EQ(state.Latest().captureStep, 1);
}
} // namespace
