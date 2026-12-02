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
#include <mochi_core/utils/defer.h>
#include <mochi_physics/mochi_physics.h>
#include <superdex_robotics/sensors/sensor_camera.h>
#include <superdex_robotics/sensors/sensor_delay_line.h>
#include <superdex_robotics/sensors/sensor_graph.h>
#include <superdex_robotics/sensors/sensor_scene_state.h>
#include <superdex_robotics/utils/file_utils.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <numbers>
#include <random>
#include <string>
#include <vector>

using namespace mochi;
using namespace superdex::robotics;
using namespace mochi::test;

namespace {

constexpr char const* kCameraJson =
    R"({"width": 640, "height": 480, "fx": 500, "fy": 400, "cx": 320.5, "cy": 240.25,)"
    R"( "nearClip": 0.01, "farClip": 10})";

SensorCameraParams CameraParams() {
  return {
      .width = 640,
      .height = 480,
      .fx = 500_r,
      .fy = 400_r,
      .cx = 320.5_r,
      .cy = 240.25_r,
      .nearClip = 0.01_r,
      .farClip = 10_r,
  };
}

void ExpectSameParams(SensorCameraParams const& a, SensorCameraParams const& b) {
  EXPECT_EQ(a.width, b.width);
  EXPECT_EQ(a.height, b.height);
  EXPECT_EQ(a.fx, b.fx);
  EXPECT_EQ(a.fy, b.fy);
  EXPECT_EQ(a.cx, b.cx);
  EXPECT_EQ(a.cy, b.cy);
  EXPECT_EQ(a.nearClip, b.nearClip);
  EXPECT_EQ(a.farClip, b.farClip);
}

/* The camera's world pose in one of its samples: its link's row there times parentFromSensor. */
TransformRT PoseInSample(SensorCamera const& camera, SensorSample const& sample) {
  Span<DynamicString const> const rows = MakeConstSpan(camera.GetFormat().axes[0].labels);
  auto const* const row =
      std::find(rows.begin(), rows.end(), DynamicString(camera.GetActor()->GetName()));
  EXPECT_NE(row, rows.end());
  float const* const pose = sample.Floats().data() + (row - rows.begin()) * kPoseListRowFloats;
  TransformRT const worldFromLink{
      Quaternion{pose[3], pose[4], pose[5], pose[6]}, Real3{pose[0], pose[1], pose[2]}};
  return worldFromLink * camera.GetParentFromSensor();
}

void ExpectNearPixel(Real3 const& projected, Real3 const& expected) {
  EXPECT_NEAR(projected[0], expected[0], 1e-3);
  EXPECT_NEAR(projected[1], expected[1], 1e-3);
  EXPECT_NEAR(projected[2], expected[2], 1e-5);
}

TEST(SensorCameraTest, InlineJsonParams) {
  SensorCamera const camera(nullptr, kCameraJson, ExpectOK{});
  EXPECT_TRUE(camera.IsConfigured());
  ExpectSameParams(camera.GetParams(), CameraParams());
}

TEST(SensorCameraTest, ParamsFileRoundTrip) {
  std::filesystem::path const file = std::filesystem::temp_directory_path() /
      ("sensor_camera_test_" + std::to_string(std::random_device{}()) + ".superdex_sensor");
  MOCHI_DEFER(std::filesystem::remove(file));
  SaveParamsToFile(CameraParams(), file.string(), ExpectOK{});
  SensorCamera const camera(nullptr, file.string(), ExpectOK{});
  ExpectSameParams(camera.GetParams(), CameraParams());
}

TEST(SensorCameraTest, EmptyParamsAreAnUnconfiguredCamera) {
  SensorCamera const camera(nullptr, "", ExpectOK{});
  EXPECT_FALSE(camera.IsConfigured());
}

TEST(SensorCameraTest, InvalidParamsAreRefused) {
  auto const quiet = SuppressLogWarning();
  for (
      char const* json : {
          R"({"width": 0, "height": 480, "fx": 500, "fy": 400, "cx": 320, "cy": 240, "nearClip": 0.01, "farClip": 10})",
          R"({"width": 640, "height": -1, "fx": 500, "fy": 400, "cx": 320, "cy": 240, "nearClip": 0.01, "farClip": 10})",
          R"({"width": 640, "height": 480, "fx": 0, "fy": 400, "cx": 320, "cy": 240, "nearClip": 0.01, "farClip": 10})",
          R"({"width": 640, "height": 480, "fx": 500, "fy": -400, "cx": 320, "cy": 240, "nearClip": 0.01, "farClip": 10})",
          R"({"width": 640, "height": 480, "fx": 500, "fy": 400, "cx": 320, "cy": 240, "nearClip": 0, "farClip": 10})",
          R"({"width": 640, "height": 480, "fx": 500, "fy": 400, "cx": 320, "cy": 240, "nearClip": 10, "farClip": 10})",
          R"({"width": 640, "height": 480, "fx": 500, "fy": 400, "cx": 320, "cy": 240, "nearClip": 0.01})",
          R"({"width": 640, "height": 480, "fx": 500, "fy": 400, "nearClip": 0.01, "farClip": 10})",
          R"({"width": 640, "height": 480, "fx": 500, "fy": 400, "cx": 320, "nearClip": 0.01, "farClip": 10})",
          R"({"width": 640, "height": 480, "fx": 500, "fy": 400, "cx": 320, "cy": 240, "nearClip": 0.01, "farClip": 10, "fov": 60})",
          R"({"width": 640, "height": 480, "fx": 500, "fy": 400, "cx": 320, "cy": 240, "nearClip": 0.01, "farClip": 10, "lookAt": [0, 0, 0]})",
          R"({"width": 640, "height": 480, "fx": 500, "fy": 400, "cx": 320, "cy": 240, "nearClip": 0.01, "farClip": 10, "exposure": {"vignette": 1.5}})",
          R"([640, 480])",
          R"({})",
          R"({"exposure": {}})",
          R"({"exposure": {"vignette": 0.2}})",
          R"({"nearClip": 0})",
      }) {
    SCOPED_TRACE(json);
    Error error;
    SensorCamera const camera(nullptr, json, error);
    EXPECT_FALSE(error.IsOK());
  }
}

/* Assets written before cameras had intrinsics still load, as unconfigured cameras, without a
 * warning. */
TEST(SensorCameraTest, RetiredParamsLoadAsAnUnconfiguredCamera) {
  SensorCamera const camera(
      nullptr,
      R"({"name": "wrist", "imageWidth": 96, "imageHeight": 96, "fovVerticalDeg": 42, "nearClip": 0, "lookAt": [1, 2, 3]})",
      ExpectOK{});
  EXPECT_FALSE(camera.IsConfigured());
}

TEST(SensorCameraTest, SetParamsRefusesInvalidParamsAndKeepsTheCurrentOnes) {
  SensorCamera camera(nullptr, CameraParams(), ExpectOK{});
  SensorCameraParams bad = CameraParams();
  bad.farClip = 0.001_r;
  camera.SetParams(bad, ExpectNotOK{});
  ExpectSameParams(camera.GetParams(), CameraParams());
}

/* A scene camera 3 m up at (1, 2), looking straight down with the image's right along world +X.
 * Its optical axes in the world: x = +X, y = -Y, z = -Z. */
TEST(SensorCameraTest, ProjectsWorldPointsThroughItsPoseAndIntrinsics) {
  SensorCamera camera(nullptr, CameraParams(), ExpectOK{});
  camera.SetParentFromSensor(TransformRT{Quaternion{1_r, 0_r, 0_r, 0_r}, Real3{1_r, 2_r, 3_r}});
  // Straight below: the principal point, 3 m deep.
  ExpectNearPixel(camera.ProjectWorldPoint({1_r, 2_r, 0_r}), {320.5_r, 240.25_r, 3_r});
  // Offset (0.2, -0.1, -2) from the camera is optical (0.2, 0.1, 2):
  // u = 500 * 0.2 / 2 + 320.5, v = 400 * 0.1 / 2 + 240.25.
  ExpectNearPixel(camera.ProjectWorldPoint({1.2_r, 1.9_r, 1_r}), {370.5_r, 260.25_r, 2_r});
}

class SensorCameraOnALinkTest : public testing::Test {
 protected:
  void SetUp() override {
    _context = CreateContext(0);
    _scene = _context->CreateScene("SensorCameraOnALinkTest");
  }

  void TearDown() override {
    _context->DestroyScene(_scene);
    DestroyContext(_context);
  }

  /* A base link at the origin and, one meter along +X, a link that turns about +Z. */
  Actor* CreateArm() {
    auto&& [coordinates, connectivity] = CreateMinimalTetMeshUnitCube();
    ShapeHandle const shape = _context->CreateTetMeshShape(
        Flatten(MakeSpan(coordinates)), Flatten(MakeSpan(connectivity)), ExpectOK{});
    ArticulatedActorParams params;
    params.name = "arm";
    params.joints.resize(2);
    params.links.resize(2);
    for (int i = 0; i < 2; ++i) {
      params.joints[i].name = i == 0 ? "base_joint" : "elbow";
      params.joints[i].type = ArticulatedJointType::Revolute;
      params.joints[i].axis = Real3{0_r, 0_r, 1_r};
      params.links[i].name = i == 0 ? "base" : "forearm";
      params.links[i].parentLink = i - 1;
      params.links[i].shape = shape;
      params.links[i].density = 1000_r;
    }
    params.joints[1].parentLinkFromJoint = TransformRT{Real3{1_r, 0_r, 0_r}};
    return _scene->CreateArticulatedActor(params, ExpectOK{});
  }

  Context* _context = nullptr;
  Scene* _scene = nullptr;
};

/* The camera sits 0.5 m above the forearm's origin, looking along the forearm's +X with its +Z up.
 */
TEST_F(SensorCameraOnALinkTest, FollowsItsLink) {
  Actor* const arm = CreateArm();
  Span<ActorHandle const> const links = arm->GetNestedLinkActors(ExpectOK{});
  SensorCamera camera(_scene->GetActor(links[1]), CameraParams(), ExpectOK{});
  camera.SetParentFromSensor(
      TransformRT{Quaternion{-0.5_r, 0.5_r, -0.5_r, 0.5_r}, Real3{0_r, 0_r, 0.5_r}});

  // Elbow straight: the camera is at (1, 0, 0.5) looking along world +X.
  arm->SetArticulatedPoseFromJoints(DynamicArray<real>{0_r, 0_r}, ExpectOK{});
  ExpectNearPixel(camera.ProjectWorldPoint({3_r, 0_r, 0.5_r}), {320.5_r, 240.25_r, 2_r});

  // Elbow at 90 degrees: it looks along world +Y, with the image's right along world +X. A point
  // 2 m ahead and 0.5 m to the right is optical (0.5, 0, 2).
  arm->SetArticulatedPoseFromJoints(
      DynamicArray<real>{0_r, std::numbers::pi_v<real> / 2_r}, ExpectOK{});
  ExpectNearPixel(
      camera.ProjectWorldPoint({1.5_r, 2_r, 0.5_r}), {500_r * 0.25_r + 320.5_r, 240.25_r, 2_r});

  // Base joint at 90 degrees, elbow straight: the whole arm turns about world +Z, so the camera is
  // at (0, 1, 0.5) looking along world +Y. The same point 2 m ahead and 0.5 m to the right (+X).
  arm->SetArticulatedPoseFromJoints(
      DynamicArray<real>{std::numbers::pi_v<real> / 2_r, 0_r}, ExpectOK{});
  ExpectNearPixel(
      camera.ProjectWorldPoint({0.5_r, 3_r, 0.5_r}), {500_r * 0.25_r + 320.5_r, 240.25_r, 2_r});
}

TEST(SensorCameraTest, AGraphCannotSelectACameraWithoutAnInput) {
  SensorCamera camera(nullptr, CameraParams(), ExpectOK{});
  {
    SensorGraph graph;
    graph.Add("camera", &camera, ExpectOK{});
    graph.Build({}, ExpectOK{});
  }
  SensorGraph graph;
  graph.Add("camera", &camera, ExpectOK{});
  graph.SetOutputEnabled("camera", true, ExpectOK{});
  graph.Build({}, ExpectNotOK{});
}

TEST_F(SensorCameraOnALinkTest, ABotCameraNeedsItsLinkInItsInput) {
  auto const quiet = SuppressLogError();
  Actor* const arm = CreateArm();
  Span<ActorHandle const> const links = arm->GetNestedLinkActors(ExpectOK{});
  SensorSceneState state(
      {.actors = {DynamicString(_scene->GetActor(links[0])->GetName())}}, ExpectOK{});
  SensorCamera camera(_scene->GetActor(links[1]), CameraParams(), ExpectOK{});
  SensorGraph graph;
  graph.Add("state", &state, ExpectOK{});
  DynamicArray<DynamicString> const input = {"state"};
  graph.Add("camera", &camera, input, ExpectOK{});
  graph.SetOutputEnabled("camera", true, ExpectOK{});
  graph.Build({.scene = _scene}, ExpectNotOK{});
}

/* A wrist camera behind a capture clock: a trigger every 33.2 ms and a 41.9 ms latency at 200 Hz
 * physics, while the elbow turns. At each 50 ms decision the camera shows the newest capture
 * published by the scene state at least 41.9 ms ago (the reset scene before any), and its pose is
 * the one it had at that capture. */
TEST_F(SensorCameraOnALinkTest, ShowsTheNewestCaptureItsClockDelivered) {
  Actor* const arm = CreateArm();
  Span<ActorHandle const> const links = arm->GetNestedLinkActors(ExpectOK{});
  SensorSceneState state({.periodMs = 33.2}, ExpectOK{});
  SensorDelayLine latency({.delayMs = 41.9, .bufferMs = 200.0}, ExpectOK{});
  SensorCamera camera(_scene->GetActor(links[1]), CameraParams(), ExpectOK{});
  camera.SetParentFromSensor(TransformRT{Real3{0.5_r, 0_r, 0_r}});
  SensorGraph graph;
  graph.Add("state", &state, ExpectOK{});
  DynamicArray<DynamicString> const stateInput = {"state"};
  DynamicArray<DynamicString> const latencyInput = {"latency"};
  graph.Add("latency", &latency, stateInput, ExpectOK{});
  graph.Add("camera", &camera, latencyInput, ExpectOK{});
  graph.SetOutputEnabled("camera", true, ExpectOK{});
  graph.Build({.scene = _scene}, ExpectOK{});
  graph.Reset(ExpectOK{});

  std::vector<TransformRT> poses;
  for (int64_t step = 0; step <= 60; ++step) {
    arm->SetArticulatedPoseFromJoints(
        DynamicArray<real>{0_r, 0.02_r * static_cast<real>(step)}, ExpectOK{});
    poses.push_back(camera.GetWorldTransform());
    graph.Step(
        {.t = 0.005 * static_cast<double>(step), .dt = step == 0 ? 0.0 : 0.005, .step = step},
        ExpectOK{});
    if (step % 10 != 0) {
      continue;
    }
    // In tenths of a millisecond, trigger k is at 332 k and each step is 50. The 419 delay
    // takes 9 steps after the source publishes, not 9 steps after the nominal trigger.
    int64_t trigger = -1;
    while ((332 * (trigger + 1) + 49) / 50 + 9 <= step) {
      ++trigger;
    }
    int64_t const captureStep = trigger < 0 ? 0 : (332 * trigger + 49) / 50;
    SensorSample const sample = camera.Latest();
    SCOPED_TRACE(step);
    EXPECT_EQ(sample.captureStep, captureStep);
    EXPECT_NEAR(
        sample.captureTime, trigger < 0 ? 0.0 : 332e-4 * static_cast<double>(trigger), 1e-12);
    TransformRT const shown = PoseInSample(camera, sample);
    TransformRT const expected = poses[static_cast<std::size_t>(captureStep)];
    EXPECT_NEAR(Norm(shown.GetTranslation() - expected.GetTranslation()), 0_r, 1e-5_r);
    EXPECT_NEAR(
        Abs(Dot(shown.GetRotation().ToReal4(), expected.GetRotation().ToReal4())), 1_r, 1e-5_r);
  }
  // At the last decision the camera shows the arm 41.9-75.1 ms ago, not as it is.
  EXPECT_GT(
      Norm(
          PoseInSample(camera, camera.Latest()).GetTranslation() -
          camera.GetWorldTransform().GetTranslation()),
      1e-3_r);
}

/* Decision period [s] of the capture clock tests. */
double constexpr kDecisionSeconds = 0.05;

/* The capture shown at decision k must have been published by the scene state early enough to
 * wait out the delay. Find the last eligible physics step, then the last trigger reached by it.
 * With `allowance`, include the scene state's rounding tolerance. */
int64_t ExpectedCaptureStep(
    int k,
    double delaySteps,
    double periodSteps,
    double phaseSteps,
    int substeps,
    bool allowance) {
  int64_t const lastEligibleStep =
      k * substeps - static_cast<int64_t>(std::ceil(delaySteps * substeps));
  if (lastEligibleStep <= 0) {
    return 0;
  }
  double const cutoff = static_cast<double>(lastEligibleStep) / substeps;
  double const roundoff = allowance ? 1e-9 / kDecisionSeconds : 0.0;
  double const scale = allowance ? 1.0 + 1e-7 : 1.0;
  double const cycle = std::floor((cutoff * scale + roundoff - phaseSteps) / periodSteps);
  double const trigger = phaseSteps + cycle * periodSteps;
  return trigger <= 0.0 ? 0
                        : static_cast<int64_t>(std::ceil((trigger - roundoff) * substeps / scale));
}

/* Check publication-relative latency at 20 Hz decisions and 200 or 240 Hz physics with v112's
 * 33.2 ms period, 67.3 and 41.9 ms latencies, and random trigger phases. */
TEST_F(SensorCameraOnALinkTest, MatchesThePublicationRelativeCaptureClock) {
  Actor* const arm = CreateArm();
  Span<ActorHandle const> const links = arm->GetNestedLinkActors(ExpectOK{});
  std::mt19937 random(20261119);
  std::vector<std::string> mismatches;
  int constexpr kDecisions = 2 * 2 * 25 * 301;
  int early = 0;
  for (int const substeps : {10, 12}) {
    for (double const delayMs : {67.3, 41.9}) {
      for (int trial = 0; trial < 25; ++trial) {
        double const phaseMs = std::uniform_real_distribution<double>(0.0, 33.2)(random);
        SensorSceneState state({.periodMs = 33.2, .phaseMs = phaseMs}, ExpectOK{});
        SensorDelayLine latency({.delayMs = delayMs, .bufferMs = 200.0}, ExpectOK{});
        SensorCamera camera(_scene->GetActor(links[1]), CameraParams(), ExpectOK{});
        SensorGraph graph;
        graph.Add("state", &state, ExpectOK{});
        DynamicArray<DynamicString> const stateInput = {"state"};
        DynamicArray<DynamicString> const latencyInput = {"latency"};
        graph.Add("latency", &latency, stateInput, ExpectOK{});
        graph.Add("camera", &camera, latencyInput, ExpectOK{});
        graph.SetOutputEnabled("camera", true, ExpectOK{});
        graph.Build({.scene = _scene}, ExpectOK{});
        graph.Reset(ExpectOK{});
        double const dt = kDecisionSeconds / substeps;
        for (int64_t step = 0; step <= 300 * substeps; ++step) {
          graph.Step(
              {.t = static_cast<double>(step) * dt, .dt = step == 0 ? 0.0 : dt, .step = step},
              ExpectOK{});
          if (step % substeps != 0) {
            continue;
          }
          int const k = static_cast<int>(step / substeps);
          int64_t const exact =
              ExpectedCaptureStep(k, delayMs / 50.0, 33.2 / 50.0, phaseMs / 50.0, substeps, false);
          int64_t const expected =
              ExpectedCaptureStep(k, delayMs / 50.0, 33.2 / 50.0, phaseMs / 50.0, substeps, true);
          early += expected != exact ? 1 : 0;
          if (camera.Latest().captureStep != expected) {
            mismatches.push_back(
                std::to_string(substeps) + " substeps, delay " + std::to_string(delayMs) +
                ", phase " + std::to_string(phaseMs) + ", decision " + std::to_string(k));
          }
        }
      }
    }
  }
  EXPECT_EQ(mismatches, std::vector<std::string>{});
  // The allowance moves a capture one physics step earlier than the reference at few decisions.
  EXPECT_LT(early, kDecisions / 100);
}

} // namespace
