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
#include <superdex_robotics/utils/file_utils.h>

#include <gtest/gtest.h>

#include <filesystem>
#include <numbers>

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

} // namespace
