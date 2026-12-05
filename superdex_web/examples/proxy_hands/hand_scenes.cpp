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

// The built-in proxy hand scenes: a tracked right hand, scripted, at the workbench. The hand that
// follows it is the OpenXR hand bot, or a robot hand retargeted from it.

#include "hand_scenes.h"

#include <cmath>
#include <numbers>

namespace superdex::web {

namespace {

using mochi::real;
using mochi::Real3;

constexpr char const* kOpenXRHand =
    "/bots/hands/openxr/right/openxr_hand_lowpoly_right.superdex_bot";
constexpr char const* kT3Hand =
    "/bots/hands/dg5f_long/right/dg5f_long_right_retarget_openxr.superdex_ik";
constexpr char const* kT5Hand =
    "/bots/hands/wuji_hand2_beta1/right/wuji_hand2_beta1_right_retarget_openxr.superdex_ik";
// The Wuji hand with its deformable skin, retargeted as the Wuji hand is.
constexpr char const* kT5SkinnedBot =
    "/bots/hands/wuji_hand2_beta1/right/wuji_hand2_beta1_skinned_right.superdex_bot";
constexpr real kTop = 0.9_r; // [m]: the workbench's top
// The fingertip press: how far the hand curls, its thumb toward its index finger, and its wrist
// height, which puts the tracked fingertips 2.5 cm into the top.
constexpr real kFingertipsGrip = 0.5_r;
constexpr real kFingertipsPinch = 0.1_r;
constexpr real kFingertipsWrist = 0.083_r; // [m] above the top
// The cylinder grasp: how far the hand closes, its thumb toward its index finger, and where its
// wrist goes, beside the cylinder.
constexpr real kCylinderGrip = 0.55_r;
constexpr real kCylinderPinch = 0.3_r;
constexpr Real3 kCylinderWrist{-0.107_r, -0.045_r, kTop + 0.05_r};
constexpr real kCylinderPress = -0.01_r; // [m]

// A palm-down right hand, its fingers pointing along +X.
HandKey Key(double time, Real3 const& wrist, real grip = 0.1_r, real pinch = 0_r) {
  HandKey key;
  key.time = time;
  key.wrist = wrist;
  key.grip = grip;
  key.pinch = pinch;
  return key;
}

// A right hand with its fingers along @p fingers and the back of the hand toward @p back.
HandKey Key(
    double time,
    Real3 const& wrist,
    Real3 const& fingers,
    Real3 const& back,
    real grip = 0.1_r,
    real pinch = 0_r) {
  HandKey key = Key(time, wrist, grip, pinch);
  key.fingers = fingers;
  key.back = back;
  return key;
}

// A camera on @p target, @p yaw about +Z from +X and @p pitch above the XY plane [deg].
OrbitCamera Camera(Real3 const& target, double yaw, double pitch, double distance) {
  OrbitCamera camera;
  camera.target = target;
  camera.yaw = yaw * std::numbers::pi / 180.0;
  camera.pitch = pitch * std::numbers::pi / 180.0;
  camera.distance = distance; // [m]
  return camera;
}

// A hand that follows the tracked hand from @p offset.
HandSpec Hand(std::string const& assetsRoot, char const* file, Real3 const& offset = {}) {
  HandSpec spec;
  spec.file = assetsRoot + file;
  spec.worldFromTrack = mochi::TransformRT(mochi::Quaternion::Identity(), offset);
  return spec;
}

HandSpec SkinnedWujiHand(std::string const& assetsRoot, Real3 const& offset) {
  HandSpec spec = Hand(assetsRoot, kT5Hand, offset);
  spec.bot = assetsRoot + kT5SkinnedBot;
  return spec;
}

// The hand presses down on the bare top and keeps pushing: its tracked wrist goes 6 cm lower than
// the hand can, and the hand flattens on the top instead. Then it curls its fingers a little, tips
// down, and pushes its fingertips into the top: their pads press flat and the fingers bend back.
std::vector<HandKey> Press() {
  real const tilt = 0.3_r; // [rad] the fingers point down, the palm toward the back
  Real3 const fingers{std::cos(tilt), 0_r, -std::sin(tilt)};
  Real3 const back{std::sin(tilt), 0_r, std::cos(tilt)};
  auto const curled = [&](double time, real height) {
    return Key(
        time, {-0.1_r, 0_r, kTop + height}, fingers, back, kFingertipsGrip, kFingertipsPinch);
  };
  return {
      Key(0.0, {-0.1_r, 0_r, kTop + 0.16_r}),
      Key(1.5, {-0.1_r, 0_r, kTop + 0.05_r}),
      Key(3.0, {-0.1_r, 0_r, kTop - 0.03_r}, 0.05_r),
      Key(4.5, {-0.06_r, 0_r, kTop - 0.03_r}, 0.05_r),
      Key(6.0, {-0.1_r, 0_r, kTop + 0.16_r}),
      curled(7.0, 0.16_r),
      curled(8.5, kFingertipsWrist),
      curled(10.0, kFingertipsWrist),
      Key(11.5, {-0.1_r, 0_r, kTop + 0.16_r}),
      Key(12.5, {-0.1_r, 0_r, kTop + 0.16_r}),
  };
}

// The hand reaches over a block at the origin, pinches it between its thumb and index finger, lifts
// it 12 cm, sets it down and lets go.
std::vector<HandKey> Pinch() {
  Real3 const wrist{-0.111_r, -0.02_r, kTop + 0.076_r};
  Real3 const above = wrist + Real3{0_r, 0_r, 0.12_r};
  real const grip = 0_r;
  real const pinch = 1_r;
  return {
      Key(0.0, above + Real3{-0.05_r, 0_r, 0.04_r}),
      Key(1.5, above),
      Key(2.5, wrist),
      Key(3.5, wrist, grip, pinch),
      Key(5.0, above, grip, pinch),
      Key(6.0, above, grip, pinch),
      Key(7.5, wrist, grip, pinch),
      Key(8.5, wrist),
      Key(9.5, above + Real3{-0.05_r, 0_r, 0.04_r}),
      Key(10.0, above + Real3{-0.05_r, 0_r, 0.04_r}),
  };
}

// The hand reaches for a cylinder at the origin from its side, palm toward it and thumb up as in a
// handshake. Its thumb turns out on the way, so that the cylinder comes between the thumb and the
// fingers; it closes them around it, lifts it, sets it down and lets go.
std::vector<HandKey> GraspCylinder() {
  Real3 const fingers{1_r, 0_r, 0_r};
  Real3 const back{0_r, -1_r, 0_r};
  Real3 const wrist = kCylinderWrist;
  Real3 const away = wrist + Real3{0_r, -0.1_r, 0.03_r};
  Real3 const lifted = wrist + Real3{0_r, 0_r, 0.12_r};
  // It sets the cylinder down a little lower than it took it, so that the cylinder stands flat on
  // the top before the hand lets go, and it leaves along its fingers' length, its thumb clear.
  Real3 const placed = wrist + Real3{0_r, 0_r, kCylinderPress};
  Real3 const left = placed + Real3{-0.1_r, -0.04_r, 0.02_r};
  auto const key = [&](double time, Real3 const& at, real thumbOut, real grip = 0.1_r) {
    HandKey k = Key(time, at, fingers, back, grip, grip > 0.1_r ? kCylinderPinch : 0_r);
    k.thumbOut = thumbOut;
    return k;
  };
  return {
      key(0.0, away + Real3{0_r, 0_r, 0.05_r}, 0_r),
      key(1.5, away, 1_r),
      key(2.5, wrist, 1_r),
      key(3.5, wrist, 1_r, kCylinderGrip),
      key(5.0, lifted, 1_r, kCylinderGrip),
      key(6.0, lifted, 1_r, kCylinderGrip),
      key(7.5, placed, 1_r, kCylinderGrip),
      key(9.5, placed, 1_r),
      key(10.5, left, 1_r),
      key(11.0, left, 0_r),
  };
}

} // namespace

std::optional<HandScene> GetHandScene(std::string_view name, std::string const& assetsRoot) {
  HandScene scene;
  if (name == "hands_press") {
    scene.prefab = assetsRoot + "/prefabs/workbench/workbench.superdex_prefab";
    scene.options.hands = {Hand(assetsRoot, kOpenXRHand)};
    scene.options.handMotion = Press();
    scene.camera = Camera({-0.02_r, 0_r, kTop + 0.03_r}, 70_r, 14_r, 0.5_r);
  } else if (name == "hands_cylinder") {
    scene.prefab = assetsRoot + "/prefabs/workbench/tuning/cylinder_on_top.superdex_prefab";
    scene.options.hands = {Hand(assetsRoot, kOpenXRHand)};
    scene.options.handMotion = GraspCylinder();
    scene.camera = Camera({-0.02_r, -0.02_r, kTop + 0.08_r}, 160_r, 25_r, 0.5_r);
  } else if (name == "hands_pinch") {
    scene.prefab = assetsRoot + "/prefabs/workbench/tuning/block_on_top.superdex_prefab";
    scene.options.hands = {Hand(assetsRoot, kOpenXRHand)};
    scene.options.handMotion = Pinch();
    scene.camera = Camera({0_r, 0_r, kTop + 0.06_r}, 45_r, 18_r, 0.55_r);
  } else if (name == "hands_robots_press") {
    // The tracked hand presses into the top, followed by a proxy hand, T3's hand, T5's hand and
    // T5's hand with its skin, side by side.
    scene.prefab = assetsRoot + "/prefabs/workbench/workbench.superdex_prefab";
    scene.options.hands = {
        Hand(assetsRoot, kOpenXRHand, {0_r, -0.45_r, 0_r}),
        Hand(assetsRoot, kT3Hand, {0_r, -0.15_r, 0_r}),
        Hand(assetsRoot, kT5Hand, {0_r, 0.15_r, 0_r}),
        SkinnedWujiHand(assetsRoot, {0_r, 0.45_r, 0_r})};
    scene.options.handMotion = Press();
    scene.camera = Camera({-0.03_r, 0_r, kTop + 0.06_r}, 20_r, 30_r, 1.15_r);
  } else if (name == "hands_robots") {
    // The same tracked hand pinches a block, followed by the same four hands, each placed where its
    // own pinch closes on its block.
    scene.prefab = assetsRoot + "/prefabs/workbench/tuning/blocks_on_top.superdex_prefab";
    scene.options.hands = {
        Hand(assetsRoot, kOpenXRHand, {0_r, -0.45_r, 0_r}),
        Hand(assetsRoot, kT3Hand, {-0.016_r, -0.17_r, 0.024_r}),
        Hand(assetsRoot, kT5Hand, {-0.024_r, 0.144_r, 0.017_r}),
        SkinnedWujiHand(assetsRoot, {-0.024_r, 0.444_r, 0.017_r})};
    scene.options.handMotion = Pinch();
    scene.camera = Camera({-0.03_r, 0_r, kTop + 0.08_r}, 20_r, 34_r, 1.1_r);
  } else {
    return std::nullopt;
  }
  return scene;
}

} // namespace superdex::web
