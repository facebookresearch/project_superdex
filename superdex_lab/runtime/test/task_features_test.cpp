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

#include "task_features.h"

#include "sensors/rotation_6d.h"

#include <gtest/gtest.h>

#include <clocale>
#include <cmath>
#include <cstdlib>
#include <locale>
#include <numbers>
#include <string>
#include <vector>

using namespace superdex::lab;

namespace {

mochi::Quaternion Yawed(mochi::real yaw) {
  return mochi::Quaternion(0, 0, std::sin(yaw / 2), std::cos(yaw / 2));
}

FeatureScene TcpAndBlock() {
  FeatureScene scene;
  scene.poses["tcp"] = [] {
    return mochi::TransformRT(Yawed(0.2), mochi::Real3{0.4_r, 0.1_r, 0.3_r});
  };
  scene.poses["block"] = [] {
    return mochi::TransformRT(Yawed(0.7), mochi::Real3{0.5_r, -0.1_r, 0.02_r});
  };
  return scene;
}

std::vector<float> Sample(std::string_view name, FeatureScene const& scene) {
  std::string error;
  FeatureReader const reader = MakeFeatureReader(name, scene, {}, error);
  EXPECT_TRUE(reader) << error;
  if (!reader) {
    return {};
  }
  std::vector<float> out(reader.width);
  reader.read(out);
  return out;
}

TEST(TaskFeaturesTest, PoseFeaturesReadThePoseFunctions) {
  FeatureScene const scene = TcpAndBlock();

  EXPECT_EQ(Sample("block.translation_from_base", scene), (std::vector<float>{0.5f, -0.1f, 0.02f}));
  std::vector<float> const quat = Sample("block.rotation_from_base.quat", scene);
  ASSERT_EQ(quat.size(), 4u);
  EXPECT_FLOAT_EQ(quat[2], static_cast<float>(std::sin(0.35)));
  mochi::Real6 const rot6d = Rotation6dFromMatrix(mochi::ToMatrix3x3(Yawed(0.2f)));
  EXPECT_EQ(
      Sample("tcp.rotation_from_base.rot6d", scene),
      std::vector<float>(rot6d.begin(), rot6d.end()));
}

// `_from_<frame>` translations are differences in base axes, not positions in the frame.
// mjlab's quat_unique: the quaternion with w >= 0, the same rotation.
TEST(TaskFeaturesTest, UniqueQuaternionsHaveANonNegativeW) {
  FeatureScene scene;
  scene.poses["cube"] = [] {
    return mochi::TransformRT{mochi::Quaternion(0_r, 0_r, 0.6_r, -0.8_r), mochi::Real3{}};
  };

  std::vector<float> const unique = Sample("cube.rotation_from_base.quat_unique", scene);

  std::vector<float> const expected{0.0f, 0.0f, -0.6f, 0.8f};
  EXPECT_EQ(unique, expected);
  EXPECT_EQ(Sample("cube.rotation_from_base.quat", scene)[3], -0.8f);
}

TEST(TaskFeaturesTest, TranslationFromAFrameIsABaseAxesOffset) {
  FeatureScene const scene = TcpAndBlock();

  std::vector<float> const offset = Sample("block.translation_from_tcp", scene);

  std::vector<float> const expected{0.5f - 0.4f, -0.1f - 0.1f, 0.02f - 0.3f};
  EXPECT_EQ(offset, expected);
}

TEST(TaskFeaturesTest, YawSinCosFoldsTheHeadingDifference) {
  FeatureScene const scene = TcpAndBlock();

  std::vector<float> const sincos = Sample("block.yaw_from_tcp.sincos4", scene);

  ASSERT_EQ(sincos.size(), 2u);
  EXPECT_NEAR(sincos[0], std::sin(4.0 * 0.5), 1e-6);
  EXPECT_NEAR(sincos[1], std::cos(4.0 * 0.5), 1e-6);
}

TEST(TaskFeaturesTest, TheLongestObjectNameWins) {
  FeatureScene scene;
  scene.poses["hand"] = [] {
    return mochi::TransformRT(mochi::Quaternion{}, mochi::Real3{1.0_r, 0.0_r, 0.0_r});
  };
  scene.poses["hand.tip"] = [] {
    return mochi::TransformRT(mochi::Quaternion{}, mochi::Real3{2.0_r, 0.0_r, 0.0_r});
  };

  EXPECT_EQ(Sample("hand.tip.translation_from_base", scene)[0], 2.0f);
  EXPECT_EQ(Sample("hand.translation_from_base", scene)[0], 1.0f);
}

// A target reader reads the group's live targets, and does not need the scene that built it.
TEST(TaskFeaturesTest, TargetsAreReadLive) {
  std::vector<mochi::real> targets{0.1, 0.2};
  FeatureReader reader;
  {
    FeatureScene scene;
    scene.jointGroups["gripper"] = {
        .actor = nullptr, .dofs = {7, 8}, .targets = &targets, .initial = {}, .efforts = {}};
    std::string error;
    reader = MakeFeatureReader("gripper.target", scene, {}, error);
    ASSERT_TRUE(reader) << error;
  }
  targets = {0.3, 0.4};

  std::vector<float> out(reader.width);
  reader.read(out);

  EXPECT_EQ(out, (std::vector<float>{0.3f, 0.4f}));
}

TEST(TaskFeaturesTest, VelocityFeaturesReadTheVelocityFunctions) {
  FeatureScene scene = TcpAndBlock();
  scene.velocities["block"] = [] {
    return Twist{
        .linear = mochi::Real3{0.1_r, -0.2_r, 0.3_r},
        .angular = mochi::Real3{1.0_r, 2.0_r, -3.0_r}};
  };

  EXPECT_EQ(
      Sample("block.linear_velocity_from_base", scene), (std::vector<float>{0.1f, -0.2f, 0.3f}));
  EXPECT_EQ(
      Sample("block.angular_velocity_from_base", scene), (std::vector<float>{1.0f, 2.0f, -3.0f}));
  std::string error;
  // The TCP has a pose but no velocity function here.
  EXPECT_FALSE(MakeFeatureReader("tcp.linear_velocity_from_base", scene, {}, error));
  EXPECT_FALSE(MakeFeatureReader("block.linear_velocity_from_tcp", scene, {}, error));
  EXPECT_FALSE(MakeFeatureReader("block.velocity", scene, {}, error));
}

TEST(TaskFeaturesTest, KineticEnergyFeaturesReadTheEnergyFunctions) {
  FeatureScene scene = TcpAndBlock();
  scene.kineticEnergies["block"] = [] {
    return KineticEnergy{.translation = 0.5, .spin = 0.25, .wobble = 0.125};
  };

  EXPECT_EQ(Sample("block.kinetic_energy.translation", scene), std::vector<float>{0.5f});
  EXPECT_EQ(Sample("block.kinetic_energy.spin", scene), std::vector<float>{0.25f});
  EXPECT_EQ(Sample("block.kinetic_energy.wobble", scene), std::vector<float>{0.125f});
  std::string error;
  // The TCP has a pose but no energy function here.
  EXPECT_FALSE(MakeFeatureReader("tcp.kinetic_energy.spin", scene, {}, error));
  EXPECT_FALSE(MakeFeatureReader("block.kinetic_energy", scene, {}, error));
}

TEST(TaskFeaturesTest, UnknownObservationFeaturesAreErrors) {
  FeatureScene scene = TcpAndBlock();
  scene.jointGroups["franka"] = {
      .actor = nullptr,
      .dofs = {0, 1, 2, 3, 4, 5, 6},
      .targets = nullptr,
      .initial = {},
      .efforts = {}};

  for (char const* name :
       {"block.velocity",
        "table.translation_from_base",
        "block.translation_from_table",
        "block.yaw_from_tcp.sincos0",
        "block.yaw_from_tcp.sincos",
        "franka.target",
        "franka"}) {
    std::string error;
    EXPECT_FALSE(MakeFeatureReader(name, scene, {}, error)) << name;
    EXPECT_NE(error.find(name), std::string::npos) << error;
  }
}

// Values computed with mjlab reorient's own formulas (`reorient/mdp.py:28-60,84-89`: `quat_mul`,
// `quat_conj`, `quat_to_matrix`, then rows 2-3), on world quaternions: the base at Wuji's mount
// rotation (sqrt(1/2), sqrt(1/2), 0, 0), the cube 0.7 rad about (1, 2, 3) and the goal 1.9 rad
// about (-2, 1, 0.5), both in base axes.
TEST(TaskFeaturesTest, RotationErrorInMjlabsLayout) {
  FeatureScene scene;
  mochi::real const half = std::sqrt(mochi::real{0.5});
  scene.worldFromBase = [half] {
    return mochi::TransformRT(
        mochi::Quaternion(half, half, 0, 0), mochi::Real3{0.1_r, 0.2_r, 0.3_r});
  };
  scene.poses["cube"] = [] {
    return mochi::TransformRT(
        mochi::Quaternion(
            0.0916432938695913, 0.1832865877391826, 0.2749298816087739, 0.9393727128473789),
        mochi::Real3{});
  };
  scene.poses["goal"] = [] {
    return mochi::TransformRT(
        mochi::Quaternion(
            -0.7100072613615276, 0.3550036306807638, 0.1775018153403819, 0.5816830894638836),
        mochi::Real3{});
  };

  std::vector<float> const error = Sample("cube.rotation_error_to_goal.rot6d_mjlab", scene);

  std::vector<float> const expected{
      0.177580f, 0.942074f, 0.284537f, -0.940111f, 0.247879f, -0.233980f};
  ASSERT_EQ(error.size(), expected.size());
  for (std::size_t i = 0; i < expected.size(); ++i) {
    EXPECT_NEAR(error[i], expected[i], 1e-5f) << i;
  }
}

TEST(TaskFeaturesTest, RotationErrorInBaseAxesPreservesFixedReference) {
  FeatureScene scene;
  mochi::real const half = std::sqrt(mochi::real{0.5});
  scene.poses["cube"] = [half] { return mochi::TransformRT{mochi::Quaternion{half, 0, 0, half}}; };
  scene.poses["goal"] = [half] { return mochi::TransformRT{mochi::Quaternion{0, 0, half, half}}; };
  scene.worldFromBase = [half] { return mochi::TransformRT{mochi::Quaternion{0, half, 0, half}}; };

  // Last two rows of Rx(90) * Rz(-90), and of that rotation conjugated by Ry(90).
  std::vector<float> const local{0, 0, -1, -1, 0, 0};
  std::vector<float> const world{-1, 0, 0, 0, -1, 0};
  auto const expect = [&](std::string_view feature, std::vector<float> const& want) {
    auto const values = Sample(feature, scene);
    ASSERT_EQ(values.size(), want.size());
    for (std::size_t i = 0; i < want.size(); ++i) {
      EXPECT_NEAR(values[i], want[i], 1e-6f) << feature << " at " << i;
    }
  };
  expect("cube.rotation_error_to_goal.in_base.rot6d_mjlab", local);
  expect("cube.rotation_error_to_goal.rot6d_mjlab", world);
  scene.worldFromBase = [] { return mochi::TransformRT::Identity(); };
  expect("cube.rotation_error_to_goal.in_base.rot6d_mjlab", local);
  expect("cube.rotation_error_to_goal.rot6d_mjlab", local);

  std::string error;
  EXPECT_FALSE(
      MakeFeatureReader("cube.rotation_error_to_goal.in_world.rot6d_mjlab", scene, {}, error));

  // A pose that is itself named `goal.in_base` is still the one read, beside `goal`.
  scene.poses["goal.in_base"] = scene.poses["cube"];
  expect("cube.rotation_error_to_goal.in_base.rot6d_mjlab", {0, 1, 0, 0, 0, 1});
}

// `dr` reads the mean of each key's values this episode, 0 for the constant, 1 for declared keys
// not drawn and a key's i-th value alone as `key[i]`; `episode.progress` reads the env's progress.
TEST(TaskFeaturesTest, DrMeansAndEpisodeProgress) {
  FeatureScene scene;
  std::vector<float> const drawn{1.0f, 2.0f, 6.0f};
  scene.drValues = [&drawn](std::string_view key) {
    return key == "friction" ? mochi::Span<float const>{drawn.data(), drawn.size()}
                             : mochi::Span<float const>{};
  };
  scene.drKeys = {"friction", "mass"};
  scene.progress = [] { return 0.25; };
  std::string error;
  FeatureReader const dr = MakeFeatureReader(
      "dr", scene, FeatureOptions{.keys = {"friction", "", "mass", "friction[2]"}}, error);
  ASSERT_TRUE(dr) << error;
  std::vector<float> values(dr.width);

  dr.read(values);

  EXPECT_EQ(values, (std::vector<float>{3.0f, 0.0f, 1.0f, 6.0f}));
  EXPECT_EQ(Sample("episode.progress", scene), std::vector<float>{0.25f});
  EXPECT_FALSE(MakeFeatureReader("dr", scene, {}, error));
  EXPECT_FALSE(MakeFeatureReader("dr", scene, FeatureOptions{.keys = {"typo"}}, error));
}

// Distances between two poses' origins, horizontally over the world axes gravity leaves: here the
// base frame is turned a quarter turn about x, so the base's z axis is the world's horizontal -y.
TEST(TaskFeaturesTest, DistancesBetweenPoses) {
  FeatureScene scene = TcpAndBlock();
  scene.worldFromBase = [] {
    return mochi::TransformRT{
        mochi::Quaternion(
            std::sin(std::numbers::pi_v<mochi::real> / 4),
            0,
            0,
            std::cos(std::numbers::pi_v<mochi::real> / 4)),
        mochi::Real3{1.0_r, 2.0_r, 0.5_r}};
  };
  scene.gravity = [] { return mochi::Real3{0.0_r, -9.81_r, 0.0_r}; };
  // The block minus the tcp, in base axes, then in world axes.
  double const dx = 0.5 - 0.4;
  double const dy = -0.1 - 0.1;
  double const dz = 0.02 - 0.3;

  EXPECT_NEAR(
      Sample("block.distance_from_tcp", scene)[0], std::sqrt(dx * dx + dy * dy + dz * dz), 1e-6);
  EXPECT_NEAR(Sample("block.horizontal_distance_from_tcp", scene)[0], std::hypot(dx, dz), 1e-6);
  EXPECT_EQ(Sample("tcp.distance_from_tcp", scene), std::vector<float>{0.0f});
  // |world x| and |world y|: the base's x and z.
  std::vector<float> const offset = Sample("block.horizontal_offset_from_tcp", scene);
  ASSERT_EQ(offset.size(), 2u);
  EXPECT_NEAR(offset[0], std::abs(dx), 1e-6);
  EXPECT_NEAR(offset[1], std::abs(dz), 1e-6);
}

// A displacement is from the pose the env captured at the end of the episode's reset, here by
// hand.
TEST(TaskFeaturesTest, DisplacementIsFromTheEpisodesStart) {
  mochi::Real3 position{0.1_r, 0.2_r, 0.3_r};
  FeatureScene scene;
  scene.poses["board"] = [&position] { return mochi::TransformRT{mochi::Quaternion{}, position}; };
  std::string error;
  EXPECT_FALSE(MakeFeatureReader("board.displacement", scene, {}, error));
  std::function<mochi::TransformRT()> tracked;
  mochi::TransformRT start;
  scene.atEpisodeStart = [&](std::function<mochi::TransformRT()> pose) {
    tracked = std::move(pose);
    return std::function<mochi::TransformRT()>{[&start] { return start; }};
  };
  FeatureReader const reader = MakeFeatureReader("board.displacement", scene, {}, error);
  ASSERT_TRUE(reader) << error;
  start = tracked();
  float drift = -1.0f;

  position = {0.1_r, 0.203_r, 0.296_r};
  reader.read({&drift, 1});

  EXPECT_NEAR(drift, 0.005, 1e-6);
}

/* A decimal comma, as many locales write numbers. */
struct DecimalComma : std::numpunct<char> {
  char do_decimal_point() const override {
    return ',';
  }
};

// A float reads as std::from_chars reads it, whatever the process's locale: "0.5" in a
// decimal-comma locale too, where std::strtof stops at the point, and no leading space or plus,
// hexadecimal or text after the number.
TEST(ParseFloatTest, ReadsAsFromCharsInAnyLocale) {
  std::string const numeric = std::setlocale(LC_NUMERIC, nullptr);
  bool comma = false;
  for (char const* name : {"de_DE.UTF-8", "de_DE", "de-DE", "en_DK.UTF-8"}) {
    if (std::setlocale(LC_NUMERIC, name) != nullptr) {
      comma = std::localeconv()->decimal_point[0] == ',';
      break;
    }
  }
  std::locale const global =
      std::locale::global(std::locale{std::locale::classic(), new DecimalComma});
  if (comma) {
    char* end = nullptr;
    std::strtof("0.5", &end);
    EXPECT_EQ(*end, '.');
  }
  float value = 0.0f;
  EXPECT_TRUE(ParseFloat("0.5", value));
  EXPECT_EQ(value, 0.5f);
  EXPECT_TRUE(ParseFloat("-2.5e-1", value));
  EXPECT_EQ(value, -0.25f);
  EXPECT_TRUE(ParseFloat("1e+2", value));
  EXPECT_EQ(value, 100.0f);
  for (char const* refused : {"", "+0.5", " 0.5", "0.5 ", "0,5", "0x1p0", "1e", "abc"}) {
    EXPECT_FALSE(ParseFloat(refused, value)) << refused;
  }
  std::locale::global(global);
  std::setlocale(LC_NUMERIC, numeric.c_str());
}

} // namespace
