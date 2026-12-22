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

#include "dr/apply.h"
#include "superdex_assets.h"

#include <superdex_lab/controllers/lab_joint_pd.h>
#include <superdex_lab/task_env_config.h>

#include <mochi_core/test/log_suppression.h>
#include <mochi_core/test/mochi_test_helpers.h>
#include <mochi_core/utils/defer.h>
#include <mochi_core/utils/file_utils.h>
#include <mochi_physics/utils/mochi_prefab.h>
#include <superdex_robotics/controllers/controller_basic_jsc_pd.h>
#include <superdex_robotics/core/context.h>
#include <superdex_robotics/domain_randomization/derive.h>
#include <superdex_robotics/scene/bot_scene.h>
#include <superdex_robotics/utils/file_utils.h>

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <filesystem>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

using namespace mochi;
using namespace superdex::robotics;
using namespace superdex::lab::dr;
using superdex::lab::LabJointPd;
using superdex::lab::LabJointPdParams;
using namespace mochi::test;

namespace {

Distribution Parse(std::string_view spec) {
  return Distribution::Parse(spec, ExpectOK{});
}

std::vector<real> SampleOf(Distribution const& d, uint64_t subSeed) {
  DynamicArray<real> out;
  d.Sample(subSeed, out);
  return {out.begin(), out.end()};
}

/* Draws and checks every component lies in [lo[i], hi[i]]. */
void ExpectDrawsWithin(Distribution const& d, std::vector<double> lo, std::vector<double> hi) {
  for (uint64_t seed = 0; seed < 200; ++seed) {
    std::vector<real> const v = SampleOf(d, Derive(seed, "key"));
    ASSERT_EQ(v.size(), lo.size());
    for (std::size_t i = 0; i < v.size(); ++i) {
      EXPECT_GE(v[i], static_cast<real>(lo[i]));
      EXPECT_LE(v[i], static_cast<real>(hi[i]));
    }
  }
}

} // namespace

TEST(DrDistributionTest, ParsesEveryKindWithItsWidth) {
  EXPECT_EQ(Parse(R"(["uniform", 0.3, 1.5])").Width(), 1);
  EXPECT_TRUE(Parse(R"(["uniform", 0.3, 1.5])").IsScalar());
  EXPECT_EQ(Parse(R"(["uniform_vec", 0.3, 1.5, 4])").Width(), 4);
  EXPECT_FALSE(Parse(R"(["uniform_vec", 0.3, 1.5, 4])").IsScalar());
  EXPECT_EQ(Parse(R"(["uniform_box", [0, -1, 2], [0, 1, 3]])").Width(), 3);
  EXPECT_EQ(Parse(R"(["log_uniform", 0.5, 2])").Width(), 1);
  EXPECT_EQ(Parse(R"(["log_uniform_vec", 0.5, 2, 20])").Width(), 20);
  EXPECT_EQ(Parse(R"(["gaussian", 0, 0.1])").Width(), 1);
  EXPECT_TRUE(Parse(R"(["gaussian", 0, 0.1])").IsScalar());
  EXPECT_EQ(Parse(R"(["gaussian_vec", [0, 1, 2], [0.1, 0.1, 0]])").Width(), 3);
  EXPECT_FALSE(Parse(R"(["gaussian_vec", [0, 1, 2], [0.1, 0.1, 0]])").IsScalar());
  EXPECT_EQ(Parse(R"(["constant", 0.7])").Width(), 1);
  EXPECT_EQ(Parse(R"(["uniform_vec", 0.7, 1.3, 3, {"power": 2}])").Width(), 3);
  EXPECT_EQ(Parse(R"(["gaussian", 1, 0.1])").Width(), 1);
  EXPECT_EQ(Parse(R"(["uniform_int", 0, 3])").Width(), 1);
  EXPECT_EQ(Parse(R"(["uniform_direction", 0, 0.005])").Width(), 3);
  EXPECT_FALSE(Parse(R"(["uniform_direction", 0, 0.005])").IsScalar());
}

TEST(DrDistributionTest, RejectsMalformedSpecs) {
  auto const quiet = SuppressLogWarning();
  for (std::string_view const spec : {
           R"({"uniform": [0, 1]})", // not a tuple
           R"(["triangular", 0, 1])", // unknown kind
           R"(["uniform", 0])", // wrong arity
           R"(["uniform", 1, 0])", // lo > hi
           R"(["uniform_vec", 0, 1, 0])", // empty vector
           R"(["uniform_vec", 0, 1, 2.5])", // fractional width
           R"(["uniform_box", [0, 0], [1]])", // mismatched bounds
           R"(["log_uniform", 0, 1])", // log of zero
           R"(["uniform", 0, 1, {"scale": 2}])", // unknown modifier
           R"(["uniform", -1, 1, {"power": 0.5}])", // fractional power of a negative draw
           R"(["gaussian", 0])", // wrong arity
           R"(["gaussian", 0, -0.1])", // negative std
           R"(["gaussian_vec", [0, 0], [0.1]])", // mismatched means and stds
           R"(["gaussian", 1, 0.1, {"power": 0.5}])", // fractional power of a gaussian
           R"(["gaussian", 1, 0.1, {"power": -1}])", // negative power of a gaussian
           R"(["uniform_int", 0, 2.5])", // fractional bound
           R"(["uniform_int", 3, 0])", // lo > hi
           R"(["uniform_direction", 0])", // wrong arity
           R"(["uniform_direction", 0.2, 0.1])", // lo > hi
           R"(["uniform_direction", -0.1, 0.1])", // a negative length
           R"(["uniform_direction", 0, 1, {"power": 2}])", // a power of a vector
           R"(["uniform", 0, 1, {"clipSigma": 3}])", // a clip of no gaussian
           R"(["gaussian", 1, 0.1, {"clipSigma": 0}])", // a clip that is not positive
           R"(["gaussian", 1, 0.1, {"clipSigma": -3}])", // a negative clip
       }) {
    Distribution::Parse(spec, ExpectNotOK{});
  }
}

TEST(DrDistributionTest, RefusesANegativePowerOfDrawsThatCanBeZero) {
  auto const quiet = SuppressLogWarning();
  Distribution::Parse(R"(["constant", 0, {"power": -1}])", ExpectNotOK{});
  Distribution::Parse(R"(["uniform", -1, 1, {"power": -1}])", ExpectNotOK{});
  Distribution::Parse(R"(["uniform_box", [0.5, 0], [1, 1], {"power": -2}])", ExpectNotOK{});
  Distribution::Parse(R"(["uniform", 0.5, 2, {"power": -1}])", ExpectOK{});
}

TEST(DrDistributionTest, DrawsStayInTheirRanges) {
  ExpectDrawsWithin(Parse(R"(["uniform", 0.3, 1.5])"), {0.3}, {1.5});
  ExpectDrawsWithin(Parse(R"(["uniform_box", [0, -0.3], [0, -0.1]])"), {0, -0.3}, {0, -0.1});
  ExpectDrawsWithin(Parse(R"(["log_uniform_vec", 0.5, 2, 2])"), {0.5, 0.5}, {2, 2});
  ExpectDrawsWithin(Parse(R"(["constant", 0.7])"), {0.7}, {0.7});
}

TEST(DrDistributionTest, UniformIntDrawsEveryIntegerOfItsRange) {
  Distribution const d = Parse(R"(["uniform_int", 1, 3])");
  std::set<real> drawn;
  for (uint64_t seed = 0; seed < 200; ++seed) {
    drawn.insert(SampleOf(d, Derive(seed, "key"))[0]);
  }
  EXPECT_EQ(drawn, (std::set<real>{1, 2, 3}));
}

TEST(DrDistributionTest, DrawsAreKeyedBySubSeedOnly) {
  Distribution const d = Parse(R"(["uniform_vec", 0, 1, 3])");
  EXPECT_EQ(SampleOf(d, 42), SampleOf(d, 42));
  EXPECT_NE(SampleOf(d, 42), SampleOf(d, 43));
}

// Gaussian draws are mean + std N(0, 1) per component, keyed by the sub-seed.
TEST(DrDistributionTest, GaussianDrawsHaveTheirMeanAndStd) {
  Distribution const d = Parse(R"(["gaussian_vec", [1, -2], [0.5, 0]])");
  EXPECT_EQ(SampleOf(d, 42), SampleOf(d, 42));
  EXPECT_NE(SampleOf(d, 42), SampleOf(d, 43));
  EXPECT_EQ(SampleOf(d, 42)[1], -2_r);
  int const n = 20'000;
  double sum = 0.0;
  double sumSq = 0.0;
  for (int seed = 0; seed < n; ++seed) {
    std::vector<real> const v = SampleOf(d, Derive(seed, "key"));
    sum += v[0];
    sumSq += v[0] * v[0];
  }
  double const mean = sum / n;
  EXPECT_NEAR(mean, 1.0, 0.02);
  EXPECT_NEAR(std::sqrt(sumSq / n - mean * mean), 0.5, 0.02);
}

// A uniform_direction draw is a direction uniform on the sphere times a length uniform in its
// range: over 20,000 draws every length lies in [0.002, 0.005] and they average 0.0035 (to 3e-5),
// and each direction component averages 0 (to 0.02) with mean square 1/3 (to 0.01).
TEST(DrDistributionTest, UniformDirectionDrawsAUniformDirectionTimesAUniformLength) {
  Distribution const d = Parse(R"(["uniform_direction", 0.002, 0.005])");
  int const n = 20'000;
  double lengths = 0.0;
  std::array<double, 3> sums{};
  std::array<double, 3> squares{};
  int outside = 0;

  for (int seed = 0; seed < n; ++seed) {
    std::vector<real> const v = SampleOf(d, Derive(seed, "key"));
    double const length = std::hypot(double{v[0]}, double{v[1]}, double{v[2]});
    outside += length < 0.002 - 1e-7 || length > 0.005 + 1e-7 ? 1 : 0;
    lengths += length;
    for (std::size_t i = 0; i < sums.size(); ++i) {
      sums[i] += v[i] / length;
      squares[i] += v[i] * v[i] / (length * length);
    }
  }

  EXPECT_EQ(outside, 0);
  EXPECT_NEAR(lengths / n, 0.0035, 3e-5);
  for (std::size_t i = 0; i < sums.size(); ++i) {
    EXPECT_NEAR(sums[i] / n, 0.0, 0.02) << "component " << i;
    EXPECT_NEAR(squares[i] / n, 1.0 / 3.0, 0.01) << "component " << i;
  }
}

TEST(DrDistributionTest, PowerRaisesEachDraw) {
  std::vector<real> const plain = SampleOf(Parse(R"(["uniform_vec", 0.7, 1.3, 3])"), 7);
  std::vector<real> const squared =
      SampleOf(Parse(R"(["uniform_vec", 0.7, 1.3, 3, {"power": 2}])"), 7);
  for (std::size_t i = 0; i < plain.size(); ++i) {
    EXPECT_NEAR(squared[i], plain[i] * plain[i], 1e-6);
  }
}

// A clipped gaussian draw is the unclipped draw from the same stream, its normal clamped to
// [-clipSigma, clipSigma]: each component within mean ± clipSigma std, equal to the unclipped draw
// inside that band and at its edge outside it.
TEST(DrDistributionTest, ClipSigmaClampsEachGaussianDrawToItsBand) {
  Distribution const plain = Parse(R"(["gaussian_vec", [1, -2], [0.5, 0.1]])");
  Distribution const clipped = Parse(R"(["gaussian_vec", [1, -2], [0.5, 0.1], {"clipSigma": 1}])");
  std::vector<double> const mean{1, -2};
  std::vector<double> const stdDev{0.5, 0.1};
  int outside = 0;

  for (uint64_t seed = 0; seed < 500; ++seed) {
    std::vector<real> const free = SampleOf(plain, Derive(seed, "key"));
    std::vector<real> const bounded = SampleOf(clipped, Derive(seed, "key"));
    for (std::size_t i = 0; i < 2; ++i) {
      double const lo = mean[i] - stdDev[i];
      double const hi = mean[i] + stdDev[i];
      bool const inside = free[i] >= lo && free[i] <= hi;
      outside += inside ? 0 : 1;
      EXPECT_NEAR(bounded[i], inside ? free[i] : (free[i] < lo ? lo : hi), 1e-6) << seed;
    }
  }

  // About a third of N(0, 1) draws lie beyond one sigma.
  EXPECT_GT(outside, 100);
  EXPECT_DOUBLE_EQ(clipped.Largest(0), 1.5);
  EXPECT_FALSE(clipped.SameDraws(plain));
}

TEST(DrEntriesTest, ParsesTheEnvFileArray) {
  DynamicArray<Entry> const entries = ParseEntries(
      R"([{"key": "dr/robot/fingertip_friction", "distribution": ["uniform", 0.3, 1.5],
           "temporal": "startup", "target": "bot/yam/links/*finger*"},
          {"key": "dr/robot/hand_joint_offsets", "distribution": ["uniform_box", [-0.3], [-0.1]],
           "temporal": "reset", "target": "bot/hand/joints/*flex*"}])",
      ExpectOK{});
  ASSERT_EQ(entries.size(), 2);
  EXPECT_STREQ(entries[0].key.c_str(), "dr/robot/fingertip_friction");
  EXPECT_EQ(entries[0].temporal, Temporal::Startup);
  EXPECT_STREQ(entries[0].target.c_str(), "bot/yam/links/*finger*");
  EXPECT_EQ(entries[1].temporal, Temporal::Reset);
  EXPECT_EQ(entries[1].distribution.Width(), 1);
}

TEST(DrEntriesTest, RejectsUnknownFieldsAndMissingOnes) {
  auto const quiet = SuppressLogWarning();
  ParseEntries(
      R"([{"key": "k", "distribution": ["constant", 1], "temporal": "reset", "target": "spawn/a",
           "applier": "contact.coulomb"}])",
      ExpectNotOK{});
  ParseEntries(
      R"([{"key": "k", "distribution": ["constant", 1], "temporal": "always",
           "target": "spawn/a"}])",
      ExpectNotOK{});
  ParseEntries(R"([{"key": "k", "temporal": "reset", "target": "spawn/a"}])", ExpectNotOK{});
}

// An unknown field, temporal, distribution kind or modifier is refused, naming it.
TEST(DrEntriesTest, ErrorsNameTheUnknownName) {
  std::vector<std::pair<std::string, std::string>> const refused{
      {R"("distribution": ["constant", 1], "temporal": "reset", "applier": "x")",
       "an entry has an unknown field ('applier')"},
      {R"("distribution": ["constant", 1], "temporal": "always")",
       R"("temporal" must be "startup" or "reset" ('always'))"},
      {R"("distribution": ["unifrom", 0, 1], "temporal": "reset")", "unknown kind ('unifrom')"},
      {R"("distribution": ["uniform", 0, 1, {"pow": 2}], "temporal": "reset")",
       R"(the only modifiers are "power" and "clipSigma" ('pow'))"}};

  for (auto const& [fields, problem] : refused) {
    std::string detail;
    ParseEntries(R"([{"key": "k", "target": "spawn/a", )" + fields + "}]", ExpectNotOK{}, &detail);
    EXPECT_NE(detail.find("entry 0 'k' target 'spawn/a': "), std::string::npos) << detail;
    EXPECT_NE(detail.find(problem), std::string::npos) << detail;
  }
}

TEST(DrRandomizerTest, CreateRequiresARegisteredKeyDeclaredOnce) {
  auto const quiet = SuppressLogWarning();
  auto const entry = [](char const* key) {
    return Entry{
        .key = DynamicString(key),
        .distribution = Parse(R"(["constant", 1])"),
        .temporal = Temporal::Reset,
        .target = DynamicString("x"),
    };
  };
  std::vector<Entry> const unknown{entry("dr/robot/contact_friction")};
  EXPECT_EQ(
      Randomizer::Create({unknown.data(), unknown.size()}, BuiltinKeys(), ExpectNotOK{}), nullptr);
  std::vector<Entry> const twice{
      entry("dr/robot/stiffness_scale"), entry("dr/robot/stiffness_scale")};
  EXPECT_EQ(
      Randomizer::Create({twice.data(), twice.size()}, BuiltinKeys(), ExpectNotOK{}), nullptr);
}

TEST(DrEntriesTest, ErrorsNameTheEntry) {
  auto const quiet = SuppressLogWarning();
  std::string detail;
  ParseEntries(
      R"([{"key": "dr/robot/fingertip_friction", "distribution": ["constant", 1],
           "temporal": "reset", "target": "bot/yam/links/a"},
          {"key": "dr/robot/damping_scale", "distribution": ["uniform", 1, 0],
           "temporal": "reset", "target": "controller/yam/jsc"}])",
      ExpectNotOK{},
      &detail);
  EXPECT_NE(
      detail.find("entry 1 'dr/robot/damping_scale' target 'controller/yam/jsc'"), detail.npos)
      << detail;

  std::vector<Entry> const unknown{Entry{
      .key = DynamicString("dr/robot/contact_friction"),
      .distribution = Parse(R"(["constant", 1])"),
      .temporal = Temporal::Reset,
      .target = DynamicString("bot/yam/links/a"),
  }};
  detail.clear();
  Randomizer::Create({unknown.data(), unknown.size()}, BuiltinKeys(), ExpectNotOK{}, &detail);
  EXPECT_NE(detail.find("entry 0 'dr/robot/contact_friction'"), detail.npos) << detail;
}

TEST(DrSelectorTest, SplitsBotSpawnAndControllerSelectors) {
  Selector const bot = ParseSelector("bot/yam/links/*finger*");
  EXPECT_EQ(bot.root, "bot");
  EXPECT_EQ(bot.bot, "yam");
  EXPECT_EQ(bot.what, "links");
  EXPECT_EQ(bot.glob, "*finger*");
  EXPECT_EQ(ParseSelector("spawn/cube*").glob, "cube*");
  EXPECT_EQ(ParseSelector("controller/yam/jsc").glob, "yam/jsc");
}

TEST(DrGlobTest, StarMatchesALiteralStar) {
  EXPECT_TRUE(GlobMatch("*b", "*ab"));
  EXPECT_TRUE(GlobMatch("a*", "a*"));
  EXPECT_FALSE(GlobMatch("*b", "*ba"));
}

TEST(DrPrefabEditTest, ObjectSizeScaleRefusesPrefabsWithConstraintsOrControllers) {
  auto const quiet = SuppressLogWarning();
  FieldFamily const* body = nullptr;
  for (FieldFamily const& family : BuiltinFields()) {
    if (family.name == "body") {
      body = &family;
    }
  }
  ASSERT_NE(body, nullptr);
  ASSERT_NE(body->editObject, nullptr);
  Entry const entry{};
  real const scale = 1.5_r;
  prefab::ScenePrefab rigid;
  rigid.actors.rigid.emplace_back();
  rigid.actors.rigid.back().mass = 1_r;

  prefab::ScenePrefab plain = rigid;
  body->editObject(entry, "shape_scale", {&scale, 1}, plain, ExpectOK{});
  prefab::ScenePrefab constrained = rigid;
  constrained.constraints.rigidPivotPosition.emplace_back();
  body->editObject(entry, "shape_scale", {&scale, 1}, constrained, ExpectNotOK{});
  prefab::ScenePrefab controlled = rigid;
  controlled.controllers.emplace_back();
  body->editObject(entry, "shape_scale", {&scale, 1}, controlled, ExpectNotOK{});
}

// Three scales stretch a prefab's rigid actors along the prefab's axes about its origin: their
// positions, shapes and translations, leaving renderModelScale and centerOfMass alone because
// Mochi's prefab loader multiplies both by actor.scale, and dividing mass or density by the volume
// scale to keep the spawned mass unchanged.
TEST(DrPrefabEditTest, ObjectSizeScaleTakesOneScalePerPrefabAxis) {
  FieldFamily const* body = nullptr;
  for (FieldFamily const& family : BuiltinFields()) {
    if (family.name == "body") {
      body = &family;
    }
  }
  ASSERT_NE(body, nullptr);
  Entry const entry{};
  std::array<real, 3> const scales{2_r, 3_r, 4_r};
  Real3 const translation{0.1_r, 0.2_r, 0.3_r};
  Real3 const shapeTranslation{0.01_r, 0.02_r, 0.03_r};
  Real3 const renderTranslation{0.04_r, 0.05_r, 0.06_r};
  prefab::ScenePrefab scene;
  scene.actors.rigid.emplace_back();
  prefab::RigidActorPrefab& actor = scene.actors.rigid.back();
  actor.density = 960_r;
  actor.translation = translation;
  actor.scale = Real3{0.5_r, 0.5_r, 0.5_r};
  actor.shapeTranslation = shapeTranslation;
  actor.renderModelScale = Real3{10_r, 10_r, 10_r};
  actor.renderModelTranslation = renderTranslation;
  actor.centerOfMass = Real3{0.001_r, 0.001_r, 0.001_r};

  body->editObject(entry, "shape_scale", {scales.data(), scales.size()}, scene, ExpectOK{});

  prefab::RigidActorPrefab const& scaled = scene.actors.rigid.front();
  prefab::ModelPlacement const renderPlacement = prefab::GetRenderModelPlacement(scaled, 1_r);
  for (int k = 0; k < 3; ++k) {
    real const s = scales[k];
    EXPECT_NEAR(scaled.translation[k], translation[k] * s, 1e-6) << k;
    EXPECT_NEAR(scaled.scale[k], 0.5_r * s, 1e-6) << k;
    EXPECT_NEAR(scaled.shapeTranslation[k], shapeTranslation[k] * s, 1e-6) << k;
    EXPECT_NEAR(scaled.renderModelScale[k], 10_r, 1e-5) << k;
    EXPECT_NEAR(renderPlacement.scale[k], 10_r * 0.5_r * s, 1e-5) << k;
    EXPECT_NEAR(scaled.renderModelTranslation[k], renderTranslation[k] * s, 1e-6) << k;
    EXPECT_NEAR((*scaled.centerOfMass)[k], 0.001_r, 1e-7) << k;
  }
  EXPECT_NEAR(*scaled.density, 960.0 / 24.0, 1e-4);

  prefab::ScenePrefab withMass;
  withMass.actors.rigid.emplace_back();
  withMass.actors.rigid.back().mass = 2.4_r;
  body->editObject(entry, "shape_scale", {scales.data(), scales.size()}, withMass, ExpectOK{});
  EXPECT_NEAR(*withMass.actors.rigid.front().mass, 2.4 / 24.0, 1e-6);
}

// Three scales refuse an actor turned from the prefab's axes or with an explicit inertia, which a
// scale along the axes would shear, and any count but one or three.
TEST(DrPrefabEditTest, ObjectSizeScalePerAxisRefusesTurnedActorsAndExplicitInertia) {
  auto const quiet = SuppressLogWarning();
  FieldFamily const* body = nullptr;
  for (FieldFamily const& family : BuiltinFields()) {
    if (family.name == "body") {
      body = &family;
    }
  }
  ASSERT_NE(body, nullptr);
  Entry const entry{};
  std::array<real, 3> const scales{1_r, 1.1_r, 0.9_r};
  prefab::ScenePrefab rigid;
  rigid.actors.rigid.emplace_back();
  rigid.actors.rigid.back().mass = 0.0155_r;
  Quaternion const turned = Quaternion::FromRotationVector(Real3{0_r, 0_r, 0.5_r});

  prefab::ScenePrefab plain = rigid;
  body->editObject(entry, "shape_scale", {scales.data(), 3}, plain, ExpectOK{});
  prefab::ScenePrefab two = rigid;
  body->editObject(entry, "shape_scale", {scales.data(), 2}, two, ExpectNotOK{});
  prefab::ScenePrefab rotated = rigid;
  rotated.actors.rigid.front().rotation = turned;
  body->editObject(entry, "shape_scale", {scales.data(), 3}, rotated, ExpectNotOK{});
  prefab::ScenePrefab shapeRotated = rigid;
  shapeRotated.actors.rigid.front().shapeRotation = turned;
  body->editObject(entry, "shape_scale", {scales.data(), 3}, shapeRotated, ExpectNotOK{});
  prefab::ScenePrefab renderRotated = rigid;
  renderRotated.actors.rigid.front().renderModelRotation = turned;
  body->editObject(entry, "shape_scale", {scales.data(), 3}, renderRotated, ExpectNotOK{});
  prefab::ScenePrefab inertia = rigid;
  inertia.actors.rigid.front().momentOfInertia.emplace();
  body->editObject(entry, "shape_scale", {scales.data(), 3}, inertia, ExpectNotOK{});
  // One scale keeps its rules: a turned actor scales uniformly.
  body->editObject(entry, "shape_scale", {scales.data(), 1}, rotated, ExpectOK{});
}

namespace {

/* An FR3 arm with a LAB_JOINT_PD and a free sphere spawned as task object "cube". */
class DrSceneTest : public testing::Test {
 protected:
  /* One loaded scene and the context it lives in. */
  struct World {
    RoboticsContext* robotics = CreateRoboticsContext();
    std::unique_ptr<BotScene> scene;
    Actor* arm = nullptr;
    Actor* cube = nullptr;
    LabJointPd* jsc = nullptr;
    std::unique_ptr<Randomizer> randomizer;
    StateHandle baseline;

    World() {
      superdex::lab::RegisterLabControllers(*robotics);
    }
    World(World const&) = delete;
    World& operator=(World const&) = delete;
    ~World() {
      randomizer.reset();
      scene.reset();
      DestroyRoboticsContext(robotics);
    }

    [[nodiscard]] Actor* Link(std::string_view name) const {
      for (ActorHandle const handle : arm->GetNestedLinkActors(ErrorAssert{})) {
        Actor* const link = scene->GetScene()->GetActor(handle);
        std::string_view const full = link->GetName();
        if (full.substr(full.rfind('/') + 1) == name) {
          return link;
        }
      }
      return nullptr;
    }
  };

  // One context per thread: every world of a test is a scene of it.
  Context* _context = CreateContext(0);
  TempDirCleanup _tempDirCleanup = CreateTempDirectory("dr_apply_test", ExpectOK{});
  std::filesystem::path _tempDir = _tempDirCleanup.Path();
  std::string _scenePath;

  void TearDown() override {
    DestroyContext(_context);
  }

  void SetUp() override {
    Error error;
    std::filesystem::path const assets = superdex::lab::test::SuperdexAssets(error);
    auto const canonical = [&assets](char const* name) {
      return std::filesystem::weakly_canonical(assets / name).generic_string();
    };
    WriteFile(
        _tempDir / kRootMarkerFile,
        R"({"@bots": ")" + canonical("bots") + R"(", "@prefabs": ")" + canonical("prefabs") +
            R"("})",
        ExpectOK{});
    // One fixture, a static sphere "table" away from the arm.
    WriteFile(
        _tempDir / "empty.mochi_scene",
        R"({ "scene": { "description": "a fixture" },
             "actors": { "rigid": [{ "name": "table", "isStatic": true, "translation": [-1, -1, 0],
                                     "shape": ")" +
            canonical("prefabs/simple_shapes/sphere/collision/sphere.mochi.h5") + R"(" }] } })",
        ExpectOK{});
    std::string const gains =
        R"({\"Kp\": [40, 40, 40, 40, 20, 20, 10], \"Kd\": [4, 4, 4, 4, 2, 2, 1],)"
        R"( \"saturation\": [-1, -1, -1, -1, -1, -1, -1], \"deadband\": [0, 0, 0, 0, 0, 0, 0]})";
    _scenePath = (_tempDir / "dr.superdex_scene").generic_string();
    WriteFile(
        _scenePath,
        R"({
  "metadata": { "name": "DR Scene", "version": "1.0" },
  "scene": {
    "baseScene": "empty.mochi_scene",
    "spawnablePrefabs": [{ "name": "sphere", "path": "@prefabs/simple_shapes/sphere/sphere.mochi_prefab" }]
  },
  "bots": [{
    "name": "robot",
    "path": "@bots/arms/fr3/fr3.superdex_bot",
    "controllers": [{ "type": "LAB_JOINT_PD", "name": "jsc", "params": ")" +
            gains + R"(" }]
  }]
})",
        ExpectOK{});
  }

  /* Loads the scene, spawns the cube and binds `entries`. */
  [[nodiscard]] std::unique_ptr<World> Load(std::vector<Entry> const& entries) const {
    auto world = std::make_unique<World>();
    world->scene =
        std::make_unique<BotScene>(LoadBotScene(_scenePath, _context, world->robotics, ExpectOK{}));
    Span<ActorHandle const> const cube = world->scene->SpawnPrefabInstance(
        "cube",
        "sphere",
        TransformRT(Quaternion::Identity(), Real3{0.5_r, 0_r, 0.5_r}),
        ExpectOK{});
    world->cube = world->scene->GetScene()->GetActor(cube[0]);
    world->arm = world->scene->GetBot("robot")->GetArticulatedActor();
    world->jsc = static_cast<LabJointPd*>(
        world->robotics->GetController(world->scene->GetControllerHandle("robot/jsc")));
    world->randomizer =
        Randomizer::Create({entries.data(), entries.size()}, BuiltinKeys(), ExpectOK{});
    world->randomizer->Bind(*world->scene, ExpectOK{});
    return world;
  }

  /* Loads, applies startup values drawn for `startupSeed`, steps and captures the baseline. */
  [[nodiscard]] std::unique_ptr<World> Build(
      std::vector<Entry> const& entries,
      uint64_t startupSeed) const {
    std::unique_ptr<World> world = Load(entries);
    world->randomizer->ApplyStartup(
        world->randomizer->Draw(Temporal::Startup, 0, startupSeed), ExpectOK{});
    Step(*world, 5);
    world->baseline = world->scene->GetScene()->CaptureState(ExpectOK{});
    return world;
  }

  static void Step(World& world, int steps) {
    for (int i = 0; i < steps; ++i) {
      world.scene->GetScene()->Step(0.005_r);
    }
  }

  static void Reset(World& world, DREpisode const& values) {
    world.scene->GetScene()->RestoreState(world.baseline, /*releaseImmediately*/ false, ExpectOK{});
    world.jsc->Reset();
    world.randomizer->ApplyReset(values, ExpectOK{});
  }

  /* Every quantity an applier writes, by name. */
  using Snapshot = std::map<std::string, std::vector<real>>;
  static Snapshot Read(World& world) {
    Snapshot out;
    for (char const* link : {"fr3_link6", "fr3_link7"}) {
      out[std::string(link) + ".coulomb"] = {
          world.Link(link)->GetContactParams(ExpectOK{}).coulombFrictionCoefficient};
    }
    std::vector<real>& cube = out["cube.mass"];
    cube.push_back(world.cube->GetMass(ExpectOK{}));
    for (real const v : world.cube->GetRigidCenterOfMassLocal(ExpectOK{})) {
      cube.push_back(v);
    }
    for (real const v : world.cube->GetRigidMomentOfInertiaLocal(ExpectOK{})) {
      cube.push_back(v);
    }
    LabJointPdParams const& gains = world.jsc->GetParams();
    out["jsc.Kp"] = {gains.Kp.begin(), gains.Kp.end()};
    out["jsc.Kd"] = {gains.Kd.begin(), gains.Kd.end()};
    Span<real const> const inertia = world.arm->GetArticulatedJointInertiaParams(ExpectOK{});
    out["arm.inertia"] = {inertia.begin(), inertia.end()};
    std::vector<real>& pose = out["arm.pose"];
    pose.resize(world.arm->GetNumDofs());
    world.arm->GetArticulatedPose({pose.data(), pose.size()}, ExpectOK{});
    return out;
  }

  static std::vector<real> Trajectory(World& world, int steps) {
    std::vector<real> out;
    std::vector<real> pose(world.arm->GetNumDofs());
    for (int i = 0; i < steps; ++i) {
      Step(world, 1);
      world.arm->GetArticulatedPose({pose.data(), pose.size()}, ExpectOK{});
      out.insert(out.end(), pose.begin(), pose.end());
      Real3 const cube = world.cube->GetRootTransform().GetTranslation();
      out.insert(out.end(), cube.begin(), cube.end());
    }
    return out;
  }

  static Entry Make(char const* key, char const* spec, Temporal temporal, char const* target) {
    return {
        .key = DynamicString(key),
        .distribution = Parse(spec),
        .temporal = temporal,
        .target = DynamicString(target),
    };
  }

  /* Every built-in key, each on its own fields, startup and reset mixed. */
  static std::vector<Entry> AllKeys() {
    return {
        Make(
            "dr/robot/fingertip_friction",
            R"(["uniform", 0.3, 1.5])",
            Temporal::Startup,
            "bot/robot/links/fr3_link7"),
        Make(
            "dr/robot/hand_link_friction_scale",
            R"(["uniform", 0.7, 1.3, {"power": 2}])",
            Temporal::Startup,
            "bot/robot/links/fr3_link6"),
        Make(
            "dr/task/object_mass_com",
            R"(["uniform_box", [0.5, -0.002, -0.002, -0.002], [1.5, 0.002, 0.002, 0.002]])",
            Temporal::Reset,
            "spawn/cube"),
        Make(
            "dr/robot/stiffness_scale",
            R"(["log_uniform_vec", 0.5, 2, 7])",
            Temporal::Startup,
            "controller/robot/jsc"),
        Make(
            "dr/robot/damping_scale",
            R"(["log_uniform", 0.5, 2])",
            Temporal::Reset,
            "controller/robot/jsc"),
        Make(
            "dr/robot/hand_joint_inertia_scale",
            R"(["uniform_vec", 0.75, 1.3, 7])",
            Temporal::Startup,
            "bot/robot/joints/fr3_joint*"),
        Make(
            "dr/robot/hand_joint_offsets",
            R"(["uniform_box", [-0.3, 0, 0, 0, 0, 0, -0.1], [-0.1, 0, 0, 0, 0, 0, 0.1]])",
            Temporal::Reset,
            "bot/robot/joints/fr3_joint*"),
    };
  }

  /* An episode holding one constant value for `key`. */
  static DREpisode ValuesOf(char const* key, std::vector<real> value) {
    DREpisode values;
    values.episodeSeed = "1";
    DREpisodeEntry entry;
    entry.key = DynamicString(key);
    entry.scalar = value.size() == 1;
    entry.value.assign(value.begin(), value.end());
    values.values.push_back(entry);
    return values;
  }
};

} // namespace

// Spawn-level check for per-axis body.shape_scale: rendered model scale, shape AABB dimensions,
// and local center of mass each scale 1x along the chosen axes (not s^2), while spawned mass stays
// unchanged for both explicit-mass and density-based prefabs.
TEST_F(DrSceneTest, ObjectSizeScalePerAxisScalesSpawnedRenderModelComAndKeepsMass) {
  FieldFamily const* body = nullptr;
  for (FieldFamily const& family : BuiltinFields()) {
    if (family.name == "body") {
      body = &family;
    }
  }
  ASSERT_NE(body, nullptr);
  Entry const entry{};
  std::array<real, 3> const scales{2_r, 3_r, 4_r};
  std::unique_ptr<World> const world = Load({});
  Scene* const mochiScene = world->scene->GetScene();

  for (bool const useExplicitMass : {true, false}) {
    SCOPED_TRACE(useExplicitMass ? "explicit_mass" : "density");
    auto const configure = [useExplicitMass](prefab::ScenePrefab& p) {
      ASSERT_EQ(p.actors.rigid.size(), 1u);
      prefab::RigidActorPrefab& a = p.actors.rigid.front();
      // This test checks geometry and mass properties, not contact.
      a.colliderType = ColliderType::None;
      a.scale = Real3{0.5_r, 0.5_r, 0.5_r};
      a.shapeTranslation = Real3{0.02_r, 0.04_r, 0.06_r};
      a.renderModelScale = Real3{2_r, 2_r, 2_r};
      a.renderModelTranslation = Real3{0.01_r, 0.02_r, 0.03_r};
      if (useExplicitMass) {
        a.mass = 0.8_r;
        a.density.reset();
      } else {
        a.mass.reset();
        a.density = 960_r;
      }
    };
    std::string const tag = useExplicitMass ? "mass" : "density";
    Span<ActorHandle const> const nominalHandles = world->scene->SpawnEditedPrefabInstance(
        "nominal_" + tag,
        "sphere",
        TransformRT(Quaternion::Identity(), Real3{0_r, 1_r, 1_r}),
        [&](prefab::ScenePrefab& p, Error&) { configure(p); },
        ExpectOK{});
    Span<ActorHandle const> const scaledHandles = world->scene->SpawnEditedPrefabInstance(
        "scaled_" + tag,
        "sphere",
        TransformRT(Quaternion::Identity(), Real3{1_r, 1_r, 1_r}),
        [&](prefab::ScenePrefab& p, Error& editError) {
          configure(p);
          body->editObject(entry, "shape_scale", {scales.data(), scales.size()}, p, editError);
        },
        ExpectOK{});
    ASSERT_EQ(nominalHandles.size(), 1u);
    ASSERT_EQ(scaledHandles.size(), 1u);
    Actor const* const nominal = mochiScene->GetActor(nominalHandles[0]);
    Actor const* const scaled = mochiScene->GetActor(scaledHandles[0]);

    real const nominalMass = nominal->GetMass(ExpectOK{});
    EXPECT_NEAR(scaled->GetMass(ExpectOK{}), nominalMass, 1e-5 * nominalMass);

    Real3 const nominalCom = nominal->GetRigidCenterOfMassLocal(ExpectOK{});
    Real3 const scaledCom = scaled->GetRigidCenterOfMassLocal(ExpectOK{});
    Real3 const nominalSize = nominal->GetAabbLocal(ExpectOK{}).GetSize();
    Real3 const scaledSize = scaled->GetAabbLocal(ExpectOK{}).GetSize();
    RenderModelParams const nominalRender = nominal->GetRenderModel(ExpectOK{});
    RenderModelParams const scaledRender = scaled->GetRenderModel(ExpectOK{});
    for (int k = 0; k < 3; ++k) {
      real const s = scales[k];
      EXPECT_NEAR(scaledCom[k], nominalCom[k] * s, 1e-5) << k;
      EXPECT_GT(nominalSize[k], 0_r) << k;
      EXPECT_NEAR(scaledSize[k], nominalSize[k] * s, 1e-4 * nominalSize[k] * s) << k;
      EXPECT_NEAR(scaledRender.scale[k], nominalRender.scale[k] * s, 1e-5) << k;
      EXPECT_NEAR(
          scaledRender.actorFromModel.GetTranslation()[k],
          nominalRender.actorFromModel.GetTranslation()[k] * s,
          1e-5)
          << k;
    }
  }
}

TEST_F(DrSceneTest, LinkSelectorsTakeAlternatives) {
  std::unique_ptr<World> world = Load({Make(
      "dr/robot/fingertip_friction",
      R"(["constant", 0])",
      Temporal::Reset,
      "bot/robot/links/fr3_link{5,7}")});
  real const other =
      world->Link("fr3_link6")->GetContactParams(ExpectOK{}).coulombFrictionCoefficient;
  world->randomizer->ApplyReset(ValuesOf("dr/robot/fingertip_friction", {0.9_r}), ExpectOK{});
  for (char const* link : {"fr3_link5", "fr3_link7"}) {
    EXPECT_EQ(world->Link(link)->GetContactParams(ExpectOK{}).coulombFrictionCoefficient, 0.9_r)
        << link;
  }
  EXPECT_EQ(
      world->Link("fr3_link6")->GetContactParams(ExpectOK{}).coulombFrictionCoefficient, other);
}

TEST_F(DrSceneTest, LinkFrictionScaleScalesTheNominalValue) {
  std::unique_ptr<World> world = Load({Make(
      "dr/robot/hand_link_friction_scale",
      R"(["constant", 1])",
      Temporal::Reset,
      "bot/robot/links/fr3_link6")});
  real const nominal =
      world->Link("fr3_link6")->GetContactParams(ExpectOK{}).coulombFrictionCoefficient;
  // Applying twice scales the nominal value, never the previous one.
  for (int i = 0; i < 2; ++i) {
    world->randomizer->ApplyReset(ValuesOf("dr/robot/hand_link_friction_scale", {2_r}), ExpectOK{});
  }
  EXPECT_EQ(
      world->Link("fr3_link6")->GetContactParams(ExpectOK{}).coulombFrictionCoefficient,
      2_r * nominal);
}

TEST_F(DrSceneTest, MassComScalesMassAndInertiaAndMovesTheCenterOfMass) {
  std::unique_ptr<World> world = Load({Make(
      "dr/task/object_mass_com",
      R"(["uniform_box", [1, 0, 0, 0], [1, 0, 0, 0]])",
      Temporal::Reset,
      "spawn/cube")});
  real const mass = world->cube->GetMass(ExpectOK{});
  Real3 const com = world->cube->GetRigidCenterOfMassLocal(ExpectOK{});
  Real6 const inertia = world->cube->GetRigidMomentOfInertiaLocal(ExpectOK{});
  TransformRT const pose = world->cube->GetRootTransform();

  world->randomizer->ApplyReset(
      ValuesOf("dr/task/object_mass_com", {1.5_r, 0.01_r, 0_r, -0.02_r}), ExpectOK{});

  // Shifting every mass element by d and scaling its density keeps the inertia about the center of
  // mass up to the same scale.
  EXPECT_NEAR_RTOL(world->cube->GetMass(ExpectOK{}), 1.5_r * mass, 1e-5_r);
  EXPECT_TRUE(NearEqualSpan(
      world->cube->GetRigidCenterOfMassLocal(ExpectOK{}),
      com + Real3{0.01_r, 0_r, -0.02_r},
      1e-6_r));
  EXPECT_TRUE(NearEqualSpan(
      world->cube->GetRigidMomentOfInertiaLocal(ExpectOK{}), 1.5_r * inertia, 1e-9_r));
  EXPECT_TRUE(
      NearEqualSpan(world->cube->GetRootTransform().GetTranslation(), pose.GetTranslation(), 0_r));
}

TEST_F(DrSceneTest, GainScalesWriteTheControllerGainsThroughSetParams) {
  std::unique_ptr<World> world = Load({
      Make(
          "dr/robot/stiffness_scale",
          R"(["constant", 1])",
          Temporal::Reset,
          "controller/robot/jsc"),
      Make(
          "dr/robot/damping_scale",
          R"(["uniform_vec", 1, 1, 7])",
          Temporal::Reset,
          "controller/robot/jsc"),
  });
  DREpisode values = ValuesOf("dr/robot/stiffness_scale", {2_r});
  values.values.push_back(
      ValuesOf("dr/robot/damping_scale", {1_r, 2_r, 3_r, 4_r, 5_r, 6_r, 7_r}).values[0]);
  world->randomizer->ApplyReset(values, ExpectOK{});
  std::vector<real> const kp{80, 80, 80, 80, 40, 40, 20};
  std::vector<real> const kd{4, 8, 12, 16, 10, 12, 7};
  EXPECT_EQ(
      std::vector<real>(world->jsc->GetParams().Kp.begin(), world->jsc->GetParams().Kp.end()), kp);
  EXPECT_EQ(
      std::vector<real>(world->jsc->GetParams().Kd.begin(), world->jsc->GetParams().Kd.end()), kd);
}

TEST_F(DrSceneTest, JointInertiaScaleScalesTheTargetJointsArmature) {
  std::unique_ptr<World> world = Load({Make(
      "dr/robot/hand_joint_inertia_scale",
      R"(["constant", 1])",
      Temporal::Reset,
      "bot/robot/joints/fr3_joint2")});
  Span<real const> const before = world->arm->GetArticulatedJointInertiaParams(ExpectOK{});
  std::vector<real> expected(before.begin(), before.end());
  ArticulatedShapeInfo const info = world->arm->GetArticulatedShapeInfo(ExpectOK{});
  for (std::size_t j = 0; j < info.jointNames.size(); ++j) {
    if (std::string_view{info.jointNames[j]} == "fr3_joint2") {
      expected[j] *= 2_r;
    }
  }
  world->randomizer->ApplyReset(ValuesOf("dr/robot/hand_joint_inertia_scale", {2_r}), ExpectOK{});
  Span<real const> const after = world->arm->GetArticulatedJointInertiaParams(ExpectOK{});
  EXPECT_EQ(std::vector<real>(after.begin(), after.end()), expected);
}

TEST_F(DrSceneTest, JointOffsetsMoveTheTargetDofsWithinTheirLimits) {
  std::unique_ptr<World> world = Load({Make(
      "dr/robot/hand_joint_offsets",
      R"(["uniform_box", [0, 0], [0, 0]])",
      Temporal::Reset,
      "bot/robot/joints/fr3_joint{1,7}")});
  int const dofs = world->arm->GetNumDofs();
  std::vector<real> pose(dofs);
  world->arm->GetArticulatedPose({pose.data(), pose.size()}, ExpectOK{});
  std::vector<Real2> limits(dofs);
  world->arm->GetArticulatedDofLimits({limits.data(), limits.size()}, ExpectOK{});
  std::vector<real> expected = pose;
  expected[0] += 0.1_r;
  expected[6] = limits[6][1];

  world->randomizer->ApplyReset(
      ValuesOf("dr/robot/hand_joint_offsets", {0.1_r, 100_r}), ExpectOK{});
  world->arm->GetArticulatedPose({pose.data(), pose.size()}, ExpectOK{});
  for (int i = 0; i < dofs; ++i) {
    EXPECT_NEAR(pose[i], expected[i], 1e-5_r) << "dof " << i;
  }
}

// A gaussian_vec binds to as many targets as it has components.
TEST_F(DrSceneTest, AGaussianVecTakesOneComponentPerTarget) {
  auto const offsets = [](char const* spec) {
    return std::vector<Entry>{Make(
        "dr/robot/hand_joint_offsets", spec, Temporal::Reset, "bot/robot/joints/fr3_joint{1,7}")};
  };
  std::unique_ptr<World> const world = Load(offsets(R"(["gaussian_vec", [0, 0], [0.1, 0.1]])"));
  std::vector<Entry> const three = offsets(R"(["gaussian_vec", [0, 0, 0], [0.1, 0.1, 0.1]])");
  std::unique_ptr<Randomizer> const wrong =
      Randomizer::Create({three.data(), three.size()}, BuiltinKeys(), ExpectOK{});
  auto const quiet = SuppressLogError();

  wrong->Bind(*world->scene, ExpectNotOK{});
}

/* Applied alone, each key changes its own quantity and nothing else an applier writes. */
TEST_F(DrSceneTest, EachKeyChangesOnlyWhatItMeans) {
  std::vector<Entry> const entries = AllKeys();
  std::vector<std::string> const meanings{
      "fr3_link7.coulomb",
      "fr3_link6.coulomb",
      "cube.mass",
      "jsc.Kp",
      "jsc.Kd",
      "arm.inertia",
      "arm.pose",
  };
  for (std::size_t i = 0; i < entries.size(); ++i) {
    std::unique_ptr<World> world = Load({entries[i]});
    Snapshot const before = Read(*world);
    if (entries[i].temporal == Temporal::Startup) {
      world->randomizer->ApplyStartup(world->randomizer->Draw(Temporal::Startup, 0, 3), ExpectOK{});
    } else {
      world->randomizer->ApplyReset(world->randomizer->Draw(Temporal::Reset, 0, 3), ExpectOK{});
    }
    Snapshot const after = Read(*world);
    std::set<std::string> changed;
    for (auto const& [name, value] : after) {
      if (value != before.at(name)) {
        changed.insert(name);
      }
    }
    EXPECT_EQ(changed, std::set<std::string>{meanings[i]}) << entries[i].key.c_str();
  }
}

/* The path a lab file takes: parse its "dr" array, create against the built-ins, bind, apply. */
TEST_F(DrSceneTest, EnvFileEntriesBindAndApply) {
  DynamicArray<Entry> const parsed = ParseEntries(
      R"([{"key": "dr/robot/fingertip_friction", "distribution": ["uniform", 0.3, 1.5],
           "temporal": "startup", "target": "bot/robot/links/fr3_link7"},
          {"key": "dr/robot/hand_joint_offsets", "distribution": ["uniform_box", [-0.3], [-0.1]],
           "temporal": "reset", "target": "bot/robot/joints/fr3_joint2"}])",
      ExpectOK{});
  std::unique_ptr<World> world = Build({parsed.begin(), parsed.end()}, /*startupSeed*/ 1);
  EXPECT_TRUE(world->randomizer->HasStartup());
  Reset(*world, world->randomizer->Draw(Temporal::Reset, 0, 2));
  real const friction =
      world->Link("fr3_link7")->GetContactParams(ExpectOK{}).coulombFrictionCoefficient;
  EXPECT_EQ(friction, world->randomizer->Startup().values[0].value[0]);
}

// Only a startup entry that draws can make an env differ from one built for another episode.
TEST_F(DrSceneTest, ConstantStartupEntriesAreNotRandom) {
  Entry const constant = Make(
      "dr/robot/fingertip_friction",
      R"(["constant", 0.8])",
      Temporal::Startup,
      "bot/robot/links/fr3_link7");
  Entry const uniform = Make(
      "dr/robot/fingertip_friction",
      R"(["uniform", 0.3, 1.5])",
      Temporal::Startup,
      "bot/robot/links/fr3_link6");
  std::unique_ptr<World> const constantOnly = Build({constant}, /*startupSeed*/ 1);
  EXPECT_TRUE(constantOnly->randomizer->HasStartup());
  EXPECT_FALSE(constantOnly->randomizer->HasRandomStartup());
  std::unique_ptr<World> const both = Build({constant, uniform}, /*startupSeed*/ 1);
  EXPECT_TRUE(both->randomizer->HasRandomStartup());
}

TEST_F(DrSceneTest, BindRefusesTwoEntriesWritingOneField) {
  auto const quiet = SuppressLogWarning();
  std::vector<Entry> const entries{
      Make(
          "dr/robot/fingertip_friction",
          R"(["constant", 1])",
          Temporal::Reset,
          "bot/robot/links/fr3_link*7"),
      Make(
          "dr/robot/hand_link_friction_scale",
          R"(["constant", 1])",
          Temporal::Reset,
          "bot/robot/links/fr3_link7"),
  };
  std::unique_ptr<Randomizer> randomizer =
      Randomizer::Create({entries.data(), entries.size()}, BuiltinKeys(), ExpectOK{});
  std::unique_ptr<World> world = Load({});
  randomizer->Bind(*world->scene, ExpectNotOK{});
}

// A key declared for two links draws and writes a value for each, under `<key>@<target>`.
TEST_F(DrSceneTest, AKeyForTwoLinksWritesEachLinksOwnValue) {
  std::unique_ptr<World> world = Load({
      Make(
          "dr/robot/fingertip_friction",
          R"(["constant", 0.4])",
          Temporal::Reset,
          "bot/robot/links/fr3_link5"),
      Make(
          "dr/robot/fingertip_friction",
          R"(["constant", 0.9])",
          Temporal::Reset,
          "bot/robot/links/fr3_link7"),
  });
  DREpisode const values = world->randomizer->Draw(Temporal::Reset, 0, 1);
  ASSERT_EQ(values.values.size(), 2u);
  EXPECT_STREQ(
      values.values[0].key.c_str(), "dr/robot/fingertip_friction@bot/robot/links/fr3_link5");
  EXPECT_STREQ(
      values.values[1].key.c_str(), "dr/robot/fingertip_friction@bot/robot/links/fr3_link7");

  world->randomizer->ApplyReset(values, ExpectOK{});

  EXPECT_EQ(
      world->Link("fr3_link5")->GetContactParams(ExpectOK{}).coulombFrictionCoefficient, 0.4_r);
  EXPECT_EQ(
      world->Link("fr3_link7")->GetContactParams(ExpectOK{}).coulombFrictionCoefficient, 0.9_r);
}

// A key declared for two targets that select one link writes one field twice: Bind refuses it.
TEST_F(DrSceneTest, BindRefusesAKeyForTwoTargetsThatOverlap) {
  auto const quiet = SuppressLogWarning();
  std::vector<Entry> const entries{
      Make(
          "dr/robot/fingertip_friction",
          R"(["constant", 1])",
          Temporal::Reset,
          "bot/robot/links/fr3_link{5,7}"),
      Make(
          "dr/robot/fingertip_friction",
          R"(["constant", 1])",
          Temporal::Reset,
          "bot/robot/links/fr3_link7"),
  };
  std::unique_ptr<Randomizer> randomizer =
      Randomizer::Create({entries.data(), entries.size()}, BuiltinKeys(), ExpectOK{});
  std::unique_ptr<World> world = Load({});
  randomizer->Bind(*world->scene, ExpectNotOK{});
}

TEST_F(DrSceneTest, BindRefusesSelectorsThatSelectNothing) {
  auto const quiet = SuppressLogWarning();
  for (char const* target :
       {"bot/robot/links/finger*", "bot/nobody/links/*", "controller/robot/osc", "spawn/plate"}) {
    std::vector<Entry> const entries{
        Make("dr/robot/fingertip_friction", R"(["constant", 1])", Temporal::Reset, target)};
    std::unique_ptr<Randomizer> randomizer =
        Randomizer::Create({entries.data(), entries.size()}, BuiltinKeys(), ExpectOK{});
    std::unique_ptr<World> world = Load({});
    randomizer->Bind(*world->scene, ExpectNotOK{});
  }
}

/* Mochi's restore resets none of the DR parameters, so re-applying after a restore must give the
 * world a fresh application gives, whatever earlier episodes wrote. */
TEST_F(DrSceneTest, RestoreAndReapplyEqualsAFreshApplication) {
  std::vector<Entry> const entries = AllKeys();
  std::unique_ptr<World> reused = Build(entries, /*startupSeed*/ 11);
  for (uint64_t episode = 0; episode < 3; ++episode) {
    Reset(
        *reused,
        reused->randomizer->Draw(Temporal::Reset, static_cast<int32_t>(episode), 100 + episode));
    Step(*reused, 10);
  }
  Reset(*reused, reused->randomizer->Draw(Temporal::Reset, 3, 103));

  std::unique_ptr<World> fresh = Build(entries, /*startupSeed*/ 11);
  Reset(*fresh, fresh->randomizer->Draw(Temporal::Reset, 3, 103));

  EXPECT_EQ(Read(*reused), Read(*fresh));
  EXPECT_EQ(Trajectory(*reused, 20), Trajectory(*fresh, 20));
}

/* Without the re-apply, a restore keeps the previous episode's values: the reason every declared
 * key is written at every reset. */
TEST_F(DrSceneTest, RestoreAloneKeepsThePreviousEpisodesValues) {
  std::unique_ptr<World> world = Build(AllKeys(), /*startupSeed*/ 11);
  Snapshot const before = Read(*world);
  world->randomizer->ApplyReset(world->randomizer->Draw(Temporal::Reset, 0, 7), ExpectOK{});
  world->scene->GetScene()->RestoreState(world->baseline, /*releaseImmediately*/ false, ExpectOK{});
  EXPECT_NE(Read(*world), before);
}

TEST_F(DrSceneTest, KeepingNoFieldIsApplyReset) {
  std::unique_ptr<World> plain = Build(AllKeys(), /*startupSeed*/ 11);
  std::unique_ptr<World> keeping = Build(AllKeys(), /*startupSeed*/ 11);
  DREpisode const values = plain->randomizer->Draw(Temporal::Reset, 0, 7);

  plain->randomizer->ApplyReset(values, ExpectOK{});
  keeping->randomizer->ApplyResetKeeping(values, {}, ExpectOK{});

  EXPECT_EQ(Read(*keeping), Read(*plain));
  EXPECT_EQ(Trajectory(*keeping, 20), Trajectory(*plain, 20));
}

/* The joint offsets (a key that resolves to joint.position) keep the restored pose; every other
 * entry, startup and reset, is written as ApplyReset writes it. */
TEST_F(DrSceneTest, KeepingThePoseFieldsLeavesThePoseAndWritesEverythingElse) {
  std::unique_ptr<World> plain = Build(AllKeys(), /*startupSeed*/ 11);
  std::unique_ptr<World> keeping = Build(AllKeys(), /*startupSeed*/ 11);
  Snapshot const before = Read(*keeping);
  DREpisode const values = plain->randomizer->Draw(Temporal::Reset, 0, 7);

  plain->randomizer->ApplyReset(values, ExpectOK{});
  keeping->randomizer->ApplyResetKeeping(
      values, {superdex::lab::kPoseFields.data(), superdex::lab::kPoseFields.size()}, ExpectOK{});

  Snapshot const kept = Read(*keeping);
  Snapshot const written = Read(*plain);
  EXPECT_EQ(kept.at("arm.pose"), before.at("arm.pose"));
  EXPECT_NE(written.at("arm.pose"), before.at("arm.pose"));
  for (auto const& [name, value] : written) {
    if (name != "arm.pose") {
      EXPECT_EQ(kept.at(name), value) << name;
    }
  }
}

TEST(DrRandomizerTest, ThePoseFieldsAreBuiltinFields) {
  for (std::string_view const field : superdex::lab::kPoseFields) {
    Entry const entry{.temporal = Temporal::Reset, .field = DynamicString(field)};
    EXPECT_EQ(CheckField(entry, BuiltinFields()), "") << field;
  }
}

TEST_F(DrSceneTest, GainScaleRefusesScalesThatAreNotPositive) {
  auto const quiet = SuppressLogWarning();
  std::unique_ptr<World> world = Load({Make(
      "dr/robot/stiffness_scale", R"(["constant", 1])", Temporal::Reset, "controller/robot/jsc")});
  for (real const scale : {0_r, -1_r}) {
    world->randomizer->ApplyReset(ValuesOf("dr/robot/stiffness_scale", {scale}), ExpectNotOK{});
  }
  std::vector<real> const nominal{40, 40, 40, 40, 20, 20, 10};
  EXPECT_EQ(
      std::vector<real>(world->jsc->GetParams().Kp.begin(), world->jsc->GetParams().Kp.end()),
      nominal);
}

/* A missing later value fails before any value is written: friction keeps its earlier value. */
TEST_F(DrSceneTest, AMissingValueLeavesTheWorldUntouched) {
  auto const quiet = SuppressLogWarning();
  for (Temporal const temporal : {Temporal::Startup, Temporal::Reset}) {
    std::unique_ptr<World> world = Load({
        Make(
            "dr/robot/fingertip_friction",
            R"(["constant", 1])",
            temporal,
            "bot/robot/links/fr3_link7"),
        Make("dr/robot/stiffness_scale", R"(["constant", 1])", temporal, "controller/robot/jsc"),
    });
    real const before =
        world->Link("fr3_link7")->GetContactParams(ExpectOK{}).coulombFrictionCoefficient;
    DREpisode const frictionOnly = ValuesOf("dr/robot/fingertip_friction", {before + 0.9_r});
    if (temporal == Temporal::Startup) {
      world->randomizer->ApplyStartup(frictionOnly, ExpectNotOK{});
    } else {
      world->randomizer->ApplyReset(frictionOnly, ExpectNotOK{});
    }
    EXPECT_EQ(
        world->Link("fr3_link7")->GetContactParams(ExpectOK{}).coulombFrictionCoefficient, before);
  }
}

TEST_F(DrSceneTest, BindErrorsNameTheEntry) {
  auto const quiet = SuppressLogWarning();
  std::vector<Entry> const entries{Make(
      "dr/robot/fingertip_friction",
      R"(["constant", 1])",
      Temporal::Reset,
      "bot/robot/links/finger*")};
  std::unique_ptr<Randomizer> randomizer =
      Randomizer::Create({entries.data(), entries.size()}, BuiltinKeys(), ExpectOK{});
  std::unique_ptr<World> world = Load({});
  std::string detail;
  randomizer->Bind(*world->scene, ExpectNotOK{}, &detail);
  EXPECT_NE(
      detail.find("entry 0 'dr/robot/fingertip_friction' target 'bot/robot/links/finger*'"),
      detail.npos)
      << detail;
}

/* Field entries (randomize_field events) */

namespace {

/* A field entry `key` of `field` on `target`. */
Entry FieldEntry(
    char const* key,
    char const* field,
    char const* spec,
    char const* target,
    Operation operation = Operation::Abs,
    Temporal temporal = Temporal::Reset) {
  return {
      .key = DynamicString(key),
      .distribution = Parse(spec),
      .temporal = temporal,
      .target = DynamicString(target),
      .field = DynamicString(field),
      .operation = operation,
  };
}

/* The index of joint `name` of articulated actor `actor`. */
int32_t JointIndex(Actor const& actor, std::string_view name) {
  ArticulatedShapeInfo const info = actor.GetArticulatedShapeInfo(ExpectOK{});
  for (std::size_t j = 0; j < info.jointNames.size(); ++j) {
    if (std::string_view{info.jointNames[j]} == name) {
      return static_cast<int32_t>(j);
    }
  }
  return -1;
}

/* The problem ParseFieldEntry and CheckField find with `params`, or empty. */
std::string FieldProblem(char const* params, Temporal temporal = Temporal::Reset) {
  std::string problem;
  Entry const entry = ParseFieldEntry("f", temporal, params, problem);
  return problem.empty() ? CheckField(entry, BuiltinFields()) : problem;
}

} // namespace

TEST(DrFieldEntryTest, ParsesARandomizeFieldEventsParams) {
  std::string problem;
  Entry const entry = ParseFieldEntry(
      "gravity_z",
      Temporal::Interval,
      R"({"field": "scene.gravity", "target": "scene", "distribution": ["uniform", -10.5, -9],
          "operation": "add", "axes": [2], "intervalS": [1, 2]})",
      problem);

  EXPECT_EQ(problem, "");
  EXPECT_STREQ(entry.key.c_str(), "gravity_z");
  EXPECT_STREQ(entry.field.c_str(), "scene.gravity");
  EXPECT_STREQ(entry.target.c_str(), "scene");
  EXPECT_EQ(entry.temporal, Temporal::Interval);
  EXPECT_EQ(entry.operation, Operation::Add);
  EXPECT_EQ(std::vector<int32_t>(entry.axes.begin(), entry.axes.end()), std::vector<int32_t>{2});
  EXPECT_EQ(entry.intervalS, (std::array<double, 2>{1, 2}));
}

TEST(DrFieldEntryTest, ABadPathNamesWhatTheFamilyHas) {
  std::string const family =
      FieldProblem(R"({"field": "contacts.penaltyCoefficient", "target": "scene",
                       "distribution": ["constant", 1]})");
  EXPECT_NE(
      family.find("contact, joint_friction, joint, pair_contact, body, scene"), std::string::npos)
      << family;
  std::string const contact = FieldProblem(R"({"field": "contact.stiffness", "target": "scene",
                       "distribution": ["constant", 1]})");
  EXPECT_NE(contact.find("penaltyCoefficient"), std::string::npos) << contact;
  EXPECT_NE(contact.find("penaltySmoothingHalfDistance"), std::string::npos) << contact;
  std::string const friction = FieldProblem(R"({"field": "joint_friction.static", "target": "scene",
                       "distribution": ["constant", 1]})");
  EXPECT_NE(friction.find("coulomb, preslidingDisplacement, stictionExtra"), std::string::npos)
      << friction;
  EXPECT_NE(
      FieldProblem(R"({"field": "joint.inertia", "target": "scene",
                       "distribution": ["constant", 1]})")
          .find("its fields: armature"),
      std::string::npos);
}

TEST(DrFieldEntryTest, MalformedParamsAreRefused) {
  for (char const* params : {
           R"({"field": "scene.gravity", "target": "scene", "distribution": ["constant", 1],
               "mode": "reset"})", // unknown param
           R"({"field": "scene.gravity", "distribution": ["constant", 1]})", // no target
           R"({"field": "scene.gravity", "target": "scene"})", // no distribution
           R"({"field": "scene.gravity", "target": "scene", "distribution": ["constant"]})",
           R"({"field": "scene.gravity", "target": "scene", "distribution": ["constant", 1],
               "operation": "multiply"})",
           R"({"field": "scene.gravity", "target": "scene", "distribution": ["constant", 1],
               "axes": [0.5]})",
           R"({"field": "scene.gravity", "target": "scene", "distribution": ["constant", 1],
               "intervalS": [1, 2]})", // an interval on a reset entry
       }) {
    EXPECT_NE(FieldProblem(params), "") << params;
  }
  for (char const* params : {
           R"({"field": "scene.gravity", "target": "scene", "distribution": ["constant", 1]})",
           R"({"field": "scene.gravity", "target": "scene", "distribution": ["constant", 1],
               "intervalS": [0, 2]})",
           R"({"field": "scene.gravity", "target": "scene", "distribution": ["constant", 1],
               "intervalS": [2, 1]})",
       }) {
    EXPECT_NE(FieldProblem(params, Temporal::Interval), "") << params;
  }
}

// `joint.position` sets a DOF (abs) from the pose the reset restored, within its limits; it draws
// at reset only and does not scale.
TEST_F(DrSceneTest, JointPositionFieldSetsTheResetPoseWithinItsLimits) {
  std::unique_ptr<World> world = Load({FieldEntry(
      "pose", "joint.position", R"(["uniform_vec", 0, 0, 2])", "bot/robot/joints/fr3_joint{1,7}")});
  int const dofs = world->arm->GetNumDofs();
  std::vector<real> pose(dofs);
  world->arm->GetArticulatedPose({pose.data(), pose.size()}, ExpectOK{});
  std::vector<Real2> limits(dofs);
  world->arm->GetArticulatedDofLimits({limits.data(), limits.size()}, ExpectOK{});
  std::vector<real> expected = pose;
  expected[0] = 0.1_r;
  expected[6] = limits[6][0];

  world->randomizer->ApplyReset(ValuesOf("pose", {0.1_r, -100_r}), ExpectOK{});

  world->arm->GetArticulatedPose({pose.data(), pose.size()}, ExpectOK{});
  for (int i = 0; i < dofs; ++i) {
    EXPECT_NEAR(pose[i], expected[i], 1e-5_r) << "dof " << i;
  }
  auto const quiet = SuppressLogWarning();
  Entry const startup = FieldEntry(
      "pose",
      "joint.position",
      R"(["constant", 0])",
      "bot/robot/joints/fr3_joint1",
      Operation::Add,
      Temporal::Startup);
  EXPECT_EQ(Randomizer::Create({&startup, 1}, BuiltinKeys(), ExpectNotOK{}), nullptr);
  Entry const scale = FieldEntry(
      "pose",
      "joint.position",
      R"(["constant", 1])",
      "bot/robot/joints/fr3_joint1",
      Operation::Scale);
  std::unique_ptr<Randomizer> const scaled =
      Randomizer::Create({&scale, 1}, BuiltinKeys(), ExpectOK{});
  std::unique_ptr<World> const fresh = Load({});
  scaled->Bind(*fresh->scene, ExpectNotOK{});
}

// `bot.root_position` offsets (add) or sets (abs) a bot's root position in world axes, keeping its
// rotation; `bot.root_rotation` turns the root in world axes from its rotation when the randomizer
// was bound, keeping its position. A root tilted 0.3 rad about x before binding shows the turn is
// in world axes: its axes end up turned 0.1 rad about world z. A second reset with the same values
// lands on the same root, and the joints do not move. Both draw at reset only, neither scales, the
// rotation takes no abs, and a links target is refused.
TEST_F(DrSceneTest, BotRootFieldsShiftAndTurnTheRootFromItsBoundPose) {
  std::unique_ptr<World> world = Load({});
  Quaternion const tilt = Quaternion::FromAxisAngle(Real3{1_r, 0_r, 0_r}, 0.3_r);
  Real3 const place = world->arm->GetRootTransform().GetTranslation();
  world->arm->SetRootTransform(TransformRT{tilt, place}, ExpectOK{});
  std::vector<Entry> const entries{
      FieldEntry(
          "shift",
          "bot.root_position",
          R"(["uniform_box", [0, 0, 0], [0, 0, 0]])",
          "bot/robot",
          Operation::Add),
      FieldEntry(
          "turn",
          "bot.root_rotation",
          R"(["uniform_box", [0, 0, 0], [0, 0, 0]])",
          "bot/robot",
          Operation::Add)};
  world->randomizer =
      Randomizer::Create({entries.data(), entries.size()}, BuiltinKeys(), ExpectOK{});
  world->randomizer->Bind(*world->scene, ExpectOK{});
  std::vector<real> pose(world->arm->GetNumDofs());
  world->arm->GetArticulatedPose({pose.data(), pose.size()}, ExpectOK{});
  DREpisode values = ValuesOf("shift", {0.01_r, -0.02_r, 0.003_r});
  values.values.push_back(ValuesOf("turn", {0_r, 0_r, 0.1_r}).values[0]);
  Real3 const shifted = place + Real3{0.01_r, -0.02_r, 0.003_r};
  auto const turnedAboutZ = [](Real3 const& v) {
    real const c = std::cos(0.1_r);
    real const s = std::sin(0.1_r);
    return Real3{c * v[0] - s * v[1], s * v[0] + c * v[1], v[2]};
  };

  for (int reset = 0; reset < 2; ++reset) {
    world->randomizer->ApplyReset(values, ExpectOK{});

    TransformRT const root = world->arm->GetRootTransform();
    std::vector<real> after(pose.size());
    world->arm->GetArticulatedPose({after.data(), after.size()}, ExpectOK{});
    for (int i = 0; i < 3; ++i) {
      EXPECT_NEAR(root.GetTranslation()[i], shifted[i], 1e-6) << "reset " << reset;
    }
    for (Real3 const& axis : {Real3{1_r, 0_r, 0_r}, Real3{0_r, 1_r, 0_r}, Real3{0_r, 0_r, 1_r}}) {
      Real3 const expected = turnedAboutZ(tilt * axis);
      Real3 const actual = root.GetRotation() * axis;
      for (int i = 0; i < 3; ++i) {
        EXPECT_NEAR(actual[i], expected[i], 1e-6) << "reset " << reset;
      }
    }
    for (std::size_t i = 0; i < pose.size(); ++i) {
      EXPECT_NEAR(after[i], pose[i], 1e-6) << "dof " << i;
    }
  }
  std::unique_ptr<World> const placed = Load({FieldEntry(
      "at", "bot.root_position", R"(["uniform_box", [0, 0, 0], [0, 0, 0]])", "bot/robot")});
  placed->randomizer->ApplyReset(ValuesOf("at", {0.5_r, 0.1_r, 0.2_r}), ExpectOK{});
  Real3 const at = placed->arm->GetRootTransform().GetTranslation();
  EXPECT_NEAR(at[0], 0.5, 1e-6);
  EXPECT_NEAR(at[1], 0.1, 1e-6);
  EXPECT_NEAR(at[2], 0.2, 1e-6);
  auto const quiet = SuppressLogWarning();
  // Startup `bot.root_position` and `bot.root_rotation` are supported and persist across resets.
  {
    std::vector<Entry> const startupEntries{
        FieldEntry(
            "s_pos",
            "bot.root_position",
            R"(["uniform_box", [0.2, -0.1, 0.05], [0.2, -0.1, 0.05]])",
            "bot/robot",
            Operation::Abs,
            Temporal::Startup),
        FieldEntry(
            "s_rot",
            "bot.root_rotation",
            R"(["uniform_box", [0, 0, 0.25], [0, 0, 0.25]])",
            "bot/robot",
            Operation::Add,
            Temporal::Startup)};
    std::unique_ptr<World> const startupWorld = Build(startupEntries, /*startupSeed*/ 5);
    Quaternion const expectedRot = Quaternion::FromRotationVector(Real3{0_r, 0_r, 0.25_r});
    for (int reset = 0; reset < 2; ++reset) {
      Reset(*startupWorld, startupWorld->randomizer->Draw(Temporal::Reset, reset, 10 + reset));
      TransformRT const root = startupWorld->arm->GetRootTransform();
      EXPECT_NEAR(root.GetTranslation()[0], 0.2, 1e-6);
      EXPECT_NEAR(root.GetTranslation()[1], -0.1, 1e-6);
      EXPECT_NEAR(root.GetTranslation()[2], 0.05, 1e-6);
      for (Real3 const& axis : {Real3{1_r, 0_r, 0_r}, Real3{0_r, 1_r, 0_r}, Real3{0_r, 0_r, 1_r}}) {
        Real3 const exp = expectedRot * axis;
        Real3 const act = root.GetRotation() * axis;
        for (int i = 0; i < 3; ++i) {
          EXPECT_NEAR(act[i], exp[i], 1e-6);
        }
      }
    }
  }
  for (char const* field : {"bot.root_position", "bot.root_rotation"}) {
    Entry const interval = FieldEntry(
        "s", field, R"(["constant", 0])", "bot/robot", Operation::Add, Temporal::Interval);
    EXPECT_EQ(Randomizer::Create({&interval, 1}, BuiltinKeys(), ExpectNotOK{}), nullptr);
  }
  for (Entry const& refused :
       {FieldEntry("s", "bot.root_position", R"(["constant", 1])", "bot/robot", Operation::Scale),
        FieldEntry("s", "bot.root_rotation", R"(["constant", 0])", "bot/robot"),
        FieldEntry(
            "s", "bot.root_position", R"(["constant", 0])", "bot/robot/links/*", Operation::Add)}) {
    std::unique_ptr<Randomizer> const randomizer =
        Randomizer::Create({&refused, 1}, BuiltinKeys(), ExpectOK{});
    std::unique_ptr<World> const fresh = Load({});
    randomizer->Bind(*fresh->scene, ExpectNotOK{});
  }
}

// `bot.root_position` entries on different axes of one root compose: x and y from one entry and z
// from another offset the root by both, in either order. An entry without axes writes all three,
// so it shares no root with an entry that has axes.
TEST_F(DrSceneTest, RootPositionEntriesOnDifferentAxesCompose) {
  Entry xy = FieldEntry(
      "xy", "bot.root_position", R"(["uniform_box", [0, 0], [0, 0]])", "bot/robot", Operation::Add);
  xy.axes = {0, 1};
  Entry z =
      FieldEntry("z", "bot.root_position", R"(["uniform", 0, 0])", "bot/robot", Operation::Add);
  z.axes = {2};
  DREpisode values = ValuesOf("xy", {0.01_r, -0.02_r});
  values.values.push_back(ValuesOf("z", {0.005_r}).values[0]);

  for (std::vector<Entry> const& entries : {std::vector<Entry>{xy, z}, std::vector<Entry>{z, xy}}) {
    std::unique_ptr<World> const world = Load(entries);
    Real3 const built = world->arm->GetRootTransform().GetTranslation();
    world->randomizer->ApplyReset(values, ExpectOK{});

    Real3 const offset = world->arm->GetRootTransform().GetTranslation() - built;
    EXPECT_NEAR(offset[0], 0.01, 1e-6);
    EXPECT_NEAR(offset[1], -0.02, 1e-6);
    EXPECT_NEAR(offset[2], 0.005, 1e-6);
  }
  auto const quiet = SuppressLogWarning();
  std::vector<Entry> const overlapping{
      FieldEntry("all", "bot.root_position", R"(["constant", 0])", "bot/robot", Operation::Add), z};
  std::unique_ptr<Randomizer> const randomizer =
      Randomizer::Create({overlapping.data(), overlapping.size()}, BuiltinKeys(), ExpectOK{});
  std::unique_ptr<World> const fresh = Load({});
  randomizer->Bind(*fresh->scene, ExpectNotOK{});
}

TEST(DrFieldEntryTest, CreateRefusesAFieldNoFamilyHasAndAKeyAtATimeItsFieldRefuses) {
  auto const quiet = SuppressLogWarning();
  std::vector<Entry> const unknown{
      FieldEntry("f", "contact.stiffness", R"(["constant", 1])", "spawn/cube")};
  EXPECT_EQ(
      Randomizer::Create({unknown.data(), unknown.size()}, BuiltinKeys(), ExpectNotOK{}), nullptr);
  Entry keyed{
      .key = DynamicString("dr/robot/hand_joint_offsets"),
      .distribution = Parse(R"(["constant", 0.1])"),
      .temporal = Temporal::Interval,
      .target = DynamicString("bot/robot/joints/fr3_joint1"),
  };
  EXPECT_EQ(Randomizer::Create({&keyed, 1}, BuiltinKeys(), ExpectNotOK{}), nullptr);
}

TEST_F(DrSceneTest, ContactFieldsSetAnyContactParameter) {
  std::unique_ptr<World> world = Load({
      FieldEntry(
          "stiffness",
          "contact.penaltyCoefficient",
          R"(["uniform_vec", 0.5, 4, 2])",
          "bot/robot/links/fr3_link{6,7}",
          Operation::Scale),
      FieldEntry(
          "smoothing", "contact.penaltySmoothingHalfDistance", R"(["constant", 1])", "spawn/cube"),
  });
  ContactParams const link6 = world->Link("fr3_link6")->GetContactParams(ExpectOK{});
  ContactParams const link7 = world->Link("fr3_link7")->GetContactParams(ExpectOK{});

  // Applying twice scales the nominal value, never the previous one.
  for (int i = 0; i < 2; ++i) {
    DREpisode values = ValuesOf("stiffness", {2_r, 3_r});
    values.values.push_back(ValuesOf("smoothing", {0.004_r}).values[0]);
    world->randomizer->ApplyReset(values, ExpectOK{});
  }

  ContactParams expected6 = link6;
  expected6.penaltyCoefficient *= 2_r;
  ContactParams expected7 = link7;
  expected7.penaltyCoefficient *= 3_r;
  EXPECT_EQ(world->Link("fr3_link6")->GetContactParams(ExpectOK{}), expected6);
  EXPECT_EQ(world->Link("fr3_link7")->GetContactParams(ExpectOK{}), expected7);
  EXPECT_EQ(world->cube->GetContactParams(ExpectOK{}).penaltySmoothingHalfDistance, 0.004_r);
}

TEST_F(DrSceneTest, JointFrictionFieldsSetCoulombFrictionAndStiction) {
  std::unique_ptr<World> world = Load({
      FieldEntry(
          "coulomb",
          "joint_friction.coulomb",
          R"(["uniform_vec", 0, 1, 2])",
          "bot/robot/joints/fr3_joint{1,2}"),
      FieldEntry(
          "stiction",
          "joint_friction.stictionExtra",
          R"(["constant", 1])",
          "bot/robot/joints/fr3_joint4",
          Operation::Add),
  });
  Span<ArticulatedJointFrictionParams const> const before =
      world->arm->GetArticulatedJointFrictionParams(ExpectOK{});
  std::vector<ArticulatedJointFrictionParams> expected(before.begin(), before.end());
  int32_t const joint1 = JointIndex(*world->arm, "fr3_joint1");
  int32_t const joint4 = JointIndex(*world->arm, "fr3_joint4");
  expected[joint1].coulomb = 0.5_r;
  expected[JointIndex(*world->arm, "fr3_joint2")].coulomb = 0.7_r;
  expected[joint4].stictionExtra += 0.2_r;

  DREpisode values = ValuesOf("coulomb", {0.5_r, 0.7_r});
  values.values.push_back(ValuesOf("stiction", {0.2_r}).values[0]);
  world->randomizer->ApplyReset(values, ExpectOK{});

  Span<ArticulatedJointFrictionParams const> const after =
      world->arm->GetArticulatedJointFrictionParams(ExpectOK{});
  EXPECT_EQ(std::vector<ArticulatedJointFrictionParams>(after.begin(), after.end()), expected);
}

// The joint friction keys scale the dry and viscous friction of an articulated task object's
// joints, `spawn/<object>/joints/<glob>`: the puzzle cube's seven spherical corner joints (its
// shell joints are hard, with no DOF) take twice and half their nominal values at every reset, and
// the scene steps on with them. A joints selector that selects no articulated object, or no joint,
// is refused.
TEST_F(DrSceneTest, JointFrictionKeysScaleATaskObjectsJoints) {
  std::string const scenePath = (_tempDir / "puzzle.superdex_scene").generic_string();
  WriteFile(
      scenePath,
      R"({
  "metadata": { "name": "Puzzle Scene", "version": "1.0" },
  "scene": {
    "baseScene": "empty.mochi_scene",
    "spawnablePrefabs": [
      { "name": "puzzle_cube", "path": "@prefabs/puzzle_cube/puzzle_cube.mochi_prefab" },
      { "name": "sphere", "path": "@prefabs/simple_shapes/sphere/sphere.mochi_prefab" }]
  },
  "bots": [{ "name": "robot", "path": "@bots/arms/fr3/fr3.superdex_bot" }]
})",
      ExpectOK{});
  auto world = std::make_unique<World>();
  world->scene =
      std::make_unique<BotScene>(LoadBotScene(scenePath, _context, world->robotics, ExpectOK{}));
  Actor* cube = nullptr;
  for (ActorHandle const handle : world->scene->SpawnPrefabInstance(
           "puzzle",
           "puzzle_cube",
           TransformRT(Quaternion::Identity(), Real3{0.5_r, 0_r, 0.5_r}),
           ExpectOK{})) {
    Actor* const actor = world->scene->GetScene()->GetActor(handle);
    if (actor->GetType() == ActorType::Articulated && !actor->IsNestedLinkActor()) {
      cube = actor;
    }
  }
  world->scene->SpawnPrefabInstance(
      "ball", "sphere", TransformRT(Quaternion::Identity(), Real3{0_r, 0.5_r, 0.5_r}), ExpectOK{});
  ASSERT_NE(cube, nullptr);
  auto const friction = [cube] {
    Span<ArticulatedJointFrictionParams const> const params =
        cube->GetArticulatedJointFrictionParams(ExpectOK{});
    return std::vector<ArticulatedJointFrictionParams>(params.begin(), params.end());
  };
  std::vector<ArticulatedJointFrictionParams> const nominal = friction();
  std::vector<Entry> const entries{
      Make(
          "dr/joint/coulomb_friction_scale",
          R"(["constant", 2])",
          Temporal::Reset,
          "spawn/puzzle/joints/corner*_joint"),
      Make(
          "dr/joint/viscous_friction_scale",
          R"(["constant", 0.5])",
          Temporal::Reset,
          "spawn/puzzle/joints/corner*_joint"),
  };
  world->randomizer =
      Randomizer::Create({entries.data(), entries.size()}, BuiltinKeys(), ExpectOK{});
  world->randomizer->Bind(*world->scene, ExpectOK{});
  ArticulatedShapeInfo const info = cube->GetArticulatedShapeInfo(ExpectOK{});

  for (int reset = 0; reset < 2; ++reset) {
    world->randomizer->ApplyReset(world->randomizer->Draw(Temporal::Reset, reset, 1), ExpectOK{});
    std::vector<ArticulatedJointFrictionParams> const drawn = friction();
    int scaled = 0;
    for (std::size_t j = 0; j < info.jointNames.size(); ++j) {
      std::string_view const name{info.jointNames[j]};
      bool const corner = info.dofInfo[j].rotSize > 0 && GlobMatch("corner*_joint", name);
      scaled += corner ? 1 : 0;
      EXPECT_FLOAT_EQ(drawn[j].coulomb, (corner ? 2_r : 1_r) * nominal[j].coulomb) << name;
      EXPECT_FLOAT_EQ(drawn[j].viscous, (corner ? 0.5_r : 1_r) * nominal[j].viscous) << name;
    }
    EXPECT_EQ(scaled, 7);
  }
  ASSERT_GT(nominal[JointIndex(*cube, "corner2_joint")].coulomb, 0_r);
  for (int i = 0; i < 20; ++i) {
    world->scene->GetScene()->Step(0.002_r);
  }
  EXPECT_NE(cube->GetConvergenceStatus(), ConvergenceStatus::Diverged);

  auto const quiet = SuppressLogWarning();
  for (char const* target : {"spawn/ball/joints/*", "spawn/puzzle/joints/nothing*"}) {
    std::vector<Entry> const refused{
        Make("dr/joint/coulomb_friction_scale", R"(["constant", 2])", Temporal::Reset, target)};
    std::unique_ptr<Randomizer> const randomizer =
        Randomizer::Create({refused.data(), refused.size()}, BuiltinKeys(), ExpectOK{});
    randomizer->Bind(*world->scene, ExpectNotOK{});
  }
}

TEST_F(DrSceneTest, JointArmatureFieldScalesTheTargetJointsArmature) {
  std::unique_ptr<World> world = Load({FieldEntry(
      "armature",
      "joint.armature",
      R"(["constant", 1])",
      "bot/robot/joints/fr3_joint7",
      Operation::Scale)});
  Span<real const> const before = world->arm->GetArticulatedJointInertiaParams(ExpectOK{});
  std::vector<real> expected(before.begin(), before.end());
  int32_t const joint7 = JointIndex(*world->arm, "fr3_joint7");
  expected[joint7] *= 1.5_r;

  world->randomizer->ApplyReset(ValuesOf("armature", {1.5_r}), ExpectOK{});

  Span<real const> const after = world->arm->GetArticulatedJointInertiaParams(ExpectOK{});
  EXPECT_EQ(std::vector<real>(after.begin(), after.end()), expected);
}

TEST_F(DrSceneTest, BodyFieldsScaleALinksMassAndSetAnObjectsMass) {
  std::unique_ptr<World> world = Load({
      FieldEntry(
          "link_density",
          "body.density",
          R"(["constant", 1])",
          "bot/robot/links/fr3_link3",
          Operation::Scale),
      FieldEntry("cube_mass", "body.mass", R"(["constant", 1])", "spawn/cube"),
  });
  Actor* const link = world->Link("fr3_link3");
  real const linkMass = link->GetMass(ExpectOK{});
  Real3 const linkCom = link->GetRigidCenterOfMassLocal(ExpectOK{});
  Real6 const cubeInertia = world->cube->GetRigidMomentOfInertiaLocal(ExpectOK{});
  real const cubeMass = world->cube->GetMass(ExpectOK{});

  DREpisode values = ValuesOf("link_density", {1.25_r});
  values.values.push_back(ValuesOf("cube_mass", {0.4_r}).values[0]);
  world->randomizer->ApplyReset(values, ExpectOK{});

  EXPECT_NEAR_RTOL(link->GetMass(ExpectOK{}), 1.25_r * linkMass, 1e-5_r);
  EXPECT_TRUE(NearEqualSpan(link->GetRigidCenterOfMassLocal(ExpectOK{}), linkCom, 0_r));
  EXPECT_NEAR_RTOL(world->cube->GetMass(ExpectOK{}), 0.4_r, 1e-5_r);
  EXPECT_TRUE(NearEqualSpan(
      world->cube->GetRigidMomentOfInertiaLocal(ExpectOK{}),
      (0.4_r / cubeMass) * cubeInertia,
      1e-6_r));
}

TEST_F(DrSceneTest, SceneGravityFieldSetsTheDrawnAxesOnly) {
  std::unique_ptr<World> world = Load({[] {
    Entry entry = FieldEntry("gravity_z", "scene.gravity", R"(["constant", 1])", "scene");
    entry.axes = {2};
    return entry;
  }()});
  Real3 const nominal = world->scene->GetScene()->GetGravity();

  world->randomizer->ApplyReset(ValuesOf("gravity_z", {-11_r}), ExpectOK{});

  EXPECT_EQ(world->scene->GetScene()->GetGravity(), (Real3{nominal[0], nominal[1], -11_r}));
}

TEST_F(DrSceneTest, FieldEntriesBindOnlyToTargetsOfTheirKindAndWidth) {
  auto const quiet = SuppressLogWarning();
  Entry axis = FieldEntry("g", "scene.gravity", R"(["constant", 1])", "scene");
  axis.axes = {3};
  for (Entry const& entry : {
           FieldEntry(
               "c", "contact.penaltyCoefficient", R"(["constant", 1])", "bot/robot/joints/*"),
           FieldEntry("j", "joint.armature", R"(["constant", 1])", "spawn/cube"),
           FieldEntry("g", "scene.gravity", R"(["constant", 1])", "spawn/cube"),
           FieldEntry(
               "w",
               "joint_friction.coulomb",
               R"(["uniform_vec", 0, 1, 2])",
               "bot/robot/joints/fr3_joint{1,2,3}"),
           axis,
       }) {
    std::unique_ptr<Randomizer> randomizer =
        Randomizer::Create({&entry, 1}, BuiltinKeys(), ExpectOK{});
    std::unique_ptr<World> world = Load({});
    randomizer->Bind(*world->scene, ExpectNotOK{});
  }
}

TEST_F(DrSceneTest, AFieldEntryAndAKeyWritingOneFieldConflict) {
  auto const quiet = SuppressLogWarning();
  std::vector<Entry> const entries{
      Make(
          "dr/robot/fingertip_friction",
          R"(["constant", 1])",
          Temporal::Reset,
          "bot/robot/links/fr3_link7"),
      FieldEntry(
          "friction",
          "contact.coulombFrictionCoefficient",
          R"(["constant", 1])",
          "bot/robot/links/*"),
  };
  std::unique_ptr<Randomizer> randomizer =
      Randomizer::Create({entries.data(), entries.size()}, BuiltinKeys(), ExpectOK{});
  std::unique_ptr<World> world = Load({});
  randomizer->Bind(*world->scene, ExpectNotOK{});
}

TEST_F(DrSceneTest, FieldDrawsDependOnTheSeedAndTheEntrysName) {
  std::vector<Entry> const entries{
      FieldEntry("a", "joint.armature", R"(["uniform", 0, 1])", "bot/robot/joints/fr3_joint1"),
      FieldEntry("b", "joint.armature", R"(["uniform", 0, 1])", "bot/robot/joints/fr3_joint2"),
  };
  std::unique_ptr<World> world = Load(entries);
  auto const values = [&](uint64_t seed) {
    DREpisode const drawn = world->randomizer->Draw(Temporal::Reset, 0, seed);
    return std::vector<real>{drawn.values[0].value[0], drawn.values[1].value[0]};
  };

  int64_t const index = 9007199254740993;
  EXPECT_EQ(world->randomizer->Draw(Temporal::Reset, index, 5).index, index);
  EXPECT_EQ(values(5), values(5));
  EXPECT_NE(values(5), values(6));
  EXPECT_NE(values(5)[0], values(5)[1]);
}

TEST_F(DrSceneTest, IntervalEntriesDrawAtTheirTimesFromTheEpisodeSeed) {
  Entry entry = FieldEntry(
      "friction",
      "contact.coulombFrictionCoefficient",
      R"(["uniform", 2, 3])",
      "bot/robot/links/fr3_link7",
      Operation::Abs,
      Temporal::Interval);
  entry.intervalS = {0.05, 0.05};
  std::unique_ptr<World> world = Load({entry});
  Actor* const link = world->Link("fr3_link7");
  real const nominal = link->GetContactParams(ExpectOK{}).coulombFrictionCoefficient;
  // Six 0.02 s steps of an episode: what each draws (none: 0) and the friction after it.
  struct Episode {
    std::vector<real> drawn;
    std::vector<real> friction;
  };
  auto const run = [&](char const* seed) {
    DREpisode values;
    values.episodeSeed = seed;
    world->randomizer->ApplyReset(values, ExpectOK{});
    Episode out;
    for (int step = 0; step < 6; ++step) {
      DynamicArray<DREpisodeEntry> const fired = world->randomizer->Advance(0.02, ExpectOK{});
      out.drawn.push_back(fired.empty() ? 0_r : fired[0].value[0]);
      out.friction.push_back(link->GetContactParams(ExpectOK{}).coulombFrictionCoefficient);
    }
    return out;
  };

  Episode const first = run("7");
  Episode const again = run("7");
  Episode const other = run("8");

  // 0.05 s between draws: draws at 0.06 s and 0.12 s, the nominal value before the first (a reset
  // restores it).
  DynamicArray<real> d0;
  DynamicArray<real> d1;
  entry.distribution.Sample(Derive(7, "friction", 0), d0);
  entry.distribution.Sample(Derive(7, "friction", 1), d1);
  EXPECT_EQ(first.drawn, (std::vector<real>{0, 0, d0[0], 0, 0, d1[0]}));
  EXPECT_EQ(first.friction, (std::vector<real>{nominal, nominal, d0[0], d0[0], d0[0], d1[0]}));
  EXPECT_EQ(first.drawn, again.drawn);
  EXPECT_NE(first.drawn, other.drawn);
}

TEST_F(DrSceneTest, FixtureFieldsSetAFixturesContactAndPosition) {
  Entry position = FieldEntry(
      "table_height", "body.position", R"(["constant", 1])", "scene/table", Operation::Add);
  position.axes = {2};
  std::unique_ptr<World> world = Load({
      FieldEntry(
          "fixture_friction",
          "contact.coulombFrictionCoefficient",
          R"(["constant", 1])",
          "scene/*"),
      position,
  });
  Scene& scene = *world->scene->GetScene();
  std::vector<Actor*> actors(scene.GetNumActors());
  scene.GetActors({actors.data(), actors.size()}, ExpectOK{});
  Actor* table = nullptr;
  for (Actor* const actor : actors) {
    table = std::string_view{actor->GetName()} == "scene/table" ? actor : table;
  }
  ASSERT_NE(table, nullptr);
  real const cubeFriction = world->cube->GetContactParams(ExpectOK{}).coulombFrictionCoefficient;
  TransformRT const pose = table->GetRootTransform();

  DREpisode values = ValuesOf("fixture_friction", {0.25_r});
  values.values.push_back(ValuesOf("table_height", {0.02_r}).values[0]);
  world->randomizer->ApplyReset(values, ExpectOK{});

  // `scene/*` selects the fixture alone: neither the task object nor the arm's links.
  EXPECT_EQ(table->GetContactParams(ExpectOK{}).coulombFrictionCoefficient, 0.25_r);
  EXPECT_EQ(world->cube->GetContactParams(ExpectOK{}).coulombFrictionCoefficient, cubeFriction);
  EXPECT_EQ(
      table->GetRootTransform().GetTranslation(),
      pose.GetTranslation() + (Real3{0_r, 0_r, 0.02_r}));
  EXPECT_EQ(table->GetRootTransform().GetRotation(), pose.GetRotation());
}

TEST_F(DrSceneTest, PairContactFieldsOverrideAPairAndRestoringRemovesTheOverride) {
  Entry entry = FieldEntry(
      "grip",
      "pair_contact.coulombFrictionCoefficient",
      R"(["constant", 0.3])",
      "pair/spawn/cube|bot/robot/links/fr3_link{6,7}",
      Operation::Abs,
      Temporal::Interval);
  entry.intervalS = {0.01, 0.01};
  std::unique_ptr<World> world = Load({entry});
  Scene& scene = *world->scene->GetScene();
  ActorHandle const cube = world->cube->GetHandle();

  DREpisode values;
  values.episodeSeed = "1";
  world->randomizer->ApplyReset(values, ExpectOK{});
  EXPECT_FALSE(
      scene.HasContactPairParamsOverride(cube, world->Link("fr3_link7")->GetHandle(), ExpectOK{}));
  ASSERT_EQ(world->randomizer->Advance(0.01, ExpectOK{}).size(), 1u);

  for (char const* link : {"fr3_link6", "fr3_link7"}) {
    ContactPairParamsOverride expected;
    expected.coulombFrictionCoefficient = 0.3_r;
    EXPECT_EQ(
        scene.GetContactPairParamsOverride(cube, world->Link(link)->GetHandle(), ExpectOK{}),
        expected)
        << link;
  }
  world->randomizer->ApplyReset(values, ExpectOK{});
  EXPECT_FALSE(
      scene.HasContactPairParamsOverride(cube, world->Link("fr3_link6")->GetHandle(), ExpectOK{}));
}

TEST_F(DrSceneTest, APairFieldWithoutAnOverrideTakesAbsOnly) {
  auto const quiet = SuppressLogWarning();
  Entry const entry = FieldEntry(
      "grip",
      "pair_contact.penaltyCoefficient",
      R"(["constant", 2])",
      "pair/spawn/cube|bot/robot/links/fr3_link7",
      Operation::Scale);
  std::unique_ptr<Randomizer> randomizer =
      Randomizer::Create({&entry, 1}, BuiltinKeys(), ExpectOK{});
  std::unique_ptr<World> world = Load({});
  randomizer->Bind(*world->scene, ExpectNotOK{});
}

TEST_F(DrSceneTest, BodyMassComPerturbsAsTheObjectMassComKey) {
  char const* const spec =
      R"(["uniform_box", [0.5, -0.01, -0.01, -0.01], [1.5, 0.01, 0.01, 0.01]])";
  std::unique_ptr<World> keyed =
      Load({Make("dr/task/object_mass_com", spec, Temporal::Reset, "spawn/cube")});
  std::unique_ptr<World> field =
      Load({FieldEntry("dr/task/object_mass_com", "body.mass_com", spec, "spawn/cube")});
  DREpisode const values = keyed->randomizer->Draw(Temporal::Reset, 0, 9);

  keyed->randomizer->ApplyReset(values, ExpectOK{});
  field->randomizer->ApplyReset(values, ExpectOK{});

  EXPECT_EQ(Read(*field)["cube.mass"], Read(*keyed)["cube.mass"]);
  EXPECT_NE(Read(*field)["cube.mass"][0], Read(*Load({}))["cube.mass"][0]);
}

/* Gain scales need a LAB_JOINT_PD: they refuse a stock BASIC_JSC_PD on the same robot. */
TEST_F(DrSceneTest, GainScalesRefuseOtherControllers) {
  auto const quiet = SuppressLogWarning();
  std::unique_ptr<World> world = Load({});
  Target target;
  target.kind = Target::Kind::Controller;
  target.controller = world->scene->GetBot("robot")->CreateController(
      ControllerBasicJscPd::TypeName(), "stock", ExpectOK{});
  target.articulated = world->arm;
  auto const family =
      std::find_if(BuiltinFields().begin(), BuiltinFields().end(), [](FieldFamily const& f) {
        return f.name == "controller";
      });
  ASSERT_NE(family, BuiltinFields().end());
  for (char const* key : {"dr/robot/stiffness_scale", "dr/robot/damping_scale"}) {
    std::string_view const name{key};
    std::string_view const path = name.ends_with("damping_scale") ? "params.Kd" : "params.Kp";
    std::string const field = "controller." + std::string{path};
    Entry const entry = FieldEntry(
        key, field.c_str(), R"(["constant", 1])", "controller/robot/stock", Operation::Scale);
    Error error;
    std::unique_ptr<Applier> const applier = family->make(entry, path, target, error);
    EXPECT_EQ(applier, nullptr) << key;
    EXPECT_NE(std::string_view{error.GetDescription()}.find("LAB_JOINT_PD"), std::string_view::npos)
        << key;
  }
}

TEST_F(DrSceneTest, ControllerParamsFieldsScaleAsTheGainScaleKeys) {
  char const* const spec = R"(["log_uniform_vec", 0.5, 2, 7])";
  std::unique_ptr<World> keyed =
      Load({Make("dr/robot/stiffness_scale", spec, Temporal::Reset, "controller/robot/jsc")});
  std::unique_ptr<World> field = Load({FieldEntry(
      "dr/robot/stiffness_scale",
      "controller.params.Kp",
      spec,
      "controller/robot/jsc",
      Operation::Scale)});
  DREpisode const values = keyed->randomizer->Draw(Temporal::Reset, 0, 4);

  keyed->randomizer->ApplyReset(values, ExpectOK{});
  field->randomizer->ApplyReset(values, ExpectOK{});

  EXPECT_EQ(Read(*field)["jsc.Kp"], Read(*keyed)["jsc.Kp"]);
  EXPECT_NE(Read(*field)["jsc.Kp"], Read(*Load({}))["jsc.Kp"]);
}

TEST_F(DrSceneTest, ControllerFieldsBindOnlyToFieldsTheControllerHas) {
  auto const quiet = SuppressLogWarning();
  for (char const* field : {"controller.params.Kp_p", "controller.spec.jsc.kp"}) {
    Entry const entry = FieldEntry("f", field, R"(["constant", 1])", "controller/robot/jsc");
    std::unique_ptr<Randomizer> randomizer =
        Randomizer::Create({&entry, 1}, BuiltinKeys(), ExpectOK{});
    std::unique_ptr<World> world = Load({});
    randomizer->Bind(*world->scene, ExpectNotOK{});
  }
  // A spec rebuilds its controller, so it does not draw at intervals; a filter draws at startup.
  EXPECT_NE(
      FieldProblem(
          R"({"field": "controller.spec.jsc.kp", "target": "controller/robot/arm",
                             "distribution": ["constant", 1], "intervalS": [1, 1]})",
          Temporal::Interval),
      "");
  EXPECT_NE(
      FieldProblem(R"({"field": "filter.spec.jsc.ik.gain", "target": "filter/arm",
                             "distribution": ["constant", 1]})"),
      "");
  EXPECT_EQ(
      FieldProblem(
          R"({"field": "filter.spec.jsc.ik.gain", "target": "filter/arm",
                             "distribution": ["constant", 1]})",
          Temporal::Startup),
      "");
}

// Entries that name one stream draw one value, as one stiffness scale for every controller's
// gains: two field entries and a key entry on stream "gains" draw alike, an entry on its own
// stream does not.
TEST(DrRandomizerTest, EntriesOnOneStreamDrawOneValue) {
  auto const onStream = [](Entry entry, char const* stream) {
    entry.stream = DynamicString(stream);
    return entry;
  };
  char const* const scale = R"(["uniform", 0.8, 1.2])";
  std::vector<Entry> const entries{
      onStream(
          FieldEntry(
              "arm_kp_p",
              "controller.params.Kp_p",
              scale,
              "controller/robot/arm",
              Operation::Scale),
          "gains"),
      onStream(
          FieldEntry(
              "arm_kp_r",
              "controller.params.Kp_r",
              scale,
              "controller/robot/arm",
              Operation::Scale),
          "gains"),
      onStream(
          Entry{
              .key = DynamicString("dr/robot/stiffness_scale"),
              .distribution = Parse(scale),
              .temporal = Temporal::Reset,
              .target = DynamicString("controller/robot/hand"),
          },
          "gains"),
      FieldEntry(
          "arm_kd_p", "controller.params.Kd_p", scale, "controller/robot/arm", Operation::Scale)};
  std::unique_ptr<Randomizer> const randomizer =
      Randomizer::Create({entries.data(), entries.size()}, BuiltinKeys(), ExpectOK{});
  ASSERT_NE(randomizer, nullptr);

  DREpisode const values = randomizer->Draw(Temporal::Reset, 3, 11);

  ASSERT_EQ(values.values.size(), 4u);
  auto const value = [&values](std::size_t i) {
    return std::vector<real>(values.values[i].value.begin(), values.values[i].value.end());
  };
  EXPECT_EQ(value(1), value(0));
  EXPECT_EQ(value(2), value(0));
  EXPECT_NE(value(3), value(0));
}

// A key declared for several targets names each entry's values `<key>@<target>` and draws each
// from its own stream, so the draws differ; a key declared once keeps its name, its draws
// unchanged. The same key twice for one target, or a field entry's name twice, is refused.
TEST(DrRandomizerTest, AKeyForSeveralTargetsDrawsAValueForEach) {
  auto const quiet = SuppressLogWarning();
  char const* const spec = R"(["uniform", 0.3, 1.5])";
  auto const keyed = [spec](char const* key, char const* target) {
    return Entry{
        .key = DynamicString(key),
        .distribution = Parse(spec),
        .temporal = Temporal::Reset,
        .target = DynamicString(target),
    };
  };
  std::vector<Entry> const entries{
      keyed("dr/robot/hand_link_friction_scale", "bot/left/links/{*pad*,*tip}"),
      keyed("dr/robot/hand_link_friction_scale", "bot/right/links/{*pad*,*tip}"),
      keyed("dr/robot/fingertip_friction", "spawn/cube")};
  std::unique_ptr<Randomizer> const randomizer =
      Randomizer::Create({entries.data(), entries.size()}, BuiltinKeys(), ExpectOK{});
  ASSERT_NE(randomizer, nullptr);

  DREpisode const values = randomizer->Draw(Temporal::Reset, 0, 7);

  ASSERT_EQ(values.values.size(), 3u);
  std::vector<std::string> const names{
      "dr/robot/hand_link_friction_scale@bot/left/links/{*pad*,*tip}",
      "dr/robot/hand_link_friction_scale@bot/right/links/{*pad*,*tip}",
      "dr/robot/fingertip_friction"};
  for (std::size_t i = 0; i < names.size(); ++i) {
    EXPECT_EQ(values.values[i].key.c_str(), names[i]);
    EXPECT_EQ(
        std::vector<real>(values.values[i].value.begin(), values.values[i].value.end()),
        SampleOf(Parse(spec), Derive(7, names[i])))
        << names[i];
  }
  EXPECT_NE(values.values[0].value[0], values.values[1].value[0]);

  std::vector<Entry> const sameTarget{
      keyed("dr/robot/fingertip_friction", "spawn/cube"),
      keyed("dr/robot/fingertip_friction", "spawn/cube")};
  std::string detail;
  EXPECT_EQ(
      Randomizer::Create(
          {sameTarget.data(), sameTarget.size()}, BuiltinKeys(), ExpectNotOK{}, &detail),
      nullptr);
  EXPECT_NE(detail.find("entry 1 'dr/robot/fingertip_friction' target 'spawn/cube'"), detail.npos)
      << detail;
  std::vector<Entry> const fields{
      FieldEntry("pads", "contact.coulombFrictionCoefficient", spec, "bot/left/links/*pad*"),
      FieldEntry("pads", "contact.coulombFrictionCoefficient", spec, "bot/right/links/*pad*")};
  EXPECT_EQ(
      Randomizer::Create({fields.data(), fields.size()}, BuiltinKeys(), ExpectNotOK{}), nullptr);
  // A stream naming the key would share no entry's draw now, so it is refused; a stream naming one
  // entry's `<key>@<target>` shares that entry's.
  auto const onStream = [spec](char const* stream) {
    Entry entry =
        FieldEntry("tips", "contact.coulombFrictionCoefficient", spec, "bot/left/links/*tip*");
    entry.stream = DynamicString(stream);
    return entry;
  };
  std::vector<Entry> shared = entries;
  shared.push_back(onStream("dr/robot/hand_link_friction_scale"));
  EXPECT_EQ(
      Randomizer::Create({shared.data(), shared.size()}, BuiltinKeys(), ExpectNotOK{}), nullptr);
  shared.back() = onStream("dr/robot/hand_link_friction_scale@bot/left/links/{*pad*,*tip}");
  std::unique_ptr<Randomizer> const sharing =
      Randomizer::Create({shared.data(), shared.size()}, BuiltinKeys(), ExpectOK{});
  ASSERT_NE(sharing, nullptr);
  DREpisode const drawn = sharing->Draw(Temporal::Reset, 0, 7);
  ASSERT_EQ(drawn.values.size(), 4u);
  EXPECT_EQ(drawn.values[3].value[0], drawn.values[0].value[0]);
}

// Entries on one stream draw alike or refuse the randomizer: another distribution or temporal on
// a shared stream, a stream that is another entry's key with another distribution, and an interval
// entry on a shared stream.
TEST(DrRandomizerTest, EntriesOnOneStreamNeedTheSameDraws) {
  auto const quiet = SuppressLogWarning();
  auto const on = [](char const* key, char const* stream, char const* spec, Temporal temporal) {
    Entry entry = FieldEntry(
        key, "controller.params.Kp_p", spec, "controller/robot/arm", Operation::Scale, temporal);
    entry.stream = DynamicString(stream);
    if (temporal == Temporal::Interval) {
      entry.intervalS = {1, 2};
    }
    return entry;
  };
  char const* const scale = R"(["uniform", 0.8, 1.2])";
  Temporal const reset = Temporal::Reset;
  for (std::vector<Entry> const& entries : {
           std::vector<Entry>{
               on("a", "s", scale, reset), on("b", "s", R"(["uniform", 0.8, 1.3])", reset)},
           std::vector<Entry>{on("a", "s", scale, reset), on("b", "s", scale, Temporal::Startup)},
           std::vector<Entry>{on("a", "", scale, reset), on("b", "a", R"(["constant", 1])", reset)},
           std::vector<Entry>{
               on("a", "s", scale, Temporal::Interval), on("b", "s", scale, Temporal::Interval)},
       }) {
    EXPECT_EQ(
        Randomizer::Create({entries.data(), entries.size()}, BuiltinKeys(), ExpectNotOK{}),
        nullptr);
  }
}

// A field entry's and a dr entry's "stream" names the stream it draws from: a non-empty string.
TEST(DrFieldEntryTest, AStreamParamNamesTheStreamItDrawsFrom) {
  std::string problem;
  Entry const field = ParseFieldEntry(
      "arm_kp_p",
      Temporal::Reset,
      R"({"field": "controller.params.Kp_p", "target": "controller/robot/arm",
          "distribution": ["uniform", 0.8, 1.2], "operation": "scale", "stream": "gains"})",
      problem);
  DynamicArray<Entry> const keyed = ParseEntries(
      R"([{"key": "dr/robot/stiffness_scale", "distribution": ["uniform", 0.8, 1.2],
           "temporal": "reset", "target": "controller/robot/hand", "stream": "gains"}])",
      ExpectOK{});

  EXPECT_EQ(problem, "");
  EXPECT_STREQ(field.stream.c_str(), "gains");
  ASSERT_EQ(keyed.size(), 1u);
  EXPECT_STREQ(keyed[0].stream.c_str(), "gains");
  for (char const* stream : {"3", R"("")"}) {
    EXPECT_NE(
        FieldProblem(
            (std::string{
                 R"({"field": "scene.gravity", "target": "scene", "distribution": ["constant", 1], "stream": )"} +
             stream + "}")
                .c_str()),
        "")
        << stream;
    auto const quiet = SuppressLogWarning();
    EXPECT_TRUE(
        ParseEntries(
            std::string{R"([{"key": "dr/robot/stiffness_scale", "distribution": ["constant", 1],
                     "temporal": "reset", "target": "scene", "stream": )"} +
                stream + "}]",
            ExpectNotOK{})
            .empty())
        << stream;
  }
}
