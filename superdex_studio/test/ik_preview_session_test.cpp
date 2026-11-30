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

#include <gtest/gtest.h>
#include <mochi_core/test/mochi_test_helpers.h>
#include <mochi_physics/mochi_physics.h>
#include <superdex_robotics/core/loader.h>
#include <superdex_robotics/utils/bot_utils.h>
#include "simulation/ik_preview_session.h"

#include <limits>
#include <memory>
#include <string>

using namespace mochi;
using namespace mochi::test;
using namespace superdex::robotics;
using namespace superdex::studio;

namespace {

constexpr real kTolerance = 3e-3_r;
constexpr int kArm = 2;
constexpr int kTip = 4;

BotLinkPrefab Link(char const* name, int parent) {
  BotLinkPrefab link;
  link.name = name;
  link.parentLink = parent;
  link.mass = 1_r;
  link.centerOfMass = Real3{};
  link.momentOfInertia = Real6{1_r, 0_r, 0_r, 1_r, 0_r, 1_r};
  return link;
}

BotJointPrefab Joint(char const* name, ArticulatedJointType type, Real3 translation = {}) {
  BotJointPrefab joint;
  joint.name = name;
  joint.type = type;
  joint.axis =
      type == ArticulatedJointType::Prismatic ? Real3{1_r, 0_r, 0_r} : Real3{0_r, 0_r, 1_r};
  joint.parentLinkFromJoint = TransformRT{translation};
  return joint;
}

BotPrefab Robot(ArticulatedJointType root = ArticulatedJointType::Hard) {
  BotPrefab bot;
  bot.name = "studio_ik_preview";
  bot.worldFromRoot = TransformRT{Quaternion::RotationY(0.25_r), Real3{1_r, 2_r, 3_r}};
  bot.links = {
      Link("root", kIndexNone),
      Link("a_weld", 0),
      Link("b_arm", 0),
      Link("c_slide", kArm),
      Link("d_tip", 3)};
  bot.joints = {
      Joint("root_joint", root),
      Joint("weld_joint", ArticulatedJointType::Hard, {0_r, 0.2_r, 0_r}),
      Joint("arm_joint", ArticulatedJointType::Revolute, {0.3_r, 0_r, 0_r}),
      Joint("slide_joint", ArticulatedJointType::Prismatic, {0.5_r, 0_r, 0_r}),
      Joint("tip_joint", ArticulatedJointType::Hard, {0.2_r, 0_r, 0_r})};
  bot.defaultPose = {0.15_r, 0.1_r};
  RebuildBotData(bot, ExpectOK{});
  return bot;
}

BotPrefab CoupledRobot() {
  auto bot = Robot();
  bot.joints[3].type = ArticulatedJointType::Revolute;
  bot.joints[3].axis = Real3{0_r, 0_r, 1_r};
  RebuildBotData(bot, ExpectOK{});
  return bot;
}

BotIKJointCouplingConfig Coupling(real ratio = 0.5_r) {
  BotIKJointCouplingConfig coupling;
  coupling.jointA = "arm_joint";
  coupling.jointB = "slide_joint";
  coupling.ratio = ratio;
  return coupling;
}

DynamicArray<TransformRT> Expected(TransformRT const& base, real angle, real extension) {
  auto const arm = base * TransformRT{Quaternion::RotationZ(angle), Real3{0.3_r, 0_r, 0_r}};
  auto const slide = arm * TransformRT{Real3{0.5_r + extension, 0_r, 0_r}};
  return {
      base,
      base * TransformRT{Real3{0_r, 0.2_r, 0_r}},
      arm,
      slide,
      slide * TransformRT{Real3{0.2_r, 0_r, 0_r}}};
}

void ExpectLinks(Span<TransformRT const> actual, Span<TransformRT const> expected) {
  ASSERT_EQ(actual.size(), expected.size());
  for (int i = 0; i < isize(actual); ++i) {
    SCOPED_TRACE(i);
    EXPECT_TRUE(NearEqual(actual[i], expected[i], kTolerance));
  }
}

BotIKConfig Config(real angle = 0.4_r, real extension = 0.3_r) {
  BotIKConfig spec;
  spec.outputBot = "test.superdex_bot";
  spec.createParams.solverParams.maxIter = 80;
  spec.createParams.solverParams.absTol = 1e-4_r;
  spec.createParams.solverParams.relTol = 1e-8_r;
  spec.createParams.solverParams.positionErrorThres = 2e-3_r;
  spec.createParams.solverParams.rotationErrorThres = 2e-3_r;
  spec.createParams.solverParams.maxElapsedTimeSeconds = 0;
  BotIKGoalConfig goal;
  goal.name = "tip";
  goal.outputBotLink = "d_tip";
  goal.positionStiffness = 1000_r;
  goal.rotationStiffness = 1000_r;
  SetIKGoalConstraintTransform(goal, Expected({}, angle, extension)[kTip]);
  spec.goals.push_back(goal);
  return spec;
}

BotIKConfig SnapshotConfig() {
  auto config = Config();
  config.inputBot = "input.superdex_bot";
  config.outputBotConfiguration = {-0.2_r, 0.35_r};
  config.inputBotConfiguration = {0.1_r, 0.2_r};
  config.inputBotScale = 3_r;
  config.outputBaseFrameFromInputBaseFrame =
      TransformRT{Quaternion::RotationX(0.15_r), Real3{0.1_r, -0.2_r, 0.3_r}};
  config.goals[0].inputBotLink = "d_tip";
  config.goals[0].linkFrameFromConstraintFrame =
      TransformRT{Quaternion::RotationZ(-0.1_r), Real3{0.03_r, 0.04_r, 0.05_r}};
  auto coupling = Coupling(-0.5_r);
  coupling.enabled = false;
  config.jointCouplings = {coupling};
  return config;
}

struct CountingLoader : FileBotLoader {
  mutable int loads = 0;
  bool fail = false;
  ShapeHandle LoadShape(
      std::string_view,
      Real3 const&,
      TransformRT const&,
      Context* context,
      Error& error) const override {
    ++loads;
    if (fail) {
      MOCHI_ERROR_SET(error, "Deliberate loader failure");
      return {};
    }
    real const coordinates[] = {
        -0.4_r, -0.4_r, -0.4_r, 0.4_r, -0.4_r, -0.4_r, 0_r, 0.4_r, -0.4_r, 0_r, 0_r, 0.4_r};
    int const connectivity[] = {0, 1, 2, 3};
    return context->CreateTetMeshShape(coordinates, connectivity, error);
  }
};

class IKPreviewTest : public testing::Test {
 protected:
  void SetUp() override {
    _context = CreateContext(0);
    ASSERT_NE(_context, nullptr);
  }
  void TearDown() override {
    DestroyContext(_context);
  }
  Context* _context = nullptr;
  FileBotLoader _loader;
};

TEST_F(IKPreviewTest, PrepareAndRebind_ValidateTopologyAndPreserveAuthoredGoals) {
  auto bot = Robot();
  IKPreviewSession session;
  std::string diagnostic;
  ASSERT_TRUE(session.Prepare(bot, diagnostic)) << diagnostic;
  EXPECT_FALSE(session.HasSolver());
  EXPECT_EQ(session.GetWorldFrameFromOutputBaseFrame(), bot.worldFromRoot);
  EXPECT_EQ(session.GetOutputBotJointPositions(), bot.defaultPose);
  ExpectLinks(session.GetOutputBotWorldFromLinks(), Expected(bot.worldFromRoot, 0.15_r, 0.1_r));

  // Mutating the caller's bot or feeding invalid topology leaves the prepared generation intact.
  auto mutated = bot;
  mutated.defaultPose[0] = 0.9_r;
  EXPECT_NE(session.GetOutputBotJointPositions(), mutated.defaultPose);
  for (int fault = 0; fault < 4; ++fault) {
    auto bad = bot;
    if (fault == 0) {
      bad.links[kTip].name = bad.links[kArm].name;
    } else if (fault == 1) {
      bad.links[kTip].parentLink = kTip;
    } else if (fault == 2) {
      bad._numDofs = 90;
    } else {
      bad.defaultPose[0] = std::numeric_limits<real>::quiet_NaN();
    }
    EXPECT_FALSE(session.Prepare(bad, diagnostic));
    EXPECT_FALSE(diagnostic.empty());
    EXPECT_EQ(session.GetOutputBotJointPositions(), bot.defaultPose);
  }

  // Rebinding to a moved/renamed bot resolves goals by link name without editing the spec.
  auto spec = Config();
  auto const document = SerializeStudioIKConfig(spec);
  ASSERT_TRUE(session.Step(_context, _loader, spec, diagnostic));
  bot.links[1].name = "z_weld";
  bot.worldFromRoot = TransformRT{Quaternion::RotationX(-0.4_r), Real3{-2_r, 1_r, 0_r}};
  RebuildBotData(bot, ExpectOK{});
  ASSERT_TRUE(session.Prepare(bot, diagnostic));
  EXPECT_FALSE(session.HasSolver());
  ASSERT_TRUE(session.Step(_context, _loader, spec, diagnostic));
  EXPECT_TRUE(NearEqual(
      session.GetOutputBotWorldFromLinks()[FindLinkIndexByName(bot, "d_tip")],
      bot.worldFromRoot * IKGoalConstraintTransform(spec.goals[0]),
      kTolerance));
  EXPECT_EQ(SerializeStudioIKConfig(spec), document);
}

TEST_F(IKPreviewTest, Step_LiveSolveWarmStartEmptyGoalsAndStopRestore) {
  auto const bot = Robot();
  IKPreviewSession session;
  std::string diagnostic;
  ASSERT_TRUE(session.Prepare(bot, diagnostic));

  // Empty goals keep the authored seed without invoking the solver.
  auto emptySpec = Config();
  emptySpec.goals.clear();
  auto const seedLinks = session.GetOutputBotWorldFromLinks();
  ASSERT_TRUE(session.Step(_context, _loader, emptySpec, diagnostic)) << diagnostic;
  EXPECT_EQ(session.GetStatus(), "No Active Goals");
  EXPECT_EQ(session.GetOutputBotWorldFromLinks(), seedLinks);

  // Limited iterations resume from the warm-started configuration across ticks.
  auto limitedSpec = Config(0.8_r, 0.4_r);
  limitedSpec.createParams.solverParams.maxIter = 1;
  ASSERT_TRUE(session.Step(_context, _loader, limitedSpec, diagnostic)) << diagnostic;
  auto const firstPose = session.GetOutputBotJointPositions();
  auto const target = bot.worldFromRoot * IKGoalConstraintTransform(limitedSpec.goals[0]);
  real const firstErr =
      Norm(session.GetOutputBotWorldFromLinks()[kTip].GetTranslation() - target.GetTranslation());
  ASSERT_GT(firstErr, kTolerance);
  ASSERT_TRUE(session.Step(_context, _loader, limitedSpec, diagnostic)) << diagnostic;
  EXPECT_NE(session.GetOutputBotJointPositions(), firstPose);
  EXPECT_LT(
      Norm(session.GetOutputBotWorldFromLinks()[kTip].GetTranslation() - target.GetTranslation()),
      firstErr);

  // Converged live updates, disable holds pose, and Stop restores the seed.
  auto spec = Config();
  uint64_t solves = session.GetSolveCount();
  for (real const angle : {0.4_r, -0.2_r}) {
    SetIKGoalConstraintTransform(spec.goals[0], Expected({}, angle, 0.3_r)[kTip]);
    ASSERT_TRUE(session.Step(_context, _loader, spec, diagnostic)) << diagnostic;
    EXPECT_EQ(session.GetSolveCount(), ++solves);
    ExpectLinks(session.GetOutputBotWorldFromLinks(), Expected(bot.worldFromRoot, angle, 0.3_r));
  }
  auto const solved = session.GetOutputBotWorldFromLinks();
  spec.goals[0].enabled = false;
  ASSERT_TRUE(session.Step(_context, _loader, spec, diagnostic));
  EXPECT_EQ(session.GetStatus(), "No Active Goals");
  EXPECT_EQ(session.GetSolveCount(), solves);
  EXPECT_EQ(session.GetOutputBotWorldFromLinks(), solved);
  session.Stop();
  EXPECT_FALSE(session.HasSolver());
  ExpectLinks(session.GetOutputBotWorldFromLinks(), Expected(bot.worldFromRoot, 0.15_r, 0.1_r));
}

TEST_F(IKPreviewTest, Step_GoalAttachmentStiffnessAndRetargeting) {
  auto const bot = Robot();
  auto spec = Config();
  IKPreviewSession session;
  std::string diagnostic;
  ASSERT_TRUE(session.Prepare(bot, diagnostic));

  // Link-relative constraint frame updates attachment live.
  auto& goal = spec.goals[0];
  goal.linkFrameFromConstraintFrame =
      TransformRT{Quaternion::RotationX(0.4_r), Real3{0.1_r, 0.04_r, 0.05_r}};
  SetIKGoalConstraintTransform(
      goal, Expected({}, 0.4_r, 0.3_r)[kTip] * goal.linkFrameFromConstraintFrame);
  ASSERT_TRUE(session.Step(_context, _loader, spec, diagnostic)) << diagnostic;
  EXPECT_EQ(session.GetStatus(), "Goals Reached");
  ExpectLinks(session.GetOutputBotWorldFromLinks(), Expected(bot.worldFromRoot, 0.4_r, 0.3_r));

  // Zeroing stiffness clears constraints and retargeting switches link.
  spec = Config();
  spec.goals[0].positionStiffness = 0_r;
  ASSERT_TRUE(session.Step(_context, _loader, spec, diagnostic));
  EXPECT_NEAR(session.GetOutputBotJointPositions()[0], 0.4_r, kTolerance);
  spec.goals[0].rotationStiffness = 0_r;
  ASSERT_TRUE(session.Step(_context, _loader, spec, diagnostic));
  EXPECT_EQ(session.GetStatus(), "No Active Goals");
  spec.goals[0].rotationStiffness = 2000_r;
  spec.goals[0].outputBotLink = "b_arm";
  SetIKGoalConstraintTransform(spec.goals[0], Expected({}, -0.25_r, 0.1_r)[kArm]);
  ASSERT_TRUE(session.Step(_context, _loader, spec, diagnostic));
  EXPECT_NEAR(session.GetOutputBotJointPositions()[0], -0.25_r, kTolerance);

  // Conflicting goals compromise according to live stiffness weights.
  spec = Config(0.6_r);
  spec.goals[0].positionStiffness = 0_r;
  BotIKGoalConfig arm = spec.goals[0];
  arm.name = "arm";
  arm.outputBotLink = "b_arm";
  SetIKGoalConstraintTransform(arm, Expected({}, 0_r, 0.1_r)[kArm]);
  spec.goals.push_back(arm);
  ASSERT_TRUE(session.Step(_context, _loader, spec, diagnostic));
  real const compromise = session.GetOutputBotJointPositions()[0];
  EXPECT_GT(compromise, 0.2_r);
  EXPECT_LT(compromise, 0.4_r);
  spec.goals[0].rotationStiffness *= 4_r;
  ASSERT_TRUE(session.Step(_context, _loader, spec, diagnostic));
  EXPECT_GT(session.GetOutputBotJointPositions()[0], compromise + 0.1_r);
}

TEST_F(IKPreviewTest, Step_UnreachableAndInvalidGoalsPreserveDisplay) {
  IKPreviewSession session;
  std::string diagnostic;
  auto spec = Config();
  EXPECT_FALSE(session.CanSolve(spec, diagnostic));
  ASSERT_TRUE(session.Prepare(Robot(), diagnostic));

  // Unreachable target publishes finite best-effort output.
  auto unreachable = spec;
  unreachable.goals[0].baseOrInputLinkFrameFromConstraintFrame.SetTranslation(
      unreachable.goals[0].baseOrInputLinkFrameFromConstraintFrame.GetTranslation() +
      Real3{0_r, 0_r, 0.5_r});
  ASSERT_TRUE(session.Step(_context, _loader, unreachable, diagnostic)) << diagnostic;
  EXPECT_NE(session.GetStatus().find("Best Effort"), std::string::npos);
  for (auto const& link : session.GetOutputBotWorldFromLinks()) {
    EXPECT_TRUE(IsFinite(link));
  }

  // Missing link, duplicate goal, negative stiffness, or null context preserve prior display.
  ASSERT_TRUE(session.Step(_context, _loader, spec, diagnostic));
  auto const links = session.GetOutputBotWorldFromLinks();
  for (int fault = 0; fault < 3; ++fault) {
    auto bad = spec;
    if (fault == 0) {
      bad.goals[0].outputBotLink = "missing";
      bad.goals[0].enabled = false;
    } else if (fault == 1) {
      bad.goals.push_back(BotIKGoalConfig{bad.goals[0]});
    } else {
      bad.goals[0].rotationStiffness = -1_r;
    }
    EXPECT_FALSE(session.CanSolve(bad, diagnostic));
    EXPECT_FALSE(session.Step(_context, _loader, bad, diagnostic));
    EXPECT_EQ(session.GetOutputBotWorldFromLinks(), links);
  }
  EXPECT_FALSE(session.Step(nullptr, _loader, spec, diagnostic));
  EXPECT_EQ(session.GetOutputBotWorldFromLinks(), links);
}

TEST_F(IKPreviewTest, Step_FreeBaseCreationRebuildsAndLoaderFailureRecovery) {
  auto bot = Robot(ArticulatedJointType::Free);
  for (auto& link : bot.links) {
    link.shapeFile = "synthetic";
  }
  CountingLoader loader;
  auto spec = Config();
  spec.createParams.excludeCollisionShapes = false;
  spec.createParams.fixedBase = false;
  spec.goals[0].outputBotLink = "root";
  TransformRT const baseGoal{Quaternion::RotationX(0.3_r), Real3{0.3_r, -0.2_r, 0.1_r}};
  SetIKGoalConstraintTransform(spec.goals[0], baseGoal);

  int const initialShapes = _context->GetNumShapes();
  {
    IKPreviewSession session;
    std::string diagnostic;
    ASSERT_TRUE(session.Prepare(bot, diagnostic));

    // Loader failure leaves no solver and leaks no shapes.
    loader.fail = true;
    EXPECT_FALSE(session.Step(_context, loader, spec, diagnostic));
    EXPECT_FALSE(session.HasSolver());
    EXPECT_EQ(_context->GetNumShapes(), initialShapes);
    loader.fail = false;
    loader.loads = 0;

    // Free base tracks baseGoal while retaining authored anchor; numerical params stay warm.
    ASSERT_TRUE(session.Step(_context, loader, spec, diagnostic)) << diagnostic;
    EXPECT_EQ(loader.loads, isize(bot.links));
    EXPECT_TRUE(NearEqual(
        session.GetOutputBotWorldFromLinks()[0], bot.worldFromRoot * baseGoal, kTolerance));
    EXPECT_EQ(session.GetWorldFrameFromOutputBaseFrame(), bot.worldFromRoot);

    spec.createParams.solverParams.maxIter = 43;
    spec.goals[0].enabled = false;
    ASSERT_TRUE(session.Step(_context, loader, spec, diagnostic));
    EXPECT_EQ(loader.loads, isize(bot.links));

    // Changing fixedBase recreates solver and resets pose to authored seed.
    spec.createParams.fixedBase = true;
    spec.goals[0].enabled = true;
    ASSERT_TRUE(session.Step(_context, loader, spec, diagnostic));
    EXPECT_EQ(loader.loads, 2 * isize(bot.links));
    EXPECT_TRUE(NearEqual(session.GetOutputBotWorldFromLinks()[0], bot.worldFromRoot, kTolerance));
    spec.createParams.excludeCollisionShapes = true;
    ASSERT_TRUE(session.Step(_context, loader, spec, diagnostic));
    EXPECT_EQ(_context->GetNumShapes(), initialShapes);
  }
  EXPECT_EQ(_context->GetNumShapes(), initialShapes);
}

TEST(IKSkinMappingTest, ComposedNamesReorderBonesAndRejectInvalid) {
  auto bot = Robot();
  auto const links = Expected(bot.worldFromRoot, 0.3_r, 0.2_r);
  bot._skinBoneLinks = {"d_tip", "root", "b_arm"};
  DynamicArray<TransformRT> bones;
  std::string diagnostic;
  ASSERT_TRUE(MapIKSkinTransforms(bot, links, bones, diagnostic));
  EXPECT_EQ(bones, (DynamicArray<TransformRT>{links[kTip], links[0], links[kArm]}));

  auto const previous = bones;
  bot._skinBoneLinks[0] = "missing";
  EXPECT_FALSE(MapIKSkinTransforms(bot, links, bones, diagnostic));
  EXPECT_EQ(bones, previous);
  EXPECT_FALSE(MapIKSkinTransforms(bot, {}, bones, diagnostic));

  bot._skinBoneLinks.clear();
  ASSERT_TRUE(MapIKSkinTransforms(bot, links, bones, diagnostic));
  EXPECT_EQ(bones, links);
}

TEST_F(IKPreviewTest, OutputBotConfiguration_SeededFKScaleAndResetToDefault) {
  // Scaled bot matches BotIK::Create FK.
  auto scaled = Robot();
  scaled.scale = 2_r;
  IKPreviewSession scaledSession;
  std::string diagnostic;
  ASSERT_TRUE(scaledSession.Prepare(scaled, diagnostic)) << diagnostic;
  DynamicArray<real> const scaledPositions{0.4_r, -0.05_r};
  ASSERT_TRUE(scaledSession.SetOutputBotConfiguration(scaledPositions, diagnostic)) << diagnostic;
  auto seeded = scaled;
  seeded.defaultPose = scaledPositions;
  Error error;
  std::unique_ptr<BotIK, decltype(&BotIK::Destroy)> reference{
      BotIK::Create(_context, seeded, BotIKCreateParams{}, _loader, error), &BotIK::Destroy};
  ASSERT_TRUE(error.IsOK()) << error.GetDescription();
  ExpectLinks(scaledSession.GetOutputBotWorldFromLinks(), reference->GetWorldFromLinks());

  // Configured seed updates FK without mutating authored bot/skin, CanSolve is nonmutating, and
  // clearing restores bot.defaultPose.
  auto bot = Robot();
  bot.skin.emplace();
  bot.skin->shapeFile = "authored_skin";
  auto const authored = SReflect::ToJsonString(bot, false);
  IKPreviewSession session;
  DynamicArray<real> positions{-0.35_r, 0.25_r};
  EXPECT_FALSE(session.SetOutputBotConfiguration(positions, diagnostic));
  ASSERT_TRUE(session.Prepare(bot, diagnostic));

  auto spec = Config();
  spec.goals.clear();
  spec.outputBotConfiguration = positions;
  ASSERT_TRUE(session.CanSolve(spec, diagnostic));
  EXPECT_EQ(session.GetOutputBotJointPositions(), bot.defaultPose);
  ASSERT_TRUE(session.Step(_context, _loader, spec, diagnostic));
  ExpectLinks(session.GetOutputBotWorldFromLinks(), Expected(bot.worldFromRoot, -0.35_r, 0.25_r));
  EXPECT_EQ(SReflect::ToJsonString(session.GetOutputBot(), false), authored);

  ASSERT_TRUE(session.SetOutputBotConfiguration({}, diagnostic));
  EXPECT_EQ(session.GetOutputBotJointPositions(), bot.defaultPose);
}

TEST_F(IKPreviewTest, OutputBotConfiguration_InvalidOverflowAndRebindValidation) {
  auto bot = Robot();
  auto spec = Config();
  spec.outputBotConfiguration = {-0.3_r, 0.2_r};
  IKPreviewSession session;
  std::string diagnostic;
  ASSERT_TRUE(session.Prepare(bot, diagnostic));
  ASSERT_TRUE(session.Step(_context, _loader, spec, diagnostic));
  auto const solvedLinks = session.GetOutputBotWorldFromLinks();
  auto const solvedQ = session.GetOutputBotJointPositions();

  for (int fault = 0; fault < 3; ++fault) {
    auto bad = spec;
    if (fault == 0) {
      bad.outputBotConfiguration.pop_back();
    } else if (fault == 1) {
      bad.outputBotConfiguration.push_back(0_r);
    } else {
      bad.outputBotConfiguration[0] = std::numeric_limits<real>::quiet_NaN();
    }
    EXPECT_FALSE(session.SetOutputBotConfiguration(bad.outputBotConfiguration, diagnostic));
    EXPECT_FALSE(session.CanSolve(bad, diagnostic));
    EXPECT_FALSE(session.Step(_context, _loader, bad, diagnostic));
    EXPECT_EQ(session.GetOutputBotJointPositions(), solvedQ);
    EXPECT_EQ(session.GetOutputBotWorldFromLinks(), solvedLinks);
  }

  // Rebinding to fewer DOFs invalidates the old configured seed.
  bot.joints[3].type = ArticulatedJointType::Hard;
  RebuildBotData(bot, ExpectOK{});
  ASSERT_TRUE(session.Prepare(bot, diagnostic));
  EXPECT_FALSE(session.CanSolve(spec, diagnostic));
  EXPECT_FALSE(session.SetOutputBotConfiguration(spec.outputBotConfiguration, diagnostic));

  // Finite joint values that overflow world FK are rejected.
  auto farBot = Robot();
  real const large = std::numeric_limits<real>::max() * 0.75_r;
  farBot.worldFromRoot = TransformRT{Real3{large, 0_r, 0_r}};
  IKPreviewSession farSession;
  ASSERT_TRUE(farSession.Prepare(farBot, diagnostic));
  DynamicArray<real> const overflowQ{0_r, large};
  EXPECT_FALSE(farSession.SetOutputBotConfiguration(overflowQ, diagnostic));
  EXPECT_EQ(farSession.GetOutputBotJointPositions(), farBot.defaultPose);
}

TEST_F(IKPreviewTest, OutputBotConfiguration_StopContextRefreshAndBaseOptionsRestoreSeed) {
  auto const bot = Robot(ArticulatedJointType::Free);
  auto spec = Config();
  spec.outputBotConfiguration = {-0.25_r, 0.2_r};
  spec.createParams.fixedBase = false;
  spec.goals[0].outputBotLink = "root";
  TransformRT const offset{Quaternion::RotationX(0.3_r), Real3{0.3_r, -0.2_r, 0.1_r}};
  SetIKGoalConstraintTransform(spec.goals[0], offset);

  IKPreviewSession session;
  std::string diagnostic;
  ASSERT_TRUE(session.Prepare(bot, diagnostic));
  ASSERT_TRUE(session.Step(_context, _loader, spec, diagnostic)) << diagnostic;
  ExpectLinks(
      session.GetOutputBotWorldFromLinks(), Expected(bot.worldFromRoot * offset, -0.25_r, 0.2_r));

  // Stop and context recreation both restore the configured seed (not bot.defaultPose).
  session.Stop();
  EXPECT_EQ(session.GetOutputBotJointPositions(), spec.outputBotConfiguration);
  DestroyContext(_context);
  _context = CreateContext(0);
  ASSERT_NE(_context, nullptr);
  spec.goals[0].enabled = false;
  ASSERT_TRUE(session.Step(_context, _loader, spec, diagnostic)) << diagnostic;
  EXPECT_EQ(session.GetOutputBotJointPositions(), spec.outputBotConfiguration);
  ExpectLinks(session.GetOutputBotWorldFromLinks(), Expected(bot.worldFromRoot, -0.25_r, 0.2_r));
}

TEST_F(IKPreviewTest, Couplings_ReachableSignedRatioAndRebuildOnChanges) {
  auto bot = CoupledRobot();
  for (auto& link : bot.links) {
    link.shapeFile = "synthetic";
  }
  for (real const ratio : {0.5_r, -0.5_r}) {
    SCOPED_TRACE(ratio);
    auto spec = Config(0.6_r);
    spec.goals[0].positionStiffness = 0_r;
    spec.createParams.solverParams.maxIter = 200;
    spec.jointCouplings = {Coupling(ratio)};
    IKPreviewSession session;
    std::string diagnostic;
    ASSERT_TRUE(session.Prepare(bot, diagnostic));
    ASSERT_TRUE(session.Step(_context, _loader, spec, diagnostic)) << diagnostic;
    auto const q = session.GetOutputBotJointPositions();
    EXPECT_NEAR(q[0], 0.6_r / (1_r + ratio), 2_r * kTolerance);
    EXPECT_NEAR(q[1], ratio * q[0], 2_r * kTolerance);
  }

  // Coupling definition changes recreate the solver; numerical solver params stay warm.
  CountingLoader loader;
  auto spec = Config(0.6_r);
  spec.goals[0].positionStiffness = 0_r;
  spec.createParams.excludeCollisionShapes = false;
  spec.jointCouplings = {Coupling()};
  IKPreviewSession session;
  std::string diagnostic;
  ASSERT_TRUE(session.Prepare(bot, diagnostic));
  ASSERT_TRUE(session.Step(_context, loader, spec, diagnostic)) << diagnostic;
  EXPECT_EQ(loader.loads, isize(bot.links));
  spec.goals[0].enabled = false;
  spec.createParams.solverParams.maxIter = 1;
  ASSERT_TRUE(session.Step(_context, loader, spec, diagnostic)) << diagnostic;
  EXPECT_EQ(loader.loads, isize(bot.links));
  spec.jointCouplings[0].ratio = -0.5_r;
  ASSERT_TRUE(session.Step(_context, loader, spec, diagnostic)) << diagnostic;
  EXPECT_EQ(loader.loads, 2 * isize(bot.links));
  spec.jointCouplings.clear();
  ASSERT_TRUE(session.Step(_context, loader, spec, diagnostic)) << diagnostic;
  EXPECT_EQ(loader.loads, 3 * isize(bot.links));
}

TEST_F(IKPreviewTest, Couplings_ValidationInactiveFallbackAndInputBotOverride) {
  auto const bot = CoupledRobot();
  auto spec = Config(0.3_r);
  spec.goals[0].positionStiffness = 0_r;
  spec.jointCouplings = {Coupling()};
  IKPreviewSession session;
  std::string diagnostic;
  ASSERT_TRUE(session.Prepare(bot, diagnostic));
  ASSERT_TRUE(session.Step(_context, _loader, spec, diagnostic)) << diagnostic;
  auto const savedQ = session.GetOutputBotJointPositions();

  // Missing joint, zero ratio, and duplicate reversed pair all preserve solver state.
  for (int fault = 0; fault < 3; ++fault) {
    auto bad = spec;
    if (fault == 0) {
      bad.jointCouplings[0].jointA = "missing";
    } else if (fault == 1) {
      bad.jointCouplings[0].ratio = 0_r;
    } else {
      bad.jointCouplings.push_back(Coupling());
      std::swap(bad.jointCouplings[1].jointA, bad.jointCouplings[1].jointB);
    }
    EXPECT_FALSE(session.CanSolve(bad, diagnostic));
    EXPECT_FALSE(session.Step(_context, _loader, bad, diagnostic));
    EXPECT_EQ(session.GetOutputBotJointPositions(), savedQ);
  }

  // Disabled stale coupling with no goals keeps baseline idle mode.
  auto idle = spec;
  idle.goals.clear();
  idle.jointCouplings[0].jointA = "missing_a";
  idle.jointCouplings[0].enabled = false;
  ASSERT_TRUE(session.Step(_context, _loader, idle, diagnostic)) << diagnostic;
  EXPECT_EQ(session.GetStatus(), "No Active Goals");

  // Output couplings work with a mixed-joint input bot and transient borrowed pose override.
  auto const inputBot = Robot();
  spec.inputBot = "reference.superdex_bot";
  spec.inputBotConfiguration = {0.3_r, 0.2_r};
  spec.goals[0].inputBotLink = "d_tip";
  SetIKGoalConstraintTransform(spec.goals[0], TransformRT{});
  ASSERT_TRUE(session.SetInputBot(&inputBot, diagnostic));
  ASSERT_TRUE(session.Step(_context, _loader, spec, diagnostic)) << diagnostic;
  EXPECT_NEAR(session.GetOutputBotJointPositions()[0], 0.2_r, 2_r * kTolerance);
  DynamicArray<real> overrideQ{0.6_r, 0.4_r};
  IKInputBotPose const pose{overrideQ, bot.worldFromRoot};
  ASSERT_TRUE(session.Step(_context, _loader, spec, diagnostic, &pose)) << diagnostic;
  EXPECT_NEAR(session.GetOutputBotJointPositions()[0], 0.4_r, 2_r * kTolerance);
}

TEST_F(IKPreviewTest, InputBot_PlacementUniformScaleAndDifferentDofOverrides) {
  auto const bot = Robot();
  auto inputBot = Robot(ArticulatedJointType::Free);
  inputBot.joints[kTip].type = ArticulatedJointType::Revolute;
  inputBot.defaultPose.push_back(0.2_r);
  RebuildBotData(inputBot, ExpectOK{});

  auto spec = Config();
  spec.inputBot = "reference.superdex_bot";
  spec.inputBotConfiguration = {0.35_r, 0.2_r, 0_r};
  spec.goals[0].inputBotLink = "d_tip";
  spec.goals[0].baseOrInputLinkFrameFromConstraintFrame =
      TransformRT{Quaternion::RotationX(0.2_r), Real3{0.1_r, 0_r, 0_r}};
  spec.goals[0].linkFrameFromConstraintFrame =
      spec.goals[0].baseOrInputLinkFrameFromConstraintFrame;

  IKPreviewSession session;
  std::string diagnostic;
  ASSERT_TRUE(session.Prepare(bot, diagnostic));
  EXPECT_FALSE(session.CanSolve(spec, diagnostic));
  ASSERT_TRUE(session.SetInputBot(&inputBot, diagnostic));

  for (real const scale : {0.5_r, 2_r}) {
    spec.inputBotScale = scale;
    spec.outputBaseFrameFromInputBaseFrame = TransformRT{Real3{0.3_r * (1_r - scale), 0_r, 0_r}};
    ASSERT_TRUE(session.Step(_context, _loader, spec, diagnostic)) << diagnostic;
    ExpectLinks(
        session.GetOutputBotWorldFromLinks(), Expected(bot.worldFromRoot, 0.35_r, scale - 0.8_r));
  }

  // Transient override with different input-bot DOF count drives preview without mutating bots.
  spec.inputBotScale = 1_r;
  spec.outputBaseFrameFromInputBaseFrame = {};
  spec.goals[0].outputBotLink = "b_arm";
  spec.goals[0].inputBotLink = "b_arm";
  spec.goals[0].linkFrameFromConstraintFrame = {};
  SetIKGoalConstraintTransform(spec.goals[0], TransformRT{});
  DynamicArray<real> const overrideQ{-0.2_r, 0.8_r, -0.5_r};
  IKInputBotPose const pose{overrideQ, bot.worldFromRoot};
  ASSERT_TRUE(session.Step(_context, _loader, spec, diagnostic, &pose)) << diagnostic;
  EXPECT_EQ(isize(session.GetOutputBotJointPositions()), bot._numDofs);
  EXPECT_NEAR(session.GetOutputBotJointPositions()[0], -0.2_r, kTolerance);
}

TEST_F(IKPreviewTest, InputBotOverride_FloatingRootAndInvalidInputs) {
  auto const bot = Robot(ArticulatedJointType::Free);
  auto inputBot = Robot(ArticulatedJointType::Free);
  inputBot.scale = 2_r;
  auto spec = Config();
  spec.createParams.fixedBase = false;
  spec.outputBotConfiguration = {-0.25_r, 0.2_r};
  spec.inputBot = "reference.superdex_bot";
  spec.inputBotScale = 3_r;
  spec.goals[0].outputBotLink = "root";
  spec.goals[0].inputBotLink = "root";
  SetIKGoalConstraintTransform(spec.goals[0], TransformRT{});

  IKPreviewSession session;
  std::string diagnostic;
  ASSERT_TRUE(session.Prepare(bot, diagnostic));
  ASSERT_TRUE(session.SetInputBot(&inputBot, diagnostic));
  DynamicArray<real> const q{0.8_r, 0.4_r};
  TransformRT const movedRoot = bot.worldFromRoot * TransformRT{Real3{0.2_r, 0_r, 0_r}};
  IKInputBotPose const valid{q, movedRoot};
  ASSERT_TRUE(session.Step(_context, _loader, spec, diagnostic, &valid)) << diagnostic;
  EXPECT_TRUE(NearEqual(session.GetOutputBotWorldFromLinks()[0], movedRoot, kTolerance));
  EXPECT_EQ(session.GetWorldFrameFromOutputBaseFrame(), bot.worldFromRoot);

  // Invalid override inputs preserve solved display.
  auto const display = session.GetOutputBotWorldFromLinks();
  DynamicArray<real> const wrongSize{0.8_r};
  IKInputBotPose const badSize{wrongSize, movedRoot};
  EXPECT_FALSE(session.Step(_context, _loader, spec, diagnostic, &badSize));
  TransformRT nanRoot = movedRoot;
  nanRoot.SetTranslation(Real3{std::numeric_limits<real>::quiet_NaN(), 0_r, 0_r});
  IKInputBotPose const badRoot{q, nanRoot};
  EXPECT_FALSE(session.Step(_context, _loader, spec, diagnostic, &badRoot));
  EXPECT_EQ(session.GetOutputBotWorldFromLinks(), display);
}

TEST_F(IKPreviewTest, InputPoseSnapshot_CapturesRelativeRootPreservesSolverAndRoundTrips) {
  auto const outputBot = Robot(ArticulatedJointType::Free);
  auto inputBot = Robot(ArticulatedJointType::Free);
  inputBot.scale = 2_r;
  auto config = SnapshotConfig();
  config.createParams.fixedBase = false;
  config.goals[0].outputBotLink = "root";
  config.goals[0].inputBotLink = "root";
  config.goals[0].linkFrameFromConstraintFrame = {};
  config.goals[0].baseOrInputLinkFrameFromConstraintFrame = {};
  auto const original = SerializeStudioIKConfig(config);

  TransformRT const relative{Quaternion::RotationZ(0.4_r), Real3{0.3_r, 0.4_r, 0.5_r}};
  IKInputPoseSnapshot displayed{{0.45_r, 0.25_r}, outputBot.worldFromRoot * relative};
  IKInputBotPose const borrowed{
      displayed.inputBotConfiguration, displayed.worldFrameFromInputBaseFrame};

  IKPreviewSession session;
  std::string diagnostic;
  ASSERT_TRUE(session.Prepare(outputBot, diagnostic));
  ASSERT_TRUE(session.SetInputBot(&inputBot, diagnostic));
  ASSERT_TRUE(session.Step(_context, _loader, config, diagnostic, &borrowed)) << diagnostic;
  auto const solvedLinks = session.GetOutputBotWorldFromLinks();

  BotIKConfig candidate;
  ASSERT_TRUE(BuildIKInputPoseSnapshot(
      config,
      session.GetInputBot(),
      displayed,
      session.GetWorldFrameFromOutputBaseFrame(),
      candidate,
      diagnostic))
      << diagnostic;
  EXPECT_EQ(candidate.inputBotConfiguration, displayed.inputBotConfiguration);
  EXPECT_TRUE(NearEqual(candidate.outputBaseFrameFromInputBaseFrame, relative, 1e-5_r));
  EXPECT_EQ(candidate.inputBotScale, 3_r);
  EXPECT_EQ(session.GetOutputBotWorldFromLinks(), solvedLinks);

  // Round-trips cleanly without recording state and only changes the two pose fields.
  auto const serialized = SerializeStudioIKConfig(candidate);
  EXPECT_EQ(serialized.find("Recording"), std::string::npos);
  BotIKConfig restored;
  ASSERT_TRUE(ParseIKConfig(serialized, restored, diagnostic)) << diagnostic;
  EXPECT_EQ(SerializeStudioIKConfig(restored), serialized);
  candidate.inputBotConfiguration = config.inputBotConfiguration;
  candidate.outputBaseFrameFromInputBaseFrame = config.outputBaseFrameFromInputBaseFrame;
  EXPECT_EQ(SerializeStudioIKConfig(candidate), original);
}

TEST(IKInputPoseSnapshotTest, RejectsInvalidPoseMetadataAndOverflow) {
  auto const inputBot = Robot();
  auto const config = SnapshotConfig();
  auto const anchor = Robot().worldFromRoot;
  auto const sentinel = SerializeStudioIKConfig(Config(-0.6_r, 0.1_r));

  for (int fault = 0; fault < 6; ++fault) {
    SCOPED_TRACE(fault);
    auto badConfig = config;
    auto badBot = inputBot;
    IKInputPoseSnapshot displayed{{0.45_r, 0.25_r}, anchor};
    auto const* model = &badBot;
    if (fault == 0) {
      displayed.inputBotConfiguration.clear();
    } else if (fault == 1) {
      displayed.worldFrameFromInputBaseFrame.SetRotation(Quaternion{0_r, 0_r, 0_r, 2_r});
    } else if (fault == 2) {
      badConfig.inputBotScale = 0_r;
    } else if (fault == 3) {
      model = nullptr;
    } else if (fault == 4) {
      badBot.links[kTip]._index = 99;
    } else {
      badBot.scale = 10_r;
      displayed.inputBotConfiguration = {0_r, std::numeric_limits<real>::max() * 0.75_r};
    }
    auto candidate = Config(-0.6_r, 0.1_r);
    std::string diagnostic;
    EXPECT_FALSE(
        BuildIKInputPoseSnapshot(badConfig, model, displayed, anchor, candidate, diagnostic));
    EXPECT_FALSE(diagnostic.empty());
    EXPECT_EQ(SerializeStudioIKConfig(candidate), sentinel);
  }
}

} // namespace
