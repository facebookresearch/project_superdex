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

#include "robot_control.h"
#include "robot_setup.h"
#include "superdex_assets.h"

#include <superdex_lab/controllers/lab_joint_pd.h>
#include <superdex_robotics/control_lowering.h>
#include <superdex_robotics/scene/bot_scene.h>
#include <superdex_robotics/superdex_robotics.h>
#include <superdex_robotics/utils/file_utils.h>

#include <mochi_core/utils/defer.h>
#include <mochi_core/utils/error.h>
#include <mochi_physics/mochi_physics.h>

#include <gtest/gtest.h>
#include <mochi_core/test/mochi_test_helpers.h>
#include <mochi_core/utils/file_utils.h>
#include <superdex/control/ik_reference.h>
#include <superdex/control/robot_description.h>
#include <superdex/control/robot_model.h>

#include <array>
#include <cstddef>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <optional>
#include <random>
#include <string>
#include <system_error>
#include <thread>
#include <vector>

namespace superdex::lab {
namespace {

void SetEnv(char const* name, std::optional<std::string> const& value) {
#ifdef _WIN32
  _putenv_s(name, value ? value->c_str() : "");
#else
  if (value) {
    setenv(name, value->c_str(), 1);
  } else {
    unsetenv(name);
  }
#endif
}

std::string Bytes(std::filesystem::path const& path) {
  std::ifstream in{path, std::ios::binary};
  return {std::istreambuf_iterator<char>{in}, {}};
}

/* The public FR3's nominal model, cached under a fresh SUPERDEX_LAB_CACHE. */
class ControllerModelCacheTest : public ::testing::Test {
 protected:
  void SetUp() override {
    std::error_code noTemporary;
    _cache = std::filesystem::temp_directory_path(noTemporary) /
        ("superdex_lab_model_cache_" + std::to_string(std::random_device{}()));
    ASSERT_FALSE(noTemporary) << noTemporary.message();
    if (char const* const value = std::getenv("SUPERDEX_LAB_CACHE")) {
      _saved = value;
    }
    SetEnv("SUPERDEX_LAB_CACHE", _cache.string());
    mochi::Error error;
    std::filesystem::path const bot =
        test::SuperdexAssets(error) / "bots" / "arms" / "fr3_v2" / "fr3_v2.superdex_bot";
    ASSERT_TRUE(error.IsOK()) << error.GetDescription();
    superdex::Error status;
    _prefab = robotics::LoadBotPrefabFromFile(bot.string(), status);
    ASSERT_TRUE(status.IsOK()) << status.GetDescription();
    _urdf = BoundedUrdf(std::string{robotics::SaveToUrdfString(_prefab, status).c_str()});
    ASSERT_TRUE(status.IsOK()) << status.GetDescription();
  }

  void TearDown() override {
    SetEnv("SUPERDEX_LAB_CACHE", _saved);
    std::error_code ignored;
    std::filesystem::remove_all(_cache, ignored);
  }

  std::optional<std::string> _saved;
  std::filesystem::path _cache;
  robotics::BotPrefab _prefab;
  std::string _urdf;
};

// The file holds the exported URDF byte for byte, so the next env finds it written and leaves it
// alone (a Windows text-mode file, CRLF, would be rewritten by every env).
TEST_F(ControllerModelCacheTest, TheFileHoldsTheExportedBytes) {
  std::string error;
  std::string const path = NominalModelPath(_prefab, error);
  ASSERT_FALSE(path.empty()) << error;
  EXPECT_EQ(Bytes(path), _urdf);
  auto const written = std::filesystem::last_write_time(path);
  EXPECT_EQ(NominalModelPath(_prefab, error), path) << error;
  EXPECT_EQ(std::filesystem::last_write_time(path), written);
}

// A file with other bytes under the model's name (cut short, or an older build's) is refused, not
// trusted, and stays as it was.
TEST_F(ControllerModelCacheTest, AFileWithOtherBytesIsRefused) {
  std::string error;
  std::string const path = NominalModelPath(_prefab, error);
  ASSERT_FALSE(path.empty()) << error;
  std::string const cut = _urdf.substr(0, _urdf.size() / 2);
  {
    std::ofstream out{path, std::ios::binary | std::ios::trunc};
    out << cut;
  }
  EXPECT_TRUE(NominalModelPath(_prefab, error).empty());
  EXPECT_NE(error.find(path), std::string::npos) << error;
  EXPECT_EQ(Bytes(path), cut);
}

// Envs built on many threads at once all read the one complete file.
TEST_F(ControllerModelCacheTest, EnvsBuiltAtOnceReadOneCompleteFile) {
  constexpr int kThreads = 16;
  std::vector<int> bad(kThreads, 0);
  std::vector<std::thread> threads;
  threads.reserve(kThreads);
  for (int t = 0; t < kThreads; ++t) {
    threads.emplace_back([&, t] {
      for (int i = 0; i < 20; ++i) {
        std::string error;
        std::string const path = NominalModelPath(_prefab, error);
        bad[t] += path.empty() || Bytes(path) != _urdf ? 1 : 0;
      }
    });
  }
  for (std::thread& thread : threads) {
    thread.join();
  }
  EXPECT_EQ(bad, std::vector<int>(kThreads, 0));
}

/* Clears the variables ControllerModelCache reads for a test, and puts them back after it. */
class ControllerModelCacheRootTest : public ::testing::Test {
 protected:
  void SetUp() override {
    for (char const* name : kVariables) {
      char const* const value = std::getenv(name);
      _saved.push_back(value != nullptr ? std::optional<std::string>{value} : std::nullopt);
      SetEnv(name, std::nullopt);
    }
  }

  void TearDown() override {
    for (std::size_t i = 0; i < _saved.size(); ++i) {
      SetEnv(kVariables[i], _saved[i]);
    }
  }

  static constexpr std::array<char const*, 4> kVariables{
      "SUPERDEX_LAB_CACHE",
      "LOCALAPPDATA",
      "XDG_CACHE_HOME",
      "HOME"};
  std::vector<std::optional<std::string>> _saved;
};

TEST_F(ControllerModelCacheRootTest, SuperdexLabCacheComesFirst) {
  SetEnv("SUPERDEX_LAB_CACHE", "/given/cache");
  SetEnv("LOCALAPPDATA", "/local");
  SetEnv("XDG_CACHE_HOME", "/xdg");
  SetEnv("HOME", "/home/user");
  EXPECT_EQ(std::filesystem::path{ControllerModelCache()}, std::filesystem::path{"/given/cache"});
}

// Without it, the platform's cache directory holds the models.
TEST_F(ControllerModelCacheRootTest, TheDefaultIsThePlatformCacheDirectory) {
  SetEnv("LOCALAPPDATA", "/local");
  SetEnv("XDG_CACHE_HOME", "/xdg");
  SetEnv("HOME", "/home/user");
#if defined(_WIN32)
  std::filesystem::path const expected = std::filesystem::path{"/local"} / "superdex_lab";
#elif defined(__APPLE__)
  std::filesystem::path const expected =
      std::filesystem::path{"/home/user"} / "Library" / "Caches" / "superdex_lab";
#else
  std::filesystem::path const expected = std::filesystem::path{"/xdg"} / "superdex_lab";
#endif
  EXPECT_EQ(std::filesystem::path{ControllerModelCache()}, expected);
}

#if !defined(_WIN32) && !defined(__APPLE__)
TEST_F(ControllerModelCacheRootTest, WithoutXdgCacheHomeItIsUnderDotCache) {
  SetEnv("HOME", "/home/user");
  EXPECT_EQ(
      std::filesystem::path{ControllerModelCache()},
      std::filesystem::path{"/home/user"} / ".cache" / "superdex_lab");
}

// The XDG spec has a relative XDG_CACHE_HOME ignored.
TEST_F(ControllerModelCacheRootTest, ARelativeXdgCacheHomeIsIgnored) {
  SetEnv("XDG_CACHE_HOME", "relative/cache");
  SetEnv("HOME", "/home/user");
  EXPECT_EQ(
      std::filesystem::path{ControllerModelCache()},
      std::filesystem::path{"/home/user"} / ".cache" / "superdex_lab");
}
#endif

TEST_F(ControllerModelCacheRootTest, WithNothingSetItIsInTheTemporaryDirectory) {
  EXPECT_EQ(
      std::filesystem::path{ControllerModelCache()},
      std::filesystem::temp_directory_path() / "superdex_lab");
}

TEST(SharedModelSpecSyncTest, CreateArmIkPreservesUserAuthoredCouplingsOverSharedModel) {
  auto tmp = mochi::CreateTempDirectory("create_arm_ik_user_couplings", mochi::test::ExpectOK{});
  auto const specPath = tmp.Path() / "ik_jsc.json";
  mochi::WriteFile(
      specPath,
      R"({
        "description": "2-dof test arm",
        "armature": [0.1, 0.1],
        "effort_limits": [10.0, 10.0],
        "velocity_limits": [2.0, 2.0],
        "effort_limit_scale": 1.0,
        "hold_stiffness": 100.0,
        "hold_damping": 20.0,
        "jsc": {
          "feedback_law": "inverse_dynamics",
          "kp": 400.0,
          "kd": 40.0,
          "velocity_feed_forward": true,
          "acceleration_feed_forward": true,
          "setpoint_mode": false,
          "filter": {"max_velocity": 1, "max_acceleration": 2, "max_jerk": 10},
          "ik": {
            "solve_rate": 200,
            "velocity_hold": "first_order",
            "damping": 0.001,
            "gain": 30.0,
            "position_weight": [1, 1, 1],
            "orientation_weight": [0.1, 0.1, 0.1],
            "joint_limits": {
              "mode": "damper",
              "margin": 0.05,
              "influence": 0.1,
              "stop_distance": 0.0025
            },
            "reference_velocity_cutoff": 10.0
          }
        }
      })",
      mochi::test::ExpectOK{});

  control::RobotDescription desc{.name = "arm2", .rootLink = "base"};
  for (char const* n : {"base", "l1", "l2"}) {
    desc.links.push_back({n, 1.0, {0, 0, 0.05}, Eigen::Matrix3d::Identity() * 0.01});
  }
  auto makeRev = [](std::string name, std::string parent, std::string child) {
    control::JointDescription j;
    j.name = std::move(name);
    j.parentLink = std::move(parent);
    j.childLink = std::move(child);
    j.kind = control::JointKind::Revolute;
    j.parentFromJoint = {Eigen::Matrix3d::Identity(), Eigen::Vector3d{0, 0, 0.25}};
    j.axis = Eigen::Vector3d::UnitZ();
    j.posLower = -2.0;
    j.posUpper = 2.0;
    j.velocityLimit = 2.0;
    j.effortLimit = 10.0;
    return j;
  };
  desc.joints = {makeRev("j1", "base", "l1"), makeRev("j2", "l1", "l2")};
  control::RobotModelConfig modelCfg;
  modelCfg.description = std::move(desc);
  modelCfg.controlledJoints = {"j1", "j2"};
  modelCfg.armature = Eigen::VectorXd::Constant(2, 0.1);
  control::JointCoupling modelCoupling;
  modelCoupling.first = 0;
  modelCoupling.second = 1;
  modelCoupling.intercept = 9.75;
  modelCoupling.slope = 1.5;
  modelCoupling.margin = 0.05;
  modelCoupling.influence = 0.1;
  modelCoupling.maxApproachSpeed = 1.0;
  modelCfg.couplings.push_back(modelCoupling);

  std::string err;
  auto sharedModel = control::RobotModel::Create(modelCfg, err);
  ASSERT_NE(sharedModel, nullptr) << err;
  ASSERT_EQ(sharedModel->Couplings().size(), 1u);

  RobotRoles roles;
  roles.name = "arm2";
  roles.baseLink = "base";
  roles.toolLink = "l2";
  roles.armJoints = {"j1", "j2"};
  roles.armControllers["ik_jsc"] = specPath.generic_string();

  robotics::BotPrefab prefab;
  ArmIk out;
  std::string const userOverrides =
      R"({"jsc":{"ik":{"joint_limits":{"couplings":[{"first":0,"second":1,"intercept":0.25,"slope":1.0,"margin":0.05,"influence":0.1,"max_approach_speed":1.0}]}}}})";
  ASSERT_TRUE(CreateArmIk(roles, prefab, userOverrides, /*physicsHz=*/200, out, err, sharedModel))
      << err;
  ASSERT_NE(out.ik, nullptr);
  auto const& couplings = out.ik->Config().ik.jointLimits.couplings;
  ASSERT_EQ(couplings.size(), 1u);
  EXPECT_DOUBLE_EQ(couplings[0].intercept, 0.25);
  EXPECT_DOUBLE_EQ(couplings[0].slope, 1.0);
}

// Regression: ApplyFirmwareGravity must not early-return when active firmware DOFs have zero
// measurement offset but a passive DOF (driven by another controller) has a non-zero offset.
TEST_F(ControllerModelCacheTest, ApplyFirmwareGravityIncludesPassiveJointMeasurementOffsets) {
  using mochi::test::ExpectOK;
  auto const tmp = mochi::CreateTempDirectory("fw_grav_passive_offset", ExpectOK{});
  std::filesystem::path const& root = tmp.Path();
  mochi::WriteFile(root / robotics::kRootMarkerFile, std::string_view{}, ExpectOK{});
  mochi::WriteFile(
      root / "empty.mochi_scene", std::string(R"({"actors":{},"scene":{}})"), ExpectOK{});

  // 2-link planar arm under -Z gravity, both joints rotating around Y so j2's angle changes
  // j1's gravitational torque via heavy link l2 (mass 5 kg at +0.5 m along X).
  std::filesystem::path const botPath = root / "arm2.superdex_bot";
  mochi::WriteFile(
      botPath,
      std::string(R"({
        "name": "arm2",
        "joints": [
          {"name": "world", "type": "Hard"},
          {"name": "j1", "type": "Revolute", "axis": [0, 1, 0], "minLimit": [-3, -3, -3], "maxLimit": [3, 3, 3], "effortLimit": 200.0},
          {"name": "j2", "type": "Revolute", "axis": [0, 1, 0], "minLimit": [-3, -3, -3], "maxLimit": [3, 3, 3], "effortLimit": 200.0}
        ],
        "links": [
          {"name": "base", "parentLink": -1, "mass": 1.0, "centerOfMass": [0, 0, 0], "momentOfInertia": [0.01, 0, 0, 0.01, 0, 0.01], "hasGravity": false},
          {"name": "l1", "parentLink": 0, "mass": 1.0, "centerOfMass": [0.25, 0, 0], "momentOfInertia": [0.01, 0, 0, 0.01, 0, 0.01], "hasGravity": false},
          {"name": "l2", "parentLink": 1, "mass": 5.0, "centerOfMass": [0.5, 0, 0], "momentOfInertia": [0.05, 0, 0, 0.05, 0, 0.05], "hasGravity": false}
        ]
      })"),
      ExpectOK{});

  // Two zero-gain LAB_JOINT_PD controllers: pd_j1 drives j1 (0 offset), pd_j2 drives j2
  // (passive in firmware gravity model, given a 0.5 rad measurement offset).
  std::filesystem::path const scenePath = root / "station.superdex_scene";
  mochi::WriteFile(
      scenePath,
      std::string(R"({
        "metadata": {"name": "station"},
        "scene": {"baseScene": "./empty.mochi_scene"},
        "bots": [{
          "name": "arm2",
          "path": "./arm2.superdex_bot",
          "controllers": [
            {"name": "pd_j1", "type": "LAB_JOINT_PD", "initArgs": "{\"joints\":[\"j1\"]}", "params": "{\"Kp\":[0.0,0.0],\"Kd\":[0.0,0.0],\"saturation\":[-1.0,-1.0],\"deadband\":[0.0,0.0]}"},
            {"name": "pd_j2", "type": "LAB_JOINT_PD", "initArgs": "{\"joints\":[\"j2\"]}", "params": "{\"Kp\":[0.0,0.0],\"Kd\":[0.0,0.0],\"saturation\":[-1.0,-1.0],\"deadband\":[0.0,0.0]}"}
          ]
        }]
      })"),
      ExpectOK{});

  mochi::Context* ctx = mochi::CreateContext(1);
  ASSERT_NE(ctx, nullptr);
  MOCHI_DEFER(mochi::DestroyContext(ctx));
  robotics::RoboticsContext* botsCtx = robotics::CreateRoboticsContext();
  ASSERT_NE(botsCtx, nullptr);
  MOCHI_DEFER(robotics::DestroyRoboticsContext(botsCtx));
  botsCtx->RegisterController<LabJointPd>();

  robotics::BotScenePrefab const scenePrefab =
      robotics::ComposeBotScenePrefab(scenePath.generic_string(), nullptr, ExpectOK{});
  robotics::BotScene botScene =
      robotics::LoadBotScene(scenePath.generic_string(), ctx, botsCtx, ExpectOK{});
  botScene.GetScene()->SetGravity({0_r, 0_r, -9.81_r});

  std::string err;
  auto controllers = RobotControllers::Bind(botScene, *botsCtx, scenePrefab, "arm2", err);
  ASSERT_NE(controllers, nullptr) << err;

  robotics::BotPrefab const botPrefab =
      robotics::LoadBotPrefabFromFile(botPath.generic_string(), ExpectOK{});
  control::RobotDescription const desc = robotics::DescribeForControl(botPrefab, ExpectOK{});
  control::RobotModelConfig modelCfg;
  modelCfg.description = desc;
  modelCfg.controlledJoints = {"j1"};
  modelCfg.passiveJoints = {"j2"};
  modelCfg.gravityCompensation = control::GravityCompensation::Full;
  auto sharedModel = control::RobotModel::Create(modelCfg, err);
  ASSERT_NE(sharedModel, nullptr) << err;
  ASSERT_TRUE(controllers->SetFirmwareGravity(sharedModel, {"j1"}, err)) << err;

  // Apply non-zero measurement offset ONLY on passive joint j2 (DOF 1), leaving j1 (DOF 0) at 0.
  int const pd2Idx = controllers->Find("pd_j2");
  ASSERT_GE(pd2Idx, 0);
  auto* pd2 = dynamic_cast<LabJointPd*>(controllers->Controllers()[pd2Idx].controller);
  ASSERT_NE(pd2, nullptr);
  std::array<int, 1> const passiveDofs = {controllers->Controllers()[pd2Idx].dofs[0]};
  std::array<mochi::real, 1> const passiveOffsets = {0.5_r};
  pd2->SetMeasurementOffsets(
      mochi::MakeConstSpan(passiveDofs), mochi::MakeConstSpan(passiveOffsets), ExpectOK{});
  EXPECT_EQ(controllers->MeasurementOffset(controllers->Controllers()[0].dofs[0]), 0_r);
  EXPECT_NEAR(controllers->MeasurementOffset(passiveDofs[0]), 0.5_r, 1e-6_r);

  // Step with zero PD targets/gains and zero plant gravity: j1 can ONLY accelerate if
  // ApplyFirmwareGravity runs and computes g_nom(0, 0.5) - g_live(0, 0) != 0.
  EXPECT_EQ(sharedModel->PassiveCount(), 1u);
  {
    control::ModelWorkspace ws(sharedModel);
    ws.SetGravity(Eigen::Vector3d{0.0, 0.0, -9.81});
    control::RobotState st;
    st.q.setZero(1);
    st.dq.setZero(1);
    st.qPassive.setZero(1);
    st.dqPassive.setZero(1);
    ASSERT_EQ(ws.Update(st), control::Status::Ok);
    double const g0 = ws.Gravity()[0];
    st.qPassive[0] = 0.5;
    ASSERT_EQ(ws.Update(st), control::Status::Ok);
    double const g1 = ws.Gravity()[0];
    EXPECT_GT(std::abs(g1 - g0), 1.0) << "g0=" << g0 << " g1=" << g1;
  }
  std::vector<std::vector<mochi::real>> const inputs = {{0_r}, {0_r}};
  for (int step = 0; step < 5; ++step) {
    controllers->Step(mochi::MakeConstSpan(inputs), 0.005, ExpectOK{});
    botScene.GetScene()->Step(0.005);
  }

  std::array<mochi::real, 2> pose = {0_r, 0_r};
  controllers->Robot()->GetArticulatedPose(mochi::MakeSpan(pose), ExpectOK{});
  EXPECT_GT(std::abs(pose[0]), 1e-5_r)
      << "ApplyFirmwareGravity skipped passive-joint measurement offset";
}

TEST_F(ControllerModelCacheTest, SharedModelReplacesRegistrySpecPatchAndRefusesMalformedJson) {
  using mochi::test::ExpectOK;
  auto const tmp = mochi::CreateTempDirectory("joint_qp_sync_precedence", ExpectOK{});
  std::filesystem::path const& root = tmp.Path();

  // 1-DOF arm bot with known effortLimit=40.0 and velocityLimit=3.0.
  std::filesystem::path const botPath = root / "arm1.superdex_bot";
  mochi::WriteFile(
      botPath,
      std::string(R"({
        "name": "arm1",
        "joints": [
          {"name": "world", "type": "Hard"},
          {"name": "j1", "type": "Revolute", "axis": [0, 0, 1],
           "minLimit": [-2, -2, -2], "maxLimit": [2, 2, 2],
           "effortLimit": 40.0, "velocityLimit": 3.0}
        ],
        "links": [
          {"name": "base", "parentLink": -1, "mass": 1.0,
           "centerOfMass": [0, 0, 0], "momentOfInertia": [0.01, 0.01, 0.01, 0, 0, 0]},
          {"name": "link1", "parentLink": 0, "mass": 1.0,
           "centerOfMass": [0, 0, 0.1], "momentOfInertia": [0.01, 0.01, 0.01, 0, 0, 0]}
        ]
      })"),
      ExpectOK{});

  // Minimal JSC_V3 spec leaving armature/effort_limits/velocity_limits to the shared model.
  std::filesystem::path const specPath = root / "jsc.json";
  mochi::WriteFile(
      specPath,
      std::string(R"({
        "effort_limit_scale": 1.0,
        "hold_stiffness": 100.0,
        "hold_damping": 20.0,
        "jsc": {
          "feedback_law": "fixed_gain",
          "stiffness": 300.0,
          "damping": 20.0,
          "velocity_feed_forward": true,
          "acceleration_feed_forward": true,
          "setpoint_mode": false,
          "filter": {"max_velocity": 1.0, "max_acceleration": 2.0, "max_jerk": 10.0}
        }
      })"),
      ExpectOK{});

  robotics::BotPrefab const prefab =
      robotics::LoadBotPrefabFromFile(botPath.generic_string(), ExpectOK{});
  control::RobotDescription const desc = robotics::DescribeForControl(prefab, ExpectOK{});
  control::RobotModelConfig modelCfg;
  modelCfg.description = desc;
  modelCfg.controlledJoints = {"j1"};
  modelCfg.armature = Eigen::VectorXd::Constant(1, 0.25);
  modelCfg.gravityCompensation = control::GravityCompensation::Full;
  std::string err;
  auto sharedModel = control::RobotModel::Create(modelCfg, err);
  ASSERT_NE(sharedModel, nullptr) << err;

  RobotRoles roles;
  roles.name = "arm1";
  roles.baseLink = "base";
  roles.armJoints = {"j1"};

  // Registry binding.specPatch carries stale motor values (0.99, 999.0); shared model owns these
  // fields on composed slots and must replace them in CreateArmJointQp.
  ArmJscV3Binding binding;
  binding.specPath = specPath.generic_string();
  binding.specPatch = R"({"armature":[0.99],"effort_limits":[999.0]})";
  binding.gravity = "full";

  ArmJointQp qp;
  ASSERT_TRUE(CreateArmJointQp(roles, prefab, "", binding, qp, err, sharedModel)) << err;
  ASSERT_EQ(qp.spec.armature.size(), 1);
  EXPECT_DOUBLE_EQ(qp.spec.armature[0], 0.25);
  ASSERT_EQ(qp.spec.limits.effort.size(), 1);
  EXPECT_DOUBLE_EQ(qp.spec.limits.effort[0], 40.0);

  // Malformed user armSpecOverrides JSON must fail loudly instead of being silently dropped.
  ArmJointQp badQp;
  std::string badErr;
  EXPECT_FALSE(CreateArmJointQp(roles, prefab, "{malformed", binding, badQp, badErr, sharedModel));
  EXPECT_NE(badErr.find("invalid JSON"), std::string::npos) << badErr;
}

TEST(SharedModelSpecSyncTest, MixedVelocityEnvelopesRefusedAndMatchedEnvelopesMerge) {
  auto makeArm = [](bool withEnvelope, double lower, double upper, double gain, double offset) {
    control::RobotDescription desc{.name = "arm1", .rootLink = "base"};
    Eigen::Matrix3d const kI = Eigen::Matrix3d::Identity() * 0.01;
    desc.links = {{"base", 1.0, {0, 0, 0}, kI}, {"l1", 1.0, {0, 0, 0.05}, kI}};
    desc.joints = {control::JointDescription{
        .name = "j1",
        .parentLink = "base",
        .childLink = "l1",
        .kind = control::JointKind::Revolute,
        .parentFromJoint = {Eigen::Matrix3d::Identity(), Eigen::Vector3d{0, 0, 0.25}},
        .axis = Eigen::Vector3d::UnitZ(),
        .posLower = -2.0,
        .posUpper = 2.0,
        .velocityLimit = 2.0,
        .effortLimit = 10.0}};
    control::RobotModelConfig cfg;
    cfg.description = std::move(desc);
    cfg.controlledJoints = {"j1"};
    cfg.armature = Eigen::VectorXd::Constant(1, 0.1);
    if (withEnvelope) {
      auto& ve = cfg.limitOverrides.velocityEnvelope;
      ve.positionLower = Eigen::VectorXd::Constant(1, lower);
      ve.positionUpper = Eigen::VectorXd::Constant(1, upper);
      ve.gain = Eigen::VectorXd::Constant(1, gain);
      ve.offset = Eigen::VectorXd::Constant(1, offset);
    }
    std::string err;
    auto model = control::RobotModel::Create(cfg, err);
    EXPECT_NE(model, nullptr) << err;
    return model;
  };

  auto const withEnvA = makeArm(true, -1.5, 1.5, 3.0, 0.1);
  auto const withEnvB = makeArm(true, -1.8, 1.8, 4.0, 0.2);
  auto const withoutEnv = makeArm(false, 0.0, 0.0, 0.0, 0.0);
  ASSERT_NE(withEnvA, nullptr);
  ASSERT_NE(withEnvB, nullptr);
  ASSERT_NE(withoutEnv, nullptr);

  // 1) Mixed pair (one arm has velocityEnvelope, one does not) must be refused loudly.
  std::string err;
  EXPECT_FALSE(ValidateSharedModelVelocityEnvelopes({withEnvA.get(), withoutEnv.get()}, err));
  EXPECT_NE(err.find("every slot's arm needs a velocity envelope, or none does"), std::string::npos)
      << err;

  // 2) Two arms that both have velocityEnvelope pass validation and merge cleanly.
  err.clear();
  ASSERT_TRUE(ValidateSharedModelVelocityEnvelopes({withEnvA.get(), withEnvB.get()}, err)) << err;
  SharedModelSpecSync const merged = MakeSharedModelSpecSync({withEnvA.get(), withEnvB.get()});
  ASSERT_EQ(merged.limits.velocityEnvelope.positionLower.size(), 2);
  EXPECT_DOUBLE_EQ(merged.limits.velocityEnvelope.positionLower[0], -1.5);
  EXPECT_DOUBLE_EQ(merged.limits.velocityEnvelope.positionLower[1], -1.8);
  EXPECT_DOUBLE_EQ(merged.limits.velocityEnvelope.gain[0], 3.0);
  EXPECT_DOUBLE_EQ(merged.limits.velocityEnvelope.gain[1], 4.0);
  EXPECT_DOUBLE_EQ(merged.limits.velocityEnvelope.offset[0], 0.1);
  EXPECT_DOUBLE_EQ(merged.limits.velocityEnvelope.offset[1], 0.2);

  // 3) Neither arm having a velocityEnvelope also passes validation cleanly.
  err.clear();
  EXPECT_TRUE(ValidateSharedModelVelocityEnvelopes({withoutEnv.get(), withoutEnv.get()}, err))
      << err;
}

} // namespace
} // namespace superdex::lab
