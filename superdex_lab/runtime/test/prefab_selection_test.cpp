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

#include "lab_files.h"
#include "superdex_assets.h"

#include <superdex_lab/controllers/lab_joint_pd.h>
#include <superdex_lab/lab_kinds.h>
#include <superdex_lab/standard_kinds.h>
#include <superdex_lab/task_env.h>
#include <superdex_lab/task_env_config.h>

#include <superdex_robotics/domain_randomization/domain_randomization_episode.h>
#include <superdex_robotics/scene/bot_scene.h>
#include <superdex_robotics/scene/bot_task.h>

#include <mochi_core/utils/error.h>
#include <mochi_physics/mochi_physics.h>
#include <picojson/picojson.h>

#include <gtest/gtest.h>
#include <map>

#include <filesystem>
#include <fstream>
#include <memory>
#include <set>
#include <string>
#include <vector>

using namespace superdex::lab;

namespace {

std::filesystem::path UniqueTempDir(std::string const& tag) {
  std::filesystem::path const dir = std::filesystem::path{testing::TempDir()} /
      ("superdex_prefab_sel_" + tag + "_" +
       std::string{testing::UnitTest::GetInstance()->current_test_info()->name()} + "_" +
       std::to_string(test::ProcessId()));
  std::filesystem::create_directories(dir);
  return dir;
}

std::filesystem::path WriteAssetsRootAndCubeMesh(std::filesystem::path const& dir) {
  mochi::Error status;
  std::filesystem::path const assets = superdex::lab::test::SuperdexAssets(status);
  EXPECT_TRUE(status.IsOK()) << status.GetDescription();
  std::ofstream{dir / ".superdex_root"} << R"({
  "@bots": ")" << (assets / "bots").generic_string()
                                        << R"(",
  "@tasks": ")" << (assets / "tasks").generic_string()
                                        << R"(",
  "@prefabs": ")" << (assets / "prefabs").generic_string()
                                        << R"("
})";
  std::filesystem::path const cubeMeshDst = dir / "cube_mesh.mochi.json";
  std::error_code removeEc;
  std::filesystem::remove(cubeMeshDst, removeEc);
  std::filesystem::copy_file(
      assets / "prefabs/simple_shapes/cube/collision/cube_mesh.mochi.json",
      cubeMeshDst,
      std::filesystem::copy_options::overwrite_existing);
  std::error_code permEc;
  std::filesystem::permissions(
      cubeMeshDst, std::filesystem::perms::owner_write, std::filesystem::perm_options::add, permEc);
  return assets;
}

/* Writes a scene inheriting wuji_reorient.superdex_scene and adding extra OSS spawnablePrefabs via
   scene overrides (zero new asset types). */
std::filesystem::path WriteMultiPrefabScene(std::filesystem::path const& dir) {
  std::filesystem::path const assets = WriteAssetsRootAndCubeMesh(dir);
  // Both candidates spawn at the same grasp center. The unit mesh spans [0, 1] on
  // each axis, so offset it by half the side length as in Wuji's regular cube.
  std::filesystem::path const heavyCube = dir / "cube_heavy.superdex_prefab";
  std::ofstream{heavyCube} << R"({
  "actors": {"rigid": [{
    "name": "cube_heavy",
    "shape": "./cube_mesh.mochi.json",
    "scale": [0.055, 0.055, 0.055],
    "shapeTranslation": [-0.0275, -0.0275, -0.0275],
    "colliderType": "Box",
    "mass": 0.15,
    "contact": {"coulombFrictionCoefficient": 0.8}
  }]}
})";
  std::filesystem::path const staticCube = dir / "cube_static.superdex_prefab";
  std::ofstream{staticCube} << R"({
  "actors": {"rigid": [{
    "name": "cube_static",
    "shape": "./cube_mesh.mochi.json",
    "scale": [0.05, 0.05, 0.05],
    "colliderType": "Box",
    "isStatic": true,
    "contact": {"coulombFrictionCoefficient": 0.8}
  }]}
})";
  std::filesystem::path const scenePath = dir / "multi_prefab.superdex_scene";
  std::ofstream{scenePath} << R"({
  "metadata": {"name": "Wuji multi-prefab test scene"},
  "base": "@tasks/wuji_reorient/wuji_reorient.superdex_scene",
  "overrides": [
    {"at": "scene/spawnablePrefabs/block_red", "op": "Insert", "value": {"path": "@prefabs/box_and_blocks/block_red.mochi_prefab"}},
    {"at": "scene/spawnablePrefabs/block_blue", "op": "Insert", "value": {"path": "@prefabs/box_and_blocks/block_blue.mochi_prefab"}},
    {"at": "scene/spawnablePrefabs/cube_heavy", "op": "Insert", "value": {"path": "./cube_heavy.superdex_prefab"}},
    {"at": "scene/spawnablePrefabs/cube_static", "op": "Insert", "value": {"path": "./cube_static.superdex_prefab"}}
  ]
})";
  return scenePath;
}

constexpr char const* kDefaultObsJson =
    R"([{"feature": "hand.joints"}, {"feature": "cube.translation_from_base"}, {"feature": "cube.rotation_from_base.quat"}])";

std::filesystem::path WriteLabJson(
    std::filesystem::path const& labPath,
    std::filesystem::path const& scenePath,
    std::string const& objectJson,
    int seed = 7,
    std::string const& extraJson = "",
    std::string const& obsJson = kDefaultObsJson) {
  std::ofstream{labPath}
      << R"({"scene":")" << scenePath.generic_string()
      << R"(","physicsHz":200,"episodeS":5.0,"objects":[)" << objectJson
      << R"(],"slots":{"hand":{"bot":"wuji","gravityCompensated":false,"baseLink":"link_01_wrist"}},)"
      << R"("controlHz":20,"maxSteps":10,"settleSteps":0,"observations":)" << obsJson
      << R"(,"actions":[{"controller":"hand"}],"seed":)" << seed << extraJson << "}";
  return labPath;
}

LabConfig MakeLab(
    std::filesystem::path const& dir,
    std::filesystem::path const& scenePath,
    std::string const& objectJson,
    int seed = 7,
    std::string const& extraJson = "",
    std::string const& obsJson = kDefaultObsJson,
    std::string const& filename = "test.superdex_lab") {
  std::filesystem::path const labPath =
      WriteLabJson(dir / filename, scenePath, objectJson, seed, extraJson, obsJson);
  LabConfig config;
  std::string error;
  EXPECT_TRUE(LoadLabFile(labPath.string(), config, error)) << error;
  return config;
}

std::string NominalObjectJson() {
  return R"({
    "name": "cube",
    "prefabName": "cube",
    "parentFromSpawn": {"translation": [0.007202777, 0.061583755, -0.107999702]}
  })";
}

std::string SelectionObjectJson(std::string const& prefabsJson, std::string const& mode) {
  return R"({
    "name": "cube",
    "prefabName": "cube",
    "parentFromSpawn": {"translation": [0.007202777, 0.061583755, -0.107999702]},
    "randomization": [
      {"PrefabSelection": {"prefabNames": )" +
      prefabsJson + R"(, "mode": ")" + mode + R"("}}
    ]
  })";
}

struct StepTrace {
  std::vector<std::vector<float>> obs;
  std::vector<mochi::TransformRT> poses;
  std::vector<mochi::Real3> linVel;
  std::vector<mochi::Real3> angVel;
};

StepTrace Rollout(TaskEnv& env, int64_t episode, int steps) {
  env.Reset(episode, mochi::ErrorAssert{});
  StepTrace trace;
  std::vector<float> obs(static_cast<std::size_t>(env.Spec().observation.Dim()), 0.0f);
  std::vector<float> const action(static_cast<std::size_t>(env.Spec().action.Dim()), 0.05f);
  auto const record = [&]() {
    env.WriteObservation({obs.data(), obs.size()}, mochi::ErrorAssert{});
    trace.obs.push_back(obs);
    auto const active = env.TaskObjectActors();
    ASSERT_EQ(active.size(), 1u);
    mochi::Actor const* const actor = env.PhysicsScene().GetActor(active[0].first);
    ASSERT_NE(actor, nullptr);
    trace.poses.push_back(actor->GetRootTransform());
    trace.linVel.push_back(actor->GetLinearVelocity(mochi::ErrorAssert{}));
    trace.angVel.push_back(actor->GetAngularVelocity(mochi::ErrorAssert{}));
  };
  record();
  for (int i = 0; i < steps && !env.Done(); ++i) {
    env.Step({action.data(), action.size()}, mochi::ErrorAssert{});
    record();
  }
  return trace;
}

void ExpectTracesBitIdentical(StepTrace const& a, StepTrace const& b) {
  ASSERT_EQ(a.obs.size(), b.obs.size());
  for (std::size_t t = 0; t < a.obs.size(); ++t) {
    EXPECT_EQ(a.obs[t], b.obs[t]) << "obs mismatch at step " << t;
    EXPECT_EQ(a.poses[t].GetTranslation(), b.poses[t].GetTranslation())
        << "pos mismatch at step " << t;
    EXPECT_EQ(a.poses[t].GetRotation().ToReal4(), b.poses[t].GetRotation().ToReal4())
        << "rot mismatch at step " << t;
    EXPECT_EQ(a.linVel[t], b.linVel[t]) << "linVel mismatch at step " << t;
    EXPECT_EQ(a.angVel[t], b.angVel[t]) << "angVel mismatch at step " << t;
  }
}

class PrefabSelectionTest : public testing::Test {
 protected:
  void SetUp() override {
    _context = mochi::CreateContext(0);
  }
  void TearDown() override {
    mochi::DestroyContext(_context);
  }

  [[nodiscard]] std::unique_ptr<TaskEnv> Build(LabConfig const& config, int64_t startupEpisode = 0)
      const {
    LabKinds kinds;
    RegisterStandardKinds(kinds);
    mochi::Error error;
    return TaskEnv::Create(_context, config, kinds, startupEpisode, error);
  }

  mochi::Context* _context = nullptr;
};

TEST_F(PrefabSelectionTest, PerEnvSelectionIsDeterministicDrawsAllCandidatesAndReplaysDrValues) {
  std::filesystem::path const dir = UniqueTempDir("per_env");
  std::filesystem::path const scenePath = WriteMultiPrefabScene(dir);
  LabConfig const cfg = MakeLab(
      dir, scenePath, SelectionObjectJson(R"(["cube", "block_red", "block_blue"])", "PerEnv"), 11);

  std::unique_ptr<TaskEnv> const envA = Build(cfg, 3);
  std::unique_ptr<TaskEnv> const envB = Build(cfg, 3);
  ASSERT_TRUE(envA && envB);
  EXPECT_TRUE(envA->Spec().carriesEpisodeState);
  EXPECT_TRUE(envA->InactiveTaskObjectActors().empty());
  EXPECT_EQ(envA->TaskObjectActors().size(), 1u);
  EXPECT_EQ(envA->ActiveObjectPrefabs(), envB->ActiveObjectPrefabs());

  // Varying startupEpisode draws every candidate across 30 startup episodes.
  std::set<std::string> drawn;
  for (int64_t ep = 0; ep < 30 && drawn.size() < 3; ++ep) {
    std::unique_ptr<TaskEnv> const env = Build(cfg, ep);
    ASSERT_NE(env, nullptr);
    auto const active = env->ActiveObjectPrefabs();
    ASSERT_TRUE(active.contains("cube"));
    drawn.insert(active.at("cube"));
  }
  EXPECT_EQ(drawn, (std::set<std::string>{"block_blue", "block_red", "cube"}));

  // Replaying envA's DrValues onto a differently seeded config reproduces envA's exact prefab.
  envA->Reset(3, mochi::ErrorAssert{});
  LabConfig replay = MakeLab(
      dir, scenePath, SelectionObjectJson(R"(["cube", "block_red", "block_blue"])", "PerEnv"), 999);
  superdex::robotics::DREpisodeList list;
  list.episodes.push_back(envA->DrValues());
  replay.drValues = std::make_shared<superdex::robotics::DREpisodeList const>(std::move(list));
  std::unique_ptr<TaskEnv> const envReplay = Build(replay, 3);
  ASSERT_NE(envReplay, nullptr);
  EXPECT_EQ(envReplay->ActiveObjectPrefabs(), envA->ActiveObjectPrefabs());
}

TEST_F(PrefabSelectionTest, OneItemSelectionIsBitIdenticalToSingleObjectLab) {
  std::filesystem::path const dir = UniqueTempDir("one_item");
  std::filesystem::path const scenePath = WriteMultiPrefabScene(dir);
  LabConfig const single = MakeLab(dir, scenePath, NominalObjectJson(), 5);
  LabConfig const perEnv = MakeLab(dir, scenePath, SelectionObjectJson(R"(["cube"])", "PerEnv"), 5);
  LabConfig const perEp =
      MakeLab(dir, scenePath, SelectionObjectJson(R"(["cube"])", "PerEpisode"), 5);

  std::unique_ptr<TaskEnv> const eSingle = Build(single, 0);
  std::unique_ptr<TaskEnv> const ePerEnv = Build(perEnv, 0);
  std::unique_ptr<TaskEnv> const ePerEp = Build(perEp, 0);
  ASSERT_TRUE(eSingle && ePerEnv && ePerEp);

  StepTrace const ref = Rollout(*eSingle, 0, 8);
  ExpectTracesBitIdentical(ref, Rollout(*ePerEnv, 0, 8));
  ExpectTracesBitIdentical(ref, Rollout(*ePerEp, 0, 8));
}

TEST_F(
    PrefabSelectionTest,
    PerEpisodePooledSelectionSwapsCandidatesIsolatesParkedAndIsBitIdenticalToSingleObject) {
  std::filesystem::path const dir = UniqueTempDir("per_episode");
  std::filesystem::path const scenePath = WriteMultiPrefabScene(dir);
  LabConfig const single = MakeLab(dir, scenePath, NominalObjectJson(), 13);
  LabConfig const pooled = MakeLab(
      dir,
      scenePath,
      SelectionObjectJson(R"(["cube", "block_red", "block_blue"])", "PerEpisode"),
      13);

  std::unique_ptr<TaskEnv> const envSingle = Build(single, 0);
  std::unique_ptr<TaskEnv> const envPooled = Build(pooled, 0);
  ASSERT_TRUE(envSingle && envPooled);
  EXPECT_FALSE(envPooled->Spec().carriesEpisodeState);

  // Draw all 3 candidates across episodes; same episode seed gives identical choice.
  std::set<std::string> drawn;
  int64_t cubeEpisode = -1;
  for (int64_t ep = 0; ep < 30; ++ep) {
    envPooled->Reset(ep, mochi::ErrorAssert{});
    auto const activePrefabs = envPooled->ActiveObjectPrefabs();
    ASSERT_TRUE(activePrefabs.contains("cube"));
    std::string const chosen = activePrefabs.at("cube");
    drawn.insert(chosen);
    if (chosen == "cube" && cubeEpisode < 0) {
      cubeEpisode = ep;
    }

    // Active / inactive visibility & contact isolation invariants on every reset.
    auto const activeActors = envPooled->TaskObjectActors();
    auto const inactiveActors = envPooled->InactiveTaskObjectActors();
    ASSERT_EQ(activeActors.size(), 1u);
    ASSERT_EQ(inactiveActors.size(), 2u);
    EXPECT_EQ(activeActors[0].second, "cube");

    // BotScene exposes only the active candidate under logical name "cube" (for
    // rendering/criteria).
    auto const liveNames = envPooled->Bots().GetPrefabInstanceNames();
    ASSERT_EQ(liveNames.size(), 1u);
    EXPECT_EQ(std::string_view(liveNames[0]), "cube");
    auto const aliasedHandles = envPooled->Bots().GetPrefabInstanceActors("cube");
    ASSERT_EQ(aliasedHandles.size(), 1u);
    EXPECT_EQ(aliasedHandles[0].value, activeActors[0].first.value);

    // Parked candidates sit out of bounds with zero velocity and contact disabled symmetrically.
    mochi::Scene const& scene = envPooled->PhysicsScene();
    for (mochi::ActorHandle const parkedHandle : inactiveActors) {
      mochi::Actor const* const parked = scene.GetActor(parkedHandle);
      ASSERT_NE(parked, nullptr);
      EXPECT_LE(parked->GetRootTransform().GetTranslation()[2], -99.0_r);
      EXPECT_EQ(parked->GetLinearVelocity(mochi::ErrorAssert{}), (mochi::Real3{0_r, 0_r, 0_r}));
      EXPECT_FALSE(
          scene.IsContactEnabled(parkedHandle, activeActors[0].first, mochi::ErrorAssert{}));
      EXPECT_FALSE(
          scene.IsContactEnabled(activeActors[0].first, parkedHandle, mochi::ErrorAssert{}));
    }
  }
  EXPECT_EQ(drawn, (std::set<std::string>{"block_blue", "block_red", "cube"}));
  ASSERT_GE(cubeEpisode, 0);

  // Determinism: resetting to the same episode repeats the exact draw.
  envPooled->Reset(cubeEpisode, mochi::ErrorAssert{});
  EXPECT_EQ(envPooled->ActiveObjectPrefabs().at("cube"), "cube");

  // Bit-identical equivalence: a K-candidate pooled run drawing "cube" matches the single-object
  // lab bit-for-bit across every physics/control step, while parked candidates never move.
  StepTrace const refTrace = Rollout(*envSingle, cubeEpisode, 8);
  StepTrace const pooledTrace = Rollout(*envPooled, cubeEpisode, 8);
  ExpectTracesBitIdentical(refTrace, pooledTrace);
  for (mochi::ActorHandle const parkedHandle : envPooled->InactiveTaskObjectActors()) {
    mochi::Actor const* const parked = envPooled->PhysicsScene().GetActor(parkedHandle);
    ASSERT_NE(parked, nullptr);
    EXPECT_LE(parked->GetRootTransform().GetTranslation()[2], -99.0_r);
    EXPECT_EQ(parked->GetLinearVelocity(mochi::ErrorAssert{}), (mochi::Real3{0_r, 0_r, 0_r}));
  }
}

TEST_F(PrefabSelectionTest, PerEpisodePooledAppliesPerCandidateStartupDrAndReportsActiveEdits) {
  std::filesystem::path const dir = UniqueTempDir("per_ep_dr");
  std::filesystem::path const scenePath = WriteMultiPrefabScene(dir);
  std::string const drJson = R"(,
  "dr": [
    {"key": "dr/task/object_size_scale", "distribution": ["uniform", 0.9, 1.1],
     "temporal": "startup", "target": "spawn/cube"}
  ])";
  LabConfig pooled = MakeLab(
      dir, scenePath, SelectionObjectJson(R"(["cube", "cube_heavy"])", "PerEpisode"), 17, drJson);
  // Wildcard contactPairs must register on every pooled candidate (active and parked).
  ContactPairSpec wildcardPair;
  wildcardPair.pair = "pair/spawn/c*|bot/wuji/links/*_distal";
  wildcardPair.params.coulombFrictionCoefficient = 1.23_r;
  pooled.contactPairs.push_back(wildcardPair);
  std::unique_ptr<TaskEnv> const env = Build(pooled, 0);
  ASSERT_NE(env, nullptr);
  {
    mochi::Scene const& scene = env->PhysicsScene();
    mochi::ActorHandle handLink{};
    scene.ForEachActor([&](mochi::Actor const* a) {
      if (handLink.IsValid() || a == nullptr || a->GetType() != mochi::ActorType::Articulated) {
        return;
      }
      for (mochi::ActorHandle const h : a->GetNestedLinkActors(mochi::ErrorAssert{})) {
        mochi::Actor const* const link = scene.GetActor(h);
        if (link != nullptr &&
            std::string_view(link->GetName()).find("distal") != std::string_view::npos) {
          handLink = h;
          break;
        }
      }
    });
    ASSERT_TRUE(handLink.IsValid());
    ASSERT_EQ(env->TaskObjectActors().size(), 1u);
    ASSERT_EQ(env->InactiveTaskObjectActors().size(), 1u);
    EXPECT_TRUE(scene.HasContactPairParamsOverride(
        env->TaskObjectActors()[0].first, handLink, mochi::ErrorAssert{}));
    EXPECT_TRUE(scene.HasContactPairParamsOverride(
        env->InactiveTaskObjectActors()[0], handLink, mochi::ErrorAssert{}));
  }
  std::set<std::string> seenPrefabs;
  for (int64_t ep = 0; ep < 10 && seenPrefabs.size() < 2; ++ep) {
    env->Reset(ep, mochi::ErrorAssert{});
    std::string const active = env->ActiveObjectPrefabs().at("cube");
    seenPrefabs.insert(active);
    EXPECT_TRUE(env->ObjectEdits().contains("cube")) << "missing DR edit for " << active;
    EXPECT_FALSE(env->ObjectEdits().at("cube").empty());
  }
  EXPECT_EQ(seenPrefabs, (std::set<std::string>{"cube", "cube_heavy"}));
}

TEST_F(PrefabSelectionTest, ValidationRefusesUnknownAndStaticPoolCandidates) {
  std::filesystem::path const dir = UniqueTempDir("bad_cand");
  std::filesystem::path const scenePath = WriteMultiPrefabScene(dir);
  LabConfig const badUnknown = MakeLab(
      dir, scenePath, SelectionObjectJson(R"(["cube", "does_not_exist"])", "PerEpisode"), 1);
  EXPECT_EQ(Build(badUnknown, 0), nullptr);
  LabConfig const badStatic =
      MakeLab(dir, scenePath, SelectionObjectJson(R"(["cube", "cube_static"])", "PerEpisode"), 1);
  EXPECT_EQ(Build(badStatic, 0), nullptr);
}

// Pooled contact features must read live contacts on every candidate k >= 0 (not only k == 0).
TEST_F(PrefabSelectionTest, PerEpisodePooledContactFeaturesReadLiveContactsForEveryCandidate) {
  std::filesystem::path const dir = UniqueTempDir("pool_contact");
  std::filesystem::path const scenePath = WriteMultiPrefabScene(dir);
  for (std::string const& feature :
       {std::string{"cube.contact.any.other_than.cube"},
        std::string{"links:*.contact_force_sum.cube"}}) {
    LabConfig cfg =
        MakeLab(dir, scenePath, SelectionObjectJson(R"(["cube", "cube_heavy"])", "PerEpisode"), 19);
    cfg.terminations.push_back(
        {.name = "touched",
         .feature = feature,
         .compare = TerminationCompare::Above,
         .threshold = 0.0f,
         .success = true});
    std::unique_ptr<TaskEnv> const env = Build(cfg, 0);
    ASSERT_NE(env, nullptr) << feature;

    std::vector<float> const zeroAct(static_cast<std::size_t>(env->Spec().action.Dim()), 0.0f);
    std::set<std::string> sawContact;
    for (int64_t ep = 0; ep < 20 && sawContact.size() < 2; ++ep) {
      env->Reset(ep, mochi::ErrorAssert{});
      std::string const active = env->ActiveObjectPrefabs().at("cube");
      if (sawContact.contains(active)) {
        continue;
      }
      bool touched = false;
      for (int s = 0; s < 10 && !touched; ++s) {
        env->Step({zeroAct.data(), zeroAct.size()}, mochi::ErrorAssert{});
        if (env->Result().outcome == TaskOutcome::Success) {
          touched = true;
        }
      }
      EXPECT_TRUE(touched) << "no live pooled contact via " << feature << " for " << active;
      if (touched) {
        sawContact.insert(active);
      }
    }
    EXPECT_EQ(sawContact, (std::set<std::string>{"cube", "cube_heavy"})) << feature;
  }
}

// PerEpisode constraint_scale must cache constraints per pooled candidate so swapping candidates
// scales the active candidate's stiffness and leaves parked candidates untouched.
TEST_F(PrefabSelectionTest, PerEpisodePooledConstraintScaleModifiesActiveCandidateAfterSwap) {
  std::filesystem::path const dir = UniqueTempDir("pool_cscale");
  std::filesystem::path const assets = WriteAssetsRootAndCubeMesh(dir);

  auto const writeArticulatedPrefab = [&](std::string const& name, double stiffness) {
    std::ofstream{dir / (name + ".superdex_prefab")} << R"({
  "actors": {"articulated": [{
    "name": ")" << name << R"(",
    "joints": [
      {"name": "root_joint", "type": "Free"},
      {"name": "child_joint", "type": "Spherical"}
    ],
    "links": [
      {"name": "root_link", "parentLink": -1, "shape": "./cube_mesh.mochi.json",
       "scale": [0.03, 0.03, 0.03], "colliderType": "Box", "density": 500.0},
      {"name": "child_link", "parentLink": 0, "shape": "./cube_mesh.mochi.json",
       "scale": [0.02, 0.02, 0.02], "colliderType": "Box", "density": 500.0}
    ]
  }]},
  "constraints": {
    "rigidSphericalJoint": [{
      "actorA": ")" << name << R"(/child_link",
      "actorB": ")" << name << R"(/root_link",
      "localPosA": [0.0, 0.0, 0.0],
      "localPosB": [0.0, 0.0, 0.0],
      "stiffness": )" << stiffness << R"(
    }]
  }
})";
  };
  constexpr double kStiffnessA = 100.0;
  constexpr double kStiffnessB = 250.0;
  writeArticulatedPrefab("art_a", kStiffnessA);
  writeArticulatedPrefab("art_b", kStiffnessB);

  std::filesystem::path const scenePath = dir / "multi_art.superdex_scene";
  std::ofstream{scenePath} << R"({
  "metadata": {"name": "Wuji multi-articulated test scene"},
  "base": "@tasks/wuji_reorient/wuji_reorient.superdex_scene",
  "overrides": [
    {"at": "scene/spawnablePrefabs/art_a", "op": "Insert", "value": {"path": "./art_a.superdex_prefab"}},
    {"at": "scene/spawnablePrefabs/art_b", "op": "Insert", "value": {"path": "./art_b.superdex_prefab"}}
  ]
})";

  std::string const extraJson = R"(,
  "globals": [{"name": "detent_scale", "default": 1.0, "eval": 1.0}],
  "events": [
    {"name": "detent", "kind": "constraint_scale",
     "params": {"object": "cube", "scale": "global.detent_scale"}}
  ])";
  LabConfig cfg = MakeLab(
      dir, scenePath, SelectionObjectJson(R"(["art_a", "art_b"])", "PerEpisode"), 23, extraJson);
  cfg.objects[0].prefabName = "art_a";
  std::unique_ptr<TaskEnv> const env = Build(cfg, 0);
  ASSERT_NE(env, nullptr);

  auto const stiffnessOf = [&](std::string const& prefabName) -> double {
    double found = -1.0;
    int count = 0;
    env->PhysicsScene().ForEachConstraint([&](mochi::Constraint const* c) {
      if (c->GetNumActors() != 2) {
        return;
      }
      std::string_view const n0 = c->GetActor(0)->GetName();
      std::string_view const n1 = c->GetActor(1)->GetName();
      if (n0.find(prefabName) != std::string_view::npos &&
          n1.find(prefabName) != std::string_view::npos) {
        found = static_cast<double>(c->GetStiffness());
        ++count;
      }
    });
    EXPECT_EQ(count, 1) << "expected 1 constraint for " << prefabName;
    return found;
  };

  std::map<std::string, double> const built{{"art_a", kStiffnessA}, {"art_b", kStiffnessB}};
  std::map<std::string, double> expectedStiffness = built;
  std::set<std::string> seen;
  std::string prevActive;
  int swaps = 0;

  for (int64_t ep = 0; ep < 20 && (seen.size() < 2 || swaps < 2); ++ep) {
    float const scale = 0.5f + 0.35f * static_cast<float>(ep);
    env->SetGlobals(mochi::Span<float const>{&scale, 1}, mochi::ErrorAssert{});
    env->Reset(ep, mochi::ErrorAssert{});
    std::string const active = env->ActiveObjectPrefabs().at("cube");
    std::string const parked = active == "art_a" ? "art_b" : "art_a";
    if (!prevActive.empty() && prevActive != active) {
      ++swaps;
    }
    prevActive = active;
    seen.insert(active);
    expectedStiffness[active] = built.at(active) * static_cast<double>(scale);
    EXPECT_NEAR(stiffnessOf(active), expectedStiffness.at(active), 1e-3)
        << "episode " << ep << " active=" << active << " scale=" << scale;
    EXPECT_NEAR(stiffnessOf(parked), expectedStiffness.at(parked), 1e-3)
        << "episode " << ep << " parked=" << parked << " was modified by active scale";
  }
  EXPECT_EQ(seen, (std::set<std::string>{"art_a", "art_b"}));
  EXPECT_GE(swaps, 2);
}

// With two or more PerEpisode pooled objects, activating object B must never re-enable contacts
// against object A's parked candidates (both at startup and after every Reset).
TEST_F(PrefabSelectionTest, TwoPerEpisodePooledObjectsKeepParkedContactsDisabledAcrossResets) {
  std::filesystem::path const dir = UniqueTempDir("two_pooled");
  std::filesystem::path const scenePath = WriteMultiPrefabScene(dir);
  std::string const twoObjectsJson = R"({
    "name": "cube",
    "prefabName": "cube",
    "parentFromSpawn": {"translation": [0.007202777, 0.061583755, -0.107999702]},
    "randomization": [
      {"PrefabSelection": {"prefabNames": ["cube", "cube_heavy"], "mode": "PerEpisode"}}
    ]
  }, {
    "name": "cube_b",
    "prefabName": "cube",
    "parentFromSpawn": {"translation": [0.15, 0.061583755, -0.107999702]},
    "randomization": [
      {"PrefabSelection": {"prefabNames": ["cube", "cube_heavy"], "mode": "PerEpisode"}}
    ]
  })";
  LabConfig const cfg = MakeLab(dir, scenePath, twoObjectsJson, 29);
  std::unique_ptr<TaskEnv> const env = Build(cfg, 0);
  ASSERT_NE(env, nullptr);

  auto const verifyIsolation = [&](char const* stage) {
    auto const active = env->TaskObjectActors();
    auto const inactive = env->InactiveTaskObjectActors();
    ASSERT_EQ(active.size(), 2u) << stage;
    ASSERT_EQ(inactive.size(), 2u) << stage;
    mochi::Scene const& scene = env->PhysicsScene();
    EXPECT_TRUE(scene.IsContactEnabled(active[0].first, active[1].first, mochi::ErrorAssert{}))
        << stage;
    EXPECT_TRUE(scene.IsContactEnabled(active[1].first, active[0].first, mochi::ErrorAssert{}))
        << stage;
    for (auto const& [act, _] : active) {
      for (mochi::ActorHandle const parked : inactive) {
        EXPECT_FALSE(scene.IsContactEnabled(act, parked, mochi::ErrorAssert{})) << stage;
        EXPECT_FALSE(scene.IsContactEnabled(parked, act, mochi::ErrorAssert{})) << stage;
      }
    }
    EXPECT_FALSE(scene.IsContactEnabled(inactive[0], inactive[1], mochi::ErrorAssert{})) << stage;
    EXPECT_FALSE(scene.IsContactEnabled(inactive[1], inactive[0], mochi::ErrorAssert{})) << stage;
  };

  verifyIsolation("startup");
  for (int64_t ep = 0; ep < 8; ++ep) {
    env->Reset(ep, mochi::ErrorAssert{});
    verifyIsolation("post-reset");
  }
}

TEST_F(PrefabSelectionTest, DerivedDescriptorsMatchMochiAabbAndMassAndFollowActivePooledCandidate) {
  std::filesystem::path const dir = UniqueTempDir("descriptors");
  std::filesystem::path const scenePath = WriteMultiPrefabScene(dir);
  LabConfig const cfg = MakeLab(
      dir,
      scenePath,
      SelectionObjectJson(R"(["cube", "cube_heavy"])", "PerEpisode"),
      23,
      "",
      R"([{"feature":"cube.prefab_one_hot"},{"feature":"cube.bbox_extents"},{"feature":"cube.bbox_x"},{"feature":"cube.bbox_y"},{"feature":"cube.bbox_z"},{"feature":"cube.mass"},{"feature":"cube.descriptor"}])",
      "desc.superdex_lab");
  std::unique_ptr<TaskEnv> const env = Build(cfg, 0);
  ASSERT_NE(env, nullptr);
  // Widths: one_hot(2) + bbox_extents(3) + bbox_x(1) + bbox_y(1) + bbox_z(1) + mass(1) +
  // descriptor(6) = 15.
  ASSERT_EQ(env->Spec().observation.Dim(), 15);

  std::set<std::string> seen;
  std::vector<float> obs(15, 0.0f);
  for (int64_t ep = 0; ep < 15 && seen.size() < 2; ++ep) {
    env->Reset(ep, mochi::ErrorAssert{});
    env->WriteObservation({obs.data(), obs.size()}, mochi::ErrorAssert{});
    std::string const active = env->ActiveObjectPrefabs().at("cube");
    seen.insert(active);
    auto const actors = env->TaskObjectActors();
    ASSERT_EQ(actors.size(), 1u);
    mochi::Actor const* const actor = env->PhysicsScene().GetActor(actors[0].first);
    ASSERT_NE(actor, nullptr);
    mochi::Real3 const expectedSize = actor->GetAabbLocal(mochi::ErrorAssert{}).GetSize();
    float const expectedMass = static_cast<float>(actor->GetMass(mochi::ErrorAssert{}));
    std::size_t const expectedIdx = active == "cube" ? 0u : 1u;

    // one_hot
    EXPECT_EQ(obs[0], expectedIdx == 0 ? 1.0f : 0.0f);
    EXPECT_EQ(obs[1], expectedIdx == 1 ? 1.0f : 0.0f);
    // bbox_extents & scalar axes
    for (int k = 0; k < 3; ++k) {
      EXPECT_NEAR(obs[2 + k], static_cast<float>(expectedSize[k]), 1e-5f);
      EXPECT_NEAR(obs[5 + k], static_cast<float>(expectedSize[k]), 1e-5f);
    }
    // mass
    EXPECT_NEAR(obs[8], expectedMass, 1e-5f);
    // descriptor = [one_hot(2), bbox_xyz(3), mass(1)]
    EXPECT_EQ(obs[9], obs[0]);
    EXPECT_EQ(obs[10], obs[1]);
    EXPECT_EQ(obs[11], obs[2]);
    EXPECT_EQ(obs[12], obs[3]);
    EXPECT_EQ(obs[13], obs[4]);
    EXPECT_EQ(obs[14], obs[8]);
  }
  EXPECT_EQ(seen, (std::set<std::string>{"cube", "cube_heavy"}));
}

TEST_F(PrefabSelectionTest, RelativeThresholdTerminationScalesByActiveObjectBboxZ) {
  std::filesystem::path const dir = UniqueTempDir("rel_thresh");
  std::filesystem::path const scenePath = WriteMultiPrefabScene(dir);
  // Make a second cube that is 2x taller (0.10m vs 0.055m) so thresholdScaleFeature differentiates
  // them cleanly on the exact same scalar feature (`cube.bbox_z` vs `threshold * cube.bbox_z` or
  // `cube.mass` vs `threshold * cube.bbox_z`).
  std::filesystem::path const tallCube = dir / "cube_tall.superdex_prefab";
  std::ofstream{tallCube} << R"({
  "actors": {"rigid": [{
    "name": "cube_tall",
    "shape": "./cube_mesh.mochi.json",
    "scale": [0.05, 0.05, 0.10],
    "colliderType": "Box",
    "mass": 0.15,
    "contact": {"coulombFrictionCoefficient": 0.8}
  }]}
})";
  std::filesystem::path const tallScene = dir / "tall.superdex_scene";
  std::ofstream{tallScene} << R"({
  "metadata": {"name": "Relative threshold test scene"},
  "base": ")" << scenePath.filename().generic_string()
                           << R"(",
  "overrides": [
    {"at": "scene/spawnablePrefabs/cube_tall", "op": "Insert", "value": {"path": "./cube_tall.superdex_prefab"}}
  ]
})";
  // Termination compares `cube.bbox_x` against `0.75 * cube.bbox_z`:
  // - cube_heavy (0.055 x 0.055 x 0.055): 0.055 > 0.75 * 0.055 = 0.04125 -> Above fires (Success)!
  // - cube_tall  (0.050 x 0.050 x 0.100): 0.050 < 0.75 * 0.100 = 0.07500 -> Above does NOT fire!
  LabConfig cfg = MakeLab(
      dir,
      tallScene,
      SelectionObjectJson(R"(["cube_heavy", "cube_tall"])", "PerEpisode"),
      31,
      R"(,"terminations":[{"name":"width_over_height","feature":"cube.bbox_x","compare":"Above","threshold":0.75,"thresholdScaleFeature":"cube.bbox_z","success":true}])",
      R"([{"feature":"cube.bbox_x"},{"feature":"cube.bbox_z"}])",
      "rel.superdex_lab");
  ASSERT_FALSE(cfg.objects.empty());
  cfg.objects[0].prefabName = "cube_heavy";
  std::unique_ptr<TaskEnv> const env = Build(cfg, 0);
  ASSERT_NE(env, nullptr);

  std::vector<float> const zeroAct(static_cast<std::size_t>(env->Spec().action.Dim()), 0.0f);
  std::vector<float> obs(2, 0.0f);
  bool sawHeavySuccess = false;
  bool sawTallRunning = false;
  for (int64_t ep = 0; ep < 20 && !(sawHeavySuccess && sawTallRunning); ++ep) {
    env->Reset(ep, mochi::ErrorAssert{});
    env->WriteObservation({obs.data(), obs.size()}, mochi::ErrorAssert{});
    std::string const active = env->ActiveObjectPrefabs().at("cube");
    env->Step({zeroAct.data(), zeroAct.size()}, mochi::ErrorAssert{});
    if (active == "cube_heavy") {
      EXPECT_EQ(env->Result().outcome, TaskOutcome::Success)
          << "mass=" << obs[0] << " bbox_z=" << obs[1];
      sawHeavySuccess = true;
    } else if (active == "cube_tall") {
      EXPECT_EQ(env->Result().outcome, TaskOutcome::Running)
          << "mass=" << obs[0] << " bbox_z=" << obs[1];
      sawTallRunning = true;
    }
  }
  EXPECT_TRUE(sawHeavySuccess);
  EXPECT_TRUE(sawTallRunning);

  // Width != 1 thresholdScaleFeature is refused cleanly.
  cfg.terminations[0].thresholdScaleFeature = "cube.bbox_extents";
  EXPECT_EQ(Build(cfg, 0), nullptr);
}

TEST_F(PrefabSelectionTest, KeyedCandidatesSupportPerCandidatePoseFramePoseClassAndLabOverrides) {
  std::filesystem::path const dir = UniqueTempDir("keyed_cands");
  std::filesystem::path const scenePath = WriteMultiPrefabScene(dir);

  // Reusable base lab declaring typed keyed `candidates` (no parallel override map).
  std::filesystem::path const baseLab = dir / "generic_base.superdex_lab";
  std::ofstream{baseLab} << R"({
  "scene": ")" << scenePath.generic_string()
                         << R"(",
  "physicsHz": 200,
  "episodeS": 5.0,
  "objects": [{
    "name": "cube",
    "prefabName": "cube",
    "parentFromSpawn": {"translation": [0.007202777, 0.061583755, -0.107999702]},
    "randomization": [{
      "PrefabSelection": {
        "mode": "PerEpisode",
        "candidates": [
          {
            "prefabName": "cube",
            "poseClass": "tight_pose",
            "objectFrame": [0.0, 0.0, 0.01]
          },
          {
            "prefabName": "cube_heavy",
            "parentFromSpawn": {"translation": [0.01, 0.07, -0.10]},
            "poseClass": "wide_pose",
            "objectFrame": [0.0, 0.0, 0.02]
          }
        ]
      }
    }]
  }],
  "slots": {"hand": {"bot": "wuji", "gravityCompensated": false, "baseLink": "link_01_wrist"}},
  "controlHz": 20,
  "maxSteps": 4,
  "settleSteps": 0,
  "observations": [{"feature": "cube.translation_from_base"}, {"feature": "cube.translation_from_task_root"}],
  "actions": [{"controller": "hand"}],
  "poseClasses": {
    "tight_pose": {"posX": [0.0, 0.0]},
    "wide_pose": {"posX": [0.005, 0.005]}
  },
  "seed": 41
})";

  // Child lab inherits the reusable base and edits + inserts candidates through `labOverrides`
  // using the stable variant-type key `randomization/PrefabSelection/candidates/...`.
  std::filesystem::path const childLab = dir / "child_override.superdex_lab";
  std::ofstream{childLab} << R"({
  "base": "./generic_base.superdex_lab",
  "labOverrides": [
    {
      "at": "objects/cube/randomization/PrefabSelection/candidates/cube_heavy/parentFromSpawn/translation",
      "value": [0.02, 0.08, -0.09]
    },
    {
      "at": "objects/cube/randomization/PrefabSelection/candidates/block_red",
      "op": "Insert",
      "value": {"parentFromSpawn": {"translation": [0.03, 0.09, -0.08]}}
    }
  ]
})";
  LabConfig cfg;
  std::string err;
  ASSERT_TRUE(LoadLabFile(childLab.string(), cfg, err)) << err;
  std::unique_ptr<TaskEnv> const env = Build(cfg, 0);
  ASSERT_NE(env, nullptr);

  // Index-based path `#0` on keyed `randomization` is refused.
  std::filesystem::path const badIndexLab = dir / "bad_index.superdex_lab";
  std::ofstream{badIndexLab} << R"({
  "base": "./generic_base.superdex_lab",
  "labOverrides": [
    {
      "at": "objects/cube/randomization/#0/candidates/cube_heavy/parentFromSpawn/translation",
      "value": [0.02, 0.08, -0.09]
    }
  ]
})";
  LabConfig badCfg;
  std::string badErr;
  EXPECT_FALSE(LoadLabFile(badIndexLab.string(), badCfg, badErr));
  EXPECT_NE(badErr.find("named by key, not by index"), std::string::npos) << badErr;

  // Verify all 3 candidates (including inserted block_red) draw and receive their exact
  // per-candidate parentFromSpawn + poseClass + objectFrame!
  std::vector<float> obs(static_cast<std::size_t>(env->Spec().observation.Dim()), 0.0f);
  ASSERT_EQ(obs.size(), 6u);
  std::set<std::string> seen;
  for (int64_t ep = 0; ep < 30 && seen.size() < 3; ++ep) {
    env->Reset(ep, mochi::ErrorAssert{});
    env->WriteObservation({obs.data(), obs.size()}, mochi::ErrorAssert{});
    std::string const active = env->ActiveObjectPrefabs().at("cube");
    seen.insert(active);
    auto const actors = env->TaskObjectActors();
    ASSERT_EQ(actors.size(), 1u);
    mochi::Real3 const actorPos =
        env->PhysicsScene().GetActor(actors[0].first)->GetRootTransform().GetTranslation();
    mochi::Real3 const obsWorld{obs[3], obs[4], obs[5]};
    double const frameOffsetZ = obsWorld[2] - actorPos[2];
    if (active == "cube_heavy") {
      // Overridden translation [0.02, 0.08, -0.09] + wide_pose posX offset +0.005 = 0.025!
      EXPECT_NEAR(actorPos[0], 0.025, 1e-4);
      EXPECT_NEAR(actorPos[1], 0.080, 1e-4);
      EXPECT_NEAR(actorPos[2], -0.090, 1e-4);
      EXPECT_NEAR(frameOffsetZ, 0.02, 1e-4);
    } else if (active == "block_red") {
      EXPECT_NEAR(actorPos[0], 0.030, 1e-4);
      EXPECT_NEAR(actorPos[1], 0.090, 1e-4);
      EXPECT_NEAR(actorPos[2], -0.080, 1e-4);
      EXPECT_NEAR(frameOffsetZ, 0.00, 1e-4);
    } else if (active == "cube") {
      EXPECT_NEAR(actorPos[0], 0.007202777, 1e-4);
      EXPECT_NEAR(frameOffsetZ, 0.01, 1e-4);
    }
  }
  EXPECT_EQ(seen, (std::set<std::string>{"block_red", "cube", "cube_heavy"}));
}

TEST_F(
    PrefabSelectionTest,
    CrossFamilyCandidateSetSharedByTwoTaskFamiliesWithZeroDuplicateLintHits) {
  std::filesystem::path const dir = UniqueTempDir("cross_family");
  std::filesystem::path const baseScene = WriteMultiPrefabScene(dir);

  // Author the generic object candidate set ONCE in a composable scene fragment.
  std::filesystem::path const sharedObjectsScene = dir / "shared_objects.superdex_scene";
  std::ofstream{sharedObjectsScene} << R"({
  "metadata": {"name": "Reusable generic tabletop object set"},
  "base": ")" << baseScene.filename().generic_string()
                                    << R"(",
  "overrides": [
    {
      "at": "prefabCandidateSets/tabletop_blocks",
      "op": "Insert",
      "value": {
        "candidates": [
          {"prefabName": "cube", "objectFrame": [0.0, 0.0, 0.01]},
          {"prefabName": "cube_heavy", "parentFromSpawn": {"translation": [0.01, 0.07, -0.10]}},
          {"prefabName": "block_red"}
        ]
      }
    }
  ]
})";

  // Two distinct task-family bases (cannot inherit each other under depth-1 cap) share the single
  // scene candidate set by bare reference (pose lives on the scene candidates, zero duplicated
  // fields).
  std::string const bareSetObj =
      R"({"name":"cube","prefabName":"cube","randomization":[{"PrefabSelection":{"candidateSet":"tabletop_blocks","mode":"PerEpisode"}}]})";
  std::filesystem::path const familyAlpha = WriteLabJson(
      dir / "family_alpha.base.superdex_lab",
      sharedObjectsScene,
      bareSetObj,
      51,
      "",
      R"([{"feature":"cube.descriptor"}])");

  // Family Beta customizes one candidate's pose via a scene override through ApplyOverrides (no
  // parallel inline merge).
  std::filesystem::path const betaScene = dir / "beta_objects.superdex_scene";
  std::ofstream{betaScene} << R"({
  "metadata": {"name": "Family Beta scene override on shared candidate set"},
  "base": "./shared_objects.superdex_scene",
  "overrides": [
    {
      "at": "prefabCandidateSets/tabletop_blocks/candidates/cube_heavy/parentFromSpawn/translation",
      "value": [0.02, 0.08, -0.09]
    }
  ]
})";
  std::filesystem::path const familyBeta = WriteLabJson(
      dir / "family_beta.base.superdex_lab",
      betaScene,
      bareSetObj,
      52,
      "",
      R"([{"feature":"cube.bbox_max"},{"feature":"cube.mass"}])");

  // Run the real duplicate lint directly on both family bases: bare `candidateSet`
  // references produce 0 violations.
  auto const cleanAudit = superdex::lab::test::AuditLabFilesForDuplicates(
      {{"family_alpha.base.superdex_lab", familyAlpha},
       {"family_beta.base.superdex_lab", familyBeta}});
  EXPECT_TRUE(cleanAudit.violations.empty())
      << (cleanAudit.violations.empty() ? "" : cleanAudit.violations.front());

  // Contrasts: identical parentFromSpawn, PoseRandomization, or copy-pasted inline candidates
  // across two bases ARE caught by the real lint (only a bare set reference is trivial).
  for (
      auto const& [tag, dupJson] : std::initializer_list<std::pair<char const*, char const*>>{
          {"dup_pose",
           R"({"objects":[{"name":"cube","prefabName":"cube","parentFromSpawn":{"translation":[0.01,0.06,-0.10]},"randomization":[{"PrefabSelection":{"candidateSet":"tabletop_blocks","mode":"PerEpisode"}}]}]})"},
          {"dup_rand",
           R"({"objects":[{"name":"cube","prefabName":"cube","randomization":[{"PrefabSelection":{"candidateSet":"tabletop_blocks"}},{"PoseRandomization":{"domainRandomizationClass":"obj"}}]}]})"},
          {"copy",
           R"({"objects":[{"name":"cube","prefabName":"cube","randomization":[{"PrefabSelection":{"candidates":[{"prefabName":"cube"}]}}]}]})"},
      }) {
    std::string const aName = std::string(tag) + "_a.base.superdex_lab";
    std::string const bName = std::string(tag) + "_b.base.superdex_lab";
    std::ofstream{dir / aName} << dupJson;
    std::ofstream{dir / bName} << dupJson;
    EXPECT_FALSE(
        superdex::lab::test::AuditLabFilesForDuplicates(
            {{aName, dir / aName}, {bName, dir / bName}})
            .violations.empty())
        << tag;
  }

  // Both families build, pool all 3 candidates from the shared set, and Beta applies its scene
  // override on `cube_heavy`.
  for (std::filesystem::path const& path : {familyAlpha, familyBeta}) {
    LabConfig cfg;
    std::string err;
    ASSERT_TRUE(LoadLabFile(path.string(), cfg, err)) << err;
    std::unique_ptr<TaskEnv> const env = Build(cfg, 0);
    ASSERT_NE(env, nullptr);
    ASSERT_EQ(env->InactiveTaskObjectActors().size(), 2u);
    std::set<std::string> seen;
    for (int64_t ep = 0; ep < 25 && seen.size() < 3; ++ep) {
      env->Reset(ep, mochi::ErrorAssert{});
      std::string const active = env->ActiveObjectPrefabs().at("cube");
      seen.insert(active);
      if (path == familyBeta && active == "cube_heavy") {
        auto const pos = env->PhysicsScene()
                             .GetActor(env->TaskObjectActors()[0].first)
                             ->GetRootTransform()
                             .GetTranslation();
        EXPECT_NEAR(pos[0], 0.02, 1e-4);
        EXPECT_NEAR(pos[1], 0.08, 1e-4);
        EXPECT_NEAR(pos[2], -0.09, 1e-4);
      }
    }
    EXPECT_EQ(seen, (std::set<std::string>{"block_red", "cube", "cube_heavy"}));
  }

  // Combining `candidateSet` with inline `candidates` is refused cleanly (no second merge engine).
  std::filesystem::path const badMergeLab = dir / "bad_merge.superdex_lab";
  std::ofstream{badMergeLab} << R"({
  "base": "./family_alpha.base.superdex_lab",
  "labOverrides": [
    {"at": "objects/cube/randomization/PrefabSelection/candidates/cube_heavy",
     "op": "Insert",
     "value": {"poseClass": "p"}}
  ]
})";
  LabConfig badMergeCfg;
  std::string badMergeErr;
  EXPECT_FALSE(LoadLabFile(badMergeLab.string(), badMergeCfg, badMergeErr));
  EXPECT_NE(badMergeErr.find("candidateSet may not be combined"), std::string::npos) << badMergeErr;

  // Unknown candidateSet fails cleanly at TaskEnv::Create.
  std::filesystem::path const badSetLab = dir / "bad_set.superdex_lab";
  std::ofstream{badSetLab} << R"({
  "base": "./family_alpha.base.superdex_lab",
  "labOverrides": [
    {"at": "objects/cube/randomization/PrefabSelection/candidateSet", "value": "no_such_set"}
  ]
})";
  LabConfig badCfg;
  std::string badErr;
  ASSERT_TRUE(LoadLabFile(badSetLab.string(), badCfg, badErr)) << badErr;
  EXPECT_EQ(Build(badCfg, 0), nullptr);

  // Scene candidateSet referencing a prefab not in `spawnablePrefabs` is refused at scene load.
  std::filesystem::path const badCandScene = dir / "bad_cand_scene.superdex_scene";
  std::ofstream{badCandScene} << R"({
  "metadata": {"name": "Invalid candidateSet prefab"},
  "base": ")" << baseScene.filename().generic_string()
                              << R"(",
  "overrides": [
    {"at": "prefabCandidateSets/bad_set", "op": "Insert", "value": {
      "candidates": [{"prefabName": "not_in_spawnable_prefabs"}]
    }}
  ]
})";
  mochi::Error badCandErr;
  (void)superdex::robotics::LoadBotScenePrefabFromFile(badCandScene.string(), badCandErr);
  EXPECT_FALSE(badCandErr.IsOK());
  EXPECT_NE(
      std::string_view{badCandErr.GetDescription()}.find("not in spawnablePrefabs"),
      std::string_view::npos)
      << badCandErr.GetDescription();
}

// Derived <object>.mass and <object>.descriptor must reflect startup and reset body.mass DR on
// both non-pooled and PerEpisode pooled objects (never staying at the pre-DR nominal mass).
TEST_F(PrefabSelectionTest, DerivedMassAndDescriptorReflectStartupAndResetMassDr) {
  std::filesystem::path const dir = UniqueTempDir("mass_dr");
  std::filesystem::path const scenePath = WriteMultiPrefabScene(dir);

  auto const runCase = [&](std::string const& tag, std::string const& temporal, bool pooled) {
    SCOPED_TRACE(tag);
    std::string const objJson = pooled
        ? SelectionObjectJson(R"(["cube", "cube_heavy"])", "PerEpisode")
        : NominalObjectJson();
    LabConfig const cfg = MakeLab(
        dir,
        scenePath,
        objJson,
        31,
        R"(,"dr":[{"key":"dr/task/object_mass_com","target":"spawn/cube","temporal":")" + temporal +
            R"(","distribution":["uniform_box",[0.35,0.0,0.0,0.0],[0.85,0.0,0.0,0.0]]}])",
        R"([{"feature":"cube.mass"},{"feature":"cube.descriptor"}])",
        tag + ".superdex_lab");
    std::unique_ptr<TaskEnv> const env = Build(cfg, 0);
    ASSERT_NE(env, nullptr);

    // Derive both nominal masses directly from the authored prefab specs & Mochi's s^3 scaling:
    // - cube.superdex_prefab: unit cube mesh at scale 0.054 with density 762.0789513793629 kg/m^3.
    // - cube_heavy.superdex_prefab: authored mass 0.15 at scale 0.055 (0.15 * 0.055^3).
    constexpr float kCubeDensity = 762.0789513793629f;
    constexpr float kCubeScale = 0.054f;
    constexpr float cubeNominalMass = kCubeDensity * kCubeScale * kCubeScale * kCubeScale;
    constexpr float kCubeHeavyAuthoredMass = 0.15f;
    constexpr float kCubeHeavyScale = 0.055f;
    constexpr float cubeHeavyNominalMass =
        kCubeHeavyAuthoredMass * kCubeHeavyScale * kCubeHeavyScale * kCubeHeavyScale;

    auto const dim = static_cast<std::size_t>(env->Spec().observation.Dim());
    std::vector<float> obs(dim, 0.0f);
    std::set<std::string> seenPrefabs;
    std::map<std::string, std::set<int>> distinctMassMicroByPrefab;
    for (int64_t ep = 0; ep < 12; ++ep) {
      env->Reset(ep, mochi::ErrorAssert{});
      env->WriteObservation({obs.data(), obs.size()}, mochi::ErrorAssert{});
      auto const active = env->TaskObjectActors();
      ASSERT_EQ(active.size(), 1u);
      mochi::Actor const* const actor = env->PhysicsScene().GetActor(active[0].first);
      ASSERT_NE(actor, nullptr);
      float const liveMass = static_cast<float>(actor->GetMass(mochi::ErrorAssert{}));
      std::string const prefab = env->ActiveObjectPrefabs().at("cube");
      // dr/task/object_mass_com scales nominal mass by U(0.35, 0.85), so liveMass must stay inside
      // that scale band and match both <object>.mass and the mass tail of <object>.descriptor.
      float const nominalMass = prefab == "cube" ? cubeNominalMass : cubeHeavyNominalMass;
      EXPECT_LT(liveMass, nominalMass * 0.90f) << "episode " << ep << " prefab=" << prefab;
      EXPECT_GT(liveMass, nominalMass * 0.30f) << "episode " << ep << " prefab=" << prefab;
      EXPECT_NEAR(obs[0], liveMass, 1e-6f) << "episode " << ep << " <object>.mass stale";
      EXPECT_NEAR(obs.back(), liveMass, 1e-6f) << "episode " << ep << " descriptor mass stale";
      seenPrefabs.insert(prefab);
      distinctMassMicroByPrefab[prefab].insert(static_cast<int>(std::lround(liveMass * 1e7f)));
    }
    if (pooled) {
      EXPECT_EQ(seenPrefabs, (std::set<std::string>{"cube", "cube_heavy"}));
    }
    if (temporal == "reset") {
      EXPECT_GT(distinctMassMicroByPrefab["cube"].size(), 1u);
      EXPECT_GT(distinctMassMicroByPrefab["cube_heavy"].size(), 1u);
    }
  };

  runCase("startup_single", "startup", false);
  runCase("startup_pooled", "startup", true);
  runCase("reset_pooled", "reset", true);
}

// Startup dr/task/object_size_scale (prefab edit before ReadObjectIntrinsicMetrics) must scale
// derived <object>.bbox_extents and <object>.descriptor extents for pooled PerEpisode objects.
TEST_F(PrefabSelectionTest, DerivedBboxExtentsReflectStartupSizeScaleDr) {
  std::filesystem::path const dir = UniqueTempDir("size_scale_dr");
  std::filesystem::path const scenePath = WriteMultiPrefabScene(dir);
  auto const buildAndReadExtents = [&](std::string const& tag, std::string const& drBlock) {
    LabConfig const cfg = MakeLab(
        dir,
        scenePath,
        SelectionObjectJson(R"(["cube", "cube_heavy"])", "PerEpisode"),
        37,
        R"(,"dr":[)" + drBlock + "]",
        R"([{"feature":"cube.bbox_extents"},{"feature":"cube.descriptor"}])",
        tag + ".superdex_lab");
    std::unique_ptr<TaskEnv> env = Build(cfg, 0);
    if (env == nullptr) {
      ADD_FAILURE() << "TaskEnv::Create returned null for " << tag;
      return std::vector<float>{};
    }
    env->Reset(0, mochi::ErrorAssert{});
    std::vector<float> obs(static_cast<std::size_t>(env->Spec().observation.Dim()), 0.0f);
    env->WriteObservation({obs.data(), obs.size()}, mochi::ErrorAssert{});
    return obs;
  };
  std::vector<float> const nominal = buildAndReadExtents("nominal", "");
  std::vector<float> const scaled = buildAndReadExtents(
      "scaled",
      R"({"key": "dr/task/object_size_scale", "target": "spawn/cube",
          "temporal": "startup", "distribution": ["constant", 2.0]})");
  ASSERT_EQ(nominal.size(), scaled.size());
  ASSERT_GE(nominal.size(), 9u);
  for (std::size_t k = 0; k < 3; ++k) {
    EXPECT_GT(nominal[k], 0.01f);
    EXPECT_NEAR(scaled[k], nominal[k] * 2.0f, 1e-4f) << "bbox_extents[" << k << "]";
    EXPECT_NEAR(scaled[3 + 2 + k], nominal[3 + 2 + k] * 2.0f, 1e-4f)
        << "descriptor bbox[" << k << "]";
  }
}

// spawn/<obj>/links/<glob> DR on a pooled PerEpisode articulated object must reach every pooled
// candidate (including k >= 1), not only candidate 0.
TEST_F(PrefabSelectionTest, PooledArticulatedLinksDrReachesAllCandidates) {
  std::filesystem::path const dir = UniqueTempDir("pooled_art_links_dr");
  std::filesystem::path const assets = WriteAssetsRootAndCubeMesh(dir);
  auto const writeArt = [&](std::string const& name) {
    std::ofstream{dir / (name + ".superdex_prefab")} << R"({
  "actors": {"articulated": [{
    "name": ")" << name << R"(",
    "joints": [
      {"name": "root_joint", "type": "Free"},
      {"name": "child_joint", "type": "Spherical"}
    ],
    "links": [
      {"name": "root_link", "parentLink": -1, "shape": "./cube_mesh.mochi.json",
       "scale": [0.03, 0.03, 0.03], "colliderType": "Box", "density": 500.0},
      {"name": "child_link", "parentLink": 0, "shape": "./cube_mesh.mochi.json",
       "scale": [0.02, 0.02, 0.02], "colliderType": "Box", "density": 500.0}
    ]
  }]}
})";
  };
  writeArt("art_a");
  writeArt("art_b");

  std::filesystem::path const scenePath = dir / "multi_art_links.superdex_scene";
  std::ofstream{scenePath} << R"({
  "metadata": {"name": "Wuji multi-articulated links DR test scene"},
  "base": "@tasks/wuji_reorient/wuji_reorient.superdex_scene",
  "overrides": [
    {"at": "scene/spawnablePrefabs/art_a", "op": "Insert", "value": {"path": "./art_a.superdex_prefab"}},
    {"at": "scene/spawnablePrefabs/art_b", "op": "Insert", "value": {"path": "./art_b.superdex_prefab"}}
  ]
})";
  std::string const extraJson = R"(,
  "dr": [
    {"key": "dr/robot/fingertip_friction", "target": "spawn/cube/links/*",
     "temporal": "reset", "distribution": ["constant", 1.75]}
  ])";
  LabConfig cfg = MakeLab(
      dir, scenePath, SelectionObjectJson(R"(["art_a", "art_b"])", "PerEpisode"), 41, extraJson);
  cfg.objects[0].prefabName = "art_a";
  std::unique_ptr<TaskEnv> const env = Build(cfg, 0);
  ASSERT_NE(env, nullptr);

  std::set<std::string> verifiedPrefabs;
  for (int64_t ep = 0; ep < 10; ++ep) {
    env->Reset(ep, mochi::ErrorAssert{});
    std::string const activePrefab = env->ActiveObjectPrefabs().at("cube");
    auto const activeActors = env->TaskObjectActors();
    ASSERT_EQ(activeActors.size(), 1u);
    mochi::Actor const* const art = env->PhysicsScene().GetActor(activeActors[0].first);
    ASSERT_NE(art, nullptr);
    auto const links = art->GetNestedLinkActors(mochi::ErrorAssert{});
    ASSERT_EQ(links.size(), 2u);
    for (mochi::ActorHandle const linkHandle : links) {
      mochi::Actor const* const link = env->PhysicsScene().GetActor(linkHandle);
      ASSERT_NE(link, nullptr);
      EXPECT_NEAR(
          static_cast<double>(
              link->GetContactParams(mochi::ErrorAssert{}).coulombFrictionCoefficient),
          1.75,
          1e-5)
          << "prefab=" << activePrefab << " link=" << link->GetName();
    }
    verifiedPrefabs.insert(activePrefab);
  }
  EXPECT_EQ(verifiedPrefabs, (std::set<std::string>{"art_a", "art_b"}));
}

// scene/<glob> fixture DR must exclude all parked pooled candidates (__pool_0..K-1) so fixture
// randomization never modifies or moves parked pooled actors.
TEST_F(PrefabSelectionTest, SceneFixtureDrExcludesParkedPooledCandidates) {
  std::filesystem::path const dir = UniqueTempDir("scene_fixture_excludes_pool");
  mochi::Error status;
  std::filesystem::path const assets = superdex::lab::test::SuperdexAssets(status);
  ASSERT_TRUE(status.IsOK()) << status.GetDescription();
  std::filesystem::copy_file(
      assets / "prefabs/simple_shapes/cube/collision/cube_mesh.mochi.json",
      dir / "cube_mesh.mochi.json",
      std::filesystem::copy_options::overwrite_existing);
  std::ofstream{dir / "base_with_fixture.mochi_scene"} << R"({
  "actors": {"rigid": [{
    "name": "fixture_block",
    "static": true,
    "shape": "./cube_mesh.mochi.json",
    "scale": [0.2, 0.2, 0.02],
    "colliderType": "Box",
    "rootTransform": {"translation": [0.0, 0.0, -0.5]}
  }]}
})";
  std::filesystem::path const baseMultiScene = WriteMultiPrefabScene(dir);
  std::filesystem::path const scenePath = dir / "pooled_with_fixture.superdex_scene";
  std::ofstream{scenePath} << R"({
  "metadata": {"name": "Pooled object with scene fixture"},
  "base": "./)" << baseMultiScene.filename().generic_string()
                           << R"(",
  "overrides": [
    {"at": "scene/baseScene", "value": "./base_with_fixture.mochi_scene"}
  ]
})";
  std::string const extraJson = R"(,
  "events": [
    {"name": "fixture_friction", "kind": "randomize_field",
     "params": {"field": "contact.coulombFrictionCoefficient", "target": "scene/*",
                "distribution": ["constant", 2.25]}}
  ])";
  LabConfig const cfg = MakeLab(
      dir,
      scenePath,
      SelectionObjectJson(R"(["cube", "cube_heavy"])", "PerEpisode"),
      43,
      extraJson);
  std::unique_ptr<TaskEnv> const env = Build(cfg, 0);
  ASSERT_NE(env, nullptr);

  env->Reset(0, mochi::ErrorAssert{});
  mochi::Scene const& scene = env->PhysicsScene();
  mochi::Actor const* fixture = nullptr;
  scene.ForEachActor([&](mochi::Actor const* a) {
    if (a != nullptr && std::string_view{a->GetName()} == "scene/fixture_block") {
      fixture = a;
    }
  });
  ASSERT_NE(fixture, nullptr);
  EXPECT_NEAR(
      static_cast<double>(
          fixture->GetContactParams(mochi::ErrorAssert{}).coulombFrictionCoefficient),
      2.25,
      1e-5);
  auto const expectNotFixtureFriction = [&](mochi::ActorHandle h, char const* kind) {
    mochi::Actor const* const actor = scene.GetActor(h);
    ASSERT_NE(actor, nullptr);
    EXPECT_NE(
        static_cast<double>(
            actor->GetContactParams(mochi::ErrorAssert{}).coulombFrictionCoefficient),
        2.25)
        << kind << " pooled actor touched by scene/* DR: " << actor->GetName();
  };
  for (auto const& [act, _] : env->TaskObjectActors()) {
    expectNotFixtureFriction(act, "active");
  }
  auto const inactive = env->InactiveTaskObjectActors();
  ASSERT_EQ(inactive.size(), 1u);
  for (mochi::ActorHandle const parked : inactive) {
    expectNotFixtureFriction(parked, "parked");
  }
}

// If ApplyReset fails inside ApplyDR (e.g., non-positive mass ratio), parked pooled candidates
// must still be re-pinned before returning the reset error so they never fall under gravity.
TEST_F(PrefabSelectionTest, ApplyDrFailureStillRepinsParkedCandidates) {
  std::filesystem::path const dir = UniqueTempDir("apply_dr_fail_repin");
  std::filesystem::path const scenePath = WriteMultiPrefabScene(dir);
  std::string const extraJson = R"(,
  "dr": [
    {"key": "dr/task/object_mass_com", "target": "spawn/cube", "temporal": "reset",
     "distribution": ["uniform_box", [0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]}
  ])";
  LabConfig const cfg = MakeLab(
      dir,
      scenePath,
      SelectionObjectJson(R"(["cube", "cube_heavy"])", "PerEpisode"),
      47,
      extraJson);
  std::unique_ptr<TaskEnv> const env = Build(cfg, 0);
  ASSERT_NE(env, nullptr);

  mochi::Error resetErr;
  env->Reset(0, resetErr);
  ASSERT_FALSE(resetErr.IsOK());
  // Confirm the failure occurred inside ApplyDR -> ApplyReset (BodyMassCom::Write), not earlier.
  EXPECT_NE(
      std::string_view(resetErr.GetDescription()).find("mass ratio is not positive"),
      std::string_view::npos)
      << "unexpected reset error: " << resetErr.GetDescription();

  auto const inactive = env->InactiveTaskObjectActors();
  ASSERT_EQ(inactive.size(), 1u);
  mochi::Scene& scene = env->PhysicsScene();
  mochi::Actor* const parked = scene.GetActor(inactive[0]);
  ASSERT_NE(parked, nullptr);
  auto const posBefore = parked->GetRootTransform().GetTranslation();
  EXPECT_LE(static_cast<double>(posBefore[2]), -90.0);

  // Measure full 3D drift (wuji_reorient is Y-up so gravity acts along -Y, not -Z).
  for (int step = 0; step < 10; ++step) {
    scene.Step(0.005);
  }
  auto const posAfter = parked->GetRootTransform().GetTranslation();
  auto const dist3 = [](mochi::Real3 const& a, mochi::Real3 const& b) {
    double const dx = static_cast<double>(a[0]) - static_cast<double>(b[0]);
    double const dy = static_cast<double>(a[1]) - static_cast<double>(b[1]);
    double const dz = static_cast<double>(a[2]) - static_cast<double>(b[2]);
    return std::sqrt(dx * dx + dy * dy + dz * dz);
  };
  double const drift = dist3(posAfter, posBefore);
  EXPECT_LE(drift, 1e-6) << "parked actor drifted under gravity after ApplyDR failure";

  // Control: clearing boundary conditions must let the parked actor actually fall under gravity.
  parked->ClearBoundaryConditions();
  for (int step = 0; step < 10; ++step) {
    scene.Step(0.005);
  }
  auto const posUnpinned = parked->GetRootTransform().GetTranslation();
  double const unpinnedDrop = dist3(posUnpinned, posAfter);
  EXPECT_GT(unpinnedDrop, 1e-3) << "unpinned parked actor did not fall under scene gravity";
}

// A mixed task object containing both an articulated body and a separate dynamic rigid actor must
// include both the articulated links and the rigid actor in <object>.mass and
// <object>.bbox_extents.
TEST_F(PrefabSelectionTest, MixedArticulatedAndRigidObjectIncludesAllActorsInDerivedMassAndBbox) {
  std::filesystem::path const dir = UniqueTempDir("mixed_art_rigid_metrics");
  std::filesystem::path const assets = WriteAssetsRootAndCubeMesh(dir);
  std::ofstream{dir / "mixed.superdex_prefab"} << R"({
  "actors": {
    "articulated": [{
      "name": "mixed_art",
      "joints": [
        {"name": "root_joint", "type": "Free"},
        {"name": "child_joint", "type": "Spherical"}
      ],
      "links": [
        {"name": "root_link", "parentLink": -1, "shape": "./cube_mesh.mochi.json",
         "shapeScale": [0.03, 0.03, 0.03], "colliderType": "Box", "density": 500.0},
        {"name": "child_link", "parentLink": 0, "shape": "./cube_mesh.mochi.json",
         "shapeScale": [0.02, 0.02, 0.02], "colliderType": "Box", "density": 500.0}
      ]
    }],
    "rigid": [{
      "name": "extra_weight",
      "shape": "./cube_mesh.mochi.json",
      "scale": [0.20, 0.04, 0.04],
      "colliderType": "Box",
      "density": 2000.0
    }]
  }
})";
  std::filesystem::path const scenePath = dir / "mixed_scene.superdex_scene";
  std::ofstream{scenePath} << R"({
  "metadata": {"name": "Mixed articulated+rigid task object scene"},
  "base": "@tasks/wuji_reorient/wuji_reorient.superdex_scene",
  "overrides": [
    {"at": "scene/spawnablePrefabs/mixed", "op": "Insert", "value": {"path": "./mixed.superdex_prefab"}}
  ]
})";
  LabConfig const cfg = MakeLab(
      dir,
      scenePath,
      R"({"name":"cube","prefabName":"mixed","parentFromSpawn":{"translation":[0.007202777,0.061583755,-0.107999702]}})",
      53,
      "",
      R"([{"feature":"cube.mass"},{"feature":"cube.bbox_extents"}])",
      "mixed.superdex_lab");
  std::unique_ptr<TaskEnv> const env = Build(cfg, 0);
  ASSERT_NE(env, nullptr);
  env->Reset(0, mochi::ErrorAssert{});

  std::vector<float> obs(static_cast<std::size_t>(env->Spec().observation.Dim()), 0.0f);
  env->WriteObservation({obs.data(), obs.size()}, mochi::ErrorAssert{});

  // Compute expected total mass from both articulated links AND the companion rigid actor.
  mochi::Scene const& scene = env->PhysicsScene();
  double linksMass = 0.0;
  double rigidMass = 0.0;
  for (auto const& [handle, _] : env->TaskObjectActors()) {
    mochi::Actor const* const actor = scene.GetActor(handle);
    ASSERT_NE(actor, nullptr);
    if (actor->GetType() == mochi::ActorType::Articulated) {
      for (mochi::ActorHandle const lh : actor->GetNestedLinkActors(mochi::ErrorAssert{})) {
        linksMass += static_cast<double>(scene.GetActor(lh)->GetMass(mochi::ErrorAssert{}));
      }
    } else {
      rigidMass += static_cast<double>(actor->GetMass(mochi::ErrorAssert{}));
    }
  }
  ASSERT_GT(linksMass, 0.0);
  ASSERT_GT(rigidMass, 0.0);
  EXPECT_NEAR(obs[0], static_cast<float>(linksMass + rigidMass), 1e-5f);
  EXPECT_GT(obs[0], static_cast<float>(linksMass * 1.5));
  // Companion rigid actor sits at +0.20 m along x, so x-extent must exceed 0.15 m (links alone <
  // 0.05 m).
  EXPECT_GT(obs[1], 0.15f);
}

} // namespace
