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

#include <gtest/gtest.h>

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

/* Writes a scene inheriting wuji_reorient.superdex_scene and adding extra OSS spawnablePrefabs via
   scene overrides (zero new asset types). */
std::filesystem::path WriteMultiPrefabScene(std::filesystem::path const& dir) {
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
  std::filesystem::copy_file(
      assets / "prefabs/simple_shapes/cube/collision/cube_mesh.mochi.json",
      dir / "cube_mesh.mochi.json",
      std::filesystem::copy_options::overwrite_existing);
  std::filesystem::path const heavyCube = dir / "cube_heavy.superdex_prefab";
  std::ofstream{heavyCube} << R"({
  "actors": {"rigid": [{
    "name": "cube_heavy",
    "shape": "./cube_mesh.mochi.json",
    "scale": [0.055, 0.055, 0.055],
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

LabConfig MakeLab(
    std::filesystem::path const& dir,
    std::filesystem::path const& scenePath,
    std::string const& objectJson,
    int seed = 7,
    std::string const& extraJson = "") {
  std::filesystem::path const labPath = dir / "test.superdex_lab";
  std::ofstream{labPath} << R"({
  "scene": ")" << scenePath.generic_string()
                         << R"(",
  "physicsHz": 200,
  "episodeS": 5.0,
  "objects": [)" << objectJson
                         << R"(],
  "slots": {"hand": {"bot": "wuji", "gravityCompensated": false, "baseLink": "link_01_wrist"}},
  "controlHz": 20,
  "maxSteps": 10,
  "settleSteps": 0,
  "observations": [
    {"feature": "hand.joints"},
    {"feature": "cube.translation_from_base"},
    {"feature": "cube.rotation_from_base.quat"}
  ],
  "actions": [{"controller": "hand"}],
  "seed": )" << seed << extraJson
                         << R"(
})";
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
    EXPECT_EQ(active.size(), 1u);
    mochi::Actor const* const actor = env.PhysicsScene().GetActor(active[0].first);
    EXPECT_NE(actor, nullptr);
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
  mochi::Error status;
  std::filesystem::path const assets = superdex::lab::test::SuperdexAssets(status);
  ASSERT_TRUE(status.IsOK()) << status.GetDescription();
  std::ofstream{dir / ".superdex_root"} << R"({
  "@bots": ")" << (assets / "bots").generic_string()
                                        << R"(",
  "@tasks": ")" << (assets / "tasks").generic_string()
                                        << R"(",
  "@prefabs": ")" << (assets / "prefabs").generic_string()
                                        << R"("
})";
  std::filesystem::copy_file(
      assets / "prefabs/simple_shapes/cube/collision/cube_mesh.mochi.json",
      dir / "cube_mesh.mochi.json",
      std::filesystem::copy_options::overwrite_existing);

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

} // namespace
