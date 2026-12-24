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
#include "test_helpers.h"

#include <superdex_lab/robots.h>
#include <superdex_lab/task_env_config.h>

#include <superdex_robotics/utils/bot_overrides.h>

#include <mochi_core/utils/error.h>
#include <mochi_core/utils/file_utils.h>
#include <mochi_physics/mochi_physics.h>

#include <gtest/gtest.h>
#include <picojson/picojson.h>

#include <array>
#include <filesystem>
#include <fstream>
#include <limits>
#include <optional>
#include <set>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

using namespace superdex::lab;
namespace robotics = superdex::robotics;

namespace {

using test::WriteLabFile;

std::filesystem::path StageWritableCopy(
    std::filesystem::path const& source,
    std::string const& relativeDestination) {
  std::ifstream in{source, std::ios::binary};
  EXPECT_TRUE(in.is_open()) << "cannot open " << source;
  std::string const bytes{std::istreambuf_iterator<char>{in}, std::istreambuf_iterator<char>{}};
  EXPECT_FALSE(in.bad()) << "cannot read " << source;
  return WriteLabFile(relativeDestination, bytes);
}

/* Makes `dir` the current directory while it lives. */
class CurrentDirectoryAt {
 public:
  explicit CurrentDirectoryAt(std::filesystem::path const& dir)
      : _old{std::filesystem::current_path()} {
    std::filesystem::current_path(dir);
  }
  CurrentDirectoryAt(CurrentDirectoryAt const&) = delete;
  CurrentDirectoryAt& operator=(CurrentDirectoryAt const&) = delete;
  ~CurrentDirectoryAt() {
    std::filesystem::current_path(_old);
  }

 private:
  std::filesystem::path _old;
};

std::string const kFiles = R"("scene": "a.mochi_bot_scene", "task": "a.mochi_bot_task")";
// The files, with slot "arm" of the bot scene choosing bot "robot".
std::string const kScene = kFiles + R"(, "slots": {"arm": {"bot": "robot"}})";

TEST(LabFileTest, LoadsEveryField) {
  std::string const task =
      (std::filesystem::temp_directory_path() / "abs/lift.mochi_bot_task").generic_string();
  std::filesystem::path const path = WriteLabFile("full.superdex_lab", R"({
    "metadata": {"name": "lift", "description": "notes"},
    "scene": "scenes/lift.mochi_bot_scene",
    "task": ")" + task + R"(",
    "slots": {"left": {"bot": "left_arm", "jointInputsAtReset": "measured"}},
    "controlHz": 20, "maxSteps": 150, "settleSteps": 4, "resetSettleSteps": 3,
    "observations": [{"feature": "arm.joints"}, {"name": "b", "feature": "block.translation_from_arm.tcp"}],
    "actions": [{"controller": "arm", "deltaFrom": "measured", "maxStep": [0.05, 0.4]},
                {"controller": "hand"}],
    "poseClasses": {"lift": {"posX": [-0.05, 0.05], "yaw": [-1, 1]},
                    "spun": {"uniformRotation": true}},
    "taskCriteriaAt": "decision",
    "seed": 7
  })");
  LabConfig config;
  std::string error;

  ASSERT_TRUE(LoadLabFile(path.string(), config, error)) << error;

  EXPECT_EQ(config.metadata.description.c_str(), std::string{"notes"});
  EXPECT_EQ(
      config.botScene,
      (path.parent_path() / "scenes/lift.mochi_bot_scene").lexically_normal().string());
  EXPECT_EQ(config.task, task);
  EXPECT_EQ(config.slots.size(), 1u);
  EXPECT_EQ(config.slots.at("left").bot, "left_arm");
  EXPECT_EQ(config.slots.at("left").jointInputsAtReset, "measured");
  EXPECT_EQ(config.maxSteps, 150);
  EXPECT_EQ(config.settleSteps, 4);
  EXPECT_EQ(config.resetSettleSteps, 3);
  EXPECT_EQ(config.observation[0].name, "arm.joints");
  EXPECT_EQ(config.observation[1].name, "b");
  EXPECT_EQ(config.actions.size(), 2u);
  EXPECT_EQ(config.poseClasses.at("lift").posX[1], 0.05);
  EXPECT_EQ(config.poseClasses.at("lift").posY[1], 0.0);
  EXPECT_EQ(config.poseClasses.at("lift").yaw[0], -1.0);
  EXPECT_FALSE(config.poseClasses.at("lift").uniformRotation);
  EXPECT_TRUE(config.poseClasses.at("spun").uniformRotation);
  EXPECT_EQ(config.taskCriteriaAt, "decision");
  EXPECT_EQ(config.seed, 7u);
  EXPECT_EQ(config.source, path.string());
}

// `entities` and a termination's `thresholds` load as written.
TEST(LabFileTest, LoadsEntitiesAndPerValueThresholds) {
  std::filesystem::path const path = WriteLabFile("entities.superdex_lab", "{" + kScene + R"(,
    "entities": {"knob": "Knob_M8_50mm_4273T84/knob", "foam2": "scene/Foam2___Actor"},
    "terminations": [{"name": "knob_outside", "feature": "knob.horizontal_offset_from_foam2",
                      "compare": "AtLeast", "thresholds": [0.3025, 0.4525]}]
  })");
  LabConfig config;
  std::string error;

  ASSERT_TRUE(LoadLabFile(path.string(), config, error)) << error;

  EXPECT_EQ(
      config.entities,
      (std::unordered_map<std::string, std::string>{
          {"knob", "Knob_M8_50mm_4273T84/knob"}, {"foam2", "scene/Foam2___Actor"}}));
  ASSERT_EQ(config.terminations.size(), 1u);
  EXPECT_EQ(config.terminations[0].thresholds, (std::vector<float>{0.3025f, 0.4525f}));
  EXPECT_FALSE(config.terminations[0].timeOut);
}

// A termination's `timeOut` loads as written; it is off unless the lab sets it.
TEST(LabFileTest, LoadsATerminationsTimeOut) {
  std::filesystem::path const path = WriteLabFile("time_out.superdex_lab", "{" + kScene + R"(,
    "terminations": [{"name": "segment_done", "feature": "traj.done", "compare": "Above",
                      "threshold": 0.5, "timeOut": true},
                     {"name": "arm_fault", "feature": "arm.fault", "compare": "Above",
                      "threshold": 0.5}]
  })");
  LabConfig config;
  std::string error;

  ASSERT_TRUE(LoadLabFile(path.string(), config, error)) << error;

  ASSERT_EQ(config.terminations.size(), 2u);
  EXPECT_TRUE(config.terminations[0].timeOut);
  EXPECT_FALSE(config.terminations[1].timeOut);
}

// A termination's `success` loads as written and is off unless the lab sets it; a resolved dump
// writes it only when on, so the dumps of labs without it do not change. A termination is not
// both a time-out and a success.
TEST(LabFileTest, LoadsATerminationsSuccessAndRefusesItWithATimeOut) {
  std::string const terminations = R"(,
    "terminations": [{"name": "plan_won", "feature": "plan.won", "compare": "Above",
                      "threshold": 0.5, "success": true},
                     {"name": "arm_fault", "feature": "arm.fault", "compare": "Above",
                      "threshold": 0.5}]
  })";
  std::filesystem::path const path =
      WriteLabFile("success.superdex_lab", "{" + kScene + terminations);
  LabConfig config;
  std::string error;

  ASSERT_TRUE(LoadLabFile(path.string(), config, error)) << error;

  ASSERT_EQ(config.terminations.size(), 2u);
  EXPECT_TRUE(config.terminations[0].success);
  EXPECT_FALSE(config.terminations[0].timeOut);
  EXPECT_FALSE(config.terminations[1].success);
  std::string const dump = DumpLabConfig(config);
  std::size_t const first = dump.find(R"("success": true)");
  EXPECT_NE(first, std::string::npos) << dump;
  EXPECT_EQ(dump.find(R"("success")", first + 1), std::string::npos) << dump;

  std::filesystem::path const both =
      WriteLabFile("success_time_out.superdex_lab", "{" + kScene + R"(,
    "terminations": [{"name": "plan_won", "feature": "plan.won", "compare": "Above",
                      "threshold": 0.5, "success": true, "timeOut": true}]
  })");
  EXPECT_FALSE(LoadLabFile(both.string(), config, error));
  EXPECT_NE(
      error.find(
          "terminations[0] (plan_won): a termination ends the episode one way: timeOut or "
          "success, not both"),
      std::string::npos)
      << error;
}

TEST(LabFileTest, LoadsCameraImages) {
  std::filesystem::path const path = WriteLabFile("images.superdex_lab", "{" + kScene + R"(,
    "images": [{"name": "bev_left", "camera": "image.bev_left", "format": 1,
                "crop": [141, 161, 442, 345], "resize": [256, 410],
                "blur": {"kernel": 7, "sigma": [0.6, 0.68]}},
               {"name": "wrist", "camera": "image.wrist", "resizeShortSide": 256,
                "pad": [256, 410],
                "history": 4}]})");
  LabConfig config;
  std::string error;
  ASSERT_TRUE(LoadLabFile(path.string(), config, error)) << error;
  ASSERT_EQ(config.images.size(), 2u);
  EXPECT_EQ(config.images[0].name, "bev_left");
  EXPECT_EQ(config.images[0].camera, "image.bev_left");
  EXPECT_EQ(config.images[1].name, "wrist");
  EXPECT_EQ(config.images[0].crop, (mochi::DynamicArray<int32_t>{141, 161, 442, 345}));
  EXPECT_EQ(config.images[0].blur.sigma, (mochi::DynamicArray<mochi::real>{0.6, 0.68}));
  EXPECT_EQ(config.images[1].resizeShortSide, 256);
  EXPECT_EQ(config.images[0].history, 1);
  EXPECT_EQ(config.images[1].history, 4);
}

TEST(LabFileTest, RefusesBadCameraImages) {
  for (std::string const images : {
           R"([{"name": "a", "camera": "a", "resize": [8, 8]},
               {"name": "b", "camera": "a", "resize": [8, 8]}])",
           R"([{"name": "a", "resize": [256, 410]}])",
           R"([{"name": "a", "camera": "a", "resize": [256]}])",
           // Each image has a name: an identifier, unique, other than the feature groups'.
           R"([{"camera": "a", "resize": [8, 8]}])",
           R"([{"name": "a", "camera": "a", "resize": [8, 8]},
               {"name": "a", "camera": "b", "resize": [8, 8]}])",
           R"([{"name": "image.a", "camera": "a", "resize": [8, 8]}])",
           R"([{"name": "1a", "camera": "a", "resize": [8, 8]}])",
           R"([{"name": "actor", "camera": "a", "resize": [8, 8]}])",
           R"([{"name": "critic", "camera": "a", "resize": [8, 8]}])",
           R"([{"name": "a", "camera": "a", "resize": [8, 8], "history": 0}])",
       }) {
    std::filesystem::path const path =
        WriteLabFile("bad_images.superdex_lab", "{" + kScene + R"(, "images": )" + images + "}");
    LabConfig config;
    std::string error;
    EXPECT_FALSE(LoadLabFile(path.string(), config, error)) << images;
    EXPECT_NE(error.find("images"), std::string::npos) << error;
  }
}

TEST(LabFileTest, LoadsTheSlotsAndActionSlices) {
  std::filesystem::path const path = WriteLabFile("robot.superdex_lab", "{" + kFiles + R"(,
    "slots": {"arm": {"bot": "yam", "gravityCompensated": false, "baseLink": "base_link",
                      "softLimitFactor": 0.9}},
    "physicsHz": 200, "episodeS": 20.5, "randomInitialStep": true,
    "actions": [
      {"controller": "arm", "scale": [0.5, 0.25],
       "clip": 1, "jointTargetClamp": "soft_limits", "ema": 0.5, "warmupS": 0.4},
      {"controller": "gripper", "offset": "zero", "scale": [0.02]},
      {"controller": "osc", "deltaFrom": "target", "maxLead": [0.05, 0.4], "scale": [0.05]}
    ]
  })");
  LabConfig config;
  std::string error;

  ASSERT_TRUE(LoadLabFile(path.string(), config, error)) << error;

  SlotBot const& arm = config.slots.at("arm");
  EXPECT_EQ(arm.bot, "yam");
  EXPECT_FALSE(arm.gravityCompensated);
  EXPECT_EQ(arm.baseLink, "base_link");
  EXPECT_EQ(arm.softLimitFactor, 0.9);
  EXPECT_EQ(config.physicsHz, 200);
  EXPECT_EQ(config.episodeS, 20.5);
  EXPECT_TRUE(config.randomInitialStep);
  ASSERT_EQ(config.actions.size(), 3u);
  ActionSpec const& joints = config.actions[0];
  EXPECT_EQ(joints.controller, "arm");
  EXPECT_TRUE(joints.deltaFrom.empty());
  EXPECT_EQ(joints.offset, "initial");
  EXPECT_EQ(joints.scale, (std::vector<mochi::real>{0.5, 0.25}));
  EXPECT_EQ(joints.clip, 1.0f);
  EXPECT_EQ(joints.jointTargetClamp, "soft_limits");
  EXPECT_EQ(joints.ema, 0.5f);
  EXPECT_EQ(joints.warmupS, 0.4);
  ActionSpec const& gripper = config.actions[1];
  EXPECT_EQ(gripper.offset, "zero");
  EXPECT_EQ(gripper.scale, std::vector<mochi::real>{0.02f});
  EXPECT_FALSE(gripper.ema);
  ActionSpec const& turn = config.actions[2];
  EXPECT_EQ(turn.deltaFrom, "target");
  EXPECT_EQ(turn.maxLead, (std::vector<mochi::real>{0.05f, 0.4f}));
  EXPECT_EQ(turn.scale, std::vector<mochi::real>{0.05f});
}

// Trajectory-tracking slices on a diff_ik arm load: a pose_trajectory stream and a posture delta on
// the command's posture stream; an observation may be soft-saturated.
TEST(LabFileTest, LoadsAStreamAndAPostureSlice) {
  std::filesystem::path const path = WriteLabFile("traj.superdex_lab", "{" + kScene + R"(,
    "actions": [{"controller": "arm", "stream": "traj"},
                {"controller": "arm", "posture": "absolute", "scale": [0.01], "stream": "traj"}],
    "observations": [{"feature": "traj.tracking", "scale": [10], "tanh": true}]
  })");
  LabConfig config;
  std::string error;

  ASSERT_TRUE(LoadLabFile(path.string(), config, error)) << error;
  ASSERT_EQ(config.actions.size(), 2u);
  EXPECT_EQ(config.actions[0].stream, "traj");
  EXPECT_EQ(config.actions[1].posture, "absolute");
  EXPECT_EQ(config.actions[1].stream, "traj");
  EXPECT_EQ(config.actions[1].scale, std::vector<mochi::real>{0.01f});
  EXPECT_TRUE(config.observation[0].tanh);
}

// joints.normalized and target_error.normalized take normalizedClip and normalizedLimits ("soft"
// or "hard"), each defaulting to today's clamped soft map; no other feature takes them.
TEST(LabFileTest, LoadsTheNormalizedJointsOptions) {
  LabConfig config;
  std::string error;

  ASSERT_TRUE(LoadLabFile(
      WriteLabFile("normalized.superdex_lab", "{" + kScene + R"(, "observations": [
        {"feature": "arm.joints.normalized", "normalizedClip": false, "normalizedLimits": "hard"},
        {"feature": "arm.joints"},
        {"feature": "arm.target_error.normalized", "normalizedClip": false,
         "normalizedLimits": "hard"}]})")
          .string(),
      config,
      error))
      << error;
  EXPECT_FALSE(config.observation[0].normalizedClip);
  EXPECT_EQ(config.observation[0].normalizedLimits, "hard");
  EXPECT_TRUE(config.observation[1].normalizedClip);
  EXPECT_EQ(config.observation[1].normalizedLimits, "soft");
  EXPECT_FALSE(config.observation[2].normalizedClip);
  EXPECT_EQ(config.observation[2].normalizedLimits, "hard");
  for (std::string const name : {"medium", "joints", "target_offset"}) {
    SCOPED_TRACE(name);
    std::string const entry = name == "medium"
        ? R"({"feature": "arm.joints.normalized", "normalizedLimits": "medium"})"
        : name == "joints" ? R"({"feature": "arm.joints", "normalizedClip": false})"
                           : R"({"feature": "arm.target_offset", "normalizedLimits": "hard"})";
    LabConfig refused;
    error.clear();
    EXPECT_FALSE(LoadLabFile(
        WriteLabFile(name + ".superdex_lab", "{" + kScene + R"(, "observations": [)" + entry + "]}")
            .string(),
        refused,
        error));
    EXPECT_NE(
        error.find(
            name == "medium" ? R"(normalizedLimits must be "soft" or "hard")"
                             : "are for <group>.joints.normalized"),
        std::string::npos)
        << error;
  }
}

// A resolved dump from before clampToLimits defaulted to false sets it on every slice: a stream and
// a posture slice, which it does not clamp, still load.
TEST(LabFileTest, LoadsClampToLimitsOnAStreamAndAPostureSlice) {
  std::filesystem::path const path = WriteLabFile("dump.superdex_lab", "{" + kScene + R"(,
    "actions": [{"controller": "arm", "stream": "traj", "clampToLimits": true},
                {"controller": "arm", "posture": "absolute", "scale": [0.01], "stream": "traj",
                 "clampToLimits": true}]
  })");
  LabConfig config;
  std::string error;

  EXPECT_TRUE(LoadLabFile(path.string(), config, error)) << error;
}

// jointTargetClamp says a slice's clamp; without it, the deprecated keys do: clampToSoftLimits on
// any slice, clampToLimits on a delta only.
TEST(LabFileTest, JointTargetClampOfReadsTheDeprecatedKeys) {
  auto const clampOf = [](ActionSpec const& slice) {
    return std::string{JointTargetClampOf(slice)};
  };

  EXPECT_EQ(clampOf({.controller = "arm"}), "none");
  EXPECT_EQ(clampOf({.controller = "arm", .jointTargetClamp = "limits"}), "limits");
  EXPECT_EQ(clampOf({.controller = "arm", .clampToSoftLimits = true}), "soft_limits");
  EXPECT_EQ(
      clampOf({.controller = "arm", .clampToSoftLimits = true, .clampToLimits = true}),
      "soft_limits");
  EXPECT_EQ(clampOf({.controller = "arm", .deltaFrom = "target", .clampToLimits = true}), "limits");
  EXPECT_EQ(clampOf({.controller = "arm", .clampToLimits = true}), "none");
}

// Accept only the three clamp modes. Reject mixing the new mode with the old flags.
TEST(LabFileTest, RefusesAJointTargetClampBesideTheKeysItReplaces) {
  for (std::string const slice :
       {R"({"controller": "arm", "deltaFrom": "target", "jointTargetClamp": "hard"})",
        R"({"controller": "arm", "deltaFrom": "target", "jointTargetClamp": "limits",
            "clampToLimits": true})",
        R"({"controller": "arm", "jointTargetClamp": "none", "clampToSoftLimits": true})"}) {
    std::filesystem::path const path = WriteLabFile("clamp.superdex_lab", "{" + kFiles + R"(,
      "slots": {"arm": {"bot": "yam"}},
      "actions": [)" + slice + "]}");
    LabConfig config;
    std::string error;

    EXPECT_FALSE(LoadLabFile(path.string(), config, error)) << slice;
    EXPECT_NE(error.find("jointTargetClamp"), std::string::npos) << error;
  }
}

namespace {

/* The lab robots registry path, or empty if the fixture is unavailable. */
std::filesystem::path LabRobots() {
  mochi::Error error;
  std::filesystem::path const assets = test::SuperdexAssets(error);
  std::filesystem::path const registry = assets / "tasks/robots/lab_robots.superdex_robots";
  return error.IsOK() && std::filesystem::exists(registry) ? registry : std::filesystem::path{};
}

/* A lab of one slot "hand" whose slot keys are `slotKeys`. */
std::filesystem::path LinkGroupsLab(std::string const& name, std::string const& slotKeys) {
  return WriteLabFile(
      name + ".superdex_lab",
      "{" + kFiles + R"(, "slots": {"hand": {"bot": "wuji", )" + slotKeys + "}}}");
}

picojson::value Links(std::vector<std::string> const& links) {
  picojson::array list;
  for (std::string const& link : links) {
    list.emplace_back(link);
  }
  return picojson::value{list};
}

} // namespace

// A slot without a registry robot takes a registry end effector's link groups by name, its own
// groups added, while its bot stays the scene's.
TEST(LabFileTest, LinkGroupsFromTakesARegistryEndEffectorsGroups) {
  std::filesystem::path const registryPath = LabRobots();
  if (registryPath.empty()) {
    GTEST_SKIP() << "needs the lab robots registry fixture";
  }
  RobotRegistry registry;
  std::string error;
  ASSERT_TRUE(LoadRobotRegistry(registryPath.string(), registry, error)) << error;
  RobotRoles const& hand = *registry.Find("wuji_hand2_beta1_right");
  picojson::object expected;
  for (auto const& [group, links] : hand.linkGroups) {
    expected[group] = Links(links);
  }
  picojson::object fingers;
  for (RobotFinger const& finger : hand.fingers) {
    picojson::object groups;
    for (auto const& [group, links] : finger.linkGroups) {
      groups[group] = Links(links);
    }
    groups["tipLink"] = Links({finger.tip});
    fingers[finger.name] = picojson::value{groups};
  }
  fingers["thumb"].get<picojson::object>()["nail"] = Links({"link_06_thumb_nail"});
  expected["fingers"] = picojson::value{fingers};
  expected["root"] = Links({"link_01_wrist"});
  std::filesystem::path const path = LinkGroupsLab(
      "link_groups_from",
      R"("linkGroupsFrom": {"robots": ")" + registryPath.generic_string() +
          R"(", "endEffector": "wuji_hand2_beta1"},
          "linkGroups": {"root": ["link_01_wrist"],
                         "fingers": {"thumb": {"nail": ["link_06_thumb_nail"]}}})");

  LabConfig config;
  ASSERT_TRUE(LoadLabFile(path.string(), config, error)) << error;

  SlotBot const& slot = config.slots.at("hand");
  picojson::value groups;
  picojson::parse(groups, slot.linkGroups.begin(), slot.linkGroups.end(), &error);
  EXPECT_EQ(groups, picojson::value{expected});
  EXPECT_TRUE(slot.linkGroupsFrom.empty());
  EXPECT_EQ(DumpLabConfig(config).find("linkGroupsFrom"), std::string::npos);
}

// linkGroupsFrom refers to an endEffectors entry, even when no robot uses it.
TEST(LabFileTest, LinkGroupsFromTakesAnUnreferencedEndEffector) {
  std::filesystem::path const registry = WriteLabFile("unreferenced.superdex_robots", R"({
    "endEffectors": [{
      "name": "hand", "kind": "hand", "joints": ["j"], "tcp": {"link": "palm"},
      "linkGroups": {"palm": ["palm"]},
      "fingers": {"thumb": {"tip": "tip", "linkGroups": {"tipLink": ["named_tip"]}}}
    }]
  })");
  auto const path = LinkGroupsLab(
      "unreferenced_effector",
      R"("linkGroupsFrom": {"robots": ")" + registry.filename().generic_string() +
          R"(", "endEffector": "hand"}, "linkGroups": {"fingers": {"thumb": {"pad": ["pad"]}}})");
  LabConfig config;
  std::string error;
  ASSERT_TRUE(LoadLabFile(path.string(), config, error)) << error;
  std::string const& groups = config.slots.at("hand").linkGroups;
  picojson::value actual;
  picojson::parse(actual, groups.begin(), groups.end(), &error);
  ASSERT_TRUE(error.empty()) << error;
  std::string const expected = R"({"palm":["palm"],"fingers":{"thumb":{
      "tipLink":["named_tip"],"pad":["pad"]}}})";
  picojson::value parsed;
  picojson::parse(parsed, expected.begin(), expected.end(), &error);
  ASSERT_TRUE(error.empty()) << error;
  EXPECT_EQ(actual, parsed);
}

TEST(LabFileTest, LinkGroupsFromRefusesFingerGroupsOnAFingerlessEndEffector) {
  std::filesystem::path const registryPath = LabRobots();
  ASSERT_FALSE(registryPath.empty());
  auto const path = LinkGroupsLab(
      "fingerless_effector",
      R"("linkGroupsFrom": {"robots": ")" + registryPath.generic_string() +
          R"(", "endEffector": "robotiq_2f_85"}, "linkGroups": {"fingers": {"thumb": {"pad": ["pad"]}}})");
  LabConfig config;
  std::string error;
  EXPECT_FALSE(LoadLabFile(path.string(), config, error));
  EXPECT_NE(
      error.find("slots.hand.linkGroups.fingers: the end effector has no fingers"),
      std::string::npos)
      << error;
}

TEST(LabFileTest, CheckLabConfigRefusesUnexpandedLinkGroupsFrom) {
  auto const path = LinkGroupsLab("unexpanded_effector", R"("linkGroups": {"palm": ["palm"]})");
  LabConfig config;
  std::string error;
  ASSERT_TRUE(LoadLabFile(path.string(), config, error)) << error;
  config.slots.at("hand").linkGroupsFrom =
      R"({"robots": "hand.superdex_robots", "endEffector": "hand"})";

  EXPECT_EQ(CheckLabConfig(config), "slots.hand.linkGroupsFrom: must be expanded by LoadLabFile");
}

// A base's linkGroupsFrom registry is relative to the base, as its scene and task are, wherever
// the lab on it lies.
TEST(LabFileTest, ABasesLinkGroupsFromIsRelativeToTheBase) {
  std::filesystem::path const registryPath = LabRobots();
  if (registryPath.empty()) {
    GTEST_SKIP() << "needs the lab robots registry fixture";
  }
  std::string const baseName = "link_groups_bases/hand.superdex_lab";
  std::filesystem::path const bases =
      std::filesystem::absolute(WriteLabFile(baseName, "{}").parent_path());
  std::filesystem::path const own = LinkGroupsLab(
      "own_link_groups_from",
      R"("linkGroupsFrom": {"robots": ")" + registryPath.generic_string() +
          R"(", "endEffector": "wuji_hand2_beta1"})");
  LabConfig direct;
  std::string error;
  ASSERT_TRUE(LoadLabFile(own.string(), direct, error)) << error;
  // Deeper than the base, so that the base's path read from the lab's folder misses the registry.
  std::filesystem::path const lab = WriteLabFile(
      "link_groups_labs/deep/on_base.superdex_lab", R"({"base": "../../)" + baseName + R"("})");
  for (char const* stagedName : {"robots.superdex_robots", "@registry.superdex_robots"}) {
    std::filesystem::path const localRegistry = std::filesystem::absolute(
        StageWritableCopy(registryPath, std::string{"link_groups_bases/"} + stagedName));
    std::string const relative = localRegistry.lexically_relative(bases).generic_string();
    ASSERT_FALSE(relative.empty());
    WriteLabFile(
        baseName,
        "{" + kFiles + R"(, "slots": {"hand": {"bot": "wuji",
        "linkGroupsFrom": {"robots": ")" +
            relative + R"(", "endEffector": "wuji_hand2_beta1"}}}})");
    LabConfig onBase;
    ASSERT_TRUE(LoadLabFile(lab.string(), onBase, error)) << stagedName << ": " << error;
    EXPECT_EQ(onBase.slots.at("hand").linkGroups, direct.slots.at("hand").linkGroups) << stagedName;
  }
}

TEST(LabFileTest, RefusesBadLinkGroupsFrom) {
  std::filesystem::path const registryPath = LabRobots();
  if (registryPath.empty()) {
    GTEST_SKIP() << "needs the lab robots registry fixture";
  }
  std::string const from = R"("linkGroupsFrom": {"robots": ")" + registryPath.generic_string() +
      R"(", "endEffector": "wuji_hand2_beta1"})";
  std::vector<std::pair<std::string, std::string>> const cases = {
      {"unknown_end_effector",
       R"("linkGroupsFrom": {"robots": ")" + registryPath.generic_string() +
           R"(", "endEffector": "no_such_hand"})"},
      {"missing_end_effector",
       R"("linkGroupsFrom": {"robots": ")" + registryPath.generic_string() + R"("})"},
      {"redefined_group", from + R"(, "linkGroups": {"palm": ["link_01_wrist"]})"},
      {"redefined_finger_group",
       from + R"(, "linkGroups": {"fingers": {"thumb": {"tip": ["link_01_wrist"]}}})"},
      {"unknown_finger", from + R"(, "linkGroups": {"fingers": {"sixth": {"tip": ["a"]}}})"},
  };
  for (auto const& [name, slotKeys] : cases) {
    LabConfig config;
    std::string error;
    EXPECT_FALSE(LoadLabFile(LinkGroupsLab(name, slotKeys).string(), config, error)) << name;
    EXPECT_NE(error.find("linkGroups"), std::string::npos) << name << ": " << error;
  }
  LabConfig config;
  std::string error;
  std::filesystem::path const withRegistry = WriteLabFile(
      "link_groups_from_registry.superdex_lab",
      "{" + kFiles + R"(, "robots": ")" + registryPath.generic_string() +
          R"(", "slots": {"hand": {"bot": "wuji", )" + from + "}}}");
  EXPECT_FALSE(LoadLabFile(withRegistry.string(), config, error));
  EXPECT_NE(error.find("registry gives the link groups"), std::string::npos) << error;
}

// A stream takes no action values or other options, and a posture slice takes a scale and needs
// a stream.
TEST(LabFileTest, RefusesBadStreamAndPostureSlices) {
  for (std::string const actions :
       {R"([{"controller": "arm", "stream": "traj", "scale": [2]}])",
        R"([{"controller": "arm", "stream": "traj", "deltaFrom": "target"}])",
        R"([{"controller": "arm", "posture": "delta"}])",
        R"([{"controller": "arm", "posture": "sum", "stream": "traj"}])",
        R"([{"controller": "arm", "posture": "delta", "stream": "traj", "clip": 1}])",
        R"([{"controller": "arm", "posture": "delta", "stream": "traj"},
           {"controller": "arm", "posture": "absolute", "stream": "traj"}])"}) {
    LabConfig config;
    std::string error;
    EXPECT_FALSE(LoadLabFile(
        WriteLabFile("bad_traj.superdex_lab", "{" + kScene + R"(, "actions": )" + actions + "}")
            .string(),
        config,
        error))
        << actions;
  }
}

// collisionObjects places bodies of a joint_qp filter's collision geometry: it loads there, and is
// refused on another filter or without a geometry.
TEST(LabFileTest, CollisionObjectsArePlacedInAJointQpGeometry) {
  std::string const objects = R"("collisionObjects": {"obstacle_0": "sphere_0"})";
  LabConfig config;
  std::string error;
  ASSERT_TRUE(LoadLabFile(
      WriteLabFile(
          "objects.superdex_lab",
          "{" + kScene + R"(, "actionFilters": [{"kind": "joint_qp", "controller": "arm", )" +
              R"("collisionGeometry": "geometry.json", )" + objects + "}]}")
          .string(),
      config,
      error))
      << error;
  ASSERT_EQ(config.actionFilters.size(), 1u);
  EXPECT_EQ(config.actionFilters[0].collisionObjects.at("obstacle_0"), "sphere_0");
  for (std::string const kind : {"joint_qp", "ruckig"}) {
    LabConfig bad;
    EXPECT_FALSE(LoadLabFile(
        WriteLabFile(
            "objects_bad.superdex_lab",
            "{" + kScene + R"(, "actionFilters": [{"kind": ")" + kind +
                R"(", "controller": "arm", )" + objects + "}]}")
            .string(),
        bad,
        error))
        << kind;
    EXPECT_NE(
        error.find("collisionObjects is joint_qp's, with a collisionGeometry"), std::string::npos)
        << error;
  }
}

// faultOnPredictedOverlap faults a joint_qp filter on a solve that predicts an overlap of its
// collision geometry: it loads there, and is refused on another filter or without a geometry.
TEST(LabFileTest, FaultOnPredictedOverlapNeedsAJointQpGeometry) {
  std::string const fault = R"("faultOnPredictedOverlap": true)";
  LabConfig config;
  std::string error;
  ASSERT_TRUE(LoadLabFile(
      WriteLabFile(
          "overlap.superdex_lab",
          "{" + kScene + R"(, "actionFilters": [{"kind": "joint_qp", "controller": "arm", )" +
              R"("collisionGeometry": "geometry.json", )" + fault + "}]}")
          .string(),
      config,
      error))
      << error;
  ASSERT_EQ(config.actionFilters.size(), 1u);
  EXPECT_TRUE(config.actionFilters[0].faultOnPredictedOverlap);
  for (std::string const kind : {"joint_qp", "ruckig"}) {
    LabConfig bad;
    EXPECT_FALSE(LoadLabFile(
        WriteLabFile(
            "overlap_bad.superdex_lab",
            "{" + kScene + R"(, "actionFilters": [{"kind": ")" + kind +
                R"(", "controller": "arm", )" + fault + "}]}")
            .string(),
        bad,
        error))
        << kind;
    EXPECT_NE(
        error.find("faultOnPredictedOverlap is joint_qp's, with a collisionGeometry"),
        std::string::npos)
        << error;
  }
}

TEST(LabFileTest, ObstacleInfeasibleBrakeNeedsAJointQpGeometry) {
  std::string const qp = R"("kind": "joint_qp", "controller": "arm", )";
  std::string const geometry = R"("collisionGeometry": "geometry.json", )";
  auto const load = [](std::string const& filter, LabConfig& config, std::string& error) {
    return LoadLabFile(
        WriteLabFile(
            "brake.superdex_lab", "{" + kScene + R"(, "actionFilters": [{)" + filter + "}]}")
            .string(),
        config,
        error);
  };
  std::string const brake = R"("obstacleInfeasible": "brake", )";
  std::string const slack = R"("obstacleFloorSlackM": 0.0005)";
  LabConfig config;
  std::string error;
  ASSERT_TRUE(load(qp + geometry + brake + R"("obstacleMaxBrakes": 4, )" + slack, config, error))
      << error;
  ASSERT_EQ(config.actionFilters.size(), 1u);
  EXPECT_EQ(config.actionFilters[0].obstacleInfeasible, "brake");
  EXPECT_EQ(config.actionFilters[0].obstacleMaxBrakes.value_or(-1), 4);
  EXPECT_EQ(config.actionFilters[0].obstacleFloorSlackM.value_or(-1.0), 0.0005);
  LabConfig notFinite = config;
  notFinite.actionFilters[0].obstacleFloorSlackM = std::numeric_limits<double>::quiet_NaN();
  EXPECT_NE(
      CheckLabConfig(notFinite).find("obstacleFloorSlackM is a finite slack"), std::string::npos);
  LabConfig relax;
  ASSERT_TRUE(load(qp + geometry + R"("obstacleInfeasible": "relax")", relax, error)) << error;
  EXPECT_FALSE(relax.actionFilters[0].obstacleMaxBrakes.has_value());
  EXPECT_FALSE(relax.actionFilters[0].obstacleFloorSlackM.has_value());
  std::string const needs =
      R"(obstacleInfeasible "brake" needs obstacleMaxBrakes and obstacleFloorSlackM)";
  std::string const maxBrakes =
      R"(obstacleMaxBrakes is a positive count, with obstacleInfeasible "brake")";
  std::string const badSlack =
      R"(obstacleFloorSlackM is a finite slack of at least 0 m, below the 0.005 m safety distance, with obstacleInfeasible "brake")";
  struct Refusal {
    std::string filter;
    std::string message;
  };
  for (Refusal const& refusal :
       {Refusal{
            R"("kind": "ruckig", "controller": "arm", "obstacleInfeasible": "brake")",
            "obstacleInfeasible is joint_qp's, with a collisionGeometry"},
        Refusal{
            qp + R"("obstacleInfeasible": "brake")",
            "obstacleInfeasible is joint_qp's, with a collisionGeometry"},
        Refusal{
            qp + geometry + R"("obstacleInfeasible": "stop")",
            R"(obstacleInfeasible is "relax", "brake" or "fault")"},
        Refusal{qp + geometry + R"("obstacleInfeasible": "brake")", needs},
        Refusal{qp + geometry + brake + slack, needs},
        Refusal{qp + geometry + brake + R"("obstacleMaxBrakes": 4)", needs},
        Refusal{qp + geometry + R"("obstacleMaxBrakes": 4)", maxBrakes},
        Refusal{
            qp + geometry + R"("obstacleInfeasible": "relax", "obstacleMaxBrakes": 4)", maxBrakes},
        Refusal{qp + geometry + brake + R"("obstacleMaxBrakes": 0, )" + slack, maxBrakes},
        Refusal{qp + geometry + slack, badSlack},
        Refusal{qp + geometry + R"("obstacleInfeasible": "relax", )" + slack, badSlack},
        Refusal{
            qp + geometry + brake + R"("obstacleMaxBrakes": 4, "obstacleFloorSlackM": -0.0001)",
            badSlack},
        Refusal{
            qp + geometry + brake + R"("obstacleMaxBrakes": 4, "obstacleFloorSlackM": 0.005)",
            badSlack}}) {
    LabConfig bad;
    EXPECT_FALSE(load(refusal.filter, bad, error)) << refusal.filter;
    EXPECT_NE(error.find(refusal.message), std::string::npos) << error;
  }
}

// obstacleInfeasible "fault" is joint_qp's, with a collisionGeometry; it takes no
// collisionRelaxation, and the brake-only keys stay refused with it.
TEST(LabFileTest, ObstacleInfeasibleFaultNeedsAJointQpGeometryAndNoRelaxation) {
  std::string const qp = R"("kind": "joint_qp", "controller": "arm", )";
  std::string const geometry = R"("collisionGeometry": "geometry.json", )";
  std::string const fault = R"("obstacleInfeasible": "fault")";
  auto const load = [](std::string const& filter, LabConfig& config, std::string& error) {
    return LoadLabFile(
        WriteLabFile(
            "fault.superdex_lab", "{" + kScene + R"(, "actionFilters": [{)" + filter + "}]}")
            .string(),
        config,
        error);
  };
  LabConfig config;
  std::string error;
  ASSERT_TRUE(load(qp + geometry + fault, config, error)) << error;
  ASSERT_EQ(config.actionFilters.size(), 1u);
  EXPECT_EQ(config.actionFilters[0].obstacleInfeasible, "fault");
  struct Refusal {
    std::string filter;
    std::string message;
  };
  for (Refusal const& refusal :
       {Refusal{qp + fault, "obstacleInfeasible is joint_qp's, with a collisionGeometry"},
        Refusal{
            qp + geometry + R"("collisionRelaxation": "brake_every_joint", )" + fault,
            R"(collisionRelaxation is unused with obstacleInfeasible "fault")"},
        Refusal{
            qp + geometry + R"("obstacleMaxBrakes": 10, )" + fault,
            R"(obstacleMaxBrakes is a positive count, with obstacleInfeasible "brake")"},
        Refusal{
            qp + geometry + R"("obstacleFloorSlackM": 0.0005, )" + fault,
            "obstacleFloorSlackM is a finite slack"}}) {
    LabConfig bad;
    EXPECT_FALSE(load(refusal.filter, bad, error)) << refusal.filter;
    EXPECT_NE(error.find(refusal.message), std::string::npos) << error;
  }
}

// collisionRelaxation is joint_qp's "brake_every_joint", "brake" (its old spelling, kept as the lab
// wrote it) or "minimum_violation", or unset; anything else is refused.
TEST(LabFileTest, CollisionRelaxationIsBrakeEveryJointItsOldSpellingOrMinimumViolation) {
  std::string const qp = R"("kind": "joint_qp", "controller": "arm")";
  auto const load = [](std::string const& filter, LabConfig& config, std::string& error) {
    return LoadLabFile(
        WriteLabFile(
            "relaxation.superdex_lab", "{" + kScene + R"(, "actionFilters": [{)" + filter + "}]}")
            .string(),
        config,
        error);
  };
  std::string error;
  for (std::string const value : {"brake_every_joint", "brake", "minimum_violation"}) {
    LabConfig config;
    ASSERT_TRUE(load(qp + R"(, "collisionRelaxation": ")" + value + R"(")", config, error))
        << error;
    ASSERT_EQ(config.actionFilters.size(), 1u);
    EXPECT_EQ(config.actionFilters[0].collisionRelaxation, value);
    if (value == "brake") {
      std::string const dump = DumpLabConfig(config);
      EXPECT_NE(dump.find(R"("brake")"), std::string::npos) << dump;
      EXPECT_EQ(dump.find("brake_every_joint"), std::string::npos) << dump;
    }
  }
  LabConfig unset;
  ASSERT_TRUE(load(qp, unset, error)) << error;
  EXPECT_TRUE(unset.actionFilters[0].collisionRelaxation.empty());
  LabConfig bad;
  EXPECT_FALSE(load(qp + R"(, "collisionRelaxation": "relax")", bad, error));
  EXPECT_NE(
      error.find(
          R"(its collisionRelaxation is "brake_every_joint" (old spelling "brake" accepted) or "minimum_violation")"),
      std::string::npos)
      << error;
}

// solveFailure is joint_qp's: unset (today's behaviour), "brake_and_fault" or "fault".
TEST(LabFileTest, SolveFailureIsJointQpsBrakeAndFaultOrFault) {
  auto const load = [](std::string const& filter, LabConfig& config, std::string& error) {
    return LoadLabFile(
        WriteLabFile(
            "solve_failure.superdex_lab",
            "{" + kScene + R"(, "actionFilters": [{)" + filter + "}]}")
            .string(),
        config,
        error);
  };
  std::string const qp = R"("kind": "joint_qp", "controller": "arm")";
  std::string error;
  for (std::string const value : {"brake_and_fault", "fault"}) {
    LabConfig config;
    ASSERT_TRUE(load(qp + R"(, "solveFailure": ")" + value + R"(")", config, error)) << error;
    ASSERT_EQ(config.actionFilters.size(), 1u);
    EXPECT_EQ(config.actionFilters[0].solveFailure, value);
  }
  LabConfig unset;
  ASSERT_TRUE(load(qp, unset, error)) << error;
  EXPECT_TRUE(unset.actionFilters[0].solveFailure.empty());
  struct Refusal {
    std::string filter;
    std::string message;
  };
  for (Refusal const& refusal :
       {Refusal{
            R"("kind": "ruckig", "controller": "arm", "solveFailure": "fault")",
            "solveFailure is joint_qp's"},
        Refusal{
            qp + R"(, "solveFailure": "brake")",
            R"(solveFailure is "brake_and_fault" or "fault")"}}) {
    LabConfig bad;
    EXPECT_FALSE(load(refusal.filter, bad, error)) << refusal.filter;
    EXPECT_NE(error.find(refusal.message), std::string::npos) << error;
  }
}

// effortInfeasible is joint_qp's: unset (today's behaviour), "drop" or "fault". startInsideSafety
// is joint_qp's with a collisionGeometry: unset (today's behaviour), "hold_gap" or "fault". Any
// other value, another filter's key and startInsideSafety without a geometry are refused.
TEST(LabFileTest, EffortInfeasibleIsDropOrFaultAndStartInsideSafetyHoldGapOrFault) {
  auto const load = [](std::string const& filter, LabConfig& config, std::string& error) {
    return LoadLabFile(
        WriteLabFile(
            "effort_start.superdex_lab", "{" + kScene + R"(, "actionFilters": [{)" + filter + "}]}")
            .string(),
        config,
        error);
  };
  std::string const qp = R"("kind": "joint_qp", "controller": "arm")";
  std::string const geometry = R"(, "collisionGeometry": "geometry.json")";
  std::string error;
  for (std::string const value : {"drop", "fault"}) {
    LabConfig config;
    ASSERT_TRUE(load(qp + R"(, "effortInfeasible": ")" + value + R"(")", config, error)) << error;
    ASSERT_EQ(config.actionFilters.size(), 1u);
    EXPECT_EQ(config.actionFilters[0].effortInfeasible, value);
  }
  for (std::string const value : {"hold_gap", "fault"}) {
    LabConfig config;
    ASSERT_TRUE(load(qp + geometry + R"(, "startInsideSafety": ")" + value + R"(")", config, error))
        << error;
    ASSERT_EQ(config.actionFilters.size(), 1u);
    EXPECT_EQ(config.actionFilters[0].startInsideSafety, value);
  }
  LabConfig unset;
  ASSERT_TRUE(load(qp + geometry, unset, error)) << error;
  EXPECT_TRUE(unset.actionFilters[0].effortInfeasible.empty());
  EXPECT_TRUE(unset.actionFilters[0].startInsideSafety.empty());
  struct Refusal {
    std::string filter;
    std::string message;
  };
  for (Refusal const& refusal :
       {Refusal{
            R"("kind": "ruckig", "controller": "arm", "effortInfeasible": "fault")",
            "effortInfeasible is joint_qp's"},
        Refusal{
            qp + R"(, "effortInfeasible": "relax")", R"(effortInfeasible is "drop" or "fault")"},
        Refusal{
            qp + R"(, "startInsideSafety": "fault")",
            "startInsideSafety is joint_qp's, with a collisionGeometry"},
        Refusal{
            R"("kind": "ruckig", "controller": "arm", "startInsideSafety": "hold_gap")",
            "startInsideSafety is joint_qp's, with a collisionGeometry"},
        Refusal{
            qp + geometry + R"(, "startInsideSafety": "relax")",
            R"(startInsideSafety is "hold_gap" or "fault")"}}) {
    LabConfig bad;
    EXPECT_FALSE(load(refusal.filter, bad, error)) << refusal.filter;
    EXPECT_NE(error.find(refusal.message), std::string::npos) << error;
  }
}

// A joint delta from the filter's stop point loads, with a maxLead per joint, clamped.
TEST(LabFileTest, LoadsAJointDeltaFromTheStopPoint) {
  std::filesystem::path const path = WriteLabFile("stop.superdex_lab", "{" + kFiles + R"(,
    "slots": {"arm": {"bot": "yam"}},
    "actions": [{"controller": "arm", "deltaFrom": "stop", "scale": [0.05],
                 "jointTargetClamp": "limits", "maxLead": [0.5, 0.5]}]
  })");
  LabConfig config;
  std::string error;

  ASSERT_TRUE(LoadLabFile(path.string(), config, error)) << error;
  ASSERT_EQ(config.actions.size(), 1u);
  EXPECT_EQ(config.actions[0].deltaFrom, "stop");
  EXPECT_EQ(config.actions[0].jointTargetClamp, "limits");
  EXPECT_EQ(config.actions[0].maxLead, (std::vector<mochi::real>{0.5f, 0.5f}));
}

// A delta from the target takes actionMap "linear" or "square"; an absolute slice or another map is
// refused.
TEST(LabFileTest, AnActionMapIsADeltaFromTheTargetsLinearOrSquare) {
  auto const load = [](std::string const& action, std::string& error) {
    LabConfig config;
    bool const loaded = LoadLabFile(
        WriteLabFile(
            "map.superdex_lab",
            "{" + kFiles + R"(, "slots": {"arm": {"bot": "yam"}}, "actions": [)" + action + "]}")
            .string(),
        config,
        error);
    return std::pair{loaded, config};
  };
  std::string error;
  auto const [loaded, config] =
      load(R"({"controller": "arm", "deltaFrom": "stop", "actionMap": "square"})", error);
  ASSERT_TRUE(loaded) << error;
  EXPECT_EQ(config.actions[0].actionMap, "square");
  for (std::string const action :
       {R"({"controller": "arm", "actionMap": "square"})",
        R"({"controller": "arm", "deltaFrom": "measured", "actionMap": "square"})",
        R"({"controller": "arm", "deltaFrom": "target", "actionMap": "cube"})"}) {
    EXPECT_FALSE(load(action, error).first) << action;
    EXPECT_NE(error.find("actionMap is for deltas from the target"), std::string::npos) << error;
  }
}

// lineSearchType and lineSearchMaxIter pin the scene's Newton line search; a lab without them keeps
// Mochi's default.
TEST(LabFileTest, LoadsTheLineSearch) {
  LabConfig pinned;
  LabConfig stock;
  std::string error;

  ASSERT_TRUE(LoadLabFile(
      WriteLabFile(
          "line_search.superdex_lab",
          "{" + kScene + R"(, "lineSearchType": "ResidualNorm", "lineSearchMaxIter": 4})")
          .string(),
      pinned,
      error))
      << error;
  ASSERT_TRUE(LoadLabFile(
      WriteLabFile("no_line_search.superdex_lab", "{" + kScene + "}").string(), stock, error))
      << error;

  EXPECT_EQ(pinned.lineSearchType, mochi::LineSearchType::ResidualNorm);
  EXPECT_EQ(pinned.lineSearchMaxIter, 4);
  EXPECT_FALSE(stock.lineSearchType.has_value());
  EXPECT_FALSE(stock.lineSearchMaxIter.has_value());
}

// newtonMaxIter caps the scene's Newton iterations, at least 1; a lab without it keeps the scene's.
TEST(LabFileTest, LoadsTheNewtonMaxIter) {
  LabConfig capped;
  LabConfig stock;
  LabConfig zero;
  std::string error;

  ASSERT_TRUE(LoadLabFile(
      WriteLabFile("max_iter.superdex_lab", "{" + kScene + R"(, "newtonMaxIter": 16})").string(),
      capped,
      error))
      << error;
  ASSERT_TRUE(LoadLabFile(
      WriteLabFile("no_max_iter.superdex_lab", "{" + kScene + "}").string(), stock, error))
      << error;
  EXPECT_FALSE(LoadLabFile(
      WriteLabFile("zero_max_iter.superdex_lab", "{" + kScene + R"(, "newtonMaxIter": 0})")
          .string(),
      zero,
      error));

  EXPECT_EQ(capped.newtonMaxIter, 16);
  EXPECT_FALSE(stock.newtonMaxIter.has_value());
  EXPECT_NE(error.find("newtonMaxIter must be at least 1"), std::string::npos) << error;
}

// faultPolicy is "end_episode" or "hold_position"; a lab without it ends the episode on a fault.
TEST(LabFileTest, LoadsTheFaultPolicy) {
  LabConfig holding;
  LabConfig stock;
  LabConfig braking;
  std::string error;

  ASSERT_TRUE(LoadLabFile(
      WriteLabFile(
          "hold_position.superdex_lab", "{" + kScene + R"(, "faultPolicy": "hold_position"})")
          .string(),
      holding,
      error))
      << error;
  ASSERT_TRUE(LoadLabFile(
      WriteLabFile("no_fault_policy.superdex_lab", "{" + kScene + "}").string(), stock, error))
      << error;
  EXPECT_FALSE(LoadLabFile(
      WriteLabFile("brake.superdex_lab", "{" + kScene + R"(, "faultPolicy": "brake"})").string(),
      braking,
      error));

  EXPECT_EQ(holding.faultPolicy, "hold_position");
  EXPECT_EQ(stock.faultPolicy, "end_episode");
  EXPECT_NE(error.find(R"(faultPolicy: "hold_position" or "end_episode")"), std::string::npos)
      << error;
}

// armEffortLimitScale is a fraction in (0, 1] of a registry arm's effort limits, set once: not
// beside the arm's motors' effortScale or an effort_limit_scale in armSpecOverrides.
TEST(LabFileTest, LoadsTheArmEffortLimitScale) {
  std::string const robots = R"("robots": "r.superdex_robots", )";
  auto const load = [](std::string const& name, std::string const& json, std::string& error) {
    LabConfig config;
    bool const ok = LoadLabFile(WriteLabFile(name, json).string(), config, error);
    return ok ? config.slots.begin()->second.armEffortLimitScale : std::optional<double>{-1.0};
  };
  std::string error;

  EXPECT_EQ(
      load(
          "scale.superdex_lab",
          "{" + kFiles + ", " + robots +
              R"("slots": {"arm": {"bot": "robot", "armEffortLimitScale": 0.5}}})",
          error),
      0.5)
      << error;
  EXPECT_FALSE(load(
                   "no_scale.superdex_lab",
                   "{" + kFiles + ", " + robots + R"("slots": {"arm": {"bot": "robot"}}})",
                   error)
                   .has_value())
      << error;
  for (auto const& [name, slot, expected] :
       std::vector<std::tuple<std::string, std::string, std::string>>{
           {"zero", R"("armEffortLimitScale": 0)", "armEffortLimitScale: must be in (0, 1]"},
           {"above_one", R"("armEffortLimitScale": 1.5)", "armEffortLimitScale: must be in (0, 1]"},
           {"patched",
            R"("controllers": {"arm": "jsc_v3"}, "armEffortLimitScale": 0.5, )"
            R"("armSpecOverrides": {"effort_limit_scale": 0.8})",
            "also sets the effort limit scale"},
           {"motors",
            R"("controllers": {"arm": "jsc_v3"}, "armEffortLimitScale": 0.5, "actuators": )"
            R"([{"joints": ["j.*"], "type": "motor", "effortLimit": 10, "effortScale": 0.8}])",
            "also sets the effort limit scale"}}) {
    SCOPED_TRACE(name);
    error.clear();
    EXPECT_EQ(
        load(
            name + ".superdex_lab",
            "{" + kFiles + ", " + robots + R"("slots": {"arm": {"bot": "robot", )" + slot + "}}}",
            error),
        -1.0);
    EXPECT_NE(error.find(expected), std::string::npos) << error;
  }
  error.clear();
  EXPECT_EQ(
      load(
          "no_registry.superdex_lab",
          "{" + kFiles + R"(, "slots": {"arm": {"bot": "robot", "armEffortLimitScale": 0.5}}})",
          error),
      -1.0);
  EXPECT_NE(error.find("need a robots registry"), std::string::npos) << error;
}

// A chosen bot is weightless (gravity-compensated) by default.
TEST(LabFileTest, DefaultsToAWeightlessRobot) {
  SlotBot const choice;

  EXPECT_TRUE(choice.gravityCompensated);
  EXPECT_FALSE(choice.endEffectorGravity);
  EXPECT_TRUE(choice.baseLink.empty());
  EXPECT_EQ(choice.softLimitFactor, 1.0);
  EXPECT_FALSE(LabConfig{}.randomInitialStep);
}

// The env drives one robot: a lab chooses exactly one slot, naming it and its bot.
TEST(LabFileTest, RefusesAnythingButOneNamedSlot) {
  std::vector<std::pair<std::string, std::string>> const cases{
      {"", "slots: the env drives one robot, so a lab chooses one slot"},
      {R"(, "slots": {})", "slots: the env drives one robot, so a lab chooses one slot"},
      {R"(, "slots": {"left": {"bot": "a"}, "right": {"bot": "b"}})",
       "slots: the env drives one robot, so a lab chooses one slot"},
      {R"(, "slots": {"arm": {}})", "slots: a slot and its bot need names"},
      {R"(, "slots": {"": {"bot": "robot"}})", "slots: a slot and its bot need names"},
      {R"(, "slots": {"arm": {"bot": "robot", "softLimitFactor": 0}})",
       "slots.arm.softLimitFactor: must be in (0, 1]"},
      {R"(, "slots": {"arm": {"bot": "robot", "softLimitFactor": 1.5}})",
       "slots.arm.softLimitFactor: must be in (0, 1]"}};
  for (auto const& [slots, expected] : cases) {
    std::filesystem::path const path =
        WriteLabFile("slots.superdex_lab", "{" + kFiles + slots + "}");
    LabConfig config;
    std::string error;

    EXPECT_FALSE(LoadLabFile(path.string(), config, error)) << slots;
    EXPECT_EQ(error, path.string() + ": " + expected) << slots;
  }
}

// A slot's driver loads with its gravity and totalLimit; its gravity needs the links' gravity on,
// and its totalLimit needs its gravity.
TEST(LabFileTest, LoadsTheRobotDriver) {
  std::filesystem::path const path = WriteLabFile("driver.superdex_lab", "{" + kFiles + R"(,
    "slots": {"arm": {"bot": "robot", "gravityCompensated": false, "driver": {"gravity": "robot",
      "totalLimit": [61, 61, 48.5, 48.5, 7.3, 7.3, 7.3]}}}
  })");
  LabConfig config;
  std::string error;

  ASSERT_TRUE(LoadLabFile(path.string(), config, error)) << error;
  RobotDriverConfig const& driver = config.slots.at("arm").driver;
  EXPECT_EQ(driver.gravity, "robot");
  EXPECT_EQ(driver.totalLimit[2], 48.5f);
  EXPECT_EQ(SlotBot{}.driver, RobotDriverConfig{});

  std::filesystem::path const weightless = WriteLabFile(
      "weightless.superdex_lab",
      "{" + kFiles + R"(, "slots": {"arm": {"bot": "robot", "driver": {"gravity": "robot"}}}})");
  EXPECT_FALSE(LoadLabFile(weightless.string(), config, error));
  EXPECT_NE(error.find("needs gravityCompensated false"), std::string::npos) << error;
  std::filesystem::path const limitsOnly = WriteLabFile(
      "limits.superdex_lab",
      "{" + kFiles +
          R"(, "slots": {"arm": {"bot": "robot", "gravityCompensated": false, "driver": )"
          R"({"totalLimit": [1]}}}})");
  EXPECT_FALSE(LoadLabFile(limitsOnly.string(), config, error));
  EXPECT_NE(error.find("needs its gravity"), std::string::npos) << error;
}

// Events and commands are separate lists; the env runs events first.
TEST(LabFileTest, LoadsEventsAndCommands) {
  std::filesystem::path const path = WriteLabFile("parts.superdex_lab", "{" + kScene + R"(,
    "events": [{"name": "push", "kind": "interval_push", "params": {"a": 1}},
               {"name": "tilt", "kind": "palm_tilt"}],
    "commands": [{"name": "goal", "kind": "orientation_goal", "params": {"object": "cube"}}]
  })");
  LabConfig config;
  std::string error;

  ASSERT_TRUE(LoadLabFile(path.string(), config, error)) << error;

  ASSERT_EQ(config.events.size(), 2u);
  EXPECT_EQ(config.events[1].kind, "palm_tilt");
  EXPECT_EQ(config.events[0].params, R"({"a":1})");
  ASSERT_EQ(config.commands.size(), 1u);
  EXPECT_EQ(config.commands[0].kind, "orientation_goal");
}

// "train" is the lab as written; another variant changes what it lists.
TEST(LabFileTest, LoadsVariants) {
  std::filesystem::path const path = WriteLabFile("variants.superdex_lab", "{" + kScene + R"(,
    "randomInitialStep": true,
    "observations": [{"feature": "arm.joints", "noise": "Uniform", "noiseLow": -1, "noiseHigh": 1}],
    "critic": [{"feature": "arm.joints", "noise": "Gaussian", "noiseStd": 0.5}],
    "dr": [{"key": "dr/robot/fingertip_friction", "distribution": ["uniform", 0.3, 1.5],
            "temporal": "startup", "target": "bot/robot/links/*"},
           {"key": "dr/task/object_mass_com", "distribution": ["uniform_box", [0.5, 0, 0, 0],
            [1.5, 0, 0, 0]], "temporal": "reset", "target": "spawn/cube"}],
    "variants": {"eval": {"randomInitialStep": false},
                 "eval500": {"physicsHz": 500},
                 "play": {"randomInitialStep": false, "dropNoise": true, "dropStartupDr": true}}
  })");
  LabConfig train;
  LabConfig eval;
  LabConfig play;
  LabConfig eval500;
  std::string error;

  ASSERT_TRUE(LoadLabFile(path.string(), train, error)) << error;
  ASSERT_TRUE(LoadLabFile(path.string(), "eval", eval, error)) << error;
  ASSERT_TRUE(LoadLabFile(path.string(), "eval500", eval500, error)) << error;
  ASSERT_TRUE(LoadLabFile(path.string(), "play", play, error)) << error;

  EXPECT_TRUE(train.randomInitialStep);
  EXPECT_FALSE(eval.randomInitialStep);
  EXPECT_EQ(eval.observation, train.observation);
  EXPECT_EQ(eval.dr, train.dr);
  EXPECT_EQ(eval.physicsHz, train.physicsHz);
  EXPECT_EQ(eval500.physicsHz, 500);
  EXPECT_EQ(play.observation[0].noise, FeatureSpec::Noise::None);
  EXPECT_EQ(play.critic[0].noiseStd, 0.0);
  EXPECT_EQ(play.dr, train.dr);
  EXPECT_TRUE(play.dropStartupDr);
  EXPECT_FALSE(train.dropStartupDr);
  EXPECT_FALSE(LoadLabFile(path.string(), "sim2real", play, error));
  EXPECT_NE(
      error.find("no variant 'sim2real' (the lab has eval, eval500, play, train)"),
      std::string::npos)
      << error;
}

// A variant's integrator and Newton relative step tolerance replace the lab's.
TEST(LabFileTest, AVariantReplacesTheLabsSolver) {
  std::filesystem::path const path = WriteLabFile("variant_solver.superdex_lab", "{" + kScene + R"(,
    "variants": {"parity": {"integrationMethod": "backward_euler", "newtonRelStepTol": 1e-6}}
  })");
  LabConfig train;
  LabConfig parity;
  std::string error;

  ASSERT_TRUE(LoadLabFile(path.string(), train, error)) << error;
  ASSERT_TRUE(LoadLabFile(path.string(), "parity", parity, error)) << error;

  EXPECT_EQ(train.integrationMethod, "");
  EXPECT_FALSE(train.newtonRelStepTol);
  EXPECT_EQ(parity.integrationMethod, "backward_euler");
  EXPECT_EQ(parity.newtonRelStepTol, mochi::real{1e-6});
}

// Under a physics profile a variant's integrator or Newton tolerance refuses the variant: it would
// keep the profile's other settings with another integrator or tolerance.
TEST(LabFileTest, AVariantIntegratorUnderAPhysicsProfileRefusesTheVariant) {
  std::filesystem::path const path =
      WriteLabFile("variant_profile.superdex_lab", "{" + kScene + R"(,
    "physicsProfile": "mochi_recommended_2026_11",
    "variants": {"parity": {"integrationMethod": "backward_euler"}}
  })");
  LabConfig train;
  LabConfig parity;
  std::string error;

  ASSERT_TRUE(LoadLabFile(path.string(), train, error)) << error;
  EXPECT_FALSE(LoadLabFile(path.string(), "parity", parity, error));
  EXPECT_NE(
      error.find(
          "variant 'parity' sets integrationMethod under physicsProfile "
          "'mochi_recommended_2026_11'"),
      std::string::npos)
      << error;
  std::filesystem::path const tolerance =
      WriteLabFile("variant_profile_tol.superdex_lab", "{" + kScene + R"(,
    "physicsProfile": "mochi_recommended_2026_11",
    "variants": {"parity": {"newtonRelStepTol": 1e-6}}
  })");
  LabConfig tight;
  EXPECT_FALSE(LoadLabFile(tolerance.string(), "parity", tight, error));
  EXPECT_NE(
      error.find("variant 'parity' sets newtonRelStepTol under physicsProfile"), std::string::npos)
      << error;
}

// A variant may change the episode's length and disable events by name; disabling an event the lab
// lacks, or a negative length, refuses the variant.
TEST(LabFileTest, AVariantChangesTheEpisodeLengthAndDisablesEvents) {
  std::filesystem::path const path = WriteLabFile("variant_events.superdex_lab", "{" + kScene + R"(,
    "episodeS": 50,
    "events": [{"name": "tilt", "kind": "palm_tilt"}, {"name": "push", "kind": "interval_push"}],
    "variants": {"play": {"episodeS": 60, "dropEvents": ["push"]},
                 "typo": {"dropEvents": ["pushes"]},
                 "negative": {"episodeS": -1}}
  })");
  LabConfig train;
  LabConfig play;
  std::string error;

  ASSERT_TRUE(LoadLabFile(path.string(), train, error)) << error;
  ASSERT_TRUE(LoadLabFile(path.string(), "play", play, error)) << error;

  EXPECT_EQ(train.episodeS, 50.0);
  ASSERT_EQ(train.events.size(), 2u);
  EXPECT_TRUE(train.events[1].enabled);
  EXPECT_EQ(play.episodeS, 60.0);
  ASSERT_EQ(play.events.size(), 2u);
  EXPECT_TRUE(play.events[0].enabled);
  EXPECT_EQ(play.events[1].name, "push");
  EXPECT_FALSE(play.events[1].enabled);
  EXPECT_FALSE(LoadLabFile(path.string(), "typo", play, error));
  EXPECT_NE(error.find("'pushes'"), std::string::npos) << error;
  EXPECT_FALSE(LoadLabFile(path.string(), "negative", play, error));
}

// The hold probability is a probability, and action noise is a non-negative standard deviation on
// slices that take it: not a velocity or effort command, substeps or a translationOnly delta.
TEST(LabFileTest, RefusesBadActionHoldsAndNoise) {
  std::vector<std::pair<std::string, std::string>> const cases{
      {R"(, "actionHoldProbability": 1.5)", "actionHoldProbability must be in [0, 1]"},
      {R"(, "actions": [{"controller": "arm", "noiseStd": -0.1}])",
       "noiseStd must be non-negative and finite"},
      {R"(, "actions": [{"controller": "arm", "command": "velocity", "noiseStd": 0.1}])",
       "a velocity command takes scale and clip or clipEach only"},
      {R"(, "actions": [{"controller": "arm", "deltaFrom": "measured", "substeps": true,)"
       R"( "noiseStd": 0.1}])",
       "without ema or noiseStd"},
      {R"(, "actions": [{"controller": "arm", "deltaFrom": "target", "translationOnly": true,)"
       R"( "ema": 0.5}])",
       "translationOnly is for pose deltas, without ema or noiseStd"},
      {R"(, "actions": [{"controller": "arm", "deltaFrom": "measured", "noiseStd": 0.1}])",
       "for legacyParity labs only"},
      {R"(, "actionHoldProbability": 0.05)", "for legacyParity labs only"},
      {R"(, "actions": [{"controller": "hand", "targetConstraints": true}])",
       "for legacyParity labs only"},
      {R"(, "actions": [{"controller": "hand", "command": "effort", "targetConstraints": true}])",
       "effort command takes scale and clip or clipEach only"}};
  for (auto const& [keys, expected] : cases) {
    std::filesystem::path const path =
        WriteLabFile("noise.superdex_lab", "{" + kScene + keys + "}");
    LabConfig config;
    std::string error;

    EXPECT_FALSE(LoadLabFile(path.string(), config, error)) << keys;
    EXPECT_NE(error.find(expected), std::string::npos) << error;
  }
}

// A legacy-parity lab takes the legacy action noise and held decisions.
TEST(LabFileTest, ALegacyParityLabTakesActionNoiseAndHolds) {
  std::filesystem::path const path = WriteLabFile("parity.superdex_lab", "{" + kScene + R"(,
    "legacyParity": true, "actionHoldProbability": 0.05,
    "actions": [{"controller": "arm", "deltaFrom": "measured", "noiseStd": 0.002}]
  })");
  LabConfig config;
  std::string error;

  ASSERT_TRUE(LoadLabFile(path.string(), config, error)) << error;

  EXPECT_TRUE(config.legacyParity);
  EXPECT_EQ(config.actionHoldProbability, 0.05);
  EXPECT_EQ(config.actions[0].noiseStd, mochi::real{0.002});
}

// A gravity-compensated registry robot's end effector may keep its gravity; a robot whose links all
// feel gravity, or a robot without a registry, may not.
TEST(LabFileTest, AnEndEffectorWithGravityIsForAGravityCompensatedRegistryRobot) {
  std::string const robots = R"(, "robots": "r.superdex_robots")";
  std::vector<std::string> const refused{
      kFiles + robots +
          R"(, "slots": {"arm": {"bot": "robot", "gravityCompensated": false, "endEffectorGravity": true}})",
      kFiles + R"(, "slots": {"arm": {"bot": "robot", "endEffectorGravity": true}})"};
  LabConfig config;
  std::string error;

  ASSERT_TRUE(LoadLabFile(
      WriteLabFile(
          "hand_gravity.superdex_lab",
          "{" + kFiles + robots +
              R"(, "slots": {"arm": {"bot": "robot", "endEffectorGravity": true}}})")
          .string(),
      config,
      error))
      << error;

  EXPECT_TRUE(config.slots.at("arm").endEffectorGravity);
  for (std::string const& keys : refused) {
    LabConfig bad;
    EXPECT_FALSE(LoadLabFile(
        WriteLabFile("hand_gravity_bad.superdex_lab", "{" + keys + "}").string(), bad, error))
        << keys;
    EXPECT_NE(
        error.find("endEffectorGravity: for a gravityCompensated robot of a robots registry"),
        std::string::npos)
        << error;
  }
}

// A legacy-parity lab whose slot's end effector feels gravity takes the arm's Desk load; another
// lab, a slot without endEffectorGravity or a negative mass is refused, and so is a non-finite
// center (which JSON cannot hold, but a config built in code can).
TEST(LabFileTest, OnlyALegacyParityLabTakesADeskLoad) {
  std::string const slot = kFiles +
      R"(, "robots": "r.superdex_robots", "slots": {"arm": {"bot": "robot", "endEffectorGravity": true}})";
  std::string const parity = R"(, "legacyParity": true)";
  std::string const load = R"(, "deskLoad": {"mass": 2.2, "center": [0, 0, 0.125]})";
  std::vector<std::pair<std::string, std::string>> const refused{
      {slot + load, "deskLoad is the legacy Desk load, for legacyParity labs only"},
      {kScene + parity + load, "deskLoad carries an end effector that feels gravity"},
      {slot + parity + R"(, "deskLoad": {"mass": -1, "center": [0, 0, 0]})",
       "deskLoad takes a non-negative mass and a finite center"}};
  LabConfig config;
  std::string error;

  ASSERT_TRUE(LoadLabFile(
      WriteLabFile("desk.superdex_lab", "{" + slot + parity + load + "}").string(), config, error))
      << error;

  EXPECT_EQ(config.deskLoad.mass, 2.2);
  EXPECT_EQ(config.deskLoad.center, (std::array<double, 3>{0.0, 0.0, 0.125}));
  LabConfig infinite = config;
  infinite.deskLoad.center[2] = std::numeric_limits<double>::infinity();
  EXPECT_NE(
      CheckLabConfig(infinite).find("deskLoad takes a non-negative mass and a finite center"),
      std::string::npos);
  for (auto const& [keys, expected] : refused) {
    LabConfig bad;
    EXPECT_FALSE(
        LoadLabFile(WriteLabFile("desk_bad.superdex_lab", "{" + keys + "}").string(), bad, error))
        << keys;
    EXPECT_NE(error.find(expected), std::string::npos) << error;
  }
}

TEST(LabFileTest, IncludesTheParserLocationInSyntaxErrors) {
  auto const path =
      WriteLabFile("malformed.superdex_lab", "{\n\"controlHz\": 50 \"physicsHz\": 500}");
  LabConfig config;
  std::string error;
  EXPECT_FALSE(LoadLabFile(path.string(), config, error));
  EXPECT_NE(error.find(path.string()), std::string::npos) << error;
  EXPECT_NE(error.find("syntax error at line 2"), std::string::npos) << error;
}

TEST(LabFileTest, IncludesTheParserLocationInDuplicateKeyErrors) {
  auto const path =
      WriteLabFile("duplicate_key.superdex_lab", "{\n\"controlHz\": 50,\n\"controlHz\": 100\n}");
  LabConfig config;
  std::string error;
  EXPECT_FALSE(LoadLabFile(path.string(), config, error));
  EXPECT_NE(error.find(path.string()), std::string::npos) << error;
  EXPECT_NE(error.find("\"controlHz\" twice"), std::string::npos) << error;
  EXPECT_NE(error.find("syntax error at line 3"), std::string::npos) << error;
}

TEST(LabFileTest, RequiresExactlyOneJsonObject) {
  std::string const object = "{" + kScene + "}";
  LabConfig config;
  std::string error;
  EXPECT_TRUE(LoadLabFile(
      WriteLabFile("with_whitespace.superdex_lab", object + " \t\r\n").string(), config, error))
      << error;
  for (std::string const& trailing : {std::string{"\n{}"}, std::string{"x"}}) {
    auto const path = WriteLabFile("with_trailing.superdex_lab", object + trailing);
    EXPECT_FALSE(LoadLabFile(path.string(), config, error));
    EXPECT_NE(error.find("unexpected content after the lab object"), std::string::npos) << error;
  }
}

TEST(LabFileTest, RejectsNumericOverflowAndUnreadableInput) {
  auto const overflow = WriteLabFile("overflow.superdex_lab", R"({"controlHz": 1e999})");
  LabConfig config;
  std::string error;
  EXPECT_FALSE(LoadLabFile(overflow.string(), config, error));
  EXPECT_NE(error.find("numeric overflow"), std::string::npos) << error;

  auto const directory = overflow.parent_path() / "not_a_file.superdex_lab";
  std::filesystem::create_directories(directory);
  ASSERT_TRUE(std::filesystem::is_directory(directory));
  EXPECT_FALSE(LoadLabFile(directory.string(), config, error));
  EXPECT_NE(error.find(directory.string()), std::string::npos) << error;
  EXPECT_TRUE(
      error.find("Unable to open file") != std::string::npos ||
      error.find("Failed to parse JSON stream") != std::string::npos)
      << error;
}

TEST(LabFileTest, RefusesExcessiveNestingInALabOrItsBase) {
  std::string object = "0";
  for (int i = 0; i < 100; ++i) {
    object = "{\"nested\":" + object + "}";
  }
  std::string const array = std::string(100, '[') + "0" + std::string(100, ']');
  for (std::string const& nested : {array, object}) {
    std::string const text = "{" + kScene + R"(, "metadata": )" + nested + "}";
    auto const direct = WriteLabFile("nesting.superdex_lab", text);
    WriteLabFile("bases/nesting.superdex_lab", text);
    auto const inherited =
        WriteLabFile("inherits_nesting.superdex_lab", R"({"base": "bases/nesting.superdex_lab"})");
    for (auto const& path : {direct, inherited}) {
      LabConfig config;
      std::string error;
      EXPECT_FALSE(LoadLabFile(path.string(), config, error)) << path;
      EXPECT_NE(error.find("Failed to parse JSON stream"), std::string::npos) << error;
    }
  }
}

// A key set twice in one object, at any depth, refuses the lab or its base, as picojson would keep
// the later value.
TEST(LabFileTest, RefusesAKeySetTwice) {
  WriteLabFile("bases/twice.superdex_lab", "{" + kScene + R"(, "controlHz": 25, "controlHz": 50})");
  for (auto const& [text, key] :
       {std::pair{"{" + kScene + R"(, "physicsHz": 200, "physicsHz": 500})", "physicsHz"},
        std::pair{"{" + kFiles + R"(, "slots": {"arm": {"bot": "robot", "bot": "other"}}})", "bot"},
        std::pair{"{" + kScene + R"(, "dr": [{"": 1, "": 2}]})", ""},
        std::pair{std::string{R"({"base": "bases/twice.superdex_lab"})"}, "controlHz"}}) {
    std::filesystem::path const path = WriteLabFile("twice.superdex_lab", text);
    LabConfig config;
    std::string error;

    EXPECT_FALSE(LoadLabFile(path.string(), config, error)) << text;
    EXPECT_NE(error.find("sets \"" + std::string{key} + "\" twice"), std::string::npos) << error;
  }
}

// A lab's keys replace its base's whole; the base's paths stay relative to the base, whether the
// lab's path is absolute or relative, and a base cannot name a base.
TEST(LabFileTest, MergesItsBase) {
  WriteLabFile(
      "bases/base.superdex_lab", R"({"scene": "a.mochi_bot_scene", "task": "a.mochi_bot_task",
    "robots": "robots.json", "slots": {"arm": {"bot": "robot"}}, "controlHz": 25,
    "physicsHz": 200, "variants": {"eval": {"randomInitialStep": false}}})");
  std::filesystem::path const path = WriteLabFile("lab_on_a_base.superdex_lab", R"({
    "base": "bases/base.superdex_lab", "physicsHz": 100, "variants": {"play": {"dropNoise": true}}})");
  LabConfig config;
  std::string error;

  ASSERT_TRUE(LoadLabFile(path.string(), config, error)) << error;

  EXPECT_EQ(config.controlHz, 25);
  EXPECT_EQ(config.physicsHz, 100);
  EXPECT_EQ(config.variants.size(), 1u);
  EXPECT_TRUE(config.variants.contains("play"));
  EXPECT_EQ(
      std::filesystem::path{config.botScene},
      (path.parent_path() / "bases" / "a.mochi_bot_scene").lexically_normal());
  {
    CurrentDirectoryAt const at{path.parent_path().parent_path()};
    std::filesystem::path const relative = path.parent_path().filename() / path.filename();
    ASSERT_TRUE(LoadLabFile(relative.string(), config, error)) << error;
    EXPECT_EQ(
        std::filesystem::path{config.botScene},
        (relative.parent_path() / "bases" / "a.mochi_bot_scene").lexically_normal());
  }
  // From a relative lab path no relative path leads to an absolute base's files (nor, on Windows,
  // to a base on another drive): the lab takes them absolute.
  std::filesystem::path const onAnAbsoluteBase = WriteLabFile(
      "lab_on_an_absolute_base.superdex_lab",
      R"({"base": ")" + (path.parent_path() / "bases" / "base.superdex_lab").generic_string() +
          R"("})");
  {
    CurrentDirectoryAt const at{path.parent_path()};
    ASSERT_TRUE(LoadLabFile(onAnAbsoluteBase.filename().string(), config, error)) << error;
    std::filesystem::path const baseDirectory = path.parent_path() / "bases";
    EXPECT_EQ(std::filesystem::path{config.botScene}, baseDirectory / "a.mochi_bot_scene");
    EXPECT_EQ(std::filesystem::path{config.task}, baseDirectory / "a.mochi_bot_task");
    EXPECT_EQ(std::filesystem::path{config.robots}, baseDirectory / "robots.json");
  }
  std::filesystem::path const nested = WriteLabFile(
      "lab_on_a_nested_base.superdex_lab", R"({"base": "lab_on_a_base.superdex_lab"})");
  EXPECT_FALSE(LoadLabFile(nested.string(), config, error));
  EXPECT_NE(error.find("names a base itself"), std::string::npos) << error;
}

// An unknown key, in a list, a slot or a variant too, or an unknown enum value refuses the file, in
// an error that names it with its path; so does a value of the wrong type.
TEST(LabFileTest, RefusesUnknownKeysAndValuesOfTheWrongType) {
  std::filesystem::path const path = WriteLabFile("typo.superdex_lab", "{" + kScene + R"(,
    "observations": [{"feature": "arm.joints"}, {"feature": "b", "noize": "Uniform"}]})");
  LabConfig config;
  std::string error;

  EXPECT_FALSE(LoadLabFile(path.string(), config, error));
  EXPECT_EQ(error, path.string() + ": unknown key 'observations[1].noize'");

  WriteLabFile(
      "typo.superdex_lab", "{" + kScene + R"(, "actions": [{"controller": "a", "kind": "b"}]})");
  EXPECT_FALSE(LoadLabFile(path.string(), config, error));
  EXPECT_EQ(error, path.string() + ": unknown key 'actions[0].kind'");

  WriteLabFile(
      "typo.superdex_lab", "{" + kFiles + R"(, "slots": {"arm": {"bot": "a", "baselink": "b"}}})");
  EXPECT_FALSE(LoadLabFile(path.string(), config, error));
  EXPECT_EQ(error, path.string() + ": unknown key 'slots.arm.baselink'");

  WriteLabFile(
      "typo.superdex_lab",
      "{" + kScene + R"(, "observations": [{"feature": "b", "noise": "Gausian"}]})");
  EXPECT_FALSE(LoadLabFile(path.string(), config, error));
  EXPECT_EQ(error, path.string() + ": unknown value 'Gausian' for 'observations[0].noise'");

  WriteLabFile(
      "typo.superdex_lab", "{" + kScene + R"(, "observations": [{"feature": "b", "noise": ""}]})");
  EXPECT_FALSE(LoadLabFile(path.string(), config, error));
  EXPECT_EQ(error, path.string() + ": unknown value '' for 'observations[0].noise'");

  WriteLabFile(
      "typo.superdex_lab",
      "{" + kScene + R"(, "variants": {"eval": {"randomInitalStep": false}}})");
  EXPECT_FALSE(LoadLabFile(path.string(), config, error));
  EXPECT_EQ(error, path.string() + ": unknown key 'variants.eval.randomInitalStep'");

  WriteLabFile("typo.superdex_lab", "{" + kScene + R"(, "controlHz": "fast"})");
  EXPECT_FALSE(LoadLabFile(path.string(), config, error));
  EXPECT_EQ(error, path.string() + ": values do not fit the lab's fields");

  WriteLabFile("typo.superdex_lab", "{" + kFiles + R"(, "slots": 3})");
  EXPECT_FALSE(LoadLabFile(path.string(), config, error));
  EXPECT_EQ(error.rfind(path.string() + ": a value does not fit the lab's fields", 0), 0u) << error;
}

// Action slices are checked strictly, in range; TaskEnv checks the rest against each input.
TEST(LabFileTest, RejectsBadActionSlices) {
  std::string const head = "{" + kScene + R"(, "actions": [)";
  for (
      std::string const& action : std::vector<std::string>{
          R"({"kind": "joint_position", "controller": "arm"})",
          R"({"scale": [1]})",
          R"({"controller": "arm"}, {"controller": "arm"})",
          R"({"controller": "arm", "speed": 1})",
          R"({"controller": "arm", "deltaFrom": "start"})",
          R"({"controller": "arm", "offset": "home"})",
          R"({"controller": "arm", "scale": []})",
          R"({"controller": "arm", "scale": 1})",
          R"({"controller": "arm", "clip": 0})",
          R"({"controller": "arm", "clipEach": [1, 0]})",
          R"({"controller": "arm", "clip": 1, "clipEach": [1]})",
          R"({"controller": "arm", "offset": "ref."})",
          R"({"controller": "arm", "offset": ".out"})",
          R"({"controller": "arm", "offset": "ref.out", "deltaFrom": "target"})",
          R"({"controller": "arm", "offset": "ref.out", "closureMode": "binary"})",
          R"({"controller": "arm", "command": "velocity", "offset": "ref.out"})",
          R"({"controller": "arm", "stream": "traj", "clipEach": [1]})",
          R"({"controller": "arm", "softLimitFactor": 1.5})",
          R"({"controller": "arm", "ema": 0})",
          R"({"controller": "arm", "warmupS": -1})",
          R"({"controller": "arm", "deltaFrom": "measured", "maxStep": [0.05]})",
          R"({"controller": "arm", "deltaFrom": "measured", "maxStep": [0.05, 0]})",
          R"({"controller": "arm", "maxStep": [0.05, 0.4]})",
          R"({"controller": "arm", "deltaFrom": "measured", "maxLead": [0.05, 0.4]})",
          R"({"controller": "arm", "deltaFrom": "target", "maxLead": [0.1, 0]})",
          R"({"controller": "arm", "deltaFrom": "target", "frame": "tool"})",
          R"({"controller": "arm", "deltaFrom": "target", "workspace": [0]})",
          R"({"controller": "arm", "deltaFrom": "target", "workspace": [0.1, 0.1]})",
          R"({"controller": "arm", "deltaFrom": "target", "maxTilt": -0.6})",
          R"({"controller": "arm", "command": "acceleration"})",
          R"({"controller": "arm", "command": "velocity", "warmupS": 1})",
          R"({"controller": "arm", "command": "effort"}, {"controller": "arm", "command": "effort"})",
          R"({"controller": "arm"}, "hand.closure")"}) {
    std::string const body = head + action + "]}";
    LabConfig config;
    std::string error;
    EXPECT_FALSE(LoadLabFile(WriteLabFile("bad_action.superdex_lab", body).string(), config, error))
        << body;
    EXPECT_FALSE(error.empty()) << body;
  }
}

// An absolute slice may take a component output as its offset and a clip per action value.
TEST(LabFileTest, ReadsAnOffsetOutputAndAClipPerValue) {
  std::string const body = "{" + kScene +
      R"(, "actions": [{"controller": "arm", "offset": "ref.target", "clipEach": [0.5, 2]}]})";
  LabConfig config;
  std::string error;

  ASSERT_TRUE(LoadLabFile(WriteLabFile("offset_output.superdex_lab", body).string(), config, error))
      << error;

  ASSERT_EQ(config.actions.size(), 1u);
  EXPECT_EQ(config.actions[0].offset, "ref.target");
  EXPECT_EQ(OffsetOutputOf(config.actions[0]), "ref.target");
  EXPECT_EQ(config.actions[0].clipEach, (std::vector<mochi::real>{0.5, 2}));
  EXPECT_FALSE(config.actions[0].clip);
}

// Arm actions as target deltas: each decision's move norm-clipped (maxStep), the target held
// within maxLead of the measured pose.
TEST(LabFileTest, ReadsTargetDeltasWithAStepAndALeadBound) {
  std::string const body = "{" + kScene +
      R"(, "actions": [{"controller": "arm", "deltaFrom": "target", "maxStep": [0.015, 0.13],)"
      R"( "maxLead": [0.05, 0.4]}]})";
  LabConfig config;
  std::string error;
  ASSERT_TRUE(
      LoadLabFile(WriteLabFile("target_step_lead.superdex_lab", body).string(), config, error))
      << error;
  std::vector<mochi::real> const maxStep{0.015, 0.13};
  std::vector<mochi::real> const maxLead{0.05, 0.4};
  EXPECT_EQ(config.actions.at(0).maxStep, maxStep);
  EXPECT_EQ(config.actions.at(0).maxLead, maxLead);
}

TEST(LabFileTest, ReadsStateBoundsOffByDefault) {
  std::string const body =
      "{" + kScene + R"(, "stateBounds": {"maxDisplacement": 2, "maxSpeed": 100}})";
  LabConfig bounded;
  LabConfig unbounded;
  std::string error;

  ASSERT_TRUE(LoadLabFile(WriteLabFile("bounds.superdex_lab", body).string(), bounded, error))
      << error;
  ASSERT_TRUE(LoadLabFile(
      WriteLabFile("no_bounds.superdex_lab", "{" + kScene + "}").string(), unbounded, error))
      << error;

  EXPECT_EQ(bounded.stateBounds.maxDisplacement, 2.0);
  EXPECT_EQ(bounded.stateBounds.maxSpeed, 100.0);
  EXPECT_EQ(unbounded.stateBounds.maxDisplacement, 0.0);
  EXPECT_EQ(unbounded.stateBounds.maxSpeed, 0.0);
}

// A component's random streams are "<name>/<key>", so it cannot take the name that prefixes the
// Collector's, the CLI's or DR's streams.
TEST(LabFileTest, RefusesComponentsNamedLikeOtherRandomStreams) {
  for (std::string const name : {"collector", "cli", "dr"}) {
    std::string const body =
        "{" + kScene + R"(, "commands": [{"name": ")" + name + R"(", "kind": "k", "params": {}}]})";
    LabConfig config;
    std::string error;

    bool const loaded =
        LoadLabFile(WriteLabFile("reserved.superdex_lab", body).string(), config, error);

    EXPECT_FALSE(loaded) << name;
    EXPECT_NE(error.find("'" + name + "' names the Collector's"), std::string::npos) << error;
  }
}

TEST(LabFileTest, RejectsBadFiles) {
  for (
      std::string const& body :
      {std::string{R"({"scene": "a.mochi_bot_scene"})"},
       "{" + kScene + R"(, "speed": 3})",
       "{" + kScene + R"(, "physicsHz": -1})",
       "{" + kScene + R"(, "resetSettleSteps": -1})",
       "{" + kScene + R"(, "integrationMethod": "rk4"})",
       "{" + kScene + R"(, "taskCriteriaAt": "step"})",
       "{" + kScene + R"(, "senseTiming": "now"})",
       "{" + kScene + R"(, "newtonRelStepTol": -1})",
       "{" + kScene + R"(, "newtonRelStepTol": "mochi"})",
       "{" + kScene + R"(, "variants": {"eval": {"newtonRelStepTol": -1}}})",
       "{" + kScene + R"(, "lineSearchType": "Bisection"})",
       "{" + kScene + R"(, "lineSearchMaxIter": 0})",
       "{" + kScene +
           R"(, "contactPairs": [{"pair": "spawn/cube", "params": {"penaltyCoefficient": 1e9}}]})",
       "{" + kScene + R"(, "contactPairs": [{"pair": "pair/spawn/cube|scene/floor"}]})",
       "{" + kScene +
           R"(, "contactPairs": [{"pair": "pair/spawn/cube|scene/floor",
                                   "params": {"coulombFrictionCoefficient": -0.5}}]})",
       "{" + kScene + R"(, "variants": {"eval": {"physicsHz": "fast"}}})",
       "{" + kScene + R"(, "randomInitialStep": 1})",
       "{" + kScene + R"(, "robot": {"tcpOffset": [0, 0, 0.1]}})",
       "{" + kFiles + R"(, "slots": {"arm": {"bot": "robot", "gravityCompensated": "no"}}})",
       "{" + kFiles + R"(, "slots": {"arm": "robot"}})",
       "{" + kFiles + R"(, "slots": {"arm": {"bot": "robot", "taskFrameRotation": [0, 0, 0, 0]}}})",
       "{" + kFiles + R"(, "slots": {"arm": {"bot": "robot", "endEffectorJoints": "registry"}}})",
       "{" + kFiles + R"(, "slots": {"arm": {"bot": "robot", "jointInputsAtReset": "start"}}})",
       "{" + kFiles + R"(, "clipActions": 0})",
       "{" + kFiles + R"(, "slots": {"arm": {"bot": "robot", "tcpFrame": "flange"}}})",
       "{" + kFiles +
           R"(, "robots": "r.superdex_robots", "slots": {"arm": {"bot": "robot", "tcpFrame": "tool"}}})",
       "{" + kScene + R"(, "actions": [{"kind": "closure", "controller": "hand"}]})",
       "{" + kScene + R"(, "poseClasses": {"c": {"posX": [1, 0]}}})",
       "{" + kScene + R"(, "poseClasses": {"c": {"spin": [0, 1]}}})",
       "{" + kScene + R"(, "poseClasses": {"c": {"uniformRotation": true, "yaw": [0, 1]}}})",
       "{" + kScene + R"(, "observations": [{"feature": "a", "noise": "Pink"}]})",
       "{" + kScene + R"(, "observations": [{"feature": "a", "noiseLow": 1}]})",
       "{" + kScene + R"(, "observations": [{"feature": "a"}, {"feature": "a"}]})",
       "{" + kScene + R"(, "records": [{"feature": "a", "history": 2}]})",
       "{" + kScene + R"(, "rewards": [{"name": "r", "kind": "k", "reduce": "Last"}]})",
       "{" + kScene + R"(, "metrics": [{"name": "m", "kind": "k", "reduce": "median"}]})",
       "{" + kScene + R"(, "metrics": [{"name": "m", "kind": "k", "params": [1]}]})",
       "{" + kScene + R"(, "commands": [{"name": "a.b", "kind": "k"}]})",
       "{" + kScene + R"(, "components": [{"name": "a", "kind": "k"}]})",
       "{" + kScene + R"(, "events": [{"name": "a", "kind": "k", "mode": "Reset"}]})",
       "{" + kScene + R"(, "events": [{"name": "a", "kind": "k"}],
            "commands": [{"name": "a", "kind": "c"}]})",
       "{" + kScene + R"(, "terminations": [{"name": "t"}]})",
       "{" + kScene + R"(, "dr": [{"key": "dr/nothing"}]})",
       "{" + kScene + R"(, "variants": {"train": {}}})",
       "{" + kScene + R"(, "variants": {"eval": {"dropNoise": 1}}})",
       "{" + kScene + R"(, "controlHz": 0})",
       "{" + kScene + R"(, "controlHz": 2.5})",
       "{" + kScene + R"(, "extends": "other.superdex_lab"})",
       "{" + kScene + R"(, "seed": 1.5})",
       "{" + kScene + R"(, "seed": 1e20})"}) {
    LabConfig config;
    std::string error;
    EXPECT_FALSE(LoadLabFile(WriteLabFile("bad.superdex_lab", body).string(), config, error))
        << body;
    EXPECT_FALSE(error.empty()) << body;
  }
}

} // namespace

// A file's relative paths, its base's and scene's included, resolve against its "directory",
// itself relative to the file; without one, against the file's folder. A base may not set it.
TEST(LabFileTest, ResolvesItsPathsAgainstItsDirectory) {
  std::filesystem::path const assets =
      WriteLabFile("assets/bases/base.superdex_lab", "{" + kScene + "}")
          .parent_path()
          .parent_path();
  std::filesystem::path const copy = WriteLabFile("copies/lab.superdex_lab", R"({
    "directory": "../assets", "base": "bases/base.superdex_lab", "task": "b.mochi_bot_task"})");
  LabConfig config;
  std::string error;

  ASSERT_TRUE(LoadLabFile(copy.string(), config, error)) << error;

  EXPECT_EQ(std::filesystem::path{config.directory}, assets.lexically_normal());
  EXPECT_EQ(LabDirectory(config), config.directory);
  EXPECT_EQ(std::filesystem::path{config.task}, (assets / "b.mochi_bot_task").lexically_normal());
  EXPECT_EQ(
      std::filesystem::path{config.botScene},
      (assets / "bases" / "a.mochi_bot_scene").lexically_normal());

  ASSERT_TRUE(LoadLabFile((assets / "bases" / "base.superdex_lab").string(), config, error))
      << error;
  EXPECT_EQ(std::filesystem::path{config.directory}, assets / "bases");

  WriteLabFile("assets/bases/directed.superdex_lab", "{" + kScene + R"(, "directory": "."})");
  std::filesystem::path const onADirectedBase = WriteLabFile(
      "assets/on_a_directed_base.superdex_lab", R"({"base": "bases/directed.superdex_lab"})");
  EXPECT_FALSE(LoadLabFile(onADirectedBase.string(), config, error));
  EXPECT_NE(error.find("sets directory"), std::string::npos) << error;
}

// A feature's clip is a range, which may be asymmetric; unset clips nothing.
TEST(LabFileTest, LoadsAnOptionalClip) {
  LabConfig config;
  std::string error;

  ASSERT_TRUE(LoadLabFile(
      WriteLabFile("clip.superdex_lab", "{" + kScene + R"(, "observations": [
        {"feature": "joint.position", "clip": [0, 10]}, {"feature": "joint.velocity"}]})")
          .string(),
      config,
      error))
      << error;

  ASSERT_EQ(config.observation.size(), 2u);
  EXPECT_EQ(config.observation[0].clip, (std::array<double, 2>{0.0, 10.0}));
  EXPECT_FALSE(config.observation[1].clip.has_value());
}

// A dump writes every field, those the file leaves out included, with the variant applied:
// `variants` empty, and the variant's dropped events and startup DR as file keys.
TEST(LabDumpTest, WritesEveryFieldWithTheVariantApplied) {
  std::filesystem::path const path = WriteLabFile("dump_play.superdex_lab", "{" + kScene + R"(,
    "observations": [{"feature": "joint.position", "scale": [0.5]}],
    "events": [{"name": "push", "kind": "interval_push"}],
    "variants": {"play": {"dropEvents": ["push"], "dropStartupDr": true}}
  })");
  LabConfig play;
  std::string error;
  ASSERT_TRUE(LoadLabFile(path.string(), "play", play, error)) << error;
  LabConfig const defaults;
  FeatureSpec const feature;

  std::string const text = DumpLabConfig(play);
  picojson::value dump;
  std::string problem;
  picojson::parse(dump, text.begin(), text.end(), &problem);
  ASSERT_EQ(problem, "") << text;
  picojson::object const& keys = dump.get<picojson::object>();

  EXPECT_EQ(keys.at("settleSteps").get<int64_t>(), defaults.settleSteps);
  EXPECT_EQ(keys.at("resetSettleSteps").get<int64_t>(), defaults.resetSettleSteps);
  EXPECT_TRUE(keys.at("variants").get<picojson::object>().empty());
  EXPECT_TRUE(keys.at("dropStartupDr").get<bool>());
  EXPECT_FALSE(keys.contains("contactPairs"));
  EXPECT_EQ(
      std::filesystem::path{keys.at("directory").get<std::string>()},
      std::filesystem::absolute(path.parent_path()).lexically_normal());
  picojson::object const& push =
      keys.at("events").get<picojson::array>()[0].get<picojson::object>();
  EXPECT_FALSE(push.at("enabled").get<bool>());
  picojson::object const& observed =
      keys.at("observations").get<picojson::array>()[0].get<picojson::object>();
  EXPECT_EQ(observed.at("history").get<int64_t>(), feature.history);
  EXPECT_FALSE(observed.contains("clip"));
}

TEST(PhysicsProfileTest, PinsBaseContactsAndPreservesSolverOverrides) {
  // Revisit the inheritance check when the upstream sentinel values change.
  mochi::ContactParams const inherited;
  EXPECT_FLOAT_EQ(inherited.penaltySmoothingHalfDistance, 0.005f);
  EXPECT_FLOAT_EQ(inherited.penaltyThresholdDefault, 0.001f);
  LabConfig config;
  std::string error;
  ASSERT_TRUE(LoadLabFile(
      WriteLabFile("base_contacts.superdex_lab", "{" + kScene + "}").string(), config, error))
      << error;
  EXPECT_NE(
      DumpLabConfig(config).find(R"("basePhysicsProfile": "superdex_2026_12")"), std::string::npos);
  auto const defaults = ResolvePhysicsProfile(config);
  EXPECT_FLOAT_EQ(defaults.contact.penaltySmoothingHalfDistance, 0.0001f);
  EXPECT_FLOAT_EQ(defaults.contact.penaltyThresholdDefault, 0.0001f);
  EXPECT_TRUE(defaults.integrationMethod.empty());
  EXPECT_FALSE(defaults.contactDamping.has_value());
  EXPECT_FLOAT_EQ(defaults.baseRelStepTol, 1.1920929e-6f);
  EXPECT_FALSE(defaults.baseRelStepTolReplacesScene);

  std::string const leaf = R"({"base":"base_contacts.superdex_lab", "integration": {
      "physicsProfile":"mochi_recommended_2026_11", "penaltyThresholdDefault":0,
      "penaltySmoothingHalfDistance":0.00001}})";
  ASSERT_TRUE(
      LoadLabFile(WriteLabFile("override_contacts.superdex_lab", leaf).string(), config, error))
      << error;
  auto const resolved = ResolvePhysicsProfile(config);
  EXPECT_FLOAT_EQ(resolved.contact.penaltySmoothingHalfDistance, 0.00001f);
  EXPECT_EQ(resolved.contact.penaltyThresholdDefault, 0);
  EXPECT_EQ(resolved.integrationMethod, "bdf2");
  EXPECT_EQ(resolved.contactDamping, 1);
}

TEST(PhysicsProfileTest, RejectsUnknownBaseAndInvalidOverrides) {
  LabConfig config;
  std::string error;
  ASSERT_TRUE(LoadLabFile(
      WriteLabFile("check_base.superdex_lab", "{" + kScene + "}").string(), config, error))
      << error;
  config.basePhysicsProfile = "latest";
  EXPECT_TRUE(CheckLabConfig(config).starts_with("basePhysicsProfile"));
  config.basePhysicsProfile = "superdex_2026_12";
  for (float const width : {0.0f, -0.001f, std::numeric_limits<float>::infinity()}) {
    config.penaltySmoothingHalfDistance = width;
    EXPECT_TRUE(CheckLabConfig(config).starts_with("penaltySmoothingHalfDistance"));
  }
  config.penaltySmoothingHalfDistance.reset();
  config.penaltyThresholdDefault = std::numeric_limits<float>::quiet_NaN();
  EXPECT_TRUE(CheckLabConfig(config).starts_with("penaltyThresholdDefault"));
}

// The older profile restores 1e-12 under backward Euler only; BDF2 never had it.
TEST(PhysicsProfileTest, ThePre202612ProfileRestoresTheToleranceUnderBackwardEuler) {
  LabConfig config;
  config.basePhysicsProfile = "superdex_pre_2026_12";
  auto const backwardEuler = ResolvePhysicsProfile(config);
  config.integrationMethod = "bdf2";
  auto const bdf2 = ResolvePhysicsProfile(config);

  EXPECT_FLOAT_EQ(backwardEuler.baseRelStepTol, 1e-12f);
  EXPECT_TRUE(backwardEuler.baseRelStepTolReplacesScene);
  EXPECT_FLOAT_EQ(bdf2.baseRelStepTol, 1.1920929e-6f);
  EXPECT_FALSE(bdf2.baseRelStepTolReplacesScene);
}

// A resolved lab saved before the base profiles warns how to replay it; a current one, and a lab
// written by hand, load without a word.
TEST(PhysicsProfileTest, WarnsWhenAResolvedLabPredatesTheBaseProfile) {
  auto const warnings = [](std::filesystem::path const& path) {
    std::vector<std::string> found;
    mochi::LogFn const previous = mochi::GetLogCallback();
    mochi::SetLogCallback([&](mochi::LogChannel channel, char const* message, char const*, int) {
      if (channel == mochi::LogChannel::Warning &&
          std::string_view{message}.find("basePhysicsProfile") != std::string_view::npos) {
        found.emplace_back(message);
      }
    });
    LabConfig config;
    std::string error;
    EXPECT_TRUE(LoadLabFile(path.string(), config, error)) << error;
    mochi::SetLogCallback(previous);
    return found;
  };
  std::filesystem::path const authored =
      WriteLabFile("authored_profile.superdex_lab", "{" + kScene + "}");
  EXPECT_TRUE(warnings(authored).empty());
  LabConfig config;
  std::string error;
  ASSERT_TRUE(LoadLabFile(authored.string(), config, error)) << error;
  std::string dump = DumpLabConfig(config);
  EXPECT_TRUE(warnings(WriteLabFile("current.resolved.superdex_lab", dump)).empty());
  // A trainer's copy of an authored lab sets `directory`, and the lab may set any other key.
  std::string const copy =
      "{" + kScene + R"(, "directory": "/labs", "legacyParity": true, "settleSteps": 2})";
  EXPECT_TRUE(warnings(WriteLabFile("copied_profile.superdex_lab", copy)).empty());

  std::string const key = R"("basePhysicsProfile": "superdex_2026_12",)";
  size_t const at = dump.find(key);
  ASSERT_NE(at, std::string::npos);
  dump.erase(at, key.size());
  auto const old = warnings(WriteLabFile("old.resolved.superdex_lab", dump));
  ASSERT_EQ(old.size(), 1u);
  EXPECT_NE(old[0].find("superdex_pre_2026_12"), std::string::npos);
  EXPECT_NE(old[0].find("newtonRelStepTol"), std::string::npos);
}

// The Mochi team's profile resolves to exactly its four settings, and each key the lab sets wins.
TEST(PhysicsProfileTest, TheMochiRecommendedProfileResolvesToItsSettingsUnderTheLabsKeys) {
  LabConfig none;
  LabConfig profiled;
  profiled.physicsProfile = "mochi_recommended_2026_11";
  LabConfig overridden = profiled;
  overridden.integrationMethod = "backward_euler";
  overridden.contactDamping = 0.5;
  overridden.implicitNormalForceForDissipation = false;
  overridden.fittedContactFrictionHessian = true;
  overridden.newtonRelStepTol = 1e-9;

  PhysicsProfileSettings const unset = ResolvePhysicsProfile(none);
  PhysicsProfileSettings const recommended = ResolvePhysicsProfile(profiled);
  PhysicsProfileSettings const own = ResolvePhysicsProfile(overridden);

  EXPECT_EQ(unset.integrationMethod, "");
  EXPECT_EQ(unset.contactDamping, std::nullopt);
  EXPECT_EQ(unset.implicitNormalForceForDissipation, std::nullopt);
  EXPECT_EQ(unset.fittedContactFrictionHessian, std::nullopt);
  EXPECT_EQ(unset.newtonRelStepTol, std::nullopt);
  EXPECT_EQ(recommended.integrationMethod, "bdf2");
  EXPECT_EQ(recommended.contactDamping, std::optional<mochi::real>{1});
  EXPECT_EQ(recommended.implicitNormalForceForDissipation, std::optional<bool>{true});
  EXPECT_EQ(recommended.fittedContactFrictionHessian, std::optional<bool>{false});
  EXPECT_EQ(recommended.newtonRelStepTol, std::optional<mochi::real>{mochi::kDefaultRelStepTol});
  EXPECT_EQ(own.integrationMethod, "backward_euler");
  EXPECT_EQ(own.contactDamping, std::optional<mochi::real>{0.5});
  EXPECT_EQ(own.implicitNormalForceForDissipation, std::optional<bool>{false});
  EXPECT_EQ(own.fittedContactFrictionHessian, std::optional<bool>{true});
  EXPECT_EQ(own.newtonRelStepTol, std::optional<mochi::real>{1e-9});
}

// successMetric must name one of the lab's metrics, and is no key of a dump that leaves it empty.
TEST(SuccessMetricTest, NamesALabMetricAndIsDumpedOnlyWhenSet) {
  LabConfig unset;
  std::string error;
  ASSERT_TRUE(LoadLabFile(
      WriteLabFile("success_metric_unset.superdex_lab", "{" + kScene + "}").string(), unset, error))
      << error;
  LabConfig named = unset;
  named.metrics.push_back({.name = "lift/episode_success", .kind = "feature"});
  named.successMetric = "lift/episode_success";
  LabConfig unknown = named;
  unknown.successMetric = "lift/at_goal";

  EXPECT_EQ(CheckLabConfig(named).find("successMetric"), std::string::npos);
  EXPECT_EQ(
      CheckLabConfig(unknown), "successMetric 'lift/at_goal' names none of the lab's metrics");
  EXPECT_EQ(DumpLabConfig(unset).find("successMetric"), std::string::npos);
  EXPECT_NE(
      DumpLabConfig(named).find(R"("successMetric": "lift/episode_success")"), std::string::npos);
}

// An unknown profile and a negative or non-finite damping refuse the lab; the profile and the
// three physics keys are no keys of a dump that leaves them out.
TEST(PhysicsProfileTest, ProfileAndKeysAreCheckedAndDumpedOnlyWhenSet) {
  LabConfig unset;
  std::string error;
  ASSERT_TRUE(LoadLabFile(
      WriteLabFile("profile_unset.superdex_lab", "{" + kScene + "}").string(), unset, error))
      << error;
  LabConfig unknown = unset;
  unknown.physicsProfile = "mochi_recommended";
  LabConfig negative = unset;
  negative.contactDamping = -1;

  std::string const text = DumpLabConfig(unset);

  EXPECT_EQ(CheckLabConfig(unknown), "physicsProfile: empty or \"mochi_recommended_2026_11\"");
  EXPECT_EQ(CheckLabConfig(negative), "contactDamping must be non-negative and finite");
  for (char const* key :
       {"physicsProfile",
        "implicitNormalForceForDissipation",
        "fittedContactFrictionHessian",
        "contactDamping"}) {
    EXPECT_EQ(text.find(key), std::string::npos) << key;
  }
}

// An unset solveFailure is no key of the dump, so labs that leave it out dump as before; a set one
// is.
TEST(LabDumpTest, SolveFailureIsDumpedOnlyWhenSet) {
  std::string const filter = R"(, "actionFilters": [{"kind": "joint_qp", "controller": "arm")";
  std::string error;
  LabConfig unset;
  ASSERT_TRUE(LoadLabFile(
      WriteLabFile("solve_failure_unset.superdex_lab", "{" + kScene + filter + "}]}").string(),
      unset,
      error))
      << error;
  std::string const unsetText = DumpLabConfig(unset);
  EXPECT_EQ(unsetText.find("solveFailure"), std::string::npos) << unsetText;
  LabConfig set;
  ASSERT_TRUE(LoadLabFile(
      WriteLabFile(
          "solve_failure_set.superdex_lab",
          "{" + kScene + filter + R"(, "solveFailure": "fault"}]})")
          .string(),
      set,
      error))
      << error;
  EXPECT_NE(DumpLabConfig(set).find(R"("solveFailure")"), std::string::npos);
}

// Unset effortInfeasible and startInsideSafety are no keys of the dump, so labs that leave them out
// dump as before; set ones are.
TEST(LabDumpTest, EffortInfeasibleAndStartInsideSafetyAreDumpedOnlyWhenSet) {
  std::string const filter = R"(, "actionFilters": [{"kind": "joint_qp", "controller": "arm", )"
                             R"("collisionGeometry": "geometry.json")";
  std::string error;
  LabConfig unset;
  ASSERT_TRUE(LoadLabFile(
      WriteLabFile("effort_start_unset.superdex_lab", "{" + kScene + filter + "}]}").string(),
      unset,
      error))
      << error;
  std::string const unsetText = DumpLabConfig(unset);
  EXPECT_EQ(unsetText.find("effortInfeasible"), std::string::npos) << unsetText;
  EXPECT_EQ(unsetText.find("startInsideSafety"), std::string::npos) << unsetText;
  LabConfig set;
  ASSERT_TRUE(LoadLabFile(
      WriteLabFile(
          "effort_start_set.superdex_lab",
          "{" + kScene + filter +
              R"(, "effortInfeasible": "drop", "startInsideSafety": "hold_gap"}]})")
          .string(),
      set,
      error))
      << error;
  std::string const setText = DumpLabConfig(set);
  EXPECT_NE(setText.find(R"("effortInfeasible")"), std::string::npos) << setText;
  EXPECT_NE(setText.find(R"("startInsideSafety")"), std::string::npos) << setText;
}

// An unset elastoPlasticFriction is no key of the dump, so labs that leave it out dump as before;
// a set one, either value, loads back.
TEST(LabDumpTest, ElastoPlasticFrictionIsDumpedOnlyWhenSet) {
  LabConfig unset;
  std::string error;
  ASSERT_TRUE(LoadLabFile(
      WriteLabFile("friction_unset.superdex_lab", "{" + kScene + "}").string(), unset, error))
      << error;
  std::string const unsetText = DumpLabConfig(unset);
  EXPECT_EQ(unsetText.find("elastoPlasticFriction"), std::string::npos) << unsetText;

  for (bool const value : {false, true}) {
    std::string const text = value ? "true" : "false";
    LabConfig set;
    LabConfig reloaded;
    ASSERT_TRUE(LoadLabFile(
        WriteLabFile(
            "friction_" + text + ".superdex_lab",
            "{" + kScene + R"(, "elastoPlasticFriction": )" + text + "}")
            .string(),
        set,
        error))
        << error;
    ASSERT_TRUE(LoadLabFile(
        WriteLabFile("elsewhere/friction_" + text + ".superdex_lab", DumpLabConfig(set)).string(),
        reloaded,
        error))
        << error;

    EXPECT_EQ(set.elastoPlasticFriction, std::optional<bool>{value});
    EXPECT_EQ(reloaded.elastoPlasticFriction, std::optional<bool>{value});
  }
}

// A dump of a lab loaded from a relative path loads, from another folder and as the lab's training
// variant, back to the config it was written from, and its own dump is the same text.
TEST(LabDumpTest, LoadsBackFromElsewhereToTheConfigItWasWrittenFrom) {
  std::filesystem::path const path = WriteLabFile("dump_source.superdex_lab", "{" + kScene + R"(,
    "observations": [{"feature": "joint.position", "scale": [0.1], "clip": [0, 10],
                      "noise": "Gaussian", "noiseStd": 0.01}],
    "events": [{"name": "push", "kind": "interval_push", "params": {"speed": 0.3}}],
    "contactPairs": [{"pair": "pair/spawn/cube|scene/floor",
                      "params": {"coulombFrictionCoefficient": 0.4}}],
    "variants": {"play": {"dropEvents": ["push"], "dropNoise": true, "dropStartupDr": true}}
  })");
  LabConfig play;
  LabConfig reloaded;
  std::string error;
  std::string text;
  {
    CurrentDirectoryAt const at{path.parent_path().parent_path()};
    ASSERT_TRUE(LoadLabFile(
        (path.parent_path().filename() / path.filename()).string(), "play", play, error))
        << error;
    text = DumpLabConfig(play);
  }

  ASSERT_TRUE(
      LoadLabFile(WriteLabFile("elsewhere/dump.superdex_lab", text).string(), reloaded, error))
      << error;

  EXPECT_EQ(DumpLabConfig(reloaded), text);
  EXPECT_EQ(reloaded.observation, play.observation);
  mochi::ContactPairParamsOverride floor;
  floor.coulombFrictionCoefficient = static_cast<mochi::real>(0.4);
  ASSERT_EQ(reloaded.contactPairs.size(), 1u);
  EXPECT_EQ(reloaded.contactPairs[0].pair, "pair/spawn/cube|scene/floor");
  EXPECT_EQ(reloaded.contactPairs[0].params, floor);
  EXPECT_EQ(reloaded.observation[0].scale[0], 0.1f);
  EXPECT_EQ(reloaded.observation[0].clip, (std::array<double, 2>{0.0, 10.0}));
  EXPECT_EQ(
      std::filesystem::weakly_canonical(reloaded.botScene),
      std::filesystem::weakly_canonical(path.parent_path() / "a.mochi_bot_scene"));
  EXPECT_EQ(reloaded.events[0].params, play.events[0].params);
  EXPECT_FALSE(reloaded.events[0].enabled);
  EXPECT_TRUE(reloaded.dropStartupDr);
}

// A config without a directory (built in code, or loaded from a bare file name) dumps the working
// directory, which its relative paths resolve against.
TEST(LabDumpTest, AConfigWithoutADirectoryDumpsTheWorkingDirectory) {
  LabConfig config;
  std::string error;
  ASSERT_TRUE(LoadLabFile(
      WriteLabFile("no_directory.superdex_lab", "{" + kScene + "}").string(), config, error))
      << error;
  config.directory.clear();
  config.source.clear();
  LabConfig reloaded;

  ASSERT_TRUE(LoadLabFile(
      WriteLabFile("elsewhere/no_directory.superdex_lab", DumpLabConfig(config)).string(),
      reloaded,
      error))
      << error;

  EXPECT_EQ(std::filesystem::path{reloaded.directory}, std::filesystem::current_path());
}

// Every lab under assets/tasks, in each of its variants, loads back from its dump to the same
// dump. Public builds skip internal/ folders, which the export does not hold.
TEST(LabDumpTest, EveryLabAndVariantRoundTrips) {
  std::filesystem::path const tasks = test::Assets("tasks");
  ASSERT_TRUE(std::filesystem::exists(tasks)) << "no assets";
  int pairs = 0;
#ifdef _WIN32
  std::wstring const abs =
      std::filesystem::absolute(tasks).lexically_normal().make_preferred().wstring();
  std::filesystem::path const walkRoot{
      (abs.starts_with(L"\\\\?\\") || abs.starts_with(L"\\\\.\\")) ? abs
          : abs.starts_with(L"\\\\")                               ? L"\\\\?\\UNC\\" + abs.substr(2)
                                                                   : L"\\\\?\\" + abs};
#else
  std::filesystem::path const& walkRoot = tasks;
#endif
  for (auto it = std::filesystem::recursive_directory_iterator(walkRoot);
       it != std::filesystem::recursive_directory_iterator();
       ++it) {
    std::filesystem::path const& entryPath = it->path();
    if (!MOCHI_INTERNAL && it->is_directory() && entryPath.filename() == "internal") {
      it.disable_recursion_pending();
      continue;
    }
    if (entryPath.extension() != ".superdex_lab" || entryPath.stem().extension() == ".base") {
      continue;
    }
    std::filesystem::path const lab = tasks / entryPath.lexically_relative(walkRoot);
    LabConfig train;
    std::string error;
    ASSERT_TRUE(LoadLabFile(lab.string(), train, error)) << error;
    std::vector<std::string> variants{kTrainVariant};
    variants.reserve(train.variants.size() + 1);
    for (auto const& [name, variant] : train.variants) {
      variants.push_back(name);
    }
    for (std::string const& variant : variants) {
      LabConfig config;
      LabConfig reloaded;
      ASSERT_TRUE(LoadLabFile(lab.string(), variant, config, error)) << error;
      std::string const text = DumpLabConfig(config);

      ASSERT_TRUE(
          LoadLabFile(WriteLabFile("round_trip.superdex_lab", text).string(), reloaded, error))
          << lab << " " << variant << ": " << error;

      EXPECT_EQ(DumpLabConfig(reloaded), text) << lab << " " << variant;
      ++pairs;
    }
  }
  EXPECT_GT(pairs, 0);
}

TEST(LabAuthoringTest, SectionsCoverEveryResolvedFieldOnceWithTheSameType) {
  auto const structInfo = [](SReflect::TypeInfo const& type) -> SReflect::StructTypeInfo const& {
    return static_cast<SReflect::StructTypeInfo const&>(type);
  };
  auto const& config = structInfo(SReflect::GetTypeInfo<LabConfig>());
  std::set<std::string> expected;
  for (auto const* field : config._fields) {
    expected.insert(field->_name);
  }
  for (std::string const name :
       {"metadata",
        "scene",
        "task",
        "directory",
        "labOverrides",
        "collisionPolicy",
        "dynamicObstacles",
        "variants",
        "verification"}) {
    EXPECT_EQ(expected.erase(name), 1u);
  }
  std::set<std::string> owned;
  for (auto const* type : std::array{
           &SReflect::GetTypeInfo<LabEmbodimentSection>(),
           &SReflect::GetTypeInfo<LabControlSection>(),
           &SReflect::GetTypeInfo<LabIntegrationSection>(),
           &SReflect::GetTypeInfo<LabResetSection>(),
           &SReflect::GetTypeInfo<LabOutputsSection>()}) {
    for (auto const* field : structInfo(*type)._fields) {
      EXPECT_TRUE(owned.insert(field->_name).second) << field->_name;
      auto const* resolved = config.FindField(field->_name);
      ASSERT_NE(resolved, nullptr) << field->_name;
      EXPECT_EQ(field->_innerTypeInfo, resolved->_innerTypeInfo) << field->_name;
    }
  }
  EXPECT_EQ(owned, expected);
}

TEST(LabAuthoringTest, InlineJsonChecksKeysAndConsumesTheWholeObject) {
  std::string error;
  EXPECT_TRUE(FlattenLabJson(R"({"bogus":1})", error).empty());
  EXPECT_NE(error.find("bogus"), std::string::npos) << error;
  EXPECT_TRUE(FlattenLabJson(R"({"control":{"controlHz":50}}{})", error).empty());
  EXPECT_NE(error.find("unexpected content"), std::string::npos) << error;
  EXPECT_TRUE(FlattenLabJson(R"({"":1,"":2})", error).empty());
  EXPECT_NE(error.find("twice"), std::string::npos) << error;
  EXPECT_EQ(
      FlattenLabJson("{\"control\":{\"controlHz\":50}} \r\n\t", error), R"({"controlHz":50})");
  EXPECT_TRUE(error.empty()) << error;
}

TEST(LabAuthoringTest, SectionsResolveToTheSameFlatDump) {
  std::string const flat = "{" + kScene + R"(,
    "controlHz": 50, "physicsHz": 200, "episodeS": 8, "seed": 7,
    "actions": [{"controller": "arm", "scale": [0.25]}],
    "observations": [{"feature": "arm.joints"}],
    "variants": {"eval": {"episodeS": 4, "dropNoise": true, "physicsHz": 400,
                            "actuatorMode": "explicit"}}
  })";
  std::string const sectioned = "{" + kFiles + R"(,
    "embodiment": {"slots": {"arm": {"bot": "robot"}}},
    "control": {"controlHz": 50, "actions": [{"controller": "arm", "scale": [0.25]}]},
    "integration": {"physicsHz": 200},
    "reset": {"episodeS": 8, "seed": 7},
    "outputs": {"observations": [{"feature": "arm.joints"}]},
    "variants": {"eval": {"reset": {"episodeS": 4}, "outputs": {"dropNoise": true},
                            "integration": {"physicsHz": 400},
                            "embodiment": {"actuatorMode": "explicit"}}}
  })";
  auto const flatPath = WriteLabFile("author_flat.superdex_lab", flat);
  auto const sectionsPath = WriteLabFile("author_sections.superdex_lab", sectioned);
  for (std::string const variant : {"train", "eval"}) {
    SCOPED_TRACE(variant);
    LabConfig oldConfig;
    LabConfig newConfig;
    LabConfig reloaded;
    std::string error;
    ASSERT_TRUE(LoadLabFile(flatPath.string(), variant, oldConfig, error)) << error;
    ASSERT_TRUE(LoadLabFile(sectionsPath.string(), variant, newConfig, error)) << error;
    std::string const dump = DumpLabConfig(newConfig);
    EXPECT_EQ(dump, DumpLabConfig(oldConfig));
    ASSERT_TRUE(LoadLabFile(
        WriteLabFile("roundtrip_sections.superdex_lab", dump).string(), reloaded, error))
        << error;
    EXPECT_EQ(DumpLabConfig(reloaded), dump);
    EXPECT_EQ(newConfig.controlHz, 50);
    EXPECT_EQ(newConfig.physicsHz, variant == "eval" ? 400 : 200);
    EXPECT_EQ(newConfig.seed, 7u);
  }
}

TEST(LabAuthoringTest, FlattensEachFileBeforeWholeKeyBaseMerging) {
  std::string const base = "{" + kScene + R"(,
    "control": {"controlHz": 50, "actions": [{"controller": "arm", "scale": [0.25]}]},
    "outputs": {"observations": [{"feature": "arm.joints"}],
                 "measurements": {"arm": "encoder", "hand": "other"}},
    "reset": {"episodeS": 8, "seed": 7, "poseClasses": {"old": {"posX": [1, 2]}}}
  })";
  WriteLabFile("section_base/base.superdex_lab", base);
  auto const child = WriteLabFile("section_base/child/child.superdex_lab", R"({
    "base": "../base.superdex_lab",
    "control": {"clipActions": 1},
    "outputs": {"observations": [], "measurements": {"arm": "new"}},
    "reset": {"poseClasses": {"new": {"posY": [3, 4]}}}
  })");
  LabConfig config;
  std::string error;
  ASSERT_TRUE(LoadLabFile(child.string(), config, error)) << error;
  EXPECT_EQ(config.controlHz, 50);
  ASSERT_EQ(config.actions.size(), 1u);
  EXPECT_EQ(config.actions.front().scale, std::vector<mochi::real>{0.25});
  EXPECT_TRUE(config.observation.empty());
  EXPECT_EQ(config.measurements, (std::unordered_map<std::string, std::string>{{"arm", "new"}}));
  EXPECT_EQ(config.poseClasses.size(), 1u);
  EXPECT_TRUE(config.poseClasses.contains("new"));
  EXPECT_EQ(config.seed, 7u);
  EXPECT_EQ(config.botScene, (child.parent_path().parent_path() / "a.mochi_bot_scene").string());
}

TEST(LabAuthoringTest, MixedFormatsKeepBaseLinkGroupsPathsAndPerKeyOverrides) {
  auto const registry = LabRobots();
  ASSERT_FALSE(registry.empty());
  std::string const base = "{" + kFiles + R"(,
    "slots": {"hand": {"bot": "wuji", "linkGroupsFrom": {
      "robots": ")" +
      registry.generic_string() + R"(", "endEffector": "wuji_hand2_beta1"}}},
    "controlHz": 50, "episodeS": 8, "seed": 7
  })";
  picojson::value parsed;
  std::string parseError;
  picojson::parse(parsed, base.begin(), base.end(), &parseError);
  ASSERT_TRUE(parseError.empty());
  auto const basePath = WriteLabFile("mixed/base.superdex_lab", "{}");
  std::filesystem::path const localRegistry =
      StageWritableCopy(registry, "mixed/robots.superdex_robots");
  std::string const relativeRegistry =
      localRegistry.lexically_relative(basePath.parent_path()).generic_string();
  ASSERT_FALSE(relativeRegistry.empty());
  for (bool const sectionedBase : {false, true}) {
    auto baseKeys = parsed.get<picojson::object>();
    auto& from = baseKeys["slots"]
                     .get<picojson::object>()["hand"]
                     .get<picojson::object>()["linkGroupsFrom"]
                     .get<picojson::object>();
    from["robots"] = picojson::value{relativeRegistry};
    if (sectionedBase) {
      picojson::object embodiment{{"slots", baseKeys.at("slots")}};
      baseKeys.erase("slots");
      baseKeys["embodiment"] = picojson::value{embodiment};
    }
    WriteLabFile("mixed/base.superdex_lab", picojson::value{baseKeys}.serialize());
    std::string const childFields =
        sectionedBase ? R"("clipActions": 1)" : R"("control": {"clipActions": 1})";
    auto const child = WriteLabFile(
        "mixed/child/lab.superdex_lab", R"({"base": "../base.superdex_lab", )" + childFields + "}");
    LabConfig config;
    std::string error;
    ASSERT_TRUE(LoadLabFile(child.string(), config, error)) << error;
    EXPECT_EQ(config.controlHz, 50);
    EXPECT_EQ(config.clipActions, 1);
    EXPECT_EQ(config.episodeS, 8);
    EXPECT_EQ(config.seed, 7u);
    EXPECT_FALSE(config.slots.at("hand").linkGroups.empty());
    EXPECT_TRUE(config.slots.at("hand").linkGroupsFrom.empty());
    EXPECT_EQ(config.botScene, (basePath.parent_path() / "a.mochi_bot_scene").string());
  }
}

TEST(LabAuthoringTest, RejectsWrongSectionsDuplicatesAndUnknownKeys) {
  for (std::string const fields :
       {R"("control": [])",
        R"("reset": null)",
        R"("embodiment": false)",
        R"("outputs": 1)",
        R"("integration": "bdf2")",
        R"("control": {"physicsHz": 200})",
        R"("embodiment": {"controlHz": 20})",
        R"("slot": {})",
        R"("outputs": {"observatons": []})",
        R"("reset": {"scene": "other"})",
        R"("controlHz": 20, "control": {"controlHz": 20})",
        R"("observations": [], "outputs": {"observations": []})",
        R"("variants": {"eval": {"dropNoise": true, "outputs": {"dropNoise": true}}})",
        R"("variants": {"eval": {"control": {"actions": []}}})",
        R"("variants": {"eval": {"reset": {"dropNoise": true}}})",
        R"("variants": {"eval": {"embodiment": []}})",
        R"("outputs": {"observations": [{"feature": "arm.joints", "typo": 1}]})"}) {
    SCOPED_TRACE(fields);
    auto const path = WriteLabFile("bad_sections.superdex_lab", "{" + kScene + "," + fields + "}");
    LabConfig config;
    std::string error;
    EXPECT_FALSE(LoadLabFile(path.string(), config, error));
    EXPECT_NE(error.find(path.string()), std::string::npos) << error;
  }
}

TEST(LabAuthoringTest, RejectsInvalidBaseSectionsEvenWhenTheChildOverridesThem) {
  WriteLabFile("bad_section_base.superdex_lab", "{" + kScene + R"(,
    "controlHz": 20, "control": {"controlHz": 20}
  })");
  LabConfig config;
  std::string error;
  auto const child = WriteLabFile("hide_bad_sections.superdex_lab", R"({
    "base": "bad_section_base.superdex_lab", "control": {"controlHz": 50}
  })");
  EXPECT_FALSE(LoadLabFile(child.string(), config, error));
  EXPECT_NE(error.find("bad_section_base.superdex_lab"), std::string::npos) << error;
  EXPECT_NE(error.find("both flat"), std::string::npos) << error;
}

TEST(LabAuthoringTest, EveryReflectedLabConfigAndSlotBotFieldHasLabFieldOwnerAttribute) {
  auto const checkStruct = [](SReflect::TypeInfo const& type, auto lookupFn, char const* name) {
    auto const& s = static_cast<SReflect::StructTypeInfo const&>(type);
    for (SReflect::FieldTypeInfo const* field : s._fields) {
      auto const* attr = field->GetAttribute<Attribute_LabFieldOwner>();
      ASSERT_NE(attr, nullptr) << name << "." << field->_name
                               << " is missing SUPERDEX_LAB_OWNER(...) reflection attribute";
      auto const looked = lookupFn(std::string_view{field->_name});
      ASSERT_TRUE(looked.has_value()) << name << "." << field->_name;
      EXPECT_EQ(*looked, attr->owner) << name << "." << field->_name;
    }
  };
  checkStruct(SReflect::GetTypeInfo<LabConfig>(), LabConfigFieldOwner, "LabConfig");
  checkStruct(SReflect::GetTypeInfo<SlotBot>(), SlotBotFieldOwner, "SlotBot");
  EXPECT_EQ(LabConfigFieldOwner("dropDr"), LabFieldOwner::LeafOnly);
  EXPECT_FALSE(LabConfigFieldOwner("population").has_value());
}

namespace {

void ExpectLoadLabFailsWith(std::filesystem::path const& path, char const* needle) {
  LabConfig cfg;
  std::string err;
  EXPECT_FALSE(LoadLabFile(path.generic_string(), cfg, err)) << path.filename();
  EXPECT_NE(err.find(needle), std::string::npos) << path.filename() << ": " << err;
}

} // namespace

TEST(LabAuthoringTest, ATaskBaseNamesEntriesOfThePartItSharesWithOtherTasks) {
  WriteLabFile("part/t.superdex_task", "{}");
  std::filesystem::path const part = WriteLabFile("part/part.superdex_lab", R"({
    "task": "t.superdex_task", "episodeS": 5, "settleSteps": 3,
    "observations": [{"name": "a", "feature": "x"}, {"name": "b", "feature": "y", "history": 2}],
    "dr": [{"key": "link.mass.scale", "temporal": "startup", "target": "bot/arm_left/links/arm",
            "distribution": ["uniform", 0.9, 1.1]}],
    "metrics": [{"name": "twice", "kind": "k", "reduce": "Mean"},
                {"name": "twice", "kind": "k", "reduce": "Last"}],
    "records": [{"feature": "unnamed"}]})");
  WriteLabFile("part/nested.superdex_lab", R"({"base": "part.superdex_lab"})");
  WriteLabFile("part_station.superdex_lab", R"({"scene": "s.superdex_scene", "physicsHz": 200})");
  std::filesystem::path const lab = WriteLabFile("lab_on_a_part.superdex_lab", R"({
    "base": "task_on_a_part.superdex_lab", "embodimentBase": "part_station.superdex_lab",
    "controlHz": 50, "slots": {"left": {
      "bot": "arm_left", "gravityCompensated": false, "endEffectorGravity": false,
      "controllerModelSource": "golden_ir", "controllerCalibration": {"mode": "zero"},
      "controllerLimits": {}}}})");

  WriteLabFile("task_on_a_part.superdex_lab", R"({
    "base": "part/part.superdex_lab", "episodeS": 1, "dr": ["link.mass.scale"], "metrics": [],
    "observations": ["b", {"name": "c", "feature": "z"}, "a"], "records": []})");
  LabConfig config;
  std::string error;
  ASSERT_TRUE(LoadLabFile(lab.string(), config, error)) << error;
  ASSERT_EQ(config.observation.size(), 3u);
  EXPECT_EQ(config.observation[0].name, "b");
  EXPECT_EQ(config.observation[0].history, 2);
  EXPECT_EQ(config.observation[1].name, "c");
  EXPECT_EQ(config.observation[2].name, "a");
  EXPECT_EQ(config.episodeS, 1);
  EXPECT_EQ(config.settleSteps, 3);
  EXPECT_NE(config.dr.find("bot/arm_left/links/arm"), std::string::npos) << config.dr;
  EXPECT_EQ(std::filesystem::path{config.task}, part.parent_path() / "t.superdex_task");
  EXPECT_EQ(std::filesystem::path{config.sharedBaseSource}, part);

  for (auto const& [task, problem] :
       {std::pair{R"("part/part.superdex_lab", "rewards": ["d"])", "rewards names 'd', which"},
        std::pair{R"("part/part.superdex_lab", "metrics": ["twice"])", "has more than once"},
        std::pair{R"("part/part.superdex_lab", "records": [""])", "records names '', which"},
        std::pair{
            R"("part/part.superdex_lab", "dr": [], "metrics": [], "records": [])",
            "needs its own observations, [] for none"},
        std::pair{R"("part/nested.superdex_lab")", "nested.superdex_lab names 'base'"}}) {
    WriteLabFile("task_on_a_part.superdex_lab", std::string{R"({"base": )"} + task + "}");
    ExpectLoadLabFailsWith(lab, problem);
  }
}

TEST(LabAuthoringTest, ThreeAxisMergeSlotMapOwnershipConflictAndTypedOverrides) {
  WriteLabFile("ma_t.superdex_task", R"({"physicsHz": 200, "episodeS": 5.0})");
  WriteLabFile(
      "ma_embodiment.superdex_lab",
      R"({
        "scene": "station_unit1.superdex_scene",
        "physicsHz": 200,
        "slots": {"left": {"bot": "arm_left", "gravityCompensated": false, "endEffectorGravity": false}},
        "dr": [{"key": "dr/fleet/arm/joint/j1/friction", "distribution": ["uniform", 0.1, 0.2]}]
      })");
  WriteLabFile(
      "ma_control.superdex_lab",
      R"({
        "controlHz": 50,
        "actions": [],
        "collisionPolicy": {"include": ["self", "scene"]},
        "slots": {
          "arm": {
            "controllerModelSource": "golden_ir",
            "controllerCalibration": {"mode": "vetted_calibration", "apparentArmature": {"j1": 0.12}},
            "controllerLimits": {
              "velocityLimits": {"j1": 3.0},
              "effortLimits": {"j1": 40.0},
              "velocityEnvelope": {"positionLower": [-2.0], "positionUpper": [2.0], "gain": [4.0], "offset": [0.1]}
            }
          }
        }
      })");
  WriteLabFile(
      "ma_task_base.superdex_lab",
      R"({
        "task": "ma_t.superdex_task",
        "episodeS": 1.0,
        "dr": [
          {"key": "link.mass.scale", "temporal": "startup", "target": "bot/arm_left/links/arm", "distribution": ["uniform", 0.9, 1.1]},
          {"key": "dr/robot/actuator_damping_scale", "temporal": "startup", "target": "slot/actuator/arm/hand", "distribution": ["uniform", 0.9, 1.1]},
          {"key": "dr/robot/actuator_damping_scale", "temporal": "startup", "target": "actuator/arm/hand", "distribution": ["uniform", 0.9, 1.1]}
        ]
      })");
  WriteLabFile(
      "ma_task_base_nodr.superdex_lab", R"({"task": "ma_t.superdex_task", "episodeS": 1.0})");

  // 1) Clean 3-axis composition with slotMap, typed scene/bot overrides, and fleet dropDr
  //    (both with a surviving ordinary DR entry and when dropping the sole fleet key).
  auto const leafPath = WriteLabFile(
      "ma_leaf.superdex_lab",
      R"({
        "base": "ma_task_base.superdex_lab",
        "embodimentBase": "ma_embodiment.superdex_lab",
        "controlBase": "ma_control.superdex_lab",
        "slotMap": {"arm": "left"},
        "dropDr": [{"key": "dr/fleet/arm/joint/j1/friction"}],
        "sceneOverrides": [{"at": "bots/arm_left/parentFromBot", "value": {"translation": [0.1, 0.0, 0.5]}}],
        "slots": {"left": {"botOverrides": [{"at": "links/arm/mass", "value": 2.5}]}}
      })");
  {
    LabConfig cfg;
    std::string err;
    ASSERT_TRUE(LoadLabFile(leafPath.generic_string(), cfg, err)) << err;
    EXPECT_TRUE(cfg.multiAxis);
    EXPECT_EQ(cfg.controlHz, 50);
    EXPECT_EQ(cfg.physicsHz, 200);
    ASSERT_TRUE(cfg.slots.contains("left"));
    EXPECT_EQ(cfg.slots.at("left").controllerModelSource, "golden_ir");
    ASSERT_EQ(cfg.sceneOverrides.size(), 1u);
    EXPECT_EQ(std::string(cfg.sceneOverrides[0].at), "bots/arm_left/parentFromBot");
    ASSERT_EQ(cfg.slots.at("left").botOverrides.size(), 1u);
    EXPECT_EQ(std::string(cfg.slots.at("left").botOverrides[0].at), "links/arm/mass");
    EXPECT_EQ(cfg.dr.find("dr/fleet/"), std::string::npos) << cfg.dr;
    EXPECT_NE(cfg.dr.find("link.mass.scale"), std::string::npos) << cfg.dr;
    // The slot is renamed; a bot that has the logical slot's name is not.
    EXPECT_NE(cfg.dr.find("slot/actuator/left/hand"), std::string::npos) << cfg.dr;
    EXPECT_NE(cfg.dr.find("\"actuator/arm/hand"), std::string::npos) << cfg.dr;
  }
  {
    auto const soleDropLeaf = WriteLabFile(
        "ma_leaf_drop_all.superdex_lab",
        R"({
          "base": "ma_task_base_nodr.superdex_lab",
          "embodimentBase": "ma_embodiment.superdex_lab",
          "controlBase": "ma_control.superdex_lab",
          "slotMap": {"arm": "left"},
          "dropDr": [{"key": "dr/fleet/arm/joint/j1/friction"}]
        })");
    LabConfig cfg;
    std::string err;
    ASSERT_TRUE(LoadLabFile(soleDropLeaf.generic_string(), cfg, err)) << err;
    EXPECT_TRUE(cfg.dr.empty()) << cfg.dr;
  }

  // 2) Cross-axis ownership conflict, duplicate leaf event, and non-empty fleet dropDr target.
  WriteLabFile(
      "ma_bad_control.superdex_lab",
      R"({"controlHz": 50, "scene": "station_unit1.superdex_scene"})");
  ExpectLoadLabFailsWith(
      WriteLabFile(
          "ma_bad_leaf.superdex_lab",
          R"({"base": "ma_task_base.superdex_lab", "embodimentBase": "ma_embodiment.superdex_lab", "controlBase": "ma_bad_control.superdex_lab"})"),
      "embodimentBase");
  ExpectLoadLabFailsWith(
      WriteLabFile(
          "dup_leaf.superdex_lab",
          R"({
            "embodimentBase": "ma_embodiment.superdex_lab",
            "base": "ma_task_base.superdex_lab",
            "controlHz": 20,
            "events": [
              {"name": "dup_ev", "kind": "randomize_field", "params": {"temporal": "reset", "target": "scene/*", "field": "contact.coulombFrictionCoefficient", "distribution": ["constant", 0.5]}},
              {"name": "dup_ev", "kind": "randomize_field", "params": {"temporal": "reset", "target": "scene/*", "field": "contact.coulombFrictionCoefficient", "distribution": ["constant", 0.9]}}
            ]
          })"),
      "duplicate event 'dup_ev'");
  ExpectLoadLabFailsWith(
      WriteLabFile(
          "df_leaf_bad.superdex_lab",
          R"({
            "embodimentBase": "ma_embodiment.superdex_lab",
            "controlBase": "ma_control.superdex_lab",
            "base": "ma_task_base.superdex_lab",
            "slotMap": {"arm": "left"},
            "dropDr": [{"key": "dr/fleet/arm/joint/j1/friction", "target": "bot/arm/joints/j1"}]
          })"),
      "dr/fleet/");
}

// A leaf can set, add and drop single entries of its task's lists and maps. A slot map renames
// slots and controllers, but no feature or joint group: `cube.` may be an object's name.
TEST(LabAuthoringTest, ALeafEditsSingleEntriesAndASlotMapLeavesFeaturesAlone) {
  std::string const bot = R"("bot": "b", "gravityCompensated": false, "endEffectorGravity": false)";
  std::string const control =
      R"("controllerModelSource": "golden_ir", "controllerCalibration": {"mode": "zero"}, "controllerLimits": {})";
  WriteLabFile(
      "le_station.superdex_lab",
      R"({"scene": "s.superdex_scene", "physicsHz": 200, "slots": {"right": {)" + bot + "}}}");
  WriteLabFile(
      "le_control.superdex_lab",
      R"({"controlHz": 50, "slots": {"cube": {)" + control +
          R"(}}, "actions": [{"controller": "cube.arm"}, {"controller": "cube.end_effector"}]})");
  WriteLabFile(
      "le_task.superdex_lab",
      R"({
        "episodeS": 5.0,
        "observations": [
          {"name": "joints", "feature": "right.arm.joints", "history": 3},
          {"name": "cube", "feature": "cube.translation_from_base"},
          {"name": "tcp_position", "feature": "right.arm.tcp.translation_from_base"},
          {"name": "tcp_rotation", "feature": "right.arm.tcp.rotation_from_base"}],
        "measurements": {"right.arm": "joint_encoder"},
        "jointGroups": {"right.test": "right.arm", "cube.test": "right.end_effector"},
        "rewards": [{"name": "torque", "kind": "torque", "weight": -2.0, "params": {"joints": "right.arm"}}]
      })");
  LabConfig lab;
  std::string error;
  ASSERT_TRUE(LoadLabFile(
      WriteLabFile(
          "le_leaf.superdex_lab",
          R"({"embodimentBase": "le_station.superdex_lab", "controlBase": "le_control.superdex_lab",
              "base": "le_task.superdex_lab", "slotMap": {"cube": "right"}, "slots": {"left": {)" +
              bot + ", " + control + R"(}}, "labOverrides": [
                {"at": "rewards/torque/weight", "value": -1.0},
                {"op": "Remove", "at": "observations/tcp_*"},
                {"op": "Insert", "at": "observations/gravity", "value": {"feature": "gravity_from_base"}},
                {"op": "Remove", "at": "actions/right.end_effector"},
                {"op": "Insert", "at": "measurements/right.end_effector", "value": "joint_encoder"}]})")
          .generic_string(),
      lab,
      error))
      << error;

  ASSERT_EQ(lab.observation.size(), 3u);
  EXPECT_EQ(lab.observation[0].history, 3);
  EXPECT_EQ(lab.observation[1].feature, "cube.translation_from_base");
  EXPECT_EQ(lab.observation[2].name, "gravity");
  ASSERT_EQ(lab.rewards.size(), 1u);
  EXPECT_EQ(lab.rewards[0].weight, -1.0);
  ASSERT_EQ(lab.actions.size(), 1u);
  EXPECT_EQ(lab.actions[0].controller, "right.arm");
  EXPECT_EQ(lab.measurements.size(), 2u);
  EXPECT_EQ(lab.jointGroups.size(), 2u);
}

// A finished lab can be saved in any folder, so the path of a calibration file is absolute in it.
// The control file names it relative to its own folder, or with "//" in a folder above that.
TEST(LabAuthoringTest, AFinishedLabHoldsAbsoluteCalibrationPaths) {
  std::filesystem::path const calibration =
      std::filesystem::canonical(WriteLabFile("cp/controls/calibrations/arm.json", "{}"));
  WriteLabFile(
      "cp/station.superdex_lab",
      R"({"scene": "s.superdex_scene", "physicsHz": 200, "slots": {
            "arm": {"bot": "b", "gravityCompensated": false, "endEffectorGravity": false}}})");
  std::filesystem::path const lab = std::filesystem::canonical(WriteLabFile(
      "cp/lab.superdex_lab",
      R"({"embodimentBase": "station.superdex_lab", "episodeS": 5.0,
          "controlBase": "controls/arms/control.superdex_lab"})"));
  for (std::string const above : {"../", "//"}) {
    WriteLabFile(
        "cp/controls/arms/control.superdex_lab",
        R"({"controlHz": 50, "slots": {"arm": {
              "controllerModelSource": "golden_ir", "controllerLimits": {}, "controllerCalibration":
                {"mode": "vetted_calibration", "authorityArtifact": ")" +
            above + R"(calibrations/arm.json"}}}})");
    LabConfig config;
    std::string error;

    ASSERT_TRUE(LoadLabFile(lab.string(), config, error)) << error;
    EXPECT_NE(
        DumpLabConfig(config).find('"' + calibration.generic_string() + '"'), std::string::npos)
        << above;
  }
}

TEST(LabAuthoringTest, SingleEntrySlotMapRewritesQualifiedActionsAndRebasesSpawnablePrefabs) {
  WriteLabFile(
      "sm1_emb.superdex_lab",
      R"({"scene": "sm1.superdex_scene", "physicsHz": 200, "slots": {"right": {"bot": "arm_r", "gravityCompensated": false, "endEffectorGravity": false}}, "variants": {"eval": {"episodeS": 5.0}}})");
  WriteLabFile(
      "sm1_emb_dual.superdex_lab",
      R"({"scene": "sm1.superdex_scene", "physicsHz": 200, "slots": {"left": {"bot": "arm_l", "gravityCompensated": false, "endEffectorGravity": false}, "right": {"bot": "arm_r", "gravityCompensated": false, "endEffectorGravity": false}}})");
  WriteLabFile(
      "sm1_ctrl.superdex_lab",
      R"({"controlHz": 50, "slots": {"tool": {"controllerModelSource": "golden_ir", "controllerCalibration": {"mode": "zero"}, "controllerLimits": {}}}, "actions": [{"controller": "tool.arm", "scale": [0.1]}], "actionFilters": [{"controller": "tool.arm", "kind": "diff_ik"}]})");
  WriteLabFile(
      "sub_sm1/sm1_task_obj.superdex_lab",
      R"({"task": "sm1.superdex_task", "episodeS": 5.0, "taskSpawnablePrefabs": {"cube": "prefabs/cube.mochi_prefab"}, "variants": {"eval": {"randomInitialStep": true}}})");
  WriteLabFile(
      "sub_sm1/sm1_task_arr.superdex_lab",
      R"({"task": "sm1.superdex_task", "episodeS": 5.0, "taskSpawnablePrefabs": [{"name": "cube", "path": "prefabs/cube.mochi_prefab"}]})");
  WriteLabFile(
      "sub_sm1/sm1_task_collide.superdex_lab",
      R"({"task": "sm1.superdex_task", "episodeS": 10.0, "variants": {"eval": {"episodeS": 8.0}}})");

  // 1) Slot count x prefab form matrix: 1-slot & 2-slot embodiments with 1-entry slotMap normalize
  //    `tool.arm` -> bare `arm` (rebasing both prefab forms); adding a 2nd leaf slot keeps
  //    `left.arm`.
  struct SlotMapCase {
    char const* leafName;
    char const* embBase;
    char const* taskBase;
    char const* slotMapJson;
    char const* extraSlotsJson;
    size_t expectedSlots;
    char const* expectedCtrl;
  };
  SlotMapCase const cases[] = {
      {"sm1_leaf_obj.superdex_lab",
       "sm1_emb.superdex_lab",
       "sub_sm1/sm1_task_obj.superdex_lab",
       R"({"tool": "right"})",
       "",
       1u,
       "arm"},
      {"sm1_leaf_arr.superdex_lab",
       "sm1_emb.superdex_lab",
       "sub_sm1/sm1_task_arr.superdex_lab",
       R"({"tool": "right"})",
       "",
       1u,
       "arm"},
      {"sm1_leaf_dual.superdex_lab",
       "sm1_emb_dual.superdex_lab",
       "sub_sm1/sm1_task_obj.superdex_lab",
       R"({"tool": "right"})",
       "",
       1u,
       "arm"},
      {"sm1_leaf_dual_extra.superdex_lab",
       "sm1_emb_dual.superdex_lab",
       "sub_sm1/sm1_task_obj.superdex_lab",
       R"({"tool": "left"})",
       R"(, "slots": {"right": {"controllerModelSource": "golden_ir", "controllers": {"arm": "jsc_v3"}, "controllerCalibration": {"mode": "zero"}, "controllerLimits": {"arm": {"maxApproachSpeed": 1.0}}}})",
       2u,
       "left.arm"},
  };
  for (SlotMapCase const& c : cases) {
    auto const leaf = WriteLabFile(
        c.leafName,
        std::string(R"({"embodimentBase": ")") + c.embBase +
            R"(", "controlBase": "sm1_ctrl.superdex_lab", "base": ")" + c.taskBase +
            R"(", "slotMap": )" + c.slotMapJson + c.extraSlotsJson +
            R"(, "variants": {"eval": {"dropStartupDr": true}}})");
    LabConfig cfg;
    std::string err;
    ASSERT_TRUE(LoadLabFile(leaf.generic_string(), cfg, err)) << c.leafName << ": " << err;
    ASSERT_EQ(cfg.slots.size(), c.expectedSlots) << c.leafName;
    EXPECT_TRUE(cfg.slots.contains("right")) << c.leafName;
    ASSERT_EQ(cfg.actions.size(), 1u) << c.leafName;
    EXPECT_EQ(cfg.actions[0].controller, c.expectedCtrl) << c.leafName;
    ASSERT_EQ(cfg.actionFilters.size(), 1u) << c.leafName;
    EXPECT_EQ(cfg.actionFilters[0].controller, c.expectedCtrl) << c.leafName;
    EXPECT_NE(cfg.taskSpawnablePrefabs.find("sub_sm1/prefabs/cube.mochi_prefab"), std::string::npos)
        << c.leafName << ": " << cfg.taskSpawnablePrefabs;
    if (std::string_view{c.leafName} == "sm1_leaf_obj.superdex_lab") {
      ASSERT_TRUE(cfg.variants.contains("eval"));
      EXPECT_EQ(cfg.variants.at("eval").episodeS, std::optional<double>{5.0});
      EXPECT_EQ(cfg.variants.at("eval").randomInitialStep, std::optional<bool>{true});
      EXPECT_TRUE(cfg.variants.at("eval").dropStartupDr);
    }
  }

  // 2) Multi-axis variant field collision refused when leaf omits colliding key.
  ExpectLoadLabFailsWith(
      WriteLabFile(
          "sm1_leaf_var_collide.superdex_lab",
          R"({"embodimentBase": "sm1_emb.superdex_lab", "controlBase": "sm1_ctrl.superdex_lab", "base": "sub_sm1/sm1_task_collide.superdex_lab", "slotMap": {"tool": "right"}, "variants": {"eval": {"dropStartupDr": true}}})"),
      "variants.eval.episodeS");

  // 3) Legacy non-composed lab refuses sensorConfig and composed-only slot fields.
  struct LegacyRejectCase {
    char const* filename;
    char const* extraJson;
    char const* expected;
  };
  LegacyRejectCase const legacyCases[] = {
      {"sm1_legacy_sensor.superdex_lab",
       R"(, "sensorConfig": "from_station")",
       "sensorConfig is only supported on composed labs"},
      {"sm1_legacy_bot_ov.superdex_lab",
       R"(, "slots": {"arm": {"bot": "arm_r", "botOverrides": [{"at": "joints/j1/damping", "value": 0.1}]}})",
       "slots.arm.botOverrides is only supported on composed labs"},
      {"sm1_legacy_cal.superdex_lab",
       R"(, "slots": {"arm": {"bot": "arm_r", "controllerCalibration": {"mode": "zero"}}})",
       "slots.arm.controllerCalibration is only supported on composed labs"},
      {"sm1_legacy_lim.superdex_lab",
       R"(, "slots": {"arm": {"bot": "arm_r", "controllerLimits": {"maxApproachSpeed": 1.0}}})",
       "slots.arm.controllerLimits is only supported on composed labs"},
  };
  for (LegacyRejectCase const& lc : legacyCases) {
    ExpectLoadLabFailsWith(
        WriteLabFile(
            lc.filename,
            std::string(
                R"({"scene": "sm1.superdex_scene", "task": "sub_sm1/sm1.superdex_task", "controlHz": 20)") +
                lc.extraJson + "}"),
        lc.expected);
  }
}

constexpr char const* kTwoObjectsJson = R"([
          {
            "name": "cube",
            "prefabName": "cube_50mm",
            "parentFromSpawn": {"translation": [0.1, 0.2, 0.3], "rotation": [0, 0, 0, 1]}
          },
          {
            "name": "tray",
            "prefabName": "tray_std",
            "parentFromSpawn": {"translation": [0.4, 0.0, 0.0], "rotation": [0, 0, 0, 1]}
          }
        ])";

constexpr char const* kNestedCriteriaJson = R"({
          "success": {
            "combinator": "All",
            "validationTimeS": 0.1,
            "criteria": [
              {
                "RelativeBounds": {
                  "name": "cube_in_zone",
                  "targetTaskObject": "tray",
                  "taskObject": "cube",
                  "comparator": "Inside",
                  "xRangeM": [-0.1, 0.1],
                  "yRangeM": [-0.1, 0.1],
                  "zRangeM": [0.0, 0.2]
                }
              },
              {
                "Group": {
                  "name": "stage_a",
                  "combinator": "All",
                  "criteria": [
                    {
                      "SphericalProximity": {
                        "name": "plug_near",
                        "taskObjectA": "cube",
                        "taskObjectB": "tray",
                        "comparator": "LessThan",
                        "thresholdM": 0.08
                      }
                    }
                  ]
                }
              }
            ]
          }
        })";

TEST(LabAuthoringTest, NativeLabObjectsCriteriaRatesOwnershipAndLeafRefusal) {
  EXPECT_EQ(LabConfigFieldOwner("objects"), LabFieldOwner::TaskBase);
  EXPECT_EQ(LabConfigFieldOwner("criteria"), LabFieldOwner::TaskBase);
  EXPECT_EQ(LabConfigFieldOwner("labOverrides"), LabFieldOwner::LeafOnly);

  // 1) Native standalone/task-base lab loads objects + criteria (incl. nested Group) + rates with
  //    zero legacy `task` file.
  auto const basePath = WriteLabFile(
      "native_task_base.superdex_lab",
      std::string(R"({
        "scene": "a.mochi_bot_scene",
        "slots": {"arm": {"bot": "robot"}},
        "integration": {"physicsHz": 200},
        "reset": {"episodeS": 10.0, "objects": )") +
          kTwoObjectsJson + R"(}, "outputs": {"taskCriteriaAt": "decision", "criteria": )" +
          kNestedCriteriaJson + "}}");

  LabConfig baseCfg;
  std::string err;
  ASSERT_TRUE(LoadLabFile(basePath.generic_string(), baseCfg, err)) << err;
  EXPECT_TRUE(baseCfg.task.empty());
  EXPECT_EQ(baseCfg.physicsHz, 200);
  EXPECT_DOUBLE_EQ(baseCfg.episodeS, 10.0);
  ASSERT_EQ(baseCfg.objects.size(), 2u);
  EXPECT_EQ(std::string(baseCfg.objects[0].name), "cube");
  ASSERT_EQ(baseCfg.criteria.success.criteria.size(), 2u);

  // 2) Required rates on native labs: missing/zero/negative/non-multiple physicsHz or missing
  //    episodeS/maxSteps is refused (both via LoadLabFile and direct ResolveLabTaskSpec).
  struct RateRejectCase {
    char const* file;
    char const* json;
    char const* needle;
  };
  for (
      RateRejectCase const& rc : {
          RateRejectCase{
              "native_no_hz.superdex_lab",
              R"({"scene":"a.mochi_bot_scene","slots":{"arm":{"bot":"robot"}},"controlHz":50,"episodeS":5.0})",
              "physicsHz must be positive"},
          RateRejectCase{
              "native_zero_hz.superdex_lab",
              R"({"scene":"a.mochi_bot_scene","slots":{"arm":{"bot":"robot"}},"physicsHz":0,"controlHz":50,"episodeS":5.0})",
              "physicsHz"},
          RateRejectCase{
              "native_neg_hz.superdex_lab",
              R"({"scene":"a.mochi_bot_scene","slots":{"arm":{"bot":"robot"}},"physicsHz":-100,"controlHz":50,"episodeS":5.0})",
              "physicsHz"},
          RateRejectCase{
              "native_nonmult_hz.superdex_lab",
              R"({"scene":"a.mochi_bot_scene","slots":{"arm":{"bot":"robot"}},"physicsHz":125,"controlHz":50,"episodeS":5.0})",
              "physicsHz"},
          RateRejectCase{
              "native_no_ep.superdex_lab",
              R"({"scene":"a.mochi_bot_scene","slots":{"arm":{"bot":"robot"}},"physicsHz":200})",
              "episodeS"},
      }) {
    ExpectLoadLabFailsWith(WriteLabFile(rc.file, rc.json), rc.needle);
  }
  {
    LabConfig directCfg;
    directCfg.botScene = "a.mochi_bot_scene";
    directCfg.controlHz = 50;
    directCfg.physicsHz = 0;
    directCfg.episodeS = 5.0;
    robotics::BotTaskPrefab outTask;
    int hz = 0;
    double ep = 0.0;
    std::string directErr;
    EXPECT_FALSE(ResolveLabTaskSpec(directCfg, outTask, hz, ep, directErr));
    EXPECT_NE(directErr.find("physicsHz"), std::string::npos) << directErr;
  }

  // 3) Structural leaf refusal: leaf labs may NOT author `objects` or `criteria` wholesale, and
  //    base labs may NOT author leaf-only `labOverrides`.
  for (std::string const& badKey :
       {std::string{R"("objects": [{"name": "c", "prefabName": "p"}])"},
        std::string{R"("criteria": {"success": {"combinator": "All", "criteria": []}})"}}) {
    ExpectLoadLabFailsWith(
        WriteLabFile(
            "native_bad_leaf.superdex_lab",
            R"({"base": "native_task_base.superdex_lab", )" + badKey + "}"),
        "labOverrides");
  }
  WriteLabFile(
      "native_bad_base_ov.superdex_lab",
      R"({"scene":"a.mochi_bot_scene","slots":{"arm":{"bot":"robot"}},"physicsHz":200,"episodeS":5.0,"labOverrides":[{"at":"physicsHz","value":400}]})");
  ExpectLoadLabFailsWith(
      WriteLabFile(
          "native_child_of_bad_base.superdex_lab",
          R"({"base": "native_bad_base_ov.superdex_lab"})"),
      "labOverrides");
}

TEST(LabAuthoringTest, LeafLabOverridesEditObjectsCriteriaNestedGroupsGlobsRatesAndReportMode) {
  WriteLabFile(
      "ov_task_base.superdex_lab",
      std::string(R"({
        "scene": "a.mochi_bot_scene",
        "slots": {"arm": {"bot": "robot"}},
        "controlHz": 50,
        "physicsHz": 200,
        "episodeS": 10.0,
        "objects": )") +
          kTwoObjectsJson + R"(, "criteria": )" + kNestedCriteriaJson + "}");

  // Leaf edits objects (Set, Insert, Remove, glob), criteria (top-level leaf, nested Group leaf,
  // heterogeneous variant glob, Insert), and rates (physicsHz: 1000, episodeS: 120,
  // taskCriteriaAt).
  auto const leafPath = WriteLabFile(
      "ov_leaf.superdex_lab",
      R"({
        "base": "ov_task_base.superdex_lab",
        "labOverrides": [
          {"at": "objects/cube/parentFromSpawn/translation", "value": [0.5, 0.6, 0.7]},
          {"at": "objects/cube/prefabName", "value": "cube_60mm"},
          {
            "at": "objects/extra",
            "op": "Insert",
            "value": {
              "prefabName": "foam_pad",
              "parentFromSpawn": {"translation": [0.0, 0.0, 0.05], "rotation": [0, 0, 0, 1]}
            }
          },
          {"at": "criteria/success/criteria/cube_in_zone/zRangeM", "value": [0.15, 0.9]},
          {"at": "criteria/success/criteria/stage_a/criteria/plug_near/thresholdM", "value": 0.02},
          {"at": "criteria/success/criteria/*/evaluationRateS", "value": 0.0},
          {
            "at": "criteria/success/criteria/extra_prox",
            "op": "Insert",
            "value": {
              "SphericalProximity": {
                "taskObjectA": "cube",
                "taskObjectB": "extra",
                "comparator": "LessThan",
                "thresholdM": 0.04
              }
            }
          },
          {"at": "physicsHz", "value": 1000},
          {"at": "episodeS", "value": 120.0},
          {"at": "taskCriteriaAt", "value": "substep"}
        ]
      })");

  LabConfig cfg;
  std::string err;
  ASSERT_TRUE(LoadLabFile(leafPath.generic_string(), cfg, err)) << err;
  EXPECT_TRUE(cfg.labOverrides.empty());
  EXPECT_EQ(cfg.physicsHz, 1000);
  EXPECT_DOUBLE_EQ(cfg.episodeS, 120.0);
  EXPECT_EQ(cfg.taskCriteriaAt, "substep");
  ASSERT_EQ(cfg.objects.size(), 3u);
  EXPECT_EQ(std::string(cfg.objects[0].prefabName), "cube_60mm");
  EXPECT_NEAR(static_cast<double>(cfg.objects[0].parentFromSpawn.GetTranslation()[0]), 0.5, 1e-6);
  EXPECT_EQ(std::string(cfg.objects[2].name), "extra");
  ASSERT_EQ(cfg.criteria.success.criteria.size(), 3u);
  auto const& rb = std::get<robotics::RelativeBounds>(cfg.criteria.success.criteria[0]);
  EXPECT_NEAR(static_cast<double>(rb.zRangeM[0]), 0.15, 1e-6);
  EXPECT_NEAR(static_cast<double>(rb.evaluationRateS), 0.0, 1e-6);
  auto const& grp = std::get<robotics::Group>(cfg.criteria.success.criteria[1]);
  EXPECT_NEAR(static_cast<double>(grp.evaluationRateS), 0.0, 1e-6);
  auto const& nested = std::get<robotics::SphericalProximity>(grp.criteria[0]);
  EXPECT_NEAR(static_cast<double>(nested.thresholdM), 0.02, 1e-6);
  auto const& added = std::get<robotics::SphericalProximity>(cfg.criteria.success.criteria[2]);
  EXPECT_EQ(std::string(added.name), "extra_prox");
  EXPECT_NEAR(static_cast<double>(added.thresholdM), 0.04, 1e-6);

  // Dangling criterion path fails loudly.
  auto const danglingPath = WriteLabFile(
      "ov_dangling.superdex_lab",
      R"({
        "base": "ov_task_base.superdex_lab",
        "labOverrides": [
          {"at": "criteria/success/criteria/does_not_exist/thresholdM", "value": 0.1}
        ]
      })");
  {
    LabConfig bad;
    std::string badErr;
    EXPECT_FALSE(LoadLabFile(danglingPath.generic_string(), bad, badErr));
    EXPECT_NE(badErr.find("does_not_exist"), std::string::npos) << badErr;
  }

  // Report mode records both applied and failed entries without aborting the block.
  {
    LabConfig reportTarget = cfg;
    mochi::DynamicArray<robotics::BotOverrideEntry> entries = {
        robotics::BotOverrideEntry{.at = "objects/cube/prefabName", .value = {R"("cube_70mm")"}},
        robotics::BotOverrideEntry{
            .at = "criteria/success/criteria/ghost/thresholdM", .value = {"0.5"}},
    };
    robotics::ComposeBotResults report{.reportOverrides = true};
    mochi::Error reportErr;
    robotics::ApplyOverrides(
        reportTarget, mochi::MakeConstSpan(entries), "report_test", &report, reportErr);
    EXPECT_TRUE(reportErr.IsOK());
    ASSERT_EQ(report.overrideEntries.size(), 2u);
    EXPECT_EQ(report.overrideEntries[0].status, robotics::BotOverrideStatus::Applied);
    EXPECT_EQ(report.overrideEntries[1].status, robotics::BotOverrideStatus::Failed);
    EXPECT_EQ(std::string(reportTarget.objects[0].prefabName), "cube_70mm");
  }
}

TEST(
    LabAuthoringTest,
    LegacyTaskConverterHandlesResetStateAndLegacySpawnsRefusesBothAndDetectsMutants) {
  constexpr char const* kModernObjects =
      R"([{"name":"table","prefabName":"table_std","parentFromSpawn":{"translation":[0.0,0.0,0.0],"rotation":[0,0,0,1]}},)"
      R"({"name":"block","prefabName":"block_50mm","parentFromSpawn":{"translation":[0.25,-0.1,0.05],"rotation":[0,0,0,1]},"randomization":[{"PoseRandomization":{"domainRandomizationClass":"block_pose"}}]}])";
  constexpr char const* kLegacySpawns =
      R"([{"name":"table","prefabName":"table_std","translation":[0.0,0.0,0.0],"rotation":[0,0,0,1]},)"
      R"({"name":"block","prefabName":"block_50mm","translation":[0.25,-0.1,0.05],"rotation":[0,0,0,1],"domainRandomizationClass":"block_pose"}])";
  auto const makeCriteriaJson = [](char const* nameField) {
    return std::string(R"({"success":{"combinator":"All","criteria":[{"RelativeBounds":{)") +
        nameField +
        R"("targetTaskObject":"table","taskObject":"block","comparator":"Inside","xRangeM":[-0.5,0.5],"yRangeM":[-0.5,0.5],"zRangeM":[-0.5,0.5]}}]}})";
  };

  WriteLabFile(
      "conv_modern.superdex_task",
      std::string(R"({"physicsHz":200,"timeLimitS":12.0,"resetState":)") + kModernObjects +
          R"(,"terminationCriteria":)" + makeCriteriaJson("") + "}");
  WriteLabFile(
      "conv_legacy_spawns.superdex_task",
      std::string(R"({"physicsHz":200,"timeLimitS":12.0,"spawns":)") + kLegacySpawns +
          R"(,"terminationCriteria":)" + makeCriteriaJson("") + "}");

  auto const modernLabPath = WriteLabFile(
      "conv_modern.superdex_lab",
      R"({"scene":"a.mochi_bot_scene","task":"conv_modern.superdex_task","slots":{"arm":{"bot":"robot"}}})");
  auto const legacySpawnsLabPath = WriteLabFile(
      "conv_legacy_spawns.superdex_lab",
      R"({"scene":"a.mochi_bot_scene","task":"conv_legacy_spawns.superdex_task","slots":{"arm":{"bot":"robot"}}})");
  auto const nativeLabPath = WriteLabFile(
      "conv_native.superdex_lab",
      std::string(
          R"({"scene":"a.mochi_bot_scene","slots":{"arm":{"bot":"robot"}},"physicsHz":200,"episodeS":12.0,"objects":)") +
          kModernObjects + R"(,"criteria":)" + makeCriteriaJson(R"("name":"block_bounds",)") + "}");

  std::string err;
  auto const loadDumpAndSeed = [&](std::filesystem::path const& path, LabConfig& cfg) {
    EXPECT_TRUE(LoadLabFile(path.generic_string(), cfg, err)) << err;
    std::string dump;
    EXPECT_TRUE(DumpCanonicalEpisodeSpec(cfg, dump, err)) << err;
    robotics::BotTaskPrefab task;
    int hz = 0;
    double ep = 0.0;
    EXPECT_TRUE(ResolveLabTaskSpec(cfg, task, hz, ep, err)) << err;
    return std::pair{std::move(dump), robotics::ComputeTaskEpisodeSeed(task)};
  };
  LabConfig modernCfg;
  LabConfig legacySpawnsCfg;
  LabConfig nativeCfg;
  auto const [modernDump, modernSeed] = loadDumpAndSeed(modernLabPath, modernCfg);
  auto const [legacyDump, legacySeed] = loadDumpAndSeed(legacySpawnsLabPath, legacySpawnsCfg);
  auto const [nativeDump, nativeSeed] = loadDumpAndSeed(nativeLabPath, nativeCfg);
  EXPECT_EQ(modernDump, legacyDump);
  EXPECT_EQ(modernDump, nativeDump);
  EXPECT_EQ(modernSeed, legacySeed);
  EXPECT_EQ(modernSeed, nativeSeed);

  // Mutual exclusion: setting BOTH legacy `task` and native `objects`/`criteria` fails loudly.
  ExpectLoadLabFailsWith(
      WriteLabFile(
          "conv_both.superdex_lab",
          R"({"scene":"a.mochi_bot_scene","task":"conv_modern.superdex_task","slots":{"arm":{"bot":"robot"}},"objects":[{"name":"block","prefabName":"block_50mm"}]})"),
      "both legacy 'task' and native");

  // Mutant checks on canonical episode spec: dropping objects, dropping criteria, or flipping
  // taskCriteriaAt substep <-> decision MUST change DumpCanonicalEpisodeSpec.
  for (auto const& mutate : {
           std::function<void(LabConfig&)>{[](LabConfig& c) {
             c.objects.clear();
             c.criteria.success.criteria.clear();
           }},
           std::function<void(LabConfig&)>{
               [](LabConfig& c) { c.criteria.success.criteria.clear(); }},
           std::function<void(LabConfig&)>{[](LabConfig& c) { c.taskCriteriaAt = "substep"; }},
       }) {
    LabConfig mutated = nativeCfg;
    mutate(mutated);
    std::string d;
    ASSERT_TRUE(DumpCanonicalEpisodeSpec(mutated, d, err)) << err;
    EXPECT_NE(d, nativeDump);
  }
}

TEST(LabAuthoringTest, LegacyTaskConverterRefusesNonIdentityTaskRootOffset) {
  auto const shiftedTaskPath = WriteLabFile(
      "shifted_offset.superdex_task",
      R"({
        "physicsHz": 200,
        "timeLimitS": 5.0,
        "taskRootOffset": {
          "rotation": [0.0, 0.0, 0.0, 1.0],
          "translation": [0.1, 0.0, 0.0]
        },
        "resetState": [
          {"name": "block", "prefabName": "block_50mm"}
        ]
      })");
  auto const identityTaskPath = WriteLabFile(
      "identity_offset.superdex_task",
      R"({
        "physicsHz": 200,
        "timeLimitS": 5.0,
        "taskRootOffset": {
          "rotation": [0.0, 0.0, 0.0, 1.0],
          "translation": [0.0, 0.0, 0.0]
        },
        "resetState": [
          {"name": "block", "prefabName": "block_50mm"}
        ]
      })");

  LabConfig shiftedCfg;
  shiftedCfg.botScene = "a.mochi_bot_scene";
  shiftedCfg.task = shiftedTaskPath.generic_string();
  shiftedCfg.controlHz = 50;
  robotics::BotTaskPrefab outTask;
  int hz = 0;
  double ep = 0.0;
  std::string err;
  EXPECT_FALSE(ResolveLabTaskSpec(shiftedCfg, outTask, hz, ep, err));
  EXPECT_NE(err.find("taskRootOffset"), std::string::npos) << err;

  LabConfig identityCfg = shiftedCfg;
  identityCfg.task = identityTaskPath.generic_string();
  EXPECT_TRUE(ResolveLabTaskSpec(identityCfg, outTask, hz, ep, err)) << err;
}

TEST(LabAuthoringTest, InterimCriteriaSupportsOverridesAndCanonicalEpisodeSpecParity) {
  auto const legacyTaskPath = WriteLabFile(
      "interim_legacy.superdex_task",
      R"({
        "physicsHz": 200,
        "timeLimitS": 10.0,
        "resetState": [
          {"name": "peg", "prefabName": "peg_prefab"}
        ],
        "terminationCriteria": {
          "interimCriteria": {
            "approach": {
              "combinator": "All",
              "validationTimeS": 0.25,
              "latchGroup": false,
              "criteria": [
                {
                  "SphericalProximity": {
                    "taskObjectA": "peg",
                    "taskObjectB": "external.Board.hole",
                    "comparator": "LessThan",
                    "thresholdM": 0.03
                  }
                }
              ]
            },
            "seated": {
              "combinator": "All",
              "prerequisiteCriteria": ["approach"],
              "latchGroup": true,
              "criteria": [
                {
                  "SphericalProximity": {
                    "taskObjectA": "peg",
                    "taskObjectB": "external.Board.hole",
                    "comparator": "LessThan",
                    "thresholdM": 0.005
                  }
                }
              ]
            }
          },
          "success": {
            "combinator": "All",
            "prerequisiteCriteria": ["seated"]
          }
        }
      })");
  auto const legacyLabPath = WriteLabFile(
      "interim_legacy.superdex_lab",
      R"({
        "scene": "a.mochi_bot_scene",
        "task": "interim_legacy.superdex_task",
        "controlHz": 50,
        "slots": {"arm": {"bot": "robot"}}
      })");
  auto const baseLabPath = WriteLabFile(
      "interim_base.base.superdex_lab",
      R"({
        "scene": "a.mochi_bot_scene",
        "physicsHz": 200,
        "episodeS": 10.0,
        "controlHz": 50,
        "slots": {"arm": {"bot": "robot"}},
        "objects": [
          {"name": "peg", "prefabName": "peg_prefab"}
        ],
        "criteria": {
          "interimCriteria": {
            "approach": {
              "combinator": "All",
              "validationTimeS": 0.1,
              "latchGroup": true,
              "criteria": [
                {
                  "SphericalProximity": {
                    "name": "near_hole",
                    "taskObjectA": "peg",
                    "taskObjectB": "external.Board.hole",
                    "comparator": "LessThan",
                    "thresholdM": 0.08
                  }
                }
              ]
            },
            "obsolete": {
              "combinator": "All",
              "criteria": [
                {
                  "SphericalProximity": {
                    "taskObjectA": "peg",
                    "taskObjectB": "external.Board.hole",
                    "comparator": "LessThan",
                    "thresholdM": 0.5
                  }
                }
              ]
            }
          },
          "success": {
            "combinator": "All",
            "prerequisiteCriteria": ["seated"]
          }
        }
      })");
  auto const childLabPath = WriteLabFile(
      "interim_child.superdex_lab",
      R"({
        "base": "interim_base.base.superdex_lab",
        "labOverrides": [
          {"at": "criteria/interimCriteria/approach/validationTimeS", "value": 0.25},
          {"at": "criteria/interimCriteria/approach/latchGroup", "value": false},
          {"at": "criteria/interimCriteria/approach/criteria/near_hole/thresholdM", "value": 0.03},
          {"at": "criteria/interimCriteria/obsolete", "op": "Remove"},
          {
            "at": "criteria/interimCriteria/seated",
            "op": "Insert",
            "value": {
              "combinator": "All",
              "prerequisiteCriteria": ["approach"],
              "latchGroup": true,
              "criteria": [
                {
                  "SphericalProximity": {
                    "name": "seated_gate",
                    "taskObjectA": "peg",
                    "taskObjectB": "external.Board.hole",
                    "comparator": "LessThan",
                    "thresholdM": 0.005
                  }
                }
              ]
            }
          }
        ]
      })");
  (void)legacyTaskPath;
  (void)baseLabPath;

  LabConfig legacyCfg;
  LabConfig childCfg;
  std::string err;
  ASSERT_TRUE(LoadLabFile(legacyLabPath.generic_string(), legacyCfg, err)) << err;
  ASSERT_TRUE(LoadLabFile(childLabPath.generic_string(), childCfg, err)) << err;

  ASSERT_EQ(childCfg.criteria.interimCriteria.size(), 2u);
  EXPECT_EQ(childCfg.criteria.interimCriteria.count("obsolete"), 0u);
  ASSERT_EQ(childCfg.criteria.interimCriteria.count("approach"), 1u);
  ASSERT_EQ(childCfg.criteria.interimCriteria.count("seated"), 1u);
  EXPECT_FALSE(childCfg.criteria.interimCriteria.at("approach").latchGroup);
  EXPECT_NEAR(childCfg.criteria.interimCriteria.at("approach").validationTimeS, 0.25_r, 1e-6_r);

  std::string legacyDump;
  std::string childDump;
  ASSERT_TRUE(DumpCanonicalEpisodeSpec(legacyCfg, legacyDump, err)) << err;
  ASSERT_TRUE(DumpCanonicalEpisodeSpec(childCfg, childDump, err)) << err;
  EXPECT_EQ(legacyDump, childDump);
  EXPECT_NE(childDump.find("\"interimCriteria\""), std::string::npos);
  EXPECT_NE(childDump.find("\"prerequisiteCriteria\""), std::string::npos);
  EXPECT_NE(childDump.find("\"latchGroup\""), std::string::npos);

  // Removing a typo'd/absent interimCriteria key must fail loudly rather than silently dropping
  // the warning while leaving the intended criterion active.
  auto const typoLabPath = WriteLabFile(
      "interim_typo_remove.superdex_lab",
      R"({
        "base": "interim_base.base.superdex_lab",
        "labOverrides": [
          {"at": "criteria/interimCriteria/obsoleteTypo", "op": "Remove"}
        ]
      })");
  LabConfig typoCfg;
  std::string typoErr;
  EXPECT_FALSE(LoadLabFile(typoLabPath.generic_string(), typoCfg, typoErr));
  EXPECT_NE(typoErr.find("labOverrides"), std::string::npos) << typoErr;
}

// Tree lint: across ALL checked-in `.superdex_lab` files in every directory under `assets/`
// (release and internal):
//   1. No lab may carry legacy `"task"`.
//   2. No leaf lab (`base`/`embodimentBase`/`controlBase`) may author `"objects"` or `"criteria"`
//      wholesale.
//   3. Within the same task-family context (`tasks/<family>` or `tasks/internal/<family>`) or
//      shared resolved `scene`, no duplicate authored `objects` or `criteria` blocks, non-trivial
//      object entries, or criterion leaves may appear across two labs (no path-based allowlist).
//   4. Reports per-leaf `labOverrides` entry counts.
TEST(LabDumpTest, CheckedInLabsUseNoLegacyTaskKeyAndNoLeafWholesaleObjectsOrCriteria) {
  mochi::Error status;
  std::filesystem::path const assets = superdex::lab::test::SuperdexAssets(status);
  ASSERT_TRUE(status.IsOK()) << status.GetDescription();

  std::filesystem::path walkRoot = assets;
#ifdef _WIN32
  std::wstring const nativeRoot = std::filesystem::absolute(assets).lexically_normal().wstring();
  if (nativeRoot.rfind(L"\\\\?\\", 0) != 0) {
    walkRoot = std::filesystem::path(L"\\\\?\\" + nativeRoot);
  }
#endif
  std::vector<std::pair<std::string, std::filesystem::path>> labFiles;
  for (auto const& entry : std::filesystem::recursive_directory_iterator(walkRoot)) {
    if (!entry.is_regular_file() || entry.path().extension() != ".superdex_lab") {
      continue;
    }
    std::filesystem::path const rel = entry.path().lexically_relative(walkRoot);
    labFiles.emplace_back(rel.generic_string(), assets / rel);
  }

  auto const audit = superdex::lab::test::AuditLabFilesForDuplicates(labFiles);
  EXPECT_GT(audit.checked, 100);
  for (std::string const& v : audit.violations) {
    ADD_FAILURE() << v;
  }
  std::cout << "[lab-lint] checked " << audit.checked << " labs; " << audit.totalOverrides
            << " labOverrides entries across leaves; histogram:";
  for (auto const& [cnt, leaves] : audit.overrideHist) {
    std::cout << " " << cnt << "->" << leaves;
  }
  std::cout << "\n";
}
