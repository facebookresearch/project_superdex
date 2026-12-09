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

#pragma once

#include "superdex_assets.h"

#include <superdex_lab/task_env_config.h>

#include <mochi_core/utils/error.h>

#include <gtest/gtest.h>

#include <filesystem>
#include <string>

namespace superdex::lab::test {

/// The FR3 + 2F-85 Lift lab's world (assets/tasks/lift: its scene, task, registry robot, actions
/// and action filter; arm "arm", end effector "end_effector", object "cube") without its task's
/// terms, which need the lift kinds: no commands, rewards, metrics, terminations or DR, and an
/// observation of the robot's joints and TCP and the cube's position. Decisions at 20 Hz, the arm's
/// TCP action a delta from its target, so that a zero action holds the robot, and a short settle
/// and episode. The public env component tests build in a ComponentTestBed and add their terms to.
inline LabConfig LiftLab() {
  mochi::Error status;
  std::filesystem::path const file =
      SuperdexAssets(status) / "tasks/lift/lift_fr3_2f85.superdex_lab";
  LabConfig config;
  std::string error;
  EXPECT_TRUE(LoadLabFile(file.string(), config, error)) << error;
  config.commands.clear();
  config.rewards.clear();
  config.metrics.clear();
  config.successMetric.clear();
  config.curricula.clear();
  config.terminations.clear();
  config.dr.clear();
  config.observation = {
      FeatureSpec{"arm.joints"},
      FeatureSpec{"end_effector.joints"},
      FeatureSpec{"arm.tcp.translation_from_base"},
      FeatureSpec{"cube.translation_from_base"}};
  config.critic.clear();
  for (ActionSpec& action : config.actions) {
    if (action.controller == "arm") {
      action.deltaFrom = "target";
    }
  }
  config.controlHz = 20;
  config.settleSteps = 1;
  config.maxSteps = 20;
  return config;
}

} // namespace superdex::lab::test
