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

#include "tuner_scene.h"

#include <map>
#include <memory>
#include <string>

namespace superdex::web {

// Live playback only. A zero rate uses the lab's own physics rate.
struct LabPlayback {
  int physicsHz = 0;
  // Seconds to keep showing the final pose before resetting, by Lab failure name.
  std::map<std::string, double> failureHoldS;
};

/* @brief A SuperDex Lab file's env, in its @p variant ("train" is the file as written), played live
 * by a `.superdex_policy`, or with zero actions when @p policy is empty: each @ref TunerScene::Step
 * takes the decisions that start before the scene's new time plus a time step, recording their
 * physics steps' frames (see @ref TunerScene::RecordSteps), and the next episode starts when one
 * ends. The scene is the env's (see @ref TunerScene::Attach), with the goal replays draw (see
 * @ref TunerScene::SetGoal), and the camera follows the robot's root.
 * @p room chooses the render-only room drawn around it, as superdex_replay_export's --scene does
 * for replays (replay/README.md, "Scenes"): "auto" (the default) the room the scene table stages
 * the lab in, "none" no room (a barebones render), or a scene of the table by name, if the table
 * stages the lab in it. The room needs the table and all its models in the module's file system;
 * without them the lab plays without a room. Nothing simulated changes.
 * @return The scene, or null with @p outError set when the lab or the policy does not load, the
 * policy does not fit the lab, or the variant's episodes depend on earlier ones
 * (`EnvSpec::carriesEpisodeState`), as training variants' do. */
std::unique_ptr<TunerScene> LoadLabScene(
    std::string const& lab,
    std::string const& policy,
    std::string const& variant,
    std::string& outError,
    std::string const& room = "auto",
    LabPlayback const& playback = {});

} // namespace superdex::web
