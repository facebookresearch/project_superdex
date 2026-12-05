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

#include "util/flags.h"

#include <superdex_lab/task_env_config.h>

#include <superdex_robotics/domain_randomization/domain_randomization_episode.h>

#include <memory>
#include <utility>

namespace superdex::lab {

void LoadDrValues(std::string const& path, LabConfig& config, mochi::Error& error) {
  MOCHI_ERROR_RETURN(error);
  if (!path.empty()) {
    auto list = robotics::LoadDREpisodeListFromFile(path, error);
    MOCHI_ERROR_RETURN(error);
    config.drValues = std::make_shared<robotics::DREpisodeList const>(std::move(list));
  }
}

} // namespace superdex::lab
