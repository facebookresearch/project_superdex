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

// The engine-settings tests' fixture: the public Wuji reorientation lab, nominal, and a context.

#pragma once

#include "test_helpers.h"
#include "test_kinds.h"

#include <superdex_lab/engine_settings.h>
#include <superdex_lab/task_env.h>
#include <superdex_lab/task_env_config.h>

#include <mochi_core/utils/error.h>
#include <mochi_physics/mochi_physics.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace superdex::lab::test {

inline std::string WujiLab() {
  return test::Assets("tasks/wuji_reorient/wuji_reorient.superdex_lab").string();
}

class EngineSettingsTest : public ::testing::Test {
 protected:
  void SetUp() override {
    ASSERT_TRUE(std::filesystem::exists(WujiLab())) << "no assets";
    std::string error;
    ASSERT_TRUE(LoadLabFile(WujiLab(), _config, error)) << error;
    _config = NominalConfig(_config);
  }

  std::vector<EngineSetting> Settings(LabConfig const& config) {
    std::unique_ptr<TaskEnv> const env =
        TaskEnv::Create(_context.get(), config, test::AllKinds(), mochi::ErrorAssert{});
    return EngineSettings(*env, config);
  }

  static EngineSetting const* Find(
      std::vector<EngineSetting> const& settings,
      std::string_view key) {
    auto const found = std::find_if(
        settings.begin(), settings.end(), [&](EngineSetting const& s) { return s.key == key; });
    return found == settings.end() ? nullptr : &*found;
  }

  std::unique_ptr<mochi::Context, void (*)(mochi::Context*)> _context{
      mochi::CreateContext(0),
      mochi::DestroyContext};
  LabConfig _config;
};

} // namespace superdex::lab::test
