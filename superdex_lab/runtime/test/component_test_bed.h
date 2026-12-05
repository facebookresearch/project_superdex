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

#include <superdex_lab/component.h>
#include <superdex_lab/controllers/lab_joint_pd.h>
#include <superdex_lab/lab_kinds.h>
#include <superdex_lab/task_env.h>
#include <superdex_lab/task_env_config.h>

#include <mochi_core/utils/error.h>
#include <mochi_core/utils/log.h>
#include <mochi_physics/mochi_physics.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <memory>
#include <numeric>
#include <string>
#include <string_view>
#include <vector>

namespace superdex::lab {

/// Builds a TaskEnv for component tests, from a lab config with a test's kinds and the lab's
/// controllers, and drives it: set globals, reset, step, read outputs and features, run an
/// episode to its end. Each holds a Mochi context bound to its
/// thread, so a thread holds one test bed at a time.
class ComponentTestBed {
 public:
  ComponentTestBed(LabConfig config, LabKinds const& kinds)
      : _config{std::move(config)}, _context{mochi::CreateContext(0)} {
    mochi::LogFn const previous = mochi::GetLogCallback();
    mochi::SetLogCallback([this](mochi::LogChannel channel, char const* message, char const*, int) {
      if (channel == mochi::LogChannel::Error) {
        _buildError += message;
      }
    });
    LabKinds withControllers = kinds;
    withControllers.Register(&RegisterLabControllers);
    mochi::Error error;
    _env = TaskEnv::Create(_context, _config, withControllers, error);
    mochi::SetLogCallback(previous);
    for (GlobalSpec const& global : _config.globals) {
      _globals.push_back(global.defaultValue);
    }
  }

  ~ComponentTestBed() {
    _env.reset();
    mochi::DestroyContext(_context);
  }
  ComponentTestBed(ComponentTestBed const&) = delete;
  ComponentTestBed& operator=(ComponentTestBed const&) = delete;

  /// Whether the env was built, and else why not, as TaskEnv logged it.
  [[nodiscard]] bool Built() const {
    return _env != nullptr;
  }
  [[nodiscard]] std::string const& BuildError() const {
    return _buildError;
  }
  [[nodiscard]] TaskEnv& Env() {
    return *_env;
  }

  /// Sets global `name` at once.
  void SetGlobal(std::string_view name, float value) {
    std::vector<std::string> const& names = _env->Spec().globalNames;
    auto const found = std::find(names.begin(), names.end(), name);
    ASSERT_NE(found, names.end()) << name;
    _globals[found - names.begin()] = value;
    mochi::Error error;
    _env->SetGlobals(_globals, error);
    ASSERT_TRUE(error.IsOK()) << error.ToString();
  }

  void Reset(int64_t episode = 0) {
    mochi::Error error;
    _env->Reset(episode, error);
    ASSERT_TRUE(error.IsOK()) << error.ToString();
  }

  /// Takes one decision: `action`, or a zero action that holds the robot.
  void Step(std::vector<float> action = {}) {
    action.resize(_env->Spec().action.Dim(), 0.0f);
    mochi::Error error;
    _env->Step(action, error);
    ASSERT_TRUE(error.IsOK()) << error.ToString();
  }

  /// Steps with zero actions until the episode ends; returns its result.
  TaskEpisodeResult RunToEnd() {
    while (!_env->Done()) {
      Step();
    }
    return _env->Result();
  }

  /// Component output `name` ("<instance>.<output>") as last written.
  [[nodiscard]] std::vector<float> Output(std::string_view name) const {
    Outputs const& outputs = _env->ComponentOutputs();
    int const slot = outputs.Find(name);
    if (slot < 0) {
      ADD_FAILURE() << "no output " << name;
      return {};
    }
    mochi::Span<float const> const values = outputs.Read(slot);
    return {values.begin(), values.end()};
  }

  /// Feature `name` of the observation, the critic or the record as the env writes them now.
  [[nodiscard]] std::vector<float> Observation(std::string_view name) const {
    return Slice(_env->Spec().observation, name, [this](mochi::Span<float> out, mochi::Error& e) {
      _env->WriteObservation(out, e);
    });
  }
  [[nodiscard]] std::vector<float> Critic(std::string_view name) const {
    return Slice(_env->Spec().critic, name, [this](mochi::Span<float> out, mochi::Error& e) {
      _env->WriteCritic(out, e);
    });
  }
  [[nodiscard]] std::vector<float> Record(std::string_view name) const {
    return Slice(_env->Spec().record, name, [this](mochi::Span<float> out, mochi::Error& e) {
      _env->WriteRecord(out, e);
    });
  }

  /// The last decision's terms (see Env::WriteTerms).
  struct Written {
    std::vector<float> rewards;
    std::vector<float> metrics;
    std::vector<float> curricula;
  };
  [[nodiscard]] Written Terms() const {
    EnvSpec const& spec = _env->Spec();
    Written out{
        .rewards = std::vector<float>(spec.rewards.size()),
        .metrics = std::vector<float>(spec.metrics.size()),
        .curricula = std::vector<float>(spec.curricula.size())};
    mochi::Error error;
    _env->WriteTerms(out.rewards, out.metrics, out.curricula, error);
    EXPECT_TRUE(error.IsOK()) << error.ToString();
    return out;
  }

 private:
  template <typename WriteFn>
  static std::vector<float> Slice(Features const& features, std::string_view name, WriteFn write) {
    std::vector<float> values(features.Dim());
    mochi::Error error;
    write(values, error);
    EXPECT_TRUE(error.IsOK()) << error.ToString();
    int offset = 0;
    for (std::size_t i = 0; i < features.names.size(); ++i) {
      if (features.names[i] == name) {
        return {values.begin() + offset, values.begin() + offset + features.widths[i]};
      }
      offset += features.widths[i];
    }
    ADD_FAILURE() << "no feature " << name;
    return {};
  }

  LabConfig _config;
  mochi::Context* _context = nullptr;
  std::unique_ptr<TaskEnv> _env;
  std::string _buildError;
  std::vector<float> _globals;
};

} // namespace superdex::lab
