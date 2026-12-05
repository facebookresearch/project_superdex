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

#include <superdex_lab/env.h>

#include <mochi_core/utils/guarded.h>

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace superdex::lab::test {

/// Permits for env steps, so that a test can hold every worker at a known decision count: a step
/// takes a permit, waiting while there is none. Unlimited until Allow sets a count.
class StepGate {
 public:
  void Allow(int64_t permits) {
    _permits.Mutate([&](int64_t& p) { p = permits; });
    _changed.notify_all();
  }
  void Open() {
    Allow(-1);
  }
  // Whether a step is waiting for a permit.
  bool Waiting() const {
    return _waiting > 0;
  }
  void Take() {
    ++_waiting;
    _permits.MutateWithLock([&](std::unique_lock<std::mutex>& lock, int64_t& p) {
      _changed.wait(lock, [&] { return p != 0; });
      if (p > 0) {
        --p;
      }
    });
    --_waiting;
  }

 private:
  mochi::Guarded<int64_t> _permits{-1};
  std::condition_variable _changed;
  std::atomic<int> _waiting{0};
};

/// An env without physics, shaped for the tiny policy (observations "a" 4 and "b" 2, action "act"
/// 3). It records [episode, step, episodes this env ran before], times out after `maxSteps`
/// decisions, takes a permit from `gate` (when given) for each step, notes each step's thread
/// in `threads` (when given), and counts in `started` (when given) the envs that began a step.
class CountdownEnv final : public Env {
 public:
  struct Options {
    int maxSteps = 3;
    bool carriesEpisodeState = false;
    /// Globals the spec declares without defaults, which the Collector refuses.
    std::vector<std::string> globalNames{};
    std::shared_ptr<StepGate> gate{};
    std::shared_ptr<std::vector<std::thread::id>> threads{};
    std::shared_ptr<std::atomic<int>> started{};
    /// Each step appends `id` here, in the order the envs step.
    std::shared_ptr<mochi::Guarded<std::vector<int>>> steps{};
    int id = 0;
  };

  explicit CountdownEnv(Options options) : _options(std::move(options)) {
    _spec = EnvSpec{
        .observation = {.names = {"a", "b"}, .widths = {4, 2}},
        .action = {.names = {"act"}, .widths = {3}},
        .record = {.names = {"episode", "step", "earlier"}, .widths = {1, 1, 1}},
        .controlDt = 0.125,
        .physicsHz = 16,
        .maxSteps = _options.maxSteps,
        .carriesEpisodeState = _options.carriesEpisodeState,
        .globalNames = _options.globalNames,
    };
  }

  void Reset(int64_t episode, mochi::Error& error) override {
    MOCHI_ERROR_RETURN(error);
    _earlier += _result.episode >= 0 ? 1 : 0;
    _result = {.episode = episode};
  }
  void Step(mochi::Span<float const> action, mochi::Error& error) override {
    MOCHI_ERROR_RETURN(error);
    MOCHI_ERROR_IF(action.size() != 3 || Done(), error, "Bad step.");
    MOCHI_ERROR_RETURN(error);
    if (_options.started && !_started) {
      _started = true;
      ++*_options.started;
    }
    if (_options.gate) {
      _options.gate->Take();
    }
    if (_options.threads) {
      _options.threads->push_back(std::this_thread::get_id());
    }
    if (_options.steps) {
      _options.steps->Mutate([this](std::vector<int>& steps) { steps.push_back(_options.id); });
    }
    ++_result.steps;
    _result.advancedSeconds += _spec.controlDt;
    if (_result.steps == _spec.maxSteps) {
      _result.outcome = TaskOutcome::TimeLimit;
    }
  }
  void WriteObservation(mochi::Span<float> out, mochi::Error& error) const override {
    MOCHI_ERROR_RETURN(error);
    std::fill(out.begin(), out.end(), static_cast<float>(_result.steps));
  }
  void WriteRecord(mochi::Span<float> out, mochi::Error& error) const override {
    MOCHI_ERROR_RETURN(error);
    out[0] = static_cast<float>(_result.episode);
    out[1] = static_cast<float>(_result.steps);
    out[2] = static_cast<float>(_earlier);
  }
  [[nodiscard]] bool Done() const override {
    return _result.outcome != TaskOutcome::Running;
  }
  [[nodiscard]] TaskEpisodeResult const& Result() const override {
    return _result;
  }
  [[nodiscard]] EnvSpec const& Spec() const override {
    return _spec;
  }

 private:
  Options _options;
  EnvSpec _spec;
  TaskEpisodeResult _result;
  int _earlier = 0;
  bool _started = false;
};

inline EnvFactory Countdowns(CountdownEnv::Options const& options = {}) {
  return [options](mochi::Context*, mochi::Error&) -> std::unique_ptr<Env> {
    return std::make_unique<CountdownEnv>(options);
  };
}

} // namespace superdex::lab::test
