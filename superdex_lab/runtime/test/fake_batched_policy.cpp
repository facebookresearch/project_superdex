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

#include "fake_batched_policy.h"

#include <superdex_lab/env.h>
#include <superdex_lab/policy/mlp_policy.h>

#include <mochi_core/utils/guarded.h>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <utility>

namespace superdex::lab::test {

struct FakeBatchedPolicy::Shard {
  struct State {
    std::vector<int> queue;
    bool held = false;
    bool stopping = false;
  };
  mochi::Guarded<State> state;
  std::condition_variable changed;
  std::thread thread;
};

FakeBatchedPolicy::FakeBatchedPolicy(std::shared_ptr<MlpPolicy const> mlp, Options options)
    : _mlp(std::move(mlp)), _options(std::move(options)) {}

FakeBatchedPolicy::~FakeBatchedPolicy() {
  Drain();
}

void FakeBatchedPolicy::Bind(int slots, Env const& prototype, Ready ready, mochi::Error& error) {
  MOCHI_ERROR_RETURN(error);
  MOCHI_ERROR_IF(
      prototype.Spec().observation.Dim() != _mlp->InputDim() ||
          prototype.Spec().action.Dim() != _mlp->OutputDim(),
      error,
      "The fake batched policy's MLP does not fit the env.");
  MOCHI_ERROR_RETURN(error);
  _ready = std::move(ready);
  while (static_cast<int>(_slots.size()) < slots) {
    _slots.push_back(
        {.observation = std::vector<float>(_mlp->InputDim()),
         .action = std::vector<float>(_mlp->OutputDim())});
  }
  if (_shards.empty()) {
    for (int i = 0; i < std::max(1, _options.shards); ++i) {
      auto shard = std::make_unique<Shard>();
      shard->state.Mutate([&](Shard::State& s) { s.held = _options.held; });
      shard->thread = std::thread([this, s = shard.get()] { Serve(*s); });
      _shards.push_back(std::move(shard));
    }
  }
}

void FakeBatchedPolicy::Capture(
    int slot,
    Env const& env,
    std::span<float const> observation,
    mochi::Error& error) {
  MOCHI_ERROR_RETURN(error);
  Slot& data = _slots[slot];
  std::copy(observation.begin(), observation.end(), data.observation.begin());
  if (_options.onCapture) {
    _options.onCapture(slot, env);
  }
}

void FakeBatchedPolicy::Submit(int slot) {
  Shard& shard = *_shards[slot % _shards.size()];
  shard.state.Mutate([&](Shard::State& s) { s.queue.push_back(slot); });
  shard.changed.notify_one();
}

std::span<float const> FakeBatchedPolicy::Action(int slot) const {
  return _slots[slot].action;
}

void FakeBatchedPolicy::Drain() {
  for (auto const& shard : _shards) {
    shard->state.Mutate([](Shard::State& s) { s.stopping = true; });
    shard->changed.notify_all();
  }
  for (auto const& shard : _shards) {
    shard->thread.join();
  }
  _shards.clear();
}

void FakeBatchedPolicy::Hold(bool held) {
  _options.held = held;
  for (auto const& shard : _shards) {
    shard->state.Mutate([&](Shard::State& s) { s.held = held; });
    shard->changed.notify_all();
  }
}

int FakeBatchedPolicy::Queued() const {
  int queued = 0;
  for (auto const& shard : _shards) {
    queued +=
        shard->state.Read([](Shard::State const& s) { return static_cast<int>(s.queue.size()); });
  }
  return queued;
}

void FakeBatchedPolicy::Serve(Shard& shard) {
  std::vector<int> batch;
  std::vector<float> scratch;
  for (;;) {
    bool const stopping =
        shard.state.MutateWithLock([&](std::unique_lock<std::mutex>& lock, Shard::State& s) {
          shard.changed.wait(lock, [&s] { return s.stopping || (!s.held && !s.queue.empty()); });
          if (s.stopping) {
            return true;
          }
          batch.swap(s.queue);
          s.queue.clear();
          return false;
        });
    if (stopping) {
      return;
    }
    for (int const slot : batch) {
      Slot& data = _slots[slot];
      if (_options.emptyActions) {
        data.action.clear();
        continue;
      }
      mochi::Error error;
      _mlp->Infer(
          {data.observation.data(), data.observation.size()},
          {data.action.data(), data.action.size()},
          scratch,
          error);
      if (!error.IsOK()) {
        // An action of another size fails the Collector's operation.
        data.action.clear();
      }
    }
    if (_options.batchUs > 0.0) {
      std::this_thread::sleep_for(std::chrono::duration<double, std::micro>{_options.batchUs});
    }
    for (int const slot : batch) {
      _ready(slot);
    }
  }
}

} // namespace superdex::lab::test
