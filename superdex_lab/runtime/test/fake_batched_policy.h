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

#include <superdex_lab/batched_policy.h>

#include <functional>
#include <memory>
#include <span>
#include <vector>

namespace superdex::lab {

class MlpPolicy;

namespace test {

/// A stand-in for a GPU policy stage, for the collector's tests. Slot s belongs to shard s %
/// shards; each shard's thread takes every slot queued on it, writes each slot's action, the CPU
/// MLP's deterministic action for the observation Capture copied, sleeps `batchUs` and returns the
/// slots.
class FakeBatchedPolicy final : public BatchedPolicy {
 public:
  struct Options {
    int shards = 1;
    double batchUs = 0.0;
    /// Starts with every shard holding its slots (see Hold).
    bool held = false;
    /// Answers every slot with an empty action (an action of another size).
    bool emptyActions = false;
    /// Called by Capture, for tests.
    std::function<void(int slot, Env const& env)> onCapture{};
  };
  FakeBatchedPolicy(std::shared_ptr<MlpPolicy const> mlp, Options options);
  ~FakeBatchedPolicy() override;
  FakeBatchedPolicy(FakeBatchedPolicy const&) = delete;
  FakeBatchedPolicy& operator=(FakeBatchedPolicy const&) = delete;
  FakeBatchedPolicy(FakeBatchedPolicy&&) = delete;
  FakeBatchedPolicy& operator=(FakeBatchedPolicy&&) = delete;

  void Bind(int slots, Env const& prototype, Ready ready, mochi::Error& error) override;
  void Capture(int slot, Env const& env, std::span<float const> observation, mochi::Error& error)
      override;
  void Submit(int slot) override;
  [[nodiscard]] std::span<float const> Action(int slot) const override;
  /// Answers the batches being served and drops the slots still queued.
  void Drain() override;

  /// Holds every shard's queued slots, or releases them.
  void Hold(bool held);
  /// Slots submitted and not yet taken into a batch.
  [[nodiscard]] int Queued() const;

 private:
  struct Shard;
  struct Slot {
    std::vector<float> observation;
    std::vector<float> action;
  };

  void Serve(Shard& shard);

  std::shared_ptr<MlpPolicy const> _mlp;
  Options _options;
  Ready _ready;
  std::vector<Slot> _slots;
  std::vector<std::unique_ptr<Shard>> _shards;
};

} // namespace test
} // namespace superdex::lab
