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

// Helpers for the batched-policy collector tests: drain a collector, wait, random MLP policies.

#pragma once

#include "fake_batched_policy.h"
#include "policy_files.h"

#include <superdex_lab/collector.h>
#include <superdex_lab/policy/mlp_policy.h>
#include <superdex_lab/task_env.h>

#include <mochi_core/utils/error.h>

#include <picojson/picojson.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <functional>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace superdex::lab::test {

using Pieces = std::vector<std::unique_ptr<EpisodeRecord>>;

struct Collected {
  Pieces pieces;
  CollectorComplete complete;
};

inline Collected Drain(Collector& collector) {
  Collected result;
  for (;;) {
    mochi::Error error;
    auto event = collector.Pop(std::chrono::seconds{60}, error);
    EXPECT_TRUE(error.IsOK()) << error.ToString();
    if (!event) {
      ADD_FAILURE() << "No event within 60 seconds";
      break;
    }
    if (event->complete) {
      result.complete = *event->complete;
      break;
    }
    result.pieces.push_back(std::move(event->record));
  }
  std::sort(result.pieces.begin(), result.pieces.end(), [](auto const& a, auto const& b) {
    return std::pair{a->episode, a->t0} < std::pair{b->episode, b->t0};
  });
  return result;
}

/// Waits until `done` holds, failing the test after a minute.
inline void WaitFor(std::function<bool()> const& done) {
  auto const deadline = std::chrono::steady_clock::now() + std::chrono::minutes{1};
  while (!done()) {
    ASSERT_LT(std::chrono::steady_clock::now(), deadline) << "Timed out waiting.";
    std::this_thread::yield();
  }
}

/* A two-layer MLP from features `inputs` to `outputs` with random weights. */
inline std::shared_ptr<MlpPolicy const> RandomMlp(
    lab::Features const& inputs,
    lab::Features const& outputs) {
  int const in = inputs.Dim();
  int const out = outputs.Dim();
  int const hidden = 16;
  std::mt19937 rng{7};
  std::uniform_real_distribution<float> weight{-0.3f, 0.3f};
  auto draw = [&](int count) {
    std::vector<float> values(count);
    for (float& v : values) {
      v = weight(rng);
    }
    return values;
  };
  picojson::object const file{
      {"inputs", Features(inputs.names, inputs.widths, inputs.readings)},
      {"outputs", Features(outputs.names, outputs.widths)},
      {"layers",
       picojson::value{picojson::array{
           Dense(draw(in * hidden), draw(hidden), "elu"), Dense(draw(hidden * out), draw(out))}}}};
  std::string detail;
  std::shared_ptr<MlpPolicy const> policy =
      MlpPolicy::Parse(picojson::value{file}.serialize(), detail);
  EXPECT_NE(policy, nullptr) << detail;
  return policy;
}

/* A two-layer MLP of `spec`'s features with random weights, so that actions follow the state. */
inline std::shared_ptr<MlpPolicy const> RandomPolicy(EnvSpec const& spec) {
  return RandomMlp(spec.observation, spec.action);
}

/* `policy` with its MLP moved into a fake batched stage. */
inline CollectorPolicy Batched(CollectorPolicy policy, FakeBatchedPolicy::Options options = {}) {
  policy.batched = std::make_shared<FakeBatchedPolicy>(policy.mlp, std::move(options));
  policy.mlp.reset();
  return policy;
}

} // namespace superdex::lab::test
