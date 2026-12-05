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

#include <superdex_lab/collector.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace superdex::lab::test {

/* The first index where `a` and `b` differ bit for bit, or -1 when they are the same. */
template <typename T>
int64_t FirstDifference(std::vector<T> const& a, std::vector<T> const& b) {
  std::size_t const common = std::min(a.size(), b.size());
  for (std::size_t i = 0; i < common; ++i) {
    if (std::memcmp(&a[i], &b[i], sizeof(T)) != 0) {
      return static_cast<int64_t>(i);
    }
  }
  return a.size() == b.size() ? -1 : static_cast<int64_t>(common);
}

/* Whether two records hold the same episode and steps, bit for bit; otherwise the first field
   that differs. Runs in one process and binary agree exactly, whichever threads ran them. */
inline testing::AssertionResult SameRecord(EpisodeRecord const& a, EpisodeRecord const& b) {
  std::string differs;
  auto const scalar = [&differs](char const* name, auto const& x, auto const& y) {
    if (differs.empty() && !(x == y)) {
      differs = name;
    }
  };
  auto const array = [&differs](char const* name, auto const& x, auto const& y) {
    if (int64_t const i = FirstDifference(x, y); differs.empty() && i >= 0) {
      differs = std::string{name} + "[" + std::to_string(i) + "]";
    }
  };
  scalar("episode", a.episode, b.episode);
  scalar("t0", a.t0, b.t0);
  scalar("steps", a.steps, b.steps);
  scalar("outcome", a.outcome, b.outcome);
  scalar("failure", a.failure, b.failure);
  array("observation", a.observation, b.observation);
  array("record", a.record, b.record);
  array("critic", a.critic, b.critic);
  array("action", a.action, b.action);
  array("policyMean", a.policyMean, b.policyMean);
  array("expert", a.expert, b.expert);
  array("driver", a.driver, b.driver);
  array("actionValid", a.actionValid, b.actionValid);
  array("stateValid", a.stateValid, b.stateValid);
  array("transitionValid", a.transitionValid, b.transitionValid);
  array("advanceSeconds", a.advanceSeconds, b.advanceSeconds);
  array("reward", a.reward, b.reward);
  array("rewardTerms", a.rewardTerms, b.rewardTerms);
  array("metrics", a.metrics, b.metrics);
  array("curriculum", a.curriculum, b.curriculum);
  if (differs.empty()) {
    return testing::AssertionSuccess();
  }
  return testing::AssertionFailure()
      << "the records of episode " << a.episode << " differ in " << differs;
}

} // namespace superdex::lab::test
