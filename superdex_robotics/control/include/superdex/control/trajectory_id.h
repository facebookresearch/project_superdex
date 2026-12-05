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

#include <cstdint>
#include <random>
#include <string>

namespace superdex::control {

/* @brief RFC 4122 version-4 UUID naming one planned trajectory. Commands carry the IDs of the
 * trajectories that produced them so any logged command can be traced back to its plan. */
struct TrajectoryId {
  uint64_t high = 0;
  uint64_t low = 0;

  [[nodiscard]] bool IsNil() const {
    return high == 0 && low == 0;
  }

  /* @brief Canonical lowercase 8-4-4-4-12 form. */
  [[nodiscard]] std::string ToString() const;

  friend bool operator==(TrajectoryId const& left, TrajectoryId const& right) {
    return left.high == right.high && left.low == right.low;
  }
  friend bool operator!=(TrajectoryId const& left, TrajectoryId const& right) {
    return !(left == right);
  }
};

/* @brief Produces random TrajectoryIds. The constructor seeds from std::random_device and is not
 * real-time safe; Next is. Construct it where the owner is configured, not on the control thread.
 */
class TrajectoryIdGenerator {
 public:
  TrajectoryIdGenerator();
  [[nodiscard]] TrajectoryId Next();

 private:
  std::mt19937_64 _engine;
};

} // namespace superdex::control
