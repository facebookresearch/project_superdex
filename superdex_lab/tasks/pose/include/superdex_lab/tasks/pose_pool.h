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

#include <mochi_core/utils/span.h>

#include <picojson/picojson.h>

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace superdex::lab {

/// A pool of fixed-width float rows: goal poses (x, y, z, qx, qy, qz, qw in a robot's base frame)
/// or joint configurations. On disk (`.pose_pool`): one line of JSON, the header
/// {"format": "superdex_pose_pool/1", "columns": C, "rows": R, ...more keys}, then R x C
/// little-endian float32 values, row-major.
struct PosePool {
  picojson::object header;
  int columns = 0;
  std::vector<float> values;

  [[nodiscard]] int Rows() const {
    return columns > 0 ? static_cast<int>(values.size()) / columns : 0;
  }
  [[nodiscard]] mochi::Span<float const> Row(int row) const {
    return {
        values.data() + static_cast<std::size_t>(row) * columns, static_cast<std::size_t>(columns)};
  }
};

/// FNV-1a (64-bit) of `bytes`, as 16 lowercase hex digits.
[[nodiscard]] std::string Fnv1a64Hex(mochi::Span<char const> bytes);

/// The pool at `path`, read once per process and shared by every caller. With `fnv1a64` (16 hex
/// digits; empty: unchecked), the file's bytes must hash to it. Returns null and sets `error`,
/// naming the path, for a missing or malformed file, a hash mismatch, or `columns` > 0 other than
/// the file's.
[[nodiscard]] std::shared_ptr<PosePool const>
LoadPosePool(std::string const& path, std::string const& fnv1a64, int columns, std::string& error);

/// Writes `pool` to `path` (its header gains "format", "columns" and "rows"). Returns the file's
/// FNV-1a hash, or empty with `error` set.
[[nodiscard]] std::string
WritePosePool(std::string const& path, PosePool const& pool, std::string& error);

/// One named goal bank of a robot's bank file (`<robot>.goal_banks.json`, a pose_command's
/// `goalBanks`): {"banks": {"<name>": {"goals", "goalsFnv1a64", ["goalJoints",
/// "goalJointsFnv1a64", "goalJointMargin"], "evalTasks", "evalTasksFnv1a64"}}}. The train goals,
/// their joints row for row and the joint margin a pose_command keeps them inside, and the
/// held-out eval tasks superdex_eval runs by default. Paths in the file are relative to it.
struct GoalBank {
  std::string goals;
  std::string goalsFnv1a64;
  std::string goalJoints;
  std::string goalJointsFnv1a64;
  std::optional<double> goalJointMargin;
  std::string evalTasks;
  std::string evalTasksFnv1a64;
};

/// Bank `name` of the bank file `file`, its paths absolute. False with `error` set for an
/// unreadable or malformed file, an unknown name, or a bank without goals and eval tasks (each with
/// its hash), with goalJoints but no hash, or with a margin but no goalJoints.
[[nodiscard]] bool
LoadGoalBank(std::string const& file, std::string const& name, GoalBank& bank, std::string& error);

} // namespace superdex::lab
