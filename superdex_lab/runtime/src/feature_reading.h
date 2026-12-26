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

#include <superdex_lab/policy/mlp_policy.h>
#include <superdex_lab/task_env_config.h>

namespace superdex::lab {

/// What `spec` reads in the lab `config` when the env's reader takes `softLimitFactor` (see
/// SlotBot::softLimitFactor). `object` is the task object that the reader reads, or empty.
[[nodiscard]] FeatureReading ReadingOf(
    FeatureSpec const& spec,
    LabConfig const& config,
    std::string const& object,
    double softLimitFactor);

/// The same without an env: takes a feature that starts with the name of an object in the lab file
/// for that object's.
[[nodiscard]] FeatureReading
ReadingOf(FeatureSpec const& spec, LabConfig const& config, double softLimitFactor);

/// Whether `a` and `b` give the same numbers in the same state: the same feature, within the same
/// soft limits. The components that write it may differ.
[[nodiscard]] bool SameNumbers(FeatureReading const& a, FeatureReading const& b);

} // namespace superdex::lab
