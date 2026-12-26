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

#include <mochi_core/utils/error.h>

#include <cstddef>

namespace superdex::lab {

class MlpPolicy;

/// Whether a policy's `input` reads what it read in training when it takes feature `i` of `env`,
/// the one of its name. True if either does not say what it reads. Logs a difference; another
/// source of the same feature is only logged.
[[nodiscard]] bool ReadsAsTrained(PolicyFeature const& input, Features const& env, std::size_t i);

/// Checks that `policy` acts in an env of these features: it takes the observation features and
/// gives the action features, the same names and widths in order, and reads what it read in
/// training (see ReadsAsTrained). Sets `error`, naming whether the observation or the action
/// features differ, and logs the first feature that does.
void CheckPolicy(
    MlpPolicy const& policy,
    Features const& observation,
    Features const& action,
    mochi::Error& error);

} // namespace superdex::lab
