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

#include <functional>
#include <string>

namespace superdex::lab {

/// Reads one named feature of an env's state, such as "franka.right.joints", as `width` floats
/// into its argument. Empty (false) when there is no such feature; a reader may be zero wide.
struct FeatureReader {
  int width = 0;
  std::function<void(mochi::Span<float>)> read;
  /// Whose value it is, where the feature starts with that: a pose's name in the FeatureScene, for
  /// example a task object's. Empty for other features.
  std::string owner = {};

  explicit operator bool() const {
    return static_cast<bool>(read);
  }
};

} // namespace superdex::lab
