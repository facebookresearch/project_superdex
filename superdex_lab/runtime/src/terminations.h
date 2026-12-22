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

#include "feature_reader.h"

#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace superdex::lab {

enum class TerminationCompare : uint8_t;
struct TerminationSpec;

/// An env's terminations (LabConfig::terminations), each reading its feature through a reader.
/// Each decision runs BeginStep, SampleSubstep after each physics substep, then Held.
class Terminations {
 public:
  /// The reader of a feature, read when sampled; empty with `error` set.
  using Resolve = std::function<FeatureReader(std::string_view, std::string&)>;

  /// Binds `specs` in order. Returns false and sets `error`, naming the termination, when a
  /// feature does not resolve or its values do not match its thresholds.
  [[nodiscard]] bool
  Bind(std::span<TerminationSpec const> specs, Resolve const& resolve, std::string& error);
  /// Forgets what the terminations read at the last decision.
  void BeginStep();
  /// After a physics substep: reads each termination checked at every substep.
  void SampleSubstep();
  /// After a decision's physics: reads each termination checked once. Returns false when a
  /// termination's feature is NaN now or, checked at every substep, was NaN at one of the
  /// decision's substeps.
  [[nodiscard]] bool Sample();
  /// The name of the first termination that fails the episode (neither a time-out nor a success)
  /// and held at Sample or, checked at every substep, at one of the decision's substeps; null when
  /// none did.
  [[nodiscard]] std::string const* Held() const;
  /// The same for the time-out terminations (TerminationSpec::timeOut).
  [[nodiscard]] std::string const* HeldTimeOut() const;
  /// The same for the success terminations (TerminationSpec::success).
  [[nodiscard]] std::string const* HeldSuccess() const;

 private:
  /* How a termination ends the episode. */
  enum class Ending : uint8_t { Failure, TimeOut, Success };

  struct Entry {
    std::string name;
    TerminationCompare compare{};
    float threshold = 0.0f;
    bool substeps = false;
    FeatureReader reader;
    std::vector<float> values;
    bool held = false;
    bool nan = false;
    /// One threshold per value in place of `threshold`; empty for none.
    std::vector<float> thresholds{};
    /// Optional width-1 feature multiplying `threshold` / `thresholds` (object-relative
    /// thresholds).
    FeatureReader scaleReader{};
    Ending ending = Ending::Failure;
  };

  /* The name of the first entry of `ending` that held, or null. */
  [[nodiscard]] std::string const* FirstHeld(Ending ending) const;

  /* Reads the entry's feature: notes whether a value passes its comparison or is NaN. */
  static void Read(Entry& entry);

  std::vector<Entry> _entries;
};

} // namespace superdex::lab
