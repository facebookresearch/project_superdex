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

#include "terminations.h"

#include <superdex_lab/task_env_config.h>

#include <cmath>
#include <string>
#include <utility>

namespace superdex::lab {

bool Terminations::Bind(
    std::span<TerminationSpec const> specs,
    Resolve const& resolve,
    std::string& error) {
  for (TerminationSpec const& spec : specs) {
    FeatureReader reader = resolve(spec.feature, error);
    if (!reader) {
      error = "termination " + spec.name + ": " + error;
      return false;
    }
    std::vector<float> values(reader.width);
    if (!spec.thresholds.empty() && spec.thresholds.size() != values.size()) {
      error = "termination " + spec.name + ": thresholds holds " +
          std::to_string(spec.thresholds.size()) + " values for a feature of " +
          std::to_string(values.size());
      return false;
    }
    FeatureReader scaleReader;
    if (!spec.thresholdScaleFeature.empty()) {
      scaleReader = resolve(spec.thresholdScaleFeature, error);
      if (!scaleReader) {
        error = "termination " + spec.name + " thresholdScaleFeature: " + error;
        return false;
      }
      if (scaleReader.width != 1) {
        error = "termination " + spec.name + ": thresholdScaleFeature '" +
            spec.thresholdScaleFeature + "' must have width 1 (got " +
            std::to_string(scaleReader.width) + ")";
        return false;
      }
    }
    _entries.push_back(
        {spec.name,
         spec.compare,
         spec.threshold,
         spec.substeps,
         std::move(reader),
         std::move(values),
         /*held*/ false,
         /*nan*/ false,
         spec.thresholds,
         std::move(scaleReader),
         spec.timeOut       ? Ending::TimeOut
             : spec.success ? Ending::Success
                            : Ending::Failure});
  }
  return true;
}

void Terminations::BeginStep() {
  for (Entry& entry : _entries) {
    entry.held = false;
    entry.nan = false;
  }
}

void Terminations::SampleSubstep() {
  for (Entry& entry : _entries) {
    if (entry.substeps) {
      Read(entry);
    }
  }
}

bool Terminations::Sample() {
  bool finite = true;
  for (Entry& entry : _entries) {
    if (!entry.substeps) {
      entry.held = false;
      entry.nan = false;
      Read(entry);
    }
    finite = finite && !entry.nan;
  }
  return finite;
}

std::string const* Terminations::Held() const {
  return FirstHeld(Ending::Failure);
}

std::string const* Terminations::HeldTimeOut() const {
  return FirstHeld(Ending::TimeOut);
}

std::string const* Terminations::HeldSuccess() const {
  return FirstHeld(Ending::Success);
}

std::string const* Terminations::FirstHeld(Ending ending) const {
  for (Entry const& entry : _entries) {
    if (entry.held && entry.ending == ending) {
      return &entry.name;
    }
  }
  return nullptr;
}

void Terminations::Read(Entry& entry) {
  entry.reader.read({entry.values.data(), entry.values.size()});
  float scale = 1.0f;
  if (entry.scaleReader) {
    entry.scaleReader.read({&scale, 1});
    if (!std::isfinite(scale)) {
      entry.nan = true;
      return;
    }
  }
  for (std::size_t i = 0; i < entry.values.size(); ++i) {
    float const v = entry.values[i];
    float const threshold =
        (entry.thresholds.empty() ? entry.threshold : entry.thresholds[i]) * scale;
    if (!std::isfinite(threshold)) {
      entry.nan = true;
      return;
    }
    entry.nan = entry.nan || std::isnan(v);
    switch (entry.compare) {
      case TerminationCompare::Above:
        entry.held = entry.held || v > threshold;
        break;
      case TerminationCompare::Below:
        entry.held = entry.held || v < threshold;
        break;
      case TerminationCompare::AtLeast:
        entry.held = entry.held || v >= threshold;
        break;
    }
  }
}

} // namespace superdex::lab
