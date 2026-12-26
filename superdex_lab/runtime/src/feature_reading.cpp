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

#include "feature_reading.h"

#include <superdex_lab/names.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

namespace superdex::lab {

namespace {

/* The feature within `feature`: `cube.translation` for "peak:cube.translation". */
std::string_view Wrapped(std::string_view feature) {
  for (std::string_view const wrapper : {"peak:", "substeps:"}) {
    if (feature.starts_with(wrapper)) {
      return Wrapped(feature.substr(wrapper.size()));
    }
  }
  if (constexpr std::string_view kAbove = "substeps_above:"; feature.starts_with(kAbove)) {
    std::string_view const threshold = feature.substr(kAbove.size());
    return Wrapped(threshold.substr(threshold.find(':') + 1));
  }
  return feature;
}

/* `spec`'s feature without the robot's slot, and with the task object `object` that it reads, if
   any, as "object". */
std::string Feature(FeatureSpec const& spec, LabConfig const& config, std::string const& object) {
  std::string feature{Wrapped(spec.feature)};
  std::string const wrapper = spec.feature.substr(0, spec.feature.size() - feature.size());
  if (!object.empty() && feature.starts_with(object + ".")) {
    return wrapper + "object" + feature.substr(object.size());
  }
  if (NamesSlots(config)) {
    for (auto const& [slot, bot] : config.slots) {
      if (feature.starts_with(slot + ".")) {
        feature.erase(0, slot.size() + 1);
        break;
      }
    }
  }
  return wrapper + feature;
}

/* `value` in the fewest digits that read back as the same float, in any locale. */
std::string Text(double value) {
  std::array<char, 32> text{};
  std::to_chars_result const end =
      std::to_chars(text.data(), text.data() + text.size(), static_cast<float>(value));
  return {text.data(), end.ptr};
}

/* The options that change `spec`'s values: not its noise and history. */
std::string Options(FeatureSpec const& spec) {
  std::string options;
  std::vector<float> scale = spec.scale;
  if (std::ranges::adjacent_find(scale, std::ranges::not_equal_to{}) == scale.end()) {
    scale.resize(std::min<std::size_t>(scale.size(), 1));
  }
  if (scale == std::vector<float>{1.0f}) {
    scale.clear();
  }
  for (std::size_t i = 0; i < scale.size(); ++i) {
    options += (i == 0 ? " scale=" : ":") + Text(scale[i]);
  }
  if (spec.clip) {
    options += " clip=" + Text((*spec.clip)[0]) + ":" + Text((*spec.clip)[1]);
  }
  if (spec.tanh) {
    options += " tanh";
  }
  if (spec.normalizedLimits != names::kSoftLimits) {
    options += " limits=" + spec.normalizedLimits;
  }
  if (!spec.normalizedClip) {
    options += " unclipped";
  }
  for (std::string const& key : spec.keys) {
    options += " key=" + key;
  }
  return options;
}

/* How the source of a feature that the soft limits map starts. */
constexpr std::string_view kSoftLimitsSource = "soft limits ";

/* Where `spec`'s feature comes from (see FeatureReading::source). */
std::string Source(FeatureSpec const& spec, LabConfig const& config, double softLimitFactor) {
  std::string_view const feature = Wrapped(spec.feature);
  // Before the components: one may have a robot part's name, `arm` for example.
  if ((feature.ends_with(names::kJointsNormalized) ||
       feature.ends_with(names::kTargetErrorNormalized)) &&
      spec.normalizedLimits == names::kSoftLimits) {
    return std::string{kSoftLimitsSource} + Text(softLimitFactor);
  }
  for (std::vector<CommandSpec> const* const components : {&config.commands, &config.events}) {
    for (CommandSpec const& component : *components) {
      if (feature.starts_with(component.name + ".")) {
        return component.kind;
      }
    }
  }
  return {};
}

} // namespace

FeatureReading ReadingOf(
    FeatureSpec const& spec,
    LabConfig const& config,
    std::string const& object,
    double softLimitFactor) {
  return {
      .feature = Feature(spec, config, object) + Options(spec),
      .source = Source(spec, config, softLimitFactor),
      .history = spec.history};
}

FeatureReading ReadingOf(FeatureSpec const& spec, LabConfig const& config, double softLimitFactor) {
  // The longest name that fits: `cube.tip` may be an object next to `cube`.
  std::string object;
  for (robotics::SpawnEntry const& entry : config.objects) {
    std::string const name{entry.name.c_str()};
    if (Wrapped(spec.feature).starts_with(name + ".") && name.size() > object.size()) {
      object = name;
    }
  }
  return ReadingOf(spec, config, object, softLimitFactor);
}

bool SameNumbers(FeatureReading const& a, FeatureReading const& b) {
  return a.feature == b.feature &&
      (a.source == b.source ||
       !(a.source.starts_with(kSoftLimitsSource) || b.source.starts_with(kSoftLimitsSource)));
}

} // namespace superdex::lab
