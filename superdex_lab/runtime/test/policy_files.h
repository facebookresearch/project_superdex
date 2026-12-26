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

#include <picojson/picojson.h>

#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace superdex::lab::test {

/* Writes `text` to `name` in the temp directory and returns its path. */
inline std::string WriteTempFile(std::string const& name, std::string const& text) {
  // One name per test process: test cases run in parallel processes.
  static std::string const prefix = std::to_string(std::random_device{}()) + "_";
  std::filesystem::path const path = std::filesystem::temp_directory_path() / (prefix + name);
  std::ofstream{path, std::ios::binary} << text;
  return path.string();
}

inline picojson::value Floats(std::vector<float> const& values) {
  picojson::array out;
  for (float const v : values) {
    out.emplace_back(static_cast<double>(v));
  }
  return picojson::value{out};
}

/* A policy file's dense layer: `weight` holds bias.size() rows, one after the other. */
inline picojson::value Dense(
    std::vector<float> const& weight,
    std::vector<float> const& bias,
    std::string const& activation = "identity") {
  std::size_t const cols = weight.size() / bias.size();
  picojson::array rows;
  for (std::size_t r = 0; r < bias.size(); ++r) {
    rows.push_back(Floats({weight.begin() + r * cols, weight.begin() + (r + 1) * cols}));
  }
  return picojson::value{picojson::object{
      {"weight", picojson::value{rows}},
      {"bias", Floats(bias)},
      {"activation", picojson::value{activation}}}};
}

inline picojson::value Features(
    std::vector<std::string> const& names,
    std::vector<int> const& widths,
    std::vector<FeatureReading> const& readings = {}) {
  picojson::array out;
  for (std::size_t i = 0; i < names.size(); ++i) {
    picojson::object feature{
        {"name", picojson::value{names[i]}},
        {"width", picojson::value{static_cast<double>(widths[i])}}};
    if (i < readings.size()) {
      feature["reading"] = picojson::value{picojson::object{
          {"feature", picojson::value{readings[i].feature}},
          {"source", picojson::value{readings[i].source}},
          {"history", picojson::value{static_cast<double>(readings[i].history)}}}};
    }
    out.emplace_back(std::move(feature));
  }
  return picojson::value{out};
}

/* Writes `policy` as a .superdex_policy file named `name` in the temp directory. */
inline std::string WritePolicy(std::string const& name, picojson::object const& policy) {
  return WriteTempFile(name + ".superdex_policy", picojson::value{policy}.serialize());
}

} // namespace superdex::lab::test
