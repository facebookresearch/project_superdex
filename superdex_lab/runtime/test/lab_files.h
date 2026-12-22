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

#include "process_id.h"

#include <superdex_lab/lab_authoring.h>

#include <gtest/gtest.h>
#include <picojson/picojson.h>

#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>

namespace superdex::lab::test {

/// A single lab's authored keys, without base merging or path resolution.
inline picojson::object FlatLabKeys(picojson::value const& json) {
  std::string error;
  std::string const text = FlattenLabJson(json.serialize(), error);
  EXPECT_TRUE(error.empty()) << error;
  picojson::value flat;
  picojson::parse(flat, text.begin(), text.end(), &error);
  EXPECT_TRUE(error.empty()) << error;
  return flat.is<picojson::object>() ? flat.get<picojson::object>() : picojson::object{};
}

/// Writes to `out` the lab file `base` with `changes` (a JSON object's members, without its braces)
/// replacing its keys whole, and its scene and task made absolute; returns `out`.
inline std::filesystem::path WriteLabFrom(
    std::filesystem::path const& base,
    std::string const& changes,
    std::filesystem::path const& out) {
  std::stringstream text;
  text << std::ifstream{base}.rdbuf();
  std::string const labText = text.str();
  std::string const overText = "{" + changes + "}";
  picojson::value lab;
  picojson::value over;
  std::string ignored;
  picojson::parse(lab, labText.begin(), labText.end(), &ignored);
  picojson::parse(over, overText.begin(), overText.end(), &ignored);
  lab = picojson::value{FlatLabKeys(lab)};
  over = picojson::value{FlatLabKeys(over)};
  picojson::object& fields = lab.get<picojson::object>();
  for (char const* key : {"scene", "task", "base"}) {
    if (fields.contains(key) && fields[key].is<std::string>()) {
      fields[key] = picojson::value{(base.parent_path() / fields[key].get<std::string>()).string()};
    }
  }
  for (auto const& [key, value] : over.get<picojson::object>()) {
    fields[key] = value;
  }
  std::filesystem::create_directories(out.parent_path());
  std::ofstream{out} << lab.serialize();
  return out;
}

} // namespace superdex::lab::test
