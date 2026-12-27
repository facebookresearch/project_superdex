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

#include "official_names.h"

#include "feature_reading.h"
#include "unique_keys.h"

#include <picojson/picojson.h>

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <fstream>
#include <numeric>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <system_error>
#include <utility>

namespace superdex::lab {

namespace {

constexpr char const* kListFile = "observation_names.json";

/* Member `key` of the JSON object `value`, null without one. */
picojson::value const& Member(picojson::value const& value, char const* key) {
  static picojson::value const none;
  if (!value.is<picojson::object>()) {
    return none;
  }
  picojson::object const& members = value.get<picojson::object>();
  auto const member = members.find(key);
  return member == members.end() ? none : member->second;
}

/* How many letters to change, add or remove to get from `a` to `b`. */
std::size_t Edits(std::string_view a, std::string_view b) {
  std::vector<std::size_t> row(b.size() + 1);
  std::iota(row.begin(), row.end(), std::size_t{0});
  for (std::size_t i = 0; i < a.size(); ++i) {
    std::size_t diagonal = std::exchange(row[0], i + 1);
    for (std::size_t j = 0; j < b.size(); ++j) {
      std::size_t const changed = diagonal + (a[i] == b[j] ? 0 : 1);
      diagonal = row[j + 1];
      row[j + 1] = std::min({changed, row[j] + 1, diagonal + 1});
    }
  }
  return row.back();
}

/* What tells the names of a series apart: `b2` of "ball_b_2_pos". */
std::string SeriesMark(std::string_view name) {
  std::string mark;
  for (std::size_t i = 0; i < name.size(); ++i) {
    bool const alone =
        (i == 0 || name[i - 1] == '_') && (i + 1 == name.size() || name[i + 1] == '_');
    if (alone || std::isdigit(static_cast<unsigned char>(name[i])) != 0) {
      mark += name[i];
    }
  }
  return mark;
}

bool IsTypoOf(std::string_view name, std::string_view official) {
  return Edits(name, official) <= std::min<std::size_t>(2, official.size() / 4) &&
      SeriesMark(name) == SeriesMark(official);
}

/* The arm that `name` is about: "left", "right" or "". */
std::string_view Side(std::string_view name) {
  for (std::string_view const side : {"left", "right"}) {
    if (name.starts_with(side)) {
      return side;
    }
  }
  return {};
}

/* The official names for `reading` that a new lab may use, those closest to `name` first. */
std::vector<std::string>
NamesFor(std::string const& reading, std::string_view name, OfficialReadings const& names) {
  std::vector<std::string> found;
  for (auto const& [official, readings] : names) {
    auto const entry = readings.find(reading);
    if (entry != readings.end() && !entry->second.older) {
      found.push_back(official);
    }
  }
  std::ranges::stable_sort(
      found, {}, [name](std::string const& official) { return Edits(name, official); });
  return found;
}

/* "`a`, `b` or `c`": the first three of `names`. */
std::string Either(std::vector<std::string> const& names) {
  std::string text;
  std::size_t const count = std::min<std::size_t>(names.size(), 3);
  for (std::size_t i = 0; i < count; ++i) {
    text += (i == 0 ? "`" : i + 1 == count ? " or `" : ", `") + names[i] + "`";
  }
  return text;
}

} // namespace

std::string ReadOfficialNames(std::filesystem::path const& path, OfficialNames& names) {
  // Through a stream buffer, which reports a failed read instead of throwing.
  std::ostringstream read;
  read << std::ifstream{path}.rdbuf();
  std::string const list = read.str();
  picojson::value root;
  std::optional<std::string> repeated;
  UniqueKeys context{&root, repeated};
  std::string problem;
  auto end = list.begin();
  try {
    end = picojson::_parse(context, list.begin(), list.end(), &problem);
  } catch (std::overflow_error const&) {
    problem = "has a number that is too large";
  }
  if (repeated) {
    problem = "sets `" + *repeated + "` twice";
  }
  if (problem.empty() &&
      !std::all_of(end, list.end(), [](unsigned char c) { return std::isspace(c) != 0; })) {
    problem = "has more after its JSON object";
  }
  if (!problem.empty()) {
    return path.string() + ": " + problem;
  }
  OfficialNames added = names;
  for (auto const& [group, readingsOf] :
       {std::pair{"observations", &added.policy}, std::pair{"critic", &added.critic}}) {
    if (!Member(root, group).is<picojson::object>()) {
      return path.string() + ": needs `" + group + "`, an object of names";
    }
    for (auto const& [name, entry] : Member(root, group).get<picojson::object>()) {
      picojson::value const& reads = Member(entry, "reads");
      if (!reads.is<picojson::object>() || reads.get<picojson::object>().empty()) {
        return path.string() + ": `" + name + "` needs `reads`";
      }
      for (auto const& [readings, reading] : reads.get<picojson::object>()) {
        for (char const* const text : {"what", "unit"}) {
          if (!Member(reading, text).is<std::string>() ||
              Member(reading, text).get<std::string>().empty()) {
            return path.string() + ": `" + name + "` needs a `" + text + "` for each reading";
          }
        }
        OfficialReading const official{
            .what = Member(reading, "what").get<std::string>(),
            .older = Member(reading, "older").evaluate_as_boolean()};
        constexpr std::string_view kOr = " | ";
        for (std::size_t at = 0; at < readings.size();) {
          std::size_t const stop = std::min(readings.find(kOr, at), readings.size());
          (*readingsOf)[name].insert_or_assign(readings.substr(at, stop - at), official);
          at = stop + kOr.size();
        }
      }
    }
  }
  names = std::move(added);
  return {};
}

std::vector<std::filesystem::path> OfficialNameLists(std::vector<std::string> const& files) {
  std::set<std::filesystem::path> lists;
  std::error_code ignored;
  for (std::string const& file : files) {
    if (file.empty()) {
      continue;
    }
    std::filesystem::path folder = std::filesystem::absolute(file, ignored).lexically_normal();
    while (folder.has_relative_path()) {
      folder = folder.parent_path();
      for (std::filesystem::path const& list :
           {folder / kListFile, folder / "internal" / kListFile}) {
        if (std::filesystem::is_regular_file(list, ignored)) {
          lists.insert(list);
        }
      }
    }
  }
  return {lists.begin(), lists.end()};
}

std::string OfficialReadingOf(FeatureSpec const& spec, LabConfig const& config) {
  std::string const reading = ReadingOf(spec, config, 1.0).feature;
  // The tool of a robot whose only controller has no name.
  return reading.starts_with("tcp.") || reading.starts_with("tcp_target.") ? "arm." + reading
                                                                           : reading;
}

std::vector<std::string> NameWarnings(LabConfig const& config, OfficialNames const& names) {
  // A policy may use a critic's name as the critic does, unless policies have their own use of it.
  OfficialReadings readingsOf = names.policy;
  readingsOf.insert(names.critic.begin(), names.critic.end());
  std::vector<std::string> warnings;
  for (FeatureSpec const& spec : config.observation) {
    std::string const reading = OfficialReadingOf(spec, config);
    // A task file keeps the objects' names to itself, so there the first word may be one.
    std::string const ofObject = config.task.empty()
        ? reading
        : "object" + reading.substr(std::min(reading.find('.'), reading.size()));
    std::vector<std::string> others = NamesFor(reading, spec.name, readingsOf);
    auto const official = readingsOf.find(spec.name);
    if (official == readingsOf.end()) {
      if (!others.empty() && IsTypoOf(spec.name, others.front())) {
        warnings.push_back(
            "observation `" + spec.name + "` isn't an official name. Did you mean `" +
            others.front() + "`, which reads the same?");
      }
    } else if (!official->second.contains(reading) && !official->second.contains(ofObject)) {
      auto usual = std::ranges::find_if(
          official->second, [](auto const& entry) { return !entry.second.older; });
      if (usual == official->second.end()) {
        usual = official->second.begin();
      }
      std::erase_if(
          others, [&spec](std::string const& other) { return Side(other) != Side(spec.name); });
      warnings.push_back(
          "observation `" + spec.name + "` reads `" + reading +
          "`, but that's the official name for something else (`" + usual->first +
          "`): " + usual->second.what +
          (others.empty() ? " Please give this one a name of its own."
                          : " What this lab reads is called " + Either(others) + ".") +
          " It's easiest to change before the first training, because policies are matched by name.");
    }
  }
  return warnings;
}

} // namespace superdex::lab
