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
#include <superdex_lab/task_env_config.h>

#include <mochi_core/utils/log.h>

#include <gtest/gtest.h>
#include <picojson/picojson.h>

#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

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

/// True when `entry` carries only `name`, `prefabName`, and a single `PrefabSelection` referencing
/// a named scene `candidateSet` (no inline `prefabNames`/`candidates`, no `PoseRandomization`, no
/// `parentFromSpawn` or other authored fields) — trivial in the same sense as a bare `prefabName`
/// reference into `scene.spawnablePrefabs`.
inline bool IsTrivialCandidateSetReferenceObject(picojson::object const& entry) {
  for (auto const& [k, _] : entry) {
    if (k != "name" && k != "prefabName" && k != "randomization") {
      return false;
    }
  }
  auto const rit = entry.find("randomization");
  if (rit == entry.end() || !rit->second.is<picojson::array>() ||
      rit->second.get<picojson::array>().size() != 1u) {
    return false;
  }
  picojson::value const& item = rit->second.get<picojson::array>().front();
  if (!item.is<picojson::object>() || item.get<picojson::object>().size() != 1u) {
    return false;
  }
  auto const& [kind, val] = *item.get<picojson::object>().begin();
  if (kind != "PrefabSelection" || !val.is<picojson::object>()) {
    return false;
  }
  picojson::object const& sel = val.get<picojson::object>();
  auto const cs = sel.find("candidateSet");
  if (cs == sel.end() || !cs->second.is<std::string>() || cs->second.get<std::string>().empty()) {
    return false;
  }
  for (auto const& [sk, _] : sel) {
    if (sk != "candidateSet" && sk != "mode") {
      return false;
    }
  }
  return true;
}

struct LabTreeLintResult {
  std::vector<std::string> violations;
  std::map<std::size_t, int> overrideHist;
  std::size_t totalOverrides = 0;
  int checked = 0;
};

/// Shared lab tree lint: checks legacy `"task"`, leaf wholesale `objects`/`criteria`, and
/// duplicate authored `objects` blocks, non-trivial object entries, `criteria` blocks, and
/// criterion leaves within the same task-family context (`tasks/<family>` or
/// `tasks/internal/<family>`) or shared resolved `scene` across `labFiles` (each `{label, path}`).
inline LabTreeLintResult AuditLabFilesForDuplicates(
    std::vector<std::pair<std::string, std::filesystem::path>> const& labFiles) {
  LabTreeLintResult out;
  auto taskContext = [](std::string const& rel) -> std::string {
    std::vector<std::string> parts;
    std::size_t pos = 0;
    while (pos <= rel.size()) {
      std::size_t const slash = rel.find('/', pos);
      parts.push_back(
          rel.substr(pos, slash == std::string::npos ? std::string::npos : slash - pos));
      if (slash == std::string::npos) {
        break;
      }
      pos = slash + 1;
    }
    if (parts.size() >= 3 && parts[0] == "tasks" && parts[1] == "internal") {
      return "tasks/internal/" + parts[2];
    }
    if (parts.size() >= 2 && parts[0] == "tasks") {
      return "tasks/" + parts[1];
    }
    return std::filesystem::path(rel).parent_path().generic_string();
  };

  using ScopeKey = std::pair<std::string, std::string>;
  std::map<ScopeKey, std::vector<std::string>> objBlocks;
  std::map<ScopeKey, std::vector<std::string>> critBlocks;
  std::map<ScopeKey, std::set<std::string>> objEntries;
  std::map<ScopeKey, std::set<std::string>> critLeaves;

  auto walkCriteria = [&](auto& self,
                          picojson::object const& grp,
                          std::vector<std::string> const& scopes,
                          std::string const& rel) -> void {
    auto it = grp.find("criteria");
    if (it == grp.end() || !it->second.is<picojson::array>()) {
      return;
    }
    for (picojson::value const& item : it->second.get<picojson::array>()) {
      if (!item.is<picojson::object>() || item.get<picojson::object>().size() != 1u) {
        continue;
      }
      auto const& [kind, val] = *item.get<picojson::object>().begin();
      if (!val.is<picojson::object>()) {
        continue;
      }
      if (kind == "Group") {
        self(self, val.get<picojson::object>(), scopes, rel);
      } else {
        picojson::object body = val.get<picojson::object>();
        body.erase("name");
        picojson::object canonical{{kind, picojson::value{body}}};
        std::string const serialized = picojson::value{canonical}.serialize();
        for (std::string const& scope : scopes) {
          critLeaves[{scope, serialized}].insert(rel);
        }
      }
    }
  };

  for (auto const& [rel, path] : labFiles) {
    ++out.checked;
    std::ifstream in{path};
    std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    picojson::value root;
    std::string parseErr;
    picojson::parse(root, text.begin(), text.end(), &parseErr);
    if (!parseErr.empty() || !root.is<picojson::object>()) {
      out.violations.push_back(rel + ": invalid JSON: " + parseErr);
      continue;
    }
    picojson::object const& obj = root.get<picojson::object>();
    if (obj.contains("task")) {
      out.violations.push_back("legacy 'task' key in " + rel);
    }

    picojson::value const* objs = nullptr;
    if (auto it = obj.find("objects"); it != obj.end()) {
      objs = &it->second;
    } else if (auto r = obj.find("reset"); r != obj.end() && r->second.is<picojson::object>()) {
      auto const& robj = r->second.get<picojson::object>();
      if (auto oit = robj.find("objects"); oit != robj.end()) {
        objs = &oit->second;
      }
    }
    picojson::value const* crit = nullptr;
    if (auto it = obj.find("criteria"); it != obj.end()) {
      crit = &it->second;
    } else if (auto o = obj.find("outputs"); o != obj.end() && o->second.is<picojson::object>()) {
      auto const& oobj = o->second.get<picojson::object>();
      if (auto cit = oobj.find("criteria"); cit != oobj.end()) {
        crit = &cit->second;
      }
    }

    // A task base that shares a part with other tasks names a base too, but is no leaf.
    bool const isLeaf = !rel.ends_with(".base.superdex_lab") &&
        (obj.contains("base") || obj.contains("embodimentBase") || obj.contains("controlBase"));
    if (isLeaf) {
      if (objs != nullptr) {
        out.violations.push_back("leaf wholesale 'objects' in " + rel);
      }
      if (crit != nullptr) {
        out.violations.push_back("leaf wholesale 'criteria' in " + rel);
      }
    }
    if (auto oit = obj.find("labOverrides"); oit != obj.end() &&
        oit->second.is<picojson::array>() && !oit->second.get<picojson::array>().empty()) {
      std::size_t const n = oit->second.get<picojson::array>().size();
      ++out.overrideHist[n];
      out.totalOverrides += n;
    }

    std::vector<std::string> scopes{"task:" + taskContext(rel)};
    if (auto sit = obj.find("scene"); sit != obj.end() && sit->second.is<std::string>() &&
        !sit->second.get<std::string>().empty()) {
      std::filesystem::path const scenePath{sit->second.get<std::string>()};
      std::filesystem::path const resolvedScene = scenePath.is_relative()
          ? (std::filesystem::path{rel}.parent_path() / scenePath).lexically_normal()
          : scenePath.lexically_normal();
      scopes.push_back("scene:" + resolvedScene.generic_string());
    }

    if (objs != nullptr && objs->is<picojson::array>() && !objs->get<picojson::array>().empty()) {
      auto const& arr = objs->get<picojson::array>();
      bool allTrivialSetRefs = true;
      for (picojson::value const& elem : arr) {
        if (elem.is<std::string>()) {
          continue; // A name stands for the shared file's entry.
        }
        if (!elem.is<picojson::object>() ||
            !IsTrivialCandidateSetReferenceObject(elem.get<picojson::object>())) {
          allTrivialSetRefs = false;
          break;
        }
      }
      if (!allTrivialSetRefs) {
        std::string const serialized = objs->serialize();
        for (std::string const& scope : scopes) {
          objBlocks[{scope, serialized}].push_back(rel);
        }
      }
      for (picojson::value const& elem : arr) {
        if (!elem.is<picojson::object>()) {
          continue;
        }
        picojson::object const& eobj = elem.get<picojson::object>();
        if (IsTrivialCandidateSetReferenceObject(eobj)) {
          continue;
        }
        bool nonTrivial = false;
        for (auto const& [k, _] : eobj) {
          if (k != "name" && k != "prefabName") {
            nonTrivial = true;
            break;
          }
        }
        if (nonTrivial) {
          std::string const entrySerialized = elem.serialize();
          for (std::string const& scope : scopes) {
            objEntries[{scope, entrySerialized}].insert(rel);
          }
        }
      }
    }
    if (crit != nullptr && crit->is<picojson::object>() && !crit->get<picojson::object>().empty()) {
      std::string const serialized = crit->serialize();
      for (std::string const& scope : scopes) {
        critBlocks[{scope, serialized}].push_back(rel);
      }
      for (char const* grp : {"success", "failure"}) {
        auto git = crit->get<picojson::object>().find(grp);
        if (git != crit->get<picojson::object>().end() && git->second.is<picojson::object>()) {
          walkCriteria(walkCriteria, git->second.get<picojson::object>(), scopes, rel);
        }
      }
      if (auto iit = crit->get<picojson::object>().find("interimCriteria");
          iit != crit->get<picojson::object>().end() && iit->second.is<picojson::object>()) {
        for (auto const& [_, stage] : iit->second.get<picojson::object>()) {
          if (stage.is<picojson::object>()) {
            walkCriteria(walkCriteria, stage.get<picojson::object>(), scopes, rel);
          }
        }
      }
    }
  }

  for (auto const& [key, files] : objBlocks) {
    if (files.size() > 1u) {
      out.violations.push_back(
          "duplicate objects block in " + key.first + " across " + std::to_string(files.size()) +
          " labs (first: " + files.front() + ", second: " + files[1] + ")");
    }
  }
  for (auto const& [key, files] : critBlocks) {
    if (files.size() > 1u) {
      out.violations.push_back(
          "duplicate criteria block in " + key.first + " across " + std::to_string(files.size()) +
          " labs (first: " + files.front() + ")");
    }
  }
  for (auto const& [key, files] : objEntries) {
    if (files.size() > 1u) {
      out.violations.push_back(
          "duplicate non-trivial object entry in " + key.first + " across " +
          std::to_string(files.size()) + " labs (first: " + *files.begin() +
          "): " + key.second.substr(0, 120));
    }
  }
  for (auto const& [key, files] : critLeaves) {
    if (files.size() > 1u) {
      out.violations.push_back(
          "duplicate criterion leaf in " + key.first + " across " + std::to_string(files.size()) +
          " labs (first: " + *files.begin() + "): " + key.second.substr(0, 120));
    }
  }
  return out;
}

/// What loading the lab file `path` logs.
inline std::string SaidWhenLoading(std::filesystem::path const& path) {
  std::string said;
  mochi::LogFn const previous = mochi::GetLogCallback();
  mochi::SetLogCallback(
      [&said](mochi::LogChannel, char const* message, char const*, int) { said += message; });
  LabConfig config;
  std::string error;
  EXPECT_TRUE(LoadLabFile(path.string(), config, error)) << error;
  mochi::SetLogCallback(previous);
  return said;
}

} // namespace superdex::lab::test
