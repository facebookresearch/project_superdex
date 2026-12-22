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

#include <superdex_robotics/core/loader.h>
#include <superdex_robotics/utils/bot_overrides.h>
#include <superdex_robotics/utils/bot_utils.h>
#include <superdex_robotics/utils/file_utils.h>

#include <mochi_core/utils/json_utils.h>
#include <mochi_core/utils/reflection_utils.h>
#include <mochi_physics/utils/mochi_model_utils.h>

#include <fstream>
#include <iterator>
#include <string>
#include <type_traits>
#include <utility>

using namespace mochi;
using namespace superdex::robotics;

#if !MOCHI_USE_REFLECTION
#error Reflection is required for the mochi_bots library internals. Please define `MOCHI_USE_REFLECTION=1` in your build system.
#endif

namespace {

// A mod bot is distinguished by the 'base' key, which BotPrefab does not have. Key presence --
// not a non-empty value -- is the discriminator: a newly created mod bot has no base yet.
bool HasModBotBaseKey(picojson::value const& root, Error& error) {
  MOCHI_ERROR_RETURN(error, false);
  MOCHI_ERROR_IF(!root.is<picojson::object>(), error, "Failed to load .superdex_bot (JSON) file");
  MOCHI_ERROR_RETURN(error, false);

  auto const& rootObj = root.get<picojson::object>();
  return rootObj.find("base") != rootObj.end();
}

// Parses with SimpleReflection's JSON parser, which keeps "-0" as -0.0 as its file loads do.
picojson::value ParseBotFile(std::string_view path, Error& error) {
  MOCHI_ERROR_IF(!IsBotPath(path), error, "Unsupported file format; expected .superdex_bot");
  MOCHI_ERROR_RETURN(error, {});
  std::ifstream file{std::string(path)};
  MOCHI_ERROR_IF(!file.is_open(), error, "Unable to open file.");
  MOCHI_ERROR_RETURN(error, {});
  picojson::value root;
  SReflect::IssueList issues;
  std::string const text{std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
  if (!SReflect::FromJsonString(root, text, SReflect::DeserializeFlags::Default, &issues)) {
    LogDeserializationWarnings(
        Format("Failed to parse bot file '%s':", std::string(path).c_str()), issues);
    MOCHI_ERROR_SET(error, "Failed to parse JSON stream.");
  }
  return root;
}

template <typename T>
T ReadContent(picojson::value const& root, std::string_view path, Error& error) {
  MOCHI_ERROR_RETURN(error, {});
  if (!root.is<picojson::object>()) {
    if constexpr (std::is_same_v<T, BotPrefab>) {
      MOCHI_ERROR_SET(error, "Failed to load BotPrefab .mochi_bot (JSON) file");
    } else {
      MOCHI_ERROR_SET(error, "Failed to load ModBotPrefab from .mochi_bot (JSON) file");
    }
    return {};
  }
  T out;
  SReflect::IssueList issues;
  bool const ok = SReflect::FromJsonValue(out, root, SReflect::DeserializeFlags::Default, &issues);
  if (!issues.empty()) {
    LogDeserializationWarnings(
        Format("Issues detected while loading bot file '%s':", std::string(path).c_str()), issues);
  }
  if (!ok) {
    // Fail on real type/value deserialization errors while keeping unknown-field issues as warnings
    // so legacy bot files carrying removed keys continue to load. DeserializeFlags::None suppresses
    // only missing/extraneous-field warnings.
    T strictOut;
    SReflect::IssueList hardIssues;
    if (!SReflect::FromJsonValue(strictOut, root, SReflect::DeserializeFlags::None, &hardIssues)) {
      if constexpr (std::is_same_v<T, BotPrefab>) {
        MOCHI_ERROR_SET(error, "Failed to load BotPrefab .mochi_bot (JSON) file");
      } else {
        MOCHI_ERROR_SET(error, "Failed to load ModBotPrefab from .mochi_bot (JSON) file");
      }
      return {};
    }
  }
  // LEGACY: old files omitted BotJointPrefab::type (which used to default to Hard, now Invalid);
  // restore the old default, also on the connecting joints of mod bots. TODO: Delete this after
  // bots have been resaved.
  ApplyLegacyBotJointTypes(out);
  // LEGACY: migrate old sensor typeName/paramsFile keys to type/params before path resolution,
  // also on the inline links of mod bots.
  ApplyLegacyBotSensorFields(out);
  if constexpr (std::is_same_v<T, BotPrefab>) {
    RebuildBotData(out, error);
  }
  MakePathsAbsolute(out, path, error);
  MOCHI_ERROR_RETURN(error, {});
  return out;
}

template <typename T>
T ReadBotFile(
    picojson::value const& root,
    std::string_view path,
    Error& error,
    std::string* outDetail = nullptr) {
  MOCHI_ERROR_RETURN(error, {});
  if constexpr (std::is_same_v<T, ModBotPrefab>) {
    std::string problem = superdex::robotics::CheckModBotJson(root);
    if (!problem.empty()) {
      if (outDetail != nullptr) {
        *outDetail = std::move(problem);
      } else {
        MOCHI_LOG_ERROR("'%s': %s", std::string(path).c_str(), problem.c_str());
      }
      MOCHI_ERROR_SET(error, "Invalid bot modifications");
      return {};
    }
  }
  return ReadContent<T>(root, path, error);
}

} // namespace

ModBotPrefab superdex::robotics::ReadModBotPrefab(
    picojson::value const& root,
    std::string_view path,
    Error& error) {
  return ReadContent<ModBotPrefab>(root, path, error);
}

BotFileType FileBotLoader::GetBotFileType(std::string_view path, Error& error) const {
  MOCHI_ERROR_RETURN(error, {});
  picojson::value const root = ParseBotFile(path, error);
  return HasModBotBaseKey(root, error) ? BotFileType::ModBotPrefab : BotFileType::BotPrefab;
}

BotPrefab FileBotLoader::LoadBotPrefab(std::string_view path, Error& error) const {
  MOCHI_ERROR_RETURN(error, {});
  picojson::value const root = ParseBotFile(path, error);
  return ReadBotFile<BotPrefab>(root, path, error);
}

ModBotPrefab FileBotLoader::LoadModBotPrefab(std::string_view path, Error& error) const {
  MOCHI_ERROR_RETURN(error, {});
  picojson::value const root = ParseBotFile(path, error);
  // Reject plain BotPrefab files: deserializing one into a ModBotPrefab would succeed while
  // silently discarding every field ModBotPrefab does not declare (links, joints, colliders).
  MOCHI_ERROR_IF(
      !HasModBotBaseKey(root, error), error, "File is not a ModBotPrefab; no 'base' key");
  return ReadBotFile<ModBotPrefab>(root, path, error);
}

BotFileContent
FileBotLoader::LoadBotFile(std::string_view path, Error& error, std::string* outDetail) const {
  MOCHI_ERROR_RETURN(error, {});
  picojson::value const root = ParseBotFile(path, error);
  if (HasModBotBaseKey(root, error)) {
    return ReadBotFile<ModBotPrefab>(root, path, error, outDetail);
  }
  return ReadBotFile<BotPrefab>(root, path, error);
}

ShapeHandle FileBotLoader::LoadShape(
    std::string_view path,
    Real3 const& bakeScale,
    TransformRT const& bakeTransform,
    Context* context,
    Error& error) const {
  MOCHI_ERROR_RETURN(error, {});
  return context->LoadShapeFromFile(path, bakeScale, bakeTransform, error);
}

ModelData IBotLoader::LoadModelData(std::string_view path, Error& error) const {
  MOCHI_ERROR_RETURN(error, {});
  return mochi::model_utils::LoadFromFile(path, error);
}

BotFileContent
IBotLoader::LoadBotFile(std::string_view path, Error& error, std::string* /*outDetail*/) const {
  MOCHI_ERROR_RETURN(error, {});
  BotFileType const type = GetBotFileType(path, error);
  MOCHI_ERROR_RETURN(error, {});
  if (type == BotFileType::ModBotPrefab) {
    return LoadModBotPrefab(path, error);
  }
  if (type == BotFileType::BotPrefab) {
    return LoadBotPrefab(path, error);
  }
  MOCHI_ERROR_SET(error, "Loader failed to determine the bot file type.");
  return {};
}

BotPrefab superdex::robotics::LoadBotPrefab(
    std::string_view path,
    IBotLoader const& loader,
    bool validate,
    Error& error) {
  return ComposeBot(path, loader, validate, nullptr, error);
}
