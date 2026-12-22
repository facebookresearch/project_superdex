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

#include <mochi_core/test/log_suppression.h>
#include <mochi_core/test/mochi_test_helpers.h>
#include <mochi_core/utils/file_utils.h>
#include <superdex_robotics/superdex_robotics.h>
#include <superdex_robotics/utils/archive_utils.h>
#include <superdex_robotics/utils/file_utils.h>

#include <simple_reflection/simple_reflection.h>
#include <simple_reflection/simple_reflection_path.h>

#include <filesystem>
#include <set>
#include <string>
#include <string_view>
#include <vector>

using namespace mochi;
using namespace superdex::robotics;
using namespace mochi::test;

namespace {

// Arrays whose elements are identified by their position.
std::set<std::string> const kAtomicArrays = {
    "BotPrefab.cycles",
    "BotPrefab.nestedSoftActors",
    "BotSpatialTendonPrefab.routingElements",
    "Override.entries",
    "RenameLinks.renames",
};

// Integer fields that hold a quantity, not an index.
std::set<std::string> const kPlainNumbers = {"GridSdfParams.minGridResolution"};

SReflect::TypeInfo const& Unwrap(SReflect::TypeInfo const& type) {
  if (type._coreType == SReflect::CoreType::CT_optional) {
    return Unwrap(*static_cast<SReflect::OptionalTypeInfo const&>(type)._innerTypeInfo);
  }
  if (type._coreType == SReflect::CoreType::CT_array) {
    return Unwrap(*static_cast<SReflect::ArrayTypeInfo const&>(type)._innerTypeInfo);
  }
  return type;
}

bool IsInteger(SReflect::TypeInfo const& type) {
  using SReflect::CoreType;
  return type._coreType >= CoreType::CT_uint8 && type._coreType <= CoreType::CT_int64;
}

bool NamesFile(std::string_view name) {
  return name == "params" || name == "path" || name == "base" || name.ends_with("File");
}

void CheckField(
    SReflect::StructTypeInfo const& owner,
    SReflect::FieldTypeInfo const& field,
    std::vector<std::string>& problems) {
  std::string const name = std::string(owner._name) + "." + field._name;
  SReflect::TypeInfo const* value = field._innerTypeInfo;
  if (value->_coreType == SReflect::CoreType::CT_optional) {
    value = static_cast<SReflect::OptionalTypeInfo const&>(*value)._innerTypeInfo;
  }
  if (value->_coreType == SReflect::CoreType::CT_array) {
    auto const& array = static_cast<SReflect::ArrayTypeInfo const&>(*value);
    if (array.CanResize() && array._innerTypeInfo->_coreType == SReflect::CoreType::CT_struct &&
        SReflect::GetArrayKey(array) == nullptr && !kAtomicArrays.contains(name)) {
      problems.push_back(name + " is an array of structs without an ArrayKey");
    }
  }
  SReflect::TypeInfo const& leaf = Unwrap(*field._innerTypeInfo);
  if (IsInteger(leaf) && field.GetAttribute<mochi::attribute::IndexRef>() == nullptr &&
      !kPlainNumbers.contains(name)) {
    problems.push_back(name + " is an integer without an IndexRef");
  }
  if (leaf._coreType == SReflect::CoreType::CT_string && NamesFile(field._name) &&
      field.GetAttribute<mochi::attribute::FilePath>() == nullptr) {
    problems.push_back(name + " names a file without a FilePath");
  }
}

void CheckType(
    SReflect::TypeInfo const& type,
    std::set<SReflect::TypeId>& visited,
    std::vector<std::string>& problems) {
  using SReflect::CoreType;
  if (!visited.insert(type._typeId).second) {
    return;
  }
  if (type._coreType == CoreType::CT_struct) {
    auto const& structType = static_cast<SReflect::StructTypeInfo const&>(type);
    for (SReflect::FieldTypeInfo const* field : structType._fields) {
      CheckField(structType, *field, problems);
      CheckType(*field->_innerTypeInfo, visited, problems);
    }
  } else if (type._coreType == CoreType::CT_array) {
    CheckType(*static_cast<SReflect::ArrayTypeInfo const&>(type)._innerTypeInfo, visited, problems);
  } else if (type._coreType == CoreType::CT_optional) {
    CheckType(
        *static_cast<SReflect::OptionalTypeInfo const&>(type)._innerTypeInfo, visited, problems);
  } else if (type._coreType == CoreType::CT_variant) {
    for (SReflect::TypeInfo const* inner :
         static_cast<SReflect::VariantTypeInfo const&>(type)._innerTypes) {
      CheckType(*inner, visited, problems);
    }
  } else if (type._coreType == CoreType::CT_map) {
    CheckType(*static_cast<SReflect::MapTypeInfo const&>(type)._valueTypeInfo, visited, problems);
  }
}

} // namespace

// Every array of structs in a bot file is keyed unless its order is its meaning, every integer is
// an index reference unless it is a plain number, and every string that names a file is marked as a
// file path, so overrides, archives and hashes handle new fields with no new code.
TEST(BotSchemaTest, BotFileTypesAreAnnotated) {
  std::set<SReflect::TypeId> visited;
  std::vector<std::string> problems;
  CheckType(SReflect::GetTypeInfo<BotPrefab>(), visited, problems);
  CheckType(SReflect::GetTypeInfo<ModBotPrefab>(), visited, problems);
  EXPECT_EQ(problems, std::vector<std::string>{});
}

// Actuator params, like sensor params, name a file the bot loads: it resolves against the bot file,
// is archived with the files it references, and feeds the bot's hash.
TEST(BotSchemaTest, ActuatorParamsFileIsResolvedArchivedAndHashed) {
  auto const tempDir = CreateTempDirectory("bot_schema_test", ExpectOK{});
  std::filesystem::path const& dir = tempDir.Path();
  WriteFile(dir / kRootMarkerFile, std::string_view{}, ExpectOK{});
  WriteFile(dir / "weights.bin", "weights", ExpectOK{});
  WriteFile(dir / "actuator.json", R"({"weights": "weights.bin"})", ExpectOK{});
  WriteFile(
      dir / "bot.superdex_bot",
      R"({
        "name": "bot",
        "joints": [{"name": "world", "type": "Hard"}],
        "links": [{"name": "root", "actuators": [
          {"name": "fromFile", "params": "actuator.json"},
          {"name": "inline", "params": {"gain": 1}}
        ]}]
      })",
      ExpectOK{});
  std::string const botPath = (dir / "bot.superdex_bot").generic_string();

  BotPrefab const bot = LoadBotPrefabFromFile(botPath, ExpectOK{});
  ASSERT_EQ(bot.links.size(), 1);
  ASSERT_EQ(bot.links[0].actuators.size(), 2);
  EXPECT_TRUE(
      std::filesystem::equivalent(
          std::string(bot.links[0].actuators[0].params), dir / "actuator.json"));
  EXPECT_EQ(std::string(bot.links[0].actuators[1].params), R"({"gain":1})");

  std::set<std::filesystem::path> const expected = {
      NormalizeBotPath(botPath),
      NormalizeBotPath(dir / "actuator.json"),
      NormalizeBotPath(dir / "weights.bin")};
  EXPECT_EQ(CollectBotFiles(botPath, ExpectOK{}), expected);

  // HashBotFile preserves master's SourceFileHash compatibility (hashes renderModel/shape meshes
  // plus normalized bot JSON) so existing Unreal imports do not spuriously reimport on params
  // file changes.
  DynamicString const hash = HashBotFile(botPath, ExpectOK{});
  WriteFile(dir / "actuator.json", R"({"weights": "weights.bin", "gain": 2})", ExpectOK{});
  EXPECT_EQ(HashBotFile(botPath, ExpectOK{}), hash);
}

TEST(BotSchemaTest, CollectBotFilesErrorNamesMissingFile) {
  auto const tempDir = CreateTempDirectory("bot_schema_missing_file", ExpectOK{});
  std::filesystem::path const& dir = tempDir.Path();
  WriteFile(dir / kRootMarkerFile, std::string_view{}, ExpectOK{});
  WriteFile(
      dir / "bot.superdex_bot",
      R"({
        "name": "bot",
        "joints": [{"name": "world", "type": "Hard"}],
        "links": [{"name": "root", "shape": "missing_mesh.obj"}]
      })",
      ExpectOK{});
  std::string const botPath = (dir / "bot.superdex_bot").generic_string();

  auto const suppressWarning = SuppressLogWarning();
  Error error;
  DynamicArray<DynamicString> missingFiles;
  EXPECT_TRUE(CollectBotFiles(botPath, error, &missingFiles).empty());
  ASSERT_FALSE(error.IsOK());
  ASSERT_EQ(missingFiles.size(), 1u);
  EXPECT_NE(std::string(missingFiles[0]).find("missing_mesh.obj"), std::string::npos)
      << missingFiles[0].c_str();
}
