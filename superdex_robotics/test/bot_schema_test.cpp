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
#include <superdex_robotics/core/loader.h>
#include <superdex_robotics/superdex_robotics.h>
#include <superdex_robotics/utils/archive_utils.h>
#include <superdex_robotics/utils/bot_overrides.h>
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

TEST(BotSchemaTest, AbstractPatternsResolveGlobsAndRejectStructuralFields) {
  auto const tempDir = CreateTempDirectory("abstract_pattern_test", ExpectOK{});
  std::filesystem::path const& dir = tempDir.Path();
  WriteFile(dir / kRootMarkerFile, std::string_view{}, ExpectOK{});
  WriteFile(
      dir / "arm.superdex_bot",
      R"({
        "name": "arm",
        "abstract": [
          "joints/j*/friction/coulomb",
          "joints/j*/inertia",
          "links/{base,link1}/contact/coulombFrictionCoefficient"
        ],
        "joints": [
          {"name": "world", "type": "Hard"},
          {"name": "j1", "type": "Revolute", "axis": [0, 0, 1], "minLimit": [0, 0, -1], "maxLimit": [0, 0, 1]}
        ],
        "links": [
          {"name": "base", "parentLink": -1, "mass": 2.0},
          {"name": "link1", "parentLink": 0, "mass": 1.5}
        ]
      })",
      ExpectOK{});
  // Load raw BotPrefab (ComposeBot moves declared abstract paths into ComposeBotResults).
  FileBotLoader loader;
  BotPrefab bot = loader.LoadBotPrefab((dir / "arm.superdex_bot").generic_string(), ExpectOK{});
  RebuildBotData(bot, ExpectOK{});
  std::string problem;
  auto const paths = ResolveAbstractPatterns(
      &bot, SReflect::GetTypeInfo<BotPrefab>(), Span<DynamicString const>(bot.abstract), problem);
  ASSERT_TRUE(problem.empty()) << problem;
  std::vector<std::string> const expected{
      "joints/j1/friction/coulomb",
      "joints/j1/inertia",
      "links/base/contact/coulombFrictionCoefficient",
      "links/link1/contact/coulombFrictionCoefficient"};
  EXPECT_EQ(std::vector<std::string>(paths.begin(), paths.end()), expected);

  // Structural backstop rejects limits, axes, link tree, and shapes as abstract patterns.
  for (char const* bad :
       {"joints/j1/minLimit",
        "joints/j1/axis",
        "joints/j1/effortLimit",
        "links/base/shape",
        "links/base/parentLink",
        "skinBoneLinks",
        "nestedSoftBoneLinks"}) {
    DynamicArray<DynamicString> badPats{DynamicString{bad}};
    problem.clear();
    (void)ResolveAbstractPatterns(
        &bot, SReflect::GetTypeInfo<BotPrefab>(), Span<DynamicString const>(badPats), problem);
    EXPECT_FALSE(problem.empty()) << bad;
  }

  // Pattern matching nothing is an error.
  DynamicArray<DynamicString> dangling{DynamicString{"joints/nonexistent_*/friction/coulomb"}};
  problem.clear();
  (void)ResolveAbstractPatterns(
      &bot, SReflect::GetTypeInfo<BotPrefab>(), Span<DynamicString const>(dangling), problem);
  EXPECT_NE(problem.find("matched no paths"), std::string::npos);
}

TEST(BotSchemaTest, PhysicsBotHashIgnoresVisualsAndAbstractPathsButCatchesNonAbstractEdits) {
  auto const tempDir = CreateTempDirectory("physics_hash_test", ExpectOK{});
  std::filesystem::path const& dir = tempDir.Path();
  WriteFile(dir / kRootMarkerFile, std::string_view{}, ExpectOK{});
  WriteFile(dir / "mesh.obj", "v 0 0 0\n", ExpectOK{});
  WriteFile(dir / "visual.glb", "glb-v1", ExpectOK{});
  WriteFile(
      dir / "arm.superdex_bot",
      R"({
        "name": "arm",
        "abstract": [
          "joints/j1/friction/coulomb",
          "joints/j1/friction/viscous",
          "joints/j1/inertia",
          "joints/j1/limitStiffness",
          "joints/j1/limitDamping",
          "links/link1/contact/coulombFrictionCoefficient"
        ],
        "joints": [
          {"name": "world", "type": "Hard"},
          {"name": "j1", "type": "Revolute", "axis": [0, 0, 1], "minLimit": [0, 0, -1], "maxLimit": [0, 0, 1]}
        ],
        "links": [
          {"name": "base", "parentLink": -1, "mass": 2.0, "shape": "mesh.obj", "renderModel": "visual.glb"},
          {"name": "link1", "parentLink": 0, "mass": 1.5}
        ]
      })",
      ExpectOK{});
  std::string const botPath = (dir / "arm.superdex_bot").generic_string();
  FileBotLoader loader;
  BotPrefab base = loader.LoadBotPrefab(botPath, ExpectOK{});
  RebuildBotData(base, ExpectOK{});
  std::string problem;
  auto const abstractPaths = ResolveAbstractPatterns(
      &base, SReflect::GetTypeInfo<BotPrefab>(), Span<DynamicString const>(base.abstract), problem);
  ASSERT_TRUE(problem.empty()) << problem;
  ASSERT_EQ(abstractPaths.size(), 6u);

  DynamicString const h0 = ComputePhysicsBotHash(base, ExpectOK{});
  EXPECT_TRUE(std::string_view(h0.c_str(), h0.size()).starts_with("xxh3_64:"));
  EXPECT_EQ(ComputePhysicsBotHash(base, Span<std::string const>(abstractPaths), ExpectOK{}), h0);

  // Visual .glb bytes, renderModel transforms, bot name, abstract list, and controllerCollision do
  // not change the physics hash when the same abstractPaths are stripped.
  WriteFile(dir / "visual.glb", "glb-v2-completely-different", ExpectOK{});
  BotPrefab visualEdited = base;
  visualEdited.links[0].isRendered = false;
  visualEdited.links[0].renderModelTranslation = Real3{0.1_r, 0.2_r, 0.3_r};
  visualEdited.links[0].renderModelScale = Real3{2_r, 2_r, 2_r};
  visualEdited.name = DynamicString{"renamed_arm"};
  visualEdited.abstract.clear();
  visualEdited.controllerCollision = DynamicString{"arm.golden_collision.json"};
  EXPECT_EQ(
      ComputePhysicsBotHash(visualEdited, Span<std::string const>(abstractPaths), ExpectOK{}), h0);

  // Missing collision shapeFile fails loudly instead of hashing as a filename fallback.
  BotPrefab missingMesh = base;
  missingMesh.links[0].shapeFile = DynamicString{(dir / "does_not_exist.obj").generic_string()};
  {
    auto const suppressErr = SuppressLogError();
    Error missingErr;
    (void)ComputePhysicsBotHash(missingMesh, missingErr);
    EXPECT_FALSE(missingErr.IsOK());
  }

  // Values at declared abstract paths are stripped and do not alter baseHash.
  BotPrefab fitted = base;
  fitted.joints[1].friction.coulomb = 0.8_r;
  fitted.joints[1].friction.viscous = 0.4_r;
  fitted.joints[1].inertia = 0.25_r;
  fitted.joints[1].limitStiffness = 500_r;
  fitted.joints[1].limitDamping = 25_r;
  fitted.links[1].contact.coulombFrictionCoefficient = 1.2_r;
  EXPECT_EQ(ComputePhysicsBotHash(fitted, Span<std::string const>(abstractPaths), ExpectOK{}), h0);

  // Non-abstract physics edits MUST change the hash.
  BotPrefab massEdited = base;
  massEdited.links[1].mass = 1.6_r;
  EXPECT_NE(
      ComputePhysicsBotHash(massEdited, Span<std::string const>(abstractPaths), ExpectOK{}), h0);

  BotPrefab axisEdited = base;
  axisEdited.joints[1].axis = Real3{0_r, 1_r, 0_r};
  EXPECT_NE(
      ComputePhysicsBotHash(axisEdited, Span<std::string const>(abstractPaths), ExpectOK{}), h0);

  WriteFile(dir / "mesh.obj", "v 1 0 0\n", ExpectOK{});
  EXPECT_NE(ComputePhysicsBotHash(base, Span<std::string const>(abstractPaths), ExpectOK{}), h0);

  // Visual renderModelFile on nestedSoftActors is stripped and never fingerprinted into
  // ComputePhysicsBotHash (even if pointing at a non-existent visual mesh).
  BotPrefab softBase = base;
  mochi::prefab::NestedSoftActorPrefab softActor;
  softActor.name = DynamicString{"pad"};
  softActor.shapeFile = DynamicString{(dir / "mesh.obj").generic_string()};
  softActor.renderModelFile = DynamicString{(dir / "visual_a.glb").generic_string()};
  softBase.nestedSoftActors.push_back(softActor);
  DynamicString const hSoft0 =
      ComputePhysicsBotHash(softBase, Span<std::string const>(abstractPaths), ExpectOK{});
  softBase.nestedSoftActors[0].renderModelFile =
      DynamicString{(dir / "visual_b_missing.glb").generic_string()};
  EXPECT_EQ(
      ComputePhysicsBotHash(softBase, Span<std::string const>(abstractPaths), ExpectOK{}), hSoft0);

  // Structural skin and nestedSoftActors mesh fields cannot be declared abstract, while fitted
  // skin contact parameters remain permitted.
  auto const& botType = SReflect::GetTypeInfo<BotPrefab>();
  EXPECT_FALSE(ValidateAbstractPathNotStructural(botType, "skin").empty());
  EXPECT_FALSE(ValidateAbstractPathNotStructural(botType, "skin/shape").empty());
  EXPECT_FALSE(ValidateAbstractPathNotStructural(botType, "skin/renderModel").empty());
  EXPECT_TRUE(ValidateAbstractPathNotStructural(botType, "skin/contact/coulombFriction").empty());
  EXPECT_FALSE(ValidateAbstractPathNotStructural(botType, "nestedSoftActors/0/shape").empty());
}

TEST(BotSchemaTest, PhysicsBotHashMatchesAcrossFloat32QuantizedDefaultsInDoubleBuilds) {
  auto const tmpDir = CreateTempDirectory("bot_schema_f32_defaults", ExpectOK{});
  auto const& dir = tmpDir.Path();
  WriteFile(dir / "mesh.obj", "v 0 0 0\n", ExpectOK{});

  // Base bot with default skin.contact omitted.
  BotPrefab base;
  base.name = DynamicString{"skinned_hand"};
  BotLinkPrefab root;
  root.name = DynamicString{"palm"};
  root.parentLink = -1;
  root.shapeFile = DynamicString{(dir / "mesh.obj").generic_string()};
  base.links.push_back(root);
  BotJointPrefab wj;
  wj.name = DynamicString{"world_joint"};
  base.joints.push_back(wj);
  auto& skin = base.skin.emplace();
  skin.shapeFile = DynamicString{(dir / "mesh.obj").generic_string()};

  DynamicString const hBase = ComputePhysicsBotHash(base, ExpectOK{});

  // Same bot with skin.contact populated using float32-quantized decimal literals of the defaults
  // (as written by a single-precision save). Single and double builds must hash identically.
  BotPrefab quantized = base;
  quantized.skin->contact.alignmentSmoothingFraction = static_cast<real>(0.10000000149011612);
  quantized.skin->contact.frictionFalloffVel = static_cast<real>(0.0099999997764825821);
  quantized.skin->contact.penaltySmoothingHalfDistance = static_cast<real>(0.004999999888241291);
  quantized.skin->contact.penaltyThresholdDefault = static_cast<real>(0.0010000000474974513);
  quantized.skin->contact.preslidingDisplacement = static_cast<real>(9.9999997473787516e-05);
  EXPECT_EQ(ComputePhysicsBotHash(quantized, ExpectOK{}), hBase);

  // Any real non-default float32 value (even 1e-6 away) MUST change the hash.
  BotPrefab edited = base;
  edited.skin->contact.alignmentSmoothingFraction = static_cast<real>(0.100001);
  EXPECT_NE(ComputePhysicsBotHash(edited, ExpectOK{}), hBase);

  // Malformed abstract path must fail cleanly.
  std::vector<std::string> const malformed{R"(joints/"unterminated)"};
  {
    auto const _ = SuppressLogError();
    Error err;
    (void)ComputePhysicsBotHash(base, MakeConstSpan(malformed), err);
    EXPECT_FALSE(err.IsOK());
  }

  // Non-axis-aligned joint limit clamp produces the exact same hash in float32 and double builds.
  BotPrefab slant;
  slant.name = DynamicString{"slant_clamp"};
  BotLinkPrefab baseLink;
  baseLink.name = DynamicString{"base"};
  baseLink.parentLink = -1;
  baseLink.mass = 1_r;
  BotLinkPrefab armLink;
  armLink.name = DynamicString{"arm"};
  armLink.parentLink = 0;
  armLink.mass = 1_r;
  slant.links = {baseLink, armLink};
  BotJointPrefab slantWj;
  slantWj.name = DynamicString{"world"};
  slantWj.type = ArticulatedJointType::Hard;
  BotJointPrefab j1;
  j1.name = DynamicString{"j1"};
  j1.type = ArticulatedJointType::Revolute;
  j1.axis = {0.6_r, 0.8_r, 0_r};
  j1.minLimit = Real3{0.006_r, 0.008_r, 0_r};
  j1.maxLimit = Real3{0.6_r, 0.8_r, 0_r};
  slant.joints = {slantWj, j1};
  slant.defaultPose = {0_r};
  RebuildBotData(slant, ExpectOK{});
  RebuildBotData(slant, ExpectOK{}); // Idempotent across repeated rebuilds.
  EXPECT_EQ(
      std::string(ComputePhysicsBotHash(slant, ExpectOK{}).c_str()), "xxh3_64:f9ba2894048cc154");

  // Near-zero cancellation on non-axis-aligned clamp must remain stable across SortBotPrefab +
  // repeated RebuildBotData and identical across float32 and double builds, while direct pose edits
  // and distinct unclamped float32 poses above minLimit produce distinct hashes.
  BotPrefab cancel = slant;
  cancel.joints[1].minLimit = Real3{0.8_r, -0.5999999_r, 0_r};
  cancel.defaultPose = {0_r};
  RebuildBotData(cancel, ExpectOK{});
  std::string const cancelHash1(ComputePhysicsBotHash(cancel, ExpectOK{}).c_str());
  SortBotPrefab(cancel, ExpectOK{});
  RebuildBotData(cancel, ExpectOK{});
  std::string const cancelHash2(ComputePhysicsBotHash(cancel, ExpectOK{}).c_str());
  EXPECT_EQ(cancelHash1, cancelHash2);
  BotPrefab directEdit = cancel;
  directEdit.defaultPose[0] = 0.5_r;
  EXPECT_NE(std::string(ComputePhysicsBotHash(directEdit, ExpectOK{}).c_str()), cancelHash1);

  // Relaxing minLimit after an earlier clamp keeps the effective pose at the old clamp value and
  // must hash identically to a fresh bot authored at that effective pose (never the stale pre-clamp
  // value).
  BotPrefab relaxed = slant;
  relaxed.joints[1].axis = Real3{0_r, 0_r, 1_r};
  relaxed.joints[1].minLimit = Real3{0_r, 0_r, 1_r};
  relaxed.joints[1].maxLimit = Real3{0_r, 0_r, 2_r};
  relaxed.defaultPose = {0_r};
  RebuildBotData(relaxed, ExpectOK{});
  ASSERT_EQ(relaxed.defaultPose[0], 1_r);
  relaxed.joints[1].minLimit = Real3{0_r, 0_r, -2_r};
  RebuildBotData(relaxed, ExpectOK{});
  ASSERT_EQ(relaxed.defaultPose[0], 1_r);
  BotPrefab fresh1 = relaxed;
  fresh1._preClampDefaultPose.clear();
  fresh1._postClampDefaultPose.clear();
  fresh1.defaultPose = {1_r};
  RebuildBotData(fresh1, ExpectOK{});
  BotPrefab fresh0 = fresh1;
  fresh0.defaultPose = {0_r};
  RebuildBotData(fresh0, ExpectOK{});
  std::string const relaxedHash(ComputePhysicsBotHash(relaxed, ExpectOK{}).c_str());
  EXPECT_EQ(relaxedHash, std::string(ComputePhysicsBotHash(fresh1, ExpectOK{}).c_str()));
  EXPECT_NE(relaxedHash, std::string(ComputePhysicsBotHash(fresh0, ExpectOK{}).c_str()));

  auto hashForPose = [&](float q) {
    BotPrefab p = slant;
    p.defaultPose = {static_cast<real>(q)};
    RebuildBotData(p, ExpectOK{});
    return std::string(ComputePhysicsBotHash(p, ExpectOK{}).c_str());
  };
  std::string const h1 = hashForPose(0.010000000707805157f);
  std::string const h2 = hashForPose(0.010000001639127731f);
  std::string const h3 = hashForPose(0.010000002570450306f);
  EXPECT_NE(h1, h2);
  EXPECT_NE(h2, h3);
  EXPECT_NE(h1, h3);
}

TEST(BotSchemaTest, ComputePhysicsBotHashStripsAbstractFilePathBeforeDiskRead) {
  BotPrefab bot;
  bot.name = DynamicString{"abs_fp"};
  BotLinkPrefab root;
  root.name = DynamicString{"base"};
  BotSensorPrefab sensor;
  sensor.name = DynamicString{"s0"};
  sensor.type = DynamicString{"SENSOR_CAMERA"};
  sensor.params = DynamicString{"/nonexistent/placeholder_sensor_params.json"};
  root.sensors.push_back(sensor);
  bot.links.push_back(root);
  BotJointPrefab wj;
  wj.name = DynamicString{"world"};
  bot.joints.push_back(wj);
  bot.abstract.push_back(DynamicString{"links/base/sensors/s0/params"});

  DynamicString const hUnfitted = ComputePhysicsBotHash(bot, ExpectOK{});
  EXPECT_TRUE(std::string_view(hUnfitted.c_str(), hUnfitted.size()).starts_with("xxh3_64:"));

  // Different placeholder value at the stripped abstract FilePath hashes identically.
  BotPrefab other = bot;
  other.links[0].sensors[0].params = DynamicString{"/other/missing_file.json"};
  EXPECT_EQ(ComputePhysicsBotHash(other, ExpectOK{}), hUnfitted);
}
