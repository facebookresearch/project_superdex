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

#include <gtest/gtest.h>
#include <mochi_core/test/mochi_test_helpers.h>
#include <superdex_recorder/episode_reader.h>
#include <superdex_recorder/recorder.h>
#include <superdex_recorder/series.h>
#include <superdex_robotics/utils/bot_utils.h>
#include "simulation/ik_recording_player.h"

#include <rerun.hpp>

#include <array>
#include <atomic>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

using namespace mochi;
using namespace superdex::robotics;
using namespace superdex::recorder;
using namespace superdex::studio;

namespace {

constexpr char kEntity[] = "data/physics/actors/fixture_hand";
constexpr char kArchetype[] = "superdex.archetypes.PhysicsActor";
constexpr char kPositions[] = "superdex.physics.joint_positions";
constexpr char kTranslation[] = "superdex.physics.root_translation_xyz";
constexpr char kRotation[] = "superdex.physics.root_quaternion_xyzw";
constexpr char kNames[] = "superdex.physics.joint_names";
constexpr char kTypes[] = "superdex.physics.joint_types";
constexpr char kOffsets[] = "superdex.physics.joint_dof_offsets";
constexpr char kTranslations[] = "superdex.physics.joint_translation_dof_counts";
constexpr char kRotations[] = "superdex.physics.joint_rotation_dof_counts";
using Key = std::pair<std::string, std::string>;

BotPrefab Robot(size_t dofs = 2, bool fixedTip = false, bool freeRoot = true) {
  BotPrefab inputBot;
  inputBot.name = "fixture_hand";
  for (size_t i = 0; i < dofs + 1 + static_cast<size_t>(fixedTip); ++i) {
    BotLinkPrefab link;
    link.name = i == 0 ? "root" : "joint" + std::to_string(i);
    link.parentLink = static_cast<int>(i) - 1;
    link.mass = 1_r;
    link.centerOfMass = Real3{};
    link.momentOfInertia = Real6{1_r, 0_r, 0_r, 1_r, 0_r, 1_r};
    inputBot.links.push_back(link);
    BotJointPrefab joint;
    joint.name = link.name;
    joint.type = i == 0 ? (freeRoot ? ArticulatedJointType::Free : ArticulatedJointType::Hard)
        : i > dofs      ? ArticulatedJointType::Hard
                        : ArticulatedJointType::Revolute;
    joint.axis = Real3{0_r, 0_r, 1_r};
    inputBot.joints.push_back(joint);
  }
  RebuildBotData(inputBot, test::ExpectOK{});
  return inputBot;
}

struct Metadata {
  std::map<Key, std::vector<std::string>> texts;
  std::map<Key, std::vector<double>> scalars;
  void Merge(Metadata const& other) {
    texts.insert(other.texts.begin(), other.texts.end());
    scalars.insert(other.scalars.begin(), other.scalars.end());
  }
};

Metadata Meta(
    BotPrefab const& inputBot = Robot(),
    std::string const& path = kEntity,
    std::string runtime = "",
    bool roboticsIdentity = true) {
  Metadata metadata;
  if (runtime.empty()) {
    runtime = std::string{inputBot.name};
  }
  auto const id = path.substr(std::string{"data/physics/actors/"}.size());
  metadata.texts[{path, "superdex.physics.actor_id"}] = {id};
  metadata.texts[{path, "superdex.physics.runtime_name"}] = {runtime};
  metadata.texts[{path, "superdex.physics.actor_type"}] = {"articulated"};
  metadata.scalars[{path, "superdex.physics.is_static"}] = {0};
  std::string const layout = path + "/joint_layout";
  size_t cursor = 0;
  for (auto const& joint : inputBot.joints) {
    size_t trans = 0;
    size_t rot = 0;
    std::string type;
    switch (joint.type) {
      case ArticulatedJointType::Free:
        type = "free";
        trans = 3;
        rot = 3;
        break;
      case ArticulatedJointType::Spherical:
        type = "spherical";
        rot = 3;
        break;
      case ArticulatedJointType::Prismatic:
        type = "prismatic";
        trans = 1;
        break;
      case ArticulatedJointType::Revolute:
        type = "revolute";
        rot = 1;
        break;
      default:
        type = "hard";
        break;
    }
    metadata.texts[{layout, kNames}].emplace_back(joint.name);
    metadata.texts[{layout, kTypes}].push_back(type);
    metadata.scalars[{layout, kOffsets}].push_back(static_cast<double>(cursor));
    metadata.scalars[{layout, kTranslations}].push_back(static_cast<double>(trans));
    metadata.scalars[{layout, kRotations}].push_back(static_cast<double>(rot));
    cursor += trans + rot;
  }
  metadata.scalars[{path, "superdex.physics.num_dofs"}] = {static_cast<double>(cursor)};
  if (roboticsIdentity) {
    auto const robotPath = "data/robotics/robots/" + id;
    metadata.texts[{robotPath, "superdex.robotics.robot_id"}] = {runtime};
    metadata.texts[{robotPath, "superdex.robotics.robot_prefab_name"}] = {
        std::string{inputBot.name}};
    metadata.scalars[{robotPath, "superdex.robotics.num_dofs"}] = {static_cast<double>(cursor)};
  }
  return metadata;
}

struct Snapshot {
  int64_t time;
  int64_t frame;
  std::vector<double> positions;
  std::vector<double> translation;
  std::vector<double> rotation;
};

Snapshot Sample(int64_t time, int64_t frame, double q = 0, size_t dofs = 2, bool freeRoot = true) {
  size_t const root = freeRoot ? 6 : 0;
  Snapshot row{time, frame, std::vector<double>(dofs + root, 0), {q / 10, 2, 3}, {0, 0, 0, 1}};
  row.positions[root] = q;
  return row;
}

std::vector<Snapshot> Samples() {
  return {Sample(10, 10, 10), Sample(20, 20, 20), Sample(30, 30, 30)};
}

struct Row {
  int64_t time;
  int64_t frame;
  std::vector<double> values;
};

using Columns = std::map<Key, std::vector<Row>>;

Columns State(std::vector<Snapshot> const& samples = Samples(), std::string const& path = kEntity) {
  Columns columns;
  for (auto const& sample : samples) {
    columns[{path, kPositions}].push_back({sample.time, sample.frame, sample.positions});
    columns[{path, kTranslation}].push_back({sample.time, sample.frame, sample.translation});
    columns[{path, kRotation}].push_back({sample.time, sample.frame, sample.rotation});
  }
  return columns;
}

template <typename Component>
rerun::ComponentBatch Batch(std::vector<Component> const& values, std::string const& component) {
  return rerun::ComponentBatch::from_loggable(
             rerun::Collection<Component>::borrow(values),
             rerun::ComponentDescriptor{
                 kArchetype, component, rerun::Loggable<Component>::ComponentType})
      .value;
}

struct RawOptions {
  bool frameTimeline = true;
  bool simTimeline = true;
  bool staticState = false;
  std::string schema = "1.1";
  std::string space = "FLU";
  double units = 1;
};

class Fixture {
 public:
  Fixture() {
    static std::atomic_uint64_t serial = 0;
    directory = std::filesystem::temp_directory_path() /
        ("superdex_studio_rrd_" +
         std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + "_" +
         std::to_string(serial++));
    std::filesystem::create_directories(directory);
  }
  ~Fixture() {
    std::error_code error;
    std::filesystem::remove_all(directory, error);
  }

  void Write(std::vector<Snapshot> const& samples = Samples(), Metadata const& metadata = Meta()) {
    Recorder recorder{{.outputDirectory = directory}};
    Error error;
    auto episode = recorder.BeginEpisode({}, error);
    ASSERT_TRUE(error.IsOK()) << error.ToString();
    ASSERT_NE(episode, nullptr);
    for (auto const& [key, values] : metadata.texts) {
      episode->WriteConstantTexts(key.first, {kArchetype, key.second}, values, error);
    }
    for (auto const& [key, values] : metadata.scalars) {
      episode->WriteConstantScalars(key.first, {kArchetype, key.second}, values, error);
    }
    auto* series = episode->CreateScalarSeries(
        kEntity,
        {{kArchetype, kPositions}, {kArchetype, kTranslation}, {kArchetype, kRotation}},
        error);
    ASSERT_TRUE(error.IsOK()) << error.ToString();
    for (auto const& row : samples) {
      std::vector<real> q{row.positions.begin(), row.positions.end()};
      std::vector<real> xyz{row.translation.begin(), row.translation.end()};
      std::vector<real> xyzw{row.rotation.begin(), row.rotation.end()};
      std::array<Span<real const>, 3> fields{
          MakeConstSpan(q), MakeConstSpan(xyz), MakeConstSpan(xyzw)};
      series->Append(
          {static_cast<uint64_t>(row.frame), static_cast<double>(row.time) / 1e9}, fields, error);
      ASSERT_TRUE(error.IsOK()) << error.ToString();
    }
    episode->CommitSync(error);
    ASSERT_TRUE(error.IsOK()) << error.ToString();
    path = episode->GetOutputPath();
  }

  void WriteRaw(
      Columns const& columns = State(),
      Metadata const& metadata = Meta(),
      RawOptions const& options = {}) {
    path = directory / "raw.rrd";
    rerun::RecordingStream const stream{"superdex_studio_native_physics_test"};
    ASSERT_TRUE(stream.save(path.string()).is_ok());
    stream.log_static(
        "episode",
        Batch(
            std::vector<rerun::components::Text>{"superdex.episode"},
            "superdex.episode.schema_name"),
        Batch(
            std::vector<rerun::components::Text>{options.schema},
            "superdex.episode.schema_version"),
        Batch(
            std::vector<rerun::components::Text>{options.space},
            "superdex.episode.coordinate_space"),
        Batch(
            std::vector<rerun::components::Scalar>{options.units},
            "superdex.episode.units_per_meter"));
    for (auto const& [key, values] : metadata.texts) {
      stream.log_static(
          key.first,
          Batch(std::vector<rerun::components::Text>{values.begin(), values.end()}, key.second));
    }
    for (auto const& [key, values] : metadata.scalars) {
      stream.log_static(
          key.first,
          Batch(std::vector<rerun::components::Scalar>{values.begin(), values.end()}, key.second));
    }
    for (auto column = columns.rbegin(); column != columns.rend(); ++column) {
      auto const& [key, rows] = *column;
      for (auto row = rows.rbegin(); row != rows.rend(); ++row) {
        std::vector<rerun::components::Scalar> values{row->values.begin(), row->values.end()};
        if (options.staticState) {
          stream.log_static(key.first, Batch(values, key.second));
          continue;
        }
        auto data = rerun::ComponentColumn::from_loggable_with_lengths(
            rerun::Collection<rerun::components::Scalar>::borrow(values),
            std::vector<uint32_t>{static_cast<uint32_t>(values.size())},
            rerun::ComponentDescriptor{
                kArchetype, key.second, rerun::Loggable<rerun::components::Scalar>::ComponentType});
        ASSERT_TRUE(data.is_ok());
        std::vector<rerun::TimeColumn> times{rerun::TimeColumn::from_nanos_since_epoch(
            "log_time", std::vector<int64_t>{1'700'000'000'000'000'000LL - row->time})};
        if (options.frameTimeline) {
          times.push_back(
              rerun::TimeColumn::from_sequence("frame", std::vector<int64_t>{row->frame}));
        }
        if (options.simTimeline) {
          times.push_back(
              rerun::TimeColumn::from_duration_nanoseconds(
                  "sim_time", std::vector<int64_t>{row->time}));
        }
        ASSERT_TRUE(stream
                        .try_send_columns(
                            key.first, times, rerun::Collection<rerun::ComponentColumn>{data.value})
                        .is_ok());
      }
    }
    ASSERT_TRUE(stream.flush_blocking().is_ok());
  }

  std::shared_ptr<IKRecordingClip const> Load(
      BotPrefab const& inputBot = Robot(),
      std::atomic_bool const* cancelled = nullptr) {
    return IKRecordingClip::Load(path.string(), inputBot, diagnostic, cancelled);
  }

  std::shared_ptr<IKRecordingClip const> Good(BotPrefab const& inputBot = Robot()) {
    auto clip = Load(inputBot);
    EXPECT_NE(clip, nullptr) << diagnostic;
    return clip;
  }

  void Reject(BotPrefab const& inputBot = Robot()) {
    EXPECT_EQ(Load(inputBot), nullptr);
    EXPECT_FALSE(diagnostic.empty());
  }

  std::filesystem::path directory;
  std::filesystem::path path;
  std::string diagnostic;
};

TEST(IKRecordingClipTest, FreeRootMotionAndMixedJointTypesReadBack) {
  auto inputBot = Robot(3, true);
  inputBot.joints[1].type = ArticulatedJointType::Spherical;
  inputBot.joints[2].type = ArticulatedJointType::Prismatic;
  RebuildBotData(inputBot, test::ExpectOK{});
  ASSERT_EQ(inputBot._numDofs, 5);

  auto first = Sample(0, 0, 0.1, 5);
  auto last = Sample(10, 1, 0.2, 5);
  first.translation = last.translation = {2, 3, 4};
  first.positions = {0, 0, 0, 0, 0, 0, 0.1, 0.2, 0.3, 0.4, 0.5};
  last.positions = {0.3, 0.4, 0, 0, 0, 0.7, 0.2, 0.3, 0.4, 0.5, 0.6};
  Fixture file;
  file.Write({first, last}, Meta(inputBot));

  auto clip = file.Good(inputBot);
  ASSERT_NE(clip, nullptr);
  EXPECT_EQ(
      clip->SampleAt(0)->inputBotConfiguration,
      (DynamicArray<real>{0.1_r, 0.2_r, 0.3_r, 0.4_r, 0.5_r}));
  EXPECT_TRUE(clip->SampleAt(0)->hasPose);
  EXPECT_TRUE(clip->SampleAt(0)->tracked);

  auto const expectedRoot = TransformRT{Real3{2_r, 3_r, 4_r}} *
      TransformRT{Quaternion::RotationZ(0.7_r), Real3{0.3_r, 0.4_r, 0_r}};
  EXPECT_TRUE(
      NearEqual(clip->SampleAt(10)->recordedWorldFrameFromInputBaseFrame, expectedRoot, 1e-4_r));
  EXPECT_TRUE(NearEqual(
      clip->InputBotRoot(*clip->SampleAt(10), {}, false),
      TransformRT{Quaternion::RotationZ(0.7_r), Real3{0.3_r, 0.4_r, 0_r}},
      1e-4_r));
  EXPECT_TRUE(NearEqual(clip->InputBotRoot(*clip->SampleAt(10), {}, true), TransformRT{}, 1e-4_r));
}

TEST(IKRecordingClipTest, HardRootAndReorderedJointLayoutMapping) {
  auto hardBot = Robot(2, false, false);
  Fixture hardFile;
  hardFile.Write({Sample(0, 0, 0.1, 2, false)}, Meta(hardBot));
  auto hardClip = hardFile.Good(hardBot);
  ASSERT_NE(hardClip, nullptr);
  EXPECT_FLOAT_EQ(hardClip->SampleAt(0)->inputBotConfiguration[0], 0.1_r);
  EXPECT_TRUE(NearEqual(
      hardClip->SampleAt(0)->recordedWorldFrameFromInputBaseFrame,
      TransformRT{Real3{0.01_r, 2_r, 3_r}},
      1e-4_r));

  // Root's six DoFs appear after non-root joints; joint_layout offsets drive mapping.
  auto metadata = Meta();
  metadata.scalars[{std::string{kEntity} + "/joint_layout", kOffsets}] = {2, 1, 0};
  auto row = Sample(0, 0);
  row.positions = {0.8, 0.2, 0.3, 0.4, 0.5, 0, 0, 0.7};
  Fixture reordered;
  reordered.WriteRaw(State({row}), metadata);
  auto clip = reordered.Good();
  ASSERT_NE(clip, nullptr);
  EXPECT_FLOAT_EQ(clip->SampleAt(0)->inputBotConfiguration[0], 0.2_r);
  EXPECT_FLOAT_EQ(clip->SampleAt(0)->inputBotConfiguration[1], 0.8_r);
  EXPECT_TRUE(NearEqual(
      clip->SampleAt(0)->recordedWorldFrameFromInputBaseFrame,
      TransformRT{Real3{0_r, 2_r, 3_r}} *
          TransformRT{Quaternion::RotationZ(0.7_r), Real3{0.3_r, 0.4_r, 0.5_r}},
      1e-4_r));
}

TEST(IKRecordingClipTest, ActorIdentityMatchesPrefabOrExactPhysicsNameAndRejectsAmbiguity) {
  auto left = Robot();
  auto right = Robot();
  left.name = "left_model";
  right.name = "right_model";
  std::string const leftPath = "data/physics/actors/scene.spawn.42";
  std::string const rightPath = "data/physics/actors/scene.spawn.7";
  auto metadata = Meta(left, leftPath, "runtime left alias");
  metadata.Merge(Meta(right, rightPath, "runtime right alias"));
  auto columns = State({Sample(0, 0, 0.1)}, leftPath);
  columns.merge(State({Sample(0, 0, 0.8)}, rightPath));
  Fixture bothHands;
  bothHands.WriteRaw(columns, metadata);
  EXPECT_FLOAT_EQ(bothHands.Good(left)->SampleAt(0)->inputBotConfiguration[0], 0.1_r);
  EXPECT_FLOAT_EQ(bothHands.Good(right)->SampleAt(0)->inputBotConfiguration[0], 0.8_r);
  auto unknown = Robot();
  unknown.name = "unknown_model";
  bothHands.Reject(unknown);

  // Authoritative robotics prefab mismatch does not fall back to actor name.
  auto mismatch = Meta();
  mismatch.texts[{"data/robotics/robots/fixture_hand", "superdex.robotics.robot_prefab_name"}] = {
      "other_hand"};
  Fixture mismatchFile;
  mismatchFile.WriteRaw(State(), mismatch);
  mismatchFile.Reject();

  // Multiple compatible actors are rejected as ambiguous.
  std::string const second = std::string{kEntity} + "_1";
  auto dupMeta = Meta();
  dupMeta.Merge(Meta(Robot(), second, "fixture_hand", false));
  auto dupCols = State();
  dupCols.merge(State(Samples(), second));
  Fixture ambiguous;
  ambiguous.WriteRaw(dupCols, dupMeta);
  ambiguous.Reject();

  // Pure physics identity requires exact runtime or spawn_name, never a substring match.
  std::string const suffixPath = "data/physics/actors/not_fixture_hand_1";
  Fixture suffix;
  suffix.WriteRaw(
      State(Samples(), suffixPath), Meta(Robot(), suffixPath, "not_fixture_hand_1", false));
  suffix.Reject();
  auto spawnMeta = Meta(Robot(), suffixPath, "different_runtime", false);
  spawnMeta.texts[{suffixPath, "superdex.physics.spawn_name"}] = {"fixture_hand"};
  Fixture spawn;
  spawn.WriteRaw(State(Samples(), suffixPath), spawnMeta);
  ASSERT_NE(spawn.Good(), nullptr);
}

TEST(IKRecordingClipTest, ExactInt64TimelinesEqualTimeAnchoringAndSingleSample) {
  constexpr int64_t first = 9'007'199'254'740'993LL;
  constexpr int64_t maxI64 = std::numeric_limits<int64_t>::max();
  Fixture exact;
  exact.WriteRaw(State(
      {Sample(first, maxI64 - 2, 10),
       Sample(first + 1, maxI64 - 1, 20),
       Sample(maxI64, maxI64, 30)}));
  auto exactClip = exact.Good();
  ASSERT_NE(exactClip, nullptr);
  EXPECT_EQ(exactClip->GetFirstTime(), first);
  EXPECT_EQ(exactClip->GetLastTime(), maxI64);
  EXPECT_EQ(exactClip->SampleAt(first + 1)->frame, static_cast<uint64_t>(maxI64 - 1));

  // Equal sim_time chooses latest complete frame and anchors playback root without accumulation.
  Fixture equalTime;
  equalTime.WriteRaw(State({Sample(10, 1, 10), Sample(10, 2, 20), Sample(20, 3, 30)}));
  auto clip = equalTime.Good();
  ASSERT_NE(clip, nullptr);
  EXPECT_EQ(clip->SampleAt(9), nullptr);
  EXPECT_EQ(clip->SampleAt(10)->inputBotConfiguration[0], 20_r);
  EXPECT_EQ(clip->SampleAt(99)->inputBotConfiguration[0], 30_r);
  EXPECT_EQ(clip->GetTimes(), (std::vector<int64_t>{10, 20}));
  TransformRT const anchor{Quaternion::RotationZ(0.3_r), Real3{5_r, 6_r, 7_r}};
  EXPECT_TRUE(NearEqual(clip->InputBotRoot(*clip->SampleAt(10), anchor, false), anchor, 1e-4_r));
  EXPECT_TRUE(NearEqual(
      clip->InputBotRoot(*clip->SampleAt(20), anchor, false),
      anchor * TransformRT{Real3{1_r, 0_r, 0_r}},
      1e-4_r));
  EXPECT_TRUE(NearEqual(clip->InputBotRoot(*clip->SampleAt(20), anchor, true), anchor, 1e-4_r));

  Fixture empty;
  empty.Write({});
  empty.Reject();
  Fixture single;
  single.Write({Sample(0, 0)});
  ASSERT_NE(single.Good(), nullptr);
  EXPECT_EQ(single.Good()->GetDurationSeconds(), 0);
}

TEST(IKRecordingClipTest, RejectsMisalignedNonmonotonicAndMissingTimelines) {
  auto missingField = State();
  missingField.erase({kEntity, kRotation});
  Fixture f1;
  f1.WriteRaw(missingField);
  f1.Reject();

  auto mismatchedFrame = State();
  mismatchedFrame[{kEntity, kTranslation}][1].frame += 1;
  Fixture f2;
  f2.WriteRaw(mismatchedFrame);
  f2.Reject();

  for (auto const& samples :
       {std::vector<Snapshot>{Sample(0, 0), Sample(1, 0)},
        std::vector<Snapshot>{Sample(10, 0), Sample(9, 1)},
        std::vector<Snapshot>{Sample(-1, 0)}}) {
    Fixture f;
    f.WriteRaw(State(samples));
    f.Reject();
  }

  Fixture noSim;
  noSim.WriteRaw(State(), Meta(), {.frameTimeline = true, .simTimeline = false});
  noSim.Reject();
}

TEST(IKRecordingClipTest, RejectsCorruptWidthsNonfiniteValuesAndNonUnitQuaternion) {
  auto badWidth = State();
  badWidth[{kEntity, kPositions}][1].values.resize(1);
  Fixture fWidth;
  fWidth.WriteRaw(badWidth);
  fWidth.Reject();

  auto badFloat = State();
  badFloat[{kEntity, kTranslation}][1].values[0] = std::numeric_limits<double>::quiet_NaN();
  Fixture fFloat;
  fFloat.WriteRaw(badFloat);
  fFloat.Reject();

  auto badQuat = Samples();
  badQuat[1].rotation[3] = 2.0;
  Fixture fQuat;
  fQuat.Write(badQuat);
  fQuat.Reject();

  // Negative-hemisphere unit quaternion is valid.
  auto negQuat = Sample(0, 0);
  negQuat.rotation[3] = -1;
  Fixture fNeg;
  fNeg.Write({negQuat});
  ASSERT_NE(fNeg.Good(), nullptr);
}

TEST(IKRecordingClipTest, RejectsInvalidMetadataLayoutStaticStateAndEpisodeSchema) {
  std::string const layout = std::string{kEntity} + "/joint_layout";

  // Missing required metadata or mistyped column.
  auto missingOffsets = Meta();
  missingOffsets.scalars.erase({layout, kOffsets});
  Fixture fMissing;
  fMissing.WriteRaw(State(), missingOffsets);
  fMissing.Reject();

  auto badOffsetPartition = Meta();
  badOffsetPartition.scalars[{layout, kOffsets}] = {0, 6, 6};
  Fixture fPartition;
  fPartition.WriteRaw(State(), badOffsetPartition);
  fPartition.Reject();

  auto wrongType = Meta();
  wrongType.texts[{layout, kTypes}][1] = "prismatic";
  Fixture fType;
  fType.WriteRaw(State(), wrongType);
  fType.Reject();

  // Static state and temporal metadata are rejected.
  Fixture fStatic;
  fStatic.WriteRaw(State(), Meta(), {.staticState = true});
  fStatic.Reject();
  auto temporalCols = State();
  temporalCols[{layout, kOffsets}] = {{0, 0, {0, 6, 7}}};
  Fixture fTemporal;
  fTemporal.WriteRaw(temporalCols, Meta());
  fTemporal.Reject();

  // Episode schema major version, coordinate space, and units_per_meter are strict.
  Fixture minorOk;
  minorOk.WriteRaw(State(), Meta(), {.schema = "1.7"});
  ASSERT_NE(minorOk.Good(), nullptr);
  Fixture badSchema;
  badSchema.WriteRaw(State(), Meta(), {.schema = "2.0"});
  badSchema.Reject();
  Fixture badSpace;
  badSpace.WriteRaw(State(), Meta(), {.space = "FRU"});
  badSpace.Reject();
  Fixture badUnits;
  badUnits.WriteRaw(State(), Meta(), {.units = 100.0});
  badUnits.Reject();
}

TEST(IKRecordingClipTest, RejectsInvalidInputBotAndSizeCaps) {
  Fixture file;
  file.Write();
  auto badDofs = Robot();
  badDofs._numDofs = 3;
  file.Reject(badDofs);
  auto badRoot = Robot();
  badRoot.joints[0].type = ArticulatedJointType::Spherical;
  file.Reject(badRoot);

  // Sparse 1 GiB file triggers pre-open size cap.
  Fixture huge;
  huge.path = huge.directory / "too_large.rrd";
  {
    std::ofstream stream{huge.path, std::ios::binary};
    stream.seekp(1024ULL * 1024 * 1024);
    stream.put('x');
  }
  huge.Reject();

  auto hugeDofs = Meta();
  hugeDofs.scalars[{kEntity, "superdex.physics.num_dofs"}] = {4097};
  Fixture layoutCap;
  layoutCap.WriteRaw(State(), hugeDofs);
  layoutCap.Reject();
}

TEST(IKRecordingClipTest, CancellationAndFailedReplacementPreserveExistingClip) {
  Fixture file;
  file.Write();
  auto current = file.Good();
  ASSERT_NE(current, nullptr);
  auto const before = current->SampleAt(20)->inputBotConfiguration;

  std::atomic_bool cancelled{true};
  EXPECT_EQ(file.Load(Robot(), &cancelled), nullptr);
  file.path = file.directory / "missing.rrd";
  file.Reject();
  file.path = file.directory / "legacy.mcap";
  file.Reject();
  file.path = file.directory / "truncated.rrd";
  {
    std::ofstream stream{file.path, std::ios::binary};
    stream << "not an RRD";
  }
  file.Reject();
  EXPECT_EQ(current->SampleAt(20)->inputBotConfiguration, before);
}

using Clock = IKRecordingClock::Clock;
Clock::time_point Now(int64_t ns) {
  return Clock::time_point{std::chrono::nanoseconds{ns}};
}

TEST(IKRecordingClockTest, PlayWrapPauseStepAndStop) {
  IKRecordingClock clock;
  clock.Configure(100, 1100, {100, 300, 1100});
  clock.Play(Now(0));
  EXPECT_EQ(clock.Tick(Now(37)), 137);
  EXPECT_EQ(clock.Tick(Now(2300)), 400);

  // Pause excludes idle wall time.
  clock.Pause(Now(2300));
  EXPECT_EQ(clock.Tick(Now(10000)), 400);
  clock.Play(Now(10000));
  EXPECT_EQ(clock.Tick(Now(10100)), 500);

  // Step walks sorted unique times and Stop restores the origin.
  clock.Configure(10, 50, {50, 10, 20, 20, 40});
  clock.Step(Now(0));
  EXPECT_EQ(clock.GetCursor(), 20);
  clock.Step(Now(0));
  EXPECT_EQ(clock.GetCursor(), 40);
  clock.Step(Now(0));
  EXPECT_EQ(clock.GetCursor(), 50);
  clock.Step(Now(0));
  EXPECT_EQ(clock.GetCursor(), 10);
  clock.Play(Now(0));
  clock.Tick(Now(8));
  clock.Stop();
  EXPECT_EQ(clock.GetCursor(), 10);
  EXPECT_FALSE(clock.IsPlaying());
}

TEST(IKRecordingClockTest, SpeedChangesApplyToFuturePlaybackNotSingleSteps) {
  IKRecordingClock clock;
  clock.Configure(100, 1100, {100, 300, 700, 1100});
  clock.Play(Now(0));
  clock.SetPlaybackSpeed(0.25, Now(200));
  EXPECT_EQ(clock.GetCursor(), 300);
  EXPECT_EQ(clock.Tick(Now(600)), 400);
  clock.Pause(Now(600));
  clock.SetPlaybackSpeed(4.0, Now(900));
  clock.Step(Now(1000));
  EXPECT_EQ(clock.GetCursor(), 700);
  clock.Play(Now(1000));
  EXPECT_EQ(clock.Tick(Now(1200)), 500);
}

TEST(IKRecordingClockTest, ZeroDurationHoldsAndNegativeOriginWraps) {
  IKRecordingClock clock;
  clock.Configure(-10, -10, {-10});
  clock.Play(Now(0));
  EXPECT_EQ(clock.Tick(Now(100)), -10);
  clock.Step(Now(100));
  EXPECT_EQ(clock.GetCursor(), -10);

  clock.Configure(-100, 100, {-100, 0, 100});
  clock.Play(Now(0));
  EXPECT_EQ(clock.Tick(Now(150)), 50);
  EXPECT_EQ(clock.Tick(Now(200)), -100);
}

} // namespace
