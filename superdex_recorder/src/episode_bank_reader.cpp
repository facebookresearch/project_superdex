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

// What needs the episode reader: packing frame banks from recordings, binding a recording to a
// scene, and restoring a recording directly. The rest of the restorer and the bank file format are
// in episode_restorer.cpp and frame_bank.cpp, which need no recording reader.

#include <superdex_recorder/episode_reader.h>
#include <superdex_recorder/episode_restorer.h>
#include <superdex_recorder/frame_bank.h>

#include "actor_binding.h"

#include "formatted_error.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace superdex::recorder {
namespace {

constexpr std::string_view kRobotId = "superdex.robotics.robot_id";
constexpr std::string_view kControllerId = "superdex.robotics.controller_id";
constexpr std::string_view kRoboticsPrefix = "superdex.robotics.";

// A static actor must be this close to its recorded pose, in quaternion and translation [m].
constexpr double kStaticPoseTolerance = 1e-5;

using Values = mochi::DynamicArray<mochi::real>;

/* Reads a static component's single value on each entity that has it. */
template <typename Value>
std::map<std::string, Value>
ReadStaticValues(EpisodeReader const& recording, std::string_view component, mochi::Error& error) {
  std::map<std::string, Value> values;
  for (auto const& stored : recording.GetComponents()) {
    if (!stored.isStatic || stored.component != component) {
      continue;
    }
    std::vector<Value> read;
    if constexpr (std::is_same_v<Value, std::string>) {
      read = recording.ReadStaticTexts(stored.entityPath, component, error);
    } else {
      read = recording.ReadStaticScalars(stored.entityPath, component, error);
    }
    MOCHI_ERROR_RETURN(error, {});
    if (read.size() != 1) {
      SUPERDEX_ERROR_SET(
          error,
          "Expected one value of '%.*s' on '%s', but found %zu.",
          static_cast<int>(component.size()),
          component.data(),
          stored.entityPath.c_str(),
          read.size());
      return {};
    }
    values.emplace(stored.entityPath, std::move(read.front()));
  }
  return values;
}

template <typename A, typename B>
bool HaveSameKeys(std::map<std::string, A> const& a, std::map<std::string, B> const& b) {
  return std::ranges::equal(a, b, [](auto const& x, auto const& y) { return x.first == y.first; });
}

void ValidateUnrecordedActors(
    mochi::Scene& scene,
    std::vector<RecordedActor> const& recorded,
    mochi::Error& error) {
  MOCHI_ERROR_RETURN(error);
  std::string unrecorded;
  // A nested soft actor is recorded whenever its articulated actor is.
  detail::ForEachTopLevelActor(scene, [&](std::string const& name, mochi::Actor const& actor) {
    bool const isRecorded = std::ranges::any_of(
        recorded, [&](RecordedActor const& r) { return r.handle == actor.GetHandle(); });
    if (!actor.IsStatic() && !isRecorded) {
      unrecorded += (unrecorded.empty() ? "'" : ", '") + name + "'";
    }
  });
  if (!unrecorded.empty()) {
    SUPERDEX_ERROR_SET(error, "Scene has unrecorded dynamic actors %s.", unrecorded.c_str());
  }
}

/* Returns the index of the last row at or before each frame, or -1 before the first row. */
std::vector<ptrdiff_t> FindLatestRows(
    std::vector<int64_t> const& rowFrames,
    std::vector<int64_t> const& frames) {
  std::vector<ptrdiff_t> latest;
  latest.reserve(frames.size());
  for (int64_t const frame : frames) {
    latest.push_back(std::ranges::upper_bound(rowFrames, frame) - rowFrames.begin() - 1);
  }
  return latest;
}

void AppendRow(ScalarRows const& rows, ptrdiff_t row, std::vector<mochi::real>& output) {
  auto const values = rows.GetRow(static_cast<size_t>(row));
  std::ranges::transform(values, std::back_inserter(output), [](double value) {
    return static_cast<mochi::real>(value);
  });
}

/* Reads an actor's state at each frame, from its last row at that frame. A static actor's row holds
 * until its next one, and one that never moved has a single row. */
std::vector<mochi::real> ReadStates(
    EpisodeReader const& recording,
    RecordedActor const& actor,
    std::string_view state,
    std::vector<int64_t> const& frames,
    mochi::Error& error) {
  MOCHI_ERROR_RETURN(error, {});
  std::string const component = "superdex.physics." + std::string{state};
  ScalarRows const rows = recording.HasComponent(actor.path, component, false)
      ? recording.ReadScalars(actor.path, component, error)
      : ScalarRows{};
  std::vector<ptrdiff_t> const latest = FindLatestRows(rows.frames, frames);
  size_t const numFrames =
      actor.isStatic && rows.GetNumRows() == 1 ? std::min<size_t>(frames.size(), 1) : frames.size();
  std::vector<mochi::real> values;
  for (size_t i = 0; i < numFrames && error.IsOK(); ++i) {
    if (latest[i] < 0 || (!actor.isStatic && rows.frames[latest[i]] != frames[i])) {
      SUPERDEX_ERROR_SET(
          error,
          "Actor '%s' has no '%.*s' at frame %lld.",
          actor.runtimeName.c_str(),
          static_cast<int>(state.size()),
          state.data(),
          static_cast<long long>(frames[i]));
    } else {
      AppendRow(rows, latest[i], values);
    }
  }
  return values;
}

/* Reads each recorded robot's joint efforts at each frame, by path. Mochi applies an external
 * force until it is replaced, so an effort holds until the next one; before the first, there is
 * none. */
std::map<std::string, std::vector<mochi::real>> ReadEfforts(
    EpisodeReader const& recording,
    std::vector<RecordedActor> const& recorded,
    std::vector<int64_t> const& frames,
    mochi::Error& error) {
  auto const robotIds =
      ReadStaticValues<std::string>(recording, "superdex.robotics.robot_id", error);
  std::map<std::string, std::vector<mochi::real>> efforts;
  for (auto const& stored : recording.GetComponents()) {
    if (stored.isStatic || stored.component != "superdex.robotics.applied_joint_effort") {
      continue;
    }
    MOCHI_ERROR_RETURN(error, {});
    // A robot records its efforts on a child of its own entity.
    auto const robotId = robotIds.find(stored.entityPath.substr(0, stored.entityPath.rfind('/')));
    auto const isRobot = [&](RecordedActor const& actor) {
      return robotId != robotIds.end() && actor.type == mochi::ActorType::Articulated &&
          actor.runtimeName == robotId->second;
    };
    if (std::ranges::count_if(recorded, isRobot) != 1) {
      SUPERDEX_ERROR_SET(error, "'%s' has no unique recorded robot.", stored.entityPath.c_str());
      return {};
    }
    ScalarRows const rows = recording.ReadScalars(stored.entityPath, stored.component, error);
    size_t const width = rows.GetNumRows() == 0 ? 0 : rows.values.size() / rows.GetNumRows();
    for (size_t row = 0; row < rows.GetNumRows() && error.IsOK(); ++row) {
      if (!std::ranges::binary_search(frames, rows.frames[row])) {
        SUPERDEX_ERROR_SET(
            error,
            "'%s' has an effort at unrecorded frame %lld.",
            stored.entityPath.c_str(),
            static_cast<long long>(rows.frames[row]));
      } else if (rows.GetRow(row).size() != width) {
        SUPERDEX_ERROR_SET(
            error,
            "'%s' changes size at frame %lld.",
            stored.entityPath.c_str(),
            static_cast<long long>(rows.frames[row]));
      }
    }
    MOCHI_ERROR_RETURN(error, {});
    std::vector<mochi::real>& held = efforts[std::ranges::find_if(recorded, isRobot)->path];
    for (ptrdiff_t const row : FindLatestRows(rows.frames, frames)) {
      if (row < 0) {
        held.insert(held.end(), width, mochi::real{});
      } else {
        AppendRow(rows, row, held);
      }
    }
  }
  return efforts;
}

void ValidateStaticPose(
    EpisodeReader const& recording,
    RecordedActor const& actor,
    mochi::Actor const& sceneActor,
    int64_t firstFrame,
    mochi::Error& error) {
  auto const rotation = ReadStates(recording, actor, "root_quaternion_xyzw", {firstFrame}, error);
  auto const translation =
      ReadStates(recording, actor, "root_translation_xyz", {firstFrame}, error);
  MOCHI_ERROR_RETURN(error);
  if (rotation.size() != 4 || translation.size() != 3) {
    SUPERDEX_ERROR_SET(
        error, "Static actor '%s' has a malformed recorded pose.", actor.runtimeName.c_str());
    return;
  }
  auto const pose = sceneActor.GetRootTransform();
  auto const square = [](double value) { return value * value; };
  double rotationError = 0.0;
  double flippedRotationError = 0.0;
  double translationError = 0.0;
  for (int i = 0; i < 4; ++i) {
    double const sceneValue = pose.GetRotation().data[i];
    double const recordedValue = rotation[static_cast<size_t>(i)];
    rotationError += square(sceneValue - recordedValue);
    flippedRotationError += square(sceneValue + recordedValue);
  }
  for (size_t i = 0; i < 3; ++i) {
    translationError += square(double{pose.GetTranslation()[i]} - double{translation[i]});
  }
  // q and -q are the same rotation.
  double const poseError =
      std::sqrt(std::max(std::min(rotationError, flippedRotationError), translationError));
  if (poseError > kStaticPoseTolerance) {
    SUPERDEX_ERROR_SET(
        error, "Static actor '%s' differs from its recorded pose.", actor.runtimeName.c_str());
  }
}

/* Reads an actor's state at each frame, as ReadStates does; a static actor's pose only. */
void ReadBankActor(
    EpisodeReader const& recording,
    RecordedActor const& actor,
    std::vector<int64_t> const& frames,
    std::map<std::string, std::vector<mochi::real>>& efforts,
    BankActor& restored,
    mochi::Error& error) {
  auto const read = [&](std::string_view state) {
    return Values(ReadStates(recording, actor, state, frames, error));
  };
  restored.rootRotations = read("root_quaternion_xyzw");
  if (actor.type == mochi::ActorType::Rigid && !actor.isStatic) {
    restored.comTranslations = read("com_translation_xyz");
    restored.linearVelocities = read("linear_velocity_xyz");
    restored.angularVelocities = read("angular_velocity_xyz");
    return;
  }
  restored.rootTranslations = read("root_translation_xyz");
  if (actor.isStatic) {
    return;
  }
  if (actor.type == mochi::ActorType::Soft || actor.type == mochi::ActorType::Rod) {
    restored.displacements = read("displacements");
    // Nested soft actors have none.
    if (recording.HasComponent(actor.path, "superdex.physics.node_velocities", false)) {
      restored.nodeVelocities = read("node_velocities");
    }
    if (actor.type == mochi::ActorType::Rod) {
      restored.elementFrameAxes = read("element_frame_axes");
    }
    return;
  }
  restored.jointPositions = read("joint_positions");
  restored.jointVelocities = read("joint_velocities");
  // Targets are recorded at every frame or at none; ReadStates rejects gaps.
  if (recording.HasComponent(actor.path, "superdex.physics.controller_target_positions", false)) {
    restored.controllerTargets = read("controller_target_positions");
  }
  restored.jointEfforts = Values(efforts[actor.path]);
}

/* Reads each recorded actor's names, type and static flag, sorted by path. */
mochi::DynamicArray<BankActor> ReadActors(EpisodeReader const& recording, mochi::Error& error) {
  auto const runtimeNames =
      ReadStaticValues<std::string>(recording, "superdex.physics.runtime_name", error);
  auto const spawnNames =
      ReadStaticValues<std::string>(recording, "superdex.physics.spawn_name", error);
  auto const actorTypes =
      ReadStaticValues<std::string>(recording, "superdex.physics.actor_type", error);
  auto const staticFlags = ReadStaticValues<double>(recording, "superdex.physics.is_static", error);
  MOCHI_ERROR_IF_NOT(
      HaveSameKeys(runtimeNames, actorTypes) && HaveSameKeys(runtimeNames, staticFlags),
      error,
      "Recorded actor metadata is incomplete.");
  MOCHI_ERROR_RETURN(error, {});
  mochi::DynamicArray<BankActor> actors;
  for (auto const& [path, runtimeName] : runtimeNames) {
    actors.emplace_back();
    BankActor& actor = actors.back();
    actor.path = path;
    actor.runtimeName = runtimeName;
    if (auto const spawnName = spawnNames.find(path); spawnName != spawnNames.end()) {
      actor.spawnName = spawnName->second;
    }
    actor.type = actorTypes.at(path);
    actor.isStatic = staticFlags.at(path) != 0.0;
  }
  return actors;
}

/* The recording's episode properties. */
mochi::DynamicArray<BankProperty> ReadProperties(
    EpisodeReader const& recording,
    mochi::Error& error) {
  auto const keys =
      ReadStaticValues<std::string>(recording, "superdex.episode.property_key", error);
  auto const values =
      ReadStaticValues<std::string>(recording, "superdex.episode.property_value", error);
  MOCHI_ERROR_IF_NOT(
      HaveSameKeys(keys, values), error, "Recorded episode properties are incomplete.");
  MOCHI_ERROR_RETURN(error, {});
  mochi::DynamicArray<BankProperty> properties;
  for (auto const& [path, key] : keys) {
    properties.emplace_back();
    BankProperty& property = properties.back();
    property.key = key;
    property.value = values.at(path);
  }
  return properties;
}

/* The kBankTargetFields entry that a recorded component holds, or empty. */
std::string_view GetTargetField(std::string_view component) {
  if (!component.starts_with(kRoboticsPrefix)) {
    return {};
  }
  std::string_view const field = component.substr(kRoboticsPrefix.size());
  bool const isTarget = std::find(kBankTargetFields.begin(), kBankTargetFields.end(), field) !=
      kBankTargetFields.end();
  return isTarget ? field : std::string_view{};
}

/* Reads each recorded robot controller's kBankTargetFields at each frame, from the last row
 * recorded at or before it; before the first row, NaN. */
mochi::DynamicArray<BankController> ReadControllers(
    EpisodeReader const& recording,
    std::vector<RecordedActor> const& recorded,
    std::vector<int64_t> const& frames,
    mochi::Error& error) {
  auto const robotIds = ReadStaticValues<std::string>(recording, kRobotId, error);
  auto const controllerIds = ReadStaticValues<std::string>(recording, kControllerId, error);
  mochi::DynamicArray<BankController> controllers;
  for (auto const& stored : recording.GetComponents()) {
    std::string_view const field = GetTargetField(stored.component);
    if (stored.isStatic || field.empty()) {
      continue;
    }
    MOCHI_ERROR_RETURN(error, {});
    // A controller records on a child of its own entity, <robot>/controllers/<controller>.
    std::string const controllerPath = stored.entityPath.substr(0, stored.entityPath.rfind('/'));
    auto const controllerId = controllerIds.find(controllerPath);
    auto const robotId =
        robotIds.find(controllerPath.substr(0, controllerPath.rfind("/controllers/")));
    auto const isRobot = [&](RecordedActor const& actor) {
      return robotId != robotIds.end() && actor.type == mochi::ActorType::Articulated &&
          actor.runtimeName == robotId->second;
    };
    if (controllerId == controllerIds.end() ||
        std::count_if(recorded.begin(), recorded.end(), isRobot) != 1) {
      SUPERDEX_ERROR_SET(
          error, "'%s' has no controller of a unique recorded robot.", stored.entityPath.c_str());
      return {};
    }
    ScalarRows const rows = recording.ReadScalars(stored.entityPath, stored.component, error);
    size_t const width = rows.GetNumRows() == 0 ? 0 : rows.values.size() / rows.GetNumRows();
    for (size_t row = 0; row < rows.GetNumRows() && error.IsOK(); ++row) {
      if (rows.GetRow(row).size() != width) {
        SUPERDEX_ERROR_SET(
            error,
            "'%s' changes size at frame %lld.",
            stored.entityPath.c_str(),
            static_cast<long long>(rows.frames[row]));
      }
    }
    MOCHI_ERROR_RETURN(error, {});
    auto const robotActor = static_cast<int32_t>(
        std::find_if(recorded.begin(), recorded.end(), isRobot) - recorded.begin());
    auto* controller =
        std::find_if(controllers.begin(), controllers.end(), [&](BankController const& c) {
          return c.robotActor == robotActor && std::string_view{c.id} == controllerId->second;
        });
    if (controller == controllers.end()) {
      controllers.emplace_back();
      controller = &controllers.back();
      controller->robotActor = robotActor;
      controller->id = controllerId->second;
    }
    std::vector<mochi::real> values;
    values.reserve(width * frames.size());
    for (ptrdiff_t const row : FindLatestRows(rows.frames, frames)) {
      if (row < 0) {
        values.insert(values.end(), width, std::numeric_limits<mochi::real>::quiet_NaN());
      } else {
        AppendRow(rows, row, values);
      }
    }
    controller->targets.emplace_back();
    BankTarget& target = controller->targets.back();
    target.name = field;
    target.width = static_cast<int32_t>(width);
    target.values = Values(values);
  }
  return controllers;
}

std::filesystem::path GetAbsolutePath(std::filesystem::path const& path) {
  std::error_code ignored;
  return std::filesystem::absolute(path, ignored).lexically_normal();
}

/* The deepest directory that holds every recording. */
std::filesystem::path GetCommonDirectory(mochi::Span<std::filesystem::path const> recordings) {
  std::filesystem::path common = GetAbsolutePath(recordings[0]).parent_path();
  for (std::filesystem::path const& recording : recordings) {
    std::filesystem::path const directory = GetAbsolutePath(recording).parent_path();
    std::filesystem::path shared;
    for (auto a = common.begin(), b = directory.begin();
         a != common.end() && b != directory.end() && *a == *b;
         ++a, ++b) {
      shared /= *a;
    }
    common = shared;
  }
  return common;
}

/* A recording's path relative to `directory` in UTF-8 with '/' separators, or its absolute path
 * when it has no relative one, such as on another drive. */
mochi::DynamicString GetSource(
    std::filesystem::path const& recording,
    std::filesystem::path const& directory) {
  std::filesystem::path const path = GetAbsolutePath(recording);
  std::filesystem::path const relative = path.lexically_relative(directory);
  std::u8string const text = (relative.empty() ? path : relative).generic_u8string();
  return {text.begin(), text.end()};
}

} // namespace

std::vector<RecordedActor>
BindRecordedActors(mochi::Scene& scene, EpisodeReader const& recording, mochi::Error& error) {
  return detail::BindActors(scene, ReadActors(recording, error), error);
}

BankEpisode ReadBankEpisode(EpisodeReader const& recording, mochi::Error& error) {
  MOCHI_ERROR_RETURN(error, {});
  BankEpisode episode;
  episode.properties = ReadProperties(recording, error);
  episode.actors = ReadActors(recording, error);
  ScalarRows const frames =
      recording.ReadScalars("data/physics/frames", "superdex.physics.step_dt_sec", error);
  MOCHI_ERROR_IF(
      error.IsOK() && (frames.GetNumRows() == 0 || frames.values.size() != frames.GetNumRows()),
      error,
      "The recording has no valid physics frames.");
  MOCHI_ERROR_RETURN(error, {});
  episode.frames = frames.frames;
  episode.stepDtsSec = frames.values;
  for (int64_t const timeNs : frames.simulationTimesNs) {
    episode.simulationTimesSec.push_back(static_cast<double>(timeNs) / 1e9);
  }
  // ReadStates and ReadEfforts read metadata only, so these actors bind to no scene.
  std::vector<RecordedActor> recorded;
  for (BankActor const& actor : episode.actors) {
    recorded.push_back({
        .path = std::string{actor.path},
        .runtimeName = std::string{actor.runtimeName},
        .handle = {},
        .type = detail::ParseActorType(actor.type).value_or(mochi::ActorType::None),
        .isStatic = actor.isStatic,
    });
  }
  auto efforts = ReadEfforts(recording, recorded, frames.frames, error);
  for (size_t i = 0; i < recorded.size() && error.IsOK(); ++i) {
    ReadBankActor(recording, recorded[i], frames.frames, efforts, episode.actors[i], error);
  }
  episode.controllers = ReadControllers(recording, recorded, frames.frames, error);
  MOCHI_ERROR_RETURN(error, {});
  return episode;
}

std::unique_ptr<EpisodeRestorer>
EpisodeRestorer::Create(mochi::Scene& scene, EpisodeReader const& recording, mochi::Error& error) {
  MOCHI_ERROR_RETURN(error, nullptr);
  auto bank = std::make_shared<FrameBank>();
  bank->episodes.push_back(ReadBankEpisode(recording, error));
  MOCHI_ERROR_RETURN(error, nullptr);
  int64_t const firstFrame = bank->episodes[0].frames[0];
  std::unique_ptr<EpisodeRestorer> restorer = Create(scene, std::move(bank), error);
  MOCHI_ERROR_RETURN(error, nullptr);
  ValidateUnrecordedActors(scene, restorer->GetActors(), error);
  for (RecordedActor const& actor : restorer->GetActors()) {
    if (actor.isStatic) {
      ValidateStaticPose(recording, actor, *scene.GetActor(actor.handle), firstFrame, error);
    }
  }
  MOCHI_ERROR_RETURN(error, nullptr);
  return restorer;
}

FrameBank PackFrameBank(mochi::Span<std::filesystem::path const> recordings, mochi::Error& error) {
  MOCHI_ERROR_RETURN(error, {});
  MOCHI_ERROR_IF(recordings.empty(), error, "No recordings to pack.");
  MOCHI_ERROR_RETURN(error, {});
  std::filesystem::path const directory = GetCommonDirectory(recordings);
  FrameBank bank;
  for (std::filesystem::path const& path : recordings) {
    mochi::Error readError;
    std::unique_ptr<EpisodeReader> const recording = EpisodeReader::Open(path, readError);
    BankEpisode episode =
        recording == nullptr ? BankEpisode{} : ReadBankEpisode(*recording, readError);
    if (!readError.IsOK()) {
      SUPERDEX_ERROR_SET(
          error, "Failed to read '%s': %s", path.string().c_str(), readError.GetDescription());
      return {};
    }
    episode.source = GetSource(path, directory);
    bank.episodes.push_back(std::move(episode));
  }
  return bank;
}

} // namespace superdex::recorder
