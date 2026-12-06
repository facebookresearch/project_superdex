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

#include <superdex_recorder/episode_restorer.h>

#include <superdex_recorder/formatted_error.h>

#include <mochi_core/utils/quaternion_utils.h>
#include <mochi_physics/mochi_physics_experimental.h>

#include <algorithm>
#include <cmath>
#include <iterator>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace superdex::recorder {
namespace {

using mochi::operator""_r;

constexpr std::string_view kRobotId = "superdex.robotics.robot_id";
constexpr std::string_view kControllerId = "superdex.robotics.controller_id";
constexpr std::string_view kRoboticsPrefix = "superdex.robotics.";

// A static actor must be this close to its recorded pose, in quaternion and translation [m].
constexpr double kStaticPoseTolerance = 1e-5;

using Values = mochi::DynamicArray<mochi::real>;

mochi::Real3 GetXyz(Values const& values, size_t frameIndex) {
  size_t const offset = 3 * frameIndex;
  return {values[offset], values[offset + 1], values[offset + 2]};
}

mochi::Quaternion GetXyzw(Values const& values, size_t frameIndex) {
  size_t const offset = 4 * frameIndex;
  return mochi::Quaternion{
      values[offset], values[offset + 1], values[offset + 2], values[offset + 3]};
}

mochi::Span<mochi::real const>
GetFrameValues(Values const& values, size_t frameIndex, size_t width) {
  return {values.data() + frameIndex * width, width};
}

mochi::TransformRT GetWorldFromCom(BankActor const& actor, size_t frameIndex) {
  return mochi::TransformRT{
      GetXyzw(actor.rootRotations, frameIndex), GetXyz(actor.comTranslations, frameIndex)};
}

mochi::TransformRT GetWorldFromRoot(BankActor const& actor, size_t frameIndex) {
  return mochi::TransformRT{
      GetXyzw(actor.rootRotations, frameIndex), GetXyz(actor.rootTranslations, frameIndex)};
}

bool HasFrames(Values const& values, size_t width, size_t numFrames) {
  return values.size() == width * numFrames;
}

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

std::optional<mochi::ActorType> ParseActorType(std::string_view name) {
  if (name == "rigid") {
    return mochi::ActorType::Rigid;
  }
  if (name == "articulated") {
    return mochi::ActorType::Articulated;
  }
  if (name == "soft") {
    return mochi::ActorType::Soft;
  }
  if (name == "rod") {
    return mochi::ActorType::Rod;
  }
  return std::nullopt;
}

template <typename A, typename B>
bool HaveSameKeys(std::map<std::string, A> const& a, std::map<std::string, B> const& b) {
  return std::ranges::equal(a, b, [](auto const& x, auto const& y) { return x.first == y.first; });
}

/* Calls visit(name, actor) for each scene actor that is not nested in another. */
template <typename Visit>
void ForEachTopLevelActor(mochi::Scene& scene, Visit visit) {
  scene.ForEachActor([&](mochi::Actor* actor) {
    if (actor != nullptr && !actor->IsNestedLinkActor() && !actor->IsNestedSoftActor()) {
      char const* const name = actor->GetName();
      visit(std::string{name == nullptr ? "" : name}, *actor);
    }
  });
}

void ValidateUnrecordedActors(
    mochi::Scene& scene,
    std::vector<RecordedActor> const& recorded,
    mochi::Error& error) {
  MOCHI_ERROR_RETURN(error);
  std::string unrecorded;
  ForEachTopLevelActor(scene, [&](std::string const& name, mochi::Actor const& actor) {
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
    restored.nodeVelocities = read("node_velocities");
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

bool HasStatePerFrame(
    BankActor const& actor,
    mochi::ActorType type,
    mochi::Actor const& sceneActor,
    size_t numFrames) {
  if (actor.isStatic) {
    size_t const numRows = actor.rootTranslations.size() == 3 ? 1 : numFrames;
    return HasFrames(actor.rootRotations, 4, numRows) &&
        HasFrames(actor.rootTranslations, 3, numRows);
  }
  if (type == mochi::ActorType::Rigid) {
    return HasFrames(actor.rootRotations, 4, numFrames) &&
        HasFrames(actor.comTranslations, 3, numFrames) &&
        HasFrames(actor.linearVelocities, 3, numFrames) &&
        HasFrames(actor.angularVelocities, 3, numFrames);
  }
  auto const numDofs = static_cast<size_t>(sceneActor.GetNumDofs());
  bool const hasRoot = HasFrames(actor.rootRotations, 4, numFrames) &&
      HasFrames(actor.rootTranslations, 3, numFrames);
  if (type == mochi::ActorType::Soft) {
    return hasRoot && HasFrames(actor.displacements, numDofs, numFrames) &&
        HasFrames(actor.nodeVelocities, numDofs, numFrames);
  }
  if (type == mochi::ActorType::Rod) {
    auto const mesh = sceneActor.GetMesh();
    return hasRoot && HasFrames(actor.displacements, mesh.coordinates.size(), numFrames) &&
        HasFrames(
               actor.elementFrameAxes, 3 * static_cast<size_t>(mesh.GetNumElements()), numFrames) &&
        HasFrames(actor.nodeVelocities, numDofs, numFrames);
  }
  return hasRoot && HasFrames(actor.jointPositions, numDofs, numFrames) &&
      HasFrames(actor.jointVelocities, numDofs, numFrames) &&
      (actor.controllerTargets.empty() || HasFrames(actor.controllerTargets, numDofs, numFrames)) &&
      (actor.jointEfforts.empty() || HasFrames(actor.jointEfforts, numDofs, numFrames));
}

/* Checks that an episode holds the state of each bound actor at each frame, as wide as the scene
 * actor. */
void ValidateStates(
    mochi::Scene& scene,
    BankEpisode const& episode,
    std::vector<RecordedActor> const& recorded,
    mochi::Error& error) {
  size_t const numFrames = episode.frames.size();
  MOCHI_ERROR_IF(
      numFrames == 0 || episode.simulationTimesSec.size() != numFrames ||
          episode.stepDtsSec.size() != numFrames || episode.actors.size() != recorded.size(),
      error,
      "A bank episode has no valid frames or other actors.");
  for (size_t i = 0; i < recorded.size() && error.IsOK(); ++i) {
    mochi::Actor const* const sceneActor = scene.GetActor(recorded[i].handle);
    if (sceneActor == nullptr) {
      MOCHI_ERROR_SET(error, "A recorded actor was destroyed.");
      return;
    }
    if (!HasStatePerFrame(episode.actors[i], recorded[i].type, *sceneActor, numFrames)) {
      SUPERDEX_ERROR_SET(
          error,
          "Recorded states of '%s' do not match the degrees of freedom of scene actor '%s'.",
          recorded[i].path.c_str(),
          sceneActor->GetName());
    }
  }
}

bool HaveSameActors(BankEpisode const& a, BankEpisode const& b) {
  return std::equal(
      a.actors.begin(),
      a.actors.end(),
      b.actors.begin(),
      b.actors.end(),
      [](BankActor const& x, BankActor const& y) {
        return x.path == y.path && x.runtimeName == y.runtimeName && x.spawnName == y.spawnName &&
            x.type == y.type && x.isStatic == y.isStatic;
      });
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

std::vector<RecordedActor>
BindActors(mochi::Scene& scene, mochi::DynamicArray<BankActor> const& actors, mochi::Error& error) {
  MOCHI_ERROR_RETURN(error, {});
  std::map<std::string, mochi::Actor*, std::less<>> sceneActors;
  ForEachTopLevelActor(scene, [&](std::string const& name, mochi::Actor& actor) {
    if (!sceneActors.emplace(name, &actor).second) {
      SUPERDEX_ERROR_SET(error, "Restoring requires unique actor names: '%s'.", name.c_str());
    }
  });
  MOCHI_ERROR_RETURN(error, {});

  std::vector<RecordedActor> recorded;
  std::map<mochi::Actor const*, std::string> boundPaths;
  for (BankActor const& banked : actors) {
    std::string const path{banked.path};
    std::string const runtimeName{banked.runtimeName};
    // Loading a task names a spawn's bodies "<spawn name>/<name>", and a spawned bot after its
    // spawn.
    std::vector<std::string> names{runtimeName};
    if (!banked.spawnName.empty()) {
      std::string const spawnName{banked.spawnName};
      names = {spawnName + "/" + runtimeName, spawnName, runtimeName};
    }
    auto const name = std::find_if(names.begin(), names.end(), [&](std::string const& candidate) {
      return sceneActors.contains(candidate);
    });
    if (name == names.end()) {
      SUPERDEX_ERROR_SET(error, "Scene is missing recorded actor '%s'.", names.front().c_str());
      return {};
    }
    mochi::Actor const& actor = *sceneActors.find(*name)->second;
    if (auto const [other, inserted] = boundPaths.emplace(&actor, path); !inserted) {
      SUPERDEX_ERROR_SET(
          error,
          "Recorded actors '%s' and '%s' both bind to scene actor '%s'.",
          other->second.c_str(),
          path.c_str(),
          name->c_str());
      return {};
    }
    if (ParseActorType(banked.type) != actor.GetType()) {
      SUPERDEX_ERROR_SET(
          error,
          "Actor '%s' was recorded as %s, but the scene actor is not.",
          runtimeName.c_str(),
          banked.type.c_str());
      return {};
    }
    recorded.push_back({
        .path = path,
        .runtimeName = runtimeName,
        .handle = actor.GetHandle(),
        .type = actor.GetType(),
        .isStatic = banked.isStatic,
    });
  }
  return recorded;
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

} // namespace

std::vector<RecordedActor>
BindRecordedActors(mochi::Scene& scene, EpisodeReader const& recording, mochi::Error& error) {
  return BindActors(scene, ReadActors(recording, error), error);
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
        .type = ParseActorType(actor.type).value_or(mochi::ActorType::None),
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
  BankEpisode const& episode = bank->episodes[0];
  std::vector<RecordedActor> recorded = BindActors(scene, episode.actors, error);
  ValidateUnrecordedActors(scene, recorded, error);
  ValidateStates(scene, episode, recorded, error);
  for (size_t i = 0; i < recorded.size() && error.IsOK(); ++i) {
    if (recorded[i].isStatic) {
      ValidateStaticPose(
          recording, recorded[i], *scene.GetActor(recorded[i].handle), episode.frames[0], error);
    }
  }
  MOCHI_ERROR_RETURN(error, nullptr);
  return std::unique_ptr<EpisodeRestorer>{
      new EpisodeRestorer{scene, std::move(bank), std::move(recorded)}};
}

std::unique_ptr<EpisodeRestorer> EpisodeRestorer::Create(
    mochi::Scene& scene,
    std::shared_ptr<FrameBank const> bank,
    mochi::Error& error) {
  MOCHI_ERROR_RETURN(error, nullptr);
  MOCHI_ERROR_IF(bank == nullptr || bank->episodes.empty(), error, "The bank has no episodes.");
  MOCHI_ERROR_RETURN(error, nullptr);
  std::vector<RecordedActor> recorded = BindActors(scene, bank->episodes[0].actors, error);
  for (size_t e = 0; e < bank->episodes.size() && error.IsOK(); ++e) {
    if (!HaveSameActors(bank->episodes[e], bank->episodes[0])) {
      SUPERDEX_ERROR_SET(error, "Bank episode %zu lists other actors than episode 0.", e);
    }
    ValidateStates(scene, bank->episodes[e], recorded, error);
  }
  MOCHI_ERROR_RETURN(error, nullptr);
  return std::unique_ptr<EpisodeRestorer>{
      new EpisodeRestorer{scene, std::move(bank), std::move(recorded)}};
}

EpisodeRestorer::EpisodeRestorer(
    mochi::Scene& scene,
    std::shared_ptr<FrameBank const> bank,
    std::vector<RecordedActor> actors)
    : _scene{scene},
      _bank{std::move(bank)},
      _frames(_bank->episodes[0].frames.begin(), _bank->episodes[0].frames.end()),
      _recordedActors{std::move(actors)} {
  int maxDofs = 0;
  for (RecordedActor const& actor : _recordedActors) {
    maxDofs = std::max(maxDofs, _scene.GetActor(actor.handle)->GetNumDofs());
  }
  _dofIndices.resize(static_cast<size_t>(maxDofs));
  std::iota(_dofIndices.begin(), _dofIndices.end(), 0);
}

EpisodeRestorer::~EpisodeRestorer() = default;

std::vector<int64_t> const& EpisodeRestorer::GetFrames() const {
  return _frames;
}

std::vector<RecordedActor> const& EpisodeRestorer::GetActors() const {
  return _recordedActors;
}

void EpisodeRestorer::RestoreFrame(size_t frameIndex, mochi::Error& error) {
  RestoreFrame(0, frameIndex, error);
}

void EpisodeRestorer::RestoreFrame(size_t episodeIndex, size_t frameIndex, mochi::Error& error) {
  MOCHI_ERROR_RETURN(error);
  MOCHI_ERROR_IF(episodeIndex >= _bank->episodes.size(), error, "Episode index is out of range.");
  MOCHI_ERROR_RETURN(error);
  BankEpisode const& episode = _bank->episodes[episodeIndex];
  MOCHI_ERROR_IF(frameIndex >= episode.frames.size(), error, "Frame index is out of range.");
  MOCHI_ERROR_RETURN(error);
  mochi::experimental::SetSimulationTime(
      &_scene, episode.simulationTimesSec[frameIndex], episode.stepDtsSec[frameIndex], error);
  for (size_t i = 0; i < _recordedActors.size(); ++i) {
    BankActor const& actor = episode.actors[i];
    mochi::Actor* const sceneActor = _scene.GetActor(_recordedActors[i].handle);
    MOCHI_ERROR_IF(sceneActor == nullptr, error, "A restored actor was destroyed.");
    MOCHI_ERROR_RETURN(error);
    if (actor.isStatic) {
      sceneActor->SetRootTransform(GetWorldFromRoot(actor, GetBankRow(actor, frameIndex)), error);
      // Zero velocity places the actor at once; otherwise Mochi sweeps it there over the next step.
      sceneActor->SetVelocity(mochi::Real3{0_r, 0_r, 0_r}, mochi::Real3{0_r, 0_r, 0_r}, error);
      continue;
    }
    // External forces persist until replaced, so clear any left from before the restore.
    sceneActor->ClearExternalForces();
    if (_recordedActors[i].type == mochi::ActorType::Rigid) {
      sceneActor->SetCenterOfMassTransform(GetWorldFromCom(actor, frameIndex), error);
      sceneActor->SetVelocity(
          GetXyz(actor.linearVelocities, frameIndex),
          GetXyz(actor.angularVelocities, frameIndex),
          error);
      continue;
    }

    auto const numDofs = static_cast<size_t>(sceneActor->GetNumDofs());
    sceneActor->SetRootTransform(GetWorldFromRoot(actor, frameIndex), error);
    mochi::ActorType const type = _recordedActors[i].type;
    if (type == mochi::ActorType::Soft || type == mochi::ActorType::Rod) {
      if (type == mochi::ActorType::Rod) {
        auto const mesh = sceneActor->GetMesh();
        sceneActor->SetRodPose(
            GetFrameValues(actor.displacements, frameIndex, mesh.coordinates.size()),
            GetFrameValues(
                actor.elementFrameAxes, frameIndex, 3 * static_cast<size_t>(mesh.GetNumElements())),
            error);
      } else {
        sceneActor->SetDisplacements(
            GetFrameValues(actor.displacements, frameIndex, numDofs), error);
      }
      sceneActor->SetNodeVelocitiesLocal(
          GetFrameValues(actor.nodeVelocities, frameIndex, numDofs), error);
      continue;
    }
    sceneActor->SetArticulatedPoseFromJoints(
        GetFrameValues(actor.jointPositions, frameIndex, numDofs), error);
    sceneActor->SetArticulatedJointVelocities(
        GetFrameValues(actor.jointVelocities, frameIndex, numDofs), error);
    // The pose setter resets the target, so set it afterwards.
    if (!actor.controllerTargets.empty()) {
      sceneActor->SetArticulatedTargetPose(
          GetFrameValues(actor.controllerTargets, frameIndex, numDofs), error);
    }
    if (!actor.jointEfforts.empty()) {
      sceneActor->SetExternalForcesOnDofs(
          mochi::Span<int const>{_dofIndices.data(), numDofs},
          GetFrameValues(actor.jointEfforts, frameIndex, numDofs),
          error);
    }
  }
  MOCHI_ERROR_RETURN(error);
  _scene.Step(0.0);
}

} // namespace superdex::recorder
