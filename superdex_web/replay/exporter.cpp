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

#include <superdex_replay/exporter.h>
#include <superdex_replay/scene_table.h>

#include <superdex_recorder/episode_reader.h>

#define XXH_INLINE_ALL
#include <picojson/picojson.h>
#include <xxhash.h>

#include <algorithm>
#include <array>
#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iterator>
#include <limits>
#include <map>
#include <numbers>
#include <numeric>
#include <optional>
#include <set>
#include <sstream>
#include <tuple>
#include <utility>

namespace superdex::replay {

namespace {

// A shot as given (README.md): a follow camera, or a framing spec that frames every drawn body over
// every episode from azimuthDeg (from +X toward +Y) and elevationDeg (kept within [10, 60] degrees,
// so the camera never looks up from below the ground), at fovDeg, with margin to spare (1: they
// touch the frame's edges).
struct ShotSpec {
  std::string name;
  double azimuthDeg = -45.0;
  double elevationDeg = 25.0;
  double margin = 1.15;
  double fovDeg = 55.0;
  // A small subject such as a hand is framed to fill 1 / subjectFill of the shot's height, so that
  // it is seen large with the table and room around it: the shot is at least minHeight metres
  // tall at what it frames, and need not be wider than minWidth for it.
  double minWidth = 1.0;
  double subjectFill = 3.0;
  double minHeight = 0.3;
  std::optional<Follow> follow;

  MOCHI_STRUCT_BEGIN(superdex::replay::ShotSpec)
  MOCHI_FIELD(name)
  MOCHI_FIELD(azimuthDeg)
  MOCHI_FIELD(elevationDeg)
  MOCHI_FIELD(margin)
  MOCHI_FIELD(fovDeg)
  MOCHI_FIELD(minWidth)
  MOCHI_FIELD(subjectFill)
  MOCHI_FIELD(minHeight)
  MOCHI_FIELD(follow)
  MOCHI_STRUCT_END()
};

namespace fs = std::filesystem;
namespace rec = superdex::recorder;
using mochi::operator""_r;

// superdex_recorder's entities: PhysicsRecorder's bodies under world/ with their collision meshes
// and render models, its gravity, and RoboticsRecorder's robots with their skins.
constexpr char const* kWorld = "world/";
constexpr char const* kTranslation = "Transform3D:translation";
constexpr char const* kQuaternion = "Transform3D:quaternion";
constexpr char const* kVertices = "Mesh3D:vertex_positions";
constexpr char const* kTriangles = "Mesh3D:triangle_indices";
// A soft or rod actor's recorded surface: its simulation surface, or a rod's contact skin.
constexpr char const* kSurface = "/surface";
constexpr char const* kFramesEntity = "data/physics/frames";
constexpr char const* kGravityComponent = "superdex.physics.gravity_xyz";
constexpr char const* kStepDuration = "superdex.physics.step_dt_sec";
constexpr char const* kModelFile = "superdex.render.model_file";
constexpr char const* kActors = "data/physics/actors/";
constexpr char const* kActorType = "superdex.physics.actor_type";
constexpr char const* kRuntimeName = "superdex.physics.runtime_name";
constexpr char const* kLinkName = "superdex.physics.link_name";
constexpr char const* kRobots = "data/robotics/robots/";
constexpr char const* kRobotId = "superdex.robotics.robot_id";
constexpr char const* kHiddenLinks = "superdex.render.hidden_links";
constexpr char const* kSkinFile = "superdex.render.skin_file";
constexpr char const* kSkinBones = "superdex.render.skin_bones";
constexpr char const* kSkinBoneTranslations = "superdex.render.skin_bone_translations_xyz";
constexpr char const* kSkinBoneQuaternions = "superdex.render.skin_bone_quaternions_xyzw";
constexpr char const* kOverlayBody = "superdex.render.body";
// On an entity under an overlay: the overlay's copy of the link at the same path below the body
// takes this entity's pose instead of following the link (superdex_record_episodes' goal ghost of a
// speed cube shows the goal's puzzle state this way).
constexpr char const* kOverlayLink = "superdex.render.overlay_link";
// The layer of the lab's goal ghosts (superdex_record_episodes' GoalGhost).
constexpr std::string_view kGoalLayer = "lab/goals";
// An articulated actor's skinned collision mesh (superdex_recorder's ArticulatedSkin).
constexpr char const* kSkinRestPositions = "superdex.physics.skin_rest_positions_xyz";
constexpr char const* kSkinTriangles = "superdex.physics.skin_triangle_indices";
constexpr char const* kSkinVertexBones = "superdex.physics.skin_vertex_bones";
constexpr char const* kSkinVertexWeights = "superdex.physics.skin_vertex_weights";
constexpr char const* kSkinCollisionBones = "superdex.physics.skin_bones";
constexpr char const* kSkinRestTranslations = "superdex.physics.skin_bone_rest_translations_xyz";
constexpr char const* kSkinRestQuaternions = "superdex.physics.skin_bone_rest_quaternions_xyzw";
constexpr char const* kPhysicsSkin = "superdex.physics.skin_";
constexpr char const* kRender = "superdex.render.";
// The lab the recorder ran, as an episode property (superdex_recorder's Recorder::BeginEpisode).
constexpr char const* kLabProperty = "episode/properties/lab";
constexpr char const* kPropertyValue = "superdex.episode.property_value";

std::vector<char> ReadBytes(std::string const& path) {
  std::error_code ec;
  std::ifstream file(path, std::ios::binary);
  if (!fs::is_regular_file(path, ec) || !file) {
    return {};
  }
  return {std::istreambuf_iterator<char>(file), {}};
}

std::string Xxh3(std::vector<char> const& data) {
  char hex[17];
  std::snprintf(hex, sizeof(hex), "%016" PRIx64, XXH3_64bits(data.data(), data.size()));
  return hex;
}

// When a row was recorded: its frame, then its sim time, which orders a frame's rows.
using Key = std::pair<int64_t, int64_t>;

// An entity's recorded Transform3D, relative to its parent entity: rows by key, or one static row.
struct Track {
  std::vector<Key> keys;
  std::vector<mochi::TransformRT> poses;

  // The latest pose at @p key, else the first.
  [[nodiscard]] mochi::TransformRT const& At(Key const& key) const {
    auto const it = std::upper_bound(keys.begin(), keys.end(), key);
    return poses[it == keys.begin() ? 0 : it - keys.begin() - 1];
  }
};

mochi::TransformRT ToPose(mochi::Span<double const> t, mochi::Span<double const> q) {
  return mochi::TransformRT(
      mochi::Quaternion{
          static_cast<mochi::real>(q[0]),
          static_cast<mochi::real>(q[1]),
          static_cast<mochi::real>(q[2]),
          static_cast<mochi::real>(q[3])},
      mochi::Real3{
          static_cast<mochi::real>(t[0]),
          static_cast<mochi::real>(t[1]),
          static_cast<mochi::real>(t[2])});
}

bool ReadTrack(
    rec::EpisodeReader const& reader,
    std::string const& entity,
    Track& out,
    std::string& error) {
  mochi::Error status;
  if (reader.HasComponent(entity, kTranslation, true)) {
    auto const t = reader.ReadStaticScalars(entity, kTranslation, status);
    auto const q = reader.ReadStaticScalars(entity, kQuaternion, status);
    if (status.IsOK() && t.size() == 3 && q.size() == 4) {
      out.keys = {{std::numeric_limits<int64_t>::min(), 0}};
      out.poses = {ToPose(mochi::MakeConstSpan(t), mochi::MakeConstSpan(q))};
      return true;
    }
  } else {
    rec::ScalarRows const t = reader.ReadScalars(entity, kTranslation, status);
    rec::ScalarRows const q = reader.ReadScalars(entity, kQuaternion, status);
    bool ok = status.IsOK() && t.GetNumRows() > 0 && t.GetNumRows() == q.GetNumRows();
    for (size_t i = 0; ok && i < t.GetNumRows(); ++i) {
      ok = t.GetRow(i).size() == 3 && q.GetRow(i).size() == 4;
      if (!ok) {
        break;
      }
      out.keys.emplace_back(t.frames[i], t.simulationTimesNs[i]);
      out.poses.push_back(ToPose(t.GetRow(i), q.GetRow(i)));
    }
    if (ok) {
      return true;
    }
  }
  error = entity + " has no readable transform: " + status.GetDescription();
  return false;
}

// The world axis against @p gravity: +Z, -Y and so on; +Z without gravity.
mochi::Real3 UpAxis(mochi::Span<double const> gravity) {
  constexpr double kNoGravity = 1e-6; // [m/s^2]
  if (std::hypot(gravity[0], gravity[1], gravity[2]) < kNoGravity) {
    return {0_r, 0_r, 1_r};
  }
  int axis = 0;
  for (int i = 1; i < 3; ++i) {
    if (std::abs(gravity[i]) > std::abs(gravity[axis])) {
      axis = i;
    }
  }
  mochi::Real3 up{0_r, 0_r, 0_r};
  up[axis] = gravity[axis] > 0.0 ? -1_r : 1_r;
  return up;
}

// The rotation that takes the world axis @p up to +Z, a quarter or half turn.
mochi::Quaternion RotationToZUp(mochi::Real3 const& up) {
  double const half = 0.5 * std::numbers::sqrt2;
  if (up[2] > 0_r) {
    return mochi::Quaternion{0_r, 0_r, 0_r, 1_r};
  }
  if (up[2] < 0_r) {
    return mochi::Quaternion{1_r, 0_r, 0_r, 0_r};
  }
  // About up x Z by 90 degrees.
  mochi::Real3 const axis{up[1], -up[0], 0_r};
  return mochi::Quaternion{
      static_cast<mochi::real>(axis[0] * half),
      static_cast<mochi::real>(axis[1] * half),
      0_r,
      static_cast<mochi::real>(half)};
}

// What each entity is drawn with, as one string per entity: its superdex.render.* components,
// hashes of its collision mesh and skinned collision mesh, and whether it has a recorded surface.
std::map<std::string, std::string> ReadAppearances(rec::EpisodeReader const& reader) {
  std::map<std::string, std::string> appearances;
  for (rec::EpisodeComponent const& c : reader.GetComponents()) {
    if (!c.isStatic && c.component == kVertices && c.entityPath.ends_with(kSurface)) {
      appearances[c.entityPath] += "surface\n";
      continue;
    }
    bool const drawn = c.component.starts_with(kRender) || c.component.starts_with(kPhysicsSkin) ||
        c.component == kVertices || c.component == kTriangles;
    if (!c.isStatic || !drawn) {
      continue;
    }
    std::string& appearance = appearances[c.entityPath];
    appearance += c.component + "=";
    mochi::Error textError;
    for (std::string const& text : reader.ReadStaticTexts(c.entityPath, c.component, textError)) {
      appearance += text + ";";
    }
    if (!textError.IsOK()) {
      mochi::Error numberError;
      auto const numbers = reader.ReadStaticScalars(c.entityPath, c.component, numberError);
      appearance += std::to_string(XXH3_64bits(numbers.data(), numbers.size() * sizeof(double)));
      if (!numberError.IsOK()) {
        mochi::Error indexError;
        auto const indices = reader.ReadStaticIndices(c.entityPath, c.component, indexError);
        appearance +=
            "/" + std::to_string(XXH3_64bits(indices.data(), indices.size() * sizeof(uint32_t)));
      }
    }
    appearance += "\n";
  }
  return appearances;
}

// One episode as read: when it was sampled, every entity's transform, what each entity is drawn
// with, and every overlay's body.
struct Recording {
  std::string path;
  std::unique_ptr<rec::EpisodeReader> reader;
  // When the bodies are sampled: the Records', transform rows' and surfaces' keys, thinned to at
  // most ExportOptions::maxRateHz.
  std::vector<Key> clock;
  // Entities with a transform: world/ bodies, overlays and overlays' links.
  std::map<std::string, Track> tracks;
  // Overlay entity -> the world/ entity it draws.
  std::map<std::string, std::string> overlays;
  std::map<std::string, std::string> appearances;
  // The bundle's world (Z up) from the recording's (its gravity's axis down).
  mochi::TransformRT worldFromRecorded = mochi::TransformRT::Identity();
  std::string outcome;
  // Per sample, per bundle body, kPoseFloats; filled once the bundle's bodies are known.
  std::vector<double> times;
  std::vector<float> poses;
};

bool ReadRecording(std::string const& path, double maxRateHz, Recording& out, std::string& error) {
  out.path = path;
  mochi::Error status;
  out.reader = rec::EpisodeReader::Open(path, status);
  if (out.reader == nullptr) {
    error = path + ": " + status.GetDescription();
    return false;
  }
  rec::EpisodeReader const& reader = *out.reader;
  std::set<Key> clock;
  // Keys kept at any rate: each surface's first row, and each hold's first row, its end and the
  // changed row after it.
  std::set<Key> kept;
  // Each hold's rows: the one it repeats and the next.
  std::vector<std::pair<Key, Key>> holds;
  bool inWorld = false;
  for (rec::EpisodeComponent const& c : reader.GetComponents()) {
    bool const isBody = c.entityPath.starts_with(kWorld);
    // Every Record, where nothing may move: a hold ends at its last frame's, and an episode runs to
    // its last.
    if (c.entityPath == kFramesEntity && c.component == kStepDuration && !c.isStatic) {
      mochi::Error framesError;
      rec::ScalarRows const rows = reader.ReadScalars(c.entityPath, kStepDuration, framesError);
      for (size_t i = 0; i < rows.GetNumRows(); ++i) {
        clock.emplace(rows.frames[i], rows.simulationTimesNs[i]);
      }
      continue;
    }
    // A soft or rod actor's surface can change while its root stays put.
    if (isBody && c.component == kVertices && !c.isStatic && c.entityPath.ends_with(kSurface)) {
      mochi::Error surfaceError;
      rec::ScalarRows const rows = reader.ReadScalars(c.entityPath, kVertices, surfaceError);
      for (size_t i = 0; i < rows.GetNumRows(); ++i) {
        Key const key{rows.frames[i], rows.simulationTimesNs[i]};
        clock.insert(key);
        if (i == 0) {
          kept.insert(key);
        } else if (rows.frames[i] > rows.frames[i - 1] + 1) {
          // The frames between two rows left out a surface that repeated the first: a hold.
          Key const held{rows.frames[i - 1], rows.simulationTimesNs[i - 1]};
          kept.insert(held);
          kept.insert(key);
          holds.emplace_back(held, key);
        }
      }
      continue;
    }
    bool const isOverlay = !isBody && reader.HasComponent(c.entityPath, kOverlayBody, true);
    if (c.component != kTranslation ||
        (!isBody && !isOverlay && !reader.HasComponent(c.entityPath, kOverlayLink, true)) ||
        out.tracks.contains(c.entityPath)) {
      continue;
    }
    Track& track = out.tracks[c.entityPath];
    if (!ReadTrack(reader, c.entityPath, track, error)) {
      error = path + ": " + error;
      return false;
    }
    clock.insert(track.keys.begin(), track.keys.end());
    inWorld = inWorld || isBody;
    if (isOverlay) {
      mochi::Error bodyError;
      auto const body = reader.ReadStaticTexts(c.entityPath, kOverlayBody, bodyError);
      out.overlays[c.entityPath] = body.empty() ? "" : body[0];
    }
  }
  // A hold ends at its last frame's last sample, that frame's Record (AddSurface keyframes it).
  // Without one, a sample where evenly spaced frames put it, between the samples around it.
  for (auto const& [held, next] : holds) {
    int64_t const frame = next.first - 1;
    // The latest sample before the next row's frame: the held row's at the earliest.
    auto const last =
        std::prev(clock.lower_bound({next.first, std::numeric_limits<int64_t>::min()}));
    if (last->first == frame) {
      kept.insert(*last);
      continue;
    }
    int64_t const estimate = next.second -
        std::llround(static_cast<double>(next.second - held.second) /
                     static_cast<double>(next.first - held.first));
    int64_t const time = std::clamp(estimate, last->second, std::max(last->second, next.second));
    kept.insert(*clock.emplace(frame, time).first);
  }
  clock.erase({std::numeric_limits<int64_t>::min(), 0});
  if (!inWorld || clock.empty()) {
    error = path + " has no transforms under " + kWorld + " to replay";
    return false;
  }
  // At most maxRateHz: each kept key at least 1 / maxRateHz after the one before (within 0.1 ms),
  // and the last, besides the keys kept at any rate. Bodies are posed latest-at, so the kept
  // samples stay exact.
  double const minSpanNs = maxRateHz > 0.0 ? 1e9 / maxRateHz - 1e5 : 0.0;
  for (Key const& key : clock) {
    if (out.clock.empty() || kept.contains(key) ||
        static_cast<double>(key.second - out.clock.back().second) >= minSpanNs) {
      out.clock.push_back(key);
    }
  }
  if (out.clock.back() != *clock.rbegin()) {
    out.clock.push_back(*clock.rbegin());
  }
  out.appearances = ReadAppearances(reader);
  // Gravity, for the up axis: the Lab's hand tasks fall along -Y.
  mochi::Real3 up{0_r, 0_r, 1_r};
  mochi::Error gravityError;
  if (reader.HasComponent(kFramesEntity, kGravityComponent, true)) {
    auto const gravity = reader.ReadStaticScalars(kFramesEntity, kGravityComponent, gravityError);
    if (gravity.size() == 3) {
      up = UpAxis(mochi::MakeConstSpan(gravity));
    }
  }
  out.worldFromRecorded = mochi::TransformRT(RotationToZUp(up), mochi::Real3{0_r, 0_r, 0_r});
  mochi::Error ignored;
  auto const outcome = reader.ReadStaticTexts("episode/result", "superdex.task.outcome", ignored);
  out.outcome = outcome.empty() ? "" : outcome[0];
  return true;
}

// World poses of a recording's entities, composed down their entity paths (an entity without a
// transform, such as ".../links", is the identity), as seen from the bundle's world.
class Composer {
 public:
  explicit Composer(Recording const& recording) : _worldFromRecorded(recording.worldFromRecorded) {
    std::vector<std::string const*> paths;
    for (auto const& [path, track] : recording.tracks) {
      // A parent sorts before its children: the parent is the deepest earlier prefix.
      int parent = -1;
      for (size_t j = 0; j < paths.size(); ++j) {
        parent = path.starts_with(*paths[j] + "/") ? static_cast<int>(j) : parent;
      }
      _index[path] = static_cast<int>(paths.size());
      paths.push_back(&path);
      _entities.push_back({&track, parent});
    }
    _world.resize(_entities.size());
  }

  [[nodiscard]] int Index(std::string const& path) const {
    return _index.at(path);
  }

  // Every entity's world pose at @p key.
  void Compose(Key const& key) {
    for (size_t i = 0; i < _entities.size(); ++i) {
      Entity const& e = _entities[i];
      _world[i] = (e.parent < 0 ? _worldFromRecorded : _world[e.parent]) * e.track->At(key);
    }
  }

  [[nodiscard]] mochi::TransformRT const& World(int index) const {
    return _world[index];
  }

 private:
  struct Entity {
    Track const* track = nullptr;
    int parent = -1;
  };
  mochi::TransformRT _worldFromRecorded = mochi::TransformRT::Identity();
  std::vector<Entity> _entities;
  std::map<std::string, int> _index;
  std::vector<mochi::TransformRT> _world;
};

// Copies an asset into the bundle under its content hash (XXH3-64); returns its bundle path.
class AssetWriter {
 public:
  explicit AssetWriter(fs::path folder) : _folder(std::move(folder)) {}

  std::string Add(std::vector<char> const& bytes, std::string const& extension) {
    std::string const name = "assets/" + Xxh3(bytes) + extension;
    if (_written.insert(name).second) {
      std::error_code ignored;
      fs::create_directories(_folder / "assets", ignored);
      std::ofstream file(_folder / name, std::ios::binary | std::ios::trunc);
      file.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
      _failed = _failed || !file;
    }
    return name;
  }

  // Whether a file could not be written.
  [[nodiscard]] bool Failed() const {
    return _failed;
  }

 private:
  fs::path _folder;
  std::set<std::string> _written;
  bool _failed = false;
};

// A body's recorded collision mesh, in its frame: float32 x y z, three vertices per triangle.
std::vector<float> ReadMesh(rec::EpisodeReader const& reader, std::string const& entity) {
  mochi::Error status;
  if (!reader.HasComponent(entity, kVertices, true)) {
    return {};
  }
  auto const vertices = reader.ReadStaticScalars(entity, kVertices, status);
  return {vertices.begin(), vertices.end()};
}

// A static component of doubles, or @p fallback.
std::vector<double> ReadNumbers(
    rec::EpisodeReader const& reader,
    std::string const& entity,
    char const* component,
    std::vector<double> fallback) {
  mochi::Error status;
  auto values = reader.HasComponent(entity, component, true)
      ? reader.ReadStaticScalars(entity, component, status)
      : std::vector<double>{};
  return status.IsOK() && values.size() >= fallback.size() ? values : fallback;
}

// An actor's skinned collision mesh as recorded: its rest surface, and of each vertex's bones the
// kSkinWeights heaviest, renormalized. False if its arrays disagree.
bool ReadCollisionSkin(
    rec::EpisodeReader const& reader,
    std::string const& entity,
    size_t numBones,
    SkinnedMesh& out) {
  mochi::Error status;
  auto const p = ReadNumbers(reader, entity, kSkinRestPositions, {});
  auto const t = reader.ReadStaticIndices(entity, kSkinTriangles, status);
  auto const b = reader.ReadStaticIndices(entity, kSkinVertexBones, status);
  auto const w = ReadNumbers(reader, entity, kSkinVertexWeights, {});
  size_t const n = p.size() / 3;
  if (!status.IsOK() || n == 0 || p.size() != 3 * n || t.size() % 3 != 0 || b.size() != w.size() ||
      b.size() % n != 0) {
    return false;
  }
  size_t const k = b.size() / n;
  out.positions.assign(p.begin(), p.end());
  for (uint32_t const index : t) {
    if (index >= n) {
      return false;
    }
  }
  out.indices = t;
  std::vector<std::pair<double, uint32_t>> slots(std::max<size_t>(k, kSkinWeights));
  for (size_t v = 0; v < n; ++v) {
    std::fill(slots.begin(), slots.end(), std::pair{0.0, 0U});
    for (size_t s = 0; s < k; ++s) {
      slots[s] = {w[v * k + s], b[v * k + s]};
    }
    std::partial_sort(slots.begin(), slots.begin() + kSkinWeights, slots.end(), std::greater<>());
    double sum = 0.0;
    for (int s = 0; s < kSkinWeights; ++s) {
      sum += slots[s].first;
    }
    for (int s = 0; s < kSkinWeights; ++s) {
      auto const [weight, bone] = slots[s];
      if (bone >= numBones || sum <= 0.0) {
        return false;
      }
      out.bones.push_back(bone);
      out.weights.push_back(static_cast<float>(weight / sum));
    }
  }
  return true;
}

std::string ReadText(rec::EpisodeReader const& reader, std::string const& entity, char const* c) {
  mochi::Error status;
  auto const texts = reader.HasComponent(entity, c, true)
      ? reader.ReadStaticTexts(entity, c, status)
      : std::vector<std::string>{};
  return texts.empty() ? "" : texts[0];
}

// The render model or skin (@p kind "model" or "skin") recorded on @p entity: its file (relative to
// @p superdexRoot unless absolute) copied into the bundle, its pose and its scale.
bool AddModel(
    rec::EpisodeReader const& reader,
    std::string const& entity,
    std::string const& kind,
    std::string const& superdexRoot,
    AssetWriter& assets,
    Visual& visual,
    std::string& error) {
  std::string const prefix = "superdex.render." + kind;
  std::string const file = ReadText(reader, entity, (prefix + "_file").c_str());
  fs::path const path =
      fs::path(file).is_absolute() ? fs::path(file) : superdexRoot / fs::path(file);
  std::vector<char> const bytes = ReadBytes(path.string());
  if (bytes.empty()) {
    error = superdexRoot.empty() && !fs::path(file).is_absolute()
        ? "cannot read " + file +
            ": no SuperDex folder (one whose assets/ holds a .superdex_root marker) above the "
            "working directory or in its " +
            kSuperdexInCheckout + "; pass --superdex-root"
        : "cannot read " + path.string() + " (see --superdex-root)";
    return false;
  }
  visual.source = file;
  visual.asset = assets.Add(bytes, path.extension().string());
  visual.bodyFromModel = ToPose(
      mochi::MakeConstSpan(
          ReadNumbers(reader, entity, (prefix + "_translation_xyz").c_str(), {0, 0, 0})),
      mochi::MakeConstSpan(
          ReadNumbers(reader, entity, (prefix + "_quaternion_xyzw").c_str(), {0, 0, 0, 1})));
  auto const scale = ReadNumbers(reader, entity, (prefix + "_scale_xyz").c_str(), {1, 1, 1});
  visual.scale = {
      static_cast<mochi::real>(scale[0]),
      static_cast<mochi::real>(scale[1]),
      static_cast<mochi::real>(scale[2])};
  return true;
}

std::vector<char> MeshBytes(std::vector<float> const& vertices) {
  auto const* const data = reinterpret_cast<char const*>(vertices.data());
  return {data, data + vertices.size() * sizeof(float)};
}

// Points on a body at @p pose, in the world: at most kBodyPoints of its collision mesh's vertices.
constexpr size_t kBodyPoints = 64;
// Samples, at most, whose articulated bodies place a ground under them.
constexpr int kGroundSamples = 400;

void AddBodyPoints(
    std::vector<float> const& mesh,
    mochi::TransformRT const& pose,
    std::vector<mochi::Real3>& outPoints) {
  size_t const n = mesh.size() / 3;
  size_t const stride = std::max<size_t>(1, n / kBodyPoints);
  for (size_t i = 0; i < n; i += stride) {
    outPoints.push_back(
        pose.TransformPoint(mochi::Real3{mesh[3 * i], mesh[3 * i + 1], mesh[3 * i + 2]}));
  }
}

void GetBounds(std::vector<mochi::Real3> const& points, mochi::Real3& lo, mochi::Real3& hi) {
  lo = {1e9_r, 1e9_r, 1e9_r};
  hi = {-1e9_r, -1e9_r, -1e9_r};
  for (mochi::Real3 const& p : points) {
    for (int k = 0; k < 3; ++k) {
      lo[k] = std::min(lo[k], p[k]);
      hi[k] = std::max(hi[k], p[k]);
    }
  }
}

// A body's points at one sample, with their bounds.
struct Placed {
  std::vector<mochi::Real3> points;
  mochi::Real3 lo{0_r, 0_r, 0_r};
  mochi::Real3 hi{0_r, 0_r, 0_r};
};

// Every world body with a collision mesh at one sample, in bundle order; an overlay has no points.
// A link its skin covers keeps its own: the skin is drawn where it is. A body that is only drawn
// has the corners of its model, if @p modelBoxes are given.
std::vector<Placed> PlaceBodies(
    Bundle const& bundle,
    std::vector<std::vector<float>> const& meshes,
    int sample,
    std::vector<std::vector<mochi::Real3>> const& modelBoxes = {}) {
  Cursor cursor;
  cursor.sampleA = cursor.sampleB = sample;
  std::vector<mochi::TransformRT> poses;
  GetBodyPoses(bundle, cursor, poses);
  std::vector<Placed> placed(bundle.bodies.size());
  for (size_t b = 0; b < bundle.bodies.size(); ++b) {
    if (bundle.bodies[b].layer.empty() && !meshes[b].empty()) {
      AddBodyPoints(meshes[b], poses[b], placed[b].points);
    } else if (b < modelBoxes.size()) {
      for (mochi::Real3 const& corner : modelBoxes[b]) {
        placed[b].points.push_back(poses[b].TransformPoint(corner));
      }
    }
    if (!placed[b].points.empty()) {
      GetBounds(placed[b].points, placed[b].lo, placed[b].hi);
    }
  }
  return placed;
}

// @p perEpisode samples of each episode, evenly spread.
std::vector<int> SpreadSamples(Bundle const& bundle, int perEpisode) {
  std::vector<int> samples;
  for (Episode const& e : bundle.episodes) {
    for (int i = 0; i < perEpisode; ++i) {
      samples.push_back(e.firstSample + i * (e.numSamples - 1) / (perEpisode - 1));
    }
  }
  return samples;
}

// The 8 corners of a binary glTF's bounds in the frame its body draws it in: the accessors' min and
// max through the node hierarchy, turned from glTF's Y up to Z up as the viewers turn models, then
// scaled and placed by @p visual. None when the file cannot be read.
// `v[key]` when `v` is an object that has it, else null (picojson's const lookup does not check).
picojson::value const& Field(picojson::value const& v, std::string const& key) {
  static picojson::value const kNull;
  return v.is<picojson::object>() && v.contains(key) ? v.get<picojson::object>().at(key) : kNull;
}

std::vector<mochi::Real3> ModelBox(std::string const& path, Visual const& visual) {
  std::ifstream in{path, std::ios::binary};
  std::string const bytes{std::istreambuf_iterator<char>(in), {}};
  auto const u32 = [&bytes](size_t at) {
    uint32_t v = 0;
    std::memcpy(&v, bytes.data() + at, 4);
    return v;
  };
  if (bytes.size() < 20 || u32(0) != 0x46546C67 || u32(16) != 0x4E4F534A ||
      bytes.size() < 20 + static_cast<size_t>(u32(12))) {
    return {};
  }
  picojson::value json;
  std::string const text = bytes.substr(20, u32(12));
  std::string parseError;
  picojson::parse(json, text.begin(), text.end(), &parseError);
  if (!parseError.empty() || !json.is<picojson::object>()) {
    return {};
  }
  using Matrix = std::array<double, 16>; // column-major, as glTF
  auto const number = [](picojson::value const& v, size_t i, double fallback) {
    return v.is<picojson::array>() && i < v.get<picojson::array>().size() &&
            v.get<picojson::array>()[i].is<double>()
        ? v.get<picojson::array>()[i].get<double>()
        : fallback;
  };
  auto const multiply = [](Matrix const& a, Matrix const& b) {
    Matrix c{};
    for (int col = 0; col < 4; ++col) {
      for (int row = 0; row < 4; ++row) {
        for (int k = 0; k < 4; ++k) {
          c[col * 4 + row] += a[k * 4 + row] * b[col * 4 + k];
        }
      }
    }
    return c;
  };
  auto const local = [&number](picojson::value const& node) {
    Matrix m{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
    if (node.is<picojson::object>() && node.contains("matrix")) {
      for (size_t i = 0; i < 16; ++i) {
        m[i] = number(Field(node, "matrix"), i, m[i]);
      }
      return m;
    }
    double const x = number(Field(node, "rotation"), 0, 0),
                 y = number(Field(node, "rotation"), 1, 0),
                 z = number(Field(node, "rotation"), 2, 0),
                 w = number(Field(node, "rotation"), 3, 1);
    double const r[9] = {
        1 - 2 * (y * y + z * z),
        2 * (x * y + z * w),
        2 * (x * z - y * w),
        2 * (x * y - z * w),
        1 - 2 * (x * x + z * z),
        2 * (y * z + x * w),
        2 * (x * z + y * w),
        2 * (y * z - x * w),
        1 - 2 * (x * x + y * y)};
    for (int col = 0; col < 3; ++col) {
      double const s = number(Field(node, "scale"), col, 1);
      for (int row = 0; row < 3; ++row) {
        m[col * 4 + row] = r[col * 3 + row] * s;
      }
      m[12 + col] = number(Field(node, "translation"), col, 0);
    }
    return m;
  };
  picojson::value const& nodes = Field(json, "nodes");
  picojson::value const& meshes = Field(json, "meshes");
  picojson::value const& accessors = Field(json, "accessors");
  if (!nodes.is<picojson::array>() || !meshes.is<picojson::array>() ||
      !accessors.is<picojson::array>()) {
    return {};
  }
  auto const& nodeList = nodes.get<picojson::array>();
  std::map<size_t, size_t> parent;
  for (size_t i = 0; i < nodeList.size(); ++i) {
    picojson::value const& children = Field(nodeList[i], "children");
    if (children.is<picojson::array>()) {
      for (picojson::value const& c : children.get<picojson::array>()) {
        if (c.is<double>()) {
          parent[static_cast<size_t>(c.get<double>())] = i;
        }
      }
    }
  }
  double lo[3] = {1e30, 1e30, 1e30};
  double hi[3] = {-1e30, -1e30, -1e30};
  for (size_t i = 0; i < nodeList.size(); ++i) {
    picojson::value const& mesh = Field(nodeList[i], "mesh");
    if (!mesh.is<double>() ||
        static_cast<size_t>(mesh.get<double>()) >= meshes.get<picojson::array>().size()) {
      continue;
    }
    Matrix world = local(nodeList[i]);
    // At most one step per node, so that a file whose nodes loop does not hang the export.
    size_t steps = 0;
    for (auto it = parent.find(i); it != parent.end() && steps < nodeList.size();
         it = parent.find(it->second), ++steps) {
      world = multiply(local(nodeList[it->second]), world);
    }
    picojson::value const& primitives =
        Field(meshes.get<picojson::array>()[static_cast<size_t>(mesh.get<double>())], "primitives");
    if (!primitives.is<picojson::array>()) {
      continue;
    }
    for (picojson::value const& primitive : primitives.get<picojson::array>()) {
      picojson::value const& position = Field(Field(primitive, "attributes"), "POSITION");
      if (!position.is<double>() ||
          static_cast<size_t>(position.get<double>()) >= accessors.get<picojson::array>().size()) {
        continue;
      }
      picojson::value const& a =
          accessors.get<picojson::array>()[static_cast<size_t>(position.get<double>())];
      for (int c = 0; c < 8; ++c) {
        double const v[3] = {
            number(Field(a, c & 1 ? "max" : "min"), 0, 0),
            number(Field(a, c & 2 ? "max" : "min"), 1, 0),
            number(Field(a, c & 4 ? "max" : "min"), 2, 0)};
        for (int k = 0; k < 3; ++k) {
          double const w =
              world[k] * v[0] + world[4 + k] * v[1] + world[8 + k] * v[2] + world[12 + k];
          lo[k] = std::min(lo[k], w);
          hi[k] = std::max(hi[k], w);
        }
      }
    }
  }
  if (lo[0] > hi[0]) {
    return {};
  }
  std::vector<mochi::Real3> corners;
  for (int c = 0; c < 8; ++c) {
    double const x = c & 1 ? hi[0] : lo[0];
    double const y = c & 2 ? hi[1] : lo[1];
    double const z = c & 4 ? hi[2] : lo[2];
    // glTF Y up to Z up: (x, y, z) -> (x, -z, y), then the body's scale and placement.
    mochi::Real3 const zUp{
        static_cast<mochi::real>(x) * visual.scale[0],
        static_cast<mochi::real>(-z) * visual.scale[1],
        static_cast<mochi::real>(y) * visual.scale[2]};
    corners.push_back(visual.bodyFromModel.TransformPoint(zUp));
  }
  return corners;
}

std::pair<std::string, std::string> SplitId(std::string const& id);
std::set<std::string> ArticulatedActors(Bundle const& bundle);

// Which bodies FramedPoints frames.
enum class Framing { kAll, kRobots, kObjects };

// A body under kObjectSize across, moving or static (an obstacle, a target), is one of the task's
// objects; a larger one is the scene around them (a lab table, a bench, a bin).
constexpr double kObjectSize = 0.25; // [m]

// Whether @p p is in the box @p lo..@p hi (on its faces too, unless @p strict), in its first @p
// dims axes (2: its footprint).
bool InBox(
    mochi::Real3 const& p,
    mochi::Real3 const& lo,
    mochi::Real3 const& hi,
    int dims = 3,
    bool strict = false) {
  for (int k = 0; k < dims; ++k) {
    bool const in = strict ? (p[k] > lo[k] && p[k] < hi[k]) : (p[k] >= lo[k] && p[k] <= hi[k]);
    if (!in) {
      return false;
    }
  }
  return true;
}

// The scene's large bodies, by body: drawn (not parked, not an overlay), not a robot, and with a
// collision mesh at least kObjectSize across as the playlist starts (@p start). FramedPoints leaves
// out a task object that has landed in one; the default shot looks past them.
std::vector<bool> SceneBodies(
    Bundle const& bundle,
    std::vector<Placed> const& start,
    std::vector<bool> const& parked) {
  std::set<std::string> const articulated = ArticulatedActors(bundle);
  std::vector<bool> scene(bundle.bodies.size());
  for (size_t b = 0; b < bundle.bodies.size() && b < start.size(); ++b) {
    Body const& body = bundle.bodies[b];
    mochi::Real3 const size = start[b].hi - start[b].lo;
    scene[b] = !start[b].points.empty() && !parked[b] && body.layer.empty() &&
        !articulated.contains(SplitId(body.id).first) &&
        std::max({size[0], size[1], size[2]}) >= kObjectSize;
  }
  return scene;
}

// Every drawn body's points over @p samples but the parked ones (see ParkedBodies), the lab's goal
// ghosts' (an overlay draws the mesh of @p meshOf), and every corner of @p corners (per body, in
// its frame: a surface's bounds over its whole motion). With @p perSample, each sample's points go
// there instead, one list per sample, and the result is empty.
std::vector<mochi::Real3> FramedPoints(
    Bundle const& bundle,
    std::vector<std::vector<float>> const& meshes,
    std::vector<std::vector<mochi::Real3>> const& corners,
    std::vector<int> const& samples,
    std::vector<bool> const& parked,
    std::vector<size_t> const& meshOf,
    std::vector<std::vector<mochi::Real3>> const& modelBoxes,
    Framing framing,
    std::vector<std::vector<mochi::Real3>>* perSample = nullptr) {
  // Framing::kRobots: the robots. Framing::kObjects: the task's objects (bodies under kObjectSize
  // across) and the lab's goal. Larger bodies are the scene around them: a lab table, a bench, a
  // bin. Framing::kAll: every drawn body.
  std::set<std::string> const articulated = ArticulatedActors(bundle);
  std::vector<Placed> const start = PlaceBodies(bundle, meshes, 0);
  auto const isRobot = [&](size_t b) {
    return articulated.contains(SplitId(bundle.bodies[b].id).first);
  };
  auto const isObject = [&](size_t b) {
    if (isRobot(b)) {
      return false;
    }
    // Its size from its collision mesh, else (a model-only body) from its model's bounds.
    std::vector<mochi::Real3> const empty;
    std::vector<mochi::Real3> const& box = b < start.size() && !start[b].points.empty()
        ? start[b].points
        : (b < modelBoxes.size() ? modelBoxes[b] : empty);
    if (box.empty()) {
      return false;
    }
    mochi::Real3 lo;
    mochi::Real3 hi;
    GetBounds(box, lo, hi);
    mochi::Real3 const size = hi - lo;
    return std::max({size[0], size[1], size[2]}) < kObjectSize;
  };
  // Each body's kind, worked out once.
  std::vector<bool> robots(bundle.bodies.size());
  std::vector<bool> objects(bundle.bodies.size());
  for (size_t b = 0; b < bundle.bodies.size(); ++b) {
    robots[b] = isRobot(b);
    objects[b] = isObject(b);
  }
  auto const robot = [&](size_t b) { return b < robots.size() && robots[b]; };
  std::vector<bool> const sceneBodies =
      framing == Framing::kObjects ? SceneBodies(bundle, start, parked) : std::vector<bool>{};
  auto const object = [&](size_t b) { return b < objects.size() && objects[b]; };
  auto const framed = [&](size_t b) {
    return !parked[b] &&
        (framing == Framing::kAll || (framing == Framing::kRobots ? robot(b) : object(b)));
  };
  std::vector<mochi::Real3> points;
  std::vector<mochi::TransformRT> poses;
  for (int const sample : samples) {
    if (perSample != nullptr) {
      perSample->push_back(std::move(points));
      points.clear();
    }
    std::vector<Placed> const placed = PlaceBodies(bundle, meshes, sample);
    // The scene's large bodies now: a task object inside one (a thrown object that has landed in
    // the bin) is not framed then, so the shot stays on the hand and the object in flight.
    std::vector<size_t> scenery;
    if (framing == Framing::kObjects) {
      for (size_t b = 0; b < placed.size(); ++b) {
        if (b < sceneBodies.size() && sceneBodies[b]) {
          scenery.push_back(b);
        }
      }
    }
    auto const landed = [&](size_t b) {
      mochi::Real3 const center = 0.5_r * (placed[b].lo + placed[b].hi);
      return std::any_of(scenery.begin(), scenery.end(), [&](size_t s) {
        return s != b && InBox(center, placed[s].lo, placed[s].hi, 3, /*strict=*/true);
      });
    };
    for (size_t b = 0; b < placed.size(); ++b) {
      if (framed(b) && (framing != Framing::kObjects || placed[b].points.empty() || !landed(b))) {
        points.insert(points.end(), placed[b].points.begin(), placed[b].points.end());
      }
    }
    Cursor cursor;
    cursor.sampleA = cursor.sampleB = sample;
    GetBodyPoses(bundle, cursor, poses);
    // The lab's goal ghosts (lab/goals) are framed too, so that the goal shows; other overlays,
    // such as robot shadows, are not.
    for (size_t b = 0; b < meshOf.size() && framing != Framing::kRobots; ++b) {
      if (bundle.bodies[b].layer.starts_with(kGoalLayer)) {
        AddBodyPoints(meshes[meshOf[b]], poses[b], points);
      }
    }
    // A surface (a soft actor: a cloth, a dough) is what the task moves, whatever its size: it is
    // framed as an object, over its whole motion, unless it is parked.
    for (size_t b = 0; b < corners.size() && framing != Framing::kRobots; ++b) {
      if (b < parked.size() && parked[b]) {
        continue;
      }
      for (mochi::Real3 const& corner : corners[b]) {
        points.push_back(poses[b].TransformPoint(corner));
      }
    }
    // A body that draws a model but has no collision mesh, such as most links of a humanoid whose
    // feet alone collide, is framed by its model's bounds (its origin if they cannot be read). A
    // skin is drawn over its links, which are framed; its root (at a floating hand's actor origin,
    // which can be far from the hand) is not.
    for (size_t b = 0; b < meshes.size(); ++b) {
      Body const& body = bundle.bodies[b];
      if (body.layer.empty() && meshes[b].empty() && framed(b) && body.visual.tier == Tier::Model) {
        if (b < modelBoxes.size() && !modelBoxes[b].empty()) {
          for (mochi::Real3 const& corner : modelBoxes[b]) {
            points.push_back(poses[b].TransformPoint(corner));
          }
        } else {
          points.push_back(poses[b].GetTranslation());
        }
      }
    }
  }
  if (perSample != nullptr) {
    perSample->push_back(std::move(points));
    perSample->erase(perSample->begin()); // the empty list before the first sample
    return {};
  }
  return points;
}

// Whether the segment from @p from to @p to passes through the box @p lo..@p hi (slab test).
bool SegmentHitsBox(
    mochi::Real3 const& from,
    mochi::Real3 const& to,
    mochi::Real3 const& lo,
    mochi::Real3 const& hi) {
  double t0 = 0.0;
  double t1 = 1.0;
  for (int k = 0; k < 3; ++k) {
    double const d = to[k] - from[k];
    if (std::abs(d) < 1e-12) {
      if (from[k] < lo[k] || from[k] > hi[k]) {
        return false;
      }
      continue;
    }
    double a = (lo[k] - from[k]) / d;
    double b = (hi[k] - from[k]) / d;
    if (a > b) {
      std::swap(a, b);
    }
    t0 = std::max(t0, a);
    t1 = std::min(t1, b);
    if (t0 > t1) {
      return false;
    }
  }
  return true;
}

// A box the scene's large bodies (a lab table, a bin, a bench) take at one sample, which can hide
// the subject from a camera.
struct Blocker {
  int sample = 0;
  mochi::Real3 lo{0_r, 0_r, 0_r};
  mochi::Real3 hi{0_r, 0_r, 0_r};
};

// The shot a framing spec gives for @p robots (framed whole) and the subject @p perSample (its
// typical extent).
Shot FrameShot(
    ShotSpec const& spec,
    std::vector<mochi::Real3> const& robots,
    std::vector<std::vector<mochi::Real3>> const& perSample) {
  std::vector<mochi::Real3> points = robots;
  for (std::vector<mochi::Real3> const& sample : perSample) {
    points.insert(points.end(), sample.begin(), sample.end());
  }
  constexpr double kAspect = 16.0 / 9.0;
  Shot shot{.name = spec.name, .fovDeg = spec.fovDeg};
  double const azimuth = spec.azimuthDeg * M_PI / 180.0;
  double const elevation = std::clamp(spec.elevationDeg, 10.0, 60.0) * M_PI / 180.0;
  double const margin = spec.margin;
  if (points.empty()) {
    points.emplace_back(0_r, 0_r, 0_r);
  }
  mochi::Real3 const back{
      static_cast<mochi::real>(std::cos(elevation) * std::cos(azimuth)),
      static_cast<mochi::real>(std::cos(elevation) * std::sin(azimuth)),
      static_cast<mochi::real>(std::sin(elevation))};
  mochi::Real3 const right = mochi::Normalize(mochi::Cross(-back, mochi::Real3{0_r, 0_r, 1_r}));
  mochi::Real3 const up = mochi::Cross(right, -back);
  double const tanV = std::tan(0.5 * shot.fovDeg * M_PI / 180.0) / margin;
  double const tanH = tanV * kAspect;
  // Center the subject's typical extent across the image and in depth, then back off until the
  // points inside it fit. Typical: along each axis, from the kEnvelope quantile of the sampled
  // frames' lowest values to the (1 - kEnvelope) quantile of their highest, so that the whole
  // subject is framed as it usually is, and a rare moment (a tossed object, a wrist flip) does not
  // set the shot.
  constexpr double kEnvelope = 0.1;
  double ext[3][2] = {{0, 0}, {0, 0}, {0, 0}};
  for (int k = 0; k < 3; ++k) {
    mochi::Real3 const axis = k == 0 ? right : k == 1 ? up : back;
    std::vector<double> lows;
    std::vector<double> highs;
    for (std::vector<mochi::Real3> const& sample : perSample) {
      if (sample.empty()) {
        continue;
      }
      double lo = 1e30;
      double hi = -1e30;
      for (mochi::Real3 const& p : sample) {
        lo = std::min(lo, static_cast<double>(mochi::Dot(p, axis)));
        hi = std::max(hi, static_cast<double>(mochi::Dot(p, axis)));
      }
      lows.push_back(lo);
      highs.push_back(hi);
    }
    double lo = 1e30;
    double hi = -1e30;
    if (!lows.empty()) {
      std::sort(lows.begin(), lows.end());
      std::sort(highs.begin(), highs.end());
      auto const n = static_cast<double>(lows.size() - 1);
      lo = lows[static_cast<size_t>(std::lround(kEnvelope * n))];
      hi = highs[static_cast<size_t>(std::lround((1.0 - kEnvelope) * n))];
    }
    // The robots are framed whole, wherever they go.
    for (mochi::Real3 const& p : robots) {
      lo = std::min(lo, static_cast<double>(mochi::Dot(p, axis)));
      hi = std::max(hi, static_cast<double>(mochi::Dot(p, axis)));
    }
    if (lo > hi) { // nothing framed: the first point (the origin stands in for none)
      lo = hi = points.empty() ? 0.0 : static_cast<double>(mochi::Dot(points.front(), axis));
    }
    ext[k][0] = lo;
    ext[k][1] = hi;
  }
  shot.target = static_cast<mochi::real>(0.5 * (ext[0][0] + ext[0][1])) * right +
      static_cast<mochi::real>(0.5 * (ext[1][0] + ext[1][1])) * up +
      static_cast<mochi::real>(0.5 * (ext[2][0] + ext[2][1])) * back;
  double distance = 0.05;
  for (mochi::Real3 const& point : points) {
    double const along[3] = {
        mochi::Dot(point, right), mochi::Dot(point, up), mochi::Dot(point, back)};
    bool inside = true;
    for (int k = 0; k < 3; ++k) {
      inside = inside && along[k] >= ext[k][0] - 1e-9 && along[k] <= ext[k][1] + 1e-9;
    }
    if (!inside) {
      continue;
    }
    mochi::Real3 const p = point - shot.target;
    double const depth = mochi::Dot(p, back); // toward the camera
    distance = std::max(distance, depth + std::abs(mochi::Dot(p, right)) / tanH);
    distance = std::max(distance, depth + std::abs(mochi::Dot(p, up)) / tanV);
  }
  // The least height the shot shows at what it frames: subjectFill times the subject's height (its
  // image-plane extent, the width read as a height at the aspect), between minHeight and minWidth.
  double const subject = std::max(ext[1][1] - ext[1][0], (ext[0][1] - ext[0][0]) / kAspect);
  // minHeight wins over minWidth when a shots file sets them the other way round.
  double const leastHeight =
      std::max(spec.minHeight, std::min(spec.subjectFill * subject, spec.minWidth / kAspect));
  distance = std::max(distance, 0.5 * leastHeight / std::tan(0.5 * shot.fovDeg * M_PI / 180.0));
  shot.eye = shot.target + static_cast<mochi::real>(distance) * back;
  return shot;
}

// The default shot: from the standard direction (azimuth spec.azimuthDeg) if it suits, else from
// the nearest direction around it (kAzimuthSteps, alternating sides) that does, else the least
// hidden one. A direction suits when the scene's large bodies hide at most kHiddenShare of the
// subject's points from its eye, and none of them beside the robots (a bin; not a table under
// them, whose footprint holds the robots' middle) is nearer the eye than the robots' middle: the
// hand reads in front, with the bin behind it.
Shot FrameUnhidden(
    ShotSpec const& spec,
    std::vector<mochi::Real3> const& robots,
    std::vector<std::vector<mochi::Real3>> const& objects,
    std::vector<Blocker> const& blockers,
    std::vector<int> const& samples) {
  constexpr double kHiddenShare = 0.05;
  constexpr double kShrink = 0.01; // [m] a point resting on a body's top is not hidden by it
  constexpr std::array<double, 9> kAzimuthSteps = {0, 25, -25, 50, -50, 75, -75, 100, -100};
  // Each sample's blockers, so that a point is checked only against its own sample's.
  std::map<int, std::vector<Blocker>> bySample;
  for (Blocker const& blocker : blockers) {
    bySample[blocker.sample].push_back(blocker);
  }
  std::vector<Blocker> const none;
  auto const blockersOf = [&](int sample) -> std::vector<Blocker> const& {
    if (sample < 0) {
      return blockers;
    }
    auto const it = bySample.find(sample);
    return it == bySample.end() ? none : it->second;
  };
  mochi::Real3 middle{0_r, 0_r, 0_r};
  for (mochi::Real3 const& p : robots) {
    middle = middle + p;
  }
  if (!robots.empty()) {
    middle = (1_r / static_cast<mochi::real>(robots.size())) * middle;
  }
  Shot best;
  double bestHidden = 2.0;
  for (double const step : kAzimuthSteps) {
    ShotSpec turned = spec;
    turned.azimuthDeg = spec.azimuthDeg + step;
    Shot const shot = FrameShot(turned, robots, objects);
    size_t checked = 0;
    size_t hidden = 0;
    auto const check = [&](mochi::Real3 const& p, int sample) {
      ++checked;
      for (Blocker const& blocker : blockersOf(sample)) {
        auto const r = static_cast<mochi::real>(kShrink);
        mochi::Real3 const shrink{r, r, r};
        mochi::Real3 const lo = blocker.lo + shrink;
        mochi::Real3 const hi = blocker.hi - shrink;
        // A point in or on the body (resting on a table, inside a bin) is not hidden behind it.
        if (!InBox(p, lo, hi) && SegmentHitsBox(shot.eye, p, lo, hi)) {
          ++hidden;
          return;
        }
      }
    };
    for (size_t i = 0; i < objects.size(); ++i) {
      for (mochi::Real3 const& p : objects[i]) {
        check(p, i < samples.size() ? static_cast<int>(i) : -1);
      }
    }
    // The robots' points over the whole playlist, against the blockers of the first sample.
    size_t const stride = std::max<size_t>(1, robots.size() / 4000);
    for (size_t i = 0; i < robots.size(); i += stride) {
      check(robots[i], blockers.empty() ? -1 : blockers.front().sample);
    }
    double const share =
        checked == 0 ? 0.0 : static_cast<double>(hidden) / static_cast<double>(checked);
    if (share < bestHidden) {
      bestHidden = share;
      best = shot;
    }
    bool moverInFront = false;
    if (!robots.empty()) {
      mochi::Real3 const view = mochi::Normalize(shot.target - shot.eye);
      double const robotDepth = mochi::Dot(middle - shot.eye, view);
      moverInFront = std::any_of(blockers.begin(), blockers.end(), [&](Blocker const& blocker) {
        return !InBox(middle, blocker.lo, blocker.hi, 2) &&
            mochi::Dot(0.5_r * (blocker.lo + blocker.hi) - shot.eye, view) < robotDepth;
      });
    }
    if (share <= kHiddenShare && !moverInFront) {
      return shot;
    }
  }
  return best;
}

// Body @p id's actor and link: "<actor>" or "<actor>/links/<nested link path>".
std::pair<std::string, std::string> SplitId(std::string const& id) {
  constexpr std::string_view kLinks = "/links/";
  size_t const at = id.find(kLinks);
  return at == std::string::npos ? std::pair{id, std::string{}}
                                 : std::pair{id.substr(0, at), id.substr(at + kLinks.size())};
}

// The actors with links (a bot, say).
std::set<std::string> ArticulatedActors(Bundle const& bundle) {
  std::set<std::string> actors;
  for (Body const& body : bundle.bodies) {
    auto const [actor, link] = SplitId(body.id);
    if (!link.empty() && body.layer.empty()) {
      actors.insert(actor);
    }
  }
  return actors;
}

// A body floating less than this above another rests on it [m].
constexpr double kGap = 0.02;
// Each episode's end holds this long before the next cuts in [s].
constexpr double kHoldSec = 0.5;

// A line for each of the @p robots (their actors' entities) whose fixed base (its static bodies)
// has no support in the recording: from the ground up, static bodies support the ones whose bounds
// they touch, and the rest of their own actor. Bounds, not shapes: a wide body can seem to support
// what is only between its parts. Nothing is drawn under such a base.
std::vector<std::string> UnsupportedBases(
    Bundle const& bundle,
    std::vector<std::vector<float>> const& meshes,
    std::vector<std::vector<mochi::Real3>> const& modelBoxes,
    std::set<std::string> const& robots,
    double groundHeight) {
  std::vector<Placed> const start = PlaceBodies(bundle, meshes, 0, modelBoxes);
  std::vector<std::string> actors(start.size());
  std::vector<size_t> open; // The static bodies without a support so far.
  std::vector<size_t> held;
  for (size_t b = 0; b < start.size(); ++b) {
    actors[b] = SplitId(bundle.bodies[b].id).first;
    if (bundle.bodies[b].isStatic && !start[b].points.empty()) {
      (start[b].lo[2] <= groundHeight + kGap ? held : open).push_back(b);
    }
  }
  for (size_t i = 0; i < held.size(); ++i) {
    size_t const by = held[i];
    auto const touches = [&](size_t b) {
      bool touching = true;
      for (int axis = 0; axis < 3; ++axis) {
        touching = touching && start[b].lo[axis] <= start[by].hi[axis] + kGap &&
            start[by].lo[axis] <= start[b].hi[axis] + kGap;
      }
      return touching || actors[b] == actors[by];
    };
    auto const rest =
        std::stable_partition(open.begin(), open.end(), [&](size_t b) { return !touches(b); });
    held.insert(held.end(), rest, open.end());
    open.erase(rest, open.end());
  }
  std::map<std::string, double> unsupported; // By actor, its base's height over the ground.
  for (size_t const b : open) {
    if (robots.contains(kWorld + actors[b])) {
      double const height = start[b].lo[2] - groundHeight;
      double& lowest = unsupported.try_emplace(actors[b], height).first->second;
      lowest = std::min(lowest, height);
    }
  }
  std::vector<std::string> notes;
  for (auto const& [actor, height] : unsupported) {
    std::ostringstream note;
    note << actor << ": no support found for its fixed base, " << std::fixed << std::setprecision(2)
         << height << " m above the recording's ground";
    notes.push_back(note.str());
  }
  return notes;
}

// Body @p b's pose at sample @p sample.
mochi::TransformRT PoseAt(Bundle const& bundle, size_t b, size_t sample) {
  Body const& body = bundle.bodies[b];
  return body.isStatic
      ? body.staticPose
      : PoseFromFloats(
            bundle.poses.data() + (sample * bundle.numTracks + body.track) * kPoseFloats);
}

// A binary glTF of @p triangles (x y z per vertex, three per triangle, Z up) in one flat material
// of
// @p color (linear RGB), written Y up as glTF wants (the viewers turn it back to Z up).
std::vector<char> TrianglesToGlb(
    std::vector<float> const& triangles,
    std::array<float, 3> const& color) {
  size_t const n = triangles.size() / 3;
  std::vector<float> positions(3 * n);
  std::vector<float> normals(3 * n);
  float lo[3] = {
      std::numeric_limits<float>::max(),
      std::numeric_limits<float>::max(),
      std::numeric_limits<float>::max()};
  float hi[3] = {-lo[0], -lo[1], -lo[2]};
  for (size_t t = 0; t + 2 < n; t += 3) {
    float const* const a = &triangles[3 * t];
    float const* const b = a + 3;
    float const* const c = a + 6;
    float const u[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]};
    float const v[3] = {c[0] - a[0], c[1] - a[1], c[2] - a[2]};
    float nz[3] = {u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]};
    float const len = std::sqrt(nz[0] * nz[0] + nz[1] * nz[1] + nz[2] * nz[2]);
    for (float& x : nz) {
      x = len > 0.0f ? x / len : 0.0f;
    }
    for (size_t k = 0; k < 3; ++k) {
      float const* const p = &triangles[3 * (t + k)];
      float const y[3] = {p[0], p[2], -p[1]};
      for (int i = 0; i < 3; ++i) {
        positions[3 * (t + k) + i] = y[i];
        lo[i] = std::min(lo[i], y[i]);
        hi[i] = std::max(hi[i], y[i]);
      }
      normals[3 * (t + k) + 0] = nz[0];
      normals[3 * (t + k) + 1] = nz[2];
      normals[3 * (t + k) + 2] = -nz[1];
    }
  }
  size_t const bytes = positions.size() * sizeof(float);
  std::ostringstream json;
  json << R"({"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"mesh":0}],)"
       << R"("meshes":[{"primitives":[{"attributes":{"POSITION":0,"NORMAL":1},"material":0}]}],)"
       << R"("materials":[{"pbrMetallicRoughness":{"baseColorFactor":[)" << color[0] << ","
       << color[1] << "," << color[2]
       << R"(,1],"metallicFactor":0,"roughnessFactor":0.55},"doubleSided":true}],)"
       << R"("buffers":[{"byteLength":)" << 2 * bytes << "}],"
       << R"("bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":)" << bytes
       << R"(},{"buffer":0,"byteOffset":)" << bytes << R"(,"byteLength":)" << bytes << "}],"
       << R"("accessors":[{"bufferView":0,"componentType":5126,"count":)" << n
       << R"(,"type":"VEC3","min":[)" << lo[0] << "," << lo[1] << "," << lo[2] << R"(],"max":[)"
       << hi[0] << "," << hi[1] << "," << hi[2]
       << R"(]},{"bufferView":1,"componentType":5126,"count":)" << n << R"(,"type":"VEC3"}]})";
  std::string text = json.str();
  text.append((4 - text.size() % 4) % 4, ' ');
  auto const u32 = [](std::vector<char>& out, uint32_t value) {
    for (int i = 0; i < 4; ++i) {
      out.push_back(static_cast<char>((value >> (8 * i)) & 0xff));
    }
  };
  std::vector<char> glb;
  u32(glb, 0x46546C67);
  u32(glb, 2);
  u32(glb, static_cast<uint32_t>(12 + 8 + text.size() + 8 + 2 * bytes));
  u32(glb, static_cast<uint32_t>(text.size()));
  u32(glb, 0x4E4F534A);
  glb.insert(glb.end(), text.begin(), text.end());
  u32(glb, static_cast<uint32_t>(2 * bytes));
  u32(glb, 0x004E4942);
  char const* const p = reinterpret_cast<char const*>(positions.data());
  glb.insert(glb.end(), p, p + bytes);
  char const* const q = reinterpret_cast<char const*>(normals.data());
  glb.insert(glb.end(), q, q + bytes);
  return glb;
}

// Draws @p standIn (see SceneStandIn) in @p bundle as body @p id on a room floor at @p floorZ, or
// returns false with @p note set; true with no note when no body matches.
bool AddStandIn(
    SceneStandIn const& standIn,
    fs::path const& folder,
    std::string const& id,
    double floorZ,
    size_t numWorldBodies,
    std::vector<std::vector<float>> const& meshes,
    AssetWriter& assets,
    Bundle& bundle,
    std::string& note) {
  // A part this far off its place on the carrier is no part of one rigid fixture [m].
  constexpr double kRigid = 1e-4;
  // A part turned this far from its place on the carrier is no part of one rigid fixture [rad].
  constexpr double kRigidAngle = 1e-3;
  std::vector<size_t> parts;
  for (size_t b = 0; b < numWorldBodies; ++b) {
    if (!standIn.bodies.empty() && bundle.bodies[b].id.starts_with(standIn.bodies) &&
        bundle.bodies[b].layer.empty() && !meshes[b].empty()) {
      parts.push_back(b);
    }
  }
  if (parts.empty()) {
    return true;
  }
  bool const exact = standIn.fit == "exact";
  bool const tabletop = standIn.fit == "tabletop";
  bool const rimFit = standIn.fit == "rim";
  if (standIn.fit == "hide") {
    for (size_t const b : parts) {
      bundle.bodies[b].visual = Visual{};
    }
    note = standIn.bodies + ": hidden (" + std::to_string(parts.size()) + " bodies)";
    return true;
  }
  if (!exact && !tabletop && !rimFit && standIn.fit != "bounds") {
    note = standIn.bodies + ": unknown fit " + standIn.fit;
    return false;
  }
  if (exact ? standIn.color.size() != 3
            : standIn.modelLo.size() != 3 || standIn.modelHi.size() != 3 || standIn.model.empty()) {
    note = standIn.bodies + ": a stand-in needs " +
        (exact ? "a color" : "a model, modelLo and modelHi");
    return false;
  }
  if (tabletop && (parts.size() != 1 || !bundle.bodies[parts[0]].isStatic)) {
    note = standIn.bodies + ": a tabletop stand-in needs one static body: none";
    return false;
  }
  size_t const carrier = parts.front();
  mochi::TransformRT const start = PoseAt(bundle, carrier, 0);
  constexpr mochi::real kBig = std::numeric_limits<mochi::real>::max();
  mochi::Real3 lo{kBig, kBig, kBig};
  mochi::Real3 hi{-kBig, -kBig, -kBig};
  std::vector<float> triangles; // on the carrier
  size_t const numSamples = bundle.times.size();
  for (size_t const b : parts) {
    mochi::TransformRT const onCarrier = mochi::Invert(start) * PoseAt(bundle, b, 0);
    for (size_t v = 0; v + 2 < meshes[b].size(); v += 3) {
      mochi::Real3 const p =
          onCarrier.TransformPoint(mochi::Real3{meshes[b][v], meshes[b][v + 1], meshes[b][v + 2]});
      for (int k = 0; k < 3; ++k) {
        lo[k] = std::min(lo[k], p[k]);
        hi[k] = std::max(hi[k], p[k]);
        triangles.push_back(static_cast<float>(p[k]));
      }
    }
    for (size_t s = 0; s < numSamples; s += std::max<size_t>(1, numSamples / 50)) {
      mochi::TransformRT const now =
          mochi::Invert(PoseAt(bundle, carrier, s)) * PoseAt(bundle, b, s);
      mochi::Real3 const off = now.GetTranslation() - onCarrier.GetTranslation();
      // The part's turn relative to the carrier since the first sample: |w| of the relative
      // quaternion is cos(angle / 2).
      mochi::Quaternion const turn = now.GetRotation() * onCarrier.GetRotation().GetConjugate();
      double const w = std::min(1.0, std::abs(double{turn.ToReal4()[3]}));
      if (std::sqrt(double{off[0]} * off[0] + double{off[1]} * off[1] + double{off[2]} * off[2]) >
              kRigid ||
          2.0 * std::acos(w) > kRigidAngle) {
        note = standIn.bodies + ": its bodies move apart: no stand-in";
        return false;
      }
    }
  }
  Body body;
  body.id = id;
  body.isStatic = bundle.bodies[carrier].isStatic;
  body.staticPose = bundle.bodies[carrier].staticPose;
  body.track = bundle.bodies[carrier].track;
  body.visual.tier = Tier::Model;
  if (exact) {
    body.visual.source = "collision of " + standIn.bodies + "*";
    body.visual.asset = assets.Add(
        TrianglesToGlb(
            triangles,
            {static_cast<float>(standIn.color[0]),
             static_cast<float>(standIn.color[1]),
             static_cast<float>(standIn.color[2])}),
        ".glb");
  } else {
    fs::path const model = (folder / standIn.model).lexically_normal();
    std::vector<char> const bytes = ReadBytes(model.string());
    if (bytes.empty()) {
      note = standIn.bodies + ": cannot read " + model.string() + ": no stand-in";
      return false;
    }
    double const size[3] = {
        standIn.modelHi[0] - standIn.modelLo[0],
        standIn.modelHi[1] - standIn.modelLo[1],
        standIn.modelHi[2] - standIn.modelLo[2]};
    if (!(size[0] > 0.0 && size[1] > 0.0 && size[2] > 0.0)) {
      note = standIn.bodies + ": its model bounds are empty: no stand-in";
      return false;
    }
    double scale[3];
    double offset[3];
    if (tabletop) {
      // The room floor in the table's frame (it stands upright: static, its z axis up).
      double const floor = floorZ - start.GetTranslation()[2];
      // No moving body may enter the space under the tabletop, where the legs and rails draw.
      for (size_t b = 0; b < numWorldBodies; ++b) {
        Body const& other = bundle.bodies[b];
        if (other.isStatic || !other.layer.empty() || meshes[b].empty()) {
          continue;
        }
        for (size_t s = 0; s < numSamples; s += 2) {
          mochi::TransformRT const onTable = mochi::Invert(start) * PoseAt(bundle, b, s);
          for (size_t v = 0; v + 2 < meshes[b].size(); v += 3) {
            mochi::Real3 const p = onTable.TransformPoint(
                mochi::Real3{meshes[b][v], meshes[b][v + 1], meshes[b][v + 2]});
            if (p[0] > lo[0] && p[0] < hi[0] && p[1] > lo[1] && p[1] < hi[1] &&
                p[2] > floor + 0.005 && p[2] < lo[2] - 0.01) {
              note = standIn.bodies + ": " + other.id + " passes under the table: no stand-in";
              return false;
            }
          }
        }
      }
      scale[0] = (hi[0] - lo[0]) / size[0];
      scale[1] = (hi[1] - lo[1]) / size[1];
      scale[2] = (hi[2] - floor) / size[2];
      offset[0] = lo[0] - scale[0] * standIn.modelLo[0];
      offset[1] = lo[1] - scale[1] * standIn.modelLo[1];
      offset[2] = floor - scale[2] * standIn.modelLo[2];
    } else if (rimFit) {
      // One scale, so the model's widest half-width matches theirs; centred, on their bottom.
      double const s = std::max(hi[0] - lo[0], hi[1] - lo[1]) / std::max(size[0], size[1]);
      scale[0] = scale[1] = scale[2] = s;
      offset[0] = 0.5 * (lo[0] + hi[0]) - s * 0.5 * (standIn.modelLo[0] + standIn.modelHi[0]);
      offset[1] = 0.5 * (lo[1] + hi[1]) - s * 0.5 * (standIn.modelLo[1] + standIn.modelHi[1]);
      offset[2] = lo[2] - s * standIn.modelLo[2];
    } else {
      double const across = 0.5 * ((hi[0] - lo[0]) / size[0] + (hi[1] - lo[1]) / size[1]);
      scale[0] = scale[1] = across;
      scale[2] = (hi[2] - lo[2]) / size[2];
      offset[0] = 0.5 * (lo[0] + hi[0]) - across * 0.5 * (standIn.modelLo[0] + standIn.modelHi[0]);
      offset[1] = 0.5 * (lo[1] + hi[1]) - across * 0.5 * (standIn.modelLo[1] + standIn.modelHi[1]);
      offset[2] = lo[2] - scale[2] * standIn.modelLo[2];
    }
    body.visual.source = model.generic_string();
    body.visual.asset = assets.Add(bytes, model.extension().string());
    body.visual.scale = {
        static_cast<mochi::real>(scale[0]),
        static_cast<mochi::real>(scale[1]),
        static_cast<mochi::real>(scale[2])};
    body.visual.bodyFromModel = mochi::TransformRT(
        mochi::Real3{
            static_cast<mochi::real>(offset[0]),
            static_cast<mochi::real>(offset[1]),
            static_cast<mochi::real>(offset[2])});
  }
  for (size_t const b : parts) {
    // Its collision mesh stays, for the collision view.
    bundle.bodies[b].visual = Visual{};
  }
  bundle.bodies.push_back(std::move(body));
  note = standIn.bodies + ": drawn as " +
      (exact ? std::string("its collision shape") : fs::path(standIn.model).filename().string()) +
      " (" + standIn.fit + ", " + std::to_string(parts.size()) + " bodies)";
  return true;
}

// The scene table for labs that stay internal, under the SuperDex folder: read only when it is
// there and the public table (kSceneTable) does not stage the lab. Its paths are relative to it.
constexpr char const* kInternalSceneTable = "assets/tasks/internal/render_scenes.json";

// Draws the render-only scene @p options asks for (README.md, "Scenes") in @p bundle: each of its
// prefab's actors as a static Model body "render_scene.<scene>/<actor>", the room's origin on @p
// base facing +X and its floor floorAboveGround over the ground, which drops by the lab's
// floorBelowGround. A scene that cannot be drawn is left out and @p notes say why: no export fails
// over its scene.
void AddScene(
    ExportOptions const& options,
    std::string const& superdexRoot,
    std::string const& lab,
    mochi::Real3 const& base,
    size_t numWorldBodies,
    std::vector<std::vector<float>> const& meshes,
    AssetWriter& assets,
    Bundle& bundle,
    std::vector<std::string>& notes) {
  if (options.scene == "none") {
    return;
  }
  bool const automatic = options.scene == "auto";
  fs::path tablePath = !options.sceneTable.empty() ? fs::path(options.sceneTable)
      : superdexRoot.empty()                       ? fs::path()
                                                   : fs::path(superdexRoot) / kSceneTable;
  std::error_code ignored;
  // A lab the public table does not stage may be in the internal one, when that is there.
  if (options.sceneTable.empty() && !superdexRoot.empty() && !lab.empty()) {
    fs::path const internal = fs::path(superdexRoot) / kInternalSceneTable;
    SceneTable publicTable;
    SceneTable internalTable;
    std::string unread;
    bool const inPublic = fs::exists(tablePath, ignored) &&
        LoadSceneTable(tablePath.string(), publicTable, unread) &&
        FindSceneLab(publicTable, lab) != nullptr;
    if (!inPublic && fs::exists(internal, ignored) &&
        LoadSceneTable(internal.string(), internalTable, unread) &&
        FindSceneLab(internalTable, lab) != nullptr) {
      tablePath = internal;
    }
  }
  if (tablePath.empty() || !fs::exists(tablePath, ignored)) {
    if (!automatic) {
      notes.push_back("scene " + options.scene + ": no scene table at " + tablePath.string());
    }
    return;
  }
  SceneTable table;
  std::string error;
  if (!LoadSceneTable(tablePath.string(), table, error)) {
    notes.push_back("scene: " + error);
    return;
  }
  std::string name = automatic ? std::string{} : options.scene;
  double floorBelowGround = 0.0;
  SceneLab const* staging = nullptr;
  for (SceneLab const& entry : table.labs) {
    if (!lab.empty() && IsSceneLab(lab, entry.lab) && (automatic || entry.scene == name)) {
      name = entry.scene;
      floorBelowGround = entry.floorBelowGround;
      staging = &entry;
      break;
    }
  }
  if (name.empty()) {
    return;
  }
  auto const spec = std::find_if(
      table.scenes.begin(), table.scenes.end(), [&](SceneSpec const& s) { return s.name == name; });
  if (spec == table.scenes.end()) {
    notes.push_back("scene " + name + ": not in " + tablePath.string());
    return;
  }
  fs::path const prefabPath = (tablePath.parent_path() / spec->prefab).lexically_normal();
  ScenePrefab prefab;
  if (!LoadScenePrefab(prefabPath.string(), prefab, error)) {
    notes.push_back("scene " + name + ": " + error);
    return;
  }
  std::vector<Body> bodies;
  bool const staged = staging != nullptr && staging->floorZ.has_value();
  double const ground = staged ? *staging->floorZ : bundle.stage.groundHeight - floorBelowGround;
  bool const roomPlaced = staging != nullptr && staging->roomOrigin.size() == 2;
  mochi::Real3 const origin{
      roomPlaced ? static_cast<mochi::real>(staging->roomOrigin[0]) : base[0],
      roomPlaced ? static_cast<mochi::real>(staging->roomOrigin[1]) : base[1],
      static_cast<mochi::real>(ground + spec->floorAboveGround)};
  // Each model's bytes, read once: whether it can be read decides whether the scene is drawn.
  std::map<std::string, std::vector<char>> files;
  auto const readable = [&files](std::string const& model) {
    auto [it, added] = files.try_emplace(model);
    if (added) {
      it->second = ReadBytes(model);
    }
    return !it->second.empty();
  };
  std::vector<SceneModel> models;
  std::string placeNote;
  if (!PlaceSceneModels(
          name,
          staging,
          prefab,
          tablePath.parent_path().string(),
          prefabPath.parent_path().string(),
          origin,
          readable,
          models,
          placeNote)) {
    notes.push_back(placeNote);
    return;
  }
  for (SceneModel const& model : models) {
    Body body;
    body.id = model.id;
    body.isStatic = true;
    body.staticPose = model.pose;
    body.visual.tier = Tier::Model;
    body.visual.source = model.file;
    body.visual.asset = assets.Add(files[model.file], fs::path(model.file).extension().string());
    if (model.scale.has_value()) {
      body.visual.scale = *model.scale;
    }
    bodies.push_back(std::move(body));
  }
  // The stage without the scene, for a barebones view (StripScene): its ground, and what each
  // recorded body drew before stand-ins and staging hide it.
  SceneBase withoutScene{.groundHeight = bundle.stage.groundHeight};
  std::vector<Visual> drawnBefore;
  drawnBefore.reserve(numWorldBodies);
  for (size_t b = 0; b < numWorldBodies; ++b) {
    drawnBefore.push_back(bundle.bodies[b].visual);
  }
  for (SceneStandIn const& standIn : spec->standIns) {
    std::string note;
    std::string tail = standIn.bodies;
    while (!tail.empty() && tail.back() == '.') {
      tail.pop_back();
    }
    AddStandIn(
        standIn,
        tablePath.parent_path(),
        "render_scene." + name + "/stand_in/" + tail,
        ground + spec->floorAboveGround,
        numWorldBodies,
        meshes,
        assets,
        bundle,
        note);
    if (!note.empty()) {
      notes.push_back("scene " + name + ": " + note);
    }
  }
  for (size_t b = 0; staging != nullptr && b < numWorldBodies; ++b) {
    for (std::string const& prefix : staging->hide) {
      if (!prefix.empty() && bundle.bodies[b].id.starts_with(prefix) &&
          bundle.bodies[b].layer.empty()) {
        bundle.bodies[b].visual = Visual{};
      }
    }
  }
  bundle.stage.groundHeight = ground;
  for (size_t b = 0; b < numWorldBodies; ++b) {
    Visual const& before = drawnBefore[b];
    Visual const& now = bundle.bodies[b].visual;
    if (now.tier != before.tier || now.asset != before.asset || now.source != before.source) {
      withoutScene.hidden.push_back({.body = bundle.bodies[b].id, .visual = before});
    }
  }
  bundle.stage.renderScene = name;
  bundle.stage.sceneBase = std::move(withoutScene);
  bundle.bodies.insert(
      bundle.bodies.end(),
      std::make_move_iterator(bodies.begin()),
      std::make_move_iterator(bodies.end()));
  notes.push_back(
      "scene " + name + ": " + std::to_string(prefab.actors.articulated.size()) +
      " render-only bodies" +
      (floorBelowGround > 0.0
           ? ", room floor " + std::to_string(floorBelowGround) + " m under the hand"
           : std::string{}));
}

// A static body this far below every articulated body and every moving body is parked [m].
constexpr double kParkedBelow = 2.0;

// Per body: whether the lab parks it out of the way, such as an unused obstacle it keeps at -5 m: a
// static body, not a robot's, whose top stays more than kParkedBelow under the lowest point of the
// articulated bodies wherever they go and of every moving body as the playlist starts. A parked
// body places no ground and is not framed.
std::vector<bool> ParkedBodies(
    Bundle const& bundle,
    std::vector<std::vector<float>> const& meshes,
    std::vector<std::vector<mochi::Real3>> const& modelBoxes) {
  std::set<std::string> const articulated = ArticulatedActors(bundle);
  int const numSamples = static_cast<int>(bundle.times.size());
  std::optional<double> lowest;
  for (int s = 0; s < numSamples; s += std::max(1, numSamples / kGroundSamples)) {
    std::vector<Placed> const placed = PlaceBodies(bundle, meshes, s);
    for (size_t b = 0; b < placed.size(); ++b) {
      bool const counts = articulated.contains(SplitId(bundle.bodies[b].id).first) ||
          (s == 0 && !bundle.bodies[b].isStatic);
      if (!placed[b].points.empty() && counts) {
        lowest = std::min(lowest.value_or(placed[b].lo[2]), double{placed[b].lo[2]});
      }
    }
  }
  std::vector<bool> parked(bundle.bodies.size(), false);
  if (!lowest.has_value()) {
    return parked;
  }
  std::vector<Placed> const start = PlaceBodies(bundle, meshes, 0, modelBoxes);
  for (size_t b = 0; b < start.size(); ++b) {
    Body const& body = bundle.bodies[b];
    parked[b] = body.isStatic && !articulated.contains(SplitId(body.id).first) &&
        !start[b].points.empty() && start[b].hi[2] < *lowest - kParkedBelow;
  }
  return parked;
}

// The stage's ground: the top of a floor (a static body at least 1 m wide whose top everything
// else drawn is above as the playlist starts, or rises through), which is then not drawn. A
// tabletop is no floor, since its stand goes below it. Else under the articulated bodies wherever
// they go and under everything else as it starts (an object that falls off a floating hand may go
// through it), at 0 or lower.
double PlaceGround(
    Bundle& bundle,
    std::vector<std::vector<float>>& meshes,
    std::vector<std::vector<mochi::Real3>> const& modelBoxes,
    std::vector<bool> const& parked) {
  constexpr double kMinFloor = 1.0; // [m]
  std::vector<Placed> const start = PlaceBodies(bundle, meshes, 0, modelBoxes);
  int floor = -1;
  for (size_t f = 0; f < start.size(); ++f) {
    Placed const& p = start[f];
    // A soft body (a mat) deforms though its root stays put: it is no floor.
    bool isFloor = bundle.bodies[f].isStatic && bundle.bodies[f].visual.tier != Tier::Surface &&
        !parked[f] && !meshes[f].empty() && p.hi[0] - p.lo[0] >= kMinFloor &&
        p.hi[1] - p.lo[1] >= kMinFloor && (floor < 0 || p.hi[2] < start[floor].hi[2]);
    for (size_t b = 0; isFloor && b < start.size(); ++b) {
      // A static body that rises through the floor, such as a table whose legs a lab sinks into
      // it, stands on it too. One that is only drawn and wider is the frame around a tabletop.
      bool const risesThrough = bundle.bodies[b].isStatic && start[b].hi[2] > p.hi[2] + kGap &&
          (!meshes[b].empty() ||
           (InBox(start[b].lo, p.lo, p.hi, 2) && InBox(start[b].hi, p.lo, p.hi, 2)));
      isFloor = b == f || start[b].points.empty() || parked[b] ||
          start[b].lo[2] >= p.hi[2] - kGap || risesThrough;
    }
    floor = isFloor ? static_cast<int>(f) : floor;
  }
  if (floor >= 0) {
    Body& body = bundle.bodies[floor];
    body.visual = Visual{};
    body.collision.clear();
    meshes[floor].clear();
    return start[floor].hi[2];
  }
  std::set<std::string> const articulated = ArticulatedActors(bundle);
  int const numSamples = static_cast<int>(bundle.times.size());
  double ground = 0.0;
  for (int s = 0; s < numSamples; s += std::max(1, numSamples / kGroundSamples)) {
    std::vector<Placed> const placed = PlaceBodies(bundle, meshes, s, modelBoxes);
    for (size_t b = 0; b < placed.size(); ++b) {
      if (!placed[b].points.empty() && !parked[b] &&
          (s == 0 || articulated.contains(SplitId(bundle.bodies[b].id).first))) {
        ground = std::min(ground, static_cast<double>(placed[b].lo[2]));
      }
    }
  }
  return ground;
}

// A soft or rod actor's recorded surface (@p entity, "world/<id>/surface") over @p recordings as a
// Surface visual: a keyframe at each sample where its latest recorded row changes, at each
// episode's first, and where a hold ends; its vertices quantized in their bounds over every
// keyframe, whose corners, in the body's frame, are @p outCorners.
bool AddSurface(
    std::vector<Recording> const& recordings,
    std::vector<Episode> const& episodes,
    std::string const& entity,
    AssetWriter& assets,
    Visual& visual,
    std::vector<mochi::Real3>& outCorners,
    std::string& error) {
  mochi::Error status;
  std::vector<uint32_t> const triangles =
      recordings.front().reader->ReadStaticIndices(entity, kTriangles, status);
  std::vector<double> keyframes;
  DeformingSurface surface;
  size_t numValues = 0;
  for (size_t r = 0; r < recordings.size(); ++r) {
    rec::ScalarRows const rows = recordings[r].reader->ReadScalars(entity, kVertices, status);
    if (!status.IsOK() || rows.GetNumRows() == 0) {
      error = std::string("its surface cannot be read: ") + status.GetDescription();
      return false;
    }
    numValues = r == 0 ? rows.GetRow(0).size() : numValues;
    std::vector<Key> keys;
    keys.reserve(rows.GetNumRows());
    for (size_t i = 0; i < rows.GetNumRows(); ++i) {
      keys.emplace_back(rows.frames[i], rows.simulationTimesNs[i]);
    }
    auto const addKeyframe = [&](size_t sample, ptrdiff_t row) {
      if (rows.GetRow(row).size() != numValues) {
        error = "its surface's vertex count differs between rows or episodes";
        return false;
      }
      surface.samples.push_back(static_cast<uint32_t>(episodes[r].firstSample + sample));
      keyframes.insert(keyframes.end(), rows.GetRow(row).begin(), rows.GetRow(row).end());
      return true;
    };
    std::vector<Key> const& clock = recordings[r].clock;
    ptrdiff_t last = -1;
    size_t lastSample = 0;
    for (size_t i = 0; i < clock.size(); ++i) {
      ptrdiff_t const row = std::upper_bound(keys.begin(), keys.end(), clock[i]) - keys.begin() - 1;
      if (row < 0) {
        // Before the surface's first row: drawn as that row, which keeps its own keyframe.
        if (i == 0 && !addKeyframe(0, 0)) {
          return false;
        }
        continue;
      }
      if (row == last) {
        continue;
      }
      // A gap in the rows' frames after the last keyframed one is a hold: the frames between left
      // out a surface that repeated it. It held until the last sample before the next row's frame,
      // that frame's Record (the physics steps a frame decides come before it; ReadRecording keeps
      // that sample), so a keyframe there ends the hold.
      int64_t const nextFrame = last >= 0 ? rows.frames[last + 1] : 0;
      if (last >= 0 && nextFrame > rows.frames[last] + 1) {
        for (size_t j = i - 1; j > lastSample; --j) {
          if (clock[j].first < nextFrame) {
            if (!addKeyframe(j, last)) {
              return false;
            }
            break;
          }
        }
      }
      last = row;
      lastSample = i;
      if (!addKeyframe(i, row)) {
        return false;
      }
    }
  }
  if (keyframes.empty()) {
    error = "its surface has no vertices";
    return false;
  }
  bool ok = status.IsOK() && numValues % 3 == 0 && !triangles.empty() && triangles.size() % 3 == 0;
  for (uint32_t const index : triangles) {
    ok = ok && index < numValues / 3;
  }
  surface.indices = triangles;
  if (!ok) {
    error = "its surface's triangles do not index its vertices";
    return false;
  }
  for (int k = 0; k < 3; ++k) {
    double lo = keyframes[k];
    double hi = keyframes[k];
    for (size_t i = k; i < keyframes.size(); i += 3) {
      lo = std::min(lo, keyframes[i]);
      hi = std::max(hi, keyframes[i]);
    }
    surface.lo[k] = static_cast<mochi::real>(lo);
    surface.extent[k] = static_cast<mochi::real>(hi - lo);
  }
  for (int c = 0; c < 8; ++c) {
    mochi::Real3& corner = outCorners.emplace_back(surface.lo);
    for (int k = 0; k < 3; ++k) {
      corner[k] += (c >> k) & 1 ? surface.extent[k] : 0_r;
    }
  }
  surface.positions.reserve(keyframes.size());
  for (size_t i = 0; i < keyframes.size(); ++i) {
    double const extent = surface.extent[i % 3];
    double const step = extent > 0.0 ? (keyframes[i] - surface.lo[i % 3]) / extent : 0.0;
    surface.positions.push_back(
        static_cast<uint16_t>(std::lround(std::clamp(step, 0.0, 1.0) * kSurfaceSteps)));
  }
  visual.asset = assets.Add(DeformingSurfaceToBytes(surface), ".surface");
  return true;
}

} // namespace

bool Export(ExportOptions const& options, std::string& outSummary, std::string& outError) {
  std::vector<Recording> recordings(options.recordings.size());
  for (size_t i = 0; i < recordings.size(); ++i) {
    if (!ReadRecording(options.recordings[i], options.maxRateHz, recordings[i], outError)) {
      return false;
    }
  }
  if (recordings.empty()) {
    outError = "no recordings";
    return false;
  }
  Recording const& first = recordings.front();
  for (Recording const& recording : recordings) {
    bool same =
        recording.overlays == first.overlays && recording.tracks.size() == first.tracks.size();
    for (auto const& [path, track] : first.tracks) {
      same = same && recording.tracks.contains(path);
    }
    if (!same) {
      outError = recording.path + " has other bodies than " + first.path;
      return false;
    }
    if (recording.worldFromRecorded.GetRotation() != first.worldFromRecorded.GetRotation()) {
      outError = recording.path + " has gravity along another axis than " + first.path;
      return false;
    }
    // One bundle draws each body one way (a lab that changes an object per episode needs a bundle
    // per episode).
    if (recording.appearances != first.appearances) {
      auto const [a, b] = std::mismatch(
          first.appearances.begin(),
          first.appearances.end(),
          recording.appearances.begin(),
          recording.appearances.end());
      // The smaller of the two keys: the entity one lacks, or both draw differently.
      std::string const& entity = a == first.appearances.end() ? b->first
          : b == recording.appearances.end()                   ? a->first
                                                               : std::min(a->first, b->first);
      outError = recording.path + " draws " + entity + " differently than " + first.path;
      return false;
    }
  }
  std::string const superdexRoot = FindSuperdexRoot(options.superdexRoot);
  AssetWriter assets(options.out);
  rec::EpisodeReader const& reader = *first.reader;
  Bundle bundle;
  // Per bundle body: its world/ entity (an overlay's: the one it draws), and its collision mesh.
  std::vector<std::string> entities;
  std::vector<std::vector<float>> meshes;
  std::vector<std::string> failures;
  std::vector<std::string> undrawn;

  // Each robot joined to its articulated actor, as Studio joins them: robot_id is the actor's
  // runtime_name, and a skin bone or hidden link names a link by its link_name. A runtime name two
  // actors share is ambiguous, so their links draw as recorded.
  std::map<std::string, std::string> actorByName; // world/ entity, or "" when ambiguous
  std::map<std::string, std::map<std::string, std::string>> linksByActor; // name -> entity
  for (rec::EpisodeComponent const& c : reader.GetComponents()) {
    if (c.component == kRuntimeName &&
        ReadText(reader, c.entityPath, kActorType) == "articulated") {
      std::string const actor = kWorld + c.entityPath.substr(std::string_view(kActors).size());
      auto const [it, added] =
          actorByName.try_emplace(ReadText(reader, c.entityPath, kRuntimeName), actor);
      it->second = added ? actor : "";
    } else if (c.component == kLinkName) {
      std::string const actor = c.entityPath.substr(0, c.entityPath.find("/links/"));
      linksByActor[actor][ReadText(reader, c.entityPath, kLinkName)] = c.entityPath;
    }
  }
  std::map<std::string, std::string> skinOf; // actor entity -> its robot's entity
  std::set<std::string> robotActors; // world/ entities of the actors robots are joined to
  std::set<std::string> hidden;
  // Every skin's bones, which are kept even where nothing draws them.
  std::set<std::string> bones;
  for (rec::EpisodeComponent const& c : reader.GetComponents()) {
    if (c.component != kRobotId || !c.entityPath.starts_with(kRobots)) {
      continue;
    }
    std::string const name = ReadText(reader, c.entityPath, kRobotId);
    auto const actor = actorByName.find(name);
    if (actor == actorByName.end() || actor->second.empty()) {
      undrawn.push_back(
          "robot " + name + ": no single articulated actor of that name: drawn as recorded");
      continue;
    }
    robotActors.insert(actor->second);
    std::map<std::string, std::string>& links = linksByActor[actor->second];
    mochi::Error status;
    for (std::string const& link : reader.ReadStaticTexts(c.entityPath, kHiddenLinks, status)) {
      hidden.insert(links[link]);
    }
    if (reader.HasComponent(c.entityPath, kSkinFile, true)) {
      skinOf[actor->second] = c.entityPath;
      for (std::string const& link : reader.ReadStaticTexts(c.entityPath, kSkinBones, status)) {
        bones.insert(links[link]);
      }
    }
  }
  for (auto const& [entity, track] : first.tracks) {
    mochi::Error status;
    if (reader.HasComponent(entity, kSkinCollisionBones, true)) {
      auto const links = reader.ReadStaticTexts(entity, kSkinCollisionBones, status);
      bones.insert(links.begin(), links.end());
    }
  }
  // World bodies: a render model or skin, else the collision mesh; a hidden link draws nothing.
  // A body with nothing to draw that is no bone is left out.
  std::map<std::string, int> indexByEntity;
  for (auto const& [entity, track] : first.tracks) {
    if (!entity.starts_with(kWorld)) {
      continue;
    }
    Body body;
    body.id = entity.substr(std::string_view(kWorld).size());
    std::vector<float> mesh = ReadMesh(reader, entity);
    if (!mesh.empty()) {
      body.collision = assets.Add(MeshBytes(mesh), ".f32");
    }
    std::string error;
    if (auto const skin = skinOf.find(entity); skin != skinOf.end()) {
      body.visual.tier = Tier::Skin;
      if (!AddModel(reader, skin->second, "skin", superdexRoot, assets, body.visual, error)) {
        failures.push_back(body.id + ": " + error);
      }
    } else if (hidden.contains(entity)) {
      // A link its robot's skin covers, or one without a model: a frame with its collision mesh.
    } else if (reader.HasComponent(entity, kModelFile, true)) {
      body.visual.tier = Tier::Model;
      if (!AddModel(reader, entity, "model", superdexRoot, assets, body.visual, error)) {
        if (mesh.empty()) {
          failures.push_back(body.id + ": " + error);
        } else {
          // A model missing from this checkout: its collision mesh stands in.
          body.visual = Visual{.tier = Tier::Mesh};
          undrawn.push_back(body.id + ": " + error + ": drawn as its collision mesh");
        }
      }
    } else if (!mesh.empty()) {
      body.visual.tier = Tier::Mesh;
    } else if (reader.HasComponent(entity + kSurface, kVertices, false)) {
      // A soft or rod actor: its surface, keyframed once every episode's samples are known. Its
      // first row places it on the stage.
      body.visual.tier = Tier::Surface;
      mochi::Error status;
      rec::ScalarRows const rows = reader.ReadScalars(entity + kSurface, kVertices, status);
      if (rows.GetNumRows() != 0) {
        mesh.assign(rows.GetRow(0).begin(), rows.GetRow(0).end());
      }
    }
    bool const hasCollisionSkin = reader.HasComponent(entity, kSkinRestPositions, true);
    if (body.visual.tier == Tier::Frame && mesh.empty() && !bones.contains(entity) &&
        !hasCollisionSkin) {
      continue;
    }
    indexByEntity[entity] = static_cast<int>(bundle.bodies.size());
    entities.push_back(entity);
    meshes.push_back(std::move(mesh));
    bundle.bodies.push_back(std::move(body));
  }
  // Skin bones, bound now that every body has its index: each bone's link body (-1 without one)
  // and rest pose. A bone names its link's entity, or with @p linkNames its link name.
  auto const bindBones = [&](std::string const& entity,
                             char const* names,
                             char const* translations,
                             char const* quaternions,
                             std::map<std::string, std::string>* linkNames,
                             std::vector<SkinBone>& out) {
    mochi::Error status;
    auto const links = reader.ReadStaticTexts(entity, names, status);
    auto const t = ReadNumbers(reader, entity, translations, {});
    auto const q = ReadNumbers(reader, entity, quaternions, {});
    if (t.size() != 3 * links.size() || q.size() != 4 * links.size()) {
      return false;
    }
    for (size_t i = 0; i < links.size(); ++i) {
      auto const it = indexByEntity.find(linkNames != nullptr ? (*linkNames)[links[i]] : links[i]);
      out.push_back(
          {it == indexByEntity.end() ? -1 : it->second,
           ToPose(
               mochi::Span<double const>(t.data() + 3 * i, 3),
               mochi::Span<double const>(q.data() + 4 * i, 4))});
    }
    return true;
  };
  for (size_t b = 0; b < bundle.bodies.size(); ++b) {
    Body& body = bundle.bodies[b];
    if (body.visual.tier == Tier::Skin) {
      if (!bindBones(
              skinOf.at(entities[b]),
              kSkinBones,
              kSkinBoneTranslations,
              kSkinBoneQuaternions,
              &linksByActor[entities[b]],
              body.visual.bones)) {
        failures.push_back(body.id + ": its skin's bones and rest poses differ");
      }
    }
    if (!reader.HasComponent(entities[b], kSkinRestPositions, true)) {
      continue;
    }
    CollisionSkin& skin = body.collisionSkin;
    SkinnedMesh mesh;
    if (!bindBones(
            entities[b],
            kSkinCollisionBones,
            kSkinRestTranslations,
            kSkinRestQuaternions,
            nullptr,
            skin.bones) ||
        !ReadCollisionSkin(reader, entities[b], skin.bones.size(), mesh)) {
      failures.push_back(body.id + ": its skinned collision mesh's arrays differ");
      continue;
    }
    skin.asset = assets.Add(SkinnedMeshToBytes(mesh), ".skin");
  }
  if (!failures.empty()) {
    for (std::string const& f : failures) {
      outError += "\n  " + f;
    }
    return false;
  }
  // Overlays: a see-through copy of the body each names, of its links and of the skins on them, at
  // the overlay's pose, in the layer of the overlay's parent path.
  size_t const numWorldBodies = bundle.bodies.size();
  std::vector<std::string> overlayOf(numWorldBodies);
  // Per body, the body whose collision mesh it draws: its own, or for an overlay the one it copies.
  std::vector<size_t> meshOf(numWorldBodies);
  std::iota(meshOf.begin(), meshOf.end(), size_t{0});
  for (auto const& [overlay, drawn] : first.overlays) {
    if (!first.tracks.contains(drawn)) {
      undrawn.push_back(overlay + ": its body " + drawn + " is not recorded: not drawn");
      continue;
    }
    std::string const layer = overlay.substr(0, overlay.rfind('/'));
    std::map<int, int> copies; // body: its copy here
    for (size_t b = 0; b < numWorldBodies; ++b) {
      std::string const& entity = entities[b];
      bool const inSubtree = entity == drawn || entity.starts_with(drawn + "/");
      Tier const tier = bundle.bodies[b].visual.tier;
      if (inSubtree && tier == Tier::Surface) {
        undrawn.push_back(
            overlay + entity.substr(drawn.size()) +
            ": overlays of soft and rod actors are not drawn");
      }
      // A link that draws nothing itself may still move a skin.
      bool const isBone = tier == Tier::Frame && bones.contains(entity);
      if (!inSubtree || (tier != Tier::Model && tier != Tier::Mesh && !isBone)) {
        continue;
      }
      Body body;
      body.id = overlay + entity.substr(drawn.size());
      body.layer = layer;
      body.visual = bundle.bodies[b].visual;
      body.collision = bundle.bodies[b].collision;
      entities.push_back(entity);
      meshes.emplace_back();
      meshOf.push_back(b);
      overlayOf.push_back(overlay);
      copies[static_cast<int>(b)] = static_cast<int>(bundle.bodies.size());
      bundle.bodies.push_back(std::move(body));
    }
    // Its skins: the ones whose body it copies, and the ones on links it copies. A skin's copy
    // bends with the copied links, and with the links themselves where none is copied.
    for (size_t b = 0; b < numWorldBodies; ++b) {
      if (bundle.bodies[b].visual.tier != Tier::Skin) {
        continue;
      }
      bool const inSubtree = entities[b] == drawn || entities[b].starts_with(drawn + "/");
      Body skin;
      skin.id = overlay + "/skin";
      skin.layer = layer;
      skin.visual = bundle.bodies[b].visual;
      bool copied = inSubtree;
      for (SkinBone& bone : skin.visual.bones) {
        if (auto const copy = copies.find(bone.body); copy != copies.end()) {
          bone.body = copy->second;
          copied = true;
        }
      }
      if (copied) {
        entities.push_back(entities[b]);
        meshes.emplace_back();
        meshOf.push_back(b);
        overlayOf.push_back(inSubtree ? overlay : std::string{});
        bundle.bodies.push_back(std::move(skin));
      }
    }
  }

  // The base a render-only scene's room stands on: the first robot's actor, else the first
  // articulated actor, as the playlist starts.
  std::string baseEntity = robotActors.empty() ? std::string{} : *robotActors.begin();
  if (baseEntity.empty()) {
    std::set<std::string> const articulated = ArticulatedActors(bundle);
    baseEntity = articulated.empty() ? std::string{} : kWorld + *articulated.begin();
  }
  mochi::Real3 base{0.0f, 0.0f, 0.0f};

  // Every body's pose at every sample; an overlay's copy moves with the overlay as its body would.
  for (Recording& recording : recordings) {
    Composer composer(recording);
    if (&recording == &recordings.front() && recording.tracks.contains(baseEntity) &&
        !recording.clock.empty()) {
      composer.Compose(recording.clock.front());
      base = composer.World(composer.Index(baseEntity)).GetTranslation();
    }
    std::vector<int> body(bundle.bodies.size());
    std::vector<std::pair<int, int>> overlay(bundle.bodies.size(), {-1, -1});
    for (size_t b = 0; b < bundle.bodies.size(); ++b) {
      body[b] = composer.Index(entities[b]);
      if (!overlayOf[b].empty()) {
        // An overlay's link with a pose of its own (kOverlayLink) is drawn there.
        if (recording.tracks.contains(bundle.bodies[b].id)) {
          body[b] = composer.Index(bundle.bodies[b].id);
        } else {
          overlay[b] = {
              composer.Index(overlayOf[b]), composer.Index(first.overlays.at(overlayOf[b]))};
        }
      }
    }
    for (Key const& key : recording.clock) {
      composer.Compose(key);
      recording.times.push_back(static_cast<double>(key.second) * 1e-9);
      for (size_t b = 0; b < bundle.bodies.size(); ++b) {
        mochi::TransformRT pose = composer.World(body[b]);
        if (auto const [at, drawn] = overlay[b]; at >= 0) {
          pose = composer.World(at) * mochi::Invert(composer.World(drawn)) * pose;
        }
        float values[kPoseFloats];
        PoseToFloats(pose, values);
        recording.poses.insert(recording.poses.end(), values, values + kPoseFloats);
      }
    }
  }

  // The bodies that never move, which are stored once (a static actor can still move: a lab can
  // place it during an episode).
  size_t const numBodies = bundle.bodies.size();
  std::vector<bool> constant(numBodies, true);
  for (Recording const& recording : recordings) {
    for (size_t i = 0; i < recording.times.size(); ++i) {
      for (size_t b = 0; b < numBodies; ++b) {
        float const* const pose = recording.poses.data() + (i * numBodies + b) * kPoseFloats;
        constant[b] = constant[b] &&
            std::equal(pose, pose + kPoseFloats, first.poses.data() + b * kPoseFloats);
      }
    }
  }
  for (size_t b = 0; b < numBodies; ++b) {
    Body& body = bundle.bodies[b];
    body.isStatic = constant[b];
    body.staticPose = constant[b] ? PoseFromFloats(first.poses.data() + b * kPoseFloats)
                                  : mochi::TransformRT::Identity();
    body.track = constant[b] ? -1 : bundle.numTracks++;
  }
  double start = 0.0;
  for (Recording const& recording : recordings) {
    size_t const n = recording.times.size();
    Episode episode;
    episode.name = fs::path(recording.path).stem().string();
    episode.outcome = recording.outcome;
    episode.firstSample = static_cast<int>(bundle.times.size());
    episode.numSamples = static_cast<int>(n);
    episode.start = start;
    for (size_t i = 0; i < n; ++i) {
      bundle.times.push_back(recording.times[i] - recording.times[0]);
      for (size_t b = 0; b < numBodies; ++b) {
        if (!constant[b]) {
          float const* const pose = recording.poses.data() + (i * numBodies + b) * kPoseFloats;
          bundle.poses.insert(bundle.poses.end(), pose, pose + kPoseFloats);
        }
      }
    }
    start += recording.times[n - 1] - recording.times[0] + kHoldSec;
    bundle.episodes.push_back(episode);
  }

  std::vector<std::vector<mochi::Real3>> corners(numWorldBodies);
  for (size_t b = 0; b < numWorldBodies; ++b) {
    Body& body = bundle.bodies[b];
    std::string error;
    if (body.visual.tier == Tier::Surface &&
        !AddSurface(
            recordings,
            bundle.episodes,
            entities[b] + kSurface,
            assets,
            body.visual,
            corners[b],
            error)) {
      outError = body.id + ": " + error;
      return false;
    }
  }

  // The stage: the ground and every drawn body over the playlist, a surface's whole
  // motion included, which framing shots frame and the ground grid covers. A surface's first row
  // places the ground.
  // Model-only bodies' bounds, from the models just written to the bundle.
  std::vector<std::vector<mochi::Real3>> modelBoxes(meshes.size());
  for (size_t b = 0; b < meshes.size(); ++b) {
    Body const& body = bundle.bodies[b];
    if (body.layer.empty() && meshes[b].empty() && body.visual.tier == Tier::Model &&
        !body.visual.asset.empty()) {
      modelBoxes[b] = ModelBox((fs::path(options.out) / body.visual.asset).string(), body.visual);
    }
  }
  std::vector<bool> const parked = ParkedBodies(bundle, meshes, modelBoxes);
  bundle.stage.groundHeight = PlaceGround(bundle, meshes, modelBoxes, parked);
  std::vector<std::string> const unsupported =
      UnsupportedBases(bundle, meshes, modelBoxes, robotActors, bundle.stage.groundHeight);
  undrawn.insert(undrawn.end(), unsupported.begin(), unsupported.end());
  constexpr int kFramedSamples = 60; // per episode
  std::vector<int> const framedSamples = SpreadSamples(bundle, kFramedSamples);
  std::vector<mochi::Real3> const framed = FramedPoints(
      bundle, meshes, corners, framedSamples, parked, meshOf, modelBoxes, Framing::kAll);
  // The shot's subject: the robots over the playlist, and the task's objects and goal frame by
  // frame (FrameShot frames their typical extent). A scene with neither frames everything.
  std::vector<mochi::Real3> const robots = FramedPoints(
      bundle, meshes, corners, framedSamples, parked, meshOf, modelBoxes, Framing::kRobots);
  std::vector<std::vector<mochi::Real3>> objects;
  objects.reserve(framedSamples.size());
  FramedPoints(
      bundle,
      meshes,
      corners,
      framedSamples,
      parked,
      meshOf,
      modelBoxes,
      Framing::kObjects,
      &objects);
  bool const anyObject = std::any_of(
      objects.begin(), objects.end(), [](auto const& sample) { return !sample.empty(); });
  // A scene with neither frames everything, from the standard direction: its large bodies are then
  // the subject, which they cannot hide.
  bool const subjectless = robots.empty() && !anyObject;
  if (subjectless) {
    objects = {framed};
  }
  // The scene's large bodies at each framed sample, which the default shot looks past.
  std::vector<Blocker> blockers;
  std::vector<bool> const sceneBodies = SceneBodies(bundle, PlaceBodies(bundle, meshes, 0), parked);
  for (size_t i = 0; i < framedSamples.size(); ++i) {
    std::vector<Placed> const placed = PlaceBodies(bundle, meshes, framedSamples[i]);
    for (size_t b = 0; b < placed.size() && b < sceneBodies.size(); ++b) {
      if (sceneBodies[b] && !placed[b].points.empty()) {
        blockers.push_back({static_cast<int>(i), placed[b].lo, placed[b].hi});
      }
    }
  }
  if (!framed.empty()) {
    GetBounds(framed, bundle.stage.lo, bundle.stage.hi);
  }

  // Shots: as given, else a wide shot from the front-right.
  std::vector<ShotSpec> specs;
  std::vector<SReflect::IssueReport> issues;
  if (!options.shotsFile.empty() &&
      (!SReflect::LoadFromJsonFile(
           specs, options.shotsFile.c_str(), SReflect::DeserializeFlags::Default, &issues) ||
       !issues.empty())) {
    outError = options.shotsFile + " is not a JSON array of shots" +
        (issues.empty() ? "" : ": " + issues[0].ToString());
    return false;
  }
  bool const defaultShot = specs.empty();
  if (defaultShot) {
    specs.push_back({.name = "wide"});
  }
  for (ShotSpec const& spec : specs) {
    // Negated so that NaN is refused too: these would put the camera at infinity.
    if (!(spec.fovDeg > 0.0 && spec.fovDeg < 180.0) || !(spec.margin > 0.0) ||
        !std::isfinite(spec.azimuthDeg) || !std::isfinite(spec.elevationDeg)) {
      outError = options.shotsFile + ": shot " + spec.name +
          " needs a fovDeg between 0 and 180, a positive margin and finite angles";
      return false;
    }
    if (spec.follow) {
      bundle.shots.push_back(Shot{.name = spec.name, .fovDeg = spec.fovDeg, .follow = spec.follow});
      continue;
    }
    bundle.shots.push_back(
        defaultShot && !subjectless ? FrameUnhidden(spec, robots, objects, blockers, framedSamples)
                                    : FrameShot(spec, robots, objects));
  }

  // The render-only scene, after framing: it is the backdrop, not the subject.
  {
    mochi::Error status;
    auto const labs = reader.ReadStaticTexts(kLabProperty, kPropertyValue, status);
    // Every recorded body's simulated pose, which a scene must leave as it is.
    std::vector<std::tuple<std::string, int, bool, std::vector<float>>> simulated;
    for (size_t b = 0; b < numBodies; ++b) {
      Body const& body = bundle.bodies[b];
      float pose[kPoseFloats];
      PoseToFloats(body.staticPose, pose);
      simulated.emplace_back(
          body.id, body.track, body.isStatic, std::vector<float>(pose, pose + kPoseFloats));
    }
    std::vector<float> const poses = bundle.poses;
    std::vector<double> const times = bundle.times;
    AddScene(
        options,
        superdexRoot,
        labs.empty() ? std::string{} : labs.front(),
        base,
        numWorldBodies,
        meshes,
        assets,
        bundle,
        undrawn);
    // The check that no visual moves a simulated body: same bodies first, same tracks and static
    // poses, the same samples.
    bool same = bundle.poses == poses && bundle.times == times && bundle.bodies.size() >= numBodies;
    for (size_t b = 0; same && b < numBodies; ++b) {
      Body const& body = bundle.bodies[b];
      float pose[kPoseFloats];
      PoseToFloats(body.staticPose, pose);
      same = std::get<0>(simulated[b]) == body.id && std::get<1>(simulated[b]) == body.track &&
          std::get<2>(simulated[b]) == body.isStatic &&
          std::equal(pose, pose + kPoseFloats, std::get<3>(simulated[b]).begin());
    }
    if (!same) {
      outError = "the render-only scene changed a simulated body's pose (a bug in the exporter)";
      return false;
    }
  }

  if (assets.Failed()) {
    outError = "cannot write the assets in " + options.out;
    return false;
  }
  if (!WriteBundle(bundle, options.out, outError)) {
    return false;
  }
  std::ostringstream summary;
  summary << options.out << ": " << bundle.episodes.size() << " episodes, " << GetDuration(bundle)
          << " s, " << bundle.bodies.size() << " bodies, " << bundle.numTracks << " tracks x "
          << bundle.times.size() << " samples";
  for (std::string const& line : undrawn) {
    summary << "\n  " << line;
  }
  outSummary = summary.str();
  return true;
}

} // namespace superdex::replay
