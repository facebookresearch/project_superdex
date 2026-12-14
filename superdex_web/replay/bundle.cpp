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

#include <superdex_replay/bundle.h>

#include <picojson/picojson.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>

namespace superdex::replay {

using mochi::operator""_r;

namespace {

// The sample files are little-endian, as the host writes them.
static_assert(std::endian::native == std::endian::little);

using picojson::object;
using picojson::value;

template <typename T>
bool ReadFile(std::filesystem::path const& path, std::vector<T>& out) {
  std::ifstream file(path, std::ios::binary);
  if (!file) {
    return false;
  }
  std::vector<char> const bytes{std::istreambuf_iterator<char>(file), {}};
  if (bytes.size() % sizeof(T) != 0) {
    return false;
  }
  out.resize(bytes.size() / sizeof(T));
  std::copy(bytes.begin(), bytes.end(), reinterpret_cast<char*>(out.data()));
  return true;
}

template <typename T>
bool WriteFile(std::filesystem::path const& path, std::vector<T> const& values) {
  std::ofstream file(path, std::ios::binary | std::ios::trunc);
  file.write(
      reinterpret_cast<char const*>(values.data()),
      static_cast<std::streamsize>(values.size() * sizeof(T)));
  return static_cast<bool>(file);
}

} // namespace

bool ReadBundle(std::string const& manifestPath, Bundle& outBundle, std::string& outError) {
  std::ifstream file(manifestPath);
  value root;
  std::string const parseError = file ? picojson::parse(root, file) : "unreadable";
  if (!parseError.empty() || !root.is<object>()) {
    outError = "cannot read " + manifestPath + ": " + parseError;
    return false;
  }
  object& manifest = root.get<object>();
  if (manifest["format"].to_str() != kBundleFormat) {
    outError = manifestPath + " is not a " + kBundleFormat + " manifest";
    return false;
  }
  manifest.erase("format");
  manifest.erase("duration");
  Bundle bundle;
  std::vector<SReflect::IssueReport> issues;
  if (!SReflect::FromJsonValue(bundle, root, SReflect::DeserializeFlags::Default, &issues)) {
    outError = manifestPath + ": " + (issues.empty() ? "unreadable" : issues[0].ToString());
    return false;
  }
  if (bundle.episodes.empty()) {
    outError = manifestPath + " has no episodes";
    return false;
  }

  std::filesystem::path const folder = std::filesystem::path(manifestPath).parent_path();
  if (!ReadFile(folder / kTimesFile, bundle.times) ||
      !ReadFile(folder / kPosesFile, bundle.poses)) {
    outError = "cannot read the samples beside " + manifestPath;
    return false;
  }
  size_t const numSamples = bundle.times.size();
  // In 64 bits, so that a huge numTracks cannot wrap round on WebAssembly's 32-bit size_t.
  if (static_cast<uint64_t>(bundle.poses.size()) !=
      static_cast<uint64_t>(numSamples) * static_cast<uint64_t>(bundle.numTracks) * kPoseFloats) {
    outError = "the samples beside " + manifestPath + " do not match its tracks";
    return false;
  }
  for (Episode const& episode : bundle.episodes) {
    if (episode.numSamples < 1 || episode.firstSample < 0 ||
        static_cast<size_t>(episode.firstSample) + episode.numSamples > numSamples) {
      outError = "episode " + episode.name + " has no samples in " + manifestPath;
      return false;
    }
    double const* const times = bundle.times.data() + episode.firstSample;
    if (!std::is_sorted(times, times + episode.numSamples)) {
      outError = "episode " + episode.name + "'s times go back in " + manifestPath;
      return false;
    }
  }
  int const numBodies = static_cast<int>(bundle.bodies.size());
  for (Body const& body : bundle.bodies) {
    if (!body.isStatic && (body.track < 0 || body.track >= bundle.numTracks)) {
      outError = "body " + body.id + " has no track in " + manifestPath;
      return false;
    }
    bool bonesOk = true;
    for (SkinBone const& bone : body.visual.bones) {
      bonesOk = bonesOk && bone.body >= -1 && bone.body < numBodies;
    }
    for (SkinBone const& bone : body.collisionSkin.bones) {
      bonesOk = bonesOk && bone.body >= -1 && bone.body < numBodies;
    }
    if (!bonesOk) {
      outError = "the skin of " + body.id + " names a body " + manifestPath + " lacks";
      return false;
    }
  }
  outBundle = std::move(bundle);
  return true;
}

bool WriteBundle(Bundle const& bundle, std::string const& directory, std::string& outError) {
  value manifest;
  SReflect::ToJsonValue(bundle, manifest);
  manifest.get<object>()["format"] = value(kBundleFormat);
  manifest.get<object>()["duration"] = value(GetDuration(bundle));

  std::filesystem::path const folder(directory);
  std::error_code ec;
  std::filesystem::create_directories(folder, ec);
  std::ofstream file(folder / kManifestFile, std::ios::trunc);
  file << manifest.serialize(true);
  if (!file || !WriteFile(folder / kTimesFile, bundle.times) ||
      !WriteFile(folder / kPosesFile, bundle.poses)) {
    outError = "cannot write the bundle in " + directory;
    return false;
  }
  return true;
}

bool StripScene(Bundle& bundle) {
  Stage& stage = bundle.stage;
  if (stage.renderScene.empty() && !stage.sceneBase.has_value()) {
    return false;
  }
  std::erase_if(
      bundle.bodies, [](Body const& body) { return body.id.starts_with("render_scene."); });
  if (stage.sceneBase.has_value()) {
    for (SceneHidden const& hidden : stage.sceneBase->hidden) {
      for (Body& body : bundle.bodies) {
        if (body.id == hidden.body) {
          body.visual = hidden.visual;
        }
      }
    }
    stage.groundHeight = stage.sceneBase->groundHeight;
    stage.pedestals = stage.sceneBase->pedestals;
  }
  stage.renderScene.clear();
  stage.sceneBase.reset();
  return true;
}

bool ApplySceneOption(Bundle& bundle, std::string const& scene) {
  bool const keep = scene.empty() || scene == "auto" || scene == bundle.stage.renderScene;
  return !keep && StripScene(bundle);
}

double GetDuration(Bundle const& bundle) {
  if (bundle.episodes.empty()) {
    return 0.0;
  }
  Episode const& last = bundle.episodes.back();
  return last.start + bundle.times[last.firstSample + last.numSamples - 1] -
      bundle.times[last.firstSample];
}

Cursor Locate(Bundle const& bundle, double time) {
  Cursor cursor;
  if (bundle.episodes.empty()) {
    return cursor;
  }
  // The last episode that starts at or before the time.
  int e = 0;
  while (e + 1 < static_cast<int>(bundle.episodes.size()) && bundle.episodes[e + 1].start <= time) {
    ++e;
  }
  Episode const& episode = bundle.episodes[e];
  double const* const times = bundle.times.data() + episode.firstSample;
  int const n = episode.numSamples;
  double const t = std::clamp(time - episode.start, 0.0, times[n - 1] - times[0]) + times[0];
  // The first sample after t.
  int const b = static_cast<int>(std::upper_bound(times, times + n, t) - times);
  cursor.episode = e;
  if (b >= n) {
    cursor.sampleA = cursor.sampleB = episode.firstSample + n - 1;
    return cursor;
  }
  int const a = std::max(0, b - 1);
  double const span = times[b] - times[a];
  cursor.sampleA = episode.firstSample + a;
  cursor.sampleB = episode.firstSample + b;
  cursor.alpha = span > 0.0 ? static_cast<float>((t - times[a]) / span) : 0.0f;
  return cursor;
}

namespace {

// Blends two poses: positions linearly, rotations spherically along the shorter arc.
mochi::TransformRT Blend(float const* a, float const* b, float alpha) {
  if (alpha <= 0.0f) {
    return PoseFromFloats(a);
  }
  float out[kPoseFloats];
  for (int i = 0; i < 3; ++i) {
    out[i] = a[i] + alpha * (b[i] - a[i]);
  }
  double dot = 0.0;
  for (int i = 3; i < 7; ++i) {
    dot += static_cast<double>(a[i]) * b[i];
  }
  double const sign = dot < 0.0 ? -1.0 : 1.0;
  dot = std::min(1.0, std::abs(dot));
  double wa = 1.0 - alpha;
  double wb = alpha;
  if (dot < 0.9995) {
    double const theta = std::acos(dot);
    double const s = std::sin(theta);
    wa = std::sin((1.0 - alpha) * theta) / s;
    wb = std::sin(alpha * theta) / s;
  }
  double norm = 0.0;
  double q[4];
  for (int i = 0; i < 4; ++i) {
    q[i] = wa * a[3 + i] + sign * wb * b[3 + i];
    norm += q[i] * q[i];
  }
  norm = std::sqrt(norm);
  for (int i = 0; i < 4; ++i) {
    out[3 + i] = static_cast<float>(q[i] / norm);
  }
  return PoseFromFloats(out);
}

// Blends a pose between two samples @p span seconds apart, or cuts to the nearer one if it moved
// faster than kCutSpeed.
mochi::TransformRT BlendOrCut(float const* a, float const* b, float alpha, double span) {
  double const distance = std::sqrt(
      std::pow(double{b[0]} - a[0], 2) + std::pow(double{b[1]} - a[1], 2) +
      std::pow(double{b[2]} - a[2], 2));
  if (distance > kCutSpeed * span) {
    return PoseFromFloats(alpha < 0.5f ? a : b);
  }
  return Blend(a, b, alpha);
}

double Span(Bundle const& bundle, Cursor const& cursor) {
  return bundle.times[cursor.sampleB] - bundle.times[cursor.sampleA];
}

} // namespace

void GetBodyPoses(
    Bundle const& bundle,
    Cursor const& cursor,
    std::vector<mochi::TransformRT>& outWorldFromBodies) {
  outWorldFromBodies.resize(bundle.bodies.size());
  float const* const a =
      bundle.poses.data() + static_cast<size_t>(cursor.sampleA) * bundle.numTracks * kPoseFloats;
  float const* const b =
      bundle.poses.data() + static_cast<size_t>(cursor.sampleB) * bundle.numTracks * kPoseFloats;
  double const span = Span(bundle, cursor);
  for (size_t i = 0; i < bundle.bodies.size(); ++i) {
    Body const& body = bundle.bodies[i];
    outWorldFromBodies[i] = body.isStatic
        ? body.staticPose
        : BlendOrCut(
              a + body.track * kPoseFloats, b + body.track * kPoseFloats, cursor.alpha, span);
  }
}

Camera EvaluateShot(Bundle const& bundle, Shot const& shot, double time) {
  Camera camera{shot.eye, shot.target, shot.fovDeg};
  if (!shot.follow) {
    return camera;
  }
  Follow const& follow = *shot.follow;
  // The followed body, or every drawn body of the followed actor: "<id>" or "<id>/links/...".
  std::vector<int> followed;
  for (size_t b = 0; b < bundle.bodies.size(); ++b) {
    std::string const& id = bundle.bodies[b].id;
    bool const ofActor =
        id.starts_with(follow.actor + "/links/") && bundle.bodies[b].visual.tier != Tier::Frame;
    if (id == follow.actor || ofActor) {
      followed.push_back(static_cast<int>(b));
    }
  }
  if (followed.empty()) {
    return camera;
  }
  // The body's mean position over the window: kWindowSamples evenly spaced, within the episode.
  constexpr int kWindowSamples = 31;
  Cursor const center = Locate(bundle, time);
  Episode const& episode = bundle.episodes[center.episode];
  std::vector<mochi::TransformRT> poses;
  mochi::Real3 sum = {0_r, 0_r, 0_r};
  for (int i = 0; i < kWindowSamples; ++i) {
    double const offset = follow.smoothing * (2.0 * i / (kWindowSamples - 1) - 1.0);
    double const t = std::clamp(
        time + offset,
        episode.start,
        episode.start + bundle.times[episode.firstSample + episode.numSamples - 1] -
            bundle.times[episode.firstSample]);
    GetBodyPoses(bundle, Locate(bundle, t), poses);
    for (int const b : followed) {
      sum = sum + poses[b].GetTranslation();
    }
  }
  camera.target = sum * static_cast<mochi::real>(1.0 / (kWindowSamples * followed.size()));
  camera.eye = camera.target + follow.offset;
  return camera;
}

std::string FindSuperdexRoot(std::string const& given) {
  if (!given.empty()) {
    return given;
  }
  std::error_code ec;
  // A folder whose assets/ has a subfolder holding a .superdex_root.
  auto const marked = [&ec](std::filesystem::path const& dir) {
    for (auto const& child : std::filesystem::directory_iterator(dir / "assets", ec)) {
      if (std::filesystem::exists(child.path() / ".superdex_root", ec)) {
        return true;
      }
    }
    return false;
  };
  // The outermost such folder holding the working directory, as superdex_recorder names files
  // relative to it; else, from the monorepo root, its SuperDex folder.
  std::filesystem::path const cwd = std::filesystem::current_path(ec);
  std::string root;
  for (std::filesystem::path dir = cwd; dir.has_relative_path(); dir = dir.parent_path()) {
    if (marked(dir)) {
      root = dir.string();
    }
  }
  if (root.empty() && marked(cwd / kSuperdexInCheckout)) {
    root = (cwd / kSuperdexInCheckout).string();
  }
  return root;
}

std::vector<char> SkinnedMeshToBytes(SkinnedMesh const& mesh) {
  uint32_t const counts[2] = {
      static_cast<uint32_t>(mesh.positions.size() / 3),
      static_cast<uint32_t>(mesh.indices.size() / 3)};
  std::vector<char> bytes;
  auto const append = [&bytes](void const* data, size_t size) {
    bytes.insert(
        bytes.end(), static_cast<char const*>(data), static_cast<char const*>(data) + size);
  };
  append(counts, sizeof(counts));
  append(mesh.positions.data(), mesh.positions.size() * sizeof(float));
  append(mesh.indices.data(), mesh.indices.size() * sizeof(uint32_t));
  append(mesh.bones.data(), mesh.bones.size() * sizeof(uint32_t));
  append(mesh.weights.data(), mesh.weights.size() * sizeof(float));
  return bytes;
}

bool ReadSkinnedMesh(std::string const& path, SkinnedMesh& out) {
  std::vector<uint32_t> words;
  if (!ReadFile(path, words) || words.size() < 2) {
    return false;
  }
  size_t const v = words[0];
  size_t const t = words[1];
  // In 64 bits, so that the counts read from the file cannot wrap round on WebAssembly.
  uint64_t const expected = 2 + 3 * uint64_t{v} + 3 * uint64_t{t} + 2 * kSkinWeights * uint64_t{v};
  if (uint64_t{words.size()} != expected) {
    return false;
  }
  auto const floats = [](uint32_t const* begin, size_t n) {
    std::vector<float> values(n);
    std::memcpy(values.data(), begin, n * sizeof(float));
    return values;
  };
  uint32_t const* next = words.data() + 2;
  out.positions = floats(next, 3 * v);
  next += 3 * v;
  out.indices.assign(next, next + 3 * t);
  next += 3 * t;
  out.bones.assign(next, next + kSkinWeights * v);
  next += kSkinWeights * v;
  out.weights = floats(next, kSkinWeights * v);
  bool ok = true;
  for (uint32_t const index : out.indices) {
    ok = ok && index < v;
  }
  return ok;
}

std::vector<char> DeformingSurfaceToBytes(DeformingSurface const& surface) {
  uint32_t const counts[3] = {
      static_cast<uint32_t>(surface.GetNumVertices()),
      static_cast<uint32_t>(surface.indices.size() / 3),
      static_cast<uint32_t>(surface.samples.size())};
  float const box[6] = {
      static_cast<float>(surface.lo[0]),
      static_cast<float>(surface.lo[1]),
      static_cast<float>(surface.lo[2]),
      static_cast<float>(surface.extent[0]),
      static_cast<float>(surface.extent[1]),
      static_cast<float>(surface.extent[2])};
  std::vector<char> bytes;
  auto const append = [&bytes](void const* data, size_t size) {
    bytes.insert(
        bytes.end(), static_cast<char const*>(data), static_cast<char const*>(data) + size);
  };
  append(counts, sizeof(counts));
  append(box, sizeof(box));
  append(surface.indices.data(), surface.indices.size() * sizeof(uint32_t));
  append(surface.samples.data(), surface.samples.size() * sizeof(uint32_t));
  append(surface.positions.data(), surface.positions.size() * sizeof(uint16_t));
  return bytes;
}

bool ReadDeformingSurface(std::string const& path, size_t numSamples, DeformingSurface& out) {
  std::vector<char> bytes;
  if (!ReadFile(path, bytes) || bytes.size() < 3 * sizeof(uint32_t) + 6 * sizeof(float)) {
    return false;
  }
  char const* next = bytes.data();
  auto const read = [&next](void* to, size_t size) {
    std::copy_n(next, size, static_cast<char*>(to));
    next += size;
  };
  uint32_t counts[3] = {};
  float box[6] = {};
  read(counts, sizeof(counts));
  read(box, sizeof(box));
  uint64_t const v = counts[0];
  uint64_t const t = counts[1];
  uint64_t const k = counts[2];
  // In 64 bits, and v * k bounded by the file's size before it is scaled, so nothing wraps.
  if (v == 0 || t == 0 || k == 0 || v * k > bytes.size() ||
      bytes.size() !=
          sizeof(counts) + sizeof(box) + (3 * t + k) * sizeof(uint32_t) +
              3 * v * k * sizeof(uint16_t)) {
    return false;
  }
  out.lo = {box[0], box[1], box[2]};
  out.extent = {box[3], box[4], box[5]};
  out.indices.resize(3 * t);
  out.samples.resize(k);
  out.positions.resize(3 * v * k);
  read(out.indices.data(), out.indices.size() * sizeof(uint32_t));
  read(out.samples.data(), out.samples.size() * sizeof(uint32_t));
  read(out.positions.data(), out.positions.size() * sizeof(uint16_t));
  // Increasing, so the last keyframe is the latest.
  bool ok = std::adjacent_find(out.samples.begin(), out.samples.end(), std::greater_equal<>()) ==
          out.samples.end() &&
      out.samples.back() < numSamples;
  for (int i = 0; i < 3; ++i) {
    ok = ok && std::isfinite(box[i]) && std::isfinite(box[3 + i]) && box[3 + i] >= 0.0f;
  }
  for (uint32_t const index : out.indices) {
    ok = ok && index < v;
  }
  return ok;
}

void GetSurfacePositions(
    Bundle const& bundle,
    DeformingSurface const& surface,
    Cursor const& cursor,
    std::vector<mochi::real>& outPositions) {
  size_t const numValues = 3 * surface.GetNumVertices();
  outPositions.resize(numValues);
  if (numValues == 0) {
    return;
  }
  // The last keyframe at or before sample A, and the episode's next, blended by time. A last
  // keyframe in an earlier episode (only a corrupt file has one) gives way to the next.
  Episode const& episode = bundle.episodes[cursor.episode];
  auto const next = std::upper_bound(
      surface.samples.begin(), surface.samples.end(), static_cast<uint32_t>(cursor.sampleA));
  size_t a = next == surface.samples.begin() ? 0 : next - surface.samples.begin() - 1;
  size_t b = a;
  float weight = 0.0f;
  bool const nextInEpisode = next != surface.samples.end() &&
      *next < static_cast<uint32_t>(episode.firstSample + episode.numSamples);
  if (nextInEpisode && surface.samples[a] < static_cast<uint32_t>(episode.firstSample)) {
    a = b = next - surface.samples.begin();
  } else if (nextInEpisode) {
    b = next - surface.samples.begin();
    double const timeA = bundle.times[cursor.sampleA];
    double const time = timeA + cursor.alpha * (bundle.times[cursor.sampleB] - timeA);
    double const from = bundle.times[surface.samples[a]];
    double const to = bundle.times[surface.samples[b]];
    weight =
        to > from ? static_cast<float>(std::clamp((time - from) / (to - from), 0.0, 1.0)) : 0.0f;
  }
  uint16_t const* const pa = surface.positions.data() + a * numValues;
  uint16_t const* const pb = surface.positions.data() + b * numValues;
  for (size_t i = 0; i < numValues; ++i) {
    float const q = pa[i] + weight * (static_cast<float>(pb[i]) - pa[i]);
    outPositions[i] = surface.lo[i % 3] + surface.extent[i % 3] * (q / kSurfaceSteps);
  }
}

mochi::TransformRT PoseFromFloats(float const* values) {
  mochi::Quaternion const rotation{values[3], values[4], values[5], values[6]};
  return mochi::TransformRT(rotation, mochi::Real3{values[0], values[1], values[2]});
}

void PoseToFloats(mochi::TransformRT const& pose, float* outValues) {
  mochi::Real3 const t = pose.GetTranslation();
  auto const& q = pose.GetRotation().data;
  for (int i = 0; i < 3; ++i) {
    outValues[i] = static_cast<float>(t[i]);
  }
  for (int i = 0; i < 4; ++i) {
    outValues[3 + i] = static_cast<float>(q[i]);
  }
}

} // namespace superdex::replay
