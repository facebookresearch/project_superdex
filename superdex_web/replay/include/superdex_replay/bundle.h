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

// A replay bundle (superdex.replay.bundle/0, see README.md): recorded episodes as a playlist of
// world poses per body, with what to draw for each body, the stage and the camera shots. The
// exporter writes it; ReplayScene and the offline host read it.

#include <mochi_core/utils/reflection.h>
#include <mochi_core/utils/transform_rt.h>

#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <vector>

namespace superdex::replay {

inline constexpr char const* kBundleFormat = "superdex.replay.bundle/0";
inline constexpr char const* kManifestFile = "manifest.json";
inline constexpr char const* kPosesFile = "poses.f32";
inline constexpr char const* kTimesFile = "times.f64";
/* x y z qx qy qz qw, world, Z up. */
inline constexpr int kPoseFloats = 7;
/* A body that moves faster than this between two samples was placed, not moved (an in-episode
 * reset): the sampler cuts instead of blending [m/s]. */
inline constexpr double kCutSpeed = 5.0;

/* What a body is drawn with: its render model, its actor's skin (on the actor's root), its recorded
 * collision mesh (Body::collision), a soft or rod actor's recorded surface (a DeformingSurface), or
 * nothing (a frame: a link with an empty render model, a skin's bone). */
enum class Tier { Model, Skin, Mesh, Surface, Frame };

} // namespace superdex::replay

MOCHI_ENUM_BEGIN(superdex::replay::Tier)
MOCHI_ENUM_ITEM(Model)
MOCHI_ENUM_ITEM(Skin)
MOCHI_ENUM_ITEM(Mesh)
MOCHI_ENUM_ITEM(Surface)
MOCHI_ENUM_ITEM(Frame)
MOCHI_ENUM_END()

namespace superdex::replay {

struct SkinBone {
  /* The body the bone follows, or -1. */
  int body = -1;
  /* The bone's link in the skin's frame at the rest pose. */
  mochi::TransformRT frameFromBoneRest = mochi::TransformRT::Identity();

  MOCHI_STRUCT_BEGIN(superdex::replay::SkinBone)
  MOCHI_FIELD(body)
  MOCHI_FIELD(frameFromBoneRest)
  MOCHI_STRUCT_END()
};

/* A skinned collision mesh (a glove over an articulated actor's links), on the actor's root body,
 * posed by its bones as a skin is. */
struct CollisionSkin {
  /* Its file in the bundle ("assets/<XXH3-64>.skin", see SkinnedMesh), or empty for none. */
  std::string asset;
  /* Bone b: the link body it follows (-1: none, it keeps its rest pose) and that link's pose in the
   * actor's frame at rest. */
  std::vector<SkinBone> bones;

  MOCHI_STRUCT_BEGIN(superdex::replay::CollisionSkin)
  MOCHI_FIELD(asset)
  MOCHI_FIELD(bones)
  MOCHI_STRUCT_END()
};

/* Bones per vertex of a SkinnedMesh. */
inline constexpr int kSkinWeights = 4;

/* A skinned collision mesh's file: little-endian uint32 vertex count V and triangle count T, then
 * float32 x y z per vertex (in the actor's frame at rest), uint32 vertex indices per triangle,
 * uint32 bone indices (into CollisionSkin::bones) and float32 weights, kSkinWeights per vertex. */
struct SkinnedMesh {
  std::vector<float> positions;
  std::vector<uint32_t> indices;
  std::vector<uint32_t> bones;
  std::vector<float> weights;
};

[[nodiscard]] std::vector<char> SkinnedMeshToBytes(SkinnedMesh const& mesh);
/* @brief Reads the SkinnedMesh at @p path, or returns false. */
bool ReadSkinnedMesh(std::string const& path, SkinnedMesh& out);

/* A soft or rod actor's recorded surface, deforming (a Surface visual's file, "assets/<XXH3-64>
 * .surface"): little-endian uint32 vertex count V, triangle count T and keyframe count K; float32 x
 * y z of the vertices' lowest corner and of their extent; uint32 vertex indices per triangle;
 * uint32 per keyframe its sample (in Bundle::times), increasing, with one at each episode's first
 * sample; then per keyframe, per vertex, uint16 x y z from that corner (0) across the extent
 * (kSurfaceSteps), in the body's frame. */
struct DeformingSurface {
  mochi::Real3 lo = {0.0f, 0.0f, 0.0f};
  mochi::Real3 extent = {0.0f, 0.0f, 0.0f};
  std::vector<uint32_t> indices;
  std::vector<uint32_t> samples;
  std::vector<uint16_t> positions;

  [[nodiscard]] size_t GetNumVertices() const {
    return samples.empty() ? 0 : positions.size() / (3 * samples.size());
  }
};

/* A surface coordinate's steps across its extent. */
inline constexpr float kSurfaceSteps = std::numeric_limits<uint16_t>::max();

[[nodiscard]] std::vector<char> DeformingSurfaceToBytes(DeformingSurface const& surface);
/* @brief Reads the DeformingSurface at @p path for a bundle of @p numSamples samples
 * (`Bundle::times`), or returns false, also when a keyframe is past them. */
bool ReadDeformingSurface(std::string const& path, size_t numSamples, DeformingSurface& out);

struct Visual {
  Tier tier = Tier::Frame;
  /* A model or skin's file in the bundle ("assets/<XXH3-64>.glb"), or a surface's. */
  std::string asset;
  /* A model or skin's file as recorded, relative to the SuperDex folder. */
  std::string source;
  /* Model: the model in the body's frame. Skin: the model in its frame body's frame at rest. */
  mochi::TransformRT bodyFromModel = mochi::TransformRT::Identity();
  mochi::Real3 scale = {1.0f, 1.0f, 1.0f};
  /* Skin: its bones. Its body (its actor's root) places it. */
  std::vector<SkinBone> bones;

  MOCHI_STRUCT_BEGIN(superdex::replay::Visual)
  MOCHI_FIELD(tier)
  MOCHI_FIELD(asset)
  MOCHI_FIELD(source)
  MOCHI_FIELD(bodyFromModel)
  MOCHI_FIELD(scale)
  MOCHI_FIELD(bones)
  MOCHI_STRUCT_END()
};

struct Body {
  /* Its entity path in the recording without "world/", e.g. "robot/links/base/link1"; an overlay's
   * is its own path, e.g. "lab/goals/goal.target" or "lab/goals/goal.target/links/l1". */
  std::string id;
  /* Its pose never changes: stored once. */
  bool isStatic = false;
  /* An overlay's layer, or empty. An overlay (a goal, say) is a see-through copy of a body drawn at
   * a pose recorded outside world/; its layer is that entity's parent path (e.g. "lab/goals"),
   * which a viewer can hide. */
  std::string layer;
  Visual visual;
  /* Its recorded collision mesh in the bundle ("assets/<XXH3-64>.f32": float32 x y z, three
   * vertices per triangle, in the body's frame), or empty. */
  std::string collision;
  /* An actor's skinned collision mesh. */
  CollisionSkin collisionSkin;
  /* Static bodies: their pose. Dynamic bodies: their track in the pose samples. */
  mochi::TransformRT staticPose = mochi::TransformRT::Identity();
  int track = -1;

  MOCHI_STRUCT_BEGIN(superdex::replay::Body)
  MOCHI_FIELD(id)
  MOCHI_FIELD_NAME(isStatic, "static")
  MOCHI_FIELD(layer)
  MOCHI_FIELD(visual)
  MOCHI_FIELD(collision)
  MOCHI_FIELD(collisionSkin)
  MOCHI_FIELD(staticPose)
  MOCHI_FIELD(track)
  MOCHI_STRUCT_END()
};

struct Episode {
  /* Its recording's file name, without the extension. */
  std::string name;
  std::string outcome;
  /* Its samples: firstSample .. firstSample + numSamples - 1, at Bundle::times. */
  int firstSample = 0;
  int numSamples = 0;
  /* Where it starts in the playlist [s]. */
  double start = 0.0;

  MOCHI_STRUCT_BEGIN(superdex::replay::Episode)
  MOCHI_FIELD(name)
  MOCHI_FIELD(outcome)
  MOCHI_FIELD(firstSample)
  MOCHI_FIELD(numSamples)
  MOCHI_FIELD(start)
  MOCHI_STRUCT_END()
};

/* A follow shot's target: the mean position over +-smoothing [s] of the body whose id is actor, or
 * of every drawn body of the actor whose id it is. The eye is target + offset. */
struct Follow {
  std::string actor;
  mochi::Real3 offset = {0.0f, 0.0f, 0.0f};
  double smoothing = 0.0;

  MOCHI_STRUCT_BEGIN(superdex::replay::Follow)
  MOCHI_FIELD(actor)
  MOCHI_FIELD(offset)
  MOCHI_FIELD(smoothing)
  MOCHI_STRUCT_END()
};

/* A camera: fixed, or following a body. Vertical field of view. */
struct Shot {
  std::string name;
  mochi::Real3 eye = {1.0f, -1.0f, 1.0f};
  mochi::Real3 target = {0.0f, 0.0f, 0.0f};
  double fovDeg = 55.0;
  std::optional<Follow> follow;

  MOCHI_STRUCT_BEGIN(superdex::replay::Shot)
  MOCHI_FIELD(name)
  MOCHI_FIELD(eye)
  MOCHI_FIELD(target)
  MOCHI_FIELD(fovDeg)
  MOCHI_FIELD(follow)
  MOCHI_STRUCT_END()
};

/* A box under a fixed bot's base that floats, in the world. Only bundles exported before Dec 25,
 * 2026 have them: the exporter now reports a base without a support instead. */
struct Pedestal {
  mochi::Real3 center = {0.0f, 0.0f, 0.0f};
  mochi::Real3 size = {0.0f, 0.0f, 0.0f};

  MOCHI_STRUCT_BEGIN(superdex::replay::Pedestal)
  MOCHI_FIELD(center)
  MOCHI_FIELD(size)
  MOCHI_STRUCT_END()
};

/* A recorded body a render-only scene hid (a lab table a prop replaces, a bin a stand-in draws),
 * with what it drew before. */
struct SceneHidden {
  std::string body;
  Visual visual;

  MOCHI_STRUCT_BEGIN(superdex::replay::SceneHidden)
  MOCHI_FIELD(body)
  MOCHI_FIELD(visual)
  MOCHI_STRUCT_END()
};

/* The stage as it was before its render-only scene was added (README.md, Scenes), so that a viewer
 * can draw the replay barebones (see StripScene). */
struct SceneBase {
  double groundHeight = 0.0;
  std::vector<Pedestal> pedestals;
  std::vector<SceneHidden> hidden;

  MOCHI_STRUCT_BEGIN(superdex::replay::SceneBase)
  MOCHI_FIELD(groundHeight)
  MOCHI_FIELD(pedestals)
  MOCHI_FIELD(hidden)
  MOCHI_STRUCT_END()
};

struct Stage {
  /* The ground, where shadows fall [m]. */
  double groundHeight = 0.0;
  /* The drawn bodies' bounds over the playlist, which the ground grid covers [m]. */
  mochi::Real3 lo = {0.0f, 0.0f, 0.0f};
  mochi::Real3 hi = {0.0f, 0.0f, 0.0f};
  std::vector<Pedestal> pedestals;
  /* The render-only scene the bodies "render_scene.<name>/..." draw (a room with its own floor, so
   * no ground grid is drawn), or empty for none (README.md, Scenes). */
  std::string renderScene;
  /* With a render-only scene: the stage without it. */
  std::optional<SceneBase> sceneBase;

  MOCHI_STRUCT_BEGIN(superdex::replay::Stage)
  MOCHI_FIELD(groundHeight)
  MOCHI_FIELD(lo)
  MOCHI_FIELD(hi)
  MOCHI_FIELD(pedestals)
  MOCHI_FIELD(renderScene)
  MOCHI_FIELD(sceneBase)
  MOCHI_STRUCT_END()
};

/* The manifest is the reflected fields, as JSON with defaults left out, plus "format" and the
 * playlist's "duration" for hosts that read only the manifest. */
struct Bundle {
  std::vector<Body> bodies;
  std::vector<Episode> episodes;
  std::vector<Shot> shots;
  Stage stage;
  int numTracks = 0;
  /* Per sample: its time in its episode [s]. */
  std::vector<double> times;
  /* Per sample, per track, kPoseFloats values. */
  std::vector<float> poses;

  MOCHI_STRUCT_BEGIN(superdex::replay::Bundle)
  MOCHI_ATTRIBUTE(NoSerializeDefaults())
  MOCHI_FIELD(bodies)
  MOCHI_FIELD(episodes)
  MOCHI_FIELD(shots)
  MOCHI_FIELD(stage)
  MOCHI_FIELD(numTracks)
  MOCHI_STRUCT_END()
};

/* @brief Reads the bundle whose manifest is at @p manifestPath, or returns false with @p outError
 * set. Asset paths stay relative to the manifest's folder. */
bool ReadBundle(std::string const& manifestPath, Bundle& outBundle, std::string& outError);

/* @brief Writes the manifest and the sample files into @p directory (the assets are the
 * exporter's), or returns false with @p outError set. */
bool WriteBundle(Bundle const& bundle, std::string const& directory, std::string& outError);

/* @brief Draws @p bundle barebones (the "scene none" option, README.md Scenes): drops its
 * render-only scene's bodies ("render_scene." ids) and, from Stage::sceneBase, draws the bodies the
 * scene hid as before and restores the ground and pedestals, so that no room is drawn and the
 * ground grid is. Returns whether the bundle had a scene. A bundle exported before sceneBase keeps
 * its hidden bodies hidden and its room floor's ground; export it again with --scene none for
 * those. */
bool StripScene(Bundle& bundle);

/* @brief For a viewer's "scene" option: auto (the bundle's scene, the default) or a scene name draw
 * the bundle as it is (a name that is not the bundle's scene draws it barebones); none draws it
 * barebones. Returns whether the scene was stripped. */
bool ApplySceneOption(Bundle& bundle, std::string const& scene);

/* @brief The playlist's length [s]: the episodes, with a hold between each two. */
[[nodiscard]] double GetDuration(Bundle const& bundle);

/* @brief Where the playlist is at a time: an episode and two of its samples to blend. */
struct Cursor {
  int episode = 0;
  int sampleA = 0;
  int sampleB = 0;
  /* Blend from A (0) to B (1). */
  float alpha = 0.0f;
};

/* @brief The cursor at playlist time @p time [s], clamped to the playlist. Within an episode
 * positions blend linearly and rotations spherically, but a body faster than kCutSpeed jumps; in a
 * hold the last sample stays. */
[[nodiscard]] Cursor Locate(Bundle const& bundle, double time);

/* @brief Every body's world pose at @p cursor, in Bundle::bodies order. */
void GetBodyPoses(
    Bundle const& bundle,
    Cursor const& cursor,
    std::vector<mochi::TransformRT>& outWorldFromBodies);

/* @brief @p surface's vertices at @p cursor, x y z in its body's frame: blended linearly in time
 * between its keyframes around the cursor, holding the last one of the episode after it. */
void GetSurfacePositions(
    Bundle const& bundle,
    DeformingSurface const& surface,
    Cursor const& cursor,
    std::vector<mochi::real>& outPositions);

/* @brief A shot's camera at playlist time @p time, Z up: a follow shot's target averages its body
 * over its smoothing window, so the camera at any time is the same however it was reached. */
struct Camera {
  mochi::Real3 eye = {1.0f, -1.0f, 1.0f};
  mochi::Real3 target = {0.0f, 0.0f, 0.0f};
  double fovDeg = 55.0;
};
[[nodiscard]] Camera EvaluateShot(Bundle const& bundle, Shot const& shot, double time);

/* @brief Where the SuperDex folder is below the monorepo root, as the build defines it
 * (SUPERDEX_REPLAY_FOLDER_IN_MONOREPO); empty when the build defines none. */
#ifdef SUPERDEX_REPLAY_FOLDER_IN_MONOREPO
inline constexpr char const* kSuperdexInCheckout = SUPERDEX_REPLAY_FOLDER_IN_MONOREPO;
#else
inline constexpr char const* kSuperdexInCheckout = "";
#endif

/* @brief The SuperDex folder, which recorded files are relative to: @p given, else the outermost
 * folder holding the working directory whose assets/ has a subfolder holding a .superdex_root (as
 * superdex_recorder finds it), else the working directory's kSuperdexInCheckout if it is one (run
 * from the monorepo root), else empty. */
[[nodiscard]] std::string FindSuperdexRoot(std::string const& given);

/* @brief A pose from kPoseFloats values, and back. */
[[nodiscard]] mochi::TransformRT PoseFromFloats(float const* values);
void PoseToFloats(mochi::TransformRT const& pose, float* outValues);

} // namespace superdex::replay
