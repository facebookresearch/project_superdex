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

// The browser runtime: Mochi steps a scene in WebAssembly and mochi_renderer (Filament on WebGL2)
// draws it on the module's canvas, lit like SuperDex Studio's viewport. It runs on a page's main
// thread, or in a worker drawing to an OffscreenCanvas; embed/superdex-embed.js hosts it.
//
// The host drives it through the functions viewer.cpp exports:
//   - superdex_command(json) -> json: load a scene, play, pause, step, set the physics rate or the
//     camera, and the scene's own commands (see RunCommand).
//   - superdex_pointer(kind, x, y) and superdex_wheel(deltaY): mouse input, in CSS pixels from the
//     canvas' top left. Kinds: 0 down, 1 move, 2 up.
//   - superdex_touch(kind, x, y, radius): a finger, which grabs the nearest body within radius of
//     where it lands, and superdex_orbit(dx, dy, zoom): two fingers turning and zooming the camera.
//   - superdex_pan(dx, dy): slides the camera so that the scene at the target's depth follows a
//     drag of (dx, dy) CSS pixels.
//   - superdex_resize(width, height, cssWidth, cssHeight): the drawing buffer [px] and CSS size.
// and through the module object:
//   - Module.running (host -> runtime): it steps and draws only while true. Before, it draws a few
//     frames of a loaded scene to compile shaders, then waits.
//   - Module.onEvent(json) (runtime -> host): {"type": "revealed"} once the first frame of a
//     running scene is drawn, then the scene's events, e.g. {"type": "looped"}.
//   - Module.onFrame(simTime) after each frame it draws, and Module.onStatus(json) twice a second
//     (runtime -> host).
// The runtime calls these in the middle of a frame or a command: they must not call back into it,
// but defer that, e.g. with queueMicrotask, as embed/superdex-embed.js does.

#include "orbit_camera.h"

#include <mochi_physics/mochi_physics.h>
#include <superdex_physics.h>

#include <math/mat4.h>
#include <math/vec3.h>
#include <math/vec4.h>

#include <picojson/picojson.h>

#include <array>
#include <string>
#include <string_view>
#include <vector>

namespace mochi {
class CoordinateSpaceConverter;
} // namespace mochi

namespace mochi_renderer {
class DebugDraw;
class Mesh;
class ResourceManager;
class Scene;
class SceneObject;
} // namespace mochi_renderer

namespace superdex::web {

constexpr float kFieldOfViewDegrees = 45.f; // vertical
constexpr filament::math::float4 kHighlightColor{1.0f, 0.55f, 0.1f, 1.0f};

/* @brief Sets @p camera from a "camera" command's or option's fields, each optional: "target"
 * [x, y, z] [m], "yaw" about Z from X and "pitch" above the XY plane [deg], "distance" [m]. */
void ApplyCameraArgs(picojson::object const& args, OrbitCamera& camera);

/* @brief What a scene draws with. Simulation coordinates are Z up (FLU); @ref toRender converts
 * them to the renderer's. */
struct RenderContext {
  mochi_renderer::Scene* scene = nullptr;
  mochi_renderer::ResourceManager* resources = nullptr;
  mochi_renderer::DebugDraw* debugDraw = nullptr;
  mochi::CoordinateSpaceConverter const* toRender = nullptr;
  /* @brief The scene time the viewer owes the scene but has not stepped [s]: the frame shows the
   * scene's simulation time plus this. */
  double timeSinceStep = 0.0;
  OrbitCamera orbit{};
};

/* @brief A point in simulation coordinates, in the renderer's. */
[[nodiscard]] filament::math::float3 ToRender(RenderContext const& render, mochi::Real3 const& p);

/* @brief Adds an instance of the glTF render model at @p path to the scene, or returns null after
 * printing why. */
mochi_renderer::SceneObject* AddRenderModel(RenderContext const& render, std::string const& path);

/* @brief A directed camera's vertical field of view [deg] on a canvas @p aspect wide (width over
 * height): @p fovDegrees frames a 16:9 picture, which a narrower canvas widens to keep its sides.
 */
[[nodiscard]] double FitShotFieldOfView(double fovDegrees, double aspect);

/* @brief A skinned render model at rest: the model in its root's frame, scaled, and each bone's
 * rest pose in that frame. */
struct SkinRest {
  mochi::TransformRT rootFromModel = mochi::TransformRT::Identity();
  mochi::Real3 scale = {1.0f, 1.0f, 1.0f};
  std::vector<mochi::TransformRT> rootFromBoneRest;
};

/* @brief The inverses of @p rest's bone rest poses in its model's frame, in render space. */
[[nodiscard]] std::vector<filament::math::mat4f> GetSkinRestInverses(
    RenderContext const& render,
    SkinRest const& rest);

/* @brief The bone matrices of a skin posed by @p rootFromBones: bone b carries the model from its
 * rest pose by rootFromBones[b] * inverse(rootFromBoneRest[b]), as Studio's TunerSkin does. */
void GetSkinBoneMatrices(
    RenderContext const& render,
    SkinRest const& rest,
    std::vector<filament::math::mat4f> const& restInverses,
    std::vector<mochi::TransformRT> const& rootFromBones,
    std::vector<filament::math::mat4f>& outBoneMatrices);

/* @brief Places a skinned @p model at @p worldFromRoot * rootFromModel with @p boneMatrices. */
void PlaceSkin(
    RenderContext const& render,
    SkinRest const& rest,
    mochi::TransformRT const& worldFromRoot,
    std::vector<filament::math::mat4f> const& boneMatrices,
    mochi_renderer::SceneObject& model);

/* @brief A deforming surface's nodes as render-space vertices: @p positions and @p normals are in
 * simulation coordinates, three values per node. Without normals, each node gets the area-weighted
 * normal of its triangles in @p triangles. */
void ToRenderVertices(
    RenderContext const& render,
    std::vector<mochi::real> const& positions,
    std::vector<mochi::real> const& normals,
    std::vector<int> const& triangles,
    std::vector<float>& outPositions,
    std::vector<float>& outNormals);

/* @brief A deforming surface of render-space vertices (see ToRenderVertices), lit in @p color,
 * whose vertices move with Mesh::Update. */
mochi_renderer::Mesh* AddSurfaceMesh(
    RenderContext const& render,
    std::vector<float> const& positions,
    std::vector<float> const& normals,
    std::vector<int> const& triangles,
    filament::math::float3 const& color);

/* @brief A ray through the pointer, from the camera, in simulation coordinates. */
struct PointerRay {
  mochi::Real3 origin = {};
  mochi::Real3 direction = {}; // unit length
};

/* @brief A simulation the viewer steps with a fixed time step of at most 1/60 s, and draws. */
class ViewerScene {
 public:
  virtual ~ViewerScene() = default;

  [[nodiscard]] virtual double GetTimeStep() const = 0;
  /* @brief Changes the time step [s], or returns false if the scene's is fixed. */
  virtual bool SetTimeStep(double /*timeStep*/) {
    return false;
  }
  virtual void Step() = 0;
  [[nodiscard]] virtual double GetSimulationTime() const = 0;
  [[nodiscard]] virtual OrbitCamera GetInitialCamera() const = 0;

  /* @brief Adds the scene's objects to the renderer, once. */
  virtual bool SetUpRendering(RenderContext const& render) = 0;
  /* @brief Moves them to the current state, before each frame is drawn. The debug draw is cleared
   * before and committed after. */
  virtual void UpdateRendering(RenderContext const& render) = 0;

  /* @brief The scene's part of the status: e.g. its file and number of bodies. */
  [[nodiscard]] virtual std::string GetStatus() const = 0;
  /* @brief Adds what a host can do with the scene to a "load" command's result, e.g. its loads. */
  virtual void Describe(picojson::object& /*outResult*/) const {}
  /* @brief Runs a command the viewer does not know, e.g. "drive". Returns false if @p op is not
   * the scene's either; otherwise fills @p outResult, with "error" on failure. */
  virtual bool RunCommand(
      std::string const& /*op*/,
      picojson::object const& /*args*/,
      picojson::object& /*outResult*/) {
    return false;
  }

  /* @brief A point the camera's target follows across the ground, such as a walking robot's root,
   * where this frame drew it, or false. */
  [[nodiscard]] virtual bool GetFollowPoint(mochi::Real3& /*outPoint*/) const {
    return false;
  }
  /* @brief The camera the scene directs this frame, e.g. a replay's shot following a body, and its
   * vertical field of view [deg] for a 16:9 picture (a narrower canvas widens it to keep the
   * picture's sides): returns false to leave the camera to the pointer and "camera" commands. */
  virtual bool GetDirectedCamera(OrbitCamera& /*outCamera*/, double& /*outFovDegrees*/) const {
    return false;
  }
  /* @brief The pointer or a "camera" command moved the camera: a scene directing it lets go. */
  virtual void OnCameraMoved() {}
  /* @brief Whether to draw like Studio's viewport (StudioLighting, see lighting.h) rather than
   * with the viewer's own lighting. */
  [[nodiscard]] virtual bool UsesStudioLighting() const {
    return false;
  }
  /* @brief Whether to draw in RoomLighting (see lighting.h), as a scene in a render-only room
   * does; it takes precedence over UsesStudioLighting. */
  [[nodiscard]] virtual bool UsesRoomLighting() const {
    return false;
  }

  /* @brief The world corners of each body's bounds that OnPointerDown can grab, for hosts that
   * decide where a finger grabs before the runtime sees it. */
  virtual void GetGrabTargets(std::vector<std::array<mochi::Real3, 8>>& /*outCorners*/) const {}

  /* @brief Returns true to take a pointer drag; otherwise the drag orbits the camera. */
  virtual bool OnPointerDown(PointerRay const& /*ray*/) {
    return false;
  }
  virtual void OnPointerMove(PointerRay const& /*ray*/) {}
  virtual void OnPointerUp() {}
};

/* @brief Tells the host about something that happened in the scene: @p type and the fields of
 * @p event (see Module.onEvent). */
void PostEvent(std::string const& type, picojson::object event = {});

/* @brief Sets up rendering on the module's canvas and hands frames to the browser's animation
 * frames; scenes come with "load" commands. Returns false after printing why if setup failed. */
bool RunViewer();

} // namespace superdex::web
