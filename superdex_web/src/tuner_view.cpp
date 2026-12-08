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

// A tuner file, prefab or SuperDex scene in the viewer: each body's render model, placed from its
// pose, and each soft or rod actor's surface, deformed as simulated (its render model when that is
// the surface's mesh, a rod without a surface as a tube along its centerline). Drag a rigid body to
// pull it; a scripted tuner file can loop. Its loads can be driven live with the "drive" and
// "release" commands, and its script turned off with "script". "show" draws the render models, what
// the bodies collide with, or both, with the render models see-through.

#include "tuner_scene.h"
#include "views.h"

#include <mochi_core/utils/coordinate_space_converter.h>
#include <mochi_renderer/debug.h>
#include <mochi_renderer/deformable_model_instance.h>
#include <mochi_renderer/mesh.h>
#include <mochi_renderer/resource.h>
#include <mochi_renderer/resource_manager.h>
#include <mochi_renderer/scene.h>
#include <mochi_renderer/scene_object.h>
#include <mochi_renderer/type_conversions.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <functional>
#include <string>
#include <vector>

namespace superdex::web {

namespace {

constexpr filament::math::float4 kGray{0.75f, 0.75f, 0.78f, 1.0f};
// Deformable surfaces without a render model of their own.
constexpr filament::math::float3 kSoftColor{0.86f, 0.72f, 0.45f};
constexpr filament::math::float4 kRodColor{0.35f, 0.55f, 0.85f, 1.0f};
constexpr filament::math::float4 kTrackedHandColor{0.2f, 0.8f, 1.0f, 1.0f};
// See-through render models over the collision meshes.
constexpr filament::math::float3 kGhostColor{0.85f, 0.87f, 0.9f};
constexpr float kGhostAlpha = 0.25f;

// What the scene draws: its render models, what its bodies collide with, or both, the render models
// see-through.
enum class Show { Render, Collision, Both };

char const* ShowName(Show show) {
  switch (show) {
    case Show::Render:
      return "render";
    case Show::Collision:
      return "collision";
    case Show::Both:
      return "both";
  }
  return "";
}

// A color of its own for each collision mesh, from the body's name, as Studio colors them.
filament::math::float3 CollisionColor(std::string const& name) {
  float const hue = static_cast<float>(std::hash<std::string>{}(name) % 360) / 60.0f;
  float const x = 1.0f - std::abs(std::fmod(hue, 2.0f) - 1.0f);
  int const sector = static_cast<int>(hue);
  filament::math::float3 const rgb = sector == 0 ? filament::math::float3{1.0f, x, 0.0f}
      : sector == 1                              ? filament::math::float3{x, 1.0f, 0.0f}
      : sector == 2                              ? filament::math::float3{0.0f, 1.0f, x}
      : sector == 3                              ? filament::math::float3{0.0f, x, 1.0f}
      : sector == 4                              ? filament::math::float3{x, 0.0f, 1.0f}
                                                 : filament::math::float3{1.0f, 0.0f, x};
  // Saturation 0.6, value 0.9.
  return 0.9f * (0.4f + 0.6f * rgb);
}

// The color of a collision mesh's triangle edges, as Studio draws them: the surface's hue, half a
// unit of value lighter or darker.
filament::math::float3 WireframeColor(filament::math::float3 const& surface) {
  float const value = std::max({surface.x, surface.y, surface.z});
  float const edges = value < 0.5f ? value + 0.5f : value - 0.5f;
  return value > 0.0f ? surface * (edges / value) : filament::math::float3{0.5f};
}

// A deformable actor's nodes as renderer-space vertices. Without normals (before the first step)
// they get each node's area-weighted triangle normal.
void ToRenderVertices(
    RenderContext const& render,
    std::vector<mochi::real> const& positions,
    std::vector<mochi::real> const& normals,
    std::vector<int> const& triangles,
    std::vector<float>& outPositions,
    std::vector<float>& outNormals) {
  size_t const numNodes = positions.size() / 3;
  auto const node = [&](std::vector<mochi::real> const& values, size_t i) {
    return mochi::Real3{values[3 * i], values[3 * i + 1], values[3 * i + 2]};
  };
  std::vector<mochi::real> computed;
  if (normals.size() != positions.size()) {
    computed.assign(positions.size(), 0_r);
    for (size_t t = 0; t + 2 < triangles.size(); t += 3) {
      size_t const a = triangles[t];
      size_t const b = triangles[t + 1];
      size_t const c = triangles[t + 2];
      mochi::Real3 const n = mochi::Cross(
          node(positions, b) - node(positions, a), node(positions, c) - node(positions, a));
      for (size_t i : {a, b, c}) {
        for (int k = 0; k < 3; ++k) {
          computed[3 * i + k] += n[k];
        }
      }
    }
  }
  std::vector<mochi::real> const& nodeNormals = computed.empty() ? normals : computed;
  outPositions.resize(3 * numNodes);
  outNormals.resize(3 * numNodes);
  for (size_t i = 0; i < numNodes; ++i) {
    filament::math::float3 const p = ToRender(render, node(positions, i));
    mochi::Real3 n = node(nodeNormals, i);
    mochi::real const length = mochi::Norm(n);
    n = length > 0_r ? n * (1_r / length) : mochi::Real3{0_r, 0_r, 1_r};
    mochi::Real3 const rn = render.toRender->DirectionToOutput(n);
    for (int k = 0; k < 3; ++k) {
      outPositions[3 * i + k] = p[k];
      outNormals[3 * i + k] = static_cast<float>(rn[k]);
    }
  }
}

// A JSON array of three numbers.
bool ToPoint(picojson::value const& value, mochi::Real3& outPoint) {
  if (!value.is<picojson::array>() || value.get<picojson::array>().size() != 3) {
    return false;
  }
  for (int i = 0; i < 3; ++i) {
    picojson::value const& coordinate = value.get<picojson::array>()[i];
    if (!coordinate.is<double>()) {
      return false;
    }
    outPoint[i] = static_cast<mochi::real>(coordinate.get<double>());
  }
  return true;
}

char const* LoadTypeName(tuner::LoadType type) {
  switch (type) {
    case tuner::LoadType::Force:
      return "Force";
    case tuner::LoadType::Torque:
      return "Torque";
    case tuner::LoadType::JointEffort:
      return "JointEffort";
    case tuner::LoadType::PosePath:
      return "PosePath";
    case tuner::LoadType::ControllerInput:
      return "ControllerInput";
  }
  return "";
}

// The largest magnitude the script applies: what a host's control for the load should press with.
double GetScriptedMagnitude(tuner::LoadSpec const& load) {
  if (load.profile.kind != tuner::ProfileKind::Keyframes) {
    return std::abs(load.profile.offset) + std::abs(load.profile.magnitude);
  }
  double magnitude = 0.0;
  for (tuner::ProfileKey const& key : load.profile.keys) {
    magnitude = std::max(magnitude, static_cast<double>(std::abs(key.value)));
  }
  return magnitude;
}

picojson::value ToJson(mochi::Real3 const& v) {
  return picojson::value(
      picojson::array{
          picojson::value(static_cast<double>(v[0])),
          picojson::value(static_cast<double>(v[1])),
          picojson::value(static_cast<double>(v[2]))});
}

class TunerView final : public ViewerScene {
 public:
  TunerView(std::unique_ptr<TunerScene> scene, TunerViewOptions options)
      : _scene(std::move(scene)), _options(std::move(options)) {
    _loop = _options.loop.value_or(false);
    _scripted =
        std::string_view(_options.path).ends_with(tuner::kTunerFileExtension) || _scene->HasHands();
  }

  double GetTimeStep() const override {
    return _scene->GetTimeStep();
  }

  bool SetTimeStep(double timeStep) override {
    _scene->SetTimeStep(timeStep);
    _options.scene.timeStep = timeStep; // for replays
    return true;
  }

  void Step() override {
    // With the script off the scene runs on past the script's end.
    if (_scripted && _scene->IsScriptEnabled() &&
        _scene->GetSimulationTime() >= _scene->GetDuration()) {
      if (_loop) {
        // Replay the script from the start; the same file gives the same bodies.
        std::string error;
        if (auto scene = TunerScene::Load(_options.path, _options.scene, error)) {
          _scene = std::move(scene);
          PostEvent("looped");
        } else {
          // Stop looping rather than retry every step.
          _loop = false;
          _ended = true;
          PostEvent("ended", {{"error", picojson::value(error)}});
        }
      } else if (!_ended) {
        _ended = true;
        PostEvent("ended");
      }
    }
    _scene->Step();
  }

  double GetSimulationTime() const override {
    return _scene->GetSimulationTime();
  }

  OrbitCamera GetInitialCamera() const override {
    if (_options.camera.has_value()) {
      return *_options.camera;
    }
    // Frame the bodies' bounds.
    mochi::Aabb const bounds = _scene->GetBounds();
    OrbitCamera camera;
    camera.yaw = 0.45;
    camera.pitch = 0.3;
    camera.target = bounds.GetCenter();
    double const radius = 0.5 * mochi::Norm(bounds.GetSize());
    camera.distance =
        std::max(0.2, 1.4 * radius / std::sin(0.5 * kFieldOfViewDegrees * M_PI / 180.0));
    return camera;
  }

  bool SetUpRendering(RenderContext const& render) override {
    for (TunerBody const& body : _scene->GetBodies()) {
      _objects.push_back(
          body.renderModelFile.empty() ? nullptr : AddRenderModel(render, body.renderModelFile));
    }
    auto const& deformables = _scene->GetDeformables();
    _deformableObjects.resize(deformables.size());
    for (int i = 0; i < static_cast<int>(deformables.size()); ++i) {
      if (deformables[i].surface != DeformableSurface::Centerline) {
        SetUpDeformable(render, i);
      }
    }
    for (TunerSkin const& skin : _scene->GetSkins()) {
      SkinObject object;
      object.model = AddRenderModel(render, skin.renderModelFile);
      mochi::TransformRT const modelFromRoot = mochi::Invert(skin.rootFromModel);
      for (mochi::TransformRT const& rootFromBone : skin.rootFromBoneRest) {
        object.restInverse.push_back(inverse(ToMatrix(render, modelFromRoot * rootFromBone)));
      }
      _skinObjects.push_back(object);
    }
    return true;
  }

  void UpdateRendering(RenderContext const& render) override {
    if (_show != _shown) {
      ApplyShow(render);
    }
    auto const& bodies = _scene->GetBodies();
    _scene->GetBodyPoses(_poses);
    for (size_t i = 0; i < bodies.size(); ++i) {
      for (mochi_renderer::SceneObject* object : {_objects[i], Get(_ghosts, i)}) {
        if (object != nullptr) {
          object->SetLocalTransform(
              _poses[i] * bodies[i].actorFromRenderModel,
              bodies[i].renderModelScale,
              render.toRender);
        }
      }
      mochi_renderer::WireframeMesh* const collision = Get(_collisionMeshes, i);
      if (collision != nullptr) {
        collision->SetLocalTransform(_poses[i], render.toRender);
      }
      bool const drawn = _show == Show::Render ? _objects[i] != nullptr : collision != nullptr;
      if (!drawn && bodies[i].link < 0) {
        DrawBounds(render, static_cast<int>(i));
      }
    }
    UpdateDeformables(render);
    UpdateSkins(render);
    // Where the tracked hands are, which the hands follow as far as nothing stops them: drawn over
    // everything, so it shows where it passes through what stops the hands.
    _scene->GetTrackedHandBones(_trackedBones);
    for (auto const& [from, to] : _trackedBones) {
      filament::math::float3 const a = ToRender(render, from);
      filament::math::float3 const b = ToRender(render, to);
      render.debugDraw->DrawSolidCylinder(a, b - a, 0.0015f, kTrackedHandColor, 6, false, true);
      render.debugDraw->DrawSolidSphere(b, 0.003f, kTrackedHandColor, 6, 8, true);
    }
    mochi::Real3 attachment;
    mochi::Real3 hand;
    if (_scene->GetDrag(attachment, hand)) {
      render.debugDraw->DrawLine(
          ToRender(render, attachment), ToRender(render, hand), kHighlightColor);
      render.debugDraw->DrawSolidSphere(ToRender(render, attachment), 0.003f, kHighlightColor);
      render.debugDraw->DrawSolidSphere(ToRender(render, hand), 0.005f, kHighlightColor);
    }
  }

  std::string GetStatus() const override {
    std::string status = std::filesystem::path(_options.path).filename().string() + "   |   " +
        std::to_string(_scene->GetBodies().size()) + " bodies";
    if (!_scene->GetDeformables().empty()) {
      status += ", " + std::to_string(_scene->GetDeformables().size()) + " deformable";
    }
    return status;
  }

  void GetGrabTargets(std::vector<std::array<mochi::Real3, 8>>& outCorners) const override {
    for (int body = 0; body < static_cast<int>(_scene->GetBodies().size()); ++body) {
      if (!_scene->IsDraggable(body)) {
        continue;
      }
      mochi::Aabb const bounds = _scene->GetBodyBoundsLocal(body);
      mochi::TransformRT const pose = _scene->GetBodyPose(body);
      std::array<mochi::Real3, 8>& corners = outCorners.emplace_back();
      for (int c = 0; c < 8; ++c) {
        corners[c] = pose.TransformPoint(
            mochi::Real3{
                (c & 1) ? bounds.GetMax()[0] : bounds.GetMin()[0],
                (c & 2) ? bounds.GetMax()[1] : bounds.GetMin()[1],
                (c & 4) ? bounds.GetMax()[2] : bounds.GetMin()[2]});
      }
    }
    for (int deformable = 0; deformable < static_cast<int>(_scene->GetDeformables().size());
         ++deformable) {
      mochi::Aabb const bounds = _scene->GetDeformableBounds(deformable);
      std::array<mochi::Real3, 8>& corners = outCorners.emplace_back();
      for (int c = 0; c < 8; ++c) {
        corners[c] = mochi::Real3{
            (c & 1) ? bounds.GetMax()[0] : bounds.GetMin()[0],
            (c & 2) ? bounds.GetMax()[1] : bounds.GetMin()[1],
            (c & 4) ? bounds.GetMax()[2] : bounds.GetMin()[2]};
      }
    }
  }

  void Describe(picojson::object& outResult) const override {
    picojson::array loads;
    for (tuner::LoadSpec const& load : _scene->GetLoads()) {
      loads.emplace_back(
          picojson::object{
              {"name", picojson::value(load.name.c_str())},
              {"type", picojson::value(LoadTypeName(load.type))},
              {"target", picojson::value(load.target.c_str())},
              {"magnitude", picojson::value(GetScriptedMagnitude(load))}});
    }
    picojson::array bodies;
    for (TunerBody const& body : _scene->GetBodies()) {
      bodies.emplace_back(body.name);
    }
    outResult["loads"] = picojson::value(loads);
    outResult["bodies"] = picojson::value(bodies);
    outResult["duration"] = picojson::value(_scene->GetDuration());
    outResult["show"] = picojson::value(ShowName(_show));
    outResult["loop"] = picojson::value(_loop);
    outResult["script"] = picojson::value(_scene->IsScriptEnabled());
    outResult["hands"] = picojson::value(_scene->HasHands());
  }

  bool RunCommand(std::string const& op, picojson::object const& args, picojson::object& outResult)
      override {
    auto const arg = [&](char const* name) -> picojson::value const& {
      static picojson::value const s_null;
      auto const it = args.find(name);
      return it == args.end() ? s_null : it->second;
    };
    std::string error;
    if (op == "drive") {
      picojson::value const& value = arg("value");
      bool driven = false;
      if (value.is<double>()) {
        driven = _scene->DriveLoad(
            arg("load").to_str(), static_cast<mochi::real>(value.get<double>()), error);
      } else if (mochi::Real3 position; ToPoint(value, position)) {
        driven = _scene->DriveLoadTo(arg("load").to_str(), position, error);
      } else {
        error = "drive needs a value: a magnitude, or a position [x, y, z] for a pose path";
      }
      if (!driven) {
        outResult["error"] = picojson::value(error);
      }
      return true;
    }
    if (op == "release") {
      if (!_scene->ReleaseLoad(arg("load").to_str(), error)) {
        outResult["error"] = picojson::value(error);
      }
      return true;
    }
    if (op == "script") {
      // Turning it back on replays it from the start.
      if (!arg("on").evaluate_as_boolean()) {
        if (!_scene->SetScriptEnabled(false, error)) {
          outResult["error"] = picojson::value(error);
        }
      } else if (!_scene->IsScriptEnabled()) {
        if (auto scene = TunerScene::Load(_options.path, _options.scene, error)) {
          _scene = std::move(scene);
          _ended = false;
        } else {
          outResult["error"] = picojson::value(error);
        }
      }
      outResult["script"] = picojson::value(_scene->IsScriptEnabled());
      return true;
    }
    if (op == "show") {
      std::string const mode = arg("mode").to_str();
      if (mode == ShowName(Show::Render)) {
        _show = Show::Render;
      } else if (mode == ShowName(Show::Collision)) {
        _show = Show::Collision;
      } else if (mode == ShowName(Show::Both)) {
        _show = Show::Both;
      } else {
        outResult["error"] = picojson::value("show needs a mode: render, collision or both");
      }
      outResult["show"] = picojson::value(ShowName(_show));
      return true;
    }
    if (op == "poses") {
      auto const& bodies = _scene->GetBodies();
      _scene->GetBodyPoses(_poses);
      picojson::array poses;
      for (size_t i = 0; i < bodies.size(); ++i) {
        poses.emplace_back(
            picojson::object{
                {"name", picojson::value(bodies[i].name)},
                {"position", ToJson(_poses[i].GetTranslation())},
                {"rotation", ToJson(_poses[i].GetRotation().ToRotationVector())}});
      }
      outResult["bodies"] = picojson::value(poses);
      return true;
    }
    return false;
  }

  bool OnPointerDown(PointerRay const& ray) override {
    // The nearer of the body and the soft or rod actor under the pointer.
    mochi::Real3 localPoint;
    mochi::real bodyDistance = 0_r;
    int const body = _scene->PickBody(ray.origin, ray.direction, bodyDistance, localPoint);
    mochi::real deformableDistance = 0_r;
    int node = -1;
    int const deformable =
        _scene->PickDeformable(ray.origin, ray.direction, deformableDistance, node);
    if (body < 0 && deformable < 0) {
      return false;
    }
    bool const grabsBody = body >= 0 && (deformable < 0 || bodyDistance <= deformableDistance);
    _dragBody = grabsBody ? body : -1;
    _dragLocalPoint = localPoint;
    _dragDeformable = grabsBody ? -1 : deformable;
    _dragNode = node;
    _dragDistance = grabsBody ? bodyDistance : deformableDistance;
    OnPointerMove(ray);
    return true;
  }

  void OnPointerMove(PointerRay const& ray) override {
    // The target moves on the sphere around the camera where the body was grabbed.
    mochi::Real3 const target = ray.origin + _dragDistance * ray.direction;
    if (_dragBody >= 0) {
      _scene->SetDrag(_dragBody, _dragLocalPoint, target);
    } else if (_dragDeformable >= 0) {
      _scene->SetDeformableDrag(_dragDeformable, _dragNode, target);
    }
  }

  void OnPointerUp() override {
    _scene->ClearDrag();
  }

 private:
  template <typename T>
  static T* Get(std::vector<T*> const& objects, size_t i) {
    return i < objects.size() ? objects[i] : nullptr;
  }

  // A collision surface, flat-lit with its triangles' edges drawn over it, from the vertices in
  // `_vertexPositions` and `_vertexNormals`. A dynamic one's vertices can move with Update.
  mochi_renderer::WireframeMesh* AddCollisionMesh(
      RenderContext const& render,
      std::vector<int> const& triangles,
      std::string const& name,
      bool isDynamic = false) const {
    filament::math::float3 const color = CollisionColor(name);
    filament::math::float3 const edges = WireframeColor(color);
    return render.scene->AddSceneObjectToScene(
        mochi_renderer::WireframeMesh::CreateWireframeMesh(
            render.resources->GetEngine(),
            mochi::MakeConstSpan(_vertexPositions),
            mochi::MakeConstSpan(_vertexNormals),
            mochi::MakeConstSpan(triangles),
            render.resources->CreateWireframeMaterial({edges.x, edges.y, edges.z, 1.0f}),
            render.resources->CreateFlatLitOpaqueMaterial(color),
            /*isClosed=*/true,
            /*castShadows=*/true,
            isDynamic));
  }

  // Shows the render models, the collision meshes or both, creating what is shown the first time.
  void ApplyShow(RenderContext const& render) {
    bool const collision = _show != Show::Render;
    bool const ghosts = _show == Show::Both;
    auto const& bodies = _scene->GetBodies();
    auto const& skins = _scene->GetSkins();
    if (collision && _collisionMeshes.empty()) {
      std::vector<int> triangles;
      for (size_t i = 0; i < bodies.size(); ++i) {
        _scene->GetBodyCollisionMesh(static_cast<int>(i), _nodePositions, triangles);
        if (triangles.empty() || !bodies[i].collides) {
          _collisionMeshes.push_back(nullptr);
          continue;
        }
        ToRenderVertices(render, _nodePositions, {}, triangles, _vertexPositions, _vertexNormals);
        _collisionMeshes.push_back(AddCollisionMesh(render, triangles, bodies[i].name));
      }
      for (int i = 0; i < static_cast<int>(skins.size()); ++i) {
        if (skins[i].triangles.empty()) {
          continue;
        }
        _scene->GetSkinCollisionNodes(i, _nodePositions, _nodeNormals);
        ToRenderVertices(
            render,
            _nodePositions,
            _nodeNormals,
            skins[i].triangles,
            _vertexPositions,
            _vertexNormals);
        _skinObjects[i].collision =
            AddCollisionMesh(render, skins[i].triangles, skins[i].name, /*isDynamic=*/true);
      }
    }
    if (ghosts && _ghosts.empty()) {
      for (TunerBody const& body : bodies) {
        mochi_renderer::SceneObject* ghost =
            body.renderModelFile.empty() ? nullptr : AddRenderModel(render, body.renderModelFile);
        if (ghost != nullptr) {
          ghost->SetMaterial(
              render.resources->CreateLitSeeThroughMaterial(kGhostColor, kGhostAlpha));
          ghost->SetShadows(false, false);
        }
        _ghosts.push_back(ghost);
      }
      for (int i = 0; i < static_cast<int>(skins.size()); ++i) {
        _skinObjects[i].ghost = AddRenderModel(render, skins[i].renderModelFile);
        if (_skinObjects[i].ghost != nullptr) {
          _skinObjects[i].ghost->SetMaterial(
              render.resources->CreateLitSeeThroughMaterial(kGhostColor, kGhostAlpha));
          _skinObjects[i].ghost->SetShadows(false, false);
        }
      }
    }
    for (size_t i = 0; i < bodies.size(); ++i) {
      if (_objects[i] != nullptr) {
        _objects[i]->SetVisible(_show == Show::Render);
      }
      if (mochi_renderer::SceneObject* ghost = Get(_ghosts, i)) {
        ghost->SetVisible(ghosts);
      }
      if (mochi_renderer::WireframeMesh* mesh = Get(_collisionMeshes, i)) {
        mesh->SetVisible(collision);
      }
    }
    for (SkinObject const& skin : _skinObjects) {
      if (skin.model != nullptr) {
        skin.model->SetVisible(_show == Show::Render);
      }
      if (skin.ghost != nullptr) {
        skin.ghost->SetVisible(ghosts);
      }
      if (skin.collision != nullptr) {
        skin.collision->SetVisible(collision);
      }
    }
    _shown = _show;
  }

  // A transform in simulation coordinates as a renderer-space matrix.
  static filament::math::mat4f ToMatrix(RenderContext const& render, mochi::TransformRT const& t) {
    mochi::TransformRT const r = render.toRender->TransformToOutput(t);
    return filament::math::mat4f::translation(mochi_renderer::ToFilament(r.GetTranslation())) *
        filament::math::mat4f{mochi_renderer::ToFilament(r.GetRotation())};
  }

  // Poses each skin's render models by its bones, and moves its collision surface.
  void UpdateSkins(RenderContext const& render) {
    auto const& skins = _scene->GetSkins();
    for (int i = 0; i < static_cast<int>(skins.size()); ++i) {
      SkinObject const& object = _skinObjects[i];
      mochi::TransformRT worldFromRoot;
      _scene->GetSkinPose(i, worldFromRoot, _rootFromBones);
      mochi::TransformRT const modelFromRoot = mochi::Invert(skins[i].rootFromModel);
      _boneMatrices.resize(std::min(_rootFromBones.size(), object.restInverse.size()));
      // The model's scale applies outside its bones: their translations are in unscaled units.
      float const inverseScale = 1.0f / static_cast<float>(skins[i].renderModelScale[0]);
      for (size_t b = 0; b < _boneMatrices.size(); ++b) {
        _boneMatrices[b] =
            ToMatrix(render, modelFromRoot * _rootFromBones[b]) * object.restInverse[b];
        _boneMatrices[b][3].xyz *= inverseScale;
      }
      for (mochi_renderer::SceneObject* model : {object.model, object.ghost}) {
        if (model == nullptr) {
          continue;
        }
        model->SetLocalTransform(
            worldFromRoot * skins[i].rootFromModel, skins[i].renderModelScale, render.toRender);
        if (mochi_renderer::SkinnedModelInstance* skinned = model->AsSkinnedModelInstance()) {
          skinned->SetBoneMatrices(mochi::MakeConstSpan(_boneMatrices));
        }
      }
      if (object.collision != nullptr) {
        _scene->GetSkinCollisionNodes(i, _nodePositions, _nodeNormals);
        ToRenderVertices(
            render,
            _nodePositions,
            _nodeNormals,
            skins[i].triangles,
            _vertexPositions,
            _vertexNormals);
        object.collision->Update(
            mochi::MakeConstSpan(_vertexPositions), mochi::MakeConstSpan(_vertexNormals));
      }
    }
  }

  // A skin's render model, posed by its bones, its see-through copy for Show::Both, and its
  // collision surface, both made the first time they are shown.
  struct SkinObject {
    mochi_renderer::SceneObject* model = nullptr;
    mochi_renderer::SceneObject* ghost = nullptr;
    mochi_renderer::WireframeMesh* collision = nullptr;
    // Per bone: the inverse of its rest pose in the model's frame.
    std::vector<filament::math::mat4f> restInverse;
  };

  // A deformable actor's drawn surface: its render model when that is the surface's mesh (same
  // vertices and triangles), else a mesh of the surface itself.
  struct DeformableObject {
    mochi_renderer::DeformableModelInstance* renderModel = nullptr;
    mochi_renderer::Mesh* mesh = nullptr;
  };

  void SetUpDeformable(RenderContext const& render, int index) {
    TunerDeformable const& deformable = _scene->GetDeformables()[index];
    _scene->GetDeformableNodes(index, _nodePositions, _nodeNormals);
    ToRenderVertices(
        render, _nodePositions, _nodeNormals, deformable.indices, _vertexPositions, _vertexNormals);
    DeformableObject& object = _deformableObjects[index];
    if (!deformable.renderModelFile.empty()) {
      object.renderModel = AddDeformableRenderModel(render, deformable);
      if (object.renderModel != nullptr) {
        object.renderModel->SetVertices(
            mochi::MakeConstSpan(_vertexPositions), mochi::MakeConstSpan(_vertexNormals));
        return;
      }
    }
    object.mesh = render.scene->AddSceneObjectToScene(
        mochi_renderer::Mesh::CreateMesh(
            render.resources->GetEngine(),
            mochi::MakeConstSpan(_vertexPositions),
            mochi::MakeConstSpan(_vertexNormals),
            mochi::MakeConstSpan(deformable.indices),
            render.resources->CreateLitOpaqueMaterial(kSoftColor),
            /*isDynamic=*/true,
            /*isClosed=*/true));
  }

  // The deformable's render model, if its vertices and triangles are the surface's, or null after
  // printing why not.
  static mochi_renderer::DeformableModelInstance* AddDeformableRenderModel(
      RenderContext const& render,
      TunerDeformable const& deformable) {
    mochi_renderer::RenderModel* model =
        render.resources->LoadGltf(mochi::Path(deformable.renderModelFile));
    mochi::Error error;
    std::optional<mochi_renderer::DeformableMeshView> const mesh =
        model != nullptr ? model->GetDeformableMesh(error) : std::nullopt;
    int numNodes = 0;
    for (int i : deformable.indices) {
      numNodes = std::max(numNodes, i + 1);
    }
    if (!mesh.has_value() || static_cast<int>(mesh->restPositions.size()) != 3 * numNodes ||
        !std::equal(
            mesh->triangleIndices.begin(),
            mesh->triangleIndices.end(),
            deformable.indices.begin(),
            deformable.indices.end())) {
      std::printf(
          "[viewer] %s draws its simulated surface: its render model %s is not its visual mesh %s\n",
          deformable.name.c_str(),
          deformable.renderModelFile.c_str(),
          error.GetDescription());
      return nullptr;
    }
    std::unique_ptr<mochi_renderer::DeformableModelInstance> instance =
        model->GetDeformableInstance(error);
    if (instance == nullptr) {
      return nullptr;
    }
    return render.scene->AddSceneObjectToScene(std::move(instance));
  }

  void UpdateDeformables(RenderContext const& render) {
    auto const& deformables = _scene->GetDeformables();
    for (int i = 0; i < static_cast<int>(deformables.size()); ++i) {
      _scene->GetDeformableNodes(i, _nodePositions, _nodeNormals);
      if (deformables[i].surface == DeformableSurface::Centerline) {
        DrawCenterline(render, deformables[i]);
        continue;
      }
      DeformableObject const& object = _deformableObjects[i];
      ToRenderVertices(
          render,
          _nodePositions,
          _nodeNormals,
          deformables[i].indices,
          _vertexPositions,
          _vertexNormals);
      if (object.renderModel != nullptr) {
        object.renderModel->SetVertices(
            mochi::MakeConstSpan(_vertexPositions), mochi::MakeConstSpan(_vertexNormals));
      } else if (object.mesh != nullptr) {
        object.mesh->Update(
            mochi::MakeConstSpan(_vertexPositions), mochi::MakeConstSpan(_vertexNormals));
      }
    }
  }

  // A rod with no surface: a tube of its collider's radius along its centerline.
  void DrawCenterline(RenderContext const& render, TunerDeformable const& rod) const {
    auto const node = [&](int i) {
      return ToRender(
          render,
          mochi::Real3{
              _nodePositions[3 * i], _nodePositions[3 * i + 1], _nodePositions[3 * i + 2]});
    };
    auto const radius = static_cast<float>(rod.radius);
    for (size_t s = 0; s + 1 < rod.indices.size(); s += 2) {
      filament::math::float3 const a = node(rod.indices[s]);
      filament::math::float3 const b = node(rod.indices[s + 1]);
      render.debugDraw->DrawSolidCylinder(a, b - a, radius, kRodColor, 12, false);
      render.debugDraw->DrawSolidSphere(a, radius, kRodColor);
      render.debugDraw->DrawSolidSphere(b, radius, kRodColor);
    }
  }

  // A body without a render model, such as a tuner's pusher: the edges of its bounds.
  void DrawBounds(RenderContext const& render, int body) const {
    mochi::Aabb const bounds = _scene->GetBodyBoundsLocal(body);
    mochi::Real3 const lo = bounds.GetMin();
    mochi::Real3 const hi = bounds.GetMax();
    auto const corner = [&](int c) {
      mochi::Real3 const local{
          (c & 1) ? hi[0] : lo[0], (c & 2) ? hi[1] : lo[1], (c & 4) ? hi[2] : lo[2]};
      return ToRender(render, _poses[body].TransformPoint(local));
    };
    for (int c = 0; c < 8; ++c) {
      for (int axis = 0; axis < 3; ++axis) {
        if ((c & (1 << axis)) == 0) {
          render.debugDraw->DrawLine(corner(c), corner(c | (1 << axis)), kGray);
        }
      }
    }
  }

  std::unique_ptr<TunerScene> _scene;
  TunerViewOptions _options;
  bool _loop = false;
  // A tuner file, or a scene with hands, plays a script to its end.
  bool _scripted = false;
  bool _ended = false;
  std::vector<mochi_renderer::SceneObject*> _objects;
  // Created the first time they are shown.
  std::vector<mochi_renderer::WireframeMesh*> _collisionMeshes;
  std::vector<mochi_renderer::SceneObject*> _ghosts;
  Show _show = Show::Render;
  Show _shown = Show::Render;
  std::vector<DeformableObject> _deformableObjects;
  std::vector<SkinObject> _skinObjects;
  std::vector<mochi::TransformRT> _rootFromBones;
  std::vector<filament::math::mat4f> _boneMatrices;
  std::vector<mochi::TransformRT> _poses;
  std::vector<std::pair<mochi::Real3, mochi::Real3>> _trackedBones;
  // Scratch buffers for deformable actors' nodes and vertices.
  std::vector<mochi::real> _nodePositions;
  std::vector<mochi::real> _nodeNormals;
  std::vector<float> _vertexPositions;
  std::vector<float> _vertexNormals;
  int _dragBody = -1;
  mochi::Real3 _dragLocalPoint = {};
  int _dragDeformable = -1;
  int _dragNode = -1;
  mochi::real _dragDistance = 0_r; // along the pointer ray, from where it was grabbed
};

} // namespace

std::unique_ptr<ViewerScene> CreateTunerView(
    TunerViewOptions const& options,
    std::string& outError) {
  std::string error;
  std::unique_ptr<TunerScene> scene = TunerScene::Load(options.path, options.scene, error);
  if (scene == nullptr) {
    outError = "could not load " + options.path + ": " + error;
    return nullptr;
  }
  return std::make_unique<TunerView>(std::move(scene), options);
}

} // namespace superdex::web
