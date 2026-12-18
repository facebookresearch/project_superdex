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

// A tuner file, prefab or SuperDex scene in the viewer, drawn from its description and its frames
// (see scene_simulation.h): each body's render model, placed from its pose, and each soft or rod
// actor's surface, deformed as simulated (its render model when that is the surface's mesh, a rod
// without a surface as a tube along its centerline). Drag a body, soft or rod actor to pull it; a
// scripted tuner file can loop. Its loads can be driven live with the "drive" and "release"
// commands, and its script turned off with "script". "show" draws the render models, what the
// bodies collide with, or both, with the render models see-through.

#include "collision_style.h"
#include "scene_simulation.h"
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
#include <memory>
#include <optional>
#include <string>
#include <utility>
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
// The least width the start camera shows at what it frames, on a 16:9 canvas with the margin
// superdex_replay_export's shots keep, as those shots do (ShotSpec::minWidth) [m].
constexpr double kStartMinWidth = 1.0;
constexpr double kStartMargin = 1.15;
constexpr double kStartAspect = 16.0 / 9.0;
// A ray picks a soft or rod actor when it passes this close to a node of its drawn surface.
constexpr mochi::real kDeformablePickRadius = 0.01_r; // [m]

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

picojson::value ToJson(mochi::Real3 const& v) {
  return picojson::value(
      picojson::array{
          picojson::value(static_cast<double>(v[0])),
          picojson::value(static_cast<double>(v[1])),
          picojson::value(static_cast<double>(v[2]))});
}

std::array<mochi::Real3, 8> Corners(mochi::Aabb const& bounds) {
  std::array<mochi::Real3, 8> corners;
  for (int c = 0; c < 8; ++c) {
    corners[c] = mochi::Real3{
        (c & 1) ? bounds.GetMax()[0] : bounds.GetMin()[0],
        (c & 2) ? bounds.GetMax()[1] : bounds.GetMin()[1],
        (c & 4) ? bounds.GetMax()[2] : bounds.GetMin()[2]};
  }
  return corners;
}

// What contact arrows show, and the smallest magnitude each scale distinguishes.
enum class ContactArrows { None, Velocity, Force };
constexpr float kSmallestForce = 1e-5f; // 10 µN
constexpr float kSmallestVelocity = 1e-6f; // 1 µm/s

// One fixed color stop per decade over six decades. Never renormalize as the hand moves.
float ScaleLevel(mochi::real magnitude, float smallest) {
  return std::clamp(
      std::log10(std::max(smallest, static_cast<float>(magnitude)) / smallest), 0.0f, 6.0f);
}

filament::math::float4 ScaleColor(float level) {
  constexpr std::array<filament::math::float4, 7> colors{{
      {0.025f, 0.16f, 1.0f, 1.0f},
      {0.0f, 0.86f, 1.0f, 1.0f},
      {0.04f, 0.96f, 0.32f, 1.0f},
      {1.0f, 0.93f, 0.018f, 1.0f},
      {1.0f, 0.24f, 0.005f, 1.0f},
      {1.0f, 0.015f, 0.055f, 1.0f},
      {1.0f, 0.03f, 0.78f, 1.0f},
  }};
  int const i = std::min(5, static_cast<int>(level));
  return colors[i] + (colors[i + 1] - colors[i]) * (level - i);
}

size_t DrawContacts(
    RenderContext const& render,
    mochi::TransformRT const& viewFromScene,
    std::vector<ContactSample> const& contacts,
    ContactArrows arrows) {
  using mochi::real;
  using mochi::Real3;
  constexpr filament::math::float4 cyan{0.0f, 0.78f, 0.87f, 1.0f};
  real const radius = static_cast<real>(std::max(0.00032, render.orbit.distance * 0.00155));
  OrbitCamera right = render.orbit;
  OrbitCamera up = render.orbit;
  right.target = up.target = {};
  PanOrbitCamera(right, 1.0, 0.0);
  PanOrbitCamera(up, 0.0, 1.0);
  bool const forces = arrows == ContactArrows::Force;
  float const smallest = forces ? kSmallestForce : kSmallestVelocity;
  auto const vectorOf = [forces](ContactSample const& sample) -> mochi::Real3 const& {
    return forces ? sample.force : sample.velocity;
  };
  size_t drawn = 0;
  if (arrows != ContactArrows::None) {
    Real3 const back = mochi::Cross(right.target, up.target);
    Real3 const eye = render.orbit.target + back * static_cast<real>(render.orbit.distance);
    for (auto const& sample : contacts) {
      real const magnitude = mochi::Norm(vectorOf(sample));
      if (magnitude <= 0_r || !std::isfinite(magnitude)) {
        continue;
      }
      Real3 const position = viewFromScene.TransformPoint(sample.position);
      Real3 const offset = position - eye;
      if (-mochi::Dot(offset, back) < 0.01_r) {
        continue;
      }
      // Tie length to the sample marker, not camera depth. A zero vector gets only a marker.
      float const level = ScaleLevel(magnitude, smallest);
      real const length = radius * (1.6_r + level);
      Real3 const direction = viewFromScene.TransformDirection(vectorOf(sample)) / magnitude;
      auto const start = ToRender(render, position);
      auto const tip = start + ToRender(render, direction * length);
      real const head = std::min(1.6_r * radius, length * 0.33_r);
      auto const cone = ToRender(render, direction * head);
      auto const side =
          ToRender(render, mochi::Cross(mochi::Normalize(offset), direction) * (0.55_r * head));
      auto const color = ScaleColor(level);
      render.debugDraw->DrawLine(start, tip, color);
      render.debugDraw->DrawLine(tip, tip - cone + side, color);
      render.debugDraw->DrawLine(tip, tip - cone - side, color);
      ++drawn;
    }
  }
  // Draw the patch last so a long vector cannot hide its neighbors' origins.
  auto const x = ToRender(render, right.target * radius);
  auto const y = ToRender(render, up.target * radius) * 0.8660254f;
  auto const a = x * 0.5f + y;
  auto const b = y - x * 0.5f;
  std::array<filament::math::float3, 7> const ring{x, a, b, -x, -a, -b, x};
  for (auto const& sample : contacts) {
    auto const center = ToRender(render, viewFromScene.TransformPoint(sample.position));
    auto const color = arrows == ContactArrows::None
        ? cyan
        : ScaleColor(ScaleLevel(mochi::Norm(vectorOf(sample)), smallest));
    for (size_t i = 1; i < ring.size(); ++i) {
      render.debugDraw->DrawLine(center + ring[i - 1], center + ring[i], color);
    }
  }
  return drawn;
}

class TunerView final : public ViewerScene {
 public:
  TunerView(std::unique_ptr<SceneSource> source, TunerViewOptions options)
      : _source(std::move(source)),
        _description(_source->GetDescription()),
        _options(std::move(options)),
        _viewFromScene(_description.zUpFromWorld) {}

  double GetTimeStep() const override {
    return _source->GetTimeStep();
  }

  bool SetTimeStep(double timeStep) override {
    if (!_description.timeStepChanges) {
      return false;
    }
    SceneInput input;
    input.kind = SceneInput::Kind::TimeStep;
    input.value = timeStep;
    _source->Send(input);
    return true;
  }

  void Step() override {
    _source->Step();
  }

  double GetSimulationTime() const override {
    return _source->GetSceneTime();
  }

  bool UsesStudioLighting() const override {
    return !_options.backdrop.empty();
  }

  // A room is drawn as its replays are (RoomLighting).
  bool UsesRoomLighting() const override {
    return !_description.room.empty();
  }

  OrbitCamera GetInitialCamera() const override {
    if (_options.camera.has_value()) {
      return *_options.camera;
    }
    // Frame the bodies' bounds (the goal's copy too), at least kStartMinWidth wide.
    OrbitCamera camera;
    camera.yaw = 0.45;
    camera.pitch = 0.3;
    camera.target = _viewFromScene.TransformPoint(_description.bounds.GetCenter());
    double const radius = 0.5 * mochi::Norm(_description.bounds.GetSize());
    double const tanHalfFov = std::tan(0.5 * kFieldOfViewDegrees * M_PI / 180.0);
    camera.distance = std::max(
        {0.2,
         1.4 * radius / std::sin(0.5 * kFieldOfViewDegrees * M_PI / 180.0),
         0.5 * kStartMinWidth / (tanHalfFov / kStartMargin * kStartAspect)});
    return camera;
  }

  bool SetUpRendering(RenderContext const& render) override {
    for (TunerBody const& body : _description.bodies) {
      _objects.push_back(
          body.renderModelFile.empty() || body.hidden
              ? nullptr
              : AddRenderModel(render, body.renderModelFile));
    }
    if (!_options.backdrop.empty()) {
      AddBackdrop(render);
    }
    // The room stands still in the view's frame.
    for (TunerRoomModel const& model : _description.room) {
      mochi_renderer::SceneObject* const object = AddRenderModel(render, model.renderModelFile);
      if (object != nullptr) {
        object->SetLocalTransform(model.viewPose, model.scale, render.toRender);
        _roomObjects.push_back(object);
      }
    }
    _deformableObjects.resize(_description.deformables.size());
    for (TunerSkin const& skin : _description.skins) {
      SkinObject object;
      object.model = AddRenderModel(render, skin.renderModelFile);
      object.rest = {skin.rootFromModel, skin.renderModelScale, skin.rootFromBoneRest};
      object.restInverse = GetSkinRestInverses(render, object.rest);
      _skinObjects.push_back(object);
    }
    if (_options.collisionStandIns) {
      ApplyShow(render);
    }
    SetUpGoal(render);
    return true;
  }

  void UpdateRendering(RenderContext const& render) override {
    if (_show != _shown) {
      ApplyShow(render);
    }
    // A scene that steps ahead of the time it is drawn at, such as a lab's, which steps a decision
    // at a time, draws its frame nearest the frame's time.
    SceneFrame const* frame = _source->FindFrame(_source->GetTime() + render.timeSinceStep);
    if (frame == nullptr) {
      return;
    }
    _poses = frame->bodies;
    for (mochi::TransformRT& pose : _poses) {
      pose = _viewFromScene * pose;
    }
    for (size_t i = 0; i < _description.bodies.size(); ++i) {
      TunerBody const& body = _description.bodies[i];
      for (mochi_renderer::SceneObject* object : {_objects[i], Get(_ghosts, i)}) {
        if (object != nullptr) {
          object->SetLocalTransform(
              _poses[i] * body.actorFromRenderModel, body.renderModelScale, render.toRender);
        }
      }
      mochi_renderer::WireframeMesh* const collision = Get(_collisionMeshes, i);
      if (collision != nullptr) {
        collision->SetLocalTransform(_poses[i], render.toRender);
      }
      bool const drawn = ShowsCollision(i) ? collision != nullptr : _objects[i] != nullptr;
      if (!drawn && body.link < 0 && !body.hidden) {
        DrawBounds(render, static_cast<int>(i));
      }
    }
    UpdateDeformables(render, *frame);
    UpdateSkins(render, *frame);
    UpdateGoal(render, *frame);
    _contactCount = frame->contacts.size();
    _arrowCount = 0;
    if (_contactMode != "off") {
      ContactArrows const arrows = _contactMode == "forces" ? ContactArrows::Force
          : _contactMode == "velocities"                    ? ContactArrows::Velocity
                                                            : ContactArrows::None;
      _arrowCount = DrawContacts(render, _viewFromScene, frame->contacts, arrows);
    }
    // Where the tracked hands are, which the hands follow as far as nothing stops them: drawn over
    // everything, so it shows where it passes through what stops the hands.
    for (auto const& [from, to] : frame->trackedBones) {
      filament::math::float3 const a = ToRender(render, _viewFromScene.TransformPoint(from));
      filament::math::float3 const b = ToRender(render, _viewFromScene.TransformPoint(to));
      render.debugDraw->DrawSolidCylinder(a, b - a, 0.0015f, kTrackedHandColor, 6, false, true);
      render.debugDraw->DrawSolidSphere(b, 0.003f, kTrackedHandColor, 6, 8, true);
    }
    if (frame->hasDrag) {
      filament::math::float3 const attachment =
          ToRender(render, _viewFromScene.TransformPoint(frame->dragAttachment));
      filament::math::float3 const hand =
          ToRender(render, _viewFromScene.TransformPoint(frame->dragHand));
      render.debugDraw->DrawLine(attachment, hand, kHighlightColor);
      render.debugDraw->DrawSolidSphere(attachment, 0.003f, kHighlightColor);
      render.debugDraw->DrawSolidSphere(hand, 0.005f, kHighlightColor);
    }
  }

  std::string GetStatus() const override {
    std::string status = std::filesystem::path(_options.path).filename().string() + "   |   " +
        std::to_string(_description.bodies.size()) + " bodies";
    if (!_description.deformables.empty()) {
      status += ", " + std::to_string(_description.deformables.size()) + " deformable";
    }
    if (_contactMode != "off") {
      status += "   |   " + std::to_string(_contactCount) + " contact points";
      if (_contactMode != "positions") {
        status += ", " + std::to_string(_arrowCount) +
            (_contactMode == "forces" ? " force arrows" : " velocity arrows");
      }
    }
    if (std::string const source = _source->GetStatus(); !source.empty()) {
      status += "   |   " + source;
    }
    return status;
  }

  void GetGrabTargets(std::vector<std::array<mochi::Real3, 8>>& outCorners) const override {
    SceneFrame const* frame = _source->FindFrame(_source->GetTime());
    if (frame == nullptr) {
      return;
    }
    for (size_t body = 0; body < _description.bodies.size(); ++body) {
      if (!_description.draggable[body]) {
        continue;
      }
      // Where the body was last drawn.
      mochi::TransformRT const pose =
          body < _poses.size() ? _poses[body] : _viewFromScene * frame->bodies[body];
      std::array<mochi::Real3, 8>& corners =
          outCorners.emplace_back(Corners(_description.boundsLocal[body]));
      for (mochi::Real3& corner : corners) {
        corner = pose.TransformPoint(corner);
      }
    }
    for (std::vector<mochi::real> const& nodes : frame->deformableNodes) {
      if (nodes.empty()) {
        continue;
      }
      mochi::Real3 lo{nodes[0], nodes[1], nodes[2]};
      mochi::Real3 hi = lo;
      for (size_t i = 0; i + 2 < nodes.size(); i += 3) {
        mochi::Real3 const node{nodes[i], nodes[i + 1], nodes[i + 2]};
        lo = mochi::Min(lo, node);
        hi = mochi::Max(hi, node);
      }
      std::array<mochi::Real3, 8>& corners = outCorners.emplace_back(Corners(mochi::Aabb(lo, hi)));
      for (mochi::Real3& corner : corners) {
        corner = _viewFromScene.TransformPoint(corner);
      }
    }
  }

  void Describe(picojson::object& outResult) const override {
    picojson::array loads;
    for (TunerLoad const& load : _description.loads) {
      loads.emplace_back(
          picojson::object{
              {"name", picojson::value(load.name)},
              {"type", picojson::value(LoadTypeName(load.type))},
              {"target", picojson::value(load.target)},
              {"magnitude", picojson::value(load.magnitude)}});
    }
    picojson::array bodies;
    for (TunerBody const& body : _description.bodies) {
      bodies.emplace_back(body.name);
    }
    outResult["loads"] = picojson::value(loads);
    outResult["bodies"] = picojson::value(bodies);
    outResult["duration"] = picojson::value(_description.duration);
    outResult["show"] = picojson::value(ShowName(_show));
    outResult["loop"] = picojson::value(_options.loop.value_or(false));
    // A scene loads with its script on.
    outResult["script"] = picojson::value(true);
    outResult["hands"] = picojson::value(_description.hasHands);
    outResult["contacts"] = picojson::value(_options.contacts);
  }

  bool RunCommand(std::string const& op, picojson::object const& args, picojson::object& outResult)
      override {
    auto const arg = [&](char const* name) -> picojson::value const& {
      static picojson::value const s_null;
      auto const it = args.find(name);
      return it == args.end() ? s_null : it->second;
    };
    std::string error;
    SceneInput input;
    input.load = arg("load").to_str();
    if (op == "drive") {
      picojson::value const& value = arg("value");
      bool const toPosition = ToPoint(value, input.point);
      input.kind = toPosition ? SceneInput::Kind::DriveLoadTo : SceneInput::Kind::DriveLoad;
      input.value = value.is<double>() ? value.get<double>() : 0.0;
      if (!value.is<double>() && !toPosition) {
        error = "drive needs a value: a magnitude, or a position [x, y, z] for a pose path";
      } else if (FindDrivableLoad(_description.loads, input.load, toPosition, error) >= 0) {
        _source->Send(input);
      }
      if (!error.empty()) {
        outResult["error"] = picojson::value(error);
      }
      return true;
    }
    if (op == "release") {
      input.kind = SceneInput::Kind::ReleaseLoad;
      if (FindLoad(_description.loads, input.load, error) >= 0) {
        _source->Send(input);
      } else {
        outResult["error"] = picojson::value(error);
      }
      return true;
    }
    if (op == "script") {
      // Turning it back on replays it from the start.
      input.kind = SceneInput::Kind::Script;
      input.on = arg("on").evaluate_as_boolean();
      _source->Send(input);
      outResult["script"] = picojson::value(input.on);
      return true;
    }
    if (op == "contacts") {
      if (arg("mode").is<std::string>()) {
        auto const& mode = arg("mode").get<std::string>();
        if (mode != "off" && mode != "positions" && mode != "velocities" && mode != "forces") {
          outResult["error"] =
              picojson::value("contacts needs off, positions, velocities or forces");
          return true;
        }
        _contactMode = mode;
      }
      outResult["on"] = picojson::value(_contactMode != "off");
      outResult["mode"] = picojson::value(_contactMode);
      outResult["arrows"] = picojson::value(static_cast<double>(_arrowCount));
      outResult["count"] = picojson::value(static_cast<double>(_contactCount));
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
      // As drawn now, in the viewer's world, where the camera and projections are.
      SceneFrame const* frame = _source->FindFrame(_source->GetTime());
      picojson::array poses;
      for (size_t i = 0; frame != nullptr && i < _description.bodies.size(); ++i) {
        mochi::TransformRT const pose = _viewFromScene * frame->bodies[i];
        poses.emplace_back(
            picojson::object{
                {"name", picojson::value(_description.bodies[i].name)},
                {"position", ToJson(pose.GetTranslation())},
                {"rotation", ToJson(pose.GetRotation().ToRotationVector())}});
      }
      outResult["bodies"] = picojson::value(poses);
      return true;
    }
    return false;
  }

  bool OnPointerDown(PointerRay const& viewerRay) override {
    SceneFrame const* frame = _source->FindFrame(_source->GetTime());
    if (frame == nullptr) {
      return false;
    }
    PointerRay const ray = ToScene(viewerRay);
    // The nearer of the body and the soft or rod actor under the pointer, as drawn.
    mochi::Real3 localPoint;
    mochi::real bodyDistance = 0_r;
    int const body = PickBody(
        _description.draggable,
        _description.boundsLocal,
        frame->bodies,
        ray.origin,
        ray.direction,
        bodyDistance,
        localPoint);
    mochi::real deformableDistance = 0_r;
    int const deformable = PickDeformable(*frame, ray, deformableDistance);
    if (body < 0 && deformable < 0) {
      return false;
    }
    bool const grabsBody = body >= 0 && (deformable < 0 || bodyDistance <= deformableDistance);
    _dragBody = grabsBody ? body : -1;
    _dragLocalPoint = localPoint;
    _dragDeformable = grabsBody ? -1 : deformable;
    _dragDistance = grabsBody ? bodyDistance : deformableDistance;
    _dragPoint = ray.origin + _dragDistance * ray.direction;
    OnPointerMove(viewerRay);
    return true;
  }

  void OnPointerMove(PointerRay const& viewerRay) override {
    PointerRay const ray = ToScene(viewerRay);
    // The target moves on the sphere around the camera where the body was grabbed.
    SceneInput input;
    input.target = ray.origin + _dragDistance * ray.direction;
    if (_dragBody >= 0) {
      input.kind = SceneInput::Kind::Drag;
      input.index = _dragBody;
      input.point = _dragLocalPoint;
    } else if (_dragDeformable >= 0) {
      input.kind = SceneInput::Kind::DragDeformable;
      input.index = _dragDeformable;
      input.point = _dragPoint;
    } else {
      return;
    }
    _source->Send(input);
  }

  void OnPointerUp() override {
    _dragBody = -1;
    _dragDeformable = -1;
    SceneInput input;
    input.kind = SceneInput::Kind::ClearDrag;
    _source->Send(input);
  }

  bool GetFollowPoint(mochi::Real3& outPoint) const override {
    int const body = _description.followBody;
    if (body < 0 || body >= static_cast<int>(_poses.size())) {
      return false;
    }
    outPoint = _poses[body].GetTranslation();
    return true;
  }

 private:
  void AddBackdrop(RenderContext const& render) {
    auto* backdrop = AddRenderModel(render, _options.backdrop);
    if (backdrop == nullptr) {
      return;
    }
    mochi::Real3 origin{};
    mochi::real yaw = 0_r;
    if (_options.backdropAnchor == TunerViewOptions::BackdropAnchor::Scene) {
      // Face the initial camera, at or below the scene's lowest point.
      yaw = static_cast<mochi::real>(GetInitialCamera().yaw + M_PI / 2);
      origin = _viewFromScene.TransformPoint(_description.bounds.GetCenter());
      origin[2] = 0_r;
      for (auto const& corner : Corners(_description.bounds)) {
        origin[2] = std::min(origin[2], _viewFromScene.TransformPoint(corner)[2]);
      }
    }
    backdrop->SetLocalTransform(
        mochi::Quaternion::FromAxisAngle(mochi::Real3{0_r, 0_r, 1_r}, yaw),
        origin,
        render.toRender);
    backdrop->SetShadows(false, false);
    _roomObjects.push_back(backdrop);
    render.scene->SetGroundPlaneHeight(origin[2] + 0.0005f);
    render.scene->SetGroundShadowStrength(0.36f);
  }

  // The soft or rod actor whose drawn surface a ray (in the scene's world) passes nearest a node
  // of, within kDeformablePickRadius, or -1, and how far along the ray that node is.
  int PickDeformable(SceneFrame const& frame, PointerRay const& ray, mochi::real& outDistance)
      const {
    int best = -1;
    for (size_t i = 0; i < _description.deformables.size(); ++i) {
      // A rod's centerline is inside its tube.
      TunerDeformable const& deformable = _description.deformables[i];
      mochi::real const radius = kDeformablePickRadius +
          (deformable.surface == DeformableSurface::Centerline ? deformable.radius : 0_r);
      std::vector<mochi::real> const& nodes = frame.deformableNodes[i];
      for (size_t n = 0; n + 2 < nodes.size(); n += 3) {
        mochi::Real3 const node{nodes[n], nodes[n + 1], nodes[n + 2]};
        mochi::real const along = mochi::Dot(node - ray.origin, ray.direction);
        if (along <= 0_r || (best >= 0 && along >= outDistance) ||
            mochi::Norm(node - (ray.origin + along * ray.direction)) > radius) {
          continue;
        }
        best = static_cast<int>(i);
        outDistance = along;
      }
    }
    return best;
  }

  // The goal's copy of its body (see TunerScene::SetGoal), in the body's own colors as replays draw
  // the lab's goal ghosts, so that the target orientation shows: its render model, else its
  // collision surface.
  void SetUpGoal(RenderContext const& render) {
    int const body = _description.goalBody;
    if (body < 0) {
      return;
    }
    TunerBody const& goalBody = _description.bodies[body];
    if (!goalBody.renderModelFile.empty()) {
      _goal = AddRenderModel(render, goalBody.renderModelFile);
      _goalFromModel = goalBody.actorFromRenderModel;
      _goalScale = goalBody.renderModelScale;
    } else {
      TunerMesh const& mesh = _description.collisionMeshes[body];
      ToRenderVertices(
          render, mesh.positions, {}, mesh.triangles, _vertexPositions, _vertexNormals);
      _goal = mesh.triangles.empty() ? nullptr
                                     : AddCollisionMesh(render, mesh.triangles, goalBody.name);
    }
    if (_goal != nullptr) {
      _goal->SetShadows(false, false);
    }
  }

  void UpdateGoal(RenderContext const& render, SceneFrame const& frame) {
    if (_goal == nullptr) {
      return;
    }
    _goal->SetVisible(frame.hasGoal);
    if (frame.hasGoal) {
      _goal->SetLocalTransform(
          _viewFromScene * frame.goal * _goalFromModel, _goalScale, render.toRender);
    }
  }

  PointerRay ToScene(PointerRay const& viewerRay) const {
    return {
        _viewFromScene.TransformPointInverse(viewerRay.origin),
        _viewFromScene.TransformDirectionInverse(viewerRay.direction)};
  }

  // Positions or normals (x, y, z each) from the scene's world in the viewer's.
  void ToView(std::vector<mochi::real> const& values, std::vector<mochi::real>& outValues) const {
    outValues.resize(values.size());
    for (size_t i = 0; i + 2 < values.size(); i += 3) {
      mochi::Real3 const v =
          _viewFromScene.TransformDirection(mochi::Real3{values[i], values[i + 1], values[i + 2]});
      outValues[i] = v[0];
      outValues[i + 1] = v[1];
      outValues[i + 2] = v[2];
    }
  }

  // A surface's nodes and normals in a frame as render vertices, in `_vertexPositions` and
  // `_vertexNormals`.
  void ToVertices(
      RenderContext const& render,
      std::vector<mochi::real> const& nodes,
      std::vector<mochi::real> const& normals,
      std::vector<int> const& triangles) {
    ToView(nodes, _nodePositions);
    ToView(normals, _nodeNormals);
    ToRenderVertices(
        render, _nodePositions, _nodeNormals, triangles, _vertexPositions, _vertexNormals);
  }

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
    return render.scene->AddSceneObjectToScene(CreateCollisionMesh(
        *render.resources,
        mochi::MakeConstSpan(_vertexPositions),
        mochi::MakeConstSpan(_vertexNormals),
        mochi::MakeConstSpan(triangles),
        CollisionColor(name),
        /*isClosed=*/true,
        isDynamic));
  }

  // Whether body @p i shows its collision mesh: unless only render models are shown, or, for a
  // rigid body, as the stand-in for a render model it lacks (TunerViewOptions::collisionStandIns).
  bool ShowsCollision(size_t i) const {
    return _show != Show::Render ||
        (_options.collisionStandIns && _objects[i] == nullptr && _description.bodies[i].link < 0 &&
         !_description.bodies[i].hidden);
  }

  // Shows the render models, the collision meshes or both, creating what is shown the first time.
  // The skins' collision surfaces come with the frames once the scene records them.
  void ApplyShow(RenderContext const& render) {
    bool const collision = _show != Show::Render;
    bool const ghosts = _show == Show::Both;
    auto const& bodies = _description.bodies;
    _collisionMeshes.resize(bodies.size(), nullptr);
    for (size_t i = 0; i < bodies.size(); ++i) {
      TunerMesh const& mesh = _description.collisionMeshes[i];
      if (!ShowsCollision(i) || _collisionMeshes[i] != nullptr || mesh.triangles.empty()) {
        continue;
      }
      ToRenderVertices(
          render, mesh.positions, {}, mesh.triangles, _vertexPositions, _vertexNormals);
      _collisionMeshes[i] = AddCollisionMesh(render, mesh.triangles, bodies[i].name);
    }
    if (collision != _recordsSkinCollision && !_description.skins.empty()) {
      SceneInput input;
      input.kind = SceneInput::Kind::SkinCollision;
      input.on = collision;
      _source->Send(input);
      _recordsSkinCollision = collision;
    }
    if (ghosts && _ghosts.empty()) {
      for (TunerBody const& body : bodies) {
        mochi_renderer::SceneObject* ghost = body.renderModelFile.empty() || body.hidden
            ? nullptr
            : AddRenderModel(render, body.renderModelFile);
        if (ghost != nullptr) {
          ghost->SetMaterial(
              render.resources->CreateLitSeeThroughMaterial(kGhostColor, kGhostAlpha));
          ghost->SetShadows(false, false);
        }
        _ghosts.push_back(ghost);
      }
      for (size_t i = 0; i < _description.skins.size(); ++i) {
        _skinObjects[i].ghost = AddRenderModel(render, _description.skins[i].renderModelFile);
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
        mesh->SetVisible(ShowsCollision(i));
      }
    }
    // The room frames the render models; the collision view leaves it out.
    for (mochi_renderer::SceneObject* room : _roomObjects) {
      room->SetVisible(_show != Show::Collision);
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

  // Poses each skin's render models by its bones in @p frame, and moves its collision surface.
  void UpdateSkins(RenderContext const& render, SceneFrame const& frame) {
    for (size_t i = 0; i < _description.skins.size(); ++i) {
      SkinObject& object = _skinObjects[i];
      mochi::TransformRT const worldFromRoot = _viewFromScene * frame.skinRoots[i];
      GetSkinBoneMatrices(
          render, object.rest, object.restInverse, frame.skinBones[i], _boneMatrices);
      for (mochi_renderer::SceneObject* model : {object.model, object.ghost}) {
        if (model != nullptr) {
          PlaceSkin(render, object.rest, worldFromRoot, _boneMatrices, *model);
        }
      }
      std::vector<mochi::real> const& nodes = frame.skinNodes[i];
      if (_show == Show::Render || nodes.empty()) {
        continue;
      }
      TunerSkin const& skin = _description.skins[i];
      ToVertices(render, nodes, {}, skin.triangles);
      if (object.collision == nullptr) {
        object.collision = AddCollisionMesh(render, skin.triangles, skin.name, /*isDynamic=*/true);
      } else {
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
    SkinRest rest;
    // Per bone: the inverse of its rest pose in the model's frame.
    std::vector<filament::math::mat4f> restInverse;
  };

  // A deformable actor's drawn surface: its render model when that is the surface's mesh (same
  // vertices and triangles), else a mesh of the surface itself; made with its first frame.
  struct DeformableObject {
    bool made = false;
    mochi_renderer::DeformableModelInstance* renderModel = nullptr;
    mochi_renderer::Mesh* mesh = nullptr;
  };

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

  void UpdateDeformables(RenderContext const& render, SceneFrame const& frame) {
    for (size_t i = 0; i < _description.deformables.size(); ++i) {
      TunerDeformable const& deformable = _description.deformables[i];
      if (deformable.surface == DeformableSurface::Centerline) {
        ToView(frame.deformableNodes[i], _nodePositions);
        DrawCenterline(render, deformable);
        continue;
      }
      ToVertices(render, frame.deformableNodes[i], frame.deformableNormals[i], deformable.indices);
      DeformableObject& object = _deformableObjects[i];
      if (!object.made) {
        object.made = true;
        object.renderModel = deformable.renderModelFile.empty()
            ? nullptr
            : AddDeformableRenderModel(render, deformable);
        if (object.renderModel == nullptr) {
          object.mesh = AddSurfaceMesh(
              render, _vertexPositions, _vertexNormals, deformable.indices, kSoftColor);
        }
      }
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
    std::array<mochi::Real3, 8> const corners = Corners(_description.boundsLocal[body]);
    for (int c = 0; c < 8; ++c) {
      for (int axis = 0; axis < 3; ++axis) {
        if ((c & (1 << axis)) == 0) {
          render.debugDraw->DrawLine(
              ToRender(render, _poses[body].TransformPoint(corners[c])),
              ToRender(render, _poses[body].TransformPoint(corners[c | (1 << axis)])),
              kGray);
        }
      }
    }
  }

  std::unique_ptr<SceneSource> _source;
  SceneDescription const& _description;
  TunerViewOptions _options;
  // The viewer draws Z up: a rotation of the scene's world (TunerScene::GetZUpFromWorld), which
  // leaves render models' own geometry as it is.
  mochi::TransformRT _viewFromScene;
  // The goal's copy of its body, if any (see SetUpGoal), and the copy's pose in the body's.
  mochi_renderer::SceneObject* _goal = nullptr;
  mochi::TransformRT _goalFromModel = mochi::TransformRT::Identity();
  mochi::Real3 _goalScale = {1_r, 1_r, 1_r};
  std::vector<mochi_renderer::SceneObject*> _objects;
  // The room's models that loaded (see TunerScene::SetRoom).
  std::vector<mochi_renderer::SceneObject*> _roomObjects;
  // Created the first time they are shown.
  std::vector<mochi_renderer::WireframeMesh*> _collisionMeshes;
  std::vector<mochi_renderer::SceneObject*> _ghosts;
  Show _show = Show::Render;
  Show _shown = Show::Render;
  // Whether the scene was asked to record the skins' collision surfaces.
  bool _recordsSkinCollision = false;
  std::string _contactMode = "off";
  size_t _arrowCount = 0;
  size_t _contactCount = 0;
  std::vector<DeformableObject> _deformableObjects;
  std::vector<SkinObject> _skinObjects;
  std::vector<filament::math::mat4f> _boneMatrices;
  // The bodies' poses this frame, in the viewer's world.
  std::vector<mochi::TransformRT> _poses;
  // Scratch buffers for surfaces' nodes and vertices.
  std::vector<mochi::real> _nodePositions;
  std::vector<mochi::real> _nodeNormals;
  std::vector<float> _vertexPositions;
  std::vector<float> _vertexNormals;
  int _dragBody = -1;
  mochi::Real3 _dragLocalPoint = {};
  int _dragDeformable = -1;
  // Where it was grabbed, in the scene's world.
  mochi::Real3 _dragPoint = {};
  mochi::real _dragDistance = 0_r; // along the pointer ray, from where it was grabbed
};

} // namespace

std::unique_ptr<ViewerScene> CreateTunerView(
    TunerViewOptions const& options,
    std::string& outError) {
  std::unique_ptr<SceneSimulation> simulation = LoadSimulation(options, outError);
  return simulation != nullptr ? CreateTunerView(CreateLocalSource(std::move(simulation)), options)
                               : nullptr;
}

std::unique_ptr<ViewerScene> CreateTunerView(
    std::unique_ptr<SceneSource> source,
    TunerViewOptions const& options) {
  return std::make_unique<TunerView>(std::move(source), options);
}

std::unique_ptr<SceneSimulation> LoadSimulation(
    TunerViewOptions const& options,
    std::string& outError) {
  std::string error;
  std::unique_ptr<TunerScene> scene = TunerScene::Load(options.path, options.scene, error);
  if (scene == nullptr) {
    outError = "could not load " + options.path + ": " + error;
    return nullptr;
  }
  return CreateSimulation(
      std::move(scene), {options.path, options.scene, options.loop.value_or(false)});
}

std::unique_ptr<SceneSimulation> CreateSimulation(
    std::unique_ptr<TunerScene> scene,
    SimulationOptions options) {
  return std::make_unique<SceneSimulation>(
      std::move(scene), std::move(options), [](std::string const& type, std::string const& error) {
        picojson::object event;
        if (!error.empty()) {
          event["error"] = picojson::value(error);
        }
        PostEvent(type, event);
      });
}

} // namespace superdex::web
