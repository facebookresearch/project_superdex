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

#include "viewer.h"

#include "lighting.h"
#include "views.h"

#include <mochi_core/utils/coordinate_space.h>
#include <mochi_core/utils/coordinate_space_converter.h>
#include <mochi_renderer/debug.h>
#include <mochi_renderer/mochi_renderer.h>
#include <mochi_renderer/render_space.h>
#include <mochi_renderer/resource_manager.h>
#include <mochi_renderer/scene.h>
#include <mochi_renderer/scene_object.h>

#include <filament/Camera.h>
#include <filament/Engine.h>
#include <filament/Renderer.h>

#include <emscripten.h>
#include <emscripten/html5.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <vector>

namespace superdex::web {

namespace {

constexpr char const* kIblPath = "/assets/ibl/studio_small_08_1k.hdr";
// The module's canvas, which SetUp registers under this name: no page selector can reach another
// instance's canvas, and a worker has no document to search.
constexpr char const* kCanvas = "!canvas";
constexpr double kMinPhysicsRate = 60.0; // [Hz]: no scene steps more than 1/60 s at a time
constexpr double kMaxFrameInterval = 0.1; // [s] of wall time one frame can owe the simulation
constexpr double kPhysicsTimePerFrame = 0.025; // [s] of wall time stepping can take per frame
constexpr double kStatusPeriod = 0.5; // [s]
constexpr int kWarmUpFrames = 3; // drawn before the host starts the scene, to compile shaders
constexpr double kOrbitSpeed = 0.01; // [rad] per CSS pixel
constexpr double kZoomSpeed = 0.001; // per wheel delta unit
constexpr double kMinSpeed = 0.05; // of real time
constexpr double kMaxSpeed = 4.0;
constexpr int kMaxStepsPerCommand = 10'000;
// Filament's command buffer and handle arena [MiB]. mochi_renderer's defaults (64 and 32) are for
// Studio loading many instanced assets in one frame; on WebAssembly the command buffer is allocated
// twice over and was most of the heap. Every gallery scene loads within these.
constexpr uint32_t kCommandBufferSizeMB = 8;
constexpr uint32_t kDriverHandleArenaSizeMB = 8;

double DegreesToRadians(double degrees) {
  return degrees * M_PI / 180.0;
}

double RadiansToDegrees(double radians) {
  return radians * 180.0 / M_PI;
}

double GetNumber(picojson::object const& object, char const* name, double fallback) {
  auto const it = object.find(name);
  return it != object.end() && it->second.is<double>() ? it->second.get<double>() : fallback;
}

bool GetPoint(picojson::object const& object, char const* name, mochi::Real3& outPoint) {
  auto const it = object.find(name);
  if (it == object.end() || !it->second.is<picojson::array>() ||
      it->second.get<picojson::array>().size() != 3) {
    return false;
  }
  for (int i = 0; i < 3; ++i) {
    picojson::value const& value = it->second.get<picojson::array>()[i];
    if (!value.is<double>()) {
      return false;
    }
    outPoint[i] = static_cast<mochi::real>(value.get<double>());
  }
  return true;
}

picojson::value PointToJson(mochi::Real3 const& point) {
  return picojson::value(
      picojson::array{
          picojson::value(static_cast<double>(point[0])),
          picojson::value(static_cast<double>(point[1])),
          picojson::value(static_cast<double>(point[2]))});
}

picojson::value CameraToJson(OrbitCamera const& camera) {
  return picojson::value(
      picojson::object{
          {"target", PointToJson(camera.target)},
          {"yaw", picojson::value(RadiansToDegrees(camera.yaw))},
          {"pitch", picojson::value(RadiansToDegrees(camera.pitch))},
          {"distance", picojson::value(camera.distance)}});
}

// Where a pointer, touch or wheel moves a camera value: within [lo, hi], or no further outside them
// than the camera command or the scene's framing put it, so that the camera never jumps.
double ClampOrbit(double current, double next, double lo, double hi) {
  return std::clamp(next, std::min(lo, current), std::max(hi, current));
}

void SetError(picojson::object& result, std::string const& error) {
  result["error"] = picojson::value(error);
}

class Viewer {
 public:
  ~Viewer();
  bool SetUp();
  void Frame();
  [[nodiscard]] std::string Command(std::string_view json);
  void OnPointer(int kind, double x, double y);
  void OnTouch(int kind, double x, double y, double radius);
  void Orbit(double dx, double dy, double zoom);
  void Pan(double dx, double dy);
  void OnWheel(double deltaY);
  void Resize(int width, int height, double cssWidth, double cssHeight);

 private:
  void RunCommand(std::string const& op, picojson::object const& args, picojson::object& result);
  void Load(picojson::object const& args, picojson::object& result);
  void SetCamera(picojson::object const& args);
  void Project(picojson::object const& args, picojson::object& result) const;
  void GetGrabTargets(picojson::object& result) const;
  // CSS pixels from the canvas' top left; false behind the camera.
  bool ToScreen(mochi::Real3 const& point, double& outX, double& outY) const;
  [[nodiscard]] mochi::Real3 GetEye() const;
  [[nodiscard]] PointerRay GetRay(double x, double y) const;
  void UpdateCamera();
  // Takes the camera the scene directs, if it does.
  void FollowDirectedCamera();
  void SetFieldOfView(double degrees);
  void StepToWallClock(double now, bool stepping);
  void ReportStatus(double now);

  EMSCRIPTEN_WEBGL_CONTEXT_HANDLE _context = 0;
  std::unique_ptr<ViewerScene> _scene;
  std::unique_ptr<mochi_renderer::MochiRenderer> _renderer;
  filament::SwapChain* _swapChain = nullptr;
  mochi::CoordinateSpaceConverter _toRender;
  RenderContext _render;
  int _width = 1; // [px]
  int _height = 1; // [px]
  double _cssWidth = 1.0;
  double _cssHeight = 1.0;
  double _fieldOfView = kFieldOfViewDegrees; // vertical [deg]
  // The lighting preset the scene is drawn with, once its environment light loads.
  LightingPreset const* _lighting = nullptr;

  OrbitCamera _camera;
  // The scene's follow point at the last frame (see ViewerScene::GetFollowPoint).
  mochi::Real3 _followPoint = {};
  bool _following = false;
  bool _orbiting = false;
  bool _sceneDrag = false;
  double _lastX = 0.0;
  double _lastY = 0.0;
  // A finger grabs from the nearest point that hits a body; its moves keep that offset.
  double _touchOffsetX = 0.0;
  double _touchOffsetY = 0.0;

  bool _paused = false;
  double _speed = 1.0;
  int _warmUpFrames = 0;
  bool _revealed = false;
  double _lastWallTime = -1.0;
  double _simBudget = 0.0;
  double _statusWallTime = -1.0;
  double _simTimeSinceStatus = 0.0;
};

Viewer::~Viewer() {
  _scene.reset();
  if (_renderer != nullptr) {
    _renderer->GetEngine()->destroy(_swapChain);
    _renderer.reset();
  }
  if (_context > 0) {
    emscripten_webgl_destroy_context(_context);
  }
}

bool Viewer::SetUp() {
  EM_ASM({ specialHTMLTargets[UTF8ToString($0)] = Module['canvas']; }, kCanvas);
  EmscriptenWebGLContextAttributes attributes;
  emscripten_webgl_init_context_attributes(&attributes);
  attributes.majorVersion = 2;
  attributes.minorVersion = 0;
  attributes.alpha = false;
  attributes.depth = true;
  attributes.stencil = true;
  attributes.antialias = true;
  attributes.premultipliedAlpha = false;
  _context = emscripten_webgl_create_context(kCanvas, &attributes);
  if (_context <= 0) {
    std::printf("FAILED: could not create a WebGL2 context (%d)\n", static_cast<int>(_context));
    return false;
  }
  emscripten_webgl_make_context_current(_context);
  int width = 0;
  int height = 0;
  emscripten_get_canvas_element_size(kCanvas, &width, &height);
  _width = width;
  _height = height;
  _cssWidth = width;
  _cssHeight = height;

  mochi_renderer::MochiRenderer::Config config;
  config.backend = filament::Engine::Backend::OPENGL;
  config.commandBufferSizeMB = kCommandBufferSizeMB;
  config.driverHandleArenaSizeMB = kDriverHandleArenaSizeMB;
  _renderer = mochi_renderer::MochiRenderer::Create(config);
  if (_renderer == nullptr) {
    std::printf("FAILED: could not create the renderer\n");
    return false;
  }
  // WebGL draws to the canvas' default framebuffer: the platform ignores the native window.
  static int s_canvasToken = 0;
  _swapChain = _renderer->GetEngine()->createSwapChain(&s_canvasToken);

  mochi_renderer::Scene* scene = _renderer->GetScene();
  SetUpLighting(ViewerLighting(), *scene);
  scene->SetViewport(width, height, static_cast<float>(_fieldOfView), 0.01f, 50.f);

  _toRender = mochi::CoordinateSpaceConverter(
      mochi::CoordinateSpace{mochi::CoordinateSpaceAxes::FLU, 1.0}, mochi_renderer::RenderSpace());
  _render.scene = scene;
  _render.resources = _renderer->GetResourceManager();
  _render.debugDraw = scene->CreateDebugDraw();
  _render.toRender = &_toRender;
  return true;
}

std::string Viewer::Command(std::string_view json) {
  picojson::value root;
  std::string error;
  picojson::parse(root, json.begin(), json.end(), &error);
  picojson::object result;
  if (!error.empty() || !root.is<picojson::object>()) {
    SetError(result, "the command is not a JSON object: " + error);
  } else {
    picojson::object const& args = root.get<picojson::object>();
    auto const op = args.find("op");
    RunCommand(op != args.end() ? op->second.to_str() : "", args, result);
  }
  result["ok"] = picojson::value(result.count("error") == 0);
  return picojson::value(result).serialize();
}

void Viewer::RunCommand(
    std::string const& op,
    picojson::object const& args,
    picojson::object& result) {
  if (op == "load") {
    Load(args, result);
    return;
  }
  if (_scene == nullptr) {
    SetError(result, "no scene is loaded");
    return;
  }
  if (op == "play") {
    _paused = false;
  } else if (op == "pause") {
    _paused = true;
  } else if (op == "step") {
    // Clamped before the conversion, which a number out of int's range would make undefined.
    auto const steps = static_cast<int>(
        std::clamp(GetNumber(args, "steps", 1.0), 1.0, static_cast<double>(kMaxStepsPerCommand)));
    for (int i = 0; i < steps; ++i) {
      _scene->Step();
    }
  } else if (op == "rate") {
    double const rate = GetNumber(args, "hz", 0.0);
    if (rate < kMinPhysicsRate) {
      SetError(result, "the physics rate must be at least 60 Hz");
    } else if (!_scene->SetTimeStep(1.0 / rate)) {
      SetError(result, "the scene's physics rate is fixed");
    }
  } else if (op == "speed") {
    _speed = std::clamp(GetNumber(args, "speed", 1.0), kMinSpeed, kMaxSpeed);
  } else if (op == "camera") {
    if (args.count("target") > 0 || args.count("yaw") > 0 || args.count("pitch") > 0 ||
        args.count("distance") > 0) {
      _scene->OnCameraMoved();
    }
    SetCamera(args);
    result["camera"] = CameraToJson(_camera);
  } else if (op == "project") {
    Project(args, result);
  } else if (op == "targets") {
    GetGrabTargets(result);
  } else if (!_scene->RunCommand(op, args, result)) {
    SetError(result, "unknown command '" + op + "'");
  }
  result["simTime"] = picojson::value(_scene->GetSimulationTime());
}

void Viewer::Load(picojson::object const& args, picojson::object& result) {
  auto const it = args.find("scene");
  if (it == args.end()) {
    SetError(result, "load needs a scene");
    return;
  }
  std::string error;
  std::unique_ptr<ViewerScene> scene = CreateViewerScene(
      it->second.is<std::string>() ? it->second.get<std::string>() : it->second.serialize(), error);
  if (scene == nullptr) {
    SetError(result, error);
    return;
  }
  if (scene->GetTimeStep() > 1.0 / kMinPhysicsRate && !scene->SetTimeStep(1.0 / kMinPhysicsRate)) {
    SetError(result, "the scene's time step is fixed at more than 1/60 s");
    return;
  }
  // The scene's lighting: the viewer's own unless it draws like Studio, or in a room. The host
  // writes the environment light with the first scene's files.
  LightingPreset const* lighting = scene->UsesRoomLighting() ? &RoomLighting()
      : scene->UsesStudioLighting()                          ? &StudioLighting()
                                                             : &ViewerLighting();
  if (lighting != _lighting) {
    SetUpLighting(*lighting, *_render.scene);
    bool const loaded =
        SetEnvironmentLight(*lighting, *_render.scene, *_renderer->GetResourceManager(), kIblPath);
    _lighting = loaded ? lighting : nullptr;
  }
  _render.scene->DestroyAllSceneObjects();
  // Restore the shadow catcher before the next scene positions it.
  _render.scene->SetGroundPlaneHeight(0.0f);
  _render.scene->SetGroundShadowStrength(0.75f);
  _scene = std::move(scene);
  _camera = _scene->GetInitialCamera();
  _following = false;
  SetFieldOfView(kFieldOfViewDegrees);
  FollowDirectedCamera();
  _sceneDrag = false;
  _orbiting = false;
  _simBudget = 0.0;
  _lastWallTime = -1.0;
  _warmUpFrames = 0;
  _revealed = false;
  if (!_scene->SetUpRendering(_render)) {
    SetError(result, "could not set up the scene's rendering");
  }
  result["timeStep"] = picojson::value(_scene->GetTimeStep());
  result["camera"] = CameraToJson(_camera);
  _scene->Describe(result);
}

void Viewer::SetCamera(picojson::object const& args) {
  ApplyCameraArgs(args, _camera);
}

bool Viewer::ToScreen(mochi::Real3 const& point, double& outX, double& outY) const {
  mochi::Real3 const eye = GetEye();
  mochi::Real3 const forward = mochi::Normalize(_camera.target - eye);
  mochi::Real3 const right = mochi::Normalize(mochi::Cross(forward, mochi::Real3{0_r, 0_r, 1_r}));
  mochi::Real3 const up = mochi::Cross(right, forward);
  mochi::Real3 const toPoint = point - eye;
  double const depth = mochi::Dot(toPoint, forward);
  // A hidden canvas has no size, so nothing is on screen.
  if (depth <= 0.0 || _cssWidth <= 0.0 || _cssHeight <= 0.0) {
    return false;
  }
  double const tanHalfFov = std::tan(0.5 * DegreesToRadians(_fieldOfView));
  double const sx = mochi::Dot(toPoint, right) / (depth * tanHalfFov * _cssWidth / _cssHeight);
  double const sy = mochi::Dot(toPoint, up) / (depth * tanHalfFov);
  outX = 0.5 * (sx + 1.0) * _cssWidth;
  outY = 0.5 * (1.0 - sy) * _cssHeight;
  return true;
}

void Viewer::Project(picojson::object const& args, picojson::object& result) const {
  mochi::Real3 point;
  if (!GetPoint(args, "point", point)) {
    SetError(result, "project needs a point [x, y, z]");
    return;
  }
  double x = 0.0;
  double y = 0.0;
  bool const inFront = ToScreen(point, x, y);
  result["x"] = picojson::value(x);
  result["y"] = picojson::value(y);
  result["visible"] =
      picojson::value(inFront && x >= 0.0 && x <= _cssWidth && y >= 0.0 && y <= _cssHeight);
}

void Viewer::GetGrabTargets(picojson::object& result) const {
  std::vector<std::array<mochi::Real3, 8>> targets;
  _scene->GetGrabTargets(targets);
  picojson::array regions;
  for (auto const& corners : targets) {
    double x0 = 1e30;
    double y0 = 1e30;
    double x1 = -1e30;
    double y1 = -1e30;
    size_t inFront = 0;
    for (mochi::Real3 const& corner : corners) {
      double x = 0.0;
      double y = 0.0;
      if (ToScreen(corner, x, y)) {
        ++inFront;
        x0 = std::min(x0, x);
        y0 = std::min(y0, y);
        x1 = std::max(x1, x);
        y1 = std::max(y1, y);
      }
    }
    // A body reaching behind the camera can cover any part of the canvas.
    if (inFront > 0 && inFront < corners.size()) {
      x0 = 0.0;
      y0 = 0.0;
      x1 = _cssWidth;
      y1 = _cssHeight;
    }
    if (inFront > 0) {
      regions.emplace_back(
          picojson::array{
              picojson::value(x0), picojson::value(y0), picojson::value(x1), picojson::value(y1)});
    }
  }
  result["regions"] = picojson::value(regions);
}

mochi::Real3 Viewer::GetEye() const {
  double const cosPitch = std::cos(_camera.pitch);
  return _camera.target +
      mochi::Real3{
          static_cast<mochi::real>(_camera.distance * cosPitch * std::cos(_camera.yaw)),
          static_cast<mochi::real>(_camera.distance * cosPitch * std::sin(_camera.yaw)),
          static_cast<mochi::real>(_camera.distance * std::sin(_camera.pitch))};
}

PointerRay Viewer::GetRay(double x, double y) const {
  mochi::Real3 const eye = GetEye();
  mochi::Real3 const forward = mochi::Normalize(_camera.target - eye);
  mochi::Real3 const right = mochi::Normalize(mochi::Cross(forward, mochi::Real3{0_r, 0_r, 1_r}));
  mochi::Real3 const up = mochi::Cross(right, forward);
  double const tanHalfFov = std::tan(0.5 * DegreesToRadians(_fieldOfView));
  auto const sx =
      static_cast<mochi::real>((2.0 * x / _cssWidth - 1.0) * tanHalfFov * _cssWidth / _cssHeight);
  auto const sy = static_cast<mochi::real>((1.0 - 2.0 * y / _cssHeight) * tanHalfFov);
  return {eye, mochi::Normalize(forward + sx * right + sy * up)};
}

void Viewer::UpdateCamera() {
  _render.scene->GetCamera()->lookAt(
      filament::math::double3(ToRender(_render, GetEye())),
      filament::math::double3(ToRender(_render, _camera.target)),
      filament::math::double3{0, 1, 0});
}

void Viewer::FollowDirectedCamera() {
  double fieldOfView = _fieldOfView;
  if (_scene->GetDirectedCamera(_camera, fieldOfView)) {
    SetFieldOfView(FitShotFieldOfView(fieldOfView, _cssWidth / _cssHeight));
  }
}

void Viewer::SetFieldOfView(double degrees) {
  if (degrees != _fieldOfView) {
    _fieldOfView = degrees;
    _render.scene->SetViewport(_width, _height, static_cast<float>(_fieldOfView), 0.01f, 50.f);
  }
}

void Viewer::StepToWallClock(double now, bool stepping) {
  if (_lastWallTime < 0.0 || !stepping) {
    _lastWallTime = now;
    return;
  }
  // The time step never changes with the frame rate. A frame steps through the wall time since the
  // last one; when stepping takes more than its share of the frame, the rest is dropped and the
  // scene runs in slow motion rather than stalling the page.
  double const timeStep = _scene->GetTimeStep();
  _simBudget += _speed * std::min(now - _lastWallTime, kMaxFrameInterval);
  _lastWallTime = now;
  while (_simBudget >= timeStep) {
    // As far as the scene moved: one simulated elsewhere waits for its frames, and a loop starts
    // its time over.
    double const before = _scene->GetSimulationTime();
    _scene->Step();
    _simBudget -= timeStep;
    _simTimeSinceStatus += std::max(0.0, _scene->GetSimulationTime() - before);
    if (emscripten_get_now() * 1e-3 > now + kPhysicsTimePerFrame) {
      _simBudget = 0.0;
    }
  }
}

void Viewer::ReportStatus(double now) {
  if (now - _statusWallTime < kStatusPeriod) {
    return;
  }
  picojson::object const status{
      {"simTime", picojson::value(_scene->GetSimulationTime())},
      {"rate", picojson::value(1.0 / _scene->GetTimeStep())},
      {"realTime", picojson::value(_simTimeSinceStatus / (now - _statusWallTime))},
      {"paused", picojson::value(_paused)},
      {"scene", picojson::value(_scene->GetStatus())}};
  std::string const json = picojson::value(status).serialize();
  EM_ASM(
      {
        if (Module['onStatus'])
          Module['onStatus'](UTF8ToString($0));
      },
      json.c_str());
  _statusWallTime = now;
  _simTimeSinceStatus = 0.0;
}

void Viewer::Frame() {
  if (_scene == nullptr) {
    return;
  }
  double const now = emscripten_get_now() * 1e-3;
  bool const running = EM_ASM_INT({ return Module['running'] ? 1 : 0; }) != 0;
  if (!running) {
    if (_warmUpFrames >= kWarmUpFrames) {
      _lastWallTime = -1.0;
      _statusWallTime = -1.0;
      return;
    }
    ++_warmUpFrames;
  }

  StepToWallClock(now, running && !_paused);

  _render.debugDraw->Clear();
  _render.timeSinceStep = _simBudget;
  _render.orbit = _camera;
  _scene->UpdateRendering(_render);
  _render.debugDraw->Commit();
  // The camera follows what this frame draws.
  FollowDirectedCamera();
  if (mochi::Real3 follow; _scene->GetFollowPoint(follow)) {
    if (_following) {
      _camera.target[0] += follow[0] - _followPoint[0];
      _camera.target[1] += follow[1] - _followPoint[1];
    }
    _followPoint = follow;
    _following = true;
  }
  UpdateCamera();

  filament::Renderer* renderer = _renderer->GetFilamentRenderer();
  if (renderer->beginFrame(_swapChain)) {
    renderer->render(_render.scene->GetView());
    renderer->endFrame();
  }

  if (!running) {
    return;
  }
  if (!_revealed) {
    _revealed = true;
    PostEvent("revealed");
  }
  // The status measures time from the first frame since the scene last ran.
  if (_statusWallTime < 0.0) {
    _statusWallTime = now;
    _simTimeSinceStatus = 0.0;
  }
  EM_ASM(
      {
        if (Module['onFrame'])
          Module['onFrame']($0);
      },
      _scene->GetSimulationTime());
  ReportStatus(now);
}

void Viewer::OnPointer(int kind, double x, double y) {
  if (_scene == nullptr) {
    return;
  }
  if (kind == 0) {
    _sceneDrag = _scene->OnPointerDown(GetRay(x, y));
    _orbiting = !_sceneDrag;
  } else if (kind == 1) {
    if (_sceneDrag) {
      _scene->OnPointerMove(GetRay(x, y));
    } else if (_orbiting) {
      _scene->OnCameraMoved();
      _camera.yaw -= (x - _lastX) * kOrbitSpeed;
      _camera.pitch =
          ClampOrbit(_camera.pitch, _camera.pitch + (y - _lastY) * kOrbitSpeed, 0.0, 1.5);
    }
  } else {
    if (_sceneDrag) {
      _scene->OnPointerUp();
    }
    _sceneDrag = false;
    _orbiting = false;
  }
  _lastX = x;
  _lastY = y;
}

void Viewer::OnTouch(int kind, double x, double y, double radius) {
  if (_scene == nullptr) {
    return;
  }
  if (kind == 0) {
    // Where the finger lands, then rings around it: a fingertip covers several pixels.
    constexpr int kSamplesPerRing = 8;
    _sceneDrag = false;
    for (int ring = 0; ring <= 2 && !_sceneDrag; ++ring) {
      int const samples = ring == 0 ? 1 : kSamplesPerRing;
      for (int i = 0; i < samples && !_sceneDrag; ++i) {
        double const angle = 2.0 * M_PI * i / samples;
        _touchOffsetX = 0.5 * ring * radius * std::cos(angle);
        _touchOffsetY = 0.5 * ring * radius * std::sin(angle);
        _sceneDrag = _scene->OnPointerDown(GetRay(x + _touchOffsetX, y + _touchOffsetY));
      }
    }
  } else if (kind == 1) {
    if (_sceneDrag) {
      _scene->OnPointerMove(GetRay(x + _touchOffsetX, y + _touchOffsetY));
    }
  } else {
    if (_sceneDrag) {
      _scene->OnPointerUp();
    }
    _sceneDrag = false;
  }
}

void Viewer::Orbit(double dx, double dy, double zoom) {
  if (_scene != nullptr) {
    _scene->OnCameraMoved();
  }
  _camera.yaw -= dx * kOrbitSpeed;
  _camera.pitch = ClampOrbit(_camera.pitch, _camera.pitch + dy * kOrbitSpeed, 0.0, 1.5);
  if (zoom > 0.0) {
    _camera.distance = ClampOrbit(_camera.distance, _camera.distance / zoom, 0.05, 6.0);
  }
}

void Viewer::Pan(double dx, double dy) {
  if (_scene != nullptr) {
    _scene->OnCameraMoved();
  }
  // At the target's depth, the scene follows the pointer.
  double const metersPerPixel =
      2.0 * _camera.distance * std::tan(0.5 * DegreesToRadians(_fieldOfView)) / _cssHeight;
  PanOrbitCamera(_camera, -dx * metersPerPixel, dy * metersPerPixel);
}

void Viewer::OnWheel(double deltaY) {
  if (_scene != nullptr) {
    _scene->OnCameraMoved();
  }
  _camera.distance =
      ClampOrbit(_camera.distance, _camera.distance * std::exp(deltaY * kZoomSpeed), 0.05, 6.0);
}

void Viewer::Resize(int width, int height, double cssWidth, double cssHeight) {
  if (width <= 0 || height <= 0 || cssWidth <= 0.0 || cssHeight <= 0.0) {
    return;
  }
  emscripten_set_canvas_element_size(kCanvas, width, height);
  _width = width;
  _height = height;
  _render.scene->SetViewport(width, height, static_cast<float>(_fieldOfView), 0.01f, 50.f);
  _cssWidth = cssWidth;
  _cssHeight = cssHeight;
}

Viewer* g_viewer = nullptr; // one per module instance

void FrameCallback() {
  g_viewer->Frame();
}

} // namespace

void ApplyCameraArgs(picojson::object const& args, OrbitCamera& camera) {
  camera.yaw = DegreesToRadians(GetNumber(args, "yaw", RadiansToDegrees(camera.yaw)));
  camera.pitch = std::clamp(
      DegreesToRadians(GetNumber(args, "pitch", RadiansToDegrees(camera.pitch))), -1.5, 1.5);
  camera.distance = std::max(0.01, GetNumber(args, "distance", camera.distance));
  GetPoint(args, "target", camera.target);
}

void PostEvent(std::string const& type, picojson::object event) {
  event["type"] = picojson::value(type);
  std::string const json = picojson::value(event).serialize();
  EM_ASM(
      {
        if (Module['onEvent'])
          Module['onEvent'](UTF8ToString($0));
      },
      json.c_str());
}

bool RunViewer() {
  auto viewer = std::make_unique<Viewer>();
  if (!viewer->SetUp()) {
    return false;
  }
  g_viewer = viewer.release();
  std::printf("[viewer] ready\n");
  emscripten_set_main_loop(FrameCallback, 0, false);
  return true;
}

} // namespace superdex::web

// The host's entry points, see viewer.h.
extern "C" {

EMSCRIPTEN_KEEPALIVE char const* superdex_command(char const* json) {
  static std::string s_result; // valid until the next command
  s_result = superdex::web::g_viewer != nullptr
      ? superdex::web::g_viewer->Command(json)
      : R"({"ok": false, "error": "the viewer is not running"})";
  return s_result.c_str();
}

EMSCRIPTEN_KEEPALIVE void superdex_pointer(int kind, double x, double y) {
  if (superdex::web::g_viewer != nullptr) {
    superdex::web::g_viewer->OnPointer(kind, x, y);
  }
}

EMSCRIPTEN_KEEPALIVE void superdex_touch(int kind, double x, double y, double radius) {
  if (superdex::web::g_viewer != nullptr) {
    superdex::web::g_viewer->OnTouch(kind, x, y, radius);
  }
}

EMSCRIPTEN_KEEPALIVE void superdex_orbit(double dx, double dy, double zoom) {
  if (superdex::web::g_viewer != nullptr) {
    superdex::web::g_viewer->Orbit(dx, dy, zoom);
  }
}

EMSCRIPTEN_KEEPALIVE void superdex_pan(double dx, double dy) {
  if (superdex::web::g_viewer != nullptr) {
    superdex::web::g_viewer->Pan(dx, dy);
  }
}

EMSCRIPTEN_KEEPALIVE void superdex_wheel(double deltaY) {
  if (superdex::web::g_viewer != nullptr) {
    superdex::web::g_viewer->OnWheel(deltaY);
  }
}

EMSCRIPTEN_KEEPALIVE void
superdex_resize(int width, int height, double cssWidth, double cssHeight) {
  if (superdex::web::g_viewer != nullptr) {
    superdex::web::g_viewer->Resize(width, height, cssWidth, cssHeight);
  }
}

// Stops the frames and frees the scene, the renderer and the WebGL context, for a host that drops
// the instance without terminating its worker.
EMSCRIPTEN_KEEPALIVE void superdex_shutdown() {
  emscripten_cancel_main_loop();
  delete superdex::web::g_viewer;
  superdex::web::g_viewer = nullptr;
}

} // extern "C"
