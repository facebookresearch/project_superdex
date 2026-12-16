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

#include "simulation/mochi_async_scene.h"
#include "app/app.h"
#include "rendering/stats.h"
#include "ui/imgui_widgets.h"

#include <imguios/fonts/icons_font_awesome5.h>

#include <mochi_core/mochi_platform.h>
#include <mochi_renderer/debug.h>
#include <mochi_renderer/type_conversions.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

using namespace mochi_renderer;

namespace superdex::studio {

// The intended DebugDraw here is mochi_renderer's. Disambiguate it from mochi::DebugDraw,
// which is now visible in `superdex` via superdex_physics.h's `using namespace mochi;`.
using mochi_renderer::DebugDraw;

// Marks PhysicsSceneSettings::gravity read-only, for assets that supply their own.
static bool IsGravityField(SReflect::FieldTypeInfo const& field) {
  return std::strcmp(field._name, "gravity") == 0;
}

//--------------------------------------------------------------------------------------------------
// DEBUG DRAW STATE
//--------------------------------------------------------------------------------------------------

void MochiDebugRenderData::Clear() {
  debugLines.positions.clear();
  debugLines.colors.clear();
  debugSpheres.positions.clear();
  debugSpheres.radii.clear();
  debugSpheres.colors.clear();
}

//--------------------------------------------------------------------------------------------------
// DEBUG DRAW
//--------------------------------------------------------------------------------------------------

std::vector<MochiDebugDrawFeature> const& GetMochiDebugDrawFeatures(mochi::Context* context) {
  static std::vector<MochiDebugDrawFeature> features;
  if (!features.empty() || context == nullptr) {
    return features;
  }
  // The feature list is a property of the mochi build, not of any one scene, but it can only be
  // read off a scene's DebugDraw -- so query a throwaway one.
  auto* scene = context->CreateScene("debug_draw_feature_query");
  if (!scene) {
    return features;
  }
  auto& debugDraw = scene->GetDebugDraw();
  int const numFeatures = debugDraw.GetNumFeatures();
  features.reserve(numFeatures);
  for (int i = 0; i < numFeatures; ++i) {
    features.push_back(
        {std::string{debugDraw.GetFeatureName(i)},
         std::string{debugDraw.GetFeatureDescription(i)},
         debugDraw.IsFeatureEnabled(i)});
  }
  context->DestroyScene(scene);
  return features;
}

bool IsDebugDrawFeatureEnabled(
    PhysicsDebugSettings const& settings,
    MochiDebugDrawFeature const& feature) {
  auto const it = settings.features.find(feature.name);
  return it != settings.features.end() ? it->second : feature.defaultEnabled;
}

DebugDrawSettingsEdit ShowDebugDrawSettings(
    mochi::Context* context,
    PhysicsDebugSettings& settings) {
  DebugDrawSettingsEdit edit;
  edit.masterToggled = ImGui::Checkbox("Enable Debug Draw", &settings.enabled);
  edit.drawOnTopToggled = ImGui::Checkbox("Draw On Top", &settings.drawOnTop);
  ImGui::ItemTooltipWrapped("Draw debug lines over the scene instead of hiding them behind it.");
  // Indent the feature rows to the checkbox's label so they read as its children rather than as a
  // differently-shaped control sitting next to it.
  float const featureIndent = ImGui::GetFrameHeight() + ImGui::GetStyle().ItemInnerSpacing.x;
  ImGui::Indent(featureIndent);
  // Features stay editable while debug draw is off -- you can set up what you want to see before
  // turning it on -- but are dimmed to show that nothing is being drawn yet.
  if (!settings.enabled) {
    ImGui::PushStyleColor(ImGuiCol_Text, ImGui::GetStyleColorVec4(ImGuiCol_TextDisabled));
  }
  auto const& features = GetMochiDebugDrawFeatures(context);
  for (size_t i = 0; i < features.size(); ++i) {
    auto const& feature = features[i];
    bool enabled = IsDebugDrawFeatureEnabled(settings, feature);
    if (ImGui::Selectable(feature.name.c_str(), &enabled)) {
      settings.features[feature.name] = enabled;
      edit.toggledFeature = static_cast<int>(i);
    }
    if (!feature.description.empty()) {
      ImGui::ItemTooltipWrapped(feature.description.c_str());
    }
  }
  if (!settings.enabled) {
    ImGui::PopStyleColor(); // ImGuiCol_Text
  }
  ImGui::Unindent(featureIndent);
  return edit;
}

bool ShowStudioPhysicsSettings(StudioPhysicsSettings& settings) {
  bool changed = ImGui::SimpleReflectionEnum("Ground Plane", settings.groundPlaneMode);
  ImGui::ItemTooltipWrapped(
      "Add a static ground plane when a simulation starts: at the lowest point of the staged "
      "asset, or at a custom height. The viewport ground and grid sit at the same height. Locked "
      "while simulating.");
  if (settings.groundPlaneMode == GroundPlaneMode::Custom) {
    changed |= ImGui::DragFloat(
        "Ground Plane Height",
        &settings.groundPlaneHeight,
        0.001f,
        0.0f,
        0.0f,
        GetUnitFormat(UnitFormat::Length));
  }
  return changed;
}

//--------------------------------------------------------------------------------------------------
// ASYNC SCENE
//--------------------------------------------------------------------------------------------------

// Preserve the fallback for a throttled scene explicitly given a zero time step, but use every
// positive time step as specified.
constexpr double kFallbackRealTimeStepSeconds = 0.001;

// Keep the precise tail short, but allow for Windows' coarser timer granularity.
#if defined(_WIN32)
constexpr auto kPacingSpinMargin = std::chrono::milliseconds(16);
#else
constexpr auto kPacingSpinMargin = std::chrono::microseconds(500);
#endif

// Pace after delivering the step. Sleeping in Mochi's timeStepCallback would hold the async
// scene's mutex, blocking Studio's UI on a slow step even when it only queries the pause state.
struct RealTimePacer {
  using Clock = std::chrono::steady_clock;
  using WallSeconds = std::chrono::duration<double>;
  using WallTime = std::chrono::time_point<Clock, WallSeconds>;

  void SetRate(double multiplier) {
    std::lock_guard const lock(_mutex);
    _rate = multiplier;
    ResetSchedule();
  }

  void SetPaused(mochi::AsyncScene& scene, bool pause) {
    std::lock_guard const lock(_mutex);
    if (pause) {
      scene.Pause(true);
      ResetVariableClock();
    }
    _playing = !pause;
    if (!pause) {
      scene.Pause(false);
    }
    ResetSchedule();
  }

  void ResetVariableClock() {
    _resetVariableClock = true;
  }

  // Called under Mochi's async-scene mutex. Don't take the pacer mutex or wait here.
  double GetVariableStepSeconds(double minWallSeconds, double maxWallSeconds, double speed) {
    if (!_playing) {
      return -1.0; // Use Mochi's configured fixed step for a paused Step request.
    }
    Clock::time_point const now = Clock::now();
    double const wallSeconds = _resetVariableClock.exchange(false)
        ? minWallSeconds
        : std::min(WallSeconds(now - _lastVariableStepStart).count(), maxWallSeconds);
    _lastVariableStepStart = now;
    // A custom step callback bypasses Mochi's variable-step wake scheduling. Enforce its same
    // minimum start-to-start interval after publishing the completed step, outside that mutex.
    _variableStepDeadline = now + WallSeconds(minWallSeconds);
    if (speed == 1.0) {
      return wallSeconds;
    }
    double const scaled = std::min(wallSeconds * speed, std::max(1.0, maxWallSeconds));
    return scaled >= 1e-9 ? scaled : 0.0;
  }

  void SetWaitingForCommands(bool waiting) {
    std::lock_guard const lock(_mutex);
    _waitingForCommands = waiting;
    if (waiting) {
      ResetSchedule();
    }
  }

  void WaitForNextStep(double stepSeconds) {
    std::optional<WallTime> const variableDeadline = std::exchange(_variableStepDeadline, {});
    WallTime deadline;
    {
      std::unique_lock<std::mutex> lock(_mutex);
      if (!_playing || _waitingForCommands || (!variableDeadline && _rate <= 0.0)) {
        return;
      }
      if (variableDeadline) {
        deadline = *variableDeadline;
      } else {
        // A very small typed multiplier can exceed the native clock's integer tick range.
        // Keep the deadline in floating-point seconds and hand only bounded waits to the OS.
        WallSeconds const interval(stepSeconds / _rate);
        WallTime const now = Clock::now();
        // Re-anchor after a hitch instead of trying to catch up on all the missed steps.
        deadline =
            (!_nextStepTime || now > *_nextStepTime + interval ? now : *_nextStepTime) + interval;
        _nextStepTime = deadline;
      }
      _interrupted = false;
      auto const interrupted = [this] { return _interrupted.load(); };
      if (!std::isfinite(deadline.time_since_epoch().count())) {
        _wake.wait(lock, interrupted);
        return;
      }
      while (!interrupted()) {
        WallSeconds const remaining = deadline - Clock::now() - kPacingSpinMargin;
        if (remaining <= WallSeconds::zero()) {
          break;
        }
        _wake.wait_for(lock, std::min(remaining, WallSeconds(std::chrono::hours(1))), interrupted);
      }
    }
    while (!_interrupted.load(std::memory_order_relaxed) && Clock::now() < deadline) {
      MOCHI_NOP_50();
    }
  }

 private:
  // Called with the mutex held so a change cannot be missed by the wait above.
  void ResetSchedule() {
    _nextStepTime.reset();
    _interrupted = true;
    _wake.notify_one();
  }

  std::mutex _mutex;
  std::condition_variable _wake;
  std::optional<WallTime> _nextStepTime;
  std::atomic<bool> _interrupted = false;
  double _rate = 0.0; // 0 bypasses fixed-step pacing.
  std::atomic<bool> _playing = false;
  bool _waitingForCommands = false;

  // Only the simulation thread uses the timestamps; the UI can request a fresh clock.
  std::atomic<bool> _resetVariableClock = true;
  Clock::time_point _lastVariableStepStart{};
  std::optional<WallTime> _variableStepDeadline;
};

MochiAsyncScene::~MochiAsyncScene() {
  DestroyMochiScene();
}

void MochiAsyncScene::Initialize(mochi::Context* context, std::string const& sceneName) {
  _context = context;
  _sceneName = sceneName;
}

void MochiAsyncScene::SetSettings(PhysicsSettings const& settings) {
  _settings = settings;
  _sceneDefaults = settings.scene;
  _pendingSceneDefaults.reset();
}

void MochiAsyncScene::UpdateSceneDefaults(PhysicsSceneSettings const& defaults) {
  _pendingSceneDefaults = defaults;
  if (!IsSimulating()) {
    ApplyPendingSceneDefaults();
  }
}

void MochiAsyncScene::ApplyPendingSceneDefaults() {
  if (!_pendingSceneDefaults) {
    return;
  }
  // Fields that still match the previous defaults inherit the new values. Leave local edits alone.
  PhysicsSceneSettings const& next = *_pendingSceneDefaults;
  auto const inherit = [](auto& value, auto const& previous, auto const& updated) {
    if (value == previous) {
      value = updated;
    }
  };
  inherit(_settings.scene.gravity, _sceneDefaults.gravity, next.gravity);
  inherit(_settings.scene.useFixedTimeStep, _sceneDefaults.useFixedTimeStep, next.useFixedTimeStep);
  inherit(
      _settings.scene.fixedTimeStepSeconds,
      _sceneDefaults.fixedTimeStepSeconds,
      next.fixedTimeStepSeconds);
  inherit(
      _settings.scene.throttleToRealTime,
      _sceneDefaults.throttleToRealTime,
      next.throttleToRealTime);
  _sceneDefaults = next;
  _pendingSceneDefaults.reset();
}

void MochiAsyncScene::SetLowestPointHeight(float height) {
  _lowestPointHeight = height;
}

float MochiAsyncScene::GetGroundPlaneHeight() const {
  return _settings.studio.groundPlaneMode == GroundPlaneMode::Custom
      ? _settings.studio.groundPlaneHeight
      : _lowestPointHeight;
}

void MochiAsyncScene::SetGroundPlaneContact(mochi::ContactParams const& contact) {
  _groundPlaneContact = contact;
}

void MochiAsyncScene::UpdateStats() {
  if (_asyncScene == nullptr || _mochiSteps <= _previousMochiSteps) {
    return;
  }
  auto const now = std::chrono::steady_clock::now();
  double const elapsedSec = std::chrono::duration<double>(now - _lastStatsTime).count();
  if (elapsedSec > 0.0) {
    // Actual step rate = steps completed since the last sample over the wall-clock elapsed. This
    // reflects real-time throttling (the sleep between steps), unlike per-step compute duration.
    double const currentSPS = static_cast<double>(_mochiSteps - _previousMochiSteps) / elapsedSec;
    if (_mochiSPS <= 0.0f) {
      _mochiSPS = static_cast<float>(currentSPS);
    } else {
      constexpr double filterAlpha = 0.9;
      _mochiSPS = static_cast<float>(_mochiSPS * filterAlpha + (1.0 - filterAlpha) * currentSPS);
    }
  }
  _previousMochiSteps = _mochiSteps;
  _lastStatsTime = now;
}

bool MochiAsyncScene::IsSimulating() const {
  return _asyncScene != nullptr;
}

mochi::AsyncScene* MochiAsyncScene::GetAsyncScene() const {
  return _asyncScene;
}

void MochiAsyncScene::WaitForQueuedCommands() {
  if (_asyncScene) {
    _pacer->SetWaitingForCommands(true);
    _asyncScene->WaitForQueuedCommands();
    _pacer->SetWaitingForCommands(false);
  }
}

void MochiAsyncScene::Pause(bool pause) {
  if (_asyncScene) {
    _pacer->SetPaused(*_asyncScene, pause);
  }
}

void MochiAsyncScene::RequestStepThenPause() {
  if (_asyncScene) {
    Pause(true);
    _asyncScene->RequestStepThenPause();
  }
}

bool MochiAsyncScene::RunStepsThenPause(int steps) {
  if (!IsSimulating()) {
    CreateScene(_sceneName, /*startPaused=*/true);
  }
  if (!IsSimulating()) {
    return false;
  }
  Pause(true);
  for (int i = 0; i < steps; ++i) {
    // A request made before the previous step ran would be dropped, so each waits for its step.
    // The simulation runs queued commands before it steps, so the second wait returns after it.
    _asyncScene->RequestStepThenPause();
    _asyncScene->WaitForQueuedCommands();
    _asyncScene->WaitForQueuedCommands();
  }
  return true;
}

int MochiAsyncScene::GetStepCount() const {
  return _mochiSteps.load();
}

bool MochiAsyncScene::IsPaused() const {
  if (_asyncScene) {
    return _asyncScene->IsPaused();
  }
  return true;
}

void MochiAsyncScene::CreateScene(std::string_view name, bool startPaused) {
  if (_context == nullptr) {
    MOCHI_LOG_ERROR(
        "Failed to create async scene because context was null! Did you forget to call Initialize?");
    return;
  }
  // Destroy the existing one if necessary
  DestroyMochiScene();
  // Keep physics stopped until actors and callbacks (including pacing) are ready.
  mochi::ErrorLog error;
  _asyncScene = _context->CreateAsyncScenePaused(name, error);
  if (!error.IsOK() || !_asyncScene) {
    MOCHI_LOG_ERROR("Failed to create async scene");
    return;
  }
  _pacer = std::make_shared<RealTimePacer>();
  // Apply the scene settings before the actors are created: an asset that carries its own
  // gravity/solver (prefab::AddToScene) applies them from createPhysicsActors, and wins.
  ApplySceneSettings();

  if (onStartPhysics) {
    onStartPhysics();
  }
  _asyncScene->QueueCommand([this,
                             &error,
                             addGroundPlane =
                                 _settings.studio.groundPlaneMode != GroundPlaneMode::Off,
                             groundHeight = GetGroundPlaneHeight(),
                             groundContact = _groundPlaneContact](mochi::Scene* physicsScene) {
    _groundPlaneActor = {};
    if (addGroundPlane) {
      mochi::ErrorLog planeError;
      mochi::RigidActorParams groundParams;
      groundParams.isStatic = true;
      groundParams.name = "StudioGroundPlane";
      groundParams.contact = groundContact;
      groundParams.shape = _context->CreatePlaneShape({0.0f, 0.0f, 1.0f}, groundHeight, planeError);
      mochi::Actor* groundActor = physicsScene->CreateRigidActor(groundParams, planeError);
      if (groundActor) {
        _groundPlaneActor = groundActor->GetHandle();
      }
    }
    if (createPhysicsActors) {
      createPhysicsActors(physicsScene, error);
    }
  });

  auto const& features = GetMochiDebugDrawFeatures(_context);
  std::vector<uint8_t> featureEnables(features.size());
  for (size_t i = 0; i < features.size(); ++i) {
    featureEnables[i] = IsDebugDrawFeatureEnabled(_settings.debug, features[i]) ? 1 : 0;
  }
  _asyncScene->QueueCommand([enabled = _settings.debug.enabled,
                             featureEnables = std::move(featureEnables)](mochi::Scene* scene) {
    auto& debugDraw = scene->GetDebugDraw();
    debugDraw.Enable(enabled);
    int const numFeatures = debugDraw.GetNumFeatures();
    for (int i = 0; i < numFeatures && i < static_cast<int>(featureEnables.size()); ++i) {
      debugDraw.EnableFeature(i, featureEnables[i] != 0);
    }
  });
  _asyncScene->WaitForQueuedCommands();
  if (!error.IsOK()) {
    DestroyMochiScene();
    return;
  }

  if (registerPreStepCallback) {
    _preStepCb = registerPreStepCallback(_asyncScene);
  }

  if (registerPostStepCallback) {
    _postStepCb = registerPostStepCallback(_asyncScene);
  }

  _debugDrawCb = _asyncScene->RegisterPostStepCallback(
      "MochiBots::DebugDraw", [this](mochi::StepInfo const& info) {
        MochiDebugRenderData& data = _debugData.GetProducerData();
        data.Clear();
        auto const& drawData = info.scene->GetDebugDraw().GatherData();
        data.debugLines.positions.assign(
            drawData.lineVertices.positions.begin(), drawData.lineVertices.positions.end());
        data.debugLines.colors.assign(
            drawData.lineVertices.colors.begin(), drawData.lineVertices.colors.end());
        data.debugSpheres.positions.assign(
            drawData.spheres.positions.begin(), drawData.spheres.positions.end());
        data.debugSpheres.radii.assign(
            drawData.spheres.radii.begin(), drawData.spheres.radii.end());
        data.debugSpheres.colors.assign(
            drawData.spheres.colors.begin(), drawData.spheres.colors.end());
        _debugData.Produce();
      });

  // Reset step-rate stats so the first sample after (re)starting measures from a clean baseline.
  // Safe here: the previous scene (and its stat callback) was destroyed above, and the new stat
  // callback is registered just below, so nothing writes _mochiSteps concurrently.
  _mochiSteps = 0;
  _previousMochiSteps = 0;
  _mochiSPS = 0.0f;
  _lastStatsTime = std::chrono::steady_clock::now();

  // Let probes and viewport sync publish the step before pacing the next one.
  _statCb = _asyncScene->RegisterPostStepCallback(
      "MochiAsyncScene::UpdateStatsAndPace",
      [this, pacer = _pacer](mochi::StepInfo const& info) {
        ++_mochiSteps;
        pacer->WaitForNextStep(info.timeStepSec);
      },
      std::numeric_limits<int>::max());
  if (!startPaused) {
    Pause(false);
  }
}

void MochiAsyncScene::DestroyMochiScene() {
  if (!_asyncScene) {
    return;
  }
  Pause(true); // Wake the pacer before waiting for queued cleanup on the simulation thread.
  // cancel any registered callbacks
  if (_preStepCb.IsValid()) {
    _asyncScene->CancelCallback(_preStepCb);
    _preStepCb = {};
  }
  if (_postStepCb.IsValid()) {
    _asyncScene->CancelCallback(_postStepCb);
    _postStepCb = {};
  }
  // destroy actors
  if (destroyPhysicsActors) {
    _asyncScene->QueueCommand([this](mochi::Scene* scene) { destroyPhysicsActors(scene); });
    _asyncScene->WaitForQueuedCommands();
  }
  // destroy scene
  auto context = _asyncScene->GetContext();
  context->DestroyAsyncScene(_asyncScene);
  _asyncScene = nullptr;
  _pacer.reset();
  ApplyPendingSceneDefaults();
  // notify user
  if (onStopPhysics) {
    onStopPhysics();
  }
  _debugData.Consume();
}

void MochiAsyncScene::EnableDebugDraw(bool enable) {
  _settings.debug.enabled = enable;
  if (IsSimulating()) {
    _asyncScene->QueueCommand(
        [enable](mochi::Scene* scene) { scene->GetDebugDraw().Enable(enable); });
  }
}

void MochiAsyncScene::ToggleDebugDraw() {
  EnableDebugDraw(!_settings.debug.enabled);
}

bool MochiAsyncScene::IsDebugDrawEnabled() const {
  return _settings.debug.enabled;
}

void MochiAsyncScene::ApplyStepSettings() {
  if (!IsSimulating()) {
    return;
  }
  mochi::ErrorLog stepParamsError;
  mochi::AsyncStepParams stepParams = _asyncScene->GetAsyncStepParams();
  if (stepParams.useFixedTimeStep != _settings.scene.useFixedTimeStep) {
    _pacer->ResetVariableClock();
  }
  stepParams.useFixedTimeStep = _settings.scene.useFixedTimeStep;
  stepParams.fixedTimeStepSeconds = _settings.scene.fixedTimeStepSeconds;
  bool const paced =
      stepParams.useFixedTimeStep && (_settings.scene.throttleToRealTime || _playbackSpeed != 1.0);
  if (paced && stepParams.fixedTimeStepSeconds == 0.0) {
    stepParams.fixedTimeStepSeconds = kFallbackRealTimeStepSeconds;
  }
  stepParams.timeStepCallback = {};
  if (!stepParams.useFixedTimeStep) {
    stepParams.timeStepCallback = [pacer = _pacer,
                                   minWall = stepParams.dynamicTimeStepMinSeconds,
                                   maxWall = stepParams.dynamicTimeStepMaxSeconds,
                                   speed = _playbackSpeed] {
      return pacer->GetVariableStepSeconds(minWall, maxWall, speed);
    };
  }
  _asyncScene->SetAsyncStepParams(stepParams, stepParamsError);
  if (!stepParamsError.IsOK()) {
    MOCHI_LOG_ERROR("Failed to set async step params on scene");
    return;
  }
  _pacer->SetRate(paced ? _playbackSpeed : 0.0);
}

void MochiAsyncScene::ApplySceneSettings() {
  if (!IsSimulating()) {
    return;
  }
  ApplyStepSettings();
  _asyncScene->QueueCommand(
      [scene = _settings.scene, solver = _settings.solver](mochi::Scene* physicsScene) {
        physicsScene->SetGravity(scene.gravity);
        mochi::ErrorLog solverError;
        physicsScene->SetSolverParams(solver, solverError);
      });
}

void MochiAsyncScene::DrawDebug(
    DebugDraw* debugDraw,
    mochi::CoordinateSpaceConverter const& converter) {
  bool const drawing = IsSimulating() && _settings.debug.enabled;
  // The depth test applies to every line in the viewport, so it is only turned on while the physics
  // debug draw asks for it; the other debug lines stay on top.
  if (debugDraw) {
    debugDraw->EnableLineDepthTest(drawing && !_settings.debug.drawOnTop);
  }
  if (drawing) {
    if (!debugDraw) {
      return;
    }
    _debugData.Consume();
    MochiDebugRenderData const& data = _debugData.GetConsumerData();
    // Draw lines (positions come in pairs)
    for (size_t i = 0; i + 1 < data.debugLines.positions.size(); i += 2) {
      auto const& p0 = data.debugLines.positions[i];
      auto const& p1 = data.debugLines.positions[i + 1];
      auto const& c = data.debugLines.colors[i];
      auto p0f = ToFilament<float>(converter.TranslationToOutput(p0));
      auto p1f = ToFilament<float>(converter.TranslationToOutput(p1));
      debugDraw->DrawLine(p0f, p1f, {c[0] / 255.0f, c[1] / 255.0f, c[2] / 255.0f, c[3] / 255.0f});
    }
    // Draw spheres
    for (size_t i = 0; i < data.debugSpheres.positions.size(); ++i) {
      auto const& p = data.debugSpheres.positions[i];
      auto r = data.debugSpheres.radii[i];
      auto const& c = data.debugSpheres.colors[i];
      auto pf = ToFilament<float>(converter.TranslationToOutput(p));
      debugDraw->DrawSolidSphere(
          pf, float(r), {c[0] / 255.0f, c[1] / 255.0f, c[2] / 255.0f, c[3] / 255.0f});
    }
  }
}

PhysicsRateStats MochiAsyncScene::GetPhysicsRateStats() const {
  PhysicsRateStats stats;
  if (!IsSimulating()) {
    return stats;
  }
  stats.stepsPerSecond = _mochiSPS;
  if (!_settings.scene.useFixedTimeStep && _playbackSpeed != 1.0 && _mochiSPS > 0.0f &&
      !IsPaused()) {
    double const simulatedRate = _mochiSPS / _playbackSpeed;
    if (std::isfinite(simulatedRate)) {
      stats.stepsPerSimulatedSecond = simulatedRate;
    }
  }
  return stats;
}

void MochiAsyncScene::SetFixedTimeStepSeconds(double seconds) {
  _settings.scene.fixedTimeStepSeconds = seconds;
  ApplySceneSettings();
}

void MochiAsyncScene::SetPlaybackSpeed(double multiplier) {
  if (!std::isfinite(multiplier) || multiplier <= 0.0 || multiplier == _playbackSpeed) {
    return;
  }
  _playbackSpeed = multiplier;
  ApplyStepSettings();
}

void MochiAsyncScene::ExportPrefab(
    std::string_view exportName,
    std::string_view outputDir,
    mochi::Error& error) {
  MOCHI_ERROR_RETURN(error);
  MOCHI_ERROR_IF_NOT(IsSimulating(), error, "Cannot export a prefab while the scene is stopped.");
  MOCHI_ERROR_RETURN(error);
  // AsyncScene exposes no Scene*: the scene may only be touched from the simulation thread, so the
  // export is queued there and waited on. The wait is what makes capturing `error` by reference
  // safe, and keeps _groundPlaneActor single-threaded.
  _asyncScene->QueueCommand([&](mochi::Scene* scene) {
    // The ground plane is a studio convenience, never part of the asset.
    mochi::prefab::ExportParams params;
    if (_groundPlaneActor.IsValid()) {
      params.excludeActors.push_back(_groundPlaneActor);
    }
    mochi::prefab::ExportScene(scene, exportName, outputDir, params, error);
  });
  WaitForQueuedCommands();
}

bool MochiAsyncScene::ShowPhysicsSettingsWindow(
    char const* name,
    bool* open,
    AssetSceneOverrides assetOverrides) {
  if (!ImGui::Begin(name, open)) {
    ImGui::End();
    return false;
  }
  // Scene and Solver are siblings here, in the app Settings window and in the prefab's own scene
  // section; keep the three in step.
  if (ImGui::CollapsingHeader("Scene", ImGuiTreeNodeFlags_DefaultOpen)) {
    ImGui::Indent();
    if (assetOverrides.gravity) {
      ImGui::TextWrapped(
          "Gravity comes from the asset, and is applied when the simulation starts.");
    }
    // Only gravity can come from the asset; the time step is always the editor's own.
    if (ImGui::SimpleReflectionStruct(
            _settings.scene, nullptr, assetOverrides.gravity ? IsGravityField : nullptr)) {
      ApplySceneSettings();
    }
    ImGui::Unindent();
  }
  if (ImGui::CollapsingHeader("Solver")) {
    ImGui::Indent();
    if (assetOverrides.solver) {
      ImGui::TextWrapped(
          "The solver comes from the asset, and is applied when the simulation starts.");
      ImGui::BeginDisabled();
      (void)ImGui::SimpleReflectionStruct(_settings.solver);
      ImGui::EndDisabled();
    } else if (ImGui::SimpleReflectionStruct(_settings.solver)) {
      ApplySceneSettings();
    }
    ImGui::Unindent();
  }
  if (ImGui::CollapsingHeader("Debug Draw", ImGuiTreeNodeFlags_DefaultOpen)) {
    ShowDebugDrawSection();
  }
  bool groundPlaneChanged = false;
  if (ImGui::CollapsingHeader("Studio")) {
    ImGui::Indent();
    // The plane is placed on play, so it cannot change mid-simulation.
    ImGui::BeginDisabled(IsSimulating());
    groundPlaneChanged = ShowStudioPhysicsSettings(_settings.studio);
    ImGui::EndDisabled();
    ImGui::Unindent();
  }
  ImGui::End();
  return groundPlaneChanged;
}

void MochiAsyncScene::ShowDebugDrawSection() {
  DebugDrawSettingsEdit const edit = ShowDebugDrawSettings(_context, _settings.debug);
  if (edit.masterToggled) {
    EnableDebugDraw(_settings.debug.enabled);
  }
  if (edit.toggledFeature >= 0 && IsSimulating()) {
    int const index = edit.toggledFeature;
    bool const enabled =
        IsDebugDrawFeatureEnabled(_settings.debug, GetMochiDebugDrawFeatures(_context)[index]);
    _asyncScene->QueueCommand([index, enabled](mochi::Scene* scene) {
      scene->GetDebugDraw().EnableFeature(index, enabled);
    });
  }
}

void MochiAsyncScene::ShowPlayToolbarOverViewport() {
  bool const simulating = IsSimulating();
  double speed = _playbackSpeed;
  PlayToolbarAction const action = superdex::studio::ShowPlayToolbarOverViewport(
      simulating,
      simulating && !IsPaused(),
      /*canPlay=*/true,
      speed,
      "Playback Speed: double-click or Ctrl+click to type a positive multiplier. Fixed mode "
      "paces steps; variable mode scales the time per step and can change physics results.");
  SetPlaybackSpeed(speed);
  HandlePlayToolbarAction(action);
}

void MochiAsyncScene::ShowExportSimulationPrefabMenuItem(std::string_view exportName) {
  bool const simulating = IsSimulating();
  ImGui::BeginDisabled(!simulating);
  if (ImGui::MenuItem("Export Simulation Prefab")) {
    auto const outputDir =
        SuperDexStudio::GetFolderDialogPath("Export Simulation Prefab - Select Output Directory");
    if (!outputDir.IsEmpty()) {
      mochi::ErrorLog error;
      ExportPrefab(exportName, outputDir.ToString(), error);
    }
  }
  if (!simulating && ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
    ImGui::SetTooltip("Start the simulation to export its current state.");
  }
  ImGui::EndDisabled();
}

void MochiAsyncScene::HandleHotkeys() {
  bool const simulating = IsSimulating();
  HandlePlayToolbarAction(GetPlayToolbarHotkey(simulating, simulating && !IsPaused()));
}

void MochiAsyncScene::HandlePlayToolbarAction(PlayToolbarAction action) {
  switch (action) {
    case PlayToolbarAction::Play:
      if (!IsSimulating()) {
        CreateScene(_sceneName, false);
      } else {
        Pause(false);
      }
      break;
    case PlayToolbarAction::Pause:
      Pause(true);
      break;
    case PlayToolbarAction::Step:
      if (!IsSimulating()) {
        CreateScene(_sceneName, true);
      }
      if (IsSimulating()) {
        RequestStepThenPause();
      }
      break;
    case PlayToolbarAction::Stop:
      DestroyMochiScene();
      break;
    case PlayToolbarAction::None:
      break;
  }
}

} // namespace superdex::studio
