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

#include "core/settings.h"

#include <superdex_robotics/superdex_robotics.h>

#include <mochi_core/utils/coordinate_space_converter.h>
#include <mochi_core/utils/transform_srt.h>

#include <mochi_physics/mochi_physics.h>
#include <mochi_physics/utils/mochi_prefab.h>
#include <mochi_renderer/buffer.h>

#include <atomic>
#include <chrono>
#include <memory>
#include <optional>
#include <string>
#include <string_view>

namespace mochi_renderer {
class SceneObject;
class DebugDraw;
} // namespace mochi_renderer

namespace superdex::studio {

class SuperDexStudio;
enum class PlayToolbarAction;
struct PhysicsRateStats;

// Holds the wall-clock schedule for paced fixed stepping. Defined in the .cpp.
struct RealTimePacer;

//--------------------------------------------------------------------------------------------------
// DEBUG DRAW
//--------------------------------------------------------------------------------------------------

// One of mochi's debug draw features, as reported by the running mochi build.
struct MochiDebugDrawFeature {
  std::string name;
  std::string description;
  // What mochi enables by default, used for features the settings have no entry for.
  bool defaultEnabled = false;
};

// Mochi's debug draw features, queried once from a throwaway scene and cached. Features are added
// and removed as mochi evolves, so this live list -- never the saved settings -- decides what
// exists; saved entries for features that are gone are kept but ignored.
std::vector<MochiDebugDrawFeature> const& GetMochiDebugDrawFeatures(mochi::Context* context);

// Whether @p feature is enabled by @p settings, falling back to mochi's default for a feature the
// settings say nothing about (i.e. one added since they were saved).
bool IsDebugDrawFeatureEnabled(
    PhysicsDebugSettings const& settings,
    MochiDebugDrawFeature const& feature);

// What the user changed in a ShowDebugDrawSettings() call.
struct DebugDrawSettingsEdit {
  bool masterToggled = false;
  bool drawOnTopToggled = false;
  int toggledFeature = -1; //< index into GetMochiDebugDrawFeatures, or -1 if none

  bool AnyChange() const {
    return masterToggled || drawOnTopToggled || toggledFeature >= 0;
  }
};

// Draws the debug draw enable checkbox and the feature list, editing @p settings. Shared by the app
// Settings window (which edits the defaults) and each editor's Physics Settings window (which edits
// a session's copy and pushes the result into its live scene).
DebugDrawSettingsEdit ShowDebugDrawSettings(
    mochi::Context* context,
    PhysicsDebugSettings& settings);

// Draws the studio additions (the ground plane), editing @p settings. The height is only shown in
// Custom mode. Shared like ShowDebugDrawSettings. Returns true when a value changed.
bool ShowStudioPhysicsSettings(StudioPhysicsSettings& settings);

struct MochiDebugDrawLineVerticesBuffer {
  std::vector<mochi::Real3> positions;
  std::vector<mochi::Color> colors;
};

struct MochiDebugDrawSpheresBuffer {
  std::vector<mochi::Real3> positions;
  std::vector<mochi::real> radii;
  std::vector<mochi::Color> colors;
};

struct MochiDebugRenderData {
  MochiDebugDrawLineVerticesBuffer debugLines;
  MochiDebugDrawSpheresBuffer debugSpheres;
  void Clear();
};

//--------------------------------------------------------------------------------------------------
// ASYNC SCENE
//--------------------------------------------------------------------------------------------------

// Which of the session's scene settings the loaded asset supplies itself. Those are shown but not
// editable in the Physics Settings window: the asset's values are applied when the simulation
// starts and would overwrite an edit.
struct AssetSceneOverrides {
  bool gravity = false;
  bool solver = false;
};

class MochiAsyncScene {
 public:
  // A setup error aborts startup and still invokes destroyPhysicsActors for partial actors.
  std::function<void(mochi::Scene* scene, mochi::Error& error)> createPhysicsActors;
  std::function<void(mochi::Scene* scene)> destroyPhysicsActors;
  std::function<mochi::CallbackHandle(mochi::AsyncScene* asyncScene)> registerPreStepCallback;
  std::function<mochi::CallbackHandle(mochi::AsyncScene* asyncScene)> registerPostStepCallback;
  // Called on the calling (UI) thread before createPhysicsActors is queued to the physics thread,
  // so editor state can be snapshotted for it.
  std::function<void()> onStartPhysics;
  std::function<void()> onStopPhysics;

  ~MochiAsyncScene();

  // Scene
  void Initialize(mochi::Context* context, std::string const& sceneName);
  void SetSettings(PhysicsSettings const& settings);
  // Updates inherited Scene settings for the next run, keeping per-editor overrides.
  void UpdateSceneDefaults(PhysicsSceneSettings const& defaults);
  // Lowest point of the staged asset, where a LowestPoint ground plane goes.
  void SetLowestPointHeight(float height);
  // Height of the studio ground plane per the settings: the custom height in Custom mode, else the
  // lowest point. Editors draw the viewport ground here too, so it matches the physics plane.
  float GetGroundPlaneHeight() const;
  // Contact parameters of the studio ground plane added on the next CreateScene.
  void SetGroundPlaneContact(mochi::ContactParams const& contact);
  bool IsSimulating() const;
  mochi::AsyncScene* GetAsyncScene() const;
  // Waits for queued scene work without waiting for the next paced step.
  void WaitForQueuedCommands();
  void Pause(bool pause);
  void RequestStepThenPause();
  // Pauses, then runs @p steps steps and waits for them, starting the scene paused if it is
  // stopped. Returns false if the scene could not start.
  bool RunStepsThenPause(int steps);
  // Steps run since the scene started.
  int GetStepCount() const;
  bool IsPaused() const;
  void CreateScene(std::string_view name, bool startPaused);
  void DestroyMochiScene();

  // Sets the fixed-step duration (seconds) and applies it live if a scene is simulating.
  void SetFixedTimeStepSeconds(double seconds);
  // Adjusts wall-clock pacing in fixed mode or the simulated delta in variable mode.
  void SetPlaybackSpeed(double multiplier);

  // Writes the live scene to <outputDir>/<exportName>/<exportName>.mochi_scene (plus its generated
  // mesh assets) via mochi::prefab::ExportScene, excluding the studio ground plane. The export runs
  // on the simulation thread and blocks until it completes. Errors if not simulating.
  //
  // Not a full snapshot: rigid transforms and deformable node positions come from the running
  // simulation, but ExportScene does not emit an articulated actor's current joint pose or
  // velocities, so bots reload in their rest pose. Constraints and controllers are not exported at
  // all.
  void ExportPrefab(std::string_view exportName, std::string_view outputDir, mochi::Error& error);

  // Debug
  void EnableDebugDraw(bool enable);
  void ToggleDebugDraw();
  bool IsDebugDrawEnabled() const;
  // The session's debug-draw settings (master toggle and per-feature enables).
  PhysicsDebugSettings const& GetDebugSettings() const {
    return _settings.debug;
  }
  void DrawDebug(
      mochi_renderer::DebugDraw* debugDraw,
      mochi::CoordinateSpaceConverter const& converter);

  // Performance overlay: wall-clock SPS, plus a simulated-time estimate when applicable.
  void UpdateStats();
  PhysicsRateStats GetPhysicsRateStats() const;

  // ImGui
  // Returns true when the ground plane settings changed, so the editor can move its viewport ground
  // to GetGroundPlaneHeight. They are locked while simulating.
  bool
  ShowPhysicsSettingsWindow(char const* name, bool* open, AssetSceneOverrides assetOverrides = {});
  // The Debug Draw part of the Physics Settings window, for editors that show it on its own. Edits
  // apply live while simulating.
  void ShowDebugDrawSection();
  void ShowPlayToolbarOverViewport();
  // Draws an "Export Simulation Prefab" main-menu item, enabled only while simulating. Prompts for
  // an output directory and exports under @p exportName.
  void ShowExportSimulationPrefabMenuItem(std::string_view exportName);

  // Keyboard shortcuts mirroring the play toolbar
  void HandleHotkeys();

 private:
  void HandlePlayToolbarAction(PlayToolbarAction action);
  // Pushes just the time step and playback pacing into the running scene.
  void ApplyStepSettings();
  // Pushes all scene settings (also gravity and solver) into the running scene.
  void ApplySceneSettings();
  void ApplyPendingSceneDefaults();

  mochi::Context* _context = nullptr;
  std::string _sceneName;
  mochi::AsyncScene* _asyncScene = nullptr;
  mochi::CallbackHandle _preStepCb = {};
  mochi::CallbackHandle _postStepCb = {};
  float _mochiSPS = 0.0f;
  // Written on the simulation thread.
  std::atomic<int> _mochiSteps = 0;
  int _previousMochiSteps = 0;
  // Wall-clock time of the last stats sample, used to derive the actual (throttled) step rate.
  std::chrono::steady_clock::time_point _lastStatsTime = {};
  mochi::CallbackHandle _statCb = {};
  mochi_renderer::ProducerConsumerBuffer<MochiDebugRenderData> _debugData;
  mochi::CallbackHandle _debugDrawCb = {};
  PhysicsSettings _settings;
  PhysicsSceneSettings _sceneDefaults;
  std::optional<PhysicsSceneSettings> _pendingSceneDefaults;
  float _lowestPointHeight = 0.0f;
  mochi::ContactParams _groundPlaneContact;
  // The studio-added ground plane, tracked so it can be excluded from prefab exports. Only ever
  // touched from the simulation thread (inside queued commands). Invalid when none was added.
  mochi::ActorHandle _groundPlaneActor;
  double _playbackSpeed = 1.0;
  std::shared_ptr<RealTimePacer> _pacer;
};

} // namespace superdex::studio
