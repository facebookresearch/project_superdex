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

#include "editors/prefab_editor.h"
#include "app/app.h"
#include "assets/asset.h"
#include "assets/mochi_prefab_asset.h"
#include "editors/nested_soft_actors.h"
#include "rendering/measure_tool.h"
#include "rendering/rod_visualization.h"
#include "rendering/stats.h"
#include "ui/imgui_widgets.h"

#include <mochi_core/utils/basic_utils.h>
#include <mochi_core/utils/quaternion_utils.h>
#include <mochi_core/utils/reflection.h>

#include <imguios/fonts/icons_font_awesome5.h>

#include <algorithm>
#include <cctype>
#include <cstring>
#include <functional>
#include <map>
#include <set>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_set>
#include <utility>
#include <vector>

using mochi::operator""_r;
using namespace mochi_renderer;

namespace superdex::studio {

// Screen-space distance (pixels) the pointer must travel during an alt+drag before the selection is
// duplicated. Prevents an accidental alt+click (with little to no drag) from creating a stray copy.
constexpr float kAltDuplicateDragThresholdPx = 4.0f;

// Whether a deformable actor's scale must have equal magnitudes on all axes, which the radius of a
// point-cloud collider needs.
static bool NeedsUniformScaleMagnitude(mochi::prefab::SoftActorPrefab const& /*actor*/) {
  return false;
}
template <typename ActorPrefab>
static bool NeedsUniformScaleMagnitude(ActorPrefab const& actor) {
  return UsesPointCloudCollider(actor.colliderType);
}

// Whether a deformable actor has an authored initial pose, which the stage does not show.
static bool HasInitialPose(mochi::prefab::RodActorPrefab const& actor) {
  return actor.pose.has_value();
}
template <typename ActorPrefab>
static bool HasInitialPose(ActorPrefab const& actor) {
  return actor.nodeDisplacements.has_value();
}

PrefabEditor::DeformableKind const* PrefabEditor::FindDeformableKind(Selection::Kind kind) {
  auto const it = std::ranges::find(kDeformableKinds, kind, &DeformableKind::kind);
  return it == kDeformableKinds.end() ? nullptr : &*it;
}

//--------------------------------------------------------------------------------------------------
// AssetEditor
//--------------------------------------------------------------------------------------------------

PrefabEditor::PrefabEditor(SuperDexStudio* studio, MochiPrefabAsset* asset)
    : AssetEditor(studio, asset),
      _prefabAsset(asset),
      _stage(studio, "PrefabEditorStage"),
      _simSync(studio->GetEditorToRendererSpaceConverter()) {}

void PrefabEditor::Initialize() {
  // Initialize _undoStack
  if (!_prefabAsset->IsReadOnly()) {
    _undoStack.Initialize(
        [this] { return TakeUndoSnapshot(); },
        [this](std::string const& json, int selIdx) { RestoreUndoSnapshot(json, selIdx); });
    GetUndoStack().SetSelectionFn([this] { return GetUndoSelectionIndex(); });
  }
  // Initialize Viewport
  _viewport = Viewport::Create(_studio, _studio->GetViewSettings());
  _viewport->onSceneSelectionChanged = [this](std::vector<SceneObject*> const& objects) {
    OnSceneSelectionChanged(objects);
  };
  // The prefab editor is the only viewport consumer that opts into multi-selection (Ctrl/Shift-
  // click).
  _viewport->allowMultiSelect = true;
  _viewport->showTransformGizmoTarget = [this]() { return !_mochiScene.IsSimulating(); };
  _viewport->getTransformGizmoTarget = [this]() { return GetTransformGizmoTarget(); };
  _viewport->onTransformGizmoDelta = [this](mochi::TransformRT const& d, mochi::Real3 const& s) {
    OnGizmoTransformDelta(d, s);
  };
  // Alt+drag duplicates the selection and manipulates the copies (once per drag). Alt (not Ctrl) so
  // Ctrl stays free as the transform-gizmo snap modifier. Gate the gizmo start behind a small drag
  // threshold when Alt is held so a stray alt+click doesn't create a copy; a plain drag starts
  // immediately. DuplicateSelection() retargets the gizmo onto the new copies, so the drag
  // continues on them.
  _viewport->transformGizmoStartThresholdPx = []() {
    return ImGui::GetIO().KeyAlt ? kAltDuplicateDragThresholdPx : 0.0f;
  };
  _viewport->onTransformGizmoStarted = [this]() {
    if (ImGui::GetIO().KeyAlt) {
      DuplicateSelection(/*commitUndo=*/false);
    }
  };
  _viewport->SetStatsProvider([this] {
    return StatsText()
        .AddPrefab(_prefabAsset->GetPrefab())
        .AddRender(_stageStats.render)
        .AddCollision(_stageStats.collision);
  });
  // Register viewport "Show" toggle commands (keyboard shortcuts + top-left dropdown).
  _viewport->RegisterShowCommand(
      {.name = "Physics Debug Draw",
       .onToggle = [this] { _mochiScene.ToggleDebugDraw(); },
       .getState = [this] { return _mochiScene.IsDebugDrawEnabled(); },
       .shortcut = ImGuiKey_P});
  _viewport->RegisterShowCommand(
      {.name = "Constraints",
       .onToggle = [this] { _showAllConstraints = !_showAllConstraints; },
       .getState = [this] { return _showAllConstraints; },
       .shortcut = ImGuiKey_C});
  _viewport->RegisterShowCommand(
      {.name = "Render Only",
       .onToggle = [this] { SetRepresentationMode(StageType::RenderModelOnly); },
       .getState = [this] { return _stageType == StageType::RenderModelOnly; },
       .shortcut = ImGuiKey_1});
  _viewport->RegisterShowCommand(
      {.name = "Collision Only",
       .onToggle = [this] { SetRepresentationMode(StageType::MochiModelOnly); },
       .getState = [this] { return _stageType == StageType::MochiModelOnly; },
       .shortcut = ImGuiKey_2});
  _viewport->RegisterShowCommand(
      {.name = "Render (Collision Fallback)",
       .onToggle = [this] { SetRepresentationMode(StageType::RenderModelFallbackToMochiModel); },
       .getState = [this] { return _stageType == StageType::RenderModelFallbackToMochiModel; },
       .shortcut = ImGuiKey_3});
  _viewport->RegisterShowCommand(
      {.name = "Collider (Collision Fallback)",
       .onToggle = [this] { SetRepresentationMode(StageType::SdfFallbackToMochiModel); },
       .getState = [this] { return _stageType == StageType::SdfFallbackToMochiModel; },
       .shortcut = ImGuiKey_4});
  _viewport->RegisterShowCommand(
      {.name = "Rod Frame Axes",
       .onToggle = [this] { _showRodFrameAxes = !_showRodFrameAxes; },
       .getState = [this] { return _showRodFrameAxes; }});
  // Initialize Mochi scene and callbacks
  _mochiScene.Initialize(_studio->GetMochiContext(), "PrefabEditor");
  _mochiScene.SetSettings(_studio->GetAppSettings().physics);
  _mochiScene.onStartPhysics = [this]() { _simSync.CaptureStagedSurfaces(_stage); };
  _mochiScene.createPhysicsActors = [this](mochi::Scene* s, mochi::Error&) {
    CreatePhysicsActors(s);
  };
  _mochiScene.destroyPhysicsActors = [this](mochi::Scene* s) { DestroyPhysicsActors(s); };
  _mochiScene.registerPostStepCallback = [this](mochi::AsyncScene* a) {
    return RegisterPostStepCallback(a);
  };
  // Create the per-session force-drag controller (this hook fires once per CreateScene); it is torn
  // down in OnStopPhysics so its lifetime matches the session.
  _mochiScene.registerPreStepCallback = [this](mochi::AsyncScene*) {
    _dragController = std::make_unique<PhysicsDragController>(
        _mochiScene,
        &_stage,
        _studio->GetAppSettings().physicsDrag,
        _studio->GetRendererToEditorSpaceConverter());
    return mochi::CallbackHandle{};
  };
  _mochiScene.onStopPhysics = [this]() { OnStopPhysics(); };
  // Force-drag (left-drag) of simulated rigid bodies / articulated links. The controller only
  // exists while a session is running, so the hooks read the slot on each event.
  BindSceneObjectDragHooks(*_viewport, _dragController);
  // Bind the stage to the viewport's render scene, and give the viewport the stage so selection/
  // hover highlights route to it (the stage owns the per-link highlight clones).
  _stage.BindRenderScene(_viewport->GetRenderScene());
  _viewport->SetSceneStage(&_stage);
  // Measure tool (Ctrl+M): pick vertices/faces on the staged actors' render and collision meshes.
  BindSceneStageMeasureTargets(
      *_viewport,
      _stage,
      [this] { return _mochiScene.IsSimulating(); },
      [this] { return _mochiScene.IsPaused(); });
  RestagePrefab();
  _viewport->FocusCameraOnScene();
}

void PrefabEditor::OnHandleInputs() {
  // Sim-control shortcuts must run even while simulating (e.g. Esc to stop), so handle them before
  // the early-out below that ignores editing shortcuts during simulation.
  if (CanSimulate()) {
    _mochiScene.HandleHotkeys();
  }
  if (_mochiScene.IsSimulating()) {
    return;
  }
  // Don't steal shortcuts while the user is typing in a text field (let ImGui handle them).
  if (ImGui::GetIO().WantTextInput) {
    return;
  }
  if (ImGui::IsKeyChordPressed(ImGuiMod_Ctrl | ImGuiKey_C)) {
    CopySelectionToClipboard();
    return;
  }
  if (ImGui::IsKeyChordPressed(ImGuiMod_Ctrl | ImGuiKey_D)) {
    DuplicateSelection();
    return;
  }
  if (ImGui::IsKeyChordPressed(ImGuiMod_Ctrl | ImGuiKey_V)) {
    PasteFromClipboard();
    return;
  }
  if (!ImGui::IsKeyChordPressed(ImGuiKey_Delete) && !ImGui::IsKeyChordPressed(ImGuiKey_Backspace)) {
    return;
  }
  DeleteSelection();
}

void PrefabEditor::OnRender(Renderer const* renderer) {
  // Sync data from physics simulation
  if (_mochiScene.IsSimulating()) {
    _mochiScene.UpdateStats();
    SyncFromPhysics();
  }
  // Draw mochi scene debug
  _mochiScene.DrawDebug(
      _viewport->GetRenderScene()->GetDebugDraw(), _studio->GetEditorToRendererSpaceConverter());
  // Draw force-drag visualization (grab point, target, connecting line).
  if (_dragController) {
    _dragController->DrawDebug(
        _viewport->GetRenderScene()->GetDebugDraw(),
        _viewport->GetDebugText(),
        _studio->GetEditorToRendererSpaceConverter());
  }
  DrawConstraints();
  DrawConstrainedNodes();
  if (_showRodFrameAxes) {
    if (auto* debugDraw = _viewport->GetRenderScene()->GetDebugDraw()) {
      _stage.DrawRodFrameAxes(*debugDraw);
    }
  }
  // Render the scene.
  _viewport->RenderScene(renderer);
}

void PrefabEditor::Shutdown() {
  if (_mochiScene.IsSimulating()) {
    _mochiScene.DestroyMochiScene();
  }
  _stage.Clear();
  _viewport.reset();
}

void PrefabEditor::OnActivate() {
  // A nested prefab may have been edited (and saved) in another tab while we were inactive.
  // RestagePrefab reloads nested prefabs from disk (LoadNestedPrefabs) and re-stages, so their
  // changes appear automatically when returning to this editor.
  if (!_mochiScene.IsSimulating()) {
    RestagePrefab();
  }
}

void PrefabEditor::Refresh() {
  // A referenced shape/model was replaced/renamed elsewhere in the app. Stop any running simulation
  // (restaging mid-sim is unsafe), then restage to reflect it.
  if (_mochiScene.IsSimulating()) {
    _mochiScene.DestroyMochiScene();
  }
  RestagePrefab();
}

void PrefabEditor::OnDeactivate() {
  // Stop simulation when the user changes to another editor.
  if (_mochiScene.IsSimulating()) {
    _mochiScene.DestroyMochiScene();
  }
}

void PrefabEditor::ShowTabContents() {
  ImGui::BeginChild("Viewport_Child", ImVec2(0, 0), 0, ImGuiWindowFlags_NoMove);
  // Force-drag only applies while the sim runs.
  _viewport->enableSceneObjectDrag = _mochiScene.IsSimulating();
  _viewport->ShowViewportContents(true);
  _viewport->ShowStatsOverlay(_mochiScene.GetPhysicsRateStats());
  ImGui::BeginDisabled(!CanSimulate());
  _mochiScene.ShowPlayToolbarOverViewport();
  ImGui::EndDisabled();
  ImGui::EndChild(); // Viewport_Child
}

std::vector<AssetEditor::WindowDeclaration> PrefabEditor::GetDefaultWindows() {
  using Dock = AssetEditor::DockRegion;
  return {
      // main windows
      {"Prefab Hierarchy", true, Dock::SidePanelTop, false},
      {"Prefab Details", true, Dock::SidePanelBottom, false},
      {"Details", true, Dock::SidePanelBottom, false},
      {"Nested Soft Actors", false, Dock::SidePanelBottom, false},
      {"Contact Filter", false, Dock::SidePanelBottom, false},
      {"Physics Settings", false, Dock::SidePanelBottom, false},
      MeasureWindowDeclaration(),
      // debug windows
      {"Render Scene Hierarchy", false, Dock::SidePanelTop, true},
      {"Render Scene Details", false, Dock::SidePanelBottom, true},
      {"Render Scene Stage", false, Dock::SidePanelTop, true}};
}

AssetSceneOverrides PrefabEditor::GetAssetSceneOverrides() const {
  auto const& scene = _prefabAsset->GetPrefab().scene;
  if (!scene.has_value()) {
    return {};
  }
  return {scene->gravity.has_value(), scene->solver.has_value()};
}

std::vector<AssetEditor::WindowDeclaration> PrefabEditor::GetAuxiliaryWindows() const {
  return GetDefaultWindows();
}

void PrefabEditor::ShowAuxiliaryWindows() {
  _constraintActorIndex = BuildConstraintActorIndex();
  // main windows
  if (bool& open = _studio->GetWindowVisible("Prefab Hierarchy")) {
    ShowPrefabHierarchyWindow(&open);
  }
  if (bool& open = _studio->GetWindowVisible("Prefab Details")) {
    ShowPrefabDetailsWindow(&open);
  }
  if (bool& open = _studio->GetWindowVisible("Details")) {
    ShowDetailsWindow(&open);
  }
  if (bool& open = _studio->GetWindowVisible("Nested Soft Actors")) {
    ShowNestedSoftActorsWindow(&open);
  }
  if (bool& open = _studio->GetWindowVisible("Contact Filter")) {
    ShowContactFilterWindow(&open);
  }
  if (bool& open = _studio->GetWindowVisible("Physics Settings")) {
    if (_mochiScene.ShowPhysicsSettingsWindow(
            "Physics Settings", &open, GetAssetSceneOverrides())) {
      _viewport->SetGroundPlaneHeight(_mochiScene.GetGroundPlaneHeight());
    }
  }
  ShowMeasureWindow();
  // debug windows
  if (bool& open = _studio->GetWindowVisible("Render Scene Hierarchy")) {
    _viewport->ShowSceneHierarchyWindow("Render Scene Hierarchy", &open);
  }
  if (bool& open = _studio->GetWindowVisible("Render Scene Details")) {
    _viewport->ShowSelectedObjectDetailsWindow("Render Scene Details", &open);
  }
  if (bool& open = _studio->GetWindowVisible("Render Scene Stage")) {
    auto* simNames = _mochiScene.IsSimulating() ? &_simSync.GetAppliedActorNames() : nullptr;
    _stage.ShowSceneStageWindow("Render Scene Stage", &open, simNames);
  }
}

void PrefabEditor::ShowMainMenuItems() {
  if (ImGui::BeginMenu("Prefab")) {
    _mochiScene.ShowExportSimulationPrefabMenuItem(_prefabAsset->GetName());
    ImGui::EndMenu();
  }
}

bool PrefabEditor::CanUndoRedo() const {
  return !_mochiScene.IsSimulating();
}

void PrefabEditor::ApplySceneViewSettings(mochi_renderer::SceneViewSettings const& viewSettings) {
  if (_viewport && _viewport->GetRenderScene()) {
    _viewport->GetRenderScene()->ApplyViewSettings(viewSettings);
  }
}

void PrefabEditor::OnAppSettingsChanged(AppSettings const& settings) {
  _mochiScene.UpdateSceneDefaults(settings.physics.scene);
  // The drag controller snapshots its tuning per session, so a live one has to be told.
  if (_dragController) {
    _dragController->SetSettings(settings.physicsDrag);
  }
}
//--------------------------------------------------------------------------------------------------
// Undo/Redo
//--------------------------------------------------------------------------------------------------

// Undo payload. The stashed scene settings ride along with the prefab: the "Scene Prefab" toggle
// moves data between the two, so restoring only the prefab would drop what the toggle put aside.
struct PrefabUndoSnapshot {
  mochi::prefab::ScenePrefab prefab;
  std::optional<mochi::prefab::SceneParams> stashedScene;

  MOCHI_STRUCT_BEGIN(superdex::studio::PrefabUndoSnapshot)
  MOCHI_FIELD(prefab)
  MOCHI_FIELD(stashedScene)
  MOCHI_STRUCT_END()
};

std::string PrefabEditor::TakeUndoSnapshot() const {
  PrefabUndoSnapshot const snapshot{
      _prefabAsset->GetPrefab(), _prefabAsset->GetStashedSceneParams()};
  return SReflect::ToJsonString(snapshot, false);
}

void PrefabEditor::RestoreUndoSnapshot(std::string const& json, int selectionIndex) {
  // Clear highlights before the scene objects are rebuilt below.
  _viewport->SetSelectedSceneObjects({});

  // Reset to defaults before deserializing — NoSerializeDefaults omits default-valued
  // fields from the JSON, so without a reset those fields would retain the current
  // (edited) values instead of reverting to defaults.
  PrefabUndoSnapshot snapshot;
  SReflect::FromJsonString(snapshot, json, SReflect::DeserializeFlags::Default);
  _prefabAsset->GetPrefab() = std::move(snapshot.prefab);
  _prefabAsset->GetStashedSceneParams() = std::move(snapshot.stashedScene);

  // sourceFilePath is not serialized (runtime-only), so restore it for prefab-relative path
  // resolution.
  _prefabAsset->GetPrefab().sourceFilePath =
      mochi::DynamicString{_prefabAsset->GetPath().ToString()};

  // Restore selection before restaging so RestagePrefab rebinds the viewport objects. The undo
  // selection channel is a single int, so only a primary rigid selection is round-tripped; other
  // selections reset after undo/redo (minor UX tradeoff).
  _selections.clear();
  _selectionAnchorRow = -1;
  if (selectionIndex >= 0) {
    _selections.push_back({Selection::Kind::Rigid, selectionIndex, -1});
  }

  _studio->GetAssetManager().ResyncReferencer(_prefabAsset);
  // Rebuild staged render objects (and rebind the restored selection).
  RestagePrefab();

  // Sync dirty state.
  _prefabAsset->SetDirty(!GetUndoStack().IsAtSavedState());
}

int PrefabEditor::GetUndoSelectionIndex() const {
  Selection const* const primary = PrimarySelection();
  return (primary && primary->kind == Selection::Kind::Rigid) ? primary->actorIndex : -1;
}

//------------------------------------------------------------------------------------------------
// Prefab Staging
//------------------------------------------------------------------------------------------------

void PrefabEditor::SetRepresentationMode(StageType stageType) {
  _stageType = stageType;
  if (_mochiScene.IsSimulating()) {
    _stage.SetRepresentationMode(stageType);
    SyncViewportSelection();
  } else {
    RestagePrefab();
  }
}

void PrefabEditor::RestagePrefab() {
  std::vector<Selection> const saved = _selections;
  auto& prefab = _prefabAsset->GetPrefab();
  // Refresh nested prefab data from memory (or disk) so nested edits — even unsaved ones from a
  // nested prefab's editor — are reflected here.
  if (!prefab.prefabs.empty()) {
    ResolveNestedPrefabsFromMemory(
        prefab, _studio->GetAssetManager(), _prefabAsset->GetAssetsRoot());
  }
  bool const rebuilt = _stage.StagePrefab(prefab, _prefabAsset->GetAssetsRoot(), _stageType);
  _stageStats = ComputeStageStats(
      _stage, _studio->GetAssetManager(), _studio->GetRendererToEditorSpaceConverter());
  if (rebuilt) {
    // StagePrefab destroyed the previous scene objects, which cleared the viewport's selection (and
    // via onSceneSelectionChanged, our _selections). The prefab arrays are unchanged, so restore
    // the saved selection and rebind it to the freshly staged objects.
    _selections = saved;
  }
  SyncViewportSelection();
  // Position the drop-shadow ground plane where the studio physics ground plane goes: the prefab's
  // lowest point (rest pose staged above; not called mid-sim) or the custom height.
  _mochiScene.SetLowestPointHeight(_viewport->UpdateGroundPlane());
  _viewport->SetGroundPlaneHeight(_mochiScene.GetGroundPlaneHeight());

  // The staged scene changed, so the asset's cached thumbnail is stale.
  _prefabAsset->MarkThumbnailDirty();
}

SceneObject*
PrefabEditor::StagedObjectForSource(StagedActorSource source, int actorIndex, int linkIndex) const {
  StagedActor const* const staged = StagedActorForSource(source, actorIndex, linkIndex);
  return staged ? staged->sceneObject : nullptr;
}

StagedActor const*
PrefabEditor::StagedActorForSource(StagedActorSource source, int actorIndex, int linkIndex) const {
  if (actorIndex < 0) {
    return nullptr;
  }
  for (auto const& staged : _stage.GetActors()) {
    if (staged.source == source && staged.sourceActorIndex == actorIndex &&
        (linkIndex < 0 || staged.sourceLinkIndex == linkIndex)) {
      return &staged;
    }
  }
  return nullptr;
}

//------------------------------------------------------------------------------------------------
// Mochi Scene
//------------------------------------------------------------------------------------------------

bool PrefabEditor::CanSimulate() const {
  return !_stage.IsEmpty();
}

void PrefabEditor::CreatePhysicsActors(mochi::Scene* scene) {
  auto* mochiContext = _studio->GetMochiContext();
  std::string const rootPath = _prefabAsset->GetAssetsRoot();

  // Nested soft actor shapes are baked with their pose and their links' rest poses, so reload them
  for (auto& actor : _prefabAsset->GetPrefab().actors.softSkinned) {
    for (auto& soft : actor.softParams) {
      soft.shape = {};
    }
  }
  mochi::ErrorLog e;
  mochi::prefab::EnsureFullyLoaded(_prefabAsset->GetPrefab(), rootPath, mochiContext, e);
  if (!e.IsOK()) {
    MOCHI_LOG_ERROR("Failed to load shapes for prefab physics");
    return;
  }

  // One invalid constraint would fail the whole prefab; simulate the rest without it.
  mochi::prefab::ScenePrefab prefab = _prefabAsset->GetPrefab();
  for (std::string const& reason : RemoveInvalidConstraints(prefab, BuildConstraintActorIndex())) {
    MOCHI_LOG_WARNING("Simulating without constraint %s", reason.c_str());
  }
  mochi::prefab::PrefabParams prefabParams;
  auto const result = mochi::prefab::AddToScene(prefab, scene, prefabParams, e);
  if (!e.IsOK()) {
    MOCHI_LOG_ERROR("Failed to add prefab to physics");
    return;
  }
  _simSync.Track(mochi::MakeConstSpan(result.actors));
}

void PrefabEditor::DestroyPhysicsActors(mochi::Scene* scene) {
  // Release the soft-actor surface queries while the actors are still alive (this callback runs
  // before the scene is destroyed).
  _simSync.Untrack(scene);
}

mochi::CallbackHandle PrefabEditor::RegisterPostStepCallback(mochi::AsyncScene* scene) {
  return scene->RegisterPostStepCallback(
      "PrefabEditor::ExtractActors",
      [this](mochi::StepInfo const& info) { _simSync.Produce(info.scene); });
}

void PrefabEditor::OnStopPhysics() {
  // Tear down the per-session force-drag controller (its callback is already gone with the scene).
  _dragController.reset();
  _simSync.Reset();
  _stage.ResetWorldTransforms(_studio->GetEditorToRendererSpaceConverter());
}

void PrefabEditor::SyncFromPhysics() {
  _simSync.Apply(_stage, _studio->GetEditorToRendererSpaceConverter());
}

//--------------------------------------------------------------------------------------------------
// Viewport
//--------------------------------------------------------------------------------------------------

PrefabEditor::Selection PrefabEditor::ToSelection(PrefabHierarchyItem const& item) {
  using Kind = PrefabHierarchyItem::Kind;
  switch (item.kind) {
    case Kind::Rigid:
      return {Selection::Kind::Rigid, item.actorIndex, -1};
    case Kind::Soft:
      return {Selection::Kind::Soft, item.actorIndex, -1};
    case Kind::Rod:
      return {Selection::Kind::Rod, item.actorIndex, -1};
    case Kind::Shell:
      return {Selection::Kind::Shell, item.actorIndex, -1};
    case Kind::ArticulatedActor:
      return {Selection::Kind::ArticulatedActor, item.actorIndex, -1};
    case Kind::ArticulatedLink:
      return {Selection::Kind::ArticulatedLink, item.actorIndex, item.linkIndex};
    case Kind::NestedPrefab:
      return {Selection::Kind::NestedPrefab, item.actorIndex, -1};
    case Kind::None:
      break;
  }
  return {};
}

PrefabEditor::Selection PrefabEditor::SelectionForObject(SceneObject* object) const {
  if (!object) {
    return {};
  }
  int const idx = _stage.GetSceneObjectIndex(object);
  if (idx < 0 || idx >= _stage.GetNumActors()) {
    return {};
  }
  auto const& staged = _stage.GetActors()[idx];
  switch (staged.source) {
    case StagedActorSource::Rigid:
      return {Selection::Kind::Rigid, staged.sourceActorIndex, -1};
    case StagedActorSource::Soft:
      return {Selection::Kind::Soft, staged.sourceActorIndex, -1};
    case StagedActorSource::Rod:
      return {Selection::Kind::Rod, staged.sourceActorIndex, -1};
    case StagedActorSource::Shell:
      return {Selection::Kind::Shell, staged.sourceActorIndex, -1};
    case StagedActorSource::Articulated:
      return {Selection::Kind::ArticulatedLink, staged.sourceActorIndex, staged.sourceLinkIndex};
    case StagedActorSource::NestedSoftActor:
      return {
          .kind = Selection::Kind::NestedSoftActor,
          .actorIndex = staged.sourceActorIndex,
          .linkIndex = staged.sourceLinkIndex,
          .softIndex = staged.sourceSoftIndex};
    case StagedActorSource::NestedPrefab:
      // Picking any actor inside a nested prefab selects that nested reference (so the gizmo
      // shows).
      if (staged.sourceActorIndex >= 0) {
        return {Selection::Kind::NestedPrefab, staged.sourceActorIndex, -1};
      }
      return {};
  }
  return {};
}

void PrefabEditor::OnSceneSelectionChanged(std::vector<SceneObject*> const& objects) {
  _selections.clear();
  _selectionAnchorRow = -1;
  for (SceneObject* object : objects) {
    Selection const sel = SelectionForObject(object);
    if (sel.kind == Selection::Kind::None) {
      continue;
    }
    // A nested prefab spans several scene objects; keep only one selection entry for it.
    bool const already =
        std::any_of(_selections.begin(), _selections.end(), [&](Selection const& s) {
          return s.kind == sel.kind && s.actorIndex == sel.actorIndex &&
              s.linkIndex == sel.linkIndex && s.softIndex == sel.softIndex;
        });
    if (!already) {
      _selections.push_back(sel);
    }
  }
  _focusActorsTab = !_selections.empty();
  // Expand-and-scroll to a link only when a single link was picked in the viewport.
  if (_selections.size() == 1 &&
      (_selections.back().kind == Selection::Kind::ArticulatedLink ||
       _selections.back().kind == Selection::Kind::NestedSoftActor)) {
    _hierarchy.RevealLink(_selections.back().actorIndex, _selections.back().linkIndex);
  }
  // A viewport pick highlights only the clicked object, but a nested prefab or articulated actor is
  // a single unit spanning several staged objects. Re-sync so the whole unit reads as selected.
  SyncViewportSelection();
}

PrefabEditor::Selection const* PrefabEditor::PrimarySelection() const {
  return _selections.empty() ? nullptr : &_selections.back();
}

bool PrefabEditor::IsRowSelected(Selection::Kind kind, int actorIndex) const {
  for (Selection const& sel : _selections) {
    // An articulated actor row is highlighted whether the actor itself or one of its links is
    // selected.
    bool const kindMatches = sel.kind == kind ||
        (kind == Selection::Kind::ArticulatedActor && sel.kind == Selection::Kind::ArticulatedLink);
    if (kindMatches && sel.actorIndex == actorIndex) {
      return true;
    }
  }
  return false;
}

void PrefabEditor::SyncViewportSelection() {
  std::vector<SceneObject*> objects;
  for (Selection const& sel : _selections) {
    switch (sel.kind) {
      case Selection::Kind::Rigid:
        if (auto* o = StagedObjectForSource(StagedActorSource::Rigid, sel.actorIndex)) {
          objects.push_back(o);
        }
        break;
      case Selection::Kind::Soft:
      case Selection::Kind::Rod:
      case Selection::Kind::Shell:
        if (auto* o = StagedObjectForSource(FindDeformableKind(sel.kind)->source, sel.actorIndex)) {
          objects.push_back(o);
        }
        break;
      case Selection::Kind::ArticulatedActor:
      case Selection::Kind::ArticulatedLink:
      case Selection::Kind::NestedPrefab:
        // An articulated actor (whether the actor itself or one of its links is selected) and a
        // nested prefab each span multiple staged objects; highlight all of them so the whole unit
        // reads as selected in the viewport.
        for (auto const& staged : _stage.GetActors()) {
          StagedActorSource const wanted = sel.kind == Selection::Kind::NestedPrefab
              ? StagedActorSource::NestedPrefab
              : StagedActorSource::Articulated;
          if (staged.source == wanted && staged.sourceActorIndex == sel.actorIndex &&
              staged.sceneObject) {
            objects.push_back(staged.sceneObject);
          }
        }
        break;
      case Selection::Kind::NestedSoftActor:
        if (int const staged = _stage.FindNestedSoftActor(sel.actorIndex, sel.softIndex);
            staged >= 0 && _stage.GetActors()[staged].sceneObject) {
          objects.push_back(_stage.GetActors()[staged].sceneObject);
        }
        break;
      case Selection::Kind::Constraint:
      case Selection::Kind::None:
        break;
    }
  }
  // Rebind without re-entering OnSceneSelectionChanged (which would rebuild _selections and drop
  // the multi-object mappings above).
  _viewport->SetSelectedSceneObjects(std::move(objects), /*invokeCallback=*/false);
}

void PrefabEditor::SetSingleSelection(Selection selection) {
  if (selection.kind == Selection::Kind::None) {
    _selections.clear();
  } else {
    _selections = {selection};
  }
  _selectionAnchorRow = -1;
  SyncViewportSelection();
}

void PrefabEditor::HandleTopLevelRowClick(int rowIndex, Selection const& sel) {
  ImGuiIO const& io = ImGui::GetIO();
  if (io.KeyCtrl) {
    // Toggle this row in/out of the selection.
    auto it = std::find_if(_selections.begin(), _selections.end(), [&](Selection const& s) {
      return s.kind == sel.kind && s.actorIndex == sel.actorIndex;
    });
    if (it != _selections.end()) {
      _selections.erase(it);
    } else {
      _selections.push_back(sel);
    }
    _selectionAnchorRow = rowIndex;
    SyncViewportSelection();
  } else if (
      io.KeyShift && _selectionAnchorRow >= 0 &&
      _selectionAnchorRow < static_cast<int>(_hierarchy.GetRows().size())) {
    // Select the contiguous range of top-level rows (in the current sorted order) from the anchor
    // to this row.
    int const lo = std::min(_selectionAnchorRow, rowIndex);
    int const hi = std::max(_selectionAnchorRow, rowIndex);
    _selections.clear();
    for (int r = lo; r <= hi && r < static_cast<int>(_hierarchy.GetRows().size()); ++r) {
      _selections.push_back(ToSelection(_hierarchy.GetRows()[r].item));
    }
    SyncViewportSelection();
  } else {
    // Plain click replaces the selection and sets the range anchor.
    _selections = {sel};
    _selectionAnchorRow = rowIndex;
    SyncViewportSelection();
  }
  FocusWindowIfOpen("Details");
}

std::optional<std::pair<mochi::TransformRT, mochi::Real3>> PrefabEditor::GetTransformGizmoTarget()
    const {
  auto const& prefab = _prefabAsset->GetPrefab();
  // Per-axis-scale target (rigid/deformable): authored transform + the actor's Real3 scale.
  auto perAxis = [](mochi::Quaternion const& rotation,
                    mochi::Real3 const& translation,
                    mochi::Real3 const& scale) {
    return std::make_pair(mochi::TransformRT(mochi::Normalize(rotation), translation), scale);
  };
  // Scalar-scale target (articulated/nested): authored transform + a uniform scale broadcast.
  auto scalar =
      [](mochi::Quaternion const& rotation, mochi::Real3 const& translation, mochi::real s) {
        return std::make_pair(
            mochi::TransformRT(mochi::Normalize(rotation), translation), mochi::Real3{s, s, s});
      };
  // The gizmo target (transform + scale) for a single selection.
  auto targetForSelection =
      [&](Selection const& sel) -> std::optional<std::pair<mochi::TransformRT, mochi::Real3>> {
    switch (sel.kind) {
      case Selection::Kind::Rigid: {
        auto const& rigid = prefab.actors.rigid;
        if (sel.actorIndex < 0 || sel.actorIndex >= static_cast<int>(rigid.size())) {
          return std::nullopt;
        }
        auto const& actor = rigid[sel.actorIndex];
        return perAxis(actor.rotation, actor.translation, actor.scale);
      }
      // Deformable actors expose their authored transform and per-axis scale (like rigid).
      case Selection::Kind::Soft:
      case Selection::Kind::Rod:
      case Selection::Kind::Shell:
        return VisitDeformableActors(
            prefab,
            sel.kind,
            [&](auto const& actors) -> std::optional<std::pair<mochi::TransformRT, mochi::Real3>> {
              if (sel.actorIndex < 0 || sel.actorIndex >= static_cast<int>(actors.size())) {
                return std::nullopt;
              }
              auto const& actor = actors[sel.actorIndex];
              return perAxis(actor.rotation, actor.translation, actor.scale);
            });
      // Articulated actors expose only their root transform for gizmo editing, whether the actor
      // itself or one of its links is selected. The actor's scale is scalar.
      case Selection::Kind::ArticulatedActor:
      case Selection::Kind::ArticulatedLink: {
        auto const* actor = ArticulatedActorAt(prefab.actors, sel.actorIndex);
        if (actor == nullptr) {
          return std::nullopt;
        }
        return scalar(actor->rotation, actor->translation, actor->scale);
      }
      // Nested prefab references expose their reference transform + uniform scale.
      case Selection::Kind::NestedPrefab: {
        auto const& prefabs = prefab.prefabs;
        if (sel.actorIndex < 0 || sel.actorIndex >= static_cast<int>(prefabs.size())) {
          return std::nullopt;
        }
        auto const& ref = prefabs[sel.actorIndex];
        return scalar(ref.rotation, ref.translation, ref.scale);
      }
      case Selection::Kind::NestedSoftActor:
      case Selection::Kind::Constraint:
      case Selection::Kind::None:
        return std::nullopt;
    }
    return std::nullopt;
  };

  if (_selections.empty()) {
    return std::nullopt;
  }
  // The pivot for both single- and multi-selection is the first selected item's transform; for a
  // multi-selection the delta path then applies the gizmo's incremental motion about that pivot to
  // every selected item.
  return targetForSelection(_selections.front());
}

// The actor scale is baked into the link/skin shapes at instantiation, so cached shape handles must
// be invalidated when the scale changes to force a re-bake on the next physics load.
static void InvalidateArticulatedActorShapes(mochi::prefab::ArticulatedActorPrefab& actor) {
  for (auto& link : actor.links) {
    link.shape = {};
  }
  if (actor.skin) {
    actor.skin->shape = {};
  }
}

void PrefabEditor::OnGizmoTransformDelta(
    mochi::TransformRT const& delta,
    mochi::Real3 const& scaleMul) {
  auto& prefab = _prefabAsset->GetPrefab();

  // The gizmo scales in the pivot's (first selected item's) local frame, so `scaleMul` is a
  // per-frame per-axis multiplier expressed in that frame. A group scale is applied by (a)
  // spreading each member's position about the pivot along those axes and (b) scaling each member's
  // own scale by that same stretch re-expressed in the member's local frame. With a single
  // selection the member is the pivot, so this reduces to a plain per-axis scale of that object (no
  // position change).
  auto const& pivotSel = _selections.front();
  mochi::Quaternion pivotRotation{0.0_r, 0.0_r, 0.0_r, 1.0_r};
  mochi::Real3 pivotPosition{0.0_r, 0.0_r, 0.0_r};
  switch (pivotSel.kind) {
    case Selection::Kind::Rigid:
      if (pivotSel.actorIndex >= 0 &&
          pivotSel.actorIndex < static_cast<int>(prefab.actors.rigid.size())) {
        auto const& actor = prefab.actors.rigid[pivotSel.actorIndex];
        pivotRotation = actor.rotation;
        pivotPosition = actor.translation;
      }
      break;
    case Selection::Kind::Soft:
    case Selection::Kind::Rod:
    case Selection::Kind::Shell:
      VisitDeformableActors(prefab, pivotSel.kind, [&](auto const& actors) {
        if (pivotSel.actorIndex >= 0 && pivotSel.actorIndex < static_cast<int>(actors.size())) {
          auto const& actor = actors[pivotSel.actorIndex];
          pivotRotation = actor.rotation;
          pivotPosition = actor.translation;
        }
      });
      break;
    case Selection::Kind::ArticulatedActor:
    case Selection::Kind::ArticulatedLink:
      if (auto const* actor = ArticulatedActorAt(prefab.actors, pivotSel.actorIndex)) {
        pivotRotation = actor->rotation;
        pivotPosition = actor->translation;
      }
      break;
    case Selection::Kind::NestedPrefab:
      if (pivotSel.actorIndex >= 0 &&
          pivotSel.actorIndex < static_cast<int>(prefab.prefabs.size())) {
        auto const& ref = prefab.prefabs[pivotSel.actorIndex];
        pivotRotation = ref.rotation;
        pivotPosition = ref.translation;
      }
      break;
    case Selection::Kind::NestedSoftActor:
    case Selection::Kind::Constraint:
    case Selection::Kind::None:
      break;
  }
  pivotRotation = mochi::Normalize(pivotRotation);
  mochi::Quaternion const worldToPivot = pivotRotation.GetConjugate();

  // Scalar multiplier for scalar-scale actors (articulated/nested): the axis the user actually
  // dragged (the component of scaleMul farthest from 1). Untouched axes stay at 1, so averaging
  // would dilute the drag.
  mochi::real scalarMul = 1.0_r;
  {
    mochi::real maxDev = 0.0_r;
    for (int i = 0; i < 3; ++i) {
      mochi::real const dev = mochi::Abs(scaleMul[i] - 1.0_r);
      if (dev > maxDev) {
        maxDev = dev;
        scalarMul = scaleMul[i];
      }
    }
  }

  // Move a member's position toward/away from the pivot along the pivot's local axes. Identity when
  // scaleMul is all ones (translate/rotate frames) or the member sits at the pivot (single-select).
  auto spreadPosition = [&](mochi::Real3& translation) {
    mochi::Real3 local = worldToPivot * (translation - pivotPosition);
    local = {local[0] * scaleMul[0], local[1] * scaleMul[1], local[2] * scaleMul[2]};
    translation = pivotPosition + pivotRotation * local;
  };

  // Apply the incremental rotation/translation delta about the pivot, then the group position
  // spread. For a single selection `delta` reconstructs the object's absolute transform and the
  // spread is a no-op.
  auto applyRT = [&](mochi::Quaternion& rotation, mochi::Real3& translation) {
    mochi::TransformRT const updated =
        delta * mochi::TransformRT(mochi::Normalize(rotation), translation);
    rotation = updated.GetRotation();
    translation = updated.GetTranslation();
    spreadPosition(translation);
  };
  // Per-axis scale of a Real3-scale actor. The pivot-frame per-axis stretch is re-expressed in the
  // member's local frame and its diagonal taken as the per-axis factor: exact when the member
  // shares the pivot's orientation, a shear-free approximation otherwise. Column k of the
  // member->pivot rotation is `pivotFromMember * e_k`, and the diagonal entry is a convex
  // combination of scaleMul (so it stays within [min, max] of the dragged factors).
  auto scaledReal3 = [&](mochi::Real3 const& scale, mochi::Quaternion const& rotation) {
    mochi::Quaternion const pivotFromMember = worldToPivot * mochi::Normalize(rotation);
    mochi::Real3 factor{1.0_r, 1.0_r, 1.0_r};
    for (int k = 0; k < 3; ++k) {
      mochi::Real3 axis{0.0_r, 0.0_r, 0.0_r};
      axis[k] = 1.0_r;
      mochi::Real3 const column = pivotFromMember * axis;
      factor[k] = scaleMul[0] * column[0] * column[0] + scaleMul[1] * column[1] * column[1] +
          scaleMul[2] * column[2] * column[2];
    }
    return mochi::Real3{scale[0] * factor[0], scale[1] * factor[1], scale[2] * factor[2]};
  };

  // Multiple links of the same articulated actor can be co-selected, but the gizmo delta applies to
  // the actor root, so each articulated actor must be transformed only once.
  std::unordered_set<int> transformedArticulated;
  for (Selection const& sel : _selections) {
    switch (sel.kind) {
      case Selection::Kind::Rigid: {
        auto& rigid = prefab.actors.rigid;
        if (sel.actorIndex < 0 || sel.actorIndex >= static_cast<int>(rigid.size())) {
          break;
        }
        auto& actor = rigid[sel.actorIndex];
        mochi::Quaternion const originalRotation = mochi::Normalize(actor.rotation);
        applyRT(actor.rotation, actor.translation);
        mochi::Real3 const newScale = scaledReal3(actor.scale, originalRotation);
        if (actor.scale != newScale) {
          actor.scale = newScale;
          actor.shape = {};
        }
        break;
      }
      case Selection::Kind::Soft:
      case Selection::Kind::Rod:
      case Selection::Kind::Shell:
        VisitDeformableActors(prefab, sel.kind, [&](auto& actors) {
          if (sel.actorIndex < 0 || sel.actorIndex >= static_cast<int>(actors.size())) {
            return;
          }
          auto& actor = actors[sel.actorIndex];
          mochi::Quaternion const originalRotation = mochi::Normalize(actor.rotation);
          applyRT(actor.rotation, actor.translation);
          mochi::Real3 const newScale = NeedsUniformScaleMagnitude(actor)
              ? actor.scale * scalarMul
              : scaledReal3(actor.scale, originalRotation);
          if (actor.scale != newScale) {
            actor.scale = newScale;
            actor.shape = {};
          }
        });
        break;
      case Selection::Kind::ArticulatedActor:
      case Selection::Kind::ArticulatedLink: {
        auto* const articulated = ArticulatedActorAt(prefab.actors, sel.actorIndex);
        if (articulated == nullptr || !transformedArticulated.insert(sel.actorIndex).second) {
          break;
        }
        auto& actor = *articulated;
        applyRT(actor.rotation, actor.translation);
        mochi::real const newScale = actor.scale * scalarMul;
        if (newScale != actor.scale) {
          actor.scale = newScale;
          InvalidateArticulatedActorShapes(actor);
        }
        break;
      }
      case Selection::Kind::NestedPrefab: {
        auto& prefabs = prefab.prefabs;
        if (sel.actorIndex < 0 || sel.actorIndex >= static_cast<int>(prefabs.size())) {
          break;
        }
        auto& ref = prefabs[sel.actorIndex];
        applyRT(ref.rotation, ref.translation);
        ref.scale *= scalarMul;
        break;
      }
      case Selection::Kind::NestedSoftActor:
      case Selection::Kind::Constraint:
      case Selection::Kind::None:
        break;
    }
  }
  RestagePrefab();
  _prefabAsset->SetDirty(true);
  GetUndoStack().MarkEdited();
}

//--------------------------------------------------------------------------------------------------
// Structural edits
//--------------------------------------------------------------------------------------------------

int PrefabEditor::AddArticulatedLink(
    mochi::prefab::ArticulatedActorPrefab& actor,
    mochi::Span<mochi::prefab::NestedSoftActorPrefab const> softs,
    int parentIdx,
    std::string_view baseName) {
  using namespace mochi;
  if (parentIdx < 0 || parentIdx >= static_cast<int>(actor.links.size())) {
    return -1;
  }
  std::string const name =
      MakeUniqueNestedSoftActorName(MakeConstSpan(actor.links), softs, baseName);
  // Append the new link/joint. The parent already exists at a lower index, so appending at the end
  // keeps parent-before-child topological order without reindexing existing links.
  mochi::prefab::ArticulatedLinkPrefab newLink;
  newLink.name = DynamicString(name);
  newLink.parentLink = parentIdx;
  mochi::prefab::ArticulatedJointPrefab newJoint;
  newJoint.type = ArticulatedJointType::Hard;
  newJoint.name = DynamicString(name + "_joint");
  actor.links.push_back(std::move(newLink));
  actor.joints.push_back(std::move(newJoint));
  return static_cast<int>(actor.links.size()) - 1;
}

std::vector<int> PrefabEditor::RemoveArticulatedLinkAndDescendants(
    mochi::prefab::ScenePrefab& prefab,
    int actorIndex,
    int linkIdx) {
  using namespace mochi;
  auto& actor = *ArticulatedActorAt(prefab.actors, actorIndex);
  int const numLinks = static_cast<int>(actor.links.size());
  // The root link (no parent) cannot be removed.
  if (linkIdx <= 0 || linkIdx >= numLinks ||
      actor.links[linkIdx].parentLink == superdex::robotics::kIndexNone) {
    return {};
  }
  // Mark linkIdx and all its descendants. A single forward pass suffices because appends preserve
  // topological order (a link's parent always has a smaller index).
  std::vector<bool> toRemove(numLinks, false);
  toRemove[linkIdx] = true;
  for (int i = linkIdx + 1; i < numLinks; ++i) {
    int const parent = actor.links[i].parentLink;
    if (parent >= 0 && parent < numLinks && toRemove[parent]) {
      toRemove[i] = true;
    }
  }
  // Rebuild the links/joints arrays with remapped parent indices (joint i connects link i).
  std::vector<int> indexMap(numLinks, superdex::robotics::kIndexNone);
  DynamicArray<mochi::prefab::ArticulatedLinkPrefab> newLinks;
  DynamicArray<mochi::prefab::ArticulatedJointPrefab> newJoints;
  std::vector<DynamicString> removedNames;
  for (int i = 0; i < numLinks; ++i) {
    if (toRemove[i]) {
      removedNames.push_back(actor.links[i].name);
      continue;
    }
    indexMap[i] = static_cast<int>(newLinks.size());
    mochi::prefab::ArticulatedLinkPrefab link = actor.links[i];
    if (link.parentLink != superdex::robotics::kIndexNone) {
      link.parentLink = indexMap[link.parentLink];
    }
    newLinks.push_back(std::move(link));
    if (i < static_cast<int>(actor.joints.size())) {
      newJoints.push_back(actor.joints[i]);
    }
  }
  actor.links = std::move(newLinks);
  actor.joints = std::move(newJoints);
  // cycles/jointVelocities encode DOF/joint indices this editor does not maintain; drop them
  // best-effort so the actor stays self-consistent after a structural edit (known limitation).
  actor.cycles.clear();
  actor.jointVelocities.reset();
  // A nested soft actor moving with a removed link is dropped, with its constraints, as in
  // superdex::robotics::RemoveLinkAndDescendants. So is one without a link, whose skinning bones
  // are link indices that no longer match the links.
  auto const softs = NestedSoftActorsAt(std::as_const(prefab.actors), actorIndex);
  for (int k = isize(softs) - 1; k >= 0; --k) {
    if (softs[k].link.empty() ||
        std::ranges::find(removedNames, softs[k].link) != removedNames.end()) {
      RemoveNestedSoftActor(prefab, actorIndex, k);
    }
  }
  MakeEmptySoftSkinnedActorsArticulated(prefab.actors);
  return indexMap;
}

int FindArticulatedLinkIndexByName(
    mochi::prefab::ArticulatedActorPrefab const& actor,
    mochi::DynamicString const& name) {
  for (int i = 0; i < static_cast<int>(actor.links.size()); ++i) {
    if (actor.links[i].name == name) {
      return i;
    }
  }
  return superdex::robotics::kIndexNone;
}

// Compute each link's rest (zero-pose) transform relative to the actor root. Requires the
// parent-before-child ordering the actor maintains. Mirrors mochi_shape.cpp:
//   rootFromLink[i] = rootFromLink[parent] * parentLinkFromJoint[i] * parentJointFromLink[i].
static mochi::DynamicArray<mochi::TransformRT> ComputeArticulatedRestRootTransforms(
    mochi::prefab::ArticulatedActorPrefab const& actor) {
  using namespace mochi;
  int const numLinks = static_cast<int>(actor.links.size());
  int const numJoints = static_cast<int>(actor.joints.size());
  DynamicArray<TransformRT> rootFrom(numLinks, TransformRT::Identity());
  for (int i = 0; i < numLinks; ++i) {
    auto const& link = actor.links[i];
    int const parent = link.parentLink;
    if (parent < 0 || parent >= numLinks) {
      continue; // Root link keeps identity.
    }
    TransformRT const parentLinkFromJoint =
        i < numJoints ? actor.joints[i].parentLinkFromJoint : TransformRT::Identity();
    rootFrom[i] = rootFrom[parent] * parentLinkFromJoint * link.parentJointFromLink;
  }
  return rootFrom;
}

// Reorder an articulated actor's links/joints into parent-before-child order (required by the
// articulated actor) via a stable DFS pre-order from the root, remapping parentLink indices.
// Sibling order is preserved, so the hierarchy view is unchanged. Assumes a single valid (acyclic)
// tree.
// Returns each link's (and joint's) new index, or an empty map when nothing moved.
static std::vector<int> ReorderArticulatedActorTopological(
    mochi::prefab::ArticulatedActorPrefab& actor) {
  using namespace mochi;
  int const numLinks = static_cast<int>(actor.links.size());
  if (numLinks <= 1) {
    return {};
  }
  DynamicArray<DynamicArray<int>> children(numLinks);
  int root = 0;
  for (int i = 0; i < numLinks; ++i) {
    int const p = actor.links[i].parentLink;
    if (p == superdex::robotics::kIndexNone) {
      root = i;
    } else if (p >= 0 && p < numLinks) {
      children[p].push_back(i);
    }
  }
  DynamicArray<int> newOrder;
  newOrder.reserve(numLinks);
  DynamicArray<int> stack;
  stack.push_back(root);
  while (!stack.empty()) {
    int const idx = stack.back();
    stack.pop_back();
    newOrder.push_back(idx);
    // Push children in reverse so they are visited in ascending (current) order, preserving
    // siblings.
    for (int c = static_cast<int>(children[idx].size()) - 1; c >= 0; --c) {
      stack.push_back(children[idx][c]);
    }
  }
  if (static_cast<int>(newOrder.size()) != numLinks) {
    return {}; // Disconnected/cyclic: leave untouched (caller guards against this).
  }
  DynamicArray<int> oldToNew(numLinks, 0);
  for (int newIdx = 0; newIdx < numLinks; ++newIdx) {
    oldToNew[newOrder[newIdx]] = newIdx;
  }
  int const numJoints = static_cast<int>(actor.joints.size());
  DynamicArray<mochi::prefab::ArticulatedLinkPrefab> newLinks;
  DynamicArray<mochi::prefab::ArticulatedJointPrefab> newJoints;
  newLinks.reserve(numLinks);
  newJoints.reserve(numJoints);
  for (int newIdx = 0; newIdx < numLinks; ++newIdx) {
    int const oldIdx = newOrder[newIdx];
    newLinks.push_back(actor.links[oldIdx]);
    if (oldIdx < numJoints) {
      newJoints.push_back(actor.joints[oldIdx]);
    }
  }
  for (auto& link : newLinks) {
    if (link.parentLink != superdex::robotics::kIndexNone) {
      link.parentLink = oldToNew[link.parentLink];
    }
  }
  actor.links = std::move(newLinks);
  actor.joints = std::move(newJoints);
  return {oldToNew.begin(), oldToNew.end()};
}

void PrefabEditor::ReparentArticulatedLink(
    int actorIndex,
    int linkIdx,
    int newParentIdx,
    bool preserveWorldTransform) {
  using namespace mochi;
  if (_mochiScene.IsSimulating()) {
    return;
  }
  auto* const articulated = ArticulatedActorAt(_prefabAsset->GetPrefab().actors, actorIndex);
  if (articulated == nullptr) {
    return;
  }
  auto& actor = *articulated;
  int const numLinks = static_cast<int>(actor.links.size());
  // The root link (parentLink == kIndexNone) has no parent and cannot be reparented.
  if (linkIdx <= 0 || linkIdx >= numLinks || newParentIdx < 0 || newParentIdx >= numLinks ||
      newParentIdx == linkIdx ||
      actor.links[linkIdx].parentLink == superdex::robotics::kIndexNone) {
    return;
  }
  // Reject reparenting to the link itself or any descendant (would create a cycle). The
  // parent-before-child invariant lets us find descendants in a single forward pass.
  std::vector<bool> isDescendant(numLinks, false);
  isDescendant[linkIdx] = true;
  for (int i = linkIdx + 1; i < numLinks; ++i) {
    int const p = actor.links[i].parentLink;
    if (p >= 0 && p < numLinks && isDescendant[p]) {
      isDescendant[i] = true;
    }
  }
  if (isDescendant[newParentIdx]) {
    return;
  }
  // The reorder below would rebind the skinning bones of a nested soft actor without a link, which
  // name links by index
  bool const reorders = newParentIdx > linkIdx;
  if (reorders &&
      std::ranges::any_of(
          NestedSoftActorsAt(std::as_const(_prefabAsset->GetPrefab().actors), actorIndex),
          [](auto const& soft) { return soft.link.empty(); })) {
    MOCHI_LOG_WARNING(
        "Cannot reparent '%s' under a later link: it would reorder the links a nested soft actor "
        "without a link is skinned to.",
        actor.links[linkIdx].name.c_str());
    return;
  }
  // Capture the link's name so the selection can be restored after any reindexing.
  DynamicString const savedName = actor.links[linkIdx].name;
  int const prevParent = actor.links[linkIdx].parentLink;
  if (preserveWorldTransform) {
    // Keep the link (and its subtree) at the same world placement. Prefab articulations have no
    // overridable pose, so the rest transform is the displayed transform. Holding the suffix (this
    // joint's parentJointFromLink and the whole subtree) fixed and swapping the parent gives:
    //   parentLinkFromJoint_new = Invert(rootFrom[newParent]) * rootFrom[oldParent] *
    //                             parentLinkFromJoint_old
    // rootFrom[newParent] is unchanged by the reparent (the new parent is not a descendant).
    DynamicArray<TransformRT> const rootFrom = ComputeArticulatedRestRootTransforms(actor);
    if (static_cast<int>(rootFrom.size()) == numLinks &&
        linkIdx < static_cast<int>(actor.joints.size())) {
      actor.joints[linkIdx].parentLinkFromJoint = Invert(rootFrom[newParentIdx]) *
          rootFrom[prevParent] * actor.joints[linkIdx].parentLinkFromJoint;
    }
  }
  actor.links[linkIdx].parentLink = newParentIdx;
  // The articulated actor requires parent-before-child ordering. Reparenting under a higher-index
  // link violates it, so re-establish topological order. Reindexing invalidates cycle/velocity data
  // that references joint/DOF indices, so drop it best-effort (as link removal does).
  if (reorders) {
    std::vector<int> const oldToNew = ReorderArticulatedActorTopological(actor);
    RemapJointConstraints(_prefabAsset->GetPrefab().constraints, std::string(actor.name), oldToNew);
    actor.cycles.clear();
    actor.jointVelocities.reset();
  }
  SetSingleSelection(
      {Selection::Kind::ArticulatedLink,
       actorIndex,
       FindArticulatedLinkIndexByName(actor, savedName)});
  RestagePrefab();
  _prefabAsset->SetDirty(true);
  GetUndoStack().PushNow();
}

//--------------------------------------------------------------------------------------------------
// ImGui
//--------------------------------------------------------------------------------------------------

void PrefabEditor::HighlightStagedObject(SceneObject* object) {
  if (object) {
    _viewport->HighlightSceneObject(object, {46.f / 255.f, 134.f / 255.f, 233.f / 255.f});
  }
}

void PrefabEditor::ShowHierarchyRowMenu(Selection const& item, HierarchyEdits& edits) {
  if (item.kind == Selection::Kind::ArticulatedLink) {
    if (ImGui::Selectable("Add Child Link")) {
      edits.addLinkActor = item.actorIndex;
      edits.addLinkParent = item.linkIndex;
    }
    if (ImGui::Selectable("Add Nested Soft Actor...")) {
      edits.addSoftTo = item;
    }
    auto const& link = ArticulatedActorAt(_prefabAsset->GetPrefab().actors, item.actorIndex)
                           ->links[item.linkIndex];
    ImGui::BeginDisabled(link.parentLink == superdex::robotics::kIndexNone);
    if (ImGui::Selectable("Delete Link")) {
      edits.delLinkActor = item.actorIndex;
      edits.delLinkIndex = item.linkIndex;
    }
    ImGui::EndDisabled();
  } else {
    // A row in a multi-selection acts on the whole selection.
    bool const wholeSelection = IsRowSelected(item.kind, item.actorIndex) && _selections.size() > 1;
    if (ImGui::Selectable("Copy")) {
      if (wholeSelection) {
        CopySelectionToClipboard();
      } else {
        CopyActorToClipboard(item.kind, item.actorIndex);
      }
    }
    if (ImGui::Selectable("Duplicate")) {
      if (wholeSelection) {
        edits.duplicateSelection = true;
      } else {
        edits.duplicateKind = item.kind;
        edits.duplicateIndex = item.actorIndex;
      }
    }
    if (ImGui::Selectable("Delete")) {
      if (wholeSelection) {
        edits.deleteSelection = true;
      } else if (item.kind == Selection::Kind::Rigid) {
        edits.rigidToDelete = item.actorIndex;
      } else if (FindDeformableKind(item.kind) != nullptr) {
        edits.deformableToDelete = item;
      } else if (item.kind == Selection::Kind::ArticulatedActor) {
        edits.articulatedActorToDelete = item.actorIndex;
      } else if (item.kind == Selection::Kind::NestedPrefab) {
        edits.nestedToDelete = item.actorIndex;
      }
    }
    if (item.kind == Selection::Kind::NestedPrefab) {
      return;
    }
  }
  ImGui::Separator();
  if (ImGui::BeginMenu("Add Constraint")) {
    ShowCreateConstraintMenuItems(item, edits);
    ImGui::EndMenu();
  }
}

std::vector<ConstraintRef> PrefabEditor::HierarchyConstraints(Selection const& item) const {
  if (!_studio->GetAppSettings().prefabEditor.showConstraintsUnderActors) {
    return {};
  }
  auto const& prefab = _prefabAsset->GetPrefab();
  if (item.kind == Selection::Kind::ArticulatedLink) {
    return FindJointConstraints(
        prefab.constraints,
        std::string_view(ArticulatedActorAt(prefab.actors, item.actorIndex)->name),
        item.linkIndex);
  }
  // A nested prefab lists the constraints naming an actor inside it.
  return FindActorConstraints(prefab.constraints, PrefabActorName(item.kind, item.actorIndex));
}

void PrefabEditor::ShowPrefabHierarchyWindow(bool* open) {
  auto& prefab = _prefabAsset->GetPrefab();

  ImGuiWindowFlags scenePrefabFlags =
      _prefabAsset->IsDirty() ? ImGuiWindowFlags_UnsavedDocument : ImGuiWindowFlags_None;
  ImGui::Begin("Prefab Hierarchy", open, scenePrefabFlags);

  // Top-level prefab entry (like the Bot Editor's bot-name row): it only raises the Prefab Details
  // window. It is not a selection, so the actor selection is deliberately left untouched.
  // Leave room on the row for the settings cog.
  float const nameWidth = ImGui::GetContentRegionAvail().x - ImGui::GetTextLineHeight() -
      ImGui::GetStyle().ItemSpacing.x;
  ImGui::PushFont(_studio->GetFont("Roboto Bold Large"));
  ImGui::SetNextItemAllowOverlap();
  if (ImGui::Selectable(_prefabAsset->GetName().c_str(), false, 0, ImVec2(nameWidth, 0.0f))) {
    FocusWindowIfOpen("Prefab Details");
  }
  ImGui::PopFont();
  ShowHierarchySettingsCog();

  // Structural edits are deferred until after the table is rendered (mutating the prefab arrays
  // mid-iteration would invalidate indices).
  HierarchyEdits edits;

  // Structural edits (create/delete/duplicate/paste) mutate the prefab and restage, which conflicts
  // with the running simulation, so the right-click context menus are suppressed while simulating
  // (the keyboard shortcuts in OnHandleInputs and the gizmo ctrl-drag are already gated the same
  // way). Left-click selection still works so actors can be inspected during playback.
  bool const simulating = _mochiScene.IsSimulating();
  _hoveredConstraint.reset();

  if (!ImGui::BeginTabBar("PrefabHierarchyTabs")) {
    ImGui::End();
    return;
  }
  // A viewport pick brings the actor list back so the picked actor can be seen.
  ImGuiTabItemFlags const actorsTabFlags =
      _focusActorsTab ? ImGuiTabItemFlags_SetSelected : ImGuiTabItemFlags_None;
  _focusActorsTab = false;
  if (ImGui::BeginTabItem("Actors", nullptr, actorsTabFlags)) {
    ShowHierarchyToolbar(simulating, edits, /*withActorButton=*/true);
    ImGui::Separator();

    PrefabHierarchy::Callbacks callbacks;
    callbacks.isSelected = [this](PrefabHierarchyItem const& item) {
      if (item.kind == PrefabHierarchyItem::Kind::ArticulatedLink) {
        Selection const* const primary = PrimarySelection();
        return primary != nullptr && primary->kind == Selection::Kind::ArticulatedLink &&
            primary->actorIndex == item.actorIndex && primary->linkIndex == item.linkIndex;
      }
      Selection const selection = ToSelection(item);
      return IsRowSelected(selection.kind, selection.actorIndex);
    };
    callbacks.onClick = [this](int rowIndex, PrefabHierarchyItem const& item) {
      Selection const selection = ToSelection(item);
      if (selection.kind == Selection::Kind::ArticulatedLink) {
        // Articulated links are single-select only (they clear any multi-selection).
        SetSingleSelection(selection);
        FocusWindowIfOpen("Details");
      } else {
        HandleTopLevelRowClick(rowIndex, selection);
      }
    };
    // The constraints naming an actor, or on a link's joint, are listed under its row.
    // A link lists the nested soft actors it moves (see NestedSoftActorLink), then the constraints
    // on its joint.
    auto const nestedSoftActorsOf = [this, &prefab](PrefabHierarchyItem const& item) {
      std::vector<int> softs;
      if (item.kind == PrefabHierarchyItem::Kind::ArticulatedLink) {
        auto const& actor = *ArticulatedActorAt(prefab.actors, item.actorIndex);
        auto const nestedSoftActors =
            NestedSoftActorsAt(std::as_const(prefab.actors), item.actorIndex);
        for (int k = 0; k < isize(nestedSoftActors); ++k) {
          auto const& soft = nestedSoftActors[k];
          auto const* const model = soft.link.empty() && !soft.shapeFile.empty()
              ? _studio->GetAssetManager().LoadMochiModelAsset(mochi::Path(soft.shapeFile))
              : nullptr;
          std::string const link = NestedSoftActorLink(
              soft, model ? &model->GetModelData() : nullptr, {}, [&](int bone) {
                return bone >= 0 && bone < isize(actor.links) ? std::string(actor.links[bone].name)
                                                              : std::string();
              });
          if (link == std::string_view(actor.links[item.linkIndex].name)) {
            softs.push_back(k);
          }
        }
      }
      return softs;
    };
    callbacks.hasChildRows = [this, nestedSoftActorsOf](PrefabHierarchyItem const& item) {
      return !nestedSoftActorsOf(item).empty() || !HierarchyConstraints(ToSelection(item)).empty();
    };
    callbacks.showChildRows = [this, &prefab, simulating, &edits, nestedSoftActorsOf](
                                  PrefabHierarchyItem const& item) {
      Selection const selection = ToSelection(item);
      for (int const k : nestedSoftActorsOf(item)) {
        Selection soft = selection;
        soft.kind = Selection::Kind::NestedSoftActor;
        soft.softIndex = k;
        ShowNestedSoftActorRow(soft, simulating, edits);
      }
      for (ConstraintRef const& ref : HierarchyConstraints(selection)) {
        if (selection.kind == Selection::Kind::ArticulatedLink) {
          ShowConstraintRow(ref, ConstraintTypeLabel(ref.type), "Constraint", simulating, edits);
        } else {
          std::string const name = std::string(ConstraintTypeLabel(ref.type)) + " (" +
              DescribeConstraint(prefab, ref) + ")";
          ShowConstraintRow(ref, name.c_str(), "Constraint", simulating, edits);
        }
      }
    };
    if (!simulating) {
      callbacks.rowMenu = [this, &edits](PrefabHierarchyItem const& item) {
        ShowHierarchyRowMenu(ToSelection(item), edits);
      };
      callbacks.emptySpaceMenu = [this, &edits] {
        ShowCreateActorMenuItems(edits);
        if (ImGui::BeginMenu("Create Constraint")) {
          Selection const* const primary = PrimarySelection();
          ShowCreateConstraintMenuItems(primary ? *primary : Selection{}, edits);
          ImGui::EndMenu();
        }
        ImGui::Separator();
        if (ImGui::Selectable("Paste")) {
          edits.pasteRequested = true;
        }
      };
    }
    _hierarchy.Show(prefab, _stage, *_viewport, callbacks);
    ImGui::EndTabItem();
  }
  if (ImGui::BeginTabItem("Constraints")) {
    ShowHierarchyToolbar(simulating, edits, /*withActorButton=*/false);
    ImGui::Separator();
    ImGui::BeginChild("PrefabConstraintsChild");
    ShowConstraintsTable(simulating, edits);
    ImGui::EndChild();
    ImGui::EndTabItem();
  }
  ImGui::EndTabBar();
  ShowAddNestedSoftActorPopup(edits);
  ImGui::End();

  // Common epilogue for the deferred structural edits below: clear selection, restage, mark dirty
  // and push undo. Each branch performs its array erase, then calls this (which also clears any
  // viewport selection pointing at the now-destroyed objects).
  auto applyDeferredEdit = [this]() {
    _viewport->SetSelectedSceneObjects({});
    _selections.clear();
    _selectionAnchorRow = -1;
    _studio->GetAssetManager().ResyncReferencer(_prefabAsset);
    RestagePrefab();
    _prefabAsset->SetDirty(true);
    GetUndoStack().PushNow();
  };

  // Apply deferred structural edits (at most one per frame is reachable).
  // Constraints and contacts on a deleted actor would no longer load, so they go with it.
  if (ApplyConstraintEdits(edits) || ApplyNestedSoftActorEdits(edits)) {
    // Applied a constraint or nested soft actor edit (at most one edit per frame is reachable).
  } else if (
      edits.rigidToDelete >= 0 &&
      edits.rigidToDelete < static_cast<int>(prefab.actors.rigid.size())) {
    std::string_view const name(prefab.actors.rigid[edits.rigidToDelete].name);
    RemoveConstraintsReferencingActor(prefab.constraints, name);
    RemoveContactsReferencingActor(prefab, name);
    prefab.actors.rigid.erase(prefab.actors.rigid.begin() + edits.rigidToDelete);
    applyDeferredEdit();
  } else if (VisitDeformableActors(prefab, edits.deformableToDelete.kind, [&](auto& actors) {
               int const index = edits.deformableToDelete.actorIndex;
               if (index < 0 || index >= static_cast<int>(actors.size())) {
                 return false;
               }
               std::string_view const name(actors[index].name);
               RemoveConstraintsReferencingActor(prefab.constraints, name);
               RemoveContactsReferencingActor(prefab, name);
               actors.erase(actors.begin() + index);
               return true;
             })) {
    applyDeferredEdit();
  } else if (ArticulatedActorAt(prefab.actors, edits.articulatedActorToDelete) != nullptr) {
    RemoveArticulatedActor(prefab, edits.articulatedActorToDelete);
    applyDeferredEdit();
  } else if (auto* actor = ArticulatedActorAt(prefab.actors, edits.addLinkActor)) {
    int const newLink = AddArticulatedLink(
        *actor,
        NestedSoftActorsAt(std::as_const(prefab.actors), edits.addLinkActor),
        edits.addLinkParent,
        "new_link");
    if (newLink >= 0) {
      // Select the newly-created link (rather than clearing selection), so this branch does not use
      // the shared epilogue.
      _selections = {{Selection::Kind::ArticulatedLink, edits.addLinkActor, newLink}};
      _selectionAnchorRow = -1;
      RestagePrefab();
      _prefabAsset->SetDirty(true);
      GetUndoStack().PushNow();
    }
  } else if (auto const* owner = ArticulatedActorAt(prefab.actors, edits.delLinkActor)) {
    std::string const name(owner->name);
    RemapJointConstraints(
        prefab.constraints,
        name,
        RemoveArticulatedLinkAndDescendants(prefab, edits.delLinkActor, edits.delLinkIndex));
    applyDeferredEdit();
  } else if (edits.createRigid) {
    CreateRigidActor();
  } else if (edits.createDeformable != Selection::Kind::None) {
    CreateDeformableActor(edits.createDeformable);
  } else if (edits.createArticulated) {
    CreateArticulatedActor();
  } else if (edits.createNested) {
    CreateNestedPrefab();
  } else if (
      edits.nestedToDelete >= 0 && edits.nestedToDelete < static_cast<int>(prefab.prefabs.size())) {
    std::string_view const name(prefab.prefabs[edits.nestedToDelete].name);
    RemoveConstraintsReferencingActor(prefab.constraints, name);
    RemoveContactsReferencingActor(prefab, name);
    prefab.prefabs.erase(prefab.prefabs.begin() + edits.nestedToDelete);
    applyDeferredEdit();
  } else if (edits.duplicateSelection) {
    DuplicateSelection();
  } else if (edits.deleteSelection) {
    DeleteSelection();
  } else if (edits.duplicateKind != Selection::Kind::None) {
    DuplicateActor(edits.duplicateKind, edits.duplicateIndex);
  } else if (edits.pasteRequested) {
    PasteFromClipboard();
  }
}

std::vector<std::string> PrefabEditor::CollectTopLevelNames() const {
  auto const& prefab = _prefabAsset->GetPrefab();
  std::vector<std::string> names;
  names.reserve(
      prefab.actors.rigid.size() + prefab.actors.soft.size() + prefab.actors.rod.size() +
      prefab.actors.shell.size() + prefab.actors.articulated.size() + prefab.prefabs.size());
  for (int i = 0; i < static_cast<int>(prefab.actors.rigid.size()); ++i) {
    names.push_back(FallbackName(kRigidPrefix, prefab.actors.rigid[i].name, i));
  }
  for (DeformableKind const& deformable : kDeformableKinds) {
    VisitDeformableActors(prefab, deformable.kind, [&](auto const& actors) {
      for (int i = 0; i < static_cast<int>(actors.size()); ++i) {
        names.push_back(FallbackName(deformable.fallbackPrefix, actors[i].name, i));
      }
    });
  }
  for (int i = 0; i < NumArticulatedActors(prefab.actors); ++i) {
    names.push_back(
        FallbackName(kArticulatedPrefix, ArticulatedActorAt(prefab.actors, i)->name, i));
  }
  for (int i = 0; i < static_cast<int>(prefab.prefabs.size()); ++i) {
    names.push_back(FallbackName(kNestedPrefix, prefab.prefabs[i].name, i));
  }
  return names;
}

std::string PrefabEditor::MakeUniquePrefabActorName(std::string_view base) const {
  auto const resolved = CollectTopLevelNames();
  std::set<std::string> existing(resolved.begin(), resolved.end());
  // Strip any trailing digits so the numbering continues from the stem (e.g. duplicating "actor1"
  // yields "actor2", not "actor11"). A purely numeric base keeps its digits as the stem.
  std::string stem(base);
  while (!stem.empty() && std::isdigit(static_cast<unsigned char>(stem.back()))) {
    stem.pop_back();
  }
  if (stem.empty()) {
    stem = std::string(base);
  }
  for (int i = 1;; ++i) {
    std::string candidate = stem + std::to_string(i);
    if (existing.count(candidate) == 0) {
      return candidate;
    }
  }
}

void PrefabEditor::CreateRigidActor() {
  auto& prefab = _prefabAsset->GetPrefab();
  mochi::prefab::RigidActorPrefab actor;
  actor.name = mochi::DynamicString{MakeUniquePrefabActorName("Rigid")};
  prefab.actors.rigid.push_back(std::move(actor));
  _selections = {{Selection::Kind::Rigid, static_cast<int>(prefab.actors.rigid.size()) - 1, -1}};
  _selectionAnchorRow = -1;
  RestagePrefab();
  _prefabAsset->SetDirty(true);
  GetUndoStack().PushNow();
}

void PrefabEditor::CreateDeformableActor(Selection::Kind kind) {
  auto& prefab = _prefabAsset->GetPrefab();
  mochi::DynamicString const name{MakeUniquePrefabActorName(FindDeformableKind(kind)->label)};
  int const index = VisitDeformableActors(prefab, kind, [&](auto& actors) {
    actors.emplace_back();
    actors.back().name = name;
    return static_cast<int>(actors.size()) - 1;
  });
  _selections = {{kind, index, -1}};
  _selectionAnchorRow = -1;
  RestagePrefab();
  _prefabAsset->SetDirty(true);
  GetUndoStack().PushNow();
}

void PrefabEditor::CreateArticulatedActor() {
  auto& prefab = _prefabAsset->GetPrefab();
  mochi::prefab::ArticulatedActorPrefab actor;
  actor.name = mochi::DynamicString{MakeUniquePrefabActorName("Articulated")};
  // Seed a fixed root link + joint so the actor is a valid minimal articulation.
  mochi::prefab::ArticulatedLinkPrefab root;
  root.name = mochi::DynamicString{"root"};
  root.parentLink = superdex::robotics::kIndexNone;
  mochi::prefab::ArticulatedJointPrefab rootJoint;
  rootJoint.type = mochi::ArticulatedJointType::Hard;
  rootJoint.name = mochi::DynamicString{"root_joint"};
  actor.links.push_back(std::move(root));
  actor.joints.push_back(std::move(rootJoint));
  prefab.actors.articulated.push_back(std::move(actor));
  _selections = {
      {Selection::Kind::ArticulatedActor,
       static_cast<int>(prefab.actors.articulated.size()) - 1,
       -1}};
  _selectionAnchorRow = -1;
  RestagePrefab();
  _prefabAsset->SetDirty(true);
  GetUndoStack().PushNow();
}

void PrefabEditor::CreateNestedPrefab() {
  auto& prefab = _prefabAsset->GetPrefab();
  mochi::prefab::PrefabReference nested;
  nested.name = mochi::DynamicString{MakeUniquePrefabActorName("Nested")};
  prefab.prefabs.push_back(std::move(nested));
  _selections = {{Selection::Kind::NestedPrefab, static_cast<int>(prefab.prefabs.size()) - 1, -1}};
  _selectionAnchorRow = -1;
  RestagePrefab();
  _prefabAsset->SetDirty(true);
  GetUndoStack().PushNow();
}

// Tagged text envelope for a single actor on the system clipboard: "<prefix><kind>\n<json>". The
// text is plain reflected JSON so it round-trips across editor instances and external text editors.
static constexpr std::string_view kClipboardPrefix = "MochiPrefabActor:";
// Separator joining multiple actor blocks in a group copy. Chosen so it cannot appear inside the
// reflected JSON payloads, letting PasteFromClipboard split a multi-actor clipboard back into
// individual blocks.
static constexpr std::string_view kClipboardSeparator = "\n@@MOCHI_PREFAB_ACTOR@@\n";

// Moves the selections of the articulated actors at and after @p added, a new articulated actor,
// up past it (see NumArticulatedActors).
void PrefabEditor::ShiftArticulatedActorSelections(
    std::vector<Selection>& selections,
    Selection const& added) {
  if (added.kind != Selection::Kind::ArticulatedActor) {
    return;
  }
  for (Selection& sel : selections) {
    if (sel.kind == Selection::Kind::ArticulatedActor && sel.actorIndex >= added.actorIndex) {
      ++sel.actorIndex;
    }
  }
}

std::string PrefabEditor::BuildActorClipboardBlock(Selection::Kind kind, int actorIndex) const {
  auto const& prefab = _prefabAsset->GetPrefab();
  char const* tag = nullptr;
  std::string json;
  switch (kind) {
    case Selection::Kind::Rigid:
      if (actorIndex >= 0 && actorIndex < static_cast<int>(prefab.actors.rigid.size())) {
        tag = "rigid";
        json = SReflect::ToJsonString(prefab.actors.rigid[actorIndex], true);
      }
      break;
    case Selection::Kind::Soft:
    case Selection::Kind::Rod:
    case Selection::Kind::Shell:
      VisitDeformableActors(prefab, kind, [&](auto const& actors) {
        if (actorIndex >= 0 && actorIndex < static_cast<int>(actors.size())) {
          tag = FindDeformableKind(kind)->clipboardTag;
          json = SReflect::ToJsonString(actors[actorIndex], true);
        }
      });
      break;
    case Selection::Kind::ArticulatedActor:
    case Selection::Kind::ArticulatedLink:
      if (int const skinned = actorIndex - static_cast<int>(prefab.actors.articulated.size());
          skinned >= 0 && skinned < static_cast<int>(prefab.actors.softSkinned.size())) {
        tag = "softSkinned";
        json = SReflect::ToJsonString(prefab.actors.softSkinned[skinned], true);
      } else if (auto const* actor = ArticulatedActorAt(prefab.actors, actorIndex)) {
        tag = "articulated";
        json = SReflect::ToJsonString(*actor, true);
      }
      break;
    case Selection::Kind::NestedPrefab:
      if (actorIndex >= 0 && actorIndex < static_cast<int>(prefab.prefabs.size())) {
        tag = "nested";
        json = SReflect::ToJsonString(prefab.prefabs[actorIndex], true);
      }
      break;
    case Selection::Kind::NestedSoftActor:
    case Selection::Kind::Constraint:
    case Selection::Kind::None:
      break;
  }
  if (!tag) {
    return {};
  }
  return std::string(kClipboardPrefix) + tag + "\n" + json;
}

void PrefabEditor::CopyActorToClipboard(Selection::Kind kind, int actorIndex) const {
  std::string const block = BuildActorClipboardBlock(kind, actorIndex);
  if (block.empty()) {
    return;
  }
  ImGui::SetClipboardText(block.c_str());
}

void PrefabEditor::CopySelectionToClipboard() const {
  std::string clip;
  for (Selection const& sel : _selections) {
    std::string const block = BuildActorClipboardBlock(sel.kind, sel.actorIndex);
    if (block.empty()) {
      continue;
    }
    if (!clip.empty()) {
      clip += kClipboardSeparator;
    }
    clip += block;
  }
  if (!clip.empty()) {
    ImGui::SetClipboardText(clip.c_str());
  }
}

std::optional<PrefabEditor::Selection> PrefabEditor::DuplicateActorNoCommit(
    Selection::Kind kind,
    int actorIndex) {
  auto& prefab = _prefabAsset->GetPrefab();
  switch (kind) {
    case Selection::Kind::Rigid: {
      auto& rigid = prefab.actors.rigid;
      if (actorIndex < 0 || actorIndex >= static_cast<int>(rigid.size())) {
        return std::nullopt;
      }
      mochi::prefab::RigidActorPrefab copy = rigid[actorIndex];
      copy.name = mochi::DynamicString{
          MakeUniquePrefabActorName(copy.name.empty() ? "Rigid" : std::string(copy.name))};
      rigid.push_back(std::move(copy));
      return Selection{Selection::Kind::Rigid, static_cast<int>(rigid.size()) - 1, -1};
    }
    case Selection::Kind::Soft:
    case Selection::Kind::Rod:
    case Selection::Kind::Shell:
      return VisitDeformableActors(prefab, kind, [&](auto& actors) -> std::optional<Selection> {
        if (actorIndex < 0 || actorIndex >= static_cast<int>(actors.size())) {
          return std::nullopt;
        }
        auto copy = actors[actorIndex];
        copy.name = mochi::DynamicString{MakeUniquePrefabActorName(
            copy.name.empty() ? FindDeformableKind(kind)->label : std::string(copy.name))};
        actors.push_back(std::move(copy));
        return Selection{kind, static_cast<int>(actors.size()) - 1, -1};
      });
    case Selection::Kind::ArticulatedActor:
    case Selection::Kind::ArticulatedLink: {
      auto const* actor = ArticulatedActorAt(prefab.actors, actorIndex);
      if (actor == nullptr) {
        return std::nullopt;
      }
      std::string const name =
          MakeUniquePrefabActorName(actor->name.empty() ? "Articulated" : std::string(actor->name));
      // The joint springs and limits belong with the joints, so the copy keeps them.
      CopyJointConstraints(prefab.constraints, std::string(actor->name), name);
      int const skinned = actorIndex - static_cast<int>(prefab.actors.articulated.size());
      if (skinned < 0) {
        mochi::prefab::ArticulatedActorPrefab copy = *actor;
        copy.name = mochi::DynamicString{name};
        prefab.actors.articulated.push_back(std::move(copy));
        return Selection{
            Selection::Kind::ArticulatedActor,
            static_cast<int>(prefab.actors.articulated.size()) - 1,
            -1};
      }
      mochi::prefab::SoftSkinnedActorPrefab copy = prefab.actors.softSkinned[skinned];
      copy.skeletonParams.name = mochi::DynamicString{name};
      prefab.actors.softSkinned.push_back(std::move(copy));
      return Selection{
          Selection::Kind::ArticulatedActor, NumArticulatedActors(prefab.actors) - 1, -1};
    }
    case Selection::Kind::NestedPrefab: {
      auto& prefabs = prefab.prefabs;
      if (actorIndex < 0 || actorIndex >= static_cast<int>(prefabs.size())) {
        return std::nullopt;
      }
      mochi::prefab::PrefabReference copy = prefabs[actorIndex];
      copy.name = mochi::DynamicString{
          MakeUniquePrefabActorName(copy.name.empty() ? "Nested" : std::string(copy.name))};
      prefabs.push_back(std::move(copy));
      _studio->GetAssetManager().ResyncReferencer(_prefabAsset);
      return Selection{Selection::Kind::NestedPrefab, static_cast<int>(prefabs.size()) - 1, -1};
    }
    case Selection::Kind::NestedSoftActor:
    case Selection::Kind::Constraint:
    case Selection::Kind::None:
      return std::nullopt;
  }
  return std::nullopt;
}

void PrefabEditor::DuplicateActor(Selection::Kind kind, int actorIndex) {
  auto const newSelection = DuplicateActorNoCommit(kind, actorIndex);
  if (!newSelection) {
    return;
  }
  _selections = {*newSelection};
  _selectionAnchorRow = -1;
  RestagePrefab();
  _prefabAsset->SetDirty(true);
  GetUndoStack().PushNow();
}

void PrefabEditor::DuplicateSelection(bool commitUndo) {
  if (_selections.size() == 1 && _selections.back().kind == Selection::Kind::Constraint) {
    DuplicateConstraintAndSelect(_selections.back().constraint);
    return;
  }
  // Duplicating appends to the end of each array, so earlier indices stay valid as we iterate
  // _selections (DuplicateActorNoCommit only appends to the prefab arrays; _selections is
  // reassigned only after the loop). A copy of an articulated actor moves the soft-skinned actors
  // after it (see NumArticulatedActors), so they are duplicated last to first, and the copies are
  // moved with them. Multiple links of one articulated actor map to the same actor, so duplicate
  // each (kind, actor) at most once.
  std::set<std::pair<Selection::Kind, int>> duplicated;
  std::vector<Selection> sources = _selections;
  std::ranges::sort(sources, std::greater<>(), &Selection::actorIndex);
  std::vector<Selection> copies;
  for (Selection const& sel : sources) {
    Selection::Kind const key =
        sel.kind == Selection::Kind::ArticulatedLink ? Selection::Kind::ArticulatedActor : sel.kind;
    if (!duplicated.insert({key, sel.actorIndex}).second) {
      continue;
    }
    if (auto const copy = DuplicateActorNoCommit(sel.kind, sel.actorIndex)) {
      ShiftArticulatedActorSelections(copies, *copy);
      copies.push_back(*copy);
    }
  }
  if (copies.empty()) {
    return;
  }
  _selections = std::move(copies);
  _selectionAnchorRow = -1;
  RestagePrefab();
  _prefabAsset->SetDirty(true);
  if (commitUndo) {
    GetUndoStack().PushNow();
  } else {
    GetUndoStack().MarkEdited();
  }
}

bool PrefabEditor::DeleteSelection() {
  if (_selections.empty()) {
    return false;
  }
  auto& prefab = _prefabAsset->GetPrefab();

  if (_selections.size() == 1 && _selections.back().kind == Selection::Kind::Constraint) {
    return DeleteConstraint(_selections.back().constraint);
  }

  // Single articulated-link selection: delete just that link (and its descendants), or the whole
  // articulation when the root link is selected. Mirrors the per-link delete in the hierarchy.
  if (_selections.size() == 1 && _selections.back().kind == Selection::Kind::ArticulatedLink) {
    Selection const sel = _selections.back();
    bool deleted = false;
    if (auto const* actor = ArticulatedActorAt(prefab.actors, sel.actorIndex)) {
      std::string const name(actor->name);
      if (sel.linkIndex > 0 && sel.linkIndex < static_cast<int>(actor->links.size()) &&
          actor->links[sel.linkIndex].parentLink != superdex::robotics::kIndexNone) {
        RemapJointConstraints(
            prefab.constraints,
            name,
            RemoveArticulatedLinkAndDescendants(prefab, sel.actorIndex, sel.linkIndex));
        deleted = true;
      } else if (sel.linkIndex >= 0 && sel.linkIndex < static_cast<int>(actor->links.size())) {
        RemoveArticulatedActor(prefab, sel.actorIndex);
        deleted = true;
      }
    }
    if (!deleted) {
      return false;
    }
    _viewport->SetSelectedSceneObjects({});
    _selections.clear();
    _selectionAnchorRow = -1;
    _studio->GetAssetManager().ResyncReferencer(_prefabAsset);
    RestagePrefab();
    _prefabAsset->SetDirty(true);
    GetUndoStack().PushNow();
    return true;
  }

  // Otherwise delete every selected top-level actor. Gather per-array indices and erase in
  // descending order so earlier erases don't invalidate later indices.
  std::vector<int> rigidIdx, articulatedIdx, nestedIdx;
  std::map<Selection::Kind, std::vector<int>> deformableIdx;
  std::vector<std::pair<int, int>> nestedSoftActorIdx; // (actor, nested soft actor)
  for (Selection const& sel : _selections) {
    switch (sel.kind) {
      case Selection::Kind::Rigid:
        rigidIdx.push_back(sel.actorIndex);
        break;
      case Selection::Kind::Soft:
      case Selection::Kind::Rod:
      case Selection::Kind::Shell:
        deformableIdx[sel.kind].push_back(sel.actorIndex);
        break;
      case Selection::Kind::ArticulatedActor:
      case Selection::Kind::ArticulatedLink:
        articulatedIdx.push_back(sel.actorIndex);
        break;
      case Selection::Kind::NestedPrefab:
        nestedIdx.push_back(sel.actorIndex);
        break;
      case Selection::Kind::NestedSoftActor:
        nestedSoftActorIdx.emplace_back(sel.actorIndex, sel.softIndex);
        break;
      case Selection::Kind::Constraint:
      case Selection::Kind::None:
        break;
    }
  }
  if (rigidIdx.empty() && deformableIdx.empty() && articulatedIdx.empty() && nestedIdx.empty() &&
      nestedSoftActorIdx.empty()) {
    return false;
  }
  auto eraseDescending = [&](auto& array, std::vector<int>& indices) {
    std::sort(indices.begin(), indices.end(), std::greater<int>());
    indices.erase(std::unique(indices.begin(), indices.end()), indices.end());
    for (int index : indices) {
      if (index >= 0 && index < static_cast<int>(array.size())) {
        // Constraints and contacts on a deleted actor would no longer load; they go with it.
        std::string_view const name(array[index].name);
        RemoveConstraintsReferencingActor(prefab.constraints, name);
        RemoveContactsReferencingActor(prefab, name);
        array.erase(array.begin() + index);
      }
    }
  };
  eraseDescending(prefab.actors.rigid, rigidIdx);
  for (auto& [kind, indices] : deformableIdx) {
    VisitDeformableActors(prefab, kind, [&](auto& actors) { eraseDescending(actors, indices); });
  }
  // Before the articulated actors, whose erasure shifts the actor indices of the selections.
  std::ranges::sort(nestedSoftActorIdx, std::greater<>());
  nestedSoftActorIdx.erase(
      std::unique(nestedSoftActorIdx.begin(), nestedSoftActorIdx.end()), nestedSoftActorIdx.end());
  for (auto const [actorIndex, softIndex] : nestedSoftActorIdx) {
    Selection const sel{
        .kind = Selection::Kind::NestedSoftActor, .actorIndex = actorIndex, .softIndex = softIndex};
    if (NestedSoftActorAt(sel)) {
      RemoveNestedSoftActor(prefab, actorIndex, softIndex);
    }
  }
  std::ranges::sort(articulatedIdx, std::greater<>());
  articulatedIdx.erase(
      std::unique(articulatedIdx.begin(), articulatedIdx.end()), articulatedIdx.end());
  for (int const index : articulatedIdx) {
    if (ArticulatedActorAt(prefab.actors, index) != nullptr) {
      RemoveArticulatedActor(prefab, index);
    }
  }
  MakeEmptySoftSkinnedActorsArticulated(prefab.actors);
  eraseDescending(prefab.prefabs, nestedIdx);
  _studio->GetAssetManager().ResyncReferencer(_prefabAsset);

  _viewport->SetSelectedSceneObjects({});
  _selections.clear();
  _selectionAnchorRow = -1;
  RestagePrefab();
  _prefabAsset->SetDirty(true);
  GetUndoStack().PushNow();
  return true;
}

void PrefabEditor::PasteFromClipboard() {
  char const* text = ImGui::GetClipboardText();
  if (!text) {
    return;
  }
  std::string const clip = text;
  if (!clip.starts_with(kClipboardPrefix)) {
    return; // Not our clipboard format.
  }
  auto& prefab = _prefabAsset->GetPrefab();
  auto const flags = SReflect::DeserializeFlags::WarnIfExtraneousFields;

  // Parse one tagged block, append the actor, and return its new selection (None if invalid).
  auto parseBlock = [&](std::string const& block) -> Selection {
    if (!block.starts_with(kClipboardPrefix)) {
      return {};
    }
    auto const nl = block.find('\n');
    if (nl == std::string::npos) {
      return {};
    }
    std::string const tag = block.substr(kClipboardPrefix.size(), nl - kClipboardPrefix.size());
    std::string const json = block.substr(nl + 1);
    if (tag == "rigid") {
      mochi::prefab::RigidActorPrefab actor;
      if (!SReflect::FromJsonString(actor, json, flags)) {
        return {};
      }
      actor.name = mochi::DynamicString{
          MakeUniquePrefabActorName(actor.name.empty() ? "Rigid" : std::string(actor.name))};
      prefab.actors.rigid.push_back(std::move(actor));
      return {Selection::Kind::Rigid, static_cast<int>(prefab.actors.rigid.size()) - 1, -1};
    }
    for (DeformableKind const& deformable : kDeformableKinds) {
      if (tag != deformable.clipboardTag) {
        continue;
      }
      return VisitDeformableActors(prefab, deformable.kind, [&](auto& actors) -> Selection {
        typename std::remove_reference_t<decltype(actors)>::value_type actor;
        if (!SReflect::FromJsonString(actor, json, flags)) {
          return {};
        }
        actor.name = mochi::DynamicString{MakeUniquePrefabActorName(
            actor.name.empty() ? deformable.label : std::string(actor.name))};
        actors.push_back(std::move(actor));
        return {deformable.kind, static_cast<int>(actors.size()) - 1, -1};
      });
    }
    if (tag == "articulated") {
      mochi::prefab::ArticulatedActorPrefab actor;
      if (!SReflect::FromJsonString(actor, json, flags)) {
        return {};
      }
      actor.name = mochi::DynamicString{
          MakeUniquePrefabActorName(actor.name.empty() ? "Articulated" : std::string(actor.name))};
      prefab.actors.articulated.push_back(std::move(actor));
      return {
          Selection::Kind::ArticulatedActor,
          static_cast<int>(prefab.actors.articulated.size()) - 1,
          -1};
    }
    if (tag == "softSkinned") {
      mochi::prefab::SoftSkinnedActorPrefab actor;
      if (!SReflect::FromJsonString(actor, json, flags)) {
        return {};
      }
      auto& name = actor.skeletonParams.name;
      name = mochi::DynamicString{
          MakeUniquePrefabActorName(name.empty() ? "Articulated" : std::string(name))};
      prefab.actors.softSkinned.push_back(std::move(actor));
      return {Selection::Kind::ArticulatedActor, NumArticulatedActors(prefab.actors) - 1, -1};
    }
    if (tag == "nested") {
      mochi::prefab::PrefabReference ref;
      if (!SReflect::FromJsonString(ref, json, flags)) {
        return {};
      }
      ref.name = mochi::DynamicString{
          MakeUniquePrefabActorName(ref.name.empty() ? "Nested" : std::string(ref.name))};
      ref.prefab = nullptr;
      prefab.prefabs.push_back(std::move(ref));
      int const p = static_cast<int>(prefab.prefabs.size()) - 1;
      if (!prefab.prefabs[p].path.empty()) {
        // Preload the referenced prefab (and its models) so it renders immediately.
        _studio->GetAssetManager().LoadMochiPrefabAsset(
            mochi::Path{std::string(prefab.prefabs[p].path)});
      }
      return {Selection::Kind::NestedPrefab, p, -1};
    }
    return {};
  };

  // Split the clipboard into blocks (a single copy has one block, a group copy several) and paste
  // each, selecting all successfully pasted actors.
  std::vector<Selection> pasted;
  size_t start = 0;
  while (start <= clip.size()) {
    size_t const sep = clip.find(kClipboardSeparator, start);
    std::string const block =
        clip.substr(start, sep == std::string::npos ? std::string::npos : sep - start);
    Selection const sel = parseBlock(block);
    if (sel.kind != Selection::Kind::None) {
      ShiftArticulatedActorSelections(pasted, sel);
      pasted.push_back(sel);
    }
    if (sep == std::string::npos) {
      break;
    }
    start = sep + kClipboardSeparator.size();
  }
  if (pasted.empty()) {
    return;
  }
  _selections = std::move(pasted);
  _selectionAnchorRow = -1;
  // Keep newly-referenced assets (nested prefab / models) loaded.
  _studio->GetAssetManager().ResyncReferencer(_prefabAsset);
  RestagePrefab();
  _prefabAsset->SetDirty(true);
  GetUndoStack().PushNow();
}

void PrefabEditor::ShowPrefabDetailsWindow(bool* open) {
  ImGui::Begin("Prefab Details", open);

  // Sticky large name header: rendered before the scrolling child so it stays fixed at the top.
  ImGui::PushFont(_studio->GetFont("Roboto Bold Large"));
  ImGui::AlignTextToFramePadding();
  ImGui::TextUnformatted(_prefabAsset->GetName().c_str());
  ImGui::PopFont();
  ImGui::Separator();

  ImGui::PushStyleColor(ImGuiCol_ChildBg, IM_COL32_BLACK_TRANS);
  ImGui::BeginChild("PrefabDetailsScroll");
  // Editing a property mutates the prefab and restages, which conflicts with the running
  // simulation; keep the details viewable but read-only while simulating.
  ImGui::BeginDisabled(_mochiScene.IsSimulating());
  ShowScenePrefabDetails();
  ImGui::EndDisabled();
  ImGui::EndChild();
  ImGui::PopStyleColor(); // ImGuiCol_ChildBg
  ImGui::End();
}

void PrefabEditor::ShowDetailsWindow(bool* open) {
  auto& prefab = _prefabAsset->GetPrefab();

  ImGui::Begin("Details", open);

  // Sticky large name header: rendered before the scrolling child so it stays fixed at the top.
  std::string const headerName = SelectedActorDisplayName();
  if (!headerName.empty()) {
    ImGui::PushFont(_studio->GetFont("Roboto Bold Large"));
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted(headerName.c_str());
    ImGui::PopFont();
    ImGui::Separator();
  }

  ImGui::PushStyleColor(ImGuiCol_ChildBg, IM_COL32_BLACK_TRANS);
  ImGui::BeginChild("ActorDetailsScroll");
  // Editing a property mutates the prefab and restages, which conflicts with the running
  // simulation; keep the details viewable but read-only while simulating.
  ImGui::BeginDisabled(_mochiScene.IsSimulating());
  if (_selections.size() > 1) {
    // Multi-actor property editing is not supported yet; the gizmo still transforms the group.
    ImGui::TextDisabled("Multiple Actors Selected");
    ImGui::TextDisabled("Per-actor property editing is unavailable for multiple selections.");
  } else if (Selection const* const primary = PrimarySelection()) {
    switch (primary->kind) {
      case Selection::Kind::Rigid:
        if (primary->actorIndex >= 0 &&
            primary->actorIndex < static_cast<int>(prefab.actors.rigid.size())) {
          ShowRigidActorDetails(primary->actorIndex);
        }
        break;
      case Selection::Kind::Soft:
      case Selection::Kind::Rod:
      case Selection::Kind::Shell:
        VisitDeformableActors(prefab, primary->kind, [&](auto& actors) {
          if (primary->actorIndex >= 0 && primary->actorIndex < static_cast<int>(actors.size())) {
            ShowDeformableActorDetails(
                primary->kind, primary->actorIndex, actors[primary->actorIndex]);
          }
        });
        break;
      case Selection::Kind::ArticulatedActor:
        if (ArticulatedActorAt(prefab.actors, primary->actorIndex) != nullptr) {
          ShowArticulatedActorDetails(primary->actorIndex);
        }
        break;
      case Selection::Kind::ArticulatedLink:
        if (ArticulatedActorAt(prefab.actors, primary->actorIndex) != nullptr) {
          ShowArticulatedLinkDetails(primary->actorIndex, primary->linkIndex);
        }
        break;
      case Selection::Kind::NestedPrefab:
        if (primary->actorIndex >= 0 &&
            primary->actorIndex < static_cast<int>(prefab.prefabs.size())) {
          ShowNestedPrefabDetails(primary->actorIndex);
        }
        break;
      case Selection::Kind::Constraint:
        ShowConstraintDetails(primary->constraint);
        break;
      case Selection::Kind::NestedSoftActor:
        ImGui::TextDisabled("Edit nested soft actors in the Nested Soft Actors window.");
        break;
      case Selection::Kind::None:
        ImGui::TextDisabled("Select an actor or a constraint to edit its properties.");
        break;
    }
  } else {
    ImGui::TextDisabled("Select an actor or a constraint to edit its properties.");
  }
  ImGui::EndDisabled();
  ImGui::EndChild();
  ImGui::PopStyleColor(); // ImGuiCol_ChildBg
  ImGui::End();
}

std::string PrefabEditor::SelectedActorDisplayName() const {
  if (_selections.size() > 1) {
    return "Multiple Actors Selected";
  }
  Selection const* const primary = PrimarySelection();
  if (!primary) {
    return {};
  }
  auto const& prefab = _prefabAsset->GetPrefab();
  auto const& rigid = prefab.actors.rigid;
  switch (primary->kind) {
    case Selection::Kind::None:
      return {};
    case Selection::Kind::Constraint:
      return ConstraintTypeLabel(primary->constraint.type);
    case Selection::Kind::NestedSoftActor: {
      auto const softs = NestedSoftActorsAt(prefab.actors, primary->actorIndex);
      return primary->softIndex >= 0 && primary->softIndex < isize(softs)
          ? std::string(softs[primary->softIndex].name)
          : std::string();
    }
    case Selection::Kind::Rigid:
      if (primary->actorIndex < 0 || primary->actorIndex >= static_cast<int>(rigid.size())) {
        return {};
      }
      return FallbackName(kRigidPrefix, rigid[primary->actorIndex].name, primary->actorIndex);
    case Selection::Kind::Soft:
    case Selection::Kind::Rod:
    case Selection::Kind::Shell:
      return VisitDeformableActors(prefab, primary->kind, [&](auto const& actors) -> std::string {
        if (primary->actorIndex < 0 || primary->actorIndex >= static_cast<int>(actors.size())) {
          return {};
        }
        return FallbackName(
            FindDeformableKind(primary->kind)->fallbackPrefix,
            actors[primary->actorIndex].name,
            primary->actorIndex);
      });
    case Selection::Kind::ArticulatedActor:
    case Selection::Kind::ArticulatedLink: {
      auto const* articulated = ArticulatedActorAt(prefab.actors, primary->actorIndex);
      if (articulated == nullptr) {
        return {};
      }
      auto const& actor = *articulated;
      std::string actorName = FallbackName(kArticulatedPrefix, actor.name, primary->actorIndex);
      if (primary->kind == Selection::Kind::ArticulatedActor) {
        return actorName;
      }
      if (primary->linkIndex < 0 || primary->linkIndex >= static_cast<int>(actor.links.size())) {
        return actorName;
      }
      std::string const linkName =
          FallbackName(kLinkPrefix, actor.links[primary->linkIndex].name, primary->linkIndex);
      return actorName + "/" + linkName;
    }
    case Selection::Kind::NestedPrefab: {
      auto const& prefabs = prefab.prefabs;
      if (primary->actorIndex < 0 || primary->actorIndex >= static_cast<int>(prefabs.size())) {
        return {};
      }
      return FallbackName(kNestedPrefix, prefabs[primary->actorIndex].name, primary->actorIndex);
    }
  }
  return {};
}

void PrefabEditor::ShowScenePrefabDetails() {
  auto& prefab = _prefabAsset->GetPrefab();
  bool changed = false;

  // A prefab is a "scene prefab" when it carries scene settings. Toggling the checkbox populates or
  // clears the optional `scene` field. Gravity and solver params are modelled as optional so a
  // prefab can omit them, but a scene prefab authored here always defines both -- there is no
  // reason to declare a scene section and leave it empty -- so they are shown as plain fields.
  bool isScenePrefab = prefab.scene.has_value();
  if (ImGui::Checkbox("Scene Prefab", &isScenePrefab)) {
    // The stash lives on the asset, so it survives closing this editor for as long as the unsaved
    // edit it belongs to does.
    auto& stashed = _prefabAsset->GetStashedSceneParams();
    if (!isScenePrefab) {
      stashed = std::exchange(prefab.scene, std::nullopt);
    } else if (stashed.has_value()) {
      prefab.scene = std::exchange(stashed, std::nullopt);
    } else {
      mochi::prefab::SceneParams params;
      auto const& physics = _studio->GetAppSettings().physics;
      params.gravity = physics.scene.gravity;
      params.solver = physics.solver;
      prefab.scene = std::move(params);
    }
    changed = true;
  }
  if (prefab.scene.has_value()) {
    // Scene and Solver are siblings here, in the app Settings window and in each editor's Physics
    // Settings window; keep the three in step. A field a prefab authored elsewhere left out shows
    // the value that would be used, and is only written once edited.
    auto& scene = *prefab.scene;
    if (ImGui::CollapsingHeader("Scene", ImGuiTreeNodeFlags_DefaultOpen)) {
      ImGui::Indent();
      changed |= ImGui::InputText("Description", &scene.description);
      mochi::Real3 gravity =
          scene.gravity.value_or(_studio->GetAppSettings().physics.scene.gravity);
      if (ImGui::DragRealXYZ("Gravity", gravity, 0.01f, 0.0f, 0.0f, "%.4f m/s^2")) {
        scene.gravity = gravity;
        changed = true;
      }
      ImGui::Unindent();
    }
    if (ImGui::CollapsingHeader("Solver")) {
      ImGui::Indent();
      mochi::SolverParams solver = scene.solver.value_or(_studio->GetAppSettings().physics.solver);
      if (ImGui::SimpleReflectionStruct(solver)) {
        scene.solver = solver;
        changed = true;
      }
      ImGui::Unindent();
    }
  }

  if (changed) {
    // Scene settings do not affect the staged render objects, so no restage is needed.
    _prefabAsset->SetDirty(true);
    GetUndoStack().MarkEdited();
  }
}

// Draw a combo over the full-path staged actor names for a contact-filter member. Returns true if
// `value` changed.
static bool ContactActorCombo(
    char const* id,
    mochi::DynamicString& value,
    std::vector<std::string> const& actorNames) {
  ImGui::SetNextItemWidth(-1.0f);
  return ImGui::ActorNameCombo(id, value, actorNames);
}

// Placeholder used whenever a layer name would otherwise be empty. Empty layer names are invalid
// input to the physics contact filter, so they are never allowed.
static constexpr char const* kDefaultLayerName = "Layer";

// Draw a free-text input for a contact-filter layer member. Empty values are disallowed: if the
// user commits an empty string (Enter or focus loss), it is reset to a generic placeholder. Returns
// true if `value` changed.
static bool ContactLayerInput(char const* id, mochi::DynamicString& value) {
  ImGui::SetNextItemWidth(-1.0f);
  bool changed = ImGui::InputText(id, &value, ImGuiInputTextFlags_CharsNoBlank);
  if (ImGui::IsItemDeactivatedAfterEdit() && value.empty()) {
    value = mochi::DynamicString{kDefaultLayerName};
    changed = true;
  }
  return changed;
}

// Render an editable contact-filter table for one category (actors or layers). `EntryT` is
// ActorContactEntry or LayerContactEntry; `getMembers` returns the entry's 2-element name array and
// `renderCell(id, member)` draws the A/B editor widget for one member. New rows are pre-populated
// with `defaultA`/`defaultB` so entries are never created with empty (invalid) names. Symmetric and
// asymmetric entries share one table; the Type column moves an entry between the two arrays.
// Structural edits (remove / retype / add) are deferred until after the table is rendered. Returns
// true if the underlying filter data changed.
template <typename EntryT, typename GetMembers, typename RenderCell>
bool ShowContactEntryTable(
    char const* tableId,
    char const* colAName,
    char const* colBName,
    std::string_view defaultA,
    std::string_view defaultB,
    std::optional<mochi::DynamicArray<EntryT>>& symmetric,
    std::optional<mochi::DynamicArray<EntryT>>& asymmetric,
    GetMembers getMembers,
    RenderCell renderCell) {
  using mochi::DynamicArray;
  using mochi::DynamicString;
  bool changed = false;

  enum class Op { None, Remove, ToSymmetric, ToAsymmetric };
  Op op = Op::None;
  bool opFromSymmetric = false;
  int opIndex = -1;

  constexpr ImGuiTableFlags kFlags = ImGuiTableFlags_RowBg | ImGuiTableFlags_Borders;
  if (ImGui::BeginTable(tableId, 5, kFlags)) {
    // A/B use fixed-weight stretch (not content-proportional) so the fill-width combos/inputs don't
    // feed back into the column sizing and shrink it every frame.
    ImGui::TableSetupColumn(colAName, ImGuiTableColumnFlags_WidthStretch, 1.0f);
    ImGui::TableSetupColumn(colBName, ImGuiTableColumnFlags_WidthStretch, 1.0f);
    ImGui::TableSetupColumn("Type", ImGuiTableColumnFlags_WidthFixed, 110.0f);
    ImGui::TableSetupColumn("Enable", ImGuiTableColumnFlags_WidthFixed, 55.0f);
    ImGui::TableSetupColumn("##remove", ImGuiTableColumnFlags_WidthFixed, 30.0f);
    ImGui::TableHeadersRow();

    // Blend the cell widgets (combos, inputs, checkbox, icon button) into the table, matching the
    // URDF importer.
    ImGui::PushFramelessWidgetStyle();

    auto renderGroup = [&](std::optional<DynamicArray<EntryT>>& group, bool isSymmetric) {
      if (!group.has_value()) {
        return;
      }
      for (int i = 0; i < static_cast<int>(group->size()); ++i) {
        EntryT& entry = (*group)[i];
        auto& members = getMembers(entry);
        while (members.size() < 2) {
          members.push_back(DynamicString{});
        }
        ImGui::TableNextRow();
        ImGui::PushID((isSymmetric ? 1 : -1) * (i + 1));

        ImGui::TableNextColumn();
        changed |= renderCell("##a", members[0]);
        ImGui::TableNextColumn();
        changed |= renderCell("##b", members[1]);

        ImGui::TableNextColumn();
        int typeIdx = isSymmetric ? 1 : 0;
        char const* const types[] = {"Asymmetric", "Symmetric"};
        ImGui::SetNextItemWidth(-1.0f);
        if (ImGui::Combo("##type", &typeIdx, types, 2) && (typeIdx == 1) != isSymmetric) {
          op = isSymmetric ? Op::ToAsymmetric : Op::ToSymmetric;
          opFromSymmetric = isSymmetric;
          opIndex = i;
        }

        ImGui::TableNextColumn();
        // Center the checkbox within the fixed-width Enable column.
        float const enableCellWidth = ImGui::GetContentRegionAvail().x;
        ImGui::SetCursorPosX(
            ImGui::GetCursorPosX() + (enableCellWidth - ImGui::GetFrameHeight()) * 0.5f);
        changed |= ImGui::Checkbox("##enable", &entry.enable);

        ImGui::TableNextColumn();
        if (ImGui::Button(ICON_FA_TRASH)) {
          op = Op::Remove;
          opFromSymmetric = isSymmetric;
          opIndex = i;
        }
        ImGui::PopID();
      }
    };
    renderGroup(symmetric, true);
    renderGroup(asymmetric, false);
    ImGui::PopFramelessWidgetStyle();
    ImGui::EndTable();
  }

  // Apply the (single) deferred structural edit.
  std::optional<DynamicArray<EntryT>>& fromArr = opFromSymmetric ? symmetric : asymmetric;
  bool const validIndex =
      fromArr.has_value() && opIndex >= 0 && opIndex < static_cast<int>(fromArr->size());
  if (op == Op::Remove && validIndex) {
    fromArr->erase(fromArr->begin() + opIndex);
    changed = true;
  } else if ((op == Op::ToSymmetric || op == Op::ToAsymmetric) && validIndex) {
    std::optional<DynamicArray<EntryT>>& toArr = (op == Op::ToSymmetric) ? symmetric : asymmetric;
    if (!toArr.has_value()) {
      toArr = DynamicArray<EntryT>{};
    }
    toArr->push_back(std::move((*fromArr)[opIndex]));
    fromArr->erase(fromArr->begin() + opIndex);
    changed = true;
  }

  // New rows default to asymmetric, pre-populated with member names so entries are never created
  // empty (empty names are invalid input to the physics contact filter).
  if (ImGui::Button("Add", ImVec2(120.0f, 0.0f))) {
    if (!asymmetric.has_value()) {
      asymmetric = DynamicArray<EntryT>{};
    }
    EntryT entry{};
    auto& members = getMembers(entry);
    members.clear();
    members.push_back(DynamicString{defaultA});
    members.push_back(DynamicString{defaultB});
    asymmetric->push_back(std::move(entry));
    changed = true;
  }

  return changed;
}

void PrefabEditor::ShowContactFilterWindow(bool* open) {
  ImGui::Begin("Contact Filter", open);
  auto& prefab = _prefabAsset->GetPrefab();

  // A ContactFilter is optional; offer to create one when absent.
  if (!prefab.contactFilter.has_value()) {
    ImGui::TextDisabled("This prefab has no contact filter.");
    if (ImGui::Button("Add Contact Filter")) {
      prefab.contactFilter = mochi::prefab::ContactFilter{};
      _prefabAsset->SetDirty(true);
      GetUndoStack().PushNow();
    }
    ImGui::End();
    return;
  }
  auto& filter = *prefab.contactFilter;

  // Full-path staged actor names (same list as the Render Scene Stage) for the actor combos.
  std::vector<std::string> actorNames;
  actorNames.reserve(_stage.GetActors().size());
  for (auto const& staged : _stage.GetActors()) {
    actorNames.push_back(staged.name);
  }

  bool changed = false;
  if (ImGui::BeginTabBar("##ContactFilterTabs")) {
    if (ImGui::BeginTabItem("Actors")) {
      // Default new rows to real staged actors so they aren't created empty/invalid.
      std::string_view const defaultActorA =
          actorNames.empty() ? std::string_view{} : std::string_view(actorNames.front());
      std::string_view const defaultActorB =
          actorNames.size() > 1 ? std::string_view(actorNames[1]) : defaultActorA;
      changed |= ShowContactEntryTable(
          "##ActorContacts",
          "Actor A",
          "Actor B",
          defaultActorA,
          defaultActorB,
          filter.actorContactSymmetric,
          filter.actorContactAsymmetric,
          [](mochi::prefab::ActorContactEntry& e) -> mochi::DynamicArray<mochi::DynamicString>& {
            return e.actors;
          },
          [&](char const* id, mochi::DynamicString& v) {
            return ContactActorCombo(id, v, actorNames);
          });
      ImGui::EndTabItem();
    }
    if (ImGui::BeginTabItem("Layers")) {
      changed |= ShowContactEntryTable(
          "##LayerContacts",
          "Layer A",
          "Layer B",
          kDefaultLayerName,
          kDefaultLayerName,
          filter.layerContactSymmetric,
          filter.layerContactAsymmetric,
          [](mochi::prefab::LayerContactEntry& e) -> mochi::DynamicArray<mochi::DynamicString>& {
            return e.layers;
          },
          [](char const* id, mochi::DynamicString& v) { return ContactLayerInput(id, v); });
      ImGui::EndTabItem();
    }
    ImGui::EndTabBar();
  }

  // Contact-filter edits do not affect staged render objects, so no restage is needed.
  if (changed) {
    _prefabAsset->SetDirty(true);
    GetUndoStack().MarkEdited();
  }
  ImGui::End();
}

void PrefabEditor::ShowRigidActorDetails(int rigidIndex) {
  auto* actor = &_prefabAsset->GetPrefab().actors.rigid[rigidIndex];
  AssetManager const& assetManager = _studio->GetAssetManager();

  // Track geometry/pose/model edits separately from cheap edits (layer, flags, inertia, contact):
  // only the former need a restage, so dragging e.g. a friction slider does not restage every
  // frame.
  bool changed = false;
  bool restage = false;

  ImGui::SeparatorText("General");
  ImGui::LabelText("Type", "%s", "Rigid");
  bool const nameCollides =
      TopLevelNameCollides(FallbackName(kRigidPrefix, actor->name, rigidIndex));
  bool const renamed = ImGui::NameInputWithCollisionCheck("Name", actor->name, nameCollides);
  changed |= RenameActorInConstraints(std::string_view(actor->name), nameCollides);
  if (renamed) {
    changed = true;
    // The staged actor is keyed by name (used for simulation sync), so a rename must restage.
    restage = true;
  }
  changed |= ImGui::InputText("Layer", &actor->layer, ImGuiInputTextFlags_CharsNoBlank);
  changed |= ImGui::Checkbox("Static", &actor->isStatic);
  ImGui::SameLine();
  changed |= ImGui::Checkbox("Has Gravity", &actor->hasGravity);

  ImGui::SeparatorText("Transform");
  if (ImGui::DragTransformRT("World From Local", actor->rotation, actor->translation)) {
    changed = true;
    restage = true;
  }

  changed |= ImGui::InertialProperties(
      actor->density, actor->mass, actor->centerOfMass, actor->momentOfInertia);

  // Both model editors edit geometry-affecting fields: the Mochi Model editor edits the shape
  // path/scale/offset directly, and the Render Model editor is cross-wired (link transforms) onto
  // the physics scale/offset. The ModelEditor `modelChanged` out-param only fires on a path change,
  // so a scale/transform drag would otherwise leave the baked physics shape stale; treat a true
  // return from either editor as requiring shape invalidation + restage.
  bool modelChanged = false;
  bool const modelEdited = ImGui::ActorModelEditors(_studio, assetManager, *actor, modelChanged);

  changed |= ImGui::CollisionContact(
      "Collision / Contact",
      actor->colliderType,
      actor->contact,
      actor->boundaryElementType,
      &actor->boundarySubsampling);

  if (modelEdited) {
    // A model/scale/transform edit changes the staged geometry and the baked physics shape.
    actor->shape = {};
    changed = true;
    restage = true;
  }

  if (changed) {
    if (restage) {
      RestagePrefab();
    }
    _prefabAsset->SetDirty(true);
    GetUndoStack().MarkEdited();
  }
}

// The collider type and point-cloud collider of a rod (@p isCurve) or a shell, which keeps a point
// cloud off until the actor's @p scale has equal magnitudes on all axes. Returns true if either
// changed.
static bool ShowPointCloudColliderEditor(
    mochi::ColliderType& colliderType,
    mochi::PointCloudColliderParams& collider,
    mochi::Real3 const& scale,
    bool isCurve) {
  auto const previousColliderType = colliderType;
  bool changed = ImGui::SimpleReflectionEnum("Collider Type", colliderType);
  bool const uniformScale = HasUniformScaleMagnitude(scale);
  if (changed && UsesPointCloudCollider(colliderType) && !uniformScale) {
    colliderType = previousColliderType;
    changed = false;
  }
  if (!uniformScale) {
    ImGui::TextWrapped(
        "Set equal scale magnitudes on all axes before enabling a point-cloud collider.");
  }
  // Only the element type of the actor's own elements applies.
  ImGui::SimpleReflectionWidgetOverride const hideOtherElementType = isCurve
      ? +[](char const*,
            SReflect::FieldTypeInfo const& field,
            void*) { return std::strcmp(field._name, "colliderTriangleElementType") == 0; }
      : +[](char const*, SReflect::FieldTypeInfo const& field, void*) {
          return std::strcmp(field._name, "colliderSegmentElementType") == 0;
        };
  changed |= ImGui::SimpleReflectionStruct(collider, hideOtherElementType);
  if (isCurve) {
    ImGui::TextDisabled("Unchecked segment element type: nodal collider.");
    ImGui::ItemTooltipWrapped(
        "Leaving Collider Segment Element Type unchecked places one collider point per rod node. "
        "Checking it uses quadrature points from the selected segment element type.");
  } else {
    ImGui::TextDisabled("Unchecked triangle element type: nodal collider.");
    ImGui::ItemTooltipWrapped(
        "Leaving Collider Triangle Element Type unchecked places one collider point per shell "
        "node. Checking it uses quadrature points from the selected triangle element type.");
  }
  return changed;
}

template <typename ActorPrefab>
void PrefabEditor::ShowDeformableActorDetails(Selection::Kind kind, int index, ActorPrefab& actor) {
  constexpr bool kIsSoft = std::is_same_v<ActorPrefab, mochi::prefab::SoftActorPrefab>;
  constexpr bool kIsRod = std::is_same_v<ActorPrefab, mochi::prefab::RodActorPrefab>;
  DeformableKind const& deformable = *FindDeformableKind(kind);
  AssetManager const& assetManager = _studio->GetAssetManager();

  // Track geometry/pose edits separately from cheap edits (material, contact, flags): only the
  // former need a (relatively expensive) restage that rebuilds the deforming meshes.
  bool changed = false;
  bool restage = false;
  bool modelChanged = false;

  ImGui::SeparatorText("General");
  ImGui::LabelText("Type", "%s", deformable.label);
  bool const nameCollides =
      TopLevelNameCollides(FallbackName(deformable.fallbackPrefix, actor.name, index));
  bool const renamed = ImGui::NameInputWithCollisionCheck("Name", actor.name, nameCollides);
  changed |= RenameActorInConstraints(std::string_view(actor.name), nameCollides);
  if (renamed) {
    changed = true;
    // The staged actor is keyed by name (used for simulation sync), so a rename must restage.
    restage = true;
  }
  changed |= ImGui::InputText("Layer", &actor.layer, ImGuiInputTextFlags_CharsNoBlank);
  changed |= ImGui::Checkbox("Has Gravity", &actor.hasGravity);
  if constexpr (kIsSoft) {
    ImGui::SameLine();
    changed |= ImGui::Checkbox("Has Inertia", &actor.hasInertia);
    ImGui::SameLine();
    changed |= ImGui::Checkbox("Has Stress", &actor.hasStress);
    changed |= ImGui::Checkbox("Use Recentering", &actor.useRecentering);
  }

  ImGui::SeparatorText("Transform");
  if (ImGui::DragTransformRT("World From Local", actor.rotation, actor.translation)) {
    changed = true;
    restage = true;
  }

  // The actor scale and shape offset are baked into the deforming meshes at load, so an edit to
  // either model invalidates the cached shape and rebuilds the meshes.
  bool const modelEdited = ImGui::ActorModelEditors(
      _studio, assetManager, actor, modelChanged, NeedsUniformScaleMagnitude(actor));
  if (HasInitialPose(actor)) {
    ImGui::TextDisabled("Has an initial pose, applied in simulation (shown at rest here).");
  }
  ShowDeformableRendering(deformable.source, index);

  if constexpr (kIsSoft) {
    changed |= ImGui::SoftMaterialEditor(actor.material);
  } else {
    ImGui::SeparatorText("Material");
    changed |= ImGui::SimpleReflectionStruct(actor.material);
  }

  ImGui::SeparatorText("Collision / Contact");
  if constexpr (kIsSoft) {
    changed |= ImGui::SimpleReflectionEnum("Collider Type", actor.colliderType);
  } else if (ShowPointCloudColliderEditor(
                 actor.colliderType, actor.pointCloudCollider, actor.scale, kIsRod)) {
    // Restages because the Collider view draws the point-cloud collider.
    changed = true;
    restage = true;
  }
  changed |= ImGui::SimpleReflectionStruct(actor.contact);
  if constexpr (kIsSoft) {
    changed |= ImGui::SimpleReflectionEnum("Boundary Element Type", actor.boundaryElementType);
  } else {
    changed |= ImGui::SimpleReflectionEnum("Contact Element Type", actor.contactElementType);
  }
  // Restages because the Collision Only view shows the contact skin only when it is used.
  if (ImGui::Checkbox("Use Contact Skin", &actor.useContactSkin)) {
    changed = true;
    restage = true;
  }
  if constexpr (kIsRod) {
    changed |=
        ImGui::SimpleReflectionEnum("Contact Skin Element Type", actor.contactSkinElementType);
  }

  if (modelEdited) {
    // Invalidate the cached shape so the stage rebuilds geometry with the new model/scale/offset.
    actor.shape = {};
    changed = true;
    restage = true;
  }
  if (modelChanged) {
    _studio->GetAssetManager().ResyncReferencer(_prefabAsset);
  }

  if (changed) {
    if (restage) {
      RestagePrefab();
    }
    _prefabAsset->SetDirty(true);
    GetUndoStack().MarkEdited();
  }
}

void PrefabEditor::ShowDeformableRendering(StagedActorSource source, int actorIndex) {
  StagedActor const* const staged = StagedActorForSource(source, actorIndex);
  if (staged == nullptr) {
    return;
  }
  ImGui::SeparatorText("Rendering");
  // Which of the model's meshes the actor is drawn with (see ChooseDeformableSurfaces), or the
  // render model linked to its visual mesh (see CheckRenderModelLink).
  ImGui::LabelText(
      "Rendered As",
      "%s",
      staged->softRenderModel ? "Render model"
                              : DeformableSurfaceLabel(staged->deformableSurfaces.rendered));
  if (staged->softRenderModelNotice.empty()) {
    return;
  }
  ImGui::PushTextWrapPos(0.0f);
  ImGui::TextColored(
      ImVec4(1.0f, 0.75f, 0.3f, 1.0f),
      "The render model is not drawn. %s",
      staged->softRenderModelNotice.c_str());
  ImGui::PopTextWrapPos();
}

void PrefabEditor::ShowArticulatedActorDetails(int actorIndex) {
  auto& actor = *ArticulatedActorAt(_prefabAsset->GetPrefab().actors, actorIndex);
  AssetManager const& assetManager = _studio->GetAssetManager();

  // Every edit in this panel affects staged geometry/pose/model, so `restage` is set alongside
  // `changed`; the split is kept for consistency with the other detail panels.
  bool changed = false;
  bool restage = false;

  ImGui::SeparatorText("General");
  ImGui::LabelText("Type", "%s", "Articulated");
  bool const nameCollides =
      TopLevelNameCollides(FallbackName(kArticulatedPrefix, actor.name, actorIndex));
  std::string const name(actor.name);
  bool const renamed = ImGui::NameInputWithCollisionCheck("Name", actor.name, nameCollides);
  changed |= RenameActorInConstraints(std::string_view(actor.name), nameCollides);
  // Its nested soft actors' edits follow it, unless the old or new name is another actor's
  if (renamed && !nameCollides &&
      !TopLevelNameCollides(FallbackName(kArticulatedPrefix, actor.name, actorIndex))) {
    for (auto const& soft :
         NestedSoftActorsAt(std::as_const(_prefabAsset->GetPrefab().actors), actorIndex)) {
      std::string const suffix = "/" + std::string(soft.name);
      _constrainedNodes.Rename(name + suffix, std::string(actor.name) + suffix);
    }
  }
  if (renamed) {
    changed = true;
    // The staged actor is keyed by name (used for simulation sync), so a rename must restage.
    restage = true;
  }

  ImGui::SeparatorText("Transform");
  if (ImGui::DragTransformRT("World From Root", actor.rotation, actor.translation)) {
    changed = true;
    restage = true;
  }
  if (ImGui::DragReal("Scale", &actor.scale, 0.01f, 0.0f, 0.0f, "%.4f")) {
    changed = true;
    restage = true;
    InvalidateArticulatedActorShapes(actor);
  }

  // Skin models (optional). The skin's Mochi shape has no per-shape transform (only a file), while
  // its render model carries its own scale/rotation/translation.
  if (actor.skin.has_value()) {
    auto& skin = *actor.skin;
    bool modelChanged = false;
    ImGui::SeparatorText("Skin");
    if (ImGui::AssetSlot(
            "Mochi Model", skin.shapeFile, assetManager, _studio, AssetType::MochiModel, true)) {
      modelChanged = true;
    }
    // The render model editor changes the staged skin render object (scale/offset/path), so any
    // true return restages; a Mochi-model path change additionally invalidates the baked skin
    // shape.
    if (ImGui::ModelEditor(
            "Render Model",
            _studio,
            AssetType::RenderModel,
            skin.renderModelFile,
            skin.renderModelScale,
            skin.renderModelRotation,
            skin.renderModelTranslation,
            nullptr,
            nullptr,
            nullptr,
            assetManager,
            true,
            modelChanged)) {
      changed = true;
      restage = true;
    }
    if (modelChanged) {
      // Invalidate the cached skin shape so the stage reloads it.
      skin.shape = {};
      changed = true;
      restage = true;
    }
  }

  if (changed) {
    if (restage) {
      RestagePrefab();
    }
    _prefabAsset->SetDirty(true);
    GetUndoStack().MarkEdited();
  }
}

void PrefabEditor::ShowArticulatedLinkDetails(int actorIndex, int linkIndex) {
  auto& actor = *ArticulatedActorAt(_prefabAsset->GetPrefab().actors, actorIndex);
  if (linkIndex < 0 || linkIndex >= static_cast<int>(actor.links.size())) {
    return;
  }
  AssetManager const& assetManager = _studio->GetAssetManager();

  bool changed = false;
  bool modelChanged = false;
  int reparentNewParent = superdex::robotics::kIndexNone;

  bool const isRoot = actor.links[linkIndex].parentLink == superdex::robotics::kIndexNone;
  if (linkIndex < static_cast<int>(actor.joints.size())) {
    char const* jointLabel = isRoot ? "World Joint" : "Joint";
    if (ImGui::CollapsingHeader(jointLabel, ImGuiTreeNodeFlags_DefaultOpen)) {
      ImGui::PushID("Joint");
      changed |= ImGui::ArticulatedJointEditor(actor.joints[linkIndex], isRoot);
      ImGui::PopID();
    }
  }
  if (!isRoot) {
    int const numLinks = static_cast<int>(actor.links.size());
    std::vector<bool> isDescendant(numLinks, false);
    isDescendant[linkIndex] = true;
    for (int i = linkIndex + 1; i < numLinks; ++i) {
      int const p = actor.links[i].parentLink;
      if (p >= 0 && p < numLinks && isDescendant[p]) {
        isDescendant[i] = true;
      }
    }
    int const currentParent = actor.links[linkIndex].parentLink;
    char const* const previewName = (currentParent >= 0 && currentParent < numLinks)
        ? actor.links[currentParent].name.c_str()
        : "";
    if (ImGui::BeginCombo("Parent", previewName)) {
      for (int j = 0; j < numLinks; ++j) {
        if (isDescendant[j]) {
          continue;
        }
        bool const isSelected = (j == currentParent);
        if (ImGui::Selectable(actor.links[j].name.c_str(), isSelected) && j != currentParent) {
          reparentNewParent = j;
        }
        if (isSelected) {
          ImGui::SetItemDefaultFocus();
        }
      }
      ImGui::EndCombo();
    }
  }
  if (ImGui::CollapsingHeader("Link", ImGuiTreeNodeFlags_DefaultOpen)) {
    ImGui::PushID("Link");
    // Nested soft actors name their links, so a rename applies only once committed, and only to a
    // free name: typing through another link's name must not merge their nested soft actors.
    auto& actors = _prefabAsset->GetPrefab().actors;
    auto const nameIsFree = [&](int owner, std::string_view name) {
      return !name.empty() &&
          IsNestedSoftActorNameFree(
              MakeConstSpan(ArticulatedActorAt(actors, owner)->links),
              NestedSoftActorsAt(std::as_const(actors), owner),
              name);
    };
    std::string_view const typed(_linkNameEdit.buffer);
    _linkNameEdit.collides =
        typed != std::string_view(actor.links[linkIndex].name) && !nameIsFree(actorIndex, typed);
    // An edit ends after the selection moves on, so it applies to the actor it started on
    if (!_linkNameEdit.active) {
      _linkNameEditActor = actorIndex;
    }
    changed |= ImGui::ArticulatedLinkEditor(
        actor.links[linkIndex], _studio, assetManager, true, modelChanged, &_linkNameEdit);
    if (auto const commit = std::exchange(_linkNameEdit.commit, std::nullopt);
        commit && ArticulatedActorAt(actors, _linkNameEditActor) != nullptr) {
      auto& owner = *ArticulatedActorAt(actors, _linkNameEditActor);
      int const renamed = FindArticulatedLinkIndexByName(owner, mochi::DynamicString(commit->from));
      if (renamed != superdex::robotics::kIndexNone && nameIsFree(_linkNameEditActor, commit->to)) {
        owner.links[renamed].name = mochi::DynamicString(commit->to);
        for (auto& soft : NestedSoftActorsAt(actors, _linkNameEditActor)) {
          if (std::string_view(soft.link) == commit->from) {
            soft.link = mochi::DynamicString(commit->to);
          }
        }
        changed = true;
      }
    }
    ImGui::PopID();
  }

  if (modelChanged) {
    // Invalidate the cached link shape so the stage reloads geometry with the new model/scale.
    actor.links[linkIndex].shape = {};
    changed = true;
  }

  if (changed) {
    RestagePrefab();
    _prefabAsset->SetDirty(true);
    GetUndoStack().MarkEdited();
  }
  if (reparentNewParent != superdex::robotics::kIndexNone) {
    ReparentArticulatedLink(actorIndex, linkIndex, reparentNewParent);
  }
}

void PrefabEditor::ShowNestedPrefabDetails(int prefabIndex) {
  auto& ref = _prefabAsset->GetPrefab().prefabs[prefabIndex];
  AssetManager const& assetManager = _studio->GetAssetManager();

  // Every edit in this panel affects the staged reference (name map, referenced prefab, pose), so
  // `restage` is set alongside `changed`; the split is kept for consistency with the other panels.
  bool changed = false;
  bool restage = false;

  ImGui::SeparatorText("General");
  ImGui::LabelText("Type", "%s", "Nested Prefab");
  bool const nameCollides =
      TopLevelNameCollides(FallbackName(kNestedPrefix, ref.name, prefabIndex));
  bool const renamed = ImGui::NameInputWithCollisionCheck("Name", ref.name, nameCollides);
  changed |= RenameActorInConstraints(std::string_view(ref.name), nameCollides);
  if (renamed) {
    changed = true;
    // The staged actor is keyed by name (used for simulation sync), so a rename must restage.
    restage = true;
  }

  ImGui::SeparatorText("Prefab");
  bool const pathChanged =
      ImGui::AssetSlot("Prefab", ref.path, assetManager, _studio, AssetType::MochiPrefab, true);
  if (pathChanged) {
    // Drop the cached nested prefab so RestagePrefab reloads the new reference from disk.
    ref.prefab = nullptr;
    if (!ref.path.empty()) {
      // Load the referenced prefab (and, transitively, its models) so staging can render it
      // immediately, mirroring the preload MochiPrefabAsset::Create performs for nested references.
      _studio->GetAssetManager().LoadMochiPrefabAsset(mochi::Path{std::string(ref.path)});
    }
    // Re-register our references so the newly-referenced prefab (and its models) stay loaded;
    // otherwise the nested reference renders nothing until the prefab is reloaded manually.
    _studio->GetAssetManager().ResyncReferencer(_prefabAsset);
    changed = true;
    restage = true;
  }

  ImGui::SeparatorText("Transform");
  if (ImGui::DragTransformRT("Transform", ref.rotation, ref.translation)) {
    changed = true;
    restage = true;
  }
  if (ImGui::DragReal("Scale", &ref.scale, 0.01f, 0.0f, 0.0f, "%.4f")) {
    changed = true;
    restage = true;
  }

  if (changed) {
    if (restage) {
      RestagePrefab();
    }
    _prefabAsset->SetDirty(true);
    GetUndoStack().MarkEdited();
  }
}

bool PrefabEditor::TopLevelNameCollides(std::string const& name) const {
  // Top-level actor names share a namespace (a duplicate name collides in the staged scene's name
  // map). More than one top-level actor resolving to `name` means a conflict.
  auto const names = CollectTopLevelNames();
  return std::count(names.begin(), names.end(), name) > 1;
}

} // namespace superdex::studio
