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

#include "assets/prefab_constraints.h"
#include "editors/asset_editor.h"
#include "editors/constrained_nodes_edits.h"
#include "editors/prefab_hierarchy.h"
#include "rendering/scene_stage.h"
#include "rendering/stats.h"
#include "simulation/mochi_async_scene.h"
#include "simulation/physics_drag_controller.h"
#include "simulation/prefab_sim_sync.h"
#include "ui/imgui_widgets.h"

#include <mochi_physics/utils/mochi_prefab.h>

#include <array>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

namespace superdex::studio {

// Find an articulated link by name; returns its index or kIndexNone if absent.
int FindArticulatedLinkIndexByName(
    mochi::prefab::ArticulatedActorPrefab const& actor,
    mochi::DynamicString const& name);

class MochiPrefabAsset;

class PrefabEditor : public AssetEditor {
 public:
  //------------------------------------------------------------------------------------------------
  // AssetEditor
  //------------------------------------------------------------------------------------------------

  PrefabEditor(SuperDexStudio* studio, MochiPrefabAsset* asset);
  void Initialize() override;
  void OnHandleInputs() override;
  void OnRender(Renderer const* renderer) override;
  void Shutdown() override;
  void OnActivate() override;
  void OnDeactivate() override;
  void Refresh() override;
  void ShowTabContents() override;
  static std::vector<WindowDeclaration> GetDefaultWindows();
  std::vector<WindowDeclaration> GetAuxiliaryWindows() const override;
  void ShowAuxiliaryWindows() override;
  void ShowMainMenuItems() override;
  bool CanUndoRedo() const override;
  void ApplySceneViewSettings(mochi_renderer::SceneViewSettings const& viewSettings) override;
  void OnAppSettingsChanged(AppSettings const& settings) override;
  Viewport* GetViewport() override {
    return _viewport.get();
  }
  MochiAsyncScene* GetSimulation() override {
    return &_mochiScene;
  }

 private:
  // Identifies the currently selected hierarchy item.
  struct Selection {
    enum class Kind {
      None,
      Rigid,
      ArticulatedActor,
      ArticulatedLink,
      NestedPrefab,
      Soft,
      Rod,
      Shell,
      Constraint,
      NestedSoftActor
    };
    Kind kind = Kind::None;
    int actorIndex = -1;
    // Articulated link index (ArticulatedLink, and its link of a NestedSoftActor)
    int linkIndex = -1;
    ConstraintRef constraint = {}; // Constraint only
    int softIndex = -1; // index in the actor's nested soft actors (NestedSoftActor only)
  };

  // Deferred structural edits collected while rendering the hierarchy, applied after the table is
  // built (mutating the prefab arrays mid-iteration would invalidate indices).
  struct HierarchyEdits {
    int rigidToDelete = -1;
    Selection deformableToDelete = {};
    int articulatedActorToDelete = -1;
    int nestedToDelete = -1;
    int addLinkActor = -1;
    int addLinkParent = -1;
    int delLinkActor = -1;
    int delLinkIndex = -1;
    Selection::Kind duplicateKind = Selection::Kind::None;
    int duplicateIndex = -1;
    // Group operations on the whole current multi-selection (deferred like the single-item edits).
    bool duplicateSelection = false;
    bool deleteSelection = false;
    bool createRigid = false;
    Selection::Kind createDeformable = Selection::Kind::None;
    bool createArticulated = false;
    bool createNested = false;
    bool pasteRequested = false;
    // Constraint edits: create one of this type (prefilled from `constraintContext`), or duplicate
    // / delete an existing one.
    mochi::ConstraintType createConstraint = mochi::ConstraintType::None;
    Selection constraintContext = {};
    std::optional<ConstraintRef> duplicateConstraint;
    std::optional<ConstraintRef> deleteConstraint;
    // Nested soft actor edits: the link whose "Add Nested Soft Actor..." was clicked, and whether
    // the popup that opened added one to _addSoftTarget.
    std::optional<Selection> duplicateSoft;
    std::optional<Selection> deleteSoft;
    std::optional<Selection> addSoftTo;
    bool addSoft = false;
  };

  // What the editor names and stages each deformable actor kind as.
  struct DeformableKind {
    Selection::Kind kind;
    StagedActorSource source;
    // Of an unnamed actor's display name (see FallbackName).
    std::string_view fallbackPrefix;
    // The actor's Type, and the base of a new actor's name.
    char const* label;
    char const* clipboardTag;
  };
  static constexpr std::array<DeformableKind, 3> kDeformableKinds{{
      {Selection::Kind::Soft, StagedActorSource::Soft, kSoftPrefix, "Soft", "soft"},
      {Selection::Kind::Rod, StagedActorSource::Rod, kRodPrefix, "Rod", "rod"},
      {Selection::Kind::Shell, StagedActorSource::Shell, kShellPrefix, "Shell", "shell"},
  }};
  // The kDeformableKinds entry of `kind`, or null for other kinds.
  static DeformableKind const* FindDeformableKind(Selection::Kind kind);
  // Returns `fn` called with the prefab's array of `kind`'s deformable actors, or a
  // value-initialized result for other kinds.
  template <typename Prefab, typename Fn>
  static auto VisitDeformableActors(Prefab& prefab, Selection::Kind kind, Fn&& fn)
      -> decltype(fn(prefab.actors.soft)) {
    switch (kind) {
      case Selection::Kind::Soft:
        return fn(prefab.actors.soft);
      case Selection::Kind::Rod:
        return fn(prefab.actors.rod);
      case Selection::Kind::Shell:
        return fn(prefab.actors.shell);
      case Selection::Kind::None:
      case Selection::Kind::Rigid:
      case Selection::Kind::ArticulatedActor:
      case Selection::Kind::ArticulatedLink:
      case Selection::Kind::NestedPrefab:
      case Selection::Kind::Constraint:
      case Selection::Kind::NestedSoftActor:
        break;
    }
    return decltype(fn(prefab.actors.soft))();
  }

  //------------------------------------------------------------------------------------------------
  // Undo/Redo
  //------------------------------------------------------------------------------------------------

  std::string TakeUndoSnapshot() const;
  void RestoreUndoSnapshot(std::string const& json, int selectionIndex);
  int GetUndoSelectionIndex() const;

  //------------------------------------------------------------------------------------------------
  // Prefab Staging
  //------------------------------------------------------------------------------------------------

  void RestagePrefab();
  void SetRepresentationMode(StageType stageType);
  // Find the staged render object for a top-level prefab actor by source + index (and, for
  // articulated links, link index). Pass linkIndex < 0 to match any link.
  mochi_renderer::SceneObject*
  StagedObjectForSource(StagedActorSource source, int actorIndex, int linkIndex = -1) const;
  // The staged actor itself, or null.
  StagedActor const*
  StagedActorForSource(StagedActorSource source, int actorIndex, int linkIndex = -1) const;
  // A deformable actor's Rendering section: which mesh it is drawn with, and why its render model
  // is not drawn.
  void ShowDeformableRendering(StagedActorSource source, int actorIndex);

  //------------------------------------------------------------------------------------------------
  // Viewport
  //------------------------------------------------------------------------------------------------

  void OnSceneSelectionChanged(std::vector<mochi_renderer::SceneObject*> const& objects);
  std::optional<std::pair<mochi::TransformRT, mochi::Real3>> GetTransformGizmoTarget() const;
  // Apply an incremental transform delta (rotation/translation about the gizmo target) and per-axis
  // scale multiplier to every selected actor. Drives both single- and multi-selection: with one
  // selection the target is the actor itself, so the delta reproduces an absolute edit.
  void OnGizmoTransformDelta(mochi::TransformRT const& delta, mochi::Real3 const& scaleMul);
  // Map a staged scene object back to the hierarchy selection it belongs to (None if unmapped).
  Selection SelectionForObject(mochi_renderer::SceneObject* object) const;
  // The selection a hierarchy row stands for.
  static Selection ToSelection(PrefabHierarchyItem const& item);
  // The primary (last) selection, or nullptr when nothing is selected.
  Selection const* PrimarySelection() const;
  // Whether a top-level actor row of the given kind/index is part of the current selection.
  bool IsRowSelected(Selection::Kind kind, int actorIndex) const;
  // Replace the whole selection with a single item (or clear it for Kind::None), reset the range
  // anchor, and rebind the viewport's highlighted objects.
  void SetSingleSelection(Selection selection);
  // Rebind the viewport's selected/highlighted scene objects to the current `_selections`, without
  // re-entering the selection-changed callback.
  void SyncViewportSelection();
  // Handle a click on the flattened top-level row `rowIndex` selecting `sel`, honoring Ctrl
  // (toggle) and Shift (contiguous range from the anchor) modifiers; plain click replaces.
  void HandleTopLevelRowClick(int rowIndex, Selection const& sel);

  //------------------------------------------------------------------------------------------------
  // Mochi Scene
  //------------------------------------------------------------------------------------------------

  bool CanSimulate() const;
  AssetSceneOverrides GetAssetSceneOverrides() const;
  void CreatePhysicsActors(mochi::Scene* scene);
  void DestroyPhysicsActors(mochi::Scene* scene);
  mochi::CallbackHandle RegisterPostStepCallback(mochi::AsyncScene* scene);
  void OnStopPhysics();
  void SyncFromPhysics();

  //------------------------------------------------------------------------------------------------
  // ImGui
  //------------------------------------------------------------------------------------------------

  void ShowPrefabHierarchyWindow(bool* open);
  // A hierarchy row's right-click menu. Structural edits are deferred into `edits`.
  void ShowHierarchyRowMenu(Selection const& item, HierarchyEdits& edits);
  // The constraints the hierarchy lists under a row: those naming an actor, or on a link's joint.
  std::vector<ConstraintRef> HierarchyConstraints(Selection const& item) const;
  // Highlight a staged render object (if any) with the hierarchy hover color.
  void HighlightStagedObject(mochi_renderer::SceneObject* object);
  void ShowPrefabDetailsWindow(bool* open);
  void ShowDetailsWindow(bool* open);
  void ShowContactFilterWindow(bool* open);
  void ShowScenePrefabDetails();
  void ShowRigidActorDetails(int rigidIndex);
  // The details of the deformable actor `actor` of `kind`, the `index`th of its kind.
  template <typename ActorPrefab>
  void ShowDeformableActorDetails(Selection::Kind kind, int index, ActorPrefab& actor);
  void ShowArticulatedActorDetails(int actorIndex);
  void ShowArticulatedLinkDetails(int actorIndex, int linkIndex);
  // The nested soft actor a NestedSoftActor selection names, or null.
  mochi::prefab::NestedSoftActorPrefab* NestedSoftActorAt(Selection const& selection);
  // Selects nested soft actor `soft` and opens the Nested Soft Actors window.
  void SelectNestedSoftActor(Selection const& soft);
  void ShowNestedSoftActorRow(Selection const& soft, bool simulating, HierarchyEdits& edits);
  void ShowNestedSoftActorsWindow(bool* open);
  // Opens the Add Nested Soft Actor popup for `edits.addSoftTo`, and sets `edits.addSoft` when it
  // adds.
  void ShowAddNestedSoftActorPopup(HierarchyEdits& edits);
  void ShowNestedSoftActorDetails(Selection const& soft);
  // The Constrained Nodes section of nested soft actor `soft` (see ConstrainedNodesEdits).
  void ShowConstrainedNodes(Selection const& soft);
  // Calls `fn` with the articulation of nested soft actor `soft` alone, without its skin and nested
  // soft actors, instantiated in a scratch scene at the zero pose.
  void WithScratchArticulation(
      Selection const& soft,
      mochi::Error& error,
      std::function<void(mochi::Scene const&, mochi::Actor const&)> const& fn);
  void DrawConstrainedNodes();
  bool HasPendingEdits() override;
  // Each nested soft actor's constrained node key and model path.
  std::map<std::string, std::string> ConstrainedNodesUsers() const;
  // Applies a nested soft actor edit of `edits`. Returns whether an edit was applied.
  bool ApplyNestedSoftActorEdits(HierarchyEdits const& edits);
  void ShowNestedPrefabDetails(int prefabIndex);

  //------------------------------------------------------------------------------------------------
  // Constraints (prefab_editor_constraints.cpp)
  //------------------------------------------------------------------------------------------------

  // The cog at the top right of the hierarchy and its settings menu.
  void ShowHierarchySettingsCog();
  // "+ Actor" / "+ Constraint" buttons at the top of the hierarchy.
  void ShowHierarchyToolbar(bool simulating, HierarchyEdits& edits, bool withActorButton);
  // Menu items that create each actor kind / constraint type (inside an open menu or popup).
  static void ShowCreateActorMenuItems(HierarchyEdits& edits);
  void ShowCreateConstraintMenuItems(Selection const& context, HierarchyEdits& edits);
  // The Constraints tab of the hierarchy: one row per constraint.
  void ShowConstraintsTable(bool simulating, HierarchyEdits& edits);
  // One constraint row (in the Constraints tab, or under the link or actor it constrains).
  void ShowConstraintRow(
      ConstraintRef ref,
      char const* name,
      char const* type,
      bool simulating,
      HierarchyEdits& edits);
  // The prefab name of top-level actor `index` of `kind` (empty for other kinds).
  std::string_view PrefabActorName(Selection::Kind kind, int index) const;
  // Applies the deferred constraint edits in `edits`. Returns true if it applied one.
  bool ApplyConstraintEdits(HierarchyEdits const& edits);
  void ShowConstraintDetails(ConstraintRef ref);
  // Appends a constraint of `type`, attached to what `context` selects (or the first suitable
  // actors), selects it and records an undo step.
  void CreateConstraint(mochi::ConstraintType type, Selection const& context);
  // Duplicate / delete one constraint, update the selection and record an undo step.
  void DuplicateConstraintAndSelect(ConstraintRef ref);
  bool DeleteConstraint(ConstraintRef ref);
  // Call right after an actor's name input: once the rename is committed, renames the actor in the
  // constraints and contacts that reference it. Returns true if it renamed any constraint.
  bool RenameActorInConstraints(std::string_view name, bool collides);
  void DrawConstraints();
  // Highlights the staged actors `ref` references (on hierarchy hover).
  void HighlightConstraintActors(ConstraintRef ref);
  ConstraintActorIndex BuildConstraintActorIndex() const;

  //------------------------------------------------------------------------------------------------
  // Structural edits
  //------------------------------------------------------------------------------------------------

  // Adds a link named after @p baseName, unique among the links and the nested soft actors
  // @p softs of @p actor, under link @p parentIdx. Returns its index, or -1.
  static int AddArticulatedLink(
      mochi::prefab::ArticulatedActorPrefab& actor,
      mochi::Span<mochi::prefab::NestedSoftActorPrefab const> softs,
      int parentIdx,
      std::string_view baseName);
  static void ShiftArticulatedActorSelections(
      std::vector<Selection>& selections,
      Selection const& added);
  // Returns each joint's new index (negative for removed joints), or an empty map when nothing
  // was removed. Removes the constraints of the nested soft actors dropped with the links.
  static std::vector<int> RemoveArticulatedLinkAndDescendants(
      mochi::prefab::ScenePrefab& prefab,
      int actorIndex,
      int linkIdx);
  void ReparentArticulatedLink(
      int actorIndex,
      int linkIdx,
      int newParentIdx,
      bool preserveWorldTransform = true);

  void CreateRigidActor();
  void CreateDeformableActor(Selection::Kind kind);
  void CreateArticulatedActor();
  void CreateNestedPrefab();

  //------------------------------------------------------------------------------------------------
  // Clipboard (copy / paste / duplicate)
  //------------------------------------------------------------------------------------------------

  // Build the tagged-JSON clipboard block for one top-level actor ("<prefix><tag>\n<json>"), or an
  // empty string for an invalid/uncopyable selection. Shared by the single and group copy paths.
  std::string BuildActorClipboardBlock(Selection::Kind kind, int actorIndex) const;
  // Serialize the given top-level actor to the system clipboard as tagged reflected JSON. An
  // ArticulatedLink selection copies its owning articulated actor. No-op for None.
  void CopyActorToClipboard(Selection::Kind kind, int actorIndex) const;
  // Serialize every currently-selected top-level actor to the system clipboard (multi-actor
  // envelope; a single selection uses the same format as CopyActorToClipboard so it round-trips).
  void CopySelectionToClipboard() const;
  // Append a deep copy of the given top-level actor (with a unique name) and select it.
  void DuplicateActor(Selection::Kind kind, int actorIndex);
  // Append a deep copy of the given top-level actor (with a unique name) without restaging or
  // pushing undo; returns the new copy's selection, or None if the source was invalid. Shared by
  // DuplicateActor and DuplicateSelection.
  std::optional<Selection> DuplicateActorNoCommit(Selection::Kind kind, int actorIndex);
  // Duplicate every currently-selected top-level actor and select the copies. Pushes one undo entry
  // when commitUndo is true (discrete Ctrl+D / context-menu duplicate). Pass false for the alt+drag
  // path: it only marks the prefab edited so the drag's release-time snapshot merges the duplicate
  // and the move into a single undo entry.
  void DuplicateSelection(bool commitUndo = true);
  // Delete every currently-selected item (top-level actors, or a single articulated link) in one
  // undo entry. Returns true if anything was deleted.
  bool DeleteSelection();
  // Append a top-level actor parsed from clipboard JSON (if it holds a valid tagged actor).
  void PasteFromClipboard();

  //------------------------------------------------------------------------------------------------
  // Utils
  //------------------------------------------------------------------------------------------------

  std::string SelectedActorDisplayName() const;
  std::string MakeUniquePrefabActorName(std::string_view base) const;
  // Resolve every top-level actor's display name (its own name, or a "<Kind>_<index>" fallback when
  // unnamed) in hierarchy order. Shared so name-uniqueness and collision checks agree.
  std::vector<std::string> CollectTopLevelNames() const;
  bool TopLevelNameCollides(std::string const& name) const;

 private:
  // target asset
  MochiPrefabAsset* _prefabAsset = nullptr;
  // render scene state
  std::unique_ptr<Viewport> _viewport;
  SceneStage _stage;
  // The stage's render and collision stats, taken after each staging at the rest pose.
  StageStats _stageStats;
  StageType _stageType = StageType::RenderModelFallbackToMochiModel;
  // Draw every rod's element frame axes (viewport Show menu).
  bool _showRodFrameAxes = false;
  // physics scene state
  MochiAsyncScene _mochiScene;
  PrefabSimSync _simSync;
  std::unique_ptr<PhysicsDragController> _dragController;
  // UI state
  // Ordered multi-selection of hierarchy items; back() is the primary/active item. Top-level actor
  // rows (rigid, deformable, articulated actor, nested prefab) support multi-select; articulated
  // links are always single-select.
  std::vector<Selection> _selections;
  // Row index (into `_hierarchy.GetRows()`) anchoring Shift-range selection; -1 when unset.
  int _selectionAnchorRow = -1;
  PrefabHierarchy _hierarchy;
  // One-shot flag: show the Actors tab of the hierarchy (set on viewport pick).
  bool _focusActorsTab = false;
  // Draw every constraint (Show > Constraints), not just the selected and hovered one.
  bool _showAllConstraints = false;
  // Constraint row under the mouse this frame (set by the hierarchy, drawn by OnRender).
  std::optional<ConstraintRef> _hoveredConstraint;
  // The link the Add Nested Soft Actor popup adds to, and the Mochi model it picked.
  Selection _addSoftTarget;
  mochi::DynamicString _addSoftShape;
  // The actors constraint fields can name, rebuilt each frame.
  ConstraintActorIndex _constraintActorIndex;
  // Constraints tab rows (description, constraint), reused across frames.
  std::vector<std::pair<std::string, ConstraintRef>> _constraintRowsScratch;
  // An actor's name when its name input was activated (see RenameActorInConstraints).
  std::string _renameStartName;
  // A nested soft actor's name when its name input was activated.
  ImGui::DeferredNameEdit _softNameEdit;
  // Keyed by "<actor>/<nested soft actor>"
  ConstrainedNodesEdits _constrainedNodes{_studio};
  // The selected articulated link's name edit, applied when it is committed.
  ImGui::DeferredNameEdit _linkNameEdit;
  int _linkNameEditActor = 0; // the articulated actor whose link _linkNameEdit renames
};

} // namespace superdex::studio
