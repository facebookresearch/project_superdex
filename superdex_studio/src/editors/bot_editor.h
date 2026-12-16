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

#include "editors/asset_editor.h"
#include "editors/bot_editor_contact.h"
#include "editors/bot_editor_control.h"
#include "editors/constrained_nodes_edits.h"
#include "io/glb_export.h"
#include "rendering/bot_visualization.h"
#include "rendering/scene_stage.h"
#include "rendering/stats.h"
#include "rendering/viewport.h"
#include "simulation/deformable_actor_sim_sync.h"
#include "simulation/mochi_async_scene.h"
#include "simulation/physics_drag_controller.h"
#include "simulation/skin_sim_sync.h"
#include "ui/imgui_widgets.h"
#include "ui/reorderable_list.h"

#include <superdex_robotics/superdex_robotics.h>

#include <mochi_renderer/buffer.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace superdex::studio {

// Returns the valid link names present in the mod bot after applying modifications [0, modIndex).
// Used to populate parent/target link dropdowns for the modification at position modIndex.
mochi::DynamicArray<mochi::DynamicString> LinkNamesUpToMod(
    superdex::robotics::ModBotPrefab const& modBotPrefab,
    superdex::robotics::IBotLoader const& loader,
    int modIndex);

class BotAsset;
class SuperDexStudio;

class BotEditor : public AssetEditor {
 public:
  //------------------------------------------------------------------------------------------------
  // AssetEditor
  //------------------------------------------------------------------------------------------------

  BotEditor(SuperDexStudio* studio, BotAsset* asset);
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
  //------------------------------------------------------------------------------------------------
  // Undo/Redo
  //------------------------------------------------------------------------------------------------

  std::string TakeUndoSnapshot() const;
  void RestoreUndoSnapshot(std::string const& json, int selectionIndex);
  int GetUndoSelectionIndex() const;

  //------------------------------------------------------------------------------------------------
  // Bot Instance
  //------------------------------------------------------------------------------------------------

  void RestageBot();
  void AddBotLink(int iLink);
  void DeleteBotLink(int iLink);
  void ReparentBotLink(int linkIdx, int newParentIdx, bool preserveWorldTransform = true);
  // Renames a link and every reference to it by name (contact overrides, skin link lists, skin bone
  // bindings). The rebuild re-sorts sibling links by name, so the selection follows its link by
  // name. No-op for an empty or unchanged name, or one another link or the skin (bot name) uses.
  void RenameBotLink(int linkIdx, std::string const& newName);

  //------------------------------------------------------------------------------------------------
  // Viewport
  //------------------------------------------------------------------------------------------------

  void DrawBotVisualizations(mochi_renderer::Scene* renderScene) const;
  void OnSceneSelectionChanged(std::vector<mochi_renderer::SceneObject*> const& objects);

  //------------------------------------------------------------------------------------------------
  // Mochi Scene
  //------------------------------------------------------------------------------------------------

  bool CanSimulate() const;
  void CreatePhysicsActors(mochi::Scene* scene);
  void DestroyPhysicsActors(mochi::Scene* scene);
  mochi::CallbackHandle RegisterPreStepCallback(mochi::AsyncScene* scene);
  mochi::CallbackHandle RegisterPostStepCallback(mochi::AsyncScene* scene);
  void OnStopPhysics();
  void SyncFromPhysics();

  //------------------------------------------------------------------------------------------------
  // ImGui
  //------------------------------------------------------------------------------------------------

  void ShowBotHierarchyWindow(bool* open);
  void ShowBotTreeSettingsCog();
  ImGuiWindowFlags GetBotWindowFlags() const;
  void ShowBotDetailsWindow(bool* open);
  // The Details window: the selected item's editors. A link added by a mod bot's modification
  // shows that modification's.
  void ShowDetailsWindow(bool* open);
  // The modification of a mod bot that adds hierarchy item `name` (a link, a nested soft actor or
  // the skin), or kIndexNone for an item of its base bot or of a bot that is not a mod bot.
  int ItemMod(std::string_view name);
  // Whether hierarchy item `name` is edited in this bot: every item of a writable bot that is not a
  // mod bot, and the items a writable mod bot's own modifications add. The others show greyed.
  bool IsEditableItem(std::string_view name);
  // The selected nested soft actor, or null.
  mochi::prefab::NestedSoftActorPrefab* SelectedNestedSoftActor();
  void SelectNestedSoftActor(int softIndex);
  void SelectSkin();
  // Nested soft actor `softIndex` as the bot edits it: the bot's own on a plain bot, else the
  // body of the last enabled AttachNestedSoftActor mod of its name (its index in `modIndex`), or
  // null when a referenced bot adds it.
  mochi::prefab::NestedSoftActorPrefab* EditableNestedSoftActor(
      int softIndex,
      int* modIndex = nullptr);
  // The AttachSkin mod a mod bot edits: its first enabled one, else its first one, else kIndexNone.
  int FindSkinModIndex();
  // The skin the editor edits: that mod's, or a non-mod bot's own; null if none.
  mochi::prefab::ArticulatedSkinPrefab* EditableSkin();
  // Applies an edit of the nested soft actors, of the bot or of its mods.
  void ApplyNestedSoftActorChange(bool referencesChanged);
  // Renames nested soft actor `from` to `to` in the contact overrides, and a mod bot's link
  // overrides.
  void RenameNestedSoftActorOverrides(std::string_view from, std::string_view to);
  // Removes a mod bot's contact and link overrides of nested soft actor `name` once no mod adds one
  // of that name. A plain bot's rebuild prunes them.
  void RemoveNestedSoftActorOverrides(std::string_view name);
  // The bot's skin as the last hierarchy row.
  void ShowSkinRow();
  void ShowNestedSoftActorRows(
      int linkIndex,
      float indent,
      bool editable,
      int& softToDuplicate,
      int& softToDelete);
  // The details and Constrained Nodes section of the selected nested soft actor, which must be
  // editable (see EditableNestedSoftActor).
  void ShowNestedSoftActorDetails();
  // The Constrained Nodes section of the selected nested soft actor (see ConstrainedNodesEdits).
  void ShowConstrainedNodes();
  // Calls `fn` with the bot without skin and nested soft actors built in a scratch scene at the
  // zero pose.
  void WithScratchBot(
      mochi::Error& error,
      std::function<void(mochi::Scene const&, mochi::Actor const&)> const& fn);
  void DrawConstrainedNodes();
  bool HasPendingEdits() override;
  // Each nested soft actor's constrained node key and model path.
  std::map<std::string, std::string> ConstrainedNodesUsers();
  // Adds the nested soft actor the Add Nested Soft Actor popup picks (opened for
  // `linkToAddSoftTo`), or duplicates or deletes a nested soft actor. Returns whether it added,
  // duplicated or deleted a nested soft actor.
  bool ApplyNestedSoftActorEdits(int linkToAddSoftTo, int softToDuplicate, int softToDelete);
  // The editors of the skin, which must be editable (see EditableSkin).
  void ShowBotSkinSection();
  // Adds a skin: an AttachSkin mod on a mod bot.
  void AddSkin();
  void ApplyBotParamsEdit();
  bool ShowBotJointEditorWidgets(superdex::robotics::BotJointPrefab& joint, bool isRoot);
  bool ShowBotLinkEditorWidgets(
      superdex::robotics::BotLinkPrefab& link,
      AssetManager const& assetManager,
      bool acceptDragDropPayload,
      bool& modelChanged,
      ImGui::DeferredNameEdit* nameEdit = nullptr);
  // The Joint and Link sections of a link and the joint entering it.
  bool ShowLinkAndJointEditors(
      superdex::robotics::BotLinkPrefab& link,
      superdex::robotics::BotJointPrefab& joint,
      bool isRoot,
      bool acceptDragDropPayload,
      bool& modelChanged,
      ImGui::DeferredNameEdit* nameEdit = nullptr);
  bool ShowBotPrefabEditorWidgets(superdex::robotics::BotPrefab& botPrefab);
  // The body of modification `modIndex` of `modBotPrefab`'s card.
  bool ShowModificationEditor(
      superdex::robotics::ModBotPrefab& modBotPrefab,
      int modIndex,
      AssetManager const& assetManager);
  // Applies an edit of a mod bot's modifications.
  void ApplyModsEdit();
  bool ShowModBotPrefabEditorWidgets(
      superdex::robotics::ModBotPrefab& modBotPrefab,
      AssetManager const& assetManager);
  void SyncModRows(mochi::DynamicArray<superdex::robotics::BotMod> const& mods);
  // Mod bot recipe build status. ComputeFirstFailingModIndex sets outIsBuildError
  // to distinguish a hard build failure (chain stops; mods below have no effect)
  // from a validation failure (chain completes but the built bot is invalid).
  int ComputeFirstFailingModIndex(
      superdex::robotics::ModBotPrefab const& params,
      bool& outIsBuildError);
  bool RecomputeModBuildStatus();
  // Link `linkIndex` as the bot edits it: the bot's own on a plain bot, else the link of the
  // AttachLink or ReplaceLink mod that adds it, or null.
  superdex::robotics::BotLinkPrefab* EditableLink(int linkIndex);
  // A table of the links (and, `withSofts`, the nested soft actors) with a checkbox for a flag. An
  // item the bot edits sets the flag itself; an inherited one takes a link override of this mod
  // bot, shown like an overridden contact pair.
  void ShowItemFlagTable(
      char const* flagLabel,
      bool superdex::robotics::BotLinkPrefab::* linkFlag,
      std::optional<bool> superdex::robotics::BotLinkOverride::* overrideFlag,
      bool withSofts);
  // Bot Contact
  void ShowBotContactWindow(bool* open);
  // Bot Rendering
  void ShowBotRenderingWindow(bool* open);
  // Bot Transmissions
  void ShowBotTransmissionsWindow(bool* open);

  //------------------------------------------------------------------------------------------------
  // Batch Rename Links & Joints
  //------------------------------------------------------------------------------------------------

  // Nested batch-rename UI state, specialized for renaming a bot's link and joint names. The
  // transform params, input controls, and preview table are shared via <ui/imgui_widgets.h>; the
  // entry gathering, name-uniqueness validation, and data-model apply stay here.
  struct BatchRenameState {
    bool open = false;
    // Single input set shared by both tabs, so switching tabs preserves the settings.
    BatchRenameParams inputs;
    // Snapshot of the renameable names, refreshed on open and after each apply.
    std::vector<std::string> linkNames;
    std::vector<std::string> jointNames;
  };
  // Snapshot the current renameable link/joint names and request the modal to open.
  void OpenBatchRenameLinksJointsModal();
  // Refresh the link/joint name snapshots from the live bot/mod-bot data.
  void SnapshotBatchRenameNames();
  // Pumped once per frame; renders the modal, computes previews, validates, and applies.
  void ShowBatchRenameLinksJointsModal();
  // Renders the active tab's inputs and its live old->new preview table.
  void ShowBatchRenameTabContents(
      BatchRenameParams& inputs,
      std::vector<std::string> const& originalNames);
  // Applies the active category (links or joints) to the live bot/mod-bot data, then rebuilds.
  void ApplyBatchRename(bool applyLinks);
  // Computes new names for every entry and flags invalid rows (empty or duplicate within the
  // category). Returns the number of names that changed.
  static int ComputeBatchRenamePreview(
      std::vector<std::string> const& originalNames,
      BatchRenameParams const& inputs,
      std::vector<std::string>& outNewNames,
      std::vector<bool>& outRowInvalid);

  //------------------------------------------------------------------------------------------------
  // Export Skeletal GLB
  //------------------------------------------------------------------------------------------------

  struct GlbExportState {
    bool open = false;
    GlbExportOptions options;
    bool requestExport = false;
  };
  // Reset the options to their defaults and request the modal to open.
  void OpenExportSkeletalGlbModal();
  // Shows the modal for .glb export with customization options
  void ShowExportSkeletalGlbModal();

 private:
  // target asset
  BotAsset* _botAsset = nullptr;
  // render scene state
  std::unique_ptr<Viewport> _viewport;
  SceneStage _stage;
  // The stage's render and collision stats, taken after each staging at the rest pose.
  StageStats _stageStats;
  StageType _stageType = StageType::RenderModelOnly;
  // Draw the rigid links the bot's skin covers, which are hidden by default behind the skin.
  bool _showSkinCoveredLinks = false;
  // physics scene state
  MochiAsyncScene _mochiScene;
  superdex::robotics::Bot* _bot = nullptr;
  std::unique_ptr<PhysicsDragController> _dragController;
  struct SimData {
    std::vector<std::string> linkNames;
    std::vector<mochi::TransformRT> linkTransforms;
    mochi::DynamicArray<float> transmissionDisplacements;
    // Per-step deformed skin surface (0 or 1 entry), applied to the staged "Skin" dynamic mesh.
    std::vector<DeformableMeshUpdate> deformableMeshUpdates;
    // Per-step skin joint poses (0 or 1 entry), applied to the staged skin's GPU-skinned render
    // model. Carries the per-link world transforms in nested-link (== GLB joint) order.
    std::vector<SkinnedPoseUpdate> skinnedPoseUpdates;
  };
  mochi_renderer::ProducerConsumerBuffer<SimData> _simData;
  // Mirrors the simulated skin into the staged one while simulating a bot that has a skin.
  std::optional<SkinSimSync> _skinSync;
  // Mirrors the simulated nested soft actors into their staged meshes.
  std::vector<DeformableActorSimSync> _softSyncs;
  // UI state
  int _selectedBotLinkIndex = -1;
  // The selected nested soft actor (in BotPrefab::nestedSoftActors), and its name, which it follows
  // across rebuilds.
  int _selectedSoft = -1;
  std::string _selectedSoftName;
  // Whether the skin is selected, when no link or nested soft actor is.
  bool _selectedSkin = false;
  // Each hierarchy item a mod bot's modifications add, with its modification (see ItemMod).
  std::optional<std::map<std::string, int, std::less<>>> _itemMods;
  // Keyed by nested soft actor name
  ConstrainedNodesEdits _constrainedNodes{_studio};
  // The link the Add Nested Soft Actor popup adds to, and the Mochi model it picked.
  std::string _addSoftLink;
  mochi::DynamicString _addSoftShape;
  // The Details Name field; a rename is applied when the field loses focus (see
  // RenameBotLink), not per keystroke.
  ImGui::DeferredNameEdit _linkNameEdit;
  // The Bot Details Name field; renamed on focus loss so skin contact overrides follow the name.
  ImGui::DeferredNameEdit _botNameEdit;
  ImGui::DeferredNameEdit _softNameEdit;
  bool _forceLinkFocus = false;
  // Index of the first mod bot modification that fails to build, or
  // superdex::robotics::kIndexNone when the recipe builds and validates cleanly. Cached;
  // recomputed only when the recipe is edited (never per-frame).
  int _firstFailingModIndex = superdex::robotics::kIndexNone;
  // Whether the failure at _firstFailingModIndex is a hard build failure (which
  // stops the modification chain, so mods below are dimmed). False for a
  // validation failure, where subsequent mods still take effect.
  bool _firstFailingIsBuildError = false;
  // Error/issue message from the failing modification (shown on its card).
  mochi::DynamicString _modBuildError;
  // UI state of one modification card, parallel to ModBotPrefab::modifications (see SyncModRows).
  struct ModRowState {
    uint64_t id = 0; // stable, nonzero; follows the modification across reorders
    bool collapsed = true;
    // The modification's type (variant index) and name as of the last frame, to re-pair rows.
    std::size_t kind = 0;
    mochi::DynamicString name;
  };
  std::vector<ModRowState> _modRows;
  uint64_t _nextModRowId = 1;
  DragReorderState _modDrag;
  // bot visualization visibility, toggled from the viewport Show menu. Appearance lives in
  // AppSettings::botVisualization.
  BotVisualizationFlags _botVizFlags;
  mochi::DynamicArray<float> _transmissionDisplacements;
  mochi::DynamicArray<bool> _linearTransmissionExpanded;
  mochi::DynamicArray<bool> _spatialTendonExpanded;
  // bot control window data
  BotControl _botControl;
  // bot contact window data
  BotContactEstimator _contactEstimator;
  // Each nested soft actor's default contact with each link (see
  // ComputeNestedSoftActorContactDefaults)
  std::optional<mochi::DynamicArray<mochi::DynamicArray<bool>>> _softContactDefaults;
  // batch rename dialog state
  BatchRenameState _batchRename;
  // export skeletal GLB dialog state
  GlbExportState _glbExport;
};

} // namespace superdex::studio
