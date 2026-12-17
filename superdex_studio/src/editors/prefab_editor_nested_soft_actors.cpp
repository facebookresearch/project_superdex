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

#include "app/app.h"
#include "assets/asset_manager.h"
#include "assets/mochi_model_asset.h"
#include "assets/mochi_prefab_asset.h"
#include "editors/nested_soft_actors.h"
#include "editors/prefab_editor.h"
#include "ui/imgui_widgets.h"

#include <mochi_core/utils/defer.h>

#include <algorithm>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace superdex::studio {

// The key of nested soft actor @p soft of @p actor in PrefabEditor::_constrainedNodes.
static std::string ConstrainedNodesKey(
    mochi::prefab::ArticulatedActorPrefab const& actor,
    mochi::prefab::NestedSoftActorPrefab const& soft) {
  return std::string(actor.name) + "/" + std::string(soft.name);
}

mochi::prefab::NestedSoftActorPrefab* PrefabEditor::NestedSoftActorAt(Selection const& selection) {
  auto const softs = NestedSoftActorsAt(_prefabAsset->GetPrefab().actors, selection.actorIndex);
  return selection.softIndex >= 0 && selection.softIndex < isize(softs)
      ? &softs[selection.softIndex]
      : nullptr;
}

void PrefabEditor::SelectNestedSoftActor(Selection const& soft) {
  SetSingleSelection(soft);
  _studio->GetWindowVisible("Nested Soft Actors") = true;
  ImGui::SetWindowFocus("Nested Soft Actors");
}

void PrefabEditor::ShowNestedSoftActorRow(
    Selection const& soft,
    bool simulating,
    HierarchyEdits& edits) {
  Selection const* const primary = PrimarySelection();
  bool const selected = primary && primary->kind == Selection::Kind::NestedSoftActor &&
      primary->actorIndex == soft.actorIndex && primary->softIndex == soft.softIndex;
  int const staged = _stage.FindNestedSoftActor(soft.actorIndex, soft.softIndex);
  bool const hidden = staged >= 0 && _stage.GetActors()[staged].hidden;
  ImGui::NestedSoftActorRowEdits const row = ImGui::NestedSoftActorRow(
      *NestedSoftActorAt(soft),
      soft.softIndex,
      selected,
      0.0f,
      !simulating,
      true,
      staged >= 0 ? &hidden : nullptr);
  if (row.select) {
    SelectNestedSoftActor(soft);
  }
  if (row.duplicate) {
    edits.duplicateSoft = soft;
  }
  if (row.remove) {
    edits.deleteSoft = soft;
  }
  if (row.toggleHidden) {
    _stage.SetActorHidden(staged, !hidden);
  }
}

void PrefabEditor::ShowNestedSoftActorsWindow(bool* open) {
  ImGui::Begin("Nested Soft Actors", open);
  _constrainedNodes.Keep(ConstrainedNodesUsers());
  auto const& actors = _prefabAsset->GetPrefab().actors;
  Selection const* const primary = PrimarySelection();
  bool const isArticulated = primary &&
      (primary->kind == Selection::Kind::ArticulatedActor ||
       primary->kind == Selection::Kind::ArticulatedLink ||
       primary->kind == Selection::Kind::NestedSoftActor) &&
      ArticulatedActorAt(actors, primary->actorIndex) != nullptr;
  if (!isArticulated) {
    ImGui::TextDisabled("Select an articulated actor to edit its nested soft actors.");
    ImGui::End();
    return;
  }
  Selection const actorSelection = *primary;
  bool const simulating = _mochiScene.IsSimulating();
  int const shown =
      actorSelection.kind == Selection::Kind::NestedSoftActor ? actorSelection.softIndex : -1;
  int selected = shown;
  ImGui::NestedSoftActorsListEdits const listEdits = ImGui::NestedSoftActorsList(
      NestedSoftActorsAt(actors, actorSelection.actorIndex), selected, !simulating);
  Selection soft{.kind = Selection::Kind::NestedSoftActor, .actorIndex = actorSelection.actorIndex};
  if (selected != shown) {
    soft.softIndex = selected;
    SetSingleSelection(soft);
  }
  HierarchyEdits edits;
  if (listEdits.add) {
    // Added to the selected link, else to the root
    edits.addSoftTo = Selection{
        .kind = Selection::Kind::ArticulatedLink,
        .actorIndex = actorSelection.actorIndex,
        .linkIndex =
            actorSelection.kind == Selection::Kind::ArticulatedLink ? actorSelection.linkIndex : 0};
  }
  if (listEdits.duplicate >= 0) {
    soft.softIndex = listEdits.duplicate;
    edits.duplicateSoft = soft;
  }
  if (listEdits.remove >= 0) {
    soft.softIndex = listEdits.remove;
    edits.deleteSoft = soft;
  }
  ShowAddNestedSoftActorPopup(edits);
  if (ApplyNestedSoftActorEdits(edits)) {
    ImGui::End();
    return;
  }

  Selection const* const current = PrimarySelection();
  auto* const shownSoft = current && current->kind == Selection::Kind::NestedSoftActor
      ? NestedSoftActorAt(*current)
      : nullptr;
  if (shownSoft != nullptr) {
    ImGui::BeginDisabled(simulating || _prefabAsset->IsReadOnly());
    ShowNestedSoftActorDetails(*current);
    // Each set's link indexes the skinning bones; the actors are found by their constrained node
    // keys
    auto const forSoft = [&](std::string const& key, auto const& fn) {
      for (auto& skinned : _prefabAsset->GetPrefab().actors.softSkinned) {
        for (auto& softParam : skinned.softParams) {
          if (ConstrainedNodesKey(skinned.skeletonParams, softParam) == key) {
            fn(skinned.skeletonParams, softParam);
          }
        }
      }
    };
    bool const rebuilt = _constrainedNodes.ShowRebuildButton(
        _prefabAsset->GetPath(),
        [&](std::string const& key, ConstrainedNodeSet& set) {
          forSoft(key, [&](auto const& actor, auto const&) {
            set.bone = FindArticulatedLinkIndexByName(actor, mochi::DynamicString(set.link));
          });
        },
        [&](std::string const& key, std::string const& link) {
          forSoft(key, [&](auto const&, auto& soft) { soft.link = mochi::DynamicString(link); });
        },
        [&](std::string const& key) {
          bool blended = false;
          forSoft(key, [&](auto const& actor, auto const& soft) {
            auto const* const skin = actor.skin
                ? _studio->GetAssetManager().LoadMochiModelAsset(
                      mochi::Path(std::string(actor.skin->shapeFile)))
                : nullptr;
            blended =
                SkinBlends(skin ? &skin->GetModelData() : nullptr, std::string_view(soft.name));
          });
          return blended;
        });
    if (rebuilt) {
      // Saved, so that no undo pairs a nested soft actor's old link with its rebuilt model
      RestagePrefab();
      _prefabAsset->SetDirty(true);
      if (Save()) {
        GetUndoStack().Reset();
      }
    }
    ImGui::EndDisabled();
  }
  ImGui::End();
}

void PrefabEditor::ShowAddNestedSoftActorPopup(HierarchyEdits& edits) {
  constexpr char kAddSoftPopup[] = "Add Nested Soft Actor";
  if (edits.addSoftTo) {
    _addSoftTarget = *edits.addSoftTo;
    _addSoftShape.clear();
    ImGui::OpenPopup(kAddSoftPopup);
  }
  edits.addSoft = ImGui::AddNestedSoftActorPopup(
      kAddSoftPopup, _addSoftShape, _studio, _studio->GetAssetManager());
}

void PrefabEditor::ShowNestedSoftActorDetails(Selection const& selection) {
  auto* const soft = NestedSoftActorAt(selection);
  if (!soft) {
    return;
  }
  auto const& actors = _prefabAsset->GetPrefab().actors;
  auto const& actor = *ArticulatedActorAt(actors, selection.actorIndex);
  // The staged nested soft actor is keyed by name, so a rename restages; the constraints and
  // contacts follow it.
  ImGui::NestedSoftActorDetailsEdits details = ImGui::NestedSoftActorDetails(
      *soft,
      RootFromLinkAtZeroPose(
          MakeConstSpan(actor.joints), MakeConstSpan(actor.links), std::string_view(soft->link)),
      [&](std::string_view name) {
        return IsNestedSoftActorNameFree(
            MakeConstSpan(actor.links),
            NestedSoftActorsAt(actors, selection.actorIndex),
            name,
            soft);
      },
      _softNameEdit,
      _studio,
      _studio->GetAssetManager());
  if (auto const& rename = details.rename) {
    _constrainedNodes.Rename(
        std::string(actor.name) + "/" + rename->from, std::string(actor.name) + "/" + rename->to);
    std::string const prefix = std::string(actor.name) + "/";
    RenameConstraintActor(
        _prefabAsset->GetPrefab().constraints, prefix + rename->from, prefix + rename->to);
    RenameContactActor(_prefabAsset->GetPrefab(), prefix + rename->from, prefix + rename->to);
  }
  bool changed = details.changed;
  bool restage = details.restage;
  if (details.modelChanged) {
    _studio->GetAssetManager().ResyncReferencer(_prefabAsset);
  }
  ShowConstrainedNodes(selection);
  if (changed) {
    if (restage) {
      RestagePrefab();
    }
    _prefabAsset->SetDirty(true);
    GetUndoStack().MarkEdited();
  }
}

bool PrefabEditor::ApplyNestedSoftActorEdits(HierarchyEdits const& edits) {
  auto& prefab = _prefabAsset->GetPrefab();
  std::optional<Selection> selection;
  if (auto const* actor =
          edits.addSoft ? ArticulatedActorAt(prefab.actors, _addSoftTarget.actorIndex) : nullptr) {
    if (_addSoftTarget.linkIndex >= 0 && _addSoftTarget.linkIndex < isize(actor->links)) {
      std::string_view const link(actor->links[_addSoftTarget.linkIndex].name);
      auto soft = MakeNestedSoftActor(
          std::string_view(_addSoftShape),
          link,
          RootFromLinkAtZeroPose(MakeConstSpan(actor->joints), MakeConstSpan(actor->links), link));
      soft.name = MakeUniqueNestedSoftActorName(
          MakeConstSpan(actor->links),
          NestedSoftActorsAt(std::as_const(prefab.actors), _addSoftTarget.actorIndex),
          std::string_view(soft.name));
      int const actorIndex =
          AddNestedSoftActor(prefab.actors, _addSoftTarget.actorIndex, std::move(soft));
      selection = Selection{
          .kind = Selection::Kind::NestedSoftActor,
          .actorIndex = actorIndex,
          .linkIndex = _addSoftTarget.linkIndex,
          .softIndex = isize(NestedSoftActorsAt(prefab.actors, actorIndex)) - 1};
    }
  } else if (
      auto const* const soft =
          edits.duplicateSoft ? NestedSoftActorAt(*edits.duplicateSoft) : nullptr) {
    int const actorIndex = edits.duplicateSoft->actorIndex;
    auto copy = *soft;
    copy.name = MakeUniqueNestedSoftActorName(
        MakeConstSpan(ArticulatedActorAt(prefab.actors, actorIndex)->links),
        NestedSoftActorsAt(std::as_const(prefab.actors), actorIndex),
        std::string_view(copy.name));
    AddNestedSoftActor(prefab.actors, actorIndex, std::move(copy));
    selection = *edits.duplicateSoft;
    selection->softIndex = isize(NestedSoftActorsAt(prefab.actors, actorIndex)) - 1;
  } else if (
      auto const* const deleted =
          edits.deleteSoft ? NestedSoftActorAt(*edits.deleteSoft) : nullptr) {
    int actorIndex = edits.deleteSoft->actorIndex;
    bool const last = isize(NestedSoftActorsAt(prefab.actors, actorIndex)) == 1;
    RemoveNestedSoftActor(prefab, actorIndex, edits.deleteSoft->softIndex);
    MakeEmptySoftSkinnedActorsArticulated(prefab.actors);
    if (last) {
      actorIndex = isize(prefab.actors.articulated) - 1;
    }
    selection = Selection{.kind = Selection::Kind::ArticulatedActor, .actorIndex = actorIndex};
  }
  if (!selection) {
    return false;
  }
  _studio->GetAssetManager().ResyncReferencer(_prefabAsset);
  RestagePrefab();
  if (selection->kind == Selection::Kind::NestedSoftActor) {
    SelectNestedSoftActor(*selection);
  } else {
    SetSingleSelection(*selection);
  }
  _prefabAsset->SetDirty(true);
  GetUndoStack().PushNow();
  return true;
}

void PrefabEditor::ShowConstrainedNodes(Selection const& selection) {
  auto const* const soft = NestedSoftActorAt(selection);
  auto const& actor = *ArticulatedActorAt(_prefabAsset->GetPrefab().actors, selection.actorIndex);
  std::vector<std::string> linkNames;
  for (auto const& link : actor.links) {
    linkNames.emplace_back(link.name);
  }
  bool const changed = _constrainedNodes.Show(
      ConstrainedNodesKey(actor, *soft),
      *soft,
      linkNames,
      [&](std::string const& name) {
        int const link = FindArticulatedLinkIndexByName(actor, mochi::DynamicString(name));
        return link != superdex::robotics::kIndexNone && HasMeasurableCollider(actor.links[link]);
      },
      [&](mochi::Error& error, auto const& fn) { WithScratchArticulation(selection, error, fn); },
      actor.scale);
  if (changed) {
    _prefabAsset->SetDirty(true);
  }
}

void PrefabEditor::WithScratchArticulation(
    Selection const& soft,
    mochi::Error& error,
    std::function<void(mochi::Scene const&, mochi::Actor const&)> const& fn) {
  mochi::prefab::ScenePrefab scratch;
  scratch.actors.articulated.push_back(
      *ArticulatedActorAt(_prefabAsset->GetPrefab().actors, soft.actorIndex));
  // Mochi places nested soft actors at the zero pose
  scratch.actors.articulated[0].jointPose.reset();
  scratch.actors.articulated[0].skin.reset();
  mochi::Context* const context = _studio->GetMochiContext();
  mochi::Scene* const scene = context->CreateScene("NestedSoftActorScratch");
  MOCHI_DEFER(context->DestroyScene(scene));
  mochi::prefab::EnsureFullyLoaded(scratch, _prefabAsset->GetAssetsRoot(), context, error);
  auto const result = mochi::prefab::AddToScene(scratch, scene, {}, error);
  MOCHI_ERROR_RETURN(error);
  fn(*scene, *result.actors[0]);
}

void PrefabEditor::DrawConstrainedNodes() {
  Selection const* const primary = PrimarySelection();
  if (primary == nullptr || primary->kind != Selection::Kind::NestedSoftActor ||
      _mochiScene.IsSimulating()) {
    return;
  }
  int const staged = _stage.FindNestedSoftActor(primary->actorIndex, primary->softIndex);
  if (auto const* const soft = NestedSoftActorAt(*primary); soft && staged >= 0) {
    auto const& actor = *ArticulatedActorAt(_prefabAsset->GetPrefab().actors, primary->actorIndex);
    _constrainedNodes.Draw(
        ConstrainedNodesKey(actor, *soft),
        *soft,
        _stage.GetActors()[staged],
        *_viewport->GetRenderScene(),
        _studio->GetEditorToRendererSpaceConverter());
  }
}

std::map<std::string, std::string> PrefabEditor::ConstrainedNodesUsers() const {
  std::map<std::string, std::string> users;
  for (auto const& skinned : _prefabAsset->GetPrefab().actors.softSkinned) {
    for (auto const& soft : skinned.softParams) {
      users[ConstrainedNodesKey(skinned.skeletonParams, soft)] = std::string(soft.shapeFile);
    }
  }
  return users;
}

bool PrefabEditor::HasPendingEdits() {
  _constrainedNodes.Keep(ConstrainedNodesUsers());
  return _constrainedNodes.HasPending();
}

} // namespace superdex::studio
