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
#include "assets/bot_asset.h"
#include "assets/mochi_model_asset.h"
#include "editors/bot_editor.h"
#include "editors/nested_soft_actors.h"
#include "ui/imgui_widgets.h"

#include <superdex_robotics/utils/bot_utils.h>

#include <mochi_physics/utils/mochi_prefab.h>

#include <mochi_core/utils/defer.h>
#include <mochi_core/utils/log.h>

#include <algorithm>
#include <string>
#include <string_view>
#include <vector>

namespace superdex::studio {

void BotEditor::ShowNestedSoftActorRows(
    int linkIndex,
    float indent,
    bool editable,
    int& softToDuplicate,
    int& softToDelete) {
  auto const& botPrefab = _botAsset->GetBotPrefab();
  std::string_view const linkName(botPrefab.links[linkIndex].name);
  auto const& softs = botPrefab.nestedSoftActors;
  for (int k = 0; k < mochi::isize(softs); ++k) {
    // A nested soft actor is listed under the link that moves it (see NestedSoftActorLink)
    auto const* const model = softs[k].link.empty() && !softs[k].shapeFile.empty()
        ? _studio->GetAssetManager().LoadMochiModelAsset(mochi::Path(softs[k].shapeFile))
        : nullptr;
    auto const boneLinks = k < mochi::isize(botPrefab._nestedSoftBoneLinks)
        ? MakeConstSpan(botPrefab._nestedSoftBoneLinks[k])
        : mochi::Span<mochi::DynamicString const>{};
    std::string const link = NestedSoftActorLink(
        softs[k], model ? &model->GetModelData() : nullptr, boneLinks, [&](int bone) {
          return bone >= 0 && bone < mochi::isize(botPrefab.links)
              ? std::string(botPrefab.links[bone].name)
              : std::string();
        });
    if (link != linkName) {
      continue;
    }
    int const staged = _stage.FindNestedSoftActor(-1, k);
    bool const hidden = staged >= 0 && _stage.GetActors()[staged].hidden;
    ImGui::NestedSoftActorRowEdits const row = ImGui::NestedSoftActorRow(
        softs[k],
        k,
        _selectedSoft == k,
        indent,
        editable,
        EditableNestedSoftActor(k) != nullptr,
        staged >= 0 ? &hidden : nullptr);
    if (row.select) {
      SelectNestedSoftActor(k);
    }
    softToDuplicate = row.duplicate ? k : softToDuplicate;
    softToDelete = row.remove ? k : softToDelete;
    if (row.toggleHidden) {
      _stage.SetActorHidden(staged, !hidden);
    }
  }
}

mochi::prefab::NestedSoftActorPrefab* BotEditor::SelectedNestedSoftActor() {
  auto& softs = _botAsset->GetBotPrefab().nestedSoftActors;
  return _selectedSoft >= 0 && _selectedSoft < mochi::isize(softs) ? &softs[_selectedSoft]
                                                                   : nullptr;
}

void BotEditor::SelectNestedSoftActor(int softIndex) {
  _selectedSoft = softIndex;
  _selectedSoftName = SelectedNestedSoftActor() ? std::string(SelectedNestedSoftActor()->name) : "";
  _selectedBotLinkIndex = -1;
  _studio->GetWindowVisible("Skin & Nested Soft Actors") = true;
  ImGui::SetWindowFocus("Skin & Nested Soft Actors");
}

mochi::prefab::NestedSoftActorPrefab* BotEditor::EditableNestedSoftActor(
    int softIndex,
    int* modIndex) {
  using namespace superdex::robotics;
  auto& softs = _botAsset->GetBotPrefab().nestedSoftActors;
  auto* const soft =
      softIndex >= 0 && softIndex < mochi::isize(softs) ? &softs[softIndex] : nullptr;
  if (soft == nullptr || _botAsset->GetBotFileType() != BotFileType::ModBotPrefab) {
    return soft;
  }
  // Like the skin, a mod bot edits the AttachNestedSoftActor mod that adds it: a later mod of its
  // name adds it only once an earlier one's is gone
  auto& mods = _botAsset->GetModBotPrefab().modifications;
  for (int i = mochi::isize(mods) - 1; i >= 0; --i) {
    auto* const attach = std::get_if<AttachNestedSoftActor>(&mods[i]);
    if (attach != nullptr && attach->enabled && attach->nestedSoftActor.name == soft->name) {
      if (modIndex != nullptr) {
        *modIndex = i;
      }
      return &attach->nestedSoftActor;
    }
  }
  return nullptr;
}

void BotEditor::ApplyNestedSoftActorChange(bool referencesChanged) {
  if (_botAsset->GetBotFileType() == superdex::robotics::BotFileType::ModBotPrefab) {
    _botAsset->SetDirty(!_botAsset->IsReadOnly());
    if (RecomputeModBuildStatus()) {
      _botAsset->MarkThumbnailDirty();
      RestageBot();
    }
  } else {
    ApplyBotParamsEdit();
  }
  if (referencesChanged) {
    _studio->GetAssetManager().ResyncReferencer(_botAsset);
  }
}

void BotEditor::RenameNestedSoftActorOverrides(std::string_view from, std::string_view to) {
  bool const isModBot =
      _botAsset->GetBotFileType() == superdex::robotics::BotFileType::ModBotPrefab;
  mochi::DynamicString const name{std::string(to)};
  for (auto& over : isModBot ? _botAsset->GetModBotPrefab().contactOverrides
                             : _botAsset->GetBotPrefab().contactOverrides) {
    for (mochi::DynamicString* party : {&over.linkA, &over.linkB}) {
      if (std::string_view(*party) == from) {
        *party = name;
      }
    }
  }
  if (isModBot) {
    for (auto& over : _botAsset->GetModBotPrefab().linkOverrides) {
      if (std::string_view(over.link) == from) {
        over.link = name;
      }
    }
  }
}

void BotEditor::RemoveNestedSoftActorOverrides(std::string_view name) {
  using namespace superdex::robotics;
  auto& modBot = _botAsset->GetModBotPrefab();
  if (std::ranges::any_of(modBot.modifications, [&](BotMod const& mod) {
        auto const* const attach = std::get_if<AttachNestedSoftActor>(&mod);
        return attach != nullptr && std::string_view(attach->nestedSoftActor.name) == name;
      })) {
    return;
  }
  auto const contacts = std::ranges::remove_if(modBot.contactOverrides, [&](auto const& over) {
    return std::string_view(over.linkA) == name || std::string_view(over.linkB) == name;
  });
  modBot.contactOverrides.erase(contacts.begin(), contacts.end());
  auto const links = std::ranges::remove_if(
      modBot.linkOverrides, [&](auto const& over) { return std::string_view(over.link) == name; });
  modBot.linkOverrides.erase(links.begin(), links.end());
}

bool BotEditor::ApplyNestedSoftActorEdits(
    int linkToAddSoftTo,
    int softToDuplicate,
    int softToDelete) {
  using namespace superdex::robotics;
  constexpr char kAddPopup[] = "Add Nested Soft Actor";
  auto& botPrefab = _botAsset->GetBotPrefab();
  auto& softs = botPrefab.nestedSoftActors;
  bool const isModBot = _botAsset->GetBotFileType() == BotFileType::ModBotPrefab;
  if (linkToAddSoftTo >= 0 && linkToAddSoftTo < mochi::isize(botPrefab.links)) {
    _addSoftLink = std::string(botPrefab.links[linkToAddSoftTo].name);
    _addSoftShape.clear();
    ImGui::OpenPopup(kAddPopup);
  }
  bool const added =
      ImGui::AddNestedSoftActorPopup(kAddPopup, _addSoftShape, _studio, _studio->GetAssetManager());
  // The nested soft actor to add: a new one, or a copy
  std::optional<mochi::prefab::NestedSoftActorPrefab> addition;
  if (added) {
    addition = MakeNestedSoftActor(
        std::string_view(_addSoftShape),
        _addSoftLink,
        RootFromLinkAtZeroPose(
            MakeConstSpan(botPrefab.joints), MakeConstSpan(botPrefab.links), _addSoftLink));
  } else if (softToDuplicate >= 0 && softToDuplicate < mochi::isize(softs)) {
    // The copy's skinning bones bind to the links at their indices now
    auto const boneLinks = softToDuplicate < mochi::isize(botPrefab._nestedSoftBoneLinks)
        ? MakeConstSpan(botPrefab._nestedSoftBoneLinks[softToDuplicate])
        : mochi::Span<mochi::DynamicString const>{};
    bool rebinds = false;
    for (int b = 0; b < mochi::isize(boneLinks); ++b) {
      rebinds |= !boneLinks[b].empty() &&
          (b >= mochi::isize(botPrefab.links) || botPrefab.links[b].name != boneLinks[b]);
    }
    if (rebinds) {
      MOCHI_LOG_WARNING(
          "Cannot duplicate '%s': its skinning would bind to other links.",
          softs[softToDuplicate].name.c_str());
    } else {
      addition = softs[softToDuplicate];
    }
  }
  if (addition) {
    addition->name = MakeUniqueNestedSoftActorName(
        MakeConstSpan(botPrefab.links),
        MakeConstSpan(softs),
        std::string_view(addition->name),
        MakeConstSpan(botPrefab.joints));
    std::string const name(addition->name);
    if (isModBot) {
      // Like the skin, a mod bot adds it with a mod
      AttachNestedSoftActor mod;
      mod.name = addition->name;
      mod.nestedSoftActor = std::move(*addition);
      _botAsset->GetModBotPrefab().modifications.push_back(std::move(mod));
    } else {
      softs.push_back(std::move(*addition));
    }
    ApplyNestedSoftActorChange(true);
    auto const it = std::ranges::find_if(
        botPrefab.nestedSoftActors, [&](auto const& soft) { return soft.name == name; });
    SelectNestedSoftActor(static_cast<int>(it - botPrefab.nestedSoftActors.begin()));
  } else if (softToDelete >= 0 && softToDelete < mochi::isize(softs)) {
    int modIndex = kIndexNone;
    auto const* const deleted = EditableNestedSoftActor(softToDelete, &modIndex);
    if (deleted == nullptr) {
      return false;
    }
    std::string const name(deleted->name);
    if (isModBot) {
      auto& mods = _botAsset->GetModBotPrefab().modifications;
      mods.erase(mods.begin() + modIndex);
      RemoveNestedSoftActorOverrides(name);
    } else {
      softs.erase(softs.begin() + softToDelete);
    }
    _selectedSoft = -1;
    ApplyNestedSoftActorChange(true);
  } else {
    return false;
  }
  GetUndoStack().PushNow();
  return true;
}

void BotEditor::ShowBotNestedSoftActorsSection() {
  using namespace superdex::robotics;
  // The skinning bones are the links in the order the bot has them where the nested soft actor is
  // added: at its mod, on a mod bot (see BotPrefab::_nestedSoftBoneLinks)
  auto const editable = [&](std::string const& name, int* modIndex) {
    auto const& softs = _botAsset->GetBotPrefab().nestedSoftActors;
    auto const it =
        std::ranges::find_if(softs, [&](auto const& soft) { return soft.name == name; });
    return it == softs.end()
        ? nullptr
        : EditableNestedSoftActor(static_cast<int>(it - softs.begin()), modIndex);
  };
  _constrainedNodes.Keep(ConstrainedNodesUsers());
  auto& botPrefab = _botAsset->GetBotPrefab();
  bool const isReadOnly = _botAsset->IsReadOnly();
  int const previous = _selectedSoft;
  mochi::prefab::NestedSoftActorPrefab* soft = EditableNestedSoftActor(_selectedSoft);
  ImGui::NestedSoftActorsListEdits const edits = ImGui::NestedSoftActorsList(
      MakeConstSpan(botPrefab.nestedSoftActors), _selectedSoft, !isReadOnly, soft != nullptr);
  if (_selectedSoft != previous) {
    _selectedSoftName =
        SelectedNestedSoftActor() ? std::string(SelectedNestedSoftActor()->name) : "";
    soft = EditableNestedSoftActor(_selectedSoft);
  }
  int linkToAddSoftTo = -1;
  if (edits.add) {
    linkToAddSoftTo = _selectedBotLinkIndex >= 0 ? _selectedBotLinkIndex : 0;
  }
  // An edit can reallocate the nested soft actors, which `soft` points into
  if (ApplyNestedSoftActorEdits(linkToAddSoftTo, edits.duplicate, edits.remove)) {
    return;
  }

  if (SelectedNestedSoftActor() != nullptr && soft == nullptr) {
    ImGui::TextDisabled(
        "This nested soft actor comes from a referenced bot. Edit that bot to change it.");
  }
  if (soft == nullptr) {
    return;
  }
  ImGui::BeginDisabled(isReadOnly);
  // A mod bot's nested soft actor is the body of its mod, so its name is checked against the other
  // nested soft actors of the built bot, and stays unique to keep finding its mod and the contact
  // overrides naming it.
  ImGui::NestedSoftActorDetailsEdits const details = ImGui::NestedSoftActorDetails(
      *soft,
      RootFromLinkAtZeroPose(
          MakeConstSpan(botPrefab.joints),
          MakeConstSpan(botPrefab.links),
          std::string_view(soft->link)),
      [&](std::string_view name) {
        return IsNestedSoftActorNameFree(
            MakeConstSpan(botPrefab.links),
            MakeConstSpan(botPrefab.nestedSoftActors),
            name,
            SelectedNestedSoftActor(),
            MakeConstSpan(botPrefab.joints));
      },
      _softNameEdit,
      _studio,
      _studio->GetAssetManager());
  if (auto const& rename = details.rename) {
    _constrainedNodes.Rename(rename->from, rename->to);
    _selectedSoftName = rename->to;
    RenameNestedSoftActorOverrides(rename->from, rename->to);
  }
  ShowConstrainedNodes();
  bool const rebuilt = _constrainedNodes.ShowRebuildButton(
      _botAsset->GetPath(),
      [&](std::string const& name, ConstrainedNodeSet& set) {
        int modIndex = kIndexNone;
        editable(name, &modIndex);
        mochi::DynamicArray<mochi::DynamicString> order;
        if (modIndex != kIndexNone) {
          order = LinkNamesUpToMod(_botAsset->GetModBotPrefab(), _studio->GetBotLoader(), modIndex);
        } else {
          for (auto const& link : _botAsset->GetBotPrefab().links) {
            order.push_back(link.name);
          }
        }
        auto const bone = std::ranges::find(order, mochi::DynamicString(set.link));
        set.bone = bone == order.end() ? kIndexNone : static_cast<int>(bone - order.begin());
      },
      [&](std::string const& name, std::string const& link) {
        if (auto* const soft = editable(name, nullptr)) {
          soft->link = mochi::DynamicString(link);
        }
      },
      [&](std::string const& name) {
        auto const& skin = _botAsset->GetBotPrefab().skin;
        auto const* const model = skin ? _studio->GetAssetManager().LoadMochiModelAsset(
                                             mochi::Path(std::string(skin->shapeFile)))
                                       : nullptr;
        return SkinBlends(model ? &model->GetModelData() : nullptr, name);
      });
  if (rebuilt) {
    // Saved, so that no undo pairs a nested soft actor's old link with its rebuilt model
    ApplyNestedSoftActorChange(true);
    if (Save()) {
      GetUndoStack().Reset();
    }
  }
  ImGui::EndDisabled();
  if (details.changed) {
    GetUndoStack().MarkEdited();
    ApplyNestedSoftActorChange(details.modelChanged);
  }
}

void BotEditor::ShowConstrainedNodes() {
  auto const& botPrefab = _botAsset->GetBotPrefab();
  // A mod's nested soft actor is constrained to the links the bot has up to its mod
  int modIndex = superdex::robotics::kIndexNone;
  auto const* const soft = EditableNestedSoftActor(_selectedSoft, &modIndex);
  std::vector<std::string> linkNames;
  if (modIndex != superdex::robotics::kIndexNone) {
    for (auto const& name :
         LinkNamesUpToMod(_botAsset->GetModBotPrefab(), _studio->GetBotLoader(), modIndex)) {
      linkNames.emplace_back(name);
    }
  } else {
    for (auto const& link : botPrefab.links) {
      linkNames.emplace_back(link.name);
    }
  }
  bool const changed = _constrainedNodes.Show(
      std::string(soft->name),
      *soft,
      linkNames,
      [&](std::string const& name) {
        int const link = FindLinkIndexByName(botPrefab, name);
        return link != superdex::robotics::kIndexNone &&
            HasMeasurableCollider(botPrefab.links[link]);
      },
      [&](mochi::Error& error, auto const& fn) { WithScratchBot(error, fn); },
      1.0f);
  if (changed) {
    _botAsset->SetDirty(true);
  }
}

void BotEditor::WithScratchBot(
    mochi::Error& error,
    std::function<void(mochi::Scene const&, mochi::Actor const&)> const& fn) {
  superdex::robotics::BotPrefab prefab = _botAsset->GetBotPrefab();
  prefab.skin.reset();
  prefab.nestedSoftActors.clear();
  prefab._nestedSoftBoneLinks.clear();
  // Bots place their nested soft actors at the zero pose
  std::ranges::fill(prefab.defaultPose, 0_r);
  mochi::Context* const context = _studio->GetMochiContext();
  mochi::Scene* const scene = context->CreateScene("NestedSoftActorScratch");
  MOCHI_DEFER(context->DestroyScene(scene));
  superdex::robotics::Bot* const bot =
      superdex::robotics::CreateBot(scene, prefab, _studio->GetRoboticsContext(), error);
  MOCHI_ERROR_RETURN(error);
  MOCHI_DEFER(superdex::robotics::DestroyBot(scene, bot));
  fn(*scene, *bot->GetArticulatedActor());
}

void BotEditor::DrawConstrainedNodes() {
  // As the Constrained Nodes section shows it: a mod's own, while its bot last built may differ
  auto const* const editable = EditableNestedSoftActor(_selectedSoft);
  auto const* const soft = editable ? editable : SelectedNestedSoftActor();
  int const staged = _stage.FindNestedSoftActor(-1, _selectedSoft);
  if (soft != nullptr && staged >= 0 && !_mochiScene.IsSimulating()) {
    _constrainedNodes.Draw(
        std::string(soft->name),
        *soft,
        _stage.GetActors()[staged],
        *_viewport->GetRenderScene(),
        _studio->GetEditorToRendererSpaceConverter());
  }
}

std::map<std::string, std::string> BotEditor::ConstrainedNodesUsers() {
  // The model a mod's nested soft actor names, even while the bot last built from it names another
  std::map<std::string, std::string> users;
  auto const& softs = _botAsset->GetBotPrefab().nestedSoftActors;
  for (int i = 0; i < mochi::isize(softs); ++i) {
    auto const* const editable = EditableNestedSoftActor(i);
    users[std::string(softs[i].name)] = std::string((editable ? *editable : softs[i]).shapeFile);
  }
  return users;
}

bool BotEditor::HasPendingEdits() {
  _constrainedNodes.Keep(ConstrainedNodesUsers());
  return _constrainedNodes.HasPending();
}

} // namespace superdex::studio
