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

#include "editors/constrained_nodes_edits.h"

#include "app/app.h"
#include "assets/asset_manager.h"
#include "assets/mochi_model_asset.h"
#include "editors/nested_soft_actors.h"
#include "rendering/blend_skin.h"
#include "rendering/measure_tool.h"
#include "rendering/scene_stage.h"

#include <imguios/fonts/icons_font_awesome5.h>

#include <mochi_renderer/debug.h>
#include <mochi_renderer/scene.h>
#include <mochi_renderer/type_conversions.h>

#include <math/vec4.h>

#include <algorithm>
#include <iterator>
#include <span>
#include <system_error>

namespace superdex::studio {

namespace {

// Distinct from the orange selection highlight the nested soft actor is drawn with.
constexpr filament::math::float4 kConstrainedColor{0.20f, 0.90f, 1.00f, 1.00f};
constexpr filament::math::float4 kHoveredColor{1.00f, 1.00f, 1.00f, 1.00f};
constexpr filament::math::float4 kOtherColor{0.70f, 0.75f, 0.85f, 0.35f};
// Point radius as a fraction of its distance to the camera, within [kMinRadius, kMaxRadius] [m].
constexpr float kRadiusPerDistance = 0.008f;
constexpr float kMinRadius = 1e-6f;
constexpr float kMaxRadius = 1e3f;
// Point sizes relative to a constrained node's.
constexpr float kOtherSizeScale = 0.6f;
constexpr float kHoveredSizeScale = 2.0f;

std::pair<std::filesystem::file_time_type, std::uintmax_t> FileStamp(std::string const& path) {
  std::error_code error;
  return {std::filesystem::last_write_time(path, error), std::filesystem::file_size(path, error)};
}

// Draws the nodes @p constrained of the staged nested soft actor @p staged, posed like its meshes,
// as points of a constant size on screen over the scene; @p hoveredNode larger, and with @p showAll
// every other node faint. Out-of-range nodes are skipped.
void DrawConstrainedNodes(
    mochi_renderer::Scene& scene,
    mochi::CoordinateSpaceConverter const& editorToRenderer,
    StagedActor const& staged,
    std::span<int const> constrained,
    int hoveredNode,
    bool showAll) {
  auto* const debugDraw = scene.GetDebugDraw();
  if (debugDraw == nullptr || staged.deformableAsset == nullptr) {
    return;
  }
  mochi::ModelData const& model = staged.deformableAsset->GetModelData();
  std::vector<float> nodes;
  for (mochi::Real3 const& node : PlaceModelNodes(
           model,
           staged.deformableBakeScale,
           staged.deformableShapeTransform,
           mochi::TransformRT::Identity())) {
    filament::math::float3 const p =
        mochi_renderer::ToFilament<float>(editorToRenderer.TranslationToOutput(node));
    nodes.insert(nodes.end(), {p.x, p.y, p.z});
  }
  auto const& mesh = model.mesh;
  if (!staged.softBoneMatrices.empty() && mesh && mesh->skinning) {
    std::vector<float> const weights(
        mesh->skinning->weights.begin(), mesh->skinning->weights.end());
    nodes = BlendSkin(
        mochi::MakeConstSpan(nodes),
        mochi::MakeConstSpan(mesh->skinning->indices),
        mochi::MakeConstSpan(weights),
        mesh->skinning->weightsPerNode,
        mochi::MakeConstSpan(staged.softBoneMatrices),
        1.0f);
  }
  filament::math::mat4f const worldFromActor =
      ToFilamentMat4(editorToRenderer.TransformToOutput(staged.defaultWorldTransform));
  filament::math::float3 const camera{scene.GetCameraPosition()};
  int const numNodes = mochi::isize(nodes) / 3;
  auto const draw = [&](int node, float sizeScale, filament::math::float4 const& color) {
    if (node < 0 || node >= numNodes) {
      return;
    }
    filament::math::float3 const p =
        (worldFromActor *
         filament::math::float4{nodes[3 * node], nodes[3 * node + 1], nodes[3 * node + 2], 1.0f})
            .xyz;
    float const radius =
        sizeScale * ScreenScaledSize(p, camera, kRadiusPerDistance, kMinRadius, kMaxRadius);
    debugDraw->DrawSolidSphere(p, radius, color, 4, 6, /*overlay=*/true);
  };
  for (int node = 0; showAll && node < numNodes; ++node) {
    draw(node, kOtherSizeScale, kOtherColor);
  }
  for (int const node : constrained) {
    draw(node, 1.0f, kConstrainedColor);
  }
  draw(hoveredNode, kHoveredSizeScale, kHoveredColor);
}

} // namespace

AssetManager& ConstrainedNodesEdits::Assets() const {
  return _studio->GetAssetManager();
}

std::vector<ConstrainedNodeSet> ConstrainedNodesEdits::Shown(
    std::string const& key,
    mochi::prefab::NestedSoftActorPrefab const& soft,
    std::vector<std::string> const& linkNames) {
  if (auto const it = _pending.find(key); it != _pending.end()) {
    return it->second.sets;
  }
  if (soft.shapeFile.empty()) {
    return {};
  }
  std::string const modelPath(soft.shapeFile);
  auto const* const model = Assets().LoadMochiModelAsset(mochi::Path(modelPath));
  return CurrentConstrainedNodeSets(soft, model ? &model->GetModelData() : nullptr, linkNames);
}

bool ConstrainedNodesEdits::Show(
    std::string const& key,
    mochi::prefab::NestedSoftActorPrefab const& soft,
    std::vector<std::string> const& linkNames,
    std::function<bool(std::string const& link)> const& canMeasure,
    WithScratch const& withScratch,
    mochi::real scale) {
  if (soft.shapeFile.empty()) {
    return false;
  }
  std::string const modelPath(soft.shapeFile);
  if (!ImGui::CollapsingHeader("Constrained Nodes", ImGuiTreeNodeFlags_DefaultOpen)) {
    return false;
  }
  auto const* const model = Assets().LoadMochiModelAsset(mochi::Path(modelPath));
  int const numNodes =
      model && model->GetModelData().mesh ? model->GetModelData().mesh->GetNumNodes() : 0;
  std::vector<ConstrainedNodeSet> sets = Shown(key, soft, linkNames);
  bool changed = false;
  if (sets.empty()) {
    sets.emplace_back();
  }
  int toRemove = -1;
  ReorderableBubbleList list;
  list.count = sets.size();
  list.id = [](std::size_t i) { return static_cast<uint64_t>(i) + 1; };
  list.bubbleColor = [](std::size_t, bool) {
    return ImGui::GetColorU32(ImVec4(0.24f, 0.24f, 0.28f, 1.0f));
  };
  list.draggable = false;
  list.drawContent = [&](std::size_t index) {
    int const i = static_cast<int>(index);
    auto& set = sets[i];
    std::string const label = "Link: " + (set.link.empty() ? std::string("<none>") : set.link) +
        " (" + std::to_string(set.nodes.size()) + " nodes)";
    bool collapsed = _openSet != i;
    bool remove = false;
    bool const open =
        DrawBubbleHeader(index, nullptr, nullptr, label, collapsed, "Remove this link.", remove);
    toRemove = remove ? i : toRemove;
    if (!open) {
      _openSet = _openSet == i ? -1 : _openSet;
      return;
    }
    if (_openSet != i) {
      _state.error.clear();
    }
    _openSet = i;
    mochi::DynamicString link(set.link);
    if (ImGui::ActorNameCombo("Link", link, linkNames)) {
      set.link = std::string(link);
      changed = true;
    }
    std::function<std::vector<int>(mochi::real, mochi::Error&)> selectNear;
    if (model != nullptr && canMeasure(set.link)) {
      selectNear = [&, linkName = set.link](mochi::real maxDistance, mochi::Error& error) {
        std::vector<int> nodes;
        withScratch(error, [&](mochi::Scene const& scene, mochi::Actor const& articulated) {
          nodes = SelectSoftNodesNearLink(
              scene, articulated, linkName, soft, model->GetModelData(), scale, maxDistance, error);
        });
        return nodes;
      };
    }
    changed |= ShowNodes(set.nodes, numNodes, selectNear);
  };
  DrawReorderableBubbleList(_drag, list);
  if (toRemove >= 0) {
    sets.erase(sets.begin() + toRemove);
    _openSet = -1;
    changed = true;
  }
  if (ImGui::Button("Add Link")) {
    sets.emplace_back();
    _openSet = mochi::isize(sets) - 1;
    changed = true;
  }
  ImGui::SetItemTooltip(
      "With several links, the model is skinned to them: each link alone skins its own nodes, and "
      "the others by inverse squared distance to each link's nodes.");
  if (changed) {
    _pending.try_emplace(key, Pending{.modelPath = modelPath, .stamp = FileStamp(modelPath)})
        .first->second.sets = std::move(sets);
  }
  if (_pending.contains(key)) {
    ImGui::TextDisabled("Pending: Rebuild Models applies it to the model.");
  }
  return changed;
}

bool ConstrainedNodesEdits::ShowNodes(
    std::vector<int>& nodes,
    int numNodes,
    std::function<std::vector<int>(mochi::real, mochi::Error&)> const& selectNear) {
  constexpr ImVec4 kWarningColor{1.0f, 0.65f, 0.15f, 1.0f};
  bool changed = false;
  _state.hoveredNode = -1;
  int const outOfRange = static_cast<int>(
      std::ranges::count_if(nodes, [&](int node) { return node < 0 || node >= numNodes; }));
  ImGui::Text("%d constrained nodes", static_cast<int>(nodes.size()));
  if (nodes.empty() || outOfRange > 0) {
    ImGui::SameLine();
    ImGui::TextColored(
        kWarningColor,
        ICON_FA_EXCLAMATION_TRIANGLE " %s",
        nodes.empty() ? "none: Mochi needs at least one"
                      : (std::to_string(outOfRange) + " out of range").c_str());
  }

  ImGui::BeginDisabled(!selectNear);
  ImGui::AlignTextToFramePadding();
  ImGui::TextUnformatted("Within");
  ImGui::SameLine();
  ImGui::SetNextItemWidth(ImGui::GetFontSize() * 5.0f);
  ImGui::DragFloat("##AutoSelectDistance", &_state.distanceMm, 0.1f, 0.0f, 1000.0f, "%.1f mm");
  bool const select =
      ImGui::IsItemDeactivatedAfterEdit() && !ImGui::IsKeyPressed(ImGuiKey_Escape, false);
  ImGui::EndDisabled();
  ImGui::SetItemTooltip(
      selectNear
          ? "Changing it replaces the constrained nodes with the nodes at most this far from "
            "the link's surface (inside included)."
          : "The link has no collider to measure distances to.");
  if (select) {
    mochi::Error error;
    std::vector<int> selection = selectNear(_state.distanceMm * 1e-3f, error);
    _state.error = error.IsOK() ? "" : error.ToString();
    if (error.IsOK()) {
      nodes = std::move(selection);
      changed = true;
    }
  }
  ImGui::SameLine();
  ImGui::Checkbox("Show All", &_state.showAll);
  ImGui::SameLine();
  ImGui::BeginDisabled(nodes.empty());
  if (ImGui::Button("Clear")) {
    nodes.clear();
    changed = true;
  }
  ImGui::EndDisabled();
  if (!_state.error.empty()) {
    ImGui::TextColored(kWarningColor, "Failed: %s", _state.error.c_str());
  }

  int toDelete = -1;
  if (!nodes.empty() &&
      ImGui::BeginTable(
          "##ConstrainedNodes",
          2,
          ImGuiTableFlags_RowBg | ImGuiTableFlags_ScrollY,
          ImVec2(0.0f, std::min(200.0f, ImGui::GetFrameHeight() * (nodes.size() + 0.5f))))) {
    ImGui::TableSetupColumn("Node");
    ImGui::TableSetupColumn("##Delete", ImGuiTableColumnFlags_WidthFixed, ImGui::GetFrameHeight());
    ImGuiListClipper clipper;
    clipper.Begin(static_cast<int>(nodes.size()));
    while (clipper.Step()) {
      for (int i = clipper.DisplayStart; i < clipper.DisplayEnd; ++i) {
        ImGui::PushID(i);
        ImGui::TableNextRow();
        ImGui::TableNextColumn();
        ImGui::Selectable(
            std::to_string(nodes[i]).c_str(),
            false,
            ImGuiSelectableFlags_SpanAllColumns | ImGuiSelectableFlags_AllowOverlap);
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
          _state.hoveredNode = nodes[i];
        }
        ImGui::TableNextColumn();
        if (ImGui::SmallButton(ICON_FA_TIMES)) {
          toDelete = i;
        }
        ImGui::PopID();
      }
    }
    ImGui::EndTable();
  }
  if (toDelete >= 0) {
    nodes.erase(nodes.begin() + toDelete);
    changed = true;
  }
  return changed;
}

void ConstrainedNodesEdits::Draw(
    std::string const& key,
    mochi::prefab::NestedSoftActorPrefab const& soft,
    StagedActor const& staged,
    mochi_renderer::Scene& scene,
    mochi::CoordinateSpaceConverter const& editorToRenderer) {
  std::vector<ConstrainedNodeSet> const sets = Shown(key, soft);
  if (_openSet >= 0 && _openSet < mochi::isize(sets)) {
    DrawConstrainedNodes(
        scene, editorToRenderer, staged, sets[_openSet].nodes, _state.hoveredNode, _state.showAll);
  }
}

void ConstrainedNodesEdits::Keep(std::map<std::string, std::string> users) {
  _users = std::move(users);
  std::erase_if(_pending, [&](auto const& entry) {
    auto const it = _users.find(entry.first);
    if (it != _users.end() && it->second == entry.second.modelPath &&
        FileStamp(entry.second.modelPath) != entry.second.stamp) {
      MOCHI_LOG_WARNING(
          "Dropped the pending constrained node edits of %s: its model changed on disk.",
          entry.first.c_str());
      return true;
    }
    return it == _users.end() || it->second != entry.second.modelPath;
  });
}

std::string ConstrainedNodesEdits::Problem(
    std::map<std::string, Pending> const& resolved,
    mochi::Path const& self,
    std::function<bool(std::string const& key)> const& blended) const {
  if (auto const* const owner = Assets().FindAssetByPath(self); owner && owner->IsReadOnly()) {
    return "The asset is read-only.";
  }
  // What a rebuild writes into the model: the sets' nodes and, with several, their bones
  auto const written = [](std::vector<ConstrainedNodeSet> sets) {
    for (auto& set : sets) {
      std::ranges::sort(set.nodes);
      set.link.clear();
      set.bone = sets.size() > 1 ? set.bone : -1;
    }
    return sets;
  };
  for (auto a = resolved.begin(); a != resolved.end(); ++a) {
    auto const& [key, pending] = *a;
    auto const* const model = Assets().LoadMochiModelAsset(mochi::Path(pending.modelPath));
    if (model != nullptr && model->IsReadOnly()) {
      return pending.modelPath + " is read-only.";
    }
    if (pending.sets.size() > 1 && std::ranges::any_of(_users, [&](auto const& user) {
          return user.second == pending.modelPath && blended(user.first);
        })) {
      return key +
          "'s model is blended with the skin, which needs its skinning unchanged: use "
          "one link.";
    }
    mochi::Error error;
    CheckConstrainedNodes(pending.modelPath, pending.sets, error);
    if (!error.IsOK()) {
      return key + ": " + error.GetDescription();
    }
    for (auto b = std::next(a); b != resolved.end(); ++b) {
      if (b->second.modelPath == pending.modelPath &&
          written(b->second.sets) != written(pending.sets)) {
        return key + " and " + b->first + " share a model but constrain different nodes.";
      }
    }
  }
  return {};
}

bool ConstrainedNodesEdits::ShowRebuildButton(
    mochi::Path const& self,
    std::function<void(std::string const& key, ConstrainedNodeSet& set)> const& setBones,
    std::function<void(std::string const& key, std::string const& link)> const& setLink,
    std::function<bool(std::string const& key)> const& blended) {
  constexpr char kPopup[] = "Rebuild Models";
  constexpr ImVec4 kWarningColor{1.0f, 0.65f, 0.15f, 1.0f};
  if (_pending.empty()) {
    return false;
  }
  std::string const label = "Rebuild Models (" + std::to_string(_pending.size()) + ")...";
  if (ImGui::Button(label.c_str(), ImVec2(-1.0f, 0.0f))) {
    ImGui::OpenPopup(kPopup);
    _resolved = {};
  }
  ImGui::SetItemTooltip(
      "Constrained node edits rewrite their models. The viewport shows them; the simulation keeps the "
      "models as last built until they are rebuilt. Saving needs a rebuild or a discard first.");
  if (!ImGui::BeginPopupModal(kPopup, nullptr, ImGuiWindowFlags_AlwaysAutoResize)) {
    return false;
  }
  ImGui::TextUnformatted("Rebuilding rewrites these files, and saves the asset:");
  for (auto const& [key, pending] : _pending) {
    ImGui::BulletText("%s: %s", key.c_str(), pending.modelPath.c_str());
    ImGui::Indent();
    for (auto const* referencer : Assets().GetReferencersToPath(mochi::Path(pending.modelPath))) {
      auto const* const asset = dynamic_cast<Asset const*>(referencer);
      if (asset == nullptr || asset->GetPath() != self) {
        ImGui::TextColored(
            kWarningColor,
            ICON_FA_EXCLAMATION_TRIANGLE " Also used by %s",
            referencer->GetReferencerName().c_str());
      }
    }
    int const sharing = static_cast<int>(std::ranges::count_if(_users, [&](auto const& user) {
      return user.first != key && user.second == pending.modelPath;
    }));
    if (sharing > 0) {
      ImGui::TextColored(
          kWarningColor,
          ICON_FA_EXCLAMATION_TRIANGLE " Also used by %d other nested soft actor(s) here",
          sharing);
    }
    ImGui::Unindent();
  }
  auto const resolve = [&] {
    Resolved fresh{.from = _pending, .edits = _pending};
    for (auto& [key, pending] : fresh.edits) {
      for (ConstrainedNodeSet& set : pending.sets) {
        setBones(key, set);
      }
    }
    fresh.problem = Problem(fresh.edits, self, blended);
    return fresh;
  };
  // Resolved when the popup opens or the edits change, since resolving a bone can build the bot
  if (_resolved.from != _pending) {
    _resolved = resolve();
  }
  if (!_resolved.problem.empty()) {
    ImGui::TextColored(kWarningColor, "%s", _resolved.problem.c_str());
  }
  bool rebuilt = false;
  ImGui::BeginDisabled(!_resolved.problem.empty());
  if (ImGui::Button("Rebuild")) {
    // Undo can change the links or mods without changing the edits, so resolve them again
    _resolved = resolve();
    if (_resolved.problem.empty()) {
      mochi::Error error;
      for (std::string const& key : Rebuild(_resolved.edits, error)) {
        auto const& sets = _resolved.edits.at(key).sets;
        setLink(key, sets.size() == 1 ? sets[0].link : std::string());
        _pending.erase(key);
        rebuilt = true;
      }
      if (!error.IsOK()) {
        MOCHI_LOG_ERROR("Rebuild Models failed: %s", error.GetDescription());
      }
      ImGui::CloseCurrentPopup();
    }
  }
  ImGui::EndDisabled();
  ImGui::SameLine();
  if (ImGui::Button("Discard Edits")) {
    _pending.clear();
    ImGui::CloseCurrentPopup();
  }
  ImGui::SameLine();
  if (ImGui::Button("Cancel")) {
    ImGui::CloseCurrentPopup();
  }
  ImGui::EndPopup();
  return rebuilt;
}

std::vector<std::string> ConstrainedNodesEdits::Rebuild(
    std::map<std::string, Pending> const& resolved,
    mochi::Error& error) {
  std::map<std::string, std::vector<ConstrainedNodeSet>> models;
  for (auto const& [key, pending] : resolved) {
    models.try_emplace(pending.modelPath, pending.sets);
  }
  std::vector<std::string> rebuilt;
  for (std::string const& modelPath : WriteConstrainedNodes(models, error)) {
    Assets().InvalidateShapeCachesForPath(mochi::Path(modelPath));
    if (auto* const model = Assets().LoadMochiModelAsset(mochi::Path(modelPath))) {
      model->ReloadFromDisk();
    }
    for (auto const& [key, pending] : resolved) {
      if (pending.modelPath == modelPath) {
        rebuilt.push_back(key);
      }
    }
  }
  return rebuilt;
}

void ConstrainedNodesEdits::Rename(std::string const& from, std::string const& to) {
  auto node = _pending.extract(from);
  if (!node.empty() && !to.empty()) {
    node.key() = to;
    _pending.insert(std::move(node));
  }
}

bool ConstrainedNodesEdits::HasPending() const {
  return !_pending.empty();
}

} // namespace superdex::studio
