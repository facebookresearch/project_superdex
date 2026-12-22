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

#include "editors/asset_editor.h"

#include <imgui.h>

#include <algorithm>

#include "app/app.h"
#include "rendering/measure_tool.h"
#include "rendering/section_tool.h"

namespace superdex::studio {

AssetEditor::AssetEditor(SuperDexStudio* studio, Asset* asset) : _studio(studio), _asset(asset) {}

std::string const& AssetEditor::GetTabDisplayName() const {
  return _asset->GetName();
}

ImU32 AssetEditor::GetTabColor() const {
  if (_asset) {
    return _asset->GetColor();
  }
  return IM_COL32_BLACK_TRANS;
}

std::vector<AssetEditor::WindowDeclaration> AssetEditor::GetAuxiliaryWindows() const {
  return {};
}

void AssetEditor::ShowAuxiliaryWindows() {}

char const* AssetEditor::MeasureWindowName() {
  return MeasureTool::GetWindowName();
}

AssetEditor::WindowDeclaration AssetEditor::MeasureWindowDeclaration() {
  return {MeasureWindowName(), /*showByDefault=*/false, DockRegion::SidePanelBottom};
}

void AssetEditor::ShowMeasureWindow() {
  Viewport* const viewport = GetViewport();
  if (viewport == nullptr) {
    return;
  }
  if (bool& open = _studio->GetWindowVisible(MeasureWindowName())) {
    viewport->GetMeasureTool()->ShowWindow(MeasureWindowName(), &open);
  }
}

char const* AssetEditor::SectionWindowName() {
  return SectionTool::GetWindowName();
}

AssetEditor::WindowDeclaration AssetEditor::SectionWindowDeclaration() {
  return {SectionWindowName(), /*showByDefault=*/false, DockRegion::SidePanelBottom};
}

void AssetEditor::ShowSectionWindow() {
  Viewport* const viewport = GetViewport();
  if (viewport == nullptr) {
    return;
  }
  if (bool& open = _studio->GetWindowVisible(SectionWindowName())) {
    viewport->GetSectionTool()->ShowWindow(SectionWindowName(), &open);
  }
}

void AssetEditor::FocusWindowIfOpen(char const* name) {
  if (_studio->GetWindowVisible(name)) {
    ImGui::SetWindowFocus(name);
  }
}

Asset* AssetEditor::GetAsset() const {
  return _asset;
}

bool AssetEditor::IsReadOnly() const {
  return _asset->IsReadOnly();
}

bool AssetEditor::IsDirty() const {
  return _asset->IsDirty();
}

bool AssetEditor::HasPendingEdits() {
  return false;
}

bool AssetEditor::CanSave() {
  if (HasPendingEdits()) {
    MOCHI_LOG_WARNING("Use Rebuild Models or Discard Edits on the pending edits before saving.");
    return false;
  }
  return true;
}

bool AssetEditor::Save() {
  if (CanSave() && _asset->Save()) {
    _asset->SetDirty(false);
    if (_undoStack.IsInitialized()) {
      _undoStack.SetCurrentAsSaved();
    }
    return true;
  }
  return false;
}

UndoStack& AssetEditor::GetUndoStack() {
  return _undoStack;
}

bool AssetEditor::CanUndoRedo() const {
  return true;
}

void AssetEditor::ApplySceneViewSettings(mochi_renderer::SceneViewSettings const&) {}

void AssetEditor::OnAppSettingsChanged(AppSettings const&) {}

std::string const& AssetEditor::GetReferencerName() const {
  return GetTabDisplayName();
}

void AssetEditor::ForEachReferencedPath(
    std::function<void(mochi::Path const&)> const& callback) const {
  callback(_asset->GetPath());
}

bool AssetEditor::RewriteReferencedPath(
    mochi::Path const& /*oldPath*/,
    mochi::Path const& /*newPath*/) {
  // The asset file path changed; previous undo entries refer to a now-stale path.
  // Reset the stack to avoid restoring inconsistent state.
  if (_undoStack.IsInitialized()) {
    _undoStack.Reset();
  }
  // Return true so the reference manager knows we're still tracking the asset.
  return true;
}

void AssetEditor::ShowAbstractViewportBanner(char const* title, std::string const& detail) {
  ImVec2 const titleSize = ImGui::CalcTextSize(title);
  ImVec2 const detailSize = detail.empty() ? ImVec2{0, 0} : ImGui::CalcTextSize(detail.c_str());
  float const width = std::max(titleSize.x, detailSize.x);
  ImVec2 const pad{12.0f, 8.0f};
  ImVec2 const windowPos = ImGui::GetWindowPos();
  float const x = windowPos.x + 0.5f * (ImGui::GetWindowWidth() - width);
  float const y = windowPos.y + 64.0f;
  float const h = titleSize.y + (detail.empty() ? 0.0f : (4.0f + detailSize.y));
  ImDrawList* drawList = ImGui::GetWindowDrawList();
  drawList->AddRectFilled(
      ImVec2(x - pad.x, y - pad.y),
      ImVec2(x + width + pad.x, y + h + pad.y),
      IM_COL32(120, 72, 12, 220),
      6.0f);
  drawList->AddText(ImVec2(x, y), IM_COL32(255, 244, 214, 255), title);
  if (!detail.empty()) {
    drawList->AddText(
        ImVec2(x, y + titleSize.y + 4.0f), IM_COL32(240, 224, 190, 255), detail.c_str());
  }
}

} // namespace superdex::studio
