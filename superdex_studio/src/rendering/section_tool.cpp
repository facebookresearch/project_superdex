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

#include "rendering/section_tool.h"

#include "app/app.h"
#include "meshing/processing_modifiers/processing_mesh_utils.h"
#include "rendering/measure_tool.h"
#include "rendering/stats.h"
#include "rendering/viewport.h"
#include "ui/imgui_widgets.h"

#include <mochi_renderer/debug.h>
#include <mochi_renderer/material.h>
#include <mochi_renderer/mesh.h>
#include <mochi_renderer/resource_manager.h>
#include <mochi_renderer/scene.h>
#include <mochi_renderer/scene_object.h>
#include <mochi_renderer/type_conversions.h>
#include <mochi_renderer/utils.h> // mochi_renderer::MeshSection

#include <mochi_core/geometry/aabb.h>
#include <mochi_core/utils/dynamic_array.h>
#include <mochi_core/utils/math_utils.h>
#include <mochi_core/utils/nd_array_utils.h>
#include <mochi_core/utils/quaternion.h>
#include <mochi_core/utils/span.h>

#include <ImGuizmo.h>
#include <imgui.h>

#include <math/mat4.h>
#include <math/quat.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <memory>
#include <numbers>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace superdex::studio {

namespace {

using mochi::Int3;
using mochi::real;
using mochi::Real3;

constexpr Real3 kPlaneLocalNormal = {real(0), real(0), real(1)};
constexpr filament::math::float4 kPlaneOutlineColor{0.3f, 0.75f, 1.0f, 1.0f};
constexpr filament::math::float4 kPlaneFillColor{0.3f, 0.75f, 1.0f, 0.15f};
// Half the side of the drawn plane when there is nothing to size it to [m].
constexpr real kDefaultPlaneHalfSize = real(0.1);
// Darker cut faces take this fraction of their mesh's color.
constexpr float kCapShade = 0.6f;
// The least saturation and value contrasting cut faces are given.
constexpr float kContrastMinSaturation = 0.6f;
constexpr float kContrastMinValue = 0.8f;

bool IsCuttable(mochi::MeshData const& mesh) {
  return (mesh.nodesPerElement == 3 || mesh.nodesPerElement == 4) && mesh.GetNumElements() > 0;
}

// The rotation taking +Z to the unit vector @p normal.
mochi::Quaternion RotationFromZ(Real3 const& normal) {
  Real3 const axis = mochi::Cross(kPlaneLocalNormal, normal);
  real const sine = mochi::Norm(axis);
  real const cosine = mochi::Dot(kPlaneLocalNormal, normal);
  constexpr real kParallelSine = real(1e-6);
  if (sine < kParallelSine) {
    return cosine > 0 ? mochi::Quaternion::Identity()
                      : mochi::Quaternion::RotationX(std::numbers::pi_v<real>);
  }
  return mochi::Quaternion::FromAxisAngle(axis / sine, std::atan2(sine, cosine));
}

// @p triangles over @p nodes as a renderer section, holding only the nodes they use.
mochi_renderer::MeshSection SectionFromTriangles(
    mochi::Span<Real3 const> nodes,
    mochi::Span<Int3 const> triangles) {
  mochi::MeshData mesh;
  mesh.nodesPerElement = 3;
  mesh.connectivity.reserve(3 * triangles.size());
  std::vector<int> index(nodes.size(), -1);
  for (Int3 const& triangle : triangles) {
    for (int const node : triangle) {
      int& i = index[static_cast<std::size_t>(node)];
      if (i < 0) {
        i = mesh.GetNumNodes();
        mochi::Append(mesh.coordinates, nodes[node]);
      }
      mesh.connectivity.push_back(i);
    }
  }
  return processing::SectionFromMeshData(mesh);
}

} // namespace

struct SectionTool::Materials {
  std::shared_ptr<mochi_renderer::MaterialInstance> solid;
  std::shared_ptr<mochi_renderer::MaterialInstance> cap;
  std::shared_ptr<mochi_renderer::MaterialInstance> front;
  // A see-through surface casting a full shadow would darken the solid half behind it.
  bool frontCastsShadows = true;
  filament::math::float4 edges;
};

//--------------------------------------------------------------------------------------------------
// TOOL
//--------------------------------------------------------------------------------------------------

char const* SectionTool::GetWindowName() {
  return "Section";
}

SectionTool::SectionTool(SuperDexStudio* studio, Viewport* viewport)
    : _studio(studio), _viewport(viewport) {}

SectionTool::~SectionTool() {
  // The editor's objects are its own to show again: by now it may be destroying them.
  for (auto& [anchor, state] : _states) {
    DestroyMeshes(state);
  }
}

void SectionTool::SetTargetProvider(TargetProvider provider) {
  _targetProvider = std::move(provider);
}

bool SectionTool::IsAvailable() const {
  return static_cast<bool>(_targetProvider);
}

void SectionTool::RevealWindow() {
  _studio->GetWindowVisible(GetWindowName()) = true;
  _pendingWindowFocus = true;
}

void SectionTool::Toggle() {
  if (_active && !_studio->GetWindowVisible(GetWindowName())) {
    RevealWindow();
    return;
  }
  SetActive(!_active);
}

void SectionTool::SetActive(bool active) {
  if (active == _active) {
    return;
  }
  if (active && !IsAvailable()) {
    return;
  }
  _active = active;
  if (_active) {
    _viewport->GetMeasureTool()->SetActive(false);
    RevealWindow();
    if (!_planePlaced) {
      _targets.clear();
      _targetProvider(_targets);
      UpdateBounds();
      PlaceFacingCamera();
      _planePlaced = true;
    }
    return;
  }

  // Give the editor's objects back with the visibility it asks for now, not as of the last frame.
  _targets.clear();
  _targetProvider(_targets);
  for (SectionTarget const& target : _targets) {
    for (auto const& [object, visible] : target.replaced) {
      if (object != nullptr) {
        object->SetVisible(visible);
      }
    }
  }
  for (auto& [anchor, state] : _states) {
    DestroyMeshes(state);
  }
  _states.clear();
  _targets.clear();
  _gizmoWasUsing = false;
  _plane = _committedPlane;
}

void SectionTool::OnSceneObjectDestroyed(mochi_renderer::SceneObject const* object) {
  auto const it = _states.find(object);
  if (it == _states.end()) {
    return;
  }
  DestroyMeshes(it->second);
  _states.erase(it);
}

void SectionTool::UpdateBounds() {
  auto const& toEditor = _studio->GetRendererToEditorSpaceConverter();
  std::optional<mochi::Aabb> bounds;
  for (SectionTarget const& target : _targets) {
    if (!target.IsShown()) {
      continue;
    }
    std::optional<mochi::Aabb> const box = EditorSpaceBounds(target.anchor, toEditor);
    if (!box) {
      continue;
    }
    bounds = !bounds ? *box
                     : mochi::Aabb(
                           mochi::Min(bounds->VGetMin(), box->VGetMin()),
                           mochi::Max(bounds->VGetMax(), box->VGetMax()));
  }
  _hasBounds = bounds.has_value();
  if (_hasBounds) {
    _boundsCenter = bounds->GetCenter();
    _boundsRadius = mochi::Norm(bounds->GetSize()) * real(0.5);
  }
}

void SectionTool::PlaceFacingCamera() {
  Real3 const center = _hasBounds ? _boundsCenter : Real3{real(0), real(0), real(0)};
  _plane = mochi::TransformRT(mochi::Quaternion::Identity(), center);
  CommitPlane();
  FaceCamera();
}

void SectionTool::FaceCamera() {
  auto const& scene = *_viewport->GetRenderScene();
  auto const& toEditor = _studio->GetRendererToEditorSpaceConverter();
  if (scene.GetCameraMode() == mochi_renderer::CameraMode::Orthographic) {
    filament::math::double3 const normalRender =
        scene.GetCameraRotation() * filament::math::double3{0.0, 0.0, 1.0};
    SetPlaneNormal(toEditor.DirectionToOutput(mochi_renderer::ToMochi<real>(normalRender)));
    return;
  }
  Real3 const camera =
      toEditor.TranslationToOutput(mochi_renderer::ToMochi<real>(scene.GetCameraPosition()));
  Real3 const toCamera = camera - _plane.GetTranslation();
  if (mochi::Norm(toCamera) > real(0)) {
    SetPlaneNormal(toCamera);
  }
}

void SectionTool::CommitPlane() {
  _committedPlane = _plane;
}

void SectionTool::SetPlaneNormal(Real3 const& normal) {
  _plane = mochi::TransformRT(RotationFromZ(mochi::Normalize(normal)), _plane.GetTranslation());
  CommitPlane();
}

mochi::Plane SectionTool::LocalPlane(mochi_renderer::SceneObject const& anchor) const {
  auto const& toRender = _studio->GetEditorToRendererSpaceConverter();
  Real3 const normal =
      toRender.DirectionToOutput(_committedPlane.TransformDirection(kPlaneLocalNormal));
  Real3 const point = toRender.TranslationToOutput(_committedPlane.GetTranslation());
  // As coefficients of homogeneous points, a plane maps to local space by the transpose of the
  // local-to-world transform.
  filament::math::float4 const local = transpose(anchor.GetWorldTransform()) *
      filament::math::float4(mochi_renderer::ToFilament<float>(normal),
                             static_cast<float>(-mochi::Dot(normal, point)));
  Real3 const localNormal = mochi_renderer::ToMochi<real>(local.xyz);
  real const inverseLength = real(1) / mochi::Norm(localNormal);
  return {localNormal * inverseLength, -static_cast<real>(local.w) * inverseLength};
}

bool SectionTool::ShowGizmo(float const* view, float const* projection) {
  filament::math::mat4f placement =
      filament::math::mat4f::translation(
          mochi_renderer::ToFilament<float>(_plane.GetTranslation())) *
      filament::math::mat4f(mochi_renderer::ToFilament<float>(_plane.GetRotation()));
  // Moving the plane along its normal and tilting it are the only edits that change the cut.
  if (ImGuizmo::Manipulate(
          view,
          projection,
          ImGuizmo::TRANSLATE_Z | ImGuizmo::ROTATE_X | ImGuizmo::ROTATE_Y,
          ImGuizmo::LOCAL,
          &placement[0][0])) {
    filament::math::mat4f const rotation(
        filament::math::float4{normalize(placement[0].xyz), 0.0f},
        filament::math::float4{normalize(placement[1].xyz), 0.0f},
        filament::math::float4{normalize(placement[2].xyz), 0.0f},
        filament::math::float4{0.0f, 0.0f, 0.0f, 1.0f});
    _plane = mochi::TransformRT(
        mochi::Normalize(mochi_renderer::ToMochi(rotation.toQuaternion())),
        mochi_renderer::ToMochi<real>(placement[3].xyz));
  }
  bool const usingNow = ImGuizmo::IsUsing();
  if (_gizmoWasUsing && !usingNow) {
    CommitPlane();
  }
  _gizmoWasUsing = usingNow;
  return ImGuizmo::IsOver() || usingNow;
}

void SectionTool::Sync() {
  if (!_active) {
    return;
  }
  _targets.clear();
  _targetProvider(_targets);
  UpdateBounds();
  for (auto& [anchor, state] : _states) {
    state.listed = false;
  }

  using Clock = std::chrono::steady_clock;
  Clock::duration topologyTime{};
  Clock::duration splitTime{};
  bool recut = false;
  auto const show = [](mochi_renderer::SceneObject* object, bool visible) {
    if (object != nullptr && object->IsVisible() != visible) {
      object->SetVisible(visible);
    }
  };
  for (SectionTarget const& target : _targets) {
    if (target.anchor == nullptr) {
      continue;
    }
    TargetState& state = _states[target.anchor];
    state.listed = true;
    bool const shown = target.IsShown();
    if (shown && !state.mesh.has_value()) {
      state.mesh = target.getMesh();
      if (state.mesh->nodesPerElement == 4) {
        Clock::time_point const start = Clock::now();
        state.tetNeighbors = BuildTetFaceNeighbors(*state.mesh);
        topologyTime += Clock::now() - start;
      }
    }

    // A hidden mesh is not cut until it is shown again, and a mesh that cannot be cut is left as
    // the editor draws it.
    if (!shown || !IsCuttable(*state.mesh)) {
      for (auto const& [object, visible] : target.replaced) {
        show(object, visible);
      }
      show(state.solid, false);
      show(state.cap, false);
      show(state.front, false);
      show(state.edges, false);
      continue;
    }

    mochi::Plane const plane = LocalPlane(*target.anchor);
    Appearance const appearance = AppearanceOf(target);
    bool const planeChanged = state.cutPlane != plane;
    if (planeChanged || state.appearance != appearance) {
      Materials const materials = MakeMaterials(appearance);
      if (planeChanged) {
        Clock::time_point const start = Clock::now();
        RebuildMeshes(
            state, *target.anchor, SplitAtPlane(*state.mesh, state.tetNeighbors, plane), materials);
        splitTime += Clock::now() - start;
        state.cutPlane = plane;
        recut = true;
      } else {
        ApplyMaterials(state, materials);
      }
      state.appearance = appearance;
    }

    // Hidden again every frame: the editor sets its objects' visibility directly whenever its own
    // toggles change.
    for (auto const& [object, visible] : target.replaced) {
      show(object, false);
    }
    show(state.solid, true);
    show(state.cap, true);
    show(state.front, _frontOpacity > 0.0f);
    show(state.edges, _showEdges);
  }

  // A target the editor no longer lists has had its objects destroyed or hidden by the editor, so
  // there is nothing to give back.
  std::erase_if(_states, [this](auto& entry) {
    if (entry.second.listed) {
      return false;
    }
    DestroyMeshes(entry.second);
    return true;
  });
  if (recut) {
    _lastTopologyMs = std::chrono::duration<double, std::milli>(topologyTime).count();
    _lastSplitMs = std::chrono::duration<double, std::milli>(splitTime).count();
  }
}

void SectionTool::RebuildMeshes(
    TargetState& state,
    mochi_renderer::SceneObject& anchor,
    SectionSplit const& split,
    Materials const& materials) {
  DestroyMeshes(state);
  state.numSolidElements = split.numSolidElements;
  state.numFrontElements = split.numFrontElements;

  mochi::Span<Real3 const> const nodes =
      mochi::Unflatten<Real3 const>(mochi::MakeConstSpan(state.mesh->coordinates));
  mochi_renderer::Scene* const scene = _viewport->GetRenderScene();
  // Parented to the anchor so they follow it, and named after it. Not internal: they stand in for
  // the hidden originals, so framing and the ground plane must count them.
  auto const adopt = [&]<typename T>(std::unique_ptr<T> object) -> T* {
    if (!object) {
      return nullptr;
    }
    object->SetName(anchor.GetName());
    object->SetParent(&anchor);
    return scene->AddSceneObjectToScene(std::move(object));
  };
  auto const addSurface = [&](mochi_renderer::MeshSection const& section,
                              mochi::Span<int const> indices,
                              std::shared_ptr<mochi_renderer::MaterialInstance> const& material)
      -> mochi_renderer::SceneObject* {
    if (indices.empty()) {
      return nullptr;
    }
    return adopt(
        mochi_renderer::Mesh::CreateMesh(
            _studio->GetEngine(),
            mochi::MakeConstSpan(section.positions),
            mochi::MakeConstSpan(section.normals),
            indices,
            material,
            /*isDynamic=*/false,
            /*isClosed=*/false));
  };
  // The solid surface and its cap share their nodes, and the edges are drawn over both.
  std::vector<Int3> solid = split.solidSurface;
  solid.insert(solid.end(), split.solidCap.begin(), split.solidCap.end());
  mochi_renderer::MeshSection const solidSection = SectionFromTriangles(nodes, solid);
  mochi::Span<int const> const solidIndices = mochi::MakeConstSpan(solidSection.indices);
  std::size_t const numSurfaceIndices = 3 * split.solidSurface.size();
  state.solid =
      addSurface(solidSection, solidIndices.subspan(0, numSurfaceIndices), materials.solid);
  state.cap = addSurface(solidSection, solidIndices.subspan(numSurfaceIndices), materials.cap);
  mochi_renderer::MeshSection const frontSection = SectionFromTriangles(nodes, split.frontSurface);
  state.front =
      addSurface(frontSection, mochi::MakeConstSpan(frontSection.indices), materials.front);
  if (state.front != nullptr) {
    state.front->SetShadows(materials.frontCastsShadows, true);
  }

  if (!solid.empty()) {
    auto const& resourceManager = _studio->GetResourceManager();
    state.edges = adopt(
        mochi_renderer::WireframeMesh::CreateWireframeMesh(
            _studio->GetEngine(),
            mochi::MakeConstSpan(solidSection.positions),
            mochi::MakeConstSpan(solidSection.normals),
            solidIndices,
            resourceManager.CreateWireframeMaterial(materials.edges),
            resourceManager.CreateWireframeDepthMaterial(),
            /*isClosed=*/state.mesh->nodesPerElement == 4));
  }
}

SectionTool::Appearance SectionTool::AppearanceOf(SectionTarget const& target) const {
  filament::math::float3 const surface = mochi_renderer::ToFilament<float>(target.color);
  return {.surface = surface, .cap = CapColor(surface), .frontOpacity = _frontOpacity};
}

filament::math::float3 SectionTool::CapColor(filament::math::float3 surface) const {
  switch (_capColoring) {
    case CapColoring::Contrasting: {
      // The opposite hue, kept vivid so that a gray mesh also gets a distinct color.
      float hue = 0.0f;
      float saturation = 0.0f;
      float value = 0.0f;
      ImGui::ColorConvertRGBtoHSV(surface.x, surface.y, surface.z, hue, saturation, value);
      filament::math::float3 contrast;
      ImGui::ColorConvertHSVtoRGB(
          std::fmod(hue + 0.5f, 1.0f),
          std::max(saturation, kContrastMinSaturation),
          std::max(value, kContrastMinValue),
          contrast.x,
          contrast.y,
          contrast.z);
      return contrast;
    }
    case CapColoring::Darker:
      return surface * kCapShade;
    case CapColoring::Custom:
      return {_customCapColor[0], _customCapColor[1], _customCapColor[2]};
  }
  return surface;
}

SectionTool::Materials SectionTool::MakeMaterials(Appearance const& appearance) const {
  auto const& resourceManager = _studio->GetResourceManager();
  bool const opaqueFront = appearance.frontOpacity >= 1.0f;
  return {
      .solid = resourceManager.CreateFlatLitOpaqueMaterial(appearance.surface),
      .cap = resourceManager.CreateFlatLitOpaqueMaterial(appearance.cap),
      .front = opaqueFront ? resourceManager.CreateFlatLitOpaqueMaterial(appearance.surface)
                           : resourceManager.CreateFlatLitSeeThroughMaterial(
                                 appearance.surface, appearance.frontOpacity),
      .frontCastsShadows = opaqueFront,
      .edges = {WireframeColorForSurface(appearance.surface), 1.0f}};
}

void SectionTool::ApplyMaterials(TargetState const& state, Materials const& materials) {
  if (state.solid != nullptr) {
    state.solid->SetMaterial(materials.solid);
  }
  if (state.cap != nullptr) {
    state.cap->SetMaterial(materials.cap);
  }
  if (state.front != nullptr) {
    state.front->SetMaterial(materials.front);
    state.front->SetShadows(materials.frontCastsShadows, true);
  }
  if (state.edges != nullptr) {
    state.edges->SetColor(materials.edges);
  }
}

void SectionTool::DestroyMeshes(TargetState& state) const {
  mochi_renderer::Scene* const scene = _viewport->GetRenderScene();
  auto const destroy = [scene](auto*& object) {
    if (object != nullptr) {
      scene->DestroySceneObject(object);
      object = nullptr;
    }
  };
  destroy(state.solid);
  destroy(state.cap);
  destroy(state.front);
  destroy(state.edges);
}

void SectionTool::DrawDebug(mochi_renderer::DebugDraw* debugDraw) const {
  if (!_active || !_showPlane || debugDraw == nullptr) {
    return;
  }
  auto const& toRender = _studio->GetEditorToRendererSpaceConverter();
  real const halfSize = _hasBounds && _boundsRadius > 0 ? _boundsRadius : kDefaultPlaneHalfSize;
  Real3 const origin = _plane.GetTranslation();
  Real3 const u = _plane.TransformDirection(Real3{real(1), real(0), real(0)}) * halfSize;
  Real3 const v = _plane.TransformDirection(Real3{real(0), real(1), real(0)}) * halfSize;
  std::array<Real3, 4> const editorCorners = {
      origin - u - v, origin + u - v, origin + u + v, origin - u + v};
  std::array<filament::math::float3, 4> corners{};
  for (std::size_t i = 0; i < corners.size(); ++i) {
    corners[i] = mochi_renderer::ToFilament<float>(toRender.TranslationToOutput(editorCorners[i]));
  }
  for (std::size_t i = 0; i < corners.size(); ++i) {
    debugDraw->DrawLine(corners[i], corners[(i + 1) % corners.size()], kPlaneOutlineColor);
  }
  // Filled only while the plane is being moved: it previews where the cut will go.
  if (_plane != _committedPlane) {
    debugDraw->DrawSolidTriangle(corners[0], corners[1], corners[2], kPlaneFillColor);
    debugDraw->DrawSolidTriangle(corners[0], corners[2], corners[3], kPlaneFillColor);
  }
}

//--------------------------------------------------------------------------------------------------
// PANEL
//--------------------------------------------------------------------------------------------------

void SectionTool::ShowPlaneControls() {
  if (!ImGui::CollapsingHeader("Plane", ImGuiTreeNodeFlags_DefaultOpen)) {
    return;
  }
  // The plane is put through the meshes when the tool is first switched on, so it is only edited
  // after that.
  ImGui::BeginDisabled(!_active);
  ImGui::HoverableSeparatorText("Normal");
  struct Preset {
    char const* label;
    Real3 normal;
  };
  std::array<Preset, 6> const presets = {{
      {.label = "+X", .normal = {real(1), real(0), real(0)}},
      {.label = "-X", .normal = {real(-1), real(0), real(0)}},
      {.label = "+Y", .normal = {real(0), real(1), real(0)}},
      {.label = "-Y", .normal = {real(0), real(-1), real(0)}},
      {.label = "+Z", .normal = {real(0), real(0), real(1)}},
      {.label = "-Z", .normal = {real(0), real(0), real(-1)}},
  }};
  for (Preset const& preset : presets) {
    if (&preset != presets.data()) {
      ImGui::SameLine();
    }
    if (ImGui::Button(preset.label)) {
      SetPlaneNormal(preset.normal);
    }
  }
  if (ImGui::Button("Face Camera")) {
    FaceCamera();
  }
  ImGui::ItemTooltipWrapped(
      "Turn the plane to face the camera, keeping the half nearer it see-through.");
  ImGui::SameLine();
  if (ImGui::Button("Flip")) {
    SetPlaneNormal(-_plane.TransformDirection(kPlaneLocalNormal));
  }
  ImGui::ItemTooltipWrapped("Swap which half is solid and which is see-through.");

  ImGui::HoverableSeparatorText("Position");
  Real3 const normal = _plane.TransformDirection(kPlaneLocalNormal);
  Real3 origin = _plane.GetTranslation();
  real const distance = mochi::Dot(normal, origin);
  auto offset = static_cast<float>(distance);
  constexpr real kStepsAcrossBounds = 1000;
  constexpr real kMinStep = real(1e-5);
  auto const step = static_cast<float>(std::max(2 * _boundsRadius / kStepsAcrossBounds, kMinStep));
  if (ImGui::DragFloat("Offset", &offset, step, 0.0f, 0.0f, "%.4f m")) {
    origin += normal * (static_cast<real>(offset) - distance);
    _plane.SetTranslation(origin);
  }
  if (ImGui::IsItemDeactivatedAfterEdit()) {
    CommitPlane();
  }
  ImGui::ItemTooltipWrapped(
      "The plane's distance from the origin along its normal. The cut follows when you let go; the "
      "gizmo's arrow in the viewport moves it the same way.");
  ImGui::BeginDisabled(!_hasBounds);
  if (ImGui::Button("Recenter")) {
    _plane.SetTranslation(_boundsCenter - (normal * mochi::Dot(normal, _boundsCenter - origin)));
    CommitPlane();
  }
  ImGui::EndDisabled();
  ImGui::ItemTooltipWrapped(
      "Slide the plane within itself to the middle of the displayed meshes. The cut stays where it "
      "is.");
  ImGui::EndDisabled();
}

void SectionTool::ShowDisplayControls() {
  if (!ImGui::CollapsingHeader("Display", ImGuiTreeNodeFlags_DefaultOpen)) {
    return;
  }
  ImGui::SliderFloat("Front opacity", &_frontOpacity, 0.0f, 1.0f, "%.2f");
  ImGui::ItemTooltipWrapped(
      "Opacity of the half in front of the plane, on the side its normal points to. 0 hides it.");
  ImGui::Checkbox("Element edges", &_showEdges);
  ImGui::ItemTooltipWrapped("Draw the edges of the solid half's faces.");
  char const* const kCapColorings[] = {"Contrasting color", "Darker shade", "Custom color"};
  int capColoring = static_cast<int>(_capColoring);
  if (ImGui::Combo("Cut faces", &capColoring, kCapColorings, IM_ARRAYSIZE(kCapColorings))) {
    _capColoring = static_cast<CapColoring>(capColoring);
  }
  ImGui::ItemTooltipWrapped(
      "How the faces the cut exposes inside a mesh are colored: in a hue opposite the mesh's, in a "
      "darker shade of it, or all in one color you choose.");
  if (_capColoring == CapColoring::Custom) {
    ImGui::ColorEdit3("Cut face color", _customCapColor.data(), ImGuiColorEditFlags_NoInputs);
  }
  ImGui::Checkbox("Show plane", &_showPlane);
}

void SectionTool::ShowTargetList() {
  if (!ImGui::CollapsingHeader("Meshes", ImGuiTreeNodeFlags_DefaultOpen)) {
    return;
  }
  if (!_active) {
    ImGui::TextDisabled("Enable the tool to cut every displayed mesh.");
    return;
  }
  if (std::ranges::none_of(_targets, &SectionTarget::IsShown)) {
    ImGui::TextDisabled("No displayed meshes.");
    return;
  }
  if (ImGui::BeginTable(
          "##SectionMeshes", 3, ImGuiTableFlags_RowBg | ImGuiTableFlags_BordersInnerV)) {
    ImGui::TableSetupColumn("Mesh");
    ImGui::TableSetupColumn("Elements");
    ImGui::TableSetupColumn("Behind / in front");
    ImGui::TableHeadersRow();
    // In the editor's order, which the state map does not keep.
    for (SectionTarget const& target : _targets) {
      auto const it = _states.find(target.anchor);
      if (!target.IsShown() || it == _states.end() || !it->second.cutPlane.has_value()) {
        continue;
      }
      TargetState const& state = it->second;
      ImGui::TableNextRow();
      ImGui::TableNextColumn();
      ImGui::TextUnformatted(target.label.c_str());
      ImGui::TableNextColumn();
      ImGui::Text(
          "%d %s",
          state.numSolidElements + state.numFrontElements,
          state.mesh->nodesPerElement == 4 ? "tets" : "triangles");
      ImGui::TableNextColumn();
      ImGui::Text("%d / %d", state.numSolidElements, state.numFrontElements);
    }
    ImGui::EndTable();
  }
  ImGui::TextDisabled(
      "Last cut took %.1f ms, plus %.1f ms finding element neighbors.",
      _lastSplitMs,
      _lastTopologyMs);
}

void SectionTool::ShowWindow(char const* name, bool* open) {
  if (_pendingWindowFocus) {
    ImGui::SetNextWindowFocus();
    _pendingWindowFocus = false;
  }
  ImGui::Begin(name, open);
  bool const available = IsAvailable();
  ImGui::BeginDisabled(!available);
  bool active = _active;
  if (ImGui::Checkbox("Enable Section Tool", &active)) {
    SetActive(active);
  }
  ImGui::EndDisabled();
  if (!available) {
    ImGui::TextDisabled("Unavailable here.");
  } else if (!_active) {
    ImGui::TextDisabled(
        "Cuts every displayed mesh along a plane: the half behind it is drawn solid, the half in "
        "front see-through. Switches the Measure tool off.");
  }
  ShowPlaneControls();
  ShowDisplayControls();
  ShowTargetList();
  ImGui::End();
}

} // namespace superdex::studio
