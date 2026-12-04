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

#include "rendering/section_geometry.h"

#include <mochi_core/geometry/mesh_data.h>
#include <mochi_core/utils/nd_array.h>
#include <mochi_core/utils/transform_rt.h>

#include <math/vec3.h>

#include <algorithm>
#include <array>
#include <functional>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace mochi_renderer {
class DebugDraw;
class SceneObject;
class WireframeMesh;
} // namespace mochi_renderer

namespace superdex::studio {

class SuperDexStudio;
class Viewport;

//--------------------------------------------------------------------------------------------------
// TARGETS
//--------------------------------------------------------------------------------------------------

// One displayed mesh the Section tool cuts. Editors list these every frame, so a target only has to
// be valid for the frame it was listed in.
struct SectionTarget {
  std::string label;
  // An object drawn from the target's mesh in its own local space. It supplies the world transform,
  // the section meshes are parented to it, and it identifies the target from frame to frame. The
  // mesh is taken to change only with the anchor: an editor changing the geometry replaces the
  // object drawing it, which drops the tool's cut of the old one.
  mochi_renderer::SceneObject* anchor = nullptr;
  // The mesh in the anchor's local space: tetrahedra, cut element by element, or triangles. Called
  // once per anchor, in the frame the target is first shown. A mesh of any other kind is left as
  // the editor draws it.
  std::function<mochi::MeshData()> getMesh;
  mochi::Real3 color = {mochi::real(0.7), mochi::real(0.7), mochi::real(0.7)};
  // The editor's own objects for this mesh, hidden while it is cut, each with the visibility the
  // editor gives it. The tool gives that back when it is switched off.
  std::vector<std::pair<mochi_renderer::SceneObject*, bool>> replaced;

  // Whether the editor currently shows any of its objects for this mesh. Its section is drawn only
  // then.
  bool IsShown() const {
    return std::ranges::any_of(
        replaced, [](auto const& entry) { return entry.first != nullptr && entry.second; });
  }
};

//--------------------------------------------------------------------------------------------------
// TOOL
//--------------------------------------------------------------------------------------------------

// Modal viewport tool for looking inside meshes: a plane splits every displayed mesh in two,
// drawing the half behind it solid and the half in front of it see-through. Tetrahedral meshes are
// split element by element, so the cut face shows the elements themselves.
//
// Owned by @ref Viewport, which shows its gizmo, calls @ref Sync and @ref DrawDebug each frame, and
// forwards scene-object destruction. Editors supply the meshes through @ref SetTargetProvider; in
// an editor that supplies none the tool is unavailable. Moving the plane re-cuts the meshes once,
// when the move is finished. The tool and the Measure tool switch each other off: Measure picks the
// editor's meshes, which are hidden while they are cut.
class SectionTool {
 public:
  // Name of the tool's panel, and the key its visibility is persisted under.
  static char const* GetWindowName();

  // @p viewport must outlive the tool (the viewport owns it).
  SectionTool(SuperDexStudio* studio, Viewport* viewport);
  ~SectionTool();

  SectionTool(SectionTool const&) = delete;
  SectionTool& operator=(SectionTool const&) = delete;
  SectionTool(SectionTool&&) = delete;
  SectionTool& operator=(SectionTool&&) = delete;

  // Fills the list of meshes to cut. Called every frame while the tool is on.
  using TargetProvider = std::function<void(std::vector<SectionTarget>&)>;
  void SetTargetProvider(TargetProvider provider);

  // Whether the tool can be switched on: whether the editor gave it a target provider.
  [[nodiscard]] bool IsAvailable() const;

  bool IsActive() const {
    return _active;
  }
  // Turning the tool on opens and raises its panel and cuts the displayed meshes; turning it off
  // removes the cut and shows the editor's meshes again. The plane is kept for the next time.
  void SetActive(bool active);
  // What the toolbar button and the Show-menu item do. Normally a plain toggle, but when the tool
  // is already on with its panel closed it reopens the panel instead of switching off.
  void Toggle();

  // Draws and handles the plane gizmo. ImGuizmo must already be set up for the viewport; @p view
  // and
  // @p projection are the editor-space camera matrices. Returns whether the gizmo has the mouse.
  bool ShowGizmo(float const* view, float const* projection);

  // Brings the section meshes, and the visibility of the editor's meshes they stand in for, up to
  // date with the targets and the plane. Called once per frame before rendering.
  void Sync();

  // Drops the cut of the target anchored to @p object, which is being destroyed. It is cut again
  // from its new anchor in the next @ref Sync.
  void OnSceneObjectDestroyed(mochi_renderer::SceneObject const* object);

  // Draws the plane's outline, and its fill while it is being moved. A no-op when the tool is off.
  void DrawDebug(mochi_renderer::DebugDraw* debugDraw) const;

  // The Section panel. Pass the studio's visibility flag so the window's close button works.
  void ShowWindow(char const* name, bool* open);

 private:
  // The colors the section meshes are drawn in.
  struct Appearance {
    filament::math::float3 surface;
    filament::math::float3 cap;
    float frontOpacity = 1.0f;

    bool operator==(Appearance const&) const = default;
  };
  // The materials made for an @ref Appearance.
  struct Materials;

  // What the tool keeps for one target between frames, keyed by its anchor, and dropped when the
  // anchor is destroyed. The object pointers are its own section meshes.
  struct TargetState {
    // Fetched from the target in the first frame it is shown.
    std::optional<mochi::MeshData> mesh;
    std::vector<mochi::Int4> tetNeighbors;
    // The plane, in the anchor's local space, and the appearance the section meshes were made with.
    // Unset until the first cut.
    std::optional<mochi::Plane> cutPlane;
    std::optional<Appearance> appearance;
    int numSolidElements = 0;
    int numFrontElements = 0;
    mochi_renderer::SceneObject* solid = nullptr;
    mochi_renderer::SceneObject* cap = nullptr;
    mochi_renderer::SceneObject* front = nullptr;
    mochi_renderer::WireframeMesh* edges = nullptr;
    bool listed = false;
  };

  // Opens the panel (if closed) and queues a request to raise it to the front of its dock node.
  void RevealWindow();
  // Recomputes the box around the targets' anchors from this frame's targets.
  void UpdateBounds();
  // Puts the plane through the middle of the targets, facing the camera.
  void PlaceFacingCamera();
  // Turns the plane about its origin to face the camera.
  void FaceCamera();
  // Makes the plane being edited the one the meshes are cut with.
  void CommitPlane();
  void SetPlaneNormal(mochi::Real3 const& normal);
  // The committed plane in @p anchor's local space.
  mochi::Plane LocalPlane(mochi_renderer::SceneObject const& anchor) const;
  Appearance AppearanceOf(SectionTarget const& target) const;
  // The color of the faces a cut exposes in a mesh of color @p surface.
  filament::math::float3 CapColor(filament::math::float3 surface) const;
  Materials MakeMaterials(Appearance const& appearance) const;
  // Replaces @p state's section meshes with @p split's, made with @p materials.
  // @ref ApplyMaterials changes the materials of meshes already made.
  void RebuildMeshes(
      TargetState& state,
      mochi_renderer::SceneObject& anchor,
      SectionSplit const& split,
      Materials const& materials);
  static void ApplyMaterials(TargetState const& state, Materials const& materials);
  void DestroyMeshes(TargetState& state) const;
  void ShowPlaneControls();
  void ShowDisplayControls();
  void ShowTargetList();

  SuperDexStudio* _studio = nullptr;
  Viewport* _viewport = nullptr;

  TargetProvider _targetProvider;
  // Scratch list refilled by the provider every frame, kept as a member to avoid reallocating.
  std::vector<SectionTarget> _targets;
  std::unordered_map<mochi_renderer::SceneObject const*, TargetState> _states;

  bool _active = false;
  // Editor space; the plane's normal is the transform's local +Z, pointing to the see-through side.
  // `_plane` follows the gizmo and the panel live; `_committedPlane` is what the meshes are cut
  // with.
  mochi::TransformRT _plane;
  mochi::TransformRT _committedPlane;
  // Set the first time the tool is switched on, which puts the plane through the meshes.
  bool _planePlaced = false;
  bool _gizmoWasUsing = false;

  // Box around the targets' anchors, in editor space; sizes the drawn plane and the offset steps.
  bool _hasBounds = false;
  mochi::Real3 _boundsCenter = {};
  mochi::real _boundsRadius = 0;

  float _frontOpacity = 0.25f;
  bool _showEdges = true;
  // How the faces a cut exposes are colored: in a color contrasting with their mesh's, in a darker
  // shade of it, or all in `_customCapColor`.
  enum class CapColoring { Contrasting, Darker, Custom };
  CapColoring _capColoring = CapColoring::Contrasting;
  std::array<float, 3> _customCapColor = {1.0f, 0.85f, 0.2f};
  bool _showPlane = true;

  // How long the last frame that re-cut anything spent on it.
  double _lastTopologyMs = 0.0;
  double _lastSplitMs = 0.0;

  bool _pendingWindowFocus = false;
};

} // namespace superdex::studio
