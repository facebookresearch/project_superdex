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

#include <mochi_core/geometry/model_data.h>

namespace superdex::studio {

// One of a deformable actor's meshes. Mochi reports each triangle mesh's deformed nodes through its
// own pair of position/normal queries; a rod's centerline comes from its pose instead.
enum class DeformableSurface {
  Visual, // ModelData::visualMesh (VisualNodePositions / VisualNodeNormals)
  ContactSkin, // ModelData::contactSkinMesh (ContactSkinNodePositions / ContactSkinNodeNormals)
  Surface, // the actor's tetrahedral boundary or triangle mesh (SurfaceNodePositions / ...Normals)
  Centerline, // a rod's polyline mesh (Actor::GetMesh plus Actor::GetRodPose), drawn as lines
};

// The meshes a staged deformable actor shows: `rendered` in the render slot and `collision` in the
// shape (Collision Only view) slot. The defaults suit an articulated skin, which has neither a
// visual mesh nor a contact skin.
struct DeformableSurfaces {
  DeformableSurface rendered = DeformableSurface::Surface;
  DeformableSurface collision = DeformableSurface::Surface;

  bool operator==(DeformableSurfaces const& other) const = default;
};

// Deformable actors can update a visual mesh only when it has an embedding into the simulation
// mesh; one without is drawn as if it had no visual mesh.
constexpr bool HasDeformableVisualMesh(mochi::ModelData const& model) {
  return model.visualMesh && model.visualMesh->skinning;
}

// A deformable actor is drawn with its visual mesh, else its contact skin, else its own mesh: the
// boundary of a tetrahedral mesh, a triangle surface itself, or the centerline of a polyline. The
// Collision Only view shows what it collides with: its contact skin when it has one and the actor's
// `useContactSkin` is on, else its own mesh.
constexpr DeformableSurfaces ChooseDeformableSurfaces(
    bool isPolyline,
    bool hasVisualMesh,
    bool hasContactSkin,
    bool useContactSkin) {
  DeformableSurface const own =
      isPolyline ? DeformableSurface::Centerline : DeformableSurface::Surface;
  DeformableSurface const rendered = hasVisualMesh ? DeformableSurface::Visual
      : hasContactSkin                             ? DeformableSurface::ContactSkin
                                                   : own;
  return {
      .rendered = rendered,
      .collision = hasContactSkin && useContactSkin ? DeformableSurface::ContactSkin : own};
}

constexpr DeformableSurfaces ChooseDeformableSurfaces(
    mochi::ModelData const& model,
    bool useContactSkin) {
  return ChooseDeformableSurfaces(
      model.mesh && model.mesh->nodesPerElement == 2,
      HasDeformableVisualMesh(model),
      model.contactSkinMesh.has_value(),
      useContactSkin);
}

constexpr char const* DeformableSurfaceLabel(DeformableSurface surface) {
  switch (surface) {
    case DeformableSurface::Visual:
      return "Visual mesh";
    case DeformableSurface::ContactSkin:
      return "Contact skin";
    case DeformableSurface::Surface:
      return "Surface";
    case DeformableSurface::Centerline:
      return "Centerline";
  }
  return "";
}

} // namespace superdex::studio
