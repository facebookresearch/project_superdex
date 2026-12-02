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

#include "CoreMinimal.h"
#include "MochiDynamicMeshUtil.h"

// A SuperDex Studio deformable actor's GLB render model, as Unreal draws it: the actor's visual
// mesh, with the render model's material and per-vertex attributes. Unlike Studio, Unreal never
// draws the render model's own positions, so they and its placement in the prefab are not checked.
namespace SuperDexDeformableRenderModel {

// The per-vertex attributes of a GLB's one mesh primitive, in accessor order.
struct FRenderModelAttributes {
  int32 NumVertices = 0;
  TArray<uint32> TriangleIndices;
  // TEXCOORD_0, or empty if the primitive has none.
  TArray<FVector2f> UVs;
  // COLOR_0 as linear RGBA, or empty if the primitive has none.
  TArray<FLinearColor> Colors;
};

// What of an actor's visual mesh a render model must match, and which of the actor's meshes is
// drawn. NumNodes is 0 for no visual mesh. Connectivity views the Mochi shape's storage
// (mochi::MeshDataView owns nothing), so it is valid while the shape is.
struct FVisualMeshTopology {
  int32 NumNodes = 0;
  TConstArrayView<int32> Connectivity;
  EMochiRenderMeshSource DrawnSource = EMochiRenderMeshSource::Surface;
};

// Reads the GLB at Path, which must have exactly one mesh primitive, with no texture-coordinate set
// other than TEXCOORD_0, and require no glTF extension beyond those GLTFCore lists as supported,
// which excludes mesh compression. Otherwise returns false with the reason, as it does on platforms
// without runtime mesh import (e.g. Android).
bool ReadRenderModelAttributes(
    const FString& Path,
    FRenderModelAttributes& OutAttributes,
    FString& OutReason);

// Why NumUVs UVs and NumColors colors, indexed by visual-mesh node, can't be drawn on a mesh drawn
// from Source with NumVertices vertices, or empty if they can: Source must be the visual mesh, and
// each count must be 0 or NumVertices.
FString CheckAttributesFitDrawnMesh(
    EMochiRenderMeshSource Source,
    int32 NumVertices,
    int32 NumUVs,
    int32 NumColors);

// Why Attributes can't be drawn on VisualMesh, or empty if they can: they must fit the drawn mesh
// (CheckAttributesFitDrawnMesh), and the render model must have the visual mesh's vertex count and
// triangle indices, so that render-model vertex i is visual-mesh node i. A consistent global swap
// of the first two indices of every triangle from a mirrored Mochi bake is accepted.
FString CheckRenderModelLink(
    const FRenderModelAttributes& Attributes,
    const FVisualMeshTopology& VisualMesh);

} // namespace SuperDexDeformableRenderModel
