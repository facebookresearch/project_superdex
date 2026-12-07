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

#include "MochiDebugDrawComponent.h"

#include "MochiDebugDrawLines.h"

#include "Engine/CollisionProfile.h"
#include "EngineDefines.h"
#include "LocalVertexFactory.h"
#include "MaterialDomain.h"
#include "Materials/Material.h"
#include "Materials/MaterialRelevance.h"
#include "PrimitiveSceneProxy.h"
#include "PrimitiveViewRelevance.h"
#include "RenderingThread.h"
#include "SceneInterface.h"
#include "SceneManagement.h"
#include "StaticMeshResources.h"
#include "UObject/ConstructorHelpers.h"

/** Draws the lines of a UMochiDebugDrawComponent as one non-indexed line list. */
class FMochiDebugDrawSceneProxy final : public FPrimitiveSceneProxy {
 public:
  explicit FMochiDebugDrawSceneProxy(const UMochiDebugDrawComponent* Component)
      : FPrimitiveSceneProxy(Component),
        VertexFactory(GetScene().GetFeatureLevel(), "FMochiDebugDrawSceneProxy") {
    UMaterialInterface* LineMaterial =
        Component->bForeground ? Component->ForegroundMaterial.Get() : Component->Material.Get();
    if (!LineMaterial) {
      LineMaterial = UMaterial::GetDefaultMaterial(MD_Surface);
    }
    MaterialProxy = LineMaterial->GetRenderProxy();
    MaterialRelevance = LineMaterial->GetRelevance_Concurrent(GetScene().GetFeatureLevel());
    bWillEverBeLit = false;
    ENQUEUE_RENDER_COMMAND(MochiDebugDrawInit)
    ([this, InLines = Component->Lines](FRHICommandListImmediate& RHICmdList) mutable {
      SetLines_RenderThread(RHICmdList, InLines);
      ReleaseDebugDrawLinesAsync(MoveTemp(InLines));
    });
  }

  virtual ~FMochiDebugDrawSceneProxy() {
    ReleaseResources();
  }

  /** Upload InLines, growing the buffers if they are too small. */
  void SetLines_RenderThread(
      FRHICommandListBase& RHICmdList,
      const TSharedPtr<const FMochiDebugDrawLines>& InLines) {
    NumVertices = InLines ? InLines->Positions.Num() : 0;
    if (NumVertices == 0) {
      return;
    }
    check(InLines->Colors.Num() == static_cast<int32>(NumVertices));
    if (NumVertices > VertexBuffers.PositionVertexBuffer.GetNumVertices()) {
      InitBuffers(RHICmdList, FMath::RoundUpToPowerOfTwo(NumVertices));
    }
    WriteBuffer(RHICmdList, VertexBuffers.PositionVertexBuffer, InLines->Positions);
    WriteBuffer(RHICmdList, VertexBuffers.ColorVertexBuffer, InLines->Colors);
  }

  virtual void GetDynamicMeshElements(
      const TArray<const FSceneView*>& Views,
      const FSceneViewFamily& ViewFamily,
      uint32 VisibilityMap,
      FMeshElementCollector& Collector) const override {
    if (NumVertices == 0) {
      return;
    }
    for (int32 ViewIndex = 0; ViewIndex < Views.Num(); ++ViewIndex) {
      if (!(VisibilityMap & (1 << ViewIndex))) {
        continue;
      }
      FMeshBatch& Mesh = Collector.AllocateMesh();
      Mesh.VertexFactory = &VertexFactory;
      Mesh.MaterialRenderProxy = MaterialProxy;
      Mesh.Type = PT_LineList;

      FDynamicPrimitiveUniformBuffer& DynamicUniformBuffer =
          Collector.AllocateOneFrameResource<FDynamicPrimitiveUniformBuffer>();
      DynamicUniformBuffer.Set(
          Collector.GetRHICommandList(),
          FMatrix::Identity,
          FMatrix::Identity,
          GetBounds(),
          GetLocalBounds(),
          false,
          false,
          false);

      FMeshBatchElement& Element = Mesh.Elements[0];
      Element.PrimitiveUniformBufferResource = &DynamicUniformBuffer.UniformBuffer;
      Element.FirstIndex = 0;
      Element.NumPrimitives = NumVertices / 2;
      Element.MinVertexIndex = 0;
      Element.MaxVertexIndex = NumVertices - 1;
      Collector.AddMesh(ViewIndex, Mesh);
    }
  }

  virtual FPrimitiveViewRelevance GetViewRelevance(const FSceneView* View) const override {
    FPrimitiveViewRelevance Result;
    Result.bDrawRelevance = IsShown(View);
    Result.bShadowRelevance = IsShadowCast(View);
    Result.bDynamicRelevance = true;
    Result.bRenderInMainPass = ShouldRenderInMainPass();
    Result.bUsesLightingChannels = GetLightingChannelMask() != GetDefaultLightingChannelMask();
    Result.bRenderCustomDepth = ShouldRenderCustomDepth();
    Result.bTranslucentSelfShadow = bCastVolumetricTranslucentShadow;
    MaterialRelevance.SetPrimitiveViewRelevance(Result);
    Result.bVelocityRelevance = DrawsVelocity() && Result.bOpaque && Result.bRenderInMainPass;
    return Result;
  }

  virtual bool CanBeOccluded() const override {
    return !MaterialRelevance.bDisableDepthTest;
  }

  virtual uint32 GetMemoryFootprint() const override {
    return sizeof(*this) + GetAllocatedSize();
  }

  virtual SIZE_T GetTypeHash() const override {
    static SIZE_T UniquePointer;
    return reinterpret_cast<SIZE_T>(&UniquePointer);
  }

 private:
  void ReleaseResources() {
    VertexFactory.ReleaseResource();
    VertexBuffers.PositionVertexBuffer.ReleaseResource();
    VertexBuffers.StaticMeshVertexBuffer.ReleaseResource();
    VertexBuffers.ColorVertexBuffer.ReleaseResource();
  }

  void InitBuffers(FRHICommandListBase& RHICmdList, uint32 Capacity) {
    ReleaseResources();

    constexpr bool bNeedsCPUAccess = false;
    VertexBuffers.PositionVertexBuffer.Init(Capacity, bNeedsCPUAccess);
    VertexBuffers.ColorVertexBuffer.Init(Capacity, bNeedsCPUAccess);
    // The material reads only vertex colors, so the tangents and UVs stay zero.
    FStaticMeshVertexBuffer& TangentsAndUVs = VertexBuffers.StaticMeshVertexBuffer;
    TangentsAndUVs.Init(Capacity, /*InNumTexCoords=*/1, bNeedsCPUAccess);
    FMemory::Memzero(TangentsAndUVs.GetTangentData(), TangentsAndUVs.GetTangentSize());
    FMemory::Memzero(TangentsAndUVs.GetTexCoordData(), TangentsAndUVs.GetTexCoordSize());
    VertexBuffers.PositionVertexBuffer.InitResource(RHICmdList);
    VertexBuffers.ColorVertexBuffer.InitResource(RHICmdList);
    TangentsAndUVs.InitResource(RHICmdList);

    FLocalVertexFactory::FDataType Data;
    VertexBuffers.PositionVertexBuffer.BindPositionVertexBuffer(&VertexFactory, Data);
    TangentsAndUVs.BindTangentVertexBuffer(&VertexFactory, Data);
    TangentsAndUVs.BindTexCoordVertexBuffer(&VertexFactory, Data);
    VertexBuffers.ColorVertexBuffer.BindColorVertexBuffer(&VertexFactory, Data);
    VertexFactory.SetData(RHICmdList, Data);
    VertexFactory.InitResource(RHICmdList);
  }

  template <typename ElementType>
  static void WriteBuffer(
      FRHICommandListBase& RHICmdList,
      FVertexBuffer& Buffer,
      const TArray<ElementType>& Elements) {
    const uint32 Size = Elements.Num() * sizeof(ElementType);
    void* const Dest = RHICmdList.LockBuffer(Buffer.VertexBufferRHI, 0, Size, RLM_WriteOnly);
    FMemory::Memcpy(Dest, Elements.GetData(), Size);
    RHICmdList.UnlockBuffer(Buffer.VertexBufferRHI);
  }

  FMaterialRenderProxy* MaterialProxy = nullptr;
  FMaterialRelevance MaterialRelevance;
  FLocalVertexFactory VertexFactory;
  FStaticMeshVertexBuffers VertexBuffers;
  uint32 NumVertices = 0;
};

UMochiDebugDrawComponent::UMochiDebugDrawComponent() {
  static ConstructorHelpers::FObjectFinder<UMaterialInterface> MaterialAsset(
      TEXT("/SuperDexPhysics/Materials/M_MochiDebugDraw.M_MochiDebugDraw"));
  static ConstructorHelpers::FObjectFinder<UMaterialInterface> ForegroundMaterialAsset(
      TEXT("/SuperDexPhysics/Materials/M_MochiDebugDrawForeground.M_MochiDebugDrawForeground"));
  Material = MaterialAsset.Object;
  ForegroundMaterial = ForegroundMaterialAsset.Object;
  CastShadow = false;
  bSelectable = false;
  TranslucencySortPriority = TNumericLimits<int16>::Max();
  PrimaryComponentTick.bCanEverTick = false;
  UPrimitiveComponent::SetCollisionProfileName(UCollisionProfile::NoCollision_ProfileName);
}

void UMochiDebugDrawComponent::SetLines(TSharedPtr<const FMochiDebugDrawLines> InLines) {
  ReleaseDebugDrawLinesAsync(MoveTemp(Lines));
  Lines = MoveTemp(InLines);
  MarkRenderDynamicDataDirty();
}

void UMochiDebugDrawComponent::SetForeground(bool bInForeground) {
  if (bForeground != bInForeground) {
    bForeground = bInForeground;
    MarkRenderStateDirty();
  }
}

FPrimitiveSceneProxy* UMochiDebugDrawComponent::CreateSceneProxy() {
  return new FMochiDebugDrawSceneProxy(this);
}

FBoxSphereBounds UMochiDebugDrawComponent::CalcBounds(const FTransform& LocalToWorld) const {
  return FBoxSphereBounds(FVector::ZeroVector, FVector(HALF_WORLD_MAX), HALF_WORLD_MAX);
}

void UMochiDebugDrawComponent::GetUsedMaterials(
    TArray<UMaterialInterface*>& OutMaterials,
    bool bGetDebugMaterials) const {
  if (Material) {
    OutMaterials.Add(Material);
  }
  if (ForegroundMaterial) {
    OutMaterials.Add(ForegroundMaterial);
  }
}

void UMochiDebugDrawComponent::SendRenderDynamicData_Concurrent() {
  Super::SendRenderDynamicData_Concurrent();
  if (SceneProxy) {
    ENQUEUE_RENDER_COMMAND(MochiDebugDrawSetLines)
    ([Proxy = static_cast<FMochiDebugDrawSceneProxy*>(SceneProxy),
      InLines = Lines](FRHICommandListImmediate& RHICmdList) mutable {
      Proxy->SetLines_RenderThread(RHICmdList, InLines);
      ReleaseDebugDrawLinesAsync(MoveTemp(InLines));
    });
  }
}
