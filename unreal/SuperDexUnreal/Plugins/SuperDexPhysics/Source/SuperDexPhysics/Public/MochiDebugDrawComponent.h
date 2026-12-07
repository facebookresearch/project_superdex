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

#include "Components/PrimitiveComponent.h"
#include "CoreMinimal.h"

#include "MochiDebugDrawComponent.generated.h"

class UMaterialInterface;

/** Debug-draw line list: vertex pairs in world space [cm] and their linear colors. */
struct FMochiDebugDrawLines {
  /** Line start and end positions, two per line. */
  TArray<FVector3f> Positions;

  /** Per-vertex linear colors, matching Positions. */
  TArray<FColor> Colors;
};

/** Renders Mochi debug-draw lines as a single line-list mesh. */
UCLASS()
class SUPERDEXPHYSICS_API UMochiDebugDrawComponent : public UPrimitiveComponent {
  GENERATED_BODY()
 public:
  UMochiDebugDrawComponent();

  /**
   * Replace the drawn lines.
   *
   * @param InLines Immutable lines, shared with the render thread without copying.
   */
  void SetLines(TSharedPtr<const FMochiDebugDrawLines> InLines);

  /**
   * Set whether lines draw on top of all scene geometry.
   *
   * @param bInForeground Requested foreground state.
   */
  void SetForeground(bool bInForeground);

  //~ Begin UPrimitiveComponent Interface
  virtual FPrimitiveSceneProxy* CreateSceneProxy() override;
  virtual FBoxSphereBounds CalcBounds(const FTransform& LocalToWorld) const override;
  virtual void GetUsedMaterials(
      TArray<UMaterialInterface*>& OutMaterials,
      bool bGetDebugMaterials = false) const override;
  //~ End UPrimitiveComponent Interface

 protected:
  virtual void SendRenderDynamicData_Concurrent() override;

 private:
  friend class FMochiDebugDrawSceneProxy;

  UPROPERTY()
  TObjectPtr<UMaterialInterface> Material;

  UPROPERTY()
  TObjectPtr<UMaterialInterface> ForegroundMaterial;

  TSharedPtr<const FMochiDebugDrawLines> Lines;
  bool bForeground = false;
};
