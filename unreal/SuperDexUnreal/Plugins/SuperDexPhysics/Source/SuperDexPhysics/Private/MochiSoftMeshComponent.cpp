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

#include "MochiSoftMeshComponent.h"

#include "MochiDynamicMeshUtil.h"
#include "MochiPhysicsModule.h"

#include <mochi_core/utils/profile.h>

void UMochiSoftMeshComponent::CreateNewMochiActor() {
  MOCHI_PROFILE_SCOPE();
  if (!Model) {
    UE_LOG(
        LogMochiPhysics,
        Error,
        TEXT("[%hs] failed because not all params were set."),
        __FUNCTION__);
    return;
  }

  MochiActorObject = UMochiActorObject::CreateSoft(
      this,
      GetName(),
      GetComponentTransform(),
      Model,
      MaterialParams,
      ContactParams,
      ColliderType,
      Layer,
      bHasGravity,
      BoundaryElementType,
      bUseContactSkin,
      bEnableRom ? &RomParams : nullptr,
      bUseRecentering,
      true,
      bEnableVolumeNodePositionsQuery, /* volume positions */
      bUseMochiNodeNormals,
      bEnableContacts,
      bEnableElasticEnergyQuery);

  // The UDynamicMesh was created at registration, but we'll update with runtime settings here
  EditMesh(
      [this](FDynamicMesh3& Mesh) {
        PrepareDynamicMeshForRuntime(GetComponentTransform().GetScale3D(), Mesh);
      },
      EDynamicMeshComponentRenderUpdateMode::FastUpdate);
}

void UMochiSoftMeshComponent::OnMochiActorCreated() {
  if (bEnableVolumeNodePositionsQuery && Model) {
    ConvertVolumeNodeReferencePositions(
        Model, GetComponentTransform().GetScale3D(), VolumeNodeReferencePositions);
  }
  if (MaterialModifiers) {
    ApplyMaterialModifiers(MaterialModifiers);
  }
}

const TArray<FVector>& UMochiSoftMeshComponent::GetVolumeNodeReferencePositions() const {
  if (!bEnableVolumeNodePositionsQuery) {
    UE_LOG(
        LogTemp,
        Warning,
        TEXT("[%hs] Called but %s is not enabled!"),
        __FUNCTION__,
        *GET_MEMBER_NAME_CHECKED(UMochiSoftMeshComponent, bEnableVolumeNodePositionsQuery)
             .ToString());
  }
  return VolumeNodeReferencePositions;
}

const TArray<FVector>& UMochiSoftMeshComponent::GetVolumeNodePositions() const {
  if (!bEnableVolumeNodePositionsQuery) {
    UE_LOG(
        LogTemp,
        Warning,
        TEXT("[%hs] Called but %s is not enabled!"),
        __FUNCTION__,
        *GET_MEMBER_NAME_CHECKED(UMochiSoftMeshComponent, bEnableVolumeNodePositionsQuery)
             .ToString());
  }
  return VolumeNodePositions;
}

const void UMochiSoftMeshComponent::ApplyMaterialModifiers(
    UMochiModelMaterialModifiers* Modifiers) const {
  if (Modifiers && MochiActorObject) {
    MochiActorObject->ApplyMaterialModifiers(Modifiers->MaterialModifiers);
  }
}

UMochiSoftMeshComponent::UMochiSoftMeshComponent(const FObjectInitializer& ObjectInitializer)
    : Super(ObjectInitializer) {}

void UMochiSoftMeshComponent::SetMochiModel(UMochiModel* NewMochiModel) {
  MOCHI_PROFILE_SCOPE();
  if (HasMochiActor()) {
    LogChangeIgnoredWhileMochiActorExists(TEXT("Model"));
    return;
  }
  Model = NewMochiModel;
  RebuildPreviewMesh();
  ValidateMaterialSlots();
}

void UMochiSoftMeshComponent::OnRegister() {
  MOCHI_PROFILE_SCOPE();
  ConfigureShading();
  RebuildPreviewMesh();
  ValidateMaterialSlots();
  Super::OnRegister();
}

void UMochiSoftMeshComponent::OnQueryDataApplied(const FMochiActorQueryData& QueryData) {
  // update elastic energy
  if (bEnableElasticEnergyQuery) {
    ElasticEnergy = QueryData.ElasticEnergy;
  }
  // update volume node positions
  if (bEnableVolumeNodePositionsQuery) {
    ConvertNodePositionsToUnreal(
        QueryData.VolumeNodePositions, VolumeNodePositions, GetComponentTransform().GetScale3D());
  }
}

#if WITH_EDITOR
void UMochiSoftMeshComponent::PostEditChangeProperty(FPropertyChangedEvent& PropertyChangedEvent) {
  MOCHI_PROFILE_SCOPE();
  // Check for changes in the Model property, and regenerate dynamic mesh if needed
  const FName PropName = PropertyChangedEvent.GetPropertyName();
  if (PropName == GET_MEMBER_NAME_CHECKED(UMochiSoftMeshComponent, Model)) {
    UE_LOG(LogMochiPhysics, Display, TEXT("[%hs] %s changed"), __FUNCTION__, *PropName.ToString());

    RebuildPreviewMesh();
    ValidateMaterialSlots();
  }

  Super::PostEditChangeProperty(PropertyChangedEvent);
}
#endif
