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

#include "MochiDeformableMeshComponent.h"

#include "MochiComponentTags.h"
#include "MochiDynamicMeshUtil.h"
#include "MochiGameInstanceSubsystem.h"
#include "MochiPhysicsModule.h"
#include "MochiSceneUtils.h"

#include "Engine/GameInstance.h"
#include "Engine/World.h"

#include <mochi_core/utils/profile.h>

const TArray<FMochiContactPoint>& UMochiDeformableMeshComponent::GetContactPoints() const {
  return ContactEventHandler.ContactPoints;
}

void UMochiDeformableMeshComponent::CreateMochiActor() {
  MOCHI_PROFILE_SCOPE();
  // Guarded here rather than only in BeginPlay because the constraint components also create
  // actors through this entry point. An existing actor is still bound: it isn't a new one.
  if (!HasExistingMochiActor() && IsSceneExternallyOwned(GetWorld())) {
    UE_LOG(
        LogMochiPhysics,
        Verbose,
        TEXT("[%hs] Scene is externally owned; skipping actor creation on %s/%s"),
        __FUNCTION__,
        *GetNameSafe(GetOwner()),
        *GetName());
    return;
  }
  if (!GetOwner()->HasAuthority()) {
    return; // The server or solo player has authority. Multiplayer clients don't.
  }
  DestroyMochiActor();
  if (MochiExistingActor.IsValid()) {
    BindExistingMochiActor();
  } else {
    CreateNewMochiActor();
  }
  if (MochiActorObject) {
    OnMochiActorCreated();
  }
}

void UMochiDeformableMeshComponent::BindExistingMochiActor() {
  MochiActorObject = UMochiActorObject::CreateFromExistingActor(
      this,
      MochiExistingActor,
      true, /* surface positions */
      false, /* volume positions */
      bUseMochiNodeNormals,
      bEnableContacts,
      nullptr, /* scene */
      true, /* use contact skin if present */
      bSetExistingActorUserData);
  if (!MochiActorObject) {
    UE_LOG(
        LogMochiPhysics,
        Warning,
        TEXT("[%s] Failed to bind existing Mochi actor for %s."),
        *GetName(),
        *GetNameSafe(GetOwner()));
    return;
  }
  EditMesh(
      [this](FDynamicMesh3& Mesh) {
        PrepareDynamicMeshForRuntime(GetComponentTransform().GetScale3D(), Mesh);
      },
      EDynamicMeshComponentRenderUpdateMode::FastUpdate);
}

void UMochiDeformableMeshComponent::SetExistingMochiActorHandle(
    mochi::ActorHandle Handle,
    bool bSetUserData) {
  if (HasMochiActor()) {
    LogChangeIgnoredWhileMochiActorExists(TEXT("The existing Mochi actor handle"));
    return;
  }
  MochiExistingActor = Handle;
  bSetExistingActorUserData = bSetUserData;
  if (IsRegistered()) {
    RebuildPreviewMesh();
  }
}

void UMochiDeformableMeshComponent::LogChangeIgnoredWhileMochiActorExists(const TCHAR* What) const {
  UE_LOG(
      LogMochiPhysics,
      Warning,
      TEXT("%s of %s can't change while its Mochi actor exists."),
      What,
      *GetPathName());
}

EMochiRenderMeshSource UMochiDeformableMeshComponent::PopulateMeshFromExistingMochiActor(
    UE::Geometry::FDynamicMesh3& Mesh) const {
  MOCHI_PROFILE_SCOPE();
  const UWorld* World = GetWorld();
  const UGameInstance* Game = World ? World->GetGameInstance() : nullptr;
  const UMochiGameInstanceSubsystem* Subsys =
      Game ? Game->GetSubsystem<UMochiGameInstanceSubsystem>() : nullptr;
  UMochiSceneObject* Scene = Subsys ? Subsys->GetScene() : nullptr;
  EMochiRenderMeshSource Source = EMochiRenderMeshSource::Surface;
  PopulateMeshFromMochiActor(
      &Mesh, MochiExistingActor, Scene, true /* use contact skin if present */, true, &Source);
  return Source;
}

void UMochiDeformableMeshComponent::RebuildPreviewMesh() {
  if (HasMochiActor()) {
    return;
  }
  EditMesh([this](UE::Geometry::FDynamicMesh3& Mesh) { PopulateMesh(Mesh); });
}

void UMochiDeformableMeshComponent::PopulateMesh(UE::Geometry::FDynamicMesh3& Mesh) {
  MOCHI_PROFILE_SCOPE();
  Mesh.Clear();
  bHasRenderModelAttributes = false;
  EMochiRenderMeshSource Source = EMochiRenderMeshSource::Surface;
  if (HasExistingMochiActor()) {
    Source = PopulateMeshFromExistingMochiActor(Mesh);
  } else if (Model && Model->IsValid() && IMochiPhysicsModule::Get()->GetMochiContext()) {
    const mochi::ShapeHandle Shape = Model->GetMochiShape(FVector::OneVector, FTransform::Identity);
    PopulateMeshFromMochiShape(&Mesh, Shape, true /* use contact skin if present */, true, &Source);
  }
  if (Mesh.VertexCount() > 0) {
    ComputeOrDiscardVertexNormals(Mesh, bUseMochiNodeNormals);
    bHasRenderModelAttributes = AddRenderModelAttributes(Mesh, Source);
  }
}

bool UMochiDeformableMeshComponent::AddRenderModelAttributes(
    UE::Geometry::FDynamicMesh3& Mesh,
    EMochiRenderMeshSource Source) const {
  // Render-model attributes are indexed by visual-mesh node, not contact-skin or surface node.
  // Flat shading is not supported: the material's tangents need the normal overlay.
  if (!bUseMochiNodeNormals || (RenderModelUVs.IsEmpty() && RenderModelColors.IsEmpty())) {
    return false;
  }
  const auto Fits = [&Mesh](int32 Num) { return Num == 0 || Num == Mesh.MaxVertexID(); };
  if (Source == EMochiRenderMeshSource::Visual && Fits(RenderModelUVs.Num()) &&
      Fits(RenderModelColors.Num())) {
    EnableRenderModelAttributes(Mesh, RenderModelUVs, RenderModelColors);
    return true;
  }
  UE_LOG(
      LogMochiPhysics,
      Warning,
      TEXT(
          "Render model UVs or colors aren't drawn on Mochi model %s: its drawn mesh is not the "
          "matching visual mesh (%d vertices). Reimport the prefab."),
      *GetNameSafe(Model),
      Mesh.MaxVertexID());
  return false;
}

void UMochiDeformableMeshComponent::ConfigureShading() {
  SetEnableFlatShading(!bUseMochiNodeNormals);
  if (!bUseMochiNodeNormals) {
    return;
  }
  if (!RenderModelUVs.IsEmpty()) {
    // Normal maps need tangents that follow the deformation.
    SetTangentsType(EDynamicMeshComponentTangentsMode::AutoCalculated);
  }
  if (!RenderModelColors.IsEmpty()) {
    // Converts the linear colors as a static mesh does.
    SetVertexColorSpaceTransformMode(EDynamicMeshVertexColorTransformMode::LinearToSRGB);
  }
}

void UMochiDeformableMeshComponent::WarnIfRenderModelAttributesNotDrawn() const {
  if (!bUseMochiNodeNormals && (!RenderModelUVs.IsEmpty() || !RenderModelColors.IsEmpty())) {
    UE_LOG(
        LogMochiPhysics,
        Warning,
        TEXT(
            "%s has render model UVs or colors, which aren't drawn because Use Mochi Node Normals "
            "is off: flat shading can't give the render model's material matching tangents."),
        *GetPathName());
  }
}

void UMochiDeformableMeshComponent::DestroyMochiActor() {
  if (MochiActorObject) {
    MochiActorObject->DestroyMochiResources();
    MochiActorObject = nullptr;
  }
  bLoggedSkippedMeshUpdate = false;
}

UMochiActorObject* UMochiDeformableMeshComponent::GetMochiActor() const {
  return MochiActorObject;
}

UMochiModel* UMochiDeformableMeshComponent::GetMochiModel() const {
  return Model;
}

bool UMochiDeformableMeshComponent::GetContactsEnabled() const {
  return bEnableContacts;
}

UMochiDeformableMeshComponent::UMochiDeformableMeshComponent(
    const FObjectInitializer& ObjectInitializer)
    : Super(ObjectInitializer) {
  PrimaryComponentTick.bCanEverTick = true;
  Mobility = EComponentMobility::Movable;
}

void UMochiDeformableMeshComponent::BeginPlay() {
  MOCHI_PROFILE_SCOPE();
  WarnIfRenderModelAttributesNotDrawn();

  // Nothing to create when the scene's contents come from a runtime loader, unless this component
  // draws one of its actors (e.g. for the bot-scene visualizer).
  const bool bSkipActor = MochiComponentTags::AreComponentsDisabled(GetOwner()) ||
      (!HasExistingMochiActor() && IsSceneExternallyOwned(GetWorld()));
  if (!bSkipActor && MochiActorObject == nullptr) {
    CreateMochiActor();
  }
  Super::BeginPlay();
}

void UMochiDeformableMeshComponent::EndPlay(const EEndPlayReason::Type EndPlayReason) {
  MOCHI_PROFILE_SCOPE();
  Super::EndPlay(EndPlayReason);
  DestroyMochiActor();
}

#if WITH_EDITOR
static bool IsDeformableModelProperty(const FProperty* Property) {
  return Property &&
      Property->GetFName() == GET_MEMBER_NAME_CHECKED(UMochiDeformableMeshComponent, Model);
}

bool UMochiDeformableMeshComponent::CanEditChange(const FProperty* InProperty) const {
  return Super::CanEditChange(InProperty) &&
      !(IsDeformableModelProperty(InProperty) && HasMochiActor());
}

void UMochiDeformableMeshComponent::PreEditChange(FProperty* PropertyAboutToChange) {
  // Edits bypassing CanEditChange (e.g. archetype propagation or scripting) still arrive here.
  if (IsDeformableModelProperty(PropertyAboutToChange) && HasMochiActor()) {
    bRejectingModelEdit = true;
    ModelBeforeRejectedEdit = Model;
  }
  Super::PreEditChange(PropertyAboutToChange);
}

void UMochiDeformableMeshComponent::PostEditChangeProperty(
    FPropertyChangedEvent& PropertyChangedEvent) {
  if (bRejectingModelEdit) {
    if (Model != ModelBeforeRejectedEdit) {
      LogChangeIgnoredWhileMochiActorExists(TEXT("Model"));
      Model = ModelBeforeRejectedEdit;
    }
    bRejectingModelEdit = false;
    ModelBeforeRejectedEdit = nullptr;
  }
  if (PropertyChangedEvent.GetPropertyName() ==
      GET_MEMBER_NAME_CHECKED(UMochiDeformableMeshComponent, bUseMochiNodeNormals)) {
    WarnIfRenderModelAttributesNotDrawn();
  }
  Super::PostEditChangeProperty(PropertyChangedEvent);
}

void UMochiDeformableMeshComponent::PreEditUndo() {
  // Undo restores Model without PreEditChange(Model). The PostEditChange that PostEditUndo makes
  // reverts it.
  if (HasMochiActor()) {
    bRejectingModelEdit = true;
    ModelBeforeRejectedEdit = Model;
  }
  Super::PreEditUndo();
}
#endif

void UMochiDeformableMeshComponent::TickComponent(
    float DeltaTime,
    ELevelTick TickType,
    FActorComponentTickFunction* ThisTickFunction) {
  MOCHI_PROFILE_SCOPE();
  if (MochiActorObject == nullptr) {
    return;
  }
  MochiActorObject->TryGetQueryData([this](const FMochiActorQueryData& QueryData) {
    bool bUpdated = false;
    EditMesh(
        [&](FDynamicMesh3& Mesh) {
          bUpdated = UpdateDynamicMeshFromMochiQuery(
              QueryData.SurfaceNodePositions,
              QueryData.NodeNormals,
              bUseMochiNodeNormals,
              bHasRenderModelAttributes,
              FVector::OneVector / GetComponentTransform().GetScale3D(),
              Mesh);
          if (!bUpdated && !bLoggedSkippedMeshUpdate) {
            bLoggedSkippedMeshUpdate = true;
            const FString Message = FString::Printf(
                TEXT(
                    "[%hs] Skipping query data of %s: its mesh has %d vertices, but its Mochi "
                    "actor reports %d positions and %d normals."),
                __FUNCTION__,
                *GetPathName(),
                Mesh.MaxVertexID(),
                QueryData.SurfaceNodePositions.Num() / 3,
                QueryData.NodeNormals.Num() / 3);
            // Expected only when a borrowed actor's handle names a different actor after its
            // owner destroyed it, until this component is torn down.
            if (HasExistingMochiActor()) {
              UE_LOG(LogMochiPhysics, Log, TEXT("%s"), *Message);
            } else {
              UE_LOG(LogMochiPhysics, Warning, TEXT("%s"), *Message);
            }
          }
        },
        EDynamicMeshComponentRenderUpdateMode::FastUpdate);
    // The rest of the data may be another actor's too.
    if (!bUpdated) {
      return;
    }
    SetWorldLocationAndRotation(
        QueryData.RootTransform.GetLocation(), QueryData.RootTransform.GetRotation());
    // update contact events
    if (bEnableContacts) {
      ContactEventHandler.Update(
          this,
          OnMochiComponentBeginContact,
          OnMochiComponentEndContact,
          OnMochiComponentContact,
          QueryData.ContactPoints,
          bFilterSelfContacts);
    }
    OnQueryDataApplied(QueryData);
  });
}

UMaterialInterface* UMochiDeformableMeshComponent::GetMaterial(int32 ElementIndex) const {
  MOCHI_PROFILE_SCOPE();
  // UDynamicMeshComponent's material handling is strange, so we'll go with the UMeshComponent
  // ancestor's version first.
  UMaterialInterface* OutMaterial = UMeshComponent::GetMaterial(ElementIndex);
  if (!OutMaterial) {
    OutMaterial = Super::GetMaterial(ElementIndex);
  }
  return OutMaterial;
}

void UMochiDeformableMeshComponent::SetMaterial(int32 ElementIndex, UMaterialInterface* Material) {
  MOCHI_PROFILE_SCOPE();
  // UDynamicMeshComponent misses a few important things, so we'll explicitly call the one in
  // UMeshComponent ancestor first.
  UMeshComponent::SetMaterial(ElementIndex, Material);
  Super::SetMaterial(ElementIndex, Material);
}
