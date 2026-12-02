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

#include "Components/DynamicMeshComponent.h"
#include "CoreMinimal.h"
#include "MochiActorObject.h"
#include "MochiMeshComponentInterface.h"

#include "MochiDeformableMeshComponent.generated.h"

struct FMochiRenderMesh;

/**
 * Abstract base for Mochi deformable mesh components.
 * Owns shared UPROPERTYs, lifecycle, and the per-step query pump. Subclasses
 * implement @ref CreateNewMochiActor and may override @ref OnQueryDataApplied.
 *
 * With @ref SetExistingMochiActorHandle, the component instead draws and deforms a Mochi actor
 * that already exists (e.g. one a loaded .superdex_scene owns), and leaves it alive when
 * destroyed.
 *
 * While a Mochi actor object exists, the dynamic mesh is indexed by that actor's render nodes, so
 * it is not rebuilt, and Model and the existing actor handle can't change. Assigning Model
 * directly from C++ bypasses this and is unsupported.
 */
UCLASS(Abstract, ClassGroup = (Custom), ShowCategories = (Mobility))
class SUPERDEXPHYSICS_API UMochiDeformableMeshComponent : public UDynamicMeshComponent,
                                                          public IMochiMeshComponentInterface {
  GENERATED_BODY()

 public:
  /** The Mochi Model to use. */
  UPROPERTY(EditAnywhere, Category = "SuperDex Physics")
  UMochiModel* Model = nullptr;

  /** Should this mesh be influenced by scene gravity? */
  UPROPERTY(EditAnywhere, Category = "SuperDex Physics")
  bool bHasGravity = mochi::SoftActorParams{}.hasGravity;

  /** The layer this object is simulated on. */
  UPROPERTY(EditAnywhere, Category = "SuperDex Physics")
  FName Layer = FMochiLayer::GenericObject;

  /** Parameters controlling contacts. */
  UPROPERTY(EditAnywhere, Category = "SuperDex Physics")
  UMochiContactParams* ContactParams = nullptr;

  /** Use Mochi computed node normals to set the dynamic mesh normals. */
  UPROPERTY(EditAnywhere, Category = "SuperDex Physics")
  bool bUseMochiNodeNormals = true;

  /** Enable contact queries and events. */
  UPROPERTY(EditAnywhere, Category = "SuperDex Physics")
  bool bEnableContacts = false;

  /**
   * Hide self-contacts (where the other component is this same component, e.g.
   * shell point-cloud self-contacts) from the contact event delegates and
   * GetContactPoints() - including downstream consumers like
   * MochiForceVisualizerComponent. This does NOT affect whether self-contacts
   * are simulated; that is controlled by the actor's own simulation parameters
   * (e.g. UMochiShellMeshComponent::bPointCloudSelfContact). Defaults to true
   * to preserve historical behavior.
   */
  UPROPERTY(
      EditAnywhere,
      BlueprintReadOnly,
      Category = "SuperDex Physics",
      meta = (EditCondition = "bEnableContacts", DisplayName = "Filter Self-Contacts From Events"))
  bool bFilterSelfContacts = true;

  /**
   * TEXCOORD_0 and COLOR_0 (linear RGBA) of the render model, one per visual-mesh node, set by
   * LinkRenderModel. Either may be empty. They are drawn only on the visual mesh with
   * bUseMochiNodeNormals set, since flat shading is not supported. Not shown in the Details panel,
   * which would build a property node per element.
   */
  UPROPERTY()
  TArray<FVector2f> RenderModelUVs;
  UPROPERTY()
  TArray<FLinearColor> RenderModelColors;

  /**
   * Emitted when this component begins contact with another Mochi component.
   * bEnableContacts must be enabled.
   */
  UPROPERTY(BlueprintAssignable, Category = "SuperDex Physics")
  FOnMochiComponentBeginContact OnMochiComponentBeginContact;

  /**
   * Emitted when this component ends contact with another Mochi component.
   * bEnableContacts must be enabled.
   */
  UPROPERTY(BlueprintAssignable, Category = "SuperDex Physics")
  FOnMochiComponentEndContact OnMochiComponentEndContact;

  /**
   * Emitted when this component is contacting any other Mochi components.
   * bEnableContacts must be enabled.
   */
  UPROPERTY(BlueprintAssignable, Category = "SuperDex Physics")
  FOnMochiComponentContact OnMochiComponentContact;

 public:
  /**
   * Get the contact points collected for this deformable component.
   *
   * @return Contact points cached for this component.
   */
  UFUNCTION(BlueprintPure, Category = "SuperDex Physics")
  const TArray<FMochiContactPoint>& GetContactPoints() const;

 public:
  // Begin IMochiMeshComponentInterface
  /** Binds the existing actor if one was set, otherwise calls @ref CreateNewMochiActor. */
  virtual void CreateMochiActor() override;
  virtual void DestroyMochiActor() override;
  virtual UMochiActorObject* GetMochiActor() const override;
  virtual UMochiContactParams* GetContactParams() const override {
    return ContactParams;
  }

  /**
   * Default null for subclasses whose material isn't a `UMochiMaterialParams` (e.g., shell).
   * Override otherwise.
   *
   * @return The material params.
   */
  virtual UMochiMaterialParams* GetMaterialParams() const override {
    return nullptr;
  }
  virtual UMochiModel* GetMochiModel() const override;
  virtual bool GetContactsEnabled() const override;

 public:
  /**
   * Initialize the dynamic mesh component used by deformable actors.
   *
   * @param ObjectInitializer Unreal object-initialization settings.
   */
  UMochiDeformableMeshComponent(
      const FObjectInitializer& ObjectInitializer = FObjectInitializer::Get());

  virtual void BeginPlay() override;
  virtual void EndPlay(const EEndPlayReason::Type EndPlayReason) override;
  virtual void TickComponent(
      float DeltaTime,
      enum ELevelTick TickType,
      FActorComponentTickFunction* ThisTickFunction) override;
#if WITH_EDITOR
  virtual bool CanEditChange(const FProperty* InProperty) const override;
  virtual void PreEditChange(FProperty* PropertyAboutToChange) override;
  virtual void PostEditChangeProperty(FPropertyChangedEvent& PropertyChangedEvent) override;
  virtual void PreEditUndo() override;
#endif

  // Begin UPrimitiveComponent Interface
  virtual UMaterialInterface* GetMaterial(int32 ElementIndex) const override;
  virtual void SetMaterial(int32 ElementIndex, UMaterialInterface* Material) override;

  /**
   * Draw and deform this existing Mochi actor instead of creating one. The actor is not destroyed
   * with this component. Takes precedence over Model without clearing it. Set it before the
   * component is registered, or the mesh is rebuilt from the actor. Ignored once the Mochi actor
   * object exists.
   *
   * @param Handle Native actor handle to draw and deform.
   * @param bSetUserData Whether to set the actor's user data to this component's outer. Without
   *   it, contacts with the actor are not traced to this component.
   */
  void SetExistingMochiActorHandle(mochi::ActorHandle Handle, bool bSetUserData = true);

  /**
   * Whether an existing Mochi actor was set.
   *
   * @return Whether @ref SetExistingMochiActorHandle set a valid handle.
   */
  bool HasExistingMochiActor() const {
    return MochiExistingActor.IsValid();
  }

  /**
   * Draw the attributes of the GLB render model
   * drawn mesh, which must be the visual mesh: the existing actor's when set, otherwise Model's.
   * Leaves the attributes unchanged on failure. Takes effect when the mesh is next built, e.g. at
   * registration. The caller assigns the render model's material.
   *
   * @param Path Absolute path of the GLB render model.
   * @param OutReason Set to why the GLB cannot be read, or why its vertices and triangles are not
   *   the drawn visual mesh's.
   * @return Whether the render model was linked.
   */
  bool LinkRenderModel(const FString& Path, FString& OutReason);

 protected:
  /**
   * Whether this component's Mochi actor object exists.
   *
   * @return Whether MochiActorObject is set.
   */
  bool HasMochiActor() const {
    return MochiActorObject != nullptr;
  }

  /**
   * Log that a change of What is ignored because the Mochi actor object exists.
   *
   * @param What Description of the ignored change.
   */
  void LogChangeIgnoredWhileMochiActorExists(const TCHAR* What) const;

  /**
   * Rebuild the dynamic mesh via @ref PopulateMesh, unless a Mochi actor object exists. Overrides
   * may also skip this, e.g. on templates.
   */
  virtual void RebuildPreviewMesh();

  /**
   * Clear Mesh and populate it from the existing actor when set, otherwise from Model.
   * Set normals and matching render-model attributes only when the populated mesh is non-empty.
   *
   * @param Mesh Dynamic mesh to populate.
   */
  void PopulateMesh(UE::Geometry::FDynamicMesh3& Mesh);

  /**
   * Create this component's own Mochi actor. Called with authority and no current actor.
   * `PURE_VIRTUAL` because `UCLASS(Abstract)` still instantiates the CDO.
   */
  virtual void CreateNewMochiActor()
      PURE_VIRTUAL(UMochiDeformableMeshComponent::CreateNewMochiActor, );

  /** Called after creating a Mochi actor object, including when binding an existing actor. */
  virtual void OnMochiActorCreated() {}

  /**
   * Set the shading the drawn mesh and its render-model attributes need. Call at registration,
   * before building the mesh.
   */
  void ConfigureShading();

  /**
   * Subclass hook called from @ref TickComponent after the standard per-step update.
   * Default no-op.
   */
  virtual void OnQueryDataApplied(const FMochiActorQueryData& QueryData) {}

 protected:
  UPROPERTY()
  UMochiActorObject* MochiActorObject = nullptr;
  FMochiContactEventHandler ContactEventHandler;

  /** Set only when the current dynamic mesh was given per-vertex render-model overlays. */
  bool bHasRenderModelAttributes = false;

 private:
  bool AddRenderModelAttributes(UE::Geometry::FDynamicMesh3& Mesh, EMochiRenderMeshSource Source)
      const;

  /**
   * The drawn mesh, which PopulateMesh builds and LinkRenderModel checks: the existing actor's
   * reference mesh when set, otherwise Model's. With an existing actor, waits for the Mochi thread.
   *
   * @param OutReason Set to why no mesh is drawn on failure.
   * @return The drawn mesh, or an empty mesh on failure.
   */
  FMochiRenderMesh GetDrawnMochiMesh(FString& OutReason) const;

  void BindExistingMochiActor();
  void WarnIfRenderModelAttributesNotDrawn() const;

  /**
   * Set when wrapping an existing Mochi actor, e.g. a skinned hand; takes precedence over Model.
   */
  mochi::ActorHandle MochiExistingActor;
  bool bSetExistingActorUserData = true;
  bool bLoggedSkippedMeshUpdate = false;
#if WITH_EDITORONLY_DATA
  /**
   * Model before a rejected edit or undo, restored once it is applied. Not transacted, so an undo
   * can't overwrite it.
   */
  UPROPERTY(Transient, DuplicateTransient, NonTransactional)
  TObjectPtr<UMochiModel> ModelBeforeRejectedEdit = nullptr;
  bool bRejectingModelEdit = false;
#endif
};
