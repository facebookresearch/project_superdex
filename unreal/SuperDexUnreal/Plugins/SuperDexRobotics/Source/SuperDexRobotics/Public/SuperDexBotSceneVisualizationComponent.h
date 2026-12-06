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

#include <mochi_core/utils/transform_rt.h>
#include <mochi_physics/cpp_api/mochi_enums.h>
#include <mochi_physics/cpp_api/mochi_handle.h>
#include "Components/SceneComponent.h"
#include "CoreMinimal.h"

#include "SuperDexBotSceneVisualizationComponent.generated.h"

class UMeshComponent;
class UMochiSceneObject;
class UPoseableMeshComponent;
class USkeletalMesh;
class UStaticMesh;

namespace UE::Geometry {
class FDynamicMesh3;
}

namespace superdex::robotics {
class BotScene;
}

struct FBotSceneVizSnapshotEntry;
struct FBotSceneVizSkinSnapshot;

/**
 * Runtime mirror of the loaded Mochi BotScene into Unreal.
 *
 * Placed on (or spawned by) a holder actor in the scene level. When the
 * USuperDexBotSceneSubsystem is in the Loaded state, this component enumerates
 * the BotScene's base-scene actors, spawned-prefab actors, and bot articulated
 * actors (with their nested link and soft actors) on the Mochi thread via
 * QueueOrExecuteCommand+WaitForQueuedCommands, snapshots their world transforms,
 * caches per-ReferenceShape geometry via MochiDynamicMeshUtil into FDynamicMesh3,
 * and creates movable UDynamicMeshComponents on the game thread. Each tick, link
 * transforms are re-snapshotted and each rigid mesh component's world transform is
 * updated (no per-frame rebuild of a rigid mesh; winding + meters->cm is baked at
 * cache time).
 *
 * An entry with a render model (.glb) is drawn with that model instead, imported at runtime by
 * USuperDexRuntimeMeshSubsystem. Its visual appears once the import finishes; if the import fails
 * the entry falls back to its Mochi shape. A bot with render models hides its helper colliders,
 * links with neither a render model nor a skin over them, while all of its render models draw.
 * -NoRenderModels on the command line draws every entry from its Mochi shape.
 *
 * A deformable actor is drawn by the level-authored component for its type, e.g.
 * UMochiSoftMeshComponent, bound to the existing Mochi actor, so it deforms and poses itself
 * exactly as a level-authored one does. Its render model supplies its material, UVs, and colors
 * when it is linked to the drawn visual mesh (UMochiDeformableMeshComponent::LinkRenderModel). The
 * component leaves the actor's user data alone, but its queries keep the actor's island awake. If
 * the actor can't be bound (no authority, or Mochi components disabled on the holder actor), it is
 * drawn rigidly.
 *
 * A bot's deformable skin with a render model is drawn as a transient skeletal mesh (built by
 * USuperDexRuntimeMeshSubsystem::RequestSkinnedMesh) on a UPoseableMeshComponent, with one bone per
 * skin bone posed from its link. Once it is drawn, the links it covers are hidden; until then, or
 * if it cannot be built, they keep their own visuals.
 *
 * Teardown: owned mesh components are destroyed when BotScene is cleared
 * or EndPlay fires; geometry cache is dropped on failure/reload.
 *
 * This component never loads a scene. It builds from whatever
 * USuperDexBotSceneSubsystem has loaded, either immediately at BeginPlay or when
 * the subsystem's OnSceneLoaded / OnSceneContentsChanged delegates fire, so it
 * makes no assumption about actor initialization order.
 */
UCLASS(ClassGroup = (Custom), meta = (BlueprintSpawnableComponent))
class SUPERDEXROBOTICS_API USuperDexBotSceneVisualizationComponent : public USceneComponent {
  GENERATED_BODY()

 public:
  /** Starts with ticking disabled and does not tick in the editor. */
  USuperDexBotSceneVisualizationComponent();

  /**
   * The component tag every visual of a bot (link or skin) carries. Every visual also carries the
   * name of the Mochi actor it draws, so a game can find, say, the robot visuals or a stand's
   * links.
   */
  static FName GetBotVisualTag();

 protected:
  virtual void BeginPlay() override;
  virtual void EndPlay(const EEndPlayReason::Type EndPlayReason) override;
  virtual void TickComponent(
      float DeltaTime,
      ELevelTick TickType,
      FActorComponentTickFunction* ThisTickFunction) override;

 private:
  void RebuildIfNeeded();
  void DestroyVisuals();
  void CancelPostStepCallback();
  bool TrySnapshotLinkTransforms(
      UMochiSceneObject* SceneObject,
      const superdex::robotics::BotScene* BotScene,
      TArray<FBotSceneVizSnapshotEntry>& OutEntries,
      TArray<FBotSceneVizSkinSnapshot>& OutSkins,
      TArray<mochi::ActorHandle>& OutArticulatedActors) const;
  void EnsureVisualsForSnapshot(
      const TArray<FBotSceneVizSnapshotEntry>& Snapshot,
      UMochiSceneObject* SceneObject);
  void EnsureSkinsForSnapshot(const TArray<FBotSceneVizSkinSnapshot>& Snapshot);
  void OnSkinnedMeshLoaded(uint64 ActorKey, uint32 RequestId, USkeletalMesh* Mesh);

  /** Hides the visuals of links a drawn skin covers, and shows every other link visual. */
  void UpdateCoveredLinkVisibility();

  /** Tags each visual with its actor's name and, for bots, GetBotVisualTag. */
  void ApplyVisualTags();

  /** Poses each drawn skin from LinkToWorldByHandle. */
  void PoseSkins();
  UMeshComponent* CreateShapeMeshComponent(
      mochi::ShapeHandle RefShape,
      uint64 HandleKey,
      UMochiSceneObject* SceneObject);

  /**
   * For a deformable entry. Null if its actor can't be bound. bOutRenderModelLinked is set if
   * RenderModelFile was linked to the actor's drawn visual mesh, whose material is then still to be
   * requested.
   */
  UMeshComponent* CreateDeformableMeshComponent(
      const FBotSceneVizSnapshotEntry& Entry,
      const FString& RenderModelFile,
      bool& bOutRenderModelLinked);

  /** A movable visual component, created unregistered so it can be configured before OnRegister. */
  UMeshComponent* NewUnregisteredVisualComponent(TSubclassOf<UMeshComponent> ComponentClass);
  void RegisterVisualComponent(UMeshComponent& Comp);
  UMeshComponent* NewVisualComponent(TSubclassOf<UMeshComponent> ComponentClass);
  /** Draws a rigid entry's render model once imported (OnRenderModelLoaded). */
  void RequestRenderModel(uint64 HandleKey, const FString& File, UMochiSceneObject* SceneObject);
  /** Gives Comp, which linked the render model at File, that model's material once imported. */
  void RequestRenderModelMaterial(const FString& File, UMeshComponent& Comp);
  void OnRenderModelLoaded(
      uint64 HandleKey,
      const FString& File,
      UStaticMesh* Mesh,
      UMochiSceneObject* SceneObject);

  /**
   * Per-ShapeHandle cache: geometry built once via MochiDynamicMeshUtil,
   * winding + meters->cm baked, normals computed, inverse-scale baked.
   * Key is ShapeHandle.value (handle hash); value is a shared FDynamicMesh3.
   */
  TMap<uint64, TSharedPtr<UE::Geometry::FDynamicMesh3>> GeometryCache;

  /**
   * The component scale baked into everything currently in GeometryCache. The cache key does
   * not carry it, so the cache is dropped when this stops matching the live scale.
   */
  FVector BakedGeometryScale = FVector::OneVector;

  struct FVisualEntry {
    uint64 HandleValue = 0;
    mochi::ActorType ActorType = mochi::ActorType::None;
    /** The Mochi actor drawn, and whether it is a bot's link. */
    FName ActorName;
    bool bBot = false;
    uint64 ShapeKey = 0;
    mochi::ShapeHandle RefShape;

    /**
     * Absolute .glb path of the entry's render model, or empty for none. A rigid entry draws it in
     * place of its Mochi shape; a deformable draws its attributes and material only if linked.
     */
    FString RenderModelFile;

    /** Set while a rigid entry's render model imports. */
    bool bAwaitingRenderModel = false;

    /** Set once a rigid entry draws its render model, not its Mochi shape in place of it. */
    bool bDrawsRenderModel = false;

    /**
     * On a bot with render models: the bot's articulated actor handle, and whether this link is a
     * helper collider (a finger pad, a thread stand-in lying on rendered parts). It shows while one
     * of the bot's render models imports or after one falls back to its Mochi shape.
     */
    uint64 BotKey = 0;
    bool bHelperCollider = false;

    /**
     * A component bound to a deformable actor, which poses itself; the transforms below are
     * unused.
     */
    bool bSelfPosing = false;

    /** Null while the render model is importing. */
    TObjectPtr<UMeshComponent> MeshComp = nullptr;
    FTransform ComponentToLink = FTransform::Identity;
    FTransform LinkToWorld = FTransform::Identity;
  };
  TArray<FVisualEntry> Visuals;

  struct FSkinVisual {
    /** The bot's articulated actor handle and name. */
    uint64 ActorKey = 0;
    FName ActorName;
    FString File;

    /**
     * Per skin bone: the link it follows (NoLink for none). Skeleton bone i + 1 is skin bone i.
     */
    TArray<uint64> BoneLinks;

    /** The skin bone whose link the component follows; bones are posed relative to it. */
    int32 AnchorBone = 0;
    TArray<uint64> CoveredLinks;

    /**
     * What the mesh is built from, besides File and BoneLinks (see FSuperDexSkinnedMeshRequest).
     */
    FTransform MeshToComponent;
    TArray<FTransform> RestBoneToComponent;

    /** Identifies the mesh request, so a superseded request's mesh is dropped. */
    uint32 RequestId = 0;

    /** Null while the mesh is being built, or if it could not be. */
    TObjectPtr<UPoseableMeshComponent> MeshComp = nullptr;
  };
  TArray<FSkinVisual> Skins;
  uint32 LastSkinRequestId = 0;

  /** Latest world transform of every link a visual or skin follows. */
  TMap<uint64, FTransform> LinkToWorldByHandle;

  /** Tick runs only when visuals exist. */
  bool bHasSceneSnapshot = false;

  /** False under -NoRenderModels. */
  bool bUseRenderModels = true;

  /**
   * Viz publisher: Mochi PostStep writes LatestTransforms, Game tick reads it.
   * Matches legacy UMochiArticulatedActorObject triple-buffer polling - no
   * Game→Mochi QueueOrExecuteCommand+WaitForQueuedCommands on the tick path.
   */
  mutable FCriticalSection LatestTransformsLock;
  TMap<uint64, mochi::TransformRT> LatestTransforms;
  mochi::CallbackHandle VizPostStepHandle;
  TWeakObjectPtr<UMochiSceneObject> VizSceneObject;

  FDelegateHandle SceneLoadedHandle;
  FDelegateHandle SceneContentsChangedHandle;
};
