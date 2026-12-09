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
#include "GameFramework/Actor.h"
#include "TimerManager.h"

#include "SuperDexPrefabSpawner.generated.h"

/** One prefab selection and its placement relative to the spawner. */
USTRUCT(BlueprintType)
struct SUPERDEXROBOTICS_API FSuperDexPrefabSpawnEntry {
  GENERATED_BODY()

  /** None makes this an intentional empty slot. */
  UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SuperDex Robotics|Prefab Spawner")
  TSubclassOf<AActor> PrefabClass;

  /** Transform from the prefab's actor frame to the spawner frame; translation is in [cm]. */
  UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SuperDex Robotics|Prefab Spawner")
  FTransform PrefabToSpawner = FTransform::Identity;
};

/**
 * Notifies listeners after the new prefab is available through GetActiveActor.
 *
 * @param Actor Newly spawned prefab, owned by the world.
 */
DECLARE_DYNAMIC_MULTICAST_DELEGATE_OneParam(FSuperDexPrefabSpawned, AActor*, Actor);

/**
 * Cycles prefab list slots, including intentional empty slots. Input bindings belong to the caller.
 * Requests apply on the game thread. If another request is accepted before spawning, it replaces
 * the pending entry. Mochi physics pauses during replacement and resumes if it was running before.
 */
UCLASS(Abstract, Blueprintable)
class SUPERDEXROBOTICS_API ASuperDexPrefabSpawner : public AActor {
  GENERATED_BODY()

 public:
  /** Ordered prefab slots. Each selection replaces the active prefab or leaves the slot empty. */
  UPROPERTY(
      EditAnywhere,
      BlueprintReadWrite,
      Category = "SuperDex Robotics|Prefab Spawner",
      meta = (TitleProperty = "PrefabClass"))
  TArray<FSuperDexPrefabSpawnEntry> PrefabSpawnList;

  /** Zero-based slot selected at BeginPlay. An out-of-range value falls back to slot zero. */
  UPROPERTY(
      EditAnywhere,
      BlueprintReadWrite,
      Category = "SuperDex Robotics|Prefab Spawner",
      meta = (ClampMin = "0"))
  int32 InitialPrefabIndex = 0;

  /** Reports successful spawns before physics resumes. */
  UPROPERTY(BlueprintAssignable, Category = "SuperDex Robotics|Prefab Spawner")
  FSuperDexPrefabSpawned OnSpawned;

  /**
   * Queues the next slot, wrapping to the first.
   *
   * @return True if the request was accepted; false for an empty list or rejected request.
   */
  UFUNCTION(BlueprintCallable, Category = "SuperDex Robotics|Prefab Spawner")
  bool SpawnNext();

  /**
   * Queues the previous slot, wrapping to the last.
   *
   * @return True if the request was accepted; false for an empty list or rejected request.
   */
  UFUNCTION(BlueprintCallable, Category = "SuperDex Robotics|Prefab Spawner")
  bool SpawnPrevious();

  /**
   * Selects and queues a slot. An in-range request advances the cursor even if spawning fails.
   *
   * @param Index Zero-based slot index. An out-of-range index leaves the cursor unchanged.
   * @return True if the request was accepted, including an intentional None slot.
   */
  UFUNCTION(BlueprintCallable, Category = "SuperDex Robotics|Prefab Spawner")
  bool SpawnAtIndex(int32 Index);

  /**
   * Queues a one-off entry without changing the list or its cursor.
   *
   * @param Entry Prefab class and its offset relative to the spawner. None clears the slot.
   * @return True if the request was accepted, not whether an actor was spawned.
   */
  UFUNCTION(BlueprintCallable, Category = "SuperDex Robotics|Prefab Spawner")
  bool SpawnEntry(const FSuperDexPrefabSpawnEntry& Entry);

  /**
   * Queues the selected list slot again, ignoring one-off entries.
   *
   * @return True if accepted; false if there is no valid selection or the request was rejected.
   */
  UFUNCTION(BlueprintCallable, Category = "SuperDex Robotics|Prefab Spawner")
  bool RespawnSelected();

  /**
   * Queues removal of the active prefab without changing the list cursor.
   *
   * @return True if the request was accepted.
   */
  UFUNCTION(BlueprintCallable, Category = "SuperDex Robotics|Prefab Spawner")
  bool Clear();

  /**
   * Gets the prefab actor that is currently present, not an actor from a pending request.
   *
   * @return The active actor, or nullptr if no actor is currently present.
   */
  UFUNCTION(BlueprintPure, Category = "SuperDex Robotics|Prefab Spawner")
  AActor* GetActiveActor() const;

 protected:
  virtual void BeginPlay() override;

  virtual void EndPlay(const EEndPlayReason::Type EndPlayReason) override;

 private:
  bool QueueEntry(const FSuperDexPrefabSpawnEntry& Entry);

  void BeginSwitch();

  void SpawnQueuedPrefab();

  void FinishSwitch();

  /** Snapshot of the last accepted request, retaining its class until the switch runs. */
  UPROPERTY(Transient)
  FSuperDexPrefabSpawnEntry QueuedEntry;

  int32 SelectedIndex = INDEX_NONE;
  TWeakObjectPtr<AActor> ActiveActor;
  FTimerHandle SwitchTimer;
  bool bSpawnQueued = false;
  bool bApplyingSelection = false;
  bool bResumePhysics = false;
};
