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
#include "SuperDexPoseTypes.h"
#include "TimerManager.h"

#include "SuperDexRoboperatorSpawner.generated.h"

class AController;
class APawn;
class ASuperDexPlayerController;
class ASuperDexPlayerPawn;
class ATeleopRoboperatorActor;

/** Reference frame used to place a spawned roboperator. */
UENUM(BlueprintType)
enum class ESuperDexRoboperatorSpawnFrame : uint8 {
  /** Place relative to the spawner, without attaching. */
  Spawner,

  /** Place relative to the player's VR root and attach so the actor follows the pawn. */
  PlayerVrRoot UMETA(DisplayName = "Player VR Root"),
};

/** One roboperator selection and its placement in the chosen spawn frame. */
USTRUCT(BlueprintType)
struct SUPERDEXTELEOP_API FSuperDexRoboperatorSpawnEntry {
  GENERATED_BODY()

  /** None makes this an intentional empty slot. */
  UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SuperDex Robotics|Roboperator Spawner")
  TSubclassOf<ATeleopRoboperatorActor> RoboperatorClass;

  /** Player VR Root entries follow the pawn; Spawner entries remain in world space. */
  UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SuperDex Robotics|Roboperator Spawner")
  ESuperDexRoboperatorSpawnFrame SpawnRelativeTo = ESuperDexRoboperatorSpawnFrame::Spawner;

  /**
   * Offset from the roboperator actor frame to the selected spawn frame; translation is in [cm].
   */
  UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SuperDex Robotics|Roboperator Spawner")
  FTransform RoboperatorToSpawnFrame = FTransform::Identity;
};

/**
 * Notifies listeners after the new roboperator is available through GetActiveActor.
 *
 * @param Actor Newly spawned roboperator, owned by the world.
 * @param Handedness Left or right hand managed by the spawner for Actor.
 */
DECLARE_DYNAMIC_MULTICAST_DELEGATE_TwoParams(
    FSuperDexRoboperatorSpawned,
    ATeleopRoboperatorActor*,
    Actor,
    ESuperDexHandedness,
    Handedness);

/** Pending selection and active roboperator state for one hand. */
USTRUCT()
struct FSuperDexRoboperatorHandState {
  GENERATED_BODY()

  /** Snapshot of the last accepted request, retaining its class until it is applied. */
  UPROPERTY(Transient)
  FSuperDexRoboperatorSpawnEntry QueuedEntry;

  /** World-owned actor currently present for this hand. */
  TWeakObjectPtr<ATeleopRoboperatorActor> ActiveActor;

  /** Last requested list slot, or INDEX_NONE before a slot has been selected. */
  int32 SelectedIndex = INDEX_NONE;

  /** Applies the pending replacement on the next tick. */
  FTimerHandle SpawnTimer;

  /** Whether a pending request exists, including an explicit request to clear the hand. */
  bool bSpawnQueued = false;

  /** Rejects requests for this hand during actor creation or removal. */
  bool bApplyingSelection = false;

  /** Debug state changed only by explicit toggles, independent of authored visibility. */
  bool bDebugViz = false;
};

/**
 * Cycles independent lists for the left and right hands, including intentional empty slots.
 * Requests apply on the game thread on the next tick. A later accepted request replaces the
 * pending entry for its hand without affecting the other hand.
 */
UCLASS(Abstract, Blueprintable)
class SUPERDEXTELEOP_API ASuperDexRoboperatorSpawner : public AActor {
  GENERATED_BODY()

 public:
  /** Selects the first slot of each hand's list when play starts. */
  UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SuperDex Robotics|Roboperator Spawner")
  bool bSpawnOnBeginPlay = false;

  /** Listen for poseable actions from the player controller. */
  UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "SuperDex Robotics|Roboperator Spawner")
  bool bListenForPlayerPoseableActions = true;

  /** Player whose VR root and poseable actions this spawner uses. */
  UPROPERTY(
      EditAnywhere,
      BlueprintReadOnly,
      Category = "SuperDex Robotics|Roboperator Spawner",
      meta = (ClampMin = "0"))
  int32 PlayerIndex = 0;

  /** Ordered selections for the left hand, including intentional empty slots. */
  UPROPERTY(
      EditAnywhere,
      BlueprintReadWrite,
      Category = "SuperDex Robotics|Roboperator Spawner",
      meta = (TitleProperty = "RoboperatorClass"))
  TArray<FSuperDexRoboperatorSpawnEntry> LeftSpawnList;

  /** Ordered selections for the right hand, including intentional empty slots. */
  UPROPERTY(
      EditAnywhere,
      BlueprintReadWrite,
      Category = "SuperDex Robotics|Roboperator Spawner",
      meta = (TitleProperty = "RoboperatorClass"))
  TArray<FSuperDexRoboperatorSpawnEntry> RightSpawnList;

  /** Broadcast after a successful spawn on one hand. Empty slots and failures do not broadcast. */
  UPROPERTY(BlueprintAssignable, Category = "SuperDex Robotics|Roboperator Spawner")
  FSuperDexRoboperatorSpawned OnSpawned;

  /**
   * Queues the next slot, wrapping to the first.
   *
   * @param Handedness Left or right hand whose list to cycle.
   * @return True if the request was accepted; false for an empty list or rejected request.
   */
  UFUNCTION(BlueprintCallable, Category = "SuperDex Robotics|Roboperator Spawner")
  bool SpawnNext(ESuperDexHandedness Handedness);

  /**
   * Queues the previous slot, wrapping to the last.
   *
   * @param Handedness Left or right hand whose list to cycle.
   * @return True if the request was accepted; false for an empty list or rejected request.
   */
  UFUNCTION(BlueprintCallable, Category = "SuperDex Robotics|Roboperator Spawner")
  bool SpawnPrevious(ESuperDexHandedness Handedness);

  /**
   * Selects and queues a slot. An in-range request advances the cursor even if spawning fails.
   *
   * @param Handedness Left or right hand whose list to use.
   * @param Index Zero-based slot index. An out-of-range index leaves the cursor unchanged.
   * @return True if the request was accepted, including an intentional None slot.
   */
  UFUNCTION(BlueprintCallable, Category = "SuperDex Robotics|Roboperator Spawner")
  bool SpawnAtIndex(ESuperDexHandedness Handedness, int32 Index);

  /**
   * Queues a one-off entry without changing the list or its cursor.
   *
   * @param Handedness Left or right hand whose active actor to replace.
   * @param Entry Class, reference frame, and offset for the replacement. None clears the hand.
   * @return True if the request was accepted, not whether an actor was spawned.
   */
  UFUNCTION(BlueprintCallable, Category = "SuperDex Robotics|Roboperator Spawner")
  bool SpawnEntry(ESuperDexHandedness Handedness, const FSuperDexRoboperatorSpawnEntry& Entry);

  /**
   * Queues the selected list slot again, ignoring one-off entries.
   *
   * @param Handedness Left or right hand whose selection to repeat.
   * @return True if accepted; false if there is no valid selection or the request was rejected.
   */
  UFUNCTION(BlueprintCallable, Category = "SuperDex Robotics|Roboperator Spawner")
  bool RespawnSelected(ESuperDexHandedness Handedness);

  /**
   * Queues removal of the active actor without changing the list cursor or debug state.
   *
   * @param Handedness Left or right hand to clear.
   * @return True if the request was accepted.
   */
  UFUNCTION(BlueprintCallable, Category = "SuperDex Robotics|Roboperator Spawner")
  bool Clear(ESuperDexHandedness Handedness);

  /**
   * Gets the actor currently present for one hand, not an actor from a pending request.
   *
   * @param Handedness Left or right hand to query.
   * @return The active actor, or nullptr if no actor is currently present.
   */
  UFUNCTION(BlueprintPure, Category = "SuperDex Robotics|Roboperator Spawner")
  ATeleopRoboperatorActor* GetActiveActor(ESuperDexHandedness Handedness) const;

  /**
   * Toggles debug state for this hand and sends it to the active roboperator, if present.
   * Newly spawned roboperators keep their authored visibility until an explicit toggle.
   *
   * @param Handedness Left or right hand whose debug visualization to toggle.
   */
  UFUNCTION(BlueprintCallable, Category = "SuperDex Robotics|Roboperator Spawner")
  void ToggleRoboperatorDebugViz(ESuperDexHandedness Handedness);

 protected:
  virtual void BeginPlay() override;

  virtual void EndPlay(const EEndPlayReason::Type EndPlayReason) override;

 private:
  /** Transient per-hand state, including classes held by pending requests. */
  UPROPERTY(Transient)
  FSuperDexRoboperatorHandState HandStates[2];

  TWeakObjectPtr<ASuperDexPlayerController> PoseableActionController;

  void BindPoseableActions(ASuperDexPlayerController* Controller);

  /**
   * Refreshes the action bindings after a pawn-controller change in the game instance.
   *
   * @param Pawn Pawn whose controller changed; the configured player is looked up separately.
   * @param Controller New controller for Pawn, or nullptr on unpossession.
   */
  UFUNCTION()
  void OnPawnControllerChanged(APawn* Pawn, AController* Controller);

  /**
   * Advances this spawner's list in response to a player controller action.
   *
   * @param Handedness Left or right hand whose list to cycle.
   */
  UFUNCTION()
  void OnPoseableCycleRequested(ESuperDexHandedness Handedness);

  bool QueueEntry(
      FSuperDexRoboperatorHandState& InOutState,
      ESuperDexHandedness Handedness,
      const FSuperDexRoboperatorSpawnEntry& Entry);

  bool ApplySpawnEntry(
      FSuperDexRoboperatorHandState& InOutState,
      ESuperDexHandedness Handedness,
      const FSuperDexRoboperatorSpawnEntry& Entry);

  bool DestroyActiveRoboperator(FSuperDexRoboperatorHandState& InOutState);

  bool ValidateSpawnEntry(
      ESuperDexHandedness Handedness,
      const FSuperDexRoboperatorSpawnEntry& Entry,
      ASuperDexPlayerPawn*& OutSpawnPawn) const;

  void SpawnQueuedRoboperator(ESuperDexHandedness Handedness);

  FSuperDexRoboperatorHandState* GetHandStateForSelection(ESuperDexHandedness Handedness);

  FSuperDexRoboperatorHandState* GetHandState(ESuperDexHandedness Handedness);

  const FSuperDexRoboperatorHandState* GetHandState(ESuperDexHandedness Handedness) const;

  const TArray<FSuperDexRoboperatorSpawnEntry>& GetSpawnList(ESuperDexHandedness Handedness) const;
};
