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

#include "SuperDexRoboperatorSpawner.h"

#include "Components/SceneComponent.h"
#include "Engine/GameInstance.h"
#include "Kismet/GameplayStatics.h"
#include "SuperDexPlayerController.h"
#include "SuperDexPlayerPawn.h"
#include "SuperDexTeleopModule.h"
#include "TeleopRoboperatorActor.h"

void ASuperDexRoboperatorSpawner::BeginPlay() {
  Super::BeginPlay();
  if (bListenForPlayerPoseableActions) {
    if (UGameInstance* Instance = GetGameInstance()) {
      Instance->GetOnPawnControllerChanged().AddDynamic(this, &ThisClass::OnPawnControllerChanged);
    }
    BindPoseableActions(
        Cast<ASuperDexPlayerController>(UGameplayStatics::GetPlayerController(this, PlayerIndex)));
  }
  if (bSpawnOnBeginPlay) {
    SpawnNext(ESuperDexHandedness::Left);
    SpawnNext(ESuperDexHandedness::Right);
  }
}

void ASuperDexRoboperatorSpawner::EndPlay(const EEndPlayReason::Type EndPlayReason) {
  if (UGameInstance* Instance = GetGameInstance()) {
    Instance->GetOnPawnControllerChanged().RemoveDynamic(this, &ThisClass::OnPawnControllerChanged);
  }
  BindPoseableActions(nullptr);
  for (FSuperDexRoboperatorHandState& State : HandStates) {
    GetWorldTimerManager().ClearTimer(State.SpawnTimer);
    State.QueuedEntry = {};
    State.bSpawnQueued = false;
  }
  Super::EndPlay(EndPlayReason);
}

bool ASuperDexRoboperatorSpawner::SpawnEntry(
    ESuperDexHandedness Handedness,
    const FSuperDexRoboperatorSpawnEntry& Entry) {
  if (FSuperDexRoboperatorHandState* State = GetHandStateForSelection(Handedness)) {
    return QueueEntry(*State, Handedness, Entry);
  }
  return false;
}

bool ASuperDexRoboperatorSpawner::ValidateSpawnEntry(
    ESuperDexHandedness Handedness,
    const FSuperDexRoboperatorSpawnEntry& Entry,
    ASuperDexPlayerPawn*& OutSpawnPawn) const {
  OutSpawnPawn = nullptr;
  const UClass* Class = Entry.RoboperatorClass.Get();
  if (!Class) {
    return true;
  }
  if (Class->HasAnyClassFlags(CLASS_Abstract)) {
    UE_LOG(
        LogSuperDexTeleop,
        Warning,
        TEXT("%s: roboperator class %s for %s is abstract."),
        *GetPathName(),
        *Class->GetPathName(),
        *UEnum::GetValueAsString(Handedness));
    return false;
  }
  if (Entry.SpawnRelativeTo == ESuperDexRoboperatorSpawnFrame::PlayerVrRoot) {
    OutSpawnPawn = Cast<ASuperDexPlayerPawn>(UGameplayStatics::GetPlayerPawn(this, PlayerIndex));
    if (!IsValid(OutSpawnPawn) || !IsValid(OutSpawnPawn->VrRootComponent)) {
      UE_LOG(
          LogSuperDexTeleop,
          Warning,
          TEXT("%s cannot spawn %s: player %d has no SuperDex VR root."),
          *GetName(),
          *Class->GetName(),
          PlayerIndex);
      return false;
    }
  }
  return true;
}

bool ASuperDexRoboperatorSpawner::ApplySpawnEntry(
    FSuperDexRoboperatorHandState& InOutState,
    ESuperDexHandedness Handedness,
    const FSuperDexRoboperatorSpawnEntry& Entry) {
  ASuperDexPlayerPawn* SpawnPawn = nullptr;
  if (!ValidateSpawnEntry(Handedness, Entry, SpawnPawn)) {
    return false;
  }
  const TGuardValue<bool> ApplyingSelection(InOutState.bApplyingSelection, true);
  const TSubclassOf<ATeleopRoboperatorActor> Class = Entry.RoboperatorClass;
  if (!Class) {
    return DestroyActiveRoboperator(InOutState);
  }
  const FTransform SpawnFrameToWorld =
      SpawnPawn ? SpawnPawn->VrRootComponent->GetComponentTransform() : GetActorTransform();
  const FTransform RoboperatorToWorld = Entry.RoboperatorToSpawnFrame * SpawnFrameToWorld;
  // Remove the old actor first so it and its bot do not interfere with spawning the replacement.
  if (!DestroyActiveRoboperator(InOutState)) {
    return false;
  }

  AActor* Spawned = UGameplayStatics::BeginDeferredActorSpawnFromClass(
      this, Class, RoboperatorToWorld, ESpawnActorCollisionHandlingMethod::Undefined);
  ATeleopRoboperatorActor* Roboperator = Spawned
      ? Cast<ATeleopRoboperatorActor>(
            UGameplayStatics::FinishSpawningActor(Spawned, RoboperatorToWorld))
      : nullptr;
  if (!IsValid(Roboperator)) {
    UE_LOG(
        LogSuperDexTeleop,
        Warning,
        TEXT("%s: failed to spawn roboperator class %s for %s."),
        *GetPathName(),
        *Class->GetPathName(),
        *UEnum::GetValueAsString(Handedness));
    return false;
  }
  if (SpawnPawn) {
    if (!IsValid(SpawnPawn) || !IsValid(SpawnPawn->VrRootComponent) ||
        !Roboperator->AttachToComponent(
            SpawnPawn->VrRootComponent, FAttachmentTransformRules::KeepWorldTransform)) {
      UE_LOG(
          LogSuperDexTeleop,
          Warning,
          TEXT("%s could not attach %s to the player's VR root."),
          *GetName(),
          *Roboperator->GetName());
      Roboperator->Destroy();
      return false;
    }
    Roboperator->SetOwner(SpawnPawn);
    Roboperator->OwningPawn = SpawnPawn;
  }
  InOutState.ActiveActor = Roboperator;
  return true;
}

bool ASuperDexRoboperatorSpawner::SpawnNext(ESuperDexHandedness Handedness) {
  const FSuperDexRoboperatorHandState* State = GetHandState(Handedness);
  if (!State) {
    return false;
  }
  const TArray<FSuperDexRoboperatorSpawnEntry>& Entries = GetSpawnList(Handedness);
  if (Entries.IsEmpty()) {
    return false;
  }
  const int32 Index =
      Entries.IsValidIndex(State->SelectedIndex) ? (State->SelectedIndex + 1) % Entries.Num() : 0;
  return SpawnAtIndex(Handedness, Index);
}

bool ASuperDexRoboperatorSpawner::SpawnPrevious(ESuperDexHandedness Handedness) {
  const FSuperDexRoboperatorHandState* State = GetHandState(Handedness);
  if (!State) {
    return false;
  }
  const TArray<FSuperDexRoboperatorSpawnEntry>& Entries = GetSpawnList(Handedness);
  if (Entries.IsEmpty()) {
    return false;
  }
  const int32 Index = Entries.IsValidIndex(State->SelectedIndex) && State->SelectedIndex > 0
      ? State->SelectedIndex - 1
      : Entries.Num() - 1;
  return SpawnAtIndex(Handedness, Index);
}

bool ASuperDexRoboperatorSpawner::SpawnAtIndex(ESuperDexHandedness Handedness, int32 Index) {
  FSuperDexRoboperatorHandState* State = GetHandStateForSelection(Handedness);
  if (!State) {
    return false;
  }
  const TArray<FSuperDexRoboperatorSpawnEntry>& Entries = GetSpawnList(Handedness);
  if (!Entries.IsValidIndex(Index)) {
    UE_LOG(
        LogSuperDexTeleop,
        Warning,
        TEXT("%s: roboperator slot %d for %s is out of range (%d slots)."),
        *GetPathName(),
        Index,
        *UEnum::GetValueAsString(Handedness),
        Entries.Num());
    return false;
  }
  State->SelectedIndex = Index;
  return QueueEntry(*State, Handedness, Entries[Index]);
}

bool ASuperDexRoboperatorSpawner::QueueEntry(
    FSuperDexRoboperatorHandState& InOutState,
    ESuperDexHandedness Handedness,
    const FSuperDexRoboperatorSpawnEntry& Entry) {
  ASuperDexPlayerPawn* SpawnPawn = nullptr;
  if (!ValidateSpawnEntry(Handedness, Entry, SpawnPawn)) {
    return false;
  }
  InOutState.QueuedEntry = Entry;
  if (!InOutState.bSpawnQueued) {
    InOutState.bSpawnQueued = true;
    InOutState.SpawnTimer = GetWorldTimerManager().SetTimerForNextTick(
        FTimerDelegate::CreateUObject(this, &ThisClass::SpawnQueuedRoboperator, Handedness));
  }
  return true;
}

void ASuperDexRoboperatorSpawner::SpawnQueuedRoboperator(ESuperDexHandedness Handedness) {
  if (FSuperDexRoboperatorHandState* State = GetHandState(Handedness)) {
    const bool bApplied = ApplySpawnEntry(*State, Handedness, State->QueuedEntry);
    State->QueuedEntry = {};
    State->bSpawnQueued = false;
    if (bApplied) {
      if (ATeleopRoboperatorActor* Actor = State->ActiveActor.Get()) {
        OnSpawned.Broadcast(Actor, Handedness);
      }
    }
  }
}

bool ASuperDexRoboperatorSpawner::RespawnSelected(ESuperDexHandedness Handedness) {
  const FSuperDexRoboperatorHandState* State = GetHandState(Handedness);
  return State && GetSpawnList(Handedness).IsValidIndex(State->SelectedIndex) &&
      SpawnAtIndex(Handedness, State->SelectedIndex);
}

bool ASuperDexRoboperatorSpawner::Clear(ESuperDexHandedness Handedness) {
  return SpawnEntry(Handedness, {});
}

FSuperDexRoboperatorHandState* ASuperDexRoboperatorSpawner::GetHandStateForSelection(
    ESuperDexHandedness Handedness) {
  FSuperDexRoboperatorHandState* State = GetHandState(Handedness);
  if (State && State->bApplyingSelection) {
    UE_LOG(
        LogSuperDexTeleop,
        Warning,
        TEXT("%s: rejected a roboperator request for %s while applying a selection."),
        *GetPathName(),
        *UEnum::GetValueAsString(Handedness));
    return nullptr;
  }
  return State;
}

bool ASuperDexRoboperatorSpawner::DestroyActiveRoboperator(
    FSuperDexRoboperatorHandState& InOutState) {
  if (ATeleopRoboperatorActor* Active = InOutState.ActiveActor.Get();
      Active && !Active->Destroy()) {
    UE_LOG(
        LogSuperDexTeleop,
        Warning,
        TEXT("%s: could not destroy active roboperator %s."),
        *GetPathName(),
        *Active->GetPathName());
    return false;
  }
  InOutState.ActiveActor.Reset();
  return true;
}

ATeleopRoboperatorActor* ASuperDexRoboperatorSpawner::GetActiveActor(
    ESuperDexHandedness Handedness) const {
  const FSuperDexRoboperatorHandState* State = GetHandState(Handedness);
  return State ? State->ActiveActor.Get() : nullptr;
}

void ASuperDexRoboperatorSpawner::ToggleRoboperatorDebugViz(ESuperDexHandedness Handedness) {
  if (FSuperDexRoboperatorHandState* State = GetHandState(Handedness)) {
    State->bDebugViz = !State->bDebugViz;
    if (ATeleopRoboperatorActor* Roboperator = State->ActiveActor.Get()) {
      Roboperator->OnSetDebugVizVisibility.Broadcast(State->bDebugViz);
    }
  }
}

void ASuperDexRoboperatorSpawner::BindPoseableActions(ASuperDexPlayerController* Controller) {
  if (ASuperDexPlayerController* Previous = PoseableActionController.Get()) {
    if (Previous == Controller) {
      return;
    }
    Previous->OnExternalPoseableCycleRequested.RemoveDynamic(
        this, &ThisClass::OnPoseableCycleRequested);
    Previous->OnExternalPoseableDebugVizToggleRequested.RemoveDynamic(
        this, &ThisClass::ToggleRoboperatorDebugViz);
  }
  PoseableActionController = Controller;
  if (Controller) {
    Controller->OnExternalPoseableCycleRequested.AddUniqueDynamic(
        this, &ThisClass::OnPoseableCycleRequested);
    Controller->OnExternalPoseableDebugVizToggleRequested.AddUniqueDynamic(
        this, &ThisClass::ToggleRoboperatorDebugViz);
  }
}

void ASuperDexRoboperatorSpawner::OnPawnControllerChanged(APawn*, AController*) {
  BindPoseableActions(
      Cast<ASuperDexPlayerController>(UGameplayStatics::GetPlayerController(this, PlayerIndex)));
}

void ASuperDexRoboperatorSpawner::OnPoseableCycleRequested(ESuperDexHandedness Handedness) {
  SpawnNext(Handedness);
}

FSuperDexRoboperatorHandState* ASuperDexRoboperatorSpawner::GetHandState(
    ESuperDexHandedness Handedness) {
  FSuperDexRoboperatorHandState* State =
      const_cast<FSuperDexRoboperatorHandState*>(AsConst(*this).GetHandState(Handedness));
  if (!State) {
    UE_LOG(
        LogSuperDexTeleop,
        Warning,
        TEXT("%s: invalid roboperator hand (%u)."),
        *GetPathName(),
        static_cast<uint32>(Handedness));
  }
  return State;
}

const FSuperDexRoboperatorHandState* ASuperDexRoboperatorSpawner::GetHandState(
    ESuperDexHandedness Handedness) const {
  const uint8 Index = static_cast<uint8>(Handedness);
  return Index < UE_ARRAY_COUNT(HandStates) ? &HandStates[Index] : nullptr;
}

const TArray<FSuperDexRoboperatorSpawnEntry>& ASuperDexRoboperatorSpawner::GetSpawnList(
    ESuperDexHandedness Handedness) const {
  return Handedness == ESuperDexHandedness::Left ? LeftSpawnList : RightSpawnList;
}
