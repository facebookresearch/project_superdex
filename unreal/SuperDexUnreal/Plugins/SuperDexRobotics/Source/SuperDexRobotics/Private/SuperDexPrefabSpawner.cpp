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

#include "SuperDexPrefabSpawner.h"

#include "ISuperDexRoboticsModule.h"
#include "Kismet/GameplayStatics.h"
#include "MochiPhysicsFunctionLibrary.h"

void ASuperDexPrefabSpawner::BeginPlay() {
  Super::BeginPlay();
  if (PrefabSpawnList.IsEmpty() || bSpawnQueued) {
    return;
  }
  if (PrefabSpawnList.IsValidIndex(InitialPrefabIndex)) {
    SpawnAtIndex(InitialPrefabIndex);
  } else {
    UE_LOG(
        LogSuperDexRobotics,
        Warning,
        TEXT("%s: initial prefab slot %d is out of range; using slot 0."),
        *GetPathName(),
        InitialPrefabIndex);
    SpawnAtIndex(0);
  }
}

void ASuperDexPrefabSpawner::EndPlay(const EEndPlayReason::Type EndPlayReason) {
  GetWorldTimerManager().ClearTimer(SwitchTimer);
  QueuedEntry = {};
  bSpawnQueued = false;
  FinishSwitch();
  Super::EndPlay(EndPlayReason);
}

bool ASuperDexPrefabSpawner::SpawnNext() {
  return !PrefabSpawnList.IsEmpty() &&
      SpawnAtIndex(
          PrefabSpawnList.IsValidIndex(SelectedIndex) ? (SelectedIndex + 1) % PrefabSpawnList.Num()
                                                      : 0);
}

bool ASuperDexPrefabSpawner::SpawnPrevious() {
  return !PrefabSpawnList.IsEmpty() &&
      SpawnAtIndex(
          PrefabSpawnList.IsValidIndex(SelectedIndex) && SelectedIndex > 0
              ? SelectedIndex - 1
              : PrefabSpawnList.Num() - 1);
}

bool ASuperDexPrefabSpawner::SpawnAtIndex(int32 Index) {
  if (!PrefabSpawnList.IsValidIndex(Index)) {
    UE_LOG(
        LogSuperDexRobotics,
        Warning,
        TEXT("%s: prefab slot %d is out of range (%d slots)."),
        *GetPathName(),
        Index,
        PrefabSpawnList.Num());
    return false;
  }
  if (!bApplyingSelection) {
    SelectedIndex = Index;
  }
  return QueueEntry(PrefabSpawnList[Index]);
}

bool ASuperDexPrefabSpawner::SpawnEntry(const FSuperDexPrefabSpawnEntry& Entry) {
  return QueueEntry(Entry);
}

bool ASuperDexPrefabSpawner::RespawnSelected() {
  return PrefabSpawnList.IsValidIndex(SelectedIndex) && SpawnAtIndex(SelectedIndex);
}

bool ASuperDexPrefabSpawner::Clear() {
  return QueueEntry({});
}

AActor* ASuperDexPrefabSpawner::GetActiveActor() const {
  return ActiveActor.Get();
}

bool ASuperDexPrefabSpawner::QueueEntry(const FSuperDexPrefabSpawnEntry& Entry) {
  if (bApplyingSelection) {
    UE_LOG(
        LogSuperDexRobotics,
        Warning,
        TEXT("%s: rejected a prefab request while applying a selection."),
        *GetPathName());
    return false;
  }
  if (const UClass* Class = Entry.PrefabClass.Get();
      Class && Class->HasAnyClassFlags(CLASS_Abstract)) {
    UE_LOG(
        LogSuperDexRobotics,
        Warning,
        TEXT("%s: cannot spawn abstract prefab class %s."),
        *GetPathName(),
        *Class->GetPathName());
    return false;
  }
  QueuedEntry = Entry;
  if (!bSpawnQueued) {
    bSpawnQueued = true;
    FTimerManager& Timers = GetWorldTimerManager();
    Timers.ClearTimer(SwitchTimer);
    SwitchTimer = Timers.SetTimerForNextTick(this, &ThisClass::BeginSwitch);
  }
  return true;
}

void ASuperDexPrefabSpawner::BeginSwitch() {
  const TGuardValue<bool> ApplyingSelection(bApplyingSelection, true);
  AActor* Previous = ActiveActor.Get();
  if (Previous && !Previous->Destroy()) {
    UE_LOG(
        LogSuperDexRobotics,
        Warning,
        TEXT("%s: could not destroy the active prefab %s."),
        *GetPathName(),
        *Previous->GetPathName());
    bSpawnQueued = false;
    QueuedEntry = {};
    FinishSwitch();
    return;
  }
  ActiveActor.Reset();
  if (!Previous && !QueuedEntry.PrefabClass) {
    bSpawnQueued = false;
    QueuedEntry = {};
    FinishSwitch();
    return;
  }

  // Keep Mochi paused across the ticks that remove and insert the prefab's bodies.
  if (!UMochiPhysicsFunctionLibrary::IsPaused(this)) {
    UMochiPhysicsFunctionLibrary::SetPaused(this, true);
    bResumePhysics = true;
  }
  SwitchTimer = GetWorldTimerManager().SetTimerForNextTick(this, &ThisClass::SpawnQueuedPrefab);
}

void ASuperDexPrefabSpawner::SpawnQueuedPrefab() {
  {
    const TGuardValue<bool> ApplyingSelection(bApplyingSelection, true);
    if (UClass* Class = QueuedEntry.PrefabClass.Get()) {
      const FTransform PrefabToWorld = QueuedEntry.PrefabToSpawner * GetActorTransform();
      if (AActor* Spawned = UGameplayStatics::BeginDeferredActorSpawnFromClass(
              this, Class, PrefabToWorld, ESpawnActorCollisionHandlingMethod::Undefined)) {
        ActiveActor = UGameplayStatics::FinishSpawningActor(Spawned, PrefabToWorld);
      }
      if (!ActiveActor.IsValid()) {
        UE_LOG(
            LogSuperDexRobotics,
            Warning,
            TEXT("%s: failed to spawn prefab class %s."),
            *GetPathName(),
            *Class->GetPathName());
      }
    }
  }
  QueuedEntry = {};
  bSpawnQueued = false;
  SwitchTimer = GetWorldTimerManager().SetTimerForNextTick(this, &ThisClass::FinishSwitch);
  if (AActor* Actor = ActiveActor.Get()) {
    OnSpawned.Broadcast(Actor);
  }
}

void ASuperDexPrefabSpawner::FinishSwitch() {
  if (bResumePhysics) {
    bResumePhysics = false;
    UMochiPhysicsFunctionLibrary::SetPaused(this, false);
  }
}
