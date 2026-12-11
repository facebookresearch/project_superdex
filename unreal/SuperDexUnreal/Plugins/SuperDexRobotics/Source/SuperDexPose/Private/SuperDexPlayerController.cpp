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

#include "SuperDexPlayerController.h"

#include "Kismet/GameplayStatics.h"
#include "SuperDexPlayerPawn.h"
#include "SuperDexPlayerPawnPoseSource.h"
#include "SuperDexPlayerStart.h"
#include "SuperDexPoseModule.h"
#include "SuperDexPoseSubsystem.h"
#include "SuperDexPoseTypes.h"

namespace {
bool HasPawnPoseableList(const ASuperDexPlayerPawn* Pawn, ESuperDexHandedness Handedness) {
  const ASuperDexPlayerStart* Start = Pawn ? Pawn->SuperDexPlayerStart.Get() : nullptr;
  return IsValid(Start) &&
      (Handedness == ESuperDexHandedness::Left ? !Start->LeftPoseableActors.IsEmpty()
                                               : !Start->RightPoseableActors.IsEmpty());
}
} // namespace

void ASuperDexPlayerController::NextPoseableActor(ESuperDexHandedness Handedness) {
  if (Handedness != ESuperDexHandedness::Left && Handedness != ESuperDexHandedness::Right) {
    return;
  }
  ASuperDexPlayerPawn* PossessedPawn = Cast<ASuperDexPlayerPawn>(GetPawn());
  if (HasPawnPoseableList(PossessedPawn, Handedness)) {
    PossessedPawn->SpawnNextPoseableActor(Handedness);
  }
  OnExternalPoseableCycleRequested.Broadcast(Handedness);
}

void ASuperDexPlayerController::TogglePoseableDebugViz(ESuperDexHandedness Handedness) {
  if (Handedness != ESuperDexHandedness::Left && Handedness != ESuperDexHandedness::Right) {
    return;
  }
  ASuperDexPlayerPawn* PossessedPawn = Cast<ASuperDexPlayerPawn>(GetPawn());
  ASuperDexPoseableActor* Actor =
      PossessedPawn ? PossessedPawn->GetPoseableActor(Handedness) : nullptr;
  if (IsValid(Actor) || HasPawnPoseableList(PossessedPawn, Handedness)) {
    bool& bVisible =
        Handedness == ESuperDexHandedness::Left ? bLeftPoseableDebugViz : bRightPoseableDebugViz;
    bVisible = !bVisible;
    if (IsValid(Actor)) {
      Actor->OnSetDebugVizVisibility.Broadcast(bVisible);
    }
  }
  OnExternalPoseableDebugVizToggleRequested.Broadcast(Handedness);
}

bool ASuperDexPlayerController::GetPose(
    const ESuperDexHandedness Handedness,
    FSuperDexPose& OutPose) {
  const FSuperDexPoseSourceId PoseSource = GetPoseSource(Handedness);
  USuperDexPoseSubsystem* Subsystem = GetWorld()->GetSubsystem<USuperDexPoseSubsystem>();
  if (!PoseSource.IsSet() || Subsystem == nullptr) {
    return false;
  }
  // break the infinite loop that can be caused by a source asking the player pawn what its pose is
  const USuperDexPoseSource* Source = Subsystem->GetPoseSource(PoseSource);
  if (Source != nullptr && Source->IsA<USuperDexPlayerPawnPoseSource>()) {
    return false;
  }
  // get pose, for specified handedness,from pose subsystem
  return Subsystem->GetPoseFromSource(PoseSource, Handedness, OutPose);
}

bool ASuperDexPlayerController::NextPoseSource(
    const ESuperDexHandedness Handedness,
    bool bPrevious) {
  if ((Handedness < static_cast<ESuperDexHandedness>(0)) ||
      (Handedness >= ESuperDexHandedness::Count)) {
    UE_LOG(
        LogSuperDexPose,
        Error,
        TEXT(
            "[%hs::%d] called with invalid handedness [%d]."
            " No change to source made."),
        __FUNCTION__,
        __LINE__,
        Handedness);
    return false;
  }

  if (!IsValid(PlayerStart)) {
    UE_LOG(
        LogSuperDexPose,
        Error,
        TEXT(
            "[%hs::%d] There is no ASuperDexPlayerStart to list pose sources. No change to source made."),
        __FUNCTION__,
        __LINE__);
    return false;
  }

  const int Delta = bPrevious ? -1 : 1;
  bool bChanged = false;

  // increment left/right pose source index, wrapping back to 0
  if (Handedness == ESuperDexHandedness::Left) {
    const int NumLeftSources = PlayerStart->LeftPoseSources.Num();
    if (NumLeftSources > 1) {
      LeftPoseSourceIndex = (LeftPoseSourceIndex + Delta + NumLeftSources) % NumLeftSources;
      bChanged = true;
    }
  } else if (Handedness == ESuperDexHandedness::Right) {
    const int NumRightSources = PlayerStart->RightPoseSources.Num();
    if (NumRightSources > 1) {
      RightPoseSourceIndex = (RightPoseSourceIndex + Delta + NumRightSources) % NumRightSources;
      bChanged = true;
    }
  } else {
    // TODO: clean up how the sources are stored to support more than left and right hand sources.
    // In general we probably won't use that generalization, so deferring doing this till it is
    // needed.
    UE_LOG(
        LogSuperDexPose,
        Error,
        TEXT(
            "[%hs::%d] called with unhandled handedness [%d]."
            " Make sure the code is updated to account for new handedness options added."
            " No change to source made."),
        __FUNCTION__,
        __LINE__,
        Handedness);
    return false;
  }

  // early return if no change to hand pose source
  if (!bChanged) {
    return false;
  }

  // grab new current hand pose source, use it to broadcast some OnPoseSourceChanged events
  // Sources could be unset if they were set to none in the list
  const FSuperDexPoseSourceId CurrentHandPoseSource = GetPoseSource(Handedness);
  OnPoseSourceChanged.Broadcast(CurrentHandPoseSource, Handedness);

  // grab the current poseable actor for this handedness and fire the same event on it
  ASuperDexPoseableActor* CurrentPoseableActor = !IsValid(PlayerPawn) ? nullptr
      : Handedness == ESuperDexHandedness::Left ? PlayerPawn->LeftPoseableActor
                                                : PlayerPawn->RightPoseableActor;
  if (IsValid(CurrentPoseableActor)) {
    CurrentPoseableActor->OnPoseSourceChanged.Broadcast(CurrentHandPoseSource);
  }

  return true;
}

void ASuperDexPlayerController::TriggerAlignment() {
  OnDoAlginmentKeypress.Broadcast();
}

namespace {
// The index of a pose source among a player start's pose sources: the same id, or another name of
// the same pose source (a class name for its first instance). INDEX_NONE if there is none.
int32 FindPoseSource(
    const USuperDexPoseSubsystem* Subsystem,
    const TArray<FSuperDexPoseSourceId>& PoseSources,
    const FSuperDexPoseSourceId& PoseSource) {
  const int32 Index = PoseSources.Find(PoseSource);
  const USuperDexPoseSource* Source =
      Subsystem != nullptr ? Subsystem->GetPoseSource(PoseSource) : nullptr;
  if (Index != INDEX_NONE || Source == nullptr) {
    return Index;
  }
  return PoseSources.IndexOfByPredicate([&](const FSuperDexPoseSourceId& Listed) {
    return Subsystem->GetPoseSource(Listed) == Source;
  });
}
} // namespace

bool ASuperDexPlayerController::SetPoseSource(
    const ESuperDexHandedness Handedness,
    const FSuperDexPoseSourceId& PoseSource) {
  if ((Handedness < static_cast<ESuperDexHandedness>(0)) ||
      (Handedness >= ESuperDexHandedness::Count)) {
    UE_LOG(
        LogSuperDexPose,
        Error,
        TEXT(
            "[%hs::%d] called with invalid handedness [%d]."
            " No change to source made."),
        __FUNCTION__,
        __LINE__,
        Handedness);
    return false;
  }

  if (!IsValid(PlayerStart)) {
    UE_LOG(
        LogSuperDexPose,
        Error,
        TEXT(
            "[%hs::%d] There is no ASuperDexPlayerStart to list pose sources. No change to source made."),
        __FUNCTION__,
        __LINE__);
    return false;
  }

  // check to make sure the specified pose source exists within the player start's config
  // increment left/right pose source index, wrapping back to 0
  if (Handedness == ESuperDexHandedness::Left) {
    const int32 Index = FindPoseSource(
        GetWorld()->GetSubsystem<USuperDexPoseSubsystem>(),
        PlayerStart->LeftPoseSources,
        PoseSource);
    if (Index != INDEX_NONE) {
      LeftPoseSourceIndex = Index;
    } else {
      return false;
    }
  } else if (Handedness == ESuperDexHandedness::Right) {
    const int32 Index = FindPoseSource(
        GetWorld()->GetSubsystem<USuperDexPoseSubsystem>(),
        PlayerStart->RightPoseSources,
        PoseSource);
    if (Index != INDEX_NONE) {
      RightPoseSourceIndex = Index;
    } else {
      return false;
    }
  } else {
    // TODO: clean up how the sources are stored to support more than left and right hand sources.
    // In general we probably won't use that generalization, so deferring doing this till it is
    // needed.
    UE_LOG(
        LogSuperDexPose,
        Error,
        TEXT(
            "[%hs::%d] called with unhandled handedness [%d]."
            " Make sure the code is updated to account for new handedness options added."
            " No change to source made."),
        __FUNCTION__,
        __LINE__,
        Handedness);
    return false;
  }

  // grab new current hand pose source, use it to broadcast some OnPoseSourceChanged events
  // Sources could be unset if they were set to none in the list
  const FSuperDexPoseSourceId CurrentHandPoseSource = GetPoseSource(Handedness);
  OnPoseSourceChanged.Broadcast(CurrentHandPoseSource, Handedness);

  // grab the current poseable actor for this handedness and fire the same event on it
  ASuperDexPoseableActor* CurrentPoseableActor = !IsValid(PlayerPawn) ? nullptr
      : Handedness == ESuperDexHandedness::Left ? PlayerPawn->LeftPoseableActor
                                                : PlayerPawn->RightPoseableActor;
  if (IsValid(CurrentPoseableActor)) {
    CurrentPoseableActor->OnPoseSourceChanged.Broadcast(CurrentHandPoseSource);
  }

  return true;
}

void ASuperDexPlayerController::BeginPlay() {
  // ensure there's a SuperDexPlayerStart in the level and store a reference to it
  PlayerStart = (ASuperDexPlayerStart*)UGameplayStatics::GetActorOfClass(
      GetWorld(), ASuperDexPlayerStart::StaticClass());
  if (IsValid(PlayerStart)) {
    // doing an extra check here to see if the PlayerStart in the level is completely unconfigured.
    // fully empty poseable and pose source lists won't break anything, but most of the time this
    // happens it's because somebody didn't know to configure it (here's your notice)
    if ((PlayerStart->LeftPoseableActors.IsEmpty() && PlayerStart->RightPoseableActors.IsEmpty() &&
         PlayerStart->LeftPoseSources.IsEmpty() && PlayerStart->RightPoseSources.IsEmpty())) {
      UE_LOG(
          LogSuperDexPose,
          Error,
          TEXT(
              "[%hs::%d] Player start has no poseable actors or pose sources defined."
              " The pawn will not have hands or tracking."),
          __FUNCTION__,
          __LINE__);
    }
    // a player start keeps the names of its pose sources, so one renamed or removed since leaves a
    // name that names nothing: it acts as none (GetPoseSource)
    const USuperDexPoseSubsystem* Subsystem = GetWorld()->GetSubsystem<USuperDexPoseSubsystem>();
    const TPair<const TCHAR*, const TArray<FSuperDexPoseSourceId>*> Hands[] = {
        {TEXT("Left"), &PlayerStart->LeftPoseSources},
        {TEXT("Right"), &PlayerStart->RightPoseSources}};
    for (const auto& Hand : Hands) {
      for (const FSuperDexPoseSourceId& PoseSource : *Hand.Value) {
        if (PoseSource.IsSet() &&
            (Subsystem == nullptr || Subsystem->GetPoseSource(PoseSource) == nullptr)) {
          UE_LOG(
              LogSuperDexPose,
              Error,
              TEXT(
                  "[%hs::%d] Player start [%s] lists pose source '%s' in its %s Pose Sources, but no pose source has that name"
                  " (was it renamed or removed?). It acts as None: pick an existing pose source there."),
              __FUNCTION__,
              __LINE__,
              *PlayerStart->GetName(),
              *PoseSource.Name.ToString(),
              Hand.Key);
        }
      }
    }
  } else {
    UE_LOG(
        LogSuperDexPose,
        Error,
        TEXT(
            "[%hs::%d] Could not find an ASuperDexPlayerStart in the level and thus cannot properly handle the pose sources."),
        __FUNCTION__,
        __LINE__);
  }

  Super::BeginPlay();
}

void ASuperDexPlayerController::OnPossess(APawn* NewPawn) {
  Super::OnPossess(NewPawn);
  PlayerPawn = Cast<ASuperDexPlayerPawn>(NewPawn);
}

void ASuperDexPlayerController::OnUnPossess() {
  PlayerPawn = nullptr;
}

FSuperDexPoseSourceId ASuperDexPlayerController::GetPoseSource(
    const ESuperDexHandedness Handedness) const {
  // the left/right pose source at the current index, if the player start lists one that exists: a
  // name of no pose source (e.g. one renamed since) acts as none (BeginPlay reports it)
  if (PlayerStart == nullptr) {
    return FSuperDexPoseSourceId();
  }
  FSuperDexPoseSourceId PoseSource;
  if (Handedness == ESuperDexHandedness::Left) {
    if (PlayerStart->LeftPoseSources.IsValidIndex(LeftPoseSourceIndex)) {
      PoseSource = PlayerStart->LeftPoseSources[LeftPoseSourceIndex];
    }
  } else if (Handedness == ESuperDexHandedness::Right) {
    if (PlayerStart->RightPoseSources.IsValidIndex(RightPoseSourceIndex)) {
      PoseSource = PlayerStart->RightPoseSources[RightPoseSourceIndex];
    }
  } else {
    // TODO: clean up how the sources are stored to support more than left and right hand sources.
    // In general we probably won't use that generalization, so deferring doing this till it is
    // needed.
  }
  const UWorld* World = GetWorld();
  const USuperDexPoseSubsystem* Subsystem =
      World != nullptr ? World->GetSubsystem<USuperDexPoseSubsystem>() : nullptr;
  if (!PoseSource.IsSet() || Subsystem == nullptr ||
      Subsystem->GetPoseSource(PoseSource) == nullptr) {
    return FSuperDexPoseSourceId();
  }
  return PoseSource;
}
