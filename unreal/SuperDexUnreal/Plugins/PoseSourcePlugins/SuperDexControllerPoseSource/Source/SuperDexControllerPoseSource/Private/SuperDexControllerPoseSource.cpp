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

#include "SuperDexControllerPoseSource.h"
#include "SuperDexControllerPoseSourceSettings.h"

#include "MochiArticulationBase.h"
#include "SuperDexPoseFunctionLibrary.h"

#include "DrawDebugHelpers.h"
#include "Engine/Engine.h"
#include "Engine/World.h"
#include "GameFramework/PlayerController.h"
#include "HAL/IConsoleManager.h"
#include "HeadMountedDisplayTypes.h"
#include "IXRTrackingSystem.h"
#include "UObject/UObjectIterator.h"

DEFINE_LOG_CATEGORY_STATIC(LogSuperDexControllerPoseSource, Log, All);

namespace {

TAutoConsoleVariable<bool> CVarControllerPoseSourceDebugDraw(
    TEXT("superdex.ControllerPoseSource.DebugDraw"),
    false,
    TEXT(
        "Draw the controller root (large) and the bot root it places (small) of each hand of the controller pose sources (X red, Y green, Z blue)."));

FAutoConsoleCommand ReloadCommand(
    TEXT("SuperDex.ControllerPoseSource.Reload"),
    TEXT(
        "Re-read the controller pose sources' settings and pose files, e.g. after recording a pose. Bots only change on restarting PIE."),
    FConsoleCommandDelegate::CreateStatic(&USuperDexControllerPoseSource::ReloadAll));

const TCHAR* GetHandName(const ESuperDexHandedness Handedness) {
  return Handedness == ESuperDexHandedness::Left ? TEXT("left") : TEXT("right");
}

EXRControllerPoseType ToXRControllerPoseType(const ESuperDexControllerRoot Root) {
  switch (Root) {
    case ESuperDexControllerRoot::GripRoot:
      return EXRControllerPoseType::Grip;
    case ESuperDexControllerRoot::AimRoot:
      return EXRControllerPoseType::Aim;
    case ESuperDexControllerRoot::PalmRoot:
      return EXRControllerPoseType::Palm;
  }
  return EXRControllerPoseType::Grip;
}

bool HasBot(const FSuperDexControllerHandSettings& Settings) {
  return Settings.BotType != ESuperDexControllerPoseBot::None &&
      (Settings.BotType != ESuperDexControllerPoseBot::Asset || !Settings.Bot.IsNull());
}

float ReadInput(const APlayerController* Player, const FKey& Key) {
  if (Player == nullptr || !Key.IsValid()) {
    return 0.f;
  }
  return Key.IsAnalog() ? Player->GetInputAnalogKeyState(Key)
                        : (Player->IsInputKeyDown(Key) ? 1.f : 0.f);
}

} // namespace

bool USuperDexControllerPoseSource::ShouldCreatePoseSource(UWorld* World) const {
  for (const FSuperDexControllerPoseSourceConfig& Source :
       GetDefault<USuperDexControllerPoseSourceSettings>()->Sources) {
    if (HasBot(Source.LeftHand) || HasBot(Source.RightHand)) {
      return true;
    }
  }
  return false;
}

TArray<FName> USuperDexControllerPoseSource::GetInstanceNames() const {
  TArray<FName> Names;
  for (const FSuperDexControllerPoseSourceConfig& Source :
       GetDefault<USuperDexControllerPoseSourceSettings>()->Sources) {
    if (!Source.Name.IsNone()) {
      Names.AddUnique(Source.Name);
    }
  }
  return Names;
}

void USuperDexControllerPoseSource::ReloadAll() {
  check(IsInGameThread());
  GetMutableDefault<USuperDexControllerPoseSourceSettings>()->ConformPoses();
  for (TObjectIterator<USuperDexControllerPoseSource> It; It; ++It) {
    if (!It->IsTemplate() && !It->HasAnyFlags(RF_BeginDestroyed)) {
      It->ReloadSettings();
    }
  }
}

const FSuperDexControllerHandSettings& USuperDexControllerPoseSource::GetHandSettings(
    const ESuperDexHandedness Handedness) const {
  static const FSuperDexControllerHandSettings NoHand = [] {
    FSuperDexControllerHandSettings Hand;
    Hand.BotType = ESuperDexControllerPoseBot::None;
    return Hand;
  }();
  const FSuperDexControllerPoseSourceConfig* Source =
      GetDefault<USuperDexControllerPoseSourceSettings>()->FindSource(GetInstanceName());
  return Source == nullptr                      ? NoHand
      : Handedness == ESuperDexHandedness::Left ? Source->LeftHand
                                                : Source->RightHand;
}

bool USuperDexControllerPoseSource::GetPose(
    const ESuperDexHandedness Handedness,
    FSuperDexPose& OutPose) {
  check(Handedness == ESuperDexHandedness::Left || Handedness == ESuperDexHandedness::Right);
  FScopeLock Lock(&StateLock);
  OutPose = GetHand(Handedness).Pose;
  return OutPose.bIsTrackingEnabled;
}

UMochiArticulationBase* USuperDexControllerPoseSource::GetBot(
    const ESuperDexHandedness Handedness) const {
  return Handedness == ESuperDexHandedness::Left ? LeftBot.Get()
      : Handedness == ESuperDexHandedness::Right ? RightBot.Get()
                                                 : nullptr;
}

void USuperDexControllerPoseSource::Initialize() {
  Super::Initialize();
  check(IsInGameThread());
  for (const ESuperDexHandedness Handedness :
       {ESuperDexHandedness::Left, ESuperDexHandedness::Right}) {
    const FSuperDexControllerHandSettings& Settings = GetHandSettings(Handedness);
    UMochiArticulationBase* Bot = Settings.GetBot(Handedness, /*bLoad=*/true);
    // The link names also load the bot's kinematics here, on the game thread, before GetPose reads
    // them from any thread.
    if (Bot != nullptr && Bot->GetLinkNames().IsEmpty()) {
      Bot = nullptr;
    }
    if (Bot == nullptr && HasBot(Settings)) {
      UE_LOG(
          LogSuperDexControllerPoseSource,
          Error,
          TEXT("%s: the %s hand bot (%s) does not load: no %s hand poses."),
          *GetSourceId().ToString(),
          GetHandName(Handedness),
          *Settings.DescribeBot(),
          GetHandName(Handedness));
    }
    (Handedness == ESuperDexHandedness::Left ? LeftBot : RightBot) = Bot;
  }
  ReloadSettings();
}

void USuperDexControllerPoseSource::ReloadSettings() {
  check(IsInGameThread());
  const UWorld* World = GetWorld();
  if (World != nullptr && World->IsGameWorld() &&
      GetDefault<USuperDexControllerPoseSourceSettings>()->FindSource(GetInstanceName()) ==
          nullptr) {
    UE_LOG(
        LogSuperDexControllerPoseSource,
        Warning,
        TEXT(
            "%s is no longer in the settings (renamed or removed while playing): it has no poses until the next Play, which creates the settings' sources."),
        *GetSourceId().ToString());
  }
  FScopeLock Lock(&StateLock);
  ReadHandSettings(ESuperDexHandedness::Left);
  ReadHandSettings(ESuperDexHandedness::Right);
}

void USuperDexControllerPoseSource::SetUntrackedBotRoot(
    const ESuperDexHandedness Handedness,
    const FTransform& BotRootToVrRoot) {
  check(Handedness == ESuperDexHandedness::Left || Handedness == ESuperDexHandedness::Right);
  FScopeLock Lock(&StateLock);
  GetHand(Handedness).UntrackedRoot = BotRootToVrRoot;
}

USuperDexControllerPoseSource::FHand& USuperDexControllerPoseSource::GetHand(
    const ESuperDexHandedness Handedness) {
  return Handedness == ESuperDexHandedness::Left ? LeftHand : RightHand;
}

const USuperDexControllerPoseSource::FHand& USuperDexControllerPoseSource::GetHand(
    const ESuperDexHandedness Handedness) const {
  return Handedness == ESuperDexHandedness::Left ? LeftHand : RightHand;
}

void USuperDexControllerPoseSource::ReadHandSettings(const ESuperDexHandedness Handedness) {
  // The hand has no pose until the next Tick; it keeps its untracked root.
  FHand& Hand = GetHand(Handedness);
  const FTransform UntrackedRoot = Hand.UntrackedRoot;
  Hand = FHand();
  Hand.UntrackedRoot = UntrackedRoot;
  UMochiArticulationBase* Bot = GetBot(Handedness);
  const FSuperDexControllerPoseSourceConfig* Source =
      GetDefault<USuperDexControllerPoseSourceSettings>()->FindSource(GetInstanceName());
  // A source no longer in the settings (renamed or removed while playing) has no poses.
  if (Bot == nullptr || Source == nullptr) {
    return;
  }
  const FSuperDexControllerHandSettings& Settings =
      Handedness == ESuperDexHandedness::Left ? Source->LeftHand : Source->RightHand;
  // What the log calls the hand.
  const FString HandName =
      FString::Printf(TEXT("%s %s hand"), *GetSourceId().ToString(), GetHandName(Handedness));
  if (Settings.GetBot(Handedness, /*bLoad=*/false) != Bot) {
    UE_LOG(
        LogSuperDexControllerPoseSource,
        Warning,
        TEXT("%s: the bot changed to %s: restart PIE to use it. Its poses stay on %s."),
        *HandName,
        *Settings.DescribeBot(),
        *Bot->GetPathName());
  }
  Hand.Neutral = Settings.NeutralPose.ResolveJointPositions(
      *Bot, Bot->GetDefaultJointPositions(), HandName + TEXT(" neutral pose"));

  // The input poses: their whole poses, and their inputs, each input with an id that the input
  // poses holding the same key and range share.
  TArray<TArray<double>> Targets;
  TArray<TArray<int32>> InputSets;
  TArray<TPair<FKey, FVector2D>> DistinctInputs;
  for (int32 Index = 0; Index < Settings.InputPoses.Num(); ++Index) {
    const FSuperDexControllerInputPose& InputPose = Settings.InputPoses[Index];
    const FString What =
        FString::Printf(TEXT("input pose %d (%s)"), Index, *InputPose.Name.ToString());
    Targets.Add(
        InputPose.Pose.ResolveJointPositions(*Bot, Hand.Neutral, HandName + TEXT(" ") + What));
    TArray<int32>& InputSet = InputSets.AddDefaulted_GetRef();
    TArray<int32>& PoseInputs = Hand.PoseInputs.AddDefaulted_GetRef();
    for (const FSuperDexControllerPoseInput& PoseInput : InputPose.Inputs) {
      const FKey& Key = PoseInput.Key;
      const bool bUsable = Key.IsValid() && !Key.IsAxis2D() && !Key.IsAxis3D();
      if (!bUsable) {
        UE_LOG(
            LogSuperDexControllerPoseSource,
            Warning,
            TEXT("%s %s: input '%s' is not a 1D axis or a key: the pose stays at weight 0."),
            *HandName,
            *What,
            *Key.ToString());
      }
      int32 Id = DistinctInputs.IndexOfByPredicate([&](const TPair<FKey, FVector2D>& Distinct) {
        return Distinct.Key == Key && Distinct.Value == PoseInput.InputRange;
      });
      if (Id == INDEX_NONE) {
        Id = DistinctInputs.Emplace(Key, PoseInput.InputRange);
      }
      InputSet.Add(Id);
      PoseInputs.Add(Hand.Inputs.Num());
      FInput& Input = Hand.Inputs.AddDefaulted_GetRef();
      Input.Key = bUsable ? Key : EKeys::Invalid;
      Input.Range = PoseInput.InputRange;
      Input.BlendTime = FMath::Max(0.f, PoseInput.BlendTime);
    }
  }
  TArray<TPair<int32, FString>> Errors;
  SuperDexControllerPose::DeriveBlendShapes(Hand.Neutral, Targets, InputSets, Hand.Shapes, Errors);
  for (const TPair<int32, FString>& Error : Errors) {
    UE_LOG(
        LogSuperDexControllerPoseSource,
        Warning,
        TEXT("%s input pose %d (%s) %s: it is left out."),
        *HandName,
        Error.Key,
        *Settings.InputPoses[Error.Key].Name.ToString(),
        *Error.Value);
    Hand.PoseInputs[Error.Key].Reset();
  }
  Hand.Weights.Init(0.f, Settings.InputPoses.Num());
  Hand.Positions = Hand.Neutral;
}

void USuperDexControllerPoseSource::UpdateHand(
    const ESuperDexHandedness Handedness,
    const float DeltaTime) {
  FHand& Hand = GetHand(Handedness);
  FSuperDexPose& Pose = Hand.Pose;
  Pose = FSuperDexPose();
  Pose.SourceName = TEXT("Controller");
  Pose.Tags.Add(TEXT("Controller"));
  Pose.Tags.Add(Handedness == ESuperDexHandedness::Left ? TEXT("Left") : TEXT("Right"));
  if (!GetInstanceName().IsNone()) {
    Pose.Tags.Add(GetInstanceName());
  }
  UMochiArticulationBase* Bot = GetBot(Handedness);
  const FSuperDexControllerPoseSourceConfig* Source =
      GetDefault<USuperDexControllerPoseSourceSettings>()->FindSource(GetInstanceName());
  if (Bot == nullptr || Hand.Neutral.IsEmpty() || Source == nullptr) {
    return;
  }
  const FSuperDexControllerHandSettings& Settings =
      Handedness == ESuperDexHandedness::Left ? Source->LeftHand : Source->RightHand;
  UWorld* World = GetWorld();

  // The controller root's pose in tracking (VrRoot) space.
  FXRMotionControllerState Controller;
  FTransform TrackingToWorld = FTransform::Identity;
  const bool bHasXRSystem = GEngine != nullptr && GEngine->XRSystem.IsValid();
  if (bHasXRSystem) {
    IXRTrackingSystem& XRSystem = *GEngine->XRSystem;
    XRSystem.GetMotionControllerState(
        World,
        EXRSpaceType::UnrealWorldSpace,
        Handedness == ESuperDexHandedness::Left ? EControllerHand::Left : EControllerHand::Right,
        ToXRControllerPoseType(Settings.ControllerRoot),
        Controller);
    TrackingToWorld = XRSystem.GetTrackingToWorldTransform();
  }
  const bool bTracked =
      Controller.bValid && Controller.TrackingStatus != ETrackingStatus::NotTracked;
  // A lost controller (with an XR system to track it) pauses the hand if the source says so.
  const bool bPaused = !bTracked && bHasXRSystem && Source->bPauseWhenTrackingLost;

  // The weights of the input poses, held while paused: each input smoothed, and each pose the
  // product of its inputs' weights.
  if (!bPaused) {
    const APlayerController* Player =
        World != nullptr ? World->GetFirstPlayerController() : nullptr;
    for (FInput& Input : Hand.Inputs) {
      const float Target =
          SuperDexControllerPose::ComputeInputWeight(ReadInput(Player, Input.Key), Input.Range);
      Input.Weight = Input.BlendTime > 0.f ? FMath::Clamp(
                                                 Target,
                                                 Input.Weight - DeltaTime / Input.BlendTime,
                                                 Input.Weight + DeltaTime / Input.BlendTime)
                                           : Target;
    }
    for (int32 InputPose = 0; InputPose < Hand.PoseInputs.Num(); ++InputPose) {
      float Weight = Hand.PoseInputs[InputPose].IsEmpty() ? 0.f : 1.f;
      for (const int32 Input : Hand.PoseInputs[InputPose]) {
        Weight *= Hand.Inputs[Input].Weight;
      }
      Hand.Weights[InputPose] = Weight;
    }
  }
  SuperDexControllerPose::BlendJointPositions(
      Hand.Neutral, Hand.Shapes, Hand.Weights, Hand.Positions);
  if (!USuperDexPoseFunctionLibrary::ComputeSuperDexPoseFromJointPositions(
          Bot, Hand.Positions, Pose)) {
    return;
  }

  // The root: the controller root, or while it is lost, where it last placed the bot.
  if (bTracked) {
    const FTransform ControllerToTracking =
        FTransform(Controller.ControllerRotation, Controller.ControllerLocation) *
        TrackingToWorld.Inverse();
    Pose.SkeletonRootToVrRoot = Settings.BotRootToControllerRoot * ControllerToTracking;
    Pose.bIsTrackingConfident = Controller.TrackingStatus == ETrackingStatus::Tracked;
    Pose.TrackingConfidence = Pose.bIsTrackingConfident ? 1.f : .5f;
    Hand.UntrackedRoot = Pose.SkeletonRootToVrRoot;
  } else {
    Pose.SkeletonRootToVrRoot = Hand.UntrackedRoot;
    Pose.bIsTrackingConfident = !bPaused;
    Pose.TrackingConfidence = bPaused ? 0.f : 1.f;
  }
  Pose.bIsTrackingEnabled = true;

  if (CVarControllerPoseSourceDebugDraw.GetValueOnGameThread() && World != nullptr) {
    if (bTracked) {
      DrawDebugCoordinateSystem(
          World,
          Controller.ControllerLocation,
          Controller.ControllerRotation.Rotator(),
          5.f,
          false,
          -1.f,
          SDPG_Foreground,
          0.2f);
    }
    const FTransform RootToWorld = Pose.SkeletonRootToVrRoot * TrackingToWorld;
    DrawDebugCoordinateSystem(
        World,
        RootToWorld.GetLocation(),
        RootToWorld.Rotator(),
        2.5f,
        false,
        -1.f,
        SDPG_Foreground,
        0.2f);
  }
}

UWorld* USuperDexControllerPoseSource::GetTickableGameObjectWorld() const {
  return GetWorld();
}

ETickableTickType USuperDexControllerPoseSource::GetTickableTickType() const {
  return IsTemplate() ? ETickableTickType::Never : FTickableGameObject::GetTickableTickType();
}

bool USuperDexControllerPoseSource::IsTickable() const {
  return !IsTemplate();
}

void USuperDexControllerPoseSource::Tick(float DeltaTime) {
  if (NecessaryThreadId == InvalidThreadId) {
    NecessaryThreadId = FPlatformTLS::GetCurrentThreadId();
  }
  FScopeLock Lock(&StateLock);
  UpdateHand(ESuperDexHandedness::Left, DeltaTime);
  UpdateHand(ESuperDexHandedness::Right, DeltaTime);
}

TStatId USuperDexControllerPoseSource::GetStatId() const {
  RETURN_QUICK_DECLARE_CYCLE_STAT(USuperDexControllerPoseSource, STATGROUP_Tickables);
}
