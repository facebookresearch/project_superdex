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

#include "SuperDexControllerPoseLibrary.h"
#include "SuperDexControllerPoseSource.h"

#include "MochiArticulationBase.h"
#include "SuperDexPoseModule.h"
#include "SuperDexPoseSubsystem.h"

#include "Dom/JsonObject.h"
#include "Engine/Engine.h"
#include "Engine/World.h"
#include "HAL/IConsoleManager.h"
#include "JsonObjectConverter.h"
#include "Misc/FileHelper.h"
#include "Misc/PackageName.h"
#include "Misc/Paths.h"
#include "Serialization/JsonReader.h"
#include "Serialization/JsonSerializer.h"
#include "TimerManager.h"

DEFINE_LOG_CATEGORY_STATIC(LogSuperDexControllerPoseLibrary, Log, All);

namespace {

const TCHAR* GetHandName(const ESuperDexHandedness Handedness) {
  return Handedness == ESuperDexHandedness::Left ? TEXT("left") : TEXT("right");
}

/* Shows a message on screen (replacing the last one of the same key) and in the log. */
void ShowMessage(const uint64 Key, const FString& Message, const bool bError, const float Seconds) {
  if (bError) {
    UE_LOG(LogSuperDexControllerPoseLibrary, Error, TEXT("%s"), *Message);
  } else {
    UE_LOG(LogSuperDexControllerPoseLibrary, Display, TEXT("%s"), *Message);
  }
  if (GEngine != nullptr) {
    GEngine->AddOnScreenDebugMessage(Key, Seconds, bError ? FColor::Red : FColor::Green, Message);
  }
}

/* The on-screen message key of a hand's recordings, so that each message replaces the last. */
uint64 GetRecordMessageKey(const ESuperDexHandedness Handedness) {
  return 0x5D0C'0000ull + static_cast<uint64>(Handedness);
}

/* A pose file path made absolute: relative paths are relative to the project directory. */
FString ResolvePoseFilePath(const FString& FilePath) {
  return FPaths::ConvertRelativePathToFull(
      FPaths::IsRelative(FilePath) ? FPaths::Combine(FPaths::ProjectDir(), FilePath) : FilePath);
}

/* Writes a pose to a pose file, or says why not. */
bool WritePoseFile(const FSuperDexPose& Pose, const FString& Path, FString& OutError) {
  FSuperDexPoseModule* PoseModule = FSuperDexPoseModule::Get();
  if (PoseModule == nullptr ||
      !PoseModule->SaveToJsonFile(FSuperDexPose::StaticStruct(), &Pose, *Path)) {
    OutError = FString::Printf(TEXT("could not write %s"), *Path);
    return false;
  }
  return true;
}

/* Captures the pose a pose source reports for a hand into a pose file, then reloads the controller
 * pose sources, which may use the file. */
void CapturePose(
    UWorld* World,
    const FSuperDexPoseSourceId& Source,
    const ESuperDexHandedness Handedness,
    const FString& FilePath) {
  const uint64 Key = GetRecordMessageKey(Handedness);
  USuperDexPoseSubsystem* Subsystem =
      World != nullptr ? World->GetSubsystem<USuperDexPoseSubsystem>() : nullptr;
  FSuperDexPose Pose;
  if (Subsystem == nullptr || !Subsystem->GetPoseFromSource(Source, Handedness, Pose) ||
      !Pose.bIsTrackingEnabled) {
    ShowMessage(
        Key,
        FString::Printf(
            TEXT("Not recorded: %s has no %s hand pose (is the hand tracked?)."),
            *Source.ToString(),
            GetHandName(Handedness)),
        /*bError=*/true,
        8.f);
    return;
  }
  const FString Path = ResolvePoseFilePath(FilePath);
  FString Error;
  if (!WritePoseFile(Pose, Path, Error)) {
    ShowMessage(Key, FString::Printf(TEXT("Not recorded: %s."), *Error), /*bError=*/true, 8.f);
    return;
  }
  ShowMessage(
      Key,
      FString::Printf(
          TEXT("Captured the %s hand pose of %s, saved to %s"),
          GetHandName(Handedness),
          *Source.ToString(),
          *Path),
      /*bError=*/false,
      6.f);
  USuperDexControllerPoseSource::ReloadAll();
}

FAutoConsoleCommandWithWorldAndArgs RecordPoseCommand(
    TEXT("SuperDex.ControllerPoseSource.RecordPose"),
    TEXT(
        "Record a hand pose of a pose source to a pose file (FSuperDexPose JSON) after a countdown: <Left|Right> <PoseSource> <File> [DelaySeconds, default 3]."
        " E.g. 'SuperDex.ControllerPoseSource.RecordPose Right SuperDexOpenXRPoseSource Poses/Pinch.json'."
        " <PoseSource> is a pose source name (a class name, or an instance name). Relative files are relative to the project directory."),
    FConsoleCommandWithWorldAndArgsDelegate::CreateLambda([](const TArray<FString>& Args,
                                                             UWorld* World) {
      ESuperDexHandedness Handedness = ESuperDexHandedness::Right;
      const bool bLeft = Args.Num() > 0 && Args[0].Equals(TEXT("Left"), ESearchCase::IgnoreCase);
      const bool bRight = Args.Num() > 0 && Args[0].Equals(TEXT("Right"), ESearchCase::IgnoreCase);
      const bool bDelay = Args.Num() < 4 || FCString::IsNumeric(*Args[3]);
      if (Args.Num() < 3 || Args.Num() > 4 || World == nullptr || !(bLeft || bRight) || !bDelay) {
        ShowMessage(
            GetRecordMessageKey(Handedness),
            TEXT(
                "Usage: SuperDex.ControllerPoseSource.RecordPose <Left|Right> <PoseSource> <File> [DelaySeconds]"),
            /*bError=*/true,
            8.f);
        return;
      }
      Handedness = bLeft ? ESuperDexHandedness::Left : ESuperDexHandedness::Right;
      const float Delay = Args.Num() == 4 ? FCString::Atof(*Args[3]) : 3.f;
      USuperDexControllerPoseLibrary::RecordPose(
          World, FSuperDexPoseSourceId(FName(*Args[1])), Handedness, Args[2], Delay);
    }));

} // namespace

void USuperDexControllerPoseLibrary::RecordPose(
    const UObject* WorldContextObject,
    const FSuperDexPoseSourceId PoseSource,
    const ESuperDexHandedness Handedness,
    const FString& FilePath,
    const float DelaySeconds) {
  check(IsInGameThread());
  const uint64 Key = GetRecordMessageKey(Handedness);
  UWorld* World = GEngine != nullptr
      ? GEngine->GetWorldFromContextObject(WorldContextObject, EGetWorldErrorMode::ReturnNull)
      : nullptr;
  USuperDexPoseSubsystem* Subsystem =
      World != nullptr ? World->GetSubsystem<USuperDexPoseSubsystem>() : nullptr;
  if (Subsystem == nullptr || Subsystem->GetPoseSource(PoseSource) == nullptr) {
    ShowMessage(
        Key,
        FString::Printf(
            TEXT("Not recording: there is no pose source %s here."), *PoseSource.ToString()),
        /*bError=*/true,
        8.f);
    return;
  }
  if (!FMath::IsFinite(DelaySeconds) || DelaySeconds <= 0.f) {
    CapturePose(World, PoseSource, Handedness, FilePath);
    return;
  }

  // Count down the whole seconds left, then capture.
  const auto Countdown = [PoseSource, Handedness, Key](const int32 Seconds) {
    ShowMessage(
        Key,
        FString::Printf(
            TEXT("Recording the %s hand pose of %s in %d..."),
            GetHandName(Handedness),
            *PoseSource.ToString(),
            Seconds),
        /*bError=*/false,
        1.5f);
  };
  const int32 Seconds = FMath::CeilToInt(DelaySeconds);
  Countdown(Seconds);
  const TWeakObjectPtr<UWorld> WeakWorld(World);
  FTimerManager& Timers = World->GetTimerManager();
  for (int32 Left = Seconds - 1; Left >= 1; --Left) {
    FTimerHandle Timer;
    Timers.SetTimer(
        Timer,
        FTimerDelegate::CreateLambda([Countdown, Left]() { Countdown(Left); }),
        DelaySeconds - Left,
        false);
  }
  FTimerHandle Timer;
  Timers.SetTimer(
      Timer,
      FTimerDelegate::CreateLambda([WeakWorld, PoseSource, Handedness, FilePath]() {
        if (WeakWorld.IsValid()) {
          CapturePose(WeakWorld.Get(), PoseSource, Handedness, FilePath);
        }
      }),
      DelaySeconds,
      false);
}

bool USuperDexControllerPoseLibrary::ReadPoseFile(
    const UMochiArticulationBase& Bot,
    const FString& FilePath,
    TArray<double>& OutPositions,
    TArray<FString>& OutMessages) {
  const FString Path = ResolvePoseFilePath(FilePath);
  FString Json;
  if (!FFileHelper::LoadFileToString(Json, *Path)) {
    OutMessages.Add(FString::Printf(TEXT("could not read the pose file %s."), *Path));
    return false;
  }
  TSharedPtr<FJsonObject> Object;
  if (!FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Json), Object) ||
      !Object.IsValid()) {
    OutMessages.Add(FString::Printf(TEXT("%s is not JSON."), *Path));
    return false;
  }
  // The bot (FSuperDexPose::Bot, "bot" in the file) is read as text, so that one that no longer
  // exists does not fail the rest.
  FString BotText;
  Object->TryGetStringField(TEXT("bot"), BotText);
  Object->RemoveField(TEXT("bot"));
  FSuperDexPose Pose;
  if (!FJsonObjectConverter::JsonObjectToUStruct(Object.ToSharedRef(), &Pose, 0, 0)) {
    OutMessages.Add(FString::Printf(TEXT("%s is not a pose (FSuperDexPose)."), *Path));
    return false;
  }
  const int32 NumDofs = Bot.GetNumDofs();
  if (Pose.DofPositions.Num() != NumDofs) {
    OutMessages.Add(
        FString::Printf(
            TEXT("the pose in %s has %d joint positions (bot %s), but the bot %s has %d DOFs."),
            *Path,
            Pose.DofPositions.Num(),
            BotText.IsEmpty() ? TEXT("None") : *BotText,
            *Bot.GetArticulationName(),
            NumDofs));
    return false;
  }
  // A bot asset is the same object path in every session; a transient bot (such as a pose skeleton
  // bot) is not, so it is not compared.
  const FString BotPath = FPackageName::ExportTextPathToObjectPath(BotText);
  if (!BotPath.IsEmpty() && BotPath != TEXT("None") &&
      !BotPath.StartsWith(TEXT("/Engine/Transient")) && BotPath != Bot.GetPathName()) {
    OutMessages.Add(
        FString::Printf(
            TEXT(
                "the pose in %s is on the bot %s, not %s; using its joint positions as the bot's."),
            *Path,
            *BotPath,
            *Bot.GetPathName()));
  }
  OutPositions = MoveTemp(Pose.DofPositions);
  return true;
}
