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

#include "SuperDexRecorder.h"

#include "MochiGameInstanceSubsystem.h"
#include "MochiPhysicsSettings.h"

#include "Engine/Engine.h"
#include "Engine/GameInstance.h"
#include "Engine/World.h"
#include "HAL/FileManager.h"
#include "Misc/AutomationTest.h"
#include "Misc/FileHelper.h"
#include "Misc/Guid.h"
#include "Misc/Paths.h"
#include "Misc/ScopeExit.h"
#include "UObject/UObjectIterator.h"

#if WITH_DEV_AUTOMATION_TESTS

IMPLEMENT_SIMPLE_AUTOMATION_TEST(
    FSuperDexRecorderSceneArchiveFallbackTest,
    "SuperDexRecorder.SceneArchive.FallsBackWhenLiveExportFails",
    EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)

bool FSuperDexRecorderSceneArchiveFallbackTest::RunTest(const FString& Parameters) {
  // A test game instance temporarily changes the process-wide simulation space.
  for (TObjectIterator<UMochiGameInstanceSubsystem> It; It; ++It) {
    if (!It->IsTemplate() && It->GetScene() != nullptr) {
      AddError(TEXT("Run this test in an automation process without a live Mochi game instance"));
      return false;
    }
  }
  const bool bHadOverride = UMochiPhysicsSettings::HasActiveSimulationSpaceOverride();
  const FMochiSpaceDefinition OriginalSpace = UMochiPhysicsSettings::GetActiveSimulationSpace();
  ON_SCOPE_EXIT {
    if (bHadOverride) {
      UMochiPhysicsSettings::SetActiveSimulationSpaceOverride(OriginalSpace);
    } else {
      UMochiPhysicsSettings::ClearActiveSimulationSpaceOverride();
    }
  };

  // A file named "scenes" where the live export writes its folder, so the export fails while the
  // episode itself can still be written.
  const FString Directory = FPaths::ProjectSavedDir() / TEXT("SuperDexRecorderTests") /
      FGuid::NewGuid().ToString(EGuidFormats::Digits);
  const FString SuppliedArchive = Directory / TEXT("supplied.superdex_scene_archive");
  if (!FFileHelper::SaveStringToFile(TEXT("archive"), *SuppliedArchive) ||
      !FFileHelper::SaveStringToFile(TEXT("not a folder"), *(Directory / TEXT("scenes")))) {
    AddError(TEXT("Could not write the test files"));
    return false;
  }
  ON_SCOPE_EXIT {
    IFileManager::Get().DeleteDirectory(*Directory, /*RequireExists=*/false, /*Tree=*/true);
  };

  UGameInstance* const GameInstance = NewObject<UGameInstance>(GEngine);
  GameInstance->AddToRoot();
  GameInstance->InitializeStandalone();
  UWorld* const World = GameInstance->GetWorld();
  ON_SCOPE_EXIT {
    GameInstance->Shutdown();
    if (World != nullptr) {
      GEngine->DestroyWorldContext(World);
      World->DestroyWorld(/*bInformEngineOfWorld=*/false);
    }
    GameInstance->RemoveFromRoot();
  };
  if (!TestNotNull(TEXT("World"), World)) {
    return false;
  }
  // Without it, spawned actors skip PostInitializeComponents, where the recorder registers.
  World->InitializeActorsForPlay(FURL());

  ASuperDexRecorder* const Recorder = World->SpawnActor<ASuperDexRecorder>();
  if (!TestNotNull(TEXT("Recorder"), Recorder)) {
    return false;
  }
  Recorder->OutputDirectory.Path = Directory;
  Recorder->SceneArchive.FilePath = SuppliedArchive;
  Recorder->bExportLiveScene = true;
  Recorder->bRequireSceneArchive = true;

  // Mochi's error, then ExportSuperDexBotScene's.
  AddExpectedError(
      TEXT("Failed to create export directories"),
      EAutomationExpectedErrorFlags::Contains,
      2,
      /*IsRegex=*/false);
  AddExpectedMessage(
      TEXT("couldn't export the live scene"),
      ELogVerbosity::Warning,
      EAutomationExpectedMessageFlags::Contains,
      1,
      /*IsRegex=*/false);
  AddExpectedMessage(
      TEXT("instead: it may not match the live scene."),
      ELogVerbosity::Warning,
      EAutomationExpectedMessageFlags::Contains,
      1,
      /*IsRegex=*/false);

  TestTrue(TEXT("Records with the supplied archive"), Recorder->StartRecording());
  Recorder->AbortRecording(TEXT("Test done."));
  return true;
}

#endif
