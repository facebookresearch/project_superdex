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
#include "SuperDexPlayerStart.h"
#include "SuperDexPoseSubsystem.h"

#include "Engine/Engine.h"
#include "Engine/World.h"
#include "Misc/AutomationTest.h"

#if WITH_DEV_AUTOMATION_TESTS

IMPLEMENT_SIMPLE_AUTOMATION_TEST(
    FSuperDexPlayerControllerMissingPoseSourceTest,
    "SuperDex.Robotics.Pose.PlayerController.MissingPoseSource",
    EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)

bool FSuperDexPlayerControllerMissingPoseSourceTest::RunTest(const FString& Parameters) {
  // A player start that lists a pose source no pose source has the name of, e.g. one renamed since:
  // play reports it and treats it as none, and nothing that asks it for a pose fails.
  UWorld* const World = UWorld::CreateWorld(EWorldType::Game, /*bInformEngineOfWorld=*/false);
  FWorldContext& Context = GEngine->CreateNewWorldContext(EWorldType::Game);
  Context.SetCurrentWorld(World);
  ON_SCOPE_EXIT {
    GEngine->DestroyWorldContext(World);
    World->DestroyWorld(/*bInformEngineOfWorld=*/false);
  };
  World->InitializeActorsForPlay(FURL());
  USuperDexPoseSubsystem* const Subsystem = World->GetSubsystem<USuperDexPoseSubsystem>();
  if (!TestNotNull(TEXT("Pose subsystem"), Subsystem)) {
    return false;
  }
  const TArray<FSuperDexPoseSourceId> Existing = Subsystem->GetPoseSourceIds();
  const FSuperDexPoseSourceId Missing(FName(TEXT("NoSuchPoseSource_MissingPoseSourceTest")));

  ASuperDexPlayerStart* const PlayerStart = World->SpawnActor<ASuperDexPlayerStart>();
  if (!TestNotNull(TEXT("Player start"), PlayerStart)) {
    return false;
  }
  PlayerStart->LeftPoseSources = {Missing};
  PlayerStart->RightPoseSources = {Missing};
  if (!Existing.IsEmpty()) {
    PlayerStart->RightPoseSources.Add(Existing[0]);
  }
  ASuperDexPlayerController* const Controller = World->SpawnActor<ASuperDexPlayerController>();
  if (!TestNotNull(TEXT("Player controller"), Controller)) {
    return false;
  }

  // Play reports the missing name on each hand.
  AddExpectedError(
      TEXT("NoSuchPoseSource_MissingPoseSourceTest' in its"),
      EAutomationExpectedErrorFlags::Contains,
      2,
      /*IsRegex=*/false);
  Controller->DispatchBeginPlay();

  // It acts as none: no pose, and switching away from it and back works.
  TestFalse(
      TEXT("The missing pose source is none"),
      Controller->GetPoseSource(ESuperDexHandedness::Left).IsSet());
  FSuperDexPose Pose;
  TestFalse(TEXT("No pose from it"), Controller->GetPose(ESuperDexHandedness::Left, Pose));
  TestFalse(
      TEXT("Nothing to switch to on the left"),
      Controller->NextPoseSource(ESuperDexHandedness::Left));
  if (!Existing.IsEmpty()) {
    TestTrue(
        TEXT("Switch to the right's next"), Controller->NextPoseSource(ESuperDexHandedness::Right));
    TestEqual(
        TEXT("The existing pose source"),
        Controller->GetPoseSource(ESuperDexHandedness::Right),
        Existing[0]);
    TestTrue(TEXT("And back"), Controller->NextPoseSource(ESuperDexHandedness::Right));
    TestFalse(TEXT("To none again"), Controller->GetPoseSource(ESuperDexHandedness::Right).IsSet());
  }

  // Asking the subsystem for it directly warns once.
  AddExpectedMessage(
      TEXT("No pose source is named 'NoSuchPoseSource_MissingPoseSourceTest'"),
      ELogVerbosity::Warning,
      EAutomationExpectedMessageFlags::Contains,
      1,
      /*IsRegex=*/false);
  TestFalse(
      TEXT("No pose from the subsystem"),
      Subsystem->GetPoseFromSource(Missing, ESuperDexHandedness::Left, Pose));
  TestFalse(
      TEXT("Still none"), Subsystem->GetPoseFromSource(Missing, ESuperDexHandedness::Right, Pose));
  TestNull(TEXT("No bot"), Subsystem->GetBotFromSource(Missing, ESuperDexHandedness::Left));
  return true;
}

#endif // WITH_DEV_AUTOMATION_TESTS
