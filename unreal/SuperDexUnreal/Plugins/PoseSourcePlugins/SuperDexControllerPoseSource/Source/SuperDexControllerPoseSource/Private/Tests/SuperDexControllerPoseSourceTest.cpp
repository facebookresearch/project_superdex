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
#include "SuperDexControllerPoseBlending.h"
#include "SuperDexControllerPoseLibrary.h"
#include "SuperDexControllerPoseSourceSettings.h"

#include "MochiArticulationBase.h"
#include "Skeletons/SuperDexSkeletonBots.h"
#include "SuperDexPlayerPawnPoseSource.h"
#include "SuperDexPoseFunctionLibrary.h"
#include "SuperDexPoseModule.h"
#include "SuperDexPoseSubsystem.h"

#include "Engine/World.h"
#include "HAL/FileManager.h"
#include "Misc/AutomationTest.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"

#if WITH_DEV_AUTOMATION_TESTS

#define CONTROLLER_POSE_SOURCE_TEST_FLAGS \
  (EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)

IMPLEMENT_SIMPLE_AUTOMATION_TEST(
    FSuperDexControllerPoseBotDofsTest,
    "SuperDex.Robotics.ControllerPoseSource.BotDofs",
    CONTROLLER_POSE_SOURCE_TEST_FLAGS)

bool FSuperDexControllerPoseBotDofsTest::RunTest(const FString& Parameters) {
  const UMochiArticulationBase* Bot = GetSkeletonBot_OpenXR(ESuperDexHandedness::Right);
  if (!TestNotNull(TEXT("OpenXR skeleton bot"), Bot)) {
    return false;
  }
  TArray<FSuperDexBotDof> Dofs;
  if (!TestTrue(TEXT("ComputeBotDofs"), SuperDexControllerPose::ComputeBotDofs(*Bot, Dofs))) {
    return false;
  }
  TestEqual(TEXT("One entry per DOF"), Dofs.Num(), Bot->GetNumDofs());

  // The thumb metacarpal is a spherical joint: three rotational DOFs on its link, named [0] to [2].
  for (int32 JointDof = 0; JointDof < 3; ++JointDof) {
    const FSuperDexBotDof* Dof = Dofs.FindByPredicate([&](const FSuperDexBotDof& Entry) {
      return Entry.Joint == FName(TEXT("joint_02_thumb_metacarpal")) && Entry.JointDof == JointDof;
    });
    if (TestNotNull(TEXT("Thumb metacarpal DOF"), Dof)) {
      TestEqual(TEXT("Thumb metacarpal DOF count"), Dof->JointNumDofs, 3);
      TestFalse(TEXT("Thumb metacarpal is rotational"), Dof->bPrismatic);
      TestEqual(
          TEXT("Thumb metacarpal DOF name"),
          Dof->GetName(),
          FString::Printf(TEXT("joint_02_thumb_metacarpal[%d]"), JointDof));
      TestEqual(TEXT("Thumb metacarpal link"), Dof->Link, FName(TEXT("xr_02_thumb_metacarpal")));
    }
  }

  // DOF names (the editor's labels) are unique.
  TSet<FString> Names;
  for (int32 Dof = 0; Dof < Dofs.Num(); ++Dof) {
    const FString Name = Dofs[Dof].GetName();
    TestFalse(*FString::Printf(TEXT("Unique DOF name %s"), *Name), Names.Contains(Name));
    Names.Add(Name);
  }
  return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(
    FSuperDexControllerPoseInputWeightTest,
    "SuperDex.Robotics.ControllerPoseSource.InputWeight",
    CONTROLLER_POSE_SOURCE_TEST_FLAGS)

bool FSuperDexControllerPoseInputWeightTest::RunTest(const FString& Parameters) {
  using SuperDexControllerPose::ComputeInputWeight;
  const FVector2D Trigger(0.0, 1.0);
  TestEqual(TEXT("Released"), ComputeInputWeight(0.f, Trigger), 0.f);
  TestEqual(TEXT("Partway"), ComputeInputWeight(0.25f, Trigger), 0.25f);
  TestEqual(TEXT("Pressed"), ComputeInputWeight(1.f, Trigger), 1.f);
  TestEqual(TEXT("Clamped below"), ComputeInputWeight(-0.5f, Trigger), 0.f);
  TestEqual(TEXT("Clamped above"), ComputeInputWeight(1.5f, Trigger), 1.f);
  const FVector2D DeadZone(0.2, 1.0);
  TestEqual(TEXT("In the dead zone"), ComputeInputWeight(0.1f, DeadZone), 0.f);
  TestEqual(TEXT("Past the dead zone"), ComputeInputWeight(0.6f, DeadZone), 0.5f);
  const FVector2D NegativeHalf(0.0, -1.0);
  TestEqual(TEXT("Negative half, positive input"), ComputeInputWeight(0.5f, NegativeHalf), 0.f);
  TestEqual(TEXT("Negative half, negative input"), ComputeInputWeight(-0.5f, NegativeHalf), 0.5f);
  TestEqual(TEXT("Not finite"), ComputeInputWeight(NAN, Trigger), 0.f);
  return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(
    FSuperDexControllerPoseDerivedTest,
    "SuperDex.Robotics.ControllerPoseSource.DerivedPoses",
    CONTROLLER_POSE_SOURCE_TEST_FLAGS)

bool FSuperDexControllerPoseDerivedTest::RunTest(const FString& Parameters) {
  using namespace SuperDexControllerPose;
  // Whole poses for a trigger (input 0), a grip (1), both, and the trigger with a stick (2); a pose
  // with the grip's inputs again, and one with none.
  const TArray<double> Neutral = {0.0, 0.0, 0.0};
  const TArray<TArray<double>> Targets = {
      {1.0, 0.0, 0.0},
      {0.0, 2.0, 0.0},
      {1.0, 1.0, 3.0},
      {1.0, 0.0, 0.5},
      {9.0, 9.0, 9.0},
      {9.0, 9.0, 9.0}};
  const TArray<TArray<int32>> InputSets = {{0}, {1}, {1, 0}, {0, 2}, {1}, {}};
  TArray<FSuperDexControllerBlendShape> Shapes;
  TArray<TPair<int32, FString>> Errors;
  DeriveBlendShapes(Neutral, Targets, InputSets, Shapes, Errors);
  if (!TestEqual(TEXT("One shape per pose"), Shapes.Num(), Targets.Num())) {
    return false;
  }
  if (TestEqual(TEXT("Two poses left out"), Errors.Num(), 2)) {
    TestEqual(TEXT("The same inputs as an earlier pose"), Errors[0].Key, 4);
    TestEqual(TEXT("No inputs"), Errors[1].Key, 5);
  }
  TestTrue(
      TEXT("Left out poses add nothing"), Shapes[4].Dofs.IsEmpty() && Shapes[5].Dofs.IsEmpty());

  // Blend for input weights: each pose weighs the product of its inputs'.
  const auto Blend = [&](const float Trigger, const float Grip, const float Stick) {
    const float InputWeights[] = {Trigger, Grip, Stick};
    TArray<float> Weights;
    for (int32 Pose = 0; Pose < InputSets.Num(); ++Pose) {
      float Weight = InputSets[Pose].IsEmpty() ? 0.f : 1.f;
      for (const int32 Input : InputSets[Pose]) {
        Weight *= InputWeights[Input];
      }
      Weights.Add(Weight);
    }
    TArray<double> Positions;
    BlendJointPositions(Neutral, Shapes, Weights, Positions);
    return Positions;
  };
  const auto TestPositions =
      [&](const TCHAR* What, const TArray<double>& Got, const TArray<double>& Want) {
        for (int32 Dof = 0; Dof < Want.Num(); ++Dof) {
          TestEqual(*FString::Printf(TEXT("%s, DOF %d"), What, Dof), Got[Dof], Want[Dof], 1e-9);
        }
      };
  // Holding exactly a pose's inputs gives its pose.
  TestPositions(TEXT("Nothing held"), Blend(0.f, 0.f, 0.f), Neutral);
  TestPositions(TEXT("Trigger"), Blend(1.f, 0.f, 0.f), Targets[0]);
  TestPositions(TEXT("Grip"), Blend(0.f, 1.f, 0.f), Targets[1]);
  TestPositions(TEXT("Trigger and grip"), Blend(1.f, 1.f, 0.f), Targets[2]);
  TestPositions(TEXT("Trigger and stick"), Blend(1.f, 0.f, 1.f), Targets[3]);
  // Inputs without a pose of their own add up the poses of the sets they contain.
  TestPositions(TEXT("Stick alone"), Blend(0.f, 0.f, 1.f), Neutral);
  TestPositions(TEXT("All three"), Blend(1.f, 1.f, 1.f), {1.0, 1.0, 3.5});
  // Half the trigger with the grip is halfway from the grip's pose to both's.
  TestPositions(TEXT("Half trigger and grip"), Blend(0.5f, 1.f, 0.f), {0.5, 1.5, 1.5});
  return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(
    FSuperDexControllerPoseTextTest,
    "SuperDex.Robotics.ControllerPoseSource.PoseText",
    CONTROLLER_POSE_SOURCE_TEST_FLAGS)

bool FSuperDexControllerPoseTextTest::RunTest(const FString& Parameters) {
  using namespace SuperDexControllerPose;
  // A pose copies and pastes as its joint positions alone, as Unreal arrays of numbers do.
  TArray<double> Positions;
  TestTrue(TEXT("An Unreal array"), ParseJointPositions(TEXT("(0.1,-0.2,3)"), Positions));
  TestEqual(TEXT("An Unreal array's values"), Positions, TArray<double>{0.1, -0.2, 3.0});
  TestTrue(TEXT("A JSON array"), ParseJointPositions(TEXT(" [ 1.5e-07, 2 ] "), Positions));
  TestEqual(TEXT("A JSON array's values"), Positions, TArray<double>{1.5e-07, 2.0});
  TestTrue(
      TEXT("A whole pose"),
      ParseJointPositions(
          TEXT("(File=(FilePath=\"Poses/Pinch.json\"),JointPositions=(0.5,0.25))"), Positions));
  TestEqual(TEXT("A whole pose's joint positions"), Positions, TArray<double>{0.5, 0.25});
  for (const TCHAR* Text : {TEXT(""), TEXT("()"), TEXT("abc"), TEXT("(1,,2)"), TEXT("(1,2x)")}) {
    TestFalse(
        *FString::Printf(TEXT("Not joint positions: '%s'"), Text),
        ParseJointPositions(Text, Positions));
  }

  // Formatted joint positions read back exactly, and paste into an Unreal array of doubles such as
  // a bot component's InitialPose; what such an array copies reads as joint positions.
  const TArray<double> Pose = {
      0.22671714425086975, -1.198209624, 0.0, -1.4998968822510506e-07, 2.0};
  const FString Text = FormatJointPositions(Pose);
  TestFalse(*FString::Printf(TEXT("No exponents (%s)"), *Text), Text.Contains(TEXT("e")));
  const auto TestClose = [&](const TCHAR* What, const TArray<double>& Got) {
    if (TestEqual(*FString::Printf(TEXT("%s: count"), What), Got.Num(), Pose.Num())) {
      for (int32 Dof = 0; Dof < Pose.Num(); ++Dof) {
        TestEqual(*FString::Printf(TEXT("%s: %d"), What, Dof), Got[Dof], Pose[Dof], 1e-15);
      }
    }
  };
  TestTrue(TEXT("Formatted"), ParseJointPositions(Text, Positions));
  TestClose(TEXT("Formatted and read back"), Positions);
  const FArrayProperty* Property = FindFProperty<FArrayProperty>(
      FSuperDexControllerPose::StaticStruct(),
      GET_MEMBER_NAME_CHECKED(FSuperDexControllerPose, JointPositions));
  if (TestNotNull(TEXT("JointPositions property"), Property)) {
    TArray<double> Imported;
    TestNotNull(
        TEXT("Pastes into an array of doubles"),
        Property->ImportText_Direct(*Text, &Imported, nullptr, PPF_None));
    TestClose(TEXT("Pasted"), Imported);
    FString Exported;
    Property->ExportText_Direct(Exported, &Pose, nullptr, nullptr, PPF_Copy);
    TestTrue(
        *FString::Printf(TEXT("Reads an array's copy (%s)"), *Exported),
        ParseJointPositions(Exported, Positions) && Positions.Num() == Pose.Num());
  }
  return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(
    FSuperDexControllerPoseFileTest,
    "SuperDex.Robotics.ControllerPoseSource.PoseFile",
    CONTROLLER_POSE_SOURCE_TEST_FLAGS)

bool FSuperDexControllerPoseFileTest::RunTest(const FString& Parameters) {
  UMochiArticulationBase* Bot = GetSkeletonBot_OpenXR(ESuperDexHandedness::Right);
  if (!TestNotNull(TEXT("OpenXR skeleton bot"), Bot)) {
    return false;
  }
  const int32 NumDofs = Bot->GetNumDofs();
  TArray<double> Recorded;
  for (int32 Dof = 0; Dof < NumDofs; ++Dof) {
    Recorded.Add(0.01 * (Dof + 1));
  }
  FSuperDexPose Pose;
  Pose.SourceName = TEXT("OpenXR");
  Pose.Tags = {TEXT("OpenXR"), TEXT("Right")};
  Pose.SkeletonRootToVrRoot = FTransform(FQuat(FVector::UpVector, 0.5), FVector(10.0, 20.0, 30.0));
  Pose.bIsTrackingEnabled = true;
  TestTrue(
      TEXT("Pose on the bot"),
      USuperDexPoseFunctionLibrary::ComputeSuperDexPoseFromJointPositions(Bot, Recorded, Pose));

  const FString Directory = FPaths::ConvertRelativePathToFull(
      FPaths::Combine(FPaths::ProjectSavedDir(), TEXT("Automation"), TEXT("ControllerPoseSource")));
  const FString File = FPaths::Combine(Directory, TEXT("Pose.json"));
  FSuperDexPoseModule* PoseModule = FSuperDexPoseModule::Get();
  if (!TestTrue(
          TEXT("Save"), PoseModule->SaveToJsonFile(FSuperDexPose::StaticStruct(), &Pose, *File))) {
    return false;
  }
  TArray<double> Positions;
  TArray<FString> Messages;
  TestTrue(
      TEXT("Read for the bot"),
      USuperDexControllerPoseLibrary::ReadPoseFile(*Bot, File, Positions, Messages));
  TestEqual(TEXT("Read: joint positions"), Positions, Recorded);
  TestEqual(TEXT("Read: no warnings"), Messages.Num(), 0);

  // A skeleton bot only exists while the editor runs, so a later session can't resolve it: the
  // joint positions still read for a bot with as many DOFs, without a warning.
  FString Json;
  FFileHelper::LoadFileToString(Json, *File);
  const FString BotPath = Bot->GetPathName();
  TestTrue(TEXT("The file names the bot"), Json.Contains(BotPath));
  const FString StaleFile = FPaths::Combine(Directory, TEXT("Stale.json"));
  FFileHelper::SaveStringToFile(
      Json.Replace(*BotPath, TEXT("/Engine/Transient.NoSuchSkeletonBot")), *StaleFile);
  Positions.Reset();
  Messages.Reset();
  TestTrue(
      TEXT("Read stale for the bot"),
      USuperDexControllerPoseLibrary::ReadPoseFile(*Bot, StaleFile, Positions, Messages));
  TestEqual(TEXT("Read stale: joint positions"), Positions, Recorded);
  TestEqual(TEXT("Read stale: no warnings"), Messages.Num(), 0);

  // A pose on a bot asset reads for another bot with as many DOFs with a warning; a bot with other
  // DOFs fails.
  const FString AssetFile = FPaths::Combine(Directory, TEXT("Asset.json"));
  FFileHelper::SaveStringToFile(
      Json.Replace(*BotPath, TEXT("/Game/Bots/SomeHand.SomeHand")), *AssetFile);
  Messages.Reset();
  TestTrue(
      TEXT("Read a bot asset's pose"),
      USuperDexControllerPoseLibrary::ReadPoseFile(*Bot, AssetFile, Positions, Messages));
  TestEqual(TEXT("Read a bot asset's pose: warning"), Messages.Num(), 1);
  UMochiArticulationBase* OculusBot = GetSkeletonBot_OculusXR(ESuperDexHandedness::Right);
  if (OculusBot != nullptr && OculusBot->GetNumDofs() != NumDofs) {
    Messages.Reset();
    Positions = {1.0};
    TestFalse(
        TEXT("Read for a bot with other DOFs"),
        USuperDexControllerPoseLibrary::ReadPoseFile(*OculusBot, File, Positions, Messages));
    TestEqual(TEXT("Other DOFs: positions unchanged"), Positions.Num(), 1);
  }

  // A missing file fails.
  Messages.Reset();
  TestFalse(
      TEXT("Missing file"),
      USuperDexControllerPoseLibrary::ReadPoseFile(
          *Bot, FPaths::Combine(Directory, TEXT("Missing.json")), Positions, Messages));

  IFileManager::Get().DeleteDirectory(*Directory, /*RequireExists=*/false, /*Tree=*/true);
  return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(
    FSuperDexControllerPoseInstancesTest,
    "SuperDex.Robotics.ControllerPoseSource.Instances",
    CONTROLLER_POSE_SOURCE_TEST_FLAGS)

bool FSuperDexControllerPoseInstancesTest::RunTest(const FString& Parameters) {
  USuperDexControllerPoseSourceSettings* Settings =
      GetMutableDefault<USuperDexControllerPoseSourceSettings>();
  const TArray<FSuperDexControllerPoseSourceConfig> SavedSources = Settings->Sources;
  Settings->Sources.Reset();
  for (const TCHAR* Name : {TEXT("A"), TEXT("B")}) {
    Settings->Sources.AddDefaulted_GetRef().Name = Name;
  }

  const auto WorldSettings = UWorld::InitializationValues()
                                 .CreatePhysicsScene(false)
                                 .CreateNavigation(false)
                                 .CreateAISystem(false)
                                 .ShouldSimulatePhysics(false);
  UWorld* World = UWorld::CreateWorld(
      EWorldType::Game, false, NAME_None, nullptr, true, ERHIFeatureLevel::Num, &WorldSettings);
  USuperDexPoseSubsystem* Subsystem = World->GetSubsystem<USuperDexPoseSubsystem>();
  UClass* const Class = USuperDexControllerPoseSource::StaticClass();
  const auto Instances = [&]() {
    TArray<FName> Names;
    for (const FSuperDexPoseSourceId& Id : Subsystem->GetPoseSourceIds()) {
      if (Subsystem->GetPoseSource(Id)->GetClass() == Class) {
        Names.Add(Id.Name);
      }
    }
    Names.Sort(FNameLexicalLess());
    return Names;
  };
  if (TestNotNull(TEXT("Pose subsystem"), Subsystem)) {
    TestEqual(TEXT("One instance per source"), Instances(), TArray<FName>{TEXT("A"), TEXT("B")});
    TestTrue(
        TEXT("The class name names its first instance"),
        Subsystem->GetPoseSource(FSuperDexPoseSourceId(Class)) ==
            Subsystem->GetPoseSource(FSuperDexPoseSourceId(FName(TEXT("A")))));
    TestTrue(
        TEXT("Instances have their own bots"),
        Subsystem->GetBotFromSource(
            FSuperDexPoseSourceId(FName(TEXT("B"))), ESuperDexHandedness::Right) ==
            GetSkeletonBot_OpenXR(ESuperDexHandedness::Right));
  }

  World->DestroyWorld(false);
  Settings->Sources = SavedSources;
  USuperDexControllerPoseSource::ReloadAll();
  return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(
    FSuperDexControllerPoseSharedNameTest,
    "SuperDex.Robotics.ControllerPoseSource.SharedName",
    CONTROLLER_POSE_SOURCE_TEST_FLAGS)

bool FSuperDexControllerPoseSharedNameTest::RunTest(const FString& Parameters) {
  // A controller pose source named after the player pawn pose source, whose class sorts after it.
  UClass* const PawnClass = USuperDexPlayerPawnPoseSource::StaticClass();
  const FSuperDexPoseSourceId Shared(PawnClass);
  USuperDexControllerPoseSourceSettings* Settings =
      GetMutableDefault<USuperDexControllerPoseSourceSettings>();
  const TArray<FSuperDexControllerPoseSourceConfig> SavedSources = Settings->Sources;
  Settings->Sources.Reset();
  Settings->Sources.AddDefaulted_GetRef().Name = Shared.Name;
  AddExpectedError(TEXT("already has that name"), EAutomationExpectedErrorFlags::Contains, 1);

  const auto WorldSettings = UWorld::InitializationValues()
                                 .CreatePhysicsScene(false)
                                 .CreateNavigation(false)
                                 .CreateAISystem(false)
                                 .ShouldSimulatePhysics(false);
  UWorld* World = UWorld::CreateWorld(
      EWorldType::Game, false, NAME_None, nullptr, true, ERHIFeatureLevel::Num, &WorldSettings);
  const USuperDexPoseSubsystem* Subsystem = World->GetSubsystem<USuperDexPoseSubsystem>();
  if (TestNotNull(TEXT("Pose subsystem"), Subsystem)) {
    const USuperDexPoseSource* Source = Subsystem->GetPoseSource(Shared);
    TestTrue(
        TEXT("The class whose name sorts first gets a name two classes ask for"),
        Source != nullptr && Source->GetClass() == USuperDexControllerPoseSource::StaticClass());
  }

  World->DestroyWorld(false);
  Settings->Sources = SavedSources;
  return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(
    FSuperDexControllerPoseConformTest,
    "SuperDex.Robotics.ControllerPoseSource.ConformPoses",
    CONTROLLER_POSE_SOURCE_TEST_FLAGS)

bool FSuperDexControllerPoseConformTest::RunTest(const FString& Parameters) {
  // Every pose holds one joint position per DOF of its hand's bot: a pose file's, or its own,
  // padded with the bot's defaults (neutral pose) or the neutral pose's (input poses).
  UMochiArticulationBase* Bot = GetSkeletonBot_OpenXR(ESuperDexHandedness::Right);
  if (!TestNotNull(TEXT("OpenXR skeleton bot"), Bot)) {
    return false;
  }
  const int32 NumDofs = Bot->GetNumDofs();
  TArray<double> Recorded;
  Recorded.Init(0.25, NumDofs);
  FSuperDexPose Pose;
  USuperDexPoseFunctionLibrary::ComputeSuperDexPoseFromJointPositions(Bot, Recorded, Pose);
  const FString Directory = FPaths::ConvertRelativePathToFull(
      FPaths::Combine(
          FPaths::ProjectSavedDir(), TEXT("Automation"), TEXT("ControllerPoseSourceSettings")));
  const FString File = FPaths::Combine(Directory, TEXT("Pose.json"));
  TestTrue(
      TEXT("Save"),
      FSuperDexPoseModule::Get()->SaveToJsonFile(FSuperDexPose::StaticStruct(), &Pose, *File));

  USuperDexControllerPoseSourceSettings* Settings =
      GetMutableDefault<USuperDexControllerPoseSourceSettings>();
  const TArray<FSuperDexControllerPoseSourceConfig> SavedSources = Settings->Sources;
  Settings->Sources.Reset();
  FSuperDexControllerPoseSourceConfig& Source = Settings->Sources.AddDefaulted_GetRef();
  FSuperDexControllerHandSettings& Hand = Source.RightHand;
  Hand.NeutralPose.JointPositions = {0.5};
  FSuperDexControllerInputPose& New = Hand.InputPoses.AddDefaulted_GetRef();
  FSuperDexControllerInputPose& Recording = Hand.InputPoses.AddDefaulted_GetRef();
  Recording.Pose.File.FilePath = File;
  Recording.Pose.JointPositions = {1.0, 2.0};
  Settings->ConformPoses();

  const TArray<double>& Defaults = Bot->GetDefaultJointPositions();
  if (TestEqual(TEXT("Neutral: one per DOF"), Hand.NeutralPose.JointPositions.Num(), NumDofs)) {
    TestEqual(TEXT("Neutral: its own kept"), Hand.NeutralPose.JointPositions[0], 0.5);
    TestEqual(
        TEXT("Neutral: the bot's defaults added"),
        Hand.NeutralPose.JointPositions[1],
        Defaults.IsValidIndex(1) ? Defaults[1] : 0.0);
  }
  TestEqual(
      TEXT("A new input pose starts as the neutral pose"),
      New.Pose.JointPositions,
      Hand.NeutralPose.JointPositions);
  TestEqual(TEXT("A pose file's joint positions"), Recording.Pose.JointPositions, Recorded);
  TestEqual(
      TEXT("The left hand: the bot's defaults"),
      Source.LeftHand.NeutralPose.JointPositions.Num(),
      NumDofs);

  Settings->Sources = SavedSources;
  IFileManager::Get().DeleteDirectory(*Directory, /*RequireExists=*/false, /*Tree=*/true);
  return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(
    FSuperDexControllerPoseDefaultSourceTest,
    "SuperDex.Robotics.ControllerPoseSource.DefaultSource",
    CONTROLLER_POSE_SOURCE_TEST_FLAGS)

bool FSuperDexControllerPoseDefaultSourceTest::RunTest(const FString& Parameters) {
  // The default source's poses fit the OpenXR skeleton bots and all take part, its pinches touch
  // where they are meant to, and its left hand mirrors its right.
  const FSuperDexControllerPoseSourceConfig Source =
      USuperDexControllerPoseSourceSettings::MakeDefaultSource();
  UMochiArticulationBase* Bots[] = {
      GetSkeletonBot_OpenXR(ESuperDexHandedness::Left),
      GetSkeletonBot_OpenXR(ESuperDexHandedness::Right)};
  if (!TestTrue(TEXT("OpenXR skeleton bots"), Bots[0] != nullptr && Bots[1] != nullptr)) {
    return false;
  }

  // Every pose has one joint position per DOF and usable inputs, and none is left out (e.g. for
  // holding the same inputs as another).
  const FSuperDexControllerHandSettings* Hands[] = {&Source.LeftHand, &Source.RightHand};
  for (int32 Side = 0; Side < 2; ++Side) {
    const FSuperDexControllerHandSettings& Hand = *Hands[Side];
    const int32 NumDofs = Bots[Side]->GetNumDofs();
    TestEqual(TEXT("Neutral pose fits"), Hand.NeutralPose.JointPositions.Num(), NumDofs);
    TArray<TArray<double>> Targets;
    TArray<TArray<int32>> InputSets;
    TArray<TPair<FKey, FVector2D>> Distinct;
    for (const FSuperDexControllerInputPose& InputPose : Hand.InputPoses) {
      const FString Name = InputPose.Name.ToString();
      if (!TestEqual(*(Name + TEXT(" fits")), InputPose.Pose.JointPositions.Num(), NumDofs)) {
        return false;
      }
      Targets.Add(InputPose.Pose.JointPositions);
      TArray<int32>& Set = InputSets.AddDefaulted_GetRef();
      for (const FSuperDexControllerPoseInput& PoseInput : InputPose.Inputs) {
        TestTrue(*(Name + TEXT(": input is a 1D axis")), PoseInput.Key.IsAxis1D());
        int32 Id = Distinct.IndexOfByPredicate([&](const TPair<FKey, FVector2D>& Other) {
          return Other.Key == PoseInput.Key && Other.Value == PoseInput.InputRange;
        });
        if (Id == INDEX_NONE) {
          Id = Distinct.Emplace(PoseInput.Key, PoseInput.InputRange);
        }
        Set.Add(Id);
      }
    }
    TArray<FSuperDexControllerBlendShape> Shapes;
    TArray<TPair<int32, FString>> Errors;
    SuperDexControllerPose::DeriveBlendShapes(
        Hand.NeutralPose.JointPositions, Targets, InputSets, Shapes, Errors);
    TestEqual(TEXT("No pose left out"), Errors.Num(), 0);
  }

  // On the right hand: the grip pinches the thumb against the middle fingertip, and with the
  // trigger the index fingertip joins beside it.
  const auto FindPose = [&](const TCHAR* Name) -> const TArray<double>* {
    const FSuperDexControllerInputPose* InputPose = Source.RightHand.InputPoses.FindByPredicate(
        [&](const FSuperDexControllerInputPose& Pose) { return Pose.Name == FName(Name); });
    return InputPose != nullptr ? &InputPose->Pose.JointPositions : nullptr;
  };
  const auto TipDistance = [&](const TArray<double>& Positions, const TCHAR* A, const TCHAR* B) {
    TArray<FTransform> Links;
    Bots[1]->ComputeLinkToArticulationRootTransforms(Positions, Links);
    const TArray<FName>& LinkNames = Bots[1]->GetLinkNames();
    const int32 IndexA = LinkNames.IndexOfByKey(FName(A));
    const int32 IndexB = LinkNames.IndexOfByKey(FName(B));
    return Links.IsValidIndex(IndexA) && Links.IsValidIndex(IndexB)
        ? FVector::Dist(Links[IndexA].GetLocation(), Links[IndexB].GetLocation())
        : -1.0;
  };
  for (const TCHAR* Name : {TEXT("MiddlePinch"), TEXT("FourFingerPinch")}) {
    if (const TArray<double>* Pose = FindPose(Name); TestNotNull(Name, Pose)) {
      const double Distance = TipDistance(*Pose, TEXT("xr_05_thumb_tip"), TEXT("xr_15_middle_tip"));
      TestTrue(
          *FString::Printf(TEXT("%s: thumb at the middle fingertip (%g cm)"), Name, Distance),
          Distance >= 0.0 && Distance < 3.0);
    }
  }
  if (const TArray<double>* FourFinger = FindPose(TEXT("FourFingerPinch"))) {
    const double IndexToMiddle =
        TipDistance(*FourFinger, TEXT("xr_10_index_tip"), TEXT("xr_15_middle_tip"));
    TestTrue(
        *FString::Printf(TEXT("Index fingertip beside the middle one (%g cm)"), IndexToMiddle),
        IndexToMiddle > 1.4 && IndexToMiddle < 2.2);
  }

  // Mirror: the left bot's links at the left joint positions are the right bot's mirrored across X.
  const auto LinkLocations = [](const UMochiArticulationBase& Bot,
                                const TArray<double>& Positions) {
    TArray<FTransform> Links;
    Bot.ComputeLinkToArticulationRootTransforms(Positions, Links);
    TArray<FVector> Locations;
    for (const FTransform& Link : Links) {
      Locations.Add(Link.GetLocation());
    }
    return Locations;
  };
  TArray<TPair<const TArray<double>*, const TArray<double>*>> Poses = {
      {&Source.LeftHand.NeutralPose.JointPositions, &Source.RightHand.NeutralPose.JointPositions}};
  for (int32 Pose = 0;
       Pose < FMath::Min(Source.LeftHand.InputPoses.Num(), Source.RightHand.InputPoses.Num());
       ++Pose) {
    Poses.Emplace(
        &Source.LeftHand.InputPoses[Pose].Pose.JointPositions,
        &Source.RightHand.InputPoses[Pose].Pose.JointPositions);
  }
  for (const auto& PosePair : Poses) {
    const TArray<double>* const Pair[2] = {PosePair.Key, PosePair.Value};
    const TArray<FVector> LeftLinks = LinkLocations(*Bots[0], *Pair[0]);
    const TArray<FVector> RightLinks = LinkLocations(*Bots[1], *Pair[1]);
    if (TestEqual(TEXT("Same links"), LeftLinks.Num(), RightLinks.Num())) {
      double Error = 0.0;
      for (int32 Link = 0; Link < LeftLinks.Num(); ++Link) {
        Error = FMath::Max(
            Error, FVector::Dist(LeftLinks[Link], RightLinks[Link] * FVector(-1.0, 1.0, 1.0)));
      }
      TestTrue(*FString::Printf(TEXT("Mirrored (error %g cm)"), Error), Error < 1e-3);
    }
  }
  return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(
    FSuperDexControllerPoseMissingFileTest,
    "SuperDex.Robotics.ControllerPoseSource.MissingPoseFile",
    CONTROLLER_POSE_SOURCE_TEST_FLAGS)

bool FSuperDexControllerPoseMissingFileTest::RunTest(const FString& Parameters) {
  // A pose whose file is missing (e.g. a packaged build that does not ship it) holds the joint
  // positions the settings saved from it.
  UMochiArticulationBase* Bot = GetSkeletonBot_OpenXR(ESuperDexHandedness::Right);
  if (!TestNotNull(TEXT("OpenXR skeleton bot"), Bot)) {
    return false;
  }
  USuperDexControllerPoseSourceSettings* Settings =
      GetMutableDefault<USuperDexControllerPoseSourceSettings>();
  const TArray<FSuperDexControllerPoseSourceConfig> SavedSources = Settings->Sources;
  Settings->Sources.Reset();
  FSuperDexControllerPoseSourceConfig& Config = Settings->Sources.AddDefaulted_GetRef();
  Config.Name = TEXT("MissingPoseFileTest");
  TArray<double> Saved;
  Saved.Init(0.125, Bot->GetNumDofs());
  Config.RightHand.NeutralPose.File.FilePath = TEXT("Saved/Automation/NoSuchPose.json");
  Config.RightHand.NeutralPose.JointPositions = Saved;
  USuperDexControllerPoseSource::ReloadAll();

  const auto WorldSettings = UWorld::InitializationValues()
                                 .CreatePhysicsScene(false)
                                 .CreateNavigation(false)
                                 .CreateAISystem(false)
                                 .ShouldSimulatePhysics(false);
  UWorld* World = UWorld::CreateWorld(
      EWorldType::Game, false, NAME_None, nullptr, true, ERHIFeatureLevel::Num, &WorldSettings);
  USuperDexPoseSubsystem* Subsystem = World->GetSubsystem<USuperDexPoseSubsystem>();
  auto* Source = Subsystem != nullptr
      ? Cast<USuperDexControllerPoseSource>(
            Subsystem->GetPoseSource(FSuperDexPoseSourceId(FName(TEXT("MissingPoseFileTest")))))
      : nullptr;
  if (TestNotNull(TEXT("The source exists"), Source)) {
    Source->Tick(0.f);
    FSuperDexPose Pose;
    TestTrue(
        TEXT("A pose without an XR system"), Source->GetPose(ESuperDexHandedness::Right, Pose));
    TestEqual(TEXT("The saved joint positions"), Pose.DofPositions, Saved);
  }
  World->DestroyWorld(false);
  Settings->Sources = SavedSources;
  USuperDexControllerPoseSource::ReloadAll();
  return true;
}

#endif // WITH_DEV_AUTOMATION_TESTS
