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

#include "Controllers/Controller_MochiArticulatedPose.h"

#include "Misc/AutomationTest.h"

#if WITH_DEV_AUTOMATION_TESTS

#include "MochiConversions.h"
#include "Skeletons/SuperDexSkeletonBots.h"
#include "SuperDexBot.h"
#include "SuperDexPoseFunctionLibrary.h"
#include "SuperDexPoseTypes.h"

IMPLEMENT_SIMPLE_AUTOMATION_TEST(
    FControllerMochiArticulatedPoseTargetTest,
    "SuperDexTeleop.Controller_MochiArticulatedPose.PoseTarget",
    EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)

bool FControllerMochiArticulatedPoseTargetTest::RunTest(const FString& Parameters) {
  // The geometry of the right OpenXR hand, built as for a spawned bot (without its asset, so a pose
  // on it is on "another bot" with the same joints).
  auto* OpenXR = Cast<USuperDexBot>(GetSkeletonBot_OpenXR(ESuperDexHandedness::Right));
  if (!TestNotNull(TEXT("OpenXR skeleton bot"), OpenXR)) {
    return false;
  }
  const FMochiArticulatedPoseGeometry Geometry =
      FMochiArticulatedPoseGeometry::FromBotPrefab(OpenXR->GetBotPrefab(), /*Scale=*/1.0);
  TestTrue(TEXT("The hand takes joint position targets"), Geometry.bSupportsDofTargets);

  const FTransform VrRootToWorld(FQuat(FVector::UpVector, 0.3), FVector(100.0, 50.0, 20.0));
  const FTransform RootToVrRoot(FQuat(FVector::ForwardVector, 0.2), FVector(10.0, -5.0, 120.0));

  // A pose on a bot with the same joints drives the hand through its joint positions, rooted where
  // the link path roots it.
  TArray<double> Positions;
  for (int32 Dof = 0; Dof < OpenXR->GetNumDofs(); ++Dof) {
    Positions.Add(0.05 * ((Dof % 7) - 3));
  }
  FSuperDexPose Pose;
  Pose.SkeletonRootToVrRoot = RootToVrRoot;
  TestTrue(
      TEXT("Pose on the OpenXR bot"),
      USuperDexPoseFunctionLibrary::ComputeSuperDexPoseFromJointPositions(OpenXR, Positions, Pose));
  superdex::robotics::ControllerMochiArticulatedPose::Target Target;
  TestEqual(
      TEXT("Built"),
      UController_MochiArticulatedPose::BuildPoseTarget(Pose, VrRootToWorld, Geometry, Target),
      EMochiPoseTargetResult::Built);
  TestEqual(
      TEXT("No link transforms"), static_cast<int32>(Target.localToParentTransforms.size()), 0);
  if (TestEqual(
          TEXT("One joint position per DOF"),
          static_cast<int32>(Target.poseDofs.size()),
          Positions.Num())) {
    for (int32 Dof = 0; Dof < Positions.Num(); ++Dof) {
      TestEqual(
          *FString::Printf(TEXT("Joint position %d"), Dof),
          static_cast<double>(Target.poseDofs[Dof]),
          Positions[Dof],
          1e-6);
    }
  }
  const FTransform DofRoot = FMochiToUnrealConverter{}.TransformToUnreal(Target.worldFromRoot);
  TestTrue(
      TEXT("Root: the skeleton root under the VrRoot"),
      DofRoot.Equals(RootToVrRoot * VrRootToWorld, 1e-3));

  // No pose, no target.
  superdex::robotics::ControllerMochiArticulatedPose::Target Empty;
  TestEqual(
      TEXT("Not on a bot"),
      UController_MochiArticulatedPose::BuildPoseTarget(
          FSuperDexPose(), VrRootToWorld, Geometry, Empty),
      EMochiPoseTargetResult::NotOnBot);
  return true;
}

#endif // WITH_DEV_AUTOMATION_TESTS
