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

#include "Retargeters/ClutchSkeletonRootToVrRootRetargeter.h"

#include "Engine/SkeletalMesh.h"
#include "GameFramework/Actor.h"
#include "SuperDexPoseUtils.h"
#include "SuperDexTeleopModule.h"
#include "TimerManager.h"

namespace {

void CollectUnreadyClutchConsumers(
    const AActor& Owner,
    const USuperDexPoseableComponent& Clutch,
    TArray<FString>& OutReasons) {
  TInlineComponentArray<USuperDexPoseableComponent*> Poseables;
  Owner.GetComponents(Poseables);

  // Resolve each source once. Attachment alone does not imply a dependency: an explicit pose
  // source can connect components across branches or bypass an attachment parent.
  using FPoseablePtr = const USuperDexPoseableComponent*;
  TMap<FPoseablePtr, TArray<FPoseablePtr, TInlineAllocator<2>>> ConsumersBySource;
  ConsumersBySource.Reserve(Poseables.Num());
  for (const auto* Consumer : Poseables) {
    if (!IsValid(Consumer)) {
      continue;
    }
    const FSuperDexPoseSourcePtrTypePair Input = Consumer->GetSourcePoseable();
    if (Input.Type == ESuperDexPoseSourceType::SuperDexPoseableComponent && Input.Source) {
      ConsumersBySource.FindOrAdd(static_cast<FPoseablePtr>(Input.Source)).Add(Consumer);
    }
  }

  // Check only the clutch's downstream consumers. Mark the clutch as visited so an authored
  // cycle can't bring the walk back to its starting point.
  TSet<FPoseablePtr> Visited;
  Visited.Reserve(Poseables.Num());
  Visited.Add(&Clutch);
  TArray<FPoseablePtr, TInlineAllocator<8>> Pending;
  Pending.Add(&Clutch);
  for (int32 Index = 0; Index < Pending.Num(); ++Index) {
    if (const auto* Consumers = ConsumersBySource.Find(Pending[Index])) {
      for (const auto* Consumer : *Consumers) {
        bool bAlreadyVisited = false;
        Visited.Add(Consumer, &bAlreadyVisited);
        if (!bAlreadyVisited) {
          Consumer->CheckForUnavailablePose(OutReasons);
          Pending.Add(Consumer);
        }
      }
    }
  }
}

} // namespace

// #pragma optimize("", off)

void UClutchSkeletonRootToVrRootRetargeter::BeginPlay() {
  Super::BeginPlay();

  if (bInitializeClutchFromEndEffectorOfPoseable) {
    AttemptToInitialize_RecursiveOnTick();
  }
}

void UClutchSkeletonRootToVrRootRetargeter::AttemptToInitialize_RecursiveOnTick() {
  // A retry already queued when an explicit initialization succeeds would re-initialize, which
  // clears the enable that initialization was followed by.
  if (bClutchInitialized) {
    return;
  }
  InitializeClutchBasedOnLeafBone(InitializeClutchFromPosableWithName, true);
  if (!bClutchInitialized) {
    if (bInitializeClutchFromEndEffectorOfPoseable) {
      GetWorld()->GetTimerManager().SetTimerForNextTick(
          FTimerDelegate::CreateWeakLambda(
              this, [this]() { AttemptToInitialize_RecursiveOnTick(); }));
    }
  }
}

bool UClutchSkeletonRootToVrRootRetargeter::SetClutchEnabled(bool bNewClutchEnabled) {
  bool bChanged = false;
  bool bNowEnabled = false;
  bool bClutchInRequested = false;
  {
    FWriteScopeLock Lock(ClutchLock);
    bClutchInRequested = bNewClutchEnabled && !bClutchEnabled;
    // only allowed to do things if initialized
    if (bClutchInitialized) {
      if (bClutchEnabled != bNewClutchEnabled) {
        if (bNewClutchEnabled == true) {
          // if the clutch just went from disabled to enabled then flag that we should collect a new
          // relative transform
          bUpdateClutchRelativeTransform = true;
        }
        bClutchEnabled = bNewClutchEnabled;
        bChanged = true;
      }
    }
    bNowEnabled = bClutchEnabled;
  }
  // Inspect already available state only. Evaluating the pose graph here could also write targets.
  if (bClutchInRequested && IsInGameThread() && IsValid(GetOwner()) && GetWorld() != nullptr) {
    TArray<FString> Reasons;
    if (!bNowEnabled) {
      Reasons.Add(FString::Printf(TEXT("%s: clutch origin not initialized"), *GetName()));
    }
    CollectUnreadyClutchConsumers(*GetOwner(), *this, Reasons);
    if (!Reasons.IsEmpty()) {
      UE_LOG(
          LogSuperDexTeleop,
          Display,
          TEXT("[%s] Clutch-in requested; not ready: %s."),
          *GetNameSafe(GetOwner()),
          *FString::Join(Reasons, TEXT("; ")));
    }
  }
  // Listeners may read or change the clutch, so they run without ClutchLock.
  if (bChanged) {
    OnClutchStateChanged.Broadcast(this, bNowEnabled);
  }
  return bNowEnabled;
}

FTransform LerpTransform(const FTransform& A, const FTransform& B, float Alpha) {
  return FTransform(
      FMath::Lerp(A.GetRotation(), B.GetRotation(), Alpha),
      FMath::Lerp(A.GetTranslation(), B.GetTranslation(), Alpha),
      FMath::Lerp(A.GetScale3D(), B.GetScale3D(), Alpha));
}

void UClutchSkeletonRootToVrRootRetargeter::StartJointBlend(double Now, double Duration) {
  JointBlendFromBot = LastEnabledSourcePose.Bot;
  JointBlendFromDofPositions = LastEnabledSourcePose.DofPositions;
  JointBlendStartTime = Now;
  JointBlendDuration = Duration;
}

void UClutchSkeletonRootToVrRootRetargeter::BlendJointPositions(double Now, FSuperDexPose& Pose)
    const {
  if (JointBlendDuration <= 0.001 || Pose.Bot != JointBlendFromBot ||
      Pose.DofPositions.Num() != JointBlendFromDofPositions.Num()) {
    return;
  }
  const double Alpha = FMath::Clamp((Now - JointBlendStartTime) / JointBlendDuration, 0.0, 1.0);
  for (int32 Dof = 0; Dof < Pose.DofPositions.Num(); ++Dof) {
    Pose.DofPositions[Dof] =
        FMath::Lerp(JointBlendFromDofPositions[Dof], Pose.DofPositions[Dof], Alpha);
  }
}

bool UClutchSkeletonRootToVrRootRetargeter::GetTransformedPose_Implementation(
    FSuperDexPose const& SourcePose,
    bool bSourceIsValid,
    FSuperDexPose& TransformedPose) {
  if (bSourceIsValid == false) {
    return false;
  }

  // Listeners may read or change the clutch, so its state changes are broadcast after ClutchLock is
  // released.
  TOptional<bool> NewClutchState;
  TArray<bool, TInlineAllocator<2>> PauseChanges;
  {
    FWriteScopeLock Lock(ClutchLock);
    if (bClutchInitialized == false) {
      return false;
    }

    if (bLastEnabledSourcePoseInitialized == false) {
      LastEnabledSourcePose = SourcePose;
      bLastEnabledSourcePoseInitialized = true;
    }
    // ClutchRootToSkeletonRoot_location =
    //     ClutchedSkeletonRootToVrRoot * SourcePose.SkeletonRootToVrRoot.Inverse();

    //  A*B
    //	Q(AxB) = Q(B)*Q(A)
    //	S(AxB) = S(A)*S(B)
    //	T(AxB) = Q(B)*S(B)*T(A)*-Q(B) + T(B)
    if (bClutchEnabled) {
      if (bUpdateClutchRelativeTransform) {
        InitialClutchRootToSkeletonRoot_location = FTransform(
            ClutchedSkeletonRootToVrRoot.GetLocation() -
            SourcePose.SkeletonRootToVrRoot.GetLocation());
        InitialClutchVrRootToVrRoot_rotation = FTransform(
            ClutchedSkeletonRootToVrRoot.GetRotation().Inverse() *
            SourcePose.SkeletonRootToVrRoot.GetRotation());

        // Reset our lerp start time
        LastClutchEnableTime = GetWorld()->GetTimeSeconds();
        // The joint positions held while disengaged lerp to the source's over the same time.
        StartJointBlend(LastClutchEnableTime, TimeInSecondsToLerpToAbsolute);

        // lower the flag now that we have updated the clutch position
        bUpdateClutchRelativeTransform = false;
      }

      double CurrentClutchTime = GetWorld()->GetTimeSeconds();
      double DeltaTime = CurrentClutchTime - LastClutchEnableTime;
      double LerpFraction = 1.0;
      if ((DeltaTime < TimeInSecondsToLerpToAbsolute) && (TimeInSecondsToLerpToAbsolute > 0.001)) {
        LerpFraction = FMath::Clamp(DeltaTime / TimeInSecondsToLerpToAbsolute, 0.0, 1.0);
      }
      FTransform ClutchRootToSkeletonRoot_location = InitialClutchRootToSkeletonRoot_location;
      FTransform ClutchVrRootToVrRoot_rotation = InitialClutchVrRootToVrRoot_rotation;
      // Identity out the transforms that are meant to be absolute
      switch (ClutchType) {
        case ESuperDexClutchType::RelativeTranslationAbsoluteRotation:
          ClutchVrRootToVrRoot_rotation = LerpTransform(
              InitialClutchVrRootToVrRoot_rotation, FTransform::Identity, LerpFraction);
          break;

        case ESuperDexClutchType::RelativeTranslationRelativeRotation:
          break;

        case ESuperDexClutchType::AbsoluteTranslationRelativeRotation:
          ClutchRootToSkeletonRoot_location = LerpTransform(
              InitialClutchRootToSkeletonRoot_location, FTransform::Identity, LerpFraction);
          break;

        case ESuperDexClutchType::AbsoluteTranslationAbsoluteRotation:
          ClutchRootToSkeletonRoot_location = LerpTransform(
              InitialClutchRootToSkeletonRoot_location, FTransform::Identity, LerpFraction);
          ClutchVrRootToVrRoot_rotation = LerpTransform(
              InitialClutchVrRootToVrRoot_rotation, FTransform::Identity, LerpFraction);
          break;
      }

      static_assert(static_cast<int>(ESuperDexClutchType::Count) == 4);
      // compute the general transform, if we expand ESuperDexClutchType we may want to add a switch
      // here too
      FTransform ClutchRootToVrRoot = FTransform(
          SourcePose.SkeletonRootToVrRoot.GetRotation() *
              ClutchVrRootToVrRoot_rotation.GetRotation().Inverse(),
          SourcePose.SkeletonRootToVrRoot.GetLocation() +
              ClutchRootToSkeletonRoot_location.GetLocation(),
          SourcePose.SkeletonRootToVrRoot.GetScale3D());

      // Check our safety checks to disengage the clutch prior to setting it.
      bool bNewClutchEnabled = bClutchEnabled;
      FVector DeltaPos =
          ClutchRootToVrRoot.GetLocation() - ClutchedSkeletonRootToVrRoot.GetLocation();
      bNewClutchEnabled &= (DeltaPos.Length() <= DisengageClutchIfDeltaDistanceOverAmount_cm);
      bNewClutchEnabled &=
          (SourcePose.TrackingConfidence >= DisengageClutchIfSourceConfidenceBelowAmount);
      bNewClutchEnabled &=
          (SourcePose.bIsTrackingConfident || !bDisengageClutchIfSourceIsNotConfident);

      // check if the clutch changed state due to safety checks
      if (bNewClutchEnabled != bClutchEnabled) {
        if (bPauseClutchInsteadOfAutoDisengaging == false) {
          bClutchEnabled = bNewClutchEnabled;
          NewClutchState = bClutchEnabled;
        } else {
          bClutchWasPaused = true;
          PauseChanges.Add(bClutchWasPaused);
        }
      }

      // only update clutch transform if we have not hit our safety checks
      if (bNewClutchEnabled) {
        // If the clutch was paused and is now enabled, we need to capture the relative position
        // between the clutch transforms so we can lerp instead of teleport
        if (bClutchWasPaused) {
          UnpausedClutchedSkeletonRootToClutchRoot =
              ClutchedSkeletonRootToVrRoot * ClutchRootToVrRoot.Inverse();
          LastClutchUnpauseTime = GetWorld()->GetTimeSeconds();
          // The joint positions held while paused lerp to the source's over the same time.
          StartJointBlend(LastClutchUnpauseTime, TimeInSecondsToLerpOnUnpause);
          bClutchWasPaused = false;
          PauseChanges.Add(bClutchWasPaused);
        }

        // Hold what is output, so that disengaging or pausing mid-blend does not jump.
        LastEnabledSourcePose = SourcePose;
        BlendJointPositions(GetWorld()->GetTimeSeconds(), LastEnabledSourcePose);

        double CurrentUnpauseTime = GetWorld()->GetTimeSeconds();
        double UnpauseDeltaTime = CurrentUnpauseTime - LastClutchUnpauseTime;
        double UnpauseLerpFraction = 1.0;
        if ((UnpauseDeltaTime < TimeInSecondsToLerpOnUnpause) &&
            (TimeInSecondsToLerpOnUnpause > 0.001)) {
          UnpauseLerpFraction =
              FMath::Clamp(UnpauseDeltaTime / TimeInSecondsToLerpOnUnpause, 0.0, 1.0);
        }

        // Set the clutch transform to ClutchRootToVrRoot plus any residual from unpausing
        ClutchedSkeletonRootToVrRoot = LerpTransform(
                                           UnpausedClutchedSkeletonRootToClutchRoot,
                                           FTransform::Identity,
                                           UnpauseLerpFraction) *
            ClutchRootToVrRoot;
      }
    }
    TransformedPose = LastEnabledSourcePose;
    TransformedPose.Tags.Add(TEXT("ClutchedPose"));
    // The held or blended joint positions, on the source's bot
    TransformedPose.SkeletonRootToVrRoot = ClutchedSkeletonRootToVrRoot;
  }
  if (NewClutchState.IsSet()) {
    OnClutchStateChanged.Broadcast(this, NewClutchState.GetValue());
  }
  for (const bool bIsNowPaused : PauseChanges) {
    OnClutchPauseUpause.Broadcast(this, bIsNowPaused);
  }
  // Since the SourcePose is guaranteed to be valid the transformed pose will also be valid
  return true;
}

bool UClutchSkeletonRootToVrRootRetargeter::InitializeClutchBasedOnLeafBone(
    FString const& PosableWithName,
    bool bUpdateClutchToLeafBoneTransform) {
  return InitializeClutchBasedOnLeafBoneInternal(
      PosableWithName, bUpdateClutchToLeafBoneTransform, /*bRequireCachedPose=*/true);
}

bool UClutchSkeletonRootToVrRootRetargeter::InitializeClutchFromCurrentPoseableLeafBone(
    FString const& PosableWithName,
    bool bUpdateClutchToLeafBoneTransform) {
  return InitializeClutchBasedOnLeafBoneInternal(
      PosableWithName, bUpdateClutchToLeafBoneTransform, /*bRequireCachedPose=*/false);
}

bool UClutchSkeletonRootToVrRootRetargeter::InitializeClutchBasedOnLeafBoneInternal(
    FString const& PosableWithName,
    bool bUpdateClutchToLeafBoneTransform,
    bool bRequireCachedPose) {
  bool bWasEnabled = false;
  {
    FWriteScopeLock Lock(ClutchLock);
    bWasEnabled = bClutchEnabled;
    bClutchInitialized = false;
    bClutchEnabled = false;
  }
  if (bWasEnabled) {
    OnClutchStateChanged.Broadcast(this, false);
  }

  if (PosableWithName.IsEmpty()) {
    UE_LOG(
        LogSuperDexTeleop,
        Error,
        TEXT(
            "ClutchPoseTransformer [%s] was passed an empty string for leaf initialization. Stopping intialization."),
        *GetName());
    bInitializeClutchFromEndEffectorOfPoseable = false;
    return false;
  }
  USuperDexPoseableComponent* RobotArmPosablePtr =
      FindComponentByName<USuperDexPoseableComponent>(GetOwner(), PosableWithName);
  if (RobotArmPosablePtr == nullptr) {
    // Stop trying to initialize if the component literally does not exist
    // Going to assume that we are not dynamically constructing our robots during runtime
    UE_LOG(
        LogSuperDexTeleop,
        Error,
        TEXT(
            "ClutchPoseTransformer [%s] could not find component with name [%s] to initialize from. Stopping intialization."),
        *GetName(),
        *PosableWithName);
    bInitializeClutchFromEndEffectorOfPoseable = false;
    return false;
  }
  // TODO: need to make sure we have a valid pose. The cache is not a guaranteed way of doing that
  FSuperDexPose ArmCachedPose;
  const bool bHasCache = RobotArmPosablePtr->GetCachedPose(ArmCachedPose);
  if (bRequireCachedPose && !bHasCache) {
    return false;
  }

  USkinnedAsset const* const PoseableAsset = RobotArmPosablePtr->GetSkinnedAsset();
  if (PoseableAsset == nullptr) {
    UE_LOG(
        LogSuperDexTeleop,
        Error,
        TEXT(
            "ClutchPoseTransformer [%s] identified component with name [%s] as having no skeletal mesh. Stopping intialization."),
        *GetName(),
        *PosableWithName);
    bInitializeClutchFromEndEffectorOfPoseable = false;
    return false;
  }
  FReferenceSkeleton const& Skele = PoseableAsset->GetRefSkeleton();
  int NumBones = Skele.GetNum();
  if (NumBones == 0) {
    UE_LOG(
        LogSuperDexTeleop,
        Error,
        TEXT(
            "ClutchPoseTransformer [%s] identified component with name [%s] as having 0 bones in its skeleton. Stopping intialization."),
        *GetName(),
        *PosableWithName);
    bInitializeClutchFromEndEffectorOfPoseable = false;
    return false;
  }
  TSet<int> BoneParents;
  for (int BoneIndex = 0; BoneIndex < NumBones; BoneIndex++) {
    BoneParents.Add(Skele.GetParentIndex(BoneIndex));
  }
  TArray<int> LeafBones;
  for (int BoneIndex = 0; BoneIndex < NumBones; BoneIndex++) {
    if (!BoneParents.Contains(BoneIndex)) {
      LeafBones.Add(BoneIndex);
    }
  }
  if ((LeafBones.Num() != 1) && (InitializeClutchRelativeToBoneIndex < 0)) {
    UE_LOG(
        LogSuperDexTeleop,
        Error,
        TEXT(
            "ClutchPoseTransformer [%s] identified component with name [%s] as having more than one [%d] leaf bones. Cannot determine end effector pose. Stopping intialization."),
        *GetName(),
        *PosableWithName,
        LeafBones.Num());
    bInitializeClutchFromEndEffectorOfPoseable = false;
    return false;
  }

  const int EndEffectorBone = (InitializeClutchRelativeToBoneIndex >= 0)
      ? InitializeClutchRelativeToBoneIndex
      : LeafBones[0];
  // The end effector's mesh bone. The clutch reaches the arm through attachments to the arm's mesh
  // (its sockets), so its offset from the end effector is read against the same mesh: that is the
  // authored relative transform whatever pose the mesh shows at the time.
  const FTransform EndEffectorBoneToWorld = RobotArmPosablePtr->GetBoneTransform(EndEffectorBone);
  // Where the arm's joint positions put the end effector: the link at the arm's cached joint
  // positions, or its mesh bone without a cached pose on a bot with that link.
  FTransform EndEffectorToWorld;
  if (!RobotArmPosablePtr->GetCachedPoseLinkTransform(
          Skele.GetBoneName(EndEffectorBone), EndEffectorToWorld)) {
    EndEffectorToWorld = EndEffectorBoneToWorld;
  }
  FTransform VrRootToWorld = GetOwner()->GetActorTransform();
  if (bUpdateClutchToLeafBoneTransform &&
      !bOverrideInitializeClutchSkeletonRootToPoseableEndEffector) {
    FTransform ClutchToWorld = GetComponentTransform();
    InitializeClutchSkeletonRootToPoseableEndEffector =
        ClutchToWorld * EndEffectorBoneToWorld.Inverse();
  }
  FTransform ClutchToRoot = InitializeClutchSkeletonRootToPoseableEndEffector * EndEffectorToWorld *
      VrRootToWorld.Inverse();
  SetClutchedSkeletonRootToVrRoot(ClutchToRoot);
  UE_LOG(
      LogSuperDexTeleop,
      Log,
      TEXT(
          "ClutchPoseTransformer [%s] succeeded in initialization from leaf bone [%s][%d] and UpdateClutchToLeafBoneTransform[%d]."),
      *GetName(),
      *PosableWithName,
      EndEffectorBone,
      bUpdateClutchToLeafBoneTransform);
  return true;
}
