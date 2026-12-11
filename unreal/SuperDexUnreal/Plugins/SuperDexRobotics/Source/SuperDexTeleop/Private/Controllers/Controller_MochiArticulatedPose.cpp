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

#include "SuperDexTeleopModule.h"

#include "ISuperDexRoboticsModule.h"
#include "MochiArticulationUtil.h"
#include "MochiConversions.h"
#include "MochiPhysicsModule.h"
#include "SuperDexBot.h"
#include "SuperDexBotComponent.h"
#include "SuperDexPoseFunctionLibrary.h"
#include "SuperDexPoseableComponent.h"

#include <mochi_physics/mochi_physics_experimental.h>

namespace {
mochi::DynamicArray<mochi::PoseTrackingParams> ConvertTrackingArray(
    const TArray<FMochiPoseTrackingParams>& In) {
  mochi::DynamicArray<mochi::PoseTrackingParams> Out(In.Num());
  for (int i = 0; i < In.Num(); ++i) {
    Out[i].stiffness = static_cast<mochi::real>(In[i].Stiffness);
    Out[i].damping = static_cast<mochi::real>(In[i].Damping);
    Out[i].saturation = static_cast<mochi::real>(In[i].Saturation);
  }
  return Out;
}
} // namespace

superdex::robotics::ControllerMochiArticulatedPose::Params
UController_MochiArticulatedPose::ConvertToMochiPoseParams(
    const FMochiPoseControllerParams& InParams) {
  superdex::robotics::ControllerMochiArticulatedPose::Params Out;
  Out.poseControllerParams.linkPosTracking = ConvertTrackingArray(InParams.LinkPosTracking);
  Out.poseControllerParams.linkRotTracking = ConvertTrackingArray(InParams.LinkRotTracking);
  Out.poseControllerParams.jointTracking = ConvertTrackingArray(InParams.JointTracking);
  return Out;
}

FMochiArticulatedPoseGeometry FMochiArticulatedPoseGeometry::FromBotPrefab(
    const superdex::robotics::BotPrefab& Prefab,
    double InScale) {
  FMochiArticulatedPoseGeometry Out;
  Out.Scale = InScale;
  const int NumLinks = mochi::isize(Prefab.links);
  if (mochi::isize(Prefab.joints) != NumLinks || NumLinks == 0) {
    return Out;
  }
  Out.JointOffsets.SetNum(NumLinks);
  Out.LinkOffsets.SetNum(NumLinks);
  Out.JointNames.SetNum(NumLinks);
  for (int i = 0; i < NumLinks; ++i) {
    const mochi::TransformRT& JointToLink = Prefab.links[i].parentJointFromLink;
    Out.JointOffsets[i] = Prefab.joints[i].parentLinkFromJoint.GetTranslation();
    Out.LinkOffsets[i] = JointToLink.GetRotation().GetConjugate() * JointToLink.GetTranslation();
    Out.JointNames[i] = FName(UTF8_TO_TCHAR(std::string(Prefab.joints[i].name).c_str()));
  }

  // The DOFs of a pose of the bot (FSuperDexPose::DofPositions): those of every joint but a Free
  // root's, whose DOFs the native controller takes from the root transform. A Hard root has none.
  // Any other root's DOFs are in the pose, which places it through them, not the root transform.
  const mochi::ArticulatedJointType RootType = Prefab.joints[0].type;
  Out.bSupportsDofTargets = RootType == mochi::ArticulatedJointType::Free ||
      RootType == mochi::ArticulatedJointType::Hard;
  for (int i = 1; i < NumLinks; ++i) {
    switch (Prefab.joints[i].type) {
      case mochi::ArticulatedJointType::Revolute:
        Out.PrismaticDofs.Add(false);
        break;
      case mochi::ArticulatedJointType::Prismatic:
        Out.PrismaticDofs.Add(true);
        break;
      case mochi::ArticulatedJointType::Spherical:
        Out.PrismaticDofs.Append({false, false, false});
        break;
      case mochi::ArticulatedJointType::Hard:
        break;
      case mochi::ArticulatedJointType::Free:
      case mochi::ArticulatedJointType::Cycle:
      case mochi::ArticulatedJointType::Count:
        // A non-root Free (or other) joint: no joint position targets.
        Out.bSupportsDofTargets = false;
        break;
    }
  }
  return Out;
}

bool FMochiArticulatedPoseGeometry::AcceptsJointPositionsOf(
    const UMochiArticulationBase* PoseBot) const {
  if (PoseBot == nullptr || !bSupportsDofTargets) {
    return false;
  }
  if (PoseBot != CheckedPoseBot) {
    CheckedPoseBot = PoseBot;
    bCheckedPoseBotAccepted = PoseBot == Bot ||
        (PoseBot->GetNumDofs() == PrismaticDofs.Num() && PoseBot->GetJointNames() == JointNames);
  }
  return bCheckedPoseBotAccepted;
}

UController_MochiArticulatedPose::UController_MochiArticulatedPose() {}

USuperDexPoseableComponent* UController_MochiArticulatedPose::FindChildSourcePoseable(
    const USuperDexBotComponent* Component,
    const FString& NameContains) {
  const TArray<USceneComponent*> AttachedChildren = Component->GetAttachChildren();
  for (USceneComponent* Child : AttachedChildren) {
    USuperDexPoseableComponent* ChildSource = Cast<USuperDexPoseableComponent>(Child);
    if (IsValid(ChildSource)) {
      if (ChildSource->GetName().Contains(NameContains)) {
        return ChildSource;
      }
    }
  }
  return nullptr;
}

USuperDexPoseableComponent* UController_MochiArticulatedPose::FindChildSourcePoseable(
    const USuperDexBotComponent* Component) const {
  return FindChildSourcePoseable(Component, ChildSourceNameContainsSubstring);
}

bool UController_MochiArticulatedPose::Initialize(const USuperDexBotComponent* Component) {
  SourcePoseable = FindChildSourcePoseable(Component);
  if (SourcePoseable == nullptr) {
    UE_LOG(
        LogSuperDexTeleop,
        Error,
        TEXT(
            "[UController_MochiArticulatedPose] No child USuperDexPoseableComponent found matching substring '%s'"),
        *ChildSourceNameContainsSubstring);
    return false;
  }
  return true;
}

EMochiPoseTargetResult UController_MochiArticulatedPose::BuildPoseTarget(
    const FSuperDexPose& Pose,
    const FTransform& VrRootToWorld,
    const FMochiArticulatedPoseGeometry& Geometry,
    superdex::robotics::ControllerMochiArticulatedPose::Target& OutTarget) {
  if (!USuperDexPoseFunctionLibrary::IsSuperDexPoseOnBot(Pose)) {
    return EMochiPoseTargetResult::NotOnBot;
  }

  // Compose world-space root from the skeleton-root-to-vr-root and the source actor's world
  // transform. Strip the actor's own scale (matching
  // USuperDexPoseableComponent::OnTickUpdateComponentActorRelativeTransformFromCache) so the bot is
  // driven from the same VrRoot the mesh uses. The pose's own (hand) scale does not reach the root:
  // the bot's size is fixed at spawn (USuperDexBotComponent::BotScale).
  FUnrealToMochiConverter U2M;
  FTransform UnscaledVrRootToWorld = VrRootToWorld;
  UnscaledVrRootToWorld.SetScale3D(FVector::OneVector);
  const FTransform WorldFromRoot = Pose.SkeletonRootToVrRoot * UnscaledVrRootToWorld;

  // A pose on a bot with the bot's joints drives it through its joint positions, as they are:
  // Mochi derives the link targets from them. Prismatic positions are nominal; the native target
  // takes them at the bot's scale. A pose with the wrong number of joint positions takes the link
  // transforms path, which refuses it.
  if (Geometry.AcceptsJointPositionsOf(Pose.Bot.Get()) &&
      Pose.DofPositions.Num() == Geometry.PrismaticDofs.Num()) {
    const int NumDofs = Pose.DofPositions.Num();
    mochi::DynamicArray<mochi::real> PoseDofs(NumDofs);
    for (int i = 0; i < NumDofs; ++i) {
      const double Scale = Geometry.PrismaticDofs[i] ? Geometry.Scale : 1.0;
      PoseDofs[i] = static_cast<mochi::real>(Pose.DofPositions[i] * Scale);
    }
    OutTarget.localToParentTransforms.clear();
    OutTarget.poseDofs = MoveTemp(PoseDofs);
    OutTarget.worldFromRoot = U2M.TransformToMochi_RT(WorldFromRoot);
    return EMochiPoseTargetResult::Built;
  }

  // Any other pose gives link transforms.
  TArray<FTransform> LinkToParent;
  if (!USuperDexPoseFunctionLibrary::ComputeSuperDexPoseLinkToParentTransforms(
          Pose, LinkToParent) ||
      LinkToParent.IsEmpty()) {
    return EMochiPoseTargetResult::NotOnBot;
  }
  const int NumLinks = LinkToParent.Num();

  // A pose on the bot gives its link translations too (in nominal bot units, scaled to the bot's
  // scale), prismatic joint motion included. A pose on another bot, such as the OpenXR pose
  // source's skeleton bot, gives only rotations: the link translations then come from the bot's
  // own geometry at the scale it was spawned at, so the targets match the bot whatever size the
  // tracked hand is.
  const bool bPoseOnBot = Geometry.Bot != nullptr && Pose.Bot.Get() == Geometry.Bot;
  if (!bPoseOnBot && Geometry.JointOffsets.Num() != NumLinks) {
    return EMochiPoseTargetResult::LinkCountMismatch;
  }

  // Build per-link local-to-parent transforms from the pose's link transforms
  mochi::DynamicArray<mochi::TransformRT> LocalToParentTransforms(NumLinks);
  const mochi::real Scale = static_cast<mochi::real>(Geometry.Scale);
  for (int i = 0; i < NumLinks; ++i) {
    const mochi::TransformRT Link = U2M.TransformToMochi_RT(LinkToParent[i]);
    const mochi::Quaternion Rotation = Link.GetRotation();
    LocalToParentTransforms[i] = bPoseOnBot
        ? mochi::TransformRT(Rotation, Link.GetTranslation() * Scale)
        : mochi::TransformRT(
              Rotation, (Geometry.JointOffsets[i] + Rotation * Geometry.LinkOffsets[i]) * Scale);
  }

  OutTarget.poseDofs.clear();
  OutTarget.localToParentTransforms = MoveTemp(LocalToParentTransforms);
  OutTarget.worldFromRoot = U2M.TransformToMochi_RT(WorldFromRoot);
  return EMochiPoseTargetResult::Built;
}

void UController_MochiArticulatedPose::ComputeTargetWorldFromLinks(
    const mochi::Actor* ArticulatedActor,
    const superdex::robotics::ControllerMochiArticulatedPose::Target& Target,
    mochi::DynamicArray<mochi::TransformRT>& OutWorldFromLinks,
    mochi::Error& Error) {
  const mochi::ArticulatedShapeInfo ShapeInfo = ArticulatedActor->GetArticulatedShapeInfo(Error);
  MOCHI_ERROR_RETURN(Error);
  const int NumLinks = mochi::isize(ShapeInfo.parents);
  MOCHI_ERROR_IF(
      mochi::isize(Target.localToParentTransforms) != NumLinks,
      Error,
      "Target localToParentTransforms size does not match link count");
  MOCHI_ERROR_RETURN(Error);
  OutWorldFromLinks.resize(NumLinks);
  for (int i = 0; i < NumLinks; ++i) {
    const int Parent = ShapeInfo.parents[i];
    OutWorldFromLinks[i] = (Parent < 0 ? Target.worldFromRoot : OutWorldFromLinks[Parent]) *
        Target.localToParentTransforms[i];
  }
}

void UController_MochiArticulatedPose::TeleportToTarget(
    mochi::Actor* ArticulatedActor,
    const superdex::robotics::ControllerMochiArticulatedPose::Target& Target,
    mochi::Error& Error) {
  if (Target.poseDofs.empty()) {
    thread_local mochi::DynamicArray<mochi::TransformRT> worldFromTargets;
    ComputeTargetWorldFromLinks(ArticulatedActor, Target, worldFromTargets, Error);
    MOCHI_ERROR_RETURN(Error);
    TeleportArticulatedActor(ArticulatedActor, worldFromTargets, Error);
    return;
  }
  const int NumDofs = ArticulatedActor->GetNumDofs();
  const int NumRootDofs = NumDofs - mochi::isize(Target.poseDofs);
  thread_local std::vector<mochi::real> Dofs;
  Dofs.resize(NumDofs);
  // A Hard root has no DOFs: its root link stays where the actor's root transform places it.
  if (NumRootDofs > 0) {
    mochi::experimental::GetArticulatedRootDofsFromLinkTransform(
        ArticulatedActor,
        Target.worldFromRoot,
        mochi::Span<mochi::real>(Dofs.data(), NumRootDofs),
        Error);
    MOCHI_ERROR_RETURN(Error);
  }
  std::copy(Target.poseDofs.begin(), Target.poseDofs.end(), Dofs.begin() + NumRootDofs);
  ArticulatedActor->SetArticulatedPoseFromJoints(Dofs, Error);
  MOCHI_ERROR_RETURN(Error);
  thread_local std::vector<mochi::real> ZeroVelocities;
  ZeroVelocities.assign(NumDofs, 0);
  ArticulatedActor->SetArticulatedJointVelocities(ZeroVelocities, Error);
}

void UController_MochiArticulatedPose::CacheBotGeometry(const USuperDexBotComponent* Component) {
  const USuperDexBot* BotAsset = Component->GetBotAsset();
  if (BotAsset == nullptr) {
    BotGeometry = FMochiArticulatedPoseGeometry{};
    BotGeometry.Scale = Component->GetBotScale();
    return;
  }
  BotGeometry = FMochiArticulatedPoseGeometry::FromBotPrefab(
      BotAsset->GetBotPrefab(), Component->GetBotScale());
  BotGeometry.Bot = BotAsset;
}

void UController_MochiArticulatedPose::OnBotSpawned(USuperDexBotComponent* Component) {
  // Initialize() resolves SourcePoseable; if it failed there is nothing to drive, so do not create
  // the underlying Mochi controller (otherwise StepController would run with bIsInitialized == true
  // and a missing source).
  if (SourcePoseable == nullptr) {
    return;
  }

  UMochiArticulatedActorObject* ArticulatedActor = Component->GetMochiArticulatedActor();
  if (ArticulatedActor == nullptr) {
    UE_LOG(
        LogSuperDexTeleop,
        Error,
        TEXT("[UController_MochiArticulatedPose] OnBotSpawned: MochiArticulatedActor is null"));
    return;
  }

  RobotActorHandle = ArticulatedActor->GetArticulatedActorHandle();
  CacheBotGeometry(Component);

  UMochiSceneObject* MochiScene = ArticulatedActor->GetMochiScene();
  if (MochiScene == nullptr) {
    UE_LOG(
        LogSuperDexTeleop,
        Error,
        TEXT("[UController_MochiArticulatedPose] OnBotSpawned: MochiScene is null"));
    return;
  }

  mochi::Error Err;
  MochiScene->QueueOrExecuteCommand([this, &Err](mochi::Scene* Scene) {
    mochi::Actor* Robot = Scene->GetActor(RobotActorHandle);
    superdex::robotics::RoboticsContext* BotsCtx =
        ISuperDexRoboticsModule::Get()->GetRoboticsContext();
    PoseControllerHandle = BotsCtx->CreateController(
        "MOCHI_ARTICULATED_POSE", /*prefab*/ nullptr, Robot, /*name*/ "", Err);
    if (!Err.IsOK()) {
      return;
    }
    PoseController = static_cast<superdex::robotics::ControllerMochiArticulatedPose*>(
        BotsCtx->GetController(PoseControllerHandle));
    if (PoseController) {
      MochiPoseParams = ConvertToMochiPoseParams(PoseControllerDetailsParams);
      PoseController->SetParams(MochiPoseParams, Err);
      if (!Err.IsOK()) {
        return;
      }
      PoseController->Initialize(bRemoveExistingController, Err);
    }
  });
  MochiScene->WaitForQueuedCommands();
  if (!Err.IsOK()) {
    UE_LOG(
        LogSuperDexTeleop,
        Error,
        TEXT("[UController_MochiArticulatedPose] Error during OnBotSpawned: %hs"),
        Err.GetDescription());
  }
  bIsInitialized = Err.IsOK() && PoseController;
}

void UController_MochiArticulatedPose::Shutdown(const USuperDexBotComponent* Component) {
  bIsInitialized = false;

  if (PoseController) {
    // The articulated actor (and its scene) may already be torn down by the time Shutdown runs; the
    // PoseController guard above does not protect against that. If the scene is gone the controller
    // went with it, so just drop our pointer. Otherwise queue the explicit destroy.
    UMochiArticulatedActorObject* ArticulatedActor = Component->GetMochiArticulatedActor();
    UMochiSceneObject* MochiScene =
        (ArticulatedActor != nullptr) ? ArticulatedActor->GetMochiScene() : nullptr;
    if (MochiScene != nullptr) {
      MochiScene->QueueOrExecuteCommand([this](mochi::Scene* Scene) {
        superdex::robotics::RoboticsContext* BotsCtx =
            ISuperDexRoboticsModule::Get()->GetRoboticsContext();
        BotsCtx->DestroyController(PoseControllerHandle);
      });
      MochiScene->WaitForQueuedCommands();
    }
    PoseController = nullptr;
  }

  SourcePoseable = nullptr;
}

void UController_MochiArticulatedPose::TickController(
    const USuperDexBotComponent* Component,
    double GameDeltaTime) {
  if (!bIsInitialized || SourcePoseable == nullptr) {
    return;
  }

  // TODO: The constraints below exist only because an IK retargeter
  // source runs its IK solve synchronously, inline on whatever thread pulls its pose, dispatching
  // to the shared Mochi (Marl) scheduler. That single fact produced three separate
  // deadlocks while wiring this controller up:
  //   1. CacheLock lock-ordering: pulling the source from StepController (Mochi sim thread) via
  //      GetCachedPose took the retargeter's CacheLock (read) while the game-thread solve held it
  //      (write) and waited on the Mochi scheduler -> circular wait.
  //   2. Marl-worker starvation (this site): calling GetPose here (which solves) while the game
  //      thread holds BotControllerMutex blocks the sim-thread Marl worker on that OS mutex, the
  //      solve's tasks never drain, and the sim hangs permanently after a few frames.
  // Once IK retargeters do their solves on their own dedicated thread (or otherwise stop blocking
  // the shared scheduler from arbitrary caller threads), these constraints can be relaxed - e.g. it
  // would then be safe to call GetPose() here for a same-frame, lag-free target.
  //
  // Until then: read the source's most recent cached pose (GetCachedPose) - deliberately NOT
  // GetPose. This function runs under the bot component's BotControllerMutex
  // (USuperDexBotComponent::TickComponent), which the Mochi simulation thread also acquires in
  // OnArticulatedActorControl -> StepController, so we must not block here. GetCachedPose only
  // takes the source's CacheLock briefly and issues no Mochi work. The source's own TickComponent
  // performs the IK solve on the game thread OUTSIDE this mutex, so the cache read here is valid
  // (it may be up to one frame stale depending on component tick order; the PD pose controller
  // absorbs that).
  FSuperDexPose Pose;
  if (!SourcePoseable->GetCachedPose(Pose)) {
    return;
  }

  superdex::robotics::ControllerMochiArticulatedPose::Target Target;
  const EMochiPoseTargetResult Result =
      BuildPoseTarget(Pose, SourcePoseable->GetOwner()->GetActorTransform(), BotGeometry, Target);
  if (Result == EMochiPoseTargetResult::LinkCountMismatch && !bWarnedLinkCountMismatch) {
    bWarnedLinkCountMismatch = true;
    UE_LOG(
        LogSuperDexTeleop,
        Error,
        TEXT(
            "[UController_MochiArticulatedPose] Pose is on bot %s with %d links but the bot has %d links and other joints; not driving the bot."),
        *Pose.Bot->GetName(),
        Pose.Bot->GetLinkNames().Num(),
        BotGeometry.JointOffsets.Num());
  }
  if (Result != EMochiPoseTargetResult::Built) {
    return;
  }

  // Resolve params from the current details-panel values, also on the game thread.
  superdex::robotics::ControllerMochiArticulatedPose::Params Params =
      ConvertToMochiPoseParams(PoseControllerDetailsParams);

  // Stash the sampled Target for the Mochi-thread StepController to consume. Target owns its pose
  // data, so moving into it here is self-contained. TickController and StepController are mutually
  // exclusive via the bot component's BotControllerMutex; we also guard explicitly.
  FScopeLock Lock(&TargetMutex);
  CachedTarget = MoveTemp(Target);
  CachedParams = MoveTemp(Params);
  CachedTeleportDistanceThreshold = TeleportDistanceThreshold;
  CachedTeleportAngleThreshold = TeleportAngleThreshold;
  bCachedTargetTracked = !Pose.bIsTrackingEnabled || Pose.bIsTrackingConfident;
  bHasCachedTarget = true;
}

bool UController_MochiArticulatedPose::StepController(
    const USuperDexBotComponent* Component,
    const FMochiArticulationState& State,
    double MochiDeltaTime,
    mochi::Actor* ArticulatedActor,
    mochi::Scene* Scene) {
  if (!bIsInitialized || PoseController == nullptr) {
    return false;
  }

  // Consume the data sampled on the game thread in TickController(). We must NOT pull from the
  // source poseable here: it may be an IK retargeter that runs a blocking Mochi IK solve under
  // its CacheLock on the game thread, and acquiring that same lock from this Mochi-thread step
  // callback deadlocks the simulation. See TickController() and TargetMutex.
  //
  // Copy the Target out under the lock so TickController cannot overwrite it mid-step. The copy is
  // deep -- Target owns its pose data -- so it stays valid for the ComputeOutput call below.
  superdex::robotics::ControllerMochiArticulatedPose::Target Target;
  superdex::robotics::ControllerMochiArticulatedPose::Params Params;
  double teleportDistanceThreshold = 0.0;
  double teleportAngleThreshold = 0.0;
  {
    FScopeLock Lock(&TargetMutex);
    if (!bHasCachedTarget) {
      return false;
    }
    Target = CachedTarget;
    Params = CachedParams;
    if (bCachedTargetTracked) {
      teleportDistanceThreshold = CachedTeleportDistanceThreshold;
      teleportAngleThreshold = CachedTeleportAngleThreshold;
    }
  }

  mochi::Error Err;
  if (teleportDistanceThreshold > 0.0 || teleportAngleThreshold > 0.0) {
    // The root link's target: the root transform of a joint position target, or the first link of
    // a link transform target.
    mochi::TransformRT RootTargetMochi = Target.worldFromRoot;
    if (Target.poseDofs.empty()) {
      thread_local mochi::DynamicArray<mochi::TransformRT> worldFromTargets;
      ComputeTargetWorldFromLinks(ArticulatedActor, Target, worldFromTargets, Err);
      if (Err.IsOK()) {
        RootTargetMochi = worldFromTargets[0];
      }
    }
    if (Err.IsOK()) {
      const FTransform RootTarget = FMochiToUnrealConverter{}.TransformToUnreal(RootTargetMochi);
      const bool bTooFar = teleportDistanceThreshold > 0.0 &&
          FVector::Dist(State.BaseTransform.GetLocation(), RootTarget.GetLocation()) >
              teleportDistanceThreshold;
      const bool bTooTurned = teleportAngleThreshold > 0.0 &&
          FMath::RadiansToDegrees(State.BaseTransform.GetRotation().AngularDistance(
              RootTarget.GetRotation())) > teleportAngleThreshold;
      if (bTooFar || bTooTurned) {
        TeleportToTarget(ArticulatedActor, Target, Err);
      }
    }
    if (!Err.IsOK()) {
      UE_LOG(
          LogSuperDexTeleop,
          Error,
          TEXT("[UController_MochiArticulatedPose] Teleport failed: %hs"),
          Err.GetDescription());
      return false;
    }
  }

  PoseController->SetParams(Params, Err);
  if (!Err.IsOK()) {
    UE_LOG(
        LogSuperDexTeleop,
        Error,
        TEXT("[UController_MochiArticulatedPose] SetParams failed: %hs"),
        Err.GetDescription());
    return false;
  }

  superdex::robotics::ControllerMochiArticulatedPose::Obsv Obsv;
  PoseController->ComputeOutput(Obsv, Target, Err);
  if (!Err.IsOK()) {
    UE_LOG(
        LogSuperDexTeleop,
        Error,
        TEXT("[UController_MochiArticulatedPose] ComputeOutput failed: %hs"),
        Err.GetDescription());
    return false;
  }

  return true;
}

TArray<superdex::robotics::ControllerEntry>
UController_MochiArticulatedPose::ExportControllerEntries(const FString& OutputDir) const {
  TArray<superdex::robotics::ControllerEntry> Entries;
  mochi::Error Error;
  superdex::robotics::ControllerMochiArticulatedPose::Params Params =
      ConvertToMochiPoseParams(PoseControllerDetailsParams);
  FString ParamsPath = FPaths::Combine(OutputDir, TEXT("pose.superdex_controller"));
  Params.SaveToFile(TCHAR_TO_UTF8(*ParamsPath), Error);
  if (Error.IsOK()) {
    superdex::robotics::ControllerEntry Entry;
    Entry.type = "mochi_articulated_pose";
    Entry.name = "pose";
    Entry.params = TCHAR_TO_ANSI(*ParamsPath);
    Entries.Add(MoveTemp(Entry));
  } else {
    UE_LOG(
        LogSuperDexTeleop,
        Warning,
        TEXT("ExportControllerEntries: Failed to save pose controller params: %hs"),
        Error.ToString().c_str());
  }
  return Entries;
}
