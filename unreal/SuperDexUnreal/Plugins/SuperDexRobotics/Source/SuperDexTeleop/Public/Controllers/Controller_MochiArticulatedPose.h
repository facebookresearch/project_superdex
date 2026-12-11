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

#pragma once

#include "SuperDexBotController.h"

#include "HAL/CriticalSection.h"

#include <superdex_robotics/controllers/controller_mochi_articulated_pose.h>
#include <superdex_robotics/core/context.h>

#include <atomic>

#include "Controller_MochiArticulatedPose.generated.h"

class UMochiArticulationBase;
class USuperDexPoseableComponent;
struct FSuperDexPose;

/**
 * A bot's joints and link geometry, as a pose target is built against it (see
 * UController_MochiArticulatedPose::BuildPoseTarget).
 *
 * Joints: the joint names and the DOFs a pose of the bot holds, so that a pose on any bot with the
 * same joints (the bot itself, or another bot of its skeleton) drives it through its joint
 * positions.
 *
 * Links, for poses on bots with other joints: per link, in nominal bot units, the joint's offset in
 * its parent link (parentLinkFromJoint), and the link origin's offset from the joint expressed in
 * the link frame. A link's translation in its parent is then Scale * (JointOffset + R * LinkOffset)
 * for its local rotation R.
 */
struct SUPERDEXTELEOP_API FMochiArticulatedPoseGeometry {
  /** The name of every joint, in link order (joint i joins link i to its parent). */
  TArray<FName> JointNames;

  /**
   * Per non-root DOF, in the bot's DOF order (FSuperDexPose::DofPositions): whether it is
   * prismatic, so its position scales with the bot.
   */
  TArray<bool> PrismaticDofs;

  /**
   * Whether the native controller takes joint position targets for the bot: its root joint is
   * Free, whose DOFs come from the root transform, or Hard, which has none. Poses hold the DOFs of
   * any other root joint, so those bots keep link transform targets.
   */
  bool bSupportsDofTargets = false;

  /**
   * Whether a pose on PoseBot drives the bot through its joint positions: the bot takes joint
   * position targets, and PoseBot is the bot or has the same joint names and DOF count. Remembers
   * the last bot it checked; call on the game thread.
   */
  bool AcceptsJointPositionsOf(const UMochiArticulationBase* PoseBot) const;

  /**
   * Per link: the joint's offset in its parent link, the link origin's offset from the joint, and
   * the uniform scale applied to both.
   */
  TArray<mochi::Real3> JointOffsets;
  TArray<mochi::Real3> LinkOffsets;
  double Scale = 1.0;

  /** The bot asset of the geometry. Poses on it give the link translations themselves. */
  const UMochiArticulationBase* Bot = nullptr;

  /** Empty offsets and joints when the prefab's link and joint counts disagree. */
  static FMochiArticulatedPoseGeometry FromBotPrefab(
      const superdex::robotics::BotPrefab& Prefab,
      double InScale);

 private:
  /** The last bot AcceptsJointPositionsOf checked, and its answer. */
  mutable const UMochiArticulationBase* CheckedPoseBot = nullptr;
  mutable bool bCheckedPoseBotAccepted = false;
};

/** Result of building a pose target from an FSuperDexPose. */
enum class EMochiPoseTargetResult : uint8 {
  Built,
  /** The pose holds no joint positions of a bot. */
  NotOnBot,
  /** The pose is on another bot with a different link count. */
  LinkCountMismatch,
};

/** Details struct mirroring mochi::PoseTrackingParams */
USTRUCT(BlueprintType)
struct FMochiPoseTrackingParams {
  GENERATED_BODY()

  /** Spring stiffness [N/m or Nm/rad] */
  UPROPERTY(
      EditAnywhere,
      BlueprintReadOnly,
      Category = "SuperDex Robotics|Pose Controller",
      meta = (Tooltip = "Spring stiffness [N/m or Nm/rad]"))
  double Stiffness = mochi::PoseTrackingParams{}.stiffness;

  /** Damping coefficient */
  UPROPERTY(
      EditAnywhere,
      BlueprintReadOnly,
      Category = "SuperDex Robotics|Pose Controller",
      meta = (Tooltip = "Damping coefficient"))
  double Damping = mochi::PoseTrackingParams{}.damping;

  /** Force/torque saturation cap (-1 = no limit) */
  UPROPERTY(
      EditAnywhere,
      BlueprintReadOnly,
      Category = "SuperDex Robotics|Pose Controller",
      meta = (Tooltip = "Force/torque saturation cap (-1 = no limit)"))
  double Saturation = mochi::PoseTrackingParams{}.saturation;
};

/** Details struct mirroring mochi::PoseControllerParams */
USTRUCT(BlueprintType)
struct FMochiPoseControllerParams {
  GENERATED_BODY()

  /** Per-link position tracking (size 1 broadcasts to all links) */
  UPROPERTY(
      EditAnywhere,
      BlueprintReadOnly,
      Category = "SuperDex Robotics|Pose Controller",
      meta = (Tooltip = "Per-link position tracking (size 1 broadcasts to all links)"))
  TArray<FMochiPoseTrackingParams> LinkPosTracking;

  /** Per-link rotation tracking (size 1 broadcasts to all links) */
  UPROPERTY(
      EditAnywhere,
      BlueprintReadOnly,
      Category = "SuperDex Robotics|Pose Controller",
      meta = (Tooltip = "Per-link rotation tracking (size 1 broadcasts to all links)"))
  TArray<FMochiPoseTrackingParams> LinkRotTracking;

  /** Per-joint tracking (size 1 broadcasts to all joints) */
  UPROPERTY(
      EditAnywhere,
      BlueprintReadOnly,
      Category = "SuperDex Robotics|Pose Controller",
      meta = (Tooltip = "Per-joint tracking (size 1 broadcasts to all joints)"))
  TArray<FMochiPoseTrackingParams> JointTracking;
};

/**
 * Bot controller that tracks the pose of a child USuperDexPoseableComponent with a Mochi
 * articulated pose controller.
 */
UCLASS(Blueprintable)
class SUPERDEXTELEOP_API UController_MochiArticulatedPose : public USuperDexBotController {
  GENERATED_BODY()
 public:
  /**
   * Substring used to disambiguate among multiple child USuperDexPoseableComponents.
   * Empty string matches any child. Mirrors the pattern from GetChildSourcePoseable.
   */
  UPROPERTY(
      EditAnywhere,
      BlueprintReadWrite,
      Category = "SuperDex Robotics|Pose Controller|Pose Source")
  FString ChildSourceNameContainsSubstring = "";

  /** Parameters of the Mochi articulated pose controller. */
  UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "SuperDex Robotics|Pose Controller")
  FMochiPoseControllerParams PoseControllerDetailsParams;

  /** Remove existing ArticulatedPoseController on actor if present */
  UPROPERTY(
      EditAnywhere,
      BlueprintReadOnly,
      Category = "SuperDex Robotics|Pose Controller",
      meta = (Tooltip = "Remove existing ArticulatedPoseController on actor if present"))
  bool bRemoveExistingController = true;

  /**
   * When the bot's root link is farther than this from its target [cm], teleport the bot to the
   * target at rest before driving it, e.g. when it spawns away from the tracked hand or tracking
   * jumps. Only confidently tracked targets teleport the bot. 0 never teleports on distance.
   */
  UPROPERTY(
      EditAnywhere,
      BlueprintReadWrite,
      Category = "Pose Controller",
      meta = (ClampMin = "0", Units = "cm"))
  double TeleportDistanceThreshold = 0.0;

  /**
   * Teleports the bot like TeleportDistanceThreshold when the angle between its root link and its
   * target exceeds this [deg], e.g. when it spawns near the tracked hand but turned away from it. 0
   * never teleports on angle.
   */
  UPROPERTY(
      EditAnywhere,
      BlueprintReadWrite,
      Category = "Pose Controller",
      meta = (ClampMin = "0", ClampMax = "180", Units = "deg"))
  double TeleportAngleThreshold = 0.0;

 public:
  UController_MochiArticulatedPose();

  /** Converts the Unreal pose controller parameters to native ones. */
  static superdex::robotics::ControllerMochiArticulatedPose::Params ConvertToMochiPoseParams(
      const FMochiPoseControllerParams& InParams);

  /**
   * Build the target that poses a bot like Pose, rooted at Pose.SkeletonRootToVrRoot under
   * VrRootToWorld (whose scale is ignored).
   *
   * A pose on a bot with the bot's joints (FMochiArticulatedPoseGeometry::AcceptsJointPositionsOf)
   * gives its joint positions (Target::poseDofs; prismatic ones at the geometry's scale): Mochi
   * derives every tracking target from them. Any other pose gives link transforms
   * (Target::localToParentTransforms): the links take their rotations relative to their parents at
   * the pose's joint positions, and their translations from the geometry. Call on the game thread:
   * see TickController.
   */
  static EMochiPoseTargetResult BuildPoseTarget(
      const FSuperDexPose& Pose,
      const FTransform& VrRootToWorld,
      const FMochiArticulatedPoseGeometry& Geometry,
      superdex::robotics::ControllerMochiArticulatedPose::Target& OutTarget);

  /** The first child poseable of Component whose name contains NameContains (empty matches any). */
  static USuperDexPoseableComponent* FindChildSourcePoseable(
      const USuperDexBotComponent* Component,
      const FString& NameContains);

 protected:
  virtual bool Initialize(const USuperDexBotComponent* Component) override;
  virtual void OnBotSpawned(USuperDexBotComponent* Component) override;
  virtual void Shutdown(const USuperDexBotComponent* Component) override;
  virtual bool StepController(
      const USuperDexBotComponent* Component,
      const FMochiArticulationState& State,
      double MochiDeltaTime,
      mochi::Actor* ArticulatedActor,
      mochi::Scene* Scene) override;

  /**
   * Sample the source poseable and build the controller target on the game thread. This must NOT be
   * done in StepController (Mochi simulation thread): the source may be an IK retargeter whose
   * pose cache is produced by a blocking Mochi IK solve (USuperDexRetargeter::GetPose holds
   * CacheLock while USuperDexIKSolverObject::SolveIK waits on the shared Mochi scheduler). Reading
   * that source from the Mochi step callback via GetCachedPose (which also takes CacheLock)
   * deadlocks: the game-thread solve holds the write lock and waits on the scheduler, while the
   * Mochi step waits on the read lock. We break the cycle by only ever touching the source from the
   * game thread here.
   */
  virtual void TickController(const USuperDexBotComponent* Component, double GameDeltaTime)
      override;
  virtual TArray<superdex::robotics::ControllerEntry> ExportControllerEntries(
      const FString& OutputDir) const override;

 public:
  /** The child poseable this controller tracks (see ChildSourceNameContainsSubstring). */
  USuperDexPoseableComponent* FindChildSourcePoseable(const USuperDexBotComponent* Component) const;

 protected:
  /**
   * Caches the spawned bot's link geometry and scale. Poses on another bot (like the OpenXR pose
   * source's skeleton bot) take their link translations from the bot itself, so the target always
   * matches the bot's geometry at its scale. See BuildPoseTarget.
   */
  void CacheBotGeometry(const USuperDexBotComponent* Component);

  /**
   * The world transforms of a link-transform target's links on an articulated actor: its root
   * transform composed down the actor's link tree, as ControllerMochiArticulatedPose::ComputeOutput
   * composes them. Fails if the target does not have one transform per link. Call on the Mochi
   * thread.
   */
  static void ComputeTargetWorldFromLinks(
      const mochi::Actor* ArticulatedActor,
      const superdex::robotics::ControllerMochiArticulatedPose::Target& Target,
      mochi::DynamicArray<mochi::TransformRT>& OutWorldFromLinks,
      mochi::Error& Error);

  /**
   * Teleport an articulated actor to a target at rest (see TeleportArticulatedActor), whichever
   * form the target takes: a joint position target with the root DOFs that place its root link at
   * the target's root (mochi::experimental::GetArticulatedRootDofsFromLinkTransform; a Hard root
   * has none). Call on the Mochi thread.
   */
  static void TeleportToTarget(
      mochi::Actor* ArticulatedActor,
      const superdex::robotics::ControllerMochiArticulatedPose::Target& Target,
      mochi::Error& Error);

 protected:
  /**
   * Written on the game thread (OnBotSpawned/Shutdown) and read on the Mochi simulation thread
   * (StepController), so it is atomic to avoid a data race on the lifecycle gate.
   */
  std::atomic<bool> bIsInitialized = false;
  mochi::ActorHandle RobotActorHandle{};

  superdex::robotics::ControllerHandle PoseControllerHandle{};
  superdex::robotics::ControllerMochiArticulatedPose* PoseController = nullptr;
  superdex::robotics::ControllerMochiArticulatedPose::Params MochiPoseParams;

  USuperDexPoseableComponent* SourcePoseable = nullptr;

  FMochiArticulatedPoseGeometry BotGeometry;
  bool bWarnedLinkCountMismatch = false;

  /**
   * The controller target is sampled on the game thread in TickController() and consumed on the
   * Mochi simulation thread in StepController(), guarded by TargetMutex (so the Mochi thread never
   * touches the source poseable and its CacheLock). bHasCachedTarget gates the first valid sample.
   *
   * Target owns its pose data (its fields are DynamicArrays, not Spans), so the sampled Target is
   * stashed directly and StepController copies it out under the mutex. See TickController() for
   * why sampling must stay on the game thread.
   */
  mutable FCriticalSection TargetMutex;
  superdex::robotics::ControllerMochiArticulatedPose::Target CachedTarget;
  superdex::robotics::ControllerMochiArticulatedPose::Params CachedParams;
  double CachedTeleportDistanceThreshold = 0.0;
  double CachedTeleportAngleThreshold = 0.0;

  /** Whether CachedTarget comes from a confidently tracked pose (or one without tracking). */
  bool bCachedTargetTracked = false;
  bool bHasCachedTarget = false;
};
