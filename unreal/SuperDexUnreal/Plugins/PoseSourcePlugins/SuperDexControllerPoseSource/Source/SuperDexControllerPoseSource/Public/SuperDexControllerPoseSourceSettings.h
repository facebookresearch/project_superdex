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

#include "CoreMinimal.h"
#include "Engine/DeveloperSettings.h"
#include "HeadMountedDisplayTypes.h"
#include "InputCoreTypes.h"
#include "SuperDexHandTypes.h"

#include "SuperDexControllerPoseSourceSettings.generated.h"

class UMochiArticulationBase;

/**
 * The tracked frame of a controller that places the bot (FSuperDexControllerHandSettings): one of
 * the poses OpenXR reports for a controller.
 */
UENUM(BlueprintType)
enum class ESuperDexControllerRoot : uint8 {
  /** OpenXR's grip pose (/input/grip/pose): the hand holding the controller. */
  GripRoot UMETA(DisplayName = "Grip Root"),
  /** OpenXR's aim pose (/input/aim/pose): the controller's pointing ray. */
  AimRoot UMETA(DisplayName = "Aim Root"),
  /**
   * OpenXR's palm pose (/input/palm_ext/pose, XR_EXT_palm_pose): the palm of the hand holding the
   * controller. The grip pose where the runtime does not report it.
   */
  PalmRoot UMETA(DisplayName = "Palm Root"),
};

/**
 * A pose of the hand's bot: a recorded pose file, or joint positions. In the editor its joint
 * positions are listed by DOF name, one per DOF of the hand's bot.
 */
USTRUCT(BlueprintType)
struct SUPERDEXCONTROLLERPOSESOURCE_API FSuperDexControllerPose {
  GENERATED_BODY()

  /**
   * A recorded pose file (an FSuperDexPose as JSON; see the console command
   * SuperDex.ControllerPoseSource.RecordPose), relative to the project directory or absolute. When
   * set, the pose is the file's, and JointPositions shows its joint positions read-only; clear it
   * to edit them.
   */
  UPROPERTY(
      EditAnywhere,
      BlueprintReadWrite,
      Category = "Pose",
      meta = (FilePathFilter = "json", RelativeToGameDir))
  FFilePath File;

  /**
   * The joint positions of the pose [rad or m], one per DOF of the hand's bot in its DOF order, as
   * FSuperDexPose::DofPositions: File's when it is set, saved with the settings so that the pose
   * holds them where the file is missing, e.g. in a packaged build that does not ship it.
   */
  UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Pose")
  TArray<double> JointPositions;

  /** Whether the pose is a pose file's. */
  bool HasFile() const {
    return !File.FilePath.IsEmpty();
  }

  /**
   * The pose's joint positions for a bot, one per DOF: its file's when it has one that reads; else
   * its own (for a pose with a file, the file's that the settings saved, e.g. in a packaged build
   * that does not ship the file), padded with Fallback's where it has fewer. Logs why a file does
   * not read.
   *
   * @param Bot The bot of the pose's hand.
   * @param Fallback The joint positions of the DOFs the pose lacks (0 past its end).
   * @param What What the log calls the pose.
   * @return The joint positions, one per DOF of Bot.
   */
  TArray<double> ResolveJointPositions(
      const UMochiArticulationBase& Bot,
      TConstArrayView<double> Fallback,
      const FString& What) const;
};

/** One input held for an input pose: a controller axis or key, and the part of its range that holds
 * it. */
USTRUCT(BlueprintType)
struct SUPERDEXCONTROLLERPOSESOURCE_API FSuperDexControllerPoseInput {
  GENERATED_BODY()

  /**
   * The input: a continuous controller axis such as a trigger or grip axis, or one axis of a
   * thumbstick. Any 1D axis or key works, e.g. a keyboard key to try poses without a headset; a key
   * weighs 0 released and 1 pressed. 2D axes are not supported: use one of their 1D axes.
   */
  UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Input")
  FKey Key;

  /**
   * The input values at weight 0 (X) and weight 1 (Y). The weight is linear in between and clamped
   * to [0, 1] outside: (0, 1) is the whole of a trigger or button, (0.1, 1) adds a dead zone, and
   * (0, -1) turns the negative half of a thumbstick axis into a weight.
   */
  UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Input")
  FVector2D InputRange = FVector2D(0.0, 1.0);

  /**
   * The time [s] the input's weight takes to go from 0 to 1 or back, to smooth buttons and inputs
   * that move faster than a hand. 0 follows the input immediately.
   */
  UPROPERTY(
      EditAnywhere,
      BlueprintReadWrite,
      Category = "Input",
      meta = (ClampMin = "0", Units = "s"))
  float BlendTime = 0.f;
};

/**
 * The pose of the bot while a set of inputs is held: the whole pose, e.g. a pinch while the trigger
 * is held, or a four-finger pinch while the trigger and the grip are held together. Author the pose
 * itself (e.g. paste a bot's joint positions in), not a change: the source derives what each pose
 * adds.
 *
 * Holding exactly a pose's inputs fully gives its pose. Its weight is the product of its inputs'
 * weights, and it adds its change from the neutral pose less what the poses of smaller sets of its
 * inputs add, so partial inputs blend between the poses, and inputs held together without a pose of
 * their own add up the poses of the sets they contain.
 */
USTRUCT(BlueprintType)
struct SUPERDEXCONTROLLERPOSESOURCE_API FSuperDexControllerInputPose {
  GENERATED_BODY()

  /** A label for the pose: the title of its entry in the list, and its name in the log. */
  UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Input Pose")
  FName Name;

  /**
   * The inputs held for the pose, at least one. An input is its key and range, so the two halves of
   * a thumbstick axis are two inputs; no two input poses of a hand may hold the same inputs.
   */
  UPROPERTY(
      EditAnywhere,
      BlueprintReadWrite,
      Category = "Input Pose",
      meta = (TitleProperty = "Key"))
  TArray<FSuperDexControllerPoseInput> Inputs;

  /** The pose while the inputs are held. A new pose starts as the neutral pose. */
  UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Input Pose")
  FSuperDexControllerPose Pose;
};

/** The bot a hand of the controller pose source poses. */
UENUM(BlueprintType)
enum class ESuperDexControllerPoseBot : uint8 {
  /** No bot: the hand has no poses. */
  None,
  /**
   * The OpenXR skeleton bot (GetSkeletonBot_OpenXR), the bot OpenXR hand tracking poses are on, so
   * that the poses drive OpenXR proxy hands and retargeters like tracked hands do.
   */
  OpenXRSkeleton,
  /** The OculusXR skeleton bot (GetSkeletonBot_OculusXR, the Nimble hand layout). */
  OculusXRSkeleton,
  /** A bot asset (FSuperDexControllerHandSettings::Bot), e.g. a robot hand. */
  Asset,
};

/**
 * How the controller pose source poses the bot of one hand. While the controller is not tracked,
 * the bot stays where it last placed it (or where
 * USuperDexControllerPoseSource::SetUntrackedBotRoot puts it); see
 * FSuperDexControllerPoseSourceConfig::bPauseWhenTrackingLost.
 */
USTRUCT(BlueprintType)
struct SUPERDEXCONTROLLERPOSESOURCE_API FSuperDexControllerHandSettings {
  GENERATED_BODY()

  /**
   * The bot the hand's poses are on (USuperDexPoseSource::GetBot). Restart PIE after changing it.
   */
  UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Bot")
  ESuperDexControllerPoseBot BotType = ESuperDexControllerPoseBot::OpenXRSkeleton;

  /** The bot asset, when BotType is Asset. Restart PIE after changing it. */
  UPROPERTY(
      EditAnywhere,
      BlueprintReadWrite,
      Category = "Bot",
      meta = (EditCondition = "BotType == ESuperDexControllerPoseBot::Asset", EditConditionHides))
  TSoftObjectPtr<UMochiArticulationBase> Bot;

  /**
   * Where the bot's root is relative to the controller root [cm]: the bot root's pose is this
   * transform times the controller root's tracked pose. Its rotation turns the bot's axes onto the
   * controller's (e.g. a bot that faces +Z, held by a controller that reports +X forward, needs a
   * rotation that takes +Z to +X), and its translation moves the bot relative to the hand holding
   * the controller, e.g. to shorten the moment arm. Its scale is the size of the bot
   * (FSuperDexPose::SkeletonRootToVrRoot); keep it uniform. Read every frame;
   * superdex.ControllerPoseSource.DebugDraw draws both roots.
   */
  UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Placement")
  FTransform BotRootToControllerRoot = FTransform::Identity;

  /**
   * The controller root: which of the poses OpenXR reports for the controller places the bot.
   * Grip Root (the default) is the hand holding the controller.
   */
  UPROPERTY(EditAnywhere, BlueprintReadWrite, AdvancedDisplay, Category = "Placement")
  ESuperDexControllerRoot ControllerRoot = ESuperDexControllerRoot::GripRoot;

  /** The neutral (default) pose, the pose with no input. */
  UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Poses")
  FSuperDexControllerPose NeutralPose;

  /**
   * The poses of held inputs, each the whole pose of the bot while its inputs are held
   * (FSuperDexControllerInputPose): e.g. a pinch for the trigger, a grip pose for the grip, and the
   * pose for both for the trigger and the grip together.
   */
  UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Poses", meta = (TitleProperty = "Name"))
  TArray<FSuperDexControllerInputPose> InputPoses;

  /**
   * The bot of these settings for a hand: a pose skeleton bot, or the bot asset, loaded if bLoad
   * (game thread), or nullptr.
   */
  UMochiArticulationBase* GetBot(ESuperDexHandedness Handedness, bool bLoad) const;

  /** What the log calls the bot of these settings. */
  FString DescribeBot() const;
};

/**
 * One controller pose source: an instance of USuperDexControllerPoseSource, with the bot of each
 * hand, where the controller holds it, and the poses its inputs blend.
 */
USTRUCT(BlueprintType)
struct SUPERDEXCONTROLLERPOSESOURCE_API FSuperDexControllerPoseSourceConfig {
  GENERATED_BODY()

  /**
   * The name of the pose source (FSuperDexPoseSourceId), to pick it in a SuperDexPlayerStart's pose
   * sources or a pose source override. Unique among pose sources.
   */
  UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Pose Source")
  FName Name = TEXT("ControllerPoseSource");

  /**
   * Pause a hand while its controller is not tracked (with an XR system that tracks it): its pose
   * then holds still, ignoring its inputs, and reports no tracking confidence, so that consumers
   * that hold on unconfident poses (e.g. a teleoperated robot) hold. When false (the default), the
   * bot holds its last placement but its inputs keep posing it, and the pose stays confident.
   */
  UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Pose Source")
  bool bPauseWhenTrackingLost = false;

  /** The left hand. */
  UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Pose Source")
  FSuperDexControllerHandSettings LeftHand;

  /** The right hand. */
  UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Pose Source")
  FSuperDexControllerHandSettings RightHand;
};

/**
 * Project settings of the SuperDex controller pose source (USuperDexControllerPoseSource): its
 * pose sources, each with the bot of each hand, where the controller holds it, and the poses its
 * inputs blend.
 */
UCLASS(Config = Game, DefaultConfig, meta = (DisplayName = "SuperDex Controller Pose Source"))
class SUPERDEXCONTROLLERPOSESOURCE_API USuperDexControllerPoseSourceSettings
    : public UDeveloperSettings {
  GENERATED_BODY()

 public:
  /** The settings start with one source, MakeDefaultSource. */
  USuperDexControllerPoseSourceSettings();

  /**
   * The controller pose sources, one instance of USuperDexControllerPoseSource each, e.g. one per
   * bot to switch between. Changes to a source's poses, inputs and placement apply right away, even
   * while playing; sources added, removed or renamed, and their bots, change from the next Play In
   * Editor session (a new or renamed source can be picked in a player start at once).
   */
  UPROPERTY(
      Config,
      EditAnywhere,
      BlueprintReadOnly,
      Category = "Pose Sources",
      meta = (TitleProperty = "Name"))
  TArray<FSuperDexControllerPoseSourceConfig> Sources;

  /**
   * The default source, DefaultControllerOpenXRPoseSource: both hands on the OpenXR skeleton bots,
   * an open hand as the neutral pose, a thumb-index pinch on the Touch trigger, a thumb-middle
   * pinch on the Touch grip, a four-finger pinch with both, and with the trigger, the thumbstick
   * sliding the pinch's contact on the index.
   */
  static FSuperDexControllerPoseSourceConfig MakeDefaultSource();

  /** The source of a pose source name, or nullptr. */
  const FSuperDexControllerPoseSourceConfig* FindSource(FName Name) const;

  /**
   * Fits every pose to its hand's bot: its joint positions become
   * FSuperDexControllerPose::ResolveJointPositions, padded with the bot's default joint positions
   * for the neutral pose and the neutral pose's for input poses. Loads the bots: game thread. Runs
   * when the settings change in the editor and when the poses are reloaded.
   */
  void ConformPoses();

  virtual FName GetCategoryName() const override {
    return TEXT("Plugins");
  }

#if WITH_EDITOR
  /**
   * Gives sources without a name, or with the name of another pose source, a free one, and fits the
   * poses to their bots (ConformPoses), before reporting the change.
   */
  virtual void PostEditChangeProperty(FPropertyChangedEvent& Event) override;
#endif
};
