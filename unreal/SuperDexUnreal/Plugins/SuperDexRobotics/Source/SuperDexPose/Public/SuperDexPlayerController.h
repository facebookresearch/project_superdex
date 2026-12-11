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
#include "Delegates/Delegate.h"
#include "GameFramework/PlayerController.h"
#include "SuperDexPoseSource.h"
#include "SuperDexPoseTypes.h"

#include "SuperDexPlayerController.generated.h"

class ASuperDexPlayerPawn;
class ASuperDexPlayerStart;
class USuperDexPoseSource;

DECLARE_DYNAMIC_MULTICAST_DELEGATE(FTriggerAlignment);

/** Delegate for pose source changed events with handedness information. */
DECLARE_DYNAMIC_MULTICAST_DELEGATE_TwoParams(
    FPoseSourceChangedWithHandedness,
    const FSuperDexPoseSourceId&,
    PoseSource,
    ESuperDexHandedness,
    Handedness);

/**
 * Broadcasts a poseable action request independently of whether the pawn handled it.
 *
 * @param Handedness Left or right hand targeted by the request.
 */
DECLARE_DYNAMIC_MULTICAST_DELEGATE_OneParam(
    FPoseableActionRequested,
    ESuperDexHandedness,
    Handedness);

/**
 * Player controller to be used with SuperDexPose.
 *
 * Manages hand pose source selection for the player. Gets pose from the pose subsystem and passes
 * it to its possessed pawn.
 */
UCLASS()
class SUPERDEXPOSE_API ASuperDexPlayerController : public APlayerController {
  GENERATED_BODY()

 public:
  /** Delegate for pose source changed events. */
  UPROPERTY(BlueprintAssignable, Category = "SuperDex Robotics|Player Controller")
  FPoseSourceChangedWithHandedness OnPoseSourceChanged;

  /** Called when the alignment keybind is pressed */
  UPROPERTY(BlueprintAssignable, Category = "SuperDex Robotics|Player Controller")
  FTriggerAlignment OnDoAlginmentKeypress;

  /** Broadcast on each cycle request, independently of the pawn's own poseable list. */
  UPROPERTY(BlueprintAssignable, Category = "SuperDex Robotics|Player Controller")
  FPoseableActionRequested OnExternalPoseableCycleRequested;

  /** Broadcast on each debug toggle request, independently of the pawn's own poseables. */
  UPROPERTY(BlueprintAssignable, Category = "SuperDex Robotics|Player Controller")
  FPoseableActionRequested OnExternalPoseableDebugVizToggleRequested;

  /** SuperDexPlayerPawn possessed by this controller. */
  UPROPERTY(BlueprintReadOnly, Category = "SuperDex Robotics|Player Controller")
  ASuperDexPlayerPawn* PlayerPawn;

 private:
  /** First SuperDexPlayerStart in the level. */
  ASuperDexPlayerStart* PlayerStart = nullptr;

  /** Current index within the SuperDexPlayerStart's left pose sources array. */
  int LeftPoseSourceIndex = 0;

  /** Current index within the SuperDexPlayerStart's right pose sources array. */
  int RightPoseSourceIndex = 0;

  bool bLeftPoseableDebugViz = false;
  bool bRightPoseableDebugViz = false;

 public:
  /**
   * Cycles the pawn's poseable when configured and notifies all external listeners.
   *
   * @param Handedness Left or right hand whose poseable to cycle.
   */
  UFUNCTION(BlueprintCallable, Category = "SuperDex Robotics|Player Controller")
  void NextPoseableActor(ESuperDexHandedness Handedness);

  /**
   * Toggles the pawn's poseable debug visualization and notifies all external listeners.
   *
   * @param Handedness Left or right hand whose debug visualization to toggle.
   */
  UFUNCTION(BlueprintCallable, Category = "SuperDex Robotics|Player Controller")
  void TogglePoseableDebugViz(ESuperDexHandedness Handedness);

  /**
   * Get pose, using currently selected pose source (from the SuperDexPlayerStart's pose
   * sources configuration), for given handeness.
   *
   * @param Handedness The handedness to get pose for.
   * @param OutPose The output pose.
   * @return true if successful, false otherwise.
   */
  UFUNCTION(
      BlueprintCallable,
      Category = "SuperDex Robotics|Player Controller",
      meta = (ReturnDisplayName = "Success"))
  bool GetPose(const ESuperDexHandedness Handedness, FSuperDexPose& OutPose);

  /**
   * Switch to next pose source for given handedness.
   *
   * @param Handedness The handedness to switch pose sources for.
   * @param bPrevious Whether to switch to previous pose source instead of the next one.
   * @return true if successful, false otherwise.
   */
  UFUNCTION(
      BlueprintCallable,
      Category = "SuperDex Robotics|Player Controller",
      meta = (ReturnDisplayName = "Success"))
  bool NextPoseSource(const ESuperDexHandedness Handedness, bool bPrevious = false);

  /** Broadcasts OnDoAlginmentKeypress. */
  UFUNCTION(BlueprintCallable, Category = "SuperDex Robotics|Player Controller")
  void TriggerAlignment();

  /**
   * Get current pose source for given handedness.
   *
   * @param Handedness The handedness to get current pose source for.
   * @return The pose source, unset if unavailable (e.g. due to misconfiguration of the
   * SuperDexPlayerStart).
   */
  UFUNCTION(BlueprintCallable, Category = "SuperDex Robotics|Player Controller")
  FSuperDexPoseSourceId GetPoseSource(const ESuperDexHandedness Handedness) const;

  /**
   * Set pose source for given handedness. The pose source must be in the player start listed pose
   * sources for that handedness for this function to work (by its name, or a class name for the
   * class's first instance).
   *
   * @param Handedness The handedness to set pose sources for.
   * @param PoseSource The pose source to set to.
   * @return true if successful, false otherwise.
   */
  UFUNCTION(
      BlueprintCallable,
      Category = "SuperDex Robotics|Player Controller",
      meta = (ReturnDisplayName = "Success"))
  bool SetPoseSource(const ESuperDexHandedness Handedness, const FSuperDexPoseSourceId& PoseSource);

 protected:
  virtual void BeginPlay() override;
  virtual void OnPossess(APawn* NewPawn) override;
  virtual void OnUnPossess() override;
};
