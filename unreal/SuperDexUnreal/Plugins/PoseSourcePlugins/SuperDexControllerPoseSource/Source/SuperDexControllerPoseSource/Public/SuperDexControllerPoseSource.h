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
#include "InputCoreTypes.h"
#include "SuperDexControllerPoseBlending.h"
#include "SuperDexPoseSource.h"
#include "SuperDexPoseTypes.h"
#include "Tickable.h"

#include "SuperDexControllerPoseSource.generated.h"

struct FSuperDexControllerHandSettings;

/**
 * Pose source driven by VR controllers: each hand's controller places its bot, and the
 * controller's inputs blend whole poses of the bot. Configured under Project Settings > Plugins >
 * SuperDex Controller Pose Source (USuperDexControllerPoseSourceSettings), whose every source is an
 * instance of this class (GetInstanceNames), e.g. one per bot to switch between.
 *
 * Every frame, each hand's pose holds
 * - the bot's joint positions: the neutral pose plus each input pose's blend shape
 *   (SuperDexControllerPose::DeriveBlendShapes) times its weight, the product of its inputs'
 *   weights (FSuperDexControllerInputPose);
 * - its root: the configured transform from the controller root (its Grip, Aim or Palm frame) in
 *   tracking (VrRoot) space, read through IXRTrackingSystem, so any XR plugin that reports
 *   controllers works. While the controller is not tracked, the root stays where it last was
 *   (SetUntrackedBotRoot sets it), and the hand pauses or not
 *   (FSuperDexControllerPoseSourceConfig::bPauseWhenTrackingLost).
 *
 * Inputs are read from the first local player's input (APlayerController::GetInputAnalogKeyState
 * and IsInputKeyDown), so a controller key only has a value where the XR plugin reports it. Epic's
 * OpenXR plugin reports every controller key when the project sets no Mappable Input Config in its
 * OpenXR Input settings; otherwise only keys that config maps.
 *
 * Inputs and controllers are read on the game thread in Tick, and the poses cached. The pose
 * subsystem does not create the source until a hand of a source has a bot (ShouldCreatePoseSource).
 */
UCLASS()
class SUPERDEXCONTROLLERPOSESOURCE_API USuperDexControllerPoseSource : public USuperDexPoseSource,
                                                                       public FTickableGameObject {
  GENERATED_BODY()

 public:
  /** Whether a hand of a source in the settings has a bot. */
  virtual bool ShouldCreatePoseSource(UWorld* World) const override;

  /** The names of the sources in the settings (FSuperDexControllerPoseSourceConfig::Name). */
  virtual TArray<FName> GetInstanceNames() const override;

  virtual bool GetPose(const ESuperDexHandedness Handedness, FSuperDexPose& OutPose) override;

  /** The bot of the hand from the settings (FSuperDexControllerHandSettings::BotType). */
  virtual UMochiArticulationBase* GetBot(const ESuperDexHandedness Handedness) const override;

  /**
   * Re-reads this source's poses (pose files, joint positions and inputs) from the settings. The
   * bots do not change while the source exists: restart PIE for those.
   */
  void ReloadSettings();

  /**
   * Re-reads the settings and poses of every controller pose source in every world
   * (ReloadSettings). The module runs it when the settings change in the editor, and the console
   * command SuperDex.ControllerPoseSource.Reload runs it. Sources added, removed or renamed in the
   * settings, and their bots, change from the next world (e.g. the next PIE). Game thread.
   */
  static void ReloadAll();

  /** This source's settings of a hand, or a hand without a bot if the settings lack the source. */
  const FSuperDexControllerHandSettings& GetHandSettings(ESuperDexHandedness Handedness) const;

  /**
   * Sets where the bot root of a hand is while its controller is not tracked. Tracking replaces
   * it: the bot root then stays where the controller last placed it.
   *
   * @param Handedness The hand.
   * @param BotRootToVrRoot The bot root relative to the VrRoot [cm].
   */
  UFUNCTION(BlueprintCallable, Category = "SuperDex Robotics|Controller Pose Source")
  void SetUntrackedBotRoot(ESuperDexHandedness Handedness, const FTransform& BotRootToVrRoot);

  /** FTickableGameObject interface */
  virtual UWorld* GetTickableGameObjectWorld() const override;
  virtual ETickableTickType GetTickableTickType() const override;
  virtual bool IsTickable() const override;
  virtual void Tick(float DeltaTime) override;
  virtual TStatId GetStatId() const override;

 protected:
  /** Loads the bots of the settings and reads the rest (ReloadSettings). */
  virtual void Initialize() override;

 private:
  /** An input of an input pose (FSuperDexControllerPoseInput), and its smoothed weight. */
  struct FInput {
    /** The input's key; invalid if it is not usable, so that it weighs 0. */
    FKey Key;
    FVector2D Range = FVector2D(0.0, 1.0);
    float BlendTime = 0.f;
    float Weight = 0.f;
  };

  /** What a hand's poses are made of, from the settings, and its last pose. */
  struct FHand {
    /** The neutral pose; empty if the hand has no poses. */
    TArray<double> Neutral;
    /** One blend shape per input pose (SuperDexControllerPose::DeriveBlendShapes). */
    TArray<FSuperDexControllerBlendShape> Shapes;
    /** The inputs of every input pose, in order; each smooths on its own. */
    TArray<FInput> Inputs;
    /** For each input pose, the indices of its inputs among Inputs; none for a pose left out. */
    TArray<TArray<int32>> PoseInputs;
    /** The weight of each input pose: the product of its inputs' weights. */
    TArray<float> Weights;
    TArray<double> Positions;
    FSuperDexPose Pose;
    /** The bot root while the controller is not tracked: where it last placed it. */
    FTransform UntrackedRoot = FTransform::Identity;
  };

  FHand& GetHand(ESuperDexHandedness Handedness);
  const FHand& GetHand(ESuperDexHandedness Handedness) const;

  /** Reads a hand's settings. Game thread, with StateLock held. */
  void ReadHandSettings(ESuperDexHandedness Handedness);

  /** Reads a hand's inputs and controller and updates its pose. Game thread, StateLock held. */
  void UpdateHand(ESuperDexHandedness Handedness, float DeltaTime);

  mutable FCriticalSection StateLock;

  FHand LeftHand;

  FHand RightHand;

  UPROPERTY()
  TObjectPtr<UMochiArticulationBase> LeftBot;

  UPROPERTY()
  TObjectPtr<UMochiArticulationBase> RightBot;
};
