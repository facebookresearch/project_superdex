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
#include "Kismet/BlueprintFunctionLibrary.h"
#include "SuperDexPoseSource.h"
#include "SuperDexPoseTypes.h"

#include "SuperDexControllerPoseLibrary.generated.h"

class UMochiArticulationBase;

/**
 * Pose files for the controller pose source: an FSuperDexPose as JSON, as
 * FSuperDexPoseModule::SaveToJsonFile writes it. Record the poses of any pose source, e.g. hand
 * tracking, to blend them with controller inputs.
 *
 * To record a pose in a running game, use RecordPose or the console command
 * SuperDex.ControllerPoseSource.RecordPose <Left|Right> <PoseSource> <File> [DelaySeconds], e.g.
 * "SuperDex.ControllerPoseSource.RecordPose Right SuperDexOpenXRPoseSource Poses/Pinch.json" to
 * save the right hand's OpenXR hand tracking pose after a 3 second countdown. <PoseSource> is a
 * pose source name: a class name, or the name of an instance of a class with several.
 */
UCLASS()
class SUPERDEXCONTROLLERPOSESOURCE_API USuperDexControllerPoseLibrary
    : public UBlueprintFunctionLibrary {
  GENERATED_BODY()

 public:
  /**
   * Records a hand pose of a pose source to a pose file after a countdown, which it shows on screen
   * and in the log, followed by the file it saved (or why it could not), then reloads the
   * controller pose sources' poses. The console command SuperDex.ControllerPoseSource.RecordPose
   * runs it.
   *
   * @param WorldContextObject An object in the world of the pose source.
   * @param PoseSource The pose source, e.g. SuperDexOpenXRPoseSource.
   * @param Handedness The hand.
   * @param FilePath The file, relative to the project directory or absolute.
   * @param DelaySeconds The countdown [s]; 0 records right away.
   */
  UFUNCTION(
      BlueprintCallable,
      Category = "SuperDex Robotics|Controller Pose Source",
      meta = (WorldContext = "WorldContextObject"))
  static void RecordPose(
      const UObject* WorldContextObject,
      FSuperDexPoseSourceId PoseSource,
      ESuperDexHandedness Handedness,
      const FString& FilePath,
      float DelaySeconds = 3.f);

  /**
   * Reads the joint positions of a pose file for a bot: the file's pose must have one joint
   * position per DOF of the bot. Only its joint positions are used: the bot it was recorded on is
   * an object path, which for the pose skeleton bots (which exist only while the editor runs) does
   * not resolve in a later session.
   *
   * @param Bot The bot.
   * @param FilePath The file, relative to the project directory or absolute.
   * @param OutPositions Receives the joint positions, one per DOF of Bot.
   * @param OutMessages Receives the error if it returns false; otherwise a warning if the file
   *   names another bot asset.
   * @return false, leaving OutPositions unchanged, if the file can't be read or does not fit Bot.
   */
  static bool ReadPoseFile(
      const UMochiArticulationBase& Bot,
      const FString& FilePath,
      TArray<double>& OutPositions,
      TArray<FString>& OutMessages);
};
