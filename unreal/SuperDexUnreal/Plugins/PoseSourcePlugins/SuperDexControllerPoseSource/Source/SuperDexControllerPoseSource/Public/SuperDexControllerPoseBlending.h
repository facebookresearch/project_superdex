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

class UMochiArticulationBase;

/** One DOF of a bot (UMochiArticulationBase::GetNumDofs): the joint it belongs to. */
struct SUPERDEXCONTROLLERPOSESOURCE_API FSuperDexBotDof {
  /** The name of the joint (UMochiArticulationBase::GetJointNames). */
  FName Joint;

  /** The name of the link the joint moves (UMochiArticulationBase::GetLinkNames). */
  FName Link;

  /** The index of the DOF among its joint's DOFs (a spherical joint's rotation vector component).
   */
  int32 JointDof = 0;

  /** The number of DOFs of the joint. */
  int32 JointNumDofs = 1;

  /** Whether the DOF translates its link [m] rather than rotating it [rad]. */
  bool bPrismatic = false;

  /** The DOF's name: the joint name, with "[JointDof]" for joints with several. */
  FString GetName() const;
};

/**
 * What an input pose adds to the neutral pose at weight 1
 * (SuperDexControllerPose::DeriveBlendShapes): offsets of the DOFs it moves [rad or m].
 */
struct SUPERDEXCONTROLLERPOSESOURCE_API FSuperDexControllerBlendShape {
  /** The DOFs it moves, among the bot's DOFs. */
  TArray<int32> Dofs;

  /** The offset of each of Dofs. */
  TArray<double> Offsets;
};

namespace SuperDexControllerPose {

/**
 * Finds the joint of every DOF of a bot, through the bot's kinematics alone: a DOF's joint moves
 * the one link whose transform relative to its parent changes with it (joint i moves link i).
 *
 * @param Bot The bot.
 * @param OutDofs Receives one entry per DOF of Bot, in its DOF order.
 * @return false, with OutDofs empty, if the bot's kinematics do not load or some DOF moves no link.
 */
SUPERDEXCONTROLLERPOSESOURCE_API bool ComputeBotDofs(
    const UMochiArticulationBase& Bot,
    TArray<FSuperDexBotDof>& OutDofs);

/**
 * The weight of an input for its value: 0 at InputRange.X, 1 at InputRange.Y, linear in between and
 * clamped to [0, 1] (FSuperDexControllerPoseInput::InputRange).
 */
SUPERDEXCONTROLLERPOSESOURCE_API float ComputeInputWeight(float Value, const FVector2D& InputRange);

/**
 * Derives the blend shapes of input poses from their whole poses (FSuperDexControllerInputPose):
 * each pose's change from the neutral pose, less the shapes of the poses whose inputs are a proper
 * subset of its own. With every input of a pose at weight 1 and the other inputs at 0, so that the
 * poses whose inputs are all held weigh 1 and the others 0, the blended joint positions are its
 * pose.
 *
 * @param Neutral The neutral joint positions, one per DOF.
 * @param Targets The whole pose of each input pose, one per DOF.
 * @param InputSets The inputs of each input pose, as ids of the hand's distinct inputs.
 * @param OutShapes Receives one blend shape per input pose, empty for a pose left out: one with no
 * inputs, or with the inputs of an earlier pose.
 * @param OutErrors Receives, for each pose left out, its index and why.
 */
SUPERDEXCONTROLLERPOSESOURCE_API void DeriveBlendShapes(
    TConstArrayView<double> Neutral,
    TConstArrayView<TArray<double>> Targets,
    TConstArrayView<TArray<int32>> InputSets,
    TArray<FSuperDexControllerBlendShape>& OutShapes,
    TArray<TPair<int32, FString>>& OutErrors);

/**
 * Formats joint positions as the text Unreal arrays of numbers copy and paste as, e.g.
 * "(0.1,-0.2)", in fixed point to 1e-17 (Unreal reads no exponents): the text a pose copies as,
 * which a bot's joint position array (e.g. a bot component's InitialPose) takes as a paste.
 */
SUPERDEXCONTROLLERPOSESOURCE_API FString FormatJointPositions(TConstArrayView<double> Positions);

/**
 * Reads joint positions from text: an array of numbers as Unreal copies it, "(0.1,-0.2)", or as
 * JSON, "[0.1, -0.2]", or a whole pose's text (FSuperDexControllerPose), whose JointPositions it
 * takes.
 *
 * @param Text The text.
 * @param OutPositions Receives the joint positions; empty if the text holds none.
 * @return Whether the text is a non-empty list of numbers.
 */
SUPERDEXCONTROLLERPOSESOURCE_API bool ParseJointPositions(
    const FString& Text,
    TArray<double>& OutPositions);

/**
 * Blends input poses into the neutral pose: every joint position is its neutral position plus the
 * weighted offsets of the blend shapes that move it.
 *
 * @param Neutral The neutral joint positions, one per DOF.
 * @param Shapes The blend shapes.
 * @param Weights The weight of each blend shape.
 * @param OutPositions Receives the blended joint positions, one per DOF.
 */
SUPERDEXCONTROLLERPOSESOURCE_API void BlendJointPositions(
    TConstArrayView<double> Neutral,
    TConstArrayView<FSuperDexControllerBlendShape> Shapes,
    TConstArrayView<float> Weights,
    TArray<double>& OutPositions);

} // namespace SuperDexControllerPose
