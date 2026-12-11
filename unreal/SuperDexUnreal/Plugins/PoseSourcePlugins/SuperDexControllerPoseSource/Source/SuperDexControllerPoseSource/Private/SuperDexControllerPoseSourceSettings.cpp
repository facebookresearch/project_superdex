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

#include "SuperDexControllerPoseSourceSettings.h"
#include "SuperDexControllerPoseLibrary.h"
#include "SuperDexControllerPoseSource.h"

#include "MochiArticulationBase.h"
#include "Skeletons/SuperDexSkeletonBots.h"

DEFINE_LOG_CATEGORY_STATIC(LogSuperDexControllerPoseSourceSettings, Log, All);

namespace {

/* Mirrors right hand joint positions onto the left hand's: the bots are mirror images across X, so
 * a spherical joint's rotation vector (X, Y, Z) becomes (X, -Y, -Z) and a revolute joint's angle
 * stays. One sign per DOF of the OpenXR skeleton bot (thumb 0-4, index 5-9, middle 10-14, ring
 * 15-19, little 20-25). */
const double LeftMirror[26] = {1.0, -1.0, -1.0, 1.0,  1.0,  1.0,  -1.0, -1.0, 1.0,
                               1.0, 1.0,  -1.0, -1.0, 1.0,  1.0,  1.0,  -1.0, -1.0,
                               1.0, 1.0,  1.0,  1.0,  -1.0, -1.0, 1.0,  1.0};

/* The DOFs of the index of the OpenXR skeleton bot. */
constexpr int32 FirstIndexDof = 5;
constexpr int32 EndIndexDof = 10;

/* Joint positions of the default source's poses on the OpenXR skeleton bots [rad], in their DOF
 * order. The neutral pose and the pinch were recorded with OpenXR hand tracking on Quest
 * (SuperDexOpenXRPoseSource) and cleaned up: the pinch moves only the thumb and index (the other
 * fingers hold their neutral positions). The four-finger pinch was solved on the bot: the thumb,
 * near the ulnar pinch's (PinchUlnar), meets the middle fingertip, and the four fingertips,
 * about 1.75 cm apart, line up across the hand with their distal phalanges near parallel. The left
 * hand's poses are the right hand's mirrored (LeftMirror). */
struct FDefaultHandPoses {
  TArrayView<const double> Neutral;
  TArrayView<const double> Pinch;
  TArrayView<const double> FourFinger;
};

FDefaultHandPoses GetDefaultHandPoses(const ESuperDexHandedness Handedness) {
  static const double RightNeutral[] = {
      -0.19185598194599152,    0.5186849236488342,    0.07325685769319534,  0.18062318861484528,
      -0.15881821513175964,    0.07772675156593323,   0.12406958639621735,  -0.003287391271442175,
      0.41117531061172485,     0.2211306393146515,    0.022594911977648735, 0.06158971041440964,
      0.002856208709999919,    0.2694243788719177,    0.1920883059501648,   0.04224164038896561,
      0.08544839918613434,     0.0017358154291287065, 0.2477724254131317,   0.17695564031600952,
      -1.4998968822510506e-07, 0.04694410413503647,   -0.0791514664888382,  0.0010140346130356193,
      0.3624850809574127,      0.12559404969215393,
  };
  static const double RightPinch[] = {
      -0.5484048128128052,     0.3380786180496216,    0.1274915188550949,   0.18062318861484528,
      0.22671714425086975,     -0.9196504354476929,   0.22015675902366638,  0.14267519116401672,
      0.7202768325805664,      0.39803531765937805,   0.022594911977648735, 0.06158971041440964,
      0.002856208709999919,    0.2694243788719177,    0.1920883059501648,   0.04224164038896561,
      0.08544839918613434,     0.0017358154291287065, 0.2477724254131317,   0.17695564031600952,
      -1.4998968822510506e-07, 0.04694410413503647,   -0.0791514664888382,  0.0010140346130356193,
      0.3624850809574127,      0.12559404969215393,
  };
  static const double RightFourFinger[] = {
      -0.570396065, 0.523757935,  0.244349857, 0.296642201,  0.12465971,  -1.198209624, 0.269749127,
      0.021041533,  0.472181753,  0.333437526, -1.140782825, 0.030549294, -0.115873197, 0.621859755,
      0.362425005,  -1.156688869, 0.095613697, 0.035880481,  0.385109726, 0.282293384,  0.436907085,
      -0.267026665, -0.11990613,  0.096750632, 0.627725839,  0.456334777,
  };
  const auto Mirror = [](TConstArrayView<double> Right) {
    TArray<double> Left(Right);
    for (int32 Dof = 0; Dof < Left.Num(); ++Dof) {
      Left[Dof] *= LeftMirror[Dof];
    }
    return Left;
  };
  static const TArray<double> LeftNeutral = Mirror(RightNeutral);
  static const TArray<double> LeftPinch = Mirror(RightPinch);
  static const TArray<double> LeftFourFinger = Mirror(RightFourFinger);
  return Handedness == ESuperDexHandedness::Left
      ? FDefaultHandPoses{LeftNeutral, LeftPinch, LeftFourFinger}
      : FDefaultHandPoses{RightNeutral, RightPinch, RightFourFinger};
}

/* Changes to the right hand's pinch that slide where the thumb meets the index [rad], on the thumb
 * (DOFs 0-4) and index (DOFs 5-9) of the OpenXR skeleton bot, each solved on the bot from the pinch
 * with the index's abduction held near the pinch's and both fingers changing as little as they can,
 * then tuned by hand in VR:
 * - Radial: the middle of the thumb's distal pad, facing the index, meets the index's distal
 * phalanx towards its radial side; the thumb straightens over the index.
 * - Ulnar: the index curls slightly onto the thumb's distal phalanx towards the index's ulnar side.
 * - Tip and proximal: the thumb tip moves onto the index's tip or back to its DIP joint.
 * The pinch with a change is the whole pose of the trigger with a thumbstick half. */
struct FPinchShift {
  const TCHAR* Name;
  /** Thumbstick Y, else thumbstick X. */
  bool bVertical;
  /** The thumbstick half that shifts the right hand's pinch: 1 (right or up) or -1. */
  double Direction;
  /** The change to the thumb's DOFs (first row), then the index's (second row). */
  double Delta[10];
};

// clang-format off
const FPinchShift PinchShifts[] = {
    {TEXT("PinchRadial"), false, 1.0,
     {0.070376, 0.074478, -0.081557, -0.1372, -0.002532,
      -0.148739, -0.00042, 0.00295, 0.132379, 0.113135}},
    {TEXT("PinchUlnar"), false, -1.0,
     {-0.030478, 0.048619, 0.09954, 0.182709, 0.031518,
      -0.070764, 0.041029, -0.00816, 0.185742, 0.056569}},
    {TEXT("PinchTip"), true, 1.0,
     {-0.061029, -0.033879, 0.024829, -0.070523, 0.137349,
      0.220891, -0.160811, -0.081037, 0.106165, 0.601688}},
    {TEXT("PinchProximal"), true, -1.0,
     {-0.009237, -0.220603, 0.064982, 0.004632, 0.014422,
      0.07406, -0.018942, 0.022047, -0.088802, -0.055436}},
};
// clang-format on

/* The time [s] every default input pose takes to blend in or out: a trigger or thumbstick moves far
 * faster than a hand moves between the poses. */
constexpr float DefaultBlendTime = 0.1f;

/* The thumbstick value where a pinch shift starts: Touch thumbsticks are noisy around their centre,
 * and the engine gives them no dead zone. */
constexpr double ThumbstickDeadZone = 0.15;

/* An input of a default input pose: the whole of a trigger or grip axis, or a thumbstick half. */
FSuperDexControllerPoseInput MakeInput(
    const FKey& Key,
    const FVector2D& InputRange = FVector2D(0.0, 1.0)) {
  FSuperDexControllerPoseInput Input;
  Input.Key = Key;
  Input.InputRange = InputRange;
  Input.BlendTime = DefaultBlendTime;
  return Input;
}

void AddInputPose(
    FSuperDexControllerHandSettings& Hand,
    const TCHAR* Name,
    TArray<FSuperDexControllerPoseInput> Inputs,
    TArray<double> Pose) {
  FSuperDexControllerInputPose& InputPose = Hand.InputPoses.AddDefaulted_GetRef();
  InputPose.Name = Name;
  InputPose.Inputs = MoveTemp(Inputs);
  InputPose.Pose.JointPositions = MoveTemp(Pose);
}

FSuperDexControllerHandSettings MakeDefaultHand(const ESuperDexHandedness Handedness) {
  const bool bLeft = Handedness == ESuperDexHandedness::Left;
  const FDefaultHandPoses Poses = GetDefaultHandPoses(Handedness);
  FSuperDexControllerHandSettings Hand;
  Hand.BotType = ESuperDexControllerPoseBot::OpenXRSkeleton;
  // Lines the OpenXR hand up with the hand holding a Touch controller (tuned in VR on Quest).
  Hand.BotRootToControllerRoot = bLeft
      ? FTransform(FQuat(0.0, -0.258819, 0.0, 0.965926), FVector(-5.0, -3.0, 5.0))
      : FTransform(FQuat(-0.258819, 0.0, 0.965926, 0.0), FVector(-5.0, 3.0, 5.0));
  Hand.NeutralPose.JointPositions = TArray<double>(Poses.Neutral);

  const FSuperDexControllerPoseInput Trigger = MakeInput(
      bLeft ? EKeys::OculusTouch_Left_Trigger_Axis : EKeys::OculusTouch_Right_Trigger_Axis);
  const FSuperDexControllerPoseInput Grip =
      MakeInput(bLeft ? EKeys::OculusTouch_Left_Grip_Axis : EKeys::OculusTouch_Right_Grip_Axis);
  // The trigger pinches the thumb and index.
  AddInputPose(Hand, TEXT("Pinch"), {Trigger}, TArray<double>(Poses.Pinch));
  // The grip pinches the thumb against the middle finger, the ring and little fingers lined up
  // beside it: the four-finger pinch with the index at its neutral position.
  TArray<double> MiddlePinch(Poses.FourFinger);
  for (int32 Dof = FirstIndexDof; Dof < EndIndexDof; ++Dof) {
    MiddlePinch[Dof] = Poses.Neutral[Dof];
  }
  AddInputPose(Hand, TEXT("MiddlePinch"), {Grip}, MoveTemp(MiddlePinch));
  // Both together: the four-finger pinch.
  AddInputPose(Hand, TEXT("FourFingerPinch"), {Trigger, Grip}, TArray<double>(Poses.FourFinger));
  // With the trigger, the thumbstick slides the pinch's contact on the index: right towards its
  // radial side, left towards its ulnar side (mirrored on the left hand), up onto its tip and down
  // towards its DIP joint.
  for (const FPinchShift& Shift : PinchShifts) {
    const FKey Stick = Shift.bVertical
        ? (bLeft ? EKeys::OculusTouch_Left_Thumbstick_Y : EKeys::OculusTouch_Right_Thumbstick_Y)
        : (bLeft ? EKeys::OculusTouch_Left_Thumbstick_X : EKeys::OculusTouch_Right_Thumbstick_X);
    const double Direction = !Shift.bVertical && bLeft ? -Shift.Direction : Shift.Direction;
    TArray<double> Shifted(Poses.Pinch);
    for (int32 Dof = 0; Dof < UE_ARRAY_COUNT(Shift.Delta); ++Dof) {
      Shifted[Dof] += (bLeft ? LeftMirror[Dof] : 1.0) * Shift.Delta[Dof];
    }
    AddInputPose(
        Hand,
        Shift.Name,
        {Trigger, MakeInput(Stick, FVector2D(ThumbstickDeadZone * Direction, Direction))},
        MoveTemp(Shifted));
  }
  return Hand;
}

} // namespace

TArray<double> FSuperDexControllerPose::ResolveJointPositions(
    const UMochiArticulationBase& Bot,
    TConstArrayView<double> Fallback,
    const FString& What) const {
  const int32 NumDofs = Bot.GetNumDofs();
  TArray<double> Positions = JointPositions;
  if (HasFile()) {
    TArray<FString> Messages;
    const bool bRead =
        USuperDexControllerPoseLibrary::ReadPoseFile(Bot, File.FilePath, Positions, Messages);
    for (const FString& Message : Messages) {
      UE_LOG(LogSuperDexControllerPoseSourceSettings, Warning, TEXT("%s: %s"), *What, *Message);
    }
    if (bRead) {
      return Positions;
    }
    if (Positions.Num() == NumDofs) {
      UE_LOG(
          LogSuperDexControllerPoseSourceSettings,
          Display,
          TEXT("%s: using the joint positions saved from %s."),
          *What,
          *File.FilePath);
      return Positions;
    }
    UE_LOG(
        LogSuperDexControllerPoseSourceSettings,
        Error,
        TEXT("%s: no joint positions saved from %s either; using the neutral or default pose."),
        *What,
        *File.FilePath);
    Positions.Reset();
  }
  const int32 Kept = FMath::Min(Positions.Num(), NumDofs);
  Positions.SetNum(NumDofs);
  for (int32 Dof = Kept; Dof < NumDofs; ++Dof) {
    Positions[Dof] = Fallback.IsValidIndex(Dof) ? Fallback[Dof] : 0.0;
  }
  return Positions;
}

UMochiArticulationBase* FSuperDexControllerHandSettings::GetBot(
    const ESuperDexHandedness Handedness,
    const bool bLoad) const {
  switch (BotType) {
    case ESuperDexControllerPoseBot::OpenXRSkeleton:
      return GetSkeletonBot_OpenXR(Handedness);
    case ESuperDexControllerPoseBot::OculusXRSkeleton:
      return GetSkeletonBot_OculusXR(Handedness);
    case ESuperDexControllerPoseBot::Asset:
      return Bot.IsNull() ? nullptr : bLoad ? Bot.LoadSynchronous() : Bot.Get();
    default:
      return nullptr;
  }
}

FString FSuperDexControllerHandSettings::DescribeBot() const {
  switch (BotType) {
    case ESuperDexControllerPoseBot::OpenXRSkeleton:
      return TEXT("the OpenXR skeleton bot");
    case ESuperDexControllerPoseBot::OculusXRSkeleton:
      return TEXT("the OculusXR skeleton bot");
    case ESuperDexControllerPoseBot::Asset:
      return Bot.ToString();
    default:
      return TEXT("none");
  }
}

USuperDexControllerPoseSourceSettings::USuperDexControllerPoseSourceSettings() {
  Sources.Add(MakeDefaultSource());
}

FSuperDexControllerPoseSourceConfig USuperDexControllerPoseSourceSettings::MakeDefaultSource() {
  FSuperDexControllerPoseSourceConfig Source;
  Source.Name = TEXT("DefaultControllerOpenXRPoseSource");
  Source.LeftHand = MakeDefaultHand(ESuperDexHandedness::Left);
  Source.RightHand = MakeDefaultHand(ESuperDexHandedness::Right);
  return Source;
}

const FSuperDexControllerPoseSourceConfig* USuperDexControllerPoseSourceSettings::FindSource(
    const FName Name) const {
  return Name.IsNone()
      ? nullptr
      : Sources.FindByPredicate([Name](const FSuperDexControllerPoseSourceConfig& Source) {
          return Source.Name == Name;
        });
}

void USuperDexControllerPoseSourceSettings::ConformPoses() {
  check(IsInGameThread());
  for (FSuperDexControllerPoseSourceConfig& Source : Sources) {
    for (const ESuperDexHandedness Handedness :
         {ESuperDexHandedness::Left, ESuperDexHandedness::Right}) {
      FSuperDexControllerHandSettings& Hand =
          Handedness == ESuperDexHandedness::Left ? Source.LeftHand : Source.RightHand;
      const UMochiArticulationBase* Bot = Hand.GetBot(Handedness, /*bLoad=*/true);
      if (Bot == nullptr) {
        continue;
      }
      const FString HandName = FString::Printf(
          TEXT("%s %s hand"),
          *Source.Name.ToString(),
          Handedness == ESuperDexHandedness::Left ? TEXT("left") : TEXT("right"));
      Hand.NeutralPose.JointPositions = Hand.NeutralPose.ResolveJointPositions(
          *Bot, Bot->GetDefaultJointPositions(), HandName + TEXT(" neutral pose"));
      for (int32 Index = 0; Index < Hand.InputPoses.Num(); ++Index) {
        FSuperDexControllerPose& Pose = Hand.InputPoses[Index].Pose;
        Pose.JointPositions = Pose.ResolveJointPositions(
            *Bot,
            Hand.NeutralPose.JointPositions,
            FString::Printf(
                TEXT("%s input pose %d (%s)"),
                *HandName,
                Index,
                *Hand.InputPoses[Index].Name.ToString()));
      }
    }
  }
}

#if WITH_EDITOR
void USuperDexControllerPoseSourceSettings::PostEditChangeProperty(FPropertyChangedEvent& Event) {
  // Pose source names must be unique among all pose sources: name a source without a free name
  // after the first free "<name>_N" (or "ControllerPoseSource_N").
  TSet<FName> Taken;
  TArray<UClass*> Classes;
  GetDerivedClasses(USuperDexPoseSource::StaticClass(), Classes, true);
  for (UClass* Class : Classes) {
    if (!Class->HasAnyClassFlags(CLASS_Abstract) &&
        !Class->IsChildOf(USuperDexControllerPoseSource::StaticClass())) {
      Taken.Append(GetDefault<USuperDexPoseSource>(Class)->GetInstanceNames());
    }
  }
  Taken.Add(USuperDexControllerPoseSource::StaticClass()->GetFName());
  for (FSuperDexControllerPoseSourceConfig& Source : Sources) {
    if (Source.Name.IsNone() || Taken.Contains(Source.Name)) {
      const FName Base = Source.Name.IsNone() ? FName(TEXT("ControllerPoseSource")) : Source.Name;
      int32 Number = 1;
      do {
        Source.Name = FName(Base, ++Number);
      } while (Taken.Contains(Source.Name));
    }
    Taken.Add(Source.Name);
  }
  ConformPoses();
  Super::PostEditChangeProperty(Event);
}
#endif
