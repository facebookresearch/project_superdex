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

#include "SuperDexControllerPoseBlending.h"

#include "MochiArticulationBase.h"

namespace {

// The joint position step that finds a DOF's link [rad or m]: large enough to move any link
// measurably, and its size does not matter otherwise.
constexpr double DofProbeStep = 0.1;

// Below these a link has not moved [rad and cm].
constexpr double RotationTolerance = 1e-7;
constexpr double TranslationTolerance = 1e-6;

double RotationBetween(const FQuat& A, const FQuat& B) {
  const FQuat D = A.Inverse() * B;
  return 2.0 * FMath::Atan2(FVector(D.X, D.Y, D.Z).Size(), FMath::Abs(D.W));
}

} // namespace

FString FSuperDexBotDof::GetName() const {
  return JointNumDofs > 1 ? FString::Printf(TEXT("%s[%d]"), *Joint.ToString(), JointDof)
                          : Joint.ToString();
}

namespace SuperDexControllerPose {

bool ComputeBotDofs(const UMochiArticulationBase& Bot, TArray<FSuperDexBotDof>& OutDofs) {
  OutDofs.Reset();
  const int32 NumDofs = Bot.GetNumDofs();
  const TArray<FName> LinkNames = Bot.GetLinkNames();
  const TArray<FName> JointNames = Bot.GetJointNames();
  TArray<double> Rest = Bot.GetDefaultJointPositions();
  if (Rest.Num() != NumDofs) {
    Rest.Init(0.0, NumDofs);
  }
  TArray<FTransform> RestLinks;
  if (NumDofs < 0 || LinkNames.IsEmpty() || !Bot.ComputeLinkToParentTransforms(Rest, RestLinks) ||
      RestLinks.Num() != LinkNames.Num()) {
    return false;
  }

  TArray<FSuperDexBotDof> Dofs;
  Dofs.SetNum(NumDofs);
  TArray<int32> LinkNumDofs;
  LinkNumDofs.Init(0, LinkNames.Num());
  TArray<int32> DofLinks;
  DofLinks.Init(INDEX_NONE, NumDofs);
  TArray<double> Probe = Rest;
  TArray<FTransform> ProbeLinks;
  for (int32 Dof = 0; Dof < NumDofs; ++Dof) {
    Probe[Dof] = Rest[Dof] + DofProbeStep;
    const bool bComputed =
        Bot.ComputeLinkToParentTransforms(Probe, ProbeLinks) && ProbeLinks.Num() == RestLinks.Num();
    Probe[Dof] = Rest[Dof];
    if (!bComputed) {
      return false;
    }
    for (int32 Link = 0; Link < RestLinks.Num(); ++Link) {
      const bool bRotated =
          RotationBetween(RestLinks[Link].GetRotation(), ProbeLinks[Link].GetRotation()) >
          RotationTolerance;
      const bool bTranslated =
          FVector::Dist(RestLinks[Link].GetTranslation(), ProbeLinks[Link].GetTranslation()) >
          TranslationTolerance;
      if (bRotated || bTranslated) {
        DofLinks[Dof] = Link;
        Dofs[Dof].bPrismatic = !bRotated;
        break;
      }
    }
    if (DofLinks[Dof] == INDEX_NONE) {
      return false;
    }
    const int32 Link = DofLinks[Dof];
    Dofs[Dof].Link = LinkNames[Link];
    Dofs[Dof].Joint = JointNames.Num() == LinkNames.Num() ? JointNames[Link] : LinkNames[Link];
    Dofs[Dof].JointDof = LinkNumDofs[Link]++;
  }
  for (int32 Dof = 0; Dof < NumDofs; ++Dof) {
    Dofs[Dof].JointNumDofs = LinkNumDofs[DofLinks[Dof]];
  }
  OutDofs = MoveTemp(Dofs);
  return true;
}

float ComputeInputWeight(const float Value, const FVector2D& InputRange) {
  if (!FMath::IsFinite(Value)) {
    return 0.f;
  }
  const double Span = InputRange.Y - InputRange.X;
  if (FMath::IsNearlyZero(Span)) {
    return Value >= InputRange.X ? 1.f : 0.f;
  }
  return static_cast<float>(FMath::Clamp((Value - InputRange.X) / Span, 0.0, 1.0));
}

void DeriveBlendShapes(
    TConstArrayView<double> Neutral,
    TConstArrayView<TArray<double>> Targets,
    TConstArrayView<TArray<int32>> InputSets,
    TArray<FSuperDexControllerBlendShape>& OutShapes,
    TArray<TPair<int32, FString>>& OutErrors) {
  const int32 NumPoses = Targets.Num();
  check(InputSets.Num() == NumPoses);

  // Each pose's inputs as a sorted set; leave out the poses without inputs, and those with the
  // inputs of an earlier pose.
  TArray<TArray<int32>> Sets;
  Sets.SetNum(NumPoses);
  TArray<int32> Used;
  for (int32 Pose = 0; Pose < NumPoses; ++Pose) {
    TArray<int32>& Set = Sets[Pose];
    for (const int32 Input : InputSets[Pose]) {
      Set.AddUnique(Input);
    }
    Set.Sort();
    if (Set.IsEmpty()) {
      OutErrors.Emplace(Pose, TEXT("holds no inputs"));
      continue;
    }
    const int32* Same = Used.FindByPredicate([&](const int32 Other) { return Sets[Other] == Set; });
    if (Same != nullptr) {
      OutErrors.Emplace(
          Pose, FString::Printf(TEXT("holds the same inputs as input pose %d"), *Same));
      continue;
    }
    Used.Add(Pose);
  }

  // A pose's change from the neutral pose, less the changes the poses of the proper subsets of its
  // inputs already make: those have fewer inputs, so they come first.
  Used.StableSort([&](const int32 A, const int32 B) { return Sets[A].Num() < Sets[B].Num(); });
  const auto IsProperSubset = [&](const int32 A, const int32 B) {
    if (Sets[A].Num() >= Sets[B].Num()) {
      return false;
    }
    for (const int32 Input : Sets[A]) {
      if (!Sets[B].Contains(Input)) {
        return false;
      }
    }
    return true;
  };
  TArray<TArray<double>> Deltas;
  Deltas.SetNum(NumPoses);
  OutShapes.Reset();
  OutShapes.SetNum(NumPoses);
  for (const int32 Pose : Used) {
    check(Targets[Pose].Num() == Neutral.Num());
    TArray<double>& Delta = Deltas[Pose];
    Delta.SetNum(Neutral.Num());
    for (int32 Dof = 0; Dof < Neutral.Num(); ++Dof) {
      Delta[Dof] = Targets[Pose][Dof] - Neutral[Dof];
    }
    for (const int32 Other : Used) {
      if (IsProperSubset(Other, Pose)) {
        for (int32 Dof = 0; Dof < Neutral.Num(); ++Dof) {
          Delta[Dof] -= Deltas[Other][Dof];
        }
      }
    }
    FSuperDexControllerBlendShape& Shape = OutShapes[Pose];
    for (int32 Dof = 0; Dof < Neutral.Num(); ++Dof) {
      if (FMath::Abs(Delta[Dof]) > 1e-12) {
        Shape.Dofs.Add(Dof);
        Shape.Offsets.Add(Delta[Dof]);
      }
    }
  }
}

namespace {

/* Whether text is a decimal number: a sign, digits with a decimal point, and an exponent. */
bool IsNumber(const FString& Text) {
  int32 At = 0;
  const auto Digits = [&]() {
    const int32 Start = At;
    while (At < Text.Len() && FChar::IsDigit(Text[At])) {
      ++At;
    }
    return At - Start;
  };
  if (At < Text.Len() && (Text[At] == TEXT('+') || Text[At] == TEXT('-'))) {
    ++At;
  }
  int32 Mantissa = Digits();
  if (At < Text.Len() && Text[At] == TEXT('.')) {
    ++At;
    Mantissa += Digits();
  }
  if (Mantissa == 0) {
    return false;
  }
  if (At < Text.Len() && (Text[At] == TEXT('e') || Text[At] == TEXT('E'))) {
    ++At;
    if (At < Text.Len() && (Text[At] == TEXT('+') || Text[At] == TEXT('-'))) {
      ++At;
    }
    if (Digits() == 0) {
      return false;
    }
  }
  return At == Text.Len();
}

} // namespace

FString FormatJointPositions(TConstArrayView<double> Positions) {
  // In fixed point, as Unreal reads numbers in text only as signs, digits and a decimal point (not
  // exponents), to 1e-17, trailing zeros trimmed.
  TArray<FString> Values;
  for (const double Position : Positions) {
    FString Value = FString::Printf(TEXT("%.17f"), Position);
    while (Value.EndsWith(TEXT("0"))) {
      Value.LeftChopInline(1);
    }
    if (Value.EndsWith(TEXT("."))) {
      Value.LeftChopInline(1);
    }
    Values.Add(Value == TEXT("-0") ? FString(TEXT("0")) : Value);
  }
  return TEXT("(") + FString::Join(Values, TEXT(",")) + TEXT(")");
}

bool ParseJointPositions(const FString& InText, TArray<double>& OutPositions) {
  OutPositions.Reset();
  FString Text = InText.TrimStartAndEnd();
  // A whole pose's text: its joint positions.
  const int32 Key = Text.Find(TEXT("JointPositions="));
  if (Key != INDEX_NONE) {
    const int32 Open = Text.Find(TEXT("("), ESearchCase::CaseSensitive, ESearchDir::FromStart, Key);
    const int32 Close = Open == INDEX_NONE
        ? INDEX_NONE
        : Text.Find(TEXT(")"), ESearchCase::CaseSensitive, ESearchDir::FromStart, Open);
    if (Close == INDEX_NONE) {
      return false;
    }
    Text = Text.Mid(Open, Close - Open + 1);
  }
  if ((Text.StartsWith(TEXT("(")) && Text.EndsWith(TEXT(")"))) ||
      (Text.StartsWith(TEXT("[")) && Text.EndsWith(TEXT("]")))) {
    Text = Text.Mid(1, Text.Len() - 2);
  }
  TArray<FString> Parts;
  Text.ParseIntoArray(Parts, TEXT(","), /*InCullEmpty=*/false);
  for (FString& Part : Parts) {
    Part.TrimStartAndEndInline();
    if (!IsNumber(Part)) {
      OutPositions.Reset();
      return false;
    }
    OutPositions.Add(FCString::Atod(*Part));
  }
  return !OutPositions.IsEmpty();
}

void BlendJointPositions(
    TConstArrayView<double> Neutral,
    TConstArrayView<FSuperDexControllerBlendShape> Shapes,
    TConstArrayView<float> Weights,
    TArray<double>& OutPositions) {
  check(Weights.Num() == Shapes.Num());
  OutPositions = Neutral;
  for (int32 Shape = 0; Shape < Shapes.Num(); ++Shape) {
    const double Weight = Weights[Shape];
    if (Weight == 0.0) {
      continue;
    }
    const FSuperDexControllerBlendShape& BlendShape = Shapes[Shape];
    for (int32 i = 0; i < BlendShape.Dofs.Num(); ++i) {
      if (OutPositions.IsValidIndex(BlendShape.Dofs[i])) {
        OutPositions[BlendShape.Dofs[i]] += Weight * BlendShape.Offsets[i];
      }
    }
  }
}

} // namespace SuperDexControllerPose
