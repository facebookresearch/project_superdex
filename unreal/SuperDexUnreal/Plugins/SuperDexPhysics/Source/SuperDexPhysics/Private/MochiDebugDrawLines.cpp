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

#include "MochiDebugDrawLines.h"

#include "Containers/StaticArray.h"
#include "Tasks/Task.h"

TSharedRef<const FMochiDebugDrawLines> ToUnrealDebugDrawLines(
    const mochi::DebugDrawData& DrawData,
    const FMochiToUnrealConverter_float& M2u,
    float LineLengthMultiplier) {
  static constexpr int32 SphereSegments = 16;
  static const TStaticArray<FVector2f, SphereSegments> UnitCircle = [] {
    TStaticArray<FVector2f, SphereSegments> Points;
    for (int32 Index = 0; Index < SphereSegments; ++Index) {
      const float Angle = static_cast<float>(UE_TWO_PI * Index / SphereSegments);
      Points[Index] = FVector2f(FMath::Cos(Angle), FMath::Sin(Angle));
    }
    return Points;
  }();

  const mochi::DebugDrawLineVertices& LineVerts = DrawData.lineVertices;
  const mochi::DebugDrawSpheres& Spheres = DrawData.spheres;
  const int32 NumLines = static_cast<int32>(LineVerts.positions.size()) / 2;
  const int32 NumSpheres = static_cast<int32>(Spheres.positions.size());
  const int32 NumVertices = 2 * (NumLines + NumSpheres * 3 * SphereSegments);

  const TSharedRef<FMochiDebugDrawLines> Lines = MakeShared<FMochiDebugDrawLines>();
  TArray<FVector3f>& Positions = Lines->Positions;
  TArray<FColor>& Colors = Lines->Colors;
  Positions.Reserve(NumVertices);
  Colors.Reserve(NumVertices);

  // The materials output vertex colors as is, so decode Mochi's sRGB colors here.
  const auto ToLinearColor = [](const mochi::Color& Color) {
    return FLinearColor(ColorToUnreal(Color)).ToFColor(false);
  };

  for (int32 Line = 0; Line < NumLines; ++Line) {
    const FVector3f Start = M2u.TranslationToUnreal(LineVerts.positions[2 * Line]);
    const FVector3f End = M2u.TranslationToUnreal(LineVerts.positions[2 * Line + 1]);
    // NOTE: the multiplier affects all lines. So a smaller number may make contact forces look
    // good but will cause the mochi mesh visualization to be ruined.
    Positions.Add(Start);
    Positions.Add(Start + (End - Start) * LineLengthMultiplier);
    const FColor Color = ToLinearColor(LineVerts.colors[2 * Line]);
    Colors.Add(Color);
    Colors.Add(Color);
  }

  for (int32 Sphere = 0; Sphere < NumSpheres; ++Sphere) {
    const FVector3f Center = M2u.TranslationToUnreal(Spheres.positions[Sphere]);
    const float Radius = M2u.MeasureToUnreal(Spheres.radii[Sphere]);
    const FColor Color = ToLinearColor(Spheres.colors[Sphere]);
    for (int32 Axis = 0; Axis < 3; ++Axis) {
      const auto AddCirclePoint = [&](const FVector2f& Point) {
        FVector3f Position = Center;
        Position[(Axis + 1) % 3] += Radius * Point.X;
        Position[(Axis + 2) % 3] += Radius * Point.Y;
        Positions.Add(Position);
        Colors.Add(Color);
      };
      for (int32 Segment = 0; Segment < SphereSegments; ++Segment) {
        AddCirclePoint(UnitCircle[Segment]);
        AddCirclePoint(UnitCircle[(Segment + 1) % SphereSegments]);
      }
    }
  }
  return Lines;
}

void ReleaseDebugDrawLinesAsync(TSharedPtr<const FMochiDebugDrawLines>&& Lines) {
  if (Lines) {
    UE::Tasks::Launch(UE_SOURCE_LOCATION, [Released = MoveTemp(Lines)] {});
  }
}
