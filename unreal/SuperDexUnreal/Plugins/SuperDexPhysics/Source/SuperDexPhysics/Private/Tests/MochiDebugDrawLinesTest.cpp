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

#include "Misc/AutomationTest.h"

#if WITH_DEV_AUTOMATION_TESTS

IMPLEMENT_SIMPLE_AUTOMATION_TEST(
    FMochiDebugDrawLinesTest,
    "SuperDexPhysics.DebugDraw.ToUnrealLines",
    EAutomationTestFlags_ApplicationContextMask | EAutomationTestFlags::SmokeFilter)

bool FMochiDebugDrawLinesTest::RunTest(const FString& Parameters) {
  const mochi::Real3 LinePositions[] = {{0.f, 0.f, 0.f}, {1.f, 2.f, 3.f}};
  const mochi::Color LineColors[] = {
      {uint8{200}, uint8{100}, uint8{50}, uint8{255}},
      {uint8{0}, uint8{255}, uint8{0}, uint8{255}}};
  const mochi::Real3 SpherePositions[] = {{1.f, 0.f, 0.f}};
  const mochi::real SphereRadii[] = {0.25f};
  const mochi::Color SphereColors[] = {{uint8{30}, uint8{60}, uint8{255}, uint8{128}}};
  mochi::DebugDrawData DrawData;
  DrawData.lineVertices = {LinePositions, LineColors};
  DrawData.spheres = {SpherePositions, SphereRadii, SphereColors};

  const auto ExpectedColor = [](const mochi::Color& Color) {
    return FLinearColor::FromSRGBColor(ColorToUnreal(Color)).ToFColor(false);
  };

  const FMochiToUnrealConverter_float M2u(MochiSpace);
  const TSharedRef<const FMochiDebugDrawLines> Lines = ToUnrealDebugDrawLines(DrawData, M2u, 0.5f);
  const TArray<FVector3f>& Positions = Lines->Positions;
  const TArray<FColor>& Colors = Lines->Colors;
  if (!TestEqual(TEXT("A line plus three 16-segment circles"), Positions.Num(), 2 + 3 * 16 * 2) ||
      !TestEqual(TEXT("One color per vertex"), Colors.Num(), Positions.Num())) {
    return false;
  }

  const FVector Start(M2u.TranslationToUnreal(LinePositions[0]));
  const FVector End(M2u.TranslationToUnreal(LinePositions[1]));
  TestEqual(TEXT("Line start"), FVector(Positions[0]), Start);
  TestEqual(TEXT("Line end is halved"), FVector(Positions[1]), (Start + End) * 0.5, 1e-3f);
  TestEqual(TEXT("Line start color is decoded from sRGB"), Colors[0], ExpectedColor(LineColors[0]));
  TestEqual(TEXT("Line end takes the start color"), Colors[1], ExpectedColor(LineColors[0]));

  const FVector3f Center = M2u.TranslationToUnreal(SpherePositions[0]);
  const float Radius = M2u.MeasureToUnreal(SphereRadii[0]);
  bool bOnSphere = true;
  bool bSphereColor = true;
  for (int32 Index = 2; Index < Positions.Num(); ++Index) {
    bOnSphere &= FMath::IsNearlyEqual(FVector3f::Distance(Positions[Index], Center), Radius, 1e-3f);
    bSphereColor &= Colors[Index] == ExpectedColor(SphereColors[0]);
  }
  TestTrue(TEXT("Circle vertices lie on the converted sphere"), bOnSphere);
  TestTrue(TEXT("Circle vertices take the sphere color"), bSphereColor);

  // Each circle is a closed loop of non-degenerate segments in its own axis plane.
  constexpr int32 CircleVertices = 2 * 16;
  TSet<int32> CircleAxes;
  for (int32 Circle = 0; Circle < 3; ++Circle) {
    const int32 First = 2 + Circle * CircleVertices;
    for (int32 Axis = 0; Axis < 3; ++Axis) {
      bool bInPlane = true;
      for (int32 Index = First; Index < First + CircleVertices; ++Index) {
        bInPlane &= FMath::IsNearlyEqual(Positions[Index][Axis], Center[Axis], 1e-3f);
      }
      if (bInPlane) {
        CircleAxes.Add(Axis);
      }
    }
    bool bClosedLoop = true;
    for (int32 Segment = 0; Segment < CircleVertices / 2; ++Segment) {
      const FVector3f& SegmentStart = Positions[First + 2 * Segment];
      const FVector3f& SegmentEnd = Positions[First + 2 * Segment + 1];
      const FVector3f& NextStart = Positions[First + (2 * Segment + 2) % CircleVertices];
      bClosedLoop &= !SegmentStart.Equals(SegmentEnd, 1e-3f) && SegmentEnd.Equals(NextStart, 1e-3f);
    }
    TestTrue(TEXT("Circle segments form a closed loop"), bClosedLoop);
  }
  TestEqual(TEXT("The three circles span the three axis planes"), CircleAxes.Num(), 3);
  return true;
}

#endif // WITH_DEV_AUTOMATION_TESTS
