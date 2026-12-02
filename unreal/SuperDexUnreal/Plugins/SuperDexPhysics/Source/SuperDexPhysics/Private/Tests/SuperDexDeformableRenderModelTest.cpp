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

#include "SuperDexDeformableRenderModel.h"

#include "MochiRodMeshComponent.h"
#include "MochiShellMeshComponent.h"
#include "MochiSoftMeshComponent.h"

#include "HAL/FileManager.h"
#include "Misc/AutomationTest.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"

#if WITH_DEV_AUTOMATION_TESTS

#define SUPERDEX_DEFORMABLE_RENDER_MODEL_TEST_FLAGS \
  (EAutomationTestFlags_ApplicationContextMask | EAutomationTestFlags::SmokeFilter)

namespace {

using SuperDexDeformableRenderModel::CheckRenderModelLink;
using SuperDexDeformableRenderModel::FRenderModelAttributes;
using SuperDexDeformableRenderModel::FVisualMeshTopology;
using SuperDexDeformableRenderModel::ReadRenderModelAttributes;

// Two triangles over four vertices, listed out of vertex order.
const TArray<uint32> TriIndices = {0, 2, 1, 0, 3, 2};
const TArray<int32> VisualConnectivity = {0, 2, 1, 0, 3, 2};

TArray<FVector2f> ExpectedUVs() {
  return {{0, 0}, {1, 0}, {1, 1}, {0, 1}};
}

TArray<FLinearColor> ExpectedColors() {
  return {{1, 0, 0, 1}, {0, 1, 0, 1}, {0, 0, 1, 1}, {1, 1, 1, 0.5f}};
}

// The visual mesh a Studio Model Editor would embed for the test GLB.
FVisualMeshTopology MakeVisualMesh() {
  FVisualMeshTopology Mesh;
  Mesh.NumNodes = 4;
  Mesh.Connectivity = VisualConnectivity;
  Mesh.DrawnSource = EMochiRenderMeshSource::Visual;
  return Mesh;
}

FRenderModelAttributes MakeAttributes() {
  FRenderModelAttributes Attributes;
  Attributes.NumVertices = 4;
  Attributes.TriangleIndices = TriIndices;
  return Attributes;
}

#if SUPERDEX_WITH_RUNTIME_MESH_IMPORT
const TArray<float> GlbPositions = {0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0};
const TArray<float> GlbUVs = {0, 0, 1, 0, 1, 1, 0, 1};
const TArray<float> GlbColors = {1, 0, 0, 1, 0, 1, 0, 1, 0, 0, 1, 1, 1, 1, 1, 0.5f};

template <typename T>
void AppendBytes(TArray<uint8>& Out, const TArray<T>& Values) {
  Out.Append(reinterpret_cast<const uint8*>(Values.GetData()), Values.Num() * sizeof(T));
}

void AppendUint32(TArray<uint8>& Out, uint32 Value) {
  Out.Append(reinterpret_cast<const uint8*>(&Value), sizeof(Value));
}

// A binary glTF container holding Json and Bin, each chunk padded to four bytes.
TArray<uint8> AssembleGlb(const FString& Json, TArray<uint8> Bin) {
  const FTCHARToUTF8 Utf8(*Json);
  TArray<uint8> JsonBytes(reinterpret_cast<const uint8*>(Utf8.Get()), Utf8.Length());
  while (JsonBytes.Num() % 4 != 0) {
    JsonBytes.Add(' ');
  }
  while (Bin.Num() % 4 != 0) {
    Bin.Add(0);
  }
  TArray<uint8> Glb;
  AppendUint32(Glb, 0x46546C67); // "glTF"
  AppendUint32(Glb, 2);
  AppendUint32(Glb, 12 + 8 + JsonBytes.Num() + 8 + Bin.Num());
  AppendUint32(Glb, JsonBytes.Num());
  AppendUint32(Glb, 0x4E4F534A); // "JSON"
  Glb.Append(JsonBytes);
  AppendUint32(Glb, Bin.Num());
  AppendUint32(Glb, 0x004E4942); // "BIN"
  Glb.Append(Bin);
  return Glb;
}

// Writes a GLB of the test triangles, with a constant material, to a file named Name and returns
// its path. Attributes lists the primitive's attributes other than POSITION, from TEXCOORD_0 (2)
// and COLOR_0 (3); Extensions is prepended to the top-level JSON members.
FString WriteTestGlb(
    const TCHAR* Name,
    const TCHAR* Attributes,
    int32 NumPrimitives = 1,
    const TCHAR* Extensions = TEXT("")) {
  TArray<uint8> Bin;
  AppendBytes(Bin, GlbPositions);
  AppendBytes(Bin, TriIndices);
  AppendBytes(Bin, GlbUVs);
  AppendBytes(Bin, GlbColors);

  const FString Primitive = FString::Printf(
      TEXT(R"({"attributes":{"POSITION":0%s},"indices":1,"material":0})"), Attributes);
  TArray<FString> Primitives;
  Primitives.Init(Primitive, NumPrimitives);
  const FString Json = FString::Printf(
      TEXT(
          R"({"asset":{"version":"2.0"},%s"scene":0,"scenes":[{"nodes":[0]}],)"
          R"("nodes":[{"mesh":0}],"meshes":[{"primitives":[%s]}],)"
          R"("materials":[{"pbrMetallicRoughness":{"baseColorFactor":[0.2,0.4,0.6,1]}}],)"
          R"("accessors":[)"
          R"({"bufferView":0,"componentType":5126,"count":4,"type":"VEC3",)"
          R"("min":[0,0,0],"max":[1,1,0]},)"
          R"({"bufferView":1,"componentType":5125,"count":6,"type":"SCALAR"},)"
          R"({"bufferView":2,"componentType":5126,"count":4,"type":"VEC2"},)"
          R"({"bufferView":3,"componentType":5126,"count":4,"type":"VEC4"}],)"
          R"("bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":48},)"
          R"({"buffer":0,"byteOffset":48,"byteLength":24},)"
          R"({"buffer":0,"byteOffset":72,"byteLength":32},)"
          R"({"buffer":0,"byteOffset":104,"byteLength":64}],)"
          R"("buffers":[{"byteLength":%d}]})"),
      Extensions,
      *FString::Join(Primitives, TEXT(",")),
      Bin.Num());

  const FString Path =
      FPaths::Combine(FPaths::AutomationTransientDir(), TEXT("DeformableRenderModel"), Name) +
      TEXT(".glb");
  FFileHelper::SaveArrayToFile(AssembleGlb(Json, MoveTemp(Bin)), *Path);
  return Path;
}

// The attributes of a test GLB, which must be readable. Deletes the GLB.
FRenderModelAttributes ReadTestGlb(FAutomationTestBase& Test, const FString& Path) {
  FRenderModelAttributes Attributes;
  FString Reason;
  const bool bRead = ReadRenderModelAttributes(Path, Attributes, Reason);
  IFileManager::Get().Delete(*Path);
  Test.TestTrue(*FString::Printf(TEXT("Read (%s)"), *Reason), bRead);
  return Attributes;
}

// The reason a test GLB can't be read. Deletes the GLB.
FString ReadFailureReason(FAutomationTestBase& Test, const FString& Path) {
  FRenderModelAttributes Attributes;
  FString Reason;
  const bool bRead = ReadRenderModelAttributes(Path, Attributes, Reason);
  IFileManager::Get().Delete(*Path);
  Test.TestFalse(TEXT("Read"), bRead);
  return Reason;
}
#endif // SUPERDEX_WITH_RUNTIME_MESH_IMPORT

} // namespace

#if SUPERDEX_WITH_RUNTIME_MESH_IMPORT

IMPLEMENT_SIMPLE_AUTOMATION_TEST(
    FSuperDexDeformableRenderModelReadsAccessorOrderTest,
    "SuperDexPhysics.DeformableRenderModel.ReadsAttributesInAccessorOrder",
    SUPERDEX_DEFORMABLE_RENDER_MODEL_TEST_FLAGS)

bool FSuperDexDeformableRenderModelReadsAccessorOrderTest::RunTest(const FString& Parameters) {
  const FRenderModelAttributes Attributes = ReadTestGlb(
      *this, WriteTestGlb(TEXT("UVsAndColors"), TEXT(R"(,"TEXCOORD_0":2,"COLOR_0":3)")));
  TestEqual(TEXT("Vertex count"), Attributes.NumVertices, 4);
  TestTrue(TEXT("Triangle indices"), Attributes.TriangleIndices == TriIndices);
  TestTrue(TEXT("UVs"), Attributes.UVs == ExpectedUVs());
  TestTrue(TEXT("Colors"), Attributes.Colors == ExpectedColors());
  TestEqual(TEXT("Reason"), CheckRenderModelLink(Attributes, MakeVisualMesh()), FString());
  return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(
    FSuperDexDeformableRenderModelNoUVsTest,
    "SuperDexPhysics.DeformableRenderModel.AConstantMaterialWithoutUVsIsLinked",
    SUPERDEX_DEFORMABLE_RENDER_MODEL_TEST_FLAGS)

bool FSuperDexDeformableRenderModelNoUVsTest::RunTest(const FString& Parameters) {
  const FRenderModelAttributes Attributes =
      ReadTestGlb(*this, WriteTestGlb(TEXT("NoUVs"), TEXT("")));
  TestTrue(TEXT("No UVs"), Attributes.UVs.IsEmpty());
  TestTrue(TEXT("No colors"), Attributes.Colors.IsEmpty());
  TestEqual(TEXT("Reason"), CheckRenderModelLink(Attributes, MakeVisualMesh()), FString());
  return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(
    FSuperDexDeformableRenderModelColorsWithoutUVsTest,
    "SuperDexPhysics.DeformableRenderModel.ReadsColorsWithoutUVs",
    SUPERDEX_DEFORMABLE_RENDER_MODEL_TEST_FLAGS)

bool FSuperDexDeformableRenderModelColorsWithoutUVsTest::RunTest(const FString& Parameters) {
  const FRenderModelAttributes Attributes =
      ReadTestGlb(*this, WriteTestGlb(TEXT("ColorsOnly"), TEXT(R"(,"COLOR_0":3)")));
  TestTrue(TEXT("No UVs"), Attributes.UVs.IsEmpty());
  TestTrue(TEXT("Colors"), Attributes.Colors == ExpectedColors());
  return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(
    FSuperDexDeformableRenderModelMultiplePrimitivesTest,
    "SuperDexPhysics.DeformableRenderModel.MultiplePrimitivesAreNotRead",
    SUPERDEX_DEFORMABLE_RENDER_MODEL_TEST_FLAGS)

bool FSuperDexDeformableRenderModelMultiplePrimitivesTest::RunTest(const FString& Parameters) {
  const FString Reason = ReadFailureReason(*this, WriteTestGlb(TEXT("TwoPrimitives"), TEXT(""), 2));
  TestTrue(
      *FString::Printf(TEXT("Reason: %s"), *Reason),
      Reason.Contains(TEXT("exactly one mesh primitive")));
  return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(
    FSuperDexDeformableRenderModelSecondUVSetTest,
    "SuperDexPhysics.DeformableRenderModel.ASecondUVSetIsNotRead",
    SUPERDEX_DEFORMABLE_RENDER_MODEL_TEST_FLAGS)

bool FSuperDexDeformableRenderModelSecondUVSetTest::RunTest(const FString& Parameters) {
  const FString Reason = ReadFailureReason(
      *this, WriteTestGlb(TEXT("SecondUVSet"), TEXT(R"(,"TEXCOORD_0":2,"TEXCOORD_1":2)")));
  TestTrue(*FString::Printf(TEXT("Reason: %s"), *Reason), Reason.Contains(TEXT("TEXCOORD_0")));
  return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(
    FSuperDexDeformableRenderModelMeshoptTest,
    "SuperDexPhysics.DeformableRenderModel.RequiredMeshoptIsNotRead",
    SUPERDEX_DEFORMABLE_RENDER_MODEL_TEST_FLAGS)

bool FSuperDexDeformableRenderModelMeshoptTest::RunTest(const FString& Parameters) {
  const FString Reason = ReadFailureReason(
      *this,
      WriteTestGlb(
          TEXT("RequiredMeshopt"),
          TEXT(""),
          1,
          TEXT(
              R"("extensionsUsed":["EXT_meshopt_compression"],)"
              R"("extensionsRequired":["EXT_meshopt_compression"],)")));
  TestTrue(
      *FString::Printf(TEXT("Reason: %s"), *Reason),
      Reason.Contains(TEXT("EXT_meshopt_compression")));
  return true;
}

#endif // SUPERDEX_WITH_RUNTIME_MESH_IMPORT

IMPLEMENT_SIMPLE_AUTOMATION_TEST(
    FSuperDexDeformableRenderModelNoVisualMeshTest,
    "SuperDexPhysics.DeformableRenderModel.NoVisualMeshIsNotLinked",
    SUPERDEX_DEFORMABLE_RENDER_MODEL_TEST_FLAGS)

bool FSuperDexDeformableRenderModelNoVisualMeshTest::RunTest(const FString& Parameters) {
  const FString Reason = CheckRenderModelLink(MakeAttributes(), FVisualMeshTopology{});
  TestTrue(*FString::Printf(TEXT("Reason: %s"), *Reason), Reason.Contains(TEXT("no visual mesh")));
  return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(
    FSuperDexDeformableRenderModelNotDrawnTest,
    "SuperDexPhysics.DeformableRenderModel.AVisualMeshThatIsNotDrawnIsNotLinked",
    SUPERDEX_DEFORMABLE_RENDER_MODEL_TEST_FLAGS)

bool FSuperDexDeformableRenderModelNotDrawnTest::RunTest(const FString& Parameters) {
  FVisualMeshTopology VisualMesh = MakeVisualMesh();
  VisualMesh.DrawnSource = EMochiRenderMeshSource::ContactSkin;
  const FString Reason = CheckRenderModelLink(MakeAttributes(), VisualMesh);
  TestTrue(
      *FString::Printf(TEXT("Reason: %s"), *Reason),
      Reason.Contains(TEXT("no deformation embedding")));
  return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(
    FSuperDexDeformableRenderModelFitDrawnMeshTest,
    "SuperDexPhysics.DeformableRenderModel.AttributesFitOnlyTheDrawnVisualMesh",
    SUPERDEX_DEFORMABLE_RENDER_MODEL_TEST_FLAGS)

bool FSuperDexDeformableRenderModelFitDrawnMeshTest::RunTest(const FString& Parameters) {
  using SuperDexDeformableRenderModel::CheckAttributesFitDrawnMesh;
  constexpr EMochiRenderMeshSource Visual = EMochiRenderMeshSource::Visual;
  TestEqual(TEXT("UVs only"), CheckAttributesFitDrawnMesh(Visual, 4, 4, 0), FString());
  TestEqual(TEXT("Colors only"), CheckAttributesFitDrawnMesh(Visual, 4, 0, 4), FString());
  TestTrue(
      TEXT("Mesh rebuilt with another vertex count"),
      CheckAttributesFitDrawnMesh(Visual, 5, 4, 4).Contains(TEXT("UV or color count")));
  TestTrue(
      TEXT("Surface drawn"),
      CheckAttributesFitDrawnMesh(EMochiRenderMeshSource::Surface, 4, 4, 4)
          .Contains(TEXT("not drawn")));
  return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(
    FSuperDexDeformableRenderModelVertexCountTest,
    "SuperDexPhysics.DeformableRenderModel.ADifferentVertexCountIsNotLinked",
    SUPERDEX_DEFORMABLE_RENDER_MODEL_TEST_FLAGS)

bool FSuperDexDeformableRenderModelVertexCountTest::RunTest(const FString& Parameters) {
  FRenderModelAttributes Attributes = MakeAttributes();
  Attributes.NumVertices = 3;
  const FString Reason = CheckRenderModelLink(Attributes, MakeVisualMesh());
  TestTrue(
      *FString::Printf(TEXT("Reason: %s"), *Reason),
      Reason.Contains(TEXT("has 3 vertices, but the visual mesh has 4")));
  return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(
    FSuperDexDeformableRenderModelAttributeCountTest,
    "SuperDexPhysics.DeformableRenderModel.ADifferentUVOrColorCountIsNotLinked",
    SUPERDEX_DEFORMABLE_RENDER_MODEL_TEST_FLAGS)

bool FSuperDexDeformableRenderModelAttributeCountTest::RunTest(const FString& Parameters) {
  FRenderModelAttributes ShortUVs = MakeAttributes();
  ShortUVs.UVs = ExpectedUVs();
  ShortUVs.UVs.Pop();
  FRenderModelAttributes ShortColors = MakeAttributes();
  ShortColors.Colors = ExpectedColors();
  ShortColors.Colors.Pop();
  for (const FRenderModelAttributes& Attributes : {ShortUVs, ShortColors}) {
    const FString Reason = CheckRenderModelLink(Attributes, MakeVisualMesh());
    TestTrue(
        *FString::Printf(TEXT("Reason: %s"), *Reason), Reason.Contains(TEXT("UV or color count")));
  }
  return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(
    FSuperDexDeformableRenderModelTrianglesTest,
    "SuperDexPhysics.DeformableRenderModel.ADifferentTriangleIsNotLinked",
    SUPERDEX_DEFORMABLE_RENDER_MODEL_TEST_FLAGS)

bool FSuperDexDeformableRenderModelTrianglesTest::RunTest(const FString& Parameters) {
  FRenderModelAttributes Attributes = MakeAttributes();
  Attributes.TriangleIndices[5] = 1;
  TestTrue(
      TEXT("Different indexed triangle"),
      CheckRenderModelLink(Attributes, MakeVisualMesh()).Contains(TEXT("triangles")));

  TArray<int32> Connectivity = VisualConnectivity;
  for (int32 i = 0; i < Connectivity.Num(); i += 3) {
    Swap(Connectivity[i], Connectivity[i + 1]);
  }
  FVisualMeshTopology VisualMesh = MakeVisualMesh();
  VisualMesh.Connectivity = Connectivity;
  TestEqual(
      TEXT("Global winding reversal"),
      CheckRenderModelLink(MakeAttributes(), VisualMesh),
      FString());
  Swap(Connectivity[0], Connectivity[1]);
  TestTrue(
      TEXT("Mixed winding changes"),
      CheckRenderModelLink(MakeAttributes(), VisualMesh).Contains(TEXT("triangles")));

  Attributes = MakeAttributes();
  Attributes.TriangleIndices.Pop();
  Connectivity = VisualConnectivity;
  Connectivity.Pop();
  VisualMesh.Connectivity = Connectivity;
  TestTrue(
      TEXT("Incomplete triangle"),
      CheckRenderModelLink(Attributes, VisualMesh).Contains(TEXT("triangles")));
  return true;
}

#if SUPERDEX_WITH_RUNTIME_MESH_IMPORT
IMPLEMENT_SIMPLE_AUTOMATION_TEST(
    FSuperDexDeformableRenderModelComponentSelectionTest,
    "SuperDexPhysics.DeformableRenderModel.ComponentMeshSelection",
    (EAutomationTestFlags_ApplicationContextMask | EAutomationTestFlags::EngineFilter))

bool FSuperDexDeformableRenderModelComponentSelectionTest::RunTest(const FString& Parameters) {
  const FString Path = WriteTestGlb(TEXT("ComponentSelection"), TEXT(""));
  UMochiModel* Model = NewObject<UMochiModel>();
  for (UMochiDeformableMeshComponent* Component : TArray<UMochiDeformableMeshComponent*>{
           NewObject<UMochiSoftMeshComponent>(),
           NewObject<UMochiShellMeshComponent>(),
           NewObject<UMochiRodMeshComponent>()}) {
    Component->Model = Model;
    Component->SetExistingMochiActorHandle(mochi::ActorHandle(1));
    FString Reason;
    TestFalse(TEXT("No scene for the existing actor"), Component->LinkRenderModel(Path, Reason));
    // Choosing the actor must fail here, not try the unrelated Model.
    TestTrue(*Reason, Reason.Contains(TEXT("Mochi scene is unavailable")));
    TestTrue(TEXT("Inactive model retained"), Component->Model == Model);
  }
  IFileManager::Get().Delete(*Path);
  return true;
}
#endif // SUPERDEX_WITH_RUNTIME_MESH_IMPORT

#undef SUPERDEX_DEFORMABLE_RENDER_MODEL_TEST_FLAGS

#endif // WITH_DEV_AUTOMATION_TESTS
