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

#include "MochiDynamicMeshUtil.h"
#include "MochiModel.h"
#include "MochiRodMeshComponent.h"
#include "MochiShellMeshComponent.h"
#include "MochiSoftMeshComponent.h"

#include "DynamicMesh/DynamicMesh3.h"
#include "Engine/Engine.h"
#include "Engine/GameInstance.h"
#include "Engine/World.h"
#include "Misc/AutomationTest.h"
#include "Misc/ScopeExit.h"

#include <mochi_core/geometry/model_data.h>
#include <mochi_physics/mochi_physics_experimental.h>

#if WITH_DEV_AUTOMATION_TESTS

using UE::Geometry::FDynamicMesh3;

#if WITH_EDITOR
namespace {

// Coordinates are in a Mochi model file's frame and units [m].
UMochiModel* MakeModel(mochi::ModelData const& Data) {
  UMochiModel* Model = NewObject<UMochiModel>(GetTransientPackage());
  // The import transform UMochiModelFactory gives Mochi model files.
  Model->SetImportTransform(
      FTransform{
          FRotator{UE::Math::TQuat<double>(0.5, 0.5, 0.5, 0.5)},
          FVector{0.0, 0.0, 0.0},
          FVector{1.0, 1.0, -1.0}});
  Model->ModelData = ToUnreal(Data);
  return Model;
}

UMochiModel* MakeMeshModel(
    int NodesPerElement,
    std::initializer_list<mochi::real> Coordinates,
    std::initializer_list<int> Connectivity) {
  mochi::ModelData Data;
  Data.mesh.emplace();
  Data.mesh->nodesPerElement = NodesPerElement;
  Data.mesh->coordinates = Coordinates;
  Data.mesh->connectivity = Connectivity;
  return MakeModel(Data);
}

UMochiModel* MakeRodModel(int NumNodes, int NumCrossSectionSegments) {
  TArray<mochi::Real3> Nodes;
  for (int i = 0; i < NumNodes; ++i) {
    Nodes.Add(mochi::Real3{mochi::real(0.1) * i, mochi::real(0), mochi::real(0)});
  }
  mochi::ErrorAssert Error;
  return MakeModel(
      mochi::experimental::GenerateTubularRodModelData(
          mochi::Span<mochi::Real3 const>(Nodes.GetData(), Nodes.Num()),
          {},
          mochi::real(0.01),
          NumCrossSectionSegments,
          false,
          Error));
}

struct FMeshState {
  int32 NumVertices = 0;
  int32 NumTriangles = 0;
  FVector3d Vertex0 = FVector3d::ZeroVector;
};

FMeshState GetMeshState(const UDynamicMeshComponent& Component) {
  FMeshState State;
  Component.ProcessMesh([&State](const FDynamicMesh3& Mesh) {
    const FVector3d Vertex0 = Mesh.IsVertex(0) ? Mesh.GetVertex(0) : FVector3d::ZeroVector;
    State = {Mesh.MaxVertexID(), Mesh.TriangleCount(), Vertex0};
  });
  return State;
}

FProperty* FindComponentProperty(FName Name) {
  return FindFProperty<FProperty>(UMochiDeformableMeshComponent::StaticClass(), Name);
}

// Assigns Model as the editor does, which also re-registers the component around the change.
void EditModel(UMochiDeformableMeshComponent& Component, UMochiModel* NewModel) {
  FProperty* Property =
      FindComponentProperty(GET_MEMBER_NAME_CHECKED(UMochiDeformableMeshComponent, Model));
  Component.PreEditChange(Property);
  Component.Model = NewModel;
  FPropertyChangedEvent Event(Property, EPropertyChangeType::ValueSet);
  Component.PostEditChangeProperty(Event);
}

template <typename ComponentType>
ComponentType& AddComponent(UWorld& World, UMochiModel* Model) {
  AActor* Actor = World.SpawnActor<AActor>();
  ComponentType* Component = NewObject<ComponentType>(Actor);
  Component->Model = Model;
  Actor->SetRootComponent(Component);
  Actor->AddInstanceComponent(Component);
  Component->RegisterComponent();
  return *Component;
}

// Checks that SetModel replaces ModelA by ModelB, of another vertex count, only while Component
// has no Mochi actor, and that no Model or existing-actor change, nor re-registration, repopulates
// a mesh with an actor.
void TestModelLock(
    FAutomationTestBase& Test,
    const TCHAR* Name,
    UMochiDeformableMeshComponent& Component,
    UMochiModel* ModelA,
    UMochiModel* ModelB,
    TFunctionRef<void(UMochiModel*)> SetModel) {
  const auto Describe = [Name](const TCHAR* What) {
    return FString::Printf(TEXT("%s: %s"), Name, What);
  };
  const auto TestMeshState = [&](const TCHAR* What, const FMeshState& Expected) {
    const FMeshState State = GetMeshState(Component);
    Test.TestEqual(Describe(What) + TEXT(" vertices"), State.NumVertices, Expected.NumVertices);
    Test.TestEqual(Describe(What) + TEXT(" triangles"), State.NumTriangles, Expected.NumTriangles);
    Test.TestEqual(Describe(What) + TEXT(" vertex 0"), State.Vertex0, Expected.Vertex0);
  };
  const FMeshState StateA = GetMeshState(Component);
  Test.TestTrue(Describe(TEXT("preview populated")), StateA.NumVertices > 0);
  SetModel(ModelB);
  const FMeshState StateB = GetMeshState(Component);
  Test.TestNotEqual(
      Describe(TEXT("preview follows Model")), StateB.NumVertices, StateA.NumVertices);
  SetModel(ModelA);
  TestMeshState(TEXT("restored preview"), StateA);

  // As EnsureMochiActor does for constraints, before BeginPlay.
  Component.CreateMochiActor();
  UMochiActorObject* const ActorObject = Component.GetMochiActor();
  if (!Test.TestNotNull(Describe(TEXT("Mochi actor created")), ActorObject)) {
    return;
  }
  // Stands in for a simulation update, which repopulating the mesh would discard.
  Component.EditMesh([](FDynamicMesh3& Mesh) { Mesh.SetVertex(0, FVector3d(1234, 5678, 9)); });
  const FMeshState Simulated = GetMeshState(Component);

  Test.TestFalse(
      Describe(TEXT("Model locked in Details")),
      Component.CanEditChange(
          FindComponentProperty(GET_MEMBER_NAME_CHECKED(UMochiDeformableMeshComponent, Model))));
  Test.TestTrue(
      Describe(TEXT("other properties editable")),
      Component.CanEditChange(FindComponentProperty(
          GET_MEMBER_NAME_CHECKED(UMochiDeformableMeshComponent, bHasGravity))));
  for (UMochiModel* Rejected : {ModelB, static_cast<UMochiModel*>(nullptr)}) {
    EditModel(Component, Rejected);
    Test.TestTrue(Describe(TEXT("edited Model restored")), Component.Model == ModelA);
    TestMeshState(TEXT("mesh after rejected edit"), Simulated);
  }
  // An undo restores Model by serialization, without PreEditChange(Model).
  Component.PreEditUndo();
  Component.Model = ModelB;
  Component.PostEditUndo();
  Test.TestTrue(Describe(TEXT("undone Model restored")), Component.Model == ModelA);
  TestMeshState(TEXT("mesh after rejected undo"), Simulated);
  SetModel(ModelB);
  Test.TestTrue(Describe(TEXT("Model kept")), Component.Model == ModelA);
  TestMeshState(TEXT("mesh after rejected change"), Simulated);
  Component.SetExistingMochiActorHandle(mochi::ActorHandle(1));
  Test.TestFalse(
      Describe(TEXT("existing actor handle rejected")), Component.HasExistingMochiActor());
  Component.ReregisterComponent();
  TestMeshState(TEXT("mesh after re-registration"), Simulated);
  Test.TestTrue(Describe(TEXT("Mochi actor kept")), Component.GetMochiActor() == ActorObject);

  // As EndPlay does.
  Component.DestroyMochiActor();
  SetModel(ModelB);
  TestMeshState(TEXT("preview after actor destroyed"), StateB);
}

TFunction<void(UMochiModel*)> EditModelOf(UMochiDeformableMeshComponent& Component) {
  return [&Component](UMochiModel* Model) { EditModel(Component, Model); };
}

} // namespace

IMPLEMENT_SIMPLE_AUTOMATION_TEST(
    FMochiDeformableModelLockTest,
    "SuperDexPhysics.Deformables.ModelLock",
    EAutomationTestFlags_ApplicationContextMask | EAutomationTestFlags::EngineFilter)

bool FMochiDeformableModelLockTest::RunTest(const FString& Parameters) {
  UGameInstance* GameInstance = NewObject<UGameInstance>(GEngine);
  GameInstance->InitializeStandalone();
  UWorld* World = GameInstance->GetWorld();
  ON_SCOPE_EXIT {
    GameInstance->Shutdown();
    GEngine->DestroyWorldContext(World);
    World->DestroyWorld(false);
  };

  // Five rejected changes for each of the four components below.
  AddExpectedMessage(
      TEXT("can't change while its Mochi actor exists"),
      ELogVerbosity::Warning,
      EAutomationExpectedMessageFlags::Contains,
      20);

  constexpr mochi::real L = mochi::real(0.1);
  {
    UMochiModel* ModelA = MakeRodModel(3, 8);
    UMochiModel* ModelB = MakeRodModel(5, 6);
    UMochiRodMeshComponent& Component = AddComponent<UMochiRodMeshComponent>(*World, ModelA);
    TestModelLock(*this, TEXT("Rod"), Component, ModelA, ModelB, EditModelOf(Component));
  }
  {
    UMochiModel* ModelA =
        MakeMeshModel(3, {0, 0, 0, L, 0, 0, L, L, 0, 0, L, 0}, {0, 1, 2, 0, 2, 3});
    UMochiModel* ModelB = MakeMeshModel(
        3, {0, 0, 0, L, 0, 0, 0, L, 0, L, L, 0, 0, 2 * L, 0}, {0, 1, 2, 1, 3, 2, 2, 3, 4});
    UMochiShellMeshComponent& Component = AddComponent<UMochiShellMeshComponent>(*World, ModelA);
    TestModelLock(*this, TEXT("Shell"), Component, ModelA, ModelB, EditModelOf(Component));
  }
  {
    UMochiModel* ModelA = MakeMeshModel(4, {0, 0, 0, L, 0, 0, 0, L, 0, 0, 0, L}, {0, 1, 2, 3});
    UMochiModel* ModelB =
        MakeMeshModel(4, {0, 0, 0, L, 0, 0, 0, L, 0, 0, 0, L, L, L, L}, {0, 1, 2, 3, 1, 2, 3, 4});
    UMochiSoftMeshComponent& Edited = AddComponent<UMochiSoftMeshComponent>(*World, ModelA);
    TestModelLock(*this, TEXT("Soft edit"), Edited, ModelA, ModelB, EditModelOf(Edited));
    UMochiSoftMeshComponent& Set = AddComponent<UMochiSoftMeshComponent>(*World, ModelA);
    TestModelLock(*this, TEXT("Soft setter"), Set, ModelA, ModelB, [&Set](UMochiModel* Model) {
      Set.SetMochiModel(Model);
    });
  }
  return true;
}
#endif // WITH_EDITOR

IMPLEMENT_SIMPLE_AUTOMATION_TEST(
    FMochiQueryLayoutTest,
    "SuperDexPhysics.Deformables.QueryLayout",
    EAutomationTestFlags_ApplicationContextMask | EAutomationTestFlags::SmokeFilter)

bool FMochiQueryLayoutTest::RunTest(const FString& Parameters) {
  const TArray<mochi::real> Positions = {0, 0, 0, 1, 0, 0, 1, 1, 0};
  const TArray<mochi::real> Normals = {0, 0, 1, 0, 0, 1, 0, 0, 1};
  const FVector3d Unset(100, 100, 100);
  const auto MakeMesh = [&Unset](int NumVertices) {
    FDynamicMesh3 Mesh;
    Mesh.EnableVertexNormals(FVector3f::UnitZ());
    for (int i = 0; i < NumVertices; ++i) {
      Mesh.AppendVertex(Unset);
    }
    return Mesh;
  };
  const auto UpdateMesh = [](FDynamicMesh3& Mesh,
                             const TArray<mochi::real>& QueryPositions,
                             const TArray<mochi::real>& QueryNormals,
                             bool bUseNormals = true) {
    return UpdateDynamicMeshFromMochiQuery(
        QueryPositions, QueryNormals, bUseNormals, false, FVector::OneVector, Mesh);
  };

  FDynamicMesh3 Matching = MakeMesh(3);
  TestTrue(TEXT("Matching layout updates"), UpdateMesh(Matching, Positions, Normals));
  TestNotEqual(TEXT("Matching vertex moved"), Matching.GetVertex(0), Unset);

  FDynamicMesh3 Empty;
  TestTrue(TEXT("Empty mesh matches empty query"), UpdateMesh(Empty, {}, {}));

  FDynamicMesh3 Larger = MakeMesh(4);
  TestFalse(TEXT("Fewer positions than vertices"), UpdateMesh(Larger, Positions, Normals));
  TestEqual(TEXT("Larger mesh unchanged"), Larger.GetVertex(0), Unset);

  FDynamicMesh3 Smaller = MakeMesh(2);
  TestFalse(TEXT("More positions than vertices"), UpdateMesh(Smaller, Positions, Normals));
  TestEqual(TEXT("Smaller mesh unchanged"), Smaller.GetVertex(0), Unset);

  FDynamicMesh3 NoNormals = MakeMesh(3);
  TestFalse(TEXT("Missing normals"), UpdateMesh(NoNormals, Positions, {}));
  TestEqual(TEXT("Mesh missing normals unchanged"), NoNormals.GetVertex(0), Unset);
  TestTrue(TEXT("Normals unused"), UpdateMesh(NoNormals, Positions, {}, false));

  FDynamicMesh3 Sparse = MakeMesh(4);
  Sparse.RemoveVertex(3);
  TestFalse(TEXT("Removed vertex"), UpdateMesh(Sparse, Positions, Normals));
  TestEqual(TEXT("Sparse mesh unchanged"), Sparse.GetVertex(0), Unset);
  return true;
}

#endif // WITH_DEV_AUTOMATION_TESTS
