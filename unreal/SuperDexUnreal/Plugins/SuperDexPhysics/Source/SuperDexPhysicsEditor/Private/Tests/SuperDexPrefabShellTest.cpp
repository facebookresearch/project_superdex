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

#include "MochiAssets.h"
#include "MochiShellMeshComponent.h"
#include "SuperDexImportUtils.h"
#include "SuperDexPrefabImporter.h"

#include "Engine/Blueprint.h"
#include "Engine/SCS_Node.h"
#include "Engine/SimpleConstructionScript.h"
#include "HAL/FileManager.h"
#include "Misc/AutomationTest.h"
#include "Misc/FileHelper.h"
#include "Misc/Guid.h"
#include "Misc/Paths.h"
#include "Misc/ScopeExit.h"
#include "UObject/StrongObjectPtr.h"

#if WITH_DEV_AUTOMATION_TESTS

namespace {

// Writes source as a prefab and imports it as a Blueprint, returning the Blueprint.
UBlueprint* ImportShellTestPrefab(
    FAutomationTestBase& test,
    const FString& name,
    const FString& path,
    const mochi::prefab::ScenePrefab& source,
    TStrongObjectPtr<USuperDexPrefab>& outPrefab) {
  mochi::ErrorLog error;
  mochi::prefab::SaveToJsonFile(source, TCHAR_TO_UTF8(*path), error);
  if (!test.TestTrue(TEXT("Write prefab"), error.IsOK())) {
    return nullptr;
  }
  outPrefab.Reset(FSuperDexPrefabImporter::CreatePrefabAsset(TEXT("/Temp/") + name, name));
  FSuperDexImportSession session;
  FSuperDexPrefabImporter importer(session);
  if (!test.TestTrue(
          TEXT("Import"),
          importer.Import(outPrefab.Get(), path, ESuperDexPrefabImportMode::Blueprint))) {
    return nullptr;
  }
  return outPrefab->GeneratedBlueprint.LoadSynchronous();
}

} // namespace

IMPLEMENT_SIMPLE_AUTOMATION_TEST(
    FSuperDexPrefabShellTest,
    "SuperDexPhysics.Prefab.ImportsShellActor",
    EAutomationTestFlags_ApplicationContextMask | EAutomationTestFlags::EngineFilter)

bool FSuperDexPrefabShellTest::RunTest(const FString& Parameters) {
  const FString name = TEXT("Shell_") + FGuid::NewGuid().ToString(EGuidFormats::Digits);
  const FString dir = FPaths::ConvertRelativePathToFull(FPaths::AutomationTransientDir());
  const FString path = FPaths::Combine(dir, name + TEXT(".superdex_prefab"));
  const FString shapePath = FPaths::Combine(dir, name + TEXT("_sheet.mochi.json"));
  ON_SCOPE_EXIT {
    IFileManager::Get().Delete(*path);
    IFileManager::Get().Delete(*shapePath);
  };
  if (!TestTrue(
          TEXT("Write shape"),
          FFileHelper::SaveStringToFile(
              TEXT(R"({"element_size": 3, "coordinates": [0, 0, 0, 0.1, 0, 0, 0, 0.1, 0], )")
                  TEXT(R"("connectivity": [0, 1, 2]})"),
              *shapePath))) {
    return false;
  }

  mochi::prefab::ScenePrefab source;
  auto& shell = source.actors.shell.push_back();
  shell.name = "Sheet";
  shell.shapeFile = TCHAR_TO_UTF8(*(TEXT("./") + FPaths::GetCleanFilename(shapePath)));
  shell.layer = "Cloth";
  shell.scale = {2_r, 2_r, 2_r};
  shell.translation = {0_r, 0_r, 1_r};
  shell.material.arealDensity = 0.5_r;
  shell.material.membraneStrainStiffeningScale = 10_r;
  shell.pointCloudCollider.radius = 0.01_r;
  shell.pointCloudCollider.selfContact = true;
  shell.pointCloudCollider.colliderTriangleElementType = mochi::ActorBoundaryElementType::P1Q3;
  TStrongObjectPtr<USuperDexPrefab> prefab;
  UBlueprint* blueprint = ImportShellTestPrefab(*this, name, path, source, prefab);
  if (!TestNotNull(TEXT("Blueprint"), blueprint)) {
    return false;
  }

  const UMochiShellMeshComponent* component = nullptr;
  for (const USCS_Node* node : blueprint->SimpleConstructionScript->GetAllNodes()) {
    if (const auto* shellComponent = Cast<UMochiShellMeshComponent>(node->ComponentTemplate)) {
      component = shellComponent;
    }
  }
  if (!TestNotNull(TEXT("Shell component"), component)) {
    return false;
  }
  TestNotNull(TEXT("Model"), component->Model);
  TestEqual(TEXT("Layer"), component->Layer, FName(TEXT("Cloth")));
  TestEqual(TEXT("Scale"), component->GetRelativeScale3D(), FVector(2.0));
  TestEqual(TEXT("Location [cm]"), component->GetRelativeLocation(), FVector(0.0, 0.0, 100.0));
  TestEqual(TEXT("Radius scales with the actor [m]"), component->PointCloudRadius, 0.02f);
  TestTrue(TEXT("Self contact"), component->bPointCloudSelfContact);
  TestTrue(
      TEXT("Collider triangle element type"),
      component->PointCloudColliderTriangleElementType ==
          TOptional<EMochiActorBoundaryElementType>(EMochiActorBoundaryElementType::P1Q3));
  if (!TestNotNull(TEXT("Shell material params"), component->ShellMaterialParams)) {
    return false;
  }
  TestEqual(TEXT("Areal density"), component->ShellMaterialParams->ArealDensity, 0.5f);
  TestEqual(
      TEXT("Strain stiffening"),
      component->ShellMaterialParams->MembraneStrainStiffeningScale,
      10.0f);
  return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(
    FSuperDexPrefabShellScaleTest,
    "SuperDexPhysics.Prefab.RejectsNonUniformPointCloudShellScale",
    EAutomationTestFlags_ApplicationContextMask | EAutomationTestFlags::EngineFilter)

bool FSuperDexPrefabShellScaleTest::RunTest(const FString& Parameters) {
  for (const mochi::ColliderType collider :
       {mochi::ColliderType::PointCloud, mochi::ColliderType::Auto}) {
    const FString name = TEXT("ShellScale_") + FGuid::NewGuid().ToString(EGuidFormats::Digits);
    const FString path = FPaths::ConvertRelativePathToFull(
        FPaths::Combine(FPaths::AutomationTransientDir(), name + TEXT(".superdex_prefab")));
    ON_SCOPE_EXIT {
      IFileManager::Get().Delete(*path);
    };
    mochi::prefab::ScenePrefab source;
    auto& shell = source.actors.shell.push_back();
    shell.name = "InvalidShell";
    shell.shapeFile = "missing.mochi.h5";
    shell.scale = {1_r, 2_r, 1_r};
    shell.colliderType = collider;
    AddExpectedError(
        TEXT("must be uniform by absolute value"), EAutomationExpectedErrorFlags::Contains, 1);
    TStrongObjectPtr<USuperDexPrefab> prefab;
    UBlueprint* blueprint = ImportShellTestPrefab(*this, name, path, source, prefab);
    if (!TestNotNull(TEXT("Blueprint"), blueprint)) {
      return false;
    }
    TestEqual(
        TEXT("The invalid shell is skipped before loading its missing shape"),
        blueprint->SimpleConstructionScript->GetAllNodes().Num(),
        1);
  }
  return true;
}

#endif // WITH_DEV_AUTOMATION_TESTS
