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

#include "SuperDexPlayerPawnPoseSource.h"
#include "SuperDexPoseSource.h"
#include "Tests/SuperDexPoseSourceIdTestTypes.h"

#include "Misc/AutomationTest.h"
#include "Serialization/MemoryReader.h"
#include "Serialization/MemoryWriter.h"
#include "Serialization/ObjectAndNameAsStringProxyArchive.h"

#if WITH_DEV_AUTOMATION_TESTS

IMPLEMENT_SIMPLE_AUTOMATION_TEST(
    FSuperDexPoseSourceIdMigrationTest,
    "SuperDex.Robotics.Pose.PoseSourceIdMigration",
    EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)

bool FSuperDexPoseSourceIdMigrationTest::RunTest(const FString& Parameters) {
  // A SuperDexPlayerStart saved with pose source classes loads them as ids of their first instance:
  // save class properties and load them as ids, through the tagged property serialization that
  // loads them from a map.
  UClass* const SourceClass = USuperDexPlayerPawnPoseSource::StaticClass();
  auto* Old = NewObject<USuperDexPoseSourceIdTestOld>();
  Old->PoseSource = SourceClass;
  Old->PoseSources = {SourceClass, nullptr, USuperDexPoseSource::StaticClass()};
  TArray<uint8> Bytes;
  FMemoryWriter Writer(Bytes, true);
  FObjectAndNameAsStringProxyArchive WriterProxy(Writer, false);
  Old->GetClass()->SerializeTaggedProperties(
      WriterProxy, reinterpret_cast<uint8*>(Old), Old->GetClass(), nullptr);

  auto* New = NewObject<USuperDexPoseSourceIdTestNew>();
  New->PoseSources = {FSuperDexPoseSourceId(FName(TEXT("Stale")))};
  FMemoryReader Reader(Bytes, true);
  FObjectAndNameAsStringProxyArchive ReaderProxy(Reader, true);
  New->GetClass()->SerializeTaggedProperties(
      ReaderProxy, reinterpret_cast<uint8*>(New), New->GetClass(), nullptr);
  TestTrue(TEXT("A class loads as an id"), New->PoseSource == FSuperDexPoseSourceId(SourceClass));
  if (TestEqual(TEXT("An array of classes loads as ids"), New->PoseSources.Num(), 3)) {
    TestTrue(TEXT("Array: class"), New->PoseSources[0] == FSuperDexPoseSourceId(SourceClass));
    TestFalse(TEXT("Array: none"), New->PoseSources[1].IsSet());
    TestTrue(
        TEXT("Array: abstract class"),
        New->PoseSources[2] == FSuperDexPoseSourceId(USuperDexPoseSource::StaticClass()));
  }
  return true;
}

#endif // WITH_DEV_AUTOMATION_TESTS
