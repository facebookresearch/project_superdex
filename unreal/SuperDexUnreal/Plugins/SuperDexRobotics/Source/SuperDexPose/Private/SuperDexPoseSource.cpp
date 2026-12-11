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

#include "SuperDexPoseSource.h"

#include "UObject/PropertyTag.h"
#include "UObject/UObjectHash.h"
#include "UObject/UnrealNames.h"

FSuperDexPoseSourceId::FSuperDexPoseSourceId(TSubclassOf<USuperDexPoseSource> Class)
    : FSuperDexPoseSourceId(Class.Get()) {}

FSuperDexPoseSourceId::FSuperDexPoseSourceId(const UClass* Class)
    : Name(Class != nullptr ? Class->GetFName() : NAME_None) {}

bool FSuperDexPoseSourceId::SerializeFromMismatchedTag(
    const FPropertyTag& Tag,
    FStructuredArchive::FSlot Slot) {
  static const FName ClassPropertyType(TEXT("ClassProperty"));
  static const FName ObjectPropertyType(TEXT("ObjectProperty"));
  if (Tag.Type != ClassPropertyType && Tag.Type != ObjectPropertyType) {
    return false;
  }
  UObject* Object = nullptr;
  Slot << Object;
  UClass* LoadedClass = Cast<UClass>(Object);
  Name = LoadedClass != nullptr && LoadedClass->IsChildOf(USuperDexPoseSource::StaticClass())
      ? LoadedClass->GetFName()
      : NAME_None;
  return true;
}

USuperDexPoseSource::USuperDexPoseSource() {}

USuperDexPoseSource::~USuperDexPoseSource() {}

bool USuperDexPoseSource::GetPose(const ESuperDexHandedness Handedness, FSuperDexPose& OutPose) {
  unimplemented();
  return false;
}

UMochiArticulationBase* USuperDexPoseSource::GetBot(const ESuperDexHandedness Handedness) const {
  return nullptr;
}

bool USuperDexPoseSource::ShouldCreatePoseSource(UWorld* World) const {
  return true;
}

TArray<FName> USuperDexPoseSource::GetInstanceNames() const {
  return {GetClass()->GetFName()};
}

FSuperDexPoseSourceId USuperDexPoseSource::GetSourceId() const {
  return FSuperDexPoseSourceId(InstanceName);
}

TArray<FString> USuperDexPoseSource::GetPoseSourceNameOptions() {
  TArray<FString> Options;
  TArray<UClass*> Classes;
  GetDerivedClasses(USuperDexPoseSource::StaticClass(), Classes, true);
  for (UClass* Class : Classes) {
    if (Class->HasAnyClassFlags(CLASS_Abstract)) {
      continue;
    }
    for (const FName Name : GetDefault<USuperDexPoseSource>(Class)->GetInstanceNames()) {
      if (!Name.IsNone()) {
        Options.AddUnique(Name.ToString());
      }
    }
  }
  Options.Sort();
  Options.Insert(FName(NAME_None).ToString(), 0);
  return Options;
}

void USuperDexPoseSource::Deinitialize() {}

void USuperDexPoseSource::Initialize() {}
