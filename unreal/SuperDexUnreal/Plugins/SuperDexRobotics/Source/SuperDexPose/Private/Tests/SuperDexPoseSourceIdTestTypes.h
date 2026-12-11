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
#include "SuperDexPoseSource.h"

#include "SuperDexPoseSourceIdTestTypes.generated.h"

/** Pose source references as SuperDexPlayerStart saved them before instances: classes. */
UCLASS(Transient, HideDropdown)
class USuperDexPoseSourceIdTestOld : public UObject {
  GENERATED_BODY()

 public:
  UPROPERTY()
  TSubclassOf<USuperDexPoseSource> PoseSource;

  UPROPERTY()
  TArray<TSubclassOf<USuperDexPoseSource>> PoseSources;
};

/** The same references as ids (FSuperDexPoseSourceId), under the same names. */
UCLASS(Transient, HideDropdown)
class USuperDexPoseSourceIdTestNew : public UObject {
  GENERATED_BODY()

 public:
  UPROPERTY()
  FSuperDexPoseSourceId PoseSource;

  UPROPERTY()
  TArray<FSuperDexPoseSourceId> PoseSources;
};
