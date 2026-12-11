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

#include "SuperDexPoseSubsystem.h"
#include "SuperDexPoseFunctionLibrary.h"
#include "SuperDexPoseModule.h"

#include "Algo/Sort.h"
#include "Kismet/GameplayStatics.h"
#include "Misc/ScopeLock.h"
#include "MochiArticulationBase.h"

USuperDexPoseSubsystem::USuperDexPoseSubsystem() {}

void USuperDexPoseSubsystem::RegisterThisThreadForCaching(
    uint32 Priority,
    std::function<double()> GetCacheKeyCallback) {
  uint32 ThreadId = FPlatformTLS::GetCurrentThreadId();
  if (ThreadIdToRegisteredThreadInfoMap.Contains(ThreadId)) {
    UE_LOG(
        LogSuperDexPose,
        Error,
        TEXT("RegisterThisThreadForCaching: thread %u is already registered; ignoring."),
        ThreadId);
    return;
  }
  ThreadInfoForCaching& Info = ThreadIdToRegisteredThreadInfoMap.FindOrAdd(ThreadId);
  Info.ThreadId = ThreadId;
  Info.Priority = Priority;
  Info.GetCacheKeyCallback = GetCacheKeyCallback;
  {
    FScopeLock Lock1(&UnregisteredThreadsLock);
    int32 NumRemoved = UnregisteredThreadIds.Remove(ThreadId);
    if (NumRemoved > 0) {
      UE_LOG(
          LogSuperDexPose,
          Error,
          TEXT(
              "GetPose: Previously unregistered thread [%d] has been registered."
              " To properly make use of the system please register a thread before calling GetPose() on it."),
          ThreadId);
    }
  }
}

uint32 USuperDexPoseSubsystem::GetHighestPriorityLastCalledWithin(
    USuperDexPoseSourceAndCache* SourceAndCache,
    double CurrentTime,
    double WithinDeltaSecondsAgo) {
  uint32 HighestPriority = 0;
  for (TPair<uint32, double> Kv : SourceAndCache->PriorityToLastRequestTimeMap) {
    if (Kv.Key > HighestPriority) {
      if (CurrentTime - Kv.Value < WithinDeltaSecondsAgo) {
        HighestPriority = Kv.Key;
      }
    }
  }
  return HighestPriority;
}

namespace SuperDexPoseSubsystemInternal {
inline double GetAccurateRealTime() {
  int Seconds;
  double PartialSeconds;
  UGameplayStatics::GetAccurateRealTime(Seconds, PartialSeconds);
  double CurrentTime = Seconds + PartialSeconds;
  return CurrentTime;
}

// Whether a pose a source reported for a hand is on a bot, and on the source's bot if it has one.
inline bool IsPoseOnSourceBot(
    const USuperDexPoseSource& Source,
    ESuperDexHandedness Handedness,
    const FSuperDexPose& Pose) {
  const UMochiArticulationBase* SourceBot = Source.GetBot(Handedness);
  return USuperDexPoseFunctionLibrary::IsSuperDexPoseOnBot(Pose) &&
      (SourceBot == nullptr || Pose.Bot == SourceBot);
}
} // namespace SuperDexPoseSubsystemInternal

USuperDexPoseSourceAndCache* USuperDexPoseSubsystem::FindSourceAndCache(
    const FSuperDexPoseSourceId& PoseSource) const {
  if (!PoseSource.IsSet()) {
    return nullptr;
  }
  FScopeLock Lock(&MapLock);
  USuperDexPoseSourceAndCache* const* Found = PoseSourceAndCacheMap.Find(PoseSource.Name);
  if (Found == nullptr) {
    if (const FName* First = ClassNameToFirstInstanceName.Find(PoseSource.Name)) {
      Found = PoseSourceAndCacheMap.Find(*First);
    }
  }
  return Found != nullptr ? *Found : nullptr;
}

bool USuperDexPoseSubsystem::GetPose(
    TSubclassOf<USuperDexPoseSource> PoseSourceClass,
    ESuperDexHandedness Handedness,
    FSuperDexPose& OutPose) {
  return GetPoseFromSource(FSuperDexPoseSourceId(PoseSourceClass), Handedness, OutPose);
}

bool USuperDexPoseSubsystem::GetPoseFromSource(
    const FSuperDexPoseSourceId& PoseSource,
    ESuperDexHandedness Handedness,
    FSuperDexPose& OutPose) {
  if (!PoseSource.IsSet()) {
    return false;
  }
  uint8 HandednessInt = static_cast<uint8>(Handedness);
  if ((HandednessInt < 0) || (Handedness >= ESuperDexHandedness::Count)) {
    return false; // false if invalid chirality used
  }

  // Get access to the cache for this hand pose (MapLock is held only to find it)
  USuperDexPoseSourceAndCache* SourceAndCache = FindSourceAndCache(PoseSource);
  if (SourceAndCache == nullptr) {
    ReportMissingPoseSource(PoseSource);
    return false;
  }

  // Get cache and thread priorities
  uint32 ThreadId = FPlatformTLS::GetCurrentThreadId();
  bool bHasNecessaryThread = (SourceAndCache->Source->GetNecessaryThreadId() != InvalidThreadId);
  bool bIsNecessaryThread = (SourceAndCache->Source->GetNecessaryThreadId() == ThreadId);
  double CurrentTime = SuperDexPoseSubsystemInternal::GetAccurateRealTime();
  uint32 PriorityNeededToUpdateCache = bHasNecessaryThread
      ? SourceNecessaryThreadPriority
      : GetHighestPriorityLastCalledWithin(
            SourceAndCache, CurrentTime, PriorityCacheHoldDurationSeconds);

  ThreadInfoForCaching const* Info = ThreadIdToRegisteredThreadInfoMap.Find(ThreadId);
  uint32 ThisThreadPriority = bIsNecessaryThread ? SourceNecessaryThreadPriority : 0;
  if (Info != nullptr) {
    if (!bIsNecessaryThread) {
      ThisThreadPriority = Info->Priority;
    }
    double& LastAccessTime =
        SourceAndCache->PriorityToLastRequestTimeMap.FindOrAdd(ThisThreadPriority);
    LastAccessTime = CurrentTime;
  } else {
    FScopeLock Lock2(&UnregisteredThreadsLock);
    if (!UnregisteredThreadIds.Contains(ThreadId)) {
      UE_LOG(
          LogSuperDexPose,
          Error,
          TEXT(
              "GetPose: Called from unregistered thread [%d]."
              " If you are seeing this message you should register your thread to enable caching and avoid slowdowns."
              " This message is only printed once for each thread."),
          ThreadId);
      UnregisteredThreadIds.Add(ThreadId);
    }
  }
  // Lock source in case it needs to update cache. Slightly better than grabbing 2 locks for write
  // then read, but worse if collisions are high (which we dont expect).
  FScopeLock Lock3(&SourceAndCache->SourceLock);
  // Update cache if needed based on thread priorities
  if (ThisThreadPriority >= PriorityNeededToUpdateCache) {
    // Ensure the key is different so we default to update the cache
    double CurrentCacheKey = SourceAndCache->CacheKey - 1;
    if (Info != nullptr) {
      CurrentCacheKey = Info->GetCacheKeyCallback();
    }
    // If the keys are different the cache is invalid and both hands should be updated
    if (CurrentCacheKey != SourceAndCache->CacheKey) {
      for (int ChiralityIndex = 0; ChiralityIndex < static_cast<int>(ESuperDexHandedness::Count);
           ChiralityIndex++) {
        const ESuperDexHandedness Chirality = static_cast<ESuperDexHandedness>(ChiralityIndex);
        FSuperDexPose Pose;
        bool bHaveValidPose = SourceAndCache->Source->GetPose(Chirality, Pose);
        // The cached pose must stay on its bot for consumers to read it. A pose the source calls
        // valid that is not on its bot is ignored; an invalid one, which typically has no joint
        // positions, still updates the tracking state but keeps the last joint positions.
        FSuperDexPose& CachedPose = SourceAndCache->CachedPose[ChiralityIndex];
        if (!SuperDexPoseSubsystemInternal::IsPoseOnSourceBot(
                *SourceAndCache->Source, Chirality, Pose)) {
          if (!bHaveValidPose) {
            Pose.Bot = CachedPose.Bot;
            Pose.DofPositions = MoveTemp(CachedPose.DofPositions);
            CachedPose = MoveTemp(Pose);
            continue;
          }
          if (!SourceAndCache->bHasRejectedPose) {
            UE_LOG(
                LogSuperDexPose,
                Error,
                TEXT(
                    "GetPose: %s reported a pose that is not on its bot (%d joint positions for bot %s); ignoring it."
                    " This message is only printed once for each pose source."),
                *SourceAndCache->Source->GetSourceId().ToString(),
                Pose.DofPositions.Num(),
                *GetNameSafe(Pose.Bot));
            SourceAndCache->bHasRejectedPose = true;
          }
          continue;
        }
        CachedPose = MoveTemp(Pose);
        if (bHaveValidPose == true) {
          SourceAndCache->CacheKey = CurrentCacheKey;
          SourceAndCache->bIsInitialized[ChiralityIndex] = true;
        }
      }
    }
  }
  // Get pose from cache
  if (SourceAndCache->bIsInitialized[HandednessInt]) {
    OutPose = SourceAndCache->CachedPose[HandednessInt];
    return true;
  }
  return false;
}

UMochiArticulationBase* USuperDexPoseSubsystem::GetBot(
    TSubclassOf<USuperDexPoseSource> PoseSourceClass,
    ESuperDexHandedness Handedness) const {
  return GetBotFromSource(FSuperDexPoseSourceId(PoseSourceClass), Handedness);
}

UMochiArticulationBase* USuperDexPoseSubsystem::GetBotFromSource(
    const FSuperDexPoseSourceId& PoseSource,
    ESuperDexHandedness Handedness) const {
  const USuperDexPoseSourceAndCache* SourceAndCache = FindSourceAndCache(PoseSource);
  if (SourceAndCache == nullptr) {
    ReportMissingPoseSource(PoseSource);
    return nullptr;
  }
  return SourceAndCache->Source->GetBot(Handedness);
}

void USuperDexPoseSubsystem::ReportMissingPoseSource(
    const FSuperDexPoseSourceId& PoseSource) const {
  if (!PoseSource.IsSet()) {
    return;
  }
  bool bReported = false;
  {
    FScopeLock Lock(&MapLock);
    ReportedMissingPoseSources.Add(PoseSource.Name, &bReported);
  }
  if (!bReported) {
    UE_LOG(
        LogSuperDexPose,
        Warning,
        TEXT(
            "No pose source is named '%s' (was it renamed or removed?): what asks it for a pose or bot gets none."
            " Pick an existing pose source where it is referenced, e.g. a player start or a poseable actor's override."
            " This message is only printed once for each name."),
        *PoseSource.Name.ToString());
  }
}

USuperDexPoseSource* USuperDexPoseSubsystem::GetPoseSource(
    const FSuperDexPoseSourceId& PoseSource) const {
  const USuperDexPoseSourceAndCache* SourceAndCache = FindSourceAndCache(PoseSource);
  return SourceAndCache != nullptr ? SourceAndCache->Source : nullptr;
}

TArray<FSuperDexPoseSourceId> USuperDexPoseSubsystem::GetPoseSourceIds() const {
  FScopeLock Lock(&MapLock);
  TArray<FSuperDexPoseSourceId> Ids;
  for (const TPair<FName, USuperDexPoseSourceAndCache*>& Entry : PoseSourceAndCacheMap) {
    Ids.Emplace(Entry.Key);
  }
  return Ids;
}

void USuperDexPoseSubsystem::CreatePoseSources() {
  TArray<UClass*> Classes;
  GetDerivedClasses(USuperDexPoseSource::StaticClass(), Classes, true);
  Classes.RemoveAll([](const UClass* Class) { return Class->HasAnyClassFlags(CLASS_Abstract); });
  // In name order, so that the class that gets a name two classes ask for does not depend on the
  // order modules load in.
  Algo::Sort(Classes, [](const UClass* A, const UClass* B) { return A->GetName() < B->GetName(); });
  for (UClass* Class : Classes) {
    const USuperDexPoseSource* Defaults = GetDefault<USuperDexPoseSource>(Class);
    if (!Defaults->ShouldCreatePoseSource(GetWorld())) {
      UE_LOG(
          LogSuperDexPose,
          Log,
          TEXT("Not creating pose source %s: it is not supported here."),
          *Class->GetName());
      continue;
    }
    for (const FName Name : Defaults->GetInstanceNames()) {
      if (Name.IsNone()) {
        continue;
      }
      if (USuperDexPoseSourceAndCache* const* Taken = PoseSourceAndCacheMap.Find(Name)) {
        if ((*Taken)->Source->GetClass() != Class) {
          UE_LOG(
              LogSuperDexPose,
              Error,
              TEXT("Not creating pose source %s of %s: %s already has that name."),
              *Name.ToString(),
              *Class->GetName(),
              *(*Taken)->Source->GetClass()->GetName());
        }
        continue;
      }
      USuperDexPoseSourceAndCache* SourceAndCache = NewObject<USuperDexPoseSourceAndCache>(this);
      SourceAndCache->Source = NewObject<USuperDexPoseSource>(this, Class);
      SourceAndCache->Source->InstanceName = Name;
      SourceAndCache->Source->Initialize();
      FScopeLock Lock(&MapLock);
      PoseSourceAndCacheMap.Add(Name, SourceAndCache);
      ClassNameToFirstInstanceName.FindOrAdd(Class->GetFName(), Name);
    }
  }
}

void USuperDexPoseSubsystem::Initialize(FSubsystemCollectionBase& Collection) {
  Super::Initialize(Collection);

  // initialize all hand pose sources: every instance of every non-abstract USuperDexPoseSource
  // class, in any loaded module (pose source plugins included), that wants to exist in this world
  // TODO: Consider the module-watcher initialization USubsystemCollection uses, or loading pose
  // source modules late, so that no pose source class is missed (needs testing first).
  CreatePoseSources();

  // Register the UE main thread for caching with our system. Assign it a priority higher than the
  // default and a callback function. GetRealTimeSeconds() will return the current game time value
  // and is only updated once per frame so it should work well. Initialize() is called from the same
  // thread as BeginPlay() and Tick().
  RegisterThisThreadForCaching(
      UEMainThreadCachePriority, [this]() { return GetWorld()->GetRealTimeSeconds(); });
}

void USuperDexPoseSubsystem::Deinitialize() {
  Super::Deinitialize();

  // clean up hand pose sources
  for (auto Iter = PoseSourceAndCacheMap.CreateIterator(); Iter; ++Iter) {
    USuperDexPoseSourceAndCache* HandPoseSourceAndCache = Iter.Value();
    USuperDexPoseSource* HandPoseSource = HandPoseSourceAndCache->Source;

    if (HandPoseSource) {
      // HandPoseSource->Deinitialize();
    }
  }

  PoseSourceAndCacheMap.Empty();
  ClassNameToFirstInstanceName.Empty();
}
