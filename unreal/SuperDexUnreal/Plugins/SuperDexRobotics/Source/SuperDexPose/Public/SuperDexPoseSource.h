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
#include "SuperDexPoseTypes.h"
#include "Templates/SubclassOf.h"
#include "UObject/NoExportTypes.h"

#include "SuperDexPoseSource.generated.h"

class UMochiArticulationBase;
class USuperDexPoseSource;
class UWorld;
struct FPropertyTag;

/** Invalid thread ID constant. */
constexpr uint32 InvalidThreadId = std::numeric_limits<uint32>::max();

/**
 * One pose source in a world, by its name: the name it registers with the pose subsystem
 * (USuperDexPoseSource::GetInstanceNames), its class name for a pose source with one instance.
 * Names are unique across pose sources. The class name of a pose source class with several
 * instances names its first instance.
 */
USTRUCT(BlueprintType)
struct SUPERDEXPOSE_API FSuperDexPoseSourceId {
  GENERATED_BODY()

  /** An unset id, which names no pose source. */
  FSuperDexPoseSourceId() = default;

  /**
   * The id of the pose source with a name.
   *
   * @param InName The pose source's name (USuperDexPoseSource::GetInstanceName), or a pose source
   * class name for the class's first instance. None gives an unset id.
   */
  explicit FSuperDexPoseSourceId(FName InName) : Name(InName) {}

  /**
   * The id of a pose source class's pose source: its only instance, or its first. Holds the class
   * name, so it keeps naming the class's first instance as the instances change.
   *
   * @param Class The pose source class. Null gives an unset id.
   */
  FSuperDexPoseSourceId(TSubclassOf<USuperDexPoseSource> Class);

  /**
   * The id of a pose source class's pose source, as for TSubclassOf.
   *
   * @param Class The pose source class. Null gives an unset id.
   */
  FSuperDexPoseSourceId(const UClass* Class);

  /** The pose source's name. */
  UPROPERTY(
      EditAnywhere,
      BlueprintReadWrite,
      Category = "SuperDex Robotics|Pose Source",
      meta = (GetOptions = "/Script/SuperDexPose.SuperDexPoseSource.GetPoseSourceNameOptions"))
  FName Name;

  /**
   * Whether the id holds a name. It does not check that a pose source has that name: the pose
   * subsystem does (USuperDexPoseSubsystem::GetPoseSource).
   *
   * @return true if Name is not None.
   */
  bool IsSet() const {
    return !Name.IsNone();
  }

  /** @return The pose source's name, "None" for an unset id. */
  FString ToString() const {
    return Name.ToString();
  }

  /**
   * @param Other The id to compare with.
   * @return true if the ids hold the same name.
   */
  bool operator==(const FSuperDexPoseSourceId& Other) const {
    return Name == Other.Name;
  }

  /**
   * @param Other The id to compare with.
   * @return true if the ids hold different names.
   */
  bool operator!=(const FSuperDexPoseSourceId& Other) const {
    return !(*this == Other);
  }

  /**
   * The hash of an id, so that ids can key a TMap or TSet.
   *
   * @param Id The id to hash.
   * @return The hash of its name.
   */
  friend uint32 GetTypeHash(const FSuperDexPoseSourceId& Id) {
    return GetTypeHash(Id.Name);
  }

  /**
   * Loads a pose source class saved where an id is now (a TSubclassOf<USuperDexPoseSource>
   * property, such as the pose sources of a SuperDexPlayerStart before ids) as the id of that
   * class's pose source. Called by the engine when the saved property's type is not this struct.
   *
   * @param Tag The tag of the saved property, which gives its type.
   * @param Slot The archive slot holding the saved value.
   * @return true if the saved value was a class or object reference and was loaded (an id unset
   * unless it was a pose source class), false to let the engine handle the mismatch.
   */
  bool SerializeFromMismatchedTag(const FPropertyTag& Tag, FStructuredArchive::FSlot Slot);
};

/**
 * Lets an FSuperDexPoseSourceId property load a saved pose source class
 * (FSuperDexPoseSourceId::SerializeFromMismatchedTag), and compares ids with operator== rather than
 * field by field.
 */
template <>
struct TStructOpsTypeTraits<FSuperDexPoseSourceId>
    : public TStructOpsTypeTraitsBase2<FSuperDexPoseSourceId> {
  enum {
    WithStructuredSerializeFromMismatchedTag = true,
    WithIdenticalViaEquality = true,
  };
};

/**
 * The connection between some source of pose and SuperDexPose.
 *
 * Manages the connection between some, usually external, source of pose and SuperDexPose. Has the
 * same lifetime as the pose subsystem, which is tied to UWorld.
 *
 * The pose subsystem creates every non-abstract subclass in every loaded module, so a pose source
 * in another plugin (see Plugins/PoseSourcePlugins) is available wherever that plugin is enabled,
 * with no registration. A subclass that can not work in some setup (no device SDK, or not
 * configured) overrides ShouldCreatePoseSource so that it is not created there.
 *
 * A subclass has one instance by default, named after the class. One that serves several
 * configurations, such as one per configured bot, overrides GetInstanceNames: the subsystem creates
 * one instance per name, each a pose source of its own (FSuperDexPoseSourceId), when its world
 * starts; names that change later take effect in the next world (e.g. the next PIE). Names are
 * unique across all pose sources.
 *
 * Every pose source has a skeleton, the skeleton of a bot (GetBot), and reports poses on that bot:
 * the bot's joint positions (FSuperDexPose::DofPositions). A source typically gets its skeleton's
 * link transforms from its device and turns them into joint positions with
 * USuperDexPoseFunctionLibrary::SetSuperDexPoseFromLinkToParentTransforms.
 */
UCLASS(Abstract)
class SUPERDEXPOSE_API USuperDexPoseSource : public UObject {
  GENERATED_BODY()

 public:
  USuperDexPoseSource();
  ~USuperDexPoseSource();

  /**
   * Get pose for given handedness.
   *
   * @param Handedness The handedness to get pose for.
   * @param OutPose The output pose.
   * @return true if successful, false otherwise.
   */
  UFUNCTION(BlueprintCallable, Category = "SuperDex Robotics|Pose Source")
  virtual bool GetPose(const ESuperDexHandedness Handedness, FSuperDexPose& OutPose);

  /**
   * Get the bot representing this source's skeleton for given handedness: every pose GetPose
   * reports for that hand is on it (FSuperDexPose::Bot). It does not change while the source
   * exists, and is safe to call from any thread.
   *
   * @param Handedness The handedness to get the bot for.
   * @return The bot, or nullptr if the source has none for that hand (the default), such as a
   * source that forwards poses from elsewhere, whose bot can change from pose to pose.
   */
  UFUNCTION(BlueprintCallable, Category = "SuperDexPoseSource")
  virtual UMochiArticulationBase* GetBot(const ESuperDexHandedness Handedness) const;

  /**
   * Whether the pose subsystem of World should create this pose source, like
   * USubsystem::ShouldCreateSubsystem. Called on the class default object. A pose source that is
   * not created does not exist in that world: the subsystem returns no pose for it.
   *
   * @param World The world of the pose subsystem.
   * @return true (the default) to create the pose source, false to leave it out.
   */
  virtual bool ShouldCreatePoseSource(UWorld* World) const;

  /**
   * The names of the instances of this pose source the pose subsystem creates, one per name, each a
   * pose source of its own (FSuperDexPoseSourceId), such as one per configured bot. Names must not
   * be those of other pose sources: the subsystem does not create an instance whose name is taken.
   * Called on the class default object when the subsystem starts, and for the editor's pose source
   * options (GetPoseSourceNameOptions).
   *
   * @return The requested instance names, in order. A class-name alias refers to the first
   * registered instance in this order. By default, only the class name is returned.
   */
  virtual TArray<FName> GetInstanceNames() const;

  /**
   * The name of this instance. Set by the pose subsystem before Initialize.
   *
   * @return Its pose source name, one of its class's GetInstanceNames.
   */
  UFUNCTION(BlueprintPure, Category = "SuperDex Robotics|Pose Source")
  FName GetInstanceName() const {
    return InstanceName;
  }

  /** @return The id of this pose source, which holds its instance name. */
  UFUNCTION(BlueprintPure, Category = "SuperDex Robotics|Pose Source")
  FSuperDexPoseSourceId GetSourceId() const;

  /**
   * The options of FSuperDexPoseSourceId in the editor.
   *
   * @return The names of the pose sources of every loaded, non-abstract pose source class
   * (GetInstanceNames, as they are now, whether or not a world would create them), sorted and
   * without duplicates, after "None" for an unset id.
   */
  UFUNCTION()
  static TArray<FString> GetPoseSourceNameOptions();

  /** Deinitialize this pose source. */
  virtual void Deinitialize();

  /**
   * Get the necessary thread ID to update the cache for this pose source.
   *
   * @return The necessary thread ID.
   */
  uint32 GetNecessaryThreadId() {
    return NecessaryThreadId;
  }

 protected:
  /**
   * Initialize this pose source. The pose subsystem calls it on the game thread right after
   * creating the source, before any GetPose or GetBot call: the place to load what the source
   * needs, such as the bots of its settings.
   */
  virtual void Initialize();

  friend class USuperDexPoseSubsystem;

  /** Necessary thread ID to update the cache for this pose source. */
  uint32 NecessaryThreadId = InvalidThreadId;

  /** The name of this instance (GetInstanceNames). */
  FName InstanceName;
};
