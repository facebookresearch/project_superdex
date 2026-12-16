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
#include "Engine/DataTable.h"
#include "MochiConversions.h"
#include "MochiTypes.h"

#include <mochi_physics/mochi_physics.h>
#include <mochi_physics/utils/mochi_prefab.h>

#include "MochiArticulationTypes.generated.h"

class UMochiContactParams;
class UMochiModel;
class UStaticMesh;

// The structs below mirror the Mochi articulated actor types (mochi::Articulated*Params and
// mochi::prefab::Articulated*Prefab) member for member. Spatial quantities (transforms, axes,
// centers of mass, inertia tensors, shape offsets) are stored in Unreal space (LH, Z up, cm) and
// converted to the simulation space by ToMochi. Joint-space quantities (limits, friction, joint
// inertia, positions, velocities) keep Mochi's units: [m] for translational DOFs and [rad] for
// rotational DOFs.

/**
 * Number of DOFs a joint of the given type contributes to a Mochi articulated actor.
 *
 * @param Type Joint type whose motion coordinates are converted.
 * @return Number of motion coordinates associated with the joint type.
 */
SUPERDEXPHYSICS_API int32 GetArticulatedJointNumDofs(EMochiArticulatedJointType Type);

/** Mirrors mochi::ArticulatedJointFrictionParams. */
USTRUCT(BlueprintType)
struct SUPERDEXPHYSICS_API FMochiArticulatedJointFriction {
  GENERATED_BODY()

  FMochiArticulatedJointFriction() {
    FromMochi(mochi::ArticulatedJointFrictionParams{});
  }
  /** Viscous friction coefficient [N*s/m or N*m*s/rad]. */
  UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SuperDex Physics|Friction")
  double Viscous;

  /** Coulomb friction coefficient [N or N*m]. */
  UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SuperDex Physics|Friction")
  double Coulomb;

  /**
   * Displacement from the friction anchor at which dry friction reaches its static peak [m or rad].
   */
  UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SuperDex Physics|Friction")
  double PreslidingDisplacement;

  /** [Experimental] Extra stiction force/torque [N or N*m]. */
  UPROPERTY(
      EditAnywhere,
      BlueprintReadWrite,
      Category = "SuperDex Physics|Friction",
      AdvancedDisplay)
  double StictionExtra;

  /** [Experimental] Stribeck velocity [m/s or rad/s]. */
  UPROPERTY(
      EditAnywhere,
      BlueprintReadWrite,
      Category = "SuperDex Physics|Friction",
      AdvancedDisplay)
  double StribeckVel;

  /**
   * Convert the joint-friction values to native parameters.
   *
   * @return Native parameter values converted from this object.
   */
  mochi::ArticulatedJointFrictionParams ToMochi() const;

  /**
   * Load the joint-friction values from native parameters.
   *
   * @param Mochi Native values supplied to the conversion.
   */
  void FromMochi(const mochi::ArticulatedJointFrictionParams& Mochi);
};

/** Mirrors mochi::ArticulatedJointParams. Joint i connects link i to its parent link. */
USTRUCT(BlueprintType)
struct SUPERDEXPHYSICS_API FMochiArticulatedJoint {
  GENERATED_BODY()
  /** Joint name. Must be unique among the joints of the articulation. */
  UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SuperDex Physics|Joint")
  FName Name = NAME_None;

  /** Joint type. Free joints are only supported on the root link. */
  UPROPERTY(
      EditAnywhere,
      BlueprintReadWrite,
      Category = "SuperDex Physics|Joint",
      meta = (ValidEnumValues = "Free, Prismatic, Revolute, Spherical, Hard"))
  EMochiArticulatedJointType Type = EMochiArticulatedJointType::Hard;

  /** Rotation and translation of the joint with respect to the parent link [cm]. */
  UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SuperDex Physics|Joint")
  FTransform ParentLinkFromJoint = FTransform::Identity;

  /**
   * Axis of motion in the joint frame. Only used by Prismatic and Revolute joints. A positive
   * revolute joint position rotates the child link about this axis in Unreal's convention.
   */
  UPROPERTY(
      EditAnywhere,
      BlueprintReadWrite,
      Category = "SuperDex Physics|Joint",
      meta =
          (EditCondition =
               "Type==EMochiArticulatedJointType::Prismatic || Type==EMochiArticulatedJointType::Revolute",
           EditConditionHides))
  FVector Axis = FVector::ZAxisVector;

  /** Joint friction. Ignored for Free and Hard joints. */
  UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SuperDex Physics|Dynamics")
  FMochiArticulatedJointFriction Friction;

  /** Whether to use the configured joint inertia. */
  UPROPERTY(
      EditAnywhere,
      BlueprintReadWrite,
      Category = "SuperDex Physics|Dynamics",
      meta = (InlineEditConditionToggle))
  bool bOverrideInertia = false;

  /** Joint inertia [kg or kg*m^2]. Ignored for Free and Hard joints. */
  UPROPERTY(
      EditAnywhere,
      BlueprintReadWrite,
      Category = "SuperDex Physics|Dynamics",
      meta = (EditCondition = "bOverrideInertia"))
  double Inertia = 0;

  /** Whether the joint has a lower motion limit. */
  UPROPERTY(
      EditAnywhere,
      BlueprintReadWrite,
      Category = "SuperDex Physics|Limits",
      meta = (InlineEditConditionToggle))
  bool bHasMinLimit = false;

  /**
   * Minimum joint limits [m or rad]. For 1-DOF joints this is the scalar limit times Axis; for
   * Spherical joints each component limits the rotation about the corresponding joint frame axis.
   */
  UPROPERTY(
      EditAnywhere,
      BlueprintReadWrite,
      Category = "SuperDex Physics|Limits",
      meta = (EditCondition = "bHasMinLimit"))
  FVector MinLimit = FVector::ZeroVector;

  /** Whether the joint has an upper motion limit. */
  UPROPERTY(
      EditAnywhere,
      BlueprintReadWrite,
      Category = "SuperDex Physics|Limits",
      meta = (InlineEditConditionToggle))
  bool bHasMaxLimit = false;

  /** Maximum joint limits [m or rad]. See MinLimit. */
  UPROPERTY(
      EditAnywhere,
      BlueprintReadWrite,
      Category = "SuperDex Physics|Limits",
      meta = (EditCondition = "bHasMaxLimit"))
  FVector MaxLimit = FVector::ZeroVector;

  /** Stiffness of the joint limit constraints [N/m or N*m/rad]. */
  UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SuperDex Physics|Limits")
  double LimitStiffness = mochi::ArticulatedJointParams{}.limitStiffness;

  /** Damping of the joint limit constraints [N*s/m or N*m*s/rad]. */
  UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SuperDex Physics|Limits")
  double LimitDamping = mochi::ArticulatedJointParams{}.limitDamping;

 public:
  /**
   * Number of DOFs this joint contributes to a Mochi articulated actor.
   *
   * @return Number of degrees of freedom in the articulation or joint.
   */
  int32 GetNumDofs() const;

  /**
   * Lower and upper limits of one of the joint's DOFs [m or rad], or -/+infinity when unlimited.
   * For 1-DOF joints, DofIndex must be 0 and the limit is projected onto Axis.
   *
   * @param DofIndex Index of the degree of freedom.
   * @param OutLower Storage for the lower joint-motion limit.
   * @param OutUpper Storage for the upper joint-motion limit.
   */
  void GetDofLimits(int32 DofIndex, double& OutLower, double& OutUpper) const;

  /**
   * Convert the joint definition to native parameters using the supplied space conversion.
   *
   * @param U2M Unreal-to-native coordinate converter.
   * @return Native parameter values converted from this object.
   */
  mochi::ArticulatedJointParams ToMochi(const FUnrealToMochiConverter& U2M) const;

  /**
   * Load the joint definition from native parameters using the supplied space conversion.
   *
   * @param Mochi Native values supplied to the conversion.
   * @param M2U Native-to-Unreal coordinate converter.
   */
  void FromMochi(const mochi::ArticulatedJointParams& Mochi, const FMochiToUnrealConverter& M2U);
};

/**
 * Mirrors mochi::prefab::ArticulatedLinkPrefab (mochi::ArticulatedLinkParams plus its shape and
 * render model references and offsets).
 */
USTRUCT(BlueprintType)
struct SUPERDEXPHYSICS_API FMochiArticulatedLink {
  GENERATED_BODY()
  /** Link name. Must be unique among the links of the articulation. */
  UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SuperDex Physics|Link")
  FName Name = NAME_None;

  /** Index of the parent link, or -1 for the root link. Must be less than this link's index. */
  UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SuperDex Physics|Link")
  int32 ParentLink = INDEX_NONE;

  /** Rotation and translation of the link with respect to its parent joint [cm]. */
  UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SuperDex Physics|Link")
  FTransform ParentJointFromLink = FTransform::Identity;

  /** Collision shape of the link. Links without a shape are massless dummies. */
  UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SuperDex Physics|Shape")
  TObjectPtr<UMochiModel> Shape = nullptr;

  /** Scale baked into the shape. */
  UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SuperDex Physics|Shape")
  FVector ShapeScale = FVector::OneVector;

  /** Rotation of the shape in the link frame, applied after ShapeScale. */
  UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SuperDex Physics|Shape")
  FQuat ShapeRotation = FQuat::Identity;

  /** Translation of the shape in the link frame [cm], applied after ShapeRotation. */
  UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SuperDex Physics|Shape")
  FVector ShapeTranslation = FVector::ZeroVector;

  /** Render model of the link. */
  UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SuperDex Physics|Render Model")
  TObjectPtr<UStaticMesh> RenderModel = nullptr;

  /** Scale of the render model. */
  UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SuperDex Physics|Render Model")
  FVector RenderModelScale = FVector::OneVector;

  /** Rotation of the render model in the link frame, applied after RenderModelScale. */
  UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SuperDex Physics|Render Model")
  FQuat RenderModelRotation = FQuat::Identity;

  /** Translation of the render model in the link frame [cm], applied after RenderModelRotation. */
  UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SuperDex Physics|Render Model")
  FVector RenderModelTranslation = FVector::ZeroVector;

  /**
   * Material slots of the render model that are not merged with others when generating the
   * skeletal mesh (e.g. to keep fingertip materials separate).
   */
  UPROPERTY(
      EditAnywhere,
      BlueprintReadWrite,
      Category = "SuperDex Physics|Render Model",
      AdvancedDisplay)
  TArray<int32> UniqueMaterialSlots;

  /** Contact layer of the link. Defaults to the layer of the articulation component when None. */
  UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SuperDex Physics|Contact")
  FName Layer = NAME_None;

  /** Collider type of the link. */
  UPROPERTY(
      EditAnywhere,
      BlueprintReadWrite,
      Category = "SuperDex Physics|Contact",
      meta = (ValidEnumValues = "None, Auto, Sphere, Box, Mesh, Plane, Sdf"))
  EMochiColliderType ColliderType = ::ToUnreal(mochi::ArticulatedLinkParams{}.colliderType);

  /**
   * Whether the link generates contact of its own. If not and the articulation has a skin, the
   * skin collides in its place.
   */
  UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SuperDex Physics|Contact")
  bool bIsColliding = mochi::ArticulatedLinkParams{}.isColliding;

  /** Contact params of the link. Defaults to those of the articulation component when null. */
  UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SuperDex Physics|Contact")
  TObjectPtr<UMochiContactParams> ContactParams = nullptr;

  /** Boundary element type used for the link's surface discretization. */
  UPROPERTY(
      EditAnywhere,
      BlueprintReadWrite,
      Category = "SuperDex Physics|Contact",
      meta = (ValidEnumValues = "P1Q1, P1Q3, P1Q6, Default"))
  EMochiActorBoundaryElementType BoundaryElementType =
      ::ToUnreal(mochi::ArticulatedLinkParams{}.boundaryElementType);

  /** Whether to use boundary subsampling for the link. */
  UPROPERTY(
      EditAnywhere,
      BlueprintReadWrite,
      Category = "SuperDex Physics|Contact",
      meta = (InlineEditConditionToggle))
  bool bEnableBoundarySubsampling = false;

  /** Boundary subsampling parameters. */
  UPROPERTY(
      EditAnywhere,
      BlueprintReadWrite,
      Category = "SuperDex Physics|Contact",
      meta = (EditCondition = "bEnableBoundarySubsampling"))
  FMochiBoundarySubsamplingParams BoundarySubsampling;

  /** Whether the link is affected by gravity. */
  UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SuperDex Physics|Inertial")
  bool bHasGravity = mochi::ArticulatedLinkParams{}.hasGravity;

  /** Whether to use the configured link density. */
  UPROPERTY(
      EditAnywhere,
      BlueprintReadWrite,
      Category = "SuperDex Physics|Inertial",
      meta = (InlineEditConditionToggle))
  bool bOverrideDensity = false;

  /** Density of the link [kg/m^3]. Mutually exclusive with Mass. */
  UPROPERTY(
      EditAnywhere,
      BlueprintReadWrite,
      Category = "SuperDex Physics|Inertial",
      meta = (EditCondition = "bOverrideDensity"))
  double Density = 0;

  /** Whether to use the configured link mass. */
  UPROPERTY(
      EditAnywhere,
      BlueprintReadWrite,
      Category = "SuperDex Physics|Inertial",
      meta = (InlineEditConditionToggle))
  bool bOverrideMass = false;

  /** Mass of the link [kg]. Mutually exclusive with Density. */
  UPROPERTY(
      EditAnywhere,
      BlueprintReadWrite,
      Category = "SuperDex Physics|Inertial",
      meta = (EditCondition = "bOverrideMass", Units = "Kilograms"))
  double Mass = 0;

  /** Whether to use the configured link center of mass. */
  UPROPERTY(
      EditAnywhere,
      BlueprintReadWrite,
      Category = "SuperDex Physics|Inertial",
      meta = (InlineEditConditionToggle))
  bool bOverrideCenterOfMass = false;

  /** Center of mass in the link frame [cm]. */
  UPROPERTY(
      EditAnywhere,
      BlueprintReadWrite,
      Category = "SuperDex Physics|Inertial",
      meta = (EditCondition = "bOverrideCenterOfMass"))
  FVector CenterOfMass = FVector::ZeroVector;

  /** Whether to use the configured link moment of inertia. */
  UPROPERTY(
      EditAnywhere,
      BlueprintReadWrite,
      Category = "SuperDex Physics|Inertial",
      meta = (InlineEditConditionToggle))
  bool bOverrideMomentOfInertia = false;

  /** Moment of inertia about the center of mass, aligned with the link frame [kg*cm^2]. */
  UPROPERTY(
      EditAnywhere,
      BlueprintReadWrite,
      Category = "SuperDex Physics|Inertial",
      meta = (EditCondition = "bOverrideMomentOfInertia"))
  FMochiMomentOfInertia MomentOfInertia;

 public:
  /**
   * Transform of the shape in the link frame (ShapeRotation and ShapeTranslation).
   *
   * @return The shape transform.
   */
  FTransform GetShapeTransform() const;

  /**
   * Transform of the render model in the link frame, including RenderModelScale.
   *
   * @return The render model transform.
   */
  FTransform GetRenderModelTransform() const;

  /**
   * Build the Mochi link params. Layer and contact params fall back to the given defaults.
   *
   * @param U2M Unreal-to-native coordinate converter.
   * @param InShape Native shape handle supplied to the conversion.
   * @param DefaultLayer Contact layer used when the definition supplies none.
   * @param DefaultContact Contact parameters used when the definition supplies none.
   * @param bInHasGravity Whether gravity affects the created articulation.
   * @return Native parameter values converted from this object.
   */
  mochi::ArticulatedLinkParams ToMochi(
      const FUnrealToMochiConverter& U2M,
      mochi::ShapeHandle InShape,
      FName DefaultLayer,
      const mochi::ContactParams& DefaultContact,
      bool bInHasGravity) const;

  /**
   * Copy everything except the Shape, RenderModel and ContactParams asset references, which the
   * caller is expected to resolve from the prefab's shapeFile, renderModelFile and contact.
   *
   * @param Mochi Native values supplied to the conversion.
   * @param M2U Native-to-Unreal coordinate converter.
   */
  void FromMochi(
      const mochi::prefab::ArticulatedLinkPrefab& Mochi,
      const FMochiToUnrealConverter& M2U);
};

/**
 * Mirrors mochi::prefab::ArticulatedSkinPrefab, minus its render model which Unreal does not use.
 */
USTRUCT(BlueprintType)
struct SUPERDEXPHYSICS_API FMochiArticulatedSkin {
  GENERATED_BODY()
  /** Collision shape of the skin, expressed in the articulation root frame. */
  UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SuperDex Physics|Skin")
  TObjectPtr<UMochiModel> Shape = nullptr;

  /** Contact layer of the skin. Defaults to the layer of the articulation component when None. */
  UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SuperDex Physics|Skin")
  FName Layer = NAME_None;

  /** Contact params of the skin. Defaults to those of the articulation component when null. */
  UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SuperDex Physics|Skin")
  TObjectPtr<UMochiContactParams> ContactParams = nullptr;

  /** Boundary element type used for the skin's surface discretization. */
  UPROPERTY(
      EditAnywhere,
      BlueprintReadWrite,
      Category = "SuperDex Physics|Skin",
      meta = (ValidEnumValues = "P1Q1, P1Q3, P1Q6, Default"))
  EMochiActorBoundaryElementType BoundaryElementType =
      ::ToUnreal(mochi::ArticulatedSkinParams{}.boundaryElementType);

  /** Whether to use boundary subsampling for the skin. */
  UPROPERTY(
      EditAnywhere,
      BlueprintReadWrite,
      Category = "SuperDex Physics|Skin",
      meta = (InlineEditConditionToggle))
  bool bEnableBoundarySubsampling = false;

  /** Boundary subsampling parameters. */
  UPROPERTY(
      EditAnywhere,
      BlueprintReadWrite,
      Category = "SuperDex Physics|Skin",
      meta = (EditCondition = "bEnableBoundarySubsampling"))
  FMochiBoundarySubsamplingParams BoundarySubsampling;

  /** Deprecated: see FMochiArticulatedLink::bIsColliding. Read only to load older assets. */
  UPROPERTY(meta = (DeprecatedProperty))
  bool bOverrideNonCollidingLinks_DEPRECATED = false;

  /** Deprecated: see FMochiArticulatedLink::bIsColliding. Read only to load older assets. */
  UPROPERTY(meta = (DeprecatedProperty))
  TArray<FName> NonCollidingLinks_DEPRECATED;

 public:
  /**
   * Convert the skin definition to native parameters and resolve its layer and contact settings.
   *
   * @param InShape Native shape handle supplied to the conversion.
   * @param DefaultLayer Contact layer used when the definition supplies none.
   * @param DefaultContact Contact parameters used when the definition supplies none.
   * @return Native parameter values converted from this object.
   */
  mochi::ArticulatedSkinParams ToMochi(
      mochi::ShapeHandle InShape,
      FName DefaultLayer,
      const mochi::ContactParams& DefaultContact) const;

  /**
   * Copy everything except the Shape and ContactParams asset references.
   *
   * @param Mochi Native values supplied to the conversion.
   */
  void FromMochi(const mochi::prefab::ArticulatedSkinPrefab& Mochi);
};

/** Mirrors mochi::ArticulatedCycleJointParams. */
USTRUCT(BlueprintType)
struct SUPERDEXPHYSICS_API FMochiArticulatedCycleJoint {
  GENERATED_BODY()
  /** Index of the parent link. */
  UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SuperDex Physics|Cycle")
  int32 ParentLink = INDEX_NONE;

  /** Index of the child link. */
  UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SuperDex Physics|Cycle")
  int32 ChildLink = INDEX_NONE;

  /**
   * Pose of the cycle joint in the child link's frame [cm]. The translation is the pivot of the
   * spherical constraint that closes the cycle; the rotation is currently unused.
   */
  UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SuperDex Physics|Cycle")
  FTransform JointFromChildLink = FTransform::Identity;

  /** Stiffness of the cycle-closing constraint [N/m]. */
  UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SuperDex Physics|Cycle")
  double Stiffness = mochi::ArticulatedCycleJointParams{}.stiffness;

  /**
   * Convert the cycle joint to native parameters using the supplied space conversion.
   *
   * @param U2M Unreal-to-native coordinate converter.
   * @return Native parameter values converted from this object.
   */
  mochi::ArticulatedCycleJointParams ToMochi(const FUnrealToMochiConverter& U2M) const;

  /**
   * Load the cycle joint from native parameters using the supplied space conversion.
   *
   * @param Mochi Native values supplied to the conversion.
   * @param M2U Native-to-Unreal coordinate converter.
   */
  void FromMochi(
      const mochi::ArticulatedCycleJointParams& Mochi,
      const FMochiToUnrealConverter& M2U);
};

/** Per-joint control gains, typically authored in a UDataTable keyed by joint name. */
USTRUCT(BlueprintType)
struct SUPERDEXPHYSICS_API FMochiJointControlGains : public FTableRowBase {
  GENERATED_USTRUCT_BODY()
  /** Joint name should match that specified in the articulation asset */
  UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SuperDex Physics|Joint Control Gains")
  FName JointName = NAME_None;

  /** Control gain on error, stiffness value in N/m (P) or Nm/rad (R) */
  UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SuperDex Physics|Joint Control Gains")
  float Stiffness = 0.0f;

  /** Control damping, in Ns/m (P) or Nms/rad (R) */
  UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SuperDex Physics|Joint Control Gains")
  float Damping = 0.0f;

  /** Maximum force in N (P) or torque in Nm (R) effort the joint can exert, -1 for "unspecified" */
  UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SuperDex Physics|Joint Control Gains")
  float LimitEffort = -1.0f;

  /** Maximum velocity in m/s (P) or rad/s (R) the joint can safely move at, -1 for "unspecified" */
  UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SuperDex Physics|Joint Control Gains")
  float LimitVelocity = -1.0f;

 public:
  /**
   * Fill Table with one row for each joint with DOFs.
   *
   * @param Table Data table to populate with joint-controller gains.
   * @param Joints Joint definitions used to populate controller gains.
   * @param Stiffness Joint-controller stiffness to assign.
   * @param Damping Joint-controller damping to assign.
   */
  static void PopulateTable(
      UDataTable* Table,
      const TArray<FMochiArticulatedJoint>& Joints,
      float Stiffness = 0.0f,
      float Damping = 0.0f);
};

/**
 * Convert per-DOF values (positions, velocities or efforts) between the Unreal and simulation space
 * conventions. Dofs is laid out as Mochi lays out the DOFs of Types (one entry per type, in link
 * order), optionally without the 6 DOFs of a Free root joint. Only Free and Spherical joints are
 * affected: their DOFs are vectors expressed in the joint frame, while 1-DOF joint values are the
 * same in both conventions.
 *
 * @param Types Joint types defining the layout of the motion values.
 * @param bIncludesRootFreeDofs Whether the values include the free root joint's motion coordinates.
 * @param Dofs Motion-coordinate values to read and convert in place.
 * @param U2M Unreal-to-native coordinate converter.
 */
SUPERDEXPHYSICS_API void ConvertArticulatedDofsToMochi(
    TConstArrayView<EMochiArticulatedJointType> Types,
    bool bIncludesRootFreeDofs,
    TArrayView<double> Dofs,
    const FUnrealToMochiConverter& U2M);

/**
 * Convert joint motion-coordinate values to Unreal conventions in place.
 *
 * @param Types Joint types defining the layout of the motion values.
 * @param bIncludesRootFreeDofs Whether the values include the free root joint's motion coordinates.
 * @param Dofs Motion-coordinate values to read and convert in place.
 * @param M2U Native-to-Unreal coordinate converter.
 */
SUPERDEXPHYSICS_API void ConvertArticulatedDofsToUnreal(
    TConstArrayView<EMochiArticulatedJointType> Types,
    bool bIncludesRootFreeDofs,
    TArrayView<double> Dofs,
    const FMochiToUnrealConverter& M2U);

/**
 * Convert the index of one DOF of a joint of Type between the conventions, and the sign its value
 * takes: the DOFs of Free and Spherical joints are vector components in the joint frame. Returns
 * false if the joint has no such DOF.
 *
 * @param Type Joint type whose motion coordinates are converted.
 * @param Dof Motion-coordinate index to convert.
 * @param U2M Unreal-to-native coordinate converter.
 * @param OutDof Storage for the converted motion-coordinate index.
 * @param OutSign Storage for the converted coordinate sign.
 * @return Whether the coordinate index was converted.
 */
SUPERDEXPHYSICS_API bool ConvertArticulatedDofIndexToMochi(
    EMochiArticulatedJointType Type,
    int32 Dof,
    const FUnrealToMochiConverter& U2M,
    int32& OutDof,
    double& OutSign);

/**
 * Convert a joint-motion coordinate index and sign to Unreal conventions.
 *
 * @param Type Joint type whose motion coordinates are converted.
 * @param Dof Motion-coordinate index to convert.
 * @param M2U Native-to-Unreal coordinate converter.
 * @param OutDof Storage for the converted motion-coordinate index.
 * @param OutSign Storage for the converted coordinate sign.
 * @return Whether the coordinate index was converted.
 */
SUPERDEXPHYSICS_API bool ConvertArticulatedDofIndexToUnreal(
    EMochiArticulatedJointType Type,
    int32 Dof,
    const FMochiToUnrealConverter& M2U,
    int32& OutDof,
    double& OutSign);

/**
 * Convert per-component bounds [Min, Max] of a joint-frame rotation vector, as a spherical joint's
 * DOFs, between the conventions. Components that change sign swap their bounds.
 *
 * @param Min Lower rotation-vector bounds in the input space.
 * @param Max Upper rotation-vector bounds in the input space.
 * @param U2M Unreal-to-native coordinate converter.
 * @param OutMin Storage for the converted lower bounds.
 * @param OutMax Storage for the converted upper bounds.
 */
SUPERDEXPHYSICS_API void ConvertRotationBoundsToMochi(
    const FVector& Min,
    const FVector& Max,
    const FUnrealToMochiConverter& U2M,
    mochi::Real3& OutMin,
    mochi::Real3& OutMax);

/**
 * Convert rotation-vector bounds to Unreal axis conventions.
 *
 * @param Min Lower rotation-vector bounds in the input space.
 * @param Max Upper rotation-vector bounds in the input space.
 * @param M2U Native-to-Unreal coordinate converter.
 * @param OutMin Storage for the converted lower bounds.
 * @param OutMax Storage for the converted upper bounds.
 */
SUPERDEXPHYSICS_API void ConvertRotationBoundsToUnreal(
    const mochi::Real3& Min,
    const mochi::Real3& Max,
    const FMochiToUnrealConverter& M2U,
    FVector& OutMin,
    FVector& OutMax);
