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
#include "MochiTypes.h"
#include "UObject/Object.h"

#include "MochiAssets.generated.h"

//------------------------------------------------------------------------------
// MOCHI MATERIAL PARAMS
//------------------------------------------------------------------------------

/** Parameters that control the material of a soft actor. */
UCLASS(BlueprintType, HideCategories = Object, DisplayName = "Mochi Material Params")
class SUPERDEXPHYSICS_API UMochiMaterialParams : public UObject {
  GENERATED_BODY()

 public:
  /** Material type. */
  UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SuperDex Physics")
  EMochiSoftMaterialType MaterialType;

  /** Material Young's modulus */
  UPROPERTY(
      EditAnywhere,
      BlueprintReadWrite,
      DisplayName = "Young's Modulus",
      meta =
          (ForceUnits = "MPa",
           EditCondition =
               "MaterialType != EMochiSoftMaterialType::Arap && MaterialType != EMochiSoftMaterialType::ActiveShapeTargetingArap",
           EditConditionHides),
      Category = "SuperDex Physics")
  float YoungsModulus;

  /** Material poisson ratio. */
  UPROPERTY(
      EditAnywhere,
      BlueprintReadWrite,
      meta =
          (UIMin = 0.0,
           UIMax = 0.49999,
           EditCondition =
               "MaterialType != EMochiSoftMaterialType::Arap && MaterialType != EMochiSoftMaterialType::ActiveShapeTargetingArap",
           EditConditionHides),
      Category = "SuperDex Physics")
  float PoissonRatio;

  /** Density in the undeformed configuration. */
  UPROPERTY(
      EditAnywhere,
      BlueprintReadWrite,
      meta = (ForceUnits = "kg/m3"),
      Category = "SuperDex Physics")
  float Density;

  /** Mass damping coefficient. */
  UPROPERTY(
      EditAnywhere,
      BlueprintReadWrite,
      meta = (DisplayName = "Mass Damping Coefficient (1/s)"),
      Category = "SuperDex Physics|Shell Material")
  float MassDampingCoefficient;

  /** Stiffness damping coefficient. */
  UPROPERTY(
      EditAnywhere,
      BlueprintReadWrite,
      meta = (ForceUnits = "s"),
      Category = "SuperDex Physics|Shell Material")
  float StiffnessDampingCoefficient;

  /** Strategy for keeping the material's Hessian positive semi-definite. */
  UPROPERTY(
      EditAnywhere,
      BlueprintReadWrite,
      Category = "SuperDex Physics",
      AdvancedDisplay,
      meta =
          (EditCondition = "MaterialType != EMochiSoftMaterialType::LinearElastic",
           EditConditionHides))
  EMochiMaterialPsdStrategy PsdStrategy;

  /** ARAP stiffness. Young's modulus and Poisson's ratio do not apply to these materials. */
  UPROPERTY(
      EditAnywhere,
      BlueprintReadWrite,
      meta =
          (ForceUnits = "Pa",
           ClampMin = 0,
           EditCondition =
               "MaterialType == EMochiSoftMaterialType::Arap || MaterialType == EMochiSoftMaterialType::ActiveShapeTargetingArap",
           EditConditionHides),
      Category = "SuperDex Physics|ARAP Material")
  float ArapStiffness;

  /** Local shape the material is driven towards, as an offset from the identity. */
  UPROPERTY(
      EditAnywhere,
      BlueprintReadWrite,
      meta =
          (EditCondition = "MaterialType == EMochiSoftMaterialType::ActiveShapeTargetingArap",
           EditConditionHides),
      Category = "SuperDex Physics|ARAP Material")
  FMochiShapeTargetTensor ShapeTargetTensor;

  /** Anisotropic stiffness along the fiber direction. */
  UPROPERTY(
      EditAnywhere,
      BlueprintReadWrite,
      meta =
          (ForceUnits = "Pa",
           ClampMin = 0,
           EditCondition = "MaterialType == EMochiSoftMaterialType::ActiveNeoHookean",
           EditConditionHides),
      Category = "SuperDex Physics|Active Material")
  float AnisoAlpha;

  /** Anisotropic reference length (dimensionless). Drives activation along the fiber. */
  UPROPERTY(
      EditAnywhere,
      BlueprintReadWrite,
      meta =
          (ClampMin = 0,
           EditCondition = "MaterialType == EMochiSoftMaterialType::ActiveNeoHookean",
           EditConditionHides),
      Category = "SuperDex Physics|Active Material")
  float AnisoLength;

  /**
   * Fiber direction, as a unit vector in Mochi space (RH, Y up) rather than Unreal space.
   * The model geometry it applies to is stored in that space too, and this struct has no
   * access to the simulation space conversion that shape creation performs.
   */
  UPROPERTY(
      EditAnywhere,
      BlueprintReadWrite,
      meta =
          (EditCondition = "MaterialType == EMochiSoftMaterialType::ActiveNeoHookean",
           EditConditionHides),
      Category = "SuperDex Physics|Active Material")
  FVector3f AnisoDirection;

 public:
  /** Initialize soft-material values from native defaults. */
  UMochiMaterialParams();

  /**
   * Convert to native Mochi type.
   *
   * @return Native parameter values converted from this object.
   */
  mochi::SoftMaterialParams ToMochi() const;

  /**
   * Convert from native Mochi type.
   *
   * @param Mochi Native values supplied to the conversion.
   */
  void FromMochi(const mochi::SoftMaterialParams& Mochi);
};

//------------------------------------------------------------------------------
// MOCHI SHELL MATERIAL PARAMS
//------------------------------------------------------------------------------

/** Parameters that control the material of a shell actor. */
UCLASS(BlueprintType, HideCategories = Object, DisplayName = "Mochi Shell Material Params")
class SUPERDEXPHYSICS_API UMochiShellMaterialParams : public UObject {
  GENERATED_BODY()

 public:
#if WITH_EDITORONLY_DATA
  /** Young's modulus of the 3D solid material. */
  UPROPERTY(
      EditAnywhere,
      meta = (ForceUnits = "Pa"),
      Category = "SuperDex Physics|Estimate from 3D Parameters")
  float YoungModulus3D = mochi::kDefaultYoungsModulus;

  /** Poisson's ratio of the 3D solid material. */
  UPROPERTY(EditAnywhere, Category = "SuperDex Physics|Estimate from 3D Parameters")
  float PoissonsRatio3D = mochi::kDefaultPoissonRatio;

  /** Volumetric density of the 3D solid material. */
  UPROPERTY(
      EditAnywhere,
      meta = (ForceUnits = "kg/m^3"),
      Category = "SuperDex Physics|Estimate from 3D Parameters")
  float Density3D = mochi::kDefaultDensity;

  /** Shell thickness. */
  UPROPERTY(
      EditAnywhere,
      meta = (ForceUnits = "m"),
      Category = "SuperDex Physics|Estimate from 3D Parameters")
  float Thickness = 0.001f;
#endif

  /** First membrane Lamé parameter (force per unit length). */
  UPROPERTY(
      EditAnywhere,
      BlueprintReadWrite,
      meta = (ForceUnits = "Pa*m"),
      Category = "SuperDex Physics|Shell Material")
  float MembraneLambda;

  /** Second membrane Lamé parameter (shear modulus, force per unit length). */
  UPROPERTY(
      EditAnywhere,
      BlueprintReadWrite,
      meta = (ForceUnits = "Pa*m"),
      Category = "SuperDex Physics|Shell Material")
  float MembraneMu;

  /** First bending stiffness parameter. */
  UPROPERTY(
      EditAnywhere,
      BlueprintReadWrite,
      meta = (ForceUnits = "Pa*m^3"),
      Category = "SuperDex Physics|Shell Material")
  float BendingAlpha;

  /** Second bending stiffness parameter. */
  UPROPERTY(
      EditAnywhere,
      BlueprintReadWrite,
      meta = (ForceUnits = "Pa*m^3"),
      Category = "SuperDex Physics|Shell Material")
  float BendingBeta;

  /** Mass per unit undeformed area [kg/m^2]. */
  UPROPERTY(
      EditAnywhere,
      BlueprintReadWrite,
      meta = (ForceUnits = "kg/m^2"),
      Category = "SuperDex Physics|Shell Material")
  float ArealDensity;

  /** Mass damping coefficient. */
  UPROPERTY(
      EditAnywhere,
      BlueprintReadWrite,
      meta = (DisplayName = "Mass Damping Coefficient (1/s)"),
      Category = "SuperDex Physics|Shell Material")
  float MassDampingCoefficient;

  /** Stiffness damping coefficient. */
  UPROPERTY(
      EditAnywhere,
      BlueprintReadWrite,
      meta = (ForceUnits = "s"),
      Category = "SuperDex Physics|Shell Material")
  float StiffnessDampingCoefficient;

  /**
   * Dimensionless scale of the membrane collapse barrier, which resists element collapse under
   * large in-plane compression. Zero disables it.
   */
  UPROPERTY(
      EditAnywhere,
      BlueprintReadWrite,
      meta = (ClampMin = 0),
      Category = "SuperDex Physics|Shell Material")
  float MembraneCollapseBarrierScale;

  /**
   * Dimensionless scale of the membrane strain stiffening, which stiffens the membrane
   * progressively under tension. Zero disables it.
   */
  UPROPERTY(
      EditAnywhere,
      BlueprintReadWrite,
      meta = (ClampMin = 0),
      Category = "SuperDex Physics|Shell Material")
  float MembraneStrainStiffeningScale;

  /** [Experimental] Whether bending is plastic, with the bending yield energy density. */
  UPROPERTY(
      EditAnywhere,
      BlueprintReadWrite,
      meta = (InlineEditConditionToggle),
      Category = "SuperDex Physics|Shell Material")
  bool bEnableBendingPlasticity = false;

  /**
   * [Experimental] Bending yield energy density [J/m^2]: the elastic bending energy per unit
   * undeformed area at the onset of yield. Bending beyond it leaves a permanent curvature. Must be
   * positive.
   */
  UPROPERTY(
      EditAnywhere,
      BlueprintReadWrite,
      meta =
          (DisplayName = "Bending Yield Energy Density (J/m^2)",
           ClampMin = "0.000000001",
           EditCondition = "bEnableBendingPlasticity"),
      Category = "SuperDex Physics|Shell Material")
  float BendingYieldEnergyDensity = 1e-3f;

  /**
   * [Experimental] Dimensionless fraction of the elastic bending stiffness that bending keeps
   * beyond yield, in [0, 1). Zero gives perfectly plastic bending; a positive value makes
   * simulations much more robust.
   */
  UPROPERTY(
      EditAnywhere,
      BlueprintReadWrite,
      meta = (ClampMin = 0, ClampMax = 0.999, EditCondition = "bEnableBendingPlasticity"),
      Category = "SuperDex Physics|Shell Material")
  float BendingPostYieldStiffnessFraction;

  /** [Experimental] Whether the membrane is plastic, with the membrane yield energy density. */
  UPROPERTY(
      EditAnywhere,
      BlueprintReadWrite,
      meta = (InlineEditConditionToggle),
      Category = "SuperDex Physics|Shell Material")
  bool bEnableMembranePlasticity = false;

  /**
   * [Experimental] Membrane yield energy density [J/m^2]: the elastic membrane energy per unit
   * undeformed area at the onset of yield. Stretching or compressing the membrane beyond it leaves
   * a permanent in-plane strain. Must be positive.
   */
  UPROPERTY(
      EditAnywhere,
      BlueprintReadWrite,
      meta =
          (DisplayName = "Membrane Yield Energy Density (J/m^2)",
           ClampMin = "0.000000001",
           EditCondition = "bEnableMembranePlasticity"),
      Category = "SuperDex Physics|Shell Material")
  float MembraneYieldEnergyDensity = 1e-3f;

  /**
   * [Experimental] Dimensionless fraction of the elastic membrane stiffness that the membrane
   * keeps beyond yield, in [0, 1). Zero gives a perfectly plastic membrane.
   */
  UPROPERTY(
      EditAnywhere,
      BlueprintReadWrite,
      meta = (ClampMin = 0, ClampMax = 0.999, EditCondition = "bEnableMembranePlasticity"),
      Category = "SuperDex Physics|Shell Material")
  float MembranePostYieldStiffnessFraction;

 public:
  /** Initialize shell-material values from native defaults. */
  UMochiShellMaterialParams();

  /**
   * Convert to native Mochi type.
   *
   * @return Native parameter values converted from this object.
   */
  mochi::ShellMaterialParams ToMochi() const;

  /**
   * Convert from native Mochi type.
   *
   * @param Mochi Native values supplied to the conversion.
   */
  void FromMochi(const mochi::ShellMaterialParams& Mochi);

#if WITH_EDITOR
  /**
   * Derive shell membrane, bending and areal-density parameters from the configured 3D material and
   * thickness.
   */
  UFUNCTION(
      CallInEditor,
      Category = "SuperDex Physics|Estimate from 3D Parameters",
      DisplayName = "Apply Estimate to Shell Material")
  void Apply3DParametersTo2D();
#endif

 private:
#if WITH_EDITOR
  bool TryDeriveFrom3DMaterial(mochi::ShellMaterialParams& Result) const;
#endif
  void SetElasticAndDensityParameters(const mochi::ShellMaterialParams& Mochi);
};

//------------------------------------------------------------------------------
// MOCHI ROD MATERIAL PARAMS
//------------------------------------------------------------------------------

/** Parameters that control the material of a rod actor. */
UCLASS(BlueprintType, HideCategories = Object, DisplayName = "Mochi Rod Material Params")
class SUPERDEXPHYSICS_API UMochiRodMaterialParams : public UObject {
  GENERATED_BODY()

 public:
  /** Mass per unit undeformed length [kg/m]. */
  UPROPERTY(
      EditAnywhere,
      BlueprintReadWrite,
      meta = (ForceUnits = "kg/m"),
      Category = "SuperDex Physics")
  float LinearDensity;

  /** Rotational inertia about the rod axis, per unit undeformed length [kg*m]. */
  UPROPERTY(
      EditAnywhere,
      BlueprintReadWrite,
      meta = (ForceUnits = "kg*m"),
      Category = "SuperDex Physics")
  float LinearRotationalInertia;

  /** Axial stiffness (Young's modulus x cross-section area) [N]. */
  UPROPERTY(
      EditAnywhere,
      BlueprintReadWrite,
      meta = (ForceUnits = "N"),
      Category = "SuperDex Physics")
  float AxialStiffness;

  /** Torsional stiffness (shear modulus x torsion constant) [N*m^2]. */
  UPROPERTY(
      EditAnywhere,
      BlueprintReadWrite,
      meta = (ForceUnits = "N*m^2"),
      Category = "SuperDex Physics")
  float TorsionalStiffness;

  /** Flexural stiffness about two principal axes (E*I1, E*I2) [N*m^2]. */
  UPROPERTY(
      EditAnywhere,
      BlueprintReadWrite,
      meta = (ForceUnits = "N*m^2"),
      Category = "SuperDex Physics")
  FVector2D FlexuralStiffness;

  /** Mass damping coefficient. */
  UPROPERTY(
      EditAnywhere,
      BlueprintReadWrite,
      meta = (DisplayName = "Mass Damping Coefficient (1/s)"),
      Category = "SuperDex Physics")
  float MassDampingCoefficient;

  /** Stiffness damping coefficient. */
  UPROPERTY(
      EditAnywhere,
      BlueprintReadWrite,
      meta = (ForceUnits = "s"),
      Category = "SuperDex Physics")
  float StiffnessDampingCoefficient;

  /**
   * Dimensionless scale of the axial collapse barrier, which resists element collapse under large
   * axial compression. Zero disables it.
   */
  UPROPERTY(EditAnywhere, BlueprintReadWrite, meta = (ClampMin = 0), Category = "SuperDex Physics")
  float AxialCollapseBarrierScale;

  /** [Experimental] Whether bending is plastic, with the bending yield energy density. */
  UPROPERTY(
      EditAnywhere,
      BlueprintReadWrite,
      meta = (InlineEditConditionToggle),
      Category = "SuperDex Physics")
  bool bEnableBendingPlasticity = false;

  /**
   * [Experimental] Bending yield energy density [J/m]: the elastic bending energy per unit
   * undeformed length at the onset of yield. Bending beyond it leaves a permanent curvature. Must
   * be positive, and both flexural stiffnesses must be positive.
   */
  UPROPERTY(
      EditAnywhere,
      BlueprintReadWrite,
      meta =
          (DisplayName = "Bending Yield Energy Density (J/m)",
           ClampMin = "0.000000001",
           EditCondition = "bEnableBendingPlasticity"),
      Category = "SuperDex Physics")
  float BendingYieldEnergyDensity = 1e-3f;

  /**
   * [Experimental] Dimensionless fraction of the elastic bending stiffness that bending keeps along
   * continued proportional bending beyond yield, in [0, 1). Zero gives perfectly plastic bending; a
   * positive value makes simulations more robust.
   */
  UPROPERTY(
      EditAnywhere,
      BlueprintReadWrite,
      meta = (ClampMin = 0, ClampMax = 0.999, EditCondition = "bEnableBendingPlasticity"),
      Category = "SuperDex Physics")
  float BendingPostYieldStiffnessFraction;

  /** [Experimental] Whether torsion is plastic, with the torsion yield energy density. */
  UPROPERTY(
      EditAnywhere,
      BlueprintReadWrite,
      meta = (InlineEditConditionToggle),
      Category = "SuperDex Physics")
  bool bEnableTorsionPlasticity = false;

  /**
   * [Experimental] Torsion yield energy density [J/m]: the elastic torsion energy per unit
   * undeformed length at the onset of yield. Twisting beyond it leaves a permanent twist. Must be
   * positive, and the torsional stiffness must be positive.
   */
  UPROPERTY(
      EditAnywhere,
      BlueprintReadWrite,
      meta =
          (DisplayName = "Torsion Yield Energy Density (J/m)",
           ClampMin = "0.000000001",
           EditCondition = "bEnableTorsionPlasticity"),
      Category = "SuperDex Physics")
  float TorsionYieldEnergyDensity = 1e-3f;

  /**
   * [Experimental] Dimensionless fraction of the elastic torsional stiffness that torsion keeps
   * beyond yield, in [0, 1). Zero gives perfectly plastic torsion.
   */
  UPROPERTY(
      EditAnywhere,
      BlueprintReadWrite,
      meta = (ClampMin = 0, ClampMax = 0.999, EditCondition = "bEnableTorsionPlasticity"),
      Category = "SuperDex Physics")
  float TorsionPostYieldStiffnessFraction;

 public:
  /** Initialize rod-material values from native defaults. */
  UMochiRodMaterialParams();

  /**
   * Convert to native Mochi type.
   *
   * @return Native parameter values converted from this object.
   */
  mochi::RodMaterialParams ToMochi() const;

  /**
   * Convert from native Mochi type.
   *
   * @param Mochi Native values supplied to the conversion.
   */
  void FromMochi(const mochi::RodMaterialParams& Mochi);
};

//------------------------------------------------------------------------------
// MOCHI CONTACT PARAMS
//------------------------------------------------------------------------------

/** Asset holding parameters for native contact penalties and friction. */
UCLASS(BlueprintType, HideCategories = Object, DisplayName = "Mochi Contact Params")
class SUPERDEXPHYSICS_API UMochiContactParams : public UObject {
  GENERATED_BODY()

 public:
  /** Stiffness of the contact penalty force, in pressure per unit penetration distance. */
  UPROPERTY(
      EditAnywhere,
      BlueprintReadOnly,
      Category = "SuperDex Physics|Contact",
      meta = (DisplayName = "Penalty Coefficient (MPa/m)", ForceUnits = "MPa"))
  float PenaltyCoefficient;

  /**
   * Default detection threshold, if no extra padding is added. Determines the distance to the
   * object at which contact forces will begin to be applied.
   */
  UPROPERTY(
      EditAnywhere,
      BlueprintReadOnly,
      Category = "SuperDex Physics|Contact",
      meta = (Units = "m"))
  float PenaltyThresholdDist;

  /**
   * Extra padding for penalty detection. This is helpful when this collider actor is thin and the
   * colliding actor has no collider (i.e. contact cannot be sync).
   */
  UPROPERTY(
      EditAnywhere,
      BlueprintReadOnly,
      Category = "SuperDex Physics|Contact",
      meta = (Units = "m"))
  float PenaltyExtraPadding;

  /**
   * [Experimental] Padding added to the collider's detection threshold when this actor is the
   * colliding actor. This is helpful to avoid tunneling of thin or coarsely sampled colliding
   * actors. Point-cloud colliders and SDF colliders of soft actors ignore it.
   */
  UPROPERTY(
      EditAnywhere,
      BlueprintReadOnly,
      Category = "SuperDex Physics|Contact",
      AdvancedDisplay,
      meta = (Units = "m"))
  float CollidingPenaltyThresholdPadding;

  /**
   * PolyReLU falloff: Half-distance over which the ReLU function is smoothed to allow
   * differentiation. Should typically be set to the same as PenaltyThresholdDist.
   */
  UPROPERTY(
      EditAnywhere,
      BlueprintReadOnly,
      Category = "SuperDex Physics|Contact",
      meta = (Units = "m"))
  float PenaltySmoothingHalfDistance;

  /**
   * True = Use the collider's normal (SDF gradient) for friction, False = use the normal at the
   * collision sample.
   */
  UPROPERTY(
      EditAnywhere,
      BlueprintReadOnly,
      Category = "SuperDex Physics|Friction",
      AdvancedDisplay)
  bool bFrictionWithColliderNormal;

  /**
   * [Experimental] Maximum alignment of colliding normals (-1 means perfectly opposing, 0 means
   * 90 deg). Nominally contact normals are opposing. Contacts whose alignment exceeds this
   * threshold are disabled, abruptly or over a band centered at it (see
   * AlignmentSmoothingFraction). 1 with AlignmentSmoothingFraction = 0 accepts all contacts with
   * unit normals.
   */
  UPROPERTY(
      EditAnywhere,
      BlueprintReadOnly,
      Category = "SuperDex Physics|Contact",
      AdvancedDisplay,
      meta = (UIMin = -1.0, UIMax = 1.0))
  float MaxAlignmentNormals;

  /**
   * [Experimental] Width of the band of alignments, centered at MaxAlignmentNormals, over which
   * contacts fade out, as a fraction of the range of alignments [-1, MaxAlignmentNormals]. Contacts
   * at MaxAlignmentNormals keep half their force. 0 disables contacts abruptly. Applies only with
   * implicit normals.
   */
  UPROPERTY(
      EditAnywhere,
      BlueprintReadOnly,
      Category = "SuperDex Physics|Contact",
      AdvancedDisplay,
      meta = (ClampMin = 0.0, ClampMax = 1.0))
  float AlignmentSmoothingFraction;

  /** Viscous friction coefficient. */
  UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "SuperDex Physics|Friction")
  float ViscousFrictionCoefficient;

  /** Coulomb friction coefficient. */
  UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "SuperDex Physics|Friction")
  float CoulombFrictionCoefficient;

  /**
   * [Experimental] Prefer elasto-plastic friction, which holds a tangential load below the Coulomb
   * limit without slip, to velocity-regularized friction. Contacts with rigid colliders use it if
   * both actors prefer it.
   */
  UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Friction", AdvancedDisplay)
  bool bPreferElastoPlasticFriction;

  /**
   * Velocity threshold for Coulomb friction, for contacts with velocity-regularized friction (see
   * bPreferElastoPlasticFriction).
   */
  UPROPERTY(
      EditAnywhere,
      BlueprintReadOnly,
      Category = "SuperDex Physics|Friction",
      meta = (Units = "m/s"))
  float FrictionFalloffVel;

  /**
   * Tangential displacement from the friction anchor over which elasto-plastic friction reaches
   * the Coulomb limit. Must be finite and strictly positive.
   */
  UPROPERTY(
      EditAnywhere,
      BlueprintReadOnly,
      Category = "SuperDex Physics|Friction",
      AdvancedDisplay,
      meta = (Units = "m"))
  float PreslidingDisplacement;

  /** Normal viscous damping coefficient [s/m]. */
  UPROPERTY(
      EditAnywhere,
      BlueprintReadOnly,
      Category = "SuperDex Physics|Friction",
      meta = (DisplayName = "Normal Viscous Damping Coefficient (s/m)"))
  float NormalViscousDampingCoefficient;

  /** Safety distance necessary for approximate SDFs (e.g., deep flow map). */
  UPROPERTY(
      EditAnywhere,
      BlueprintReadOnly,
      Category = "SuperDex Physics|Deep Flow",
      AdvancedDisplay)
  float DistanceErrorBound;

 public:
  /** Initialize contact-parameter values from native defaults. */
  UMochiContactParams();

  /**
   * Convert to native Mochi type.
   *
   * @return Native parameter values converted from this object.
   */
  mochi::ContactParams ToMochi() const;

  /**
   * Convert from native Mochi type.
   *
   * @param Mochi Native values supplied to the conversion.
   */
  void FromMochi(const mochi::ContactParams& Mochi);
};

//------------------------------------------------------------------------------
// MOCHI SOLVER PARAMS
//------------------------------------------------------------------------------

/** Asset holding native solver, integration and experimental evaluation settings. */
UCLASS(BlueprintType, HideCategories = Object, DisplayName = "Mochi Solver Params")
class SUPERDEXPHYSICS_API UMochiSolverParams : public UObject {
  GENERATED_BODY()
 public:
  /** Settings for the nonlinear solver. */
  UPROPERTY(EditAnywhere, Category = "SuperDex Physics")
  FMochiNonLinearSolverParams NonLinearSolverParams;

  /** Settings for the linear solver. */
  UPROPERTY(EditAnywhere, Category = "SuperDex Physics")
  FMochiLinearSolverParams LinearSolverParams;

  /** Integration method used to advance the scene. */
  UPROPERTY(EditAnywhere, Category = "SuperDex Physics")
  EMochiIntegrationMethod IntegrationMethod;

  /** Experimental settings for native evaluation. */
  UPROPERTY(EditAnywhere, Category = "SuperDex Physics")
  FMochiExperimentalEvalParams ExperimentalEvalParams;

 public:
  /** Initialize solver-parameter values from native defaults. */
  UMochiSolverParams();

  /**
   * Convert to native Mochi type.
   *
   * @return Native parameter values converted from this object.
   */
  mochi::SolverParams ToMochi() const;

  /**
   * Convert from native Mochi type.
   *
   * @param Mochi Native values supplied to the conversion.
   */
  void FromMochi(const mochi::SolverParams& Mochi);
};

//------------------------------------------------------------------------------
// MOCHI SOLVER PARAMS
//------------------------------------------------------------------------------

/** Asset holding layer-to-layer contact rules. */
UCLASS(BlueprintType, HideCategories = Object, DisplayName = "Mochi Contact Matrix")
class SUPERDEXPHYSICS_API UMochiContactMatrix : public UObject {
  GENERATED_BODY()
 public:
  /** Contact rules to apply to the scene. */
  UPROPERTY(EditAnywhere, meta = (ShowOnlyInnerProperties), Category = "SuperDex Physics")
  TArray<FMochiContactMatrixEntry> Matrix;
};

//------------------------------------------------------------------------------
// MOCHI MODEL MATERIAL MODIFIER
//------------------------------------------------------------------------------

/**
 * This asset can be used to modify the material properties of a mochi model.
 * In its current implementation, this is done at the element level.
 * In future versions, this process should be constructive using volumes (CSG)
 * or defined as SDFs or something smarter.
 */
UCLASS(BlueprintType, HideCategories = Object, DisplayName = "Mochi Model Material Modifier")
class SUPERDEXPHYSICS_API UMochiModelMaterialModifiers : public UObject {
  GENERATED_BODY()
 public:
  /** Map of <ElementNumber, MaterialProperties> */
  UPROPERTY(EditAnywhere, Category = "SuperDex Physics")
  TMap<int, FMochiMaterialModifier> MaterialModifiers;
};
