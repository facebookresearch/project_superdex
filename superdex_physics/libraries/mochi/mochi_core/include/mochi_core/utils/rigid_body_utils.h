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

#include <mochi_core/linear_algebra/krylov_interop.h>
#include <mochi_core/utils/basic_utils.h>
#include <mochi_core/utils/constants.h>
#include <mochi_core/utils/decomposition_utils.h>
#include <mochi_core/utils/lie.h>
#include <mochi_core/utils/nd_array.h>
#include <mochi_core/utils/quaternion_utils.h>
#include <mochi_core/utils/rigid_body_size.h>
#include <mochi_core/utils/rodrigues_utils.h>
#include <mochi_core/utils/simd.h>
#include <mochi_core/utils/span.h>
#include <mochi_core/utils/vmatrix.h>

#include <limits>

namespace mochi {

inline constexpr real kMomentOfInertiaValidationRelTol =
    64_r * std::numeric_limits<real>::epsilon();

// Convert between conventional moment of inertia to second moment (aka MomentOfInertia above)
// Moment of Inertia:
//     [ixx, ixy, ixz]   [ +∫(y^2 + z^2)dm, -∫(xy)dm,        -∫(xz)dm        ]
// I = [ixy, iyy, iyz] = [ -∫(xy)dm,        +∫(x^2 + z^2)dm, -∫(yz)dm        ]
//     [ixz, iyz, izz]   [ -∫(xz)dm,        -∫(yz)dm,        +∫(x^2 + y^2)dm ]
// Second Moment:
//     [mxx, mxy, mxz]   [ +∫(xx)dm, +∫(xy)dm, +∫(xz)dm ]
// M = [mxy, myy, myz] = [ +∫(xy)dm, +∫(yy)dm, +∫(yz)dm ]
//     [mxz, myz, mzz]   [ +∫(xz)dm, +∫(yz)dm, +∫(zz)dm ]
inline VMatrix3x3r MomentOfInertiaToSecondMoment(VMatrix3x3r const& I) {
  return VDiagonalMatrix<3>(0.5_r * Trace3x3(I)) - I;
}

inline VMatrix3x3r SecondMomentToMomentOfInertia(VMatrix3x3r const& M) {
  return VDiagonalMatrix<3>(Trace3x3(M)) - M;
}

/// @brief Checks whether a moment-of-inertia tensor is physically realizable.
///
/// @details Valid iff finite and its principal moments are non-negative and satisfy the triangle
/// inequalities (each principal moment is at most the sum of the other two).
///
/// @param[in] momentOfInertia Symmetric tensor upper triangle: xx, xy, xz, yy, yz, zz.
/// @param[in] relTol Relative tolerance applied to the non-negativity and triangle-inequality
/// checks, scaled by the largest absolute principal moment (or 1 if smaller). Defaults to
/// @ref kMomentOfInertiaValidationRelTol. Must be non-negative and finite.
///
/// @return True if the tensor is physically realizable within @p relTol, false otherwise.
[[nodiscard]] inline bool IsMomentOfInertiaValid(
    Real6 const& momentOfInertia,
    real relTol = kMomentOfInertiaValidationRelTol) {
  MOCHI_ASSERT_VERBOSE(
      IsFinite(relTol) && relTol >= 0_r, "relTol must be non-negative and finite.");
  if (!IsFinite(momentOfInertia)) {
    return false;
  }

  // Real6 stores the symmetric tensor's upper triangle: xx, xy, xz, yy, yz, zz.
  VSymMatrix3x3r const moiSym = {
      Vec4r{momentOfInertia[0], momentOfInertia[3], momentOfInertia[5]},
      Vec4r{momentOfInertia[1], momentOfInertia[2], momentOfInertia[4]}};
  Vec4r principalMoments;
  VMatrix3x3r principalAxes MOCHI_NO_INIT;
  // With eigenvectors, even close principal moments, as for a slender body, are O(ε) accurate.
  AnalyticalEigendecompSym3x3(moiSym, principalMoments, &principalAxes);
  if (!IsFinite(principalMoments)) {
    return false;
  }

  real const absTol = relTol * Max(1_r, HMax<3>(Abs(principalMoments)));
  real const ix = principalMoments[0];
  real const iy = principalMoments[1];
  real const iz = principalMoments[2];

  // Physical MOI principal moments must be non-negative and satisfy the triangle inequalities.
  return HMin<3>(principalMoments) >= -absTol && ix <= iy + iz + absTol && iy <= ix + iz + absTol &&
      iz <= ix + iy + absTol;
}

// Rotate inertia from rest configuration to rotated configuration, given by a quaternion or a
// rotation matrix. Valid for both moment of inertia and second moment.
inline VMatrix3x3r RotateInertia(VMatrix3x3r const& M, Quaternion const& q) {
  auto R_RT = ToVMatrix3x3_WithTranspose(q);
  return Dot3x3(R_RT.first, Dot3x3(M, R_RT.second));
}

inline VMatrix3x3r RotateInertia(Vec4r const& M, Quaternion const& q) {
  auto R_RT = ToVMatrix3x3_WithTranspose(q);
  return Dot3x3(R_RT.first * M, R_RT.second);
}

inline VMatrix3x3r RotateInertia(real M, Quaternion const& /*q*/) {
  return VDiagonalMatrix<3>(M);
}

inline VMatrix3x3r RotateInertia(VMatrix3x3r const& M, VMatrix3x3r const& rot) {
  return Dot3x3(Dot3x3(rot, M), Transpose3x3(rot));
}

inline VMatrix3x3r RotateInertia(Vec4r const& M, VMatrix3x3r const& rot) {
  return Dot3x3(rot * M, Transpose3x3(rot));
}

inline VMatrix3x3r RotateInertia(real M, VMatrix3x3r const& /*rot*/) {
  return VDiagonalMatrix<3>(M);
}

/**
 * @brief Inertia properties of a dynamic rigid body.
 *
 * @note Stores a reference state (_refMoi, _refDensity) anchored to the latest call to
 * @ref SetInertiaProperties. @ref SetDensity rescales mass and moment of inertia
 * proportionally about that reference; center of mass is never changed by @ref SetDensity.
 * @note After @ref SetDensity, calling SetDensity again with the current density reproduces all
 * properties bit-exactly (no floating-point roundtrip loss). After @ref SetInertiaProperties,
 * the reference state is changed and density is recomputed as mass / volume (zero without volume).
 * After @ref SetInertiaProperties, calling @ref SetInertiaProperties again with the same input
 * also reproduces all properties bit-exactly.
 * @note @ref SetDensity requires a positive density, so it must not be called on a body without
 * volume or mass.
 */
class RigidBodyInertia {
 public:
  /// @brief Construct a rigid body with volume, whose mass and moment of inertia scale with
  /// density.
  ///
  /// @param[in] comLocal Center of mass [m] in local coordinates.
  /// @param[in] volume Volume [m^3]. Must be positive and finite.
  /// @param[in] moi Moment of inertia [kg m^2] at @p density, in local coordinates.
  /// @param[in] density Density [kg/m^3]. Must be positive and finite.
  RigidBodyInertia(Vec4r const& comLocal, real volume, VMatrix3x3r const& moi, real density)
      : _volume(volume), _refMoi(moi), _refDensity(density), _comLocal(comLocal) {
    MOCHI_ASSERT_VERBOSE(_volume > 0_r && IsFinite(_volume), "Volume must be positive and finite.");
    SetDensity(density);
  }

  /// @brief Construct a rigid body without volume, from its mass and moment of inertia.
  ///
  /// @param[in] comLocal Center of mass [m] in local coordinates.
  /// @param[in] moi Moment of inertia [kg m^2] in local coordinates. Must be finite.
  /// @param[in] mass Mass [kg]. Must be non-negative and finite. Zero makes the body massless.
  ///
  /// @note Without volume, density is zero.
  RigidBodyInertia(Vec4r const& comLocal, VMatrix3x3r const& moi, real mass) {
    SetInertiaProperties(mass, comLocal, moi);
  }

  [[nodiscard]] Vec4r const& GetCenterOfMassLocal() const {
    return _comLocal;
  }
  [[nodiscard]] real GetVolume() const {
    return _volume;
  }
  [[nodiscard]] real GetMass() const {
    return _mass;
  }
  [[nodiscard]] real GetDensity() const {
    return _density;
  }
  [[nodiscard]] VMatrix3x3r const& GetMomentOfInertiaLocal() const {
    return _moi;
  }
  [[nodiscard]] VMatrix3x3r const& GetSecondMomentLocal() const {
    return _mtwo;
  }

  /// @brief Update the density and rescale mass and moment of inertia about the current reference.
  /// Center of mass is not changed.
  void SetDensity(real density) {
    MOCHI_ASSERT_VERBOSE(
        _refDensity > 0_r, "SetDensity called on a RigidBodyInertia without volume or mass.");
    MOCHI_ASSERT_VERBOSE(
        density > 0_r && IsFinite(density), "Density must be positive and finite.");
    _density = density;
    _mass = _volume * density;
    _moi = _refMoi * (density / _refDensity);
    _mtwo = MomentOfInertiaToSecondMoment(_moi);
  }

  /// @brief Directly set mass, center of mass, and moment of inertia. Re-anchors the density
  /// reference state so subsequent @ref SetDensity calls rescale mass and MoI proportionally about
  /// this new state. Without volume, density stays zero.
  void SetInertiaProperties(real mass, Vec4r const& comLocal, VMatrix3x3r const& moi) {
    MOCHI_ASSERT_VERBOSE(mass >= 0_r && IsFinite(mass), "Mass must be non-negative and finite.");
    MOCHI_ASSERT_VERBOSE(IsFinite(moi), "MoI must be finite.");
    _comLocal = comLocal;
    _mass = mass;
    _density = _refDensity = _volume > 0_r ? mass / _volume : 0_r;
    _refMoi = _moi = moi;
    _mtwo = MomentOfInertiaToSecondMoment(moi);
  }

 private:
  // Geometric reference quantity. Set once at construction, never mutated thereafter.
  real _volume = 0_r; ///< Volume [m^3].

  // Reference state for density-based rescaling.
  VMatrix3x3r _refMoi = {}; ///< Moment of inertia [kg m^2] at the reference density.
  real _refDensity = 0_r; ///< Reference density [kg/m^3].

  // Current state. Mutated by SetDensity and SetInertiaProperties.
  Vec4r _comLocal = {}; ///< Center of mass [m] in local coordinates.
  real _density = 0_r;
  real _mass = 0_r;
  VMatrix3x3r _mtwo = {}; ///< Second moment of inertia [kg m^2] in local coordinates.
  VMatrix3x3r _moi = {}; ///< Standard moment of inertia [kg m^2] in local coordinates.
};

// Class that stores rigid body velocity.
// - Translation velocity is stored as COM time-derivative (vcom).
// - Rotation velocity is stored as angular velocity (omega) plus the symmetric component of the
// rotation-matrix time derivative (vsym).
//
// Our merit-based inertial term (defined in the Rigid IPC paper) uses a finite-difference
// estimation of the rotation-matrix derivative, dRdt_approx = 1/dt (R - Rold). This is not the true
// rotation-matrix derivative, dRdt = skew(omega) R, as it includes a fictitious symmetric
// component. The full dRdt_approx can be reconstructed by storing the variable 'vsym' as
// follows.
// 1. Given rotation matrices of two consecutive steps, estimate dRdt_approx = 1/dt (R - Rold).
// 2. Store omega = inv_skew(dRdt_approx * R^T).
// 3. Store vsym = inv_sym(dRdt_approx * R^T).
// 4. Perform time integration on both omega and vsym.
// 5. Reconstruct dRdt_approx = (skew(omega) + sym(vsym)) * R.
//
// How to update and integrate the rotation velocity depends on the kind of rotation:
// - 3D rotations: update the velocity with SetFromFiniteDifferencePose(), which sets both omega and
//   vsym. If omega is set externally with SetOmega(), update vsym with UpdateVSymIfDirty() as soon
//   as the time-step size is known. Evaluate the time-stepped rotation with
//   EvalTimeSteppedRotation(), which uses both omega and vsym. Do not use omega alone.
// - 1D rotations about a fixed axis (e.g., revolute joints): store the exact angle rate times the
//   axis with SetOmegaWithZeroVSym(), which keeps vsym zero. The angle is integrated directly, not
//   with EvalTimeSteppedRotation().
class RigidBodyVel {
 public:
  static constexpr int kRawSize = 4 /* _vcom */ + 4 /* _omega */ + 8 /* _vsym */;

  Vec4r GetVCom() const {
    return _vcom;
  }

  std::pair<Vec4r const&, VSymMatrix3x3r const&> GetOmegaAndVSym() const {
    return {_omega, _vsym};
  }

  // Transposed world-space rotational velocity gradient of the finite difference from the old
  // rotation, ((R - Rold) RT / h)T.
  VMatrix3x3r GetFiniteRotationVelocityGradientT() const {
    MOCHI_ASSERT_VERBOSE(!_isVSymDirty, "vsym needs to be updated");
    return SimdSymToFull(_vsym) - Skew3(_omega);
  }

  void SetVCom(Vec4r vcom) {
    _vcom = vcom;
  }

  void SetOmega(Vec4r omega) {
    _omega = omega;
    _isVSymDirty = true;
  }

  // Set an exact angular velocity without a finite-step symmetric part (see class comment).
  void SetOmegaWithZeroVSym(Vec4r omega) {
    _omega = omega;
    _vsym = {};
    _isVSymDirty = false;
  }

  // Warning: omega and vsym can only describe a finite rotation step if |omega| < 1/h. This should
  // be checked by the caller.
  void UpdateVSymIfDirty(real h) {
    if (!_isVSymDirty) {
      return; // Nothing to do
    }
    _isVSymDirty = false;

    // The symmetric part is set as SetFromFiniteDifferencePose(Rold, R, h) would, for an old
    // rotation Rold = exp(-phi) R and the finite step phi = GetFiniteStepRotationVector(h). Thus
    // velocities set externally and velocities from finite differences follow the same convention.
    // With n = w / |w|, sin|phi| = h |w| and c = cos|phi|:
    // Rold RT = eye - h |w| sk(n) + (1 - c) sk^2(n).
    // Then (eye - Rold RT) / h has skew part sk(w) and symmetric part
    // -(1 - c) / (h |w|^2) sk^2(w) = -h / (1 + c) sk^2(w).
    // WARNING: We clamp the discriminant to zero, but valid omega should be checked by the caller.
    real const cosAngle = Sqrt(Max(0_r, 1_r - h * h * NormSqr<3>(_omega)));
    VMatrix3x3r const skewOmega = Skew3(_omega);
    _vsym = SimdFullToSym((-h / (1_r + cosAngle)) * Dot3x3(skewOmega, skewOmega));
  }

  void SetZero() {
    _vcom = {};
    _omega = {};
    _vsym = {};
    _isVSymDirty = false;
  }

  bool IsVSymDirty() const {
    return _isVSymDirty;
  }

  void FromRawValues(ColumnVectorView<real const, kRawSize> raw) {
    _vcom = Load<Vec4r>(raw.data());
    _omega = Load<Vec4r>(raw.data() + 4);
    _vsym[0] = Load<Vec4r>(raw.data() + 8);
    _vsym[1] = Load<Vec4r>(raw.data() + 12);
    _isVSymDirty = false;
  }

  void ToRawValues(ColumnVectorView<real, kRawSize> outRaw) const {
    MOCHI_ASSERT_VERBOSE(!_isVSymDirty, "vsym needs to be updated");
    Store(outRaw.data(), _vcom);
    Store(outRaw.data() + 4, _omega);
    Store(outRaw.data() + 8, _vsym[0]);
    Store(outRaw.data() + 12, _vsym[1]);
  }

  // Evaluate rigid velocity by finite differencing two poses
  void SetFromFiniteDifferencePose(
      TransformRT const& oldPose,
      TransformRT const& newPose,
      real dtStage) {
    // Finite-difference the translations
    _vcom = (newPose.VGetTranslation() - oldPose.VGetTranslation()) / dtStage;

    // Finite-difference the rotation matrices, and then convert to omega and vsym
    auto R_RT = ToVMatrix3x3_WithTranspose(newPose.GetRotation());
    auto dRdt = (R_RT.first - ToVMatrix3x3(oldPose.GetRotation())) / dtStage;
    auto full = Dot3x3(dRdt, R_RT.second);
    _omega = InvSkew3(full);
    _vsym = SimdFullToSym(0.5_r * (full + Transpose3x3(full)));
    _isVSymDirty = false;
  }

  // Evaluate the rotation matrix time-stepped with the rotation velocity, R + dtStage *
  // dRdt_approx. It is not a rotation in general. If vsym was computed with the same dtStage, by
  // SetFromFiniteDifferencePose() or UpdateVSymIfDirty(), 2 R minus the result is the old rotation.
  VMatrix3x3r EvalTimeSteppedRotation(VMatrix3x3r const& R, real dtStage) const {
    MOCHI_ASSERT_VERBOSE(!_isVSymDirty, "vsym needs to be updated");
    // Convert the rotation velocity to rotation-matrix derivative, and then integrate
    auto dRdt = Dot3x3(Skew3(_omega) + SimdSymToFull(_vsym), R);
    return R + dtStage * dRdt;
  }

  // Rotation vector of the finite rotation step that omega describes over dt: an angle
  // asin(|omega| * dt) about omega, since a finite step by an angle theta has
  // |omega| * dt = sin(theta). A negative dt gives the backward step. Only valid for 3D rotations
  // and |omega| * |dt| <= 1.
  Vec4r GetFiniteStepRotationVector(real dt) const {
    real const angle = ASin(Clamp(dt * Sqrt(NormSqr<3>(_omega)), -1_r, 1_r));
    // The step is dt * omega * angle / sin(angle).
    return (dt / Sinc(angle)) * _omega;
  }

  MOCHI_STRUCT_BEGIN(mochi::RigidBodyVel)
  MOCHI_FIELD_NAME(_vcom, "vcom")
  MOCHI_FIELD_NAME(_omega, "omega")
  MOCHI_FIELD_NAME(_vsym, "vsym")
  MOCHI_FIELD_NAME(_isVSymDirty, "isVSymDirty")
  MOCHI_STRUCT_END()

 protected:
  // Center of mass velocity in world coordinates
  Vec4r _vcom = SimdZero();

  // Angular velocity in world coordinates
  Vec4r _omega = SimdZero();

  // Symmetric part of the rotation matrix derivative
  VSymMatrix3x3r _vsym = {};

  // Flag to indicate that _omega was set externally and _vsym has not been updated yet
  bool _isVSymDirty = false;
};

// Computes the volume and centroid of a rigid body from its closed boundary triangle mesh. Each
// face contributes the signed tetrahedron it spans with the origin, so an open mesh's result
// depends on the origin.
inline void ComputeVolumeAndCentroid(
    Span<Real3 const> coordinates,
    Span<Int3 const> connectivity,
    Vec4r& outCentroid,
    real& outVolume) {
  // Accumulated in double for accuracy
  double volume = 0.0;
  Vec4d firstMoment = {};
  for (Int3 const& face : connectivity) {
    Vec4d const a = StaticCast<Vec4d>(ToSimd(coordinates[face[0]]));
    Vec4d const b = StaticCast<Vec4d>(ToSimd(coordinates[face[1]]));
    Vec4d const c = StaticCast<Vec4d>(ToSimd(coordinates[face[2]]));
    // det(a, b, c)/6, from the edges to reduce cancellation on small faces far from the origin
    double const tetVolume = (1.0 / 6.0) * Dot<3>(a, Cross3(b - a, c - a));
    volume += tetVolume;
    firstMoment += (0.25 * (a + b + c)) * tetVolume;
  }

  outVolume = StaticCast<real>(volume);
  outCentroid = StaticCast<Vec4r>(firstMoment / volume);
}

// Computes the second moment of inertia of a rigid body with uniform density from its tetrahedral
// mesh. A tetrahedron with unsigned volume V and vertices pᵢ relative to centerOfMass has second
// moment V/20 · (Σᵢ pᵢpᵢᵀ + ssᵀ) per unit density, with s = Σᵢ pᵢ.
inline VMatrix3x3r ComputeSecondMomentOfInertia(
    Span<Real3 const> coordinates,
    Span<Int4 const> connectivity,
    real density,
    Vec4r const& centerOfMass) {
  // Accumulated in double for accuracy
  Vec4d const center = StaticCast<Vec4d>(centerOfMass);
  VMatrix3x3d outInertia = {};
  for (Int4 const& tet : connectivity) {
    Vec4d const x0 = StaticCast<Vec4d>(ToSimd(coordinates[tet[0]]));
    Vec4d const x1 = StaticCast<Vec4d>(ToSimd(coordinates[tet[1]]));
    Vec4d const x2 = StaticCast<Vec4d>(ToSimd(coordinates[tet[2]]));
    Vec4d const x3 = StaticCast<Vec4d>(ToSimd(coordinates[tet[3]]));
    // 6 times the signed volume, from the original edges to limit rounding on small tetrahedra far
    // from centerOfMass
    double const det = Dot<3>(x1 - x0, Cross3(x2 - x0, x3 - x0));
    Vec4d const a = x0 - center;
    Vec4d const b = x1 - center;
    Vec4d const c = x2 - center;
    Vec4d const d = x3 - center;
    Vec4d const s = a + b + c + d;
    outInertia +=
        (Outer3(a, a) + Outer3(b, b) + Outer3(c, c) + Outer3(d, d) + Outer3(s, s)) * Abs(det);
  }

  outInertia *= static_cast<double>(density) / 120.0;
  return StaticCast<VMatrix3x3r>(outInertia);
}

// Computes the second moment of inertia of a rigid body with uniform density from its closed
// boundary triangle mesh. Each face (a, b, c) relative to centerOfMass contributes the second
// moment of the signed tetrahedron it spans with centerOfMass,
// det(a, b, c)/120 · (aaᵀ + bbᵀ + ccᵀ + ssᵀ) per unit density, with s = a + b + c.
inline VMatrix3x3r ComputeSecondMomentOfInertia(
    Span<Real3 const> coordinates,
    Span<Int3 const> connectivity,
    real density,
    Vec4r const& centerOfMass) {
  // Accumulated in double for accuracy
  Vec4d const center = StaticCast<Vec4d>(centerOfMass);
  VMatrix3x3d outInertia = {};
  for (Int3 const& face : connectivity) {
    Vec4d const a = StaticCast<Vec4d>(ToSimd(coordinates[face[0]])) - center;
    Vec4d const b = StaticCast<Vec4d>(ToSimd(coordinates[face[1]])) - center;
    Vec4d const c = StaticCast<Vec4d>(ToSimd(coordinates[face[2]])) - center;
    Vec4d const s = a + b + c;
    // det(a, b, c), from the edges to reduce cancellation on small faces far from centerOfMass
    double const det = Dot<3>(a, Cross3(b - a, c - a));
    outInertia += (Outer3(a, a) + Outer3(b, b) + Outer3(c, c) + Outer3(s, s)) * det;
  }

  outInertia *= static_cast<double>(density) / 120.0;
  return StaticCast<VMatrix3x3r>(outInertia);
}

// Computes the second moment of inertia of a sphere with given uniform density and radius
inline void ComputeSecondMomentOfInertiaSphere(real density, real radius, VMatrix3x3r& outInertia) {
  real radius2 = radius * radius;
  real mass = 4_r * density * kPI * radius * radius2 / 3_r;
  auto I = VDiagonalMatrix<3>(2_r * mass * radius2 / 5_r);
  outInertia = (VEye<3>() * 0.5_r * Trace3x3(I)) - I;
}

// Computes the second moment of inertia of a cuboid with given uniform density and dimensions
inline void
ComputeSecondMomentOfInertiaCuboid(real density, Vec4r const& sizes, VMatrix3x3r& outInertia) {
  Vec4r sizes2 = ToSimdDirection(sizes * sizes);
  real kMass = (density / 12_r) * HProd<3>(sizes);
  auto I = VDiagonalMatrix<3>(kMass * (HSum<3>(sizes2) - sizes2));
  outInertia = (VEye<3>() * 0.5_r * Trace3x3(I)) - I;
}

// Moves a rigid transform for time dt at constant velocity in Lie coordinates: linear velocity of a
// pivot (defined in local coordinates) and angular velocity, both in world coordinates. The
// rotation is the exponential of the rotation vector angularVelocityWorld * dt, so steps compose
// exactly. Exact inverse of FiniteDifferenceRigidTransformLie for rotations smaller than pi.
// WARNING: Do not use for transforms and velocities that carry rigid-body inertia (e.g., dynamic
// rigid actors, articulated links, free and spherical joints). Their velocities must use
// RigidBodyVel, whose convention matches the inertia terms.
[[nodiscard]] inline TransformRT IntegrateRigidTransformLie(
    real dt,
    TransformRT const& worldFromLocal,
    Vec4r const& pivotLocal,
    Vec4r const& linearVelocityWorld,
    Vec4r const& angularVelocityWorld) {
  Quaternion const rotation = Normalize(
      Quaternion::FromRotationVector(angularVelocityWorld * dt) * worldFromLocal.GetRotation());
  Vec4r const pivotWorld = worldFromLocal.TransformPoint(pivotLocal) + linearVelocityWorld * dt;
  return TransformRT{rotation, pivotWorld - rotation * pivotLocal};
}

// Computes the constant linear velocity of a pivot (defined in local coordinates) and the constant
// angular velocity in Lie coordinates, both in world coordinates, that move worldFromLocalPrev to
// worldFromLocal in time dt. Exact inverse of IntegrateRigidTransformLie.
// WARNING: Do not use for transforms and velocities that carry rigid-body inertia (e.g., dynamic
// rigid actors, articulated links, free and spherical joints). Their velocities must use
// RigidBodyVel, whose convention matches the inertia terms.
inline void FiniteDifferenceRigidTransformLie(
    real dt,
    TransformRT const& worldFromLocal,
    TransformRT const& worldFromLocalPrev,
    Vec4r const& pivotLocal,
    Vec4r& outLinearVelocityWorld,
    Vec4r& outAngularVelocityWorld) {
  real const invDt = 1_r / dt;
  outLinearVelocityWorld =
      (worldFromLocal.TransformPoint(pivotLocal) - worldFromLocalPrev.TransformPoint(pivotLocal)) *
      invDt;
  Quaternion const rotationDelta =
      worldFromLocal.GetRotation() * worldFromLocalPrev.GetRotation().GetConjugate();
  outAngularVelocityWorld = rotationDelta.VToRotationVector() * invDt;
}

// Convert a pose (using quaternion) to dofs (using rotation vector)
inline void ConvertRigidPoseToDofs(Span<real const> pose, Span<real> outDofs) {
  MOCHI_ASSERT_VERBOSE(pose.size() == RigidSize::kAll, "Invalid pose size");
  MOCHI_ASSERT_VERBOSE(outDofs.size() == RigidSize::kDAll, "Invalid dofs size");
  auto transform =
      TransformFromRawPose(AsConstView(pose).TopRows<RigidSize::kAll>(RigidSize::kAll));
  TransformToRawDofs(transform, AsView(outDofs).TopRows<RigidSize::kDAll>(RigidSize::kDAll));
}

// Convert dofs (using rotation vector) to pose (using quaternion)
inline void ConvertRigidDofsToPose(Span<real const> dofs, Span<real> outPose) {
  MOCHI_ASSERT_VERBOSE(dofs.size() == RigidSize::kDAll, "Invalid dofs size");
  MOCHI_ASSERT_VERBOSE(outPose.size() == RigidSize::kAll, "Invalid pose size");
  auto transform =
      TransformFromRawDofs(AsConstView(dofs).TopRows<RigidSize::kDAll>(RigidSize::kDAll));
  TransformToRawPose(transform, AsView(outPose).TopRows<RigidSize::kAll>(RigidSize::kAll));
}

// Convert dof flags to pose flags
inline void ConvertRigidDofFlagsToPoseFlags(Span<bool const> dofs, Span<bool> outPose) {
  MOCHI_ASSERT_VERBOSE(dofs.size() == RigidSize::kDAll, "Invalid dofs size");
  MOCHI_ASSERT_VERBOSE(outPose.size() == RigidSize::kAll, "Invalid pose size");
  MOCHI_ASSERT_VERBOSE(
      dofs[RigidSize::kDTrans] == dofs[RigidSize::kDTrans + 1] &&
          dofs[RigidSize::kDTrans] == dofs[RigidSize::kDTrans + 2],
      "Rotation indices must be all or none");
  // Copy translation indices
  std::copy(dofs.begin(), dofs.begin() + RigidSize::kDTrans, outPose.begin());
  // Set rotation indices
  std::fill(outPose.begin() + RigidSize::kTrans, outPose.end(), dofs[RigidSize::kDTrans]);
}

// Pull a finite-rotation-step-per-time covector back to omega in RigidBodyVel's convention.
inline Vec4r
ChainFiniteRotationStepGradientToOmega(RigidBodyVel const& velocity, real dt, Vec4r gradient) {
  Vec4r const rho = dt * velocity.GetOmegaAndVSym().first;
  real const normSqr = NormSqr<3>(rho);
  // |dt * omega| > 1 is unsupported. Clamp c like the forward.
  real const c = Sqrt(Max(0_r, 1_r - normSqr));
  Vec4r correction = Cross3(gradient, rho);
  if (c > 0_r) {
    correction += (Dot<3>(gradient, rho) / c) * rho;
  }
  return gradient + correction * (1_r / (1_r + c));
}

// In-place version on a 3-component rotational block.
inline void ChainFiniteRotationStepGradientToOmega(
    RigidBodyVel const& velocity,
    real dt,
    Span<real> outGradient) {
  MOCHI_ASSERT_VERBOSE(outGradient.size() == RigidSize::kDRot, "Expected a 3-component block.");
  Store<RigidSize::kDRot>(
      outGradient.data(),
      ChainFiniteRotationStepGradientToOmega(
          velocity, dt, Load<RigidSize::kDRot, Vec4r>(outGradient.data())));
}

// Pull an omega covector back to a finite-rotation-step-per-time covector in RigidBodyVel's
// convention. With G = (R - Rold) R^T / dt, whose skew and symmetric parts omega and vsym store,
// the transpose of d(omega)/d(step) is c I + dt G / 2, where c = 1 - dt tr(G) / 2 is the cosine of
// the step angle. vsym keeps the sign of c, so it holds for steps of any angle. For steps of up to
// a quarter turn, it inverts ChainFiniteRotationStepGradientToOmega.
inline Vec4r
ChainOmegaGradientToFiniteRotationStep(RigidBodyVel const& velocity, real dt, Vec4r gradient) {
  VMatrix3x3r const gradientT = velocity.GetFiniteRotationVelocityGradientT();
  real const c = 1_r - 0.5_r * dt * Trace3x3(gradientT);
  return c * gradient + (0.5_r * dt) * DotVecMat3x3(gradient, gradientT);
}

// In-place version on a 3-component rotational block.
inline void ChainOmegaGradientToFiniteRotationStep(
    RigidBodyVel const& velocity,
    real dt,
    Span<real> outGradient) {
  MOCHI_ASSERT_VERBOSE(outGradient.size() == RigidSize::kDRot, "Expected a 3-component block.");
  Store<RigidSize::kDRot>(
      outGradient.data(),
      ChainOmegaGradientToFiniteRotationStep(
          velocity, dt, Load<RigidSize::kDRot, Vec4r>(outGradient.data())));
}

// Given a Lie Jacobian dx/drot, with rot a rigid rotation, this function computes the
// Jacobian dx/drvec, with rvec expressing the rotation as a full rotation vector.
template <int kRowsAtCompileTime, krylov::Direction kMajorDirection, int kLeadingDim>
inline void TransportInputOfLieJacobian(
    Vec4r const& rvec,
    Matrix<
        real,
        kRowsAtCompileTime,
        RigidSize::kDRot,
        kMajorDirection,
        krylov::Ownership::View,
        kLeadingDim> outJacobian) {
  VMatrix3x3r transport = DRotIncrementDRotVector(rvec);
  MOCHI_FILO_STACK_ALLOCATOR(
      allocator, RigidSize::kDRot * 100 * sizeof(real)); // Stack memory for 100 rows
  Matrix<real, kRowsAtCompileTime, RigidSize::kDRot> aux(
      outJacobian.Rows(), RigidSize::kDRot, &allocator);
  aux = outJacobian * AsMatrixView(transport);
  outJacobian = aux;
}

// Given a Jacobian dx/drvec, with rvec a full rotation vector, this function computes the
// Lie Jacobian dx/drot. This inverts TransportInputOfLieJacobian.
template <int kRowsAtCompileTime, krylov::Direction kMajorDirection, int kLeadingDim>
inline void InverseTransportInputOfLieJacobian(
    Vec4r const& rvec,
    Matrix<
        real,
        kRowsAtCompileTime,
        RigidSize::kDRot,
        kMajorDirection,
        krylov::Ownership::View,
        kLeadingDim> outJacobian) {
  VMatrix3x3r transport = DRotVectorDRotIncrement(rvec);
  MOCHI_FILO_STACK_ALLOCATOR(
      allocator, RigidSize::kDRot * 100 * sizeof(real)); // Stack memory for 100 rows
  Matrix<real, kRowsAtCompileTime, RigidSize::kDRot> aux(
      outJacobian.Rows(), RigidSize::kDRot, &allocator);
  aux = outJacobian * AsMatrixView(transport);
  outJacobian = aux;
}

// Given a Lie Jacobian dx/dq, with q = (trans, rot) a rigid state, this function computes the
// Jacobian dx/du, with u expressing the rotation rot as a full rotation vector rvec.
template <int kRowsAtCompileTime, krylov::Direction kMajorDirection, int kLeadingDim>
inline void TransportInputOfLieJacobian(
    ColumnVectorView<real const, RigidSize::kDAll> u,
    Matrix<
        real,
        kRowsAtCompileTime,
        RigidSize::kDAll,
        kMajorDirection,
        krylov::Ownership::View,
        kLeadingDim> outJacobian) {
  // We only need to transport the rotation Jacobian
  TransportInputOfLieJacobian(
      Load<RigidSize::kDRot, Vec4r>(u.data() + RigidSize::kDTrans),
      outJacobian.template RightCols<RigidSize::kDRot>(RigidSize::kDRot));
}

// Given a Jacobian dx/du, with u expressing a rigid state's rotation as a full rotation vector,
// this function computes the Lie Jacobian dx/dq. This inverts TransportInputOfLieJacobian,
// transporting only the rotation columns.
template <int kRowsAtCompileTime, krylov::Direction kMajorDirection, int kLeadingDim>
inline void InverseTransportInputOfLieJacobian(
    ColumnVectorView<real const, RigidSize::kDAll> u,
    Matrix<
        real,
        kRowsAtCompileTime,
        RigidSize::kDAll,
        kMajorDirection,
        krylov::Ownership::View,
        kLeadingDim> outJacobian) {
  InverseTransportInputOfLieJacobian(
      Load<RigidSize::kDRot, Vec4r>(u.data() + RigidSize::kDTrans),
      outJacobian.template RightCols<RigidSize::kDRot>(RigidSize::kDRot));
}

// Given a Lie Jacobian drot/dx, with rot a rigid rotation, this function computes the
// Jacobian du/dx, with u expressing the rotation rot as a full rotation vector rvec.
template <int kColsAtCompileTime, krylov::Direction kMajorDirection, int kLeadingDim>
inline void TransportOutputOfLieJacobian(
    Vec4r const& rvec,
    Matrix<
        real,
        RigidSize::kDRot,
        kColsAtCompileTime,
        kMajorDirection,
        krylov::Ownership::View,
        kLeadingDim> outJacobian) {
  VMatrix3x3r transport = DRotVectorDRotIncrement(rvec);
  MOCHI_FILO_STACK_ALLOCATOR(
      allocator, RigidSize::kDRot * 100 * sizeof(real)); // Stack memory for 100 columns
  Matrix<real, RigidSize::kDRot, kColsAtCompileTime> aux(
      RigidSize::kDRot, outJacobian.Cols(), &allocator);
  aux = AsMatrixView(transport) * outJacobian;
  outJacobian = aux;
}

// Given a Lie Jacobian dq/dx, with q = (trans, rot) a rigid state, this function computes the
// Jacobian du/dx, with u expressing the rotation rot as a full rotation vector rvec.
template <int kColsAtCompileTime, krylov::Direction kMajorDirection, int kLeadingDim>
inline void TransportOutputOfLieJacobian(
    ColumnVectorView<real const, RigidSize::kDAll> u,
    Matrix<
        real,
        RigidSize::kDAll,
        kColsAtCompileTime,
        kMajorDirection,
        krylov::Ownership::View,
        kLeadingDim> outJacobian) {
  // We only need to transport the rotation Jacobian
  TransportOutputOfLieJacobian(
      Load<RigidSize::kDRot, Vec4r>(u.data() + RigidSize::kDTrans),
      outJacobian.template BottomRows<RigidSize::kDRot>(RigidSize::kDRot));
}

// Convert a constant torque to its moving-chart term in place.
inline void ConvertTorqueToChartTerm(Vec4r const& delta, Span<real> outTorque) {
  MOCHI_ASSERT_VERBOSE(outTorque.size() == RigidSize::kDRot, "Invalid torque size.");
  auto const torque = Load<RigidSize::kDRot, Vec4r>(outTorque.data());
  Store<RigidSize::kDRot>(outTorque.data(), Cross3(torque, delta));
}

// Given two rotations rotNew and rotOld, with relative rotation rotDelta = rotNew * rotOld^T, this
// operation implements the chain rule df/drotOld = df/drotDelta * drotDelta/drotOld.
inline void ChainRotationGradientDDeltaDOld(
    Quaternion const& rotNew,
    Quaternion const& rotOld,
    Vec4r& inOutGrad) {
  auto const rotDelta = rotNew * rotOld.GetConjugate();
  auto jac = lie::DMultRotaRotTRotbDRot(ToVMatrix3x3(rotDelta)); // rotDelta = rotNew * rotOld^T
  inOutGrad = DotVecMat3x3(inOutGrad, jac);
}

// Given two rigid transforms qNew and qOld, with relative transform qDelta, this operation
// implements the chain rule df/dqOld = df/dqDelta * dqDelta/dqOld.
inline void ChainRigidGradientDDeltaDOld(
    TransformRT const& qNew,
    TransformRT const& qOld,
    ColumnVectorView<real, RigidSize::kDAll> inOutGrad) {
  // For the translation: dxDelta/dxOld = - eye
  Store<RigidSize::kDTrans>(inOutGrad.data(), -Load<Vec4r>(inOutGrad.data()));
  // For the rotation: drDelta/drOld = - rDelta
  Vec4r rotGrad = Load<RigidSize::kDRot, Vec4r>(inOutGrad.data() + RigidSize::kDTrans);
  ChainRotationGradientDDeltaDOld(qNew.GetRotation(), qOld.GetRotation(), rotGrad);
  Store<RigidSize::kDRot>(inOutGrad.data() + RigidSize::kDTrans, rotGrad);
}

} // namespace mochi
