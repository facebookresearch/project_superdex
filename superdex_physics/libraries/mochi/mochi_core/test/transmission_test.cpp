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

#include <gtest/gtest.h>

#include <mochi_core/articulated_body/articulated_body.h>
#include <mochi_core/articulated_body/transmission.h>
#include <mochi_core/linear_algebra/matrix.h>
#include <mochi_core/test/mochi_test_helpers.h>
#include <mochi_core/utils/constants.h>
#include <mochi_core/utils/rand_utils.h>
#include <mochi_core/utils/rigid_body_size.h>

#include <cmath>
#include <limits>

using namespace mochi;
using namespace mochi::articulated;

namespace {

// Finite difference step size for derivative tests
constexpr real kEpsilon = 1e-5_r;

// Tolerance for comparing finite differences to analytical derivatives
constexpr real kRelativeTolerance = 2e-3_r;

// Helper function to verify that Force is the derivative of Energy w.r.t. displacement
// and that Stiffness is the derivative of Force w.r.t. displacement
void VerifyDerivatives(
    TransmissionActuator const* actuator,
    real displacement,
    real prevDisplacement,
    real timeStep) {
  // Get the analytical values using the new interface
  real energy{}, force{}, stiffness{};
  actuator->EnergyGradientHessian(
      displacement, prevDisplacement, timeStep, &energy, &force, &stiffness);

  // Compute dEnergy/dDisplacement using finite differences
  real energyPlus{}, energyMinus{};
  actuator->EnergyGradientHessian(
      displacement + kEpsilon, prevDisplacement, timeStep, &energyPlus, nullptr, nullptr);
  actuator->EnergyGradientHessian(
      displacement - kEpsilon, prevDisplacement, timeStep, &energyMinus, nullptr, nullptr);
  real const dEnergyDDisplacementFD = (energyPlus - energyMinus) / (2_r * kEpsilon);

  // Verify that Force is the derivative of Energy w.r.t. displacement
  if (Abs(force) > 1e-10_r) {
    EXPECT_NEAR_RTOL(dEnergyDDisplacementFD, force, kRelativeTolerance);
  } else {
    // Use absolute tolerance for near-zero values
    EXPECT_NEAR(dEnergyDDisplacementFD, force, 1e-6_r);
  }

  // Compute dForce/dDisplacement using finite differences
  real forcePlus{}, forceMinus{};
  actuator->EnergyGradientHessian(
      displacement + kEpsilon, prevDisplacement, timeStep, nullptr, &forcePlus, nullptr);
  actuator->EnergyGradientHessian(
      displacement - kEpsilon, prevDisplacement, timeStep, nullptr, &forceMinus, nullptr);
  real const dForceDDisplacementFD = (forcePlus - forceMinus) / (2_r * kEpsilon);

  // Verify that Stiffness is the derivative of Force w.r.t. displacement
  if (Abs(stiffness) > 1e-10_r) {
    EXPECT_NEAR_RTOL(dForceDDisplacementFD, stiffness, kRelativeTolerance);
  } else {
    // Use absolute tolerance for near-zero values
    EXPECT_NEAR(dForceDDisplacementFD, stiffness, 1e-6_r);
  }

  // Verify that PrevDisplacementGradient is the derivative of Energy w.r.t. prevDisplacement
  real const prevGradient =
      actuator->PrevDisplacementGradient(displacement, prevDisplacement, timeStep);
  real energyPrevPlus{}, energyPrevMinus{};
  actuator->EnergyGradientHessian(
      displacement, prevDisplacement + kEpsilon, timeStep, &energyPrevPlus, nullptr, nullptr);
  actuator->EnergyGradientHessian(
      displacement, prevDisplacement - kEpsilon, timeStep, &energyPrevMinus, nullptr, nullptr);
  real const dEnergyDPrevDisplacementFD = (energyPrevPlus - energyPrevMinus) / (2_r * kEpsilon);
  if (Abs(prevGradient) > 1e-10_r) {
    EXPECT_NEAR_RTOL(dEnergyDPrevDisplacementFD, prevGradient, kRelativeTolerance);
  } else {
    EXPECT_NEAR(dEnergyDPrevDisplacementFD, prevGradient, 1e-6_r);
  }
}

} // namespace

/*************************************************************************************************/
// DisplacementControlActuator Tests
/*************************************************************************************************/

TEST(TransmissionActuator, DisplacementControlActuator_PositiveDisplacement) {
  real const targetDisplacement = 0.01_r;
  real const stiffness = 1e5_r;
  real const damping = 1e3_r;
  DisplacementControlActuator actuator(targetDisplacement, stiffness, damping);

  real const displacement = 0.02_r;
  real const prevDisplacement = 0.01_r;
  real const timeStep = 0.01_r;

  VerifyDerivatives(&actuator, displacement, prevDisplacement, timeStep);
}

TEST(TransmissionActuator, DisplacementControlActuator_NegativeDisplacement) {
  real const targetDisplacement = 0.01_r;
  real const stiffness = 1e5_r;
  real const damping = 1e3_r;
  DisplacementControlActuator actuator(targetDisplacement, stiffness, damping);

  real const displacement = -0.01_r;
  real const prevDisplacement = 0_r;
  real const timeStep = 0.01_r;

  VerifyDerivatives(&actuator, displacement, prevDisplacement, timeStep);
}

TEST(TransmissionActuator, DisplacementControlActuator_CompressionState) {
  // Test when transmission is in compression (displacement < targetDisplacement).
  real const targetDisplacement = 0.02_r;
  real const stiffness = 1e5_r;
  // Note that damping would complicate this, since we could be below the target but still have
  // force, depending on the sign of the velocity. Using zero damping in this test.
  real const damping = 0_r;
  DisplacementControlActuator actuator(targetDisplacement, stiffness, damping);

  real const displacement = 0.01_r; // Below target, in compression
  real const prevDisplacement = 0_r;
  real const timeStep = 0.01_r;

  // In compression with the default `allowCompressiveForce = false`, energy, force, and stiffness
  // should all be zero.
  real energy{}, force{}, computedStiffness{};
  actuator.EnergyGradientHessian(
      displacement, prevDisplacement, timeStep, &energy, &force, &computedStiffness);
  EXPECT_NEAR(energy, 0_r, 1e-10_r);
  EXPECT_NEAR(force, 0_r, 1e-10_r);
  EXPECT_NEAR(computedStiffness, 0_r, 1e-10_r);

  // Derivatives should still be consistent
  VerifyDerivatives(&actuator, displacement, prevDisplacement, timeStep);
}

TEST(TransmissionActuator, DisplacementControlActuator_MultipleDisplacements) {
  real const targetDisplacement = 0.01_r;
  real const stiffness = 1e5_r;
  real const damping = 1e3_r;
  DisplacementControlActuator actuator(targetDisplacement, stiffness, damping);

  real const timeStep = 0.01_r;
  real const prevDisplacement = 0.005_r;

  // Test a range of displacements
  DynamicArray<real> displacements = {-0.01_r, -0.005_r, 0.005_r, 0.015_r, 0.02_r, 0.03_r};

  for (real displacement : displacements) {
    VerifyDerivatives(&actuator, displacement, prevDisplacement, timeStep);
  }

  // The energy is continuous where the rope goes slack, at the root of the force.
  real const dampingOverDt = damping / timeStep;
  real const slackDisplacement =
      (stiffness * targetDisplacement + dampingOverDt * prevDisplacement) /
      (stiffness + dampingOverDt);
  for (real const offset : {-1e-6_r, 1e-6_r}) {
    real energy{};
    actuator.EnergyGradientHessian(
        slackDisplacement + offset, prevDisplacement, timeStep, &energy, nullptr, nullptr);
    EXPECT_NEAR(energy, 0_r, 1e-6_r);
  }
}

TEST(TransmissionActuator, DisplacementControlActuator_StateVariables) {
  real const initialTarget = 0.015_r;
  real const stiffness = 1e5_r;
  real const damping = 0_r;
  DisplacementControlActuator actuator(initialTarget, stiffness, damping);

  EXPECT_EQ(actuator.GetNumStateVariables(), 1);

  // Verify initial state variable can be retrieved (should be bitwise identical)
  DynamicArray<real> outStateVars(1);
  actuator.GetStateVariables(MakeSpan(outStateVars));
  EXPECT_EQ(outStateVars[0], initialTarget);

  // Set new state variable and verify it can be retrieved
  real const newTarget = -0.03_r;
  DynamicArray<real> newStateVars = {newTarget};
  actuator.SetStateVariables(MakeConstSpan(newStateVars), test::ExpectOK{});

  actuator.GetStateVariables(MakeSpan(outStateVars));
  EXPECT_EQ(outStateVars[0], newTarget);
}

TEST(TransmissionActuator, DisplacementControlActuator_AllowCompressiveForce) {
  // Same parameters as DisplacementControlActuator_CompressionState but with compression allowed,
  // verifying that a compressive force is now produced rather than clamped.
  real const targetDisplacement = 0.02_r;
  real const stiffness = 1e5_r;
  real const damping = 0_r;
  bool const allowCompressiveForce = true;
  DisplacementControlActuator actuator(
      targetDisplacement, stiffness, damping, allowCompressiveForce);

  real const displacement = 0.01_r; // Below target, in compression
  real const prevDisplacement = 0_r;
  real const timeStep = 0.01_r;

  real energy{}, force{}, computedStiffness{};
  actuator.EnergyGradientHessian(
      displacement, prevDisplacement, timeStep, &energy, &force, &computedStiffness);

  // With compressive force allowed, expect negative force and non-zero energy/stiffness.
  real const dDisplacement = displacement - targetDisplacement;
  real const expectedForce = stiffness * dDisplacement;
  EXPECT_NEAR_RTOL(force, expectedForce, kRelativeTolerance);
  EXPECT_GT(energy, 0_r);
  EXPECT_NEAR_RTOL(computedStiffness, stiffness, kRelativeTolerance);

  // Derivatives should still be consistent through the (formerly clamped) region.
  VerifyDerivatives(&actuator, displacement, prevDisplacement, timeStep);
}

TEST(TransmissionActuator, DisplacementControlActuator_InfiniteTimeStep) {
  // Quasi-static solves (e.g. the IK solver) step with an infinite time step to drop the inertial
  // terms, so every output must stay finite. The damping term is the one at risk: it is
  // d*(dx/dt)^2*dt, which evaluates as 0*inf == NaN if written with a trailing multiply. A NaN
  // energy silently defeats merit-based line searches, so assert finiteness explicitly.
  real const targetDisplacement = 0.02_r;
  real const stiffness = 1e5_r;
  // Past the target, so that the rope-like mode stays out of the clamped branch, which returns
  // zeros and would hide a NaN.
  real const displacement = 0.05_r;
  real const prevDisplacement = 0_r;
  real const infiniteTimeStep = std::numeric_limits<real>::infinity();

  real const dDisplacement = displacement - targetDisplacement;
  real const expectedForce = stiffness * dDisplacement;
  real const expectedEnergy = 0.5_r * stiffness * Sqr(dDisplacement);

  // Sweep zero and non-zero damping: an infinite time step must stay finite for any damping value,
  // including zero, since the damping term is what risks a 0*inf == NaN. Sweep both modes, whose
  // energy formulas differ.
  for (bool const allowCompressiveForce : {false, true}) {
    for (real const damping : {0_r, 1e3_r}) {
      DisplacementControlActuator actuator(
          targetDisplacement, stiffness, damping, allowCompressiveForce);

      real energy{}, force{}, computedStiffness{};
      actuator.EnergyGradientHessian(
          displacement, prevDisplacement, infiniteTimeStep, &energy, &force, &computedStiffness);

      EXPECT_TRUE(IsFinite(energy));
      EXPECT_TRUE(IsFinite(force));
      EXPECT_TRUE(IsFinite(computedStiffness));

      // An infinite time step means zero velocity, so damping drops out of all three outputs and
      // only the stiffness penalty remains.
      EXPECT_NEAR_RTOL(energy, expectedEnergy, kRelativeTolerance);
      EXPECT_NEAR_RTOL(force, expectedForce, kRelativeTolerance);
      EXPECT_NEAR_RTOL(computedStiffness, stiffness, kRelativeTolerance);
    }
  }
}

TEST(TransmissionActuator, DisplacementControlActuator_FiniteTimeStepEnergyIncludesDamping) {
  // Unlike the other DisplacementControl tests, which only check derivative consistency via
  // VerifyDerivatives, this pins the absolute closed-form energy (including the damping term) for a
  // finite time step, guarding the dt-safe damping energy against a scaling error.
  real const targetDisplacement = 0.02_r;
  real const stiffness = 1e5_r;
  real const damping = 1e3_r;
  bool const allowCompressiveForce = true;
  DisplacementControlActuator actuator(
      targetDisplacement, stiffness, damping, allowCompressiveForce);

  real const displacement = 0.05_r;
  real const prevDisplacement = 0.01_r;
  real const timeStep = 0.01_r;

  real energy{};
  actuator.EnergyGradientHessian(
      displacement, prevDisplacement, timeStep, &energy, nullptr, nullptr);

  real const dDisplacement = displacement - targetDisplacement;
  real const velocity = (displacement - prevDisplacement) / timeStep;
  real const expectedEnergy =
      0.5_r * (stiffness * Sqr(dDisplacement) + damping * Sqr(velocity) * timeStep);
  EXPECT_NEAR_RTOL(energy, expectedEnergy, kRelativeTolerance);

  VerifyDerivatives(&actuator, displacement, prevDisplacement, timeStep);
}

/*************************************************************************************************/
// ForceControlActuator Tests
/*************************************************************************************************/

TEST(TransmissionActuator, ForceControlActuator_PositiveForce) {
  real const force = 100_r;
  ForceControlActuator actuator(force, test::ExpectOK{});

  real const displacement = 0.01_r;
  real const prevDisplacement = 0_r;
  real const timeStep = 0.01_r;

  VerifyDerivatives(&actuator, displacement, prevDisplacement, timeStep);
}

TEST(TransmissionActuator, ForceControlActuator_ZeroForce) {
  real const force = 0_r;
  ForceControlActuator actuator(force, test::ExpectOK{});

  real const displacement = 0.01_r;
  real const prevDisplacement = 0_r;
  real const timeStep = 0.01_r;

  real computedForce{}, computedStiffness{};
  actuator.EnergyGradientHessian(
      displacement, prevDisplacement, timeStep, nullptr, &computedForce, &computedStiffness);
  EXPECT_NEAR(computedForce, 0_r, 1e-10_r);
  EXPECT_NEAR(computedStiffness, 0_r, 1e-10_r);

  VerifyDerivatives(&actuator, displacement, prevDisplacement, timeStep);
}

TEST(TransmissionActuator, ForceControlActuator_MultipleDisplacements) {
  real const force = 100_r;
  ForceControlActuator actuator(force, test::ExpectOK{});

  real const timeStep = 0.01_r;
  real const prevDisplacement = 0_r;

  // Test various displacements - force should be constant
  DynamicArray<real> displacements = {-0.01_r, 0.01_r, 0.02_r, 0.05_r};

  for (real displacement : displacements) {
    real computedForce{}, computedStiffness{};
    actuator.EnergyGradientHessian(
        displacement, prevDisplacement, timeStep, nullptr, &computedForce, &computedStiffness);
    EXPECT_NEAR(computedForce, force, 1e-10_r);
    EXPECT_NEAR(computedStiffness, 0_r, 1e-10_r);
    VerifyDerivatives(&actuator, displacement, prevDisplacement, timeStep);
  }
}

TEST(TransmissionActuator, ForceControlActuator_StateVariables) {
  real const initialForce = 150_r;
  ForceControlActuator actuator(initialForce, test::ExpectOK{});

  EXPECT_EQ(actuator.GetNumStateVariables(), 1);

  // Verify initial state variable can be retrieved (should be bitwise identical)
  DynamicArray<real> outStateVars(1);
  actuator.GetStateVariables(MakeSpan(outStateVars));
  EXPECT_EQ(outStateVars[0], initialForce);

  // Set new state variable and verify it can be retrieved
  real const newForce = 300_r;
  DynamicArray<real> newStateVars = {newForce};
  actuator.SetStateVariables(MakeConstSpan(newStateVars), test::ExpectOK{});

  actuator.GetStateVariables(MakeSpan(outStateVars));
  EXPECT_EQ(outStateVars[0], newForce);

  DynamicArray<real> compressiveStateVars = {-200_r};
  actuator.SetStateVariables(MakeConstSpan(compressiveStateVars), test::ExpectNotOK{});
  actuator.GetStateVariables(MakeSpan(outStateVars));
  EXPECT_EQ(outStateVars[0], newForce);
}

TEST(TransmissionActuator, ForceControlActuator_AllowCompressiveForce) {
  // With the default flag, negative forces are rejected with an error.
  ForceControlActuator(-50_r, test::ExpectNotOK{});

  // With allowCompressiveForce = true, negative forces are accepted and round-tripped through
  // SetStateVariables / GetStateVariables.
  bool const allowCompressiveForce = true;
  real const initialForce = -75_r;
  ForceControlActuator actuator(initialForce, test::ExpectOK{}, allowCompressiveForce);

  DynamicArray<real> outStateVars(1);
  actuator.GetStateVariables(MakeSpan(outStateVars));
  EXPECT_EQ(outStateVars[0], initialForce);

  // Setting a negative state variable should not produce an error either.
  real const newForce = -200_r;
  DynamicArray<real> newStateVars = {newForce};
  actuator.SetStateVariables(MakeConstSpan(newStateVars), test::ExpectOK{});
  actuator.GetStateVariables(MakeSpan(outStateVars));
  EXPECT_EQ(outStateVars[0], newForce);

  // The reported gradient should be the (negative) force itself, unclamped.
  real const displacement = 0.01_r;
  real computedForce{};
  actuator.EnergyGradientHessian(displacement, 0_r, 0.01_r, nullptr, &computedForce, nullptr);
  EXPECT_EQ(computedForce, newForce);
}

/*************************************************************************************************/
// McKibbenActuator Tests
/*************************************************************************************************/

TEST(TransmissionActuator, McKibbenActuator_PositivePressure) {
  real const pressure = 1e5_r;
  real const minimumPressure = 0_r;
  real const threadLength = 0.1_r;
  real const numberOfWraps = 10_r;
  real const deflatedStiffness = 1e3_r;
  real const deflatedEquilibriumLength = 0.05_r;

  McKibbenActuator actuator(
      pressure,
      minimumPressure,
      threadLength,
      numberOfWraps,
      deflatedStiffness,
      deflatedEquilibriumLength);

  real const displacement = 0.01_r;
  real const prevDisplacement = 0_r;
  real const timeStep = 0.01_r;

  VerifyDerivatives(&actuator, displacement, prevDisplacement, timeStep);
}

TEST(TransmissionActuator, McKibbenActuator_BelowMinimumPressure) {
  real const pressure = 50_r; // Below minimum
  real const minimumPressure = 100_r;
  real const threadLength = 0.1_r;
  real const numberOfWraps = 10_r;
  real const deflatedStiffness = 1e3_r;
  real const deflatedEquilibriumLength = 0.05_r;

  McKibbenActuator actuator(
      pressure,
      minimumPressure,
      threadLength,
      numberOfWraps,
      deflatedStiffness,
      deflatedEquilibriumLength);

  real const displacement = 0.01_r;
  real const prevDisplacement = 0_r;
  real const timeStep = 0.01_r;

  // When pressure is below minimum, only deflated stiffness contributes
  real const expectedForce = deflatedStiffness * displacement;
  real computedForce{};
  actuator.EnergyGradientHessian(
      displacement, prevDisplacement, timeStep, nullptr, &computedForce, nullptr);
  EXPECT_NEAR(computedForce, expectedForce, 1e-6_r);

  VerifyDerivatives(&actuator, displacement, prevDisplacement, timeStep);
}

TEST(TransmissionActuator, McKibbenActuator_NegativeDisplacement) {
  real const pressure = 1e5_r;
  real const minimumPressure = 0_r;
  real const threadLength = 0.1_r;
  real const numberOfWraps = 10_r;
  real const deflatedStiffness = 1e3_r;
  real const deflatedEquilibriumLength = 0.05_r;

  McKibbenActuator actuator(
      pressure,
      minimumPressure,
      threadLength,
      numberOfWraps,
      deflatedStiffness,
      deflatedEquilibriumLength);

  real const prevDisplacement = 0_r;
  real const timeStep = 0.01_r;

  // In compression, energy and force should be zero, including past the tension's negative root
  // (-4.29 with these parameters), where the muscle length is negative.
  for (real const displacement : {-0.01_r, -5_r}) {
    real energy{}, force{}, stiffness{};
    actuator.EnergyGradientHessian(
        displacement, prevDisplacement, timeStep, &energy, &force, &stiffness);
    EXPECT_NEAR(energy, 0_r, 1e-10_r);
    EXPECT_NEAR(force, 0_r, 1e-10_r);
    EXPECT_NEAR(stiffness, 0_r, 1e-10_r);

    VerifyDerivatives(&actuator, displacement, prevDisplacement, timeStep);
  }
}

TEST(TransmissionActuator, McKibbenActuator_MultipleDisplacements) {
  real const pressure = 1e5_r;
  real const minimumPressure = 0_r;
  real const threadLength = 0.1_r;
  real const numberOfWraps = 10_r;
  real const deflatedStiffness = 1e3_r;
  real const deflatedEquilibriumLength = 0.05_r;

  McKibbenActuator actuator(
      pressure,
      minimumPressure,
      threadLength,
      numberOfWraps,
      deflatedStiffness,
      deflatedEquilibriumLength);

  real const timeStep = 0.01_r;
  real const prevDisplacement = 0_r;

  // Test a range of displacements
  DynamicArray<real> displacements = {0.001_r, 0.005_r, 0.01_r, 0.02_r, 0.03_r};

  for (real displacement : displacements) {
    VerifyDerivatives(&actuator, displacement, prevDisplacement, timeStep);
  }

  // The energy vanishes where the muscle goes slack, at the positive root of the tension
  // a * L^2 + k * L - c in the muscle length L.
  real const a = 0.75_r * (pressure - minimumPressure) / (kPI * Sqr(numberOfWraps));
  real const c = a * Sqr(threadLength) / 3_r + deflatedStiffness * deflatedEquilibriumLength;
  real const slackDisplacement =
      (Sqrt(Sqr(deflatedStiffness) + 4_r * a * c) - deflatedStiffness) / (2_r * a) -
      deflatedEquilibriumLength;
  real energy{}, tension{};
  actuator.EnergyGradientHessian(
      slackDisplacement + 1e-6_r, prevDisplacement, timeStep, &energy, &tension, nullptr);
  EXPECT_NEAR(energy, 0_r, 1e-6_r);
  EXPECT_GT(tension, 0_r);
}

TEST(TransmissionActuator, McKibbenActuator_StateVariables) {
  real const initialPressure = 1.5e5_r;
  real const minimumPressure = 0_r;
  real const threadLength = 0.1_r;
  real const numberOfWraps = 10_r;
  real const deflatedStiffness = 1e3_r;
  real const deflatedEquilibriumLength = 0.05_r;

  McKibbenActuator actuator(
      initialPressure,
      minimumPressure,
      threadLength,
      numberOfWraps,
      deflatedStiffness,
      deflatedEquilibriumLength);

  EXPECT_EQ(actuator.GetNumStateVariables(), 1);

  // Verify initial state variable can be retrieved (should be bitwise identical)
  DynamicArray<real> outStateVars(1);
  actuator.GetStateVariables(MakeSpan(outStateVars));
  EXPECT_EQ(outStateVars[0], initialPressure);

  // Set new state variable and verify it can be retrieved
  real const newPressure = 3e5_r;
  DynamicArray<real> newStateVars = {newPressure};
  actuator.SetStateVariables(MakeConstSpan(newStateVars), test::ExpectOK{});

  actuator.GetStateVariables(MakeSpan(outStateVars));
  EXPECT_EQ(outStateVars[0], newPressure);
}

/*************************************************************************************************/
// Transmission Displacement Jacobian Tests
/*************************************************************************************************/

TEST(Transmission, LinearTransmission_DisplacementJacobianOverwritesAndAccumulatesTerms) {
  DynamicArray<ArticulatedJointType> const jointTypes(3, ArticulatedJointType::Revolute);
  auto const dofInfo = SetupJointDofs(MakeConstSpan(jointTypes));
  auto const poseInfo = SetupJointPose(MakeConstSpan(jointTypes));
  DynamicArray<int> const jointIndices = {2, 0, 2};
  DynamicArray<real> const jointCoefficients = {0.4_r, -0.3_r, 0.6_r};
  LinearTransmission const transmission(
      MakeConstSpan(jointIndices),
      MakeConstSpan(jointCoefficients),
      MakeConstSpan(dofInfo),
      MakeConstSpan(poseInfo),
      {});

  ArticulatedJacobian const bodyJacobian(ParentIndexArray{-1, 0, 1}, MakeConstSpan(dofInfo));
  DynamicArray<real> jacobian(3, 911_r);
  transmission.DisplacementJacobian({}, bodyJacobian, MakeSpan(jacobian));

  DynamicArray<real> const expected = {-0.3_r, 0_r, 1_r};
  EXPECT_SPAN_EQ(MakeConstSpan(jacobian), MakeConstSpan(expected));
}

/*************************************************************************************************/
// Transmission Residual Derivative Tests
/*************************************************************************************************/

namespace {

// Helper function to verify that Residual is the gradient of Energy w.r.t. the pose of gradTarget:
// stageStartPose for GradTarget::Previous, currentPose otherwise.
void VerifyResidualIsEnergyGradientWrt(
    GradTarget gradTarget,
    Transmission const* transmission,
    Span<real const> currentPose,
    Span<real const> stageStartPose,
    real timeStep,
    Span<TransformRT const> currentLinkTransforms = {},
    Span<TransformRT const> stageStartLinkTransforms = {},
    ArticulatedJacobian const& bodyJacobian = ArticulatedJacobian({}, {}),
    int numDirections = 5) {
  int const numDofs = isize(currentPose);

  // Compute energy and residual at current pose
  AssemblyParams assemblyParams{
      .assemObj = true, .assemRes = true, .assemDRes = false, .gradTarget = gradTarget};
  double energy = 0.0;
  DynamicArray<real> residual(numDofs, 0_r);
  Matrix<real> dresidual = Matrix<real>::Zero(numDofs, numDofs);
  transmission->AddObjResDRes(
      currentLinkTransforms,
      stageStartLinkTransforms,
      bodyJacobian,
      currentPose,
      stageStartPose,
      timeStep,
      assemblyParams,
      energy,
      MakeSpan(residual),
      /*outLinkResidual*/ {},
      dresidual);

  // Random number generator for perturbation directions
  int constexpr kSeed = 54321;
  mochi_default_random_engine randomGenerator = RandomGenerator(kSeed);

  // Test with multiple random perturbation directions
  for (int testIter = 0; testIter < numDirections; ++testIter) {
    // Create a random perturbation direction
    DynamicArray<real> direction(numDofs);
    for (int i = 0; i < numDofs; ++i) {
      direction[i] = RandomUniformValue(randomGenerator, -1_r, 1_r);
    }

    // Normalize the direction for better numerical stability
    real directionNorm = 0_r;
    for (int i = 0; i < numDofs; ++i) {
      directionNorm += direction[i] * direction[i];
    }
    directionNorm = Sqrt(directionNorm);
    if (directionNorm > 1e-10_r) {
      for (int i = 0; i < numDofs; ++i) {
        direction[i] /= directionNorm;
      }
    }

    // Compute directional derivative using residual: residual · direction
    real directionalDerivative = 0_r;
    for (int i = 0; i < numDofs; ++i) {
      directionalDerivative += residual[i] * direction[i];
    }

    // Compute directional derivative using finite differences
    bool const previous = gradTarget == GradTarget::Previous;
    Span<real const> const pose = previous ? stageStartPose : currentPose;
    DynamicArray<real> perturbedPose(pose.begin(), pose.end());
    for (int i = 0; i < numDofs; ++i) {
      perturbedPose[i] += kEpsilon * direction[i];
    }

    double perturbedEnergy = 0.0;
    DynamicArray<real> dummyResidual(numDofs, 0_r);
    Matrix<real> dummyDResidual = Matrix<real>::Zero(numDofs, numDofs);
    transmission->AddObjResDRes(
        currentLinkTransforms,
        stageStartLinkTransforms,
        bodyJacobian,
        previous ? currentPose : MakeConstSpan(perturbedPose),
        previous ? MakeConstSpan(perturbedPose) : stageStartPose,
        timeStep,
        assemblyParams,
        perturbedEnergy,
        MakeSpan(dummyResidual),
        /*outLinkResidual*/ {},
        dummyDResidual);

    real const directionalDerivativeFD = (perturbedEnergy - energy) / kEpsilon;

    // Compare directional derivatives
    if (Abs(directionalDerivative) > 1e-8_r) {
      EXPECT_NEAR_RTOL(directionalDerivativeFD, directionalDerivative, kRelativeTolerance);
    } else {
      // Use absolute tolerance for near-zero values
      EXPECT_NEAR(directionalDerivativeFD, directionalDerivative, 1e-5_r);
    }
  }
}

// Helper function to verify that Residual is the gradient of Energy w.r.t. currentPose for
// GradTarget::Current and w.r.t. stageStartPose for GradTarget::Previous.
void VerifyResidualIsEnergyGradient(
    Transmission const* transmission,
    Span<real const> currentPose,
    Span<real const> stageStartPose,
    real timeStep,
    Span<TransformRT const> currentLinkTransforms = {},
    Span<TransformRT const> stageStartLinkTransforms = {},
    ArticulatedJacobian const& bodyJacobian = ArticulatedJacobian({}, {}),
    int numDirections = 5) {
  for (GradTarget const gradTarget : {GradTarget::Current, GradTarget::Previous}) {
    VerifyResidualIsEnergyGradientWrt(
        gradTarget,
        transmission,
        currentPose,
        stageStartPose,
        timeStep,
        currentLinkTransforms,
        stageStartLinkTransforms,
        bodyJacobian,
        numDirections);
  }
}

// Helper function to verify that DResidual is the directional derivative of Residual w.r.t.
// currentPose
void VerifyDResidualDerivative(
    Transmission const* transmission,
    Span<real const> currentPose,
    Span<real const> stageStartPose,
    real timeStep,
    Span<TransformRT const> currentLinkTransforms = {},
    Span<TransformRT const> stageStartLinkTransforms = {},
    ArticulatedJacobian const& bodyJacobian = ArticulatedJacobian({}, {}),
    int numDirections = 5) {
  int const numDofs = isize(currentPose);

  // Compute residual and dresidual at current pose
  AssemblyParams assemblyParams{.assemObj = false, .assemRes = true, .assemDRes = true};
  double energy = 0.0;
  DynamicArray<real> residual(numDofs, 0_r);
  Matrix<real> dresidual = Matrix<real>::Zero(numDofs, numDofs);
  transmission->AddObjResDRes(
      currentLinkTransforms,
      stageStartLinkTransforms,
      bodyJacobian,
      currentPose,
      stageStartPose,
      timeStep,
      assemblyParams,
      energy,
      MakeSpan(residual),
      /*outLinkResidual*/ {},
      dresidual);

  // Random number generator for perturbation directions
  int constexpr kSeed = 12345;
  mochi_default_random_engine randomGenerator = RandomGenerator(kSeed);

  // Test with multiple random perturbation directions
  for (int testIter = 0; testIter < numDirections; ++testIter) {
    // Create a random perturbation direction
    DynamicArray<real> direction(numDofs);
    for (int i = 0; i < numDofs; ++i) {
      direction[i] = RandomUniformValue(randomGenerator, -1_r, 1_r);
    }

    // Normalize the direction for better numerical stability
    real directionNorm = 0_r;
    for (int i = 0; i < numDofs; ++i) {
      directionNorm += direction[i] * direction[i];
    }
    directionNorm = Sqrt(directionNorm);
    if (directionNorm > 1e-10_r) {
      for (int i = 0; i < numDofs; ++i) {
        direction[i] /= directionNorm;
      }
    }

    // Compute directional derivative using dresidual: dresidual * direction
    DynamicArray<real> directionalDerivative(numDofs, 0_r);
    for (int i = 0; i < numDofs; ++i) {
      for (int j = 0; j < numDofs; ++j) {
        directionalDerivative[i] += dresidual(i, j) * direction[j];
      }
    }

    // Compute directional derivative using finite differences
    DynamicArray<real> perturbedPose(currentPose.begin(), currentPose.end());
    for (int i = 0; i < numDofs; ++i) {
      perturbedPose[i] += kEpsilon * direction[i];
    }

    double perturbedEnergy = 0.0;
    DynamicArray<real> perturbedResidual(numDofs, 0_r);
    Matrix<real> dummyDResidual = Matrix<real>::Zero(numDofs, numDofs);
    transmission->AddObjResDRes(
        currentLinkTransforms,
        stageStartLinkTransforms,
        bodyJacobian,
        MakeConstSpan(perturbedPose),
        stageStartPose,
        timeStep,
        assemblyParams,
        perturbedEnergy,
        MakeSpan(perturbedResidual),
        /*outLinkResidual*/ {},
        dummyDResidual);

    DynamicArray<real> directionalDerivativeFD(numDofs);
    for (int i = 0; i < numDofs; ++i) {
      directionalDerivativeFD[i] = (perturbedResidual[i] - residual[i]) / kEpsilon;
    }

    // Compare directional derivatives
    for (int i = 0; i < numDofs; ++i) {
      if (Abs(directionalDerivative[i]) > 1e-8_r) {
        EXPECT_NEAR_RTOL(directionalDerivativeFD[i], directionalDerivative[i], kRelativeTolerance);
      } else {
        // Use absolute tolerance for near-zero values
        EXPECT_NEAR(directionalDerivativeFD[i], directionalDerivative[i], 1e-5_r);
      }
    }
  }
}

} // namespace

TEST(Transmission, LinearTransmission_DResidualDerivative_SingleRevoluteJoint) {
  // Create a simple articulated body with a single revolute joint
  DynamicArray<ArticulatedJointType> jointTypes = {ArticulatedJointType::Revolute};
  auto dofInfo = SetupJointDofs(MakeConstSpan(jointTypes));
  auto poseInfo = SetupJointPose(MakeConstSpan(jointTypes));

  // Create a LinearTransmission that wraps around the revolute joint
  DynamicArray<int> jointIndices = {0};
  DynamicArray<real> jointCoefficients = {0.05_r};

  // Create a DisplacementControlActuator with target displacement
  real const targetDisplacement = 0.01_r;
  real const stiffness = 1e1_r;
  real const damping = 1_r;
  auto actuator =
      std::make_unique<DisplacementControlActuator>(targetDisplacement, stiffness, damping);

  LinearTransmission transmission(
      MakeConstSpan(jointIndices),
      MakeConstSpan(jointCoefficients),
      MakeConstSpan(dofInfo),
      MakeConstSpan(poseInfo),
      std::move(actuator));

  // Set up poses (single revolute joint has 1 DOF - rotation angle)
  real const currentAngle = 0.3_r;
  real const previousAngle = 0.2_r;
  real const timeStep = 0.01_r;

  DynamicArray<real> currentPose = {currentAngle};
  DynamicArray<real> previousPose = {previousAngle};

  // Verify that AddResidualContribution is the gradient of Energy
  VerifyResidualIsEnergyGradient(
      &transmission, MakeConstSpan(currentPose), MakeConstSpan(previousPose), timeStep);

  // Verify that AddDResidualContribution correctly computes the derivative
  VerifyDResidualDerivative(
      &transmission, MakeConstSpan(currentPose), MakeConstSpan(previousPose), timeStep);
}

TEST(Transmission, LinearTransmission_DResidualDerivative_TwoRevoluteJoints) {
  // Create an articulated body with two revolute joints
  DynamicArray<ArticulatedJointType> jointTypes = {
      ArticulatedJointType::Revolute, // Joint 0: rotate around z-axis
      ArticulatedJointType::Revolute // Joint 1: rotate around z-axis
  };
  auto dofInfo = SetupJointDofs(MakeConstSpan(jointTypes));
  auto poseInfo = SetupJointPose(MakeConstSpan(jointTypes));

  // Create a LinearTransmission that wraps around both joints
  DynamicArray<int> jointIndices = {0, 1};
  DynamicArray<real> jointCoefficients = {0.05_r, 0.04_r}; // Different coefficients

  // Create a DisplacementControlActuator
  real const targetDisplacement = 0.02_r;
  real const stiffness = 5e1_r;
  real const damping = 1e-1_r;
  auto actuator =
      std::make_unique<DisplacementControlActuator>(targetDisplacement, stiffness, damping);

  LinearTransmission transmission(
      MakeConstSpan(jointIndices),
      MakeConstSpan(jointCoefficients),
      MakeConstSpan(dofInfo),
      MakeConstSpan(poseInfo),
      std::move(actuator));

  // Set up poses (two joints = 2 DOFs)
  DynamicArray<real> currentPose = {0.4_r, 0.6_r}; // Angles for joints 0 and 1
  DynamicArray<real> previousPose = {0.3_r, 0.5_r};
  real const timeStep = 0.01_r;

  // Verify that AddResidualContribution is the gradient of Energy
  VerifyResidualIsEnergyGradient(
      &transmission, MakeConstSpan(currentPose), MakeConstSpan(previousPose), timeStep);

  // Verify derivatives
  VerifyDResidualDerivative(
      &transmission, MakeConstSpan(currentPose), MakeConstSpan(previousPose), timeStep);
}

TEST(Transmission, LinearTransmission_GetTerms) {
  // Three joints so the transmission's joint indices differ from term positions; this verifies
  // GetTerms reports the original joint indices passed to the constructor (not 0..N-1), each
  // paired with its coefficient.
  DynamicArray<ArticulatedJointType> jointTypes = {
      ArticulatedJointType::Revolute,
      ArticulatedJointType::Revolute,
      ArticulatedJointType::Revolute};
  auto const dofInfo = SetupJointDofs(MakeConstSpan(jointTypes));
  auto const poseInfo = SetupJointPose(MakeConstSpan(jointTypes));

  DynamicArray<int> const jointIndices = {2, 0};
  DynamicArray<real> const jointCoefficients = {0.05_r, -0.03_r};

  LinearTransmission const transmission(
      MakeConstSpan(jointIndices),
      MakeConstSpan(jointCoefficients),
      MakeConstSpan(dofInfo),
      MakeConstSpan(poseInfo));

  DynamicArray<int> gotIndices;
  DynamicArray<real> gotCoefficients;
  for (auto const& term : transmission.GetTerms()) {
    gotIndices.push_back(term.jointIndex);
    gotCoefficients.push_back(term.coefficient);
  }

  EXPECT_SPAN_EQ(MakeConstSpan(gotIndices), MakeConstSpan(jointIndices));
  EXPECT_SPAN_EQ(MakeConstSpan(gotCoefficients), MakeConstSpan(jointCoefficients));
}

TEST(Transmission, LinearTransmission_DResidualDerivative_MultiplePoses) {
  // Test with various poses to ensure robustness
  DynamicArray<ArticulatedJointType> jointTypes = {ArticulatedJointType::Revolute};
  auto dofInfo = SetupJointDofs(MakeConstSpan(jointTypes));
  auto poseInfo = SetupJointPose(MakeConstSpan(jointTypes));

  DynamicArray<int> jointIndices = {0};
  DynamicArray<real> jointCoefficients = {0.05_r};

  real const targetDisplacement = 0.01_r;
  real const stiffness = 1e1_r;
  real const damping = 1e-1_r;
  auto actuator =
      std::make_unique<DisplacementControlActuator>(targetDisplacement, stiffness, damping);

  LinearTransmission transmission(
      MakeConstSpan(jointIndices),
      MakeConstSpan(jointCoefficients),
      MakeConstSpan(dofInfo),
      MakeConstSpan(poseInfo),
      std::move(actuator));

  real const timeStep = 0.01_r;
  real const previousAngle = 0.1_r;
  DynamicArray<real> previousPose = {previousAngle};

  // Test at multiple current angles; avoid non-differentiable behavior at 0.2, where the
  // transmission crosses the target displacement and switches between tension and compression.
  DynamicArray<real> testAngles = {-0.5_r, -0.2_r, 0_r, 0.5_r, 1.0_r};

  for (real angle : testAngles) {
    DynamicArray<real> currentPose = {angle};

    // Verify that AddResidualContribution is the gradient of Energy. The rope is slack at the
    // first three angles and in tension at the last two.
    VerifyResidualIsEnergyGradient(
        &transmission, MakeConstSpan(currentPose), MakeConstSpan(previousPose), timeStep);

    // Verify that AddDResidualContribution correctly computes the derivative
    VerifyDResidualDerivative(
        &transmission, MakeConstSpan(currentPose), MakeConstSpan(previousPose), timeStep);
  }
}

/*************************************************************************************************/
// SpatialTendon Tests
/*************************************************************************************************/

namespace {

// SpatialTendon::Displacement is nonlinear (sqrt-based), so finite differences need a larger step
// than the linear-transmission tests to balance truncation and roundoff. Step and tolerances are
// precision-aware: tight in double, looser in single.
constexpr real kSpatialFdEpsilon = MOCHI_USE_DOUBLE_PRECISION ? 1e-6_r : 2e-3_r;
constexpr real kSpatialRelTol = MOCHI_USE_DOUBLE_PRECISION ? 1e-5_r : 1.5e-2_r;
constexpr real kSpatialAbsTol = MOCHI_USE_DOUBLE_PRECISION ? 1e-8_r : 1e-3_r;

// A planar serial chain with all joints revolute about +z.
struct RevoluteChain {
  ParentIndexArray parents;
  DynamicArray<ArticulatedJointType> jointTypes;
  DynamicArray<Real3> jointAxes;
  DynamicArray<ArticulatedDofInfo> dofInfo;
  DynamicArray<ArticulatedPoseInfo> poseInfo;
  RestTransformArray restTransforms;
};

// A 2-link chain. Link 0's joint is at the origin; link 1's joint origin is offset by `linkOffset`
// along x in link 0's frame. At the rest pose both link frames are axis-aligned, with link 1
// translated by (linkOffset, 0, 0).
RevoluteChain MakeTwoLinkRevoluteChain(real linkOffset) {
  RevoluteChain chain;
  chain.parents = {-1, 0};
  chain.jointTypes = {ArticulatedJointType::Revolute, ArticulatedJointType::Revolute};
  chain.jointAxes = {Real3{0_r, 0_r, 1_r}, Real3{0_r, 0_r, 1_r}};
  chain.dofInfo = SetupJointDofs(MakeConstSpan(chain.jointTypes));
  chain.poseInfo = SetupJointPose(MakeConstSpan(chain.jointTypes));
  chain.restTransforms = {
      {TransformRT::Identity(), TransformRT::Identity()},
      {TransformRT::Identity(), TransformRT(Quaternion::Identity(), Real3{linkOffset, 0_r, 0_r})}};
  return chain;
}

// The 2-link chain plus a third revolute link, offset by `linkOffset` along x in link 1's frame.
RevoluteChain MakeThreeLinkRevoluteChain(real linkOffset) {
  RevoluteChain chain;
  chain.parents = {-1, 0, 1};
  chain.jointTypes = {
      ArticulatedJointType::Revolute,
      ArticulatedJointType::Revolute,
      ArticulatedJointType::Revolute};
  chain.jointAxes = {Real3{0_r, 0_r, 1_r}, Real3{0_r, 0_r, 1_r}, Real3{0_r, 0_r, 1_r}};
  chain.dofInfo = SetupJointDofs(MakeConstSpan(chain.jointTypes));
  chain.poseInfo = SetupJointPose(MakeConstSpan(chain.jointTypes));
  TransformRT const offset(Quaternion::Identity(), Real3{linkOffset, 0_r, 0_r});
  chain.restTransforms = {
      {TransformRT::Identity(), TransformRT::Identity()},
      {TransformRT::Identity(), offset},
      {TransformRT::Identity(), offset}};
  return chain;
}

// Computes link transforms at the given reduced pose via forward kinematics on the test chain.
// Matches what the engine supplies to Displacement / AddObjResDRes.
DynamicArray<TransformRT> ComputeLinkTransforms(RevoluteChain const& chain, Span<real const> pose) {
  int const numLinks = isize(chain.parents);
  DynamicArray<TransformRT> jointTransforms(numLinks);
  DynamicArray<TransformRT> linkTransforms(numLinks);
  ComputeTransformsFromReducedPose(
      MakeConstSpan(chain.jointTypes),
      MakeConstSpan(chain.jointAxes),
      MakeConstSpan(chain.poseInfo),
      MakeConstSpan(chain.parents),
      MakeConstSpan(chain.restTransforms),
      TransformRT::Identity(),
      AsConstView(pose),
      MakeSpan(jointTransforms),
      MakeSpan(linkTransforms));
  return linkTransforms;
}

// Computes the body Jacobian at the given reduced pose, matching what the physics engine supplies
// during assembly.
ArticulatedJacobian ComputeBodyJacobian(RevoluteChain const& chain, Span<real const> pose) {
  int const numLinks = isize(chain.parents);
  DynamicArray<TransformRT> jointTransforms(numLinks);
  DynamicArray<TransformRT> linkTransforms(numLinks);
  ComputeTransformsFromReducedPose(
      MakeConstSpan(chain.jointTypes),
      MakeConstSpan(chain.jointAxes),
      MakeConstSpan(chain.poseInfo),
      MakeConstSpan(chain.parents),
      MakeConstSpan(chain.restTransforms),
      TransformRT::Identity(),
      AsConstView(pose),
      MakeSpan(jointTransforms),
      MakeSpan(linkTransforms));
  ArticulatedJacobian jacobian(MakeConstSpan(chain.parents), MakeConstSpan(chain.dofInfo));
  jacobian.Update(
      MakeConstSpan(chain.jointAxes),
      MakeConstSpan(chain.restTransforms),
      TransformRT::Identity(),
      MakeConstSpan(jointTransforms),
      MakeConstSpan(linkTransforms));
  return jacobian;
}

// Central finite-difference gradient of SpatialTendon::Displacement w.r.t. the reduced pose. Valid
// for the test chain because revolute joints have pose == dofs. Re-runs FK at every perturbed pose
// since Displacement now consumes link transforms directly.
DynamicArray<real> FiniteDiffDisplacementGradient(
    SpatialTendon const& tendon,
    RevoluteChain const& chain,
    Span<real const> pose) {
  int const numDofs = isize(pose);
  DynamicArray<real> gradient(numDofs, 0_r);
  DynamicArray<real> perturbed(pose.begin(), pose.end());
  for (int i = 0; i < numDofs; ++i) {
    perturbed[i] = pose[i] + kSpatialFdEpsilon;
    DynamicArray<TransformRT> const linkTransformsPlus =
        ComputeLinkTransforms(chain, MakeConstSpan(perturbed));
    real const lengthPlus =
        tendon.Displacement(MakeConstSpan(linkTransformsPlus), MakeConstSpan(perturbed));
    perturbed[i] = pose[i] - kSpatialFdEpsilon;
    DynamicArray<TransformRT> const linkTransformsMinus =
        ComputeLinkTransforms(chain, MakeConstSpan(perturbed));
    real const lengthMinus =
        tendon.Displacement(MakeConstSpan(linkTransformsMinus), MakeConstSpan(perturbed));
    perturbed[i] = pose[i];
    gradient[i] = (lengthPlus - lengthMinus) / (2_r * kSpatialFdEpsilon);
  }
  return gradient;
}

// Builds a waypoint-only element list from parallel link-index / local-position arrays.
DynamicArray<RoutingElement> MakeWaypointElements(
    std::initializer_list<int> const links,
    std::initializer_list<Real3> const locals) {
  MOCHI_ASSERT(links.size() == locals.size());
  DynamicArray<RoutingElement> routingElements;
  routingElements.reserve(links.size());
  auto const* localIt = locals.begin();
  for (int link : links) {
    routingElements.push_back(
        {.type = RoutingElementType::Waypoint, .index = link, .localPosition = *localIt});
    ++localIt;
  }
  return routingElements;
}

// Builds a linear-joint element with the given joint index and signed coefficient.
RoutingElement LinearJointElement(int jointIndex, real coefficient) {
  return {.type = RoutingElementType::LinearJoint, .index = jointIndex, .coefficient = coefficient};
}

// Closed-form Displacement (routed length minus rest length) for a two-waypoint tendon on the test
// chain, with waypoint 0 at (a, 0, 0) on link 0 and waypoint 1 at (b, 0, 0) on link 1, link offset
// d, joint 0 held at 0, and joint 1 rotated by phi. At phi == 0 this is exactly zero (rest pose).
real AnalyticDisplacementSingleRevolute(real d, real a, real b, real phi) {
  real const restLength = d + b - a;
  real const px = (d - a) + b * static_cast<real>(std::cos(static_cast<double>(phi)));
  real const py = b * static_cast<real>(std::sin(static_cast<double>(phi)));
  return Sqrt(px * px + py * py) - restLength;
}

// Builds a SpatialTendon on the given chain from a routing list and optional actuator. The test
// chain has all-zero link CoMs, so the link's local (mesh-authoring) frame coincides with its
// CoM frame for every link; we pass a zero-filled `comLocals` array so the constructor's
// local->CoM conversion is a no-op and existing waypoint coordinates need no shift.
SpatialTendon MakeTendon(
    RevoluteChain const& chain,
    Span<RoutingElement const> routingElements,
    std::unique_ptr<TransmissionActuator>&& actuator = {}) {
  DynamicArray<Real3> const comLocals(chain.parents.size(), Real3{});
  return {
      routingElements,
      MakeConstSpan(chain.jointTypes),
      MakeConstSpan(chain.jointAxes),
      MakeConstSpan(chain.dofInfo),
      MakeConstSpan(chain.poseInfo),
      MakeConstSpan(chain.parents),
      MakeConstSpan(chain.restTransforms),
      MakeConstSpan(comLocals),
      std::move(actuator)};
}

// Evaluates Transmission::Displacement on the chain at the given pose. Recomputes link transforms
// via FK so callers don't have to.
real DisplacementOf(
    Transmission const& transmission,
    RevoluteChain const& chain,
    Span<real const> pose) {
  DynamicArray<TransformRT> const linkTransforms = ComputeLinkTransforms(chain, pose);
  return transmission.Displacement(MakeConstSpan(linkTransforms), pose);
}

// Objective / residual / dresidual produced by a single AddObjResDRes assembly.
struct AssembledTransmission {
  double objective = 0.0;
  DynamicArray<real> residual;
  DynamicArray<real> linkResidual;
  Matrix<real> dresidual;
};

// Assembles a transmission's contribution on the chain, sizing the residual and dresidual outputs
// from the pose dimension, and the link residual from the number of links. Computes link
// transforms at both the current and stage-start poses via FK so callers don't have to.
AssembledTransmission AssembleResDRes(
    Transmission const& transmission,
    RevoluteChain const& chain,
    Span<real const> currentPose,
    Span<real const> stageStartPose,
    real timeStep,
    AssemblyParams const& params,
    ArticulatedJacobian const& bodyJacobian) {
  int const numDofs = isize(currentPose);
  AssembledTransmission out;
  out.residual = DynamicArray<real>(numDofs, 0_r);
  out.linkResidual = DynamicArray<real>(isize(chain.parents) * RigidSize::kDAll, 0_r);
  out.dresidual = Matrix<real>::Zero(numDofs, numDofs);
  DynamicArray<TransformRT> const currentLinkTransforms = ComputeLinkTransforms(chain, currentPose);
  DynamicArray<TransformRT> const stageStartLinkTransforms =
      ComputeLinkTransforms(chain, stageStartPose);
  transmission.AddObjResDRes(
      MakeConstSpan(currentLinkTransforms),
      MakeConstSpan(stageStartLinkTransforms),
      bodyJacobian,
      currentPose,
      stageStartPose,
      timeStep,
      params,
      out.objective,
      MakeSpan(out.residual),
      MakeSpan(out.linkResidual),
      out.dresidual);
  return out;
}

// Verifies that the residual is the gradient of the objective w.r.t. currentPose for
// GradTarget::Current and w.r.t. stageStartPose for GradTarget::Previous. The link residual is
// projected with the body Jacobian at that pose. The reference is central finite differences of the
// objective, which recompute forward kinematics.
void VerifyTendonResidualIsEnergyGradient(
    Transmission const& transmission,
    RevoluteChain const& chain,
    Span<real const> currentPose,
    Span<real const> stageStartPose,
    real timeStep) {
  int const numDofs = isize(currentPose);
  for (GradTarget const gradTarget : {GradTarget::Current, GradTarget::Previous}) {
    bool const previous = gradTarget == GradTarget::Previous;
    Span<real const> const pose = previous ? stageStartPose : currentPose;
    ArticulatedJacobian const jacobian = ComputeBodyJacobian(chain, pose);
    AssembledTransmission const assembled = AssembleResDRes(
        transmission,
        chain,
        currentPose,
        stageStartPose,
        timeStep,
        AssemblyParams{.assemObj = true, .assemRes = true, .gradTarget = gradTarget},
        jacobian);
    ColumnVector<real> gradient = ColumnVector<real>::Zero(numDofs);
    jacobian.AddTransposeProduct(AsConstView(assembled.linkResidual), gradient);
    ColumnVector<real> finiteDifference(numDofs);
    for (int i = 0; i < numDofs; ++i) {
      gradient[i] += assembled.residual[i];
      auto objectiveAt = [&](real delta) {
        DynamicArray<real> perturbed(pose.begin(), pose.end());
        perturbed[i] += delta;
        return AssembleResDRes(
                   transmission,
                   chain,
                   previous ? currentPose : MakeConstSpan(perturbed),
                   previous ? MakeConstSpan(perturbed) : stageStartPose,
                   timeStep,
                   AssemblyParams{.assemObj = true},
                   jacobian)
            .objective;
      };
      finiteDifference[i] = static_cast<real>(
          (objectiveAt(kSpatialFdEpsilon) - objectiveAt(-kSpatialFdEpsilon)) /
          (2.0 * static_cast<double>(kSpatialFdEpsilon)));
    }
    EXPECT_LT(
        ColumnVector<real>(gradient - finiteDifference).Norm(),
        kSpatialRelTol * finiteDifference.Norm() + kSpatialAbsTol);
  }
}

} // namespace

TEST(SpatialTendon, Displacement_MatchesAnalyticLength) {
  // The routed length is known in closed form: waypoint 0 sits at (a, 0, 0); link 1's origin is at
  // (d, 0, 0) and, with joint 1 rotated by phi, waypoint 1 sits at (d + b cos(phi), b sin(phi), 0).
  // Looping phi == 0 folds in the rest-pose-zero check (the closed form is exactly zero there).
  real const d = 1.0_r, a = 0.3_r, b = 0.5_r;
  RevoluteChain const chain = MakeTwoLinkRevoluteChain(d);
  DynamicArray<RoutingElement> const routingElements =
      MakeWaypointElements({0, 1}, {Real3{a, 0_r, 0_r}, Real3{b, 0_r, 0_r}});
  SpatialTendon const tendon = MakeTendon(chain, MakeConstSpan(routingElements));

  for (real phi : {0_r, 0.5_r}) {
    DynamicArray<real> const pose = {0_r, phi};
    real const displacement = DisplacementOf(tendon, chain, MakeConstSpan(pose));
    EXPECT_NEAR(displacement, AnalyticDisplacementSingleRevolute(d, a, b, phi), 1e-4_r);
  }
}

TEST(SpatialTendon, Displacement_MixedElements_MatchesHandComputed) {
  // A waypoint segment plus a linear-joint element: Displacement = (routed length change) + coef *
  // angle.
  real const d = 1.0_r, a = 0.3_r, b = 0.5_r, coef = 0.7_r;
  RevoluteChain const chain = MakeTwoLinkRevoluteChain(d);
  DynamicArray<RoutingElement> routingElements =
      MakeWaypointElements({0, 1}, {Real3{a, 0_r, 0_r}, Real3{b, 0_r, 0_r}});
  routingElements.push_back(
      LinearJointElement(1, coef)); // Append a constant moment arm on joint 1.
  SpatialTendon const tendon = MakeTendon(chain, MakeConstSpan(routingElements));

  real const phi = 0.5_r;
  DynamicArray<real> const pose = {0_r, phi};
  real const displacement = DisplacementOf(tendon, chain, MakeConstSpan(pose));

  // Linear-joint elements contribute 0 at rest, so the rest length is segment-only.
  EXPECT_NEAR(displacement, AnalyticDisplacementSingleRevolute(d, a, b, phi) + coef * phi, 1e-4_r);
}

TEST(SpatialTendon, DisplacementJacobian_MatchesFiniteDifferencesAndOverwrites) {
  RevoluteChain const chain = MakeThreeLinkRevoluteChain(1.0_r);
  DynamicArray<RoutingElement> const waypointOnly =
      MakeWaypointElements({0, 1}, {Real3{0.3_r, 0_r, 0_r}, Real3{0.5_r, 0_r, 0_r}});
  DynamicArray<RoutingElement> mixed = waypointOnly;
  mixed.push_back(LinearJointElement(0, -0.6_r));
  DynamicArray<RoutingElement> const allLinear = {
      LinearJointElement(0, 0.5_r), LinearJointElement(1, -0.3_r)};
  // Skips link 1 and revisits link 2, so waypoint slots differ from link indices.
  DynamicArray<RoutingElement> revisiting = MakeWaypointElements(
      {2, 0, 2}, {Real3{0.2_r, 0.1_r, 0_r}, Real3{0.4_r, 0_r, 0_r}, Real3{0.6_r, -0.1_r, 0_r}});
  revisiting.push_back(LinearJointElement(1, 0.4_r));
  DynamicArray<real> const pose = {0.2_r, 0.4_r, -0.3_r};
  DynamicArray<TransformRT> const linkTransforms =
      ComputeLinkTransforms(chain, MakeConstSpan(pose));
  ArticulatedJacobian const bodyJacobian = ComputeBodyJacobian(chain, MakeConstSpan(pose));

  for (DynamicArray<RoutingElement> const& routingElements :
       {waypointOnly, mixed, allLinear, revisiting}) {
    SpatialTendon const tendon = MakeTendon(chain, MakeConstSpan(routingElements));
    DynamicArray<real> jacobian(isize(pose), 911_r);
    tendon.DisplacementJacobian(MakeConstSpan(linkTransforms), bodyJacobian, MakeSpan(jacobian));
    DynamicArray<real> const finiteDifference =
        FiniteDiffDisplacementGradient(tendon, chain, MakeConstSpan(pose));
    for (int i = 0; i < isize(pose); ++i) {
      EXPECT_NEAR(
          jacobian[i],
          finiteDifference[i],
          kSpatialRelTol * Abs(finiteDifference[i]) + kSpatialAbsTol);
    }
  }
}

TEST(SpatialTendon, Residual_MatchesLengthGradient) {
  // The waypoint segments are assembled per link and the linear-joint elements per joint. Projected
  // with the body Jacobian, they must equal force * d(Displacement)/dq at the current pose,
  // verified against an independent finite-difference of Displacement, for every routing below.
  // The same assembly also exercises the objective branch: with a ForceControlActuator the energy
  // is the closed form force * displacement.
  RevoluteChain const chain = MakeThreeLinkRevoluteChain(1.0_r);
  DynamicArray<RoutingElement> const waypointOnly =
      MakeWaypointElements({0, 1}, {Real3{0.3_r, 0.1_r, 0_r}, Real3{0.5_r, -0.2_r, 0.1_r}});
  DynamicArray<RoutingElement> mixed = waypointOnly;
  mixed.push_back(LinearJointElement(0, -0.6_r));
  DynamicArray<RoutingElement> const allLinear = {
      LinearJointElement(0, 0.5_r), LinearJointElement(1, -0.3_r)};
  // Skips link 1 and revisits link 2, so waypoint slots differ from link indices.
  DynamicArray<RoutingElement> revisiting = MakeWaypointElements(
      {2, 0, 2}, {Real3{0.2_r, 0.1_r, 0_r}, Real3{0.4_r, 0_r, 0_r}, Real3{0.6_r, -0.1_r, 0_r}});
  revisiting.push_back(LinearJointElement(1, 0.4_r));

  DynamicArray<real> const currentPose = {0.2_r, 0.4_r, -0.3_r};
  DynamicArray<real> const stageStartPose = {-0.3_r, 0.9_r, 0.5_r};
  real const timeStep = 0.01_r;
  real const force = 2_r;
  int const numDofs = isize(currentPose);
  ArticulatedJacobian const jacobian = ComputeBodyJacobian(chain, MakeConstSpan(currentPose));

  for (DynamicArray<RoutingElement> const& routingElements :
       {waypointOnly, mixed, allLinear, revisiting}) {
    SpatialTendon const tendon = MakeTendon(
        chain,
        MakeConstSpan(routingElements),
        std::make_unique<ForceControlActuator>(force, test::ExpectOK{}));
    AssembledTransmission const assembled = AssembleResDRes(
        tendon,
        chain,
        MakeConstSpan(currentPose),
        MakeConstSpan(stageStartPose),
        timeStep,
        AssemblyParams{.assemObj = true, .assemRes = true},
        jacobian);
    ColumnVector<real> projected = ColumnVector<real>::Zero(numDofs);
    jacobian.AddTransposeProduct(AsConstView(assembled.linkResidual), projected);
    DynamicArray<real> const g =
        FiniteDiffDisplacementGradient(tendon, chain, MakeConstSpan(currentPose));
    for (int i = 0; i < numDofs; ++i) {
      EXPECT_NEAR(
          assembled.residual[i] + projected[i],
          force * g[i],
          kSpatialRelTol * Abs(force * g[i]) + kSpatialAbsTol);
    }
    auto const expectedObjective =
        static_cast<double>(force * DisplacementOf(tendon, chain, MakeConstSpan(currentPose)));
    EXPECT_NEAR(
        assembled.objective,
        expectedObjective,
        static_cast<double>(kSpatialRelTol * Abs(expectedObjective) + kSpatialAbsTol));

    // The force-control tendon and a damped compressive displacement-control tendon match finite
    // differences of the objective, wrt both grad targets.
    VerifyTendonResidualIsEnergyGradient(
        tendon, chain, MakeConstSpan(currentPose), MakeConstSpan(stageStartPose), timeStep);
    VerifyTendonResidualIsEnergyGradient(
        MakeTendon(
            chain,
            MakeConstSpan(routingElements),
            std::make_unique<DisplacementControlActuator>(0_r, 200_r, 5_r, true)),
        chain,
        MakeConstSpan(currentPose),
        MakeConstSpan(stageStartPose),
        timeStep);
  }

  // A tendon with no actuator contributes nothing: AddObjResDRes early-returns via the
  // HasActuator() == false path and leaves the residuals untouched.
  SpatialTendon const passiveTendon = MakeTendon(chain, MakeConstSpan(waypointOnly));
  AssembledTransmission const passive = AssembleResDRes(
      passiveTendon,
      chain,
      MakeConstSpan(currentPose),
      MakeConstSpan(stageStartPose),
      timeStep,
      AssemblyParams{.assemObj = true, .assemRes = true},
      jacobian);
  for (real const value : passive.residual) {
    EXPECT_EQ(value, 0_r);
  }
  for (real const value : passive.linkResidual) {
    EXPECT_EQ(value, 0_r);
  }
}

TEST(SpatialTendon, DResidual_MatchesQuadraticApproximation) {
  // The assembled dresidual must equal stiffness * g (outer) g, where g is the length gradient
  // (Gauss-Newton approximation that drops the second-derivative term). We obtain g independently
  // via finite differences of Displacement. A linear-joint element is included so g mixes both
  // gradient contributions.
  RevoluteChain const chain = MakeTwoLinkRevoluteChain(1.0_r);
  DynamicArray<RoutingElement> routingElements =
      MakeWaypointElements({0, 1}, {Real3{0.3_r, 0_r, 0_r}, Real3{0.5_r, 0_r, 0_r}});
  routingElements.push_back(LinearJointElement(0, 0.4_r));

  real const stiffness = 1_r;
  bool const allowCompressiveForce = true; // Avoid clamping so the force/hessian stay smooth.
  SpatialTendon const tendon = MakeTendon(
      chain,
      MakeConstSpan(routingElements),
      std::make_unique<DisplacementControlActuator>(0_r, stiffness, 0_r, allowCompressiveForce));

  DynamicArray<real> const currentPose = {0.2_r, 0.4_r};
  // Zero velocity (previous == current) so the force is purely the spring term.
  DynamicArray<real> const& previousPose = currentPose;
  real const timeStep = 0.01_r;
  ArticulatedJacobian const jacobian = ComputeBodyJacobian(chain, MakeConstSpan(currentPose));
  AssemblyParams const params{
      .assemObj = false, .assemRes = true, .assemDRes = true, .psdDRes = false};
  AssembledTransmission const assembled = AssembleResDRes(
      tendon,
      chain,
      MakeConstSpan(currentPose),
      MakeConstSpan(previousPose),
      timeStep,
      params,
      jacobian);

  DynamicArray<real> const g =
      FiniteDiffDisplacementGradient(tendon, chain, MakeConstSpan(currentPose));
  int const numDofs = isize(currentPose);
  for (int i = 0; i < numDofs; ++i) {
    for (int j = 0; j < numDofs; ++j) {
      real const expected = stiffness * g[i] * g[j];
      EXPECT_NEAR(
          assembled.dresidual(i, j), expected, kSpatialRelTol * Abs(expected) + kSpatialAbsTol);
      // The quadratic approximation is symmetric.
      EXPECT_NEAR(assembled.dresidual(i, j), assembled.dresidual(j, i), kSpatialAbsTol);
    }
  }
}
