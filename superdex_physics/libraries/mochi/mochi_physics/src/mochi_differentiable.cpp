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

#include "mochi_differentiable.h"

#include "mochi_actor_convergence.h"
#include "mochi_articulated_body.h"
#include "mochi_blended.h"
#include "mochi_compound.h"
#include "mochi_constraint.h"
#include "mochi_contact_anchors.h"
#include "mochi_ecs.h"
#include "mochi_rigid.h"
#include "mochi_simulation.h"
#include "mochi_solve.h"
#include "mochi_step.h"

#include <mochi_physics/diffsim/mochi_diffsim_types.h>

#include <mochi_core/linear_algebra/krylov/minres.h>
#include <mochi_core/linear_algebra/krylov/pcg.h>
#include <mochi_core/solvers/linear_solver.h>
#include <mochi_core/solvers/newton_solver_params.h>
#include <mochi_core/utils/assembly_params.h>
#include <mochi_core/utils/task_scheduler.h>

#include <algorithm>
#include <limits>
#include <variant>

using namespace mochi;

// Visits the CDiffContainerState of each actor of an island, with its offset in the island vectors
// wrt the state grad targets.
template <typename Visit>
static void
ForEachStateContainer(ecs::Registry& reg, CIslandDescendants const& descendants, Visit&& visit) {
  for (ecs::Entity const e : descendants.actors) {
    if (auto* container = ecs::TryGet<CDiffContainerState>(reg, e)) {
      MOCHI_ASSERT_VERBOSE(
          container->Rows() == ecs::Get<CActorDofInfo const>(reg, e).dofsSize,
          "The state container must span the actor's DoFs.");
      visit(ecs::Get<CDofOffset const>(reg, e).dofsOffset, *container);
    }
  }
}

// Visits the CDiffContainerDerivedState of each actor of an island, with its rows in the island
// vectors wrt GradTarget::PreviousDelta. These stack the residuals of the actors that the island
// problem gathers, in the order of the actors (see GatherSnleDataFromActors).
template <typename Visit>
static void ForEachDerivedStateContainer(
    ecs::Registry& reg,
    CIslandDescendants const& descendants,
    Visit&& visit) {
  int offset = 0;
  for (ecs::Entity const e : descendants.actors) {
    auto const* snle = ecs::TryGet<CActorSnle const>(reg, e);
    if (!snle || !snle->useInSolver) {
      continue;
    }
    auto* container = ecs::TryGet<CDiffContainerDerivedState>(reg, e);
    MOCHI_ASSERT_VERBOSE(
        container, "Every actor that the island problem gathers must be differentiable.");
    visit(offset, *container);
    offset += container->Rows();
  }
}

// Update all target pose gradients: accumulate current, set previous, compute propagated.
static void UpdateTargetPoseGrad(
    ColumnVectorView<real const> currentGrad,
    ColumnVectorView<real const> previousGrad,
    uint64_t stepCounter,
    ecs::CtxGlobal<CBackPropagationStep const> backPropStep,
    CActorDiffInputInfo const& size,
    CDiffInputOffset const& offset,
    CTargetOwners const& owner,
    CArticulatedBodyShape const& bodyShape,
    CControllerPrescribedMotion const& motion,
    CDiffTargetPoseGrad<InputGradSlot::Current>& outCurrentGrad,
    CDiffTargetPoseGrad<InputGradSlot::Previous>& outPreviousGrad,
    CDiffTargetPoseGrad<InputGradSlot::Propagated>& outPropagatedGrad) {
  MOCHI_ASSERT_VERBOSE(owner.velStep < stepCounter, "Inconsistent step counter");
  MOCHI_ASSERT_VERBOSE(owner.newPoseStep < stepCounter, "Inconsistent step counter");

  // Accumulate current input gradient (adds propagated from previous step).
  outCurrentGrad.value =
      outPropagatedGrad.value + currentGrad.MiddleRows(offset.dofsOffset, size.dofsSize);

  // Set previous input gradient.
  outPreviousGrad.value = previousGrad.MiddleRows(offset.dofsOffset, size.dofsSize);

  // Reconstructed old targets pull back by Exp(-dtCurrent * omega)^T.
  if (owner.velStep == stepCounter - 1) {
    real const dtCurrent = backPropStep->dtCurrent;
    MOCHI_FILO_STACK_ALLOCATOR(allocator, 256 * sizeof(real));
    ColumnVector<real> oldPoseGrad(outPreviousGrad.value, &allocator);
    ColumnVector<real> rotationIncrement((-dtCurrent) * motion.targetVelocity, &allocator);
    auto const* joints = bodyShape.shape->GetJointsData();
    articulated::TransportArticulatedGradientByRotationIncrement(
        joints->jointTypes, joints->dofInfo, AsConstView(rotationIncrement), AsView(oldPoseGrad));
    outCurrentGrad.value += oldPoseGrad;
    outPropagatedGrad.value.SetZero();
  } else {
    // Without a pending velocity, the old target was copied from the last step's current target.
    outPropagatedGrad.value = outPreviousGrad.value;
  }
  // Propagate newPose gradient only if newPose was inherited (not set at this step).
  if (owner.newPoseStep < stepCounter - 1) {
    outPropagatedGrad.value += outCurrentGrad.value;
  }
}

// Selects a one-sided difference for a product whose stencil crosses a gradient discontinuity.
//
// With c the central difference, a = Ĥv the approximate-Hessian product, g0 the gradient at q0 and
// g+ and g- the gradients at q0 + eps v and q0 - eps v, the one-sided differences are
// f = (g+ - g0) / eps and b = (g0 - g-) / eps. In the smooth case, c = Hv + O(eps^2) and
// f - b = eps T[v, v], so f and b agree to O(eps). A jump J of the gradient inside the stencil
// gives c ~ Hv + J / (2 eps). The side that crosses it carries J / eps, so ||f - b|| ~ 2 ||c||.
// Hence the two tests: c far from a (||c - a|| > ||a||), then ||f - b|| > ||c||. a is assembled at
// q0, so the one-sided difference closer to a is the one on the branch of the forward state. A kink
// (a jump of the Hessian) or a false positive still gives a valid first-order derivative. The
// thresholds are norm ratios of factor 1, not tuned.
//
// On input, inOutHvp holds c. If both tests pass, the function writes the one-sided difference
// closer to a into inOutHvp and returns true. Otherwise it leaves inOutHvp unchanged and returns
// false. A non-finite c is not far from a: the adjoint solve stops on it.
static bool SelectOneSidedDifference(
    ColumnVectorView<real const> gradPlus,
    ColumnVectorView<real const> gradMinus,
    ColumnVectorView<real const> grad0,
    ColumnVectorView<real const> approxProduct,
    real eps,
    ColumnVectorView<real> inOutHvp) {
  MOCHI_FILO_STACK_ALLOCATOR(allocator, 3 * 256 * sizeof(real));
  int const rows = inOutHvp.Rows();
  ColumnVector<real> difference(rows, &allocator);
  difference = inOutHvp - approxProduct;
  real const centralDistance = difference.Norm();
  if (!IsFinite(centralDistance) || centralDistance <= approxProduct.Norm()) {
    return false;
  }
  real const invEps = 1_r / eps;
  ColumnVector<real> forward(rows, &allocator);
  ColumnVector<real> backward(rows, &allocator);
  forward = gradPlus - grad0;
  forward *= invEps;
  backward = grad0 - gradMinus;
  backward *= invEps;
  difference = forward - backward;
  if (difference.Norm() <= inOutHvp.Norm()) {
    return false;
  }
  difference = forward - approxProduct;
  real const forwardDistance = difference.Norm();
  difference = backward - approxProduct;
  real const backwardDistance = difference.Norm();
  inOutHvp = forwardDistance <= backwardDistance ? forward : backward;
  return true;
}

// The controller forces F = -residual are in the charts of the 3D joint rotations at the pose,
// which move with it. Adds their chart term, (residual x delta) / 2 on each 3D rotation, so that
// the product of the residual derivatives with a vector g also carries (residual x g) / 2.
static void AddControllerForceChartTerm(
    ecs::Registry& reg,
    CIslandDescendants const& descendants,
    ColumnVectorView<real const> delta,
    ColumnVectorView<real> outGradient) {
  for (ecs::Entity const e : descendants.compoundActors) {
    if (!ecs::Has<CControllerConstraints>(reg, e)) {
      continue;
    }
    int const offset = ecs::Get<CDofOffset const>(reg, e).dofsOffset;
    int const size = ecs::Get<CActorDofInfo const>(reg, e).dofsSize;
    auto const* joints = ecs::Get<CArticulatedBodyShape const>(reg, e).shape->GetJointsData();
    MOCHI_FILO_STACK_ALLOCATOR(allocator, 256 * sizeof(real));
    ColumnVector<real> chartTerm(outGradient.MiddleRows(offset, size), &allocator);
    articulated::ConvertExternalForcesToChartTerm(
        joints->jointTypes, joints->dofInfo, delta.MiddleRows(offset, size), chartTerm);
    outGradient.MiddleRows(offset, size) += 0.5_r * chartTerm;
  }
}

// Assembles the residual of the pose controllers of an island wrt params.gradTarget: the state, the
// state before the step or the inputs. Minus the residual wrt the state is the controller force
// (GetArticulatedControllerForce). Every SNLE that the gather collects is written here. The
// constraint SNLEs of the compounds hold their controller constraints, the articulated actors add
// theirs and project them, and the rigid actors get zeros. The island-level contact SNLE is left
// out. The products along the gradient wrt the controller forces perturb only the actors with a
// nonzero gradient. The controller rows of the other actors depend only on their own state and
// targets, so they are identical at both perturbed states and cancel in the central difference.
// It assembles more than needed: the Jacobians, the controller constraints and the articulated
// assembly and projection run for all the compound and articulated actors, also those without a
// controller or without a controller-force gradient, whose rows are zero or cancel. This keeps
// every SNLE and link-space residual consistent (the link residuals that constraints activate must
// be consumed by ProjectFullResidual), at a small cost.
static void AssembleIslandControllersPipeline(
    ecs::Registry& reg,
    ecs::Entity island,
    AssemblyParams const& params,
    SnleProblem<real>& problem) {
  MOCHI_PROFILE_SCOPE();
  MOCHI_ASSERT_VERBOSE(
      params.assemRes && !params.assemObj && !params.assemDRes &&
          params.gradTarget != GradTarget::PreviousDelta,
      "The controller assembly only assembles residuals wrt the state or the inputs.");
  auto const& descendants = ecs::Get<CIslandDescendants const>(reg, island);
  MOCHI_ASSERT_VERBOSE(
      std::ranges::none_of(
          descendants.actors,
          [&](ecs::Entity e) {
            return ecs::HasAny<CSkinnedContactSnle, CSkinnedInteractionSnle>(reg, e);
          }),
      "Differentiable scenes have no skinned SNLEs.");

  articulated::compound::UpdateJacobiansPipeline(
      reg, params.gradTarget, descendants.compoundActors);

  // Each compound with constraints assembles its controller constraints: joint constraints in its
  // DoFs, link constraints in the link DoFs of an articulated actor.
  for (ecs::Entity const e : descendants.compoundActors) {
    if (auto* constraintSnle = ecs::TryGet<CCompoundConstraintSnle>(reg, e)) {
      compound::AssembleConstraints(
          params,
          /*onlyDifferentiableInput*/ true,
          {},
          ecs::Get<CGroupMembers const>(reg, e),
          reg,
          *constraintSnle);
    }
  }

  // The actor SNLEs. The articulated actors add their link constraints and project them, as in the
  // island assembly. The rigid actors have no controller terms.
  bool const isInputTarget = IsInputGradTarget(params.gradTarget);
  for (ecs::Entity const e : descendants.actors) {
    auto* actorSnle = ecs::TryGet<CActorSnle>(reg, e);
    if (!actorSnle || !actorSnle->useInSolver) {
      continue;
    }
    if (!ecs::Has<TagArticulatedActor>(reg, e)) {
      MOCHI_ASSERT_VERBOSE(
          ecs::Has<TagRigidActor>(reg, e),
          "Differentiable scenes only have rigid and articulated actors.");
      actorSnle->fullResidual.Resize(isInputTarget ? 0 : RigidSize::kDAll);
      actorSnle->fullResidual.SetZero();
      continue;
    }
    auto const* diffInputInfo = &ecs::Get<CActorDiffInputInfo const>(reg, e);
    if (isInputTarget && diffInputInfo->dofsSize == 0) {
      actorSnle->reducedResidual.Resize(0);
      continue;
    }
    auto const& jacobian = ecs::Get<CArticulatedJacobian const>(reg, e);
    actorSnle->SetFullToZero(params);
    articulated::compound::AssembleConstraintResidual(
        params,
        ecs::Get<CArticulatedProps const>(reg, e),
        jacobian,
        ecs::TryGet<CCompoundConstraintSnle const>(reg, e),
        diffInputInfo,
        *actorSnle);
    articulated::compound::ProjectFullResidual(
        params,
        {},
        reg,
        ecs::Get<CArticulatedRestTransforms const>(reg, e),
        ecs::Get<CArticulatedLinkTransforms<TimeStep::Current> const>(reg, e),
        jacobian,
        ecs::TryGet<CBlendedComposition const>(reg, e),
        ecs::TryGet<CArticulatedAsyncContactLinkResidual>(reg, e),
        ecs::Get<CArticulatedSyncContactLinkResidual>(reg, e),
        ecs::Get<CArticulatedConstraintLinkResidual>(reg, e),
        /*jointWrenchesQuery*/ nullptr,
        *actorSnle);
  }

  ecs::InvokeForEach(&UpdateActorConvergenceWeights, reg, descendants.actors, std::cref(reg));
  solver::GatherSnleDataFromActors(
      problem, params, reg, island, descendants.actors, /*includeIslandSnles*/ false);
  // As in the island assembly, only the rows of the current state are those of the fixed DoFs.
  if (params.gradTarget == GradTarget::Current) {
    solver::ApplyBoundaryConditionsToProblem(reg, descendants.actors, params, problem);
  }
}

// The residual terms that a Hessian-vector product differentiates.
enum class ResidualTerms {
  All, // The whole residual of the island (solver::AssembleIslandPipeline).
  PoseControllers, // The pose controllers of its articulated actors
                   // (AssembleIslandControllersPipeline).
};

// Implement d2merit/dtargetdq * vector as a finite difference approximation (0.5 / eps) *
// (dmerit/dtarget(q0 + eps * vector) - dmerit/dtarget(q0 - eps * vector)).
// For kGradTarget = GradTarget::Current, dmerit/dtarget must be transported to q0.
// With approxProduct (the approximate-Hessian product with vector) and grad0 (the gradient at q0),
// a product whose stencil crosses a gradient discontinuity takes a one-sided difference, see
// SelectOneSidedDifference. Empty views skip that check.
static void GetHessianVectorProduct(
    ecs::Registry& reg,
    ecs::Entity island,
    GradTarget gradTarget,
    SnleProblem<real>& problemForward,
    ColumnVectorView<real const> vector,
    ColumnVectorView<real> outHvp,
    ResidualTerms terms = ResidualTerms::All,
    ColumnVectorView<real const> approxProduct = {},
    ColumnVectorView<real const> grad0 = {}) {
  if (IsZero(vector)) {
    outHvp.SetZero();
    return;
  }

  auto const& solverParams = reg.ctx<CBackPropagationSolverParams const>();
  int const numDofs = problemForward.GetDofsSize();
  // Size eps such that each pose component changes by epsFiniteDiff.
  auto const eps = Sqrt(static_cast<real>(numDofs)) * solverParams.epsFiniteDiff /
      (vector.Norm() + std::numeric_limits<real>::min());
  // An invalid step returns a NaN product without perturbing the pose.
  if (!IsFinite(eps) || eps <= 0_r) {
    outHvp.SetConstant(std::numeric_limits<real>::quiet_NaN());
    if (solverParams.validateFiniteDiff) {
      ecs::Get<CIslandBackPropSolverStats>(reg, island).finiteDiffValid = false;
    }
    return;
  }

  // Stack memory for local vector data (5 x 256 elements): delta, refSolution, gradPlus, gradMinus
  // and the product of the finite-difference validation.
  MOCHI_FILO_STACK_ALLOCATOR(allocator, 5 * 256 * sizeof(real));

  // Set up the gradient assembly function
  AssemblyParams const params = {
      .assemObj = false, .assemRes = true, .assemDRes = false, .gradTarget = gradTarget};
  auto* const assemble = terms == ResidualTerms::All ? &solver::AssembleIslandPipeline
                                                     : &AssembleIslandControllersPipeline;
  problemForward.SetAssemblyFunction(
      [&reg, island, params, assemble](SnleProblem<real>& problem, AssemblyParams const&) {
        assemble(reg, island, params, problem);
      });

  ColumnVector<real> delta(numDofs, &allocator);

  // Lambda for gradient evaluation
  int const solutionSize = problemForward.GetSolutionSize();
  ColumnVector<real> refSolution(solutionSize, &allocator);
  refSolution = problemForward.solution;
  auto const& descendants = ecs::Get<CIslandDescendants const>(reg, island);
  auto evalGradient = [&](ColumnVectorView<real> outGradientLocal) {
    solver::PostNewIncrementLocalPipeline(reg, island, delta, problemForward.solution);
    problemForward.InvalidateCachedData();
    problemForward.UpdateResidual();
    outGradientLocal = problemForward.GetResidual();
    if (gradTarget == GradTarget::Current) {
      // Gradients computed with Lie derivatives use local parameterizations of 3D rotations. When
      // the target is GradTarget::Current, the gradient is evaluated at slightly offset rotations,
      // hence the local parameterizations are slightly incorrect. The gradient must be transported
      // to account for the correct local parameterization of rotations.
      ecs::InvokeForEach(
          rigid::TransportGradient,
          reg,
          descendants.rigidActors,
          AsConstView(delta),
          outGradientLocal);
      ecs::InvokeForEach(
          articulated::compound::TransportGradient,
          reg,
          descendants.compoundActors,
          AsConstView(delta),
          outGradientLocal);
      if (terms == ResidualTerms::All) {
        ecs::InvokeForEach(
            rigid::AddExternalTorqueChartTerm,
            reg,
            descendants.rigidActors,
            AsConstView(delta),
            outGradientLocal);
        ecs::InvokeForEach(
            articulated::compound::AddExternalTorqueChartTerm,
            reg,
            descendants.compoundActors,
            AsConstView(delta),
            outGradientLocal);
      } else {
        AddControllerForceChartTerm(reg, descendants, delta, outGradientLocal);
      }
    }
    problemForward.solution = refSolution;
  };

  // Approximate Hessian-vector product with central finite differences of gradient
  int const rows = outHvp.Rows();
  ColumnVector<real> gradPlus(rows, &allocator);
  ColumnVector<real> gradMinus(rows, &allocator);
  auto evalHvpAtEps = [&](real epsScale, ColumnVectorView<real> outGrad) {
    delta = (epsScale * eps) * vector;
    evalGradient(AsView(gradPlus));
    delta *= -1_r;
    evalGradient(AsView(gradMinus));
    outGrad = gradPlus - gradMinus;
    outGrad *= (0.5_r / (epsScale * eps));
  };
  evalHvpAtEps(1_r, outHvp);

  // Check the product for a gradient discontinuity inside the stencil, see
  // SelectOneSidedDifference.
  if (approxProduct.Rows() > 0 &&
      SelectOneSidedDifference(
          AsConstView(gradPlus), AsConstView(gradMinus), grad0, approxProduct, eps, outHvp)) {
    ++ecs::Get<CIslandBackPropSolverStats>(reg, island).numOneSidedHessianVectorProducts;
  }

  // Validate finite-difference robustness by comparing Hvp at different
  // epsilon scales. Always run when validateFiniteDiff is set; record any
  // failure in the per-island stats (aggregated to scene stats via logical
  // AND), and emit a warning only when verbosity admits it.
  if (solverParams.validateFiniteDiff) {
    real const norm = outHvp.Norm() + std::numeric_limits<real>::min();
    real constexpr kFiniteDiffTol = 1e-2_r;
    ColumnVector<real> auxHvp(outHvp.Rows(), &allocator);
    auto& islandBackPropStats = ecs::Get<CIslandBackPropSolverStats>(reg, island);

    auto checkError = [&](real epsScale) {
      evalHvpAtEps(epsScale, auxHvp);
      auxHvp -= outHvp;
      real const err = auxHvp.Norm() / norm;
      if (!IsFinite(err) || err > kFiniteDiffTol) {
        islandBackPropStats.finiteDiffValid = false;
        if (solverParams.verbosity >= VerbosityLevel::Verbose) {
          MOCHI_LOG(
              "Finite diff unstable: err(%f x eps)=%f (tol=%f)", epsScale, err, kFiniteDiffTol);
        }
      }
    };

    checkError(2_r);
    checkError(0.5_r);
  }

  // Later assemblies must not reuse the residual, or the derived state, of the controller terms.
  if (terms == ResidualTerms::PoseControllers) {
    problemForward.InvalidateCachedData();
  }
}

static StageSolverStats AdjointStats(real resNorm, real threshold) {
  if (!IsFinite(resNorm)) {
    return {
        .resNorm = std::numeric_limits<real>::infinity(),
        .convergence = ConvergenceStatus::Diverged};
  }
  return {
      .resNorm = resNorm,
      .convergence =
          resNorm <= threshold ? ConvergenceStatus::Converged : ConvergenceStatus::Stopped};
}

// Solves op * z = rhs. The solve converges when the residual norm is within the larger of
// outerSolverAbsTol and outerSolverRelTol times the norm of rhs, capped at half the norm of rhs.
// Each outer refinement runs an inner PCG solve on the true residual, or MINRES after PCG
// breakdown. outNumMinresFallbacks counts the fallbacks to MINRES. A step is kept only if the true
// residual decreases. The solve stops at convergence, on no progress, on a non-finite product or
// residual, or when the phase budget is spent. A solve that stops above the threshold is Stopped,
// for example at the accuracy floor of the finite-difference products.
template <typename Operator, typename Preconditioner>
static StageSolverStats SolveAdjointKrylov(
    Operator const& op,
    Preconditioner const& prec,
    ColumnVectorView<real const> rhs,
    ColumnVectorView<real> outZ,
    diffsim::BackPropagationSolverParams const& params,
    real relDivTol,
    int& outNumMinresFallbacks) {
  MOCHI_FILO_STACK_ALLOCATOR(allocator, 4 * 256 * sizeof(real));
  ColumnVector<real> residual(rhs.Rows(), &allocator);
  ColumnVector<real> increment(rhs.Rows(), &allocator);
  ColumnVector<real> nextZ(rhs.Rows(), &allocator);
  ColumnVector<real> nextResidual(rhs.Rows(), &allocator);
  outZ.SetZero();
  real const rhsNorm = rhs.Norm();
  // The relative test does not depend on the scale of the loss. A positive absolute floor makes the
  // gradient depend on it. The cap at half the norm of rhs makes a nonzero rhs take at least one
  // iteration.
  real constexpr kMaxRelativeThreshold = 0.5_r;
  real const threshold =
      Min(Max(params.outerSolverAbsTol, params.outerSolverRelTol * rhsNorm),
          kMaxRelativeThreshold * rhsNorm);
  residual = rhs; // H * 0 = 0.
  auto result = AdjointStats(rhsNorm, threshold);
  bool operatorFailed = false;
  auto apply = [&](auto const& in, auto& outProduct) {
    op(in, outProduct);
    for (int i = 0; i < outProduct.Rows(); ++i) {
      if (!IsFinite(outProduct[i])) {
        operatorFailed = true;
        break;
      }
    }
  };
  bool useMinres = false;
  int remaining = params.outerSolverMaxIter;

  while (result.convergence == ConvergenceStatus::Stopped && remaining > 0) {
    increment.SetZero();
    LinearSolverStatus status;
    if (useMinres) {
      // MINRES tracks a preconditioner-induced norm. Use a relative stopping
      // target, then check the full residual in the unpreconditioned L2 norm.
      real const relTol = threshold / result.resNorm;
      krylov::StatusImplicitResidualNorm<real> criterion(relTol, 0_r, relDivTol);
      status = krylov::MinRes(
          apply,
          residual,
          increment,
          prec,
          remaining,
          criterion,
          params.verbosity,
          InitialGuessHint::Zero);
    } else {
      krylov::StatusResidualL2<krylov::UsualDot, real> criterion(0_r, threshold, relDivTol);
      status = krylov::PCG(
          apply,
          residual,
          increment,
          prec,
          remaining,
          criterion,
          true,
          params.verbosity,
          true,
          InitialGuessHint::Zero);
    }
    remaining -= status.numIterDone;
    result.numIterDone += status.numIterDone;
    bool const diverged = status.convergence == LinearSolverConvergenceStatus::Diverged;
    if (useMinres && diverged && params.verbosity >= VerbosityLevel::Warning) {
      MOCHI_LOG_WARNING("MINRES diverged at iteration %d.", status.numIterDone);
    }

    real nextNorm = std::numeric_limits<real>::infinity();
    if (!operatorFailed) {
      nextZ = outZ + increment;
      op(AsConstView(nextZ), AsView(nextResidual));
      nextResidual = rhs - nextResidual;
      nextNorm = nextResidual.Norm();
    }
    auto const next = AdjointStats(nextNorm, threshold);
    if (next.convergence == ConvergenceStatus::Diverged) {
      result.resNorm = next.resNorm;
      result.convergence = next.convergence;
      break;
    }
    bool const improved = nextNorm < result.resNorm;
    if (improved) {
      outZ = nextZ;
      residual = nextResidual;
      result.resNorm = next.resNorm;
      result.convergence = next.convergence;
    }

    if (!useMinres && diverged && result.convergence == ConvergenceStatus::Stopped) {
      if (params.verbosity >= VerbosityLevel::Warning) {
        MOCHI_LOG_WARNING(
            "PCG diverged at iteration %d (likely non-SPD). Falling back to MINRES.",
            status.numIterDone);
      }
      // Start MINRES at the best verified iterate rather than restarting from zero.
      useMinres = true;
      remaining = params.outerSolverMaxIter;
      ++outNumMinresFallbacks;
    } else if (diverged || !improved) {
      break;
    }
  }
  return result;
}

// Use a Krylov solver for the linear problem dres * z = rhs, where dres is approximated.
// The approximate Hessian hat(dres) is used as preconditioner, and dres * v products
// are computed via finite differences in GetHessianVectorProduct.
static void KrylovSolveZ(
    ecs::Registry& reg,
    ecs::Entity island,
    SnleProblem<real>& problemForward,
    ColumnVectorView<real const> rhs,
    ColumnVectorView<real> outZ) {
  // Retrieve backpropagation solver stats component.
  auto& islandBackPropSolverStats = ecs::Get<CIslandBackPropSolverStats>(reg, island);

  // Get outer and inner solver parameters
  auto const& backpropParams = reg.ctx<CBackPropagationSolverParams const>();

  // Handle trivial case
  if (IsZero(rhs)) {
    outZ.SetZero();
    islandBackPropSolverStats.stats = AdjointStats(0_r, backpropParams.outerSolverAbsTol);
    return;
  }
  islandBackPropSolverStats.rhsNorm = rhs.Norm();
  NewtonSolverParams newtonParamsForward;
  GetIslandNewtonParams(reg, island, newtonParamsForward);
  KrylovSolverParams& innerLParams = newtonParamsForward.lParams;
  innerLParams.absTol = backpropParams.innerSolverAbsTol;
  // Stop on the residual L2-norm, like the outer PCG, so that innerSolverAbsTol is in the units of
  // outerSolverAbsTol.
  // TODO: Make MINRES honor normType, so that an inner MINRES also stops on the residual L2-norm.
  innerLParams.normType = LinearSolverConvergenceNorm::ResidualL2;

  // Assemble approximate Hessian hat(dres) for preconditioning. Fitted saturation Hessians help the
  // robustness of forward Newton solves, but here exact ones precondition better, and the PSD
  // projection keeps the preconditioner SPD.
  // The same assembly gives the gradient at the forward state, for the stencil check of the
  // products.
  AssemblyParams paramsDRes = {
      .assemObj = false,
      .assemRes = true,
      .assemDRes = true,
      .psdDRes = true,
      .fittedSaturationHessian = SaturationHessianParams::All(false)};
  problemForward.SetAssemblyFunction([&](SnleProblem<real>& problem, AssemblyParams const& params) {
    solver::AssembleIslandPipeline(reg, island, params, problem);
  });
  problemForward.InvalidateCachedData();
  problemForward.UpdateObjResDRes(paramsDRes);
  ColumnVector<real> grad0(rhs.Rows());
  grad0 = problemForward.GetResidual();

  // Get the approximate Hessian.
  using ApproxHessian = std::variant<IslandOperators<real>, Matrix<real>>;
  auto const approxHessian = details::UseIslandOperators(innerLParams, rhs.Rows())
      ? ApproxHessian(problemForward.GetOperators())
      : ApproxHessian(ToMatrix(problemForward.GetDResidual()));

  // Create linear solver for the preconditioner (inner solver) using scene's linear solver settings
  auto& preconditionerRecyclingMgr = ecs::Get<CIslandPreconditioner>(reg, island);
  LinearSolver<real> precLinearSolver(innerLParams, preconditionerRecyclingMgr);

  // Create callable operator for matrix-vector product via finite differences
  // This is used by krylov::Apply which calls A(v, Av) for non-matrix types
  // The approximate-Hessian product and the gradient at the forward state check each product for a
  // gradient discontinuity inside the finite-difference stencil.
  ColumnVector<real> approxProduct(rhs.Rows());
  auto hessianOp = [&](ColumnVectorView<real const> in, ColumnVectorView<real> outProduct) {
    std::visit([&](auto const& a) { krylov::Apply(a, in, AsView(approxProduct)); }, approxHessian);
    GetHessianVectorProduct(
        reg,
        island,
        GradTarget::Current,
        problemForward,
        in,
        outProduct,
        ResidualTerms::All,
        AsConstView(approxProduct),
        AsConstView(grad0));
  };

  // Only the first solve has a new operator: the island preconditioner was last used with another
  // matrix (e.g., by the forward solve), and later solves use the same approxHessian.
  bool hasOperatorChanged = true;

  // Create callable preconditioner: solves hat(dres) * z = r using the inner linear solver
  auto precOp = [&](ColumnVectorView<real const> in, ColumnVectorView<real> outPreconditioned) {
    outPreconditioned.SetZero();
    precLinearSolver.Solve(
        approxHessian, in, outPreconditioned, hasOperatorChanged, InitialGuessHint::Zero);
    hasOperatorChanged = false;
  };

  auto const result = SolveAdjointKrylov(
      hessianOp,
      precOp,
      rhs,
      outZ,
      backpropParams,
      static_cast<real>(newtonParamsForward.relDivTol),
      islandBackPropSolverStats.numMinresFallbacks);
  islandBackPropSolverStats.stats = result;
  int const numOneSided = islandBackPropSolverStats.numOneSidedHessianVectorProducts;
  if (numOneSided > 0 && backpropParams.verbosity >= VerbosityLevel::Verbose) {
    MOCHI_LOG("Adjoint solve: %d one-sided finite-difference products.", numOneSided);
  }
  if (backpropParams.verbosity >= VerbosityLevel::Verbose) {
    MOCHI_LOG(
        "Adjoint solve: residual=%e, relative residual=%e, status=%s, iterations=%d.",
        static_cast<double>(result.resNorm),
        static_cast<double>(result.resNorm / islandBackPropSolverStats.rhsNorm),
        SReflect::EnumToString(result.convergence),
        result.numIterDone);
  }
}

// System to set the solve adjoint z of an actor, and to add the gradient wrt the external forces of
// the step, -z, to the gradient wrt the forces as they were written. The latter carries to the step
// before if the forces were inherited from it.
static void SetSolveAdjoint(
    ColumnVectorView<real const> zSolve,
    uint64_t stepCounter,
    ecs::Excluded<TagArticulatedLinkActor>,
    CActorDofInfo const& size,
    CDofOffset const& offset,
    CExternalForcesSetStep const& setStep,
    CDiffSolveAdjoint& outSolveAdjoint,
    CDiffExternalForceGrad<InputGradSlot::Current>& outCurrentForceGrad,
    CDiffExternalForceGrad<InputGradSlot::Propagated>& outPropagatedForceGrad) {
  MOCHI_ASSERT_VERBOSE(setStep.value < stepCounter, "Inconsistent step counter");
  outSolveAdjoint = zSolve.MiddleRows(offset.dofsOffset, size.dofsSize);
  outCurrentForceGrad.value = outPropagatedForceGrad.value - AsConstView(outSolveAdjoint);
  if (setStep.value < stepCounter - 1) {
    outPropagatedForceGrad.value = outCurrentForceGrad.value;
  } else {
    outPropagatedForceGrad.value.SetZero();
  }
}

// System to set the solve adjoint in the rigid DoFs of an articulated link from that of its
// articulated actor. A link wrench enters the articulated actor through the transpose of the link's
// rows of the articulated Jacobian, so the adjoint maps through those rows, which cover only the
// link's ancestor DoFs.
static void SetLinkSolveAdjoint(
    ecs::PartialRegistry<CArticulatedJacobian const, CDiffSolveAdjoint const> reg,
    ecs::RequiredTag<TagArticulatedLinkActor>,
    CArticulatedEntity const& articulated,
    CDiffSolveAdjoint& outSolveAdjoint) {
  auto const link =
      reg.get<CArticulatedJacobian const>(articulated.entity).value.Link(articulated.linkIndex);
  auto const& articulatedAdjoint = reg.get<CDiffSolveAdjoint const>(articulated.entity);
  for (int r = 0; r < RigidSize::kDAll; ++r) {
    real adjoint = 0_r;
    for (int c = 0; c < isize(link.dofs); ++c) {
      adjoint += link.block(r, c) * articulatedAdjoint[link.dofs[c]];
    }
    outSolveAdjoint[r] = adjoint;
  }
}

bool mochi::HasContactForceQueries(
    ecs::Registry const& reg,
    CIslandDescendants const& descendants) {
  return std::ranges::any_of(descendants.actors, [&](ecs::Entity e) {
    return ecs::Has<CQueryActorContactForces>(reg, e);
  });
}

// Whether the back-propagation of the step of an island goes through friction anchors: those the
// step read (Active) or produced (Pending). Their adjoints need the contacts at the solution.
[[nodiscard]] static bool HasFrictionAnchorAdjoints(
    ecs::Registry const& reg,
    CIslandDescendants const& descendants) {
  return std::ranges::any_of(descendants.actors, [&](ecs::Entity e) {
    if (!ecs::Has<CDiffFrictionAnchorGrad<AnchorSet::Active>>(reg, e)) {
      return false;
    }
    return !ecs::Get<CFrictionAnchors<AnchorSet::Active> const>(reg, e).anchors.empty() ||
        !ecs::Get<CFrictionAnchors<AnchorSet::Pending> const>(reg, e).anchors.empty();
  });
}

// Gathers the gradients wrt the controller forces of the articulated actors of an island
// (CDiffControllerForceGrad) into the island DoFs.
static void GatherControllerForceGrads(
    ecs::Registry const& reg,
    CIslandDescendants const& descendants,
    ColumnVectorView<real> outGrad) {
  outGrad.SetZero();
  for (ecs::Entity const e : descendants.compoundActors) {
    if (auto const* grad = ecs::TryGet<CDiffControllerForceGrad const>(reg, e)) {
      outGrad.MiddleRows(ecs::Get<CDofOffset const>(reg, e).dofsOffset, grad->Rows()) = *grad;
    }
  }
}

static void PrepareBackPropagationIslandAsync(
    ecs::Registry& reg,
    ecs::Entity island,
    CIslandDescendants const& descendants) {
  MOCHI_PROFILE_SCOPE();

  // The island pre-step operation is also needed for back-propagation
  PreStepIslandAsync(reg, descendants);

  // Define integration settings for this island
  auto const& simParams = reg.ctx<CSimulationParams const>();
  MOCHI_ASSERT(
      simParams.integrationMethod == IntegrationMethod::BackwardEuler,
      "Only Backward Euler is supported")
  auto const& integrationParams =
      solver::GetIslandTimeIntegratorParams(reg, descendants, simParams.integrationMethod);
  MOCHI_ASSERT(integrationParams.numStages == 1);
  solver::SetTimeIntegratorState(reg, descendants.actors, integrationParams, /*iStage*/ 0);

  // General settings and SNLE forward problem for contact assembly
  auto const& islandDofInfo = ecs::Get<CIslandDofInfo const>(reg, island);
  SnleProblemFunctions<real> functions;
  SnleProblem<real> problem(islandDofInfo.dofsSize, islandDofInfo.poseSize, std::move(functions));

  // Set the stage-start state
  solver::PreFirstStageLocalPipeline(reg, descendants);
  solver::PreStageLocalPipeline(reg, island, descendants, problem);

  // Run collision detection if some actor has contact-force queries or friction anchors, whose
  // adjoints read the current contacts.
  if (HasContactForceQueries(reg, descendants) || HasFrictionAnchorAdjoints(reg, descendants)) {
    // We must visit the full island, to account for cases where the queried actors act as
    // colliders.
    solver::UpdateDerivedStateBeforeAssembly(reg, island, GradTarget::Current, descendants);
  }
}

// System to reset the adjoints of the anchor offsets that the step read, one per Active anchor,
// before back-propagating the step.
static void PrepareFrictionAnchorAdjoints(
    CFrictionAnchors<AnchorSet::Active> const& activeAnchors,
    CDiffFrictionAnchorGrad<AnchorSet::Active>& outActiveGrad) {
  outActiveGrad.grads.resize_noinit(activeAnchors.anchors.size());
  std::ranges::fill(outActiveGrad.grads, Real3{});
}

void mochi::PrepareBackPropagation(ecs::Registry& reg) {
  MOCHI_PROFILE_SCOPE();

  // The Active friction anchors of the restored state are those its step used, and collision
  // detection reads them; its Pending anchors are those the step produced, and the back-propagation
  // of their advance reads them. The indices are not captured, so derive them from the anchors, as
  // the step does in its pre-step for Active.
  ecs::InvokeForEachGlobal(&IndexFrictionAnchors<AnchorSet::Active>, reg);
  ecs::InvokeForEachGlobal(&IndexFrictionAnchors<AnchorSet::Pending>, reg);
  ecs::InvokeForEachGlobal(&PrepareFrictionAnchorAdjoints, reg);
  ecs::InvokeForEachGlobal(+[](CDiffControllerForceGrad& outGrad) { outGrad.SetZero(); }, reg);

  TaskSemaphore eachTask;
  reg.view<CIslandDescendants const>().each(
      [&](ecs::Entity island, CIslandDescendants const& descendants) {
        Schedule(eachTask, "PrepareBackPropagationIslandAsync", [&, island]() {
          PrepareBackPropagationIslandAsync(reg, island, descendants);
        });
      });
  eachTask.Wait();

  ecs::InvokeForEachGlobal(&PrepareContactForceAdjoints, reg);
}

// F, the controller forces, is minus the residual of the pose controllers, the gradient of their
// merit. Subtracts the product of the merit's second derivatives wrt the state and gradTarget with
// controllerForceGrad, the gradient wrt F, from outGrad. The product perturbs the state along
// controllerForceGrad, which can be nonzero on fixed DoFs. The increment pipeline (SetDirichletBCs)
// would reset them to their prescribed values, so the prescribed values are moved out of the actors
// during the product, and moved back after. The moves keep the allocators of the actors' arrays, so
// they only transfer memory. The fixed DoFs stay, so the solve still zeroes their rows.
static void SubtractControllerForceProduct(
    ecs::Registry& reg,
    ecs::Entity island,
    CIslandDescendants const& descendants,
    GradTarget gradTarget,
    SnleProblem<real>& problemForward,
    ColumnVectorView<real const> controllerForceGrad,
    ColumnVectorView<real> outGrad) {
  struct PrescribedValues {
    CDirichletBC<real>* dirichlet;
    DynamicArray<int> poseIndices;
    DynamicArray<real> poseValues;
  };
  MOCHI_FILO_STACK_ALLOCATOR(listAllocator, 64 * sizeof(PrescribedValues));
  DynamicArray<PrescribedValues> prescribedValues(&listAllocator);
  prescribedValues.reserve(descendants.actors.size());
  for (ecs::Entity const e : descendants.actors) {
    auto* dirichlet = ecs::TryGet<CDirichletBC<real>>(reg, e);
    if (dirichlet && !dirichlet->poseIndices.empty()) {
      prescribedValues.push_back(
          PrescribedValues{
              .dirichlet = dirichlet,
              .poseIndices = DynamicArray<int>(
                  std::move(dirichlet->poseIndices), dirichlet->poseIndices.get_allocator()),
              .poseValues = DynamicArray<real>(
                  std::move(dirichlet->poseValues), dirichlet->poseValues.get_allocator())});
    }
  }

  MOCHI_FILO_STACK_ALLOCATOR(allocator, 256 * sizeof(real));
  ColumnVector<real> product(outGrad.Rows(), &allocator);
  GetHessianVectorProduct(
      reg,
      island,
      gradTarget,
      problemForward,
      controllerForceGrad,
      product,
      ResidualTerms::PoseControllers);
  outGrad -= product;

  for (auto& values : prescribedValues) {
    auto& dirichlet = *values.dirichlet;
    MOCHI_ASSERT_VERBOSE(
        values.poseIndices.get_allocator()->is_equal(*dirichlet.poseIndices.get_allocator()) &&
            values.poseValues.get_allocator()->is_equal(*dirichlet.poseValues.get_allocator()),
        "The prescribed values must move back without a copy.");
    dirichlet.poseIndices = std::move(values.poseIndices);
    dirichlet.poseValues = std::move(values.poseValues);
  }
}

static void BackPropagationSolveIslandAsync(
    ecs::Registry& reg,
    ecs::Entity island,
    CIslandDescendants const& descendants) {
  MOCHI_PROFILE_SCOPE();

  // General settings and SNLE forward problem for gradient assembly
  auto const& islandDofInfo = ecs::Get<CIslandDofInfo const>(reg, island);
  int const solutionSize = islandDofInfo.poseSize;
  int const dofsSize = islandDofInfo.dofsSize;
  int derivedDofsSize = 0;
  ForEachDerivedStateContainer(reg, descendants, [&](int, CDiffContainerDerivedState const& c) {
    derivedDofsSize += c.Rows();
  });
  SnleProblemFunctions<real> functions; // dummy functions
  SnleProblem<real> problemForward(dofsSize, solutionSize, std::move(functions));

  // The state pair and contact data were prepared by PrepareBackPropagation(). Initialize
  // the local solution vector from the prepared current actor states without rerunning preparation.
  GetSolutions(problemForward.solution, reg, descendants.actors, /*baseOffset*/ 0);

  // Stack memory for 4 vectors of max size. The filo stack allocator requires that vectors are
  // deallocated in reverse order, so we allocate all at max size upfront.
  int const diffInputSize = ecs::Get<CIslandDiffInputInfo const>(reg, island).size;
  int const maxVecSize = Max(dofsSize, derivedDofsSize, diffInputSize);
  MOCHI_FILO_STACK_ALLOCATOR(allocator, 4 * 256 * sizeof(real));
  ColumnVector<real> vec0(maxVecSize, &allocator);
  ColumnVector<real> vec1(maxVecSize, &allocator);
  ColumnVector<real> vec2(maxVecSize, &allocator);
  ColumnVector<real> vec3(maxVecSize, &allocator);

  // The gradient wrt the controller forces. Without it, the controller terms vanish.
  auto controllerForceGrad = vec3.TopRows(dofsSize); // use vec3 as controllerForceGrad
  GatherControllerForceGrads(reg, descendants, controllerForceGrad);
  bool const hasControllerForceGrad = !IsZero(controllerForceGrad);

  // Add the gradient wrt the state through the controller forces to CDiffContainerState.
  if (hasControllerForceGrad) {
    auto stateGrad = vec0.TopRows(dofsSize); // use vec0 as stateGrad
    stateGrad.SetZero();
    SubtractControllerForceProduct(
        reg,
        island,
        descendants,
        GradTarget::Current,
        problemForward,
        controllerForceGrad,
        stateGrad);
    ForEachStateContainer(reg, descendants, [&](int offset, CDiffContainerState& outContainer) {
      AsView(outContainer) += stateGrad.MiddleRows(offset, outContainer.Rows());
    });
    // The product leaves the actors at its last perturbation, and the solve assembles at the
    // solution.
    solver::PostNewSolutionLocalPipeline(reg, island, problemForward.solution);
  }

  // 1. Collect rhs from CDiffContainerState
  auto rhs = vec0.TopRows(dofsSize); // use vec0 as rhs
  ForEachStateContainer(reg, descendants, [&](int offset, CDiffContainerState const& container) {
    rhs.MiddleRows(offset, container.Rows()) = container;
  });

  // 2. Solve linear problem. Fixed DoFs take their prescribed values, which are constants, so the
  // solve is restricted to the free DoFs. The products wrt the current state have zero fixed rows,
  // and the approximate Hessian of the preconditioner is the identity on them, decoupled from the
  // free DoFs. With a right-hand side zero on the fixed rows, the Krylov iterates and z stay zero
  // there, and the residual has no fixed rows that the operator cannot reduce. The adjoints read
  // from z (external forces, friction anchors, contacts) and the products wrt the other targets
  // then get nothing through the fixed DoFs.
  rhs *= -1_r;
  solver::SetZeroOnFixedDofs(reg, descendants.actors, rhs);
  auto zSolve = vec1.TopRows(dofsSize); // use vec1 as zSolve
  KrylovSolveZ(reg, island, problemForward, rhs, zSolve);

  // 3. Update actor gradient containers.
  auto const stepCounter = reg.ctx<CSceneStepCounter const>().value;
  ecs::InvokeForEach(&SetSolveAdjoint, reg, descendants.actors, AsConstView(zSolve), stepCounter);
  auto oldStateGrad = vec0.TopRows(dofsSize); // use vec0 as oldStateGrad; rhs is no longer needed
  GetHessianVectorProduct(reg, island, GradTarget::Previous, problemForward, zSolve, oldStateGrad);
  if (hasControllerForceGrad) {
    SubtractControllerForceProduct(
        reg,
        island,
        descendants,
        GradTarget::Previous,
        problemForward,
        controllerForceGrad,
        oldStateGrad);
  }
  ForEachStateContainer(reg, descendants, [&](int offset, CDiffContainerState& outContainer) {
    outContainer = oldStateGrad.MiddleRows(offset, outContainer.Rows());
  });
  auto derivedStepGrad = vec0.TopRows(
      derivedDofsSize); // use vec0 as derivedStepGrad; oldStateGrad is no longer needed
  GetHessianVectorProduct(
      reg, island, GradTarget::PreviousDelta, problemForward, zSolve, derivedStepGrad);
  ForEachDerivedStateContainer(
      reg, descendants, [&](int offset, CDiffContainerDerivedState& outContainer) {
        outContainer = derivedStepGrad.MiddleRows(offset, outContainer.Rows());
      });

  // 4. Update input gradient containers if needed
  if (diffInputSize > 0) {
    auto currentGrad =
        vec0.TopRows(diffInputSize); // use vec0 as currentGrad; derivedStepGrad is no longer needed
    auto previousGrad = vec2.TopRows(diffInputSize); // use vec2 as previousGrad
    GetHessianVectorProduct(
        reg, island, GradTarget::CurrentInput, problemForward, zSolve, currentGrad);
    GetHessianVectorProduct(
        reg, island, GradTarget::PreviousInput, problemForward, zSolve, previousGrad);
    if (hasControllerForceGrad) {
      SubtractControllerForceProduct(
          reg,
          island,
          descendants,
          GradTarget::CurrentInput,
          problemForward,
          controllerForceGrad,
          currentGrad);
      SubtractControllerForceProduct(
          reg,
          island,
          descendants,
          GradTarget::PreviousInput,
          problemForward,
          controllerForceGrad,
          previousGrad);
    }
    ecs::InvokeForEach(
        UpdateTargetPoseGrad,
        reg,
        descendants.actors,
        AsConstView(currentGrad),
        AsConstView(previousGrad),
        stepCounter);
  }

  // Finite-difference Hessian-vector products leave the actor poses at their last perturbation.
  // Restore them at the solution, because the rest of the backward step reads them.
  solver::PostNewSolutionLocalPipeline(reg, island, problemForward.solution);

  // The products also leave the contacts at the last perturbation, and the articulated Jacobians
  // at the stage start, at the old target pose, or at the last Krylov perturbation if Krylov kept a
  // zero iterate. Only the contact anchor adjoints read them.
  bool const readsContactAnchors = std::ranges::any_of(descendants.actors, [&](ecs::Entity e) {
    auto const* anchors = ecs::TryGet<CFrictionAnchors<AnchorSet::Active> const>(reg, e);
    return anchors && !anchors->anchors.empty();
  });
  if (readsContactAnchors) {
    // Krylov can perturb the contacts even when it retains a zero iterate.
    bool const ranKrylov =
        ecs::Get<CIslandBackPropSolverStats const>(reg, island).stats.numIterDone > 0;
    if (!IsZero(zSolve) || ranKrylov) {
      solver::UpdateDerivedStateBeforeAssembly(reg, island, GradTarget::Current, descendants);
    }
    ecs::InvokeForEach<ecs::policy::AllowReadWriteSameComponent>(
        &SetLinkSolveAdjoint, reg, descendants.articulatedLinkActors);
  }
}

void mochi::BackPropagationSolve(ecs::Registry& reg) {
  MOCHI_PROFILE_SCOPE();
  reg.view<CIslandBackPropSolverStats>().each([](auto& islandStats) { islandStats = {}; });

  TaskSemaphore eachTask;
  reg.view<CIslandDescendants const>().each(
      [&](ecs::Entity island, CIslandDescendants const& descendants) {
        Schedule(eachTask, "BackPropagateIsland", [&, island]() {
          BackPropagationSolveIslandAsync(reg, island, descendants);
        });
      });

  eachTask.Wait();
}

void mochi::EmplaceDifferentiabilityComponents(
    int numDerivedStateDofs,
    ecs::Registry& reg,
    ecs::Entity e,
    CActorDofInfo const& dofInfo) {
  // Emplace components for differentiable-input vector indexing
  auto& diffInputInfo = reg.emplace_or_replace<CActorDiffInputInfo>(e);
  diffInputInfo.dofsSize = 0;
  reg.emplace_or_replace<CDiffInputOffset>(e);

  // Emplace components to store temporary gradient data during the back-propagation step.
  reg.emplace<CDiffContainerState>(e, dofInfo.dofsSize);
  reg.emplace<CDiffContainerDerivedState>(e, numDerivedStateDofs);
  reg.emplace<CDiffSolveAdjoint>(e, dofInfo.dofsSize);
  reg.emplace<CDiffExternalForceGrad<InputGradSlot::Current>>(e, dofInfo.dofsSize);
  reg.emplace<CExternalForcesSetStep>(e);

  // Emplace components to store adjoints per-entity across BackPropagate calls.
  reg.emplace<CDiffStateGrad>(e, dofInfo.dofsSize);
  reg.emplace<CDiffDerivedVelGrad>(e, numDerivedStateDofs);
  reg.emplace<CDiffExternalForceGrad<InputGradSlot::Propagated>>(e, dofInfo.dofsSize);
}

// Emplaces the anchor-offset adjoints of an actor with friction anchors, and the index of its
// Pending anchors, which the back-propagation of the anchor advance looks up.
static void EmplaceDifferentiableFrictionAnchorComponents(ecs::Registry& reg, ecs::Entity e) {
  reg.emplace<CDiffFrictionAnchorGrad<AnchorSet::Active>>(e);
  reg.emplace<CDiffFrictionAnchorGrad<AnchorSet::Pending>>(e);
  reg.emplace<CFrictionAnchorIndex<AnchorSet::Pending>>(e);
}

void mochi::EmplaceDifferentiableContactComponents(
    ecs::Registry& reg,
    ecs::Entity e,
    CActorDofInfo const& dofInfo) {
  // Emplace components to store contact-force adjoints per-entity.
  reg.emplace<CDiffContactGrad<GradTarget::Current>>(e, dofInfo.dofsSize);
  reg.emplace<CDiffContactGrad<GradTarget::Previous>>(e, dofInfo.dofsSize);
  if (ecs::Has<CFrictionAnchors<AnchorSet::Active>>(reg, e)) {
    EmplaceDifferentiableFrictionAnchorComponents(reg, e);
  }
}

void mochi::EmplaceConstraintDifferentiabilityComponents(ecs::Registry& reg, ecs::Entity e) {
  auto const& info = ecs::Get<CConstraintInfo const>(reg, e);
  MOCHI_ASSERT(
      GetNumConstrainedTargets(info.type) > 0,
      "A constraint with no target does not require differentiability components");
  MOCHI_ASSERT(
      info.GetNumTargets() == GetNumConstrainedTargets(info.type),
      "This constraint does not support differentiability of targets");
  MOCHI_ASSERT(
      !info.hasMixedLinks,
      "Differentiability not supported for constraints between links of an articulated body "
      "and external actors.");
  reg.emplace<TagConstraintWithDifferentiableInput>(e);
  reg.emplace<CConstraintGlobalInputSparsityCache>(e);
}

void mochi::ResetBackPropagationContainers(
    CDiffStateGrad& outGradState,
    CDiffDerivedVelGrad& outDerivedVelGrad,
    CDiffExternalForceGrad<InputGradSlot::Propagated>& outExternalForceGrad,
    CDiffTargetPoseGrad<InputGradSlot::Propagated>* outTargetPoseGrad) {
  outGradState.value.SetZero();
  outDerivedVelGrad.value.SetZero();
  outExternalForceGrad.value.SetZero();
  if (outTargetPoseGrad) {
    outTargetPoseGrad->value.SetZero();
  }
}

void mochi::ResetFrictionAnchorAdjoints(
    CDiffFrictionAnchorGrad<AnchorSet::Active>& active,
    CDiffFrictionAnchorGrad<AnchorSet::Pending>& pending) {
  active.grads.clear();
  pending.grads.clear();
}

void mochi::ResetJointFrictionAnchorAdjoints(CDiffJointFrictionAnchorGrad& anchorGrad) {
  anchorGrad.grads.Resize(0);
}

void mochi::PrepareContactForceAdjoints(
    CQueryActorContactForces const& /*queryActorContactForces*/,
    CActiveCollisions</*kIsSync*/ false, TimeStep::Current>& outActiveCollisionsAsync,
    CActiveCollisions</*kIsSync*/ true, TimeStep::Current>& outActiveCollisionsSync,
    CCollJacs<CollRole::Collider>* outColliderJacs) {
  auto prepareAdjoints = [](ContactDetectionResult& collisionResult) {
    auto& adjoints = collisionResult.forcePerUnitArea;
    adjoints.resize_noinit(collisionResult.sampleIndices.size());
    std::ranges::fill(adjoints, Real3{});
  };

  for (auto& collision : outActiveCollisionsAsync) {
    prepareAdjoints(collision.collisionResult);
  }
  for (auto& collision : outActiveCollisionsSync) {
    prepareAdjoints(collision.collisionResult);
  }
  if (outColliderJacs) {
    for (auto& jac : *outColliderJacs) {
      prepareAdjoints(*jac.query);
    }
  }
}

namespace mochi::differentiable {
void InitializeOnce(ecs::Registry& reg) {
  ecs::RegisterComponent<TagDifferentiableScene>(reg);
  ecs::RegisterComponent<TagDifferentiabilityEnabled>(reg);
  ecs::RegisterComponent<CBackPropagationStep>(reg);
  ecs::RegisterComponent<CBackPropagationPhase>(reg);
  ecs::RegisterComponent<TagDifferentiableSimulationNotStarted>(reg);
  ecs::RegisterComponent<CVelocityConstructionStep>(reg);
  ecs::RegisterComponent<TagConstraintWithDifferentiableInput>(reg);
  ecs::RegisterComponent<CBackPropagationSolverParams>(reg);
  ecs::RegisterComponent<CBackPropagationSceneStats>(reg);
  ecs::RegisterComponent<CIslandDiffInputInfo>(reg);
  ecs::RegisterComponent<CActorDiffInputInfo>(reg);
  ecs::RegisterComponent<CDiffInputOffset>(reg);
  ecs::RegisterComponent<CDiffContainerState>(reg);
  ecs::RegisterComponent<CDiffContainerDerivedState>(reg);
  ecs::RegisterComponent<CDiffSolveAdjoint>(reg);
  ecs::RegisterComponent<CExternalForcesSetStep>(reg);
  ecs::RegisterComponent<CDiffExternalForceGrad<InputGradSlot::Current>>(reg);
  ecs::RegisterComponent<CDiffExternalForceGrad<InputGradSlot::Propagated>>(reg);
  ecs::RegisterComponent<CDiffTargetPoseGrad<InputGradSlot::Current>>(reg);
  ecs::RegisterComponent<CDiffTargetPoseGrad<InputGradSlot::Previous>>(reg);
  ecs::RegisterComponent<CDiffTargetPoseGrad<InputGradSlot::Propagated>>(reg);
  ecs::RegisterComponent<CDiffControllerForceGrad>(reg);
  ecs::RegisterComponent<CDiffStateGrad>(reg);
  ecs::RegisterComponent<CDiffDerivedVelGrad>(reg);
  ecs::RegisterComponent<CDiffContactGrad<GradTarget::Current>>(reg);
  ecs::RegisterComponent<CDiffContactGrad<GradTarget::Previous>>(reg);
  ecs::RegisterComponent<CDiffFrictionAnchorGrad<AnchorSet::Active>>(reg);
  ecs::RegisterComponent<CDiffFrictionAnchorGrad<AnchorSet::Pending>>(reg);
  ecs::RegisterComponent<CDiffJointFrictionAnchorGrad>(reg);
  ecs::RegisterComponent<CIslandBackPropSolverStats>(reg);
}
} // namespace mochi::differentiable

void mochi::AddRigidPoseGradient(
    ecs::Registry& reg,
    ecs::Entity e,
    ColumnVectorView<real const, RigidSize::kDAll> gradPose) {
  if (ecs::Has<TagStaticActor>(reg, e)) {
    return;
  }
  if (ecs::Has<TagArticulatedLinkActor>(reg, e)) {
    auto const& artEntity = ecs::Get<CArticulatedEntity const>(reg, e);
    auto const& jacobian = ecs::Get<CArticulatedJacobian const>(reg, artEntity.entity).value;
    auto& stateGrad = ecs::Get<CDiffStateGrad>(reg, artEntity.entity);
    jacobian.AddLinkTransposeProduct(artEntity.linkIndex, gradPose, stateGrad.value);
  } else {
    ecs::Get<CDiffStateGrad>(reg, e).value += gradPose;
  }
}
