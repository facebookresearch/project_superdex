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

#include "mochi_solve.h"

#include "mochi_actor_convergence.h"
#include "mochi_actor_preconditioner_policy.h"
#include "mochi_articulated_body.h"
#include "mochi_blended.h"
#include "mochi_common_components.h"
#include "mochi_compound.h"
#include "mochi_contact.h"
#include "mochi_contact_anchors.h"
#include "mochi_contact_filter.h"
#include "mochi_deformable.h"
#include "mochi_discretization_components.h"
#include "mochi_ecs.h"
#include "mochi_group.h"
#include "mochi_island.h"
#include "mochi_joint_friction.h"
#include "mochi_point_cloud_contact.h"
#include "mochi_rigid.h"
#include "mochi_rod.h"
#include "mochi_rom_jacobian.h"
#include "mochi_scene_profiler.h"
#include "mochi_scene_recorder.h"
#include "mochi_shell.h"
#include "mochi_snle.h"
#include "mochi_soft.h"
#include "mochi_soft_rom_systems.h"
#include "mochi_soft_skinned.h"
#include "mochi_step.h"

#include <mochi_core/integration/integration_utils.h>
#include <mochi_core/linear_algebra/block_sparse_matrix.h>
#include <mochi_core/linear_algebra/block_sparse_matrix_utils.h>
#include <mochi_core/solvers/newton_solver.h>
#include <mochi_core/utils/profile.h>
#include <mochi_core/utils/reflection.h>

#include <algorithm>
#include <array>
#include <functional>
#include <memory>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

using namespace mochi;

void mochi::GetSolutions(
    ColumnVectorView<real> outSolutions,
    entt::registry& reg,
    Span<entt::entity const> entities,
    int baseOffset) {
  MOCHI_PROFILE_SCOPE();
  for (auto e : entities) {
    if (ecs::Has<TagArticulatedLinkActor>(reg, e)) {
      // Skip articulated links. The articulated actor will get the reduced solution.
      continue;
    }
    auto const* dofOffset = ecs::TryGet<CDofOffset const>(reg, e);
    auto const* dofInfo = ecs::TryGet<CActorDofInfo const>(reg, e);
    if (dofOffset && dofInfo) {
      auto outActorSln =
          outSolutions.MiddleRows(dofOffset->poseOffset - baseOffset, dofInfo->poseSize);
      ecs::TryInvokeOnEntity(soft::EntityGetSolution, reg, e, outActorSln);
      ecs::TryInvokeOnEntity(shell::EntityGetSolution, reg, e, outActorSln);
      ecs::TryInvokeOnEntity(rigid::EntityGetSolution, reg, e, outActorSln);
      ecs::TryInvokeOnEntity(rom::EntityGetSolution, reg, e, outActorSln);
      ecs::TryInvokeOnEntity(rod::EntityGetSolution, reg, e, outActorSln);
      ecs::TryInvokeOnEntity(articulated::compound::EntityGetSolution, reg, e, outActorSln);
    }
  }
}

void mochi::SetSolutions(
    entt::registry& reg,
    CIslandDescendants const& descendants,
    ColumnVectorView<real const> solution) {
  MOCHI_PROFILE_SCOPE();
  for (auto e : descendants.actors) {
    if (ecs::Has<TagArticulatedLinkActor>(reg, e)) {
      // Skip articulated links. The articulated actor will set the reduced solution.
      continue;
    }
    auto const* dofOffset = ecs::TryGet<CDofOffset const>(reg, e);
    auto const* dofInfo = ecs::TryGet<CActorDofInfo const>(reg, e);
    if (dofOffset && dofInfo) {
      auto const actorSln = solution.MiddleRows(dofOffset->poseOffset, dofInfo->poseSize);
      ecs::TryInvokeOnEntity(soft::EntitySetSolution, reg, e, actorSln);
      ecs::TryInvokeOnEntity(shell::EntitySetSolution, reg, e, actorSln);
      ecs::TryInvokeOnEntity(rigid::EntitySetSolution<TimeStep::Current>, reg, e, actorSln);
      ecs::TryInvokeOnEntity(rom::EntitySetSolution, reg, e, actorSln);
      ecs::TryInvokeOnEntity(rod::EntitySetSolution, reg, e, actorSln);
      ecs::TryInvokeOnEntity(articulated::compound::EntitySetSolution, reg, e, actorSln);
    }
  }

  // Update articulated rigid actors AFTER articulated::compound::EntitySetSolution
  ecs::InvokeForEach(
      &articulated::rigid::EntitySetSolution, reg, descendants.articulatedLinkActors);
}

/**
 * @brief Distribute convergence status to all actors in the island.
 *
 * @note When using @ref NonLinearSolverConvergenceMode::PerActorWeighted, solver-participating
 * actors get their individual convergence status. All other actors (or all actors when using @ref
 * NonLinearSolverConvergenceMode::Global, or when the solver diverged) get the global island
 * convergence status.
 *
 * @return The worst status distributed, or @ref ConvergenceStatus::None if no actor received one.
 */
[[nodiscard]] static ConvergenceStatus DistributeConvergenceStatus(
    entt::registry& reg,
    Span<entt::entity const> actors,
    SnleProblem<real> const& problem,
    NewtonSolverStatus<real> const& result) {
  MOCHI_ASSERT(
      result.convergence != ConvergenceStatus::None, "Convergence status has not been set.");

  // Note: Divergence is a global condition. If the solver diverged, all actors receive Diverged
  // status.
  bool const usePerActor =
      !result.actorConvergence.empty() && (result.convergence != ConvergenceStatus::Diverged);

  ConvergenceStatus worstStatus = ConvergenceStatus::None;
  for (auto e : actors) {
    auto* convergence = ecs::TryGet<CConvergenceStatus>(reg, e);
    if (!convergence) {
      continue;
    }

    // Default to the global result.
    ConvergenceStatus stageStatus = result.convergence;

    if (usePerActor) {
      // Look up this actor's per-actor convergence. Only solver-participating actors (useInSolver)
      // are available in actorResiduals.
      auto const* dofOffset = ecs::TryGet<CDofOffset const>(reg, e);
      auto const* snle = ecs::TryGet<CActorSnle const>(reg, e);
      if (dofOffset && snle && snle->useInSolver) {
        int i = 0;
        for (; i < isize(problem.actorResiduals); ++i) {
          if (problem.actorResiduals[i].first == dofOffset->dofsOffset) {
            stageStatus = result.actorConvergence[i];
            break;
          }
        }
#if MOCHI_ASSERT_VERBOSE_ENABLED
        MOCHI_ASSERT_VERBOSE(
            i < isize(problem.actorResiduals), "Could not find actor in actorResiduals.");
        for (++i; i < isize(problem.actorResiduals); ++i) {
          MOCHI_ASSERT_VERBOSE(
              problem.actorResiduals[i].first != dofOffset->dofsOffset, "Duplicated actor offset.");
        }
#endif // MOCHI_ASSERT_VERBOSE_ENABLED
      }
    }

    convergence->stageStatus = stageStatus;
    convergence->stepStatus = Max(convergence->stepStatus, stageStatus);
    worstStatus = Max(worstStatus, stageStatus);
  }
  return worstStatus;
}

void mochi::solver::PostNewSolutionLocalPipeline(
    entt::registry& reg,
    entt::entity island,
    ColumnVectorView<real> outSolution) {
  MOCHI_PROFILE_SCOPE();

  ColumnVectorView<real const> solution = AsConstView(outSolution);
  auto const& descendants = ecs::Get<CIslandDescendants const>(reg, island);
  ecs::InvokeForEach(rigid::EntityPostNewSolution, reg, descendants.rigidActors, solution);
  ecs::InvokeForEach(soft::EntityPostNewSolution, reg, descendants.softActors, solution);
  ecs::InvokeForEach(shell::EntityPostNewSolution, reg, descendants.shellActors, solution);
  ecs::InvokeForEach(rod::EntityPostNewSolution, reg, descendants.rodActors, solution);
  ecs::InvokeForEach(
      articulated::compound::EntityPostNewSolution, reg, descendants.compoundActors, solution);

  // articulated::rigid::EntityPostNewSolution must be called AFTER
  // articulated::compound::EntityPostNewSolution
  ecs::InvokeForEach(
      articulated::rigid::EntityPostNewSolution, reg, descendants.articulatedLinkActors);

  rom::PostNewSolutionPipeline(reg, descendants.softActors, solution);

  // Actors may cap or recenter the state. Copy it back to the solution vector to ensure
  // consistency.
  GetSolutions(outSolution, reg, descendants.actors, /*baseOffset*/ 0);
}

void mochi::solver::PostNewIncrementLocalPipeline(
    entt::registry& reg,
    entt::entity island,
    ColumnVectorView<real const> increment,
    ColumnVectorView<real> outSolution) {
  MOCHI_PROFILE_SCOPE();

  // If the increment is zero, just set the previous solution
  if (IsZero(increment)) {
    PostNewSolutionLocalPipeline(reg, island, outSolution);
    return;
  }

  ColumnVectorView<real const> solution = AsConstView(outSolution);

  auto const& descendants = ecs::Get<CIslandDescendants const>(reg, island);
  ecs::InvokeForEach(
      rigid::EntityPostNewIncrement, reg, descendants.rigidActors, solution, increment);
  ecs::InvokeForEach(
      soft::EntityPostNewIncrement, reg, descendants.softActors, solution, increment);
  ecs::InvokeForEach(
      shell::EntityPostNewIncrement, reg, descendants.shellActors, solution, increment);
  ecs::InvokeForEach(rod::EntityPostNewIncrement, reg, descendants.rodActors, solution, increment);
  ecs::InvokeForEach(
      articulated::compound::EntityPostNewIncrement,
      reg,
      descendants.compoundActors,
      solution,
      increment);
  rom::PostNewIncrementPipeline(reg, descendants.softActors, solution, increment);

  // articulated::rigid::EntityPostNewSolution must be called AFTER
  // articulated::compound::EntityPostNewIncrement
  ecs::InvokeForEach(
      articulated::rigid::EntityPostNewSolution, reg, descendants.articulatedLinkActors);

  // Now that the actors have updated their state, copy it back to the solution vector to ensure
  // consistency.
  GetSolutions(outSolution, reg, descendants.actors, /*baseOffset*/ 0);
}

/*
 * Subpipeline to update derived state necessary for collision detection. Called from
 * UpdateDerivedStateBeforeAssembly().
 */
static void UpdateDerivedStateSubpipeline(
    entt::registry& reg,
    CIslandDescendants const& descendants) {
  MOCHI_PROFILE_SCOPE();
  // Order requirements:
  // - 'articulated::compound' must be called before 'skinned'.
  // - 'skinned' must be called before 'blended'.
  articulated::compound::UpdateDerivedStatePipeline(reg, descendants.compoundActors);
  skinned::UpdateDerivedStatePipeline(reg, descendants.nestedSoftActors);
  blended::UpdateDerivedStatePipeline(reg, descendants.blendedActors);
}

void solver::ResolveAllNodeSkinningAndBlendingPipeline(
    entt::registry& reg,
    CIslandDescendants const& descendants) {
  // Nothing to resolve in islands without skins.
  if (descendants.compoundActors.empty() && descendants.nestedSoftActors.empty() &&
      descendants.blendedActors.empty()) {
    return;
  }

  MOCHI_PROFILE_SCOPE();
  // Order requirements:
  // - 'blended' must be called after 'articulated::compound' and 'skinned'.
  articulated::compound::ResolveAllNodeSkinningDisplacementsPipeline(
      reg, descendants.compoundActors);
  skinned::ResolveAllNodeSkinningDisplacementsPipeline(reg, descendants.nestedSoftActors);
  blended::ResolveAllNodeBlendingDisplacementsPipeline(reg, descendants.blendedActors);
}

void solver::UpdateJacobiansSubpipeline(
    TaskSemaphore& actorJacobianSem,
    TaskSemaphore& softSkinnedJacobianSem,
    entt::registry& reg,
    GradTarget gradTarget,
    CIslandDescendants const& descendants) {
  // None of the systems below apply to rigid actors. Early out if that's all we have.
  // Note that if there were articulated rigid actors, then there would also have to be an
  // articulated compound.
  if (descendants.rigidActors.size() == descendants.actors.size()) {
    return;
  }

  MOCHI_PROFILE_SCOPE();

  // Schedule a task if any of these actor types are in the island.
  Schedule(
      actorJacobianSem,
      "UpdateJacobiansPipeline",
      [&reg, &descendants, &softSkinnedJacobianSem, gradTarget]() {
        // Update Jacobians for articulated compounds, according to the gradient target.
        auto updateArticulatedJacobiansFn =
            articulated::compound::UpdateJacobiansStatePipeline<TimeStep::Current>;
        if (gradTarget == GradTarget::Previous) {
          updateArticulatedJacobiansFn =
              articulated::compound::UpdateJacobiansStatePipeline<TimeStep::StageStart>;
        } else if (gradTarget == GradTarget::CurrentInput) {
          updateArticulatedJacobiansFn =
              articulated::compound::UpdateJacobiansInputPipeline<TimeStep::Current>;
        } else if (gradTarget == GradTarget::PreviousInput) {
          updateArticulatedJacobiansFn =
              articulated::compound::UpdateJacobiansInputPipeline<TimeStep::Previous>;
        } else {
          MOCHI_ASSERT_VERBOSE(gradTarget == GradTarget::Current, "Unexpected gradient target");
        }
        updateArticulatedJacobiansFn(reg, descendants.compoundActors);

        // The remaining terms are only needed for GradTarget::Current, as they're not supported
        // with differentiability
        if (gradTarget == GradTarget::Current) {
          // Update Jacobians for nested soft actors, which needs the Jacobians of articulated
          // compounds. They are only used by skinned::EntityAssembleBody, not by contact, so they
          // are signaled separately to take them out of the critical path of
          // ContactJacobiansPipeline.
          if (!descendants.nestedSoftActors.empty()) {
            Schedule(
                softSkinnedJacobianSem, "skinned::UpdateJacobiansPipeline", [&reg, &descendants]() {
                  skinned::UpdateJacobiansPipeline(
                      reg, descendants.compoundActors, descendants.nestedSoftActors);
                });
          }
          // Update skinning Jacobians for rod contact skins.
          ecs::InvokeForEach(&rod::ResolveContactSkinningJacobian, reg, descendants.rodActors);
          // @TODO: ROMs use Jacobians also for velocity computations, so we can't move their
          // Jacobian computation here yet.
        }
      });
}

void solver::UpdateDerivedStateBeforeAssembly(
    entt::registry& reg,
    entt::entity island,
    GradTarget gradTarget,
    CIslandDescendants const& descendants) {
  MOCHI_PROFILE_SCOPE();

  // Update derived state necessary for both collision detection and contact Jacobians
  // For now, just skip unless gradTarget == GradTarget::Current, because the updated components
  // (e.g. skinning) are not supported with differentiability
  if (gradTarget == GradTarget::Current) {
    UpdateDerivedStateSubpipeline(reg, descendants);
  }

  // Jacobians are needed for first-order or input terms. The Jacobians of soft skinned actors are a
  // special case, waited for separately, because they are not needed by contact.
  TaskSemaphore actorJacobianSem;
  TaskSemaphore softSkinnedJacobianSem;
  if (IsAssemblyNeeded(StateDependency::FirstOrder, true /*inputDependency*/, gradTarget)) {
    // Start update of Jacobians. Can run in parallel with most of CollisionDetectionPipeline().
    solver::UpdateJacobiansSubpipeline(
        actorJacobianSem, softSkinnedJacobianSem, reg, gradTarget, descendants);
  }

  // Collision detection is needed only for first-order terms.
  if (IsAssemblyNeeded(StateDependency::FirstOrder, false /*inputDependency*/, gradTarget)) {
    profiler::ScopedIslandTimer const timer(reg, island, &CIslandStats::contactSec);

    // Perform collision detection.
    CollisionDetectionPipeline<TimeStep::Current>(reg, descendants);

    // Set up contact Jacobians. Also calls actorJacobianSem.Wait().
    ContactJacobiansPipeline(reg, gradTarget, descendants, actorJacobianSem);
  }

  // Wait for any Jacobians not waited for yet, before the assembly.
  actorJacobianSem.Wait();
  softSkinnedJacobianSem.Wait();
}

static void ApplyBoundaryConditionsToProblem(
    entt::registry& reg,
    Span<entt::entity const> actors,
    AssemblyParams const& params,
    SnleProblem<real>& problem) {
  MOCHI_PROFILE_SCOPE();
  // TODO: Schedule SetZeroOnRows as non-blocking tasks if the number of zeros to set is large.
  for (auto e : actors) {
    auto const* dirichlet = ecs::TryGet<CDirichletBC<real> const>(reg, e);
    if (dirichlet && !dirichlet->dofIndices.empty()) {
      MOCHI_ASSERT_VERBOSE(
          params.gradTarget == GradTarget::Current,
          "BCs only apply to assemblies wrt the current state.");
      int dofOffset = ecs::Get<CDofOffset const>(reg, e).dofsOffset;

      // Apply BCs to actors and interactions
      if (params.assemObj) {
        for (auto&& [rOffset, nonPotentialRes] : problem.nonPotentialResiduals) {
          if (rOffset <= dofOffset && dofOffset < rOffset + nonPotentialRes->Rows()) {
            SetZeroOnRows(*nonPotentialRes, dirichlet->dofIndices, dofOffset - rOffset);
          }
        }
      }
      if (params.assemRes) {
        for (auto&& [actorOffset, actorRes] : problem.actorResiduals) {
          if (actorOffset == dofOffset) {
            SetZeroOnRows(*actorRes, dirichlet->dofIndices, 0); // No DoF offset
            break;
          }
        }
        for (auto&& [rOffset, interactionRes] : problem.interactionResiduals) {
          SetZeroOnRows(*interactionRes, dirichlet->dofIndices, dofOffset - rOffset);
        }
      }
      if (params.assemDRes) {
        for (auto&& [actorOffset, actorMat] : problem.actorMatrices) {
          if (actorOffset == dofOffset) {
            MOCHI_ASSERT(
                std::holds_alternative<Matrix<real>>(*actorMat) ||
                    !dirichlet->colValueIndices.empty(),
                "Non-dense actors must cache column value indices for fast column zeroing of Dirichlet BCs.");
            SetZeroOnCols(
                AsView(*actorMat),
                dirichlet->dofIndices,
                /* No DoF offset */ 0,
                AsConstView(*actorMat),
                MakeConstSpan(dirichlet->colValueIndices));
            SetZeroOnRows(AsView(*actorMat), dirichlet->dofIndices, /* No DoF offset */ 0, 1_r);
            break;
          }
        }
        for (auto&& [rOffset, cOffset, interactionMat, symmetricPair] :
             problem.interactionMatrices) {
          MOCHI_ASSERT(
              (rOffset == cOffset) || symmetricPair.has_value(),
              "Off-diagonal interaction matrices must have a symmetric pair.");
          // Performance note: The sparsity pattern of some interaction matrices is fixed. The
          // column value indices could be precomputed and cached in such cases.
          SetZeroOnCols(
              AsView(*interactionMat),
              dirichlet->dofIndices,
              dofOffset - cOffset,
              symmetricPair.has_value() ? *symmetricPair : AsConstView(*interactionMat));
          // Even the diagonal should be zero in this case.
          SetZeroOnRows(AsView(*interactionMat), dirichlet->dofIndices, dofOffset - rOffset, 0_r);
        }
      }
    }
  }
}

static bool ApplyBoundaryConditionsToSolution(
    entt::registry& reg,
    Span<entt::entity const> actors,
    ColumnVectorView<real> outSolutions) {
  bool bcActive = false;

  // Set boundary conditions to solution (if any)
  for (auto actor : actors) {
    auto const* dirichlet = ecs::TryGet<CDirichletBC<real> const>(reg, actor);
    if (dirichlet && !dirichlet->poseIndices.empty()) {
      MOCHI_ASSERT((!ecs::Has<TagRomActor>(reg, actor)), "ROM does not support Dirichlet bc yet!");
      int bcSize = isize(dirichlet->poseIndices);
      MOCHI_ASSERT(isize(dirichlet->poseValues) == bcSize);
      if (bcSize > 0) {
        bcActive = true;
        int poseOffset = ecs::Get<CDofOffset const>(reg, actor).poseOffset;
        for (size_t i = 0; i < bcSize; ++i) {
          outSolutions[dirichlet->poseIndices[i] + poseOffset] = dirichlet->poseValues[i];
        }
      }
    }
  }

  return bcActive;
}

// Keeps the fixed DoFs at the values set by ApplyBoundaryConditionsToSolution.
static void ApplyBoundaryConditionsToIncrement(
    entt::registry const& reg,
    Span<entt::entity const> actors,
    ColumnVectorView<real> outIncrement) {
  auto const view = reg.view<CDirichletBC<real> const, CDofOffset const>();
  for (auto e : actors) {
    if (view.contains(e)) {
      auto const& dofIndices = view.get<CDirichletBC<real> const>(e).dofIndices;
      if (!dofIndices.empty()) {
        SetZeroOnRows(outIncrement, dofIndices, view.get<CDofOffset const>(e).dofsOffset);
      }
    }
  }
}

std::optional<PreconditionerType> mochi::GetActorPreconditionerType(
    entt::registry const& reg,
    entt::entity island,
    entt::entity actor) {
  if (auto const typeOverride =
          ecs::Get<CActorSnle const>(reg, actor).GetActivePreconditionerTypeOverride()) {
    return typeOverride;
  }
  auto const selectedType =
      ecs::Get<CIslandActorPreconditionerPolicy const>(reg, island).GetSelectedType();
  return selectedType && IsEligibleForAdaptivePreconditioner(reg, actor) ? selectedType
                                                                         : std::nullopt;
}

// Visits each SNLE of an island, with the entity that holds it, or nullptr where absent.
template <typename Visitor>
static void ForEachIslandSnle(
    entt::registry& reg,
    entt::entity island,
    Span<entt::entity const> actors,
    Visitor&& visit) {
  for (auto e : actors) {
    visit(e, ecs::TryGet<CActorSnle>(reg, e));
    visit(e, ecs::TryGet<CCompoundConstraintSnle>(reg, e));
    visit(e, ecs::TryGet<CSkinnedContactSnle>(reg, e));
    visit(e, ecs::TryGet<CSkinnedInteractionSnle>(reg, e));
  }
  visit(island, ecs::TryGet<CIslandContactSnle>(reg, island));
}

static void GatherSnleDataFromActors(
    SnleProblem<real>& outProblem,
    AssemblyParams const& params,
    entt::registry& reg,
    entt::entity island,
    Span<entt::entity const> actors) {
  MOCHI_PROFILE_SCOPE();

  bool const isInputTarget = IsInputGradTarget(params.gradTarget);
  // The residuals wrt GradTarget::PreviousDelta are those of the inertia, which only reach the
  // actors themselves, and interactions are not assembled for it. The actor residuals are stacked
  // in the order of the actors, each sized for the actor's derived state.
  bool const isDerivedStateTarget = params.gradTarget == GradTarget::PreviousDelta;
  int derivedStateOffset = 0;

  // Helper: Adds to actorResiduals and/or actorMatrices
  auto addActorSnleToProblem = [&](int dofOffset, ActorSnle* actorSnle, entt::entity actor) {
    if (actorSnle->useInSolver) {
      bool const useReduced = actorSnle->UseReduced();
      auto& res = useReduced ? actorSnle->reducedResidual : actorSnle->fullResidual;
      auto& dRes = useReduced ? actorSnle->reducedDResidual : actorSnle->fullDResidual;

      outProblem.trustMargin = Min(outProblem.trustMargin, actorSnle->trustMargin);
      if (params.assemObj) {
        outProblem.objective += actorSnle->objective;
        outProblem.nonPotentialEnergy += actorSnle->nonPotentialEnergy;
        if (actorSnle->hasNonPotentialResidual) {
          MOCHI_ASSERT_VERBOSE(
              actorSnle->nonPotentialResidual.Rows() ==
                  ecs::Get<CActorDofInfo const>(reg, actor).dofsSize,
              "An actor's non-potential residual must span its DoFs.");
          outProblem.nonPotentialResiduals.emplace_back(
              dofOffset, &actorSnle->nonPotentialResidual);
        }
      }
      if (params.assemRes) {
        MOCHI_ASSERT(isInputTarget || !res.empty(), "Residual must not be empty.");
        outProblem.actorResiduals.emplace_back(dofOffset, &res);
        auto const& weights = ecs::Get<CActorConvergenceWeights const>(reg, actor);
        MOCHI_ASSERT(weights.isValid, "Invalid actor convergence weights.");
        outProblem.actorConvergenceWeights.emplace_back(dofOffset, &weights.values);
      }
      if (params.assemDRes) {
        MOCHI_ASSERT(GetNumRows(dRes) > 0);
        outProblem.actorMatrices.emplace_back(dofOffset, &dRes);

        NodePositionsView<real> nodePositions;
        if (!useReduced &&
            ecs::HasAll<CSimplicialMesh, CDisplacementSlice<real, TimeStep::StageStart>>(
                reg, actor)) {
          auto const& simplicial = ecs::Get<CSimplicialMesh const>(reg, actor);
          // Stage-start positions stay fixed during the stage solve.
          auto const& stageStartDispl =
              ecs::Get<CDisplacementSlice<real, TimeStep::StageStart> const>(reg, actor);
          nodePositions = {
              .reference = Flatten(simplicial.mesh->GetNodeCoordinates()),
              .displacement = stageStartDispl.value.GetConstSpan()};
        }
        MOCHI_ASSERT_VERBOSE(
            (useReduced || !nodePositions.reference.empty() ||
             !ecs::HasAny<TagSoftActor, TagShellActor>(reg, actor)),
            "Full-order soft and shell actors must have node positions.");
        outProblem.actorPreconditioners.push_back(
            {.offset = dofOffset,
             .preconditioner = actorSnle->GetActivePreconditioner(),
             .type = GetActorPreconditionerType(reg, island, actor),
             .nodePositions = nodePositions});
      }
    }
  };

  // Helper: Adds to interactionResiduals and/or interactionMatrices
  auto addInteractionSnleToProblem = [&](InteractionSnle* interSnle) {
    if (interSnle->useInSolver) {
      outProblem.trustMargin = Min(outProblem.trustMargin, interSnle->trustMargin);
      if (params.assemObj) {
        outProblem.objective += interSnle->objective;
        outProblem.nonPotentialEnergy += interSnle->nonPotentialEnergy;
        if (interSnle->hasNonPotentialResidual) {
          MOCHI_ASSERT_VERBOSE(
              interSnle->nonPotentialResidual.Rows() == outProblem.GetDofsSize(),
              "An interaction's non-potential residual must span the problem's DoFs.");
          outProblem.nonPotentialResiduals.emplace_back(0, &interSnle->nonPotentialResidual);
        }
      }
      if (params.assemRes && !isDerivedStateTarget) {
        for (auto& [rowOffset, residual] : interSnle->residuals) {
          MOCHI_ASSERT(isInputTarget || !residual.empty(), "Residual must not be empty.");
          outProblem.interactionResiduals.emplace_back(rowOffset, &residual);
        }
      }
      if (params.assemDRes) {
        for (auto& [rowOffset, colOffset, matrix, symmetricPair] : interSnle->dresiduals) {
          MOCHI_ASSERT(GetNumValues(matrix) > 0, "DResidual must not be empty.");
          outProblem.interactionMatrices.emplace_back(rowOffset, colOffset, &matrix, symmetricPair);
        }
      }
    }
  };

  // Clear previous per-actor data
  if (params.assemObj) {
    outProblem.objective = 0.0;
    outProblem.nonPotentialEnergy = 0.0;
    outProblem.nonPotentialResiduals.clear();
  }
  if (params.assemRes) {
    outProblem.actorResiduals.clear();
    outProblem.interactionResiduals.clear();
    outProblem.actorConvergenceWeights.clear();
  }
  if (params.assemDRes) {
    outProblem.actorMatrices.clear();
    outProblem.interactionMatrices.clear();
    outProblem.actorPreconditioners.clear();
  }

  ForEachIslandSnle(reg, island, actors, [&]<typename Snle>(entt::entity e, Snle* snle) {
    if (!snle) {
      return;
    }

    if constexpr (!std::is_same_v<Snle, CActorSnle>) {
      addInteractionSnleToProblem(snle);
    } else if (snle->useInSolver) {
      // Determine the dof offset for this actor based on the grad target.
      int dofOffset{};
      switch (params.gradTarget) {
        case GradTarget::Current:
        case GradTarget::Previous:
          dofOffset = ecs::Get<CDofOffset const>(reg, e).dofsOffset;
          break;
        case GradTarget::PreviousDelta:
          dofOffset = derivedStateOffset;
          derivedStateOffset +=
              (snle->UseReduced() ? snle->reducedResidual : snle->fullResidual).Rows();
          break;
        case GradTarget::CurrentInput:
        case GradTarget::PreviousInput:
          dofOffset = ecs::Get<CDiffInputOffset const>(reg, e).dofsOffset;
          break;
        default:
          MOCHI_ASSERT_VERBOSE(false, "Unexpected grad target");
          break;
      }
      addActorSnleToProblem(dofOffset, snle, e);
    }

    // The terms that compute a trust margin lower it from +inf in the next assembly. Reset it in
    // every SNLE, including those not used in the solver: articulated link bodies relay theirs to
    // their compound.
    snle->trustMargin = kInf;
  });
}

// Ordered sequence of systems to assemble a single soft actor (includes soft ROM)
static void
AssembleSoftActorPipeline(AssemblyParams const& params, entt::registry& reg, entt::entity e) {
  auto* semComp = ecs::TryGet<CActorAsyncContactSemaphore>(reg, e);
  bool useContact = ecs::Has<TagUseContact>(reg, e);

  ecs::InvokeOnEntity(soft::AssembleBody, reg, e, std::cref(params));
  ecs::TryInvokeOnEntity(rom::AssembleAndProjectBody, reg, e, std::cref(params));

  if (semComp && useContact) {
    // Wait for async contact to complete before we continue
    semComp->asyncContactUpToDate->Wait();
  }

  ecs::TryInvokeOnEntity(soft::AssembleAsyncContact, reg, e, std::cref(params));
  ecs::TryInvokeOnEntity(rom::AssembleFullToReduced, reg, e, std::cref(params));
  ecs::TryInvokeOnEntity(rom::AssembleAndProjectAsyncContact, reg, e, std::cref(params));
}

static void
AssembleShellActorPipeline(AssemblyParams const& params, entt::registry& reg, entt::entity e) {
  auto* semComp = ecs::TryGet<CActorAsyncContactSemaphore>(reg, e);
  bool useContact = ecs::Has<TagUseContact>(reg, e);

  ecs::InvokeOnEntity(shell::AssembleBody, reg, e, std::cref(params));

  if (semComp && useContact) {
    // Wait for async contact to complete before we continue
    semComp->asyncContactUpToDate->Wait();
  }

  ecs::TryInvokeOnEntity(
      deformable::AssembleAsyncContact<TagShellActor, CFemSurfaceDiscretization>,
      reg,
      e,
      std::cref(params));
}

static void
AssembleRodActorPipeline(AssemblyParams const& params, entt::registry& reg, entt::entity e) {
  auto* semComp = ecs::TryGet<CActorAsyncContactSemaphore>(reg, e);
  bool const useContact = ecs::Has<TagUseContact>(reg, e);

  ecs::InvokeOnEntity(rod::AssembleBody, reg, e, std::cref(params));

  if (semComp && useContact) {
    // Wait for async contact to complete before we continue
    semComp->asyncContactUpToDate->Wait();
  }

  // Centerline async contact. Contact-skin async contact is assembled through CSkinnedContactSnle
  // to avoid merging contact sparsity into the rod's incompatible pentadiagonal body matrix.
  ecs::TryInvokeOnEntity(
      deformable::AssembleAsyncContact<TagRodActor, CFemSegmentDiscretization>,
      reg,
      e,
      std::cref(params));
}

// Returns the block size of the contact matrices of an island: 3 if every actor matrix splits into
// 3x3 blocks, 4 if every actor matrix splits into 4x4 blocks and one is block sparse with them (a
// rod's), or else 1. All the DoF offsets of the island are then multiples of the block size, so
// the contact matrices add to the actor matrices block by block.
// TODO: Revisit this rule, e.g. actors outside the solver (articulated links) still constrain the
// block size, and only 4x4 blocks require a block-sparse actor matrix.
[[nodiscard]] static int GetContactBlockSize(
    entt::registry const& reg,
    Span<entt::entity const> actors) {
  static_assert(
      std::variant_size_v<decltype(CActorSnle::fullDResidual)> == 4,
      "Please update the logic below if the actor matrix types change");

  // Dense and sparse matrices split into blocks of any size that divides their number of DoFs, and
  // block-sparse matrices only into their own blocks.
  bool allSplitInto3 = true;
  bool allSplitInto4 = true;
  bool anyBlockSparse4 = false;
  for (auto e : actors) {
    auto const* actorSnle = ecs::TryGet<CActorSnle const>(reg, e);
    if (!actorSnle) {
      continue;
    }

    auto const& dRes =
        actorSnle->UseReduced() ? actorSnle->reducedDResidual : actorSnle->fullDResidual;
    bool const isBlockSparse3 = std::holds_alternative<BlockSparseMatrix<real, 3>>(dRes);
    bool const isBlockSparse4 = std::holds_alternative<BlockSparseMatrix<real, 4>>(dRes);
    int const numDofs = ecs::Get<CActorDofInfo const>(reg, e).dofsSize;
    allSplitInto3 &= !isBlockSparse4 && numDofs % 3 == 0;
    allSplitInto4 &= !isBlockSparse3 && numDofs % 4 == 0;
    anyBlockSparse4 |= isBlockSparse4;
    if (!allSplitInto3 && !allSplitInto4) {
      return 1;
    }
  }

  if (allSplitInto3) {
    return 3;
  }
  return allSplitInto4 && anyBlockSparse4 ? 4 : 1;
}

/*
 * Pipeline to assemble the objective, residual and/or residual derivative. Note:
 * - The solution vector of the non-linear problem and the position components of the state (aka
 *   position state) of all actors must have been updated and be in sync before the pipeline is
 *   executed.
 * - The velocity components of the state (aka velocity state) and other quantities that are a
 *   function of the state (aka derived state) do NOT need to be in sync with the solution and
 *   the position state. But if they are not in sync and are required for the assembly, they MUST
 *   be updated in UpdateDerivedStateBeforeAssembly, which is executed during this pipeline.
 */
void mochi::solver::AssembleIslandPipeline(
    entt::registry& reg,
    entt::entity island,
    AssemblyParams const& params,
    SnleProblem<real>& problem) {
  MOCHI_PROFILE_SCOPE();
  MOCHI_PROFILE_DESCRIPTION_F(
      "assemObj: %d\nassemRes: %d\nassemDres: %d",
      static_cast<int>(params.assemObj),
      static_cast<int>(params.assemRes),
      static_cast<int>(params.assemDRes));

  auto* stats = ecs::TryGet<CIslandStats>(reg, island);
  double const contactSecAtStart = stats ? stats->contactSec : 0.0;
  TimePoint const assemblyStart = stats ? Timer::Now() : TimePoint{};

  auto const& descendants = ecs::Get<CIslandDescendants const>(reg, island);

#if MOCHI_ASSERT_VERBOSE_ENABLED
  // The previous assembly's gather reset them (see GatherSnleDataFromActors).
  ForEachIslandSnle(reg, island, descendants.actors, [](entt::entity, BaseSnle* snle) {
    MOCHI_ASSERT_VERBOSE(
        !snle || snle->trustMargin == kInf,
        "SNLE trust margins must be +inf when an island assembly starts.");
  });
#endif // MOCHI_ASSERT_VERBOSE_ENABLED

  // Used to wait for async tasks
  TaskSemaphore masterSemaphore, softCompletionSem;

  // Used to signal start of the rest of the assembly
  TaskSemaphore startOtherAssemblySemaphore;
  bool hasSolutionChanged = problem.HasSolutionChangedSinceLastAssembly();
  if (hasSolutionChanged) {
    for (auto e : descendants.actors) {
      if (ecs::Has<TagUseContact>(reg, e)) {
        if (auto* comp = ecs::TryGet<CActorAsyncContactSemaphore>(reg, e)) {
          MOCHI_ASSERT(
              comp->asyncContactUpToDate->IsDone(),
              "Should be incremented and decremented exactly once per assembly");
          comp->asyncContactUpToDate->Add(1);
        }
      }
    }

    // Update derived state and perform collision detection.
    Schedule(startOtherAssemblySemaphore, "UpdateDerivedStateBeforeAssembly", [&]() {
      UpdateDerivedStateBeforeAssembly(reg, island, params.gradTarget, descendants);
    });
  }

  // Start async tasks that can begin before contact. If they need contact data to complete
  // their work, then they can wait for their CActorAsyncContactSemaphore and resume when it
  // is ready.

  for (auto e : descendants.softActors) {
    Schedule(softCompletionSem, "AssembleSoftActorPipeline", [&, e]() {
      AssembleSoftActorPipeline(params, reg, e);
    });
  }

  for (auto e : descendants.shellActors) {
    Schedule(masterSemaphore, "AssembleShellActorPipeline", [&, e]() {
      AssembleShellActorPipeline(params, reg, e);
    });
  }

  for (auto e : descendants.rodActors) {
    Schedule(masterSemaphore, "AssembleRodActorPipeline", [&, e]() {
      AssembleRodActorPipeline(params, reg, e);
    });
  }

  // Only the contact dresiduals depend on the block size.
  int const contactBlockSize = params.assemDRes ? GetContactBlockSize(reg, descendants.actors) : 1;
  MOCHI_ASSERT_VERBOSE(
      std::ranges::all_of(
          descendants.actors,
          [&](entt::entity e) {
            auto const* actorSnle = ecs::TryGet<CActorSnle const>(reg, e);
            return !actorSnle || !actorSnle->useInSolver ||
                ecs::Get<CDofOffset const>(reg, e).dofsOffset % contactBlockSize == 0;
          }),
      "The DoF offsets of the actors in the solver must be multiples of the contact block size.");

  // Start async tasks that require contact or Jacobian data.
  startOtherAssemblySemaphore.Wait();

  // Assemble sync contact within the island. Contact is first-order; assemble only if needed.
  TaskSemaphore contactSemaphore;
  if (IsAssemblyNeeded(StateDependency::FirstOrder, true /*inputDependency*/, params.gradTarget)) {
    ecs::TryScheduleInvokeOnEntity<ecs::policy::AllowFullRegistryAccess>(
        contactSemaphore,
        "AssembleIslandSyncContact",
        &AssembleIslandSyncContact,
        reg,
        island,
        std::cref(params),
        contactBlockSize);
  }

  // Schedule constraint assembly for each compound with constraints (including articulated
  // compounds). Constraints are first-order and rely on input; assemble only if needed.
  TaskSemaphore constraintSemaphore;
  if (IsAssemblyNeeded(StateDependency::FirstOrder, true /*inputDependency*/, params.gradTarget)) {
    ecs::ScheduleInvokeForEach<ecs::policy::AllowFullRegistryAccess>(
        constraintSemaphore,
        "compound::AssembleConstraints",
        compound::AssembleConstraints,
        reg,
        descendants.compoundActors,
        std::cref(params));
  }

  std::array<Span<entt::entity const>, 4> skinnedActors = {
      descendants.compoundActors,
      descendants.softActors,
      descendants.shellActors,
      descendants.rodActors};
  for (auto actors : skinnedActors) {
    ecs::ScheduleInvokeForEach<ecs::policy::AllowFullRegistryAccess>(
        contactSemaphore,
        "AssembleAsyncSkinnedContact",
        AssembleAsyncSkinnedContact,
        reg,
        actors,
        std::cref(params),
        contactBlockSize);
  }

  // rigid::EntityAssemble is called for both (normal) rigid bodies and for articulated rigid
  // bodies.
  if (IsAssemblyNeeded(StateDependency::SecondOrder, true /*inputDependency*/, params.gradTarget)) {
    ecs::InvokeForEach(rigid::EntityAssemble, reg, descendants.rigidActors, std::cref(params));
  }

  // Wait for constraint assembly to finish (but don't wait for anything else). Then, for each
  // articulated compound, schedule its assembly, which reads the full DoF values assembled from its
  // rigid bodies and constraints (already assembled by this point), the assembly of the posed
  // energy terms of its nested soft actors, and a task that adds their articulated blocks and
  // projects its full residual, including its link-space residuals. That task waits only for the
  // tasks of its own compound (and for contact). The tasks are scheduled in this order because they
  // run immediately without worker threads.
  constraintSemaphore.Wait();
  [[maybe_unused]] int numNestedSoftActors = 0;
  for (auto e : descendants.compoundActors) {
    // Zero-DoF articulated actors have no SNLE and cannot have nested soft actors.
    if (!ecs::HasAll<TagArticulatedActor, CActorSnle>(reg, e)) {
      continue;
    }

    // Signals the assembly of the articulated actor and its nested soft actors, which
    // AddArticulatedDResidual and ProjectFullResidual then complete.
    TaskSemaphore assembledSem;
    Schedule(assembledSem, "articulated::compound::EntityAssemble", [&, e]() {
      ecs::InvokeOnEntity<ecs::policy::AllowReadWriteSameComponent>(
          articulated::compound::EntityAssemble, reg, e, std::cref(params));
    });

    // Adding the posed energy terms to a nested soft actor's dresidual may wait for soft assembly.
    // Each nested soft actor gets its own task: in a shared task, a wait could stall later actors.
    if (auto const* blendedComposition = ecs::TryGet<CBlendedComposition const>(reg, e)) {
      numNestedSoftActors += isize(blendedComposition->soft);
      for (entt::entity const soft : blendedComposition->soft) {
        ecs::TryScheduleInvokeOnEntity(
            assembledSem,
            "skinned::EntityAssembleBody",
            skinned::EntityAssembleBody,
            reg,
            soft,
            std::cref(params),
            std::cref(softCompletionSem));
      }
    }

    Schedule(
        masterSemaphore,
        "FinishArticulatedActorAssembly",
        [&, e, assembledSem = std::move(assembledSem)]() {
          assembledSem.Wait();
          contactSemaphore.Wait();

          ecs::TryInvokeOnEntity(skinned::AddArticulatedDResidual, reg, e, std::cref(params));
          ecs::TryInvokeOnEntity<ecs::policy::AllowFullRegistryAccess>(
              articulated::compound::ProjectFullResidual, reg, e, std::cref(params));
        });
  }
  MOCHI_ASSERT_VERBOSE(
      numNestedSoftActors == isize(descendants.nestedSoftActors),
      "Every nested soft actor must be listed in the CBlendedComposition of its articulation.");

  // Wait for all of the above tasks
  masterSemaphore.Wait();
  softCompletionSem.Wait();
  contactSemaphore.Wait();

  // Update convergence weights. Must run after per-actor assembly (dependencies updated) and
  // before GatherSnleDataFromActors (weights consumed).
  ecs::InvokeForEach(&UpdateActorConvergenceWeights, reg, descendants.actors, std::cref(reg));

  // Collect SNLE data from the individual actors. This also resets their trust margins for the
  // next assembly, so every assembly must end here.
  GatherSnleDataFromActors(problem, params, reg, island, descendants.actors);

  // Apply Dirichlet Boundary Conditions
  ApplyBoundaryConditionsToProblem(reg, descendants.actors, params, problem);

  // The completion waits above order the contact task's writes before this read.
  // Overlapping body assembly is assigned to Contact to keep the buckets exclusive.
  if (stats) {
    stats->assemblySec +=
        ToSeconds(Timer::Now() - assemblyStart) - (stats->contactSec - contactSecAtStart);
  }
}

void mochi::solver::SetTimeIntegratorState(
    entt::registry& reg,
    Span<entt::entity const> actors,
    TimeIntegratorParams const& params,
    int iStage) {
  MOCHI_PROFILE_SCOPE();
  auto dt = static_cast<real>(reg.ctx<CSceneTime const>().DeltaTime());
  for (auto e : actors) {
    if (auto* intState = ecs::TryGet<CTimeIntegratorState>(reg, e)) {
      intState->Set(params, iStage, dt);
    }
  }
}

void mochi::solver::PreFirstStageLocalPipeline(
    entt::registry& reg,
    CIslandDescendants const& descendants) {
  MOCHI_PROFILE_SCOPE();
  // Invalidate convergence weights for configuration-dependent actors. Invalid weights are
  // recomputed during the assembly, where all dependencies are up-to-date.
  for (auto e : descendants.actors) {
    InvalidateConfigDependentActorConvergenceWeights(reg, e);
  }

  // Order requirements: None
  ecs::InvokeForEach(&soft::EntityPreFirstStage, reg, descendants.softActors);
  ecs::InvokeForEach(&shell::EntityPreFirstStage, reg, descendants.shellActors);
  ecs::InvokeForEach(&rod::EntityPreFirstStage, reg, descendants.rodActors);
  ecs::InvokeForEach(&rigid::EntityPreFirstStage, reg, descendants.rigidActors);
  ecs::InvokeForEach(&articulated::compound::EntityPreFirstStage, reg, descendants.compoundActors);
  ecs::InvokeForEach(
      &articulated::rigid::EntityPreFirstStage, reg, descendants.articulatedLinkActors);
  ecs::InvokeForEach(&rom::EntityPreFirstStage, reg, descendants.softActors);
  ecs::InvokeForEach(&skinned::EntityPreFirstStage, reg, descendants.nestedSoftActors);
}

void mochi::solver::PreStageLocalPipeline(
    entt::registry& reg,
    entt::entity island,
    CIslandDescendants const& descendants,
    SnleProblem<real>& problem) {
  MOCHI_PROFILE_SCOPE();
  // Order requirements:
  // - 'rom' must be called after 'soft'. This was required for GMMs. Still required?
  // - 'skinned' must be called after 'soft' and 'articulated::compound'.
  // - 'blended' must be called after 'skinned'.
  ecs::InvokeForEach(&rigid::EntityPreStage, reg, descendants.rigidActors);
  ecs::InvokeForEach(&soft::EntityPreStage, reg, descendants.softActors);
  ecs::InvokeForEach(&shell::EntityPreStage, reg, descendants.shellActors);
  ecs::InvokeForEach(&rod::EntityPreStage, reg, descendants.rodActors);
  rom::PreStagePipeline(reg, descendants.softActors);
  if (!descendants.compoundActors.empty()) {
    articulated::compound::PreStagePipeline(
        reg, descendants.compoundActors, descendants.articulatedLinkActors);
  }
  skinned::PreStagePipeline(reg, descendants.nestedSoftActors);
  blended::PreStagePipeline(reg, descendants.blendedActors);

  // Once actors have computed their states, copy them to the solution vector.
  GetSolutions(problem.solution, reg, descendants.actors, /*baseOffset*/ 0);

  bool const explicitNormals = reg.ctx<CSimulationParams const>().experimentalEval.explicitNormals;
  if (explicitNormals) {
    // Run collision detection pipeline with stage-start configuration.
    // This populates CActiveCollisions<*, TimeStep::StageStart> for all actors.
    profiler::ScopedIslandTimer const timer(reg, island, &CIslandStats::contactSec);
    CollisionDetectionPipeline<TimeStep::StageStart>(reg, descendants);
  } else {
    // Update colliding samples and mapped colliders at stage start.
    UpdateStageStartDataPipeline(reg, descendants);
  }
}

/*
 * Pipeline executed after each time integration stage. Each actor is responsible for:
 * - Updating its position and velocity state at the end of the time integration stage.
 * - If position and/or velocity are differential variables, push them to the vector containing the
 *   differential variables at the end of each time integration stage.
 */
void mochi::solver::PostStageLocalPipeline(
    entt::registry& reg,
    CIslandDescendants const& descendants) {
  MOCHI_PROFILE_SCOPE();
  ecs::InvokeForEach(&soft::EntityPostStage, reg, descendants.softActors);
  ecs::InvokeForEach(&shell::EntityPostStage, reg, descendants.shellActors);
  ecs::InvokeForEach(&rod::EntityPostStage, reg, descendants.rodActors);
  ecs::InvokeForEach(&rigid::EntityPostStage, reg, descendants.rigidActors);
  if (!descendants.compoundActors.empty()) {
    articulated::compound::PostStagePipeline(
        reg, descendants.compoundActors, descendants.articulatedLinkActors);
  }
  rom::PostStagePipeline(reg, descendants.softActors);

  // Must be called after articulated::compound::PostStagePipeline.
  ecs::InvokeForEach(&skinned::EntityPostStage, reg, descendants.nestedSoftActors);
}

/*
 * Pipeline executed after the last time integration stage of the time step. Each actor is
 * responsible for computing its position and velocity state at the end of the time step.
 */
static void PostLastStageLocalPipeline(
    entt::registry& reg,
    entt::entity island,
    CIslandDescendants const& descendants) {
  MOCHI_PROFILE_SCOPE();

  // Order requirements:
  // - 'solver::ResolveAllNodeSkinningAndBlendingPipeline' must be called after 'soft', 'rom' and
  //   'articulated::compound', whose step-end state it skins. Nested soft ROMs get their step-end
  //   displacements from 'rom::EntityPostLastStage'.
  // - 'soft::UpdateRigidTransformEval' must be called after the actors' PostLastStage systems.
  // - Recording pipelines must be called after 'soft::UpdateRigidTransformEval'.
  ecs::InvokeForEach(&soft::EntityPostLastStage, reg, descendants.softActors);
  ecs::InvokeForEach(&shell::EntityPostLastStage, reg, descendants.shellActors);
  ecs::InvokeForEach(&rod::EntityPostLastStage, reg, descendants.rodActors);
  ecs::InvokeForEach(&rigid::EntityPostLastStage, reg, descendants.rigidActors);
  if (!descendants.compoundActors.empty()) {
    articulated::compound::PostLastStagePipeline(
        reg, descendants.compoundActors, descendants.articulatedLinkActors);
  }
  ecs::InvokeForEach(&rom::EntityPostLastStage, reg, descendants.softActors);
  skinned::PostLastStagePipeline(reg, descendants.nestedSoftActors);
  solver::ResolveAllNodeSkinningAndBlendingPipeline(reg, descendants);

  // Update the rigid transform at the specified eval point.
  // Used for soft actors (both FOMs and ROMs).
  ecs::InvokeForEach(&soft::UpdateRigidTransformEval, reg, descendants.softActors);

  // Friction anchors advance once per step, from the contact results of the last stage, which is
  // the end of the step (EndsAtLastStage). The stages before it only evaluate forces at
  // intermediate configurations, which are not states of the trajectory. The PostLastStage systems
  // above do not use the contact results, which FarSdfCollisionDetection overwrites.
  // TODO: Support integrators whose step does not end at their last stage (DIRK23,
  // SymplecticDIRK12/22), with which all contacts use velocity-regularized friction. Their step
  // ends at the bTilde combination of the stages, so the anchors would need a collision detection
  // pass at the step-end state here (after updating the state it depends on), followed by
  // FillFrictionAnchorOffsets, before advancing them.
  if (AllowsElastoPlasticFriction(reg.ctx<CSimulationParams const>())) {
    ParallelForEach("UpdateFrictionAnchors", descendants.actors, 1, [&](entt::entity e) {
      ecs::TryInvokeOnEntity(&AdvanceFrictionAnchorOffsets, reg, e);
      ecs::TryInvokeOnEntity(&UpdateFrictionAnchors, reg, e);
    });
  }

  // Final collision detection with far SDF evaluation. It reuses the contact samples and bounds of
  // the last stage: rigid actors sample at their step-end transform, while deformable actors keep
  // their last-stage samples.
  ecs::InvokeForEach<ecs::policy::AllowFullRegistryAccess>(
      &FarSdfCollisionDetection, reg, descendants.actors);
  {
    profiler::ScopedIslandTimer const timer(reg, island, &CIslandStats::queriesSec);
    UpdateIslandContactQueries(reg, descendants, /*farSdfActors*/ true);
  }

  // Optionally record state and queries
  if (reg.try_ctx<TagSceneRecordingEnabled>()) {
    auto const& params = reg.ctx<CRecordingParams const>();
    if (params.recordTargetState) {
      ecs::InvokeForEach<ecs::policy::AllowFullRegistryAccess>(
          articulated::compound::RecordTargetState, reg, descendants.compoundActors);
    }
    if (params.recordDynamicActorState) {
      ecs::InvokeForEach(rigid::RecordState, reg, descendants.rigidActors);
      deformable::RecordingPipeline(reg, descendants.actors);
      rom::RecordingPipeline(reg, descendants.actors);
      ecs::InvokeForEach(articulated::compound::RecordState, reg, descendants.compoundActors);
    }
    if (params.recordContactPoints) {
      ecs::InvokeForEach(RecordQueryContactPoints, reg, descendants.actors);
    }
    if (params.recordNodeContactForces) {
      ecs::InvokeForEach(RecordQueryNodeContactForces, reg, descendants.actors);
    }
    if (params.recordSdfDistances) {
      ecs::InvokeForEach(RecordQuerySdfDistances, reg, descendants.actors);
    }
  }
}

// NOTE: Multi-step integrators require using a different integrator if there are not enough
// previous steps available (cold start), e.g. BDF2 requires using backward Euler in the first step.
// The number of previous steps available is determined by the minimum across all actors in the
// island.
TimeIntegratorParams const& mochi::solver::GetIslandTimeIntegratorParams(
    entt::registry const& reg,
    CIslandDescendants const& descendants,
    IntegrationMethod const& targetMethod) {
  auto getNumPrevStepsAvailable = [&]() {
    int numPrevSteps = std::numeric_limits<int>::max();
    for (auto const& actor : descendants.actors) {
      int numPrevStepsActor = -1;

      // WARNING: Order of branches matters.
      if (ecs::Has<TagStaticActor>(reg, actor)) {
        // Static actors do not participate in time integration and therefore don't limit the number
        // of previous steps available.
        numPrevStepsActor = kMaxIntegrationSteps;
      } else if (ecs::Has<TagRigidActor>(reg, actor)) {
        numPrevStepsActor = isize(ecs::Get<CIntegrationRigidVels const>(reg, actor).prevSteps);
      } else if (ecs::HasAny<TagSoftActor, TagShellActor>(reg, actor)) {
        numPrevStepsActor =
            isize(ecs::Get<CIntegrationDisplacementSlices const>(reg, actor).prevSteps);
      } else if (ecs::Has<TagRodActor>(reg, actor)) {
        numPrevStepsActor = isize(ecs::Get<CIntegrationRodPoses const>(reg, actor).prevSteps);
      } else if (ecs::Has<TagArticulatedActor>(reg, actor)) {
        numPrevStepsActor =
            isize(ecs::Get<CIntegrationArticulatedReducedPose const>(reg, actor).prevSteps);
      } else {
        MOCHI_ASSERT_VERBOSE(ecs::Has<TagCompoundActor>(reg, actor), "Unexpected actor type.");
        // Compound actors that are not articulated actors do not participate in time integration
        // and therefore don't limit the number of previous steps available.
        numPrevStepsActor = kMaxIntegrationSteps;
      }

#if MOCHI_ASSERT_VERBOSE_ENABLED
      // Consistency checks.
      if (auto const* intRigidStates = ecs::TryGet<CIntegrationRigidStates const>(reg, actor)) {
        MOCHI_ASSERT_VERBOSE(numPrevStepsActor == isize(intRigidStates->prevSteps));
      }
      if (auto const* intVels =
              ecs::TryGet<CIntegrationVelocitySlices<DisplacementLayer::Default> const>(
                  reg, actor)) {
        MOCHI_ASSERT_VERBOSE(numPrevStepsActor == isize(intVels->prevSteps));
      }
      if (auto const* intSkinnedVels =
              ecs::TryGet<CIntegrationVelocitySlices<DisplacementLayer::Skinned> const>(
                  reg, actor)) {
        MOCHI_ASSERT_VERBOSE(numPrevStepsActor == isize(intSkinnedVels->prevSteps));
      }
      if (auto const* intJointVels =
              ecs::TryGet<CIntegrationArticulatedJointVels const>(reg, actor)) {
        MOCHI_ASSERT_VERBOSE(numPrevStepsActor == isize(intJointVels->prevSteps));
      }
      if (auto const* intRodPoses = ecs::TryGet<CIntegrationRodPoses const>(reg, actor)) {
        MOCHI_ASSERT_VERBOSE(numPrevStepsActor == isize(intRodPoses->prevSteps));
      }
#endif // MOCHI_ASSERT_VERBOSE_ENABLED

      numPrevSteps = Min(numPrevSteps, numPrevStepsActor);
    }

    MOCHI_ASSERT_VERBOSE(numPrevSteps >= 0 && numPrevSteps <= kMaxIntegrationSteps);
    // A normal step has already shifted Current into Previous but has not added it to prevSteps.
    // A zero-step assembly reconstructs Previous from the existing history, so it is already
    // included in prevSteps.
    return numPrevSteps + (reg.try_ctx<TagAssemblyPreserveHistory>() ? 0 : 1);
  };

  IntegrationMethod method = targetMethod;
  if (!IsFinite(reg.ctx<CSceneTime const>().DeltaTime())) {
    // A quasistatic step (infinite time step) is one solve for the static equilibrium at the step
    // end, i.e., backward Euler. Other methods would start from extrapolated history, solve several
    // stages, or combine them into a step end other than the equilibrium.
    method = IntegrationMethod::BackwardEuler;
  } else if (targetMethod == IntegrationMethod::BDF2) {
    method = (getNumPrevStepsAvailable() >= 2) ? IntegrationMethod::BDF2
                                               : IntegrationMethod::BackwardEuler;
  } else if (targetMethod == IntegrationMethod::BDF3) {
    int const numPrevSteps = getNumPrevStepsAvailable();
    method = (numPrevSteps >= 3) ? IntegrationMethod::BDF3
        : (numPrevSteps >= 2)    ? IntegrationMethod::BDF2
                                 : IntegrationMethod::BackwardEuler;
  } else {
    MOCHI_ASSERT_VERBOSE(GetNumSteps(targetMethod) == 1);
  }
  static_assert(
      static_cast<int>(IntegrationMethod::Count) == 8,
      "Please update the if statement above if IntegrationMethod enumerator changes");

  // Without inertia, an actor's stage solves give static equilibria, so a step end extrapolated
  // from the stages misses the one at the step end.
  IntegrationMethod const replacement = GetMethodEndingAtLastStage(method);
  if (replacement != method) {
    // A skinned parent's posed inertia also tags its nested soft actors.
    auto const it = std::ranges::find_if(descendants.softActors, [&reg](entt::entity actor) {
      return !ecs::Has<TagUseInertia>(reg, actor);
    });
    if (it != descendants.softActors.end()) {
      MOCHI_LOG_WARNING_ONCE(
          "Actor '%s' has no inertia, so its island uses %s instead of %s, whose step end "
          "extrapolates the stages and needs inertia. Enable the actor's inertia, or set "
          "SolverParams::integrationMethod to %s, to avoid this.",
          ecs::Get<CActorInfo const>(reg, *it).name.c_str(),
          SReflect::EnumToString(replacement),
          SReflect::EnumToString(method),
          SReflect::EnumToString(replacement));
      method = replacement;
    }
  }
  return GetTimeIntegratorParams(method);
}

// Builds the island's SnleProblem, gathers the initial solution from the actors, and applies
// Dirichlet boundary conditions. The assembly callback is always set. When @p withSolve is true,
// the solve-time callbacks (onPostNewSolution, onPostNewIncrement) are also added.
static SnleProblem<real> InitIslandProblem(
    entt::registry& reg,
    entt::entity island,
    CIslandDescendants const& descendants,
    bool withSolve) {
  CIslandDofInfo const& islandDofInfo = ecs::Get<CIslandDofInfo>(reg, island);
  int const solutionSize = islandDofInfo.poseSize;
  int const numDofs = islandDofInfo.dofsSize;

  // SNLE Callback Functions. Always assemble; add solve-time callbacks only when solving.
  // -----------------------------------------------------------------------
  SnleProblemFunctions<real> functions;
  functions.assemble = [&reg, island](SnleProblem<real>& problem, AssemblyParams const& params) {
    solver::AssembleIslandPipeline(reg, island, params, problem);
  };
  if (withSolve) {
    functions.onPostNewSolution = [&reg, island](auto& problem) {
      solver::PostNewSolutionLocalPipeline(reg, island, problem.solution);
    };
    functions.onPostNewIncrement = [&reg, island](auto& problem) {
      ApplyBoundaryConditionsToIncrement(
          reg, ecs::Get<CIslandDescendants const>(reg, island).actors, problem.increment);
      solver::PostNewIncrementLocalPipeline(reg, island, problem.increment, problem.solution);
    };
  }

  // SNLE Problem
  // -----------------------------------------------------------------------
  SnleProblem<real> problem(numDofs, solutionSize, std::move(functions));

  // Gather initial solution
  GetSolutions(problem.solution, reg, descendants.actors, 0);

  // Apply boundary conditions (if any) to solution and actors
  // TODO: Make moving Dirichlet targets exact when an integrator's step end is not its last stage.
  if (ApplyBoundaryConditionsToSolution(reg, descendants.actors, problem.solution)) {
    SetSolutions(reg, descendants, problem.solution);
    solver::PostNewSolutionLocalPipeline(reg, island, problem.solution);
  }
  return problem;
}

SnleProblem<real> mochi::solver::InitIslandAssembly(
    entt::registry& reg,
    entt::entity island,
    CIslandDescendants const& descendants,
    bool syncCurrentState) {
  MOCHI_PROFILE_SCOPE();
  MOCHI_ASSERT(isize(descendants.actors) > 0, "Empty islands should have been pruned");

  SnleProblem<real> problem = InitIslandProblem(reg, island, descendants, /*withSolve*/ false);

  // Multi-stage assembly is not supported
  auto const& simParams = reg.ctx<CSimulationParams const>();
  TimeIntegratorParams const& integrationParams =
      GetIslandTimeIntegratorParams(reg, descendants, simParams.integrationMethod);
  MOCHI_ASSERT(integrationParams.numStages == 1, "Only one stage is supported for assembly");
  SetTimeIntegratorState(reg, descendants.actors, integrationParams, 0);

  PreFirstStageLocalPipeline(reg, descendants);

  PreStageLocalPipeline(reg, island, descendants, problem);

  if (syncCurrentState) {
    PostNewSolutionLocalPipeline(reg, island, problem.solution);
  }
  return problem;
}

void mochi::solver::AssembleIsland(
    entt::registry& reg,
    entt::entity island,
    CIslandDescendants const& descendants,
    ColumnVectorView<real> outRes,
    MatrixView<real> outDRes) {
  MOCHI_PROFILE_SCOPE();
  SnleProblem<real> problem =
      InitIslandAssembly(reg, island, descendants, /*syncCurrentState*/ false);

  problem.UpdateObjResDRes(
      {.assemObj = false, // Can be set to false if the objective isn't needed
       .assemRes = !outRes.empty(),
       .assemDRes = !outDRes.empty(),
       .psdDRes = false}); // Set to true if you need the SPD projection of the Hessian

  // Output residual
  if (!outRes.empty()) {
    outRes = problem.GetResidual();
  }

  // Output dresidual
  if (!outDRes.empty()) {
    outDRes = ToMatrix(problem.GetDResidual());
  }
}

bool mochi::solver::StepIslandNewtonAsync(
    entt::registry& reg,
    entt::entity island,
    CIslandDescendants const& descendants) {
  MOCHI_PROFILE_SCOPE();
  MOCHI_ASSERT(descendants.actors.size() > 0, "Empty islands should have been pruned");

  auto& islandSolverStats = ecs::Get<CIslandSolverStats>(reg, island);
  islandSolverStats.stages.clear();

  // Reset step-level convergence status. DistributeConvergenceStatus accumulates via
  // stepStatus = Max(stepStatus, stageStatus) across stages, so the initial value must be None.
  for (auto e : descendants.actors) {
    if (auto* convergence = ecs::TryGet<CConvergenceStatus>(reg, e)) {
      convergence->stepStatus = ConvergenceStatus::None;
    }
  }

  // Configure SNLE solver
  // ------------------------------------------------------------------------
  auto const& simParams = reg.ctx<CSimulationParams const>();
  NewtonSolverParams newtonParams;
  GetIslandNewtonParams(reg, island, newtonParams);

  auto& actorPreconditionerPolicy = ecs::Get<CIslandActorPreconditionerPolicy>(reg, island);
  ConfigureIslandActorPreconditionerPolicy(
      actorPreconditionerPolicy, reg, descendants, newtonParams.lParams);

  auto& preconditioner = ecs::Get<CIslandPreconditioner>(reg, island);
  NewtonSolver<real> snleSolver(newtonParams, preconditioner);

  // SNLE Problem
  // -----------------------------------------------------------------------
  SnleProblem<real> problem = InitIslandProblem(reg, island, descendants, /*withSolve*/ true);

  // Perform time integration.
  bool success = true;
  auto const& integrationParams =
      GetIslandTimeIntegratorParams(reg, descendants, simParams.integrationMethod);

  for (int iStage = 0; iStage < integrationParams.numStages; ++iStage) {
    bool const isImplicitStage = (integrationParams.A(iStage, iStage) != 0_r);
    MOCHI_ASSERT(isImplicitStage, "Explicit time integration stages not supported yet.");
    SetTimeIntegratorState(reg, descendants.actors, integrationParams, iStage);

    if (iStage == 0) {
      PreFirstStageLocalPipeline(reg, descendants);
    }

    PreStageLocalPipeline(reg, island, descendants, problem);

    // Stage solve: the non-linear problem is solved. Islands have no knowledge on the physical
    // problem being solved here, they only serve as a brigde between solver and actors.
    NewtonSolverStatus<real> result = snleSolver.Solve(problem);
    if (auto* stats = ecs::TryGet<CIslandStats>(reg, island)) {
      stats->solveSec += result.linearSolveSec;
    }
    success &= (result.convergence == ConvergenceStatus::Converged);
    islandSolverStats.stages.emplace_back(StageSolverStats::FromNewtonSolverStatus(result));

    // Distribute solution to actors. NOTE: This call might be redundant in some cases,
    // actors most probably already implement the CSnleProblemPostNewSolutionCallback,
    // which is called after each line-search iteration
    SetSolutions(reg, descendants, problem.solution);

    // Distribute convergence status to actors. Must be called before PostStageLocalPipeline.
    islandSolverStats.stages.back().convergence =
        DistributeConvergenceStatus(reg, descendants.actors, problem, result);

    PostStageLocalPipeline(reg, descendants);
  }

  {
    profiler::ScopedIslandTimer const timer(reg, island, &CIslandStats::queriesSec);
    UpdateIslandContactQueries(reg, descendants, /*farSdfActors*/ false);
  }
  PostLastStageLocalPipeline(reg, island, descendants);

  UpdateIslandActorPreconditionerPolicyAndCopies(
      actorPreconditionerPolicy, reg, descendants, islandSolverStats);

  island::InvokeTestCallback_AssembledResidual(reg, island, problem.GetResidual());

  return success;
}
