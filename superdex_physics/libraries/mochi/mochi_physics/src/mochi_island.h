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

#include "mochi_attributes.h"
#include "mochi_ecs.h"
#include "mochi_group.h"

#include <mochi_core/linear_algebra/krylov/preconditioner_utils.h>
#include <mochi_core/solvers/newton_solver_status.h>
#include <mochi_core/utils/basic_utils.h>
#include <mochi_core/utils/dynamic_array.h>
#include <mochi_core/utils/graph.h>
#include <mochi_physics/mochi_physics.h>

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <vector>

namespace mochi {

// Forwards
struct CActorDofInfo;

/**************************************************************************
  ECS Component
*/

// Stores the list of actors that are direct members of an island.
// Derives from CGroupMembers to support utilities like ForEachDescendant.
struct CIslandMembers : CGroupMembers {};

// Stores the list of actors that are within the island, including those nested within compounds.
// WARNING: Updated in island::PreStep. May not be up-to-date in between steps.
struct CIslandDescendants : NoCopy {
  // All entities in the island
  std::vector<ecs::Entity> actors;

  // Entities of specific types. The compound, rigid, soft, shell and rod lists partition actors;
  // the others are subsets of them.
  std::vector<ecs::Entity> compoundActors; // TagCompoundActor (includes articulated actors)
  std::vector<ecs::Entity> rigidActors; // TagRigidActor (includes articulated links)
  std::vector<ecs::Entity> articulatedLinkActors; // TagArticulatedLinkActor
  std::vector<ecs::Entity> softActors; // TagSoftActor (includes roms)
  std::vector<ecs::Entity> shellActors; // TagShellActor
  std::vector<ecs::Entity> rodActors; // TagRodActor
  std::vector<ecs::Entity> nestedSoftActors; // TagNestedSoftActor
  std::vector<ecs::Entity> blendedActors; // TagBlendedActor

  void Clear() {
    actors.clear();
    compoundActors.clear();
    rigidActors.clear();
    articulatedLinkActors.clear();
    softActors.clear();
    shellActors.clear();
    rodActors.clear();
    nestedSoftActors.clear();
    blendedActors.clear();
  }
};

// Each entity within an island has CIslandMemberInfo, including those nested within compounds.
struct CIslandMemberInfo : NoCopy {
  ecs::Entity island = {};

  // True if the entity is nested within a compound.
  // False if the entity is directly listed by CIslandMembers.
  bool isNested = false;
};

// Stores the total degrees of freedom simulated by the island. Updated during island::PreStep.
// This information is used for determining the size of full-island vectors and matrices. Step,
// residual and dresidual are of dofsSize, while solution is of poseSize.
struct CIslandDofInfo : NoCopy {
  int dofsSize = 0; // Number of DoFs
  int poseSize = 0; // Size of the pose representation (aka position state)
};

// Struct storing information on the status of the solver during an integration stage.
struct StageSolverStats {
  real resNorm = 0_r; // Residual norm with the current solution
  int numIterDone = 0; // Number of iterations done
  real resNormError = 0_r; // Maximum error in the residual norm across Newton iterations
  int numLSIterDone = 0; // Number of line-search iterations
  ConvergenceStatus convergence = ConvergenceStatus::None; // Worst status among the island actors

  // Linear solver iterations and worst convergence status, excluding retried solves.
  int numLinearIterDone = 0;
  LinearSolverConvergenceStatus worstLinearConvergence = LinearSolverConvergenceStatus::None;

  inline static StageSolverStats FromNewtonSolverStatus(NewtonSolverStatus<real> const& status) {
    return StageSolverStats{
        .resNorm = status.resNorm,
        .numIterDone = status.numIterDone,
        .resNormError = status.resNormError,
        .numLSIterDone = status.totalNumLSIterDone,
        .numLinearIterDone = status.totalNumLinearIterDone,
        .worstLinearConvergence = status.worstLinearConvergence,
    };
  }
};

// Stores information on the statistics of an island solve execution.
struct CIslandSolverStats : NoCopy {
  DynamicArray<StageSolverStats> stages; // Stats per integration stage
};

/*
  Preconditioner of the island. Uses shared_ptr for compatibility with the linear solver.
*/
struct CIslandPreconditioner : public std::shared_ptr<PreconditionerRecyclingManager<real>> {
  void Reset() {
    *this = {std::make_shared<PreconditionerRecyclingManager<real>>()};
  }
};

/**************************************************************************
  ECS Tags
*/

// Identifies an entity as a simulation island.
struct TagIsland {};

// If even one entity has this tag, then all islands will be merged into one, even if the user
// didn't explicitly request it via Scene::ForceSingleIsland. This could be useful work-around in
// some cases, but it will hurt performance.
struct TagForceSingleIsland {};

// Indicates that the members of an island have change, or that their nested descendants have
// changed. Derived data will need to be updated on the next step.
struct TagIslandCompositionChanged {};

// Logical island state. Direct members are sorted within each island, and islands are sorted by
// their first member. Compound composition is completed before capture and must remain unchanged.
struct CapturedIslandsData {
  DynamicArray<ecs::Entity> members;
  DynamicArray<int> numMembers;
  DynamicArray<int> restSteps;
  DynamicArray<double> restTime;
  // Each island's CIslandSleepState::restPose, concatenated.
  DynamicArray<int> restPoseSizes;
  DynamicArray<real> restPoses;
  DynamicArray<bool> awake;
  int globalIsland = -1;

  void Clear() {
    members.clear();
    numMembers.clear();
    restSteps.clear();
    restTime.clear();
    restPoseSizes.clear();
    restPoses.clear();
    awake.clear();
    globalIsland = -1;
  }

  MOCHI_STRUCT_BEGIN(mochi::CapturedIslandsData);
  MOCHI_FIELD(members);
  MOCHI_FIELD(numMembers);
  MOCHI_FIELD(restSteps);
  MOCHI_FIELD(restTime);
  MOCHI_FIELD(restPoseSizes);
  MOCHI_FIELD(restPoses);
  MOCHI_FIELD(awake);
  MOCHI_FIELD(globalIsland);
  MOCHI_STRUCT_END();
};

struct CCapturedIslands : NoCopy {
  std::optional<CapturedIslandsData> snapshot;

  MOCHI_STRUCT_BEGIN(mochi::CCapturedIslands);
  MOCHI_ATTRIBUTE(CaptureStateCtx);
  MOCHI_FIELD(snapshot);
  MOCHI_STRUCT_END();
};

} // namespace mochi

namespace mochi::island {

/**************************************************************************
  Island Modifications
*/

// Create an island with no members.
ecs::Entity CreateEmpty(ecs::Registry& reg);

// Create an island, then call AddActor (see below).
ecs::Entity CreateForActor(ecs::Registry& reg, ecs::Entity actor);

// Add an actor to an island. It must NOT be a member of another island nor group.
void AddActor(ecs::Registry& reg, ecs::Entity island, ecs::Entity actor);

// Call this when a an actor is added to a compound and the compound is already in an island. It
// will add CIslandMemberInfo to the nested child actor and any nested descendants of it.
void AddNestedActor(
    ecs::Registry& reg,
    ecs::Entity island,
    ecs::Entity parentCompound,
    ecs::Entity nestedChild);

// Remove an actor from its current island (if any). Destroy the island if empty.
void RemoveActor(ecs::Registry& reg, ecs::Entity actor);

// Add differentiability components to the island.
void InitDifferentiableIsland(ecs::Registry& reg, ecs::Entity island);

/**************************************************************************
  Island Simulation
*/

// Call this at the beginning of a simulation step to update all islands. When @p updateSleepState
// is true, apply pending wake requests and put islands at rest to sleep. Otherwise (e.g.,
// solve-free assembly), keep the sleep state, including pending wake requests, for the next step.
// WARNING: Must come AFTER updating CConservativeStepBounds and CPotentialColliders for all actors.
void PreStep(ecs::Registry& reg, bool updateSleepState);

// Return whether this island should be stepped in single-threaded mode.
// WARNING: Must come AFTER island::PreStep, which updates CIslandDofInfo and CIslandDescendants.
[[nodiscard]] bool ShouldRunSingleThreaded(
    ecs::Registry const& reg,
    ecs::Entity island,
    CIslandDescendants const& descendants);

// Order-independent hash of the island's actors other than compounds. Unlike a hash of all of them,
// it is the same in a replay after restoring captured state: compounds only group other island
// actors, and an automatic compound gets a new entity whenever it is rebuilt, which restoring
// doesn't undo.
[[nodiscard]] uint64_t HashNonCompoundActors(CIslandDescendants const& descendants);

// Complete deferred compound and island maintenance without advancing simulation history.
void CompleteDeferredMaintenance(ecs::Registry& reg);

// Debugging feature exposed to the public API as Scene::GetForceSingleIsland.
bool GetForceSingleIsland(ecs::Registry const& reg);

// Whether the next PreStep merges any island into the global island, which the application, the
// debugger, or TagForceSingleIsland can force.
[[nodiscard]] bool WillMergeIntoGlobalIsland(ecs::Registry const& reg);

// Debugging feature exposed to the public API as Scene::SetForceSingleIsland.
void SetForceSingleIsland(ecs::Registry& reg, bool forceSingleIsland);

// Debugger override, combined (OR) with the application's SetForceSingleIsland, which it does not
// change.
bool GetForceSingleIslandByDebugger(ecs::Registry const& reg);
void SetForceSingleIslandByDebugger(ecs::Registry& reg, bool forceSingleIsland);

/**************************************************************************
  Unit Testing Support
*/

// FOR UNIT TESTS ONLY: Set a function to call at the start of island::PreStep.
void SetTestCallback_PreIslandUpdate(ecs::Registry& reg, std::function<void()> fn);

// FOR UNIT TESTS ONLY: Set a function to call at the end of island::PreStep.
void SetTestCallback_PostIslandUpdate(ecs::Registry& reg, std::function<void()> fn);

// Callback receiving the residual of an island's last assembly in a step, or of its solve-free
// assembly in a zero step. It may be called concurrently for different islands.
using AssembledResidualCallback =
    std::function<void(ecs::Entity island, ColumnVectorView<real const> residual)>;

// FOR UNIT TESTS ONLY: Set a function to call with each island's assembled residual.
void SetTestCallback_AssembledResidual(ecs::Registry& reg, AssembledResidualCallback fn);

// Call the assembled-residual test callback, if set. No-op otherwise.
void InvokeTestCallback_AssembledResidual(
    ecs::Registry const& reg,
    ecs::Entity island,
    ColumnVectorView<real const> residual);

void InitializeOnce(ecs::Registry& reg);

} // namespace mochi::island
