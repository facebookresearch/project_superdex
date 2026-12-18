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

#include "mochi_scene.h"

#include "dbg/mochi_scene_debugger.h"
#include "mochi_actor.h"
#include "mochi_actor_convergence.h"
#include "mochi_actor_preconditioner_policy.h"
#include "mochi_articulated_actor_params.h"
#include "mochi_articulated_body.h"
#include "mochi_blended.h"
#include "mochi_capture.h"
#include "mochi_compound.h"
#include "mochi_constraint.h"
#include "mochi_constraint_interface.h"
#include "mochi_contact.h"
#include "mochi_contact_anchors.h"
#include "mochi_contact_filter.h"
#include "mochi_contact_pair_params.h"
#include "mochi_context.h"
#include "mochi_debug_draw.h"
#include "mochi_differentiable.h"
#include "mochi_ecs.h"
#include "mochi_ecs_init.h"
#include "mochi_ecs_utils.h"
#include "mochi_hdf5.h"
#include "mochi_integration.h"
#include "mochi_island.h"
#include "mochi_joint_friction.h"
#include "mochi_point_cloud_contact.h"
#include "mochi_query.h"
#include "mochi_rigid.h"
#include "mochi_rod.h"
#include "mochi_shape.h"
#include "mochi_shell_init.h"
#include "mochi_simulation.h"
#include "mochi_sleep.h"
#include "mochi_soft.h"
#include "mochi_soft_init.h"
#include "mochi_soft_rom_components.h"
#include "mochi_soft_rom_init.h"
#include "mochi_soft_skinned.h"
#include "mochi_solve.h"
#include "mochi_step.h"

#include <mochi_core/geometry/geometry_utils.h>
#include <mochi_core/geometry/model_utils.h>
#include <mochi_core/integration/integration_utils.h>
#include <mochi_core/memory/filo_allocator.h>
#include <mochi_core/mochi_platform.h>
#include <mochi_core/solvers/line_search.h>
#include <mochi_core/solvers/linear_solver.h>
#include <mochi_core/utils/container_utils.h>
#include <mochi_core/utils/cuda_utils.h>
#include <mochi_core/utils/defer.h>
#include <mochi_core/utils/file_utils.h>
#include <mochi_core/utils/group_rw.h>
#include <mochi_core/utils/profile.h>
#include <mochi_core/utils/reflection.h>
#include <mochi_core/utils/task_scheduler.h>
#include <mochi_core/utils/time.h>

#include <mochi_physics/diffsim/mochi_diffsim.h>
#include <mochi_physics/mochi_physics_config.h>
#include <mochi_physics/utils/mochi_prefab.h>

#include <algorithm>
#include <filesystem>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

using namespace mochi::experimental;

namespace mochi {

namespace {
// Rolls back independent cleanup roots during multi-actor construction. When ownership transfers
// to an aggregate, replace its children with that owner. Roots are destroyed in reverse
// registration order so later-registered dependents are removed before actors they reference.
class ScopedActorCreationRollback {
 public:
  explicit ScopedActorCreationRollback(SceneImpl& scene) : _scene(scene) {}
  ~ScopedActorCreationRollback() noexcept {
    if (!_active) {
      return;
    }
    for (int i = isize(_actors); i-- > 0;) {
#if MOCHI_ASSERT_VERBOSE_ENABLED
      auto const entity = GetEntityUnchecked(_actors[i]);
      auto const& registry = _scene.GetRegistry();
      MOCHI_ASSERT_VERBOSE(
          (!registry.valid(entity) ||
           !ecs::HasAny<CGroupMemberInfo, CSkinnedComposition>(registry, entity)),
          "Actor creation rollback cannot directly own a nested actor.");
#endif // MOCHI_ASSERT_VERBOSE_ENABLED
      _scene.DestroyActor(_actors[i]);
    }
  }

  MOCHI_DECLARE_NO_COPY_NO_MOVE(ScopedActorCreationRollback);

  void Add(ActorHandle actor) {
    if (actor.IsValid()) {
      _actors.push_back(actor);
    }
  }

  void ReplaceWithOwner(ActorHandle actor) {
    _actors.clear();
    Add(actor);
  }

  void Release() {
    _active = false;
  }

 private:
  SceneImpl& _scene;
  DynamicArray<ActorHandle> _actors;
  bool _active = true;
};
} // namespace

static void
DestroyAllItemsInArticulatedActor(SceneImpl& scene, entt::registry& registry, entt::entity e) {
  MOCHI_ASSERT(
      registry.valid(e) && ecs::Has<TagArticulatedActor>(registry, e),
      "Not a valid articulated actor.");

  // Detach the nested soft actors, then destroy them (legal now that they are detached).
  if (auto const* blended = ecs::TryGet<CBlendedComposition const>(registry, e)) {
    for (auto const soft : blended->soft) {
      registry.erase<CSkinnedComposition>(soft);
    }
    for (auto const softHandle : blended->softHandles) {
      scene.DestroyActor(softHandle);
    }
  }

  auto& groupMembers = ecs::Get<CGroupMembers>(registry, e);
  std::vector<entt::entity> memberActorsCopy = groupMembers.actors;
  std::vector<entt::entity> memberConstraintsCopy = groupMembers.constraints;

  // Destroy constraints in the articulation.
  for (auto const& constraint : memberConstraintsCopy) {
    ecs::Get<CConstraintInfo>(registry, constraint).isActorOwned = false;
    scene.DestroyConstraint(GetConstraintHandle(constraint, scene.GetHandle()));
  }

  // Detach actors from the articulation.
  groupMembers.actors.clear();
  for (auto const& actor : memberActorsCopy) {
    registry.erase<CGroupMemberInfo>(actor);
  }

  // Destroy actors in the articulation (legal now that they are detached).
  for (auto const& actor : memberActorsCopy) {
    scene.DestroyActor(GetActorHandle(actor, scene.GetHandle()));
  }
}

static void DestroyActorEntity(SceneImpl& scene, entt::registry& registry, entt::entity e) {
  // Wake any islands affected by this actor.
  sleep::WakeUp(registry, e);

  // If this actor was affected by constraint, then destroy those constraints.
  if (auto* constraintMemberInfo = ecs::TryGet<CConstraintMemberInfo>(registry, e)) {
    auto constraintsCopy = constraintMemberInfo->constraints;
    for (entt::entity c : constraintsCopy) {
      ecs::Get<CConstraintInfo>(registry, c).isActorOwned = false;
      scene.DestroyConstraint(GetConstraintHandle(c, scene.GetHandle()));
    }
  }

  // If this actor belongs to a compound, then remove it from that compound.
  auto* groupInfo = ecs::TryGet<CGroupMemberInfo>(registry, e);
  if (groupInfo) {
    RemoveActorFromCompound(registry, groupInfo->group, e, ErrorAssert{});
  }

  // If this actor is an articulation, destroy its nested actors and constraints.
  if (ecs::Has<TagArticulatedActor>(registry, e)) {
    DestroyAllItemsInArticulatedActor(scene, registry, e);
  }

  // Clean actor-vs-actor contact tables.
  registry.ctx<CContactFilterTable>().RemoveEntity(e);
  registry.ctx<CContactPairParamsOverrideTable>().RemoveEntity(e);

  // Remove actor from its island (if any)
  island::RemoveActor(registry, e);

  // Destroy the ECS entity and all components
  registry.destroy(e);
}

template <typename EnumT>
[[nodiscard]] static bool IsValidEnumValue(EnumT value, EnumT count) {
  auto const valueInt = static_cast<int>(value);
  return valueInt >= 0 && valueInt < static_cast<int>(count);
}

// Captured states never contain ROM state, so restoring one into a scene with ROM actors would
// silently mix full-order state into them.
static void CheckStateCaptureAndRestoreSupported(entt::registry const& reg, Error& error) {
  MOCHI_ERROR_IF(
      !reg.storage<TagRomActor>().empty() || !reg.storage<CRomFomSwitchingParams>().empty(),
      error,
      "State capture and restore are not supported for scenes with ROM actors or ROM/FOM "
      "switching.");
}

[[nodiscard]] static bool ActorCanOwnNestedActors(Actor const& actor) {
  bool const canOwnNestedActors = actor::CanOwnNestedActors(actor.GetType());

#if MOCHI_ASSERT_VERBOSE_ENABLED
  Error nestedLinkError;
  [[maybe_unused]] auto const nestedLinks = actor.GetNestedLinkActors(nestedLinkError);
  Error nestedSoftError;
  [[maybe_unused]] auto const nestedSoft = actor.GetNestedSoftActors(nestedSoftError);
  MOCHI_ASSERT_VERBOSE(
      (nestedLinkError.IsOK() == nestedSoftError.IsOK()) &&
          (nestedLinkError.IsOK() == canOwnNestedActors),
      "Nested actor accessor contract changed. Update actor::CanOwnNestedActors.");
#endif // MOCHI_ASSERT_VERBOSE_ENABLED

  return canOwnNestedActors;
}

[[nodiscard]] static bool IsValidIncludeNestedActors(IncludeNestedActors includeNestedActors) {
  static_assert(
      static_cast<int>(IncludeNestedActors::Count) == 2,
      "Update IsValidIncludeNestedActors if IncludeNestedActors enum changes.");
  switch (includeNestedActors) {
    case IncludeNestedActors::No:
    case IncludeNestedActors::Yes:
      return true;
    case IncludeNestedActors::Count:
      return false;
  }
  return false;
}

static void CollectActorContactHandles(
    entt::registry const& registry,
    Scene const& scene,
    ActorHandle handle,
    IncludeNestedActors includeNestedActors,
    DynamicArray<ActorHandle>& outHandles,
    Error& error) {
  [[maybe_unused]] auto const entity = GetEntity(registry, handle, error);
  MOCHI_ERROR_RETURN(error);

  Actor const* actor = scene.GetActor(handle);
  MOCHI_ASSERT_VERBOSE(
      actor != nullptr, "ActorHandle maps to a valid entity, but that entity is not an actor.");

  if ((includeNestedActors == IncludeNestedActors::Yes) && ActorCanOwnNestedActors(*actor)) {
    auto const nestedLinks = actor->GetNestedLinkActors(ErrorAssert{});
    auto const nestedSoft = actor->GetNestedSoftActors(ErrorAssert{});
    outHandles.reserve(outHandles.size() + nestedLinks.size() + nestedSoft.size() + 1);
    outHandles.append(nestedLinks);
    outHandles.append(nestedSoft);
  }

  outHandles.push_back(handle);
}

// Helper function to compute the aggregate solver stats for a step.
static void ComputeAggregateSolverSceneStats(
    entt::registry& reg,
    SolverStats& outStats,
    DebugStats& outDebugStats) {
  // Aggregate solver statistics across all awake islands in the scene. We compute:
  // 1. The sum across islands of the mean squared residual norm across each island's integration
  //    stages. Each island records the stages it solved, which may differ from the integration
  //    method's (e.g., quasistatic steps use backward Euler).
  // 2. The maximum number of non-linear solver iterations across all islands and stages.
  // 3. The worst convergence status across all islands and stages.
  outStats.residualNorm = 0.0;
  outStats.maxNonLinearIters = 0;
  outStats.maxLineSearchIters = 0;
  outStats.convergenceStatus = ConvergenceStatus::None;
  outDebugStats.maxResidualNormRelativeError = 0_r;
  // Sleeping islands were not solved during this step, so they are excluded.
  reg.view<CIslandSolverStats const, TagIslandIsAwake const>().each(
      [&outStats, &outDebugStats](auto const& islandSolverStats) {
        int const islandNumStages = isize(islandSolverStats.stages);
        MOCHI_ASSERT(
            islandNumStages > 0 && islandNumStages <= kMaxIntegrationStages,
            "Unexpected number of integration stages");
        double islandSqrResidualNormSum = 0.0;
        for (int stageIdx = 0; stageIdx < islandNumStages; ++stageIdx) {
          auto const& stage = islandSolverStats.stages[stageIdx];
          islandSqrResidualNormSum += Sqr((double)stage.resNorm);
          outStats.maxNonLinearIters = Max(outStats.maxNonLinearIters, stage.numIterDone);
          outStats.maxLineSearchIters = Max(outStats.maxLineSearchIters, stage.numLSIterDone);
          outStats.convergenceStatus = Max(outStats.convergenceStatus, stage.convergence);
          outDebugStats.maxResidualNormRelativeError =
              Max(outDebugStats.maxResidualNormRelativeError, stage.resNormError);
        }
        outStats.residualNorm += islandSqrResidualNormSum / islandNumStages;
      });

  // Compute the final RMS residual norm.
  outStats.residualNorm = Sqrt(outStats.residualNorm);
}

// Helper function to compute the aggregate backprop solver stats for a step.
static void ComputeAggregateBackPropSolverSceneStats(
    entt::registry& reg,
    diffsim::BackPropagationSceneStats& outStats) {
  double sqrResNorm = 0.0;
  outStats.maxOuterIters = 0;
  outStats.convergenceStatus = ConvergenceStatus::None;
  outStats.finiteDiffValid = true;
  outStats.maxRelativeResidualNorm = 0.0;
  reg.view<CIslandBackPropSolverStats>().each([&](auto& islandSolverStats) {
    auto const& stats = islandSolverStats.stats;
    sqrResNorm += Sqr((double)stats.resNorm);
    if (islandSolverStats.rhsNorm > 0_r) {
      outStats.maxRelativeResidualNorm =
          Max(outStats.maxRelativeResidualNorm,
              (double)stats.resNorm / (double)islandSolverStats.rhsNorm);
    }
    outStats.maxOuterIters = Max(outStats.maxOuterIters, stats.numIterDone);
    outStats.convergenceStatus = Max(outStats.convergenceStatus, stats.convergence);
    outStats.finiteDiffValid = outStats.finiteDiffValid && islandSolverStats.finiteDiffValid;
  });
  outStats.residualNorm = Sqrt(sqrResNorm);
}

// This ECS component simply ensures that its entity cannot be accidentally
// destroyed before final shutdown.
namespace {
struct ZeroEntityWatchdog {
  bool isShuttingDown = false;
  ~ZeroEntityWatchdog() {
    MOCHI_ASSERT(
        isShuttingDown,
        "It is illegal to destroy the entity with identifier zero until the whole "
        "registry is destroyed. This ensures that the value zero cannot be used for "
        "actors.");
  }
};

// This ECS component stores a pointer to an implementation of the virtual mochi::Actor
// interface. Mochi Physics internals should use the other ECS components directly and should
// not need to call the virtual API, which is why it is only available in this file.
struct CActorInterface {
  ActorInterfacePtr ptr;
};

// This ECS component stores a pointer to an implementation of the virtual mochi::Constraint
// interface. Similar to CActorInterface (see above).
struct CConstraintInterface {
  ConstraintInterfacePtr ptr;
};

// Detect premature destruction of the entity with entt::entity value zero.
using ZeroEntityWatchdogPtr = std::unique_ptr<ZeroEntityWatchdog>;
} // namespace

SceneImpl::SceneImpl(ContextImpl* context, std::string_view name, uint64_t uniqueId)
    : _context(context), _name(name), _sceneId(uniqueId) {
  MOCHI_ASSERT(context != nullptr);

  // This must be called once before ecs::RegisterComponent
  ecs::InitializeComponentRegistryOnce(_registry);

  // Register the component types that are unique to this cpp file
  ecs::RegisterComponent<CActorInterface>(_registry);
  ecs::RegisterComponent<CConstraintInterface>(_registry);
  ecs::RegisterComponent<ZeroEntityWatchdogPtr>(_registry);

  // Let other sub-systems perform one-time initialization, including the registration of all of
  // their ECS component types.
  ecs::InitializeOnce(_registry);

  // It is illegal to register additional component types after this point
  ecs::FinalizeComponentRegistration(_registry);

#if MOCHI_ASSERT_VERBOSE_ENABLED
  // Component lookups are fast only where pools sit at the positions recorded by the last
  // registration, so every scene must create its pools in the same order.
  DynamicArray<entt::id_type> poolIds;
  for (auto const entry : std::as_const(_registry).storage()) {
    poolIds.push_back(entry.first);
  }
  static DynamicArray<entt::id_type> const firstScenePoolIds = poolIds;
  MOCHI_ASSERT_VERBOSE(
      poolIds == firstScenePoolIds, "Every scene must create its ECS pools in the same order.");
#endif // MOCHI_ASSERT_VERBOSE_ENABLED

  // The first entity created by the EnTT registry will have an identifier value of zero, but the
  // Mochi public API handle's assume that zero will always be an invalid value. We can make that
  // assumption true by claiming ID zero now, and never releasing it.
  entt::entity zeroEntity = _registry.create();
  MOCHI_ASSERT((int)zeroEntity == 0, "Expected the first call to registry::create to return zero");

  // Detect premature destruction of zeroEntity
  _registry.emplace<ZeroEntityWatchdogPtr>(zeroEntity, std::make_unique<ZeroEntityWatchdog>());

  // Create a component to store the scene's time step (global for this registry)
  _registry.set<CSceneTime>();

  // Create a component to store the scene's time step number  (global for this registry).
  _registry.set<CSceneStepCounter>();

  // Create a component to store the scene's handle (global for this registry).
  _registry.set<CSceneHandle>(SceneHandle{_sceneId});

  // Set the default gravity (global for this registry)
  auto& gravity = _registry.set<CSceneGravity>();
  gravity.accel = ToSimd(kDefaultGravity);

  // Set the default solver parameters (global for this registry)
  _registry.set<CSimulationParams>();

  // Create the one DebugDrawImpl
  _debugDraw = DebugDrawInternal::Create(_registry, _context->GetTaskScheduler());
  RegisterDebugDrawSystems(*_debugDraw);
}

SceneImpl::~SceneImpl() {
  // Stop recording before we touch the registry.
  _recorder.reset();

  _debugDraw.reset();

  // Wait for any pending colliders to finish initialization
  ecs::InvokeForEachGlobal(&WaitForPendingSdfCollider, _registry);
  _registry.clear<CSdfColliderPending>();

  // Indicate that it is now OK to destroy the entity with ID zero
  ecs::Get<ZeroEntityWatchdogPtr>(_registry, (entt::entity)0)->isShuttingDown = true;

  // Destroy all remaining entities and components
  _registry.clear();
}

bool SceneImpl::TryClaimOwnership() {
  return !_ownershipClaimed.exchange(true, std::memory_order_relaxed);
}

char const* SceneImpl::GetName() const {
  return _name.c_str();
}

Context* SceneImpl::GetContext() {
  return _context;
}

Context const* SceneImpl::GetContext() const {
  return _context;
}

SceneHandle SceneImpl::GetHandle() const {
  // NOTE: This function is called asynchronously by the DebugServer. It must not access the
  // ECS registry.
  return SceneHandle{_sceneId};
}

void SceneImpl::SetGravity(Real3 const& gravityAccelWorld) {
  Vec4r const newGravityAccel = ToSimd(gravityAccelWorld, 0_r);
  auto& gravity = _registry.ctx<CSceneGravity>();
  if (gravity.accel == newGravityAccel) {
    return; // no change
  }

  // Store in the CSceneGravity component (global to our registry)
  gravity.accel = newGravityAccel;

  // Invalidate actor convergence weights.
  for (auto&& [e, weights] : _registry.view<CActorConvergenceWeights>().each()) {
    InvalidateActorConvergenceWeights(_registry, e);
  }

  sleep::WakeAll(_registry);
}

SolverParams SceneImpl::GetSolverParams() const {
  return _registry.ctx<CSimulationParams const>();
}

void SceneImpl::SetSolverParams(SolverParams const& params, Error& error) {
  MOCHI_ERROR_RETURN(error);

  MOCHI_ERROR_IF_NOT(
      IsValidEnumValue(params.nonLinearSolver.solverType, NonLinearSolverType::Count),
      error,
      "Invalid non-linear solver type (NonLinearSolverParams::solverType).");
  MOCHI_ERROR_IF_NOT(
      IsValidEnumValue(params.nonLinearSolver.psdProjMode, PsdProjectionMode::Count),
      error,
      "Invalid PSD projection mode (NonLinearSolverParams::psdProjMode).");
  MOCHI_ERROR_IF_NOT(
      IsValidEnumValue(params.nonLinearSolver.lineSearchType, LineSearchType::Count),
      error,
      "Invalid line search type (NonLinearSolverParams::lineSearchType).");
  MOCHI_ERROR_IF_NOT(
      IsValidEnumValue(
          params.nonLinearSolver.linearToleranceStrategy, LinearToleranceStrategy::Count),
      error,
      "Invalid strategy for adaptive linear solver tolerance (NonLinearSolverParams::linearToleranceStrategy).");
  MOCHI_ERROR_IF_NOT(
      IsValidEnumValue(
          params.nonLinearSolver.convergenceMode, NonLinearSolverConvergenceMode::Count),
      error,
      "Invalid non-linear solver convergence mode (NonLinearSolverParams::convergenceMode).");
  MOCHI_ERROR_IF_NOT(
      IsValidEnumValue(params.linearSolver.solverType, LinearSolverType::Count),
      error,
      "Invalid linear solver type (LinearSolverParams::solverType).");
  MOCHI_ERROR_IF_NOT(
      IsValidEnumValue(params.linearSolver.preconditionerType, PreconditionerType::Count),
      error,
      "Invalid preconditioner type (LinearSolverParams::preconditionerType).");
  MOCHI_ERROR_IF_NOT(
      IsValidEnumValue(params.linearSolver.normType, LinearSolverConvergenceNorm::Count),
      error,
      "Invalid linear solver norm type (LinearSolverParams::normType).");
  MOCHI_ERROR_IF_NOT(
      IsValidEnumValue(params.integrationMethod, IntegrationMethod::Count),
      error,
      "Invalid time integration method.");
  MOCHI_ERROR_RETURN(error);

  MOCHI_ERROR_IF(
      !MOCHI_USE_EIGEN && (params.linearSolver.solverType == LinearSolverType::AugmentedCG),
      error,
      "AugmentedCG solver is not supported in this build. To enable, include Eigen in your build setup and define MOCHI_USE_EIGEN=1");

  if (params.linearSolver.solverType != LinearSolverType::Auto &&
      details::IsCudaSolver(params.linearSolver.solverType)) {
    MOCHI_ERROR_IF_NOT(
        (MOCHI_USE_CUDA),
        error,
        "CUDA solvers require building with CUDA. To build with CUDA, include the CUDA dependencies in your build setup and define MOCHI_USE_CUDA=1");
    MOCHI_ERROR_IF_NOT(
        IsCudaAvailable(),
        error,
        "CUDA solvers require a CUDA device but no CUDA device was found.");
    if (details::IsIterativeSolver(params.linearSolver.solverType)) {
      MOCHI_ERROR_IF_NOT(
          params.linearSolver.preconditionerType == PreconditionerType::None ||
              params.linearSolver.preconditionerType == PreconditionerType::Jacobi ||
              params.linearSolver.preconditionerType == PreconditionerType::BlockJacobi,
          error,
          "CUDA iterative solvers only support None, Jacobi and BlockJacobi preconditioners.");
    }
  }

  MOCHI_ERROR_IF(
      params.linearSolver.maxIter != kAutoLinearSolverMaxIter && params.linearSolver.maxIter <= 0,
      error,
      "Maximum number of iterations for iterative linear solvers (LinearSolverParams::maxIter) must be positive or Auto.");
  MOCHI_ERROR_IF_NOT(
      IsFinite(params.linearSolver.absTol),
      error,
      "Linear solver absolute tolerance (LinearSolverParams::absTol) must be finite.");
  MOCHI_ERROR_IF_NOT(
      IsFinite(params.linearSolver.relTol) && params.linearSolver.relTol >= 0_r,
      error,
      "Linear solver relative tolerance (LinearSolverParams::relTol) must be non-negative and finite.");

  MOCHI_ERROR_IF_NOT(
      params.nonLinearSolver.maxIter >= 1,
      error,
      "At least 1 non-linear solver iteration (NonLinearSolverParams::maxIter) is required.");
  MOCHI_ERROR_IF_NOT(
      IsFinite(params.nonLinearSolver.absTol) && params.nonLinearSolver.absTol >= 0_r,
      error,
      "Non-linear solver absolute tolerance (NonLinearSolverParams::absTol) must be non-negative and finite.");
  MOCHI_ERROR_IF_NOT(
      IsFinite(params.nonLinearSolver.relTol) && params.nonLinearSolver.relTol >= 0_r,
      error,
      "Non-linear solver relative tolerance (NonLinearSolverParams::relTol) must be non-negative and finite.");
  if (params.nonLinearSolver.lineSearchType != LineSearchType::None) {
    MOCHI_ERROR_IF_NOT(
        params.nonLinearSolver.lineSearchMaxIter >= 1,
        error,
        "At least 1 line search iteration (NonLinearSolverParams::lineSearchMaxIter) is required. To run without line search, use 'LineSearchType::None'.");
  }
  MOCHI_ERROR_IF_NOT(
      IsFinite(params.nonLinearSolver.lineSearchAlpha) &&
          params.nonLinearSolver.lineSearchAlpha > 0_r &&
          params.nonLinearSolver.lineSearchAlpha < 1_r,
      error,
      "Line search alpha (NonLinearSolverParams::lineSearchAlpha) must be in (0, 1).");
  MOCHI_ERROR_IF_NOT(
      IsFinite(params.nonLinearSolver.lineSearchWolfe1) &&
          params.nonLinearSolver.lineSearchWolfe1 > 0_r &&
          params.nonLinearSolver.lineSearchWolfe1 < 1_r,
      error,
      "First Wolfe coefficient (NonLinearSolverParams::lineSearchWolfe1) must be in (0, 1).");
  MOCHI_ERROR_IF_NOT(
      IsFinite(params.nonLinearSolver.lineSearchWolfe2) &&
          params.nonLinearSolver.lineSearchWolfe2 > params.nonLinearSolver.lineSearchWolfe1 &&
          params.nonLinearSolver.lineSearchWolfe2 < 1_r,
      error,
      "Second Wolfe coefficient (NonLinearSolverParams::lineSearchWolfe2) must be in (lineSearchWolfe1, 1).");

  MOCHI_ERROR_IF(
      params.experimentalEval.implicitNormalForceForDissipation &&
          params.experimentalEval.explicitNormals,
      error,
      "implicitNormalForceForDissipation = true with explicitNormals = true is not supported.");
  MOCHI_ERROR_IF(
      params.experimentalEval.implicitNormalForceForDissipation &&
          _registry.try_ctx<TagDifferentiableScene>(),
      error,
      "implicitNormalForceForDissipation = true is not supported in differentiable scenes.");
  MOCHI_ERROR_IF(
      params.integrationMethod != IntegrationMethod::BackwardEuler &&
          _registry.try_ctx<TagDifferentiabilityEnabled>(),
      error,
      "Differentiable scenes require SolverParams.integrationMethod to be backward Euler.");
  MOCHI_ERROR_RETURN(error);

  // After validation, since NaN can compare equal under MSVC /fp:fast.
  SolverParams& storedParams = _registry.ctx<CSimulationParams>();
  if (storedParams == params) {
    return; // No change
  }

  // Store in CSimulationParams (global to our registry)
  storedParams = params;

  sleep::WakeAll(_registry);

  if (_registry.try_ctx<TagDifferentiableScene>() && !params.experimentalEval.explicitNormals) {
    MOCHI_LOG_WARNING(
        "Differentiable scenes require explicit normals for contact. Overriding input params.");
    storedParams.experimentalEval.explicitNormals = true;
  }
}

SleepParams SceneImpl::GetSleepParams() const {
  return _registry.ctx<CSleepParams const>();
}

void SceneImpl::SetSleepParams(SleepParams const& params, Error& error) {
  SleepParamsInternal merged = GetSleepParamsInternal();
  static_cast<SleepParams&>(merged) = params;
  SetSleepParamsInternal(merged, error);
}

SleepParamsInternal SceneImpl::GetSleepParamsInternal() const {
  return _registry.ctx<CSleepParams const>();
}

void SceneImpl::SetSleepParamsInternal(SleepParamsInternal const& params, Error& error) {
  sleep::ValidateParams(_registry, params, error);
  MOCHI_ERROR_RETURN(error);

  SleepParamsInternal& storedParams = _registry.ctx<CSleepParams>();
  if (storedParams == params) {
    return; // No change
  }

  bool const disablingSleep = storedParams.canSleep && !params.canSleep;
  storedParams = params;
  if (!params.canSleep) {
    _registry.ctx<CWakeUpRequests>().regions.clear();
    _registry.ctx<CCapturedIslands>().snapshot.reset();
  }
  if (disablingSleep) {
    sleep::EnsureAllIslandsAwake(_registry);
  }
  sleep::WakeAll(_registry);
}

void SceneImpl::Step(double timeStepSec) {
  MOCHI_PROFILE_SCOPE();

  if (!(timeStepSec >= 0.0)) MOCHI_UNLIKELY {
    MOCHI_LOG_ERROR("The time-step size (%.3f s) is invalid. No step will be taken.", timeStepSec);
    return;
  }
  if (!IsFinite(timeStepSec) && _registry.try_ctx<TagDifferentiableScene>()) MOCHI_UNLIKELY {
    MOCHI_LOG_ERROR(
        "Quasistatic steps (infinite time step) are not supported in differentiable scenes. No "
        "step will be taken.");
    return;
  }

  // A zero step does not advance the simulation, so it does not count as a step.
  auto& stepCounter = _registry.ctx<CSceneStepCounter>().value;
  if (timeStepSec > 0.0) {
    ++stepCounter;
    _registry.unset<TagDifferentiableSimulationNotStarted>();
  }

  // Enforce scheduler binding to this thread, for parallel work.
  ScopedSchedulerBinding schedulerBinding(this);

  // Additional info for the profiler
  MOCHI_PROFILE_DESCRIPTION_F(
      "Step: %llu\nDT: %g (sec)", static_cast<unsigned long long>(stepCounter), timeStepSec);

  StepInfo stepInfo;
  stepInfo.scene = this;
  stepInfo.timeStepSec = timeStepSec;

  // The debugger hooks run outside all step timers, so pausing, real-time throttling and sync
  // traffic never appear in PerformanceStats.
  auto const debugger = AcquireDebugger();
  if (debugger) {
    debugger->OnPreStep(this, stepInfo);
  }

  {
    ScopedLocalSingleThreadedMode const singleThreaded(
        debugger && debugger->IsForceSingleThreaded());

    Timer totalStepTimer;
    Timer timer;

    if (_recorder) {
      _recorder->OnStepBegin(timeStepSec, GetGravity());
    }

    TimeSpan recordingStepDuration = timer.GetElapsed();

    timer.Reset();

    // Fire pre-step callbacks one at a time
    {
      MOCHI_PROFILE_SCOPE_N("PreStepCallbacks");
      _preStepCallbacks.Call(stepInfo);
    }

    TimeSpan preStepDuration = timer.GetElapsed();
    _lastPerformanceStats.preStepCallbacksDurationSec = ToSeconds(preStepDuration);

    double stepDuration = 0.0;
    dbg::StepProfileTimers stepProfile;
    stepProfile.numWorkerThreads = TaskScheduler::StaticGetNumThreads();
    if (timeStepSec > 0.0) {
      // A pre-step callback may have reset backpropagation.
      _registry.unset<TagDifferentiableSimulationNotStarted>();
      // Quasistatic steps use backward Euler (see solver::GetIslandTimeIntegratorParams).
      auto const method = _registry.ctx<CSimulationParams const>().integrationMethod;
      if (!IsFinite(timeStepSec) && method != IntegrationMethod::BackwardEuler) {
        MOCHI_LOG_WARNING_ONCE(
            "Quasistatic steps (infinite time step) use backward Euler instead of the requested "
            "integration method (%s). Set SolverParams::integrationMethod to BackwardEuler to "
            "silence this warning.",
            SReflect::EnumToString(method));
      }

      timer.Reset();

      // A quasistatic step leaves no history to extrapolate from, so multi-step methods cold-start
      // after it. Clearing the history in the next finite step lets Step(0.0) still reproduce the
      // quasistatic step.
      auto& sceneTime = _registry.ctx<CSceneTime>();
      if (IsFinite(timeStepSec) && !IsFinite(sceneTime.DeltaTime())) {
        for (entt::entity const e : _registry.view<CTimeIntegratorState const>()) {
          integration::ClearMultiStepIntegrationData(_registry, e);
        }
      }

      // Store time step
      sceneTime.Advance(timeStepSec);

      if (!IsFinite(timeStepSec) && _registry.ctx<CSleepParams const>().canSleep) {
        sleep::WakeAll(_registry);
      }

      // ECS compute velocities and prepare actors
      PreStepEcs(_registry);

      // ECS (step actors):
      StepEcs(_registry);

      // ECS
      PostStepEcs(_registry);

      stepDuration = ToSeconds(timer.GetElapsed());
      stepProfile.stepSec = stepDuration;

      ComputeAggregateSolverSceneStats(_registry, _lastSolverStats, _lastDebugStats);
    } else {
      // Zero time-step: the simulation does not advance. Pre-step callbacks have already run, so
      // their changes are part of the evaluated conditions.
      Error error;
      UpdateQueries(error);
      if (!error.IsOK()) {
        MOCHI_LOG_WARNING_ONCE("Step(0.0): %s", error.ToString().c_str());
      }

      // Clear the stats
      _lastSolverStats.maxNonLinearIters = 0;
      _lastSolverStats.residualNorm = 0.0;
      _lastSolverStats.maxLineSearchIters = 0;
      _lastSolverStats.convergenceStatus = ConvergenceStatus::None;
      _lastDebugStats.maxResidualNormRelativeError = 0.0;
    }

    _lastPerformanceStats.solveStepDurationSec = stepDuration;

    TimeSpan totalStepDuration = totalStepTimer.GetElapsed();
    if (debugger) {
      debugger->CaptureStepProfile(this, stepInfo, stepProfile);
    }
    totalStepTimer.Reset();

    timer.Reset();

    // Fire post-step callbacks one at a time
    {
      MOCHI_PROFILE_SCOPE_N("PostStepCallbacks");
      _postStepCallbacks.Call(stepInfo);
    }

    TimeSpan postStepDuration = timer.GetElapsed();
    _lastPerformanceStats.postStepCallbacksDurationSec = ToSeconds(postStepDuration);

    timer.Reset();

    if (_recorder) {
      _recorder->OnStepEnd();
    }

    recordingStepDuration += timer.GetElapsed();
    _lastPerformanceStats.recordingStepDurationSec = ToSeconds(recordingStepDuration);

    totalStepDuration += totalStepTimer.GetElapsed();
    _lastPerformanceStats.totalStepDurationSec = ToSeconds(totalStepDuration);
  }

  if (debugger) {
    debugger->OnPostStep(this, stepInfo);
  }

#if MOCHI_DEBUG
  // Log a warning if any ECS component types have been used with the entt::registry, which were not
  // registered up front via ecs::RegistryComponent.
  ecs::DetectUnregisteredComponents(_registry);
#endif // MOCHI_DEBUG

  MOCHI_PROFILE_END_FRAME();
}

void SceneImpl::UpdateQueries(Error& error) {
  MOCHI_PROFILE_SCOPE();
  MOCHI_ERROR_RETURN(error);

  // Enforce scheduler binding to this thread, for parallel work.
  ScopedSchedulerBinding schedulerBinding(this);

  // Without queries that require assembly, refresh queries from the current state.
  if (_registry.view<TagQueryRequiresAssembly const>().empty()) {
    UpdateAllActorQueries(_registry, /*includeAssemblyQueries*/ false);
    return;
  }

  // The begin-of-step state is reconstructed from history if history exists and the integration
  // method allows, otherwise it is extrapolated with a constant-velocity assumption. The assembly
  // runs on a captured state, restored after the queries are refreshed. If the state can't be
  // captured (e.g., with ROM actors), only queries that don't require assembly are refreshed.
  Error captureError;
  StateHandle const state = CaptureState(captureError);
  if (!captureError.IsOK()) {
    UpdateAllActorQueries(_registry, /*includeAssemblyQueries*/ false);
    MOCHI_ERROR_SET(
        error,
        "Queries that require force evaluation were not refreshed, because the scene does not "
        "support state capture.");
    return;
  }

  auto const intMethod = _registry.ctx<CSimulationParams const>().integrationMethod;
  bool const isReproducible = IsReproducibleFromHistory(intMethod);

  // This is a solve-free assembly that must reproduce an already-taken step's forces, so ask
  // the per-actor begin-of-step integration to preserve (not advance) the previous-step history
  // (see @ref ApplyTimeIntegrationStepStart).
  _registry.set<TagAssemblyPreserveHistory>();
  MOCHI_DEFER(_registry.unset<TagAssemblyPreserveHistory>());
  MOCHI_DEFER(RestorePartialState(state, /*releaseImmediately*/ true, {}, ErrorAssert{}));

  // Reconstruct and assemble with the time steps of the reproduced step when usable. A
  // quasistatic (infinite) last step is usable only if the previous state is copied from
  // history. Otherwise, both time steps fall back to the default 10 ms. The previous time step
  // is kept, finite or not, except before the first step, where it is zero.
  auto& sceneTime = _registry.ctx<CSceneTime>();
  double const start = sceneTime.StepStartTime();
  double const dtPrev = sceneTime.DeltaTimePrev();
  double const dt = sceneTime.DeltaTime();
  bool const lastStepWasDynamic = IsFinite(dt) && dt > 0.0;
  bool const lastStepWasQuasistatic = !IsFinite(dt);
  if (lastStepWasDynamic) {
    // PreStepEcs requires a positive previous step size, which is zero before the first step.
    if (!(dtPrev > 0.0)) {
      sceneTime.Reset(start, dt, dt);
    }
  } else if (!(lastStepWasQuasistatic && isReproducible)) {
    sceneTime.Reset(start, CSceneTime::kDefaultTimeStep, CSceneTime::kDefaultTimeStep);
  }

  // ECS compute step-start quantities and prepare actors. Internally, it gates decisions based
  // on TagAssemblyPreserveHistory.
  PreStepEcs(_registry);

  // Assemble each island solve-free, including sleeping islands, which are evaluated without
  // waking them. Islands whose last step diverged are skipped: the divergence reset their actors to
  // a safe state that is not the output of a solve, so there are no forces to evaluate, and their
  // queries keep the values of the diverged step. AssembleIsland supports only a single stage, so
  // temporarily switch non-reproducible integrators to Backward Euler for the assembly.
  MOCHI_DEFER(_registry.ctx<CSimulationParams>().integrationMethod = intMethod);
  if (!isReproducible) {
    _registry.ctx<CSimulationParams>().integrationMethod = IntegrationMethod::BackwardEuler;
  }
  ecs::ParallelInvokeForEachGlobal<ecs::policy::AllowFullRegistryAccess>(
      "AssembleIsland",
      +[](entt::registry& reg,
          entt::entity island,
          CIslandDescendants const& descendants,
          CIslandDofInfo const& dofInfo) {
        bool const diverged = std::ranges::any_of(descendants.actors, [&reg](entt::entity e) {
          auto const* convergence = ecs::TryGet<CConvergenceStatus const>(reg, e);
          return convergence && convergence->stepStatus == ConvergenceStatus::Diverged;
        });
        if (diverged) {
          return;
        }

        // Keep nested island parallelism under TSAN so CI exercises synchronization paths.
        ScopedLocalSingleThreadedMode const singleThreaded(
            !MOCHI_COMPILER_TSAN && island::ShouldRunSingleThreaded(reg, island, descendants));

        PreStepIslandAsync(reg, descendants);
        ColumnVector<real> res(dofInfo.dofsSize);
        solver::AssembleIsland(reg, island, descendants, res, {});
        island::InvokeTestCallback_AssembledResidual(reg, island, AsConstView(res));

        // The queries read all skin nodes.
        solver::ResolveAllNodeSkinningAndBlendingPipeline(reg, descendants);
      },
      _registry);

  UpdateAllActorQueries(_registry, /*includeAssemblyQueries*/ true);
}

double SceneImpl::GetLastTimeStep() const {
  return _registry.ctx<CSceneTime const>().DeltaTime();
}

double SceneImpl::GetTotalSimulationTime() const {
  return _registry.ctx<CSceneTime const>().StepEndTime();
}

SolverStats SceneImpl::GetSolverStats() const {
  return _lastSolverStats;
}

PerformanceStats SceneImpl::GetPerformanceStats() const {
  return _lastPerformanceStats;
}

bool SceneImpl::GetForceSingleIsland() const {
  return island::GetForceSingleIsland(_registry);
}

void SceneImpl::SetForceSingleIsland(bool forceSingleIsland) {
  island::SetForceSingleIsland(_registry, forceSingleIsland);
}

StateHandle SceneImpl::CaptureState(Error& error) {
  MOCHI_PROFILE_SCOPE();
  CheckStateCaptureAndRestoreSupported(_registry, error);
  MOCHI_ERROR_RETURN(error, {});

  // Recycle the previously released state buffer (if any)
  DynamicArray<uint8_t> stateBuffer(std::move(_stateBufferForRecycling));
  MOCHI_ASSERT_VERBOSE(stateBuffer.empty(), "Recycled buffer should have been cleared");

  // Repeated captures are often the same size. Start by reserving the size we used last time.
  stateBuffer.reserve(_prevStateBufferSize);

  // Capture state to stateBuffer
  capture::CaptureState(_registry, stateBuffer, error);
  MOCHI_ERROR_RETURN(error, {});

  // Remember the size for next time
  _prevStateBufferSize = stateBuffer.size();

  // Generate a new StateHandle. Some of the bits come from this scene's unique ID in order to
  // prevent the StateHandle from being applied to the wrong scene. This isn't bullet proof. It is
  // meant to catch mistakes.
  MOCHI_ASSERT_VERBOSE(
      _nextStateHandleValue + 1 < 0x0000FFFFFFFFFFFFull,
      "State handle values overflowed or got corrupted");
  StateHandle handle((_sceneId << 48) | (_nextStateHandleValue++));
  MOCHI_ASSERT_VERBOSE(handle.IsValid());
  MOCHI_ASSERT_VERBOSE(_capturedState.find(handle) == _capturedState.end(), "Handle not unique");

  // Store the StateHandle + buffer pair
  _capturedState[handle] = std::move(stateBuffer);
  return handle;
}

Span<uint8_t const> SceneImpl::FindState(StateHandle handle, Error& error) const {
  MOCHI_ERROR_RETURN(error, {});
  auto it = _capturedState.find(handle);
  if (it == _capturedState.end()) {
    MOCHI_ERROR_SET(error, "Invalid state handle");
    return {};
  }
  return it->second;
}

void SceneImpl::RestoreState(StateHandle handle, bool releaseImmediately, Error& error) {
  ScopedSchedulerBinding schedulerBinding(this);

  RestorePartialState(handle, releaseImmediately, {}, error);
}

void SceneImpl::CaptureStateToBytes(DynamicArray<uint8_t>& outData, Error& error) {
  MOCHI_PROFILE_SCOPE();
  CheckStateCaptureAndRestoreSupported(_registry, error);
  MOCHI_ERROR_RETURN(error);

  capture::CaptureState(_registry, outData, error);
}

void SceneImpl::RestoreStateFromBytes(Span<uint8_t const> data, Error& error) {
  MOCHI_PROFILE_SCOPE();
  CheckStateCaptureAndRestoreSupported(_registry, error);
  MOCHI_ERROR_RETURN(error);
  ScopedSchedulerBinding schedulerBinding(this);

  capture::RestoreState(_registry, data, error);
}

void SceneImpl::RestorePartialState(
    StateHandle handle,
    bool releaseImmediately,
    Span<SReflect::TypeId const> excludedAttributes,
    Error& error) {
  MOCHI_PROFILE_SCOPE();

  // Optionally release the handle when done (even if !error.IsOK())
  MOCHI_DEFER(if (releaseImmediately) { ReleaseState(handle); });

  CheckStateCaptureAndRestoreSupported(_registry, error);
  MOCHI_ERROR_RETURN(error);

  // Look it up in the map
  auto const& stateBuffer = FindState(handle, error);
  MOCHI_ERROR_RETURN(error);

  // Restore state from stateBuffer
  capture::RestorePartialState(_registry, stateBuffer, excludedAttributes, error);
}

void SceneImpl::ReleaseState(StateHandle handle) {
  // Find and remove. Ignore redundant attempts.
  auto it = _capturedState.find(handle);
  if (it != _capturedState.end()) {
    // Preserve the most recently released buffer for recycling.
    _stateBufferForRecycling = std::move(it->second);
    _stateBufferForRecycling.clear();
    _capturedState.erase(it);
  }
}

void SceneImpl::ReleaseAllStates() {
  _capturedState.clear();
  _stateBufferForRecycling.reset();
}

bool SceneImpl::IsEqualState(StateHandle a, StateHandle b) const {
  Error error;
  auto stateA = FindState(a, error);
  auto stateB = FindState(b, error);
  return error.IsOK() && capture::IsEqualState(_registry, stateA, stateB);
}

void SceneImpl::CaptureStateToFile(std::string_view filePath, Error& error) {
  MOCHI_ERROR_RETURN(error);
  MOCHI_ERROR_IF(filePath.empty(), error, "Empty file path");
  CheckStateCaptureAndRestoreSupported(_registry, error);
  MOCHI_ERROR_RETURN(error);
  std::string json = capture::CaptureStateToJson(_registry, /*prettyMultiLine*/ true, error);
  WriteFile(filePath, json, error);
}

int SceneImpl::GetNumActors() const {
  return _numActors;
}

void SceneImpl::GetActors(Span<Actor*> outActors, Error& error) {
  MOCHI_ERROR_RETURN(error);
  MOCHI_ERROR_IF(outActors.size() != _numActors, error, "Output array must be the correct size");
  MOCHI_ERROR_RETURN(error);
  int index = 0;
  ForEachActor([&](Actor* actor) { outActors[index++] = actor; });
}

void SceneImpl::GetActors(Span<Actor const*> outActors, Error& error) const {
  MOCHI_ERROR_RETURN(error);
  MOCHI_ERROR_IF(outActors.size() != _numActors, error, "Output array must be the correct size");
  MOCHI_ERROR_RETURN(error);
  int index = 0;
  ForEachActor([&](Actor const* actor) { outActors[index++] = actor; });
}

void SceneImpl::ForEachActor(std::function<void(Actor*)> const& callback) {
  for (auto&& [e, api] : _registry.view<CActorInterface const>().each()) {
    callback(api.ptr.get());
  }
}

// Const overload
void SceneImpl::ForEachActor(std::function<void(Actor const*)> const& callback) const {
  for (auto&& [e, api] : _registry.view<CActorInterface const>().each()) {
    callback(api.ptr.get());
  }
}

DebugDraw& SceneImpl::GetDebugDraw() {
  return *_debugDraw;
}

DebugDraw const& SceneImpl::GetDebugDraw() const {
  return *_debugDraw;
}

void SceneImpl::UpdateDebugger() {
  if (auto const debugger = AcquireDebugger()) {
    debugger->UpdateOnSceneThread(this);
  }
}

std::shared_ptr<dbg::SceneDebugger> SceneImpl::AcquireDebugger() {
  std::shared_ptr<dbg::SceneDebugger> debugger;
  DynamicArray<std::shared_ptr<dbg::SceneDebugger>> debuggersToShutdown;
  _debugger.Mutate([&](auto& info) {
    debugger = info.debugger; // Copy the shared_ptr
    debuggersToShutdown = std::move(info.pendingShutdown);
  });

  // Cleanup any old debuggers that were waiting to finally shutdown on the scene's thread.
  for (auto& ptr : debuggersToShutdown) {
    ptr->ShutdownOnSceneThread(this);
  }
  return debugger;
}

bool SceneImpl::IsRecording() const {
  return _recorder != nullptr;
}

void SceneImpl::StartRecording(
    std::string_view filePath,
    experimental::RecordingParams const& params,
    Error& error) {
  MOCHI_ERROR_RETURN(error);
  if (IsRecording()) {
    StopRecording();
  }

  // Attempt to open an HDF5 file for writing
  auto writer = CreateGroupWriterHDF5(filePath, error);
  MOCHI_ERROR_RETURN(error);

  // Compression may reduce file size, but the impact on performance has not been evaluated.
  // For now, we always disable compression.
  writer->SetCompression(GroupWriter::kNoCompression);

  // Create a SceneRecorder
  auto recorder = std::make_unique<SceneRecorder>(std::move(writer), *this, params);

  if (!recorder->IsOK()) {
    error = recorder->GetError().Copy();
    return;
  }

  // If we make it this far, then it should be OK to continue recording
  _recorder = std::move(recorder);
}

void SceneImpl::StopRecording() {
  _recorder.reset();
}

static void EnableLayerContactImpl(
    entt::registry& reg,
    std::string_view layerA,
    std::string_view layerB,
    bool enable,
    bool symmetric,
    Error& error) {
  MOCHI_ERROR_IF(layerA.empty() || layerB.empty(), error, "Layer names cannot be empty");
  MOCHI_ERROR_RETURN(error);

  auto& table = reg.ctx<CContactFilterTable>();
  auto a = GetOrAddContactLayerId(table, layerA);
  auto b = GetOrAddContactLayerId(table, layerB);
  bool changed = false;
  if (table.IsLayerContactEnabled(a, b) != enable) {
    table.EnableLayerContact(a, b, enable);
    changed = true;
  }
  if (symmetric && table.IsLayerContactEnabled(b, a) != enable) {
    table.EnableLayerContact(b, a, enable);
    changed = true;
  }

  // This is conservative. It would be sufficient to wake actors that have one of
  // the specified contact layers.
  if (changed) {
    sleep::WakeAll(reg);
  }
}

void SceneImpl::EnableLayerContactAsymmetric(
    std::string_view layerA,
    std::string_view layerB,
    bool enable,
    Error& error) {
  EnableLayerContactImpl(_registry, layerA, layerB, enable, false /*symmetric*/, error);
}

void SceneImpl::EnableLayerContactSymmetric(
    std::string_view layerA,
    std::string_view layerB,
    bool enable,
    Error& error) {
  EnableLayerContactImpl(_registry, layerA, layerB, enable, true /*symmetric*/, error);
}

bool SceneImpl::IsLayerContactEnabled(std::string_view layerA, std::string_view layerB) const {
  auto const& table = _registry.ctx<CContactFilterTable const>();
  auto a = GetContactLayerId(table, layerA);
  auto b = GetContactLayerId(table, layerB);
  return table.IsLayerContactEnabled(a, b);
}

int SceneImpl::GetNumContactLayers() const {
  auto const& table = _registry.ctx<CContactFilterTable const>();
  return isize(table.layerNameToId);
}

void SceneImpl::EnumerateContactLayerNames(
    std::function<void(std::string_view name)> const& callback) const {
  auto const& config = _registry.ctx<CContactFilterTable const>();
  for (auto const& [name, id] : config.layerNameToId) {
    callback(name);
  }
}

void SceneImpl::EnableActorContactAsymmetric(
    ActorHandle colliding,
    ActorHandle collider,
    bool enable,
    IncludeNestedActors includeNestedActors,
    Error& error) {
  MOCHI_ERROR_IF_NOT(
      IsValidIncludeNestedActors(includeNestedActors), error, "Invalid IncludeNestedActors.");
  MOCHI_ERROR_RETURN(error);

  MOCHI_FILO_STACK_ALLOCATOR(collidingAllocator, 64 * sizeof(ActorHandle));
  MOCHI_FILO_STACK_ALLOCATOR(colliderAllocator, 64 * sizeof(ActorHandle));
  DynamicArray<ActorHandle> collidingHandles(&collidingAllocator);
  DynamicArray<ActorHandle> colliderHandles(&colliderAllocator);
  CollectActorContactHandles(
      _registry, *this, colliding, includeNestedActors, collidingHandles, error);
  MOCHI_ERROR_RETURN(error);
  CollectActorContactHandles(
      _registry, *this, collider, includeNestedActors, colliderHandles, error);
  MOCHI_ERROR_RETURN(error);

  auto& table = _registry.ctx<CContactFilterTable>();
  for (auto collidingHandle : collidingHandles) {
    auto eColliding = GetEntity(_registry, collidingHandle, error);
    MOCHI_ERROR_RETURN(error);
    for (auto colliderHandle : colliderHandles) {
      auto eCollider = GetEntity(_registry, colliderHandle, error);
      MOCHI_ERROR_RETURN(error);
      if (table.IsEntityContactEnabled(eColliding, eCollider) != enable) {
        table.EnableEntityContact(eColliding, eCollider, enable);
        sleep::WakeUp(_registry, eColliding);
        sleep::WakeUp(_registry, eCollider);
      }
    }
  }
}

void SceneImpl::EnableActorContactSymmetric(
    ActorHandle actorA,
    ActorHandle actorB,
    bool enable,
    IncludeNestedActors includeNestedActors,
    Error& error) {
  EnableActorContactAsymmetric(actorA, actorB, enable, includeNestedActors, error);
  MOCHI_ERROR_RETURN(error);
  if (actorA == actorB) {
    return;
  }
  EnableActorContactAsymmetric(actorB, actorA, enable, includeNestedActors, error);
}

void SceneImpl::SetContactPairParamsOverride(
    ActorHandle actorA,
    ActorHandle actorB,
    ContactPairParamsOverride const& paramsOverride,
    Error& error) {
  MOCHI_ERROR_RETURN(error);
  ValidateContactPairParamsOverride(paramsOverride, error);
  MOCHI_ERROR_RETURN(error);

  entt::entity const entityA = GetEntity(_registry, actorA, error);
  entt::entity const entityB = GetEntity(_registry, actorB, error);
  MOCHI_ERROR_RETURN(error);
  MOCHI_ERROR_IF_NOT(
      ecs::Has<CContactParams>(_registry, entityA) && ecs::Has<CContactParams>(_registry, entityB),
      error,
      "Both actors must have contact parameters.");
  MOCHI_ERROR_RETURN(error);

  auto& table = _registry.ctx<CContactPairParamsOverrideTable>();
  if (auto const* existing = table.Find(entityA, entityB);
      existing && *existing == paramsOverride) {
    return; // No change
  }

  table.Set(entityA, entityB, paramsOverride);
  sleep::WakeUp(_registry, entityA);
  sleep::WakeUp(_registry, entityB);
}

void SceneImpl::ClearContactPairParamsOverride(
    ActorHandle actorA,
    ActorHandle actorB,
    Error& error) {
  MOCHI_ERROR_RETURN(error);
  entt::entity const entityA = GetEntity(_registry, actorA, error);
  entt::entity const entityB = GetEntity(_registry, actorB, error);
  MOCHI_ERROR_RETURN(error);

  auto& table = _registry.ctx<CContactPairParamsOverrideTable>();
  if (table.Find(entityA, entityB) == nullptr) {
    return; // No change
  }

  table.Clear(entityA, entityB);
  sleep::WakeUp(_registry, entityA);
  sleep::WakeUp(_registry, entityB);
}

bool SceneImpl::HasContactPairParamsOverride(ActorHandle actorA, ActorHandle actorB, Error& error)
    const {
  MOCHI_ERROR_RETURN(error, false);
  entt::entity const entityA = GetEntity(_registry, actorA, error);
  entt::entity const entityB = GetEntity(_registry, actorB, error);
  MOCHI_ERROR_RETURN(error, false);
  return _registry.ctx<CContactPairParamsOverrideTable const>().Find(entityA, entityB) != nullptr;
}

ContactPairParamsOverride SceneImpl::GetContactPairParamsOverride(
    ActorHandle actorA,
    ActorHandle actorB,
    Error& error) const {
  MOCHI_ERROR_RETURN(error, {});
  entt::entity const entityA = GetEntity(_registry, actorA, error);
  entt::entity const entityB = GetEntity(_registry, actorB, error);
  MOCHI_ERROR_RETURN(error, {});

  auto const* paramsOverride =
      _registry.ctx<CContactPairParamsOverrideTable const>().Find(entityA, entityB);
  MOCHI_ERROR_IF(paramsOverride == nullptr, error, "Contact pair has no parameter override.");
  MOCHI_ERROR_RETURN(error, {});
  return *paramsOverride;
}

void SceneImpl::RestoreStatePair(StateHandle curr, StateHandle prev, Error& err) {
  MOCHI_ERROR_RETURN(err);

  CSceneTime currTime;
  auto const currData = FindState(curr, err);
  capture::ReadCtxComponent(_registry, currData, currTime, err);
  MOCHI_ERROR_RETURN(err);
  double const timeStepSec = currTime.DeltaTime();
  MOCHI_ERROR_IF(
      !IsFinite(timeStepSec),
      err,
      "Quasistatic steps (infinite time step) are not supported in differentiable scenes.");
  MOCHI_ERROR_RETURN(err);
  real const dtCurrent = static_cast<real>(timeStepSec);
  MOCHI_ASSERT_VERBOSE(dtCurrent > 0_r, "Expected a positive backward transition dt.");

  // Set the previous state, excluding adjoints.
  SReflect::TypeId excludeAdjoints[] = {attribute::HasAdjoint::GetTypeId()};
  RestorePartialState(prev, /*releaseImmediately*/ false, excludeAdjoints, err);
  MOCHI_ERROR_RETURN(err);

  // Freeze inherited velocity construction steps before replay.
  auto& backPropStep = _registry.ctx<CBackPropagationStep>();
  _registry.clear<CVelocityConstructionStep>();
  bool const noProducerStep = _registry.ctx<CSceneStepCounter const>().value == 0;
  real const dtPrevious =
      noProducerStep ? 0_r : static_cast<real>(_registry.ctx<CSceneTime const>().DeltaTime());
  if (dtPrevious > 0_r && dtPrevious != dtCurrent) {
    _registry.view<CRigidVel<TimeStep::Current> const>().each(
        [&](entt::entity actor, auto const& velocity) {
          if (!velocity.value.IsVSymDirty()) {
            _registry.emplace<CVelocityConstructionStep>(actor, dtPrevious);
          }
        });
    _registry.view<CArticulatedJointVels<TimeStep::Current> const>().each(
        [&](entt::entity actor, auto const& velocities) {
          if (std::ranges::none_of(
                  velocities.value, [](auto const& velocity) { return velocity.IsVSymDirty(); })) {
            _registry.emplace<CVelocityConstructionStep>(actor, dtPrevious);
          }
        });
  }

  // Set the previous-step components.
  _registry.ctx<CSceneTime>().Advance(timeStepSec);
  PreStepEcs(_registry);

  // Set the current state (including start and end targets), excluding adjoints.
  RestorePartialState(curr, /*releaseImmediately*/ false, excludeAdjoints, err);
  MOCHI_ERROR_RETURN(err);
  backPropStep.stateOld = prev;
  backPropStep.dtCurrent = dtCurrent;
}

bool SceneImpl::IsContactEnabled(ActorHandle colliding, ActorHandle collider, Error& error) const {
  auto const eColliding = GetEntity(_registry, colliding, error);
  auto const eCollider = GetEntity(_registry, collider, error);
  MOCHI_ERROR_RETURN(error, false);

  // Actors without contact layer (e.g. links without a shape) are in the empty layer
  auto getLayer = [&](entt::entity e) {
    auto const* layer = ecs::TryGet<CContactLayer const>(_registry, e);
    return layer ? layer->id : ContactLayerId::None;
  };
  auto const& table = _registry.ctx<CContactFilterTable const>();
  return table.IsContactEnabled(eColliding, eCollider, getLayer(eColliding), getLayer(eCollider));
}

bool SceneImpl::IsActorContactEnabled(ActorHandle colliding, ActorHandle collider, Error& error)
    const {
  auto eColliding = GetEntity(_registry, colliding, error);
  auto eCollider = GetEntity(_registry, collider, error);
  MOCHI_ERROR_RETURN(error, false);

  auto const& table = _registry.ctx<CContactFilterTable>();
  return table.IsEntityContactEnabled(eColliding, eCollider);
}

experimental::DebugStats SceneImpl::GetDebugStats() const {
  return _lastDebugStats;
}

// The solver part of the improved convergence settings: no implicit normal force for dissipation,
// explicit normals, and a merit-based line search with at least one iteration.
static void ApplyImprovedConvergenceSolverDefaults(SolverParams& outParams) {
  outParams.experimentalEval.implicitNormalForceForDissipation = false;
  outParams.experimentalEval.explicitNormals = true;
  if (!LineSearchUsesMerit(outParams.nonLinearSolver.lineSearchType)) {
    outParams.nonLinearSolver.lineSearchType = LineSearchType::WolfeStrong;
  }
  outParams.nonLinearSolver.lineSearchMaxIter = Max(1, outParams.nonLinearSolver.lineSearchMaxIter);
}

// DiffSim's solver settings: the improved convergence settings, and DiffSim's deviations from
// Mochi's defaults, each with its reason. Mochi's other defaults apply, nonLinearSolver.absTol
// (1e-3) included.
static void ApplyDiffSimSolverDefaults(SolverParams& outParams) {
  ApplyImprovedConvergenceSolverDefaults(outParams);
  auto& nonLinear = outParams.nonLinearSolver;
  // Allows hard steps up to 15 Newton iterations instead of 4 (not measured yet).
  nonLinear.maxIter = 15;
  // Also stops a solve at 1e-10 of its initial residual (Mochi: off). It matters only with a
  // tightened absTol (not measured yet).
  nonLinear.relTol = 1e-10_r;
  // DiffSim stops the forward solve on the force residual of the island, because the gradient error
  // follows the residual force. The per-actor weighted mode measures accelerations, over-tightens
  // light bodies (stalls, rejected rollouts) and gives less accurate gradients at the same
  // tolerance.
  nonLinear.convergenceMode = NonLinearSolverConvergenceMode::Global;
  // Linear absolute tolerance 1e-10 instead of 1e-9 (not measured yet).
  outParams.linearSolver.absTol = 1e-10_r;
  // Exact saturation Hessians in the forward solve. Mochi fits those of contact friction and
  // constraint saturation (not measured yet).
  outParams.experimentalEval.fittedSaturationHessian = SaturationHessianParams::All(false);
}

void SceneImpl::ApplyImprovedConvergenceSettings(bool logWarnings) {
  // Set EnableNewtonEulerInertia(false).
  // Possibly log warning if value was non-default.
  ForEachActor([&](Actor* actor) {
    Error error;
    bool const hasNewtonEulerInertia = IsNewtonEulerInertiaEnabled(actor, error);
    if (error.IsOK() && hasNewtonEulerInertia) {
      if (logWarnings) {
        MOCHI_LOG_WARNING_ONCE("\nOverriding EnableNewtonEulerInertia(). Setting to false.");
      }
      EnableNewtonEulerInertia(actor, false, ErrorAssert{});
    }
  });

  // Possibly log warnings for the solver settings overridden below. explicitNormals = true is not
  // the default and is not warned about.
  auto solverParams = GetSolverParams();
  if (logWarnings && solverParams.experimentalEval.implicitNormalForceForDissipation) {
    MOCHI_LOG_WARNING_ONCE(
        "\nOverriding SolverParams.experimentalEval.implicitNormalForceForDissipation = true. Setting to false");
  }
  if (logWarnings && !LineSearchUsesMerit(solverParams.nonLinearSolver.lineSearchType)) {
    MOCHI_LOG_WARNING_ONCE(
        "\nOverriding SolverParams.nonLinearSolver.lineSearchType = LineSearchType::%s. Setting "
        "to LineSearchType::WolfeStrong.",
        SReflect::EnumToString(solverParams.nonLinearSolver.lineSearchType));
  }
  ApplyImprovedConvergenceSolverDefaults(solverParams);
  SetSolverParams(solverParams, ErrorAssert{});
}

// Errors if the scene breaks a differentiability requirement. MakeSceneDifferentiable calls it.
// Afterwards, eager guards keep the scene valid, so PrepareBackPropagate only checks it in verbose
// builds.
static void ValidateDifferentiableScene(SceneImpl const& scene, Error& error) {
  MOCHI_ERROR_RETURN(error);
  auto const& reg = scene.GetRegistry();

  // The adjoint keeps a single step of state history and treats the stage solution as the
  // step-end state, so backward Euler is the only supported integrator.
  MOCHI_ERROR_IF(
      reg.ctx<CSimulationParams const>().integrationMethod != IntegrationMethod::BackwardEuler,
      error,
      "Differentiable scenes require SolverParams.integrationMethod to be backward Euler.");
  MOCHI_ERROR_RETURN(error);

  // Static actors are always rigid (stand-alone or links), so the type rule covers them.
  scene.ForEachActor([&](Actor const* actor) {
    MOCHI_ERROR_RETURN(error);
    ActorType const type = actor->GetType();
    MOCHI_ERROR_IF(
        type != ActorType::Rigid && type != ActorType::Articulated,
        error,
        "Differentiable scenes only support rigid and articulated actors.");
    if (type == ActorType::Articulated) {
      articulated::compound::ValidateDifferentiabilitySupport(
          reg, GetEntity(reg, actor->GetHandle(), ErrorAssert{}), error);
    }
    MOCHI_ERROR_IF(
        !actor->GetBoundaryConditionDofIndices().empty(),
        error,
        "Dirichlet boundary conditions are not supported in differentiable scenes.");
  });
}

// Warns once about settings that reduce gradient accuracy. PrepareBackPropagate calls it, after
// MakeSceneDifferentiable has applied the improved convergence settings.
static void WarnIfNotDifferentiabilitySettings(entt::registry const& reg) {
  if constexpr (!MOCHI_USE_DOUBLE_PRECISION) {
    MOCHI_LOG_WARNING_ONCE(
        "\nGradients are unreliable in single precision. Use a double-precision build "
        "(MOCHI_USE_DOUBLE_PRECISION).");
  }
  if (!LineSearchUsesMerit(reg.ctx<CSimulationParams const>().nonLinearSolver.lineSearchType)) {
    MOCHI_LOG_WARNING_ONCE(
        "\nExpected a SolverParams.nonLinearSolver.lineSearchType that uses the merit, such as "
        "LineSearchType::WolfeStrong.");
  }
  auto const contactParams = reg.view<CContactParams const>();
  if (std::ranges::any_of(contactParams, [&](entt::entity e) {
        return !contactParams.get<CContactParams const>(e).frictionWithColliderNormal;
      })) {
    MOCHI_LOG_WARNING_ONCE("\nExpected ContactParams.frictionWithColliderNormal = true.");
  }
  if (!reg.view<TagUseNewtonEulerInertia const>().empty()) {
    MOCHI_LOG_WARNING_ONCE("\nExpected EnableNewtonEulerInertia(false).");
  }
}

void SceneImpl::ResetBackPropagation() {
  ecs::InvokeForEachGlobal(&ResetBackPropagationContainers, _registry);
  ecs::InvokeForEachGlobal(&ResetFrictionAnchorAdjoints, _registry);
  ecs::InvokeForEachGlobal(&ResetJointFrictionAnchorAdjoints, _registry);
  _registry.ctx<CBackPropagationStep>() = {};
  _registry.ctx<CBackPropagationPhase>() = {};
  _registry.set<TagDifferentiableSimulationNotStarted>();
  _registry.clear<CVelocityConstructionStep>();
}

void SceneImpl::PrepareBackPropagate(StateHandle stateNew, StateHandle stateOld, Error& error) {
  MOCHI_ERROR_RETURN(error);
  MOCHI_PROFILE_SCOPE();

  auto& phase = _registry.ctx<CBackPropagationPhase>().value;
  MOCHI_ERROR_IF(
      phase == BackPropagationPhase::Prepared,
      error,
      "PrepareBackPropagate was called twice. Call BackPropagate or ResetBackPropagation first.");
  FindState(stateNew, error);
  FindState(stateOld, error);
  MOCHI_ERROR_RETURN(error);
#if MOCHI_ASSERT_VERBOSE_ENABLED
  // Unreachable: SetSolverParams, actor creation, the boundary-condition setters and
  // MakeSceneDifferentiable keep a differentiable scene valid.
  ValidateDifferentiableScene(*this, ErrorAssert{});
#endif
  MOCHI_DEFER({
    if (phase != BackPropagationPhase::Prepared) {
      _registry.clear<CVelocityConstructionStep>();
      phase = BackPropagationPhase::Idle;
    }
  });

  // Enforce scheduler binding to this thread, for parallel work.
  ScopedSchedulerBinding schedulerBinding(this);

  RestoreStatePair(stateNew, stateOld, error);
  MOCHI_ERROR_RETURN(error);

  auto anchorAdjoints = _registry.view<
      CDiffFrictionAnchorGrad<AnchorSet::Pending> const,
      CFrictionAnchors<AnchorSet::Pending> const>();
  for (auto [e, pendingGrad, pendingAnchors] : anchorAdjoints.each()) {
    MOCHI_ERROR_IF(
        !pendingGrad.grads.empty() && pendingGrad.grads.size() != pendingAnchors.anchors.size(),
        error,
        "Friction anchor adjoints do not match the recorded post-step state. "
        "ResetBackPropagation before starting a new forward rollout.");
    MOCHI_ERROR_RETURN(error);
  }
  auto jointAnchors = _registry.view<
      CArticulatedJointFrictionParams const,
      CArticulatedJointFrictionAnchors const,
      CArticulatedReducedPose<TimeStep::Current> const>();
  for (auto [e, frictionParams, anchors, pose] : jointAnchors.each()) {
    MOCHI_ERROR_IF(
        articulated::HasDryFriction(frictionParams) && anchors.value.Rows() != pose.value.Rows(),
        error,
        "The recorded post-step state has no joint friction anchors: capture it right after a step, "
        "before setting joint positions.");
    MOCHI_ERROR_RETURN(error);
  }

  WarnIfNotDifferentiabilitySettings(_registry);
  PrepareBackPropagation(_registry);
  phase = BackPropagationPhase::Prepared;
}

void SceneImpl::BackPropagate(Error& error) {
  MOCHI_ERROR_RETURN(error);
  MOCHI_PROFILE_SCOPE();

  Timer totalBackPropTimer;

  auto& phase = _registry.ctx<CBackPropagationPhase>().value;
  MOCHI_ERROR_IF_NOT(
      phase == BackPropagationPhase::Prepared,
      error,
      "PrepareBackPropagate must be called before BackPropagate.");
  MOCHI_ERROR_RETURN(error);
  MOCHI_DEFER({
    _registry.clear<CVelocityConstructionStep>();
    phase = error.IsOK() ? BackPropagationPhase::Propagated : BackPropagationPhase::Idle;
  });

  // Validate that the old state is still available
  StateHandle stateOld = _registry.ctx<CBackPropagationStep>().stateOld;
  FindState(stateOld, error);
  MOCHI_ERROR_RETURN(error);

  // Dynamic stand-alone rigid and articulated actors, the ones with a state adjoint. The per-actor
  // passes below are too cheap to parallelize.
  auto const actors = _registry.view<CDiffStateGrad>();

  // Enforce scheduler binding to this thread, for parallel work.
  ScopedSchedulerBinding schedulerBinding(this);

  // Process the rigid current and previous contact force adjoints.
  AccumulateContactForceAdjoints(_registry);
  // Back-propagate through the friction anchor update; adds to the contact adjoints above.
  AccumulateFrictionAnchorAdjoints(_registry);

  // Add to the pose adjoint the projected derived-step adjoint. Store in CDiffContainerState.
  // λq_k += λΔx_k * ∂Δx_k/∂x_k * ∂x_k/∂q_k; with ∂Δx_k/∂x_k = I
  // Also add the contact-force adjoints wrt the current state.
  real const dtCurrent = _registry.ctx<CBackPropagationStep const>().dtCurrent;
  real const invDtCurrent = 1_r / dtCurrent;
  for (entt::entity e : actors) {
    auto& derivedStepGrad = ecs::Get<CDiffDerivedVelGrad>(_registry, e).value;
    derivedStepGrad *= invDtCurrent;
    AsView(ecs::Get<CDiffContainerDerivedState>(_registry, e)) = derivedStepGrad;

    ecs::TryInvokeOnEntity(rigid::ProjectDerivedStateGradient, _registry, e);
    ecs::TryInvokeOnEntity(articulated::compound::ProjectDerivedStateGradient, _registry, e);
    ecs::TryInvokeOnEntity<ecs::policy::AllowReadWriteSameComponent>(
        articulated::compound::ProjectContactForceAdjoints<GradTarget::Current>, _registry, e);

    auto container = AsView(ecs::Get<CDiffContainerState>(_registry, e));
    container += ecs::Get<CDiffStateGrad const>(_registry, e).value;
    container += ecs::Get<CDiffContactGrad<GradTarget::Current> const>(_registry, e);
  }

  // Perform back-propagation solve (linear solve for z and gradient assembly):
  // - CDiffContainerState stores z * ∂r_k/∂q_{k-1}
  // - CDiffContainerDerivedState stores z * ∂r_k/∂Δx_{k-1}
  Timer timer;
  BackPropagationSolve(_registry);
  auto& backPropStats = _registry.ctx<CBackPropagationSceneStats>();
  backPropStats.solveDurationSec = ToSeconds(timer.GetElapsed());

  // Uses the solve's adjoint and the step's contacts and poses, so it must precede restoring the
  // old state.
  PropagateFrictionAnchorAdjoints(_registry);
  ecs::InvokeForEachGlobal(
      &articulated::compound::AccumulateJointFrictionAnchorSolveAdjoints, _registry);

  // Update the adjoints from the solve results.
  // λΔx_{k-1} = z * ∂r_k/∂Δx_{k-1}
  // λq_{k-1} = z * ∂r_k/∂q_{k-1} + λΔx_k * ∂Δx_k/∂x_{k-1} * ∂x_{k-1}/∂q_{k-1}
  // The operation λΔx_k * ∂Δx_k/∂x_{k-1} * ∂x_{k-1}/∂q_{k-1} requires 3 steps:
  // 1. Shift λΔx_k ⇐ λΔx_k * ∂Δx_k/∂x_{k-1}
  for (entt::entity e : actors) {
    // Swap: container gets the accumulated adjoint (for shift), accumulated gets the solve result.
    ColumnVector<real>& derivedStateContainer = ecs::Get<CDiffContainerDerivedState>(_registry, e);
    std::swap(derivedStateContainer, ecs::Get<CDiffDerivedVelGrad>(_registry, e).value);

    ecs::TryInvokeOnEntity(rigid::ShiftDerivedStateGradient, _registry, e);
    ecs::TryInvokeOnEntity(articulated::compound::ShiftDerivedStateGradient, _registry, e);

    ecs::Get<CDiffStateGrad>(_registry, e).value =
        ecs::Get<CDiffContainerState const>(_registry, e);
  }

  // 2. Restore state q_{k-1} (to get the correct Jacobian for projection), but not adjoints or
  // step-used Active anchors. Active [A,C] remains beside old Pending [A,B,C] for the reverse drop.
  SReflect::TypeId excludeOldState[] = {
      attribute::HasAdjoint::GetTypeId(), attribute::PreserveOnOldStateRestore::GetTypeId()};
  RestorePartialState(stateOld, /*releaseImmediately*/ false, excludeOldState, error);
  MOCHI_ERROR_RETURN(error);
  ecs::InvokeForEachGlobal(&ReverseFrictionAnchorDropAdjoints, _registry);
  ecs::InvokeForEachGlobal(&articulated::compound::HandOffJointFrictionAnchorAdjoints, _registry);
  // Then restore the old Active anchors too, so that the scene is left in the old state.
  if (AllowsElastoPlasticFriction(_registry.ctx<CSimulationParams const>())) {
    SReflect::TypeId excludeAdjoints[] = {attribute::HasAdjoint::GetTypeId()};
    RestorePartialState(stateOld, /*releaseImmediately*/ false, excludeAdjoints, error);
    MOCHI_ERROR_RETURN(error);
  }

  // 3. Project and add λq_{k-1} += λΔx_k * ∂x_{k-1}/∂q_{k-1}
  // Also add the contact-force adjoints wrt the previous state.
  for (entt::entity e : actors) {
    ecs::TryInvokeOnEntity(rigid::ProjectDerivedStateGradient, _registry, e);
    ecs::TryInvokeOnEntity(articulated::compound::ProjectDerivedStateGradient, _registry, e);
    ecs::TryInvokeOnEntity<ecs::policy::AllowReadWriteSameComponent>(
        articulated::compound::ProjectContactForceAdjoints<GradTarget::Previous>, _registry, e);

    auto stateGrad = AsView(ecs::Get<CDiffStateGrad>(_registry, e).value);
    stateGrad += ecs::Get<CDiffContainerState const>(_registry, e);
    stateGrad += ecs::Get<CDiffContactGrad<GradTarget::Previous> const>(_registry, e);

    // Convert λΔx_{k-1} from step space back to the velocity dual kept between backward calls.
    ecs::Get<CDiffDerivedVelGrad>(_registry, e).value *= dtCurrent;
  }
  backPropStats.totalDurationSec = ToSeconds(totalBackPropTimer.GetElapsed());
  ComputeAggregateBackPropSolverSceneStats(_registry, backPropStats);
}

#define MOCHI_DESTROY_AND_RETURN_IF_ERROR()            \
  if (!error.IsOK()) {                                 \
    if (ecs::Has<TagArticulatedActor>(_registry, e)) { \
      DestroyActorEntity(*this, _registry, e);         \
    } else {                                           \
      _registry.destroy(e);                            \
    }                                                  \
  }                                                    \
  MOCHI_ERROR_RETURN(error, {});

Actor* SceneImpl::CreateRigidActorImpl(
    RigidActorParams const& params,
    bool isArticulatedLink,
    bool useContact,
    std::shared_ptr<Shape const> shapePtr,
    Error& error) {
  MOCHI_ERROR_RETURN(error, {});
  ScopedSchedulerBinding schedulerBinding(this);

  MOCHI_ERROR_IF(
      (isArticulatedLink || params.isStatic) && params.linearVelocity,
      error,
      "Static actors and articulated links do not allow initial velocity");
  MOCHI_ERROR_IF(
      (isArticulatedLink || params.isStatic) && params.angularVelocity,
      error,
      "Static actors and articulated links do not allow initial velocity");
  MOCHI_ERROR_RETURN(error, {});

  // Create an ECS entity
  entt::entity e = _registry.create();
  ActorHandle newHandle = GetActorHandle(e, GetHandle());

  // Create an implementation of mochi::Actor to satisfy the public interface
  _registry.emplace<CActorInterface>(e, CreateActorInterface(_registry, e, this));

  // Add all the other components without the help of the virtual API pointer
  InitRigidActor(_registry, e, params, isArticulatedLink, useContact, shapePtr, error);
  MOCHI_DESTROY_AND_RETURN_IF_ERROR();
  if (params.renderModel.has_value()) {
    _registry.emplace<CRenderModel>(e, *params.renderModel);
  }

  // Initialization specific to a differentiable scene
  if (!params.isStatic && _registry.try_ctx<TagDifferentiableScene>()) {
    InitDifferentiableRigidActor(_registry, e, isArticulatedLink);
  }

  ++_numActors;
  if (!params.isStatic) {
    // Must be in an island to simulate
    island::CreateForActor(_registry, e);
  } else {
    // Wake actors near the new static actor.
    sleep::WakeUp(_registry, e);
  }
  _registry.emplace<TagFullyInitialized>(e);
  ValidateNewActorComposition(e);
  return GetActor(newHandle);
}

Actor* SceneImpl::CreateRigidActor(RigidActorParams const& params, Error& error) {
  MOCHI_ERROR_RETURN(error, {});

  // Get the shape
  auto shapePtr = _context->GetShapeSharedPtr(params.shape);
  MOCHI_ERROR_IF_NOT(shapePtr, error, "Invalid ShapeHandle");
  MOCHI_ERROR_RETURN(error, {});

  return CreateRigidActorImpl(
      params, false /*isArticulatedLink*/, true /*useContact*/, shapePtr, error);
}

Actor* SceneImpl::CreateSoftActorImpl(
    SoftActorParams const& params,
    ExperimentalSoftActorParams const& experimentalParams,
    bool isNestedSoft,
    std::shared_ptr<TetrahedralMeshShape const> shapePtr,
    Error& error) {
  MOCHI_ERROR_IF(
      !MOCHI_ENABLE_ROM_ACTORS && experimentalParams.rom.has_value(),
      error,
      "ROM actor creation is not supported in this build. To enable, define MOCHI_ENABLE_ROM_ACTORS=1");
  MOCHI_ERROR_IF(
      !MOCHI_ENABLE_DEEP_FLOW_ACTORS && experimentalParams.flow.IsValid(),
      error,
      "Deep Flow actor creation is not supported in this build. To enable, define MOCHI_ENABLE_DEEP_FLOW_ACTORS=1");
  MOCHI_ERROR_IF(
      isNestedSoft && experimentalParams.rom &&
          experimentalParams.rom->romProjectionStrategy ==
              experimental::RomProjectionStrategy::ElementLevelProjection,
      error,
      "Nested soft ROM actors require actor-level projection.");
  // TODO: Nested soft colliders ignore the skeleton's posing.
  MOCHI_ERROR_IF(
      isNestedSoft && experimentalParams.colliderType != ColliderType::None,
      error,
      "Nested soft actors do not support colliders. ColliderType must be ColliderType::None.");
  MOCHI_ERROR_IF(
      _registry.try_ctx<TagDifferentiableScene>(),
      error,
      "Differentiable scenes only support rigid and articulated actors.");
  MOCHI_ERROR_RETURN(error, {});
  ScopedSchedulerBinding schedulerBinding(this);

  // Create an ECS entity
  entt::entity e = _registry.create();
  ActorHandle newHandle = GetActorHandle(e, GetHandle());

  // Initialize it as a soft actor
  bool const useContact = !isNestedSoft;
  std::shared_ptr<DeepFlowShape const> flow = std::dynamic_pointer_cast<DeepFlowShape const>(
      _context->GetShapeSharedPtr(experimentalParams.flow));
  InitSoftActor(
      _registry, e, params, experimentalParams, useContact, isNestedSoft, shapePtr, flow, error);
  MOCHI_DESTROY_AND_RETURN_IF_ERROR();

  // If necessary, initialize ROM actor
  if (experimentalParams.rom) {
    bool const hasExternalRigidDofs = isNestedSoft;
    rom::InitSoftActorRom(
        _registry, e, *experimentalParams.rom, shapePtr, flow, hasExternalRigidDofs, error);
    MOCHI_DESTROY_AND_RETURN_IF_ERROR();
  }

  // Create an implementation of mochi::Actor to satisfy the public interface
  _registry.emplace<CActorInterface>(e, CreateActorInterface(_registry, e, this));

  island::CreateForActor(_registry, e); // Must be in an island to simulate
  _registry.emplace<TagFullyInitialized>(e);
  ValidateNewActorComposition(e);
  ++_numActors;
  return GetActor(newHandle);
}

Actor* SceneImpl::CreateShellActorImpl(
    ShellActorParams const& params,
    std::shared_ptr<TriangularMeshShape const> shapePtr,
    Error& error) {
  MOCHI_ERROR_IF(
      _registry.try_ctx<TagDifferentiableScene>(),
      error,
      "Differentiable scenes only support rigid and articulated actors.");
  MOCHI_ERROR_RETURN(error, {})
  ScopedSchedulerBinding schedulerBinding(this);

  // Create an ECS entity
  entt::entity e = _registry.create();
  ActorHandle newHandle = GetActorHandle(e, GetHandle());

  InitShellActor(_registry, e, params, shapePtr, error);
  MOCHI_DESTROY_AND_RETURN_IF_ERROR();

  // Create an implementation of mochi::Actor to satisfy the public interface
  _registry.emplace<CActorInterface>(e, CreateActorInterface(_registry, e, this));

  island::CreateForActor(_registry, e); // Must be in an island to simulate
  _registry.emplace<TagFullyInitialized>(e);
  ValidateNewActorComposition(e);
  ++_numActors;
  return GetActor(newHandle);
}

Actor* SceneImpl::CreateRodActorImpl(
    RodActorParams const& params,
    std::shared_ptr<PolylineShape const> shapePtr,
    Error& error) {
  MOCHI_ERROR_IF(
      _registry.try_ctx<TagDifferentiableScene>(),
      error,
      "Differentiable scenes only support rigid and articulated actors.");
  MOCHI_ERROR_RETURN(error, {})
  ScopedSchedulerBinding schedulerBinding(this);

  entt::entity e = _registry.create();
  SceneHandle sceneHandle = GetHandle();
  ActorHandle newHandle = GetActorHandle(e, sceneHandle);

  InitRodActor(_registry, e, params, shapePtr, error);
  MOCHI_DESTROY_AND_RETURN_IF_ERROR();

  _registry.emplace<CActorInterface>(e, CreateActorInterface(_registry, e, this));

  island::CreateForActor(_registry, e);
  _registry.emplace<TagFullyInitialized>(e);
  ValidateNewActorComposition(e);
  ++_numActors;
  return GetActor(newHandle);
}

Actor* SceneImpl::CreateSoftActor(SoftActorParams const& params, Error& error) {
  // Use the experimental API as the common code path.
  return experimental::CreateSoftActor(this, params, {}, error);
}

// Experimental API
Actor* mochi::experimental::CreateSoftActor(
    Scene* scene,
    SoftActorParams const& params,
    ExperimentalSoftActorParams const& experimentalParams,
    Error& error) {
  MOCHI_PROFILE_SCOPE();
  MOCHI_ERROR_IF(!scene, error, "Invalid scene");
  MOCHI_ERROR_RETURN(error, {});
  auto* sceneImpl = assert_cast<SceneImpl*>(scene);
  auto* contextImpl = assert_cast<ContextImpl*>(sceneImpl->GetContext());

  // A tetrahedral mesh is required
  auto shapePtr = std::dynamic_pointer_cast<TetrahedralMeshShape const>(
      contextImpl->GetShapeSharedPtr(params.shape));
  MOCHI_ERROR_IF_NOT(shapePtr, error, "Cannot create actor. Requires a TetrahedralMeshShape.");
  MOCHI_ERROR_RETURN(error, {});

  return sceneImpl->CreateSoftActorImpl(
      params, experimentalParams, /* isNestedSoft */ false, shapePtr, error);
}

// Store skin params that are consumed during InitSkinMesh and cannot be recovered afterward.
static void StoreSkinDataForExport(
    entt::registry& reg,
    Actor const* actor,
    std::optional<ArticulatedSkinParams> const& params) {
  if (!params) {
    return;
  }
  auto e = GetEntity(reg, actor->GetHandle(), ErrorAssert{});
  auto& skinExport = reg.emplace<CArticulatedSkinExportParams>(e);
  skinExport.boundaryElementType = params->boundaryElementType;
  skinExport.boundarySubsampling = params->boundarySubsampling;
}

// If the user did not provide a parent actor name, then pretend it is "unnamed_articulation", so
// that all link names follow the same "parent_name/link_name" convention.
[[nodiscard]] static std::string GetNestedActorParentName(std::string_view parentActorName) {
  return std::string(parentActorName.empty() ? "unnamed_articulation" : parentActorName);
}

static void ReserveNestedActorLocalName(
    std::unordered_set<std::string>& usedLocalNames,
    std::string_view name,
    Error& error) {
  MOCHI_ERROR_IF(name.empty(), error, "Nested actor local name must be non-empty.");
  MOCHI_ERROR_RETURN(error);
  MOCHI_ERROR_IF(
      HasInvalidNestedActorNameCharacter(name),
      error,
      "Nested actor local name must not contain '/', '\\', or embedded NUL characters.");
  MOCHI_ERROR_RETURN(error);
  MOCHI_ERROR_IF(
      !usedLocalNames.insert(std::string(name)).second,
      error,
      "Duplicate nested actor local name.");
}

static void AutoCorrectNestedSoftActorNames(SoftSkinnedActorParams& params) {
  std::unordered_set<std::string> usedLocalNames;
  for (auto const& link : params.skeletonParams.links) {
    MOCHI_ASSERT(!link.name.empty(), "Expected skeleton link names to be autocorrected first.");
    usedLocalNames.insert(std::string(link.name));
  }

  for (auto const& softParams : params.softParams) {
    std::string_view const softName = softParams.name;
    if (softName.empty()) {
      continue;
    }
    usedLocalNames.insert(std::string(softName));
  }

  for (int i = 0; i < isize(params.softParams); ++i) {
    auto& name = params.softParams[i].name;
    if (!name.empty()) {
      continue;
    }

    std::string candidate = Format("soft_%d", i);
    if (usedLocalNames.count(candidate) != 0) {
      for (int n = 0;; ++n) {
        candidate = Format("soft_%d", n);
        if (usedLocalNames.count(candidate) == 0) {
          break;
        }
      }
    }
    name = candidate;
    usedLocalNames.insert(std::move(candidate));
  }
}

// Validate that every entry of @p entries names a link in @p linkNames, is non-empty, and carries
// no reserved characters. @p linkNames is any container keyed by link local name (set or map).
// Shared by every params field that references links by name.
//
// A macro rather than a function because MOCHI_ERROR_SET concatenates string literals, so the field
// name must be part of the literal at the call site for the message to stay specific. Only the
// first error sticks (SetFirstError), so the caller checks @p error once afterwards.
#define MOCHI_VALIDATE_LINK_NAME_REFS(entries, linkNames, fieldLiteral, error)                \
  for (auto const& mochiLinkNameEntry : (entries)) {                                          \
    std::string_view const mochiLinkName = mochiLinkNameEntry;                                \
    MOCHI_ERROR_IF(mochiLinkName.empty(), error, fieldLiteral " entries must be non-empty."); \
    MOCHI_ERROR_IF(                                                                           \
        HasInvalidNestedActorNameCharacter(mochiLinkName),                                    \
        error,                                                                                \
        fieldLiteral " entries must not contain '/', '\\', or embedded NUL characters.");     \
    MOCHI_ERROR_IF(                                                                           \
        (linkNames).count(mochiLinkName) == 0,                                                \
        error,                                                                                \
        fieldLiteral " entry does not match any skeleton link local name.");                  \
  }

// Reserve a unique nested-actor local name for every skeleton link and nested soft actor.
static void ValidateSoftSkinnedNestedActorNames(
    SoftSkinnedActorParams const& params,
    Error& error) {
  MOCHI_ERROR_RETURN(error);

  std::unordered_set<std::string> usedLocalNames;
  for (auto const& link : params.skeletonParams.links) {
    ReserveNestedActorLocalName(usedLocalNames, std::string_view(link.name), error);
    MOCHI_ERROR_RETURN(error);
  }

  for (auto const& softParams : params.softParams) {
    ReserveNestedActorLocalName(usedLocalNames, softParams.name, error);
    MOCHI_ERROR_RETURN(error);
  }
}

// Validate NestedSoftActorParams::link against the skeleton's link local names.
static void ValidateNestedSoftLinks(SoftSkinnedActorParams const& params, Error& error) {
  MOCHI_ERROR_RETURN(error);
  std::unordered_set<std::string_view> linkLocalNames;
  linkLocalNames.reserve(params.skeletonParams.links.size());
  for (auto const& link : params.skeletonParams.links) {
    linkLocalNames.insert(std::string_view(link.name));
  }
  DynamicArray<std::string_view> links;
  for (auto const& soft : params.softParams) {
    if (!soft.link.empty()) {
      links.push_back(soft.link);
    }
  }
  MOCHI_VALIDATE_LINK_NAME_REFS(links, linkLocalNames, "NestedSoftActorParams::link", error);
  MOCHI_ERROR_RETURN(error);
}

static void ValidateNestedSoftEnergyModes(NestedSoftActorParams const& soft, Error& error) {
  MOCHI_ERROR_RETURN(error);
  MOCHI_ERROR_IF(
      soft.hasGravity && soft.gravityMode == EnergyPoseMode::Unposed,
      error,
      "Nested soft actors do not support unposed gravity.");
  MOCHI_ERROR_IF_NOT(
      soft.hasGravity || soft.hasInertia || soft.hasStress,
      error,
      "Each nested soft actor must have at least one energy term enabled.");
}

static void ValidateAndAutoCorrect(SoftSkinnedActorParams& params, Error& error) {
  MOCHI_ERROR_RETURN(error);
  MOCHI_ERROR_IF(
      params.softParams.empty(),
      error,
      "SoftSkinnedActorParams::softParams must contain at least one soft actor.");
  MOCHI_ERROR_RETURN(error);

  // Auto-correct before validating: name validation depends on the auto-assigned/corrected skeleton
  // link and nested soft actor names.
  AutoCorrect(params.skeletonParams, error);
  MOCHI_ERROR_RETURN(error);
  AutoCorrectNestedSoftActorNames(params);

  Validate(params.skeletonParams, error);
  MOCHI_ERROR_RETURN(error);
  ValidateSoftSkinnedNestedActorNames(params, error);
  MOCHI_ERROR_RETURN(error);
  ValidateNestedSoftLinks(params, error);
  for (auto const& soft : params.softParams) {
    ValidateNestedSoftEnergyModes(soft, error);
  }
  MOCHI_ERROR_RETURN(error);

  // Nested soft actor shapes must be defined directly in the articulated actor's reference frame,
  // so their worldFromLocal must be identity: a non-identity transform would introduce a spurious
  // offset that breaks attachment. Reject meaningfully non-identity transforms, then snap the rest
  // to exact identity so downstream skinning can rely on exact equality.
  for (auto& softParams : params.softParams) {
    MOCHI_ERROR_IF(
        !NearEqual(softParams.worldFromLocal, TransformRT::Identity()),
        error,
        "SoftActorParams::worldFromLocal must be identity for nested soft actors of a "
        "soft-skinned actor; the soft actor's shape must be defined directly in the articulated "
        "actor's reference frame.");
    MOCHI_ERROR_RETURN(error);
    softParams.worldFromLocal = TransformRT::Identity();
  }
}

// Experimental API
Actor* mochi::experimental::CreateSoftSkinnedActor(
    Scene* scene,
    SoftSkinnedActorParams const& params,
    experimental::ExperimentalSoftSkinnedActorParams const& experimentalParams,
    Error& error) {
  MOCHI_ERROR_IF(!scene, error, "Null scene pointer.");
  MOCHI_ERROR_RETURN(error, nullptr);
  auto* sceneImpl = assert_cast<SceneImpl*>(scene);
  MOCHI_ERROR_IF(
      sceneImpl->GetRegistry().try_ctx<TagDifferentiableScene>(),
      error,
      "Differentiable scenes only support rigid and articulated actors.");
  MOCHI_ERROR_RETURN(error, nullptr);

  auto paramsCopy = params;
  ValidateAndAutoCorrect(paramsCopy, error);
  MOCHI_ERROR_RETURN(error, nullptr);

  // Build the articulated skeleton shape from the params.
  auto articulatedShapePtr = GetArticulatedShape(paramsCopy.skeletonParams, error);
  MOCHI_ERROR_RETURN(error, nullptr);

  Actor* newActor = sceneImpl->CreateSoftSkinnedActorImpl(
      paramsCopy, experimentalParams, std::move(articulatedShapePtr), error);
  MOCHI_ERROR_RETURN(error, nullptr);

  StoreSkinDataForExport(sceneImpl->GetRegistry(), newActor, paramsCopy.skeletonParams.skin);

  return newActor;
}

Actor* SceneImpl::CreateSoftSkinnedActor(SoftSkinnedActorParams const& params, Error& error) {
  // Share code with the experimental API
  return experimental::CreateSoftSkinnedActor(this, params, {}, error);
}

Actor* SceneImpl::CreateRodActor(RodActorParams const& params, Error& error) {
  MOCHI_PROFILE_SCOPE();
  MOCHI_ERROR_RETURN(error, {});

  // A polyline mesh is required
  auto shapePtr = std::dynamic_pointer_cast<PolylineShape const>(
      assert_cast<ContextImpl*>(GetContext())->GetShapeSharedPtr(params.shape));
  MOCHI_ERROR_IF_NOT(shapePtr, error, "Cannot create actor. Requires a PolylineShape.");
  MOCHI_ERROR_RETURN(error, {});

  return CreateRodActorImpl(params, shapePtr, error);
}

Actor* SceneImpl::CreateShellActor(ShellActorParams const& params, Error& error) {
  MOCHI_PROFILE_SCOPE();
  MOCHI_ERROR_RETURN(error, {});

  // A tri mesh is required
  auto shapePtr = std::dynamic_pointer_cast<TriangularMeshShape const>(
      assert_cast<ContextImpl*>(GetContext())->GetShapeSharedPtr(params.shape));
  MOCHI_ERROR_IF_NOT(shapePtr, error, "Cannot create actor. Requires a TriangularMeshShape.");
  MOCHI_ERROR_RETURN(error, {});

  return CreateShellActorImpl(params, shapePtr, error);
}

static std::vector<bool> IdentifyStaticLinks(ArticulatedBodyShape const* shape) {
  MOCHI_ASSERT(shape != nullptr, "Invalid shape");
  auto const& jointTypes = shape->GetJointsData()->jointTypes;
  auto const& parents = *shape->GetBoneParents();
  std::vector<bool> isStatic(parents.size());
  for (int i = 0; i < parents.size(); ++i) {
    // A link is static if its joint is hard and it has no parent or its parent is static
    bool isStaticParent = parents[i] == -1 ? true : isStatic[parents[i]];
    isStatic[i] = isStaticParent && jointTypes[i] == ArticulatedJointType::Hard;
  }
  return isStatic;
}

// Disable contact between the actors of a new articulated actor whose contact is disabled by
// default (see articulated::compound::CollectDefaultNoContactPairs). The table is written directly:
// the new actor's island is awake, and tagging its static links already woke their surroundings.
static void DisableDefaultContacts(entt::registry& reg, ActorHandle actor) {
  auto const pairs = articulated::compound::CollectDefaultNoContactPairs(
      reg, GetEntity(reg, actor, ErrorAssert{}));
  auto& table = reg.ctx<CContactFilterTable>();
  for (auto const& [entityA, entityB] : pairs) {
    table.EnableEntityContact(entityA, entityB, /*enable*/ false);
    table.EnableEntityContact(entityB, entityA, /*enable*/ false);
  }
}

void SceneImpl::CreateArticulatedLinkActorsImpl(
    std::string_view parentActorName,
    Span<ArticulatedLinkParams const> params,
    std::shared_ptr<ArticulatedBodyShape const> shapePtr,
    TransformRT const& rootTransform,
    Span<ActorHandle> outLinks,
    Span<ShapeHandle> outLinkShapes,
    Error& error) {
  MOCHI_ERROR_IF(!shapePtr, error, "Requires an articulated shape");
  MOCHI_ERROR_RETURN(error);

  auto const& transforms = shapePtr->GetBoneData()->restRootFromBone;
  auto const& names = shapePtr->GetBoneData()->boneNames;
  MOCHI_ASSERT(
      transforms.size() == names.size(),
      "Bone data arrays should be equal length for any ArticulatedBodyShape that was created successfully.");
  int const numLinks = isize(transforms);
  MOCHI_ASSERT(numLinks > 0, "Every ArticulatedBodyShape should have at least one link");

  MOCHI_ERROR_IF(
      isize(params) != numLinks,
      error,
      "Incorrect number of link params. Expected one per link in the articulated shape.");
  MOCHI_ERROR_IF(
      isize(outLinks) != numLinks,
      error,
      "Output array is the wrong length. Expected one entry per link.");
  MOCHI_ERROR_IF(
      isize(outLinkShapes) != numLinks,
      error,
      "Output shape array is the wrong length. Expected one entry per link.");
  MOCHI_ERROR_RETURN(error);

  std::string const parentName = GetNestedActorParentName(parentActorName);

  // Create link actors. Disable contact for static actors.
  auto const isStatic = IdentifyStaticLinks(shapePtr.get());
  for (int i = 0; i < numLinks; ++i) {
    auto const& link = params[i];
    outLinkShapes[i] = link.shape;

    // Configure rigid params for this link. The link name comes from the shape's bone names, not
    // from the link params, matching how the articulated shape is built.
    RigidActorParams linkParams;
    linkParams.layer = link.layer;
    linkParams.colliderType = link.colliderType;
    linkParams.isStatic = false;
    linkParams.contact = link.contact;
    linkParams.hasGravity = link.hasGravity;
    linkParams.density = link.density;
    linkParams.mass = link.mass;
    linkParams.centerOfMass = link.centerOfMass;
    linkParams.momentOfInertia = link.momentOfInertia;
    linkParams.boundaryElementType = link.boundaryElementType;
    linkParams.boundarySubsampling = link.boundarySubsampling;
    linkParams.renderModel = link.renderModel;
    linkParams.worldFromLocal = rootTransform * transforms[i];

    // Name formatting
    std::string_view childNameView = names[i];
    std::string childName =
        childNameView.empty() ? Format("link_%d", i) : std::string(childNameView);
    linkParams.name = Format("%s/%s", parentName.c_str(), childName.c_str());

    bool useContactLink = link.isColliding && !isStatic[i];

    auto linkShapePtr = _context->GetShapeSharedPtr(link.shape);
    MOCHI_ERROR_IF(
        link.shape.IsValid() && !linkShapePtr,
        error,
        "Articulated link shape must be empty or refer to an existing ShapeHandle in this Context.");
    MOCHI_ERROR_RETURN(error);

    // Create actor and assign to output vector
    Actor* actor = CreateRigidActorImpl(
        linkParams, true /*isArticulatedLink*/, useContactLink, linkShapePtr, error);
    if (actor) {
      outLinks[i] = actor->GetHandle();
    }
    MOCHI_ERROR_RETURN(error);
  }
}

void SceneImpl::CreateArticulatedActorJointLimitsImpl(
    entt::entity e,
    ArticulatedActorParams const& params,
    std::shared_ptr<ArticulatedBodyShape const> shape,
    Error& error) {
  MOCHI_ERROR_RETURN(error);

  // Emplace the joint-limits component
  auto& constraints = _registry.emplace<CArticulatedJointLimits>(e);

  // Return if there are no limits
  auto const* jointsData = shape->GetJointsData();
  if (jointsData->jointMinLimits.empty()) {
    return;
  }

  // Limit stiffness/damping come from the active joints, which are index-aligned with params.joints
  // (cycle joints carry type Cycle and do not support joint limits).
  int const numJoints = isize(params.joints);

  // Traverse joint data and create constraints
  constraints.reserve(numJoints);
  for (int i = 0; i < numJoints; i++) {
    auto const& type = jointsData->jointTypes[i];
    Real3 const minLimit = jointsData->jointMinLimits[i];
    Real3 const maxLimit = jointsData->jointMaxLimits[i];
    if ((minLimit == -kInf3) && (maxLimit == kInf3)) {
      continue; // No limits
    }

    switch (type) {
      case ArticulatedJointType::Free:
      case ArticulatedJointType::Hard:
        // These joint types do not use joint limits
        continue;

      case ArticulatedJointType::Spherical: {
        // This is a 3D rotation joint. Define a 3D rotation range constraint.
        Articulated3dRotationRangeConstraintParams dofRangeParams;
        dofRangeParams.actor = GetActorHandle(e, GetHandle());
        dofRangeParams.minValues = minLimit;
        dofRangeParams.maxValues = maxLimit;
        dofRangeParams.jointIndex = i;
        dofRangeParams.stiffness = params.joints[i].limitStiffness;
        dofRangeParams.damping = params.joints[i].limitDamping;

        // Create constraint
        auto* constraint =
            CreateArticulated3dRotationRangeConstraint(dofRangeParams, ErrorAssert{});
        ecs::Get<CConstraintInfo>(_registry, GetEntityUnchecked(constraint->GetHandle()))
            .isActorOwned = true;
        constraints.emplace_back(constraint);
      } break;

      case ArticulatedJointType::Prismatic: // Fallthrough
      case ArticulatedJointType::Revolute: {
        // Compute axis-aligned limits, necessary for 1D joints
        Real3 const& axis = jointsData->jointAxes[i];
        real minValue = minLimit == -kInf3 ? -kInf : Dot(axis, minLimit);
        real maxValue = maxLimit == kInf3 ? kInf : Dot(axis, maxLimit);
        if (minValue > maxValue) {
          std::swap(minValue, maxValue); // Possibly swap, e.g. if the axis is negative
        }

        // TODO[T261627106] - Historically both positive infinity and negative infinity were
        // used to signal "no limit". Similarly, a mix of finite and non-finite values within
        // a Real3 would result in a NaN dot product, which was silently ignored. The new
        // parameter validation code is stricter, so we should be able to turn this into an
        // error once the old articulated shape files are removed.
        if (!IsFinite(minValue) && !IsFinite(maxValue)) {
          continue;
        } else {
          if (!IsFinite(minValue)) {
            minValue = -kInf;
          }
          if (!IsFinite(maxValue)) {
            maxValue = kInf;
          }
        }

        ArticulatedSingleDofRangeConstraintParams dofRangeParams;
        dofRangeParams.actor = GetActorHandle(e, GetHandle());
        dofRangeParams.minValue = minValue;
        dofRangeParams.maxValue = maxValue;
        dofRangeParams.jointIndex = i;
        dofRangeParams.dofIndex = 0;
        dofRangeParams.stiffness = params.joints[i].limitStiffness;
        dofRangeParams.damping = params.joints[i].limitDamping;

        // Create constraint
        auto* constraint = CreateArticulatedSingleDofRangeConstraint(dofRangeParams, ErrorAssert{});
        ecs::Get<CConstraintInfo>(_registry, GetEntityUnchecked(constraint->GetHandle()))
            .isActorOwned = true;
        constraints.emplace_back(constraint);
      } break;

      case ArticulatedJointType::Cycle: // Fallthrough
      case ArticulatedJointType::Count: // Fallthrough
      default:
        static_assert(
            static_cast<int>(ArticulatedJointType::Count) == 6,
            "Please update this code if you add a new joint type");
        MOCHI_ERROR_SET(error, "Invalid articulated joint type");
        return;
    }
  }
}

void SceneImpl::CreateArticulatedActorCycleJointsImpl(
    ArticulatedActorParams const& params,
    std::shared_ptr<ArticulatedBodyShape const> shape,
    entt::entity articulatedActorEntity,
    Span<ActorHandle const> links,
    Error& error) {
  MOCHI_ERROR_RETURN(error);

  auto const& children = shape->GetJointsData()->jointsChildLinks;
  auto const& parents = shape->GetJointsData()->jointsParentLinks;
  auto const& jointFromChildLink = shape->GetJointsData()->jointFromChildLink;
  auto const& restTxs = shape->GetBoneData()->restRootFromBone;

  // The active joints are index-aligned with the links; the passive (cycle) joints follow them and
  // are index-aligned with params.cycles.
  int const numLinks = isize(links);
  int const numCycles = isize(children) - numLinks;
  MOCHI_ERROR_IF(numCycles < 0, error, "Array size mismatch");
  MOCHI_ERROR_RETURN(error);
  if (numCycles > 0) {
    auto& constraints = _registry.emplace<CArticulatedCycleJoints>(articulatedActorEntity);
    constraints.reserve(numCycles);
    for (int i = numLinks; i < isize(children); ++i) {
      auto const parent = parents[i];
      auto const child = children[i];
      auto const& parentTx = restTxs[parent];
      auto const& childTx = restTxs[child];
      RigidSphericalJointConstraintParams jointParams;
      jointParams.actorA = links[parent];
      jointParams.actorB = links[child];
      Real3 const jointPos = Invert(jointFromChildLink[i]).GetTranslation();
      jointParams.localPosA = parentTx.TransformPointInverse(childTx.TransformPoint(jointPos));
      jointParams.localPosB = jointPos;
      jointParams.stiffness = params.cycles[i - numLinks].stiffness;
      auto* newConstraint = CreateRigidSphericalJointConstraint(jointParams, error);
      MOCHI_ERROR_RETURN(error);
      ecs::Get<CConstraintInfo>(_registry, GetEntityUnchecked(newConstraint->GetHandle()))
          .isActorOwned = true;
      constraints.push_back(newConstraint->GetHandle());
    }
  }
}

// Returns nullptr without setting `error` when `handle` is invalid (i.e. no skin shape was
// requested). A non-null handle that fails validation sets `error` and returns nullptr.
static std::shared_ptr<Shape const>
ResolveSkinShape(ContextImpl const* context, ShapeHandle handle, Error& error) {
  MOCHI_ERROR_RETURN(error, nullptr);
  if (!handle.IsValid()) {
    return nullptr;
  }
  auto shape = context->GetShapeSharedPtr(handle);
  MOCHI_ERROR_IF_NOT(shape, error, "Invalid skin shape handle.");
  MOCHI_ERROR_RETURN(error, nullptr);
  auto const* tetShape = dynamic_cast<TetrahedralMeshShape const*>(shape.get());
  auto const* triShape = dynamic_cast<TriangularMeshShape const*>(shape.get());
  MOCHI_ERROR_IF_NOT(
      tetShape || triShape,
      error,
      "Skin shape must be a TetrahedralMeshShape or TriangularMeshShape.");
  MOCHI_ERROR_RETURN(error, nullptr);
  MOCHI_ERROR_IF_NOT(
      shape->GetMeshSkinning() != nullptr,
      error,
      "Skin shape must contain skinning data (per-node weights and link indices).");
  SimplicialMesh const& mesh =
      tetShape ? static_cast<SimplicialMesh const&>(*tetShape->GetMesh()) : *triShape->GetMesh();
  MOCHI_ERROR_IF(
      mesh.GetNumActiveNodes() != mesh.GetNumNodes(),
      error,
      "Skin mesh must not contain nodes that are unreferenced by its elements.");
  MOCHI_ERROR_RETURN(error, nullptr);
  return shape;
}

Actor* SceneImpl::CreateArticulatedActorImpl(
    ArticulatedActorParams const& params,
    bool useContact,
    std::shared_ptr<ArticulatedBodyShape const> shapePtr,
    Span<ActorHandle const> links,
    std::shared_ptr<Shape const> skinShape,
    Error& error) {
  MOCHI_ERROR_RETURN(error, nullptr);
  ScopedSchedulerBinding schedulerBinding(this);

  // Create an ECS entity
  entt::entity e = _registry.create();

  // Create an implementation of mochi::Actor to satisfy the public interface
  _registry.emplace<CActorInterface>(e, CreateActorInterface(_registry, e, this));

  // Initialize articulated body actor.
  articulated::compound::InitArticulatedBodyActor(
      _registry, e, params, useContact, shapePtr, skinShape, links, error);
  MOCHI_DESTROY_AND_RETURN_IF_ERROR();

  // Add cycle joints (for closed kinematic chains)
  CreateArticulatedActorCycleJointsImpl(params, shapePtr, e, links, error);
  MOCHI_DESTROY_AND_RETURN_IF_ERROR();

  // Add joint limits
  CreateArticulatedActorJointLimitsImpl(e, params, shapePtr, error);
  MOCHI_DESTROY_AND_RETURN_IF_ERROR();

  // Tag static links, once initialized and added to compounds and islands.
  auto const isStatic = IdentifyStaticLinks(shapePtr.get());
  for (auto i = 0; i < links.size(); ++i) {
    if (isStatic[i]) {
      auto link = GetEntity(_registry, links[i], error);
      _registry.emplace_or_replace<TagStaticActor>(link);
      sleep::WakeUp(_registry, link); // Wake islands near this static actor
    }
  }

  // Initialization specific to a differentiable scene
  if (_registry.try_ctx<TagDifferentiableScene>()) {
    articulated::compound::InitDifferentiableActor(_registry, e, error);
    MOCHI_DESTROY_AND_RETURN_IF_ERROR();
  }

  ++_numActors;
  _registry.emplace<TagFullyInitialized>(e); // Do this last
  ValidateNewActorComposition(e);
  return GetActor(GetActorHandle(e, GetHandle()));
}

#undef MOCHI_VALIDATE_LINK_NAME_REFS

Actor* SceneImpl::CreateArticulatedActorImpl(
    ArticulatedActorParams const& params,
    std::shared_ptr<ArticulatedBodyShape const> shapePtr,
    Error& error) {
  MOCHI_ERROR_RETURN(error, nullptr);

  ShapeHandle const skinHandle = params.skin.has_value() ? params.skin->shape : ShapeHandle{};
  auto skinShape = ResolveSkinShape(_context, skinHandle, error);
  MOCHI_ERROR_RETURN(error, nullptr);

  // ResolveSkinShape returns null without an error only for an invalid handle. Skin params without
  // a shape describe a skin that cannot exist, and would silently discard every other skin setting,
  // so reject them rather than ignoring them.
  MOCHI_ERROR_IF(
      params.skin.has_value() && skinShape == nullptr,
      error,
      "ArticulatedSkinParams::shape must be a valid shape handle when a skin is provided.");
  MOCHI_ERROR_RETURN(error, nullptr);

  // A zero-DOF articulated actor (every joint Hard/weld, so reducedDofsDim == 0) is a static welded
  // structure with nothing to solve. A skin adds considerable complexity and is not handled.
  if (skinShape != nullptr) {
    int const reducedDofsDim = articulated::GetReducedDofsSize(shapePtr->GetJointsData()->dofInfo);
    MOCHI_ERROR_IF(
        reducedDofsDim == 0,
        error,
        "A zero-DOF articulated actor (all joints are Hard) cannot have a skin.");
    MOCHI_ERROR_RETURN(error, nullptr);
  }

  // Create link actors from the articulated link params.
  DynamicArray<ActorHandle> links(shapePtr->GetNumBones());
  DynamicArray<ShapeHandle> linkShapes(shapePtr->GetNumBones());
  ScopedActorCreationRollback actorRollback(*this);
  CreateArticulatedLinkActorsImpl(
      params.name, params.links, shapePtr, params.worldFromRoot, links, linkShapes, error);
  for (auto link : links) {
    actorRollback.Add(link);
  }
  MOCHI_ERROR_RETURN(error, {});

  // Create the articulated body actor
  Actor* actor =
      CreateArticulatedActorImpl(params, /* useContact */ true, shapePtr, links, skinShape, error);
  if (actor) {
    actorRollback.ReplaceWithOwner(actor->GetHandle());
  }
  MOCHI_ERROR_RETURN(error, {});

  // Disable the default contacts between adjacent actors, and between the skin and the links (see
  // articulated::compound::CollectDefaultNoContactPairs).
  DisableDefaultContacts(_registry, actor->GetHandle());
  actorRollback.Release();
  return actor;
}

Actor* SceneImpl::CreateArticulatedActor(ArticulatedActorParams const& params, Error& error) {
  MOCHI_ERROR_RETURN(error, nullptr);
  if (_registry.try_ctx<TagDifferentiableScene>()) {
    articulated::compound::ValidateDifferentiabilitySupport(params, error);
    MOCHI_ERROR_RETURN(error, nullptr);
  }

  auto paramsCopy = params;
  AutoCorrect(paramsCopy, error);
  Validate(paramsCopy, error);
  MOCHI_ERROR_RETURN(error, nullptr);

  // Build the articulated shape from the params.
  auto shapePtr = GetArticulatedShape(paramsCopy, error);
  Actor* newActor = CreateArticulatedActorImpl(paramsCopy, shapePtr, error);
  MOCHI_ERROR_RETURN(error, nullptr);

  StoreSkinDataForExport(_registry, newActor, paramsCopy.skin);

  return newActor;
}

// The index of each nested soft actor's NestedSoftActorParams::link in @p links, or kSentinelIndex.
static DynamicArray<int> FindNestedSoftLinks(
    Span<ArticulatedLinkParams const> links,
    Span<NestedSoftActorParams const> softParams) {
  DynamicArray<int> outLinks(softParams.size(), kSentinelIndex);
  for (int i = 0; i < isize(softParams); ++i) {
    if (!softParams[i].link.empty()) {
      auto const it = std::ranges::find_if(links, [&](ArticulatedLinkParams const& link) {
        return link.name == softParams[i].link;
      });
      MOCHI_ASSERT(it != links.end(), "Validated by ValidateNestedSoftLinks.");
      outLinks[i] = StaticCast<int>(it - links.begin());
    }
  }
  return outLinks;
}

// Whether the skinning data of @p shape moves it rigidly with @p skeleton: every bone with a
// non-zero weight is in one group of links welded together by Hard joints. The skinning data must
// be valid for @p skeleton (see model::ValidateSkinning).
static bool IsSkinnedRigidly(
    TetrahedralMeshShape const& shape,
    ArticulatedBodyShape const& skeleton) {
  auto const& skinning = *shape.GetMeshSkinning();
  auto const& parents = *skeleton.GetBoneParents();
  auto const& jointTypes = skeleton.GetJointsData()->jointTypes;
  std::optional<int> group; // the first link of the group
  for (int i = 0; i < isize(skinning.weights); ++i) {
    int bone = skinning.indices[i];
    if (skinning.weights[i] == 0_r) {
      continue;
    }
    while (jointTypes[bone] == ArticulatedJointType::Hard && parents[bone] >= 0) {
      bone = parents[bone];
    }
    if (group && *group != bone) {
      return false;
    }
    group = bone;
  }
  MOCHI_ASSERT_VERBOSE(group.has_value(), "Valid skinning gives each node a non-zero weight.");
  return true;
}

// Replace the Default energy modes of @p soft (see NestedSoftActorParams).
static void ResolveNestedSoftEnergyModes(NestedSoftActorParams& soft, bool movesRigidly) {
  auto resolve = [](EnergyPoseMode& mode, EnergyPoseMode defaultMode) {
    mode = mode == EnergyPoseMode::Default ? defaultMode : mode;
  };
  resolve(soft.stressMode, movesRigidly ? EnergyPoseMode::Unposed : EnergyPoseMode::Posed);
  resolve(soft.inertiaMode, EnergyPoseMode::Posed);
  resolve(soft.gravityMode, EnergyPoseMode::Posed);
}

// The links that skin a constrained node of @p shape, sorted.
static DynamicArray<int> FindConstrainedNodeLinks(TetrahedralMeshShape const& shape) {
  DynamicArray<int> links;
  auto const& skinning = shape.GetMeshSkinning();
  auto const& constrainedNodes = shape.GetMeshConstrainedNodes();
  if (!skinning || !constrainedNodes) {
    return links;
  }
  int const k = skinning->weightsPerNode;
  for (int const node : constrainedNodes->constrainedNodes) {
    for (int i = node * k; i < (node + 1) * k; ++i) {
      if (skinning->weights[i] != 0_r && !Contains(links, skinning->indices[i])) {
        links.push_back(skinning->indices[i]);
      }
    }
  }
  std::ranges::sort(links);
  return links;
}

// Return a TetrahedralMeshShape which is identical to the source shape, except that it has new
// SkinningData.
static std::shared_ptr<TetrahedralMeshShape const> CreateDuplicateShapeWithSkinning(
    std::shared_ptr<TetrahedralMeshShape const> srcShape,
    SkinningData skinning,
    Error& error) {
  MOCHI_ERROR_IF(!srcShape, error, "Requires a tetrahedral mesh shape");
  MOCHI_ERROR_RETURN(error, {});

  // If a GridSdf was requested on demand (not loaded from file), then it might still be pending.
  // Wait for it to complete so that we can share the same shared_ptr<GridSdf const>.
  srcShape->GetGridSdfSemaphore().Wait();

  // Combine the new skinning data with a copy of the rest of the data from the source
  // shape. Most fields are of the form std::shared_ptr<T const> so those are shallow copies.
  return std::make_shared<TetrahedralMeshShape>(
      srcShape->GetMesh(),
      std::make_shared<SkinningData const>(std::move(skinning)),
      srcShape->GetMeshConstrainedNodes(),
      srcShape->GetMeshBlending(),
      srcShape->GetVisualMesh(),
      srcShape->GetVisualEmbedding(),
      srcShape->GetContactSkin(),
      srcShape->GetContactSkinEmbedding(),
      srcShape->GetGridSdf(),
      srcShape->GetRomData(), // Deep copy
      srcShape->GetSampleMeshes(), // Deep copy
      srcShape->GetBoundingSphereHierarchies(), // Deep copy
      srcShape->GetSoftMaterialParamsField());
}

// Whether node @p nodeA of @p a and node @p nodeB of @p b have the same (index, weight) influences
// with a non-zero weight, in order. Zero-weight influences do not change skinning, so meshes
// skinned with different influence counts can match.
static bool
HaveSameNonZeroInfluences(SkinningData const& a, int nodeA, SkinningData const& b, int nodeB) {
  int i = nodeA * a.weightsPerNode;
  int j = nodeB * b.weightsPerNode;
  int const endI = i + a.weightsPerNode;
  int const endJ = j + b.weightsPerNode;
  for (;; ++i, ++j) {
    while (i < endI && a.weights[i] == 0_r) {
      ++i;
    }
    while (j < endJ && b.weights[j] == 0_r) {
      ++j;
    }
    if (i == endI || j == endJ) {
      return i == endI && j == endJ;
    }
    if (a.indices[i] != b.indices[j] || a.weights[i] != b.weights[j]) {
      return false;
    }
  }
}

static void ValidateBlendedVertexConsistency(
    Shape const& blendedShape,
    Span<NestedSoftActorParams const> softParams,
    Span<std::shared_ptr<TetrahedralMeshShape const> const> softShapes,
    Error& error) {
  MOCHI_ERROR_RETURN(error);

  auto const& blending = blendedShape.GetMeshBlending();
  if (!blending) {
    return;
  }
  auto const& targetMesh = blendedShape.GetSurfaceMesh();
  auto const& targetSkinning = blendedShape.GetMeshSkinning();
  MOCHI_ERROR_IF_NOT(targetMesh, error, "Blended skin shape carries no mesh data.");
  MOCHI_ERROR_IF_NOT(targetSkinning, error, "Blended skin shape carries no skinning data.");
  MOCHI_ERROR_RETURN(error);

  auto const targetCoordinates = targetMesh->GetNodeCoordinates();
  // Composed bots bake the skin and the nested soft actors along different float paths, so
  // blended rest positions are compared within a few single-precision ulps (the models' precision)
  // of the skin's extent, not the coordinate's, which a bake can reach by subtracting large values.
  constexpr real kBlendedRestUlps = 4_r;
  real extent = 0_r;
  for (Real3 const& x : targetCoordinates) {
    extent = Max(extent, Abs(x[0]), Abs(x[1]), Abs(x[2]));
  }
  real const restTolerance = kBlendedRestUlps * std::numeric_limits<float>::epsilon() * extent;
  for (int softIndex = 0; softIndex < isize(softShapes); ++softIndex) {
    auto const& softName = softParams[softIndex].name;
    auto const blendingIt = blending->perSourceShapeData.find(softName);
    if (blendingIt == blending->perSourceShapeData.end()) {
      continue;
    }

    auto const& sourceShape = *softShapes[softIndex];
    auto const sourceCoordinates = sourceShape.GetMesh()->GetNodeCoordinates();
    auto const& sourceSkinning = sourceShape.GetMeshSkinning();
    auto const& sourceBlending = blendingIt->second;
    int const numTargetVertices = isize(targetCoordinates);

    for (int targetVertex = 0; targetVertex < numTargetVertices; ++targetVertex) {
      if (sourceBlending.weights[targetVertex] == 0_r) {
        continue;
      }

      int const sourceVertex = sourceBlending.indices[targetVertex];
      if (sourceVertex < 0 || sourceVertex >= isize(sourceCoordinates)) {
        MOCHI_LOG_ERROR(
            "Skin vertex %d is blended with node %d of nested soft actor \"%s\", which has %d nodes.",
            targetVertex,
            sourceVertex,
            softName.c_str(),
            isize(sourceCoordinates));
        MOCHI_ERROR_SET(error, "Nested soft actor has an out-of-range blended source vertex");
        return;
      }
      Real3 const offset = targetCoordinates[targetVertex] - sourceCoordinates[sourceVertex];
      if (Max(Abs(offset[0]), Abs(offset[1]), Abs(offset[2])) > restTolerance) {
        MOCHI_LOG_ERROR(
            "Skin vertex %d and node %d of nested soft actor \"%s\" have different rest positions.",
            targetVertex,
            sourceVertex,
            softName.c_str());
        MOCHI_ERROR_SET(
            error, "Nested soft actor has blended vertices with different rest positions");
        return;
      }
      if (!HaveSameNonZeroInfluences(
              *targetSkinning, targetVertex, *sourceSkinning, sourceVertex)) {
        MOCHI_LOG_ERROR(
            "Skin vertex %d and node %d of nested soft actor \"%s\" have different skinning.",
            targetVertex,
            sourceVertex,
            softName.c_str());
        MOCHI_ERROR_SET(
            error, "Nested soft actor has blended vertices with different ordered skinning");
        return;
      }
    }
  }
}

Actor* SceneImpl::CreateSoftSkinnedActorImpl(
    SoftSkinnedActorParams const& params,
    experimental::ExperimentalSoftSkinnedActorParams const& experimentalParams,
    std::shared_ptr<ArticulatedBodyShape const> articulatedShapePtr,
    Error& error) {
  MOCHI_ERROR_RETURN(error, {});
  ScopedSchedulerBinding schedulerBinding(this);

  // Validate experimental params size
  int const numSoftActors = isize(params.softParams);
  bool const hasExperimentalParams = !experimentalParams.softParams.empty();
  MOCHI_ERROR_IF(
      hasExperimentalParams && isize(experimentalParams.softParams) != numSoftActors,
      error,
      "Unexpected number of experimental soft actor params. Expected one for each soft actor or zero.");
  MOCHI_ERROR_RETURN(error, {});

  // Get the articulated shape pointer
  MOCHI_ERROR_IF_NOT(articulatedShapePtr, error, "Invalid articulated shape.");
  MOCHI_ERROR_RETURN(error, {});

  // A soft-skinned (or blended) actor deforms its soft bodies with the skeleton through the joint
  // Jacobian. A zero-DOF skeleton (every joint Hard/weld, so reducedDofsDim == 0) provides no such
  // coupling, so this combination is not supported. Reject it explicitly at creation.
  MOCHI_ERROR_IF(
      articulated::GetReducedDofsSize(articulatedShapePtr->GetJointsData()->dofInfo) == 0,
      error,
      "A soft-skinned actor cannot be bound to a zero-DOF skeleton (all joints are Hard).");
  MOCHI_ERROR_RETURN(error, {});

  // If provided, get the blended mesh shape; a tetrahedral or triangular mesh shape.
  auto const& skeletonParams = params.skeletonParams;
  ShapeHandle const blendedHandle =
      skeletonParams.skin.has_value() ? skeletonParams.skin->shape : ShapeHandle{};
  auto blendedShapePtr = ResolveSkinShape(_context, blendedHandle, error);
  MOCHI_ERROR_RETURN(error, {});
  // Do not pass subsampling settings if there's no blended surface
  MOCHI_ERROR_IF(
      skeletonParams.skin.has_value() && skeletonParams.skin->boundarySubsampling.has_value() &&
          !blendedShapePtr,
      error,
      "Do not pass skin subsampling settings to non-blended soft skinned actor");
  MOCHI_ERROR_RETURN(error, {});

  // Get the soft-actor shapes
  DynamicArray<std::shared_ptr<TetrahedralMeshShape const>> softShapes;
  softShapes.reserve(numSoftActors);
  for (int i = 0; i < numSoftActors; ++i) {
    auto softShapePtr = std::dynamic_pointer_cast<TetrahedralMeshShape const>(
        _context->GetShapeSharedPtr(params.softParams[i].shape));
    MOCHI_ERROR_IF_NOT(softShapePtr, error, "Invalid soft shape.");
    MOCHI_ERROR_RETURN(error, {});
    auto const& constrainedNodes = softShapePtr->GetMeshConstrainedNodes();
    MOCHI_ERROR_IF(
        !(hasExperimentalParams && experimentalParams.softParams[i].rom) &&
            (!constrainedNodes || constrainedNodes->constrainedNodes.empty()),
        error,
        "The shape of a nested soft actor without ROM must have constrained nodes.");
    MOCHI_ERROR_RETURN(error, {});
    softShapes.emplace_back(softShapePtr);
  }

  // Skin each soft shape with a link by it alone, and resolve the energy modes.
  auto const softLinks = FindNestedSoftLinks(skeletonParams.links, params.softParams);
  DynamicArray<NestedSoftActorParams> resolvedParams = params.softParams;
  for (int i = 0; i < numSoftActors; ++i) {
    if (softLinks[i] != kSentinelIndex) {
      SkinningData skinning;
      int const numNodes = softShapes[i]->GetMesh()->GetNumNodes();
      skinning.weightsPerNode = 1;
      skinning.weights.resize(numNodes, 1_r);
      skinning.indices.resize(numNodes, softLinks[i]);

      // Create a new TetrahedralMeshShape which is identical to the original, except for the new
      // SkinningData.
      softShapes[i] = CreateDuplicateShapeWithSkinning(softShapes[i], std::move(skinning), error);
      MOCHI_ERROR_RETURN(error, {});
    }
    auto const& skinning = softShapes[i]->GetMeshSkinning();
    MOCHI_ERROR_IF_NOT(
        skinning,
        error,
        "A nested soft actor's shape must contain skinning data unless it has a link.");
    MOCHI_ERROR_RETURN(error, {});
    model::ValidateSkinning(
        *skinning,
        softShapes[i]->GetMesh()->GetNumNodes(),
        articulatedShapePtr->GetNumBones(),
        error);
    MOCHI_ERROR_RETURN(error, {});
    ResolveNestedSoftEnergyModes(
        resolvedParams[i], IsSkinnedRigidly(*softShapes[i], *articulatedShapePtr));
  }

  if (blendedShapePtr) {
    ValidateBlendedVertexConsistency(
        *blendedShapePtr, MakeConstSpan(params.softParams), softShapes, error);
    MOCHI_ERROR_RETURN(error, {});
  }

  // Create bone actors. Their names will be formatted like "skeletonName/linkName".
  DynamicArray<ActorHandle> links(articulatedShapePtr->GetNumBones());
  DynamicArray<ShapeHandle> linkShapes(articulatedShapePtr->GetNumBones());
  ScopedActorCreationRollback actorRollback(*this);
  CreateArticulatedLinkActorsImpl(
      skeletonParams.name,
      skeletonParams.links,
      articulatedShapePtr,
      skeletonParams.worldFromRoot,
      links,
      linkShapes,
      error);
  for (auto link : links) {
    actorRollback.Add(link);
  }
  MOCHI_ERROR_RETURN(error, {});

  // Create the articulated body. If there's blending, skin the blended surface.
  Actor* skeletonActor = CreateArticulatedActorImpl(
      skeletonParams,
      /* useContact */ false,
      articulatedShapePtr,
      links,
      blendedShapePtr,
      error);
  if (skeletonActor) {
    actorRollback.ReplaceWithOwner(skeletonActor->GetHandle());
  }
  MOCHI_ERROR_RETURN(error, {});

  // Create the soft actors
  std::string const softParentName = GetNestedActorParentName(skeletonActor->GetName());
  DynamicArray<ActorHandle> softActors(numSoftActors);
  for (int i = 0; i < numSoftActors; ++i) {
    // The soft actor evaluates the unposed terms; the posed ones are added by
    // skinned::InitSkinnedActor.
    SoftActorParams unposedParams = resolvedParams[i];
    unposedParams.hasGravity = false;
    unposedParams.hasInertia &= resolvedParams[i].inertiaMode == EnergyPoseMode::Unposed;
    unposedParams.hasStress &= resolvedParams[i].stressMode == EnergyPoseMode::Unposed;

    // Nested soft actors get slash-separated names, just like the nested link actors.
    unposedParams.name = Format("%s/%s", softParentName.c_str(), unposedParams.name.c_str());

    // Use experimental params if provided, otherwise use empty experimental params.
    auto experimentalSoftParams =
        hasExperimentalParams ? experimentalParams.softParams[i] : ExperimentalSoftActorParams{};

    // Make sure recentering is disabled.
    experimentalSoftParams.useRecentering = false;

    Actor* softActor = CreateSoftActorImpl(
        unposedParams, experimentalSoftParams, /* isNestedSoft */ true, softShapes[i], error);
    if (softActor) {
      softActors[i] = softActor->GetHandle();
      actorRollback.Add(softActors[i]);
    }
    MOCHI_ERROR_RETURN(error, {});
  }

  // Once attached, the skeleton destroys its nested soft actors with itself, so it is the only
  // rollback root needed.
  auto const skeletonEntity = GetEntity(_registry, skeletonActor->GetHandle(), ErrorAssert{});
  blended::AttachNestedSoftActors(_registry, skeletonEntity, softActors);
  actorRollback.ReplaceWithOwner(skeletonActor->GetHandle());

  // Initialize the nested soft actor components. The entities are the same as the soft actors.
  for (int i = 0; i < numSoftActors; ++i) {
    auto entity = GetEntity(_registry, softActors[i], error);
    skinned::InitSkinnedActor(
        _registry, entity, resolvedParams[i], resolvedParams[i].isColliding, error);
    MOCHI_ERROR_RETURN(error, {});
  }

  blended::InitBlendedActor(_registry, skeletonEntity, skeletonParams, blendedShapePtr, error);
  MOCHI_ERROR_RETURN(error, {});

  // Store the links, which define default contacts and are exported
  for (int i = 0; i < numSoftActors; ++i) {
    entt::entity const softEntity = GetEntity(_registry, softActors[i], ErrorAssert{});
    if (softLinks[i] != kSentinelIndex) {
      _registry.emplace<CNestedSoftLink>(softEntity, softLinks[i]);
    } else {
      _registry.emplace<CNestedSoftConstrainedNodeLinks>(
          softEntity, FindConstrainedNodeLinks(*softShapes[i]));
    }
  }

  // Disable the default contacts between adjacent actors, and between the skin and the links (see
  // articulated::compound::CollectDefaultNoContactPairs).
  DisableDefaultContacts(_registry, skeletonActor->GetHandle());

  // Return the skeleton actor
  actorRollback.Release();
  return skeletonActor;
}

void SceneImpl::DestroyActor(Actor* actor) {
  if (actor) {
    DestroyActor(actor->GetHandle());
  }
}

void SceneImpl::DestroyActor(ActorHandle actorHandle) {
  if (!actorHandle.IsValid()) {
    return;
  }
  if (!ActorHandleBelongsToScene(actorHandle, GetHandle())) {
    MOCHI_LOG_WARNING(
        "Ignoring attempt to destroy an actor using an ActorHandle from a different scene.");
    return;
  }

  entt::entity e = GetEntityUnchecked(actorHandle);
  if (!_registry.valid(e)) {
    // Nothing to destroy, not a valid entity anymore.
    return;
  }

  if (GetActor(actorHandle) == nullptr) {
    // Handle value does not encode an actor type.
    return;
  }

  MOCHI_ASSERT(
      (!ecs::Has<TagCompoundActor>(_registry, e) && !ecs::Has<CGroupMembers>(_registry, e)) ||
          ecs::Has<TagArticulatedActor>(_registry, e),
      "Non-articulated compounds must not be accessible through the public API.");

  // Nested actors cannot be destroyed individually: the user must destroy their articulated actor
  // instead, which detaches them before destroying them. This only warns because the user may be
  // destroying all of their actors in any order.
  if (ecs::HasAll<TagArticulatedLinkActor, CGroupMemberInfo>(_registry, e) ||
      ecs::HasAll<TagNestedSoftActor, CSkinnedComposition>(_registry, e)) {
    MOCHI_LOG_WARNING(
        "Nested actors cannot be destroyed individually. Please destroy the entire articulated actor instead.");
    return;
  }

  MOCHI_ASSERT(_numActors >= 1);
  --_numActors;
  DestroyActorEntity(*this, _registry, e);
}

Actor* SceneImpl::GetActor(ActorHandle actor) {
  if (!actor.IsValid()) {
    return nullptr;
  }
  if (!ActorHandleBelongsToScene(actor, GetHandle())) {
    MOCHI_LOG_WARNING(
        "Ignoring attempt to get an actor using an ActorHandle from a different scene.");
    return nullptr;
  }
  entt::entity e = GetEntityUnchecked(actor); // We'll check it ourselves
  if (_registry.valid(e)) {
    auto* api = ecs::TryGet<CActorInterface>(_registry, e);
    if (api) {
      return api->ptr.get();
    }
  }
  return nullptr;
}

Actor const* SceneImpl::GetActor(ActorHandle actor) const {
  return const_cast<SceneImpl*>(this)->GetActor(actor); // Share code with the non-const overload
}

Constraint* SceneImpl::CreateConstraintImpl(
    std::function<void(entt::registry&, entt::entity, Error&)> const& init,
    Error& error) {
  MOCHI_ERROR_RETURN(error, {});

  // Create an ECS entity
  entt::entity e = _registry.create();
  ConstraintHandle newHandle = GetConstraintHandle(e, GetHandle());

  // Create an implementation of mochi::Constraint to satisfy the public interface
  _registry.emplace<CConstraintInterface>(e, CreateConstraintInterface(_registry, e, this));

  // Initialize constraint
  init(_registry, e, error);
  MOCHI_DESTROY_AND_RETURN_IF_ERROR();

  // Upate CConstraintMemberInfo on each of the affected actors, so that they point back to the
  // constraint entity.
  auto const& info = ecs::Get<CConstraintInfo>(_registry, e);
  for (entt::entity actor : info.actors) {
    auto& actorInfo = _registry.get_or_emplace<CConstraintMemberInfo>(actor);
    // It's possible that a constraint acts on two nodes of the same actor. Skip if already present
    if (std::ranges::find(actorInfo.constraints, e) == actorInfo.constraints.end()) {
      actorInfo.constraints.push_back(e);
    }
  }

  // Needed by every type of constraint
  _registry.emplace<CConstraintGlobalSparsityCache>(e);

  // Wake the constrained actors.
  sleep::WakeUp(_registry, e);

  ++_numConstraints;

  // If the user doesn't manually add this constraint to a compound, then we will do it
  // automatically on the next step.
  _registry.emplace<TagEnsureEntityInCompound>(e);

  _registry.emplace<TagFullyInitialized>(e);

  auto* constraintPtr = GetConstraint(newHandle);
  MOCHI_ASSERT(constraintPtr != nullptr);
  return constraintPtr;
}

#undef MOCHI_DESTROY_AND_RETURN_IF_ERROR

Constraint* SceneImpl::CreateRigidSphericalJointConstraint(
    RigidSphericalJointConstraintParams const& params,
    Error& error) {
  return CreateConstraintImpl(
      [&](entt::registry& reg, entt::entity e, Error& error) {
        InitConstraint_RigidSphericalJoint(reg, e, params, error);
      },
      error);
}

Constraint* SceneImpl::CreateRigidPrismaticJointConstraint(
    RigidPrismaticJointConstraintParams const& params,
    Error& error) {
  return CreateConstraintImpl(
      [&](entt::registry& reg, entt::entity e, Error& error) {
        InitConstraint_RigidPrismaticJoint(reg, e, params, error);
      },
      error);
}

Constraint* SceneImpl::CreateDeformableNodeToDeformableNodeConstraint(
    DeformableNodeToDeformableNodeConstraintParams const& params,
    Error& error) {
  return CreateConstraintImpl(
      [&](entt::registry& reg, entt::entity e, Error& error) {
        InitConstraint_DeformableNodeToDeformableNode(reg, e, params, error);
      },
      error);
}

Constraint* SceneImpl::CreateDeformableNodeToRigidConstraint(
    DeformableNodeToRigidConstraintParams const& params,
    Error& error) {
  return CreateConstraintImpl(
      [&](entt::registry& reg, entt::entity e, Error& error) {
        InitConstraint_DeformableNodeToRigid(reg, e, params, error);
      },
      error);
}

Constraint* SceneImpl::CreateJointRotationRangeConstraint(
    JointRotationRangeConstraintParams const& params,
    Error& error) {
  return CreateConstraintImpl(
      [&](entt::registry& reg, entt::entity e, Error& error) {
        InitConstraint_JointRotationRange(reg, e, params, error);
      },
      error);
}

Constraint* SceneImpl::CreateJointRotationTrackingConstraint(
    JointRotationTrackingConstraintParams const& params,
    Error& error) {
  return CreateConstraintImpl(
      [&](entt::registry& reg, entt::entity e, Error& error) {
        InitConstraint_JointRotationTracking(reg, e, params, error);
      },
      error);
}

Constraint* SceneImpl::CreateRodElementRotationToRigidConstraint(
    RodElementRotationToRigidConstraintParams const& params,
    Error& error) {
  return CreateConstraintImpl(
      [&](entt::registry& reg, entt::entity e, Error& error) {
        InitConstraint_RodElementRotationToRigid(reg, e, params, error);
      },
      error);
}

Constraint* SceneImpl::CreateRodElementRotationConstraint(
    RodElementRotationConstraintParams const& params,
    Error& error) {
  return CreateConstraintImpl(
      [&](entt::registry& reg, entt::entity e, Error& error) {
        InitConstraint_RodElementRotation(reg, e, params, error);
      },
      error);
}

Constraint* SceneImpl::CreateRigidPivotPositionConstraint(
    RigidPivotPositionConstraintParams const& params,
    Error& error) {
  return CreateConstraintImpl(
      [&](entt::registry& reg, entt::entity e, Error& error) {
        InitConstraint_RigidPivotPosition(reg, e, params, error);
      },
      error);
}

Constraint* SceneImpl::CreateRigidPivotToRigidTargetConstraint(
    RigidPivotToRigidTargetConstraintParams const& params,
    Error& error) {
  return CreateConstraintImpl(
      [&](entt::registry& reg, entt::entity e, Error& error) {
        InitConstraint_RigidPivotToRigidTarget(reg, e, params, error);
      },
      error);
}

Constraint* SceneImpl::CreateRigidPivotRotationConstraint(
    RigidPivotRotationConstraintParams const& params,
    Error& error) {
  return CreateConstraintImpl(
      [&](entt::registry& reg, entt::entity e, Error& error) {
        InitConstraint_RigidPivotRotation(reg, e, params, error);
      },
      error);
}

Constraint* SceneImpl::CreateDeformableNodePositionConstraint(
    DeformableNodePositionConstraintParams const& params,
    Error& error) {
  return CreateConstraintImpl(
      [&](entt::registry& reg, entt::entity e, Error& error) {
        InitConstraint_DeformableNodePosition(reg, e, params, error);
      },
      error);
}

Constraint* SceneImpl::CreateArticulated3dRotationTargetConstraint(
    Articulated3dRotationTargetConstraintParams const& params,
    Error& error) {
  return CreateConstraintImpl(
      [&](entt::registry& reg, entt::entity e, Error& error) {
        InitConstraint_Articulated3dRotationTarget(reg, e, params, error);
      },
      error);
}

Constraint* SceneImpl::CreateArticulatedSingleDofTargetConstraint(
    ArticulatedSingleDofTargetConstraintParams const& params,
    Error& error) {
  return CreateConstraintImpl(
      [&](entt::registry& reg, entt::entity e, Error& error) {
        InitConstraint_ArticulatedSingleDofTarget(reg, e, params, error);
      },
      error);
}

Constraint* SceneImpl::CreateArticulated3dRotationRangeConstraint(
    Articulated3dRotationRangeConstraintParams const& params,
    Error& error) {
  return CreateConstraintImpl(
      [&](entt::registry& reg, entt::entity e, Error& error) {
        InitConstraint_Articulated3dRotationRange(reg, e, params, error);
      },
      error);
}

Constraint* SceneImpl::CreateArticulatedSingleDofRangeConstraint(
    ArticulatedSingleDofRangeConstraintParams const& params,
    Error& error) {
  return CreateConstraintImpl(
      [&](entt::registry& reg, entt::entity e, Error& error) {
        InitConstraint_ArticulatedSingleDofRange(reg, e, params, error);
      },
      error);
}

Constraint* SceneImpl::GetConstraint(ConstraintHandle constraint) {
  if (!constraint.IsValid()) {
    return nullptr;
  }
  if (!ConstraintHandleBelongsToScene(constraint, GetHandle())) {
    MOCHI_LOG_WARNING(
        "Ignoring attempt to get a constraint using a ConstraintHandle from a different scene.");
    return nullptr;
  }
  entt::entity e = GetEntityUnchecked(constraint); // We'll check it ourselves
  if (_registry.valid(e)) {
    auto* api = ecs::TryGet<CConstraintInterface>(_registry, e);
    if (api) {
      return api->ptr.get();
    }
  }
  return nullptr;
}

Constraint const* SceneImpl::GetConstraint(ConstraintHandle constraint) const {
  return const_cast<SceneImpl*>(this)->GetConstraint(
      constraint); // Share code with the non-const overload
}

void SceneImpl::DestroyConstraint(Constraint* constraint) {
  if (constraint) {
    DestroyConstraint(constraint->GetHandle());
  }
}

void SceneImpl::DestroyConstraint(ConstraintHandle constraint) {
  if (!constraint.IsValid()) {
    return;
  }
  if (!ConstraintHandleBelongsToScene(constraint, GetHandle())) {
    MOCHI_LOG_WARNING(
        "Ignoring attempt to destroy a constraint using a ConstraintHandle from a different scene.");
    return;
  }

  entt::entity constraintEntity = GetEntityUnchecked(constraint);
  if (!_registry.valid(constraintEntity)) {
    // Nothing to destroy, not a valid entity anymore.
    return;
  }

  if (GetConstraint(constraint) == nullptr) {
    // Handle value does not encode a constraint type.
    return;
  }

  auto& constraintInfo = ecs::Get<CConstraintInfo>(_registry, constraintEntity);
  if (constraintInfo.isActorOwned) {
    MOCHI_LOG_WARNING(
        "Constraints created automatically while creating or configuring an actor cannot be destroyed individually. Remove the corresponding actor feature, if supported, or destroy the actor.");
    return;
  }

  // Wake the constrained actors.
  sleep::WakeUp(_registry, constraintEntity);

  // Update CConstraintMemberInfo on each affected actor, so that they no longer point
  // back to this constraint entity.
  std::unordered_set<entt::entity> processedActors;
  for (entt::entity actor : constraintInfo.actors) {
    if (!processedActors.insert(actor).second) {
      continue;
    }

    auto& actorConstraints = ecs::Get<CConstraintMemberInfo>(_registry, actor).constraints;
    auto itr = std::ranges::find(actorConstraints, constraintEntity);
    MOCHI_ASSERT(
        itr != actorConstraints.end(),
        "CConstraintInfo on the constraint entity is out-of-sync with CConstraintMemberInfo on the actor");
    actorConstraints.erase(itr);
    if (actorConstraints.empty()) {
      // This actor is no longer affected by any constraints, so remove the component.
      _registry.erase<CConstraintMemberInfo>(actor);
    }
  }

  // The constraint probably belongs to a compound. If so, remove it from the compound.
  if (auto* groupMember = ecs::TryGet<CGroupMemberInfo>(_registry, constraintEntity)) {
    RemoveConstraintFromCompound(_registry, groupMember->group, constraintEntity, ErrorAssert{});
  }

  // Destroy the ECS entity and all components
  _numConstraints--;
  _registry.destroy(constraintEntity);
}

int SceneImpl::GetNumConstraints() const {
  return _numConstraints;
}

void SceneImpl::ForEachConstraint(std::function<void(Constraint* constraint)> const& callback) {
  for (auto&& [e, api] : _registry.view<CConstraintInterface const>().each()) {
    callback(api.ptr.get());
  }
}

void SceneImpl::ForEachConstraint(
    std::function<void(Constraint const* constraint)> const& callback) const {
  for (auto&& [e, api] : _registry.view<CConstraintInterface const>().each()) {
    callback(api.ptr.get());
  }
}

CallbackHandle SceneImpl::RegisterPreStepCallback(
    std::string_view debugName,
    std::function<void(StepInfo const&)> callback,
    int priority) {
  std::string nameCopy{debugName};
  auto newHandle = GenerateNewCallbackHandle(CallbackType::PreStep);
  _preStepCallbacks.Register(
      newHandle.value,
      [callback = std::move(callback), nameCopy = std::move(nameCopy)](StepInfo const& stepInfo) {
        MOCHI_PROFILE_SCOPE_N("PreStepCallback");
        MOCHI_PROFILE_LABEL(nameCopy);
        callback(stepInfo);
      },
      priority);
  return newHandle;
}

CallbackHandle SceneImpl::RegisterPostStepCallback(
    std::string_view debugName,
    std::function<void(StepInfo const&)> callback,
    int priority) {
  std::string nameCopy{debugName};
  auto newHandle = GenerateNewCallbackHandle(CallbackType::PostStep);
  _postStepCallbacks.Register(
      newHandle.value,
      [callback = std::move(callback), nameCopy = std::move(nameCopy)](StepInfo const& stepInfo) {
        MOCHI_PROFILE_SCOPE_N("PostStepCallback");
        MOCHI_PROFILE_LABEL(nameCopy);
        callback(stepInfo);
      },
      priority);
  return newHandle;
}

void SceneImpl::CancelCallback(CallbackHandle handle) {
  // Deregister the callback according to its type.
  // Redundant deregistration will be ignored.
  if (handle.IsValid()) {
    if (!IsProbablyMyCallbackHandle(handle)) {
      MOCHI_LOG_WARNING("Ignoring attempt to cancel a CallbackHandle from a different scene.");
      return;
    }
    switch (GetCallbackType(handle)) {
      case CallbackType::PreStep:
        _preStepCallbacks.Deregister(handle.value);
        break;
      case CallbackType::PostStep:
        _postStepCallbacks.Deregister(handle.value);
        break;
    }
  }
}

void SceneImpl::SetThreadAffinity() {
  _debugDraw->SetThreadAffinity();
}

QueryHandle SceneImpl::NewQueryHandle(QueryType type) {
  return CreateQueryHandle(type, _nextQueryId++);
}

QueryHandle
SceneImpl::RegisterQuery(entt::entity e, QueryType type, bool computeImmediately, Error& error) {
  MOCHI_ERROR_RETURN(error, {});
  QueryHandle const handle = NewQueryHandle(type);
  mochi::RegisterQuery(_registry, e, handle, computeImmediately, error);
  return error.IsOK() ? handle : QueryHandle{};
}

void SceneImpl::RegisterActorQuery(
    Actor* actor,
    QueryHandle preallocatedHandle,
    bool computeImmediately,
    Error& error) {
  MOCHI_ERROR_IF(!actor, error, "Invalid Actor");
  MOCHI_ERROR_IF(!preallocatedHandle.IsValid(), error, "Invalid QueryHandle");
  MOCHI_ERROR_RETURN(error);
  entt::entity e = GetEntity(_registry, actor->GetHandle(), error);
  mochi::RegisterQuery(_registry, e, preallocatedHandle, computeImmediately, error);
}

// Called when a new actor is created. Attempts to catch bugs caused by inconsistently
// configured ECS components.
void SceneImpl::ValidateNewActorComposition(entt::entity e) const {
#if MOCHI_ASSERT_ENABLED
  MOCHI_ASSERT(_registry.valid(e));
  MOCHI_ASSERT(ecs::Has<CActorInfo>(_registry, e), "Missing required component");
  MOCHI_ASSERT(ecs::Has<TagFullyInitialized>(_registry, e), "Missing required component");
  MOCHI_ASSERT(
      !ecs::Has<CActorSnle>(_registry, e) || ecs::Has<CActorConvergenceWeights>(_registry, e),
      "Actors with CActorSnle must also have CActorConvergenceWeights, even if useInSolver = false at initialization.");
  MOCHI_ASSERT(
      ecs::Has<CActorPreconditionerPolicyCopy>(_registry, e) ==
          (ecs::HasAny<TagSoftActor, TagShellActor>(_registry, e)),
      "Soft and shell actors, and only they, have a CActorPreconditionerPolicyCopy.");

  // Stuff needed for contact
  auto const* colliderInfo = ecs::TryGet<CColliderInfo const>(_registry, e);
  bool const hasCollider = colliderInfo && (colliderInfo->type != ColliderType::None);
  bool const canDetectContact = ecs::Has<TagUseContact>(_registry, e);
  if (hasCollider || canDetectContact) {
    MOCHI_ASSERT(ecs::Has<CBoundingVolume>(_registry, e), "Missing required component");
    MOCHI_ASSERT(ecs::Has<CContactLayer>(_registry, e), "Missing required component");
    MOCHI_ASSERT(ecs::Has<CContactParams>(_registry, e), "Missing required component");
  }
  if (canDetectContact) {
    MOCHI_ASSERT(
        !ecs::Has<TagStaticActor>(_registry, e), "Static actor should not have TagUseContact");
    MOCHI_ASSERT(ecs::Has<CConservativeStepBounds>(_registry, e), "Missing required component");
    MOCHI_ASSERT(
        ecs::Has<CPotentialColliders</*kIsSync*/ false>>(_registry, e),
        "Missing required component");
    MOCHI_ASSERT(
        ecs::Has<CPotentialColliders</*kIsSync*/ true>>(_registry, e),
        "Missing required component");
  }

  bool const usesContactSkin = ecs::Has<TagUseDeformableContactSkin>(_registry, e);
  bool const hasContactSkinComponents = ecs::HasAll<
      CDeformedContactSkinNodes,
      CFemSurfaceDiscretization,
      CSkinnedContactSnle,
      TagSkinnedContact>(_registry, e);
  MOCHI_ASSERT(
      usesContactSkin == hasContactSkinComponents,
      "Contact-skin tag and shared components must be installed together.");
  if (auto const* contactSkin = ecs::TryGet<CContactSkinMesh const>(_registry, e)) {
    MOCHI_ASSERT(
        contactSkin->embedding != nullptr || ecs::Has<CRodContactSkinEmbedding>(_registry, e),
        "Contact skin requires an embedding.");
  }
  MOCHI_ASSERT(
      !usesContactSkin || ecs::Has<CContactSkinMesh>(_registry, e),
      "Contact-skin contact requires the contact skin mesh.");

  bool const hasLinearContactSkinMap = ecs::Has<CLinearContactSkinElementMap>(_registry, e);
  MOCHI_ASSERT(
      hasLinearContactSkinMap ==
          (usesContactSkin && ecs::HasAny<TagSoftActor, TagShellActor>(_registry, e)),
      "Contact-skinned soft and shell actors, and only they, have a linear contact-skin element map.");
  MOCHI_ASSERT(
      ecs::Has<CContactSkinningData>(_registry, e) == (usesContactSkin && !hasLinearContactSkinMap),
      "Contact skins without a linear element map, and only they, have a skinning Jacobian.");
  if (ecs::Has<TagRodActor>(_registry, e)) {
    MOCHI_ASSERT(
        usesContactSkin != ecs::Has<CFemSegmentDiscretization>(_registry, e),
        "Rod contact must use exactly one of contact-skin or centerline discretization.");
  } else {
    MOCHI_ASSERT(
        !ecs::Has<CFemSegmentDiscretization>(_registry, e),
        "Only rods have a centerline discretization.");
  }
  if (ecs::Has<TagShellActor>(_registry, e)) {
    bool const hasDirectContactAssembly =
        ecs::HasAll<CContactLocal2GlobalMap, CContactNodalBasedStructure>(_registry, e);
    MOCHI_ASSERT(
        usesContactSkin != hasDirectContactAssembly,
        "Shell contact must use exactly one of contact-skin or direct assembly.");
  }
  if (ecs::Has<TagSoftActor>(_registry, e) && !ecs::Has<TagNestedSoftActor>(_registry, e)) {
    bool const hasDirectContactDiscretization = ecs::
        HasAll<CFemBoundaryDiscretization, CBoundaryLocal2GlobalMap, CBoundaryNodalBasedStructure>(
            _registry, e);
    MOCHI_ASSERT(
        usesContactSkin != hasDirectContactDiscretization,
        "Soft contact must use exactly one of contact-skin or direct boundary discretization.");
  }

  auto const* pointCloudParams = ecs::TryGet<CPointCloudColliderParams const>(_registry, e);
  auto const* selfContactReferencePositions =
      ecs::TryGet<CPointCloudSelfContactReferencePositions const>(_registry, e);
  MOCHI_ASSERT(
      (selfContactReferencePositions != nullptr) ==
          (pointCloudParams != nullptr && pointCloudParams->selfContact),
      "Self-contacting point-cloud colliders, and only they, have reference positions.");
  MOCHI_ASSERT(
      selfContactReferencePositions == nullptr ||
          isize(selfContactReferencePositions->samples) ==
              isize(ecs::Get<CContactSamples<TimeStep::Current> const>(_registry, e).positions),
      "Self-contact reference positions need one per contact sample.");

  // All actors must have a CConvergenceStatus, except static actors and internal-only compounds
  // (not accessible through the public API).
  bool const isStatic = ecs::Has<TagStaticActor>(_registry, e);
  bool const isInternalCompound =
      ecs::Has<TagCompoundActor>(_registry, e) && !ecs::Has<TagArticulatedActor>(_registry, e);
  if (!isStatic && !isInternalCompound) {
    MOCHI_ASSERT(
        ecs::Has<CConvergenceStatus>(_registry, e),
        "Missing required CConvergenceStatus component.");
  }
#endif // MOCHI_ASSERT_ENABLED
}

CallbackHandle SceneImpl::GenerateNewCallbackHandle(CallbackType type) {
  uint32_t newCallbackId = _nextCallbackId++;
  if (newCallbackId == 0) {
    MOCHI_LOG_WARNING(
        "Too many callbacks have been registered. The CallbackHandle may not be unique.");
    newCallbackId = _nextCallbackId++;
  }

  // Pack the callback type into the handle, so we know what to do in CancelCallback.
  // Include at least part of the scene ID as well, to help catch mistakes.
  return CallbackHandle{
      (_sceneId << 40) | (static_cast<uint64_t>(type) << 32) |
      static_cast<uint64_t>(newCallbackId)};
}

SceneImpl::CallbackType SceneImpl::GetCallbackType(CallbackHandle handle) {
  return static_cast<CallbackType>((handle.value >> 32) & 0xFF);
}

bool SceneImpl::IsProbablyMyCallbackHandle(CallbackHandle handle) const {
  return (handle.value >> 40) == (_sceneId & 0x0000000000FFFFFFull);
}

void SceneImpl::SetDebugger(std::shared_ptr<dbg::SceneDebugger> debugger) {
  _debugger.Mutate([&](auto& info) {
    if (info.debugger) {
      // Retire the old one, but don't delete it yet. It might have some final
      // cleanup to do on the scene's controlling thread.
      info.pendingShutdown.emplace_back(std::move(info.debugger));
    }
    info.debugger = std::move(debugger);
  });
}

std::shared_ptr<dbg::SceneDebugger> SceneImpl::GetDebugger() const {
  return _debugger.Read(&DebuggerInfo::debugger);
}

void experimental::ApplyImprovedConvergenceSettings(Scene* scene, Error& error) {
  MOCHI_ERROR_IF(!scene, error, "Invalid scene");
  MOCHI_ERROR_RETURN(error);
  auto* sceneImpl = assert_cast<SceneImpl*>(scene);
  sceneImpl->ApplyImprovedConvergenceSettings();
}

void MakeSceneDifferentiableInternal(Scene* scene, Error& error, bool validate) {
  MOCHI_ERROR_IF(!scene, error, "Invalid scene");
  MOCHI_ERROR_RETURN(error);
  auto* sceneImpl = assert_cast<SceneImpl*>(scene);
  if (validate) {
    ValidateDifferentiableScene(*sceneImpl, error);
    MOCHI_ERROR_RETURN(error);
  }

  // On an already differentiable scene, only turn differentiability back on if needed.
  auto& reg = sceneImpl->GetRegistry();
  if (reg.try_ctx<TagDifferentiableScene>()) {
    if (!reg.try_ctx<TagDifferentiabilityEnabled>()) {
      reg.set<TagDifferentiabilityEnabled>();
      sceneImpl->ResetBackPropagation();
    }
    return;
  }

  // Apply robust convergence settings. Log warnings if scene or actor settings are overridden.
  sceneImpl->ApplyImprovedConvergenceSettings(/*logWarnings*/ true);

  // Apply DiffSim's solver settings, silently.
  auto solverParams = sceneImpl->GetSolverParams();
  ApplyDiffSimSolverDefaults(solverParams);
  sceneImpl->SetSolverParams(solverParams, ErrorAssert{});

  // Loop through the scene actors and emplace differentiability components.
  sceneImpl->ForEachActor([&](Actor* actor) {
    auto e = GetEntity(reg, actor->GetHandle(), ErrorAssert{});
    if (actor->IsStatic()) {
      // Skip static actors.
      return;
    } else if (actor->GetType() == ActorType::Rigid) {
      // Handle rigid actor
      InitDifferentiableRigidActor(reg, e, ecs::Has<TagArticulatedLinkActor>(reg, e));
    } else if (actor->GetType() == ActorType::Articulated) {
      // Handle articulated actor
      articulated::compound::InitDifferentiableActor(reg, e, ErrorAssert{});
    } else {
      // Only without validation, in engine tests. Other actor types get no components.
      MOCHI_ASSERT_VERBOSE(!validate);
    }

    // Emplace differentiability components for the actor's island.
    auto island = ecs::Get<CIslandMemberInfo const>(reg, e).island;
    island::InitDifferentiableIsland(reg, island);
  });

  compound::InitDifferentiableCompounds(reg);

  // Create the tags of differentiability
  reg.set<TagDifferentiableScene>();
  reg.set<TagDifferentiabilityEnabled>();

  // A state captured before enabling differentiation can contain BCs that the setters now reject.
  if (validate) {
    capture::details::RegisterPostRestoreCallback(
        reg, [](entt::registry& registry, Error& restoreError) {
          for (auto&& [e, outBC] :
               registry.view<TagCapturedDofPositionsBC, CDofPositionsBC>().each()) {
            outBC.ClearAll();
            MOCHI_ERROR_SET(
                restoreError,
                "Dirichlet boundary conditions are not supported in differentiable scenes.");
          }
        });
  }

  // Island sleeping is not supported in differentiable scenes.
  auto sleepParams = sceneImpl->GetSleepParams();
  sleepParams.canSleep = false;
  sceneImpl->SetSleepParams(sleepParams, ErrorAssert{});

  // Create default solver params
  reg.set<CBackPropagationSolverParams>();

  // Create the component holding the metrics of the last back-propagation step
  reg.set<CBackPropagationSceneStats>();

  // Create the components to store the backward step and the back-propagation phase
  reg.set<CBackPropagationStep>();
  reg.set<CBackPropagationPhase>();
  reg.set<TagDifferentiableSimulationNotStarted>();
}

void diffsim::MakeSceneDifferentiable(Scene* scene, Error& error) {
  MakeSceneDifferentiableInternal(scene, error);
}

SolverParams diffsim::GetDefaultSolverParams() {
  SolverParams params{};
  ApplyDiffSimSolverDefaults(params);
  return params;
}

void diffsim::MakeSceneNotDifferentiable(Scene* scene, Error& error) {
  MOCHI_ERROR_IF(!scene, error, "Invalid scene");
  MOCHI_ERROR_RETURN(error);
  assert_cast<SceneImpl*>(scene)->GetRegistry().unset<TagDifferentiabilityEnabled>();
}

void experimental::SetSimulationTime(
    Scene* scene,
    double totalSimulationTimeSec,
    double lastTimeStepSec,
    Error& error) {
  MOCHI_ERROR_IF(!scene, error, "Invalid scene.");
  MOCHI_ERROR_IF_NOT(
      IsFinite(totalSimulationTimeSec) && IsFinite(lastTimeStepSec) && lastTimeStepSec > 0.0,
      error,
      "Simulation time must be finite, with a positive last time step.");
  MOCHI_ERROR_RETURN(error);
  assert_cast<SceneImpl*>(scene)->GetRegistry().ctx<CSceneTime>().Reset(
      totalSimulationTimeSec - lastTimeStepSec, 0.0, lastTimeStepSec);
}

void experimental::RestoreStateFromScene(
    Scene* sceneTo,
    Scene const* sceneFrom,
    StateHandle handleFrom,
    Error& error) {
  MOCHI_ERROR_IF(!sceneFrom, error, "Invalid scene");
  MOCHI_ERROR_IF(!sceneTo, error, "Invalid scene");
  MOCHI_ERROR_RETURN(error);
  Span<uint8_t const> stateBuffer =
      assert_cast<SceneImpl const*>(sceneFrom)->FindState(handleFrom, error);
  MOCHI_ERROR_RETURN(error);

  sceneTo->RestoreStateFromBytes(stateBuffer, error);
}

#define MOCHI_RETURN_IF_NOT_DIFFERENTIABLE(CONST_QUALIFIER, ...)                                  \
  MOCHI_ERROR_IF(!scene, error, "Invalid scene");                                                 \
  MOCHI_ERROR_RETURN(error, __VA_ARGS__);                                                         \
  auto CONST_QUALIFIER* sceneImpl = dynamic_cast<SceneImpl CONST_QUALIFIER*>(scene);              \
  MOCHI_ERROR_IF(!sceneImpl, error, "Invalid scene");                                             \
  MOCHI_ERROR_RETURN(error, __VA_ARGS__);                                                         \
  auto CONST_QUALIFIER& reg = sceneImpl->GetRegistry();                                           \
  MOCHI_ERROR_IF_NOT(reg.try_ctx<TagDifferentiableScene>(), error, "Not a differentiable scene"); \
  MOCHI_ERROR_RETURN(error, __VA_ARGS__);

// [Differentiability] Get solver parameters.
diffsim::BackPropagationSolverParams diffsim::GetBackPropagationSolverParams(
    Scene const* scene,
    Error& error) {
  MOCHI_RETURN_IF_NOT_DIFFERENTIABLE(const, {});
  return reg.ctx<CBackPropagationSolverParams>();
}

// [Differentiability] Set solver parameters.
void diffsim::SetBackPropagationSolverParams(
    Scene* scene,
    BackPropagationSolverParams const& params,
    Error& error) {
  MOCHI_RETURN_IF_NOT_DIFFERENTIABLE(, );
  MOCHI_ERROR_IF_NOT(
      IsFinite(params.outerSolverAbsTol) && params.outerSolverAbsTol >= 0_r,
      error,
      "outerSolverAbsTol must be finite and non-negative.");
  MOCHI_ERROR_IF_NOT(
      IsFinite(params.outerSolverRelTol) && params.outerSolverRelTol >= 0_r,
      error,
      "outerSolverRelTol must be finite and non-negative.");
  MOCHI_ERROR_IF_NOT(
      IsFinite(params.innerSolverAbsTol) && params.innerSolverAbsTol >= 0_r,
      error,
      "innerSolverAbsTol must be finite and non-negative.");
  MOCHI_ERROR_IF_NOT(
      params.outerSolverMaxIter >= 0, error, "outerSolverMaxIter must be non-negative.");
  MOCHI_ERROR_IF_NOT(
      IsFinite(params.epsFiniteDiff) && params.epsFiniteDiff > 0_r,
      error,
      "epsFiniteDiff must be finite and positive.");
  MOCHI_ERROR_RETURN(error);
  reg.ctx<CBackPropagationSolverParams>() = params;
}

// [Differentiability] Get the performance metrics of the last back-propagation step.
[[nodiscard]] diffsim::BackPropagationSceneStats diffsim::GetBackPropagationSceneStats(
    Scene const* scene,
    Error& error) {
  MOCHI_RETURN_IF_NOT_DIFFERENTIABLE(const, {});
  return reg.ctx<CBackPropagationSceneStats>();
}

// [Differentiability] Reset accumulated gradient containers used during backpropagation.
void diffsim::ResetBackPropagation(Scene* scene, Error& error) {
  MOCHI_RETURN_IF_NOT_DIFFERENTIABLE(, );
  sceneImpl->ResetBackPropagation();
}

void diffsim::PrepareBackPropagate(
    Scene* scene,
    StateHandle stateNew,
    StateHandle stateOld,
    Error& error) {
  MOCHI_RETURN_IF_NOT_DIFFERENTIABLE(, );
  MOCHI_ERROR_IF(
      !reg.try_ctx<TagDifferentiabilityEnabled>(), error, "Differentiability is turned off");
  MOCHI_ERROR_RETURN(error);
  sceneImpl->PrepareBackPropagate(stateNew, stateOld, error);
}

void diffsim::BackPropagate(Scene* scene, Error& error) {
  MOCHI_RETURN_IF_NOT_DIFFERENTIABLE(, );
  MOCHI_ERROR_IF(
      !reg.try_ctx<TagDifferentiabilityEnabled>(), error, "Differentiability is turned off");
  MOCHI_ERROR_RETURN(error);
  sceneImpl->BackPropagate(error);
}

#undef MOCHI_RETURN_IF_NOT_DIFFERENTIABLE

experimental::DebugStats experimental::GetDebugStats(Scene const* scene, Error& error) {
  MOCHI_ERROR_IF(scene == nullptr, error, "Invalid scene pointer");
  MOCHI_ERROR_RETURN(error, {});
  return assert_cast<SceneImpl const*>(scene)->GetDebugStats();
}

bool experimental::IsRecording(Scene const* scene, Error& error) {
  MOCHI_ERROR_IF(scene == nullptr, error, "Invalid scene pointer");
  MOCHI_ERROR_RETURN(error, {});
  return assert_cast<SceneImpl const*>(scene)->IsRecording();
}

void experimental::StartRecording(
    Scene* scene,
    std::string_view filePath,
    experimental::RecordingParams const& params,
    Error& error) {
  MOCHI_ERROR_IF(scene == nullptr, error, "Invalid scene pointer");
  MOCHI_ERROR_RETURN(error);
  assert_cast<SceneImpl*>(scene)->StartRecording(filePath, params, error);
}

void experimental::StopRecording(Scene* scene, Error& error) {
  MOCHI_ERROR_IF(scene == nullptr, error, "Invalid scene pointer");
  MOCHI_ERROR_RETURN(error);
  assert_cast<SceneImpl*>(scene)->StopRecording();
}

Actor* CopyActorToSingletonScene(Actor const* actor, Context* context, Error& error) {
  Scene const* originalScene = actor->GetScene();

  // Export the actor to a temporary directory (writes .mochi_scene + .h5 meshes).
  auto tempDir = CreateTempDirectory("actor_clone", error);
  MOCHI_ERROR_RETURN(error, nullptr);
  prefab::ExportActor(actor, "actor", tempDir.Path().string(), error);
  MOCHI_ERROR_RETURN(error, nullptr);

  // Reload the freshly-written prefab, then create a new scene to host the cloned actor.
  std::filesystem::path const prefabFilePath = tempDir.Path() / "actor" / "actor.mochi_scene";
  auto scenePrefab =
      prefab::LoadFromFile(prefabFilePath.string(), tempDir.Path().string(), context, error);
  MOCHI_ERROR_RETURN(error, nullptr);

  Scene* newScene = context->CreateScene("singleton_scene");
  MOCHI_DEFER(if (!error.IsOK()) { context->DestroyScene(newScene); });
  newScene->SetGravity(originalScene->GetGravity());
  newScene->SetSolverParams(originalScene->GetSolverParams(), ErrorAssert{});

  // Instantiate the cloned actor in the new scene.
  auto const result = prefab::AddToScene(scenePrefab, newScene, {}, error);
  MOCHI_ERROR_RETURN(error, nullptr);
  auto const articulatedActors = result.Filter(ActorType::Articulated);
  MOCHI_ASSERT(
      !articulatedActors.empty(), "Exported prefab must contain at least one articulated actor");

  return articulatedActors[0];
}

} // namespace mochi
