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

#include "mochi_actor.h"

#include "generated/mochi_physics_reflection_declarations.generated.h"
#include "mochi_actor_convergence.h"
#include "mochi_actor_preconditioner_policy.h"
#include "mochi_articulated_actor_params.h"
#include "mochi_articulated_body.h"
#include "mochi_blended.h"
#include "mochi_constraint.h"
#include "mochi_contact.h"
#include "mochi_contact_filter.h"
#include "mochi_context.h"
#include "mochi_differentiable.h"
#include "mochi_ecs.h"
#include "mochi_ecs_utils.h"
#include "mochi_group.h"
#include "mochi_integration.h"
#include "mochi_joint_friction.h"
#include "mochi_point_cloud_contact.h"
#include "mochi_query.h"
#include "mochi_rigid.h"
#include "mochi_rod.h"
#include "mochi_shell.h"
#include "mochi_simulation.h"
#include "mochi_sleep.h"
#include "mochi_snle.h"
#include "mochi_soft.h"
#include "mochi_soft_rom_systems.h"
#include "mochi_soft_skinned.h"
#include "mochi_solve.h"
#include "mochi_transmission.h"

#include <mochi_core/articulated_body/articulated_body_hessian.h>
#include <mochi_core/geometry/geometry_utils.h>
#include <mochi_core/materials/batched_smith_neo_hookean.h>
#include <mochi_core/materials/material_params_utils.h>
#include <mochi_core/utils/array_utils.h>
#include <mochi_core/utils/defer.h>
#include <mochi_core/utils/log.h>
#include <mochi_core/utils/mesh_embedding.h>
#include <mochi_core/utils/nd_array_utils.h>
#include <mochi_core/utils/rigid_body_utils.h>
#include <mochi_physics/diffsim/mochi_diffsim.h>
#include <mochi_physics/diffsim/mochi_gradient_conversion.h>
#include <mochi_physics/mochi_physics_experimental.h>

#include <algorithm>
#include <array>
#include <functional>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace mochi {

bool actor::CanOwnNestedActors(ActorType type) {
  static_assert(
      static_cast<int>(ActorType::Count) == 6,
      "Update actor::CanOwnNestedActors if ActorType changes.");

  switch (type) {
    case ActorType::Articulated:
      return true;
    case ActorType::None:
    case ActorType::Rigid:
    case ActorType::Soft:
    case ActorType::Shell:
    case ActorType::Rod:
      return false;
    case ActorType::Count:
      MOCHI_ASSERT_VERBOSE(false, "ActorType::Count is not a valid actor type.");
      return false;
  }

  return false;
}

template <typename MeshType>
static MeshDataView MakeActorMeshDataView(MeshType const& mesh) {
  MeshDataView view{};
  view.nodesPerElement = mesh.GetNumNodesPerElement();
  view.coordinates = Flatten(mesh.GetNodeCoordinates());
  view.connectivity = mesh.GetFlatConnectivity();
  return view;
}

static MeshDataView MakeActorSurfaceMeshDataView(TriangularMesh const& mesh) {
  MeshDataView view{};
  view.nodesPerElement = mesh.GetNumNodesPerElement();
  view.coordinates = Flatten(mesh.GetActiveNodeCoordinates());
  view.connectivity = mesh.GetActiveNodesFlatConnectivity();
  return view;
}

// Full-node view of an auxiliary (visual or contact skin) mesh, including linear skinning data.
// Rod embeddings are nonlinear and incompatible with SkinningDataView, so they are omitted.
static MeshDataView MakeActorAuxiliaryMeshDataView(
    TriangularMesh const& mesh,
    MeshEmbedding const* embedding) {
  MeshDataView view = MakeActorMeshDataView(mesh);
  if (auto const* linearEmbedding = dynamic_cast<LinearMeshEmbedding const*>(embedding)) {
    view.skinning.emplace();
    view.skinning->weightsPerNode =
        static_cast<int>(linearEmbedding->GetNumSkinningWeightsPerEntry());
    view.skinning->indices = linearEmbedding->GetIndices();
    view.skinning->weights = linearEmbedding->GetWeights();
  }
  return view;
}

namespace {
// Mesh representation exposed by Actor::GetMesh().
enum class ActorMeshSource {
  Simplicial,
  Polyline,
  Surface,
  None,
};
} // namespace

[[nodiscard]] static ActorMeshSource GetActorMeshSource(entt::registry const& reg, entt::entity e) {
  // Use the primary simplicial simulation mesh before falling back to surface meshes.
  // Note: Skinned and blended actors also have a surface mesh, but their primary mesh is the
  // skin/blended simulation mesh.
  if (ecs::Has<CSimplicialMesh>(reg, e)) {
    return ActorMeshSource::Simplicial;
  }

  // Rod actors store their simulation mesh as a polyline instead of a simplicial mesh.
  if (ecs::Has<CPolylineMesh>(reg, e)) {
    return ActorMeshSource::Polyline;
  }

  // Mesh-backed rigid actors store their simulation mesh as a surface mesh.
  if (ecs::HasAny<TagRigidActor, TagStaticActor>(reg, e)) {
    return ActorMeshSource::Surface;
  }

  return ActorMeshSource::None;
}

template <typename ShapeT>
static void QueryNodesInVolumeLocalImpl(
    entt::registry const& reg,
    entt::entity e,
    ShapeT const& volumeLocal,
    bool boundaryOnly,
    std::function<void(int, Real3)> const& callback,
    Error& error) {
  if (boundaryOnly) {
    auto const* surfaceMeshComponent = MOCHI_TRY_GET(CSurfaceMesh, reg, e, error);
    MOCHI_ERROR_RETURN(error);
    auto const& mesh = surfaceMeshComponent->mesh;

    auto const* queryPos = MOCHI_TRY_GET(CQuerySurfaceNodePositions, reg, e, error);
    MOCHI_ERROR_RETURN(error);
    Span<Real3 const> positions = Unflatten<Real3 const>(queryPos->nodePositions);

    ActorMeshSource const actorMeshSource = GetActorMeshSource(reg, e);
    MOCHI_ERROR_IF(
        actorMeshSource != ActorMeshSource::Simplicial &&
            actorMeshSource != ActorMeshSource::Surface,
        error,
        "Boundary node indices cannot be represented in Actor::GetMesh ordering.");
    MOCHI_ERROR_IF(
        isize(positions) < mesh->GetNumActiveNodes(),
        error,
        "The data is not available. If you registered the query, then the results should be available after the next simulation step.");
    MOCHI_ERROR_RETURN(error);

    bool const usesCompactSurfaceNodeOrdering = actorMeshSource == ActorMeshSource::Surface;
    for (int i = 0; i < mesh->GetNumActiveNodes(); ++i) {
      if (ContainsPoint(volumeLocal, positions[i])) {
        int const nodeIndex =
            usesCompactSurfaceNodeOrdering ? i : mesh->GetActiveToAllNodesIndexMap(i);
        callback(nodeIndex, positions[i]);
      }
    }
  } else {
    auto const* queryPos = MOCHI_TRY_GET(CQueryNodePositions, reg, e, error);
    MOCHI_ERROR_RETURN(error);
    Span<Real3 const> positions = Unflatten<Real3 const>(queryPos->nodePositions);

    int const numNodes = isize(positions);
    for (int i = 0; i < numNodes; ++i) {
      if (ContainsPoint(volumeLocal, positions[i])) {
        callback(i, positions[i]);
      }
    }
  }
}

namespace {
// Application specific user data associated with an actor.
struct CUserData : public NoCopy {
  explicit CUserData(void* userData) : userData(userData) {}
  void* userData = nullptr;
};

/**
  EcsActor implements the Actor API by calling ECS-style functions.
*/
class ActorInterfaceImpl : public ActorInterface {
 public:
  ActorInterfaceImpl(entt::registry& reg, entt::entity e, Scene* scene)
      : reg(reg), e(e), scene(scene) {
    MOCHI_ASSERT(e != entt::null);
    MOCHI_ASSERT(scene != nullptr);
  }

  // The ONLY data members
  entt::registry& reg;
  entt::entity e;
  Scene* scene;

  // Wake whatever this actor could affect. See sleep::WakeUp.
  void WakeUp() const {
    sleep::WakeUp(reg, e);
  }

  ActorHandle GetHandle() const override {
    return GetActorHandle(e, scene->GetHandle());
  }

  Context* GetContext() override {
    return scene->GetContext();
  }

  Context const* GetContext() const override {
    return scene->GetContext();
  }

  Scene* GetScene() override {
    return scene;
  }

  Scene const* GetScene() const override {
    return scene;
  }

  char const* GetName() const override {
    return ecs::Get<CActorInfo>(reg, e).name.c_str();
  }

  ActorType GetType() const override {
    return ecs::Get<CActorInfo>(reg, e).type;
  }

  ConvergenceStatus GetConvergenceStatus() const override {
    auto* convergence = ecs::TryGet<CConvergenceStatus>(reg, e);
    if (convergence) {
      return convergence->stepStatus;
    } else {
      return ConvergenceStatus::None;
    }
  }

  bool IsStatic() const override {
    return ecs::Has<TagStaticActor>(reg, e);
  }

  bool HasRootTransform() const override {
    return ecs::Has<CRootTransform>(reg, e);
  }

  TransformRT GetRootTransform() const override {
    auto const* transform = ecs::TryGet<CRootTransform const>(reg, e);
    return transform ? transform->worldFromLocal : TransformRT{};
  }

  void CheckDiffStateOverwrite(Error& error) const {
    MOCHI_ERROR_IF(
        !IsStatic() && reg.try_ctx<TagDifferentiabilityEnabled>() &&
            !reg.try_ctx<TagDifferentiableSimulationNotStarted>(),
        error,
        "Pose and velocity setters are only supported before the first step of a differentiable "
        "rollout. Use MakeSceneNotDifferentiable for forward-only rollouts.");
  }

  void SetRootTransformImpl(TransformRT const& worldFromLocal, Error& error) {
    MOCHI_ERROR_IF(
        ecs::Has<TagArticulatedLinkActor>(reg, e),
        error,
        "The transform of a nested link actor cannot be directly set. Please use the articulated actor's transform and pose instead.");
    MOCHI_ERROR_IF(
        ecs::Has<TagNestedSoftActor>(reg, e),
        error,
        "The transform of a nested soft actor cannot be directly set.");
    CheckDiffStateOverwrite(error);
    MOCHI_ERROR_RETURN(error);

    // Wake before and after the change, covering the old and new region of a static actor.
    WakeUp();
    MOCHI_DEFER(WakeUp());

    // Articulated actors: set the root and recompute derived state (including mesh skinning).
    if (ecs::Has<TagArticulatedActor>(reg, e)) {
      ScopedSchedulerBinding schedulerBinding(assert_cast<SceneImpl*>(scene));
      articulated::compound::SetArticulatedRootTransform(reg, e, worldFromLocal);
      return;
    }

    // Dynamic rigid actors also set their rigid state. Standalone static actors move to the new
    // transform over the next step.
    bool const invoked =
        ecs::TryInvokeOnEntity(&rigid::SetRootTransform, reg, e, std::cref(worldFromLocal)) ||
        ecs::TryInvokeOnEntity(&rigid::SetStaticRootTransform, reg, e, std::cref(worldFromLocal));
    if (!invoked) {
      // Otherwise, just set the root transform
      MOCHI_ASSERT_VERBOSE(ecs::Has<CRootTransform>(reg, e), "Expected a root transform");
      ecs::Get<CRootTransform>(reg, e).worldFromLocal = worldFromLocal;
    }

    // An external transform change invalidates step history, except for static actors.
    if (!ecs::Has<TagStaticActor>(reg, e)) {
      InvalidateActorStepHistory(reg, e);
    }
  }

  void SetRootTransform(TransformRT const& worldFromLocal, Error& error) override {
    SetRootTransformImpl(worldFromLocal, error);
  }

  Real3 GetRigidCenterOfMassLocal(Error& error) const override {
    MOCHI_ERROR_RETURN(error, {});

    if (auto const* rbInertia = ecs::TryGet<CRigidBodyInertia const>(reg, e)) {
      // Rigid actor.
      return ToReal3(rbInertia->GetCenterOfMassLocal());
    } else if (ecs::Has<TagSoftActor>(reg, e)) {
      // Soft actor: the volume-weighted barycenter of its rest mesh.
      return ecs::Get<CTetrahedralMesh const>(reg, e).mesh->GetBarycenter();
    } else {
      MOCHI_ERROR_SET(error, "Center of mass not supported for this type of actor.");
      return {};
    }
  }

  TransformRT GetCenterOfMassTransform(Error& error) const override {
    MOCHI_ERROR_RETURN(error, {});
    auto const* rbInertia = MOCHI_TRY_GET(CRigidBodyInertia const, reg, e, error);
    MOCHI_ERROR_RETURN(error, {});

    // Get the root transform. Reuse the rotation, modify the translation.
    TransformRT transform = ecs::Get<CRootTransform const>(reg, e).worldFromLocal;
    transform.SetTranslation(transform.TransformPoint(rbInertia->GetCenterOfMassLocal()));
    return transform;
  }

  void SetCenterOfMassTransform(TransformRT const& worldFromCom, Error& error) override {
    MOCHI_ERROR_RETURN(error);
    auto const* rbInertia = ecs::TryGet<CRigidBodyInertia const>(reg, e);
    MOCHI_ERROR_IF_NOT(rbInertia, error, "Only supported for dynamic rigid actors");
    MOCHI_ERROR_RETURN(error);
    TransformRT rootTransform;
    rigid::RigidStateToRootTransform(
        rbInertia->GetCenterOfMassLocal(), worldFromCom, rootTransform);
    SetRootTransformImpl(rootTransform, error);
  }

  Real6 GetRigidMomentOfInertiaLocal(Error& error) const override {
    // If the entity is a rigid body, simply return the data in the component.
    auto const* rbInertia = ecs::TryGet<CRigidBodyInertia const>(reg, e);
    if (rbInertia) {
      auto const& moi = rbInertia->GetMomentOfInertiaLocal();
      // Return just the upper-right triangle of the 3x3 matrix
      return Real6{moi[0][0], moi[0][1], moi[0][2], moi[1][1], moi[1][2], moi[2][2]};
    } else {
      MOCHI_ERROR_SET(error, "Not a dynamic rigid actor");
    }
    return {};
  }

  void SetVelocity(Real3 const& linearVel, Real3 const& angularVel, Error& error) override {
    MOCHI_ERROR_IF(
        (!ecs::HasAny<TagStaticActor, TagRigidActor, TagSoftActor>(reg, e) ||
         ecs::HasAny<TagArticulatedLinkActor, TagRomActor, TagNestedSoftActor>(reg, e)),
        error,
        "SetVelocity is not supported for this actor type.");
    MOCHI_ERROR_IF_NOT(IsFinite(linearVel), error, "Linear velocity must be finite.");
    MOCHI_ERROR_IF_NOT(IsFinite(angularVel), error, "Angular velocity must be finite.");
    CheckDiffStateOverwrite(error);
    MOCHI_ERROR_RETURN(error);

    // Dynamic rigid actors set their velocity state. Standalone static actors apply the velocity at
    // the beginning of the next step.
    bool const invoked =
        ecs::TryInvokeOnEntity(
            &rigid::SetVelocity, reg, e, std::cref(linearVel), std::cref(angularVel)) ||
        ecs::TryInvokeOnEntity(
            &rigid::SetStaticVelocity, reg, e, std::cref(linearVel), std::cref(angularVel));
    if (!invoked) {
      // TODO[Nate] - It would be great if there was a way to give a soft actor an "angular"
      //              velocity about some pivot point.
      MOCHI_ASSERT_VERBOSE(ecs::Has<TagSoftActor>(reg, e), "Unexpected actor type.");
      MOCHI_ERROR_IF(
          Norm(angularVel) > 0_r, error, "Soft actors do not support setting angular velocity.");

      auto const& actorDofInfo = ecs::Get<CActorDofInfo const>(reg, e);
      int numNodes = GetNumNodes();
      MOCHI_ERROR_IF(
          actorDofInfo.dofsSize != numNodes * 3,
          error,
          "Number of DOFs does not match number of nodes.");
      MOCHI_ERROR_RETURN(error);

      // Transform linear velocity from world-space to local-space.
      auto const localFromWorld = Invert(GetRootTransform());
      auto const localLinearVel = localFromWorld.TransformDirection(linearVel);

      auto& currVel = ecs::Get<CVelocitySlice<real, TimeStep::Current>>(reg, e);
      for (int i = 0; i < numNodes; ++i) {
        for (int k = 0; k < 3; ++k) {
          currVel.value[3 * i + k] = localLinearVel[k];
        }
      }

      // Soft actors report their velocity from CPrevRigidVelocity.
      auto& prevRigidVelocity = ecs::Get<CPrevRigidVelocity>(reg, e);
      prevRigidVelocity.linearVelocityWorld = ToSimd(linearVel);
      prevRigidVelocity.angularVelocityWorld = ToSimd(angularVel);
    }

    // External state changes invalidate step history.
    InvalidateActorStepHistory(reg, e);
    WakeUp();
  }

  std::optional<rigid::RigidVelocity> GetRigidVelocity(Error& error) const {
    MOCHI_ERROR_RETURN(error, std::nullopt);
    auto velocity = rigid::TryGetRigidVelocity(reg, e);
    MOCHI_ERROR_IF_NOT(
        velocity.has_value(), error, "Velocity is only supported for rigid and soft actors.");
    return velocity;
  }

  Real3 GetLinearVelocity(Error& error) const override {
    auto const velocity = GetRigidVelocity(error);
    return velocity ? velocity->linearVelocityWorld : Real3{};
  }

  Real3 GetAngularVelocity(Error& error) const override {
    auto const velocity = GetRigidVelocity(error);
    return velocity ? velocity->angularVelocityWorld : Real3{};
  }

#define MOCHI_ERROR_RETURN_IF_STATIC(functionName, ...)                               \
  MOCHI_ERROR_IF(                                                                     \
      ecs::Has<TagStaticActor>(reg, e) && !ecs::Has<TagArticulatedLinkActor>(reg, e), \
      error,                                                                          \
      functionName " is not supported for static actors, except articulated links."); \
  MOCHI_ERROR_RETURN(error, __VA_ARGS__);

  real GetMass(Error& error) const override {
    MOCHI_ERROR_RETURN_IF_STATIC("GetMass", 0_r);

    static_assert(
        static_cast<int>(ActorType::Count) == 6,
        "Please update the logic below if new actor types are introduced");
    if (ecs::Has<TagArticulatedActor>(reg, e)) {
      return articulated::GetActorMass(reg, e);
    } else if (ecs::Has<TagRigidActor>(reg, e)) {
      return rigid::GetActorMass(reg, e);
    } else if (ecs::Has<TagSoftActor>(reg, e)) {
      return soft::GetActorMass(reg, e);
    } else if (ecs::Has<TagShellActor>(reg, e)) {
      return shell::GetActorMass(reg, e);
    } else if (ecs::Has<TagRodActor>(reg, e)) {
      return rod::GetActorMass(reg, e);
    } else {
      MOCHI_ERROR_SET(error, "Unsupported actor type");
      return 0_r;
    }
  }

  real GetDensity(Error& error) const override {
    MOCHI_ERROR_RETURN_IF_STATIC("GetDensity", 0_r);

    if (auto const* rigid = ecs::TryGet<CRigidBodyInertia const>(reg, e)) {
      // Rigid
      return rigid->GetDensity();
    } else if (auto const* material = ecs::TryGet<CSoftMaterialParams const>(reg, e)) {
      // Soft
      return material->density;
    } else {
      MOCHI_ERROR_SET(error, "GetDensity not supported for this actor type.");
      return 0_r;
    }
  }

  void SetDensity(real density, Error& error) override {
    MOCHI_ERROR_IF(
        !IsFinite(density) || (density <= 0_r), error, "Density must be positive and finite.");
    MOCHI_ERROR_RETURN_IF_STATIC("SetDensity");

    if (auto* rigidInertia = ecs::TryGet<CRigidBodyInertia>(reg, e)) {
      // Rigid. Links without a shape have no volume, so density does not apply to them.
      if (rigidInertia->GetVolume() == 0_r || rigidInertia->GetDensity() == density) {
        return; // No change
      }
      rigidInertia->SetDensity(density);
    } else if (auto* material = ecs::TryGet<CSoftMaterialParams>(reg, e)) {
      // Soft
      if (material->density == density) {
        return; // No change
      }
      material->density = density;
      ScopedSchedulerBinding schedulerBinding(assert_cast<SceneImpl*>(scene));
      ecs::TryInvokeOnEntity(&soft::UpdateSoftMass, reg, e);
    } else {
      MOCHI_ERROR_SET(error, "SetDensity not supported for this actor type.");
      return;
    }

    // Invalidate actor convergence weights.
    InvalidateActorConvergenceWeights(reg, e);
    WakeUp();
  }

#undef MOCHI_ERROR_RETURN_IF_STATIC

  void SetInertiaProperties(
      real mass,
      Real3 const& centerOfMass,
      Real6 const& momentOfInertia,
      Error& error) override {
    MOCHI_ERROR_IF(
        ecs::Has<TagStaticActor>(reg, e),
        error,
        "SetInertiaProperties is not supported for static actors.");
    MOCHI_ERROR_IF(
        ecs::Has<TagArticulatedLinkActor>(reg, e),
        error,
        "SetInertiaProperties is not supported for articulated links. It is only supported for standalone dynamic rigid actors.");
    MOCHI_ERROR_IF(!IsFinite(mass) || mass <= 0_r, error, "Mass must be positive and finite.");
    MOCHI_ERROR_IF(!IsFinite(centerOfMass), error, "Center of mass must be finite.");
    MOCHI_ERROR_IF(!IsFinite(momentOfInertia), error, "Moment of inertia tensor must be finite.");
    MOCHI_ERROR_RETURN(error);

    auto* rigidInertia = ecs::TryGet<CRigidBodyInertia>(reg, e);
    MOCHI_ERROR_IF_NOT(
        rigidInertia, error, "SetInertiaProperties is only supported for rigid actors.");
    MOCHI_ERROR_RETURN(error);

    Vec4r const comLocal = ToSimd(centerOfMass);
    Vec4r const prevComLocal = rigidInertia->GetCenterOfMassLocal();
    // Exact comparison: an unchanged CoM must not perturb the state with roundoff.
    bool const comChanged = !Equal<3>(comLocal, prevComLocal);
    // Translation BCs pin absolute world CoM positions. ClearBoundaryConditions empties the
    // component without removing it.
    auto const* bc = ecs::TryGet<CDofPositionsBC const>(reg, e);
    bool const hasTranslationBC =
        bc && std::ranges::any_of(bc->poseIndices, [](int i) { return i < RigidSize::kTrans; });
    MOCHI_ERROR_IF(
        comChanged && (ecs::Has<CConstraintMemberInfo>(reg, e) || hasTranslationBC),
        error,
        "Cannot change the center of mass of an actor with constraints or translation boundary conditions. Set the center of mass before adding them.");
    MOCHI_ERROR_RETURN(error);

    if (!IsMomentOfInertiaValid(momentOfInertia)) {
      MOCHI_LOG_WARNING(
          "New moment-of-inertia tensor for actor \"%s\" is not physically valid: principal moments must be non-negative and satisfy the triangle inequality.",
          GetName());
    }

    if (mass == rigidInertia->GetMass() &&
        centerOfMass == GetRigidCenterOfMassLocal(ErrorAssert{}) &&
        momentOfInertia == GetRigidMomentOfInertiaLocal(ErrorAssert{})) {
      return; // No change
    }

    // Convert Real6 (upper triangle: xx, xy, xz, yy, yz, zz) → VMatrix3x3r (symmetric 3×3)
    VMatrix3x3r const moi = {
        Vec4r{momentOfInertia[0], momentOfInertia[1], momentOfInertia[2]},
        Vec4r{momentOfInertia[1], momentOfInertia[3], momentOfInertia[4]},
        Vec4r{momentOfInertia[2], momentOfInertia[4], momentOfInertia[5]}};

    rigidInertia->SetInertiaProperties(mass, comLocal, moi);

    if (comChanged) {
      // The rigid state stores the CoM pose. Re-derive it from the unchanged root transform so the
      // actor does not move.
      TransformRT const worldFromLocal = ecs::Get<CRootTransform const>(reg, e).worldFromLocal;
      ecs::InvokeOnEntity(&rigid::SetRootTransform, reg, e, std::cref(worldFromLocal));

      // Preserve the rigid velocity field: vcom' = vcom + omega x dcom.
      Vec4r const comShiftWorld = worldFromLocal.GetRotation() * (comLocal - prevComLocal);
      auto& rigidVel = ecs::Get<CRigidVel<TimeStep::Current>>(reg, e).value;
      rigidVel.SetVCom(
          rigidVel.GetVCom() + Cross3(rigidVel.GetOmegaAndVSym().first, comShiftWorld));

      // Step history is stored in terms of the old CoM.
      InvalidateActorStepHistory(reg, e);
    }

    // Invalidate actor convergence weights.
    InvalidateActorConvergenceWeights(reg, e);
    WakeUp();
  }

  real GetElasticEnergy(Error& error) const override {
    auto const* energy = ecs::TryGet<CQueryElasticEnergy const>(reg, e);
    MOCHI_ERROR_IF_NOT(energy, error, "Elastic energy query not registered.");
    MOCHI_ERROR_RETURN(error, {});

    MOCHI_ERROR_IF_NOT(
        energy->isEnergyAtRestInitialized, error, "Wait one step before querying the energy.");
    MOCHI_ERROR_RETURN(error, {});

    return energy->energy - energy->energyAtRest;
  }

  ContactParams GetContactParams(Error& error) const override {
    auto const* params = MOCHI_TRY_GET(ContactParams, reg, e, error);
    MOCHI_ERROR_RETURN(error, {})
    return *params;
  }

  void SetContactParams(ContactParams const& newParams, Error& error) override {
    auto* params = MOCHI_TRY_GET(ContactParams, reg, e, error);
    MOCHI_ERROR_RETURN(error);
    ValidateContactParams(newParams, error);
    MOCHI_ERROR_RETURN(error);
    auto const* pointCloudParams = ecs::TryGet<CPointCloudColliderParams const>(reg, e);
    if (pointCloudParams) {
      ValidatePointCloudColliderParams(*pointCloudParams, newParams, error);
      MOCHI_ERROR_RETURN(error);
    }
    if (*params == newParams) {
      return; // No change
    }

    if (pointCloudParams) {
      real const oldContactThreshold = params->GetPenaltyThresholdDist(/*addPadding*/ true);
      real const newContactThreshold = newParams.GetPenaltyThresholdDist(/*addPadding*/ true);
      if (oldContactThreshold != newContactThreshold) {
        auto const& colliderDiscretization =
            ecs::Get<CColliderPointCloudDiscretization const>(reg, e);
        auto newSpatialHash =
            CreateSpatialHashTable(*pointCloudParams, colliderDiscretization, newContactThreshold);
        UpdateSpatialHashTable(
            ecs::Included<TagUsePointCloudContact>{},
            colliderDiscretization,
            ecs::Get<CFinalDisplacementRef<TimeStep::Current> const>(reg, e),
            newSpatialHash);
        ecs::Get<CSpatialHashTable>(reg, e) = std::move(newSpatialHash);
      }
    }

    // Wake before and after the change, covering the old and new contact padding of a static actor.
    WakeUp();
    *params = newParams;
    WakeUp();
  }

  ColliderType GetColliderType() const override {
    auto const* colliderInfo = ecs::TryGet<CColliderInfo const>(reg, e);
    return colliderInfo ? colliderInfo->type : ColliderType::None;
  }

  RecenteringParams GetRecenteringParams() const override {
    auto const* comp = ecs::TryGet<CRecenteringParams const>(reg, e);
    return comp ? *comp : RecenteringParams{.useRecentering = false};
  }

  void SetRecenteringParams(RecenteringParams const& params, Error& error) override {
    auto* comp = MOCHI_TRY_GET(CRecenteringParams, reg, e, error);
    MOCHI_ERROR_RETURN(error);
    if (*comp == params) {
      return; // No change
    }
    *comp = params;
    WakeUp();
  }

  Span<real const> GetDisplacements(Error& error) const override {
    using CurrentDisplacement = CFinalDisplacementRef<TimeStep::Current>;
    MOCHI_ERROR_IF(
        ecs::Has<TagRodActor>(reg, e),
        error,
        "GetDisplacements is not supported for rod actors. Use GetRodPose.");
    MOCHI_ERROR_RETURN(error, {});
    auto const* displacement = MOCHI_TRY_GET(CurrentDisplacement, reg, e, error);
    MOCHI_ERROR_RETURN(error, {});
    return displacement->value;
  }

  void SetDisplacements(Span<real const> displacements, Error& error) override {
    using CurrentDisplacement = CDisplacementSlice<real, TimeStep::Current>;
    MOCHI_ERROR_IF(
        ecs::Has<TagRodActor>(reg, e),
        error,
        "SetDisplacements is not supported for rod actors. Use SetRodPose.");
    MOCHI_ERROR_RETURN(error);
    auto* currentDisplacement = MOCHI_TRY_GET(CurrentDisplacement, reg, e, error);
    MOCHI_ERROR_RETURN(error);
    MOCHI_ERROR_IF_NOT(
        currentDisplacement->value.size() == displacements.size(),
        error,
        "Incorrect displacements size.");
    MOCHI_ERROR_IF_NOT(IsFinite(displacements), error, "Displacements must be finite.");
    MOCHI_ERROR_RETURN(error);

    currentDisplacement->value = AsConstView(displacements);

    if (ecs::Has<TagNestedSoftActor>(reg, e)) {
      ScopedSchedulerBinding schedulerBinding(assert_cast<SceneImpl*>(scene));
      skinned::SynchronizeAfterExternalChange(reg, e);
    }

    // External state changes invalidate step history.
    InvalidateActorStepHistory(reg, e);
    WakeUp();
  }

  void GetRodPose(Span<real> outDisplacements, Span<real> outElementFrameAxes, Error& error)
      const override {
    MOCHI_ERROR_IF_NOT(
        ecs::Has<TagRodActor>(reg, e), error, "GetRodPose is only supported for rod actors.");
    MOCHI_ERROR_RETURN(error);
    rod::GetPose(reg, e, outDisplacements, outElementFrameAxes, error);
  }

  void SetRodPose(Span<real const> displacements, Span<real const> elementFrameAxes, Error& error)
      override {
    MOCHI_ERROR_IF_NOT(
        ecs::Has<TagRodActor>(reg, e), error, "SetRodPose is only supported for rod actors.");
    MOCHI_ERROR_RETURN(error);
    rod::SetPose(reg, e, displacements, elementFrameAxes, error);
    MOCHI_ERROR_RETURN(error);

    // External state changes invalidate step history.
    InvalidateActorStepHistory(reg, e);
    WakeUp();
  }

  SoftMaterialParams GetSoftMaterialParams(Error& error) const override {
    MOCHI_ERROR_IF_NOT(
        ecs::Has<TagSoftActor>(reg, e),
        error,
        "GetSoftMaterialParams is only supported for soft actors.");
    MOCHI_ERROR_RETURN(error, {});

    // TODO[T135019972] - Store the SoftMaterialParams as a component, instead of translating
    // between SoftMaterialParams and SmithNeoHookean here.
    SoftMaterialParams outParams;
    soft::GetMaterialParams(ecs::Get<CSoftMaterialParams>(reg, e), outParams);
    return outParams;
  }

  void SetSoftMaterialParams(SoftMaterialParams const& params, Error& error) override {
    MOCHI_ERROR_IF_NOT(
        ecs::Has<TagSoftActor>(reg, e),
        error,
        "SetSoftMaterialParams is only supported for soft actors.");
    MOCHI_ERROR_RETURN(error);
    ValidateSoftMaterialParams(params, error);
    MOCHI_ERROR_RETURN(error);

    auto& softMaterialParams = ecs::Get<CSoftMaterialParams>(reg, e);
    auto prevDensity = softMaterialParams.density;
    soft::SetMaterialParams(params, softMaterialParams);
    if (softMaterialParams.density != prevDensity) {
      ScopedSchedulerBinding schedulerBinding(assert_cast<SceneImpl*>(scene));
      ecs::TryInvokeOnEntity(&soft::UpdateSoftMass, reg, e);
    }

    // Invalidate actor convergence weights.
    InvalidateActorConvergenceWeights(reg, e);

    // Invalidate cached reference elastic energy.
    if (auto* query = ecs::TryGet<CQueryElasticEnergy>(reg, e)) {
      query->isEnergyAtRestInitialized = false;
    }
    WakeUp();
  }

  void
  SetSoftMaterialParamsField(SoftMaterialParams const& params, int elementIndex, Error& error) {
    MOCHI_ERROR_IF_NOT(
        ecs::Has<TagSoftActor>(reg, e),
        error,
        "SetSoftMaterialParamsField is only supported for soft actors.");
    MOCHI_ERROR_RETURN(error);

    soft::SetMaterialParamsField(
        params, elementIndex, GetNumElements(), ecs::Get<CSoftMaterialParams>(reg, e), error);
    MOCHI_ERROR_RETURN(error);

    // Invalidate actor convergence weights.
    InvalidateActorConvergenceWeights(reg, e);

    // Invalidate cached reference elastic energy.
    if (auto* query = ecs::TryGet<CQueryElasticEnergy>(reg, e)) {
      query->isEnergyAtRestInitialized = false;
    }
    WakeUp();
  }

  SoftMaterialParams GetSoftMaterialParamsField(int elementIndex, Error& error) const {
    MOCHI_ERROR_IF_NOT(
        ecs::Has<TagSoftActor>(reg, e),
        error,
        "GetSoftMaterialParamsField is only supported for soft actors.");
    MOCHI_ERROR_RETURN(error, {});

    int const numElements = GetNumElements();
    MOCHI_ERROR_IF(
        elementIndex < 0 || elementIndex >= numElements,
        error,
        "Element index should be greater than or equal to zero and smaller than the number of elements.");
    MOCHI_ERROR_RETURN(error, {});

    // TODO[T135019972] - Store the SoftMaterialParams as a component, instead of translating
    // between SoftMaterialParams and SmithNeoHookean here.
    SoftMaterialParams outParams;
    soft::GetMaterialParamsField(ecs::Get<CSoftMaterialParams>(reg, e), elementIndex, outParams);
    return outParams;
  }

  RenderModelParams GetRenderModel(Error& error) const override {
    MOCHI_ERROR_RETURN(error, {});
    auto const* model = ecs::TryGet<CRenderModel const>(reg, e);
    MOCHI_ERROR_IF_NOT(model, error, "Actor has no render model.");
    MOCHI_ERROR_RETURN(error, {});
    return *model;
  }

  std::string_view GetContactLayer() const override {
    auto const* layer = ecs::TryGet<CContactLayer>(reg, e);
    return layer ? std::string_view(layer->name) : std::string_view();
  }

  void SetContactLayer(std::string_view const& layer) override {
    auto* comp = ecs::TryGet<CContactLayer>(reg, e);
    if (!comp || comp->name == layer) {
      return; // No contact layer (e.g. links without a shape), or no change
    }
    auto& table = reg.ctx<CContactFilterTable>();
    comp->id = GetOrAddContactLayerId(table, layer);
    comp->name = layer;
    WakeUp();
  }

  int GetNumDofs() const override {
    auto* dofInfo = ecs::TryGet<CActorDofInfo>(reg, e);
    return dofInfo ? dofInfo->dofsSize : 0;
  }

  void GetDofValues(Span<int const> dofIndices, Span<real> outDofValues, Error& error)
      const override {
    MOCHI_ERROR_RETURN(error);
    MOCHI_ERROR_IF(
        !dofIndices.empty() && dofIndices.size() != outDofValues.size(), error, "Invalid sizes");
    MOCHI_ERROR_RETURN(error);
    auto const* dofInfo = MOCHI_TRY_GET(CActorDofInfo, reg, e, error);
    MOCHI_ERROR_RETURN(error);
    MOCHI_ERROR_IF(
        dofIndices.empty() && outDofValues.size() != dofInfo->dofsSize, error, "Invalid sizes");
    if (!dofIndices.empty()) {
      auto const [minIndex, maxIndex] = MinMax(dofIndices);
      MOCHI_ERROR_IF(
          minIndex < 0 || maxIndex >= dofInfo->dofsSize, error, "DoF index out-of-range.");
    }
    MOCHI_ERROR_RETURN(error);

    // Get the pose from the actor. Create a temporary container if #dofs and #pose do not match or
    // if the caller requests specific dofs.
    Span<real> pose = outDofValues;
    std::vector<real> poseContainer;
    if (!dofIndices.empty() || dofInfo->dofsSize != dofInfo->poseSize) {
      poseContainer.resize(dofInfo->poseSize);
      pose = poseContainer;
    }

    // GetSolutions skips links, whose pose is part of the articulated actor's solution.
    if (ecs::Has<TagArticulatedLinkActor>(reg, e)) {
      auto const& state = ecs::Get<CRigidState<TimeStep::Current> const>(reg, e).value;
      TransformToRawPose(state, AsView(pose).TopRows<RigidSize::kAll>(RigidSize::kAll));
    } else {
      GetSolutions(
          AsView(pose),
          reg,
          MakeSingletonConstSpan(e),
          ecs::Get<CDofOffset const>(reg, e).poseOffset);
    }

    // Check if we're done
    if (poseContainer.empty()) {
      return;
    }

    // If necessary, convert the pose to dofs. Create a temporary container if the caller requests
    // specific dofs.
    Span<real> dofs = outDofValues;
    std::vector<real> dofsContainer;
    if (dofInfo->dofsSize != dofInfo->poseSize) {
      if (!dofIndices.empty()) {
        dofsContainer.resize(dofInfo->dofsSize);
        dofs = dofsContainer;
      }
      if (ecs::Has<TagRigidActor>(reg, e)) {
        ConvertRigidPoseToDofs(pose, dofs);
      } else if (ecs::Has<TagArticulatedActor>(reg, e)) {
        auto const* joints = ecs::Get<CArticulatedBodyShape const>(reg, e).shape->GetJointsData();
        auto const& poseInfo = ecs::Get<CArticulatedJointPoseInfo const>(reg, e);
        articulated::ConvertPoseToDofs(
            joints->jointTypes, joints->dofInfo, poseInfo, AsConstView(pose), AsView(dofs));
      } else if (ecs::Has<TagRodActor>(reg, e)) {
        // For rods, DoFs are the first dofsSize entries of the pose; the remainder are axes.
        std::copy_n(pose.data(), dofInfo->dofsSize, dofs.data());
      } else {
        MOCHI_ASSERT_VERBOSE(ecs::Has<TagRomActor>(reg, e), "Unexpected actor type");
        rom::pivoted::ConvertPoseToDofs(pose, dofs);
      }

      // Check if we're done
      if (dofsContainer.empty()) {
        return;
      }
    } else {
      dofs = pose;
    }

    // Select the dofs requested by the caller
    for (size_t i = 0; i < dofIndices.size(); ++i) {
      outDofValues[i] = dofs[dofIndices[i]];
    }
  }

  void QueryNodesInVolumeLocal(
      Aabb const& volume,
      bool boundaryOnly,
      std::function<void(int, Real3)> const& callback,
      Error& error) const override {
    return QueryNodesInVolumeLocalImpl(reg, e, volume, boundaryOnly, callback, error);
  }

  void QueryNodesInVolumeLocal(
      Obb const& volume,
      bool boundaryOnly,
      std::function<void(int, Real3)> const& callback,
      Error& error) const override {
    return QueryNodesInVolumeLocalImpl(reg, e, volume, boundaryOnly, callback, error);
  }

  void QueryNodesInVolumeLocal(
      Sphere const& volume,
      bool boundaryOnly,
      std::function<void(int, Real3)> const& callback,
      Error& error) const override {
    return QueryNodesInVolumeLocalImpl(reg, e, volume, boundaryOnly, callback, error);
  }

  void GetPointsDistanceToSurface(
      Span<Real3 const> pointsWorld,
      Span<real> outDistances,
      Error& error) const override {
    MOCHI_ERROR_RETURN(error);
    ScopedSchedulerBinding schedulerBinding(assert_cast<SceneImpl*>(scene));

    auto const numPoints = isize(pointsWorld);
    MOCHI_ERROR_IF(
        numPoints != isize(outDistances), error, "Size mismatch between input and output");
    MOCHI_ERROR_IF_NOT(IsFinite(pointsWorld), error, "Query points must be finite.");
    MOCHI_ERROR_RETURN(error);

    // Retrieve Actor's collider.
    auto const* colliderInfo = MOCHI_TRY_GET(CColliderInfo, reg, e, error);
    MOCHI_ERROR_IF(
        !colliderInfo || colliderInfo->type == ColliderType::None, error, "Actor has no collider");
    MOCHI_ERROR_IF(
        ecs::Has<CSdfMapping<TimeStep::Current>>(reg, e),
        error,
        "Distance queries against soft actors is not yet supported");
    MOCHI_ERROR_RETURN(error);

    // Mapped SDF colliders are not supported.
    if (colliderInfo->type == ColliderType::Sdf) {
      auto const* map = ecs::TryGet<CSdfMapping<TimeStep::Current> const>(reg, e);
      MOCHI_ERROR_IF(map, error, "Distance queries on soft actors are not supported");
      MOCHI_ERROR_RETURN(error);
    }

    // Transform given points from world-space to actor-space.
    auto const worldFromActor = GetRootTransform();
    auto const actorFromWorld = Invert(worldFromActor);
    DynamicArray<Real3> pointsLocal;
    pointsLocal.resize_noinit(numPoints);
    ArrayTransformPoints<false>(MakeSpan(pointsLocal), pointsWorld, actorFromWorld);

    // Handle query according to collider type.
    ContactDetectionParams params{.tolerance = kInf};
    DynamicArray<int> indices;
    indices.reserve(numPoints);
    DynamicArray<Real3> contacts;
    contacts.reserve(numPoints);
    SdfInfo sdf;
    sdf.reserve(numPoints);
    bool unused = {};

    static_assert(
        static_cast<int>(ColliderType::Count) == 8,
        "Please update the following switch statement if the ColliderType enum changes.");

    switch (colliderInfo->type) {
      case ColliderType::Sphere:
        FindPointContactsParallel(
            pointsLocal,
            &ecs::Get<CSphereCollider const>(reg, e).shape,
            params,
            TransformRT{},
            indices,
            contacts,
            sdf,
            unused);
        break;
      case ColliderType::Box:
        FindPointContactsParallel(
            pointsLocal,
            &ecs::Get<CBoxCollider const>(reg, e).shape,
            params,
            TransformRT{},
            indices,
            contacts,
            sdf,
            unused);
        break;
      case ColliderType::Mesh:
        FindPointContactsParallel(
            pointsLocal,
            static_cast<MeshCollider const*>(&ecs::Get<CMeshCollider const>(reg, e)),
            params,
            TransformRT{},
            indices,
            contacts,
            sdf,
            unused);
        break;
      case ColliderType::Plane:
        FindPointContactsParallel(
            pointsLocal,
            &ecs::Get<CPlaneCollider const>(reg, e).shape,
            params,
            TransformRT{},
            indices,
            contacts,
            sdf,
            unused);
        break;
      case ColliderType::Sdf: {
        // NOTE: SDF generation is asynchronous. If not yet ready, wait until it is available.
        std::shared_ptr<Sdf const> sdfShape = ecs::Get<CSdfCollider const>(reg, e).shape;
        if (!sdfShape) {
          auto const& gridSdfShape = ecs::Get<CSdfColliderPending const>(reg, e).gridSdfShape;
          gridSdfShape->GetGridSdfSemaphore().Wait();
          sdfShape = gridSdfShape->GetGridSdf();
        }

        FindPointContactsParallel(
            pointsLocal,
            static_cast<GridSdf const*>(sdfShape.get()),
            params,
            TransformRT{},
            indices,
            contacts,
            sdf,
            unused);
        break;
      }
      case ColliderType::Auto:
        MOCHI_ASSERT(false, "ColliderType::Auto should have been resolved before reaching here.");
        break;
      case ColliderType::PointCloud:
      case ColliderType::None:
      default:
        MOCHI_ERROR_SET(error, "Unsupported collider type");
        break;
    };
    MOCHI_ERROR_RETURN(error);

    // Ensure all points have a corresponding contact in the results.
    MOCHI_ASSERT(isize(indices) == numPoints, "Not all input points generated a contact.");

    // Copy distances to output.
    std::ranges::copy(sdf.val, outDistances.begin());
  }

  Aabb GetAabbLocal(Error& error) const override {
    auto const* bv = MOCHI_TRY_GET(CBoundingVolume, reg, e, error);
    MOCHI_ERROR_RETURN(error, {});
    return GetAabb(bv->localShape);
  }

  Aabb GetAabbWorld(Error& error) const override {
    auto const* bv = MOCHI_TRY_GET(CBoundingVolume, reg, e, error);
    MOCHI_ERROR_RETURN(error, {});
    return GetAabb(TransformShape(GetRootTransform(), bv->localShape));
  }

  int GetNumNodes() const {
    return GetMesh().GetNumNodes();
  }

  int GetNumElements() const {
    return GetMesh().GetNumElements();
  }

  MeshDataView GetMesh() const override {
    switch (GetActorMeshSource(reg, e)) {
      case ActorMeshSource::Simplicial: {
        auto const& meshComp = ecs::Get<CSimplicialMesh>(reg, e);
        MeshDataView view = MakeActorMeshDataView(*meshComp.mesh);
        if (auto const* shapeComp = ecs::TryGet<CShape const>(reg, e)) {
          if (auto const& skinning = shapeComp->shape->GetMeshSkinning()) {
            view.skinning = SkinningDataView{*skinning};
          }
        }
        return view;
      }
      case ActorMeshSource::Polyline: {
        auto const& plMeshComp = ecs::Get<CPolylineMesh>(reg, e);
        MeshDataView view{};
        view.nodesPerElement = 2;
        view.coordinates = Flatten(plMeshComp.nodes);
        view.connectivity = plMeshComp.flatConnectivity;
        return view;
      }
      case ActorMeshSource::Surface:
        return GetSurfaceMesh();
      case ActorMeshSource::None:
        return {};
    }

    MOCHI_ASSERT(false, "Unexpected actor mesh source.");
    return {};
  }

  MeshDataView GetSurfaceMesh() const override {
    if (auto const* component = ecs::TryGet<CSurfaceMesh>(reg, e)) {
      return MakeActorSurfaceMeshDataView(*component->mesh);
    }

    return {};
  }

  MeshDataView GetVisualMesh() const override {
    auto const* component = ecs::TryGet<CVisualMesh>(reg, e);
    return component ? MakeActorAuxiliaryMeshDataView(*component->mesh, component->embedding.get())
                     : MeshDataView{};
  }

  MeshDataView GetContactSkinMesh() const override {
    auto const* component = ecs::TryGet<CContactSkinMesh>(reg, e);
    return component ? MakeActorAuxiliaryMeshDataView(*component->mesh, component->embedding.get())
                     : MeshDataView{};
  }

  Span<real const> GetSurfaceMeshNodePositionsLocal(Error& error) const override {
    return GetQueryResultSpan(&CQuerySurfaceNodePositions::nodePositions, error);
  }

  ShapeHandle GetReferenceShape(Error& error) const override {
    MOCHI_ERROR_RETURN(error, {});
    auto const* shapeComp = ecs::TryGet<CShape const>(reg, e);
    MOCHI_ERROR_IF_NOT(shapeComp && shapeComp->shape, error, "Actor has no shape.");
    MOCHI_ERROR_RETURN(error, {});
    auto* contextImpl = assert_cast<ContextImpl*>(scene->GetContext());
    return contextImpl->RegisterShape(shapeComp->shape, error);
  }

  ArticulatedShapeInfo GetArticulatedShapeInfo(Error& error) const override {
    MOCHI_ERROR_RETURN(error, {});
    auto const* articulated = MOCHI_TRY_GET(CArticulatedBodyShape, reg, e, error);
    MOCHI_ERROR_RETURN(error, {});
    return articulated->shape->GetArticulatedShapeInfo();
  }

  Span<Constraint* const> GetArticulatedJointLimitConstraints(Error& error) const override {
    MOCHI_ERROR_RETURN(error, {});
    auto const* constraints = MOCHI_TRY_GET(CArticulatedJointLimits, reg, e, error);
    MOCHI_ERROR_RETURN(error, {});
    return *constraints;
  }

  Span<ArticulatedJointFrictionParams const> GetArticulatedJointFrictionParams(
      Error& error) const override {
    MOCHI_ERROR_IF_NOT(
        ecs::Has<TagArticulatedActor>(reg, e),
        error,
        "GetArticulatedJointFrictionParams is only supported for articulated actors.");
    MOCHI_ERROR_RETURN(error, {});

    // The joint-friction component is always present on articulated actors.
    return ecs::Get<CArticulatedJointFrictionParams const>(reg, e);
  }

  void SetArticulatedJointFrictionParams(
      Span<ArticulatedJointFrictionParams const> friction,
      Error& error) override {
    MOCHI_ERROR_IF_NOT(
        ecs::Has<TagArticulatedActor>(reg, e),
        error,
        "SetArticulatedJointFrictionParams is only supported for articulated actors.");
    MOCHI_ERROR_RETURN(error);

    auto& current = ecs::Get<CArticulatedJointFrictionParams>(reg, e);
    MOCHI_ERROR_IF_NOT(
        isize(friction) == isize(current),
        error,
        "SetArticulatedJointFrictionParams size must equal the number of joints.");
    MOCHI_ERROR_RETURN(error);

    // Validate through the shared per-joint validator so the runtime API and the build-time
    // ArticulatedActorParams validation stay in sync.
    auto const& jointTypes =
        ecs::Get<CArticulatedBodyShape const>(reg, e).shape->GetJointsData()->jointTypes;
    for (int i = 0; i < isize(friction); ++i) {
      ValidateFriction(jointTypes[i], friction[i], error);
    }
    MOCHI_ERROR_RETURN(error);
    DynamicArray<ArticulatedJointFrictionParams> const lastParams(current.begin(), current.end());
    if (articulated::compound::StoreJointFrictionParams(friction, current)) {
      articulated::compound::SettleJointFrictionAnchors(
          lastParams,
          ecs::Get<CArticulatedBodyShape const>(reg, e),
          ecs::Get<CArticulatedJointPoseInfo const>(reg, e),
          ecs::Get<CArticulatedReducedPose<TimeStep::Current> const>(reg, e),
          ecs::Get<CArticulatedJointFrictionAnchors>(reg, e));
      WakeUp();
    }
  }

  Span<real const> GetArticulatedJointInertiaParams(Error& error) const override {
    MOCHI_ERROR_IF_NOT(
        ecs::Has<TagArticulatedActor>(reg, e),
        error,
        "GetArticulatedJointInertiaParams is only supported for articulated actors.");
    MOCHI_ERROR_RETURN(error, {});

    // The joint-inertia component is always present on articulated actors.
    return ecs::Get<CArticulatedInertiaParams const>(reg, e);
  }

  void SetArticulatedJointInertiaParams(Span<real const> inertia, Error& error) override {
    MOCHI_ERROR_IF_NOT(
        ecs::Has<TagArticulatedActor>(reg, e),
        error,
        "SetArticulatedJointInertiaParams is only supported for articulated actors.");
    MOCHI_ERROR_RETURN(error);

    auto& current = ecs::Get<CArticulatedInertiaParams>(reg, e);
    MOCHI_ERROR_IF_NOT(
        isize(inertia) == isize(current),
        error,
        "SetArticulatedJointInertiaParams size must equal the number of joints.");
    MOCHI_ERROR_RETURN(error);

    // Validate through the shared per-joint validator (short-circuits once error is set),
    // mirroring the friction setter above.
    auto const& jointTypes =
        ecs::Get<CArticulatedBodyShape const>(reg, e).shape->GetJointsData()->jointTypes;
    for (int i = 0; i < isize(inertia); ++i) {
      ValidateInertia(jointTypes[i], inertia[i], error);
    }
    MOCHI_ERROR_RETURN(error);
    if (inertia == MakeConstSpan(current)) {
      return; // No change
    }

    std::ranges::copy(inertia, current.begin());
    WakeUp();
  }

#define MOCHI_ERROR_RETURN_IF_NOT_ARTICULATED(...)                                               \
  MOCHI_ERROR_RETURN(error, __VA_ARGS__);                                                        \
  MOCHI_ERROR_IF_NOT(ecs::Has<TagArticulatedActor>(reg, e), error, "Not an articulated actor."); \
  MOCHI_ERROR_RETURN(error, __VA_ARGS__);

  void GetArticulatedDofLimits(Span<Real2> outDofLimits, Error& error) const override {
    MOCHI_ERROR_RETURN_IF_NOT_ARTICULATED();

    // Check if outLimits has the correct size
    auto const N = GetNumDofs();
    MOCHI_ERROR_IF_NOT(outDofLimits.size() == N, error, "Invalid size.");
    MOCHI_ERROR_RETURN(error);

    // Initialize all limits as unconstrained (i.e. can range in [-inf, inf])
    Fill(outDofLimits, Real2{-kInf, kInf});

    // Populate from the joint-limit constraints.
    auto const& constraints = ecs::Get<CArticulatedJointLimits const>(reg, e);
    for (auto const* constr : constraints) {
      auto dofs = constr->GetDofIndicesForActor(0);
      auto minValues = constr->GetLimitMinValues(error);
      auto maxValues = constr->GetLimitMaxValues(error);
      MOCHI_ERROR_RETURN(error);

      auto const M = isize(dofs);
      MOCHI_ASSERT_VERBOSE(M == isize(minValues), "Size mismatch");
      MOCHI_ASSERT_VERBOSE(M == isize(maxValues), "Size mismatch");

      for (int i = 0; i < M; ++i) {
        int const d = dofs[i];
        MOCHI_ASSERT_VERBOSE(d < N, "Dof index out of range");
        outDofLimits[d] = Real2{minValues[i], maxValues[i]};
      }
    }
  }

  Span<ActorHandle const> GetNestedLinkActors(Error& error) const override {
    MOCHI_ERROR_RETURN_IF_NOT_ARTICULATED({});
    return ecs::Get<CBoneHandles const>(reg, e).bones;
  }

  Span<ActorHandle const> GetNestedSoftActors(Error& error) const override {
    MOCHI_ERROR_RETURN_IF_NOT_ARTICULATED({});
    if (auto const* blended = ecs::TryGet<CBlendedComposition const>(reg, e)) {
      return blended->softHandles;
    } else {
      return {};
    }
  }

  void GetArticulatedPose(Span<real> outPose, Error& error) const override {
    MOCHI_ERROR_RETURN_IF_NOT_ARTICULATED();
    GetDofValues({}, outPose, error);
  }

  void GetArticulatedLinkTransforms(Span<TransformRT> outWorldFromLinks, Error& error)
      const override {
    MOCHI_ERROR_RETURN_IF_NOT_ARTICULATED();
    articulated::compound::GetLinkTransforms(reg, e, outWorldFromLinks, error);
  }

  void GetArticulatedJointVelocities(Span<real> outVelocities, Error& error) const override {
    MOCHI_ERROR_RETURN_IF_NOT_ARTICULATED();
    articulated::compound::GetArticulatedJointVelocities(reg, e, outVelocities, error);
  }

  void GetArticulatedJointWrenches(Span<Real3> outForces, Span<Real3> outTorques, Error& error)
      const override {
    MOCHI_ERROR_RETURN_IF_NOT_ARTICULATED();
    articulated::compound::GetJointWrenches(reg, e, outForces, outTorques, error);
  }

  Real3 GetArticulatedJointForce(int jointIndex, Error& error) const override {
    MOCHI_ERROR_RETURN_IF_NOT_ARTICULATED({});
    return articulated::compound::GetJointForce(reg, e, jointIndex, error);
  }

  Real3 GetArticulatedJointTorque(int jointIndex, Error& error) const override {
    MOCHI_ERROR_RETURN_IF_NOT_ARTICULATED({});
    return articulated::compound::GetJointTorque(reg, e, jointIndex, error);
  }

  static void
  SetArticulatedTargetPoseOwner(TargetOwner owner, uint64_t step, CTargetOwners& outComp) {
    outComp.newPoseOwner = owner;
    outComp.newPoseStep = step;
  }

  static void
  SetArticulatedTargetVelOwner(TargetOwner owner, uint64_t step, CTargetOwners& outComp) {
    outComp.velOwner = owner;
    outComp.velStep = step;
  }

  // Set differentiability target owners after a target reset. No-op for non-differentiable actors.
  void SetArticulatedTargetOwnersAfterReset(TargetOwner owner) {
    auto* targetOwners = ecs::TryGet<CTargetOwners>(reg, e);
    if (targetOwners == nullptr) {
      return;
    }
    auto const step = reg.ctx<CSceneStepCounter const>().value;
    SetArticulatedTargetPoseOwner(owner, step, *targetOwners);
    // Reset APIs overwrite any pending target velocity with a constant zero target velocity. No
    // public velocity-setting API owns that overwritten velocity target.
    SetArticulatedTargetVelOwner(TargetOwner::ControllerInit, step, *targetOwners);
  }

  void SetArticulatedPoseFromLinks(Span<TransformRT const> worldFromLinks, Error& error) override {
    ScopedSchedulerBinding schedulerBinding(assert_cast<SceneImpl*>(scene));

    MOCHI_ERROR_RETURN_IF_NOT_ARTICULATED();
    CheckDiffStateOverwrite(error);
    MOCHI_ERROR_RETURN(error);

    auto const& links = ecs::Get<CGroupMembers const>(reg, e).actors;
    MOCHI_ERROR_IF(
        isize(links) != isize(worldFromLinks), error, "Incorrect number of link transforms");
    MOCHI_ERROR_IF_NOT(IsFinite(worldFromLinks), error, "Link transforms must be finite.");
    MOCHI_ERROR_RETURN(error);
    MOCHI_DEFER(WakeUp());

    // Set the root transform of each rigid body within the articulation.
    for (int i = 0; i < isize(worldFromLinks); ++i) {
      ecs::InvokeOnEntity(&rigid::SetRootTransform, reg, links[i], std::cref(worldFromLinks[i]));
    }

    // Project the link transforms onto the DOFs of the articulation.
    articulated::compound::SetArticulatedPoseFromLinks(reg, e);

    // If there is a controller, reset the target pose.
    if (ecs::Has<CControllerConstraints>(reg, e)) {
      articulated::compound::ResetTargetLinkTransforms(reg, e, worldFromLinks, error);
      MOCHI_ERROR_RETURN(error);
      SetArticulatedTargetOwnersAfterReset(TargetOwner::PoseFromLinks);
    }
  }

  Span<real const> ConvertArticulatedDofsToPoseIfNeeded(
      Span<real const> dofs,
      DynamicArray<real>& poseContainer,
      Error& error) const {
    MOCHI_ERROR_RETURN(error, {});

    auto const& dofInfo = ecs::Get<CActorDofInfo const>(reg, e);
    MOCHI_ERROR_IF(isize(dofs) != dofInfo.dofsSize, error, "Invalid pose size");
    MOCHI_ERROR_RETURN(error, {});

    if (dofInfo.poseSize != dofInfo.dofsSize) {
      poseContainer.resize_noinit(dofInfo.poseSize);
      auto const* joints = ecs::Get<CArticulatedBodyShape const>(reg, e).shape->GetJointsData();
      auto const& poseInfo = ecs::Get<CArticulatedJointPoseInfo const>(reg, e);
      articulated::ConvertDofsToPose(
          joints->jointTypes, joints->dofInfo, poseInfo, AsConstView(dofs), AsView(poseContainer));
      return poseContainer;
    } else {
      return dofs;
    }
  }

  void SetArticulatedPoseFromJoints(Span<real const> pose, Error& error) override {
    ScopedSchedulerBinding schedulerBinding(assert_cast<SceneImpl*>(scene));

    MOCHI_ERROR_RETURN_IF_NOT_ARTICULATED();
    CheckDiffStateOverwrite(error);
    MOCHI_ERROR_RETURN(error);

    // If necessary, convert dofs to pose
    MOCHI_FILO_STACK_ALLOCATOR(allocator, sizeof(real) * 4 * 256); // 4 values x 256 joints
    DynamicArray<real> poseContainer(&allocator);
    Span<real const> poseSpan = ConvertArticulatedDofsToPoseIfNeeded(pose, poseContainer, error);
    MOCHI_ERROR_RETURN(error);

    articulated::compound::SetArticulatedBodyPose(reg, e, poseSpan, error);
    MOCHI_ERROR_RETURN(error);
    MOCHI_DEFER(WakeUp());

    // If there is a controller, reset the target pose.
    if (ecs::Has<CControllerConstraints>(reg, e)) {
      articulated::compound::ResetTargetPose(reg, e, poseSpan, error);
      MOCHI_ERROR_RETURN(error);
      SetArticulatedTargetOwnersAfterReset(TargetOwner::PoseFromJoints);
    }
  }

  void SetArticulatedJointVelocities(Span<real const> velocities, Error& error) override {
    ScopedSchedulerBinding schedulerBinding(assert_cast<SceneImpl*>(scene));

    MOCHI_ERROR_RETURN_IF_NOT_ARTICULATED();
    CheckDiffStateOverwrite(error);
    MOCHI_ERROR_RETURN(error);
    articulated::compound::SetArticulatedJointVelocities(reg, e, velocities, error);
    MOCHI_ERROR_RETURN(error);
    MOCHI_DEFER(WakeUp());

    // If there is a controller, set the target velocity
    if (ecs::Has<CControllerConstraints>(reg, e)) {
      articulated::compound::SetTargetJointVelocities(reg, e, velocities, error);
      MOCHI_ERROR_RETURN(error);
      if (auto* targetOwners = ecs::TryGet<CTargetOwners>(reg, e)) {
        SetArticulatedTargetVelOwner(
            TargetOwner::JointVelocities, reg.ctx<CSceneStepCounter const>().value, *targetOwners);
      }
    }
  }

  void AddArticulatedDeltaToPose(
      Span<real const> pose,
      Span<real const> deltaDofs,
      Span<real> outPose,
      Error& error) const override {
    MOCHI_ERROR_RETURN_IF_NOT_ARTICULATED();
    auto const* joints = ecs::Get<CArticulatedBodyShape const>(reg, e).shape->GetJointsData();
    auto const& poseInfo = ecs::Get<CArticulatedJointPoseInfo const>(reg, e);
    auto const& actorDofInfo = ecs::Get<CActorDofInfo const>(reg, e);
    int const numDofs = actorDofInfo.dofsSize;
    MOCHI_ERROR_IF(isize(pose) != numDofs, error, "Invalid size of pose");
    MOCHI_ERROR_IF(isize(deltaDofs) != numDofs, error, "Invalid size of delta DoFs");
    MOCHI_ERROR_IF(isize(outPose) != numDofs, error, "Invalid size of outPose");
    MOCHI_ERROR_RETURN(error);

    MOCHI_ERROR_IF_NOT(IsFinite(pose), error, "Pose values must be finite.");
    MOCHI_ERROR_IF_NOT(IsFinite(deltaDofs), error, "Delta DoF values must be finite.");
    MOCHI_ERROR_RETURN(error);

    int const poseSize = actorDofInfo.poseSize;
    if (poseSize == numDofs) {
      // If pose size and dofs match, just add the delta
      AsView(outPose) = AsConstView(deltaDofs) + AsConstView(pose);
    } else {
      // Convert dofs to pose
      MOCHI_FILO_STACK_ALLOCATOR(allocator, sizeof(real) * 4 * 256); // 4 values x 256 joints
      ColumnVector<real> poseQuaternions(poseSize, &allocator);
      articulated::ConvertDofsToPose(
          joints->jointTypes, joints->dofInfo, poseInfo, AsConstView(pose), poseQuaternions);

      // Add Lie delta
      articulated::AddLieDeltaToReducedPose(
          joints->jointTypes,
          joints->dofInfo,
          poseInfo,
          poseQuaternions,
          AsConstView(deltaDofs),
          poseQuaternions);

      // Convert back to dofs
      articulated::ConvertPoseToDofs(
          joints->jointTypes, joints->dofInfo, poseInfo, poseQuaternions, AsView(outPose));
    }
  }

  void ComputeArticulatedPoseDelta(
      Span<real const> poseBase,
      Span<real const> poseTarget,
      Span<real> outDeltaDofs,
      Error& error) const override {
    MOCHI_ERROR_RETURN_IF_NOT_ARTICULATED();
    auto const* joints = ecs::Get<CArticulatedBodyShape const>(reg, e).shape->GetJointsData();
    auto const& poseInfo = ecs::Get<CArticulatedJointPoseInfo const>(reg, e);
    auto const& actorDofInfo = ecs::Get<CActorDofInfo const>(reg, e);
    int const numDofs = actorDofInfo.dofsSize;
    MOCHI_ERROR_IF(isize(outDeltaDofs) != numDofs, error, "Invalid size of delta");
    MOCHI_ERROR_RETURN(error);

    // If necessary, convert dofs to pose
    MOCHI_FILO_STACK_ALLOCATOR(allocator, sizeof(real) * 8 * 256); // 2 x 4 values x 256 joints
    DynamicArray<real> poseContainerBase(&allocator);
    Span<real const> poseSpanBase =
        ConvertArticulatedDofsToPoseIfNeeded(poseBase, poseContainerBase, error);
    MOCHI_ERROR_RETURN(error);
    DynamicArray<real> poseContainerTarget(&allocator);
    Span<real const> poseSpanTarget =
        ConvertArticulatedDofsToPoseIfNeeded(poseTarget, poseContainerTarget, error);
    MOCHI_ERROR_RETURN(error);

    // Compute delta.
    articulated::ComputeLieDeltaReducedPose(
        joints->jointTypes,
        joints->dofInfo,
        poseInfo,
        AsConstView(poseSpanBase),
        AsConstView(poseSpanTarget),
        AsView(outDeltaDofs));
  }

  void GetArticulatedPoseDistance(
      Span<real const> poseA,
      Span<real const> poseB,
      Span<real> outTransDistances,
      Span<real> outRotDistances,
      Error& error) const override {
    MOCHI_ERROR_RETURN_IF_NOT_ARTICULATED();
    auto const* joints = ecs::Get<CArticulatedBodyShape const>(reg, e).shape->GetJointsData();
    auto const& poseInfo = ecs::Get<CArticulatedJointPoseInfo const>(reg, e);
    MOCHI_ERROR_IF_NOT(
        outTransDistances.size() == isize(joints->jointTypes), error, "Invalid output size.");
    MOCHI_ERROR_IF_NOT(
        outRotDistances.size() == isize(joints->jointTypes), error, "Invalid output size.");
    MOCHI_ERROR_RETURN(error);

    // If necessary, convert dofs to pose
    MOCHI_FILO_STACK_ALLOCATOR(allocator, sizeof(real) * 8 * 256); // 2 x 4 values x 256 joints
    DynamicArray<real> poseContainerA(&allocator);
    Span<real const> poseSpanA = ConvertArticulatedDofsToPoseIfNeeded(poseA, poseContainerA, error);
    MOCHI_ERROR_RETURN(error);
    DynamicArray<real> poseContainerB(&allocator);
    Span<real const> poseSpanB = ConvertArticulatedDofsToPoseIfNeeded(poseB, poseContainerB, error);
    MOCHI_ERROR_RETURN(error);

    // Compute distances.
    articulated::ReducedPoseDistance(
        joints->jointTypes,
        poseInfo,
        AsConstView(poseSpanA),
        AsConstView(poseSpanB),
        outTransDistances,
        outRotDistances);
  }

  bool HasArticulatedPoseController(Error& error) const override {
    MOCHI_ERROR_RETURN_IF_NOT_ARTICULATED(false);
    return ecs::Has<CControllerConstraints>(reg, e);
  }

  void AddArticulatedPoseController(PoseControllerParams const& params, Error& error) override {
    MOCHI_ERROR_RETURN_IF_NOT_ARTICULATED();
    articulated::compound::AddPoseController(reg, e, scene, params, error);
    MOCHI_ERROR_RETURN(error);
    WakeUp();
  }

  void SetArticulatedForceAndTargetPose(
      Span<real const> target,
      Span<experimental::ControlType const> controlTypes,
      Span<int const> dofOrLinkIndices,
      Error& error) {
    using experimental::ControlType;
    // The target and force setters called by this function wake the actor.

    // Local helper function - returns value count for each control type
    auto const getValueCount = [](ControlType type) -> int {
      switch (type) {
        case ControlType::SingleDof:
        case ControlType::Force:
          return 1;
        case ControlType::LinkPos:
        case ControlType::LinkRot:
          return 3;
        case ControlType::Count:
          return 0;
      }
      return 0;
    };

    MOCHI_ERROR_RETURN_IF_NOT_ARTICULATED();

    // Validate sizes
    MOCHI_ERROR_IF(
        isize(controlTypes) != isize(dofOrLinkIndices),
        error,
        "controlTypes and dofOrLinkIndices size mismatch");
    MOCHI_ERROR_RETURN(error);

    // Compute expected target size and validate
    int expectedTargetSize = 0;
    for (auto const type : controlTypes) {
      expectedTargetSize += getValueCount(type);
    }
    MOCHI_ERROR_IF(isize(target) != expectedTargetSize, error, "Target size mismatch");
    MOCHI_ERROR_IF_NOT(IsFinite(target), error, "Target values must be finite.");
    MOCHI_ERROR_RETURN(error);

    // Validate dofOrLinkIndices values and check for duplicates
    int const numDofs = GetNumDofs();
    auto const* joints = ecs::Get<CArticulatedBodyShape const>(reg, e).shape->GetJointsData();
    int const numLinks = isize(GetNestedLinkActors(ErrorAssert{})); // = num active joints

    {
      // Bool bitset arrays for O(1) duplicate detection — scoped for release after use
      {
        MOCHI_FILO_STACK_ALLOCATOR(seenAlloc, sizeof(bool) * 256 * 4);
        DynamicArray<bool> seenDofs(numDofs, false, &seenAlloc);
        DynamicArray<bool> seenLinkPos(numLinks, false, &seenAlloc);
        DynamicArray<bool> seenLinkRot(numLinks, false, &seenAlloc);
        DynamicArray<bool> jointControlledLinkJointPair(numLinks, false, &seenAlloc);

        // Check which control types exist and validate indices
        bool hasLinkTarget = false;
        bool hasPoseTarget = false;
        for (int i = 0; i < isize(controlTypes); ++i) {
          auto const type = controlTypes[i];
          int const idx = dofOrLinkIndices[i];
          switch (type) {
            case ControlType::SingleDof:
              hasPoseTarget = true;
              MOCHI_ERROR_IF(idx < 0 || idx >= numDofs, error, "DOF index out of range");
              MOCHI_ERROR_RETURN(error);
              MOCHI_ERROR_IF(seenDofs[idx], error, "DOF indices are not unique");
              seenDofs[idx] = true;
              // Mark which joint this DOF belongs to
              for (int jointIdx = 0; jointIdx < numLinks; ++jointIdx) {
                auto const& dofs = joints->dofInfo[jointIdx];
                if (idx >= dofs.offset && idx < (dofs.offset + dofs.GetSize())) {
                  jointControlledLinkJointPair[jointIdx] = true;
                  break;
                }
              }
              break;
            case ControlType::Force:
              MOCHI_ERROR_IF(idx < 0 || idx >= numDofs, error, "DOF index out of range");
              MOCHI_ERROR_RETURN(error);
              MOCHI_ERROR_IF(seenDofs[idx], error, "DOF indices are not unique");
              seenDofs[idx] = true;
              break;
            case ControlType::LinkPos:
              hasLinkTarget = true;
              MOCHI_ERROR_IF(idx < 0 || idx >= numLinks, error, "Link index out of range");
              MOCHI_ERROR_RETURN(error);
              MOCHI_ERROR_IF(
                  seenLinkPos[idx], error, "Link position control indices are not unique");
              seenLinkPos[idx] = true;
              break;
            case ControlType::LinkRot:
              hasLinkTarget = true;
              MOCHI_ERROR_IF(idx < 0 || idx >= numLinks, error, "Link index out of range");
              MOCHI_ERROR_RETURN(error);
              MOCHI_ERROR_IF(
                  seenLinkRot[idx], error, "Link rotation control indices are not unique");
              seenLinkRot[idx] = true;
              break;
            case ControlType::Count:
              MOCHI_ERROR_IF(true, error, "Invalid ControlType::Count");
              break;
          }
          MOCHI_ERROR_RETURN(error);
        }

        MOCHI_ERROR_IF(
            (hasLinkTarget || hasPoseTarget) && !ecs::Has<CControllerConstraints>(reg, e),
            error,
            "No pose controller.");
        MOCHI_ERROR_RETURN(error);

        // Validate no link-joint pair has both link and joint controls
        for (int i = 0; i < numLinks; ++i) {
          MOCHI_ERROR_IF(
              (seenLinkPos[i] || seenLinkRot[i]) && jointControlledLinkJointPair[i],
              error,
              "Cannot have both link and joint controls on the same link-joint pair");
        }
        MOCHI_ERROR_RETURN(error);

        // Get current pose
        MOCHI_FILO_STACK_ALLOCATOR(poseAlloc, sizeof(real) * 256);
        DynamicArray<real> pose(&poseAlloc);
        pose.resize_noinit(numDofs);
        GetArticulatedPose(pose, ErrorAssert{});

        // Process single-DOF controls and forces
        int targetIdx = 0;
        for (int i = 0; i < isize(controlTypes); ++i) {
          auto const type = controlTypes[i];
          if (type == ControlType::SingleDof) {
            int const idx = dofOrLinkIndices[i];
            pose[idx] = target[targetIdx];
          }
          targetIdx += getValueCount(type);
        }

        // Process 3D link controls (only if present)
        if (hasLinkTarget) {
          MOCHI_FILO_STACK_ALLOCATOR(linkAlloc, sizeof(TransformRT) * 128);
          DynamicArray<TransformRT> linkTransforms(&linkAlloc);
          linkTransforms.resize_noinit(numLinks);
          GetArticulatedLinkTransforms(linkTransforms, ErrorAssert{});

          targetIdx = 0;
          for (int i = 0; i < isize(controlTypes); ++i) {
            auto const type = controlTypes[i];
            int const idx = dofOrLinkIndices[i];
            int const valueCount = getValueCount(type);

            switch (type) {
              case ControlType::LinkPos: {
                Real3 const pos{target[targetIdx], target[targetIdx + 1], target[targetIdx + 2]};
                linkTransforms[idx].SetTranslation(pos);
                break;
              }
              case ControlType::LinkRot: {
                Real3 const rotVec{target[targetIdx], target[targetIdx + 1], target[targetIdx + 2]};
                Quaternion const rot = Quaternion::FromRotationVector(rotVec);
                linkTransforms[idx].SetRotation(rot);
                break;
              }
              case ControlType::SingleDof:
              case ControlType::Force:
              case ControlType::Count:
                break;
            }
            targetIdx += valueCount;
          }
          articulated::compound::CombinePoseAndLinkTargets(
              reg, e, pose, seenLinkPos, seenLinkRot, linkTransforms);
          SetArticulatedTargetLinkTransforms(linkTransforms, error);
          MOCHI_ERROR_RETURN(error);
        } else if (hasPoseTarget) {
          SetArticulatedTargetPose(pose, error);
          MOCHI_ERROR_RETURN(error);
        }
      } // bitset arrays released

      // Apply forces — scoped for release after use
      {
        MOCHI_FILO_STACK_ALLOCATOR(forceAlloc, (sizeof(real) + sizeof(int)) * 256);
        DynamicArray<real> forceVals(&forceAlloc);
        DynamicArray<int> forceDofs(&forceAlloc);
        forceVals.reserve(isize(controlTypes));
        forceDofs.reserve(isize(controlTypes));
        int forceTargetIdx = 0;
        for (int i = 0; i < isize(controlTypes); ++i) {
          auto const type = controlTypes[i];
          if (type == ControlType::Force) {
            forceDofs.push_back(dofOrLinkIndices[i]);
            forceVals.push_back(target[forceTargetIdx]);
          }
          forceTargetIdx += getValueCount(type);
        }
        if (!forceDofs.empty()) {
          SetExternalForcesOnDofs(forceDofs, forceVals, ErrorAssert{});
        }
      } // force arrays released
    }
  }

#undef MOCHI_ERROR_RETURN_IF_NOT_ARTICULATED

#define MOCHI_ERROR_RETURN_IF_NO_CONTROLLER(...)                                              \
  MOCHI_ERROR_RETURN(error, __VA_ARGS__);                                                     \
  MOCHI_ERROR_IF_NOT(ecs::Has<CControllerConstraints>(reg, e), error, "No pose controller."); \
  MOCHI_ERROR_RETURN(error, __VA_ARGS__);

  void RemoveArticulatedPoseController(Error& error) override {
    MOCHI_ERROR_RETURN_IF_NO_CONTROLLER();
    MOCHI_DEFER(WakeUp());

    // Destroy controller constraints
    auto const& constraints = ecs::Get<CControllerConstraints>(reg, e).impl;
    for (auto const& constraint : constraints) {
      auto& constraintInfo =
          ecs::Get<CConstraintInfo>(reg, GetEntityUnchecked(constraint.constraint->GetHandle()));
      MOCHI_ASSERT_VERBOSE(
          constraintInfo.isActorOwned, "Pose-controller constraints must be actor-owned.");
      constraintInfo.isActorOwned = false;
      scene->DestroyConstraint(constraint.constraint);
    }

    // Remove controller components
    reg.remove<
        CLinkPosController,
        CLinkRotController,
        CJointController,
        CControllerConstraints,
        CControllerTarget<TimeStep::Current>,
        CControllerTarget<TimeStep::Previous>,
        CControllerPrescribedMotion>(e);

    // Remove controller components for differentiability
    articulated::compound::RemoveDifferentiablePoseController(reg, e);
  }

  void SetArticulatedTargetLinkTransforms(Span<TransformRT const> worldFromTargets, Error& error)
      override {
    MOCHI_ERROR_RETURN_IF_NO_CONTROLLER();
    MOCHI_ERROR_IF_NOT(IsFinite(worldFromTargets), error, "Target link transforms must be finite.");
    MOCHI_ERROR_RETURN(error);
    bool const changed =
        articulated::compound::SetTargetLinkTransforms(reg, e, worldFromTargets, error);
    MOCHI_ERROR_RETURN(error);
    if (changed) {
      WakeUp();
    }
    if (auto* targetOwners = ecs::TryGet<CTargetOwners>(reg, e)) {
      SetArticulatedTargetPoseOwner(
          TargetOwner::TargetLinkTransforms,
          reg.ctx<CSceneStepCounter const>().value,
          *targetOwners);
    }
  }

  void SetArticulatedTargetPose(Span<real const> pose, Error& error) override {
    MOCHI_ERROR_RETURN_IF_NO_CONTROLLER();
    MOCHI_ERROR_IF_NOT(IsFinite(pose), error, "Target pose values must be finite.");
    MOCHI_ERROR_RETURN(error);

    // If necessary, convert dofs to pose
    MOCHI_FILO_STACK_ALLOCATOR(allocator, sizeof(real) * 4 * 256); // 4 values x 256 joints
    DynamicArray<real> poseContainer(&allocator);
    Span<real const> poseSpan = ConvertArticulatedDofsToPoseIfNeeded(pose, poseContainer, error);
    MOCHI_ERROR_RETURN(error);

    bool const changed = articulated::compound::SetTargetPose(reg, e, poseSpan, error);
    MOCHI_ERROR_RETURN(error);
    if (changed) {
      WakeUp();
    }
    if (auto* targetOwners = ecs::TryGet<CTargetOwners>(reg, e)) {
      SetArticulatedTargetPoseOwner(
          TargetOwner::TargetPose, reg.ctx<CSceneStepCounter const>().value, *targetOwners);
    }
  }

  void ResetArticulatedTargetLinkTransforms(Span<TransformRT const> worldFromTargets, Error& error)
      override {
    MOCHI_ERROR_RETURN_IF_NO_CONTROLLER();
    MOCHI_ERROR_IF_NOT(IsFinite(worldFromTargets), error, "Target link transforms must be finite.");
    MOCHI_ERROR_RETURN(error);
    articulated::compound::ResetTargetLinkTransforms(reg, e, worldFromTargets, error);
    MOCHI_ERROR_RETURN(error);
    WakeUp();
    SetArticulatedTargetOwnersAfterReset(TargetOwner::ResetTargetLinkTransforms);
  }

  void ResetArticulatedTargetPose(Span<real const> pose, Error& error) override {
    MOCHI_ERROR_RETURN_IF_NO_CONTROLLER();
    MOCHI_ERROR_IF_NOT(IsFinite(pose), error, "Target pose values must be finite.");
    MOCHI_ERROR_RETURN(error);

    // If necessary, convert dofs to pose
    MOCHI_FILO_STACK_ALLOCATOR(allocator, sizeof(real) * 4 * 256); // 4 values x 256 joints
    DynamicArray<real> poseContainer(&allocator);
    Span<real const> poseSpan = ConvertArticulatedDofsToPoseIfNeeded(pose, poseContainer, error);
    MOCHI_ERROR_RETURN(error);

    articulated::compound::ResetTargetPose(reg, e, poseSpan, error);
    MOCHI_ERROR_RETURN(error);
    WakeUp();
    SetArticulatedTargetOwnersAfterReset(TargetOwner::ResetTargetPose);
  }

  void SetArticulatedTargetVelocity(Span<real const> velocity, Error& error) override {
    MOCHI_ERROR_RETURN_IF_NO_CONTROLLER();
    MOCHI_ERROR_IF_NOT(IsFinite(velocity), error, "Target velocity values must be finite.");
    MOCHI_ERROR_RETURN(error);
    articulated::compound::SetTargetJointVelocities(reg, e, velocity, error);
    MOCHI_ERROR_RETURN(error);
    WakeUp();
    if (auto* targetOwners = ecs::TryGet<CTargetOwners>(reg, e)) {
      SetArticulatedTargetVelOwner(
          TargetOwner::TargetVelocity, reg.ctx<CSceneStepCounter const>().value, *targetOwners);
    }
  }

  Span<PoseConstraintInfo const> GetArticulatedPoseConstraints(Error& error) const override {
    MOCHI_ERROR_RETURN(error, {});
    auto const* constraints = MOCHI_TRY_GET(CControllerConstraints const, reg, e, error);
    MOCHI_ERROR_RETURN(error, {});
    return constraints->info;
  }

  void GetArticulatedPoseControllerParams(PoseControllerParams& outParams, Error& error)
      const override {
    MOCHI_ERROR_RETURN_IF_NO_CONTROLLER();
    articulated::compound::GetPoseControllerParams(reg, e, outParams, error);
  }

  void SetArticulatedPoseControllerParams(PoseControllerParams const& params, Error& error)
      override {
    MOCHI_ERROR_RETURN_IF_NO_CONTROLLER();
    // Each constraint setter called here wakes the actor if its value changes.
    articulated::compound::SetPoseControllerParams(reg, e, params, error);
  }

  void GetArticulatedTargetPose(Span<real> outPose, Error& error) const override {
    MOCHI_ERROR_RETURN_IF_NO_CONTROLLER();
    MOCHI_ERROR_IF(outPose.size() != GetNumDofs(), error, "Invalid pose size");
    MOCHI_ERROR_RETURN(error);

    auto pose =
        MakeConstSpan(ecs::Get<CControllerTarget<TimeStep::Current> const>(reg, e).JointPose());

    // Copy the pose or convert pose to dofs if necessary
    if (pose.size() == outPose.size()) {
      std::ranges::copy(pose, outPose.begin());
    } else {
      auto const* joints = ecs::Get<CArticulatedBodyShape const>(reg, e).shape->GetJointsData();
      auto const& poseInfo = ecs::Get<CArticulatedJointPoseInfo const>(reg, e);
      articulated::ConvertPoseToDofs(
          joints->jointTypes, joints->dofInfo, poseInfo, AsConstView(pose), AsView(outPose));
    }
  }

  void GetArticulatedTargetLinkTransforms(Span<TransformRT> outWorldFromTargets, Error& error)
      const override {
    MOCHI_ERROR_RETURN_IF_NO_CONTROLLER();
    articulated::compound::GetTargetLinkTransforms(reg, e, outWorldFromTargets, error);
  }

  Span<real const> GetArticulatedControllerForce(Error& error) const override {
    MOCHI_ERROR_RETURN_IF_NO_CONTROLLER({});
    return articulated::compound::GetPoseControllerForce(reg, e, error);
  }

#undef MOCHI_ERROR_RETURN_IF_NO_CONTROLLER

  // Look up a component and return one of its member variables as a Span<real const>.
  // Used for accessing query results.
  template <typename ComponentT, typename MemberT>
  Span<real const> GetQueryResultSpan(MemberT ComponentT::* member, Error& error) const {
    auto const* component = MOCHI_TRY_GET(ComponentT, reg, e, error);
    MOCHI_ERROR_RETURN(error, {});
    auto result = MakeSpan(component->*member);
    MOCHI_ERROR_IF(
        result.empty(),
        error,
        "The data is not available. If you registered the query, then the results should be available after the next simulation step.");
    return result;
  }

  Span<real const> GetNodePositionsLocal(Error& error) const override {
    return GetQueryResultSpan(&CQueryNodePositions::nodePositions, error);
  }

  void SetZeroDisplacementsAndVelocities(Error& error) override {
    MOCHI_ERROR_RETURN(error);
    MOCHI_PROFILE_SCOPE();

    if (ecs::Has<TagRodActor>(reg, e)) {
      // The frame axes hold the accumulated twist, so reset them along with the twist DoFs.
      auto& currPose = ecs::Get<CRodPose<TimeStep::Current>>(reg, e).value;
      currPose.displacements.SetZero();
      currPose.frameAxes = ecs::Get<CReferenceElementFrameAxes const>(reg, e).axes;
      ecs::Get<CRodPose<TimeStep::Previous>>(reg, e).value = currPose;
      ecs::Get<CVelocitySlice<real, TimeStep::Current>>(reg, e).value.SetZero();
      ecs::Get<CVelocitySlice<real, TimeStep::Previous>>(reg, e).value.SetZero();
    } else {
      auto* currDispl = ecs::TryGet<CDisplacementSlice<real, TimeStep::Current>>(reg, e);
      MOCHI_ERROR_IF(
          currDispl == nullptr, error, "CDisplacementSlice<real, TimeStep::Current> required.");
      auto* prevDispl = ecs::TryGet<CDisplacementSlice<real, TimeStep::Previous>>(reg, e);
      MOCHI_ERROR_IF(
          prevDispl == nullptr, error, "CDisplacementSlice<real, TimeStep::Previous> required.");
      auto* currVel = ecs::TryGet<CVelocitySlice<real, TimeStep::Current>>(reg, e);
      MOCHI_ERROR_IF(
          currVel == nullptr, error, "CVelocitySlice<real, TimeStep::Current> required.");
      auto* prevVel = ecs::TryGet<CVelocitySlice<real, TimeStep::Previous>>(reg, e);
      MOCHI_ERROR_IF(
          prevVel == nullptr, error, "CVelocitySlice<real, TimeStep::Previous> required.");
      MOCHI_ERROR_RETURN(error);
      currDispl->value.SetZero();
      prevDispl->value.SetZero();
      currVel->value.SetZero();
      prevVel->value.SetZero();
    }

    if (ecs::Has<TagNestedSoftActor>(reg, e)) {
      ScopedSchedulerBinding schedulerBinding(assert_cast<SceneImpl*>(scene));
      skinned::SynchronizeAfterExternalChange(reg, e);
    }

    // External state changes invalidate step history.
    InvalidateActorStepHistory(reg, e);
    WakeUp();
  }

  Span<real const> GetElementsDeformationGradient(Error& error) const override {
    return GetQueryResultSpan(
        &CQueryElementsDeformationGradient::elementsDeformationGradient, error);
  }

  void SetNodePositionsLocal(Span<real const> positionsLocal, Error& error) override {
    ScopedSchedulerBinding schedulerBinding(assert_cast<SceneImpl*>(scene));

    mochi::SetNodePositionsLocal(reg, e, positionsLocal, error);
    MOCHI_ERROR_RETURN(error);
    WakeUp();
  }

  Span<real const> GetNodeVelocitiesLocal(Error& error) const override {
    MOCHI_ERROR_IF_NOT(
        ecs::Has<TagDeformableActor>(reg, e),
        error,
        "GetNodeVelocitiesLocal is only supported for soft, shell and rod actors.");
    MOCHI_ERROR_IF(
        ecs::Has<TagNestedSoftActor>(reg, e),
        error,
        "GetNodeVelocitiesLocal is not currently implemented for nested soft actors, whose "
        "velocities combine their links' motion with their own deformation.");
    MOCHI_ERROR_RETURN(error, {});
    return ecs::Get<CVelocitySlice<real, TimeStep::Current> const>(reg, e).value;
  }

  void SetNodeVelocitiesLocal(Span<real const> velocitiesLocal, Error& error) override {
    mochi::SetNodeVelocitiesLocal(reg, e, velocitiesLocal, error);
    MOCHI_ERROR_RETURN(error);
    WakeUp();
  }

  Span<real const> GetSurfaceMeshNodeNormalsLocal(Error& error) const override {
    return GetQueryResultSpan(&CQuerySurfaceNodeNormals::nodeNormals, error);
  }

  Span<real const> GetVisualMeshNodePositionsLocal(Error& error) const override {
    return GetQueryResultSpan(&CQueryVisualNodePositions::nodePositions, error);
  }

  Span<real const> GetVisualMeshNodeNormalsLocal(Error& error) const override {
    return GetQueryResultSpan(&CQueryVisualNodeNormals::nodeNormals, error);
  }

  Span<real const> GetContactSkinMeshNodePositionsLocal(Error& error) const override {
    return GetQueryResultSpan(&CQueryContactSkinNodePositions::nodePositions, error);
  }

  Span<real const> GetContactSkinMeshNodeNormalsLocal(Error& error) const override {
    return GetQueryResultSpan(&CQueryContactSkinNodeNormals::nodeNormals, error);
  }

  Span<int const> GetBoundaryConditionDofIndices() const override {
    auto const* bc = ecs::TryGet<CDofPositionsBC>(reg, e); // optional component
    return bc ? bc->dofIndices : Span<int const>{};
  }

  Span<real const> GetBoundaryConditionDofValuesWorld() const override {
    auto const* bc = ecs::TryGet<CDofPositionsBC>(reg, e); // optional component
    return bc ? bc->dofValues : Span<real const>{};
  }

  static void ErrorIfBoundaryConditionSetterUnsupported(
      entt::registry const& reg,
      entt::entity e,
      Error& error) {
    MOCHI_ERROR_IF(
        ecs::Has<TagNestedSoftActor>(reg, e),
        error,
        "Boundary condition setters are not supported for nested soft actors.");
    MOCHI_ERROR_IF(
        ecs::Has<TagArticulatedLinkActor>(reg, e),
        error,
        "Boundary condition setters are not supported for nested link actors. Set boundary conditions on the articulated actor instead.");
    MOCHI_ERROR_IF(
        ecs::Has<TagRodActor>(reg, e),
        error,
        "Boundary conditions are not supported for rod actors. Use constraints instead.");
  }

  // The state captured after a differentiable step must hold the boundary conditions of the step.
  static bool IsBoundaryConditionChangeRefused(entt::registry const& reg) {
    return reg.try_ctx<TagDifferentiabilityEnabled>() && reg.try_ctx<TagInPostStepCallbacks>();
  }

  // A getter can supply a subspan of the array we are about to grow. DynamicArray::append
  // requires a disjoint source, so copy only in that case.
  template <typename T>
  static void AppendBoundaryConditionDofs(Span<T const> entries, DynamicArray<T>& outDofs) {
    if (std::less_equal<>{}(outDofs.begin(), entries.data()) &&
        std::less<>{}(entries.data(), outDofs.end())) {
      outDofs.append(DynamicArray<T>(entries));
    } else {
      outDofs.append(entries);
    }
  }

  void AddBoundaryConditionDofsWorldImpl(
      Span<int const> dofIndices,
      Span<real const> dofValuesWorld,
      bool isPermanent,
      Error& error) {
    MOCHI_PROFILE_SCOPE();
    ErrorIfBoundaryConditionSetterUnsupported(reg, e, error);
    MOCHI_ERROR_RETURN(error);

    // General error checking
    auto const* dofInfo = MOCHI_TRY_GET(CActorDofInfo, reg, e, error);
    MOCHI_ERROR_IF(
        (ecs::Has<TagRomActor>(reg, e)),
        error,
        "ROM actors do not yet support boundary conditions.");
    MOCHI_ERROR_IF(
        !ecs::Has<CDofPositionsBC>(reg, e),
        error,
        "This type of actor does not support boundary conditions.");
    MOCHI_ERROR_IF(
        IsBoundaryConditionChangeRefused(reg),
        error,
        "Boundary conditions cannot be added in post-step callbacks while differentiability is enabled. Add them before the step.");
    MOCHI_ERROR_IF(dofIndices.size() != dofValuesWorld.size(), error, "Array size mismatch");
    MOCHI_ERROR_IF_NOT(
        IsFinite(dofValuesWorld), error, "Boundary condition values must be finite.");
    MOCHI_ERROR_RETURN(error);
    int const numDofs = GetNumDofs();
    for (int i : dofIndices) {
      MOCHI_ERROR_IF(i < 0 || i >= numDofs, error, "Dof index out-of-range");
    }
    MOCHI_ERROR_RETURN(error);

    if (dofIndices.empty()) {
      return;
    }

    Span<int const> poseIndices = dofIndices;
    Span<real const> poseValues = dofValuesWorld;
    auto addBCs = [&]() {
      auto& bc = ecs::Get<CDofPositionsBC>(reg, e);
      int const dofBegin = isize(bc.dofIndices);
      int const poseBegin = isize(bc.poseIndices);
      int const colValueBegin = isize(bc.colValueIndices);

      bc.poseIndices.append(poseIndices);
      bc.poseValues.append(poseValues);
      AppendBoundaryConditionDofs(dofIndices, bc.dofIndices);
      AppendBoundaryConditionDofs(dofValuesWorld, bc.dofValues);

      // Append cache for efficient column zeroing in sparse and block sparse actor matrices. It
      // indexes the dresidual the solver uses, the reduced one for articulated actors.
      if (auto const* actorSnle = ecs::TryGet<CActorSnle const>(reg, e)) {
        AppendColValueIndexCache(
            AsConstView(
                actorSnle->UseReduced() ? actorSnle->reducedDResidual : actorSnle->fullDResidual),
            MakeConstSpan(bc.dofIndices).subspan(dofBegin),
            bc.colValueIndices);
      }

      if (isPermanent) {
        bc.permanentRanges.push_back(
            CDofPositionsBC::PermanentRange{
                .dofBegin = dofBegin,
                .dofCount = isize(bc.dofIndices) - dofBegin,
                .poseBegin = poseBegin,
                .poseCount = isize(bc.poseIndices) - poseBegin,
                .colValueBegin = colValueBegin,
                .colValueCount = isize(bc.colValueIndices) - colValueBegin,
            });
      }

      // A duplicate-free set has at most one boundary condition per DoF, so exceeding the DoF count
      // means some DoF has duplicates. This usually happens when boundary conditions are added to
      // the same DoFs without an intervening ClearBoundaryConditions, which increases the per-step
      // cost. It is legal (last value wins) but almost always a mistake.
      if (isize(bc.dofIndices) > numDofs) {
        MOCHI_LOG_WARNING(
            "Boundary condition count exceeds the actor's degree-of-freedom count, indicating at "
            "least one DoF has duplicate boundary conditions. Duplicates increase the per-step "
            "cost. Consider calling ClearBoundaryConditions before re-adding.");
      }

      WakeUp();
    };

    if (ecs::HasAny<TagSoftActor, TagShellActor>(reg, e)) {
      // Soft actor
      MOCHI_ERROR_IF(
          (dofIndices.size() % 3) != 0,
          error,
          "For soft and shell actors, you must specify all 3 DOFs for each node.");
      MOCHI_ERROR_RETURN(error);
      for (int i = 0; i < isize(dofIndices); i += 3) {
        MOCHI_ERROR_IF(
            ((dofIndices[i] % 3) != 0) || (dofIndices[i + 1] != dofIndices[i] + 1) ||
                (dofIndices[i + 2] != dofIndices[i] + 2),
            error,
            "For soft and shell actors, you must specify all 3 DOFs for each node, in order.");
      }
      MOCHI_ERROR_RETURN(error);
      addBCs();
      return;
    }

    // Rigid and articulated actors require sorted indices
    for (int i = 1; i < isize(dofIndices); ++i) {
      MOCHI_ERROR_IF(dofIndices[i] <= dofIndices[i - 1], error, "Indices must be sorted");
    }
    MOCHI_ERROR_RETURN(error);

    auto hasSomeRotation = [&](Span<int const> rotInds) {
      return std::find_first_of(
                 dofIndices.begin(), dofIndices.end(), rotInds.begin(), rotInds.end()) !=
          dofIndices.end();
    };

    auto hasAllRotations = [&](Span<int const> rotInds) {
      return std::ranges::includes(dofIndices, rotInds);
    };

    auto hasPartialRotationBCs = [&](Span<int const> rotInds) {
      return hasSomeRotation(rotInds) != hasAllRotations(rotInds);
    };

    if (ecs::Has<TagRigidActor>(reg, e)) {
      // Rigid actor
      std::array<int, RigidSize::kDRot> constexpr kRotInds = {
          RigidSize::kDTrans, RigidSize::kDTrans + 1, RigidSize::kDTrans + 2};
      MOCHI_ERROR_IF(hasPartialRotationBCs(kRotInds), error, "Rotation BCs must be all or none.");
    } else {
      // Articulated actor
      MOCHI_ASSERT_VERBOSE(ecs::Has<TagArticulatedActor>(reg, e), "Unexpected actor type");
      auto const* joints = ecs::Get<CArticulatedBodyShape const>(reg, e).shape->GetJointsData();
      for (auto const& dof : joints->dofInfo) {
        if (dof.rotSize <= 1) {
          continue;
        }
        std::array<int, RigidSize::kDRot> rotIndsStorage MOCHI_NO_INIT;
        auto const rotInds = MakeSpan(rotIndsStorage).subspan(0, dof.rotSize);
        std::iota(rotInds.begin(), rotInds.end(), dof.GetRotOffset());
        MOCHI_ERROR_IF(hasPartialRotationBCs(rotInds), error, "Rotation BCs must be all or none.");
      }
    }
    MOCHI_ERROR_RETURN(error);

    // If necessary, convert DoF indices and values to pose. addBCs() reads the outputs through
    // poseIndices and poseValues, so they and their allocator must outlive it.
    MOCHI_FILO_STACK_ALLOCATOR(allocator, sizeof(real) * 6 * 256); // 6 arrays, up to 256 DoFs
    DynamicArray<int> poseIndContainer(&allocator);
    DynamicArray<real> poseValContainer(&allocator);
    if (dofInfo->poseSize != dofInfo->dofsSize) {
      // Reserve the outputs before the temporaries, which this scope frees first (FILO). Reserving
      // the pose size means the outputs never grow.
      poseIndContainer.reserve(dofInfo->poseSize);
      poseValContainer.reserve(dofInfo->poseSize);

      // Create temp vectors for all DoFs and indices
      DynamicArray<real> dofs(dofInfo->dofsSize, 0_r, &allocator);
      DynamicArray<bool> indsDofs(dofInfo->dofsSize, false, &allocator);
      for (int i = 0; i < dofIndices.size(); ++i) {
        dofs[dofIndices[i]] = dofValuesWorld[i];
        indsDofs[dofIndices[i]] = true;
      }

      // Convert to pose and indices. The conversions write every pose entry, so neither array
      // needs initializing.
      DynamicArray<real> pose(&allocator);
      pose.resize_noinit(dofInfo->poseSize);
      DynamicArray<bool> indsPose(&allocator);
      indsPose.resize_noinit(dofInfo->poseSize);
      if (ecs::Has<TagRigidActor>(reg, e)) {
        ConvertRigidDofsToPose(dofs, pose);
        ConvertRigidDofFlagsToPoseFlags(indsDofs, indsPose);
      } else {
        MOCHI_ASSERT_VERBOSE(ecs::Has<TagArticulatedActor>(reg, e), "Unexpected actor type");
        auto const* joints = ecs::Get<CArticulatedBodyShape const>(reg, e).shape->GetJointsData();
        auto const& poseInfo = ecs::Get<CArticulatedJointPoseInfo const>(reg, e);
        articulated::ConvertDofsToPose(
            joints->jointTypes, joints->dofInfo, poseInfo, AsConstView(dofs), AsView(pose));
        articulated::ConvertDofFlagsToPoseFlags(
            joints->jointTypes, joints->dofInfo, poseInfo, indsDofs, indsPose);
      }

      // Extract the required pose values and indices
      for (int i = 0; i < indsPose.size(); ++i) {
        if (indsPose[i]) {
          poseIndContainer.push_back(i);
          poseValContainer.push_back(pose[i]);
        }
      }
      poseIndices = poseIndContainer;
      poseValues = poseValContainer;
    }
    addBCs();
  }

  void AddBoundaryConditionDofsWorld(
      Span<int const> dofIndices,
      Span<real const> dofValuesWorld,
      Error& error) override {
    constexpr bool kIsPermanent = false;
    AddBoundaryConditionDofsWorldImpl(dofIndices, dofValuesWorld, kIsPermanent, error);
  }

  void AddBoundaryConditionDofsWorldPermanent(
      Span<int const> dofIndices,
      Span<real const> dofValuesWorld,
      Error& error) override {
    constexpr bool kIsPermanent = true;
    AddBoundaryConditionDofsWorldImpl(dofIndices, dofValuesWorld, kIsPermanent, error);
  }

  // Length of nodePositionsWorld = kSpaceDim * nodeIndices.size(). This is equivalent to calling
  // AddBoundaryConditionDofsWorld with 3 times as many indices of the form
  // ((3 * i + 0), (3 * i + 1), (3 * i + 2)) for each node. Optionally, make the BCs permanent
  // (i.e., they cannot be cleared once created).
  void AddBoundaryConditionNodesWorldImpl(
      Span<int const> nodeIndices,
      Span<real const> nodePositionsWorld,
      bool isPermanent,
      Error& error) {
    ErrorIfBoundaryConditionSetterUnsupported(reg, e, error);
    MOCHI_ERROR_RETURN(error);

    MOCHI_ERROR_IF(
        !(ecs::HasAny<TagSoftActor, TagShellActor>(reg, e)),
        error,
        "This function is only supported by soft and shell actors. For other types of actors, use AddBoundaryConditionDofsWorld.");
    MOCHI_ERROR_RETURN(error);

    // NOTE: To avoid the allocation of a temporary std::vector, we could write to CDofPositionsBC
    // directly, but for now it is nice to keep everything going through one code path.
    std::vector<int> dofIndices;
    dofIndices.reserve(nodeIndices.size());
    for (int i = 0; i < isize(nodeIndices); ++i) {
      int iDof = 3 * nodeIndices[i];
      dofIndices.push_back(iDof + 0);
      dofIndices.push_back(iDof + 1);
      dofIndices.push_back(iDof + 2);
    }
    return AddBoundaryConditionDofsWorldImpl(dofIndices, nodePositionsWorld, isPermanent, error);
  }

  void AddBoundaryConditionNodesWorld(
      Span<int const> nodeIndices,
      Span<real const> nodePositionsWorld,
      Error& error) override {
    constexpr bool kIsPermanent = false;
    AddBoundaryConditionNodesWorldImpl(nodeIndices, nodePositionsWorld, kIsPermanent, error);
  }

  void AddBoundaryConditionNodesWorldPermanent(
      Span<int const> nodeIndices,
      Span<real const> nodePositionsWorld,
      Error& error) override {
    constexpr bool kIsPermanent = true;
    AddBoundaryConditionNodesWorldImpl(nodeIndices, nodePositionsWorld, kIsPermanent, error);
  }

  void AddBoundaryConditionConstrainedNodesAtRestImpl(bool isPermanent, Error& error) {
    ErrorIfBoundaryConditionSetterUnsupported(reg, e, error);
    MOCHI_ERROR_RETURN(error);

    MOCHI_ERROR_IF(
        !(ecs::HasAny<TagSoftActor, TagShellActor>(reg, e)),
        error,
        "This function is only supported by soft and shell actors.");
    auto const* shapeComp = MOCHI_TRY_GET(CShape, reg, e, error);
    MOCHI_ERROR_RETURN(error);

    Span<int const> constrainedNodes;
    Span<real const> referencePositions;
    if (auto const* tetShape = dynamic_cast<TetrahedralMeshShape const*>(shapeComp->shape.get())) {
      referencePositions = Flatten(tetShape->GetMesh()->GetNodeCoordinates());
      if (auto const& data = tetShape->GetMeshConstrainedNodes()) {
        constrainedNodes = data->constrainedNodes;
      }
    } else if (
        auto const* triShape = dynamic_cast<TriangularMeshShape const*>(shapeComp->shape.get())) {
      referencePositions = Flatten(triShape->GetMesh()->GetNodeCoordinates());
      if (auto const& data = triShape->GetMeshConstrainedNodes()) {
        constrainedNodes = data->constrainedNodes;
      }
    } else {
      MOCHI_ERROR_SET(error, "This function requires a tetrahedral or triangular mesh.");
    }

    if (!constrainedNodes.empty()) {
      VMatrix4x4r const worldFromLocalT =
          ToVMatrix4x4Transpose(ecs::Get<CRootTransform const>(reg, e).worldFromLocal);
      auto const referencePositions3 = Unflatten<Real3 const>(referencePositions);
      DynamicArray<Real3> constrainedPositionsWorld;
      constrainedPositionsWorld.reserve(constrainedNodes.size());
      for (int idx : constrainedNodes) {
        Vec4r const referencePositionLocal = ToSimd(referencePositions3[idx], 1_r);
        constrainedPositionsWorld.emplace_back(
            ToReal3(DotVecMat4x4(referencePositionLocal, worldFromLocalT)));
      }

      AddBoundaryConditionNodesWorldImpl(
          constrainedNodes, Flatten(MakeSpan(constrainedPositionsWorld)), isPermanent, error);
    }
  }

  void AddBoundaryConditionConstrainedNodesAtRest(Error& error) override {
    constexpr bool kIsPermanent = false;
    AddBoundaryConditionConstrainedNodesAtRestImpl(kIsPermanent, error);
  }

  void AddBoundaryConditionConstrainedNodesAtRestPermanent(Error& error) override {
    constexpr bool kIsPermanent = true;
    AddBoundaryConditionConstrainedNodesAtRestImpl(kIsPermanent, error);
  }

  void ClearBoundaryConditions() override {
    if (IsBoundaryConditionChangeRefused(reg)) {
      MOCHI_LOG_ERROR(
          "Boundary conditions cannot be cleared in post-step callbacks while differentiability "
          "is enabled. The call is ignored. Clear them before the step.");
      return;
    }
    auto* bc = ecs::TryGet<CDofPositionsBC>(reg, e); // Optional component
    if (bc && bc->Clear()) {
      WakeUp();
    }
  }

  void SetExternalForcesOnDofs(
      Span<int const> dofIndices,
      Span<real const> forceValues,
      Error& error) override {
    MOCHI_ERROR_RETURN(error);

    MOCHI_ERROR_IF(dofIndices.size() != forceValues.size(), error, "Sizes do not match.");
    MOCHI_ERROR_IF_NOT(IsFinite(forceValues), error, "External forces must be finite.");
    auto* externalForces = ecs::TryGet<CExternalForces>(reg, e);
    MOCHI_ERROR_IF_NOT(externalForces, error, "This actor does not support external forces.");
    MOCHI_ERROR_RETURN(error);

    if (dofIndices.empty()) {
      ClearExternalForces();
      return;
    }

    int const numDofs = ecs::Get<CActorDofInfo const>(reg, e).dofsSize;
    MOCHI_ERROR_IF(
        Min(dofIndices) < 0 || Max(dofIndices) >= numDofs,
        error,
        "External force DoFs out of range.");
    MOCHI_ERROR_RETURN(error);
    MOCHI_ERROR_IF_NOT(IsUnique(dofIndices), error, "External force DoF indices must be unique.");
    MOCHI_ERROR_RETURN(error);
    if (ecs::Has<TagRodActor>(reg, e) && !ecs::Get<CPolylineMesh>(reg, e).isClosedLoop) {
      int const paddingDofIndex = numDofs - 1;
      for (int i = 0; i < isize(dofIndices); ++i) {
        MOCHI_ERROR_IF(
            dofIndices[i] == paddingDofIndex && forceValues[i] != 0_r,
            error,
            "Attempting to apply external torque to non-physical padding DoF.");
      }
      MOCHI_ERROR_RETURN(error);
    }

    // Assign the dofs and forces for this actor, regardless if some other dofs were receiving
    // forces.
    externalForces->dofs.assign(dofIndices.begin(), dofIndices.end());
    externalForces->forces.assign(forceValues.begin(), forceValues.end());
    RecordExternalForcesWrite();
    WakeUp();
  }

  void ClearExternalForces() override {
    auto* externalForces = ecs::TryGet<CExternalForces>(reg, e); // optional component
    if (externalForces && !externalForces->Empty()) {
      externalForces->Clear();
      WakeUp();
    }
    RecordExternalForcesWrite();
  }

  // Records a write of the external forces for back-propagation. No-op for non-differentiable
  // actors.
  void RecordExternalForcesWrite() {
    if (auto* setStep = ecs::TryGet<CExternalForcesSetStep>(reg, e)) {
      setStep->value = reg.ctx<CSceneStepCounter const>().value;
    }
  }

  void GetExternalForces(Span<real> outForces, Error& error) const override {
    int const numDofs = GetNumDofs();
    MOCHI_ERROR_IF(isize(outForces) != numDofs, error, "outForces size must equal number of DOFs.");
    MOCHI_ERROR_RETURN(error);
    std::ranges::fill(outForces, real{});
    auto const* ef = ecs::TryGet<CExternalForces const>(reg, e);
    if (ef && !ef->Empty()) {
      for (int i = 0; i < isize(ef->dofs); ++i) {
        outForces[ef->dofs[i]] = ef->forces[i];
      }
    }
  }

  Span<ContactPoint const> GetContactPointsWorld(Error& error) const override {
    auto* query = ecs::TryGet<CQueryContactPoints>(reg, e);
    MOCHI_ERROR_IF(
        !query || !query->isInitialized,
        error,
        "If you registered the query, then the results should be available after the next simulation step.");
    MOCHI_ERROR_RETURN(error, {});
    return query->contactPoints;
  }

  SdfDistances GetSdfDistances(Error& error) const override {
    auto* query = ecs::TryGet<CQuerySdfDistances>(reg, e);
    MOCHI_ERROR_IF(
        !query,
        error,
        "If you registered the query, then the results should be available after the next simulation step.");
    MOCHI_ERROR_RETURN(error, {});
    return SdfDistances{
        .sampleIndices = query->sampleIndices,
        .worldPositions = query->worldPositions,
        .distances = query->distances,
        .distanceGrads = query->distanceGrads,
    };
  }

  Span<NodeContactForce const> GetNodeContactForcesWorld(Error& error) const override {
    auto* query = ecs::TryGet<CQueryNodeContactForces>(reg, e);
    MOCHI_ERROR_IF(
        !query || !query->isInitialized,
        error,
        "If you registered the query, then the results should be available after the next simulation step.");
    MOCHI_ERROR_RETURN(error, {});
    return query->nodeContactForces;
  }

#define MOCHI_ERROR_RETURN_IF_NO_CONTACT_QUERY(...)                                                         \
  MOCHI_ERROR_RETURN(error, __VA_ARGS__);                                                                   \
  auto* query = ecs::TryGet<CQueryActorContactForces>(reg, e);                                              \
  MOCHI_ERROR_IF(                                                                                           \
      !query || !query->isInitialized,                                                                      \
      error,                                                                                                \
      "If you registered the query, then the results should be available after the next simulation step."); \
  MOCHI_ERROR_RETURN(error, __VA_ARGS__);

  Real3 GetContactForceWorld(Error& error) const override {
    MOCHI_ERROR_RETURN_IF_NO_CONTACT_QUERY({});

    return ToReal3(query->GetTotalForce());
  }

  Real3 GetContactTorqueWorld(Error& error) const override {
    MOCHI_ERROR_IF_NOT(
        ecs::Has<TagRigidActor>(reg, e),
        error,
        "GetContactTorqueWorld only supported for rigid actors.");
    MOCHI_ERROR_RETURN_IF_NO_CONTACT_QUERY({});

    return ToReal3(query->GetTotalTorque());
  }

  Real3 GetContactForceFromActorWorld(Actor const* other, Error& error) const override {
    MOCHI_ERROR_RETURN_IF_NO_CONTACT_QUERY({});

    // Check that the other actor is valid
    MOCHI_ERROR_IF(!other, error, "Invalid actor");
    MOCHI_ERROR_RETURN(error, {});
    auto otherEntity = GetEntity(reg, other->GetHandle(), error);
    MOCHI_ERROR_RETURN(error, {});

    // Add the force
    return ToReal3(query->GetForce(otherEntity));
  }

#undef MOCHI_ERROR_RETURN_IF_NO_CONTACT_QUERY

  QueryHandle RegisterQuery(QueryType type, Error& error) override {
    auto* sceneImpl = assert_cast<SceneImpl*>(scene);
    // Bind scheduler because static actors force kComputeImmediately to true.
    ScopedSchedulerBinding schedulerBinding(sceneImpl);

    constexpr bool kComputeImmediately = false;
    return sceneImpl->RegisterQuery(e, type, kComputeImmediately, error);
  }

  QueryHandle RegisterQueryAndCompute(QueryType type, Error& error) override {
    auto* sceneImpl = assert_cast<SceneImpl*>(scene);
    ScopedSchedulerBinding schedulerBinding(sceneImpl);

    constexpr bool kComputeImmediately = true;
    return sceneImpl->RegisterQuery(e, type, kComputeImmediately, error);
  }

  void CancelQuery(QueryHandle handle) override {
    mochi::CancelQuery(reg, e, handle);
  }

  bool IsQuerySupported(QueryType type) const override {
    Error error;
    SetErrorIfQueryNotSupported(reg, e, type, error);
    return error.IsOK();
  }

  void SetUserData(void* userData) override {
    reg.emplace_or_replace<CUserData>(e, userData);
  }

  void* GetUserData() const override {
    auto const* cdata = ecs::TryGet<CUserData>(reg, e);
    return cdata ? cdata->userData : nullptr;
  }

  bool IsNestedLinkActor() const override {
    return ecs::Has<TagArticulatedLinkActor>(reg, e);
  }

  ActorHandle GetArticulatedActor(Error& error) const override {
    MOCHI_ERROR_RETURN(error, {});
    if (auto const* articulated = ecs::TryGet<CArticulatedEntity const>(reg, e)) {
      return GetActorHandle(articulated->entity, scene->GetHandle());
    }
    if (auto const* composition = ecs::TryGet<CSkinnedComposition const>(reg, e)) {
      return composition->articulatedHandle;
    }
    MOCHI_ERROR_SET(error, "Actor is not a nested link or nested soft actor.");
    return {};
  }

#define MOCHI_ERROR_RETURN_IF_NOT_LINK(...)                                   \
  MOCHI_ERROR_RETURN(error, __VA_ARGS__);                                     \
  auto const* articulated = ecs::TryGet<CArticulatedEntity const>(reg, e);    \
  MOCHI_ERROR_IF_NOT(articulated, error, "Actor is not an articulated link"); \
  MOCHI_ERROR_RETURN(error, __VA_ARGS__);

  bool IsNestedSoftActor() const override {
    return ecs::Has<TagNestedSoftActor>(reg, e);
  }

  Span<real const> GetArticulatedJacobian(Error& error) const override {
    MOCHI_ERROR_RETURN_IF_NOT_LINK({});
    auto const& jacobian = ecs::Get<CArticulatedJacobian const>(reg, articulated->entity).value;
    auto& rows = ecs::Get<CArticulatedLinkJacobianRows>(reg, e).value;
    rows.Resize(RigidSize::kDAll, jacobian.NumDofs());
    jacobian.LinkToDense(articulated->linkIndex, rows);
    return rows;
  }
#undef MOCHI_ERROR_RETURN_IF_NOT_LINK

  void RequestSleep() override {
    sleep::RequestSleep(reg, e);
  }

  bool CanSleep() const override {
    return sleep::CanSleep(reg, e);
  }

  void SetCanSleep(bool canSleep) override {
    sleep::SetCanSleep(reg, e, canSleep);
  }

  MOCHI_STRUCT_BEGIN(mochi::ActorInterfaceImpl)
  MOCHI_BASE_CLASS(mochi::Actor)
  MOCHI_STRUCT_END()
};

} // namespace

// Experimental API

void experimental::SetArticulatedForceAndTargetPose(
    Actor* actor,
    Span<real const> target,
    Span<experimental::ControlType const> controlTypes,
    Span<int const> dofOrLinkIndices,
    Error& error) {
  MOCHI_ERROR_IF(!actor, error, "Invalid actor.");
  MOCHI_ERROR_RETURN(error);
  auto* actorImpl = dynamic_cast<ActorInterfaceImpl*>(actor);
  MOCHI_ERROR_IF(!actorImpl, error, "Invalid actor implementation.");
  MOCHI_ERROR_RETURN(error);
  // The target and force setters called here wake the actor.
  actorImpl->SetArticulatedForceAndTargetPose(target, controlTypes, dofOrLinkIndices, error);
}

void experimental::GetArticulatedRootDofsFromLinkTransform(
    Actor const* actor,
    TransformRT const& worldFromRootLink,
    Span<real> outRootDofs,
    Error& error) {
  MOCHI_ERROR_IF(!actor, error, "Invalid actor.");
  MOCHI_ERROR_RETURN(error);
  auto const* actorImpl = dynamic_cast<ActorInterfaceImpl const*>(actor);
  MOCHI_ERROR_IF(!actorImpl, error, "Invalid actor implementation.");
  MOCHI_ERROR_RETURN(error);
  entt::registry const& reg = actorImpl->reg;
  entt::entity const e = actorImpl->e;
  MOCHI_ERROR_IF_NOT(ecs::Has<TagArticulatedActor>(reg, e), error, "Not an articulated actor.");
  MOCHI_ERROR_RETURN(error);

  auto const* joints = ecs::Get<CArticulatedBodyShape const>(reg, e).shape->GetJointsData();
  ArticulatedJointType const rootType = joints->jointTypes[0];
  ArticulatedDofInfo const& dofInfo = joints->dofInfo[0];
  MOCHI_ERROR_IF(
      rootType != ArticulatedJointType::Free, error, "Only supported for a Free root joint.");
  MOCHI_ERROR_IF(isize(outRootDofs) != dofInfo.GetSize(), error, "Invalid number of root DoFs.");
  MOCHI_ERROR_IF_NOT(
      IsFinite(MakeSingletonConstSpan(worldFromRootLink)),
      error,
      "Root link transform must be finite.");
  MOCHI_ERROR_RETURN(error);

  // The root link sits at rootTransform * parentLinkFromJoint * motion * jointFromChildLink, where
  // motion is the root joint's motion. Its DoFs are those Mochi gives any joint for its motion.
  TransformRT const motion = Invert(joints->parentLinkFromJoint[0]) *
      Invert(ecs::Get<CRootTransform const>(reg, e).worldFromLocal) * worldFromRootLink *
      Invert(joints->jointFromChildLink[0]);
  ArticulatedPoseInfo const& poseInfo = ecs::Get<CArticulatedJointPoseInfo const>(reg, e)[0];
  ColumnVector<real, RigidSize::kAll> pose;
  articulated::ComputeJointPose(rootType, joints->jointAxes[0], poseInfo, motion, AsView(pose));
  articulated::ConvertPoseToDofs(
      MakeSingletonConstSpan(rootType),
      MakeSingletonConstSpan(dofInfo),
      MakeSingletonConstSpan(poseInfo),
      AsConstView(pose),
      AsView(outRootDofs));
}

int experimental::AddLinearTransmission(
    Actor* actor,
    LinearTransmissionParams const& params,
    Error& error) {
  MOCHI_ERROR_IF(!actor, error, "Invalid actor");
  MOCHI_ERROR_RETURN(error, -1);
  auto* actorImpl = dynamic_cast<ActorInterfaceImpl*>(actor);
  MOCHI_ERROR_IF(!actorImpl, error, "Invalid actor implementation");
  MOCHI_ERROR_RETURN(error, -1);
  int const index =
      transmission::AddLinearTransmission(actorImpl->reg, actorImpl->e, params, error);
  MOCHI_ERROR_RETURN(error, index);
  actorImpl->WakeUp();
  return index;
}

int experimental::AddSpatialTendon(Actor* actor, SpatialTendonParams const& params, Error& error) {
  MOCHI_ERROR_IF(!actor, error, "Invalid actor");
  MOCHI_ERROR_RETURN(error, -1);
  auto* actorImpl = dynamic_cast<ActorInterfaceImpl*>(actor);
  MOCHI_ERROR_IF(!actorImpl, error, "Invalid actor implementation");
  MOCHI_ERROR_RETURN(error, -1);
  int const index = transmission::AddSpatialTendon(actorImpl->reg, actorImpl->e, params, error);
  MOCHI_ERROR_RETURN(error, index);
  actorImpl->WakeUp();
  return index;
}

void experimental::AttachDisplacementControlActuator(
    Actor* actor,
    int transmissionIndex,
    experimental::DisplacementControlActuatorParams const& params,
    Error& error) {
  MOCHI_ERROR_IF(!actor, error, "Invalid actor");
  MOCHI_ERROR_RETURN(error);
  auto* actorImpl = dynamic_cast<ActorInterfaceImpl*>(actor);
  MOCHI_ERROR_IF(!actorImpl, error, "Invalid actor implementation");
  MOCHI_ERROR_RETURN(error);
  transmission::AttachDisplacementControlActuator(
      actorImpl->reg, actorImpl->e, transmissionIndex, params, error);
  MOCHI_ERROR_RETURN(error);
  actorImpl->WakeUp();
}

void experimental::AttachForceControlActuator(
    Actor* actor,
    int transmissionIndex,
    experimental::ForceControlActuatorParams const& params,
    Error& error) {
  MOCHI_ERROR_IF(!actor, error, "Invalid actor");
  MOCHI_ERROR_RETURN(error);
  auto* actorImpl = dynamic_cast<ActorInterfaceImpl*>(actor);
  MOCHI_ERROR_IF(!actorImpl, error, "Invalid actor implementation");
  MOCHI_ERROR_RETURN(error);
  transmission::AttachForceControlActuator(
      actorImpl->reg, actorImpl->e, transmissionIndex, params, error);
  MOCHI_ERROR_RETURN(error);
  actorImpl->WakeUp();
}

void experimental::AttachMcKibbenActuator(
    Actor* actor,
    int transmissionIndex,
    experimental::McKibbenActuatorParams const& params,
    Error& error) {
  MOCHI_ERROR_IF(!actor, error, "Invalid actor");
  MOCHI_ERROR_RETURN(error);
  auto* actorImpl = dynamic_cast<ActorInterfaceImpl*>(actor);
  MOCHI_ERROR_IF(!actorImpl, error, "Invalid actor implementation");
  MOCHI_ERROR_RETURN(error);
  transmission::AttachMcKibbenActuator(
      actorImpl->reg, actorImpl->e, transmissionIndex, params, error);
  MOCHI_ERROR_RETURN(error);
  actorImpl->WakeUp();
}

void experimental::SetTransmissionActuatorStateVariables(
    Actor* actor,
    int transmissionIndex,
    Span<real const> stateVariables,
    Error& error) {
  MOCHI_ERROR_IF(!actor, error, "Invalid actor");
  MOCHI_ERROR_RETURN(error);
  auto* actorImpl = dynamic_cast<ActorInterfaceImpl*>(actor);
  MOCHI_ERROR_IF(!actorImpl, error, "Invalid actor implementation");
  MOCHI_ERROR_RETURN(error);
  transmission::SetTransmissionActuatorStateVariables(
      actorImpl->reg, actorImpl->e, transmissionIndex, stateVariables, error);
  MOCHI_ERROR_RETURN(error);
  actorImpl->WakeUp();
}

real experimental::GetTransmissionDisplacement(
    Actor const* actor,
    int transmissionIndex,
    Error& error) {
  MOCHI_ERROR_IF(!actor, error, "Invalid actor");
  MOCHI_ERROR_RETURN(error, 0_r);
  auto const* actorImpl = dynamic_cast<ActorInterfaceImpl const*>(actor);
  MOCHI_ERROR_IF(!actorImpl, error, "Invalid actor implementation");
  MOCHI_ERROR_RETURN(error, 0_r);
  return transmission::GetTransmissionDisplacement(
      actorImpl->reg, actorImpl->e, transmissionIndex, error);
}

void experimental::GetTransmissionDisplacementJacobian(
    Actor const* actor,
    int transmissionIndex,
    Span<real> outJacobian,
    Error& error) {
  MOCHI_ERROR_IF(!actor, error, "Invalid actor");
  MOCHI_ERROR_RETURN(error);
  auto const* actorImpl = dynamic_cast<ActorInterfaceImpl const*>(actor);
  MOCHI_ERROR_IF(!actorImpl, error, "Invalid actor implementation");
  MOCHI_ERROR_RETURN(error);
  transmission::GetTransmissionDisplacementJacobian(
      actorImpl->reg, actorImpl->e, transmissionIndex, outJacobian, error);
}

void experimental::GetTransmissionActuatorStateVariables(
    Actor const* actor,
    int transmissionIndex,
    Span<real> outStateVariables,
    Error& error) {
  MOCHI_ERROR_IF(!actor, error, "Invalid actor");
  MOCHI_ERROR_RETURN(error);
  auto const* actorImpl = dynamic_cast<ActorInterfaceImpl const*>(actor);
  MOCHI_ERROR_IF(!actorImpl, error, "Invalid actor implementation");
  MOCHI_ERROR_RETURN(error);
  transmission::GetTransmissionActuatorStateVariables(
      actorImpl->reg, actorImpl->e, transmissionIndex, outStateVariables, error);
}

int experimental::GetNumTransmissionActuatorStateVariables(
    Actor const* actor,
    int transmissionIndex,
    Error& error) {
  MOCHI_ERROR_IF(!actor, error, "Invalid actor");
  MOCHI_ERROR_RETURN(error, 0);
  auto const* actorImpl = dynamic_cast<ActorInterfaceImpl const*>(actor);
  MOCHI_ERROR_IF(!actorImpl, error, "Invalid actor implementation");
  MOCHI_ERROR_RETURN(error, 0);
  return transmission::GetNumTransmissionActuatorStateVariables(
      actorImpl->reg, actorImpl->e, transmissionIndex, error);
}
void experimental::ConstrainNodesByPosition(
    Actor* actor,
    std::function<bool(int, Real3 const&)> callback,
    Error& error) {
  MOCHI_ERROR_IF(!actor, error, "Invalid actor");
  MOCHI_ERROR_RETURN(error);
  std::vector<int> nodesToFix;
  std::vector<real> fixedDofValues;
  ShapeHandle shape = actor->GetReferenceShape(error);
  MOCHI_ERROR_RETURN(error);
  auto const& mesh = actor->GetContext()->GetShapeMesh(shape, error);
  MOCHI_ERROR_IF(
      mesh.IsEmpty(), error, "Cannot constrain nodes: actor reference shape has no mesh.");
  MOCHI_ERROR_RETURN(error);
  Span<real const> referencePositions = mesh.coordinates;
  int const numNodes = mesh.GetNumNodes();
  nodesToFix.reserve(numNodes);
  fixedDofValues.reserve(3 * numNodes);
  // Transform reference positions from mesh description to world space.
  VMatrix4x4r const worldFromLocalT = ToVMatrix4x4Transpose(actor->GetRootTransform());
  for (int nodeIndex = 0; nodeIndex < numNodes; ++nodeIndex) {
    int const dofOffset = 3 * nodeIndex;
    Vec4r const localPos = ToSimdPoint(ToSimd(
        Real3{
            referencePositions[dofOffset],
            referencePositions[dofOffset + 1],
            referencePositions[dofOffset + 2]}));
    // Assumes affine transform where we can discard 4th component.
    Real3 const worldPos = ToReal3(DotVecMat4x4(localPos, worldFromLocalT));
    // Constrain the current node to its world-space position if the callback returns true.
    if (callback(nodeIndex, worldPos)) {
      nodesToFix.push_back(nodeIndex);
      for (int i = 0; i < 3; i++) {
        fixedDofValues.push_back(worldPos[i]);
      }
    }
  }
  actor->AddBoundaryConditionNodesWorld(nodesToFix, fixedDofValues, error);
}

void experimental::SetActorPreconditionerType(
    Actor* actor,
    PreconditionerType preconditionerType,
    Error& error) {
  MOCHI_ERROR_IF(!actor, error, "Invalid actor.");
  MOCHI_ERROR_RETURN(error);
  auto const* actorImpl = dynamic_cast<ActorInterfaceImpl const*>(actor);
  MOCHI_ERROR_IF(!actorImpl, error, "Invalid actor implementation.");
  MOCHI_ERROR_RETURN(error);

  auto& reg = actorImpl->reg;
  auto const e = actorImpl->e;
  auto* actorSnle = ecs::TryGet<CActorSnle>(reg, e);
  MOCHI_ERROR_IF(
      !actorSnle || !actorSnle->useInSolver,
      error,
      "This actor does not support per-actor preconditioner selection.");
  MOCHI_ERROR_RETURN(error);

  bool supported = false;
  if (ecs::HasAny<TagRigidActor, TagArticulatedActor>(reg, e)) {
    supported = preconditionerType == PreconditionerType::Jacobi ||
        preconditionerType == PreconditionerType::SymInverse;
  } else if (ecs::Has<TagSoftActor>(reg, e)) {
    supported = preconditionerType == PreconditionerType::Jacobi ||
        preconditionerType == PreconditionerType::SymInverse ||
        (!actorSnle->UseReduced() &&
         (preconditionerType == PreconditionerType::BlockJacobi ||
          preconditionerType == PreconditionerType::AMG));
  } else if (ecs::Has<TagShellActor>(reg, e)) {
    supported = preconditionerType == PreconditionerType::Jacobi ||
        preconditionerType == PreconditionerType::BlockJacobi ||
        preconditionerType == PreconditionerType::AMG ||
        preconditionerType == PreconditionerType::SymInverse;
  } else if (ecs::Has<TagRodActor>(reg, e)) {
    supported = preconditionerType == PreconditionerType::Jacobi ||
        preconditionerType == PreconditionerType::BlockJacobi ||
        preconditionerType == PreconditionerType::SymInverse ||
        preconditionerType == PreconditionerType::ILU0;
  }
  MOCHI_ERROR_IF_NOT(
      supported, error, "Requested preconditioner type is not supported for this actor.");
  MOCHI_ERROR_RETURN(error);

  if (actorSnle->GetActivePreconditionerTypeOverride() == preconditionerType) {
    return;
  }

  if (preconditionerType == PreconditionerType::SymInverse &&
      ecs::Has<TagDeformableActor>(reg, e) && !actorSnle->UseReduced()) {
    MOCHI_LOG_WARNING(
        "SymInverse preconditioner may be prohibitively expensive for full-order deformable actors.");
  }

  actorSnle->SetActivePreconditionerTypeOverride(preconditionerType);
  actorImpl->WakeUp();
}

void experimental::EnableNewtonEulerInertia(Actor* actor, bool enable, Error& error) {
  MOCHI_ERROR_IF(!actor, error, "Invalid actor");
  MOCHI_ERROR_RETURN(error);
  auto const* actorImpl = dynamic_cast<ActorInterfaceImpl const*>(actor);
  MOCHI_ERROR_IF(!actorImpl, error, "Invalid actor implementation");
  MOCHI_ERROR_RETURN(error);
  auto& reg = actorImpl->reg;
  auto e = actorImpl->e;

  MOCHI_ERROR_IF_NOT(
      (ecs::HasAny<TagRigidActor, TagArticulatedActor>(reg, e)),
      error,
      "EnableNewtonEulerInertia is only supported for rigid and articulated actors.");
  MOCHI_ERROR_RETURN(error);
  MOCHI_DEFER(actorImpl->WakeUp());

  // Newton-Euler inertia should not be used with differentiability. But perhaps the user is not
  // setting it up to compute derivatives, so just log a warning.
  if (enable && ecs::Has<CDiffStateGrad>(reg, e)) {
    MOCHI_LOG_WARNING_ONCE("\nNewton-Euler inertia is not supported with differentiability.");
  }

  auto enableActor = [&](entt::entity actor) {
    if (enable) {
      reg.emplace_or_replace<TagUseNewtonEulerInertia>(actor);
    } else {
      reg.remove<TagUseNewtonEulerInertia>(actor);
    }
  };

  // Enable/disable on this actor
  enableActor(e);

  // If the actor is articulated, enable/disable on all of its links
  auto const* links = ecs::TryGet<CBoneHandles const>(reg, e);
  if (!links) {
    return;
  }
  for (auto const& link : links->bones) {
    enableActor(GetEntity(reg, link, ErrorAssert{}));
  }
}

bool experimental::IsNewtonEulerInertiaEnabled(Actor const* actor, Error& error) {
  MOCHI_ERROR_IF(!actor, error, "Invalid actor");
  MOCHI_ERROR_RETURN(error, {});

  auto const* actorImpl = assert_cast<ActorInterfaceImpl const*>(actor);
  auto const& reg = actorImpl->reg;
  auto e = actorImpl->e;

  MOCHI_ERROR_IF_NOT(
      (ecs::HasAny<TagRigidActor, TagArticulatedActor>(reg, e)),
      error,
      "IsNewtonEulerInertiaEnabled is only supported for rigid and articulated actors.");
  MOCHI_ERROR_RETURN(error, {});

  return ecs::Has<TagUseNewtonEulerInertia>(reg, e);
}

// Output duals (Get*Backward) require BackPropagationPhase::Prepared. Input duals (Set*Backward)
// require BackPropagationPhase::Propagated.
#define MOCHI_ERROR_RETURN_IF_BACKWARD_NOT_SUPPORTED(CONST_QUALIFIER, REQUIRED_PHASE)         \
  MOCHI_ERROR_IF(!actor, error, "Invalid actor");                                             \
  MOCHI_ERROR_RETURN(error);                                                                  \
  auto CONST_QUALIFIER* actorImpl = dynamic_cast<ActorInterfaceImpl CONST_QUALIFIER*>(actor); \
  MOCHI_ERROR_IF(!actorImpl, error, "Invalid actor implementation");                          \
  MOCHI_ERROR_RETURN(error);                                                                  \
  auto CONST_QUALIFIER& reg = actorImpl->reg;                                                 \
  MOCHI_ERROR_IF(                                                                             \
      !reg.try_ctx<TagDifferentiableScene>(), error, "The scene is not differentiable");      \
  MOCHI_ERROR_RETURN(error);                                                                  \
  MOCHI_ERROR_IF(                                                                             \
      !reg.try_ctx<TagDifferentiabilityEnabled>(), error, "Differentiability is turned off"); \
  MOCHI_ERROR_RETURN(error);                                                                  \
  MOCHI_ERROR_IF(                                                                             \
      reg.ctx<CBackPropagationPhase const>().value != (REQUIRED_PHASE),                       \
      error,                                                                                  \
      "Backward function called out of order. Output backward functions go after "            \
      "PrepareBackPropagate and before BackPropagate. Input backward functions go after "     \
      "BackPropagate.");                                                                      \
  MOCHI_ERROR_RETURN(error);                                                                  \
  [[maybe_unused]] auto CONST_QUALIFIER e = actorImpl->e;

// Static actors have no adjoints.
#define MOCHI_ERROR_RETURN_IF_STATIC()                                          \
  MOCHI_ERROR_IF(actor->IsStatic(), error, "Static actors are not supported."); \
  MOCHI_ERROR_RETURN(error)

// Adds the gradient wrt the root or center-of-mass transform of a dynamic rigid actor or link, as
// (translation, quaternion XYZW), to the state gradient of the actor or of its articulated actor.
static void AddRigidTransformGradient(
    entt::registry& reg,
    entt::entity e,
    Span<real const> gradOutput,
    bool isRootTransform) {
  auto const& worldFromLocal = ecs::Get<CRootTransform const>(reg, e).worldFromLocal;

  // Convert gradient from (translation, quaternion) to (translation, Lie rotation). The conversion
  // reads the rotation, which the root and center-of-mass transforms share.
  ColumnVector<real, RigidSize::kDAll> gradLie;
  diffsim::ConvertRigidGradientQuaternionToLie(worldFromLocal, gradOutput, gradLie, ErrorAssert{});

  if (isRootTransform) {
    // The rigid state stores the center-of-mass transform, while the root transform is
    // x_root = x_com - R * com_local. Add the indirect rotation gradient from the root translation.
    Vec4r const comOffsetWorld = worldFromLocal.GetRotation() *
        ecs::Get<CRigidBodyInertia const>(reg, e).GetCenterOfMassLocal();
    auto const gradTranslation = Load<RigidSize::kDTrans, Vec4r>(gradOutput.data());
    Vec4r const gradRotationFromTranslation = Cross3(gradTranslation, comOffsetWorld);
    gradLie.BottomRows<RigidSize::kDRot>(RigidSize::kDRot) +=
        AsColumnVectorView<RigidSize::kDRot>(gradRotationFromTranslation);
  }

  AddRigidPoseGradient(reg, e, gradLie);
}

static void GetRigidTransformBackward(
    Actor* actor,
    Span<real const> gradOutput,
    bool isRootTransform,
    Error& error) {
  MOCHI_ERROR_RETURN_IF_BACKWARD_NOT_SUPPORTED(, BackPropagationPhase::Prepared);
  MOCHI_ERROR_IF(
      actor->GetType() != ActorType::Rigid || !ecs::Has<CRigidBodyInertia>(reg, e),
      error,
      "Only rigid actors (including links) are supported.");
  MOCHI_ERROR_IF_NOT(isize(gradOutput) == RigidSize::kAll, error, "gradOutput size must be 7.");
  MOCHI_ERROR_IF_NOT(IsFinite(gradOutput), error, "gradOutput must be finite.");
  MOCHI_ERROR_RETURN(error);

  AddRigidTransformGradient(reg, e, gradOutput, isRootTransform);
}

void diffsim::GetCenterOfMassTransformBackward(
    Actor* actor,
    Span<real const> gradOutput,
    Error& error) {
  GetRigidTransformBackward(actor, gradOutput, /*isRootTransform*/ false, error);
}

void diffsim::GetRootTransformBackward(Actor* actor, Span<real const> gradOutput, Error& error) {
  GetRigidTransformBackward(actor, gradOutput, /*isRootTransform*/ true, error);
}

void diffsim::GetArticulatedLinkTransformsBackward(
    Actor* actor,
    Span<real const> gradOutput,
    Error& error) {
  MOCHI_ERROR_RETURN_IF_BACKWARD_NOT_SUPPORTED(, BackPropagationPhase::Prepared);
  MOCHI_ERROR_IF_NOT(
      actor->GetType() == ActorType::Articulated, error, "Only articulated actors are supported.");
  MOCHI_ERROR_RETURN(error);
  auto const& links = ecs::Get<CGroupMembers const>(reg, e).actors;
  MOCHI_ERROR_IF_NOT(
      isize(gradOutput) == RigidSize::kAll * isize(links),
      error,
      "gradOutput size must be 7 times the number of links.");
  MOCHI_ERROR_IF_NOT(IsFinite(gradOutput), error, "gradOutput must be finite.");
  MOCHI_ERROR_RETURN(error);

  // GetArticulatedLinkTransforms returns the root transform of each link.
  for (int i = 0; i < isize(links); ++i) {
    AddRigidTransformGradient(
        reg,
        links[i],
        gradOutput.subspan(i * RigidSize::kAll, RigidSize::kAll),
        /*isRootTransform*/ true);
  }
}

// Accumulates the gradient wrt the world-frame total contact force, or torque, of a dynamic rigid
// actor, from its collisions with exclusiveCollider, or all of them if it is null.
static void GetContactWrenchWorldBackwardImpl(
    Actor* actor,
    Actor const* exclusiveCollider,
    Span<real const> gradOutput,
    bool isTorque,
    Error& error) {
  MOCHI_ERROR_RETURN_IF_BACKWARD_NOT_SUPPORTED(, BackPropagationPhase::Prepared);
  MOCHI_ERROR_IF(
      actor->GetType() != ActorType::Rigid || !ecs::Has<CRigidBodyInertia>(reg, e),
      error,
      "Only dynamic rigid actors (including links) are supported.");
  MOCHI_ERROR_IF_NOT(isize(gradOutput) == RigidSize::kDTrans, error, "gradOutput size must be 3.");
  MOCHI_ERROR_IF_NOT(IsFinite(gradOutput), error, "gradOutput must be finite.");
  MOCHI_ERROR_IF_NOT(ecs::Has<CQueryActorContactForces>(reg, e), error, "No contact query.");
  MOCHI_ERROR_RETURN(error);

  auto const exclusiveEntity =
      exclusiveCollider ? GetEntity(reg, exclusiveCollider->GetHandle(), error) : entt::null;
  MOCHI_ERROR_RETURN(error);

  // The query reports zero force and torque after a diverged step (see
  // UpdateQueryActorContactForces).
  auto const* convergence = ecs::TryGet<CConvergenceStatus const>(reg, e);
  if (convergence && convergence->stepStatus == ConvergenceStatus::Diverged) {
    return;
  }

  Vec4r const grad = Load<RigidSize::kDTrans, Vec4r>(gradOutput.data());
  AddContactWrenchWorldAdjoints(
      reg, e, exclusiveEntity, isTorque ? Vec4r{} : grad, isTorque ? grad : Vec4r{});
}

void diffsim::GetContactForceWorldBackward(
    Actor* actor,
    Span<real const> gradOutput,
    Error& error) {
  GetContactWrenchWorldBackwardImpl(
      actor, /*exclusiveCollider*/ nullptr, gradOutput, /*isTorque*/ false, error);
}

void diffsim::GetContactForceFromActorWorldBackward(
    Actor* actor,
    Actor const* other,
    Span<real const> gradOutput,
    Error& error) {
  MOCHI_ERROR_IF(!other, error, "Invalid actor");
  MOCHI_ERROR_RETURN(error);
  GetContactWrenchWorldBackwardImpl(
      actor, /*exclusiveCollider*/ other, gradOutput, /*isTorque*/ false, error);
}

void diffsim::GetContactTorqueWorldBackward(
    Actor* actor,
    Span<real const> gradOutput,
    Error& error) {
  GetContactWrenchWorldBackwardImpl(
      actor, /*exclusiveCollider*/ nullptr, gradOutput, /*isTorque*/ true, error);
}

// GetArticulatedPose returns the DoF values of the articulated actor (see GetDofValues).
void diffsim::GetArticulatedPoseBackward(Actor* actor, Span<real const> gradOutput, Error& error) {
  MOCHI_ERROR_IF(
      actor && actor->GetType() != ActorType::Articulated,
      error,
      "Only articulated actors are supported.");
  GetDofValuesBackward(actor, {}, gradOutput, error);
}

// The back-propagation solve of the step reads the gradient (see BackPropagationSolveIslandAsync).
void diffsim::GetArticulatedControllerForceBackward(
    Actor* actor,
    Span<real const> gradOutput,
    Error& error) {
  MOCHI_ERROR_RETURN_IF_BACKWARD_NOT_SUPPORTED(, BackPropagationPhase::Prepared);
  MOCHI_ERROR_IF_NOT(ecs::Has<CControllerConstraints>(reg, e), error, "No pose controller.");
  MOCHI_ERROR_IF_NOT(
      ecs::Has<CQueryArticulatedControllerForce>(reg, e),
      error,
      "QueryType::ArticulatedControllerForce is not registered.");
  MOCHI_ERROR_IF_NOT(
      isize(gradOutput) == actor->GetNumDofs(), error, "gradOutput size must equal GetNumDofs().");
  MOCHI_ERROR_IF_NOT(IsFinite(gradOutput), error, "gradOutput must be finite.");
  MOCHI_ERROR_RETURN(error);

  ecs::Get<CDiffControllerForceGrad>(reg, e) += AsConstView(gradOutput);
}

void diffsim::GetDofValuesBackward(
    Actor* actor,
    Span<int const> dofIndices,
    Span<real const> gradOutput,
    Error& error) {
  MOCHI_ERROR_RETURN_IF_BACKWARD_NOT_SUPPORTED(, BackPropagationPhase::Prepared);
  MOCHI_ERROR_RETURN_IF_STATIC();
  auto const actorType = actor->GetType();
  MOCHI_ERROR_IF_NOT(
      actorType == ActorType::Rigid || actorType == ActorType::Articulated,
      error,
      "Only rigid and articulated actors are supported.");
  int const numDofs = actor->GetNumDofs();
  MOCHI_ERROR_IF(
      isize(gradOutput) != (dofIndices.empty() ? numDofs : isize(dofIndices)),
      error,
      "gradOutput size must equal the number of DoF indices, or GetNumDofs() without indices.");
  MOCHI_ERROR_IF(
      std::ranges::any_of(dofIndices, [&](int i) { return i < 0 || i >= numDofs; }),
      error,
      "DoF index out-of-range.");
  MOCHI_ERROR_IF_NOT(IsFinite(gradOutput), error, "gradOutput must be finite.");
  MOCHI_ERROR_RETURN(error);

  // Scatter the gradient to all DoFs.
  MOCHI_FILO_STACK_ALLOCATOR(allocator, 512 * sizeof(real));
  ColumnVector<real> grad(numDofs, &allocator);
  if (dofIndices.empty()) {
    grad = AsConstView(gradOutput);
  } else {
    grad.SetZero();
    for (int i = 0; i < isize(dofIndices); ++i) {
      grad[dofIndices[i]] += gradOutput[i];
    }
  }

  // Convert the rotation-vector gradient to the Lie state gradient.
  ColumnVector<real> dofs(numDofs, &allocator);
  actor->GetDofValues({}, dofs, ErrorAssert{});
  if (actorType == ActorType::Articulated) {
    ConvertArticulatedGradientRotationVectorToLie(actor, dofs, grad, ErrorAssert{});
    ecs::Get<CDiffStateGrad>(reg, e).value += grad;
  } else {
    ColumnVectorView<real, RigidSize::kDAll> gradLie(grad);
    InverseTransportInputOfLieJacobian(
        ColumnVectorView<real const, RigidSize::kDAll>(dofs), gradLie.Transpose());
    AddRigidPoseGradient(reg, e, gradLie);
  }
}

// Velocity getters read the derived velocity of the prepared step, i.e. its derived step per unit
// time. Their duals add to CDiffDerivedVelGrad. Linear velocities (of the center of mass) and 1-DoF
// joint velocities equal the derived velocity, so their gradient adds as is.
static void
GetRigidVelocityBackward(Actor* actor, Span<real const> gradOutput, bool isAngular, Error& error) {
  MOCHI_ERROR_RETURN_IF_BACKWARD_NOT_SUPPORTED(, BackPropagationPhase::Prepared);
  MOCHI_ERROR_RETURN_IF_STATIC();
  MOCHI_ERROR_IF_NOT(
      actor->GetType() == ActorType::Rigid,
      error,
      "Only rigid actors (including links) are supported.");
  MOCHI_ERROR_IF_NOT(isize(gradOutput) == RigidSize::kDTrans, error, "gradOutput size must be 3.");
  MOCHI_ERROR_IF_NOT(IsFinite(gradOutput), error, "gradOutput must be finite.");
  MOCHI_ERROR_RETURN(error);

  // The derived angular velocity is the finite rotation step per time, while the getter returns
  // omega. So the gradient with respect to omega is pulled back through the transpose of
  // d(omega)/d(step).
  Vec4r gradient = Load<RigidSize::kDTrans, Vec4r>(gradOutput.data());
  if (isAngular) {
    real const dtCurrent = reg.ctx<CBackPropagationStep const>().dtCurrent;
    auto const& velocity = ecs::Get<CRigidVel<TimeStep::Current> const>(reg, e).value;
    gradient = ChainOmegaGradientToFiniteRotationStep(velocity, dtCurrent, gradient);
  }

  // CDiffDerivedVelGrad stores the derived velocity adjoint. A rigid actor has its own. An
  // articulated actor has one for the joint velocities and the velocities of all its links.
  entt::entity owner = e;
  int offset = isAngular ? RigidSize::kDTrans : 0;
  if (auto const* artEntity = ecs::TryGet<CArticulatedEntity const>(reg, e)) {
    // The link rows follow the reducedDofsDim joint velocity rows. Each link has 6 rows, in link
    // order, linear then angular.
    owner = artEntity->entity;
    offset += ecs::Get<CArticulatedProps const>(reg, owner).reducedDofsDim +
        RigidSize::kDAll * artEntity->linkIndex;
  }
  ecs::Get<CDiffDerivedVelGrad>(reg, owner)
      .value.MiddleRows<RigidSize::kDTrans>(offset, RigidSize::kDTrans) +=
      AsColumnVectorView<RigidSize::kDTrans>(gradient);
}

void diffsim::GetLinearVelocityBackward(Actor* actor, Span<real const> gradOutput, Error& error) {
  GetRigidVelocityBackward(actor, gradOutput, /*isAngular*/ false, error);
}

void diffsim::GetAngularVelocityBackward(Actor* actor, Span<real const> gradOutput, Error& error) {
  GetRigidVelocityBackward(actor, gradOutput, /*isAngular*/ true, error);
}

void diffsim::GetArticulatedJointVelocitiesBackward(
    Actor* actor,
    Span<real const> gradOutput,
    Error& error) {
  MOCHI_ERROR_RETURN_IF_BACKWARD_NOT_SUPPORTED(, BackPropagationPhase::Prepared);
  MOCHI_ERROR_IF_NOT(
      actor->GetType() == ActorType::Articulated, error, "Only articulated actors are supported.");
  int const numDofs = actor->GetNumDofs();
  MOCHI_ERROR_IF_NOT(
      isize(gradOutput) == numDofs, error, "gradOutput size must equal GetNumDofs().");
  MOCHI_ERROR_IF_NOT(IsFinite(gradOutput), error, "gradOutput must be finite.");
  MOCHI_ERROR_RETURN(error);
  real const dtCurrent = reg.ctx<CBackPropagationStep const>().dtCurrent;

  // The joint velocities are the top rows of the derived state (see GetRigidVelocityBackward).
  MOCHI_FILO_STACK_ALLOCATOR(allocator, 512 * sizeof(real));
  ColumnVector<real> gradient(numDofs, &allocator);
  gradient = AsConstView(gradOutput);
  auto const* joints = ecs::Get<CArticulatedBodyShape const>(reg, e).shape->GetJointsData();
  articulated::ChainJointVelocityGradientToFiniteRotationSteps(
      joints->dofInfo,
      ecs::Get<CArticulatedJointVels<TimeStep::Current> const>(reg, e).value,
      dtCurrent,
      gradient);
  ecs::Get<CDiffDerivedVelGrad>(reg, e).value.TopRows(numDofs) += gradient;
}

static void ConvertArticulatedGradientLieToRotationVectorImpl(
    Actor const* actor,
    bool useTarget,
    Span<real> outGrad) {
  MOCHI_FILO_STACK_ALLOCATOR(allocator, 256 * sizeof(real));
  DynamicArray<real> pose(&allocator);
  pose.resize_noinit(actor->GetNumDofs());
  if (useTarget) {
    actor->GetArticulatedTargetPose(pose, ErrorAssert{});
  } else {
    actor->GetArticulatedPose(pose, ErrorAssert{});
  }
  diffsim::ConvertArticulatedGradientLieToRotationVector(actor, pose, outGrad, ErrorAssert{});
}

static void AddControllerTargetVelocityGradient(
    entt::registry const& reg,
    entt::entity e,
    real dtCurrent,
    ColumnVectorView<real> outGrad) {
  auto const* joints = ecs::Get<CArticulatedBodyShape const>(reg, e).shape->GetJointsData();
  auto const& velocity = ecs::Get<CControllerPrescribedMotion const>(reg, e).targetVelocity;
  MOCHI_FILO_STACK_ALLOCATOR(allocator, 256 * sizeof(real));
  ColumnVector<real> rotationIncrement((-dtCurrent) * velocity, &allocator);
  // Target covectors are pose-dual, not normalized velocity adjoints.
  ColumnVector<real> gradient(
      (-dtCurrent) * ecs::Get<CDiffTargetPoseGrad const>(reg, e).previous, &allocator);
  articulated::TransportInputOfLieJacobian(
      joints->jointTypes,
      joints->dofInfo,
      AsConstView(rotationIncrement),
      AsView(gradient).Transpose());
  outGrad += gradient;
}

// Writes the gradient wrt the target pose set by `owner`, or zero if a later setter overwrote it.
static void
TargetPoseBackward(Actor const* actor, TargetOwner owner, Span<real> outGradPose, Error& error) {
  MOCHI_ERROR_RETURN_IF_BACKWARD_NOT_SUPPORTED(const, BackPropagationPhase::Propagated);
  MOCHI_ERROR_IF_NOT(ecs::Has<CControllerConstraints>(reg, e), error, "No pose controller.");
  MOCHI_ERROR_IF_NOT(
      isize(outGradPose) == actor->GetNumDofs(), error, "outGradPose size must equal GetNumDofs()");
  MOCHI_ERROR_RETURN(error);

  // Only claim CurrentInput if this backward function's forward counterpart was the last to set it.
  if (ecs::Get<CTargetOwners const>(reg, e).newPoseOwner != owner) {
    AsView(outGradPose).SetZero();
    return;
  }

  // `current` already includes the old-target pullback when a velocity target was imposed,
  // including the zero target velocity of a reset.
  AsView(outGradPose) = AsConstView(ecs::Get<CDiffTargetPoseGrad const>(reg, e).current);

  // Convert from Lie gradient to rotation vector gradient.
  ConvertArticulatedGradientLieToRotationVectorImpl(actor, /*useTarget*/ true, outGradPose);
}

void diffsim::SetArticulatedTargetPoseBackward(
    Actor const* actor,
    Span<real> outGradPose,
    Error& error) {
  TargetPoseBackward(actor, TargetOwner::TargetPose, outGradPose, error);
}

void diffsim::ResetArticulatedTargetPoseBackward(
    Actor const* actor,
    Span<real> outGradPose,
    Error& error) {
  TargetPoseBackward(actor, TargetOwner::ResetTargetPose, outGradPose, error);
}

static void GetArticulatedJointVelocityGradient(
    entt::registry const& reg,
    entt::entity e,
    real dt,
    ColumnVectorView<real> outGradient) {
  auto const* joints = ecs::Get<CArticulatedBodyShape const>(reg, e).shape->GetJointsData();
  outGradient = ecs::Get<CDiffDerivedVelGrad const>(reg, e).value.TopRows(outGradient.Rows());
  articulated::ChainFiniteRotationStepGradientToJointVelocities(
      joints->dofInfo,
      ecs::Get<CArticulatedJointVels<TimeStep::Current> const>(reg, e).value,
      dt,
      outGradient);
}

static void GetArticulatedLinkVelocityGradient(
    entt::registry const& reg,
    entt::entity e,
    real dt,
    ColumnVectorView<real> outGradient) {
  auto const& velocities = ecs::Get<CArticulatedLinkVels const>(reg, e);
  auto const velocityGradient =
      ecs::Get<CDiffDerivedVelGrad const>(reg, e).value.BottomRows(outGradient.Rows());
  outGradient = velocityGradient;
  for (int i = 0; i < isize(velocities); ++i) {
    int const offset = i * RigidSize::kDAll + RigidSize::kDTrans;
    ChainFiniteRotationStepGradientToOmega(
        velocities[i], dt, MakeSpan(outGradient).subspan(offset, RigidSize::kDRot));
  }
}

void diffsim::SetArticulatedPoseFromJointsBackward(
    Actor const* actor,
    Span<real> outGradPose,
    Error& error) {
  MOCHI_ERROR_RETURN_IF_BACKWARD_NOT_SUPPORTED(const, BackPropagationPhase::Propagated);
  MOCHI_ERROR_IF_NOT(
      actor->GetType() == ActorType::Articulated, error, "Only articulated actors are supported.");
  MOCHI_ERROR_IF_NOT(
      isize(outGradPose) == actor->GetNumDofs(), error, "outGradPose size must equal GetNumDofs()");
  MOCHI_ERROR_RETURN(error);
  real const dtCurrent = reg.ctx<CBackPropagationStep const>().dtCurrent;

  // When a controller is present, SetArticulatedPoseFromJoints sets the body pose and resets the
  // controller target pose to the provided pose with zero target velocity. The input pose can
  // therefore own state, current-target, and previous-target gradients. Only add target gradients
  // that are still owned by SetArticulatedPoseFromJoints; later target setters may overwrite them.
  auto outGrad = AsView(outGradPose);
  outGrad = ecs::Get<CDiffStateGrad const>(reg, e).value;

  // A pose reset also updates the link velocities as v_link = J(q) * v_joint. Account for
  // d(v_link)/dq = dJ(q)/dq * v_joint. It is zero for a reset at rest.
  int const numDofs = outGrad.Rows();
  ColumnVector<real> jointVelocity(numDofs);
  actor->GetArticulatedJointVelocities(MakeSpan(jointVelocity), ErrorAssert{});
  if (!IsZero(jointVelocity)) {
    auto const& jacobian = ecs::Get<CArticulatedJacobian const>(reg, e).value;
    int const linkDofs = RigidSize::kDAll * jacobian.NumLinks();
    RowMatrix<real> denseJacobian(linkDofs, numDofs);
    jacobian.ToDense(denseJacobian);
    ColumnVector<real> linkVelocityGrad(linkDofs);
    GetArticulatedLinkVelocityGradient(reg, e, dtCurrent, linkVelocityGrad);

    auto const* joints = ecs::Get<CArticulatedBodyShape const>(reg, e).shape->GetJointsData();
    articulated::JacobianDerivativeDoubleContract(
        joints->dofInfo,
        joints->jointAxes,
        ecs::Get<CArticulatedParents const>(reg, e),
        ecs::Get<CArticulatedRestTransforms const>(reg, e),
        ecs::Get<CRootTransform const>(reg, e).worldFromLocal,
        ecs::Get<CArticulatedJointTransforms<TimeStep::Current> const>(reg, e),
        ecs::Get<CArticulatedLinkTransforms<TimeStep::Current> const>(reg, e),
        linkVelocityGrad,
        denseJacobian,
        MakeConstSpan(jointVelocity),
        outGrad);
  }

  if (ecs::Has<CControllerConstraints>(reg, e)) {
    auto const& targetPoseGrad = ecs::Get<CDiffTargetPoseGrad const>(reg, e);
    auto const& owner = ecs::Get<CTargetOwners const>(reg, e);
    if (owner.newPoseOwner == TargetOwner::PoseFromJoints) {
      outGrad += AsConstView(targetPoseGrad.current);
    }
  }

  // Convert from Lie gradient to rotation vector gradient.
  ConvertArticulatedGradientLieToRotationVectorImpl(actor, /*useTarget*/ false, outGradPose);
}

void diffsim::SetArticulatedTargetVelocityBackward(
    Actor const* actor,
    Span<real> outGradVelocity,
    Error& error) {
  MOCHI_ERROR_RETURN_IF_BACKWARD_NOT_SUPPORTED(const, BackPropagationPhase::Propagated);
  MOCHI_ERROR_IF_NOT(ecs::Has<CControllerConstraints>(reg, e), error, "No pose controller.");
  MOCHI_ERROR_IF_NOT(
      isize(outGradVelocity) == actor->GetNumDofs(),
      error,
      "outGradVelocity size must equal GetNumDofs()");
  MOCHI_ERROR_RETURN(error);
  real const dtCurrent = reg.ctx<CBackPropagationStep const>().dtCurrent;

  // Only claim PreviousInput if this backward function's forward counterpart was the last to set
  // it.
  auto outGrad = AsView(outGradVelocity);
  outGrad.SetZero();
  if (ecs::Get<CTargetOwners const>(reg, e).velOwner == TargetOwner::TargetVelocity) {
    AddControllerTargetVelocityGradient(reg, e, dtCurrent, outGrad);
  }
}

void diffsim::SetExternalForcesOnDofsBackward(
    Actor const* actor,
    Span<int const> dofIndices,
    Span<real> outGradForceValues,
    Error& error) {
  MOCHI_ERROR_RETURN_IF_BACKWARD_NOT_SUPPORTED(const, BackPropagationPhase::Propagated);
  MOCHI_ERROR_RETURN_IF_STATIC();
  auto const actorType = actor->GetType();
  // Links have no CDiffExternalForceGrad.
  MOCHI_ERROR_IF_NOT(
      actorType == ActorType::Articulated ||
          (actorType == ActorType::Rigid && !actor->IsNestedLinkActor()),
      error,
      "Only articulated and standalone rigid actors are supported.");
  MOCHI_ERROR_IF(dofIndices.size() != outGradForceValues.size(), error, "Sizes do not match.");
  MOCHI_ERROR_RETURN(error);
  MOCHI_ERROR_IF_NOT(IsUnique(dofIndices), error, "External force DoF indices must be unique.");
  MOCHI_ERROR_RETURN(error);

  if (dofIndices.empty()) {
    return;
  }

  int const numDofs = actor->GetNumDofs();
  auto const& forceGrad = ecs::Get<CDiffExternalForceGrad const>(reg, e).current;

  for (int i = 0; i < isize(dofIndices); ++i) {
    MOCHI_ERROR_IF(dofIndices[i] >= numDofs || dofIndices[i] < 0, error, "DOF index out of range.");
    MOCHI_ERROR_RETURN(error);
    outGradForceValues[i] = forceGrad[dofIndices[i]];
  }
}

void diffsim::SetArticulatedJointVelocitiesBackward(
    Actor const* actor,
    Span<real> outGradVelocities,
    Error& error) {
  MOCHI_ERROR_RETURN_IF_BACKWARD_NOT_SUPPORTED(const, BackPropagationPhase::Propagated);
  MOCHI_ERROR_IF_NOT(
      actor->GetType() == ActorType::Articulated, error, "Only articulated actors are supported.");
  int const numDofs = actor->GetNumDofs();
  MOCHI_ERROR_IF_NOT(
      isize(outGradVelocities) == numDofs, error, "outGradVelocities size must equal GetNumDofs()");
  MOCHI_ERROR_RETURN(error);
  real const dtCurrent = reg.ctx<CBackPropagationStep const>().dtCurrent;

  // Correct the normalized velocity covectors before projection in the joint outer frame.
  auto const& jacobian = ecs::Get<CArticulatedJacobian const>(reg, e).value;
  int const linkDofs = RigidSize::kDAll * jacobian.NumLinks();
  MOCHI_FILO_STACK_ALLOCATOR(allocator, 512 * sizeof(real));
  ColumnVector<real> velocityGrad(numDofs + linkDofs, &allocator);
  GetArticulatedJointVelocityGradient(reg, e, dtCurrent, velocityGrad.TopRows(numDofs));
  GetArticulatedLinkVelocityGradient(reg, e, dtCurrent, velocityGrad.BottomRows(linkDofs));
  auto outGrad = AsView(outGradVelocities);
  articulated::compound::ProjectDerivedStateGradientImpl(
      jacobian, AsConstView(velocityGrad), outGrad);

  // Add the owned controller increment pullback.
  if (ecs::Has<CControllerConstraints>(reg, e) &&
      ecs::Get<CTargetOwners const>(reg, e).velOwner == TargetOwner::JointVelocities) {
    AddControllerTargetVelocityGradient(reg, e, dtCurrent, outGrad);
  }
}

void diffsim::SetVelocityBackward(
    Actor const* actor,
    Span<real> outGradLinearVel,
    Span<real> outGradAngularVel,
    Error& error) {
  MOCHI_ERROR_RETURN_IF_BACKWARD_NOT_SUPPORTED(const, BackPropagationPhase::Propagated);
  MOCHI_ERROR_RETURN_IF_STATIC();
  MOCHI_ERROR_IF_NOT(
      actor->GetType() == ActorType::Rigid && !actor->IsNestedLinkActor(),
      error,
      "Only standalone rigid actors are supported.");
  MOCHI_ERROR_IF_NOT(
      isize(outGradLinearVel) == RigidSize::kDTrans, error, "outGradLinearVel size must be 3.");
  MOCHI_ERROR_IF_NOT(
      isize(outGradAngularVel) == RigidSize::kDRot, error, "outGradAngularVel size must be 3.");
  MOCHI_ERROR_RETURN(error);
  real const dtCurrent = reg.ctx<CBackPropagationStep const>().dtCurrent;

  // The stored adjoint is already dual to velocity. The rigid projection is the identity.
  auto const& velocityGrad = ecs::Get<CDiffDerivedVelGrad const>(reg, e).value;
  AsView(outGradLinearVel) = velocityGrad.TopRows<RigidSize::kDTrans>(RigidSize::kDTrans);
  AsView(outGradAngularVel) =
      velocityGrad.MiddleRows<RigidSize::kDRot>(RigidSize::kDTrans, RigidSize::kDRot);
  auto const& velocity = ecs::Get<CRigidVel<TimeStep::Current> const>(reg, e).value;
  ChainFiniteRotationStepGradientToOmega(velocity, dtCurrent, outGradAngularVel);
}

// Writes the gradient wrt the root or center-of-mass transform set on a standalone dynamic rigid
// actor, as (translation, quaternion XYZW).
static void SetRigidTransformBackward(
    Actor const* actor,
    Span<real> outGradTransform,
    bool isRootTransform,
    Error& error) {
  MOCHI_ERROR_RETURN_IF_BACKWARD_NOT_SUPPORTED(const, BackPropagationPhase::Propagated);
  MOCHI_ERROR_RETURN_IF_STATIC();
  MOCHI_ERROR_IF_NOT(
      actor->GetType() == ActorType::Rigid && !actor->IsNestedLinkActor(),
      error,
      "Only standalone rigid actors are supported.");
  MOCHI_ERROR_IF_NOT(
      isize(outGradTransform) == RigidSize::kAll, error, "The output gradient size must be 7.");
  MOCHI_ERROR_RETURN(error);

  // The rigid state stores the center-of-mass transform. CDiffStateGrad holds dL/d(state) in Lie
  // representation.
  ColumnVector<real, RigidSize::kDAll> gradLie(ecs::Get<CDiffStateGrad const>(reg, e).value);
  auto const& worldFromLocal = ecs::Get<CRootTransform const>(reg, e).worldFromLocal;
  if (isRootTransform) {
    // x_com = x_root + R * com_local. A rotation also moves the center of mass, which adds
    // (R * com_local) x dL/dx_com to the rotation gradient.
    Vec4r const comOffsetWorld = worldFromLocal.GetRotation() *
        ecs::Get<CRigidBodyInertia const>(reg, e).GetCenterOfMassLocal();
    Vec4r const gradTranslation = Load<RigidSize::kDTrans, Vec4r>(&gradLie[0]);
    gradLie.BottomRows<RigidSize::kDRot>(RigidSize::kDRot) +=
        AsColumnVectorView<RigidSize::kDRot>(Cross3(comOffsetWorld, gradTranslation));
  }

  // The output is in quaternion representation. The conversion reads the rotation, which the root
  // and center-of-mass transforms share.
  diffsim::ConvertRigidGradientLieToQuaternion(
      worldFromLocal, gradLie, outGradTransform, ErrorAssert{});
}

void diffsim::SetCenterOfMassTransformBackward(
    Actor const* actor,
    Span<real> outGradWorldFromCom,
    Error& error) {
  SetRigidTransformBackward(actor, outGradWorldFromCom, /*isRootTransform*/ false, error);
}

void diffsim::SetRootTransformBackward(
    Actor const* actor,
    Span<real> outGradWorldFromLocal,
    Error& error) {
  SetRigidTransformBackward(actor, outGradWorldFromLocal, /*isRootTransform*/ true, error);
}

#undef MOCHI_ERROR_RETURN_IF_STATIC
#undef MOCHI_ERROR_RETURN_IF_BACKWARD_NOT_SUPPORTED

void experimental::SetSoftMaterialParamsField(
    Actor* actor,
    SoftMaterialParams const& params,
    int elementIndex,
    Error& error) {
  MOCHI_ERROR_IF(!actor, error, "Invalid actor");
  MOCHI_ERROR_RETURN(error);
  auto* actorImpl = dynamic_cast<ActorInterfaceImpl*>(actor);
  MOCHI_ERROR_IF(!actorImpl, error, "Invalid actor implementation");
  MOCHI_ERROR_RETURN(error);
  actorImpl->SetSoftMaterialParamsField(params, elementIndex, error);
}

SoftMaterialParams
experimental::GetSoftMaterialParamsField(Actor const* actor, int elementIndex, Error& error) {
  MOCHI_ERROR_IF(!actor, error, "Invalid actor");
  MOCHI_ERROR_RETURN(error, {});
  auto const* actorImpl = dynamic_cast<ActorInterfaceImpl const*>(actor);
  MOCHI_ERROR_IF(!actorImpl, error, "Invalid actor implementation");
  MOCHI_ERROR_RETURN(error, {});
  return actorImpl->GetSoftMaterialParamsField(elementIndex, error);
}

// Converts an articulated gradient between the Lie and rotation-vector representations of the 3D
// rotations, in either direction.
static void ConvertArticulatedGradient(
    Actor const* actor,
    Span<real const> pose,
    bool toLie,
    Span<real> outGrad,
    Error& error) {
  MOCHI_ERROR_IF(!actor, error, "Invalid actor");
  MOCHI_ERROR_RETURN(error);
  auto const* actorImpl = dynamic_cast<ActorInterfaceImpl const*>(actor);
  MOCHI_ERROR_IF(!actorImpl, error, "Invalid actor implementation");
  MOCHI_ERROR_RETURN(error);
  auto const& reg = actorImpl->reg;
  auto e = actorImpl->e;

  auto const* shapePtr = ecs::TryGet<CArticulatedBodyShape const>(reg, e);
  MOCHI_ERROR_IF(!shapePtr, error, "Actor must be articulated");
  MOCHI_ERROR_RETURN(error);

  auto const* joints = shapePtr->shape->GetJointsData();
  auto const numDofs = ecs::Get<CActorDofInfo const>(reg, e).dofsSize;
  MOCHI_ERROR_IF(isize(pose) != numDofs, error, "Invalid pose size");
  MOCHI_ERROR_IF(isize(outGrad) != numDofs, error, "Invalid gradient size");
  MOCHI_ERROR_RETURN(error);

  // Unlike other functions of articulated vectors, there's no need to convert the pose, because the
  // transports expect 3D rotations in rotation-vector representation.
  if (toLie) {
    // Cotangent chain rule: gradLie = (d rvec / d delta)^T * gradRotVec.
    articulated::InverseTransportInputOfLieJacobian(
        joints->jointTypes, joints->dofInfo, AsConstView(pose), AsView(outGrad).Transpose());
  } else {
    articulated::TransportInputOfLieJacobian(
        joints->jointTypes, joints->dofInfo, AsConstView(pose), AsView(outGrad).Transpose());
  }
}

void diffsim::ConvertArticulatedGradientLieToRotationVector(
    Actor const* actor,
    Span<real const> pose,
    Span<real> outGrad,
    Error& error) {
  ConvertArticulatedGradient(actor, pose, /*toLie*/ false, outGrad, error);
}

void diffsim::ConvertRigidGradientQuaternionToLie(
    TransformRT const& state,
    Span<real const> inGrad,
    Span<real> outGrad,
    Error& error) {
  MOCHI_ERROR_IF(isize(inGrad) != RigidSize::kAll, error, "Invalid input gradient size");
  MOCHI_ERROR_IF(isize(outGrad) != RigidSize::kDAll, error, "Invalid output gradient size");
  MOCHI_ERROR_RETURN(error);

  // Copy the translation gradient
  std::copy(inGrad.begin(), inGrad.begin() + RigidSize::kDTrans, outGrad.begin());

  // Convert the rotation gradient
  auto const dgdquat = Load<Vec4r>(inGrad.data() + RigidSize::kDTrans);
  Vec4r const dgdrot = DotVecMat4x4(dgdquat, lie::DQuatDRot(state.GetRotation()));
  Store<RigidSize::kDRot>(outGrad.data() + RigidSize::kDTrans, dgdrot);
}

void diffsim::ConvertRigidGradientLieToQuaternion(
    TransformRT const& state,
    Span<real const> inGrad,
    Span<real> outGrad,
    Error& error) {
  MOCHI_ERROR_IF(isize(inGrad) != RigidSize::kDAll, error, "Invalid input gradient size");
  MOCHI_ERROR_IF(isize(outGrad) != RigidSize::kAll, error, "Invalid output gradient size");
  MOCHI_ERROR_RETURN(error);

  // Copy the translation gradient
  std::copy(inGrad.begin(), inGrad.begin() + RigidSize::kDTrans, outGrad.begin());

  // Convert the rotation gradient. Pad the data with zeros before the multiplication.
  Vec4r const dgdrot = Load<RigidSize::kDRot, Vec4r>(inGrad.data() + RigidSize::kDTrans);
  Vec4r const dgdrotPadded = Blend<0, 0, 0, 1>(dgdrot, Vec4r{});
  VMatrix3x4r const drotdquat = lie::DRotDQuat(state.GetRotation());
  VMatrix4x4r const drotdquatPadded = {drotdquat[0], drotdquat[1], drotdquat[2], Vec4r{}};
  Vec4r const dgdquat = DotVecMat4x4(dgdrotPadded, drotdquatPadded);
  Store<RigidSize::kRot>(outGrad.data() + RigidSize::kTrans, dgdquat);
}

void diffsim::ConvertArticulatedGradientRotationVectorToLie(
    Actor const* actor,
    Span<real const> pose,
    Span<real> outGrad,
    Error& error) {
  ConvertArticulatedGradient(actor, pose, /*toLie*/ true, outGrad, error);
}

ActorInterfacePtr CreateActorInterface(entt::registry& reg, entt::entity e, Scene* scene) {
  return std::make_unique<ActorInterfaceImpl>(reg, e, scene);
}

real experimental::GetContactForceWorldBatch(
    Span<Actor const* const> actors,
    Span<Actor const* const> colliders,
    Error& error) {
  MOCHI_ERROR_RETURN(error, {});

  real result = 0_r;
  for (auto const* actor : actors) {
    MOCHI_ERROR_IF(!actor, error, "Invalid actor");
    MOCHI_ERROR_RETURN(error, {});
    for (auto const* collider : colliders) {
      result += Norm(actor->GetContactForceFromActorWorld(collider, error));
      MOCHI_ERROR_RETURN(error, {});
    }
  }
  return result;
}

namespace actor {
void InitializeOnce(entt::registry& reg) {
  ecs::RegisterComponent<CActorPreconditionerPolicyCopy>(reg);
  ecs::RegisterComponent<CUserData>(reg);
}
} // namespace actor

} // namespace mochi
