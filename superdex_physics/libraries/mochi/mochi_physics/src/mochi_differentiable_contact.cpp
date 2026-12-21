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

#include "mochi_articulated_body.h"
#include "mochi_contact.h"
#include "mochi_contact_anchors.h"
#include "mochi_ecs.h"
#include "mochi_rigid.h"

#include <mochi_core/memory/filo_allocator.h>

#include <algorithm>
#include <tuple>
#include <utility>

using namespace mochi;

// Whether the contacts of a collision read friction anchors of the colliding actor, whose force
// then depends on the anchor offsets: they have anchor offsets, which only the contacts that use
// elasto-plastic friction have (see ContactDetectionResult::anchorOffset), and friction.
static bool ReadsFrictionAnchors(
    ContactDetectionResult const& result,
    ContactParams const& params) {
  return !result.anchorOffset.empty() && params.coulombFrictionCoefficient > 0_r;
}

namespace {

// Geometry of a rigid contact pair at one time slice, to map per-contact vectors in the collider's
// local frame to rigid DoFs (translation of the COM, world-frame rotation) and back. Torques are
// taken about a pivot: the collider's COM for sync contact, which matches
// AssembleSyncRigidContactSums, and the colliding actor's COM for async contact, whose collider is
// static (see GetAsyncRigidContactPivot).
struct RigidContactFrame {
  VMatrix3x3r rot; // World from collider rotation
  VMatrix3x3r rotT;
  Vec4r pivot{}; // In the frame of the contact positions
  Vec4r collidingFromPivot{}; // Colliding actor COM minus pivot, in world frame
};

template <TimeStep kTimeStep, bool kIsSync>
RigidContactFrame GetRigidContactFrame(
    [[maybe_unused]] TimeIntegratorState const& intState,
    ContactAssemblyReg reg,
    entt::entity colliding,
    ActiveCollision const& collision) {
  RigidContactFrame frame;
  if constexpr (kIsSync) {
    entt::entity const collider = collision.colliderEntity;
    auto const& state = reg.get<CRigidState<kTimeStep> const>(collider).value;
    std::tie(frame.rot, frame.rotT) = ToVMatrix3x3_WithTranspose(state.GetRotation());
    frame.pivot = reg.get<CRigidBodyInertia const>(collider).GetCenterOfMassLocal();
    frame.collidingFromPivot =
        ToSimd(GetRigidCenterOfMassDifference<kTimeStep>(reg, colliding, collider));
  } else {
    auto const [rotation, pivot] = GetAsyncRigidContactPivot<kTimeStep>(
        intState,
        reg,
        reg.get<CRigidState<kTimeStep> const>(colliding),
        reg.get<CRootTransform const>(colliding),
        collision);
    std::tie(frame.rot, frame.rotT) = ToVMatrix3x3_WithTranspose(rotation);
    frame.pivot = pivot;
  }
  return frame;
}

// Sums over the contacts of a collision of per-contact gradients g wrt the contact positions p, and
// of their torques about the pivot, in the collider frame.
struct RigidContactAdjointSums {
  Vec4r force{};
  Vec4r torque{};
};

MOCHI_FORCE_INLINE void AddContactAdjoint(
    RigidContactFrame const& frame,
    Vec4r const& p,
    Vec4r const& g,
    RigidContactAdjointSums& inOutSums) {
  inOutSums.force += g;
  inOutSums.torque += Cross3(p - frame.pivot, g);
}

// Adds J^T g, summed over the contacts of a collision, to the rigid DoF gradients of the colliding
// actor and, for sync contact, of the collider (nullptr for async contact), where J maps their
// rigid DoFs to the contact positions. Rotates the sums to world once.
void AddRigidContactAdjointSums(
    RigidContactFrame const& frame,
    RigidContactAdjointSums const& sums,
    ColumnVector<real>& inOutCollidingGrad,
    ColumnVector<real>* inOutColliderGrad) {
  auto const addToRigidDofs = [](ColumnVector<real>& inOutGrad, Vec4r const& f, Vec4r const& t) {
    real* const dofs = inOutGrad.data();
    // The translation reads and writes all 4 lanes; the rotation then overwrites the 4th.
    Vec4r const trans = Load<Vec4r>(dofs) + f;
    Vec4r const rot = Load<RigidSize::kDRot, Vec4r>(dofs + RigidSize::kDTrans) + t;
    Store(dofs, trans);
    Store<RigidSize::kDRot>(dofs + RigidSize::kDTrans, rot);
  };
  Vec4r const force = DotVecMat3x3(sums.force, frame.rotT);
  Vec4r const torque = DotVecMat3x3(sums.torque, frame.rotT);
  addToRigidDofs(inOutCollidingGrad, force, torque - Cross3(frame.collidingFromPivot, force));
  if (inOutColliderGrad) {
    addToRigidDofs(*inOutColliderGrad, -force, -torque);
  }
}

} // namespace

// Registry access of the back-propagation of the queried contact forces: contact assembly and,
// for sync contact, the contact queries of both actors, the collider Jacobians and the contact
// gradients of the dynamic colliders. Async colliders are static, and per-entity systems, which run
// async contact, cannot write through a registry.
template <GradTarget kGradTarget, bool kIsSync>
using ContactForceAdjointReg = std::conditional_t<
    kIsSync,
    ContactAssemblyRegWith<
        CQueryActorContactForces const,
        CCollJacs<CollRole::Collider> const,
        CDiffContactGrad<kGradTarget>>,
    ContactAssemblyReg>;

// Actors whose queried contact forces are back-propagated. Async contacts are reported only by the
// colliding actor's own query, so only queried actors carry their adjoints. Sync contacts are also
// reported by the collider's query, so the adjoints of a colliding actor's collision may come from
// its collider.
template <bool kIsSync>
using ContactForceAdjointFilter = std::conditional_t<
    kIsSync,
    ecs::Included<TagRigidActor>,
    ecs::Included<TagRigidActor, CQueryActorContactForces>>;

// System for async contact, called directly for sync contact (see
// AccumulateAllSyncRigidContactForceAdjoints): back-propagates the queried contact forces of a
// rigid colliding actor, whose adjoints fBar are stored in forcePerUnitArea. Adds fBar^T df/dp,
// mapped to rigid DoFs, to the contact gradients of the colliding actor and, for sync contact, of
// the collider, and, with anchor adjoints, fBar^T df/dz to the adjoints of the anchor offsets that
// the step read.
template <GradTarget kGradTarget, bool kIsSync>
static void AccumulateRigidContactForceAdjoints(
    ContactForceAdjointReg<kGradTarget, kIsSync> reg,
    entt::entity e,
    ContactForceAdjointFilter<kIsSync>,
    ecs::Excluded<TagStaticActor>,
    ecs::CtxGlobal<CSimulationParams const> simParams,
    CTimeIntegratorState const& intState,
    CActiveCollisions<kIsSync, TimeStep::Current> const& activeCollisions,
    CFrictionAnchors<AnchorSet::Active> const* activeAnchors,
    CFrictionAnchorIndex<AnchorSet::Active> const* anchorIndex,
    CDiffFrictionAnchorGrad<AnchorSet::Active>* outAnchorGrad,
    CDiffContactGrad<kGradTarget>& outGrad) {
  if (activeCollisions.empty()) {
    return;
  }
  // The VJP needs the derivative of the actual force: no PSD projection or fitted Hessian.
  ContactEvalConfig const config = MakeContactEvalConfigForColliding(
      simParams.value, reg, e, /*psdDRes*/ false, /*useFittedHessian*/ false);
  if (kGradTarget != GradTarget::Current || (activeAnchors && activeAnchors->anchors.empty())) {
    outAnchorGrad = nullptr;
  }
  MOCHI_ASSERT_VERBOSE(
      !outAnchorGrad || (activeAnchors && anchorIndex), "Anchor adjoints require the anchors.");
  TimeStep constexpr kTimeStep = GetTimeStep<kGradTarget>();

  // Reserve for the largest collision up-front so the per-collision ResizeNoInit below never
  // reallocates, which the FILO allocator requires.
  MOCHI_FILO_STACK_ALLOCATOR(allocator, 32 * 1024);
  CollisionResponseResult response(&allocator);
  response.Reserve(activeCollisions, false, false, true, outAnchorGrad != nullptr);

  int anchorHint = 0;
  for (auto const& collision : activeCollisions) {
    // `forcePerUnitArea` holds contact-force adjoints only if the contact forces are queried (see
    // ContactForceAdjointFilter and PrepareContactForceAdjoints). Otherwise it may hold the forward
    // forces stored for other contact queries.
    entt::entity const collider = collision.colliderEntity;
    if constexpr (kIsSync) {
      if (!reg.template all_of<CQueryActorContactForces>(e) &&
          !reg.template all_of<CQueryActorContactForces>(collider)) {
        continue;
      }
    }
    ContactDetectionResult const& query = collision.collisionResult;
    int const numContacts = isize(query.sampleIndices);
    if (numContacts == 0) {
      continue;
    }
    MOCHI_ASSERT_VERBOSE(
        isize(query.forcePerUnitArea) == numContacts, "Expected prepared contact-force adjoints.");
    CDiffContactGrad<kGradTarget>* outColliderGrad = nullptr;
    if constexpr (kIsSync) {
#if MOCHI_ASSERT_VERBOSE_ENABLED
      // The adjoints of a collision that only the collider's query reports are prepared through the
      // collider's contact Jacobians, which point to the collisions of the prepared step.
      auto const& colliderJacs = reg.template get<CCollJacs<CollRole::Collider> const>(collider);
      MOCHI_ASSERT_VERBOSE(
          reg.template all_of<CQueryActorContactForces>(e) ||
              (collision.colliderJacId < isize(colliderJacs) &&
               colliderJacs[collision.colliderJacId].query == &query),
          "Expected a collision of the prepared step.");
#endif // MOCHI_ASSERT_VERBOSE_ENABLED

      outColliderGrad = &reg.template get<CDiffContactGrad<kGradTarget>>(collider);
    }

    // Jacobians of the contact forces wrt the contact positions and, with anchor adjoints, wrt the
    // anchor offsets.
    ContactParams const params = GetContactPairParams(reg, e, collider);
    ContactEvalConfig const colliderConfig =
        MakeContactEvalConfigForCollider(config, reg, collider, params);
    bool const readsAnchors = outAnchorGrad && ReadsFrictionAnchors(query, params);
    response.ResizeNoInit(numContacts, false, false, true, readsAnchors);
    ComputeCollisionResponse<kGradTarget>(
        query,
        params,
        colliderConfig,
        intState.dtStage,
        false,
        false,
        true,
        readsAnchors,
        response);

    // The queried force also depends on the anchor offset z_n that the step read, so
    // zBar_n += (df/dz)^T fBar. New contacts and contacts cleared by a placement read a zero offset
    // and have no input-anchor adjoint.
    if (readsAnchors) {
      auto const colliderId = entt::to_integral(collider);
      for (int i = 0; i < numContacts; ++i) {
        int const anchor = FindFrictionAnchorFromHint(
            *anchorIndex,
            MakeConstSpan(activeAnchors->anchors),
            query.sampleIndices[i],
            colliderId,
            anchorHint);
        if (anchor != kSentinelIndex) {
          outAnchorGrad->grads[anchor] += ToReal3(DotVecMat3x3(
              ToSimd(query.forcePerUnitArea[i]), SimdSymToFull(response.dforceAnchor[i])));
        }
      }
    }

    // Gradient wrt the contact positions, mapped to the rigid DoFs.
    RigidContactFrame const frame =
        GetRigidContactFrame<kTimeStep, kIsSync>(intState, reg, e, collision);
    RigidContactAdjointSums sums;
    for (int i = 0; i < numContacts; ++i) {
      AddContactAdjoint(
          frame,
          ToSimd(GetCollidingPosition<kTimeStep>(query, i)),
          DotVecMat3x3(ToSimd(query.forcePerUnitArea[i]), response.dforce[i]),
          sums);
    }
    AddRigidContactAdjointSums(frame, sums, outGrad, outColliderGrad);
  }
}

// Computes the contact forces per unit area of a collision of a rigid colliding actor, in the frame
// of the collider, at the prepared step. They are the forces that the contact force query reported.
// During back-propagation, ContactDetectionResult::forcePerUnitArea holds their adjoints instead.
static void ComputeContactForcesPerUnitArea(
    entt::registry const& reg,
    entt::entity colliding,
    entt::entity collider,
    ContactDetectionResult const& query,
    CollisionResponseResult& outResponse) {
  MOCHI_ASSERT_VERBOSE(
      ecs::Has<TagRigidActor>(reg, colliding), "Only rigid colliding actors are supported.");
  ContactParams const params = GetContactPairParams(reg, colliding, collider);
  ContactEvalConfig const config = MakeContactEvalConfigForCollider(
      MakeContactEvalConfigForColliding(
          reg.ctx<CSimulationParams const>(),
          reg,
          colliding,
          /*psdDRes*/ false,
          /*useFittedHessian*/ false),
      reg,
      collider,
      params);
  outResponse.ResizeNoInit(isize(query.sampleIndices), false, true, false);
  ComputeCollisionResponse<GradTarget::Current>(
      query,
      params,
      config,
      ecs::Get<CTimeIntegratorState const>(reg, colliding).dtStage,
      false,
      true,
      false,
      /*assemDForceAnchor*/ false,
      outResponse);
}

// Contact i of a collision adds F_i = w_i R f_i to the world force on the actor e, and
// (p_i - c) x F_i to its torque about its CoM c, with w_i the weight of the colliding sample, p_i
// its world position, R the rotation of the collider and f_i its force per unit area (see
// UpdateQueryActorContactForces). Given the adjoints gradForce and gradTorque of the force and the
// torque, the adjoint of F_i is g_i = gradForce + gradTorque x (p_i - c), which adds w_i R^T g_i
// to the adjoint of f_i. F_i also turns with a dynamic collider, which adds the sum of F_i x g_i
// to the gradient wrt its rotation, (sum of F_i) x gradForce plus the lever-arm terms. The lever
// arm adds F_i x gradTorque to the gradient wrt p_i, which moves with the colliding actor, and its
// opposite to the gradient wrt c.
static void AccumulateContactWrenchWorldAdjoints(
    entt::registry& reg,
    entt::entity e,
    entt::entity colliding,
    entt::entity collider,
    ContactDetectionResult& collisionResult,
    Vec4r gradForce,
    Vec4r gradTorque) {
  int const numContacts = isize(collisionResult.posColliding);
  if (numContacts == 0) {
    // Broad-phase pairs are retained without contacts (e.g. for warm-starting). Such entries have
    // an empty `jacColliderFromWorld`, so there is nothing to accumulate and `[0]` would be
    // invalid.
    return;
  }
  MOCHI_ASSERT_VERBOSE(
      numContacts == isize(collisionResult.forcePerUnitArea),
      "Expected prepared force adjoints for every contact point.");
  MOCHI_ASSERT_VERBOSE(
      collisionResult.jacColliderFromWorld.size() == 1,
      "Deformable colliders not supported in differentiability");

  // Only dynamic actors collide, and differentiable scenes only have rigid and articulated actors
  // (see ValidateDifferentiableScene), so the colliding actor is a dynamic rigid actor or link.
  MOCHI_ASSERT_VERBOSE(
      ecs::Has<TagRigidActor>(reg, colliding) && !ecs::Has<TagStaticActor>(reg, colliding),
      "The colliding actor must be a dynamic rigid actor or link.");

  bool const turnsForces = !ecs::Has<TagStaticActor>(reg, collider);
  bool const hasLeverArms = ToReal3(gradTorque) != Real3{};
  bool const needsForces = turnsForces || hasLeverArms;
  MOCHI_FILO_STACK_ALLOCATOR(allocator, 16 * 1024);
  CollisionResponseResult response(&allocator);
  if (needsForces) {
    ComputeContactForcesPerUnitArea(reg, colliding, collider, collisionResult, response);
  }

  auto const& jacColliderFromWorld = collisionResult.jacColliderFromWorld[0];
  auto const weights = GetContactSampleWeights(reg, colliding);
  auto const& collidingSamples = ecs::Get<CContactSamples<TimeStep::Current> const>(reg, colliding);
  // The lever arms need the contact positions and the centers of mass, which are taken relative to
  // the colliding actor's root, in world axes, as in UpdateQueryActorContactForces.
  PreciseTransformRT worldFromColliding;
  Vec4r com = {};
  Vec4r collidingCom = {};
  if (hasLeverArms) {
    worldFromColliding = ecs::Get<CRootTransform const>(reg, colliding).GetPreciseWorldFromLocal();
    auto const relativeCom = [&](entt::entity actor) {
      return ToSimd(Rebase(
          ecs::Get<CRigidState<TimeStep::Current> const>(reg, actor).value.GetTranslation(),
          ecs::Get<CRootTransform const>(reg, actor).GetStateOrigin(),
          worldFromColliding.translation));
    };

    com = relativeCom(e);
    collidingCom = relativeCom(colliding);
  }
  Vec4r totalForce = {};
  Vec4r gradColliderRotation = {};
  Vec4r gradPosition = {};
  Vec4r gradCollidingRotation = {};
  for (int i = 0; i < numContacts; ++i) {
    int const sample = collisionResult.sampleIndices[i];
    real const weight = weights[sample];
    Vec4r position = {};
    Vec4r gradForceFromTorque = {};
    if (hasLeverArms) {
      position = ToSimd(worldFromColliding.rotation * collidingSamples.positions[sample]);
      gradForceFromTorque = Cross3(gradTorque, position - com);
    }
    collisionResult.forcePerUnitArea[i] +=
        ToReal3(weight * DotMatVec3x3(jacColliderFromWorld, gradForce + gradForceFromTorque));
    if (needsForces) {
      Vec4r const force = DotVecMat3x3(weight * ToSimd(response.force[i]), jacColliderFromWorld);
      totalForce += force;
      if (hasLeverArms) {
        gradColliderRotation += Cross3(force, gradForceFromTorque);
        Vec4r const gradContactPosition = Cross3(force, gradTorque);
        gradPosition += gradContactPosition;
        gradCollidingRotation += Cross3(position - collidingCom, gradContactPosition);
      }
    }
  }
  gradColliderRotation += Cross3(totalForce, gradForce);

  auto addPoseGradient = [&](entt::entity actor, Vec4r const& gradTrans, Vec4r const& gradRot) {
    ColumnVector<real, RigidSize::kDAll> gradPose;
    Store<RigidSize::kDTrans>(gradPose.data(), gradTrans);
    Store<RigidSize::kDRot>(gradPose.data() + RigidSize::kDTrans, gradRot);
    AddRigidPoseGradient(reg, actor, gradPose);
  };
  if (turnsForces) {
    addPoseGradient(collider, Vec4r{}, gradColliderRotation);
  }
  if (hasLeverArms) {
    if (colliding == e) {
      // The contact points translate with the center of mass, so only rotations move the lever
      // arms.
      addPoseGradient(e, Vec4r{}, gradCollidingRotation);
    } else {
      addPoseGradient(colliding, gradPosition, gradCollidingRotation);
      addPoseGradient(e, -gradPosition, Vec4r{});
    }
  }
}

void mochi::AddContactWrenchWorldAdjoints(
    entt::registry& reg,
    entt::entity e,
    entt::entity exclusiveCollider,
    Vec4r gradForce,
    Vec4r gradTorque) {
  auto const accepts = [&](entt::entity other) {
    return exclusiveCollider == entt::null || other == exclusiveCollider;
  };

  // Collisions where the actor is the colliding one.
  auto const accumulateOwn = [&](auto* collisions) {
    if (!collisions) {
      return;
    }
    for (auto& collision : *collisions) {
      if (accepts(collision.colliderEntity)) {
        AccumulateContactWrenchWorldAdjoints(
            reg, e, e, collision.colliderEntity, collision.collisionResult, gradForce, gradTorque);
      }
    }
  };
  accumulateOwn(ecs::TryGet<CActiveCollisions</*kIsSync*/ false, TimeStep::Current>>(reg, e));
  accumulateOwn(ecs::TryGet<CActiveCollisions</*kIsSync*/ true, TimeStep::Current>>(reg, e));

  // Collisions where the actor is the collider, which receives the reaction.
  if (auto* colliderJacs = ecs::TryGet<CCollJacs<CollRole::Collider>>(reg, e)) {
    for (auto& jac : *colliderJacs) {
      if (accepts(jac.otherEntity)) {
        AccumulateContactWrenchWorldAdjoints(
            reg, e, jac.otherEntity, e, *jac.query, -gradForce, -gradTorque);
      }
    }
  }
}

// Sync contact also writes the contact gradients of the collider, so the actors are processed one
// after the other.
template <GradTarget kGradTarget>
static void AccumulateAllSyncRigidContactForceAdjoints(
    entt::registry& reg,
    Span<entt::entity const> actors) {
  MOCHI_PROFILE_SCOPE();
  auto const& simParams = reg.ctx<CSimulationParams const>();
  for (auto e : actors) {
    auto const* activeCollisions =
        ecs::TryGet<CActiveCollisions</*kIsSync*/ true, TimeStep::Current> const>(reg, e);
    if (!activeCollisions) {
      continue;
    }
    AccumulateRigidContactForceAdjoints<kGradTarget, /*kIsSync*/ true>(
        reg,
        e,
        {},
        {},
        simParams,
        ecs::Get<CTimeIntegratorState const>(reg, e),
        *activeCollisions,
        ecs::TryGet<CFrictionAnchors<AnchorSet::Active> const>(reg, e),
        ecs::TryGet<CFrictionAnchorIndex<AnchorSet::Active> const>(reg, e),
        ecs::TryGet<CDiffFrictionAnchorGrad<AnchorSet::Active>>(reg, e),
        ecs::Get<CDiffContactGrad<kGradTarget>>(reg, e));
  }
}

template <GradTarget kGradTarget>
static void AccumulateIslandContactForceAdjoints(
    entt::registry& reg,
    CIslandDescendants const& descendants) {
  // Handle async contact per actor
  ecs::InvokeForEach(
      &AccumulateRigidContactForceAdjoints<kGradTarget, /*kIsSync*/ false>,
      reg,
      descendants.rigidActors);

  // Handle sync contact per island
  AccumulateAllSyncRigidContactForceAdjoints<kGradTarget>(reg, descendants.rigidActors);
}

/**************************************************************************
  Friction anchor adjoints (elasto-plastic friction). A step reads the anchor offsets z_n and
  advances them to z_{n+1} = R(z_n + p - p0) (AdvanceFrictionAnchorOffsets). On top of the existing
  solve and products, back-propagating it adds:
  - Through the anchor advance, before the solve (AccumulateAnchorAdvanceAdjoints): the adjoint of
    z_{n+1} back through R, to the right-hand side of the solve through p
    (CDiffContactGrad<Current>), to the old state through p0 (CDiffContactGrad<Previous>), and to
    z_n.
  - Through the solve, after it (AccumulateSolveAnchorAdjoints): (dr/dz_n)^T lambda, the dependence
    of the solve on z_n.
  The adjoint of z_n is stored per anchor (CDiffFrictionAnchorGrad) for the step before.
*/

namespace {

// Registry access of the back-propagation of the anchor advance: contact assembly and, for sync
// contact, the contact-force adjoints of the dynamic colliders. Async colliders are static, and
// per-entity systems, which run async contact, cannot write through a registry.
template <bool kIsSync>
using AnchorAdvanceAdjointReg = std::conditional_t<
    kIsSync,
    ContactAssemblyRegWith<
        CDiffContactGrad<GradTarget::Current>,
        CDiffContactGrad<GradTarget::Previous>>,
    ContactAssemblyReg>;

// System for async contact, called directly for sync contact (see
// AccumulateAllSyncAnchorAdvanceAdjoints): back-propagates the anchor advance of one contact set
// (AdvanceFrictionAnchorOffsets), z_{n+1} = R(w) with w = z_n + p - p0, using its evaluation
// configuration.
template <bool kIsSync>
void AccumulateAnchorAdvanceAdjoints(
    AnchorAdvanceAdjointReg<kIsSync> reg,
    entt::entity e,
    ecs::CtxGlobal<CSimulationParams const> simParams,
    CTimeIntegratorState const& intState,
    CActiveCollisions<kIsSync, TimeStep::Current> const& activeCollisions,
    CFrictionAnchors<AnchorSet::Active> const& active,
    CFrictionAnchorIndex<AnchorSet::Active> const& activeIndex,
    CFrictionAnchors<AnchorSet::Pending> const& pending,
    CFrictionAnchorIndex<AnchorSet::Pending> const& pendingIndex,
    CDiffFrictionAnchorGrad<AnchorSet::Pending> const& pendingGrad,
    CDiffFrictionAnchorGrad<AnchorSet::Active>& activeGrad,
    CDiffContactGrad<GradTarget::Current>& outGradCurr,
    CDiffContactGrad<GradTarget::Previous>& outGradPrev) {
  // Empty Pending gradients: no later step was back-propagated.
  if (pendingGrad.grads.empty()) {
    return;
  }
  // The configuration of AdvanceFrictionAnchorOffsets, which evaluates no Hessian.
  ContactEvalConfig const advanceConfig = MakeContactEvalConfigForColliding(
      simParams.value, reg, e, /*psdDRes*/ false, /*useFittedHessian*/ false);
  auto const& activeAnchors = active.anchors;
  auto const& pendingAnchors = pending.anchors;
  MOCHI_ASSERT_VERBOSE(pendingGrad.grads.size() == pendingAnchors.size());
  MOCHI_ASSERT_VERBOSE(activeGrad.grads.size() == activeAnchors.size());

  // Reserve for the largest collision up-front so the per-collision resize below never
  // reallocates, which the FILO allocator requires.
  MOCHI_FILO_STACK_ALLOCATOR(allocator, 8 * 1024);
  DynamicArray<Real3> wBar(&allocator);
  int maxContacts = 0;
  for (auto const& collision : activeCollisions) {
    maxContacts = Max(maxContacts, isize(collision.collisionResult.sampleIndices));
  }
  wBar.reserve(maxContacts);
  int pendingHint = 0;
  int activeHint = 0;
  for (auto const& collision : activeCollisions) {
    entt::entity const collider = collision.colliderEntity;
    auto const colliderId = entt::to_integral(collider);
    auto const& result = collision.collisionResult;
    int const numContacts = isize(result.sampleIndices);
    // Only the contacts that use elasto-plastic friction have anchor offsets.
    if (numContacts == 0 || result.anchorOffset.empty()) {
      continue;
    }

    // wBar = (dz_{n+1}/dw)^T zBar_{n+1}. A sample has at most one contact per collider with
    // friction anchors, so each contact advances its own anchor.
    wBar.resize_noinit(numContacts);
    bool hasAdjoint = false;
    for (int i = 0; i < numContacts; ++i) {
      int const anchor = FindFrictionAnchorFromHint(
          pendingIndex,
          MakeConstSpan(pendingAnchors),
          result.sampleIndices[i],
          colliderId,
          pendingHint);
      wBar[i] = anchor == kSentinelIndex ? Real3{} : pendingGrad.grads[anchor];
      hasAdjoint |= wBar[i] != Real3{};
    }
    if (!hasAdjoint) {
      continue;
    }
    ContactParams const params = GetContactPairParams(reg, e, collider);
    AdvanceAnchorOffsetsVjp(
        result,
        params,
        MakeContactEvalConfigForCollider(advanceConfig, reg, collider, params),
        MakeSpan(wBar));

    // dw/dp = I with p at the end of the step (q_{n+1}), dw/dp0 = -I with p0 at its stage start
    // (q_n), and dw/dz_n = I.
    RigidContactFrame const frameCurr =
        GetRigidContactFrame<TimeStep::Current, kIsSync>(intState, reg, e, collision);
    RigidContactFrame const frameStageStart =
        GetRigidContactFrame<TimeStep::StageStart, kIsSync>(intState, reg, e, collision);
    RigidContactAdjointSums sumsCurr;
    RigidContactAdjointSums sumsStageStart;
    for (int i = 0; i < numContacts; ++i) {
      if (wBar[i] == Real3{}) {
        continue;
      }
      Vec4r const g = ToSimd(wBar[i]);
      AddContactAdjoint(frameCurr, ToSimd(result.posColliding[i]), g, sumsCurr);
      AddContactAdjoint(
          frameStageStart, ToSimd(result.posCollidingStageStart[i]), -g, sumsStageStart);
      int const anchor = FindFrictionAnchorFromHint(
          activeIndex,
          MakeConstSpan(activeAnchors),
          result.sampleIndices[i],
          colliderId,
          activeHint);
      if (anchor != kSentinelIndex) {
        activeGrad.grads[anchor] += wBar[i];
      }
    }
    CDiffContactGrad<GradTarget::Current>* colliderGradCurr = nullptr;
    CDiffContactGrad<GradTarget::Previous>* colliderGradPrev = nullptr;
    if constexpr (kIsSync) {
      colliderGradCurr = &reg.template get<CDiffContactGrad<GradTarget::Current>>(collider);
      colliderGradPrev = &reg.template get<CDiffContactGrad<GradTarget::Previous>>(collider);
    }
    AddRigidContactAdjointSums(frameCurr, sumsCurr, outGradCurr, colliderGradCurr);
    AddRigidContactAdjointSums(frameStageStart, sumsStageStart, outGradPrev, colliderGradPrev);
  }
}

// Back-propagates the anchor advance of sync contact. It also writes the adjoints of the dynamic
// colliders, so the actors are processed one after the other, as in
// AccumulateAllSyncRigidContactForceAdjoints.
void AccumulateAllSyncAnchorAdvanceAdjoints(entt::registry& reg, Span<entt::entity const> actors) {
  MOCHI_PROFILE_SCOPE();
  auto const& simParams = reg.ctx<CSimulationParams const>();
  for (auto e : actors) {
    auto const* activeCollisions =
        ecs::TryGet<CActiveCollisions</*kIsSync*/ true, TimeStep::Current> const>(reg, e);
    auto* activeGrad = ecs::TryGet<CDiffFrictionAnchorGrad<AnchorSet::Active>>(reg, e);
    if (!activeCollisions || !activeGrad) {
      continue;
    }
    AccumulateAnchorAdvanceAdjoints</*kIsSync*/ true>(
        reg,
        e,
        simParams,
        ecs::Get<CTimeIntegratorState const>(reg, e),
        *activeCollisions,
        ecs::Get<CFrictionAnchors<AnchorSet::Active> const>(reg, e),
        ecs::Get<CFrictionAnchorIndex<AnchorSet::Active> const>(reg, e),
        ecs::Get<CFrictionAnchors<AnchorSet::Pending> const>(reg, e),
        ecs::Get<CFrictionAnchorIndex<AnchorSet::Pending> const>(reg, e),
        ecs::Get<CDiffFrictionAnchorGrad<AnchorSet::Pending> const>(reg, e),
        *activeGrad,
        ecs::Get<CDiffContactGrad<GradTarget::Current>>(reg, e),
        ecs::Get<CDiffContactGrad<GradTarget::Previous>>(reg, e));
  }
}

// System: back-propagates the solve to the anchor offsets that the step read,
// zBar_n += (dr/dz_n)^T lambda = -w (df/dz)^T J lambda, for contacts that read an input anchor. New
// contacts and contacts cleared by a placement read a zero offset and have no input-anchor adjoint.
// The solve adjoint lambda is CDiffSolveAdjoint, in the rigid DoFs of rigid actors and articulated
// links alike. solveAdjointReg reads it for sync colliders. It writes only the actor's own anchor
// adjoints, for async and sync contact.
template <bool kIsSync>
void AccumulateSolveAnchorAdjoints(
    ContactAssemblyReg reg,
    [[maybe_unused]] ecs::PartialRegistry<CDiffSolveAdjoint const> solveAdjointReg,
    entt::entity e,
    ecs::CtxGlobal<CSimulationParams const> simParams,
    CActiveCollisions<kIsSync, TimeStep::Current> const& activeCollisions,
    CFrictionAnchors<AnchorSet::Active> const& activeAnchors,
    CFrictionAnchorIndex<AnchorSet::Active> const& index,
    CTimeIntegratorState const& intState,
    CDiffSolveAdjoint const& solveAdjoint,
    CDiffFrictionAnchorGrad<AnchorSet::Active>& outActiveGrad) {
  auto const& anchors = activeAnchors.anchors;
  if (activeCollisions.empty() || anchors.empty()) {
    return;
  }

  auto const weights = GetContactSampleWeights(reg, e);

  // The VJP needs the derivative of the actual force: no PSD projection or fitted Hessian.
  ContactEvalConfig const config = MakeContactEvalConfigForColliding(
      simParams.value, reg, e, /*psdDRes*/ false, /*useFittedHessian*/ false);

  // Reserve for the largest collision up-front so the per-collision ResizeNoInit below never
  // reallocates, which the FILO allocator requires.
  MOCHI_FILO_STACK_ALLOCATOR(allocator, 32 * 1024);
  CollisionResponseResult response(&allocator);
  response.Reserve(activeCollisions, false, false, false, true);
  int hint = 0;
  for (auto const& collision : activeCollisions) {
    auto const& result = collision.collisionResult;
    entt::entity const collider = collision.colliderEntity;
    int const numContacts = isize(result.sampleIndices);
    if (numContacts == 0) {
      continue;
    }
    ContactParams const params = GetContactPairParams(reg, e, collider);
    if (!ReadsFrictionAnchors(result, params)) {
      continue;
    }
    ContactEvalConfig const colliderConfig =
        MakeContactEvalConfigForCollider(config, reg, collider, params);

    // df/dz_n, the derivative of the per-unit-area force with respect to the anchor offset.
    response.ResizeNoInit(numContacts, false, false, false, true);
    ComputeCollisionResponse<GradTarget::Current>(
        result,
        params,
        colliderConfig,
        intState.dtStage,
        false,
        false,
        false,
        /*assemDForceAnchor*/ true,
        response);

    // J lambda, the contact displacement induced by the solve adjoint, in the collider frame:
    // the rigid displacement of the colliding actor minus that of the collider (static for async
    // contact), dp = t + r x (p - pivot), with the translation shifted from the colliding COM to
    // the pivot.
    RigidContactFrame const frame =
        GetRigidContactFrame<TimeStep::Current, kIsSync>(intState, reg, e, collision);
    int constexpr kRot = RigidSize::kDTrans;
    Vec4r rotation = Load<RigidSize::kDRot, Vec4r>(solveAdjoint.data() + kRot);
    Vec4r translation = Load<RigidSize::kDTrans, Vec4r>(solveAdjoint.data()) -
        Cross3(rotation, frame.collidingFromPivot);
    if constexpr (kIsSync) {
      real const* const colliderAdjoint =
          solveAdjointReg.get<CDiffSolveAdjoint const>(collider).data();
      translation -= Load<RigidSize::kDTrans, Vec4r>(colliderAdjoint);
      rotation -= Load<RigidSize::kDRot, Vec4r>(colliderAdjoint + kRot);
    }
    translation = DotVecMat3x3(translation, frame.rot);
    rotation = DotVecMat3x3(rotation, frame.rot);
    auto const colliderId = entt::to_integral(collider);
    for (int i = 0; i < numContacts; ++i) {
      int const sample = result.sampleIndices[i];
      int const anchor =
          FindFrictionAnchorFromHint(index, MakeConstSpan(anchors), sample, colliderId, hint);
      if (anchor == kSentinelIndex) {
        continue;
      }
      Vec4r const dp = translation + Cross3(rotation, ToSimd(result.posColliding[i]) - frame.pivot);
      outActiveGrad.grads[anchor] -=
          ToReal3(DotVecMat3x3(dp, SimdSymToFull(response.dforceAnchor[i]))) * weights[sample];
    }
  }
}

} // namespace

void mochi::ReverseFrictionAnchorDropAdjoints(
    CDiffFrictionAnchorGrad<AnchorSet::Active>& activeGrad,
    CDiffFrictionAnchorGrad<AnchorSet::Pending>& pendingGrad,
    CFrictionAnchors<AnchorSet::Active> const& activeAnchors,
    CFrictionAnchors<AnchorSet::Pending> const& pendingAnchors) {
  auto const& active = activeAnchors.anchors;
  auto const& pending = pendingAnchors.anchors;

  MOCHI_ASSERT_VERBOSE(activeGrad.grads.size() == active.size());

  auto const sameAnchor = [](FrictionAnchor const& a, FrictionAnchor const& b) {
    return a.sample == b.sample && a.collider == b.collider;
  };
  if (active.size() == pending.size()) {
    MOCHI_ASSERT_VERBOSE(std::ranges::equal(active, pending, sameAnchor));
    std::swap(activeGrad.grads, pendingGrad.grads);
  } else {
    pendingGrad.grads.resize_noinit(pending.size());

    int activeIndex = 0;
    for (int pendingIndex = 0; pendingIndex < isize(pending); ++pendingIndex) {
      if (activeIndex < isize(active) && sameAnchor(active[activeIndex], pending[pendingIndex])) {
        pendingGrad.grads[pendingIndex] = activeGrad.grads[activeIndex++];
      } else {
        pendingGrad.grads[pendingIndex] = Real3{};
      }
    }
    MOCHI_ASSERT_VERBOSE(
        activeIndex == isize(active), "Active anchors must be a subsequence of Pending anchors.");
  }

  activeGrad.grads.clear();
}

void mochi::AccumulateFrictionAnchorAdjoints(entt::registry& reg) {
  MOCHI_PROFILE_SCOPE();
  ecs::InvokeForEachGlobal(&AccumulateAnchorAdvanceAdjoints</*kIsSync*/ false>, reg);
  reg.view<CIslandDescendants const>().each([&](CIslandDescendants const& descendants) {
    AccumulateAllSyncAnchorAdvanceAdjoints(reg, descendants.rigidActors);
  });
}

void mochi::PropagateFrictionAnchorAdjoints(entt::registry& reg) {
  MOCHI_PROFILE_SCOPE();
  ecs::InvokeForEachGlobal(&AccumulateSolveAnchorAdjoints</*kIsSync*/ false>, reg);
  ecs::InvokeForEachGlobal(&AccumulateSolveAnchorAdjoints</*kIsSync*/ true>, reg);
}

void mochi::AccumulateContactForceAdjoints(entt::registry& reg) {
  MOCHI_PROFILE_SCOPE();

  reg.view<CDiffContactGrad<GradTarget::Current>, CDiffContactGrad<GradTarget::Previous>>().each(
      [](CDiffContactGrad<GradTarget::Current>& outGradCurr,
         CDiffContactGrad<GradTarget::Previous>& outGradPrev) {
        outGradCurr.SetZero();
        outGradPrev.SetZero();
      });

  reg.view<CIslandDescendants const>().each([&](CIslandDescendants const& descendants) {
    // Only islands with contact-force queries have contact-force adjoints. The others may keep the
    // contacts of another step, as PrepareBackPropagation updates them only for friction anchors: a
    // collision with a queried actor, now in another island, would pass the query check of
    // AccumulateRigidContactForceAdjoints, and its `forcePerUnitArea` would be read as adjoints.
    if (HasContactForceQueries(reg, descendants)) {
      AccumulateIslandContactForceAdjoints<GradTarget::Current>(reg, descendants);
      AccumulateIslandContactForceAdjoints<GradTarget::Previous>(reg, descendants);
    }
  });
}
