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

#include "mochi_differentiable.h"
#include "mochi_ecs.h"
#include "mochi_simulation.h"
#include "mochi_snle.h"

#include <mochi_core/utils/constraints.h>
#include <mochi_core/utils/spmat_utils.h>

namespace mochi {

// Forwards
struct CGroupMembers;

/*
  This tag is added to every entity that needs to be in a compound (i.e., a constraint or a soft
  skinned actor). On the following simulation step, tagged entities will be added to compounds
  automatically if the user didn't do it manually.
*/
struct TagEnsureEntityInCompound {};

/**************************************************************************
Common ECS systems for compound actors.
*/

// Initializes a compound actor for some active actors and constraint definitions
void InitCompoundActor(ecs::Registry& reg, ecs::Entity compoundEntity, Error& error);

// Add an existing actor to the compound
void AddActorToCompound(
    ecs::Registry& reg,
    ecs::Entity compoundEntity,
    ecs::Entity actorEntity,
    Error& error);

void RemoveActorFromCompound(
    ecs::Registry& reg,
    ecs::Entity compoundEntity,
    ecs::Entity actorEntity,
    Error& error);

// Add an existing contraint to the compound
void AddConstraintToCompound(
    ecs::Registry& reg,
    ecs::Entity compoundEntity,
    ecs::Entity constraintEntity,
    Error& error);

void RemoveConstraintFromCompound(
    ecs::Registry& reg,
    ecs::Entity compoundEntity,
    ecs::Entity constraintEntity,
    Error& error);

namespace compound {

// Initialize regular compounds after their member actors become differentiable.
void InitDifferentiableCompounds(ecs::Registry& reg);

// Assemble the constraints within a compound to CCompoundConstraintSnle: all of them, or only those
// with differentiable input (TagConstraintWithDifferentiableInput), the pose controllers. The
// residual keeps its size. Used for regular compound actors and for articulated compounds.
void AssembleConstraints(
    AssemblyParams const& params,
    bool onlyDifferentiableInput,
    ecs::Included<TagCompoundActor>,
    CGroupMembers const& members,
    ecs::Registry& reg,
    CCompoundConstraintSnle& outConstraintSnl);

// Update CDofOffset for each actor. If there are constraints, then also update
// CCompoundConstraintSnle because it depends on the global dofs of each constrained actor.
void UpdateDofInfo(
    ecs::Registry& reg,
    ecs::Entity compound,
    CGroupMembers const& members,
    int compoundDofsOffset,
    int compoundPoseOffset,
    int compoundDiffInputOffset);

// ECS system to call UpdateDofInfo only for compounds that have changed.
void OnGlobalDofsChanged(
    ecs::Included<TagGlobalDofsChanged, TagCompoundActor>,
    ecs::OptionalTag<TagArticulatedActor> isArticulated,
    ecs::Registry& reg,
    ecs::Entity compound,
    CGroupMembers const& groupMembers,
    CDofOffset const& dofOffset,
    CDiffInputOffset const* diffInputOffset);

// Updates the size and sparsity of the CCompoundConstraintSnle residual and dresidual, and its
// stateResidualSize. The compound must have constraints.
// Must be called again if the DOF offset changes for any actor in the compound.
void UpdateConstraintGlobalSparsity(
    ecs::Registry& reg,
    CGroupMembers const& members,
    ecs::Entity compound);

// Updates the sparsity indices of each constraint for input gradient assembly, stored in its
// CConstraintGlobalInputSparsityCache, and the CCompoundConstraintSnle inputResidualSize. Input
// gradient assembly reuses the CCompoundConstraintSnle residual, resized to inputResidualSize.
// The compound must have constraints.
// Must be called again if the DOF offset changes for any actor in the compound.
void UpdateConstraintGlobalInputSparsity(
    ecs::Registry& reg,
    CGroupMembers const& members,
    ecs::Entity compound);

// Call this once at the start of each simulation step, to ensure that necessary compounds are up to
// date. There are two reasons for actors to live in the same compound:
// 1) They share a constraint.
// 2) They are part of a soft skinned actor.
// The function ensures that newly created constraints get grouped into compounds. It will also
// handle splitting of automatic compounds after the constraints are removed.
void UpdateAutoCompounds(ecs::Registry& reg);

// Whether the entity is a compound that UpdateAutoCompounds created, and may destroy and recreate
// under a new entity at any time.
bool IsAutoCompound(ecs::Registry const& reg, ecs::Entity e);

void InitializeOnce(ecs::Registry& reg);

} // namespace compound

} // namespace mochi
