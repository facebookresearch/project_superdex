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

#include "mochi_integration.h"

#include "mochi_ecs.h"
#include "mochi_soft_rom_components.h"

using namespace mochi;

void mochi::integration::ClearMultiStepIntegrationData(entt::registry& reg, entt::entity e) {
  if (auto* intRigidPoses = ecs::TryGet<CIntegrationRigidStates>(reg, e)) {
    intRigidPoses->prevSteps.clear();
  }
  if (auto* intRigidVels = ecs::TryGet<CIntegrationRigidVels>(reg, e)) {
    intRigidVels->prevSteps.clear();
  }
  if (auto* intDispls = ecs::TryGet<CIntegrationDisplacementSlices>(reg, e)) {
    intDispls->prevSteps.clear();
  }
  if (auto* intVels = ecs::TryGet<CIntegrationVelocitySlices<DisplacementLayer::Default>>(reg, e)) {
    intVels->prevSteps.clear();
  }
  if (auto* intSkinnedVels =
          ecs::TryGet<CIntegrationVelocitySlices<DisplacementLayer::Skinned>>(reg, e)) {
    intSkinnedVels->prevSteps.clear();
  }
  if (auto* intReducedPoses = ecs::TryGet<CIntegrationArticulatedReducedPose>(reg, e)) {
    intReducedPoses->prevSteps.clear();
  }
  if (auto* intJointVels = ecs::TryGet<CIntegrationArticulatedJointVels>(reg, e)) {
    intJointVels->prevSteps.clear();
  }
  if (auto* intRodPoses = ecs::TryGet<CIntegrationRodPoses>(reg, e)) {
    intRodPoses->prevSteps.clear();
  }
}

template <typename T>
static void SetZeroIfPresent(entt::registry& reg, entt::entity e) {
  if (auto* velocity = ecs::TryGet<T>(reg, e)) {
    velocity->value.SetZero();
  }
}

template <TimeStep kStep>
static void SetZeroVelocities(entt::registry& reg, entt::entity e) {
  SetZeroIfPresent<CRigidVel<kStep>>(reg, e);
  SetZeroIfPresent<CVelocitySlice<real, kStep>>(reg, e);
  SetZeroIfPresent<CVelocitySlice<real, kStep, DisplacementLayer::Skinned>>(reg, e);
  SetZeroIfPresent<CRomVelocity<real, kStep>>(reg, e);
  if (auto* jointVels = ecs::TryGet<CArticulatedJointVels<kStep>>(reg, e)) {
    for (auto& jointVel : jointVels->value) {
      jointVel.SetZero();
    }
  }
}

void mochi::integration::ParkAtRest(entt::registry& reg, entt::entity e) {
  ClearMultiStepIntegrationData(reg, e);
  if (auto* prev = ecs::TryGet<CRigidState<TimeStep::Previous>>(reg, e)) {
    prev->value = ecs::Get<CRigidState<TimeStep::Current> const>(reg, e).value;
  }
  if (auto* prev = ecs::TryGet<CDisplacementSlice<real, TimeStep::Previous>>(reg, e)) {
    prev->CopyFrom(ecs::Get<CDisplacementSlice<real, TimeStep::Current> const>(reg, e));
  }
  if (auto* prev = ecs::TryGet<CRodPose<TimeStep::Previous>>(reg, e)) {
    prev->value = ecs::Get<CRodPose<TimeStep::Current> const>(reg, e).value;
  }
  if (auto* prev = ecs::TryGet<CArticulatedReducedPose<TimeStep::Previous>>(reg, e)) {
    prev->value = ecs::Get<CArticulatedReducedPose<TimeStep::Current> const>(reg, e).value;
  }

  SetZeroVelocities<TimeStep::Current>(reg, e);
  SetZeroVelocities<TimeStep::Previous>(reg, e);
  if (auto* linkVels = ecs::TryGet<CArticulatedLinkVels>(reg, e)) {
    for (auto& linkVel : *linkVels) {
      linkVel.SetZero();
    }
  }
  if (auto* reported = ecs::TryGet<CPrevRigidVelocity>(reg, e)) {
    reported->linearVelocityWorld = Vec4r{};
    reported->angularVelocityWorld = Vec4r{};
  }
}
