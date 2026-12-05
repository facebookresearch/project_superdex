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

#include <superdex_lab/controllers/lab_joint_pd.h>
#include <superdex_lab/task_env.h>

#include <superdex_recorder/frame_bank.h>

#include <superdex_robotics/superdex_robotics.h>

#include <mochi_core/utils/error.h>
#include <mochi_physics/mochi_physics.h>

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <string>
#include <string_view>
#include <vector>

namespace superdex::lab::test {

/// Begins an episode of `bank`, for AppendFrame.
inline void BeginEpisode(recorder::FrameBank& bank) {
  bank.episodes.emplace_back();
}

/// Appends `env`'s state as a frame of the last episode of `bank`, as superdex_recorder records
/// it: every top-level rigid and articulated actor, named by its scene name, a static one at the
/// episode's first frame only, and each of the robot's controllers' held input as its recorded
/// target (see BindContext::Frames): a pose as target_translation_xyz and target_quaternion_xyzw, a
/// closure as closure_target, joint positions as joint_position_target over every robot DOF, the
/// live position on DOFs the controller does not drive. The first frame lists the actors and
/// controllers.
inline void AppendFrame(TaskEnv& env, recorder::FrameBank& bank) {
  recorder::BankEpisode& episode = bank.episodes.back();
  std::vector<mochi::Actor*> actors;
  env.PhysicsScene().ForEachActor([&actors](mochi::Actor* actor) {
    mochi::ActorType const type = actor->GetType();
    if (!actor->IsNestedLinkActor() &&
        (type == mochi::ActorType::Rigid || type == mochi::ActorType::Articulated)) {
      actors.push_back(actor);
    }
  });
  std::sort(actors.begin(), actors.end(), [](mochi::Actor* a, mochi::Actor* b) {
    return std::string{a->GetName()} < std::string{b->GetName()};
  });
  robotics::Bot& robot = env.Robot();
  mochi::Actor* const robotActor = robot.GetArticulatedActor();
  if (episode.actors.empty()) {
    for (mochi::Actor* actor : actors) {
      episode.actors.emplace_back();
      recorder::BankActor& recorded = episode.actors.back();
      recorded.path = std::string{"actors/"} + actor->GetName();
      recorded.runtimeName = actor->GetName();
      recorded.type = actor->GetType() == mochi::ActorType::Rigid ? "rigid" : "articulated";
      recorded.isStatic = actor->IsStatic();
    }
    auto const robotIndex =
        static_cast<int32_t>(std::find(actors.begin(), actors.end(), robotActor) - actors.begin());
    for (auto const handle : robot.GetControllerHandles()) {
      robotics::ControllerBase const* const controller =
          robot.GetController(handle, mochi::ErrorAssert{});
      episode.controllers.emplace_back();
      recorder::BankController& recorded = episode.controllers.back();
      recorded.robotActor = robotIndex;
      recorded.id = std::string{controller->GetName()};
    }
  }
  std::size_t const frame = episode.frames.size();
  std::vector<mochi::real> joints(static_cast<std::size_t>(robotActor->GetNumDofs()));
  robotActor->GetArticulatedPose({joints.data(), joints.size()}, mochi::ErrorAssert{});
  // Appends `values` as the frame's field `name`, the field made at the first frame.
  auto const target = [](recorder::BankController& controller,
                         std::string_view name,
                         std::vector<mochi::real> const& values) {
    auto* found = std::find_if(
        controller.targets.begin(), controller.targets.end(), [name](auto const& candidate) {
          return std::string_view{candidate.name} == name;
        });
    if (found == controller.targets.end()) {
      controller.targets.emplace_back();
      found = &controller.targets.back();
      found->name = name;
      found->width = static_cast<int32_t>(values.size());
    }
    found->values.append(values.begin(), values.end());
  };
  for (auto const handle : robot.GetControllerHandles()) {
    robotics::ControllerBase const* const controller =
        robot.GetController(handle, mochi::ErrorAssert{});
    std::string const name{controller->GetName()};
    recorder::BankController& recorded = *std::find_if(
        episode.controllers.begin(), episode.controllers.end(), [&name](auto const& candidate) {
          return std::string_view{candidate.id} == name;
        });
    std::vector<mochi::real> const& input = env.Input(name, mochi::ErrorAssert{});
    auto const* const pd = dynamic_cast<LabJointPd const*>(controller);
    if (controller->GetInputKind() == robotics::ControllerInputKind::Pose) {
      target(recorded, "target_translation_xyz", {input.begin(), input.begin() + 3});
      target(recorded, "target_quaternion_xyzw", {input.begin() + 3, input.end()});
    } else if (pd != nullptr && pd->IsClosure()) {
      target(recorded, "closure_target", input);
    } else {
      std::vector<mochi::real> positions = joints;
      std::size_t i = 0;
      for (int const dof : controller->GetControlledDofs()) {
        positions[static_cast<std::size_t>(dof)] = input[i++];
      }
      target(recorded, "joint_position_target", positions);
    }
  }
  auto const append = [](mochi::DynamicArray<mochi::real>& out, auto const& values) {
    out.append(std::begin(values), std::end(values));
  };
  for (std::size_t a = 0; a < actors.size(); ++a) {
    mochi::Actor const* const actor = actors[a];
    recorder::BankActor& recorded = episode.actors[a];
    if (recorded.isStatic && frame > 0) {
      continue;
    }
    mochi::TransformRT const root = actor->GetRootTransform();
    append(recorded.rootRotations, root.GetRotation().ToReal4());
    mochi::Error status;
    if (actor->GetType() == mochi::ActorType::Rigid && !recorded.isStatic) {
      append(recorded.comTranslations, actor->GetCenterOfMassTransform(status).GetTranslation());
      append(recorded.linearVelocities, actor->GetLinearVelocity(status));
      append(recorded.angularVelocities, actor->GetAngularVelocity(status));
      continue;
    }
    append(recorded.rootTranslations, root.GetTranslation());
    if (actor->GetType() == mochi::ActorType::Articulated && !recorded.isStatic) {
      std::vector<mochi::real> values(static_cast<std::size_t>(actor->GetNumDofs()));
      actor->GetArticulatedPose(mochi::Span<mochi::real>{values.data(), values.size()}, status);
      append(recorded.jointPositions, values);
      actor->GetArticulatedJointVelocities(
          mochi::Span<mochi::real>{values.data(), values.size()}, status);
      append(recorded.jointVelocities, values);
    }
  }
  double const dt = 1.0 / env.Spec().physicsHz;
  episode.frames.push_back(static_cast<int64_t>(frame));
  episode.simulationTimesSec.push_back(static_cast<double>(frame) * dt);
  episode.stepDtsSec.push_back(dt);
}

/// A bank of one episode of `frames` frames, each `env`'s current state.
inline recorder::FrameBank RecordFrames(TaskEnv& env, int frames) {
  recorder::FrameBank bank;
  BeginEpisode(bank);
  for (int i = 0; i < frames; ++i) {
    AppendFrame(env, bank);
  }
  return bank;
}

} // namespace superdex::lab::test
