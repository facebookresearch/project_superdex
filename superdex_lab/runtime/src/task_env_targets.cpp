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

// Where the robots' controllers are told to hold their end effectors.

#include "task_env_impl.h"

#include <superdex_robotics/utils/bot_utils.h>

#include <algorithm>
#include <cstddef>
#include <string_view>
#include <utility>
#include <vector>

namespace superdex::lab {

using namespace mochi;

void RobotUnit::FindEffectors() {
  auto const& links = bot->GetBotPrefab().links;
  ArticulatedShapeInfo const shape = robot->GetArticulatedShapeInfo(ErrorAssert{});
  Span<ActorHandle const> const actors = robot->GetNestedLinkActors(ErrorAssert{});
  auto const add = [&](int first, int poseController) {
    Effector effector{.links = {first}, .parents = {-1}, .poseController = poseController};
    for (int l = first + 1; l < isize(links); ++l) {
      auto const parent =
          std::find(effector.links.begin(), effector.links.end(), links[l].parentLink);
      if (parent != effector.links.end()) {
        effector.parents.push_back(static_cast<int>(parent - effector.links.begin()));
        effector.links.push_back(l);
      }
    }
    if (poseController >= 0) {
      std::vector<real> tool;
      CurrentInput(poseController, tool);
      effector.toolFromFirst = Invert(PoseFromInput({tool.data(), tool.size()})) *
          RelativePose(robot->GetRootTransform(),
                       scene->GetActor(actors[first])->GetRootTransform());
    }
    effectors.push_back(std::move(effector));
  };

  std::vector<int> poses;
  for (int c = 0; c < isize(inputKinds); ++c) {
    if (inputKinds[c] == kPose) {
      poses.push_back(c);
    }
  }
  if (!mountLink.empty()) {
    add(robotics::FindLinkIndexByName(bot->GetBotPrefab(), mountLink),
        poses.empty() ? -1 : poses.front());
    return;
  }
  // The link that each DOF moves, and how many of the moving chains' ends hang on each link.
  std::vector<int> movedBy(static_cast<std::size_t>(robot->GetNumDofs()));
  std::vector<int> ends(static_cast<std::size_t>(isize(links)));
  for (int l = isize(links) - 1; l >= 0; --l) {
    ArticulatedDofInfo const& dofs = shape.dofInfo[l];
    std::fill_n(movedBy.begin() + dofs.offset, dofs.GetSize(), l);
    if (ends[l] == 0 && dofs.GetSize() > 0) {
      ends[l] = 1;
    }
    if (l > 0) {
      ends[links[l].parentLink] += ends[l];
    }
  }
  for (int const c : poses) {
    add(movedBy[controllers->Controllers()[c].dofs.back()], c);
  }
  if (poses.empty()) {
    // The last link that carries them all.
    add(static_cast<int>(ends.rend() - std::find(ends.rbegin(), ends.rend(), ends.front())) - 1,
        -1);
  }
}

std::vector<EndEffectorTarget> TaskEnv::CommandedEndEffectors(Error& error) const {
  return _impl->EndEffectors(/*plan*/ false, error);
}

std::vector<EndEffectorTarget> TaskEnv::PlannedEndEffectors(Error& error) const {
  return _impl->EndEffectors(/*plan*/ true, error);
}

void TaskEnv::KeepPlan() {
  for (RobotUnit* const unit : _impl->units) {
    unit->keepsPlan = true;
    unit->actionManager.KeepPlan();
  }
}

std::vector<EndEffectorTarget> TaskEnv::Impl::EndEffectors(bool plan, Error& error) const {
  MOCHI_ERROR_RETURN(error, {});
  std::vector<EndEffectorTarget> targets;
  if (!TargetsAreFinite()) {
    return targets; // no controller took them
  }
  for (RobotUnit const* const unit : units) {
    robotics::BotPrefab const& prefab = unit->bot->GetBotPrefab();
    // The links' kinematics below are unscaled.
    if (prefab.scale != 1_r || (plan && !unit->hasPlan)) {
      continue;
    }
    std::vector<std::vector<real>> planned;
    if (plan) {
      planned = unit->PlanInForce();
    }
    std::vector<std::vector<real>> const& told = plan ? planned : unit->InputsInForce();
    std::vector<real> pose(static_cast<std::size_t>(unit->robot->GetNumDofs()));
    unit->robot->GetArticulatedPose({pose.data(), pose.size()}, error);
    TransformRT motion = TransformRT::Identity(); // of the end effector, in the root frame
    bool placed = false;
    for (int c = 0; c < isize(told); ++c) {
      bool const commanded = unit->actionManager.CommandsPositions(c);
      placed = placed || commanded;
      if (unit->inputKinds[c] != kPose && (commanded || !unit->actionManager.Drives(c))) {
        motion =
            unit->controllers->WriteTargets(c, told[c], {pose.data(), pose.size()}, plan) * motion;
      }
    }
    if (!placed) {
      continue;
    }
    DynamicArray<TransformRT> parentFromLinks;
    // A free root's DOFs come first in the actor's pose, and the prefab has none for it.
    auto const joints = static_cast<std::size_t>(prefab._numDofs);
    robotics::ComputeLinkTransformsFromPose(
        prefab,
        {pose.data() + pose.size() - joints, joints},
        parentFromLinks,
        robotics::LinkTransformSpace::ParentFromLink,
        error);
    Span<ActorHandle const> const actors = unit->robot->GetNestedLinkActors(error);
    MOCHI_ERROR_RETURN(error, {});
    for (RobotUnit::Effector const& effector : unit->effectors) {
      EndEffectorTarget& target = targets.emplace_back();
      target.bot = unit->robotChoice.bot;
      target.parents = effector.parents;
      for (int const l : effector.links) {
        target.links.push_back(actors[l]);
        target.poses.push_back(parentFromLinks[l]);
      }
      TransformRT& first = target.poses.front();
      if (effector.poseController >= 0) {
        std::vector<real> const& tool = told[effector.poseController];
        first = unit->robot->GetRootTransform() * PoseFromInput({tool.data(), tool.size()}) *
            effector.toolFromFirst;
        continue;
      }
      for (int l = effector.links.front(); l > 0;) {
        l = prefab.links[l].parentLink;
        first = parentFromLinks[l] * first;
      }
      TransformRT const worldFromRoot = unit->robot->GetRootTransform();
      first = worldFromRoot * motion * Invert(worldFromRoot) *
          unit->scene->GetActor(actors[0])->GetRootTransform() * first;
    }
  }
  return targets;
}

} // namespace superdex::lab
