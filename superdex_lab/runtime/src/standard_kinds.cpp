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

#include <superdex_lab/standard_kinds.h>

#include <superdex_lab/controllers/lab_joint_pd.h>
#include <superdex_lab/tasks/cube_chain_kinds.h>
#include <superdex_lab/tasks/cube_skill_goal.h>
#include <superdex_lab/tasks/cube_solve_plan.h>
#include <superdex_lab/tasks/dexhand.h>
#include <superdex_lab/tasks/lift.h>
#include <superdex_lab/tasks/locomotion.h>
#include <superdex_lab/tasks/pose.h>
#include <superdex_lab/tasks/reach.h>
#include <superdex_lab/tasks/reorient.h>
#if MOCHI_INTERNAL
#include <superdex_lab/internal_kinds.h>
#endif // MOCHI_INTERNAL

#include <picojson/picojson.h>

namespace superdex::lab {

namespace {

template <typename Kind>
picojson::value Names(KindList<Kind> const& kinds) {
  picojson::array names;
  for (Kind const& kind : kinds.All()) {
    names.emplace_back(std::string{kind.name});
  }
  return picojson::value{names};
}

} // namespace

void RegisterStandardKinds(LabKinds& kinds) {
  RegisterCoreKinds(kinds);
  RegisterLiftKinds(kinds);
  RegisterPoseKinds(kinds);
  RegisterLocomotionKinds(kinds);
  RegisterReorientKinds(kinds);
  RegisterReachKinds(kinds);
  RegisterCubeSkillGoal(kinds);
  RegisterCubeSolvePlan(kinds);
  RegisterCubeChainKinds(kinds);
  RegisterDexhandKinds(kinds);
  kinds.Register(&RegisterLabControllers);
#if MOCHI_INTERNAL
  RegisterInternalKinds(kinds);
#endif // MOCHI_INTERNAL
}

std::string KindNamesText(LabKinds const& kinds) {
  picojson::object names;
  names["components"] = Names(kinds.Components());
  names["terms"] = Names(kinds.Terms());
  names["curricula"] = Names(kinds.Curricula());
  names["scripted_policies"] = Names(kinds.ScriptedPolicies());
  names["controller_registrars"] =
      picojson::value{static_cast<double>(kinds.ControllerRegistrars().size())};
  return picojson::value{names}.serialize();
}

} // namespace superdex::lab
