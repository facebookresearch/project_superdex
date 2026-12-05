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

#include <superdex_lab/tasks/reach.h>

#include "reach_expert.h"
#include "reach_tcp_expert.h"

#include <superdex_lab/lab_kinds.h>
#include <superdex_lab/params.h>

#include <mochi_core/utils/log.h>

namespace superdex::lab {

namespace reach {
namespace {

/* reachDls's params (see ReachExpertConfig). */
struct ReachDlsParams {
  std::string command{"goal"};
  std::string controller{"arm"};
  double actionScale = 0.05;
  double gain = 1.0;
  double damping = 0.05;
  double maxStep = 0.05;

  MOCHI_STRUCT_BEGIN(superdex::lab::reach::ReachDlsParams)
  MOCHI_FIELD(command)
  MOCHI_FIELD(controller)
  MOCHI_FIELD(actionScale)
  MOCHI_FIELD(gain)
  MOCHI_FIELD(damping)
  MOCHI_FIELD(maxStep)
  MOCHI_STRUCT_END()
};

std::shared_ptr<ScriptedPolicyFactory const>
LoadReachDls(std::string const& params, std::string const& /*directory*/, mochi::Error& error) {
  ReachDlsParams p;
  if (std::string const problem = ReadParams(params, p); !problem.empty()) {
    MOCHI_LOG_ERROR("reachDls: %s", problem.c_str());
    MOCHI_ERROR_SET(error, "the reach params do not parse");
    return nullptr;
  }
  return MakeReachExpert(
      {.command = p.command,
       .controller = p.controller,
       .actionScale = p.actionScale,
       .gain = p.gain,
       .damping = p.damping,
       .maxStep = p.maxStep});
}

/* poseDls's params (see PoseExpertConfig). */
struct PoseDlsParams {
  std::string command{"goal"};
  std::string controller{"arm"};
  double rate = 0.3;
  double damping = 0.01;
  double maxStep = 0.04;
  double maxLead = 0.05;
  std::string jointGoals;
  double handover = 0.05;

  MOCHI_STRUCT_BEGIN(superdex::lab::reach::PoseDlsParams)
  MOCHI_FIELD(command)
  MOCHI_FIELD(controller)
  MOCHI_FIELD(rate)
  MOCHI_FIELD(damping)
  MOCHI_FIELD(maxStep)
  MOCHI_FIELD(maxLead)
  MOCHI_FIELD(jointGoals)
  MOCHI_FIELD(handover)
  MOCHI_STRUCT_END()
};

std::shared_ptr<ScriptedPolicyFactory const>
LoadPoseDls(std::string const& params, std::string const& directory, mochi::Error& error) {
  PoseDlsParams p;
  if (std::string const problem = ReadParams(params, p); !problem.empty()) {
    MOCHI_LOG_ERROR("poseDls: %s", problem.c_str());
    MOCHI_ERROR_SET(error, "the pose params do not parse");
    return nullptr;
  }
  return MakePoseExpert(
      {.command = p.command,
       .controller = p.controller,
       .rate = p.rate,
       .damping = p.damping,
       .maxStep = p.maxStep,
       .maxLead = p.maxLead,
       .jointGoals = p.jointGoals,
       .handover = p.handover},
      directory,
      error);
}

/* reachTcp's params (see ReachTcpExpertConfig). */
struct ReachTcpParams {
  std::string command{"goal"};
  std::string controller{"arm"};
  double actionScale = 1.0;
  double gain = 1.0;
  double maxStep = 0.05;
  MOCHI_STRUCT_BEGIN(superdex::lab::reach::ReachTcpParams)
  MOCHI_FIELD(command)
  MOCHI_FIELD(controller)
  MOCHI_FIELD(actionScale)
  MOCHI_FIELD(gain)
  MOCHI_FIELD(maxStep)
  MOCHI_STRUCT_END()
};
std::shared_ptr<ScriptedPolicyFactory const>
LoadReachTcp(std::string const& params, std::string const& /*directory*/, mochi::Error& error) {
  ReachTcpParams p;
  if (std::string const problem = ReadParams(params, p); !problem.empty()) {
    MOCHI_LOG_ERROR("reachTcp: %s", problem.c_str());
    MOCHI_ERROR_SET(error, "the reach TCP params do not parse");
    return nullptr;
  }
  return MakeReachTcpExpert(
      {.command = p.command,
       .controller = p.controller,
       .actionScale = p.actionScale,
       .gain = p.gain,
       .maxStep = p.maxStep});
}
} // namespace
} // namespace reach

void RegisterReachKinds(LabKinds& kinds) {
  kinds.Register(ScriptedPolicyKind{"reachDls", &reach::LoadReachDls});
  kinds.Register(ScriptedPolicyKind{"poseDls", &reach::LoadPoseDls});
  kinds.Register(ScriptedPolicyKind{"reachTcp", &reach::LoadReachTcp});
}

} // namespace superdex::lab
