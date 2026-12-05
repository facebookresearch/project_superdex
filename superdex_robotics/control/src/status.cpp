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

#include <superdex/control/status.h>

namespace superdex::control {

std::string_view ToString(Status status) {
  switch (status) {
    case Status::Ok:
      return "Ok";
    case Status::InvalidConfig:
      return "InvalidConfig";
    case Status::InvalidState:
      return "InvalidState";
    case Status::InvalidGoal:
      return "InvalidGoal";
    case Status::ModelFailure:
      return "ModelFailure";
    case Status::PlanningFailed:
      return "PlanningFailed";
    case Status::Infeasible:
      return "Infeasible";
    case Status::SolverFailed:
      return "SolverFailed";
    case Status::LimitViolation:
      return "LimitViolation";
    case Status::FaultLatched:
      return "FaultLatched";
  }
  return "Unknown";
}

} // namespace superdex::control
