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

#include <superdex_lab/scripted_policy.h>

#include <memory>
#include <string>

namespace superdex::lab {

/// The scripted Reach policy for a pose-driven arm (an OSC): the TCP's position error to the goal,
/// times `gain`, as one translation-only pose delta per decision, at most `maxStep` long; the
/// rotation holds. The env's only action must be `controller`'s translation-only pose delta
/// ("<controller>.pose_delta", 3 values), whose scale `actionScale` is (m per unit).
struct ReachTcpExpertConfig {
  /// The position command whose target ("<command>.target") the TCP goes to.
  std::string command = "goal";
  /// The pose controller the action drives, whose "<controller>.tcp" the TCP is.
  std::string controller = "arm";
  double actionScale = 1.0;
  /// The fraction of the TCP's error a decision corrects, and the longest step (m).
  double gain = 1.0;
  double maxStep = 0.05;
};

[[nodiscard]] std::shared_ptr<ScriptedPolicyFactory const> MakeReachTcpExpert(
    ReachTcpExpertConfig config);

} // namespace superdex::lab
