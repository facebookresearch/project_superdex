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

#include "reach_tcp_expert.h"

#include <superdex_lab/names.h>
#include <superdex_lab/task_env.h>
#include <superdex_lab/task_env_config.h>

#include <cmath>
#include <string>
#include <utility>
#include <vector>

namespace superdex::lab {

namespace {

using mochi::Error;

class ReachTcpExpert final : public ScriptedPolicy {
 public:
  explicit ReachTcpExpert(ReachTcpExpertConfig config) : _config{std::move(config)} {}

  void Reset(TaskEnv const& /*env*/, Error& /*error*/) override {}

  void Act(TaskEnv const& env, mochi::Span<float> action, Error& error) override {
    MOCHI_ERROR_RETURN(error);
    mochi::Real3 const tcp =
        env.PoseFromBase(names::FeatureOf(_config.controller, names::kTcp), error).GetTranslation();
    mochi::Real3 const goal = env.PoseFromBase(_config.command + ".target", error).GetTranslation();
    MOCHI_ERROR_RETURN(error);
    double step[3];
    double length = 0.0;
    for (int i = 0; i < 3; ++i) {
      step[i] = _config.gain * (static_cast<double>(goal[i]) - static_cast<double>(tcp[i]));
      length += step[i] * step[i];
    }
    length = std::sqrt(length);
    double const shrink = length > _config.maxStep ? _config.maxStep / length : 1.0;
    for (int i = 0; i < 3; ++i) {
      action[i] = static_cast<float>(step[i] * shrink / _config.actionScale);
    }
  }

 private:
  ReachTcpExpertConfig const _config;
};

class ReachTcpExpertFactory final : public ScriptedPolicyFactory {
 public:
  explicit ReachTcpExpertFactory(ReachTcpExpertConfig config) : _config{std::move(config)} {}

  std::unique_ptr<ScriptedPolicy> Bind(TaskEnv const& env, Error& error) const override {
    MOCHI_ERROR_RETURN(error, nullptr);
    std::string const delta = names::FeatureOf(_config.controller, "pose_delta");
    MOCHI_ERROR_IF(
        env.Spec().action.names != std::vector<std::string>{delta} ||
            env.Spec().action.widths != std::vector<int>{3},
        error,
        "the reach TCP expert needs the env's only action to be its controller's translation-only "
        "pose delta");
    MOCHI_ERROR_IF(
        env.TcpLink().empty(),
        error,
        "the reach TCP expert needs a registry robot with a TCP link");
    MOCHI_ERROR_IF(
        !(_config.actionScale > 0.0) || !(_config.maxStep > 0.0) || !(_config.gain > 0.0),
        error,
        "the reach TCP expert needs a positive actionScale, gain and maxStep");
    MOCHI_ERROR_RETURN(error, nullptr);
    return std::make_unique<ReachTcpExpert>(_config);
  }

 private:
  ReachTcpExpertConfig const _config;
};

} // namespace

std::shared_ptr<ScriptedPolicyFactory const> MakeReachTcpExpert(ReachTcpExpertConfig config) {
  return std::make_shared<ReachTcpExpertFactory>(std::move(config));
}

} // namespace superdex::lab
