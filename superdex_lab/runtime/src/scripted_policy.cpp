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

#include <superdex_lab/scripted_policy.h>

#include <superdex_lab/lab_kinds.h>
#include <superdex_lab/policy/mlp_policy.h>
#include <superdex_lab/policy_check.h>
#include <superdex_lab/task_env.h>

#include <mochi_core/utils/json_utils.h>
#include <mochi_core/utils/log.h>

#include <picojson/picojson.h>

#include <algorithm>
#include <filesystem>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace superdex::lab {

namespace {

// A scripted policy file's keys.
constexpr std::string_view kTypeKey = "type";
constexpr std::string_view kParamsKey = "params";
// The type that runs a list of policies, and its params' key.
constexpr std::string_view kParallelType = "parallel";
constexpr std::string_view kPoliciesKey = "policies";

/* Its policies one after another, each writing its own slice of the action after the action is
   zeroed. */
class ParallelPolicy final : public ScriptedPolicy {
 public:
  explicit ParallelPolicy(std::vector<std::unique_ptr<ScriptedPolicy>> policies)
      : _policies{std::move(policies)} {}

  void Reset(TaskEnv const& env, mochi::Error& error) override {
    for (auto const& policy : _policies) {
      policy->Reset(env, error);
    }
  }

  void Act(TaskEnv const& env, mochi::Span<float> action, mochi::Error& error) override {
    std::fill(action.begin(), action.end(), 0.0f);
    for (auto const& policy : _policies) {
      policy->Act(env, action, error);
    }
  }

 private:
  std::vector<std::unique_ptr<ScriptedPolicy>> const _policies;
};

class ParallelFactory final : public ScriptedPolicyFactory {
 public:
  explicit ParallelFactory(std::vector<std::shared_ptr<ScriptedPolicyFactory const>> factories)
      : _factories{std::move(factories)} {}

  std::unique_ptr<ScriptedPolicy> Bind(TaskEnv const& env, mochi::Error& error) const override {
    std::vector<std::unique_ptr<ScriptedPolicy>> policies;
    for (auto const& factory : _factories) {
      policies.push_back(factory->Bind(env, error));
      MOCHI_ERROR_RETURN(error, nullptr);
    }
    return std::make_unique<ParallelPolicy>(std::move(policies));
  }

 private:
  std::vector<std::shared_ptr<ScriptedPolicyFactory const>> const _factories;
};

/* The scripted policy `object` describes (see LoadScriptedPolicy), read from `path`; null with
   `error` set. */
std::shared_ptr<ScriptedPolicyFactory const> ParsePolicy(
    picojson::object const& object,
    std::string const& path,
    LabKinds const& kinds,
    mochi::Error& error) {
  auto const type = object.find(std::string{kTypeKey});
  auto const params = object.find(std::string{kParamsKey});
  std::string const name =
      type != object.end() && type->second.is<std::string>() ? type->second.get<std::string>() : "";
  bool const parallel = name == kParallelType;
  ScriptedPolicyKind const* const kind = parallel ? nullptr : kinds.ScriptedPolicies().Find(name);
  std::string problem;
  for (auto const& entry : object) {
    if (entry.first != kTypeKey && entry.first != kParamsKey && problem.empty()) {
      problem = "unknown key '" + entry.first + "'";
    }
  }
  if (problem.empty() && kind == nullptr && !parallel) {
    problem =
        "unknown type '" + name + "' (known: " + kinds.ScriptedPolicies().Names() + ", parallel)";
  }
  if (problem.empty() && (params == object.end() || !params->second.is<picojson::object>())) {
    problem = "no object \"params\"";
  }
  if (!problem.empty()) {
    MOCHI_LOG_ERROR("Scripted policy: %s: %s", path.c_str(), problem.c_str());
    MOCHI_ERROR_SET(error, "a scripted policy file must hold a known type and params");
    return nullptr;
  }
  if (!parallel) {
    return kind->load(
        params->second.serialize(), std::filesystem::path{path}.parent_path().string(), error);
  }
  picojson::object const& fields = params->second.get<picojson::object>();
  auto const policies = fields.find(std::string{kPoliciesKey});
  if (fields.size() != 1 || policies == fields.end() || !policies->second.is<picojson::array>() ||
      policies->second.get<picojson::array>().empty()) {
    MOCHI_LOG_ERROR("parallel: %s: params hold exactly a list of \"policies\"", path.c_str());
    MOCHI_ERROR_SET(error, "the parallel params do not parse");
    return nullptr;
  }
  std::vector<std::shared_ptr<ScriptedPolicyFactory const>> factories;
  for (picojson::value const& policy : policies->second.get<picojson::array>()) {
    MOCHI_ERROR_IF(
        !policy.is<picojson::object>(), error, "each parallel policy is a scripted policy");
    MOCHI_ERROR_RETURN(error, nullptr);
    factories.push_back(ParsePolicy(policy.get<picojson::object>(), path, kinds, error));
    MOCHI_ERROR_RETURN(error, nullptr);
  }
  return std::make_shared<ParallelFactory>(std::move(factories));
}

} // namespace

std::shared_ptr<ScriptedPolicyFactory const>
LoadScriptedPolicy(std::string const& path, LabKinds const& kinds, mochi::Error& error) {
  MOCHI_ERROR_RETURN(error, nullptr);
  mochi::Error readError;
  picojson::value const root = mochi::ParseJsonFromFile(path, readError);
  if (!readError.IsOK() || !root.is<picojson::object>()) {
    MOCHI_LOG_ERROR(
        "Scripted policy: %s: %s",
        path.c_str(),
        readError.IsOK() ? "not a JSON object" : readError.GetDescription());
    MOCHI_ERROR_SET(error, "cannot read the scripted policy file");
    return nullptr;
  }
  return ParsePolicy(root.get<picojson::object>(), path, kinds, error);
}

namespace {

/* An MLP policy acting on the env's observation or critic group. */
class MlpActing final : public ScriptedPolicy {
 public:
  MlpActing(std::shared_ptr<MlpPolicy const> mlp, bool onCritic)
      : _mlp(std::move(mlp)), _onCritic(onCritic) {}
  void Reset(TaskEnv const& /*env*/, mochi::Error& /*error*/) override {}
  void Act(TaskEnv const& env, mochi::Span<float> action, mochi::Error& error) override {
    _inputs.resize(static_cast<std::size_t>(_mlp->InputDim()));
    mochi::Span<float> const inputs{_inputs.data(), _inputs.size()};
    if (_onCritic) {
      env.WriteCritic(inputs, error);
    } else {
      env.WriteObservation(inputs, error);
    }
    _mlp->Infer({_inputs.data(), _inputs.size()}, action, _scratch, error);
  }

 private:
  std::shared_ptr<MlpPolicy const> _mlp;
  bool _onCritic = false;
  std::vector<float> _inputs;
  std::vector<float> _scratch;
};

class MlpActingFactory final : public ScriptedPolicyFactory {
 public:
  explicit MlpActingFactory(std::shared_ptr<MlpPolicy const> mlp) : _mlp(std::move(mlp)) {}
  [[nodiscard]] std::unique_ptr<ScriptedPolicy> Bind(TaskEnv const& env, mochi::Error& error)
      const override {
    Features const& critic = env.Spec().critic;
    std::vector<PolicyFeature> const& inputs = _mlp->InputFeatures();
    bool onCritic = !critic.names.empty() && inputs.size() == critic.names.size();
    for (std::size_t i = 0; onCritic && i < inputs.size(); ++i) {
      onCritic = inputs[i].name == critic.names[i] && inputs[i].width == critic.widths[i];
    }
    CheckPolicy(*_mlp, onCritic ? critic : env.Spec().observation, env.Spec().action, error);
    if (!error.IsOK()) {
      return nullptr;
    }
    return std::make_unique<MlpActing>(_mlp, onCritic);
  }

 private:
  std::shared_ptr<MlpPolicy const> _mlp;
};

} // namespace

std::shared_ptr<ScriptedPolicyFactory const> MlpScriptedPolicy(
    std::shared_ptr<MlpPolicy const> mlp) {
  return std::make_shared<MlpActingFactory>(std::move(mlp));
}

} // namespace superdex::lab
