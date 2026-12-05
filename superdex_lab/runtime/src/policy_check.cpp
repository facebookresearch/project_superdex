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

#include <superdex_lab/policy_check.h>

#include <superdex_lab/policy/mlp_policy.h>

#include <mochi_core/utils/log.h>

#include <algorithm>
#include <string>
#include <vector>

namespace superdex::lab {

namespace {

/* `name` (`width`), with its signature when it has one. */
std::string Described(std::string const& name, int width, std::string const& signature) {
  return name + " (" + std::to_string(width) + (signature.empty() ? "" : ", " + signature) + ")";
}

/* Whether `features` are the env's `expected`, name, width and signature; logs the first that
   differs. */
bool SameFeatures(
    char const* kind,
    std::vector<PolicyFeature> const& features,
    Features const& expected) {
  std::vector<std::string> const& names = expected.names;
  std::vector<int> const& widths = expected.widths;
  std::size_t const count = std::max({features.size(), names.size(), widths.size()});
  for (std::size_t i = 0; i < count; ++i) {
    bool const inPolicy = i < features.size();
    bool const inEnv = i < names.size() && i < widths.size();
    if (inPolicy && inEnv && features[i].name == names[i] && features[i].width == widths[i] &&
        features[i].signature == expected.Signature(i)) {
      continue;
    }
    std::string const policy =
        inPolicy ? Described(features[i].name, features[i].width, features[i].signature) : "none";
    std::string const env = inEnv ? Described(names[i], widths[i], expected.Signature(i)) : "none";
    MOCHI_LOG_ERROR(
        "CheckPolicy: %s feature %zu is %s in the policy and %s in the env",
        kind,
        i,
        policy.c_str(),
        env.c_str());
    return false;
  }
  return true;
}

} // namespace

void CheckPolicy(
    MlpPolicy const& policy,
    Features const& observation,
    Features const& action,
    mochi::Error& error) {
  MOCHI_ERROR_RETURN(error);
  MOCHI_ERROR_IF_NOT(
      SameFeatures("observation", policy.InputFeatures(), observation),
      error,
      "the policy's observation features are not the env's");
  MOCHI_ERROR_RETURN(error);
  MOCHI_ERROR_IF_NOT(
      SameFeatures("action", policy.OutputFeatures(), action),
      error,
      "the policy's action features are not the env's");
}

} // namespace superdex::lab
