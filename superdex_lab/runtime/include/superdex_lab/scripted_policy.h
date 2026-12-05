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

#include <mochi_core/utils/error.h>
#include <mochi_core/utils/span.h>

#include <memory>
#include <string>
#include <string_view>

namespace superdex::lab {

class LabKinds;
class MlpPolicy;
class TaskEnv;

/// A scripted policy bound to one env: it acts on that env's privileged state, and keeps whatever
/// state its episodes need. Used on the env's thread only.
class ScriptedPolicy {
 public:
  virtual ~ScriptedPolicy() = default;
  /// Starts an episode the env has just reset.
  virtual void Reset(TaskEnv const& env, mochi::Error& error) = 0;
  /// Writes the action for the env's current state; `action` holds env.Spec().action.Dim() values.
  virtual void Act(TaskEnv const& env, mochi::Span<float> action, mochi::Error& error) = 0;
};

/// A scripted policy's parsed, immutable parameters, shared by every env and thread.
class ScriptedPolicyFactory {
 public:
  virtual ~ScriptedPolicyFactory() = default;
  /// Binds the policy to `env`, checking that the env offers what it needs (its action features,
  /// poses and joint groups). Returns null and sets `error` when it does not.
  [[nodiscard]] virtual std::unique_ptr<ScriptedPolicy> Bind(
      TaskEnv const& env,
      mochi::Error& error) const = 0;
};

/// A scripted policy type a policy file may name by "type": `load` parses the file's "params", a
/// JSON object as text, with relative paths in them starting at `directory` (the policy file's),
/// or returns null after setting `error` and logging why.
struct ScriptedPolicyKind {
  std::string_view name;
  std::shared_ptr<ScriptedPolicyFactory const> (*load)(
      std::string const& params,
      std::string const& directory,
      mochi::Error& error) = nullptr;
};

/// Loads a scripted policy file, a JSON object {"type": <a kind of `kinds`>, "params": {...}}, or
/// {"type": "parallel", "params": {"policies": [...]}}, such objects run one after another on the
/// zeroed action, each writing its own slice (a reach expert per slot's arm). Returns null and
/// sets `error` when the file does not load, a type is not registered, or params do not parse;
/// the details are logged.
[[nodiscard]] std::shared_ptr<ScriptedPolicyFactory const>
LoadScriptedPolicy(std::string const& path, LabKinds const& kinds, mochi::Error& error);

/// An MLP policy file as a scripted policy (a teacher, say): it acts on the env's critic group
/// when its inputs are that group's features (a privileged state teacher beside a camera policy),
/// else on the env's observation. Bind checks its features against the env's.
std::shared_ptr<ScriptedPolicyFactory const> MlpScriptedPolicy(
    std::shared_ptr<MlpPolicy const> mlp);

} // namespace superdex::lab
