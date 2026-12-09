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

#include <superdex_lab/component.h>
#include <superdex_lab/scripted_policy.h>
#include <superdex_lab/term.h>

#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace superdex::robotics {
class RoboticsContext;
} // namespace superdex::robotics

namespace superdex::lab {

/// One list of a LabKinds: kinds of one type, each looked up by name.
template <typename Kind>
class KindList {
 public:
  /// Adds `kind`. A kind whose name the list already holds is logged and ignored.
  void Register(Kind const& kind);
  /// The kind named `name`, or null.
  [[nodiscard]] Kind const* Find(std::string_view name) const;
  /// The kinds' names, comma-separated, for errors.
  [[nodiscard]] std::string Names() const;
  /// Every kind, in registration order.
  [[nodiscard]] std::span<Kind const> All() const {
    return _kinds;
  }

 private:
  std::vector<Kind> _kinds;
};

/// The kinds lab files and scripted policy files may name, each looked up by name: components,
/// reward and metric terms, curricula and scripted policies; and the controller types bot scenes
/// may name beyond robotics' own. Registration is explicit, as robotics registers controller types
/// on its RoboticsContext: a binary that builds envs makes one, registers the kinds it links
/// (RegisterCoreKinds, then each family's Register function, and RegisterLabControllers) and
/// passes it to TaskEnv, Collector or RunEval. Nothing registers itself.
class LabKinds {
 public:
  /// Adds a kind to its list (see KindList::Register). A kind's name must outlive the registry: a
  /// string constant.
  void Register(ComponentKind const& kind) {
    _components.Register(kind);
  }
  void Register(TermKind const& kind) {
    _terms.Register(kind);
  }
  void Register(CurriculumKind const& kind) {
    _curricula.Register(kind);
  }
  void Register(ScriptedPolicyKind const& kind) {
    _scriptedPolicies.Register(kind);
  }
  /// Registers controller types on an env's RoboticsContext, which TaskEnv passes to each before it
  /// loads the bot scene.
  using ControllerRegistrar = void (*)(robotics::RoboticsContext& robotics);
  /// Adds `registrar`; one registered already is ignored.
  void Register(ControllerRegistrar registrar);

  [[nodiscard]] KindList<ComponentKind> const& Components() const {
    return _components;
  }
  [[nodiscard]] KindList<TermKind> const& Terms() const {
    return _terms;
  }
  [[nodiscard]] KindList<CurriculumKind> const& Curricula() const {
    return _curricula;
  }
  [[nodiscard]] KindList<ScriptedPolicyKind> const& ScriptedPolicies() const {
    return _scriptedPolicies;
  }
  [[nodiscard]] std::span<ControllerRegistrar const> ControllerRegistrars() const {
    return _controllerRegistrars;
  }

 private:
  KindList<ComponentKind> _components;
  KindList<TermKind> _terms;
  KindList<CurriculumKind> _curricula;
  KindList<ScriptedPolicyKind> _scriptedPolicies;
  std::vector<ControllerRegistrar> _controllerRegistrars;
};

// The lists' members are defined in lab_kinds.cpp, for these kinds.
extern template class KindList<ComponentKind>;
extern template class KindList<TermKind>;
extern template class KindList<CurriculumKind>;
extern template class KindList<ScriptedPolicyKind>;

/// Registers the core's task-independent terms:
/// - `task_success` {}: 1 on the decision that ends its episode in success (the task's success
///   criteria held for their dwell time), else 0.
/// - `feature` {"feature"}: a one-wide feature's value, for metrics such as a command's (mjlab's
///   `Metrics/<command>/<metric>`).
/// - `feature_max` {"feature"}: the largest of a feature's values, e.g. the largest contact force
///   on any of a link set's links.
/// - `feature_abs_max` {"feature"}: the largest magnitude of a feature's values, e.g. the worst
///   joint tracking error.
/// - `feature_rms` {"feature"}: the root mean square of a feature's values.
/// - `feature_any_above` {"feature", "threshold" or "thresholds"}: 1 when any of a feature's values
///   has a magnitude at or above its threshold (one for all, or one per value), else 0; with
///   reduce "mean", the share of the episode's decisions it held for, e.g. of torque saturation.
/// - `actuator_limits` {"actuator", "position": {"band", "kernel", "weight"}, "velocity": {"ratio",
///   "kernel", "weight"}, "effort": {"ratio", ...}}: the limits reward, on the actuator's
///   `<actuator>.constraint_margins` (each joint's worst over the decision's physics steps). Per
///   kind, weight × Σ_j φ(v_j): v_j = d_j + band for d_j the previewed position's distance past its
///   bound less the margin, and v_j = r_j - ratio for r_j the speed or net effort over its limit;
///   φ(v) = v (linear) or v² (square) for v > 0, else 0. Defaults: band 0.1 linear,
///   ratios 0.9 square, weights 1. Off unless a lab lists it; give it a negative reward weight.
/// - `feature_gated` {"feature", "require", "armedBy", "armedAbove", "clearedBy"}: a one-wide
///   feature's value while every value of each `require` feature is at least 0.5 (the gate is
///   open), else 0. With `armedBy`, a decision on which any of its values has a magnitude at or
///   above `armedAbove` (required, above 0) while the gate is closed latches the term at 0 until a
///   decision on which `clearedBy` is at least 0.5 (that decision's value still latched), e.g. a
///   turn goal's rewards paid only if both pads held the layer whenever it was off its lattice,
///   until the goal is reached.
/// - `feature_l1`, `squared_norm` {"feature", "first": 0, "count": the rest}: the sum of absolute
///   values or squares of a feature slice. The slice must be non-empty and within the feature.
/// - `feature_tanh`, `feature_gaussian`, `feature_exp` {"feature", "std", "reduce", "first": 0,
///   "count": the rest}: reduce the slice and divide by `std`, then apply 1-tanh(x), exp(-x*x)
///   or exp(-x), respectively. `std` is required, finite and positive. `reduce` is required:
///   tanh and exp accept only the Euclidean `norm`; gaussian also accepts signed `sum` and
///   `mean`. Finite source samples yield values in [0, 1]; non-finite samples propagate NaN.
/// - `weighted_sum` {"features": [names], "weights": [1], "reduce"}: reduce each non-empty
///   feature independently using the required `reduce` (`norm`, `sum` or `mean`), then sum its
///   weighted value. One finite weight broadcasts, or provide one per feature; negative weights
///   are allowed.
void RegisterCoreKinds(LabKinds& kinds);

/// Compatibility entry points for callers registering a task family without the core. These
/// reductions are implemented and registered by the core; repeated registration is a no-op.
void RegisterFeatureL1(LabKinds& kinds);
void RegisterSquaredNorm(LabKinds& kinds);

} // namespace superdex::lab
