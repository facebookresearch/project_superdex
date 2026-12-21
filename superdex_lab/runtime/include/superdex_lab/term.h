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
#include <superdex_lab/env.h>

#include <mochi_core/utils/span.h>

#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <string_view>

namespace superdex::lab {

/// Features read a term's state as "<term>.state".
inline constexpr std::string_view kTermStateSuffix = ".state";

/// What a term's `make` sees once, when its env is built: its params (see KindBind::Params), the
/// features it reads resolved to ids, and the per-env state it declares. Any failure refuses the
/// lab file, naming the term.
class TermBind : public KindBind {
 public:
  /// Resolves a feature name to an id and sets its width, or returns -1 with `error` set.
  using Resolve = std::function<int(std::string_view feature, int& width, std::string& error)>;
  /// `params`: a JSON object as text (empty for none).
  TermBind(std::string params, Resolve resolve, double controlDt);

  /// A feature the term reads, by its name in a lab file: a grammar or task feature, a component
  /// output, "global.<name>", or "<term>.state", the state of a term listed before (rewards before
  /// metrics), read as that term left it. Returns its id for TermView::Feature, or -1 after
  /// failing; its width goes to `width` when given.
  [[nodiscard]] int Feature(std::string_view feature, int* width = nullptr);
  /// Feature `feature`, failing the bind unless it is `width` values wide.
  [[nodiscard]] int Feature(std::string_view feature, int width);
  /// Declares the term's per-env state: `width` floats, put by Reset at each episode's start.
  void State(int width);
  [[nodiscard]] int StateWidth() const {
    return _stateWidth;
  }
  /// The physics time of one decision (s).
  [[nodiscard]] double ControlDt() const {
    return _controlDt;
  }

 private:
  Resolve _resolve;
  double _controlDt = 0.0;
  int _stateWidth = 0;
};

/// A term's read-only view of one env: after a step, or at its episode's end.
class TermView {
 public:
  TermView(std::span<mochi::Span<float const> const> features, int steps, TaskOutcome outcome)
      : _features{features}, _steps{steps}, _outcome{outcome} {}
  /// Feature `id` (TermBind::Feature), sampled once per step before any term reads it; a term's
  /// state as that term left it.
  [[nodiscard]] mochi::Span<float const> Feature(int id) const {
    return _features[id];
  }
  /// The decisions the episode has taken, this one included: mjlab's `episode_length_buf`.
  [[nodiscard]] int Steps() const {
    return _steps;
  }
  /// The episode's outcome so far: Running unless this step ended it.
  [[nodiscard]] TaskOutcome Outcome() const {
    return _outcome;
  }

 private:
  std::span<mochi::Span<float const> const> _features;
  int _steps = 0;
  TaskOutcome _outcome = TaskOutcome::Running;
};

/// A reward or metric term, as mjlab's term functions: a pure function of the env's state after a
/// step, which may keep per-env state in the slot it declared (TermBind::State). A term holds only
/// what it bound; it allocates nothing and owns nothing of the env. A reward is weight × Value × dt
/// per decision; a metric is Value per decision, reduced per episode by the learner.
class Term {
 public:
  virtual ~Term() = default;
  [[nodiscard]] virtual double Value(TermView const& view, mochi::Span<float> state) const = 0;
  /// Puts the state at an episode's start: zeros unless overridden.
  virtual void Reset(mochi::Span<float> state) const;
};

/// Where the run stands at a window boundary, for curricula.
struct WindowProgress {
  constexpr WindowProgress(int64_t previousStep, int64_t step, int64_t numEnvs)
      : previousCommonStep(previousStep), commonStep(step), envs(numEnvs) {}

  /// Decisions per env over all ranks, before and after the window.
  int64_t previousCommonStep = 0;
  int64_t commonStep = 0;
  /// Training envs over all ranks (mjlab's num_envs).
  int64_t envs = 1;
};

/// A curriculum term, as mjlab's: at each env's reset it reads the episode that just ended
/// (Contribution, per env, on the env's thread); between windows the contributions of every env
/// update one value pooled over all envs (Pool), which sets the global the term names
/// (TermSpec::global) or, without one, is logged only.
class Curriculum {
 public:
  virtual ~Curriculum() = default;
  /// The ended episode's contribution; `ended` is the env after its last step.
  [[nodiscard]] virtual double Contribution(TermView const& /*ended*/, mochi::Span<float> /*state*/)
      const {
    return 0.0;
  }
  /// The pooled value after a window from `value`: `stepSums` holds, for each step of the window in
  /// order, the sum of the contributions of the envs whose episode ended at it.
  [[nodiscard]] virtual double
  Pool(double value, mochi::Span<double const> stepSums, WindowProgress const& progress) const = 0;
};

/// A term a lab file may name by `kind` (see LabKinds): `make` binds one, or returns null after
/// failing.
struct TermKind {
  std::string_view name;
  std::unique_ptr<Term> (*make)(TermBind& bind) = nullptr;
};
struct CurriculumKind {
  std::string_view name;
  std::unique_ptr<Curriculum> (*make)(TermBind& bind) = nullptr;
};

} // namespace superdex::lab
