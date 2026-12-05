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

#include "feature_reader.h"

#include <superdex_lab/term.h>

#include <mochi_core/utils/span.h>

#include <functional>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace superdex::lab {

class LabKinds;
struct TermSpec;

/// An env's reward, metric and curriculum terms (LabConfig::rewards, metrics, curricula), bound
/// from their specs, with their features and states. Per step, Evaluate samples the features and
/// writes each reward term's reward (weight × value × dt, 0 when not finite; a weight of 0 writes
/// 0, as mjlab, but a term with state still steps it; a weight read from a global is sampled with
/// the features) and each metric's value; at an episode's end, End writes each curriculum's
/// contribution.
class Terms {
 public:
  /// The reader of a feature, read when sampled; empty with `error` set.
  using ReaderOf = std::function<FeatureReader(std::string_view, std::string&)>;
  /// Binds the specs from `kinds`, reading features through `readerOf`. Returns null and sets
  /// `error`, naming the term, on an unknown kind, a failed bind or a param the term never read.
  [[nodiscard]] static std::unique_ptr<Terms> Bind(
      std::span<TermSpec const> rewards,
      std::span<TermSpec const> metrics,
      std::span<TermSpec const> curricula,
      LabKinds const& kinds,
      ReaderOf readerOf,
      double controlDt,
      std::string& error);

  /// An episode starts: every state put, rewards, metrics and contributions zero.
  void Reset();
  /// After a step: samples the features, then writes Rewards() and Metrics().
  void Evaluate(int steps, TaskOutcome outcome);
  /// At an episode's end, after Evaluate (or without it, after a step that did not finish):
  /// writes Contributions() from the features as last sampled.
  void End(int steps, TaskOutcome outcome);
  /// Each reward term's reward, each metric's value and each curriculum's contribution, in spec
  /// order; zero after a reset.
  [[nodiscard]] std::vector<float> const& Rewards() const {
    return _rewards;
  }
  [[nodiscard]] std::vector<float> const& Metrics() const {
    return _metrics;
  }
  [[nodiscard]] std::vector<float> const& Contributions() const {
    return _contributions;
  }

  /// Term `name`'s per-env state (rewards, then metrics, then curricula, by spec name), to read or
  /// put a recorded one; empty for a name no term has or a term without state.
  [[nodiscard]] mochi::Span<float> State(std::string_view name);
  /// Whether a term is named `name`.
  [[nodiscard]] bool Has(std::string_view name) const;

  /// A feature's values to fill, for terms bound without readers (TermHarness).
  [[nodiscard]] mochi::Span<float> FeatureValues(int id);
  [[nodiscard]] std::vector<std::string> const& FeatureNames() const {
    return _featureNames;
  }

 private:
  void Sample();
  [[nodiscard]] TermView View(int steps, TaskOutcome outcome) const;

  std::vector<FeatureReader> _readers;
  /// Every term's name, in state slice order.
  std::vector<std::string> _names;
  std::vector<std::string> _featureNames;
  std::vector<std::vector<float>> _featureValues;
  std::vector<mochi::Span<float const>> _featureSpans;
  std::vector<std::unique_ptr<Term>> _rewardTerms;
  std::vector<double> _weights;
  /// Each reward's weight feature (TermSpec::weightGlobal), or -1 for its fixed weight.
  std::vector<int> _weightFeatures;
  std::vector<std::unique_ptr<Term>> _metricTerms;
  std::vector<std::unique_ptr<Curriculum>> _curricula;
  /// Each term's state: rewards, then metrics, then curricula, each a slice of _state.
  std::vector<float> _state;
  std::vector<std::pair<int, int>> _slices;
  double _dt = 0.0;
  std::vector<float> _rewards;
  std::vector<float> _metrics;
  std::vector<float> _contributions;
};

/// The pooled values of `curricula` after a window, from their values before it; each step row of
/// `stepSums` ([steps, curricula] row-major) sums the contributions of the episodes that ended at
/// it, over all ranks. Curricula are bound without features: only Pool runs. Returns false and sets
/// `error` on a bind failure or sizes that do not fit.
[[nodiscard]] bool PoolCurricula(
    std::span<TermSpec const> curricula,
    LabKinds const& kinds,
    std::span<double> values,
    std::span<double const> stepSums,
    WindowProgress const& progress,
    std::string& error);

/// One term of `kinds` on one env whose features a test supplies by name, for parity tests against
/// other implementations of the same term.
class TermHarness {
 public:
  /// Binds `spec` as a reward or metric term (`curriculum` false) or a curriculum, from features
  /// of the given names and widths. Null with `error` set on failure.
  [[nodiscard]] static std::unique_ptr<TermHarness> Create(
      TermSpec const& spec,
      bool curriculum,
      LabKinds const& kinds,
      std::vector<std::pair<std::string, int>> const& features,
      double controlDt,
      std::string& error);
  /// The term's value (a reward's before weight and dt) or a curriculum's contribution, with
  /// `features` in the order given to Create; the state carries across calls until Reset.
  [[nodiscard]] double
  Evaluate(std::vector<std::vector<float>> const& features, int steps, TaskOutcome outcome);
  void Reset();
  [[nodiscard]] std::vector<float> const& State() const {
    return _state;
  }
  /// Puts a recorded state; values beyond the state's width are ignored.
  void SetState(std::vector<float> const& state);

 private:
  std::unique_ptr<Term> _term;
  std::unique_ptr<Curriculum> _curriculum;
  std::vector<std::vector<float>> _values;
  std::vector<mochi::Span<float const>> _spans;
  std::vector<float> _state;
};

} // namespace superdex::lab
