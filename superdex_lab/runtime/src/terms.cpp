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

#include "terms.h"

#include <superdex_lab/lab_kinds.h>
#include <superdex_lab/task_env_config.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <utility>

namespace superdex::lab {

TermBind::TermBind(std::string params, Resolve resolve, double controlDt)
    : KindBind{std::move(params)}, _resolve{std::move(resolve)}, _controlDt{controlDt} {}

int TermBind::Feature(std::string_view feature, int* width) {
  std::string error;
  int read = 0;
  int const id = _resolve(feature, read, error);
  if (id < 0) {
    Fail(error.empty() ? "no feature '" + std::string{feature} + "'" : error);
  }
  if (width != nullptr) {
    *width = read;
  }
  return id;
}

int TermBind::Feature(std::string_view feature, int width) {
  int read = 0;
  int const id = Feature(feature, &read);
  // A width below 0 is unknown: curricula bound only to pool them read no features.
  if (id >= 0 && read >= 0 && read != width) {
    Fail(
        "feature '" + std::string{feature} + "' is " + std::to_string(read) + " wide, not " +
        std::to_string(width));
    return -1;
  }
  return id;
}

void TermBind::State(int width) {
  if (width < 0 || _stateWidth > 0) {
    Fail("a term declares its state once, of a width not below 0");
    return;
  }
  _stateWidth = width;
}

void Term::Reset(mochi::Span<float> state) const {
  std::fill(state.begin(), state.end(), 0.0f);
}

namespace {

/* Binds `spec` from `kinds`; null with `error` set, naming the term, on any failure. */
template <typename Kind>
auto BindOne(
    KindList<Kind> const& kinds,
    TermSpec const& spec,
    TermBind::Resolve resolve,
    double controlDt,
    int& stateWidth,
    std::string& error) -> decltype(std::declval<Kind>().make(std::declval<TermBind&>())) {
  Kind const* const kind = kinds.Find(spec.kind);
  if (kind == nullptr) {
    error =
        "term " + spec.name + ": unknown kind '" + spec.kind + "' (known: " + kinds.Names() + ")";
    return nullptr;
  }
  TermBind bind{spec.params, std::move(resolve), controlDt};
  auto term = kind->make(bind);
  std::string const unread = bind.UnreadParam();
  if (bind.Failed() || term == nullptr || !unread.empty()) {
    std::string const detail = bind.Failed() ? bind.Error()
        : term == nullptr                    ? std::string{"cannot be made"}
                                             : "takes no params ('" + unread + "' given)";
    error = "term " + spec.name + " (" + spec.kind + "): " + detail;
    return nullptr;
  }
  stateWidth = bind.StateWidth();
  return term;
}

} // namespace

std::unique_ptr<Terms> Terms::Bind(
    std::span<TermSpec const> rewards,
    std::span<TermSpec const> metrics,
    std::span<TermSpec const> curricula,
    LabKinds const& kinds,
    ReaderOf readerOf,
    double controlDt,
    std::string& error) {
  auto terms = std::make_unique<Terms>();
  Terms& t = *terms;
  t._dt = controlDt;
  // Features "<term>.state" of terms bound before: (feature, term) pairs, read live, so a metric
  // reads the state the step's rewards left, as mjlab computes metrics after rewards.
  std::vector<std::pair<int, std::size_t>> states;
  TermBind::Resolve const resolve = [&t, &readerOf, &states](
                                        std::string_view name, int& width, std::string& failure) {
    auto const known = std::find(t._featureNames.begin(), t._featureNames.end(), name);
    if (known != t._featureNames.end()) {
      int const id = static_cast<int>(known - t._featureNames.begin());
      width = static_cast<int>(t._featureValues[id].size());
      return id;
    }
    auto const term = name.ends_with(kTermStateSuffix)
        ? std::find(
              t._names.begin(),
              t._names.end(),
              name.substr(0, name.size() - kTermStateSuffix.size()))
        : t._names.end();
    if (term != t._names.end()) {
      std::size_t const slice = static_cast<std::size_t>(term - t._names.begin());
      width = t._slices[slice].second;
      t._featureNames.emplace_back(name);
      t._featureValues.emplace_back(width);
      t._readers.emplace_back();
      states.emplace_back(static_cast<int>(t._readers.size()) - 1, slice);
      return static_cast<int>(t._readers.size()) - 1;
    }
    FeatureReader reader = readerOf(name, failure);
    if (!reader) {
      return -1;
    }
    width = reader.width;
    t._featureNames.emplace_back(name);
    t._featureValues.emplace_back(reader.width);
    t._readers.push_back(std::move(reader));
    return static_cast<int>(t._readers.size()) - 1;
  };
  int offset = 0;
  auto const slice = [&t, &offset](int width) {
    t._slices.emplace_back(offset, width);
    offset += width;
  };
  for (TermSpec const& spec : rewards) {
    int width = 0;
    std::unique_ptr<Term> term = BindOne(kinds.Terms(), spec, resolve, controlDt, width, error);
    if (!term) {
      return nullptr;
    }
    int weightFeature = -1;
    if (!spec.weightGlobal.empty()) {
      int weightWidth = 0;
      std::string failure;
      weightFeature = resolve(std::string{kGlobalPrefix} + spec.weightGlobal, weightWidth, failure);
      if (weightFeature < 0 || weightWidth != 1) {
        error = "term " + spec.name + ": no weight global '" + spec.weightGlobal + "'" +
            (failure.empty() ? "" : " (" + failure + ")");
        return nullptr;
      }
    }
    t._rewardTerms.push_back(std::move(term));
    t._weights.push_back(spec.weight);
    t._weightFeatures.push_back(weightFeature);
    t._names.push_back(spec.name);
    slice(width);
  }
  for (TermSpec const& spec : metrics) {
    int width = 0;
    std::unique_ptr<Term> term = BindOne(kinds.Terms(), spec, resolve, controlDt, width, error);
    if (!term) {
      return nullptr;
    }
    t._metricTerms.push_back(std::move(term));
    t._names.push_back(spec.name);
    slice(width);
  }
  for (TermSpec const& spec : curricula) {
    int width = 0;
    std::unique_ptr<Curriculum> curriculum =
        BindOne(kinds.Curricula(), spec, resolve, controlDt, width, error);
    if (!curriculum) {
      return nullptr;
    }
    t._curricula.push_back(std::move(curriculum));
    t._names.push_back(spec.name);
    slice(width);
  }
  t._state.assign(offset, 0.0f);
  for (std::vector<float> const& values : t._featureValues) {
    t._featureSpans.emplace_back(values.data(), values.size());
  }
  for (auto const [id, index] : states) {
    auto const [start, width] = t._slices[index];
    t._featureSpans[id] = {t._state.data() + start, static_cast<std::size_t>(width)};
  }
  t._rewards.assign(t._rewardTerms.size(), 0.0f);
  t._metrics.assign(t._metricTerms.size(), 0.0f);
  t._contributions.assign(t._curricula.size(), 0.0f);
  t.Reset();
  return terms;
}

void Terms::Reset() {
  std::size_t s = 0;
  for (auto const* table : {&_rewardTerms, &_metricTerms}) {
    for (std::unique_ptr<Term> const& term : *table) {
      auto const [offset, width] = _slices[s++];
      term->Reset({_state.data() + offset, static_cast<std::size_t>(width)});
    }
  }
  for (; s < _slices.size(); ++s) {
    auto const [offset, width] = _slices[s];
    std::fill_n(_state.begin() + offset, width, 0.0f);
  }
  std::fill(_rewards.begin(), _rewards.end(), 0.0f);
  std::fill(_metrics.begin(), _metrics.end(), 0.0f);
  std::fill(_contributions.begin(), _contributions.end(), 0.0f);
}

void Terms::Sample() {
  for (std::size_t f = 0; f < _readers.size(); ++f) {
    if (_readers[f]) {
      _readers[f].read({_featureValues[f].data(), _featureValues[f].size()});
    }
  }
}

TermView Terms::View(int steps, TaskOutcome outcome) const {
  return TermView{{_featureSpans.data(), _featureSpans.size()}, steps, outcome};
}

void Terms::Evaluate(int steps, TaskOutcome outcome) {
  Sample();
  TermView const view = View(steps, outcome);
  std::size_t s = 0;
  for (std::size_t k = 0; k < _rewardTerms.size(); ++k, ++s) {
    double const weight =
        _weightFeatures[k] >= 0 ? _featureSpans[_weightFeatures[k]][0] : _weights[k];
    auto const [offset, width] = _slices[s];
    if (weight == 0.0) {
      // A stateful term still steps its state.
      if (width > 0) {
        (void)_rewardTerms[k]->Value(
            view, {_state.data() + offset, static_cast<std::size_t>(width)});
      }
      _rewards[k] = 0.0f;
      continue;
    }
    double const reward = weight *
        _rewardTerms[k]->Value(view, {_state.data() + offset, static_cast<std::size_t>(width)}) *
        _dt;
    _rewards[k] = std::isfinite(reward) ? static_cast<float>(reward) : 0.0f;
  }
  for (std::size_t m = 0; m < _metricTerms.size(); ++m, ++s) {
    auto const [offset, width] = _slices[s];
    _metrics[m] = static_cast<float>(
        _metricTerms[m]->Value(view, {_state.data() + offset, static_cast<std::size_t>(width)}));
  }
}

void Terms::End(int steps, TaskOutcome outcome) {
  TermView const view = View(steps, outcome);
  std::size_t s = _rewardTerms.size() + _metricTerms.size();
  for (std::size_t c = 0; c < _curricula.size(); ++c, ++s) {
    auto const [offset, width] = _slices[s];
    _contributions[c] = static_cast<float>(_curricula[c]->Contribution(
        view, {_state.data() + offset, static_cast<std::size_t>(width)}));
  }
}

mochi::Span<float> Terms::State(std::string_view name) {
  auto const found = std::find(_names.begin(), _names.end(), name);
  if (found == _names.end()) {
    return {};
  }
  auto const [offset, width] = _slices[found - _names.begin()];
  return {_state.data() + offset, static_cast<std::size_t>(width)};
}

bool Terms::Has(std::string_view name) const {
  return std::find(_names.begin(), _names.end(), name) != _names.end();
}

mochi::Span<float> Terms::FeatureValues(int id) {
  return {_featureValues[id].data(), _featureValues[id].size()};
}

bool PoolCurricula(
    std::span<TermSpec const> curricula,
    LabKinds const& kinds,
    std::span<double> values,
    std::span<double const> stepSums,
    WindowProgress const& progress,
    std::string& error) {
  std::size_t const count = curricula.size();
  if (values.size() != count || (count > 0 && stepSums.size() % count != 0)) {
    error = "one value per curriculum and one step sum per curriculum and step";
    return false;
  }
  std::size_t const steps = count > 0 ? stepSums.size() / count : 0;
  // Pool reads no features: any name binds.
  TermBind::Resolve const any = [](std::string_view, int& width, std::string&) {
    width = -1;
    return 0;
  };
  std::vector<double> column(steps);
  for (std::size_t c = 0; c < count; ++c) {
    int width = 0;
    std::unique_ptr<Curriculum> curriculum =
        BindOne(kinds.Curricula(), curricula[c], any, 0.0, width, error);
    if (!curriculum) {
      return false;
    }
    for (std::size_t t = 0; t < steps; ++t) {
      column[t] = stepSums[t * count + c];
    }
    values[c] = curriculum->Pool(values[c], {column.data(), column.size()}, progress);
  }
  return true;
}

std::unique_ptr<TermHarness> TermHarness::Create(
    TermSpec const& spec,
    bool curriculum,
    LabKinds const& kinds,
    std::vector<std::pair<std::string, int>> const& features,
    double controlDt,
    std::string& error) {
  auto harness = std::make_unique<TermHarness>();
  TermHarness& h = *harness;
  for (auto const& [name, width] : features) {
    h._values.emplace_back(width);
  }
  TermBind::Resolve const resolve = [&features](
                                        std::string_view name, int& width, std::string& failure) {
    for (std::size_t f = 0; f < features.size(); ++f) {
      if (features[f].first == name) {
        width = features[f].second;
        return static_cast<int>(f);
      }
    }
    failure = "the harness has no feature '" + std::string{name} + "'";
    return -1;
  };
  int width = 0;
  if (curriculum) {
    h._curriculum = BindOne(kinds.Curricula(), spec, resolve, controlDt, width, error);
  } else {
    h._term = BindOne(kinds.Terms(), spec, resolve, controlDt, width, error);
  }
  if (!h._curriculum && !h._term) {
    return nullptr;
  }
  for (std::vector<float> const& values : h._values) {
    h._spans.emplace_back(values.data(), values.size());
  }
  h._state.assign(width, 0.0f);
  h.Reset();
  return harness;
}

double TermHarness::Evaluate(
    std::vector<std::vector<float>> const& features,
    int steps,
    TaskOutcome outcome) {
  for (std::size_t f = 0; f < features.size() && f < _values.size(); ++f) {
    std::copy_n(
        features[f].begin(), std::min(features[f].size(), _values[f].size()), _values[f].begin());
  }
  TermView const view{{_spans.data(), _spans.size()}, steps, outcome};
  mochi::Span<float> const state{_state.data(), _state.size()};
  return _term ? _term->Value(view, state) : _curriculum->Contribution(view, state);
}

void TermHarness::SetState(std::vector<float> const& state) {
  std::copy_n(state.begin(), std::min(state.size(), _state.size()), _state.begin());
}

void TermHarness::Reset() {
  if (_term) {
    _term->Reset({_state.data(), _state.size()});
  } else {
    std::fill(_state.begin(), _state.end(), 0.0f);
  }
}

} // namespace superdex::lab
