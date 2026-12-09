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

#include <superdex_lab/lab_kinds.h>

#include "feature_terms.h"

#include <mochi_core/utils/log.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace superdex::lab {

namespace {

// The core's kinds.
constexpr std::string_view kTaskSuccess = "task_success";
constexpr std::string_view kFeature = "feature";
constexpr std::string_view kFeatureMax = "feature_max";
constexpr std::string_view kFeatureAbsMax = "feature_abs_max";
constexpr std::string_view kFeatureRms = "feature_rms";
constexpr std::string_view kFeatureAnyAbove = "feature_any_above";
constexpr std::string_view kActuatorLimits = "actuator_limits";
constexpr std::string_view kFeatureGated = "feature_gated";

/* The `feature` term's params. */
struct FeatureTermParams {
  std::string feature;

  MOCHI_STRUCT_BEGIN(superdex::lab::FeatureTermParams)
  MOCHI_FIELD(feature)
  MOCHI_STRUCT_END()
};

/* The `feature_any_above` term's params: one threshold for all the feature's values, or one per
   value. */
struct FeatureAnyAboveParams {
  std::string feature;
  std::optional<double> threshold;
  std::vector<double> thresholds;

  MOCHI_STRUCT_BEGIN(superdex::lab::FeatureAnyAboveParams)
  MOCHI_FIELD(feature)
  MOCHI_FIELD(threshold)
  MOCHI_FIELD(thresholds)
  MOCHI_STRUCT_END()
};

/* One kind of the `actuator_limits` term's params: its band (position) or ratio (velocity,
   effort), kernel and weight, each unset for its default. */
struct ActuatorLimitKindParams {
  std::optional<double> band;
  std::optional<double> ratio;
  std::string kernel;
  std::optional<double> weight;

  MOCHI_STRUCT_BEGIN(superdex::lab::ActuatorLimitKindParams)
  MOCHI_FIELD(band)
  MOCHI_FIELD(ratio)
  MOCHI_FIELD(kernel)
  MOCHI_FIELD(weight)
  MOCHI_STRUCT_END()
};

/* The `actuator_limits` term's params. */
struct ActuatorLimitsParams {
  std::string actuator;
  ActuatorLimitKindParams position;
  ActuatorLimitKindParams velocity;
  ActuatorLimitKindParams effort;

  MOCHI_STRUCT_BEGIN(superdex::lab::ActuatorLimitsParams)
  MOCHI_FIELD(actuator)
  MOCHI_FIELD(position)
  MOCHI_FIELD(velocity)
  MOCHI_FIELD(effort)
  MOCHI_STRUCT_END()
};

/* The `feature_gated` term's params (see RegisterCoreKinds). */
struct FeatureGatedParams {
  std::string feature;
  std::vector<std::string> require;
  std::string armedBy;
  double armedAbove = 0.0;
  std::string clearedBy;

  MOCHI_STRUCT_BEGIN(superdex::lab::FeatureGatedParams)
  MOCHI_FIELD(feature)
  MOCHI_FIELD(require)
  MOCHI_FIELD(armedBy)
  MOCHI_FIELD(armedAbove)
  MOCHI_FIELD(clearedBy)
  MOCHI_STRUCT_END()
};

/* The feature a term reads by its params, or -1 after failing. */
int NamedFeature(TermBind& bind) {
  auto const p = bind.Params<FeatureTermParams>();
  if (!bind.Failed() && p.feature.empty()) {
    bind.Fail("needs a feature");
  }
  return bind.Failed() ? -1 : bind.Feature(p.feature);
}

class TaskSuccess final : public Term {
 public:
  static std::unique_ptr<Term> Make(TermBind& /*bind*/) {
    return std::make_unique<TaskSuccess>();
  }
  [[nodiscard]] double Value(TermView const& view, mochi::Span<float> /*state*/) const override {
    return view.Outcome() == TaskOutcome::Success ? 1.0 : 0.0;
  }
};

class FeatureTerm final : public Term {
 public:
  static std::unique_ptr<Term> Make(TermBind& bind) {
    auto const p = bind.Params<FeatureTermParams>();
    if (!bind.Failed() && p.feature.empty()) {
      bind.Fail("needs a feature");
    }
    if (bind.Failed()) {
      return nullptr;
    }
    auto term = std::make_unique<FeatureTerm>();
    term->_feature = bind.Feature(p.feature, 1);
    return term;
  }
  [[nodiscard]] double Value(TermView const& view, mochi::Span<float> /*state*/) const override {
    return view.Feature(_feature)[0];
  }

 private:
  int _feature = -1;
};

class FeatureMax final : public Term {
 public:
  static std::unique_ptr<Term> Make(TermBind& bind) {
    auto const p = bind.Params<FeatureTermParams>();
    if (!bind.Failed() && p.feature.empty()) {
      bind.Fail("needs a feature");
    }
    if (bind.Failed()) {
      return nullptr;
    }
    auto term = std::make_unique<FeatureMax>();
    term->_feature = bind.Feature(p.feature);
    return term;
  }
  double Value(TermView const& view, mochi::Span<float> /*state*/) const override {
    mochi::Span<float const> const values = view.Feature(_feature);
    return values.empty() ? 0.0 : *std::max_element(values.begin(), values.end());
  }

 private:
  int _feature = -1;
};

class FeatureAbsMax final : public Term {
 public:
  static std::unique_ptr<Term> Make(TermBind& bind) {
    int const feature = NamedFeature(bind);
    if (bind.Failed()) {
      return nullptr;
    }
    auto term = std::make_unique<FeatureAbsMax>();
    term->_feature = feature;
    return term;
  }
  double Value(TermView const& view, mochi::Span<float> /*state*/) const override {
    double max = 0.0;
    for (float const value : view.Feature(_feature)) {
      max = std::max(max, std::abs(static_cast<double>(value)));
    }
    return max;
  }

 private:
  int _feature = -1;
};

class FeatureRms final : public Term {
 public:
  static std::unique_ptr<Term> Make(TermBind& bind) {
    int const feature = NamedFeature(bind);
    if (bind.Failed()) {
      return nullptr;
    }
    auto term = std::make_unique<FeatureRms>();
    term->_feature = feature;
    return term;
  }
  double Value(TermView const& view, mochi::Span<float> /*state*/) const override {
    mochi::Span<float const> const values = view.Feature(_feature);
    double sum = 0.0;
    for (float const value : values) {
      sum += static_cast<double>(value) * value;
    }
    return values.empty() ? 0.0 : std::sqrt(sum / static_cast<double>(values.size()));
  }

 private:
  int _feature = -1;
};

class FeatureAnyAbove final : public Term {
 public:
  static std::unique_ptr<Term> Make(TermBind& bind) {
    auto const p = bind.Params<FeatureAnyAboveParams>();
    if (bind.Failed()) {
      return nullptr;
    }
    int width = 0;
    int const feature = p.feature.empty() ? -1 : bind.Feature(p.feature, &width);
    std::vector<double> thresholds = p.thresholds;
    if (p.threshold && thresholds.empty()) {
      thresholds.assign(std::max(width, 1), *p.threshold);
    }
    if (feature < 0 || (p.threshold && !p.thresholds.empty()) ||
        static_cast<int>(thresholds.size()) != std::max(width, 1)) {
      bind.Fail("needs a feature and either a threshold or thresholds, one per feature value");
      return nullptr;
    }
    auto term = std::make_unique<FeatureAnyAbove>();
    term->_feature = feature;
    term->_thresholds = std::move(thresholds);
    return term;
  }
  double Value(TermView const& view, mochi::Span<float> /*state*/) const override {
    mochi::Span<float const> const values = view.Feature(_feature);
    for (std::size_t i = 0; i < values.size() && i < _thresholds.size(); ++i) {
      if (std::abs(static_cast<double>(values[i])) >= _thresholds[i]) {
        return 1.0;
      }
    }
    return 0.0;
  }

 private:
  int _feature = -1;
  std::vector<double> _thresholds;
};

/* The limits reward on an actuator's constraint margins (RobotControllers::Margins): per kind, the
   kernel of how far each joint's worst value went into its band, summed over the joints. */
class ActuatorLimits final : public Term {
 public:
  static std::unique_ptr<Term> Make(TermBind& bind) {
    auto const p = bind.Params<ActuatorLimitsParams>();
    if (bind.Failed()) {
      return nullptr;
    }
    if (p.actuator.empty()) {
      bind.Fail("needs \"actuator\"");
      return nullptr;
    }
    auto term = std::make_unique<ActuatorLimits>();
    int width = 0;
    term->_margins = bind.Feature(p.actuator + ".constraint_margins", &width);
    if (term->_margins < 0) {
      return nullptr;
    }
    if (width % 3 != 0) {
      bind.Fail(
          p.actuator + ".constraint_margins needs 3 values per joint, not " +
          std::to_string(width));
      return nullptr;
    }
    term->_joints = width / 3;
    ActuatorLimitKindParams const* const given[] = {&p.position, &p.velocity, &p.effort};
    for (std::size_t k = 0; k < term->_kinds.size(); ++k) {
      Kind& kind = term->_kinds[k];
      ActuatorLimitKindParams const& params = *given[k];
      std::string const where = std::string{kind.name} + ": ";
      std::optional<double> const offset = k == 0 ? params.band : params.ratio;
      if ((k == 0 ? params.ratio : params.band).has_value() || (offset && *offset < 0.0)) {
        bind.Fail(
            where + "takes \"" + std::string{k == 0 ? "band" : "ratio"} +
            "\" (a number >= 0), \"kernel\" (linear or square) and \"weight\"");
        return nullptr;
      }
      kind.offset = offset.value_or(kind.offset);
      kind.weight = params.weight.value_or(kind.weight);
      if (params.kernel == "linear") {
        kind.kernel = Kernel::Linear;
      } else if (params.kernel == "square") {
        kind.kernel = Kernel::Square;
      } else if (!params.kernel.empty()) {
        bind.Fail(where + "\"kernel\" is linear or square");
        return nullptr;
      }
    }
    return term;
  }

  double Value(TermView const& view, mochi::Span<float> /*state*/) const override {
    mochi::Span<float const> const margins = view.Feature(_margins);
    double total = 0.0;
    for (std::size_t k = 0; k < _kinds.size(); ++k) {
      Kind const& kind = _kinds[k];
      double sum = 0.0;
      for (int j = 0; j < _joints && kind.weight != 0.0; ++j) {
        // Positions are distances past the bound, the band reaching inside it; the others are
        // fractions of their limit, the band starting at the ratio.
        double const raw = margins[k * static_cast<std::size_t>(_joints) + j];
        double const v = k == 0 ? raw + kind.offset : raw - kind.offset;
        if (v > 0.0) {
          sum += kind.kernel == Kernel::Linear ? v : v * v;
        }
      }
      total += kind.weight * sum;
    }
    return total;
  }

 private:
  enum class Kernel { Linear, Square };
  struct Kind {
    std::string_view name;
    double offset = 0.0;
    Kernel kernel = Kernel::Linear;
    double weight = 1.0;
  };

  int _margins = -1;
  int _joints = 0;
  // The design's first values to try: position band 0.1 rad, linear; velocity and effort from 0.9
  // of their limits, square.
  std::array<Kind, 3> _kinds{{
      {.name = "position", .offset = 0.1, .kernel = Kernel::Linear},
      {.name = "velocity", .offset = 0.9, .kernel = Kernel::Square},
      {.name = "effort", .offset = 0.9, .kernel = Kernel::Square},
  }};
};

class FeatureGated final : public Term {
 public:
  static std::unique_ptr<Term> Make(TermBind& bind) {
    auto const p = bind.Params<FeatureGatedParams>();
    if (bind.Failed()) {
      return nullptr;
    }
    if (p.feature.empty() || p.require.empty() || p.armedBy.empty() != p.clearedBy.empty() ||
        (p.armedBy.empty() && p.armedAbove != 0.0) ||
        (!p.armedBy.empty() && !(p.armedAbove > 0.0))) {
      bind.Fail(
          "needs a feature, require, and armedBy with clearedBy and an armedAbove above 0, or "
          "neither");
      return nullptr;
    }
    auto term = std::make_unique<FeatureGated>();
    term->_feature = bind.Feature(p.feature, 1);
    term->_require.reserve(p.require.size());
    for (std::string const& gate : p.require) {
      term->_require.push_back(bind.Feature(gate));
    }
    if (!p.armedBy.empty()) {
      term->_armedBy = bind.Feature(p.armedBy);
      term->_armedAbove = p.armedAbove;
      term->_clearedBy = bind.Feature(p.clearedBy, 1);
      bind.State(1);
    }
    if (bind.Failed()) {
      return nullptr;
    }
    return term;
  }
  double Value(TermView const& view, mochi::Span<float> state) const override {
    bool open = true;
    for (int const gate : _require) {
      for (float const value : view.Feature(gate)) {
        open = open && value >= 0.5f;
      }
    }
    if (_armedBy < 0) {
      return open ? view.Feature(_feature)[0] : 0.0;
    }
    bool armed = false;
    for (float const value : view.Feature(_armedBy)) {
      armed = armed || std::abs(static_cast<double>(value)) >= _armedAbove;
    }
    if (armed && !open) {
      state[0] = 1.0f;
    }
    double const value = open && state[0] == 0.0f ? view.Feature(_feature)[0] : 0.0;
    if (view.Feature(_clearedBy)[0] >= 0.5f) {
      state[0] = 0.0f;
    }
    return value;
  }

 private:
  int _feature = -1;
  std::vector<int> _require;
  int _armedBy = -1;
  double _armedAbove = 0.0;
  int _clearedBy = -1;
};

} // namespace

template <typename Kind>
void KindList<Kind>::Register(Kind const& kind) {
  if (Find(kind.name) != nullptr) {
    MOCHI_LOG_WARNING("LabKinds: '%s' is registered already", std::string{kind.name}.c_str());
    return;
  }
  _kinds.push_back(kind);
}

template <typename Kind>
Kind const* KindList<Kind>::Find(std::string_view name) const {
  for (Kind const& kind : _kinds) {
    if (kind.name == name) {
      return &kind;
    }
  }
  return nullptr;
}

template <typename Kind>
std::string KindList<Kind>::Names() const {
  std::string names;
  for (Kind const& kind : _kinds) {
    names += (names.empty() ? "" : ", ") + std::string{kind.name};
  }
  return names;
}

void LabKinds::Register(ControllerRegistrar registrar) {
  if (std::find(_controllerRegistrars.begin(), _controllerRegistrars.end(), registrar) ==
      _controllerRegistrars.end()) {
    _controllerRegistrars.push_back(registrar);
  }
}

template class KindList<ComponentKind>;
template class KindList<TermKind>;
template class KindList<CurriculumKind>;
template class KindList<ScriptedPolicyKind>;

void RegisterCoreKinds(LabKinds& kinds) {
  kinds.Register(TermKind{.name = kTaskSuccess, .make = &TaskSuccess::Make});
  kinds.Register(TermKind{.name = kFeature, .make = &FeatureTerm::Make});
  kinds.Register(TermKind{kFeatureMax, &FeatureMax::Make});
  kinds.Register(TermKind{kFeatureAbsMax, &FeatureAbsMax::Make});
  kinds.Register(TermKind{kFeatureRms, &FeatureRms::Make});
  kinds.Register(TermKind{kFeatureAnyAbove, &FeatureAnyAbove::Make});
  kinds.Register(TermKind{kActuatorLimits, &ActuatorLimits::Make});
  kinds.Register(TermKind{kFeatureGated, &FeatureGated::Make});
  RegisterFeatureTerms(kinds);
}

} // namespace superdex::lab
