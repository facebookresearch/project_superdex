/*
 * Portions Copyright (c) Meta Platforms, Inc. and affiliates.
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

// The feature_l1 reduction was adapted from joint_vel_l1 in
// src/mjlab_hand/tasks_common/mdp.py (https://github.com/ruoyiqiao/mjlab_hand,
// commit 28427c4), licensed under the Apache License, Version 2.0.
// mjlab_hand's NOTICE: "mjlab_hand, Copyright 2026 Ruoyi Qiao".
// Modified by Meta Platforms, Inc. and affiliates.

#include "feature_terms.h"

#include <superdex_lab/lab_kinds.h>
#include <superdex_lab/names.h>
#include <superdex_lab/term.h>

#include <superdex_robotics/domain_randomization/random.h>

#include <cmath>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace superdex::lab {
namespace {

enum class Reduction { Norm, Sum, Mean };
enum class Kernel { Tanh, Gaussian, Exponential };

struct FeatureSliceParams {
  std::string feature;
  int first = 0;
  std::optional<int> count;

  MOCHI_STRUCT_BEGIN(superdex::lab::FeatureSliceParams)
  MOCHI_FIELD(feature)
  MOCHI_FIELD(first)
  MOCHI_FIELD(count)
  MOCHI_STRUCT_END()
};

struct FeatureKernelParams {
  std::string feature;
  double sigma = 0.0;
  std::string reduce;
  int first = 0;
  std::optional<int> count;

  MOCHI_STRUCT_BEGIN(superdex::lab::FeatureKernelParams)
  MOCHI_FIELD(feature)
  MOCHI_FIELD_NAME(sigma, "std")
  MOCHI_FIELD(reduce)
  MOCHI_FIELD(first)
  MOCHI_FIELD(count)
  MOCHI_STRUCT_END()
};

struct WeightedSumParams {
  std::vector<std::string> features;
  std::vector<double> weights{1.0};
  std::string reduce;

  MOCHI_STRUCT_BEGIN(superdex::lab::WeightedSumParams)
  MOCHI_FIELD(features)
  MOCHI_FIELD(weights)
  MOCHI_FIELD(reduce)
  MOCHI_STRUCT_END()
};

std::optional<Reduction> ParseReduction(TermBind& bind, std::string const& name) {
  if (name == "norm") {
    return Reduction::Norm;
  }
  if (name == "sum") {
    return Reduction::Sum;
  }
  if (name == "mean") {
    return Reduction::Mean;
  }
  bind.Fail("reduce must be norm, sum or mean");
  return std::nullopt;
}

bool BindSlice(
    TermBind& bind,
    std::string const& name,
    int first,
    std::optional<int> requestedCount,
    int& feature,
    int& count) {
  if (name.empty()) {
    bind.Fail("needs a feature");
    return false;
  }
  int width = 0;
  feature = bind.Feature(name, &width);
  if (bind.Failed()) {
    return false;
  }
  if (first < 0 || first >= width) {
    bind.Fail("first and count must pick values within the feature");
    return false;
  }
  count = requestedCount.value_or(width - first);
  if (count < 1 || count > width - first) {
    bind.Fail("first and count must pick values within the feature");
    return false;
  }
  return true;
}

double Reduced(mochi::Span<float const> values, Reduction reduction) {
  if (values.empty()) {
    return std::numeric_limits<double>::quiet_NaN();
  }
  double total = 0.0;
  for (float const value : values) {
    if (!std::isfinite(value)) {
      return std::numeric_limits<double>::quiet_NaN();
    }
    total += reduction == Reduction::Norm ? static_cast<double>(value) * value : value;
  }
  switch (reduction) {
    case Reduction::Norm:
      return std::sqrt(total);
    case Reduction::Sum:
      return total;
    case Reduction::Mean:
      return total / static_cast<double>(values.size());
  }
  return std::numeric_limits<double>::quiet_NaN();
}

class FeatureSlice final : public Term {
 public:
  static std::unique_ptr<Term> L1(TermBind& bind) {
    return Make(bind, false);
  }
  static std::unique_ptr<Term> SquaredNorm(TermBind& bind) {
    return Make(bind, true);
  }

  double Value(TermView const& view, mochi::Span<float> /*state*/) const override {
    double total = 0.0;
    for (float const value : view.Feature(_feature).subspan(_first, _count)) {
      total += _square ? static_cast<double>(value) * value : std::abs(static_cast<double>(value));
    }
    return total;
  }

 private:
  static std::unique_ptr<Term> Make(TermBind& bind, bool square) {
    auto const params = bind.Params<FeatureSliceParams>();
    if (bind.Failed()) {
      return nullptr;
    }
    auto term = std::make_unique<FeatureSlice>();
    if (!BindSlice(
            bind, params.feature, params.first, params.count, term->_feature, term->_count)) {
      return nullptr;
    }
    term->_first = params.first;
    term->_square = square;
    return term;
  }

  int _feature = -1;
  int _first = 0;
  int _count = 0;
  bool _square = false;
};

class FeatureKernel final : public Term {
 public:
  static std::unique_ptr<Term> Tanh(TermBind& bind) {
    return Make(bind, Kernel::Tanh);
  }
  static std::unique_ptr<Term> Gaussian(TermBind& bind) {
    return Make(bind, Kernel::Gaussian);
  }
  static std::unique_ptr<Term> Exponential(TermBind& bind) {
    return Make(bind, Kernel::Exponential);
  }

  double Value(TermView const& view, mochi::Span<float> /*state*/) const override {
    double const value = Reduced(view.Feature(_feature).subspan(_first, _count), _reduce) / _sigma;
    switch (_kernel) {
      case Kernel::Tanh:
        return 1.0 - std::tanh(value);
      case Kernel::Gaussian:
        return std::exp(-value * value);
      case Kernel::Exponential:
        return std::exp(-value);
    }
    return std::numeric_limits<double>::quiet_NaN();
  }

 private:
  static std::unique_ptr<Term> Make(TermBind& bind, Kernel kernel) {
    auto const params = bind.Params<FeatureKernelParams>({"std", "reduce"});
    if (bind.Failed()) {
      return nullptr;
    }
    if (!std::isfinite(params.sigma) || params.sigma <= 0.0) {
      bind.Fail("std must be finite and positive");
      return nullptr;
    }
    auto const reduce = ParseReduction(bind, params.reduce);
    if (!reduce) {
      return nullptr;
    }
    if (kernel != Kernel::Gaussian && *reduce != Reduction::Norm) {
      bind.Fail("reduce must be norm for feature_tanh and feature_exp");
      return nullptr;
    }
    auto term = std::make_unique<FeatureKernel>();
    if (!BindSlice(
            bind, params.feature, params.first, params.count, term->_feature, term->_count)) {
      return nullptr;
    }
    term->_first = params.first;
    term->_sigma = params.sigma;
    term->_reduce = *reduce;
    term->_kernel = kernel;
    return term;
  }

  int _feature = -1;
  int _first = 0;
  int _count = 0;
  double _sigma = 1.0;
  Reduction _reduce = Reduction::Norm;
  Kernel _kernel = Kernel::Tanh;
};

class WeightedSum final : public Term {
 public:
  static std::unique_ptr<Term> Make(TermBind& bind) {
    auto const params = bind.Params<WeightedSumParams>({"reduce"});
    if (bind.Failed()) {
      return nullptr;
    }
    if (params.features.empty() ||
        (params.weights.size() != 1 && params.weights.size() != params.features.size())) {
      bind.Fail("needs features and one weight or one per feature");
      return nullptr;
    }
    for (double const weight : params.weights) {
      if (!std::isfinite(weight)) {
        bind.Fail("weights must be finite");
        return nullptr;
      }
    }
    auto const reduce = ParseReduction(bind, params.reduce);
    if (!reduce) {
      return nullptr;
    }
    auto term = std::make_unique<WeightedSum>();
    term->_reduce = *reduce;
    for (std::size_t i = 0; i < params.features.size(); ++i) {
      int width = 0;
      int const feature = bind.Feature(params.features[i], &width);
      if (bind.Failed()) {
        return nullptr;
      }
      if (width < 1) {
        bind.Fail("features must be non-empty");
        return nullptr;
      }
      term->_inputs.push_back({feature, params.weights[params.weights.size() == 1 ? 0 : i]});
    }
    return term;
  }

  double Value(TermView const& view, mochi::Span<float> /*state*/) const override {
    double total = 0.0;
    for (auto const& input : _inputs) {
      total += input.weight * Reduced(view.Feature(input.feature), _reduce);
    }
    return total;
  }

 private:
  struct Input {
    int feature;
    double weight;
  };
  std::vector<Input> _inputs;
  Reduction _reduce = Reduction::Sum;
};

} // namespace

void RegisterFeatureL1(LabKinds& kinds) {
  if (kinds.Terms().Find("feature_l1") == nullptr) {
    kinds.Register(TermKind{"feature_l1", &FeatureSlice::L1});
  }
}

void RegisterSquaredNorm(LabKinds& kinds) {
  if (kinds.Terms().Find("squared_norm") == nullptr) {
    kinds.Register(TermKind{"squared_norm", &FeatureSlice::SquaredNorm});
  }
}

void RegisterFeatureTerms(LabKinds& kinds) {
  RegisterFeatureL1(kinds);
  RegisterSquaredNorm(kinds);
  kinds.Register(TermKind{"feature_tanh", &FeatureKernel::Tanh});
  kinds.Register(TermKind{"feature_gaussian", &FeatureKernel::Gaussian});
  kinds.Register(TermKind{"feature_exp", &FeatureKernel::Exponential});
  kinds.Register(TermKind{"weighted_sum", &WeightedSum::Make});
}

} // namespace superdex::lab
