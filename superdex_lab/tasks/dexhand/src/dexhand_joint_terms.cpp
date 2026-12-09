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

#include "dexhand_joint_terms.h"

#include <superdex_lab/lab_kinds.h>
#include <superdex_lab/names.h>
#include <superdex_lab/term.h>

#include <algorithm>
#include <cmath>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace superdex::lab {
namespace dexhand {
namespace {

struct JointPosHingePenaltyParams {
  std::string joints;
  std::vector<int> indices;
  std::optional<double> below;

  MOCHI_STRUCT_BEGIN(superdex::lab::dexhand::JointPosHingePenaltyParams)
  MOCHI_FIELD(joints)
  MOCHI_FIELD(indices)
  MOCHI_FIELD(below)
  MOCHI_STRUCT_END()
};

} // namespace
} // namespace dexhand

namespace {

constexpr std::string_view kJointPosHingePenalty = "joint_pos_hinge_penalty";

class JointPosHingePenalty final : public Term {
 public:
  static std::unique_ptr<Term> Make(TermBind& bind) {
    auto const p = bind.Params<dexhand::JointPosHingePenaltyParams>();
    if (!bind.Failed() && (p.joints.empty() || !p.below || !std::isfinite(*p.below))) {
      bind.Fail("needs joints and a finite below");
    }
    if (bind.Failed()) {
      return nullptr;
    }
    int width = 0;
    int const positions = bind.Feature(names::FeatureOf(p.joints, names::kJoints), &width);
    if (bind.Failed()) {
      return nullptr;
    }
    for (int const i : p.indices) {
      if (i < 0 || i >= width) {
        bind.Fail(
            "index " + std::to_string(i) + " is outside the group's " + std::to_string(width) +
            " joints");
        return nullptr;
      }
    }
    auto term = std::make_unique<JointPosHingePenalty>();
    term->_positions = positions;
    term->_below = *p.below;
    term->_indices = p.indices;
    if (term->_indices.empty()) {
      for (int i = 0; i < width; ++i) {
        term->_indices.push_back(i);
      }
    }
    return term;
  }

  [[nodiscard]] double Value(TermView const& view, mochi::Span<float> /*state*/) const override {
    mochi::Span<float const> const q = view.Feature(_positions);
    double sum = 0.0;
    for (int const i : _indices) {
      double const excess = std::max(_below - static_cast<double>(q[i]), 0.0);
      sum += excess * excess;
    }
    return sum;
  }

 private:
  int _positions = -1;
  double _below = 0.0;
  std::vector<int> _indices;
};

} // namespace

void RegisterDexhandJointTerms(LabKinds& kinds) {
  kinds.Register(TermKind{.name = kJointPosHingePenalty, .make = &JointPosHingePenalty::Make});
}

} // namespace superdex::lab
