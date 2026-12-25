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

#include <superdex_lab/tasks/cube_state.h>

#include <superdex_lab/lab_kinds.h>
#include <superdex_lab/names.h>

#include <algorithm>
#include <memory>
#include <utility>

namespace superdex::lab {

std::vector<std::string> CubePieces(int size) {
  std::vector<std::string> pieces{"core"};
  auto const add = [&](char const* kind, int count) {
    for (int i = 1; i <= count; ++i) {
      pieces.push_back(kind + std::to_string(i));
    }
  };
  if (size > 1) {
    add("corner", 8);
  }
  if (size == 3) {
    add("edge", 12);
    add("face", 6);
  }
  return pieces;
}

CubeStatePublisher::CubeStatePublisher(BindContext& ctx, int size, std::string_view object) {
  for (std::string const& piece : CubePieces(size)) {
    _pieces.push_back(ctx.Output(piece, 7, /*isPose*/ true, object, /*isUnit*/ true));
  }
  _seen = ctx.Output("seen", static_cast<int>(_pieces.size()));
  _valid = ctx.Output("valid", 1);
  _confident = ctx.Output("confident", 1);
  _possible = ctx.Output("possible", 1);
  _revision = ctx.Output("revision", 1);
  _look = ctx.Output("look", 1);
  _age = ctx.Output("age", 1);
}

void CubeStatePublisher::Publish(StepContext& ctx, CubeState const& state) const {
  ctx.Output(_valid)[0] = state.valid ? 1.0f : 0.0f;
  ctx.Output(_confident)[0] = state.valid && state.confident ? 1.0f : 0.0f;
  ctx.Output(_possible)[0] = static_cast<float>(state.valid ? state.possible : 0);
  ctx.Output(_revision)[0] = static_cast<float>(state.revision);
  ctx.Output(_look)[0] = static_cast<float>(state.look);
  if (!state.valid) {
    return;
  }
  if (state.pieces.size() != _pieces.size() || state.seen.size() != _pieces.size()) {
    ctx.Fail("a cube's source must give a pose and whether it was seen for every piece");
    return;
  }
  ctx.Output(_age)[0] = static_cast<float>(state.age);
  std::copy(state.seen.begin(), state.seen.end(), ctx.Output(_seen).begin());
  for (std::size_t i = 0; i < _pieces.size(); ++i) {
    mochi::Span<float> const out = ctx.Output(_pieces[i]);
    mochi::Real3 const t = state.pieces[i].GetTranslation();
    auto const& q = state.pieces[i].GetRotation().data;
    for (int a = 0; a < 3; ++a) {
      out[a] = static_cast<float>(t[a]);
    }
    for (int a = 0; a < 4; ++a) {
      out[3 + a] = static_cast<float>(q[a]);
    }
  }
}

namespace {

struct TrueCubeStateParams {
  std::string object{"cube"};
  int size = 2;
  std::string core;

  MOCHI_STRUCT_BEGIN(superdex::lab::TrueCubeStateParams)
  MOCHI_FIELD(object)
  MOCHI_FIELD(size)
  MOCHI_FIELD(core)
  MOCHI_STRUCT_END()
};

class TrueCubeState final : public Component {
 public:
  static std::unique_ptr<Component> Make(BindContext& ctx) {
    auto const p = ctx.Params<TrueCubeStateParams>();
    if (ctx.Failed()) {
      return nullptr;
    }
    if (p.size < 1 || p.size > 3) {
      ctx.Fail("needs size 1 to 3");
      return nullptr;
    }
    std::unique_ptr<TrueCubeState> c{new TrueCubeState{CubeStatePublisher{ctx, p.size, p.object}}};
    for (std::string const& piece : CubePieces(p.size)) {
      std::string const pose = piece != "core" ? piece : p.core.empty() ? p.object : p.core;
      c->_positions.push_back(ctx.Feature(names::FeatureOf(pose, names::kTranslationFromBase)));
      c->_rotations.push_back(ctx.Feature(names::FeatureOf(pose, names::kRotationFromBaseQuat)));
    }
    c->_state.pieces.resize(c->_positions.size());
    c->_state.seen.assign(c->_positions.size(), 1.0f);
    return ctx.Failed() ? nullptr : std::move(c);
  }

  // Each hook may find the cube moved since the last one, and the policy sees it as it is now.
  void Reset(StepContext& ctx) override {
    Look(ctx);
  }
  void Started(StepContext& ctx) override {
    Look(ctx);
  }
  void Sense(StepContext& ctx) override {
    Look(ctx);
  }
  void Update(StepContext& ctx) override {
    Look(ctx);
  }

 private:
  explicit TrueCubeState(CubeStatePublisher publisher) : _publisher{std::move(publisher)} {}

  void Look(StepContext& ctx) {
    for (std::size_t i = 0; i < _positions.size(); ++i) {
      mochi::Span<float const> const t = ctx.Feature(_positions[i]);
      mochi::Span<float const> const q = ctx.Feature(_rotations[i]);
      _state.pieces[i] = mochi::TransformRT{
          mochi::Quaternion{q[0], q[1], q[2], q[3]}, mochi::Real3{t[0], t[1], t[2]}};
    }
    _publisher.Publish(ctx, _state);
  }

  CubeStatePublisher const _publisher;
  std::vector<int> _positions;
  std::vector<int> _rotations;
  CubeState _state;
};

} // namespace

void RegisterCubeStateKinds(LabKinds& kinds) {
  kinds.Register(ComponentKind{.name = "true_cube_state", .make = &TrueCubeState::Make});
}

} // namespace superdex::lab
