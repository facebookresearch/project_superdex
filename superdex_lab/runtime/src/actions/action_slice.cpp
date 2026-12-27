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

#include "actions/action_slice.h"
#include "actions/pose_input.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <utility>

namespace superdex::lab {

using mochi::Quaternion;
using mochi::real;
using mochi::Real3;
using mochi::TransformRT;

namespace {

constexpr int kPoseDeltaWidth = 6;
constexpr int kTranslationWidth = 3;

/* Scales `v` down so its norm is at most `maxNorm`; 0 leaves it. */
void ClipNorm(Real3& v, real maxNorm) {
  if (maxNorm <= 0) {
    return;
  }
  real const norm = std::hypot(v[0], v[1], v[2]);
  if (norm > maxNorm) {
    for (real& x : v) {
      x *= maxNorm / norm;
    }
  }
}

/* Writes a pose input (see WritePoseInput) into `input`. */
void WritePose(Real3 const& translation, Quaternion const& rotation, std::vector<real>& input) {
  input.resize(kPoseWidth);
  WritePoseInput(TransformRT{rotation, translation}, mochi::Span<real>{input.data(), input.size()});
}

/* The pose a delta from the held target `target` moves to: the move norm-clipped to maxStep,
   then pulled back within maxLead of the current pose. */
TransformRT MoveFromTarget(
    ActionSlice::Params const& p,
    Real3 delta,
    Real3 rotvec,
    TransformRT const& target,
    mochi::Span<real const> current) {
  ClipNorm(delta, p.maxStepTranslation);
  ClipNorm(rotvec, p.maxStepRotation);
  Real3 move{};
  for (int i = 0; i < 3; ++i) {
    move[i] = target.GetTranslation()[i] + delta[i];
  }
  Quaternion rotation = Quaternion::FromRotationVector(rotvec) * target.GetRotation();
  if (p.maxLeadTranslation > 0 || p.maxLeadRotation > 0) {
    // Within maxLead of the current pose: pulled back along the line to it.
    TransformRT const live = PoseFromInput(current);
    Real3 lead{};
    for (int i = 0; i < 3; ++i) {
      lead[i] = move[i] - live.GetTranslation()[i];
    }
    ClipNorm(lead, p.maxLeadTranslation);
    for (int i = 0; i < 3; ++i) {
      move[i] = live.GetTranslation()[i] + lead[i];
    }
    Real3 turn = (rotation * live.GetRotation().GetConjugate()).ToRotationVector();
    ClipNorm(turn, p.maxLeadRotation);
    rotation = Quaternion::FromRotationVector(turn) * live.GetRotation();
  }
  return TransformRT{rotation, move};
}

/* Adds `noiseStd` times `normals` to a pose's position (m) and rotation vector (rad): the rotation
   R becomes exp(log R + n). No normals leave the pose. */
void AddPoseNoise(
    real noiseStd,
    mochi::Span<real const> normals,
    Real3& position,
    Quaternion& rotation) {
  if (normals.empty()) {
    return;
  }
  Real3 noisy = rotation.ToRotationVector();
  for (int i = 0; i < 3; ++i) {
    position[i] += noiseStd * normals[i];
    noisy[i] += noiseStd * normals[3 + i];
  }
  rotation = Quaternion::FromRotationVector(noisy);
}

/* `params`, a translationOnly slice's scales padded with 0 for the rotation it leaves (and its
   clipEach with no bound). */
ActionSlice::Params WithRotationScales(ActionSlice::Params params) {
  if (params.pose && params.translationOnly) {
    params.scale.resize(kPoseDeltaWidth, real{0});
    if (!params.clipEach.empty()) {
      params.clipEach.resize(kPoseDeltaWidth, std::numeric_limits<real>::max());
    }
  }
  return params;
}

} // namespace

ActionSlice::ActionSlice(Params params) : _p{WithRotationScales(std::move(params))} {}

int ActionSlice::Width(Params const& params) {
  if (params.pose) {
    if (params.from == From::Nothing) {
      return kPoseWidth;
    }
    return params.translationOnly ? kTranslationWidth : kPoseDeltaWidth;
  }
  return params.inputWidth;
}

mochi::Span<float const> ActionSlice::Mapped(
    mochi::Span<float const> action,
    std::vector<float>& squared) const {
  if (!_p.square) {
    return action;
  }
  squared.resize(action.size());
  std::transform(
      action.begin(), action.end(), squared.begin(), [](float a) { return a * std::abs(a); });
  return {squared.data(), squared.size()};
}

real ActionSlice::Clipped(float a, std::size_t i) const {
  if (!_p.clipEach.empty()) {
    return std::clamp<real>(a, -_p.clipEach[i], _p.clipEach[i]);
  }
  return _p.clip ? std::clamp<real>(a, -*_p.clip, *_p.clip) : a;
}

mochi::Span<float const> ActionSlice::OffsetOutput() const {
  return _p.offsetOutput ? _p.offsetOutput() : mochi::Span<float const>{};
}

real ActionSlice::Offset(mochi::Span<float const> output, std::size_t i) const {
  return _p.offsetOutput ? static_cast<real>(output[i]) : _p.offset[i];
}

int ActionSlice::Width() const {
  return Width(_p);
}

bool ActionSlice::ReadsCurrent() const {
  return _p.from == From::Measured || (_p.pose && _p.maxLeadTranslation > 0) ||
      (_p.pose && _p.maxLeadRotation > 0) || !_p.maxLead.empty();
}

bool ActionSlice::Shaped() const {
  return _p.noiseStd != 0 || (_p.pose && _p.ema) || !_p.floors.empty();
}

int ActionSlice::NoiseWidth() const {
  if (_p.noiseStd == 0) {
    return 0;
  }
  return _p.pose ? kPoseDeltaWidth : _p.inputWidth;
}

int ActionSlice::Apply(
    mochi::Span<float const> action,
    int step,
    mochi::Span<real const> current,
    std::vector<real>& held) const {
  std::vector<float> squared;
  action = Mapped(action, squared);
  if (_p.pose && _p.translationOnly) {
    std::array<float, kPoseDeltaWidth> padded{};
    std::copy_n(action.begin(), kTranslationWidth, padded.begin());
    ApplyPose({padded.data(), padded.size()}, current, held);
    return 0;
  }
  if (_p.pose) {
    ApplyPose(action, current, held);
    return 0;
  }
  if (step < _p.warmupSteps) {
    return 0;
  }
  if (_p.closureMode != ClosureMode::Value) {
    ApplyClosureMode(action, held);
    return 0;
  }
  if (_p.gain) {
    return ApplyGained(action, static_cast<real>(_p.gain()), current, held);
  }
  int bound = 0;
  mochi::Span<float const> const output = OffsetOutput();
  // A reference input holds its rates and efforts after the positions.
  for (int i = 0; i < _p.inputWidth; ++i) {
    real const a = Clipped(action[i], i);
    real const base = _p.from == From::Nothing ? Offset(output, i)
        : _p.from == From::Target              ? held[i]
                                               : current[i];
    real const free = base + a * _p.scale[i];
    real value = free;
    if (!_p.maxLead.empty()) {
      value = std::clamp(value, current[i] - _p.maxLead[i], current[i] + _p.maxLead[i]);
    }
    if (!_p.lower.empty()) {
      value = std::clamp(value, _p.lower[i], _p.upper[i]);
    }
    bound += value != free ? 1 : 0;
    held[i] = _p.ema ? *_p.ema * value + (1 - *_p.ema) * held[i] : value;
  }
  return bound;
}

void ActionSlice::ApplyClosureMode(mochi::Span<float const> action, std::vector<real>& held) const {
  for (int i = 0; i < _p.inputWidth; ++i) {
    real const a = Clipped(action[i], i);
    real const scaled = a * _p.scale[i];
    real const c = _p.closureCenter;
    real const closure = _p.closureMode == ClosureMode::Binary
        ? (scaled > 0 ? real{1} : real{0})
        : (scaled < 0 ? c * (scaled + 1) : c + (1 - c) * scaled);
    held[i] = std::clamp(closure, real{0}, real{1});
  }
}

int ActionSlice::ApplyGained(
    mochi::Span<float const> action,
    real gain,
    mochi::Span<real const> current,
    std::vector<real>& held) const {
  int bound = 0;
  // A reference input holds its rates and efforts after the positions.
  for (int i = 0; i < _p.inputWidth; ++i) {
    real const a = Clipped(action[i], i);
    real const free = held[i] + gain * a * _p.scale[i];
    real value = free;
    if (!_p.maxLead.empty()) {
      value = std::clamp(value, current[i] - _p.maxLead[i], current[i] + _p.maxLead[i]);
    }
    if (!_p.lower.empty()) {
      value = std::clamp(value, _p.lower[i], _p.upper[i]);
    }
    bound += value != free ? 1 : 0;
    held[i] = _p.ema ? *_p.ema * value + (1 - *_p.ema) * held[i] : value;
  }
  return bound;
}

void ActionSlice::ApplyPose(
    mochi::Span<float const> action,
    mochi::Span<real const> current,
    std::vector<real>& held) const {
  auto const scaled = [&](int i) {
    real const a = Clipped(action[i], i);
    return a * _p.scale[i];
  };
  if (_p.from == From::Nothing) {
    WritePose(
        Real3{scaled(0), scaled(1), scaled(2)},
        mochi::Normalize(Quaternion(scaled(3), scaled(4), scaled(5), scaled(6))),
        held);
    return;
  }
  // Translation, then rotation, each from the held target or from the current pose.
  if (_p.from == From::Measured) {
    TransformRT const live = PoseFromInput(current);
    Real3 delta{scaled(0), scaled(1), scaled(2)};
    ClipNorm(delta, _p.maxStepTranslation);
    Real3 translation{};
    for (int i = 0; i < 3; ++i) {
      translation[i] = live.GetTranslation()[i] + delta[i];
    }
    Real3 rotvec{scaled(3), scaled(4), scaled(5)};
    ClipNorm(rotvec, _p.maxStepRotation);
    WritePose(translation, Quaternion::FromRotationVector(rotvec) * live.GetRotation(), held);
    return;
  }
  TransformRT const moved = MoveFromTarget(
      _p,
      Real3{scaled(0), scaled(1), scaled(2)},
      Real3{scaled(3), scaled(4), scaled(5)},
      PoseFromInput(held),
      current);
  WritePose(moved.GetTranslation(), moved.GetRotation(), held);
}

void ActionSlice::ApplyShaped(
    mochi::Span<float const> action,
    int step,
    mochi::Span<real const> current,
    std::vector<real>& held,
    mochi::Span<real const> normals) const {
  if (_p.pose) {
    ApplyShapedPose(action, current, held, normals);
    return;
  }
  if (step < _p.warmupSteps) {
    return;
  }
  std::vector<real> values(static_cast<std::size_t>(_p.inputWidth));
  mochi::Span<float const> const output = OffsetOutput();
  for (int i = 0; i < _p.inputWidth; ++i) {
    real const a = Clipped(action[i], i);
    real const base = _p.from == From::Nothing ? Offset(output, i)
        : _p.from == From::Target              ? held[i]
                                               : current[i];
    values[i] = base + a * _p.scale[i];
    if (!normals.empty()) {
      values[i] += _p.noiseStd * normals[i];
    }
    if (!_p.lower.empty()) {
      values[i] = std::clamp(values[i], _p.lower[i], _p.upper[i]);
    }
  }
  for (Params::Floor const& floor : _p.floors) {
    values[floor.joint] =
        std::max(values[floor.joint], floor.slope * values[floor.reference] + floor.offset);
  }
  for (int i = 0; i < _p.inputWidth; ++i) {
    held[i] = _p.ema ? *_p.ema * values[i] + (1 - *_p.ema) * held[i] : values[i];
  }
}

void ActionSlice::ApplyShapedPose(
    mochi::Span<float const> action,
    mochi::Span<real const> current,
    std::vector<real>& held,
    mochi::Span<real const> normals) const {
  auto const scaled = [&](int i) {
    real const a = Clipped(action[i], i);
    return a * _p.scale[i];
  };
  if (_p.from == From::Target) {
    // A target delta's noise moves the new target, which the next decision's delta starts from.
    TransformRT const moved = MoveFromTarget(
        _p,
        Real3{scaled(0), scaled(1), scaled(2)},
        Real3{scaled(3), scaled(4), scaled(5)},
        PoseFromInput(held),
        current);
    Real3 position = moved.GetTranslation();
    Quaternion rotation = moved.GetRotation();
    AddPoseNoise(_p.noiseStd, normals, position, rotation);
    WritePose(position, rotation, held);
    return;
  }
  TransformRT const live = PoseFromInput(current);
  Real3 delta{scaled(0), scaled(1), scaled(2)};
  ClipNorm(delta, _p.maxStepTranslation);
  Real3 position{};
  for (int i = 0; i < 3; ++i) {
    position[i] = live.GetTranslation()[i] + delta[i];
  }
  Real3 rotvec{scaled(3), scaled(4), scaled(5)};
  ClipNorm(rotvec, _p.maxStepRotation);
  Quaternion rotation = Quaternion::FromRotationVector(rotvec) * live.GetRotation();
  AddPoseNoise(_p.noiseStd, normals, position, rotation);
  if (_p.ema) {
    TransformRT const previous = PoseFromInput(held);
    real const alpha = *_p.ema;
    Real3 turn = (rotation * previous.GetRotation().GetConjugate()).ToRotationVector();
    for (int i = 0; i < 3; ++i) {
      position[i] = alpha * position[i] + (1 - alpha) * previous.GetTranslation()[i];
      turn[i] *= alpha;
    }
    rotation = Quaternion::FromRotationVector(turn) * previous.GetRotation();
  }
  WritePose(position, rotation, held);
}

bool ActionSlice::Anchored() const {
  return _p.anchored;
}

bool ActionSlice::CorrectsPlan() const {
  return _p.offsetOutput != nullptr;
}

TransformRT ActionSlice::Anchor(mochi::Span<real const> input) {
  return PoseFromInput(input);
}

void ActionSlice::ApplyAnchored(
    mochi::Span<float const> action,
    TransformRT const& start,
    std::vector<real>& held) const {
  std::vector<float> squared;
  action = Mapped(action, squared);
  std::array<real, kPoseDeltaWidth> a{};
  for (std::size_t i = 0; i < a.size(); ++i) {
    real const v = Clipped(action[i], i);
    a[i] = v * _p.scale[i];
  }
  mochi::Span<float const> const output = OffsetOutput();
  for (std::size_t i = 0; i < output.size(); ++i) {
    a[i] += static_cast<real>(output[i]);
  }
  Quaternion const& inputFromFrame = _p.inputFromFrame;
  TransformRT const target = PoseFromInput(held);
  Real3 const step = inputFromFrame * Real3{a[0], a[1], a[2]};
  Quaternion const turn = inputFromFrame * Quaternion::FromRotationVector(Real3{a[3], a[4], a[5]}) *
      inputFromFrame.GetConjugate();
  Quaternion rotation = turn * target.GetRotation();
  // The box holds the position around the start along the moves' axes.
  Real3 offset =
      inputFromFrame.GetConjugate() * (target.GetTranslation() + step - start.GetTranslation());
  for (int i = 0; i < 3; ++i) {
    offset[i] = std::clamp(offset[i], -_p.workspace[i], _p.workspace[i]);
  }
  Real3 const kept = inputFromFrame * offset;
  Real3 tilt = (start.GetRotation().GetConjugate() * rotation).ToRotationVector();
  real const angle = std::hypot(tilt[0], tilt[1], tilt[2]);
  if (angle > _p.maxTilt) {
    for (real& t : tilt) {
      t *= _p.maxTilt / angle;
    }
    rotation = start.GetRotation() * Quaternion::FromRotationVector(tilt);
  }
  WritePose(start.GetTranslation() + kept, rotation, held);
}

} // namespace superdex::lab
