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

#include <superdex_lab/tasks/cube_math.h>

#include <algorithm>
#include <cmath>
#include <numbers>

namespace superdex::lab::cube {

namespace {

constexpr double kPi = std::numbers::pi;

/* `a` wrapped to (-pi, pi]. */
double Wrap(double a) {
  a = std::remainder(a, 2.0 * kPi);
  return a <= -kPi ? a + 2.0 * kPi : a;
}

bool IsHalfTurn(double angle) {
  return std::abs(std::abs(angle) - kPi) < 0.25 * kPi;
}

std::array<Mat3, kRotations> MakeRotations() {
  std::array<Mat3, kRotations> rotations{};
  int count = 0;
  std::array<int, 3> perm{0, 1, 2};
  do {
    for (int signs = 0; signs < 8; ++signs) {
      Mat3 m{};
      for (int r = 0; r < 3; ++r) {
        m[3 * r + perm[r]] = (signs >> r) & 1 ? -1.0 : 1.0;
      }
      double const det = m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6]) +
          m[2] * (m[3] * m[7] - m[4] * m[6]);
      if (det > 0.0) {
        rotations[count++] = m;
      }
    }
  } while (std::next_permutation(perm.begin(), perm.end()));
  std::stable_sort(rotations.begin(), rotations.end(), [](Mat3 const& a, Mat3 const& b) {
    return a[0] + a[4] + a[8] > b[0] + b[4] + b[8];
  });
  return rotations;
}

} // namespace

Mat3 Multiply(Mat3 const& a, Mat3 const& b) {
  Mat3 c{};
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      c[3 * i + j] = a[3 * i] * b[j] + a[3 * i + 1] * b[3 + j] + a[3 * i + 2] * b[6 + j];
    }
  }
  return c;
}

Mat3 Transpose(Mat3 const& a) {
  return {a[0], a[3], a[6], a[1], a[4], a[7], a[2], a[5], a[8]};
}

Vec3 Apply(Mat3 const& a, Vec3 const& v) {
  return {
      a[0] * v[0] + a[1] * v[1] + a[2] * v[2],
      a[3] * v[0] + a[4] * v[1] + a[5] * v[2],
      a[6] * v[0] + a[7] * v[1] + a[8] * v[2]};
}

Mat3 FromQuaternion(std::array<double, 4> const& q) {
  double const n = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
  double const x = q[0] / n;
  double const y = q[1] / n;
  double const z = q[2] / n;
  double const w = q[3] / n;
  return {
      1 - 2 * (y * y + z * z),
      2 * (x * y - z * w),
      2 * (x * z + y * w),
      2 * (x * y + z * w),
      1 - 2 * (x * x + z * z),
      2 * (y * z - x * w),
      2 * (x * z - y * w),
      2 * (y * z + x * w),
      1 - 2 * (x * x + y * y)};
}

std::array<double, 4> ToQuaternion(Mat3 const& r) {
  std::array<double, 4> q{};
  double const trace = r[0] + r[4] + r[8];
  if (trace > 0.0) {
    double const s = 2.0 * std::sqrt(trace + 1.0);
    q = {(r[7] - r[5]) / s, (r[2] - r[6]) / s, (r[3] - r[1]) / s, 0.25 * s};
  } else if (r[0] > r[4] && r[0] > r[8]) {
    double const s = 2.0 * std::sqrt(1.0 + r[0] - r[4] - r[8]);
    q = {0.25 * s, (r[1] + r[3]) / s, (r[2] + r[6]) / s, (r[7] - r[5]) / s};
  } else if (r[4] > r[8]) {
    double const s = 2.0 * std::sqrt(1.0 + r[4] - r[0] - r[8]);
    q = {(r[1] + r[3]) / s, 0.25 * s, (r[5] + r[7]) / s, (r[2] - r[6]) / s};
  } else {
    double const s = 2.0 * std::sqrt(1.0 + r[8] - r[0] - r[4]);
    q = {(r[2] + r[6]) / s, (r[5] + r[7]) / s, 0.25 * s, (r[3] - r[1]) / s};
  }
  if (q[3] < 0.0) {
    for (double& v : q) {
      v = -v;
    }
  }
  return q;
}

Mat3 AxisRotation(int axis, double angle) {
  double const c = std::cos(angle);
  double const s = std::sin(angle);
  switch (axis) {
    case 0:
      return {1, 0, 0, 0, c, -s, 0, s, c};
    case 1:
      return {c, 0, s, 0, 1, 0, -s, 0, c};
    default:
      return {c, -s, 0, s, c, 0, 0, 0, 1};
  }
}

double Angle(Mat3 const& r) {
  return std::acos(std::clamp(0.5 * (r[0] + r[4] + r[8] - 1.0), -1.0, 1.0));
}

double TwistAbout(Mat3 const& r, int axis) {
  switch (axis) {
    case 0:
      return std::atan2(r[7] - r[5], r[4] + r[8]);
    case 1:
      return std::atan2(r[2] - r[6], r[8] + r[0]);
    default:
      return std::atan2(r[3] - r[1], r[0] + r[4]);
  }
}

std::array<double, 6> Rot6d(Mat3 const& r) {
  return {r[3], r[4], r[5], r[6], r[7], r[8]};
}

std::array<Mat3, kRotations> const& Rotations() {
  static std::array<Mat3, kRotations> const rotations = MakeRotations();
  return rotations;
}

int NearestRotation(Mat3 const& r, double* angle) {
  int best = 0;
  double bestTrace = -4.0;
  std::array<Mat3, kRotations> const& rotations = Rotations();
  for (int g = 0; g < kRotations; ++g) {
    double trace = 0.0;
    for (int i = 0; i < 9; ++i) {
      trace += rotations[g][i] * r[i];
    }
    if (trace > bestTrace) {
      bestTrace = trace;
      best = g;
    }
  }
  if (angle != nullptr) {
    *angle = std::acos(std::clamp(0.5 * (bestTrace - 1.0), -1.0, 1.0));
  }
  return best;
}

int Composed(int a, int b) {
  static std::array<std::array<int, kRotations>, kRotations> const table = [] {
    std::array<std::array<int, kRotations>, kRotations> t{};
    for (int i = 0; i < kRotations; ++i) {
      for (int j = 0; j < kRotations; ++j) {
        t[i][j] = NearestRotation(Multiply(Rotations()[i], Rotations()[j]));
      }
    }
    return t;
  }();
  return table[a][b];
}

int Octant(Vec3 const& v) {
  return (v[0] > 0.0 ? 1 : 0) + (v[1] > 0.0 ? 2 : 0) + (v[2] > 0.0 ? 4 : 0);
}

Reading Read(std::array<Mat3, kCorners> const& corners, int reference, Vec3 const& diagonal) {
  Reading reading;
  Mat3 const fromReference = Transpose(corners[reference]);
  for (int k = 0; k < kCorners; ++k) {
    reading.relative[k] = Multiply(fromReference, corners[k]);
    reading.state.orientation[k] = NearestRotation(reading.relative[k], &reading.latticeError[k]);
    reading.slot[k] = Octant(Apply(reading.relative[k], diagonal));
    reading.maxLatticeError = std::max(reading.maxLatticeError, reading.latticeError[k]);
  }
  return reading;
}

int SlotOf(int orientation, Vec3 const& diagonal) {
  return Octant(Apply(Rotations()[orientation], diagonal));
}

bool Moves(int slot, int referenceSlot, int axis) {
  return ((slot >> axis) & 1) != ((referenceSlot >> axis) & 1);
}

State Turned(State const& state, int reference, int axis, double angle, Vec3 const& diagonal) {
  Mat3 turn = AxisRotation(axis, angle);
  for (double& v : turn) {
    v = std::round(v);
  }
  int const referenceSlot = SlotOf(state.orientation[reference], diagonal);
  State turned = state;
  for (int k = 0; k < kCorners; ++k) {
    if (Moves(SlotOf(state.orientation[k], diagonal), referenceSlot, axis)) {
      turned.orientation[k] = NearestRotation(Multiply(turn, Rotations()[state.orientation[k]]));
    }
  }
  return turned;
}

TurnTracker::TurnTracker(
    Reading const& start,
    int reference,
    int axis,
    double angle,
    Vec3 const& diagonal)
    : _axis{axis},
      _angle{angle},
      _start{start.state},
      _goal{Turned(start.state, reference, axis, angle, diagonal)} {
  _diagonal = diagonal;
  int const referenceSlot = SlotOf(_start.orientation[reference], diagonal);
  for (int k = 0; k < kCorners; ++k) {
    _moving[k] = Moves(SlotOf(_start.orientation[k], diagonal), referenceSlot, axis);
    _startRelative[k] = Rotations()[_start.orientation[k]];
  }
  _allowed = {_start, _goal};
  if (IsHalfTurn(angle)) {
    _allowed.push_back(Turned(_start, reference, axis, 0.5 * kPi, diagonal));
    _allowed.push_back(Turned(_start, reference, axis, -0.5 * kPi, diagonal));
  }
  Update(start);
  _turn = _raw;
}

void TurnTracker::Update(Reading const& now) {
  std::array<double, kCorners> twist{};
  std::array<Mat3, kCorners> delta{};
  double first = 0.0;
  double sum = 0.0;
  int count = 0;
  for (int k = 0; k < kCorners; ++k) {
    delta[k] = Multiply(now.relative[k], Transpose(_startRelative[k]));
    if (!_moving[k]) {
      continue;
    }
    double const t = TwistAbout(delta[k], _axis);
    // Near a half turn the corners straddle +-pi: measure each from the first.
    first = count == 0 ? t : first;
    twist[k] = first + Wrap(t - first);
    sum += twist[k];
    ++count;
  }
  double const raw = count > 0 ? sum / count : 0.0;
  _turn += Wrap(raw - _raw);
  _raw = raw;
  _offAxis = 0.0;
  _offAxisSwing = 0.0;
  for (int k = 0; k < kCorners; ++k) {
    Mat3 const residual = Multiply(Transpose(AxisRotation(_axis, twist[k])), delta[k]);
    _offAxis = std::max(_offAxis, Angle(residual));
    Vec3 const expected =
        Apply(Multiply(AxisRotation(_axis, twist[k]), _startRelative[k]), _diagonal);
    Vec3 const actual = Apply(now.relative[k], _diagonal);
    double const dot = expected[0] * actual[0] + expected[1] * actual[1] + expected[2] * actual[2];
    double const norms = std::sqrt(
        (expected[0] * expected[0] + expected[1] * expected[1] + expected[2] * expected[2]) *
        (actual[0] * actual[0] + actual[1] * actual[1] + actual[2] * actual[2]));
    _offAxisSwing = std::max(_offAxisSwing, std::acos(std::clamp(dot / norms, -1.0, 1.0)));
  }
}

double TurnTracker::Error() const {
  return IsHalfTurn(_angle) ? std::abs(kPi - std::abs(_turn)) : std::abs(_angle - _turn);
}

bool TurnTracker::Allowed(State const& state) const {
  return std::find(_allowed.begin(), _allowed.end(), state) != _allowed.end();
}

Vec3 LayerTwists(Reading const& reading, int reference) {
  Vec3 twists{};
  for (int axis = 0; axis < 3; ++axis) {
    double sum = 0.0;
    int count = 0;
    for (int k = 0; k < kCorners; ++k) {
      if (!Moves(reading.slot[k], reading.slot[reference], axis)) {
        continue;
      }
      Mat3 const offLattice =
          Multiply(reading.relative[k], Transpose(Rotations()[reading.state.orientation[k]]));
      sum += TwistAbout(offLattice, axis);
      ++count;
    }
    twists[axis] = count > 0 ? sum / count : 0.0;
  }
  return twists;
}

double LayerAngle(Reading const& reading, int reference, int axis, Vec3 const& diagonal) {
  int const u = (axis + 1) % 3;
  int const v = (axis + 2) % 3;
  double sum = 0.0;
  int count = 0;
  for (int k = 0; k < kCorners; ++k) {
    if (!Moves(reading.slot[k], reading.slot[reference], axis)) {
      continue;
    }
    Vec3 const now = Apply(reading.relative[k], diagonal);
    Vec3 const lattice = Apply(Rotations()[reading.state.orientation[k]], diagonal);
    sum += Wrap(std::atan2(now[v], now[u]) - std::atan2(lattice[v], lattice[u]));
    ++count;
  }
  return count > 0 ? sum / count : 0.0;
}

double DiagonalSpin(Reading const& reading, int corner, Vec3 const& diagonal) {
  Mat3 const offLattice =
      Multiply(reading.relative[corner], Transpose(Rotations()[reading.state.orientation[corner]]));
  std::array<double, 4> const q = ToQuaternion(offLattice);
  Vec3 const d = Apply(reading.relative[corner], diagonal);
  double const n = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
  double const along = (q[0] * d[0] + q[1] * d[1] + q[2] * d[2]) / n;
  return Wrap(2.0 * std::atan2(along, q[3]));
}

double TurnAngle(int turn) {
  constexpr std::array<double, 3> kAngles{0.5 * kPi, -0.5 * kPi, kPi};
  return kAngles[turn % 3];
}

} // namespace superdex::lab::cube
