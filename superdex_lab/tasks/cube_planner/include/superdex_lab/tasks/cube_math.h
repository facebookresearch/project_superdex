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

#include <array>
#include <cstdint>
#include <optional>
#include <vector>

/// The puzzle state of a 2x2 cube read from its eight corner pieces, in double precision.
///
/// One corner is the reference: its frame is the cube frame, and every other corner's rotation is
/// taken relative to it. A corner's slot is the octant of its outward diagonal (a fixed direction
/// in the corner's own frame, the same for every corner) in the cube frame, and its orientation is
/// the nearest of the cube's 24 proper rotations to its relative rotation. A move turns the half of
/// the cube that does not hold the reference (the half on the negative side of an axis, when the
/// reference sits in the + + + octant) by +-90 or 180 degrees about a cube axis; which half the
/// hand holds does not matter, since only relative rotations count.
namespace superdex::lab::cube {

/// A 3x3 matrix, row-major.
using Mat3 = std::array<double, 9>;
using Vec3 = std::array<double, 3>;

inline constexpr int kCorners = 8;
inline constexpr int kRotations = 24;
/// The moves a turn goal may take: 3 axes x {+90, -90, 180} degrees.
inline constexpr int kTurns = 9;

[[nodiscard]] Mat3 Multiply(Mat3 const& a, Mat3 const& b);
[[nodiscard]] Mat3 Transpose(Mat3 const& a);
[[nodiscard]] Vec3 Apply(Mat3 const& a, Vec3 const& v);
/// A unit quaternion (x, y, z, w) as a rotation matrix, and back (w >= 0).
[[nodiscard]] Mat3 FromQuaternion(std::array<double, 4> const& q);
[[nodiscard]] std::array<double, 4> ToQuaternion(Mat3 const& r);
/// The rotation by `angle` [rad] about cube axis `axis` (0, 1, 2).
[[nodiscard]] Mat3 AxisRotation(int axis, double angle);
/// The angle of a rotation [rad], in [0, pi].
[[nodiscard]] double Angle(Mat3 const& r);
/// The twist of `r` about cube axis `axis` [rad], in (-pi, pi]: exact for a rotation about it.
[[nodiscard]] double TwistAbout(Mat3 const& r, int axis);
/// Rows 1 and 2 of `r`, row-major (6 values).
[[nodiscard]] std::array<double, 6> Rot6d(Mat3 const& r);

/// The cube's 24 proper rotations (signed permutation matrices), the identity first.
[[nodiscard]] std::array<Mat3, kRotations> const& Rotations();
/// The index of the rotation nearest `r`, and the angle to it [rad].
[[nodiscard]] int NearestRotation(Mat3 const& r, double* angle = nullptr);
/// The index of Rotations()[a] * Rotations()[b].
[[nodiscard]] int Composed(int a, int b);
/// The octant (0..7) of `v`: bit 0 for +x, 1 for +y, 2 for +z.
[[nodiscard]] int Octant(Vec3 const& v);

/// The discrete puzzle state: each corner's orientation (an index of Rotations()) relative to the
/// reference; slots follow from orientations.
struct State {
  std::array<int, kCorners> orientation{};

  bool operator==(State const& other) const = default;
};

/// A reading of the cube from its corners' rotations.
struct Reading {
  State state;
  /// Each corner's slot (0..7), its rotation relative to the reference, and its angle from the
  /// nearest lattice rotation [rad].
  std::array<int, kCorners> slot{};
  std::array<Mat3, kCorners> relative{};
  std::array<double, kCorners> latticeError{};
  /// The largest lattice error [rad].
  double maxLatticeError = 0.0;
};

/// A cube is at rest, and its state says how it is arranged, up to this largest lattice error
/// [rad]. Beyond it, a side is still turning, and its corners' nearest rotations may mean anything.
inline constexpr double kAtRest = 0.2;

/// Reads the cube: `corners` are the corners' rotations in any common frame, `reference` the index
/// of the reference corner, `diagonal` each corner's outward diagonal in its own frame.
[[nodiscard]] Reading
Read(std::array<Mat3, kCorners> const& corners, int reference, Vec3 const& diagonal);

/// The slot of a corner with orientation index `orientation`.
[[nodiscard]] int SlotOf(int orientation, Vec3 const& diagonal);
/// Whether a corner in `slot` turns with a move about `axis`: it lies on the other side of the
/// axis from the reference's slot.
[[nodiscard]] bool Moves(int slot, int referenceSlot, int axis);
/// `state` after turning by `angle` [rad, a multiple of pi/2] about `axis`.
[[nodiscard]] State
Turned(State const& state, int reference, int axis, double angle, Vec3 const& diagonal);

/// A turn goal's tracker: the measured turn of the moving half, unwrapped through +-pi, the
/// states it may pass through and the state it ends in.
class TurnTracker {
 public:
  /// Starts a turn of `angle` [rad] about `axis` from reading `start` (snapped).
  TurnTracker(Reading const& start, int reference, int axis, double angle, Vec3 const& diagonal);

  /// One step with reading `now`: updates the measured turn.
  void Update(Reading const& now);

  /// The measured turn [rad], unwrapped since the start.
  [[nodiscard]] double Turn() const {
    return _turn;
  }
  /// The remaining error [rad]: for a half turn, the distance to either +pi or -pi.
  [[nodiscard]] double Error() const;
  /// The largest rotation of any corner other than the measured turn of its half [rad].
  [[nodiscard]] double OffAxis() const {
    return _offAxis;
  }
  /// The same without each corner's spin about its own diagonal: the largest angle between a
  /// corner's diagonal and where the measured turn of its half puts it [rad].
  [[nodiscard]] double OffAxisSwing() const {
    return _offAxisSwing;
  }
  [[nodiscard]] State const& Goal() const {
    return _goal;
  }
  [[nodiscard]] State const& Start() const {
    return _start;
  }
  /// Whether `state` is one the turn may snap into on its way: the start, the goal or, for a half
  /// turn, either quarter turn of the moving half.
  [[nodiscard]] bool Allowed(State const& state) const;
  [[nodiscard]] int Axis() const {
    return _axis;
  }
  [[nodiscard]] double GoalAngle() const {
    return _angle;
  }

 private:
  int _axis = 0;
  double _angle = 0.0;
  State _start;
  State _goal;
  std::vector<State> _allowed;
  std::array<bool, kCorners> _moving{};
  std::array<Mat3, kCorners> _startRelative{};
  double _raw = 0.0;
  double _turn = 0.0;
  double _offAxis = 0.0;
  double _offAxisSwing = 0.0;
  Vec3 _diagonal{};
};

/// The twist of each half off the lattice [rad, in (-pi/4, pi/4]], about each cube axis: the mean
/// over the four corners that a move about the axis turns of their twist from their nearest lattice
/// rotation (it includes a share of each corner's spin about its own diagonal).
[[nodiscard]] Vec3 LayerTwists(Reading const& reading, int reference);
/// The angle of the half that a move about `axis` turns off alignment [rad]: the mean, over its
/// four corners, of the turn about the axis from where the corner's nearest lattice rotation puts
/// its diagonal to where its diagonal is. A corner's spin about its own diagonal doesn't enter; a
/// turn about another axis does, so it measures a half known to turn about `axis` (the snap check).
[[nodiscard]] double
LayerAngle(Reading const& reading, int reference, int axis, Vec3 const& diagonal);
/// A corner's spin about its own diagonal off its nearest lattice rotation [rad, in (-pi, pi]].
[[nodiscard]] double DiagonalSpin(Reading const& reading, int corner, Vec3 const& diagonal);

/// A turn by index (0..8): axis turn / 3, angle {+pi/2, -pi/2, pi}[turn % 3].
[[nodiscard]] double TurnAngle(int turn);

} // namespace superdex::lab::cube
