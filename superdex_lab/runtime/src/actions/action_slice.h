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

#include <mochi_core/utils/span.h>
#include <mochi_physics/mochi_physics.h>

#include <cstddef>
#include <functional>
#include <optional>
#include <vector>

namespace superdex::lab {

/// One slice of a policy's action, turned into one controller's held input (see ActionSpec): the
/// only glue between actions and controllers. It scales, clips, offsets, bounds and smooths, and it
/// moves a pose; it knows nothing of the robot.
class ActionSlice {
 public:
  /// What a slice's values are relative to.
  enum class From {
    /// Absolute: offset plus the scaled values.
    Nothing,
    /// The held input.
    Target,
    /// The controller's current input.
    Measured,
  };

  enum class ClosureMode { Value, Binary, Signed };

  struct Params {
    /// Whether the input is a pose (x, y, z, then the rotation's x, y, z, w); else one value per
    /// joint, or a closure. And the input's width (a reference input's positions).
    bool pose = false;
    int inputWidth = 0;
    From from = From::Nothing;
    /// One per action value.
    std::vector<mochi::real> scale;
    std::optional<mochi::real> clip;
    /// Empty, or each action value's own clip, one per action value, in place of `clip`.
    std::vector<mochi::real> clipEach;
    /// Absolute joint or closure inputs: one per input value.
    std::vector<mochi::real> offset;
    /// Absolute joint or closure inputs: when set, the offset read at each decision in place of
    /// `offset`, one value per input value (a component output, ActionSpec::offset).
    std::function<mochi::Span<float const>()> offsetOutput;
    /// Joint or closure inputs: empty, or one per input value.
    std::vector<mochi::real> lower;
    std::vector<mochi::real> upper;
    /// Pose deltas: the largest move per decision (m, rad), and from the target how far the input
    /// may lead the current pose; 0 for no bound.
    mochi::real maxStepTranslation = 0;
    mochi::real maxStepRotation = 0;
    mochi::real maxLeadTranslation = 0;
    mochi::real maxLeadRotation = 0;
    /// Joint deltas from the target: empty, or how far each input value may lead the current
    /// input's, one per input value (an anti-windup bound on the accumulated targets).
    std::vector<mochi::real> maxLead;
    /// Joint inputs, and pose deltas from the current pose (see ApplyShaped): the fraction of the
    /// way to the new values (a pose's position along the line, its rotation along the shortest
    /// arc). Joint inputs: the decisions they hold at the episode's start.
    std::optional<mochi::real> ema;
    int warmupSteps = 0;
    /// Absolute closure inputs: the scaled value s, without the offset, closes fully when above 0
    /// and opens otherwise (Binary), or maps [-1, 0] to [0, closureCenter] and [0, 1] to
    /// [closureCenter, 1] (Signed; (s + 1) / 2 at the default center).
    ClosureMode closureMode = ClosureMode::Value;
    mochi::real closureCenter = 0.5;
    /// Pose deltas: the slice is the translation's 3 values alone; the rotation does not move.
    bool translationOnly = false;
    /// Pose deltas from the target held around the episode's start (see ApplyAnchored): the moves'
    /// axes in the input's frame, the box's half extents along them and the largest tilt.
    bool anchored = false;
    mochi::Quaternion inputFromFrame{};
    mochi::Real3 workspace{};
    mochi::real maxTilt = 0;
    /// Deltas from the target: each action value a becomes sign(a) a² before its clip and scale
    /// (ActionSpec::actionMap "square").
    bool square = false;
    /// Joint deltas from the target: when set, the gain on each scaled value at the decision
    /// (PolicyIK's accumulated joint reference, its gain shrinking near the goal).
    std::function<double()> gain;
    /// Joint inputs and pose deltas: the standard deviation of the Gaussian noise on each new
    /// target (see ApplyShaped); 0 for none.
    mochi::real noiseStd = 0;
    /// Joint inputs: couplings between two new values (ActionSpec::targetConstraints), each in
    /// order after the clamp and before the ema: value[joint] is raised to at least
    /// slope * value[reference] + offset, and not clamped again.
    struct Floor {
      int joint = 0;
      int reference = 0;
      mochi::real slope = 0;
      mochi::real offset = 0;
    };
    std::vector<Floor> floors;
  };

  explicit ActionSlice(Params params);

  /// The action values a slice of `params` takes: a pose delta takes 6 (translation, then rotation
  /// vector), or 3 translationOnly, an absolute pose 7 (position, then quaternion); other inputs
  /// one per input value.
  [[nodiscard]] static int Width(Params const& params);
  [[nodiscard]] int Width() const;
  /// Whether Apply reads the controller's current input.
  [[nodiscard]] bool ReadsCurrent() const;
  /// Whether the slice adds noise, smooths a pose delta or couples joint values, the legacy action
  /// path: the caller calls ApplyShaped in place of Apply.
  [[nodiscard]] bool Shaped() const;
  /// The standard normal draws ApplyShaped takes: one per joint value, 6 for a pose delta
  /// (position, then rotation vector); 0 without noise.
  [[nodiscard]] int NoiseWidth() const;
  /// Whether the slice is held around the episode-start input (Params::anchored): the caller keeps
  /// that input's Anchor and calls ApplyAnchored in place of Apply.
  [[nodiscard]] bool Anchored() const;
  /// Whether the action corrects a component's output (Params::offsetOutput), a plan.
  [[nodiscard]] bool CorrectsPlan() const;
  /// A pose input as the anchor ApplyAnchored takes.
  [[nodiscard]] static mochi::TransformRT Anchor(mochi::Span<mochi::real const> input);
  /// An anchored pose delta. The scaled action and the offset output (Params::offsetOutput) move
  /// the held pose along the moves' axes. Then its position is clamped to the box around `start`,
  /// and its rotation to maxTilt from `start`.
  void ApplyAnchored(
      mochi::Span<float const> action,
      mochi::TransformRT const& start,
      std::vector<mochi::real>& held) const;
  /// Turns `action` (Width() values) into the held input `held`, at decision `step` of the episode,
  /// with the controller's current input `current` (when ReadsCurrent). Returns how many joint or
  /// closure input values its bounds (maxLead, lower and upper) moved; 0 for a pose.
  int Apply(
      mochi::Span<float const> action,
      int step,
      mochi::Span<mochi::real const> current,
      std::vector<mochi::real>& held) const;
  /// Apply for a Shaped slice, with `normals` its NoiseWidth() standard normal draws, each scaled
  /// by noiseStd: added to each new joint value before its bounds, floors and ema, or to a pose
  /// delta's new position and rotation vector (the rotation R becomes exp(log R + n)) before its
  /// ema.
  void ApplyShaped(
      mochi::Span<float const> action,
      int step,
      mochi::Span<mochi::real const> current,
      std::vector<mochi::real>& held,
      mochi::Span<mochi::real const> normals) const;

 private:
  void ApplyPose(
      mochi::Span<float const> action,
      mochi::Span<mochi::real const> current,
      std::vector<mochi::real>& held) const;
  /* Joint deltas from the target with each scaled value times `gain` (Params::gain); returns how
     many values its bounds moved. */
  int ApplyGained(
      mochi::Span<float const> action,
      mochi::real gain,
      mochi::Span<mochi::real const> current,
      std::vector<mochi::real>& held) const;
  /* ApplyShaped for a pose delta, from the current pose or from the held target. */
  void ApplyShapedPose(
      mochi::Span<float const> action,
      mochi::Span<mochi::real const> current,
      std::vector<mochi::real>& held,
      mochi::Span<mochi::real const> normals) const;
  /* `action`, or with Params::square its values' signed squares, written to `squared`. */
  [[nodiscard]] mochi::Span<float const> Mapped(
      mochi::Span<float const> action,
      std::vector<float>& squared) const;
  /* Action value `a`, the slice's `i`-th, clipped to [-clip, clip] or [-clipEach[i], clipEach[i]].
   */
  [[nodiscard]] mochi::real Clipped(float a, std::size_t i) const;
  /* The offset output's values now (Params::offsetOutput), empty without one. */
  [[nodiscard]] mochi::Span<float const> OffsetOutput() const;
  /* An absolute slice's offset of input value `i`: `output`'s value, else Params::offset's. */
  [[nodiscard]] mochi::real Offset(mochi::Span<float const> output, std::size_t i) const;
  /* An absolute closure in closureMode Binary or Signed (the offset unused), clamped to [0, 1]. */
  void ApplyClosureMode(mochi::Span<float const> action, std::vector<mochi::real>& held) const;

  Params const _p;
};

} // namespace superdex::lab
