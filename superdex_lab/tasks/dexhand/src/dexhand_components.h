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

namespace superdex::lab {

class LabKinds;

/// Registers the dexterous-hand family's components (see ComponentKind). Positions are in the env's
/// base frame; `objects` name task objects, read through `<object>.translation_from_base`.
///
/// - `pair_spin` {"objects": [2 names], "maxRate" (rad/s), "dropRadius" (m), "dropBelow" (m), all
///   required; mjlab_hand's values are 6, 0.12 and 0.06; optional "minPlanarSeparation" (m, at
///   least 0, default 0); optional "directionBalanceMax" (at least 1) and "directionBalanceDecay"
///   (in [0, 1), default 0.9, only with directionBalanceMax); optional "stackedPlanar" (m, above 0)
///   and "stackedVertical" (m, at least 0), both or neither}: mjlab_hand's Baoding command
///   (`palm_tasks.py`, SpinCommand). Reset draws the spin direction (+1 counter-clockwise about the
///   palm normal, -1 clockwise, each with probability 1/2), takes the palm normal as the direction
///   against the scene's gravity
///   (`gravity_from_base`) and the rest point as the objects' centroid; after a reset settle
///   (`resetSettleSteps`), Settled takes the rest point and heading again from the settled
///   objects. Sense measures the step's turn of the heading from the first object to the second in
///   the palm plane (wrapped to [-pi, pi)). Outputs: `direction`; `rate` (rad/s: the turn in the
///   commanded direction over the control step, clamped to [-maxRate, maxRate]); `guarded_rate`
///   (`rate` while the two objects are at least minPlanarSeparation apart in the palm plane, else
///   0; equal to `rate` when minPlanarSeparation is unset, not in mjlab_hand); `balanced_rate`
///   (`guarded_rate` times the episode's balance factor: each env keeps, per direction, a moving
///   average (decay directionBalanceDecay per episode) of its episodes' mean guarded_rate, and the
///   factor is (the other direction's average + 0.1) / (this direction's + 0.1), each average
///   floored at 0, clamped to [1, directionBalanceMax]; 1 until the env has seen both directions,
///   and always 1 when directionBalanceMax is unset; not in mjlab_hand); `stacked` (1 while the two
///   objects are less than stackedPlanar apart in the palm plane and at least stackedVertical apart
///   along the palm normal, else 0; always 0 when unset; not in mjlab_hand); `turns` (the
///   episode's signed turns so far, in the commanded direction); `center_distance` (m, from the
///   centroid to the rest point);
///   `dropped` (1 when an object lies more than dropRadius from the rest point in the palm plane or
///   more than dropBelow below it, else 0); `relative_positions` (each object's position less the
///   rest point, 6 values); `rest` (a pose output: the rest point, oriented by the palm frame: x in
///   the palm plane, y = z cross x, z the palm normal); `indicator` (a pose output 6
///   cm above the rest point whose z axis is the commanded spin axis by the right-hand rule, for
///   clips). Deviations from mjlab_hand: the step's turn is measured in Sense, after the step's
///   physics, where mjlab's command term measures it in its compute, after the step's rewards (its
///   rewards read the turn of the step before); the rest point is the objects' centroid at the
///   start (mjlab's cup point, 4 mm below it).
void RegisterDexhandComponents(LabKinds& kinds);

} // namespace superdex::lab
