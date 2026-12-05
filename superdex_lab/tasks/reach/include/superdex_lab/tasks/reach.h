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

/// Registers the reach family's kinds: the scripted policies "reachDls", the scripted Reach
/// expert (damped least squares on the TCP's position Jacobian, as joint steps; see
/// ReachExpertConfig for its params), "reachTcp", its pose-delta form for an OSC arm (see
/// ReachTcpExpertConfig), and "poseDls", the pose-reaching tasks' reference (damped least squares
/// on the TCP's full Jacobian, as joint deltas from the target; see PoseExpertConfig).
void RegisterReachKinds(LabKinds& kinds);

} // namespace superdex::lab
