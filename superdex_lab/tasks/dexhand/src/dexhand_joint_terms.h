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

/// Registers the dexterous-hand family's joint terms:
/// - `joint_pos_hinge_penalty` {"joints", "indices", "below"}: Σ_i max(below − q_i, 0)² over the
///   values `indices` (0-based; all when empty) of the group's joint positions `<joints>.joints`
///   (rad), e.g. the finger MCP flexion joints past a hyperextension threshold. 0 for every joint
///   at or above `below`, so a pose inside the range costs nothing.
void RegisterDexhandJointTerms(LabKinds& kinds);

} // namespace superdex::lab
