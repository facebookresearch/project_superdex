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

#include <superdex_physics.h>

#include <mochi_core/utils/span.h>

namespace superdex::robotics {

/* @brief A controller that reads each joint's position with a measurement offset, as an encoder
 * offset does: it sees the true position plus the offset (0 until set). The lab's
 * `dr/robot/joint_encoder_offset` sets it. Implemented by the OSC SDC controllers and
 * ControllerOscV3 (JSC_V3, OSC_V3). */
class MOCHI_API JointMeasurementOffsets {
 public:
  /* @brief Sets the offset of each DOF in @p dofs (actor DOF indices), one value per DOF. */
  virtual void
  SetMeasurementOffsets(Span<int const> dofs, Span<real const> offsets, superdex::Error& error) = 0;

 protected:
  JointMeasurementOffsets() = default;
  JointMeasurementOffsets(JointMeasurementOffsets const&) = default;
  JointMeasurementOffsets(JointMeasurementOffsets&&) = default;
  JointMeasurementOffsets& operator=(JointMeasurementOffsets const&) = default;
  JointMeasurementOffsets& operator=(JointMeasurementOffsets&&) = default;
  ~JointMeasurementOffsets() = default;
};

} // namespace superdex::robotics
