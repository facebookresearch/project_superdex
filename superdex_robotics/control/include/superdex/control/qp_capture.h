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

#include <superdex/control/acceleration_qp.h>
#include <superdex/control/status.h>

#include <optional>
#include <string>
#include <string_view>

namespace superdex::control {

/* @brief One AccelerationQp solve with everything needed to repeat it offline: the configuration,
 * the input, the warm start the solver held before the solve, and the recorded outcome. */
struct QpCapture {
  explicit QpCapture(QpDimensions dimensions);

  /* Controller time [s] of the solve. */
  double time = 0.0;
  QpConfig config;
  QpInput input;
  QpWarmStart warmStart;
  Status status = Status::Ok;
  /* The recorded solution; meaningful only when status is Ok. */
  QpOutput output;
};

/* @brief Writes one whitespace-separated, versioned text record that starts with
 * kQpCaptureMagic and ends with " end". Doubles round-trip exactly. */
[[nodiscard]] std::string SerializeQpCapture(QpCapture const& capture);

/* @brief Parses a record written by SerializeQpCapture. Returns nullopt and sets error when the
 * record is malformed or from an unsupported version. */
[[nodiscard]] std::optional<QpCapture> DeserializeQpCapture(
    std::string_view record,
    std::string& error);

/* @brief Repeats the captured solve on a freshly configured solver with the captured warm start.
 * Returns the solve status; output holds the solution when it is Ok and the diagnostics always. */
[[nodiscard]] Status ReplayQpCapture(QpCapture const& capture, QpOutput& output);

/* @brief True when a replay reproduces the capture exactly: the same status and solver diagnostics
 * (quality, iterations, residuals) and, for an accepted solve, the same acceleration and effort. */
[[nodiscard]] bool
ReproducesQpCapture(QpCapture const& capture, Status status, QpOutput const& output);

inline constexpr std::string_view kQpCaptureMagic = "superdex_qp_capture";

} // namespace superdex::control
