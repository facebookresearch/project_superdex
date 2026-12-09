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

// Recorded episodes (.rrd) to a replay bundle (see README.md).

#include <superdex_replay/bundle.h>

#include <string>
#include <vector>

namespace superdex::replay {

struct ExportOptions {
  /* Episodes recorded with superdex_recorder's PhysicsRecorder, played in this order. */
  std::vector<std::string> recordings;
  std::string out;
  /* The SuperDex folder, which recorded render models are relative to (see FindSuperdexRoot). */
  std::string superdexRoot;
  /* A JSON file of shots: follow shots or framing specs (see README.md); empty for one wide shot.
   */
  std::string shotsFile;
  /* Samples at most this often [Hz]: each kept sample at least 1 / maxRateHz after the one before
   * (within 0.1 ms), so 100 or 200 Hz physics plays at 50 Hz. 0 keeps every recorded transform
   * row. */
  double maxRateHz = 60.0;
};

/* @brief Writes the bundle of @p options' recordings into options.out, and in @p outSummary its
 * size and a line per body it cannot draw. Fails on a recording with no transforms under world/,
 * on recordings that hold or draw their bodies differently, and on a render model it cannot read.
 */
bool Export(ExportOptions const& options, std::string& outSummary, std::string& outError);

} // namespace superdex::replay
