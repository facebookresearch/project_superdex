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

#include <cstdint>
#include <string>
#include <vector>

namespace superdex::lab {

/* Limits Mochi warnings repeated from one site (source file and line), such as the Newton solver's
   "Solution explosion" on every step of a diverging env: from now on each site prints its first
   `repeats` warnings through the log callback set before and counts the rest, for
   TakeSuppressedLogs. Each call starts the printed counts again. 0 (or less) prints every warning
   again and restores the callback that was set when the limit was first applied, even if another
   was set since. Other channels always print. It covers the warnings of this library and of the
   Mochi physics library, which in a shared build logs through its own callback. */
void LimitLogRepeats(int repeats);

/* A site's warnings counted, not printed, since the last TakeSuppressedLogs. */
struct SuppressedLogs {
  std::string file;
  int line = 0;
  int64_t count = 0;
  /* The last of them. */
  std::string message;
};

/* The sites whose warnings were counted since the last call, by file and line; their counts then
   start again from 0. */
[[nodiscard]] std::vector<SuppressedLogs> TakeSuppressedLogs();

} // namespace superdex::lab
