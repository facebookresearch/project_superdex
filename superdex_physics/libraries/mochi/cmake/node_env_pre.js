/**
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

// getenv() in the module reads Emscripten's ENV, not the host environment. Copy the host's before
// main() so programs see variables like MOCHI_ASSETS_PATH and gtest sees TPX's GTEST_* variables.
Module['preRun'] = [].concat(Module['preRun'] || [], () =>
  Object.assign(ENV, process.env),
);
