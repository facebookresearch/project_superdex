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

/// superdex_pose_pools' command line, argv[0] being the program's name (see
/// src/pose_pools_cli.cpp for the flags): builds a lab's pose pools into OUT_DIR and prints one
/// JSON line with their FNV-1a hashes. Returns the exit code: 0, 1 on failure, 2 for bad flags.
[[nodiscard]] int RunPosePools(int argc, char const* const* argv);

} // namespace superdex::lab
