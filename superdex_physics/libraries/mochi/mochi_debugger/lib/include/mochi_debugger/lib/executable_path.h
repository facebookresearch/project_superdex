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

#include <mochi_core/utils/error.h>
#include <mochi_core/utils/span.h>

#include <string>
#include <string_view>

namespace mochi::dbg {

/// Whether the executable's file name is buck or buck2, optionally with `.exe`.
[[nodiscard]] bool IsBuckExecutable(std::string_view executable);

/// Return why a Buck command cannot launch a debuggable target, or empty if it can.
[[nodiscard]] std::string_view BuckRunCommandError(Span<std::string const> args);

/// Resolve a bare executable name in the current directory, then on PATH.
/// Explicit paths are passed through for the process launcher to validate.
[[nodiscard]] std::string ResolveLaunchExecutable(std::string const& executable, Error& error);

} // namespace mochi::dbg
