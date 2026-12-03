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

#include <mochi_core/utils/log.h>

#include <cstdint>

namespace mochi {

/// Identifies a callback added with @ref AddLogBroadcastCallback. Zero is invalid.
struct LogBroadcastHandle {
  uint64_t value = 0;
};

/**
 * @brief Add a callback that receives a copy of every log message.
 *
 * @details Broadcast callbacks run before the main logging function set by @ref SetLogCallback,
 * in no particular order. Unlike that function, they cannot intercept messages, so any number of
 * callbacks can coexist without interfering with each other or with the main logging function.
 *
 * Like the main logging function, broadcast callbacks run without any logging lock held, so they
 * can run concurrently on different threads and must be thread safe. They must not throw, because
 * an exception skips the remaining callbacks and the main logging function.
 *
 * @param[in] fn Function to call for each message. If empty, nothing is added.
 *
 * @return Handle to pass to @ref RemoveLogBroadcastCallback, or an invalid handle if fn is empty.
 *
 * @note Each executable or shared library has its own logging state, so the callback only
 * receives messages logged by code in the same module as the caller.
 */
[[nodiscard]] LogBroadcastHandle AddLogBroadcastCallback(LogFn fn);

/**
 * @brief Remove a callback added with @ref AddLogBroadcastCallback.
 *
 * @details When this returns, the callback is not running on any thread, will never be called
 * again, and has been destroyed.
 *
 * @param[in] handle Handle of the callback to remove. Invalid or already-removed handles are
 * ignored.
 *
 * @warning This waits for invocations of the callback on other threads to return, so do not call
 * it while holding a lock that the callback may acquire. It must not be called from inside a
 * broadcast callback, which would wait for itself.
 */
void RemoveLogBroadcastCallback(LogBroadcastHandle handle);

} // namespace mochi
