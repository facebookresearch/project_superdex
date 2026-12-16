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

#include <mochi_core/mochi_init.h>
#include <mochi_core/test/mochi_test_helpers.hpp>
#include <mochi_core/utils/log.h>

#include <cstring>

int main(int argc, char** argv) {
  mochi::Initialize();
  mochi::test::InitUnitTest(argc, argv);
#if !MOCHI_USE_DOUBLE_PRECISION
  // Single-precision builds warn once that gradients are unreliable. These tests run single
  // precision on purpose, so that warning must not fail them. Every other warning still does.
  mochi::LogFn const testLog = mochi::GetLogCallback();
  mochi::SetLogCallback(
      [testLog](mochi::LogChannel channel, char const* msg, char const* file, int line) {
        if (channel != mochi::LogChannel::Warning ||
            std::strstr(msg, "Gradients are unreliable in single precision") == nullptr) {
          testLog(channel, msg, file, line);
        }
      });
#endif
  int exitCode = RUN_ALL_TESTS();
  mochi::ShutDown();
  return exitCode;
}
