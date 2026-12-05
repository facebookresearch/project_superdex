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

/* Pinocchio headers do not build cleanly under the arvr warning set. Wrap every Pinocchio
 * include in these macros so the suppression never reaches this library's own code. */
#define SUPERDEX_CONTROL_PINOCCHIO_INCLUDES_BEGIN                               \
  _Pragma("GCC diagnostic push") _Pragma("GCC diagnostic ignored \"-Wshadow\"") \
      _Pragma("GCC diagnostic ignored \"-Wundef\"")                             \
          _Pragma("GCC diagnostic ignored \"-Wnon-virtual-dtor\"")              \
              _Pragma("GCC diagnostic ignored \"-Wunused-parameter\"")          \
                  _Pragma("GCC diagnostic ignored \"-Wunused-variable\"")

#define SUPERDEX_CONTROL_PINOCCHIO_INCLUDES_END _Pragma("GCC diagnostic pop")
