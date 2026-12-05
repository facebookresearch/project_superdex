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

#include <superdex_lab/lab_kinds.h>
#include <superdex_lab/standard_kinds.h>

namespace superdex::lab::test {

/// The kinds the lab's binaries register (RegisterStandardKinds).
inline LabKinds const& AllKinds() {
  static LabKinds const kinds = [] {
    LabKinds all;
    RegisterStandardKinds(all);
    return all;
  }();
  return kinds;
}

} // namespace superdex::lab::test
