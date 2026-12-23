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

#include <mochi_physics/cpp_api/mochi_handle.h>
#include <mochi_physics/utils/mochi_prefab.h>

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <type_traits>
#include <unordered_set>
#include <utility>

namespace mochi {
namespace {

// A handle is its 64-bit value: the C API and the bindings pass it by value.
static_assert(sizeof(Handle) == sizeof(uint64_t));
static_assert(sizeof(SceneHandle) == sizeof(Handle));
static_assert(sizeof(ShapeHandle) > sizeof(Handle)); // The private cleanup token.
static_assert(std::is_trivially_copyable_v<SceneHandle>);

// A derived handle inherits the explicit constructor of Handle.
static_assert(std::is_constructible_v<SceneHandle, uint64_t>);
static_assert(!std::is_convertible_v<uint64_t, SceneHandle>);
static_assert(std::is_default_constructible_v<ShapeHandle>);

// PrefabHandle is a std::shared_ptr that can be assigned a shared_ptr or nullptr, but
// nullptr does not convert to it, so `handle = nullptr` is not ambiguous.
static_assert(std::is_base_of_v<std::shared_ptr<prefab::ScenePrefab>, PrefabHandle>);
static_assert(std::is_assignable_v<PrefabHandle&, std::nullptr_t>);
static_assert(std::is_assignable_v<PrefabHandle&, std::shared_ptr<prefab::ScenePrefab>>);
static_assert(!std::is_convertible_v<std::nullptr_t, PrefabHandle>);
static_assert(std::is_default_constructible_v<PrefabHandle>);

TEST(MochiHandleTest, ComparesAndHashesByValue) {
  SceneHandle const a(1);
  SceneHandle const b(2);
  EXPECT_TRUE(a.IsValid());
  EXPECT_FALSE(SceneHandle{}.IsValid());
  EXPECT_EQ(a, SceneHandle(1));
  EXPECT_NE(a, b);
  EXPECT_LT(a, b);
  std::unordered_set<SceneHandle> const set = {a, b, SceneHandle(1)};
  EXPECT_EQ(set.size(), 2);
  EXPECT_EQ(std::hash<SceneHandle>{}(a), std::hash<Handle>{}(Handle(1)));
}

TEST(MochiHandleTest, PrefabHandleSharesOwnership) {
  PrefabHandle handle;
  EXPECT_EQ(handle, nullptr);
  auto const prefab = std::make_shared<prefab::ScenePrefab>();
  handle = prefab;
  EXPECT_EQ(handle.get(), prefab.get());
  EXPECT_EQ(prefab.use_count(), 2);
  PrefabHandle const copy = handle;
  EXPECT_EQ(prefab.use_count(), 3);
  handle = nullptr;
  EXPECT_EQ(handle, nullptr);
  EXPECT_EQ(copy.get(), prefab.get());
}

} // namespace
} // namespace mochi
