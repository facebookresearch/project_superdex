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

#include <mimalloc.h>

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <memory>
#include <new>
#include <string>
#include <vector>

namespace {

struct alignas(256) Overaligned {
  std::array<char, 256> bytes{};
};

class SuperdexLabAllocatorTest : public testing::Test {
 protected:
  void SetUp() override {
    if (!SUPERDEX_LAB_USE_MIMALLOC) {
      GTEST_SKIP() << "SUPERDEX_LAB_USE_MIMALLOC is 0";
    }
  }
};

} // namespace

TEST_F(SuperdexLabAllocatorTest, OperatorNewAllocatesFromMimalloc) {
  auto const single = std::make_unique<int>(7);
  auto const array = std::make_unique<double[]>(1000);
  std::vector<std::string> strings(100, std::string(64, 'x'));

  EXPECT_TRUE(mi_is_in_heap_region(single.get()));
  EXPECT_TRUE(mi_is_in_heap_region(array.get()));
  EXPECT_TRUE(mi_is_in_heap_region(strings.data()));
  EXPECT_TRUE(mi_is_in_heap_region(strings.back().data()));
}

TEST_F(SuperdexLabAllocatorTest, OveralignedNewIsAlignedAndFromMimalloc) {
  auto const object = std::make_unique<Overaligned>();
  auto const objects = std::make_unique<Overaligned[]>(9);

  EXPECT_EQ(reinterpret_cast<std::uintptr_t>(object.get()) % alignof(Overaligned), 0u);
  EXPECT_EQ(reinterpret_cast<std::uintptr_t>(objects.get()) % alignof(Overaligned), 0u);
  EXPECT_TRUE(mi_is_in_heap_region(object.get()));
  EXPECT_TRUE(mi_is_in_heap_region(objects.get()));
}

TEST_F(SuperdexLabAllocatorTest, NothrowNewAllocatesFromMimalloc) {
  int* const value = new (std::nothrow) int(3);
  auto* const object = new (std::nothrow) Overaligned;

  ASSERT_NE(value, nullptr);
  ASSERT_NE(object, nullptr);
  EXPECT_TRUE(mi_is_in_heap_region(value));
  EXPECT_TRUE(mi_is_in_heap_region(object));
  delete value;
  delete object;
}
