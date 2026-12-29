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

#include <mochi_core/test/mochi_test_helpers.h>
#include <mochi_core/utils/reflection.h>
#include <mochi_physics/src/mochi_attributes.h>
#include <mochi_physics/src/mochi_capture.h>
#include <mochi_physics/src/mochi_common_components.h> // For CActorInfo (used for JSON only)
#include <mochi_physics/src/mochi_compound.h>
#include <mochi_physics/src/mochi_contact_anchors.h>
#include <mochi_physics/src/mochi_ecs_registry.h>
#include <mochi_physics/src/mochi_island.h>
#include <mochi_physics/src/mochi_sleep.h>

#include <algorithm>
#include <cctype>
#include <string>
#include <type_traits>

using namespace mochi;
using namespace mochi::capture;

namespace mochi::attribute {
namespace {

//----------------------------------------------------------------------------------------
// Test Attributes (used to test RestorePartialState)
//----------------------------------------------------------------------------------------

struct TestAttributeA : Attribute {
  MOCHI_STRUCT_WITH_BASE(mochi::attribute::TestAttributeA, mochi::Attribute);
};

struct TestAttributeB : Attribute {
  MOCHI_STRUCT_WITH_BASE(mochi::attribute::TestAttributeB, mochi::Attribute);
};

} // namespace
} // namespace mochi::attribute

namespace mochi_capture_test {
namespace {

//----------------------------------------------------------------------------------------
// ECS Test Components
//----------------------------------------------------------------------------------------

// ECS component with trivial data.
struct CComponentA : NoCopy {
  float fval{};
  int32_t ival{};

  MOCHI_STRUCT_BEGIN(mochi_capture_test::CComponentA);
  MOCHI_ATTRIBUTE(CaptureState)
  MOCHI_ATTRIBUTE(CaptureStateCtx)
  MOCHI_ATTRIBUTE(TestAttributeA)
  MOCHI_FIELD(fval);
  MOCHI_FIELD(ival);
  MOCHI_STRUCT_END();
};
static_assert(sizeof(CComponentA) == 8);
static_assert(std::is_trivially_copyable_v<CComponentA>);

// ECS component with non-trivial data.
struct CComponentB : NoCopy {
  int32_t ival{};
  DynamicArray<std::string> strings;

  MOCHI_STRUCT_BEGIN(mochi_capture_test::CComponentB);
  MOCHI_ATTRIBUTE(CaptureState)
  MOCHI_ATTRIBUTE(CaptureStateCtx)
  MOCHI_ATTRIBUTE(TestAttributeB)
  MOCHI_FIELD(ival)
  MOCHI_FIELD(strings)
  MOCHI_STRUCT_END()
};
static_assert(!std::is_trivially_copyable_v<CComponentB>);

// ECS component with both TestAttriuteA and TestAttributeB
struct CComponentAB : NoCopy {
  int32_t ival{};

  MOCHI_STRUCT_BEGIN(mochi_capture_test::CComponentAB)
  MOCHI_ATTRIBUTE(CaptureState)
  MOCHI_ATTRIBUTE(CaptureStateCtx)
  MOCHI_ATTRIBUTE(TestAttributeA)
  MOCHI_ATTRIBUTE(TestAttributeB)
  MOCHI_FIELD(ival)
  MOCHI_STRUCT_END()
};

// ECS component with some padding bytes, not owned by any reflection field.
struct CComponentWithPadding {
  double dval{}; // 8 byte alignment
  int32_t ival{}; // 4 byte alignment

  // If you deleted this variable, it would not change the size of the struct.
  // It must round up 16 bytes because of the 8-byte alignment requirement.
  int32_t padding{};

  MOCHI_STRUCT_BEGIN(mochi_capture_test::CComponentWithPadding);
  MOCHI_ATTRIBUTE(CaptureState) MOCHI_ATTRIBUTE(CaptureStateCtx);
  MOCHI_FIELD(dval);
  MOCHI_FIELD(ival);
  // No MOCHI_FIELD(padding)
  MOCHI_STRUCT_END();
};
static_assert(alignof(CComponentWithPadding) == 8);
static_assert(sizeof(CComponentWithPadding) == 16);
static_assert(std::is_trivially_copyable_v<CComponentWithPadding>);

// An ECS component for which state is NOT captured
struct CNonCapturedComponent {
  int value;

  MOCHI_STRUCT_BEGIN(mochi_capture_test::CNonCapturedComponent);
  // No MOCHI_ATTRIBUTE(CaptureState)
  MOCHI_FIELD(value);
  MOCHI_STRUCT_END();
};

struct TagCaptureFilter {};

// A tag component whose set of entities is captured
struct TagCaptured {
  MOCHI_STRUCT_BEGIN(mochi_capture_test::TagCaptured);
  MOCHI_ATTRIBUTE(CaptureState);
  MOCHI_STRUCT_END();
};

struct TagCapturedOther {
  MOCHI_STRUCT_BEGIN(mochi_capture_test::TagCapturedOther);
  MOCHI_ATTRIBUTE(CaptureState);
  MOCHI_STRUCT_END();
};

struct CFilteredTrivial : NoCopy {
  int32_t value{};

  MOCHI_STRUCT_BEGIN(mochi_capture_test::CFilteredTrivial);
  MOCHI_ATTRIBUTE(CaptureState(ecs::RequiredTag<TagCaptureFilter>{}));
  MOCHI_FIELD(value);
  MOCHI_STRUCT_END();
};
static_assert(std::is_trivially_copyable_v<CFilteredTrivial>);

struct CFilteredNonTrivial : NoCopy {
  DynamicArray<std::string> values;

  MOCHI_STRUCT_BEGIN(mochi_capture_test::CFilteredNonTrivial);
  MOCHI_ATTRIBUTE(CaptureState(ecs::RequiredTag<TagCaptureFilter>{}));
  MOCHI_FIELD(values);
  MOCHI_STRUCT_END();
};
static_assert(!std::is_trivially_copyable_v<CFilteredNonTrivial>);

// Sorts before TagCaptured, so that its block is captured first.
struct CFilteredByCapturedTag : NoCopy {
  int32_t value{};

  MOCHI_STRUCT_BEGIN(mochi_capture_test::CFilteredByCapturedTag);
  MOCHI_ATTRIBUTE(CaptureState(ecs::RequiredTag<TagCaptured>{}));
  MOCHI_FIELD(value);
  MOCHI_STRUCT_END();
};

//----------------------------------------------------------------------------------------
// Test Fixture
//----------------------------------------------------------------------------------------

class MochiCapture : public testing::Test {
 public:
  void SetUp() override {
    ecs::InitializeComponentRegistryOnce(reg);
    ecs::RegisterComponent<CComponentA>(reg);
    ecs::RegisterComponent<CComponentB>(reg);
    ecs::RegisterComponent<CComponentAB>(reg);
    ecs::RegisterComponent<CComponentWithPadding>(reg);
    ecs::RegisterComponent<CNonCapturedComponent>(reg);
    ecs::RegisterComponent<TagCaptureFilter>(reg);
    ecs::RegisterComponent<TagCaptured>(reg);
    ecs::RegisterComponent<TagCapturedOther>(reg);
    ecs::RegisterComponent<CFilteredTrivial>(reg);
    ecs::RegisterComponent<CFilteredNonTrivial>(reg);
    ecs::RegisterComponent<CFilteredByCapturedTag>(reg);
    ecs::RegisterComponent<CActorInfo>(reg);
    ecs::RegisterComponent<CFrictionAnchors<AnchorSet::Active>>(reg);
    ecs::RegisterComponent<CFrictionAnchors<AnchorSet::Pending>>(reg);
    ecs::RegisterComponent<CWakeUpRequests>(reg);
    reg.set<CWakeUpRequests>();
    compound::InitializeOnce(reg);
    ecs::RegisterComponent<TagIslandCompositionChanged>(reg);
    ecs::RegisterComponent<CIslandMembers>(reg);
    ecs::RegisterComponent<CIslandDescendants>(reg);
    ecs::RegisterComponent<CIslandSleepState>(reg);
    ecs::RegisterComponent<TagWakeUp>(reg);
    ecs::RegisterComponent<TagActorIsAwake>(reg);
    capture::InitializeOnce(reg);
    ecs::FinalizeComponentRegistration(reg);
  }

  ecs::Registry reg;
};

} // namespace
} // namespace mochi_capture_test
using namespace mochi_capture_test;

//----------------------------------------------------------------------------------------
// Test Cases
//----------------------------------------------------------------------------------------

TEST_F(MochiCapture, ComponentTypeInfo) {
  // Verify that our components have the reflection properties we intended
  EXPECT_TRUE(SReflect::GetTypeInfo<CComponentA>().IsMemCopySafe());
  EXPECT_FALSE(SReflect::GetTypeInfo<CComponentB>().IsMemCopySafe());
}

TEST_F(MochiCapture, Empty) {
  // Capture a scene with nothing in it.
  DynamicArray<uint8_t> state0, state1;
  CaptureState(reg, state0, test::ExpectOK{});
  EXPECT_NE(0, state0.size()); // Still has a header and footer
  CaptureState(reg, state1, test::ExpectOK{});
  EXPECT_EQ(state0.size(), state1.size());
  RestoreState(reg, state0, test::ExpectOK{});
  RestoreState(reg, state1, test::ExpectOK{});
  EXPECT_TRUE(IsEqualState(reg, state0, state1));
}

TEST_F(MochiCapture, TrivialCtxComponent) {
  DynamicArray<uint8_t> emptyState, state0, state1, state2;
  CaptureState(reg, emptyState, test::ExpectOK{});

  // Set a global context component and capture
  auto& compA = reg.set<CComponentA>();
  compA.fval = 1.23f;
  compA.ival = 42;
  CaptureState(reg, state0, test::ExpectOK{});
  EXPECT_NE(0, state0.size());
  EXPECT_FALSE(IsEqualState(reg, emptyState, state0));

  // Change the values and capture again
  compA.fval = 2.34f;
  compA.ival = 7;
  CaptureState(reg, state1, test::ExpectOK{});
  EXPECT_NE(0, state1.size());
  EXPECT_FALSE(IsEqualState(reg, emptyState, state1));
  EXPECT_FALSE(IsEqualState(reg, state0, state1));

  // Restore state0
  RestoreState(reg, state0, test::ExpectOK{});
  EXPECT_EQ(1.23f, compA.fval);
  EXPECT_EQ(42, compA.ival);

  // Restore state1
  RestoreState(reg, state1, test::ExpectOK{});
  EXPECT_EQ(2.34f, compA.fval);
  EXPECT_EQ(7, compA.ival);

  // Set a global context component that will NOT get captured.
  reg.set<CNonCapturedComponent>();

  // Capture state2 (same as state1 because CNonCapturedComponent doesn't count)
  CaptureState(reg, state2, test::ExpectOK{});
  EXPECT_EQ(state1.size(), state2.size());
  EXPECT_FALSE(IsEqualState(reg, emptyState, state2));
  EXPECT_FALSE(IsEqualState(reg, state0, state2));
  EXPECT_TRUE(IsEqualState(reg, state1, state2));
}

TEST_F(MochiCapture, NonTrivialCtxComponent) {
  DynamicArray<uint8_t> emptyState, state0, state1, state2;
  CaptureState(reg, emptyState, test::ExpectOK{});

  // Set a global context component and capture
  auto& compB = reg.set<CComponentB>();
  compB.strings = {"one", "two"};
  CaptureState(reg, state0, test::ExpectOK{});
  EXPECT_NE(0, state0.size());
  EXPECT_FALSE(IsEqualState(reg, emptyState, state0));

  // Change the values and capture again
  compB.strings = {"three", "four"};
  CaptureState(reg, state1, test::ExpectOK{});
  EXPECT_NE(0, state1.size());
  EXPECT_FALSE(IsEqualState(reg, emptyState, state1));
  EXPECT_FALSE(IsEqualState(reg, state0, state1));

  // Restore state0
  RestoreState(reg, state0, test::ExpectOK{});
  EXPECT_EQ(compB.strings, (DynamicArray<std::string>{"one", "two"}));

  // Restore state1
  RestoreState(reg, state1, test::ExpectOK{});
  EXPECT_EQ(compB.strings, (DynamicArray<std::string>{"three", "four"}));

  // Set a global context component that will NOT get captured.
  reg.set<CNonCapturedComponent>();

  // Capture state2 (same as state1 because CNonCapturedComponent doesn't count)
  CaptureState(reg, state2, test::ExpectOK{});
  EXPECT_EQ(state1.size(), state2.size());
  EXPECT_FALSE(IsEqualState(reg, emptyState, state2));
  EXPECT_FALSE(IsEqualState(reg, state0, state2));
  EXPECT_TRUE(IsEqualState(reg, state1, state2));
}

TEST_F(MochiCapture, TrivialEntityComponents) {
  DynamicArray<uint8_t> emptyState, state0, state1, state2;
  CaptureState(reg, emptyState, test::ExpectOK{});

  // Create a few entities
  DynamicArray<entt::entity> entities = {reg.create(), reg.create(), reg.create(), reg.create()};

  // Emplace a component on half of them
  auto& compA0 = reg.emplace<CComponentA>(entities[0]);
  compA0.fval = 1.23f;
  compA0.ival = 4;
  auto& compA2 = reg.emplace<CComponentA>(entities[2]);
  compA2.fval = 5.67f;
  compA2.ival = 8;
  CaptureState(reg, state0, test::ExpectOK{});
  EXPECT_NE(0, state0.size());
  EXPECT_FALSE(IsEqualState(reg, emptyState, state0));

  // Change the values and capture again
  compA0.fval = 1.11;
  compA2.fval = 2.22;
  CaptureState(reg, state1, test::ExpectOK{});
  EXPECT_NE(0, state1.size());
  EXPECT_FALSE(IsEqualState(reg, emptyState, state1));
  EXPECT_FALSE(IsEqualState(reg, state0, state1));

  // Restore state0
  RestoreState(reg, state0, test::ExpectOK{});
  EXPECT_EQ(1.23f, compA0.fval);
  EXPECT_EQ(4, compA0.ival);
  EXPECT_EQ(5.67f, compA2.fval);
  EXPECT_EQ(8, compA2.ival);

  // Restore state1
  RestoreState(reg, state1, test::ExpectOK{});
  EXPECT_EQ(1.11f, compA0.fval);
  EXPECT_EQ(4, compA0.ival);
  EXPECT_EQ(2.22f, compA2.fval);
  EXPECT_EQ(8, compA2.ival);

  // Emplace a component that will NOT get captured.
  for (auto e : entities) {
    reg.emplace<CNonCapturedComponent>(e);
  }

  // Capture state2 (same as state1 because CNonCapturedComponent doesn't count)
  CaptureState(reg, state2, test::ExpectOK{});
  EXPECT_EQ(state1.size(), state2.size());
  EXPECT_FALSE(IsEqualState(reg, emptyState, state2));
  EXPECT_FALSE(IsEqualState(reg, state0, state2));
  EXPECT_TRUE(IsEqualState(reg, state1, state2));

  // Destroy the entities
  for (auto e : entities) {
    reg.destroy(e);
  }
}

TEST_F(MochiCapture, NonTrivialEntityComponents) {
  DynamicArray<uint8_t> emptyState, state0, state1, state2;
  CaptureState(reg, emptyState, test::ExpectOK{});

  // Create a few entities
  DynamicArray<entt::entity> entities = {reg.create(), reg.create(), reg.create(), reg.create()};

  // Emplace a component on half of them
  auto& compB0 = reg.emplace<CComponentB>(entities[0]);
  compB0.strings = {"one"};
  auto& compB2 = reg.emplace<CComponentB>(entities[2]);
  compB2.strings = {"two"};
  CaptureState(reg, state0, test::ExpectOK{});
  EXPECT_NE(0, state0.size());
  EXPECT_FALSE(IsEqualState(reg, emptyState, state0));

  // Change the values and capture again
  compB0.strings = {"one", "again"};
  compB2.strings = {"new thing"};
  CaptureState(reg, state1, test::ExpectOK{});
  EXPECT_NE(0, state1.size());
  EXPECT_FALSE(IsEqualState(reg, emptyState, state1));
  EXPECT_FALSE(IsEqualState(reg, state0, state1));

  // Restore state0
  RestoreState(reg, state0, test::ExpectOK{});
  EXPECT_EQ((DynamicArray<std::string>{"one"}), compB0.strings);
  EXPECT_EQ((DynamicArray<std::string>{"two"}), compB2.strings);

  // Restore state1
  RestoreState(reg, state1, test::ExpectOK{});
  EXPECT_EQ((DynamicArray<std::string>{"one", "again"}), compB0.strings);
  EXPECT_EQ((DynamicArray<std::string>{"new thing"}), compB2.strings);

  // Emplace a component that will NOT get captured.
  for (auto e : entities) {
    reg.emplace<CNonCapturedComponent>(e);
  }

  // Capture state2 (same as state1 because CNonCapturedComponent doesn't count)
  CaptureState(reg, state2, test::ExpectOK{});
  EXPECT_EQ(state1.size(), state2.size());
  EXPECT_FALSE(IsEqualState(reg, emptyState, state2));
  EXPECT_FALSE(IsEqualState(reg, state0, state2));
  EXPECT_TRUE(IsEqualState(reg, state1, state2));

  // Destroy the entities
  for (auto e : entities) {
    reg.destroy(e);
  }

  // Back to the empty state
  DynamicArray<uint8_t> emptyAgain;
  CaptureState(reg, emptyAgain, test::ExpectOK{});
  EXPECT_EQ(emptyState.size(), emptyAgain.size());
  EXPECT_TRUE(IsEqualState(reg, emptyState, emptyAgain));
}

TEST_F(MochiCapture, FilteredEntityComponents) {
  auto const excludedFirst = reg.create();
  auto const included = reg.create();
  auto const excludedLast = reg.create();
  reg.emplace<TagCaptureFilter>(included);
  reg.emplace<CFilteredTrivial>(excludedFirst).value = 10;
  reg.emplace<CFilteredTrivial>(included).value = 11;
  reg.emplace<CFilteredTrivial>(excludedLast).value = 12;
  reg.emplace<CFilteredNonTrivial>(excludedFirst).values = {"excluded first"};
  reg.emplace<CFilteredNonTrivial>(included).values = {"included"};
  reg.emplace<CFilteredNonTrivial>(excludedLast).values = {"excluded last"};

  DynamicArray<uint8_t> state;
  CaptureState(reg, state, test::ExpectOK{});

  reg.get<CFilteredTrivial>(excludedFirst).value = 100;
  reg.get<CFilteredTrivial>(included).value = 111;
  reg.get<CFilteredTrivial>(excludedLast).value = 122;
  reg.get<CFilteredNonTrivial>(excludedFirst).values = {"modified excluded first"};
  reg.get<CFilteredNonTrivial>(included).values = {"modified included"};
  reg.get<CFilteredNonTrivial>(excludedLast).values = {"modified excluded last"};
  RestoreState(reg, state, test::ExpectOK{});

  EXPECT_EQ(100, reg.get<CFilteredTrivial const>(excludedFirst).value);
  EXPECT_EQ(11, reg.get<CFilteredTrivial const>(included).value);
  EXPECT_EQ(122, reg.get<CFilteredTrivial const>(excludedLast).value);
  EXPECT_EQ(
      (DynamicArray<std::string>{"modified excluded first"}),
      reg.get<CFilteredNonTrivial const>(excludedFirst).values);
  EXPECT_EQ(
      (DynamicArray<std::string>{"included"}), reg.get<CFilteredNonTrivial const>(included).values);
  EXPECT_EQ(
      (DynamicArray<std::string>{"modified excluded last"}),
      reg.get<CFilteredNonTrivial const>(excludedLast).values);
}

TEST_F(MochiCapture, ManyFilteredEntityComponents) {
  constexpr int kCount = ENTT_PACKED_PAGE * 5 / 2;
  DynamicArray<entt::entity> entities(kCount);
  for (int i = 0; i < kCount; ++i) {
    entities[i] = reg.create();
    reg.emplace<CFilteredTrivial>(entities[i]).value = i;
    if (i % 2 == 0) {
      reg.emplace<TagCaptureFilter>(entities[i]);
    }
  }

  DynamicArray<uint8_t> state;
  CaptureState(reg, state, test::ExpectOK{});

  for (int i = 0; i < kCount; ++i) {
    reg.get<CFilteredTrivial>(entities[i]).value = i + kCount;
  }
  RestoreState(reg, state, test::ExpectOK{});

  for (int i = 0; i < kCount; ++i) {
    int const expected = i % 2 == 0 ? i : i + kCount;
    EXPECT_EQ(expected, reg.get<CFilteredTrivial const>(entities[i]).value);
  }
}

TEST_F(MochiCapture, FilteredEntityComponentsAllMatch) {
  constexpr int kCount = ENTT_PACKED_PAGE * 5 / 2;
  DynamicArray<entt::entity> entities(kCount);
  for (int i = 0; i < kCount; ++i) {
    entities[i] = reg.create();
    reg.emplace<TagCaptureFilter>(entities[i]);
    reg.emplace<CFilteredTrivial>(entities[i]).value = i;
    reg.emplace<CFilteredNonTrivial>(entities[i]).values = {std::to_string(i)};
  }

  DynamicArray<uint8_t> state;
  CaptureState(reg, state, test::ExpectOK{});

  for (int i = 0; i < kCount; ++i) {
    reg.get<CFilteredTrivial>(entities[i]).value = i + kCount;
    reg.get<CFilteredNonTrivial>(entities[i]).values = {"modified"};
  }
  RestoreState(reg, state, test::ExpectOK{});

  for (int i = 0; i < kCount; ++i) {
    EXPECT_EQ(i, reg.get<CFilteredTrivial const>(entities[i]).value);
    EXPECT_EQ(
        (DynamicArray<std::string>{std::to_string(i)}),
        reg.get<CFilteredNonTrivial const>(entities[i]).values);
  }
}

TEST_F(MochiCapture, FilteredEntityComponentsEmptyIntersection) {
  auto const entity = reg.create();
  reg.emplace<CFilteredTrivial>(entity).value = 11;
  reg.emplace<CFilteredNonTrivial>(entity).values = {"excluded"};

  DynamicArray<uint8_t> state;
  CaptureState(reg, state, test::ExpectOK{});

  reg.get<CFilteredTrivial>(entity).value = 22;
  reg.get<CFilteredNonTrivial>(entity).values = {"modified excluded"};
  RestoreState(reg, state, test::ExpectOK{});

  EXPECT_EQ(22, reg.get<CFilteredTrivial const>(entity).value);
  EXPECT_EQ(
      (DynamicArray<std::string>{"modified excluded"}),
      reg.get<CFilteredNonTrivial const>(entity).values);
}

TEST_F(MochiCapture, FilteredEntityComponentsEmptyIntersectionIgnoresLaterMatch) {
  auto const entity = reg.create();
  reg.emplace<CFilteredTrivial>(entity).value = 11;

  DynamicArray<uint8_t> state;
  CaptureState(reg, state, test::ExpectOK{});

  reg.get<CFilteredTrivial>(entity).value = 22;
  reg.emplace<TagCaptureFilter>(entity);
  RestoreState(reg, state, test::ExpectOK{});

  EXPECT_EQ(22, reg.get<CFilteredTrivial const>(entity).value);
}

TEST_F(MochiCapture, FilteredEntityComponentsMembershipMismatch) {
  auto const first = reg.create();
  auto const second = reg.create();
  reg.emplace<CFilteredTrivial>(first).value = 11;
  reg.emplace<CFilteredTrivial>(second).value = 22;
  reg.emplace<TagCaptureFilter>(first);

  DynamicArray<uint8_t> state;
  CaptureState(reg, state, test::ExpectOK{});

  reg.erase<TagCaptureFilter>(first);
  RestoreState(reg, state, test::ExpectNotOK{});

  reg.emplace<TagCaptureFilter>(second);
  RestoreState(reg, state, test::ExpectNotOK{});
}

TEST_F(MochiCapture, FilteredEntityComponentsJson) {
  auto const included = reg.create();
  reg.emplace<CActorInfo>(included, "Included", ActorType::Rigid);
  reg.emplace<CFilteredTrivial>(included).value = 11;
  reg.emplace<TagCaptureFilter>(included);

  auto const excluded = reg.create();
  reg.emplace<CActorInfo>(excluded, "Excluded", ActorType::Rigid);
  reg.emplace<CFilteredTrivial>(excluded).value = 22;

  std::string const json = CaptureStateToJson(reg, /*prettyMultiLine*/ false, test::ExpectOK{});
  EXPECT_NE(std::string::npos, json.find("Included"));
  EXPECT_EQ(std::string::npos, json.find("Excluded"));
}

TEST_F(MochiCapture, ManyEntities) {
  // Create a large number of entities with the components.
  // The component data will be split across multiple pages.
  constexpr int kCount = ENTT_PACKED_PAGE * 5 / 2; // 2.5 pages
  DynamicArray<entt::entity> entities(kCount);
  for (int i = 0; i < kCount; ++i) {
    entities[i] = reg.create();
    reg.emplace<CComponentA>(entities[i]).ival = i;
    reg.emplace<CComponentB>(entities[i]).strings.push_back(Format("%6d", i));
  }
  DynamicArray<uint8_t> state0;
  CaptureState(reg, state0, test::ExpectOK{});

  // Modify the values and capture again.
  // NOTE: We choose to keep the string lengths the same, which keeps the capture data size the
  // same. This, forces IsEqualState to compare the strings, rather than exiting early because of
  // the size mismatch.
  for (int i = 0; i < kCount; ++i) {
    reg.get<CComponentA>(entities[i]).ival = i + 1;
    reg.get<CComponentB>(entities[i]).strings[0] = Format("%6d", i + 1);
  }
  DynamicArray<uint8_t> state1;
  CaptureState(reg, state1, test::ExpectOK{});
  EXPECT_EQ(state0.size(), state1.size());
  EXPECT_FALSE(IsEqualState(reg, state0, state1));

  // Restore state0
  RestoreState(reg, state0, test::ExpectOK{});
  for (int i = 0; i < kCount; ++i) {
    EXPECT_EQ(i, reg.get<CComponentA>(entities[i]).ival);
    EXPECT_EQ(Format("%6d", i), reg.get<CComponentB>(entities[i]).strings[0]);
  }

  // Restore state1
  RestoreState(reg, state1, test::ExpectOK{});
  for (int i = 0; i < kCount; ++i) {
    EXPECT_EQ(i + 1, reg.get<CComponentA>(entities[i]).ival);
    EXPECT_EQ(Format("%6d", i + 1), reg.get<CComponentB>(entities[i]).strings[0]);
  }

  // Re-capture the same state
  DynamicArray<uint8_t> state2;
  CaptureState(reg, state2, test::ExpectOK{});
  EXPECT_EQ(state1.size(), state2.size());
  EXPECT_FALSE(IsEqualState(reg, state0, state2));
  EXPECT_TRUE(IsEqualState(reg, state1, state2));
}

TEST_F(MochiCapture, Padding) {
  // CComponentWithPadding contains padding bytes that are not part of any serialized field.
  // The whole thing can be quickly captured via memcpy, including the padding values, but those
  // values should not affect the results of IsEqualState.

  DynamicArray<entt::entity> entities{reg.create(), reg.create(), reg.create()};
  DynamicArray<CComponentWithPadding*> components(entities.size());
  for (size_t i = 0; i < entities.size(); ++i) {
    components[i] = &reg.emplace<CComponentWithPadding>(entities[i]);
    components[i]->dval = static_cast<double>(i);
    components[i]->ival = i;
    components[i]->padding = 111;
  }

  auto& ctx = reg.set<CComponentWithPadding>();
  ctx.dval = 1.23;
  ctx.ival = 42;
  ctx.padding = 222;

  DynamicArray<uint8_t> state0;
  CaptureState(reg, state0, test::ExpectOK{});

  // If we modify those padding values, the state buffers will contain different bytes, but we will
  // still consider them to be equal.
  for (auto* c : components) {
    c->padding = 333;
  }
  ctx.padding = 444;
  DynamicArray<uint8_t> state1;
  CaptureState(reg, state1, test::ExpectOK{});
  EXPECT_EQ(state0.size(), state1.size());
  EXPECT_NE(state0, state1); // Some bytes are different
  EXPECT_TRUE(IsEqualState(reg, state0, state1)); // Still "equal"
}

TEST_F(MochiCapture, MissingCtxComponent) {
  // Capture with a ctx components
  reg.set<CComponentA>();
  DynamicArray<uint8_t> state0;
  CaptureState(reg, state0, test::ExpectOK{});

  // Remove the ctx component
  reg.unset<CComponentA>();

  // Can't restore state0 without that component
  RestoreState(reg, state0, test::ExpectNotOK{});

  // If we add the component back, then it will work because the capture system can't tell the
  // difference, and doesn't care.
  reg.set<CComponentA>();
  RestoreState(reg, state0, test::ExpectOK{});

  // If we replace the component with something else, it will not work.
  reg.unset<CComponentA>();
  reg.set<CComponentB>();
  RestoreState(reg, state0, test::ExpectNotOK{});
}

TEST_F(MochiCapture, UncapturedCtxComponentRejectsRestore) {
  reg.set<CComponentA>();
  DynamicArray<uint8_t> state;
  CaptureState(reg, state, test::ExpectOK{});
  reg.set<CComponentB>();

  RestoreState(reg, state, test::ExpectNotOK{});
}

TEST_F(MochiCapture, ExcludedCtxCompositionChanges) {
  reg.set<CComponentA>().ival = 10;
  reg.set<CComponentB>().ival = 20;
  DynamicArray<uint8_t> state;
  CaptureState(reg, state, test::ExpectOK{});
  reg.unset<CComponentA>();
  reg.ctx<CComponentB>().ival = 30;
  reg.set<CComponentAB>().ival = 40;
  DynamicArray<SReflect::TypeId> const excluded{attribute::TestAttributeA::GetTypeId()};

  RestorePartialState(reg, state, MakeConstSpan(excluded), test::ExpectOK{});
  EXPECT_EQ(20, reg.ctx<CComponentB const>().ival);
  EXPECT_EQ(40, reg.ctx<CComponentAB const>().ival);
}

// Returns the entities with the tag, in storage order.
[[nodiscard]] static DynamicArray<entt::entity> GetTagged(entt::registry const& reg) {
  auto const& tagged = reg.storage<TagCaptured>();
  DynamicArray<entt::entity> entities;
  entities.assign(tagged.data(), tagged.data() + tagged.size());
  return entities;
}

TEST_F(MochiCapture, TagComponents) {
  DynamicArray<entt::entity> entities = {reg.create(), reg.create(), reg.create(), reg.create()};
  DynamicArray<uint8_t> untagged;
  CaptureState(reg, untagged, test::ExpectOK{});

  // Tag out of creation order, so that storage order is not entity order.
  reg.emplace<TagCaptured>(entities[2]);
  reg.emplace<TagCaptured>(entities[0]);
  reg.emplace<TagCaptured>(entities[3]);
  DynamicArray<entt::entity> const tagged = GetTagged(reg);
  DynamicArray<uint8_t> state;
  CaptureState(reg, state, test::ExpectOK{});
  EXPECT_FALSE(IsEqualState(reg, untagged, state));

  // Removing from the middle moves the last entity into the gap, which changes the order.
  reg.remove<TagCaptured>(entities[2]);
  reg.emplace<TagCaptured>(entities[2]);
  ASSERT_NE(tagged, GetTagged(reg));
  DynamicArray<uint8_t> sameTagsReordered;
  CaptureState(reg, sameTagsReordered, test::ExpectOK{});
  EXPECT_FALSE(IsEqualState(reg, state, sameTagsReordered)) << "Storage order is part of the state";

  reg.emplace<TagCaptured>(entities[1]);
  DynamicArray<uint8_t> reordered;
  CaptureState(reg, reordered, test::ExpectOK{});

  RestoreState(reg, state, test::ExpectOK{});
  EXPECT_EQ(tagged, GetTagged(reg)) << "Restores the tagged entities in storage order";
  DynamicArray<uint8_t> restored;
  CaptureState(reg, restored, test::ExpectOK{});
  EXPECT_TRUE(IsEqualState(reg, state, restored));

  RestoreState(reg, untagged, test::ExpectOK{});
  EXPECT_TRUE(GetTagged(reg).empty()) << "Removes the tag when no entity had it";
  RestoreState(reg, reordered, test::ExpectOK{});
  EXPECT_EQ(4, GetTagged(reg).size());
}

TEST_F(MochiCapture, TagComponentsWithEmptyPools) {
  entt::entity const e = reg.create();
  reg.emplace<CComponentA>(e).ival = 1;
  for (int const tags : {0, 1, 2, 3}) {
    SCOPED_TRACE(tags);
    reg.clear<TagCaptured>();
    reg.clear<TagCapturedOther>();
    if (tags & 1) {
      reg.emplace<TagCaptured>(e);
    }
    if (tags & 2) {
      reg.emplace<TagCapturedOther>(e);
    }
    DynamicArray<uint8_t> state;
    CaptureState(reg, state, test::ExpectOK{});

    reg.emplace_or_replace<TagCaptured>(e);
    reg.emplace_or_replace<TagCapturedOther>(e);
    reg.get<CComponentA>(e).ival = 2;
    RestoreState(reg, state, test::ExpectOK{});
    EXPECT_EQ((tags & 1) != 0, reg.all_of<TagCaptured>(e));
    EXPECT_EQ((tags & 2) != 0, reg.all_of<TagCapturedOther>(e));
    EXPECT_EQ(1, reg.get<CComponentA>(e).ival);
  }
}

TEST_F(MochiCapture, TagsRestoreBeforeComponentsThatRequireThem) {
  entt::entity const e = reg.create();
  reg.emplace<TagCaptured>(e);
  reg.emplace<CFilteredByCapturedTag>(e).value = 1;
  DynamicArray<uint8_t> state;
  CaptureState(reg, state, test::ExpectOK{});

  reg.remove<TagCaptured>(e);
  reg.get<CFilteredByCapturedTag>(e).value = 2;
  RestoreState(reg, state, test::ExpectOK{});
  EXPECT_TRUE(reg.all_of<TagCaptured>(e));
  EXPECT_EQ(1, reg.get<CFilteredByCapturedTag>(e).value);
}

TEST_F(MochiCapture, TagComponentsJson) {
  entt::entity const e = reg.create();
  reg.emplace<CActorInfo>(e, "Tagged", ActorType::Rigid);
  reg.emplace<TagCaptured>(e);
  std::string const json = CaptureStateToJson(reg, /*prettyMultiLine=*/false, test::ExpectOK{});
  EXPECT_NE(std::string::npos, json.find("\"TagCaptured\":true")) << json;
}

TEST_F(MochiCapture, TagComponentsOnDestroyedEntityRejectRestore) {
  entt::entity const e = reg.create();
  reg.emplace<TagCaptured>(e);
  DynamicArray<uint8_t> state;
  CaptureState(reg, state, test::ExpectOK{});
  reg.destroy(e);
  RestoreState(reg, state, test::ExpectNotOK{});
}

TEST_F(MochiCapture, TagComponentsExcludedFromPartialRestore) {
  entt::entity const e = reg.create();
  DynamicArray<uint8_t> state;
  CaptureState(reg, state, test::ExpectOK{});
  reg.emplace<TagCaptured>(e);
  SReflect::TypeId const excluded[] = {SReflect::GetTypeId<attribute::CaptureState>()};
  RestorePartialState(reg, state, MakeConstSpan(excluded), test::ExpectOK{});
  EXPECT_TRUE(reg.all_of<TagCaptured>(e)) << "Excluded tags keep their entities";

  state.clear();
  CaptureState(reg, state, test::ExpectOK{});
  reg.remove<TagCaptured>(e);
  RestorePartialState(reg, state, MakeConstSpan(excluded), test::ExpectOK{});
  EXPECT_FALSE(reg.all_of<TagCaptured>(e)) << "Excluded tags stay absent despite a captured block";
}

TEST_F(MochiCapture, EntityMismatch) {
  constexpr int kNumEntities = 10;
  DynamicArray<uint8_t> state;
  DynamicArray<entt::entity> entities;
  entities.reserve(kNumEntities);

  for (int i = 0; i < kNumEntities; ++i) {
    // Create some entities with components
    entities.resize(kNumEntities);
    for (auto& e : entities) {
      e = reg.create();
      reg.emplace<CComponentA>(e);
    }

    // Capture state
    state.clear();
    CaptureState(reg, state, test::ExpectOK{});
    RestoreState(reg, state, test::ExpectOK{}); // It works

    // Remove CComponentA from the ith entity without deleting the rest of the entity
    reg.erase<CComponentA>(entities[i]);

    // Can't restore without that component
    RestoreState(reg, state, test::ExpectNotOK{});

    // Re-add the component and try to restore
    Error restoreError;
    reg.emplace<CComponentA>(entities[i]);
    RestoreState(reg, state, restoreError);

    // Should RestoreState succeed in this case? It depends on whether or not the components in the
    // storage pool exactly match the original order. Because of EnTT's "swap-and-pop"
    // implementation, the order will only match if it was the last component in the pool.
    if (i == kNumEntities - 1) {
      EXPECT_OK(restoreError);
    } else {
      EXPECT_NOT_OK(restoreError);
    }

    // Capture again
    state.clear();
    CaptureState(reg, state, test::ExpectOK{});
    RestoreState(reg, state, test::ExpectOK{}); // It works

    // Destroy the ith entity
    reg.destroy(entities[i]);

    // Can't restore state. Number of entities with CComponentA has decreased.
    RestoreState(reg, state, test::ExpectNotOK{});

    // Re-create the ith entity
    entities[i] = reg.create();
    reg.emplace<CComponentA>(entities[i]);

    // Still can't restore state because the entt::entity identifier has changed
    RestoreState(reg, state, test::ExpectNotOK{});

    // Capture again
    state.clear();
    CaptureState(reg, state, test::ExpectOK{});
    RestoreState(reg, state, test::ExpectOK{}); // It works

    // Add another entity with CComponentA
    auto newGuy = reg.create();
    reg.emplace<CComponentA>(newGuy);

    // Can't restore because the number of entities with CComponentA has increased
    RestoreState(reg, state, test::ExpectNotOK{});

    // Cleanup
    reg.destroy(newGuy);
    for (auto e : entities) {
      reg.destroy(e);
    }
  }
}

// An ECS system with observable side effects
static void IncrementComponentA(CComponentA& comp) {
  comp.ival += 1;
}

// Another ECS system with observable side effects
static void DoubleComponentA(CComponentA& comp) {
  comp.ival *= 2;
}

TEST_F(MochiCapture, RegisterPostRestoreCallback) {
  capture::RegisterPostRestoreSystem(IncrementComponentA, reg);
  capture::RegisterPostRestoreSystem(DoubleComponentA, reg);

  // Create an entity
  auto e0 = reg.create();
  auto& compA0 = reg.emplace<CComponentA>(e0);
  compA0.ival = 10;

  // Capture
  DynamicArray<uint8_t> state;
  CaptureState(reg, state, test::ExpectOK{});
  EXPECT_EQ(10, compA0.ival);

  // Restore
  RestoreState(reg, state, test::ExpectOK{});

  // Observe that the two post-restore systems were invoked, in the order registered.
  EXPECT_EQ(22, compA0.ival);

  // Add another entity
  auto e1 = reg.create();
  reg.emplace<CComponentA>(e1);

  // Fail to restore state because of the new entity
  RestoreState(reg, state, test::ExpectNotOK{});

  // Observe that the post-restore systems were not invoked.
  EXPECT_EQ(22, compA0.ival); // no change)
}

TEST_F(MochiCapture, PostRestoreCallbackFailureStopsLaterCallbacks) {
  reg.set<CComponentA>().ival = 10;
  DynamicArray<uint8_t> state;
  CaptureState(reg, state, test::ExpectOK{});
  reg.ctx<CComponentA>().ival = 20;

  bool callbackRan = false;
  bool laterCallbackRan = false;
  capture::details::RegisterPostRestoreCallback(reg, [&](entt::registry&, Error& error) {
    callbackRan = true;
    MOCHI_ERROR_SET(error, "Post-restore callback failure");
  });
  capture::details::RegisterPostRestoreCallback(
      reg, [&](entt::registry&, Error&) { laterCallbackRan = true; });

  RestoreState(reg, state, test::ExpectNotOK{});
  EXPECT_TRUE(callbackRan);
  EXPECT_FALSE(laterCallbackRan);
  EXPECT_EQ(10, reg.ctx<CComponentA const>().ival);
  EXPECT_TRUE(reg.ctx<CWakeUpRequests const>().wakeAll);
}

TEST_F(MochiCapture, CaptureStateToJson) {
  // Set up some context
  reg.set<CComponentA>().ival = 111;
  reg.set<CComponentB>().strings.push_back("woot");

  // Rigid actor "Bob" with CComponentA
  auto e0 = reg.create();
  reg.emplace<CActorInfo>(e0, "Bob", ActorType::Rigid);
  reg.emplace<CComponentA>(e0).ival = 222;

  // Rigid actor "Bob" (again) with CComponentB
  auto e1 = reg.create();
  reg.emplace<CActorInfo>(e1, "Bob", ActorType::Rigid);
  reg.emplace<CComponentB>(e1).strings.push_back("RigidStuff");

  // Soft actor with no name and CComponentB
  auto e2 = reg.create();
  reg.emplace<CActorInfo>(e2, "", ActorType::Soft);
  reg.emplace<CComponentB>(e2).strings.push_back("SoftStuff");

  // Soft actor with no name and both components
  auto e3 = reg.create();
  reg.emplace<CActorInfo>(e3, "", ActorType::Soft);
  reg.emplace<CComponentA>(e3).ival = 333;
  reg.emplace<CComponentB>(e3).strings.push_back("MoreSoftStuff");

  // Expected multi-line JSON
  std::string expectedJson = Format(
      R"({
  "actors": {
    "Bob": {
      "_handle": %u,
      "_name": "Bob",
      "_type": "Rigid",
      "components": {
        "CComponentA": {
          "fval": 0,
          "ival": 222
        }
      }
    },
    "Bob2": {
      "_handle": %u,
      "_name": "Bob",
      "_type": "Rigid",
      "components": {
        "CComponentB": {
          "ival": 0,
          "strings": [
            "RigidStuff"
          ]
        }
      }
    },
    "Soft": {
      "_handle": %u,
      "_name": "",
      "_type": "Soft",
      "components": {
        "CComponentB": {
          "ival": 0,
          "strings": [
            "SoftStuff"
          ]
        }
      }
    },
    "Soft2": {
      "_handle": %u,
      "_name": "",
      "_type": "Soft",
      "components": {
        "CComponentA": {
          "fval": 0,
          "ival": 333
        },
        "CComponentB": {
          "ival": 0,
          "strings": [
            "MoreSoftStuff"
          ]
        }
      }
    }
  },
  "scene": {
    "CComponentA": {
      "fval": 0,
      "ival": 111
    },
    "CComponentB": {
      "ival": 0,
      "strings": [
        "woot"
      ]
    },
    "CWakeUpRequests": {
      "regions": [],
      "wakeAll": false
    }
  }
})",
      e0,
      e1,
      e2,
      e3);

  std::string actualJson = CaptureStateToJson(reg, /*prettyMultiLine*/ false, test::ExpectOK{});

  // Ignore white space for the purpose of this test.
  expectedJson.erase(
      std::remove_if(expectedJson.begin(), expectedJson.end(), isspace), expectedJson.end());
  actualJson.erase(std::remove_if(actualJson.begin(), actualJson.end(), isspace), actualJson.end());
  EXPECT_STREQ(expectedJson.c_str(), actualJson.c_str());
}

TEST_F(MochiCapture, PreserveOnOldStateRestore) {
  auto const entity = reg.create();
  auto& active = reg.emplace<CFrictionAnchors<AnchorSet::Active>>(entity).anchors;
  auto& pending = reg.emplace<CFrictionAnchors<AnchorSet::Pending>>(entity).anchors;
  // Coordinates that float can't represent.
  Double3 const activePoint{1024.0 + 0x1p-20, 2.0, 3.0};
  Double3 const pendingPoint{4.0, 1024.0 + 0x1p-20, 6.0};
  Double3 const livePoint{7.0, 8.0, 9.0};
  active.push_back(FrictionAnchor{.point = activePoint});
  pending.push_back(FrictionAnchor{.point = pendingPoint});
  reg.set<CComponentA>().ival = 1;
  reg.emplace<CComponentA>(entity).ival = 10;
  DynamicArray<uint8_t> state;
  CaptureState(reg, state, test::ExpectOK{});

  active[0].point = livePoint;
  pending[0].point = livePoint;
  reg.ctx<CComponentA>().ival = 3;
  reg.get<CComponentA>(entity).ival = 30;
  SReflect::TypeId const excluded[] = {attribute::PreserveOnOldStateRestore::GetTypeId()};
  RestorePartialState(reg, state, excluded, test::ExpectOK{});
  EXPECT_EQ(livePoint, active[0].point);
  EXPECT_EQ(pendingPoint, pending[0].point);
  EXPECT_EQ(1, reg.ctx<CComponentA const>().ival);
  EXPECT_EQ(10, reg.get<CComponentA const>(entity).ival);

  // The marker does not affect ordinary restoration.
  pending[0].point = livePoint;
  RestoreState(reg, state, test::ExpectOK{});
  EXPECT_EQ(activePoint, active[0].point);
  EXPECT_EQ(pendingPoint, pending[0].point);
}

TEST_F(MochiCapture, RestorePartialState) {
  // Add some ctx components
  reg.set<CComponentA>().ival = 11;
  reg.set<CComponentB>().ival = 22;
  reg.set<CComponentAB>().ival = 33;
  reg.set<CComponentWithPadding>().ival = 44;

  // Add an entity with various components
  auto const e = reg.create();
  reg.emplace<CComponentA>(e).ival = 55;
  reg.emplace<CComponentB>(e).ival = 66;
  reg.emplace<CComponentAB>(e).ival = 77;
  reg.emplace<CComponentWithPadding>(e).ival = 88;

  // Capture
  DynamicArray<uint8_t> state0;
  CaptureState(reg, state0, test::ExpectOK{});

  // Expect state 0 values
  auto expectState0 = [&]() {
    EXPECT_EQ(11, reg.ctx<CComponentA const>().ival);
    EXPECT_EQ(22, reg.ctx<CComponentB const>().ival);
    EXPECT_EQ(33, reg.ctx<CComponentAB const>().ival);
    EXPECT_EQ(44, reg.ctx<CComponentWithPadding const>().ival);
    EXPECT_EQ(55, reg.get<CComponentA const>(e).ival);
    EXPECT_EQ(66, reg.get<CComponentB const>(e).ival);
    EXPECT_EQ(77, reg.get<CComponentAB const>(e).ival);
    EXPECT_EQ(88, reg.get<CComponentWithPadding const>(e).ival);
  };
  expectState0();

  // Modify data
  reg.ctx<CComponentA>().ival = 111;
  reg.ctx<CComponentB>().ival = 222;
  reg.ctx<CComponentAB>().ival = 333;
  reg.ctx<CComponentWithPadding>().ival = 444;
  reg.get<CComponentA>(e).ival = 555;
  reg.get<CComponentB>(e).ival = 666;
  reg.get<CComponentAB>(e).ival = 777;
  reg.get<CComponentWithPadding>(e).ival = 888;

  // Capture again
  DynamicArray<uint8_t> state1;
  CaptureState(reg, state1, test::ExpectOK{});

  // Restore full state 0
  DynamicArray<SReflect::TypeId> excludedAttriutes;
  RestorePartialState(reg, state0, MakeConstSpan(excludedAttriutes), test::ExpectOK{});
  expectState0();

  // Restore state 1, excluding components with TestAttributeA
  //  Included: CComponentB, CComponentWithPadding
  //  Excluded: CComponentA, CComponentAB
  excludedAttriutes.push_back(attribute::TestAttributeA::GetTypeId());
  RestorePartialState(reg, state1, MakeConstSpan(excludedAttriutes), test::ExpectOK{});
  EXPECT_EQ(11, reg.ctx<CComponentA const>().ival);
  EXPECT_EQ(222, reg.ctx<CComponentB const>().ival); // restored
  EXPECT_EQ(33, reg.ctx<CComponentAB const>().ival);
  EXPECT_EQ(444, reg.ctx<CComponentWithPadding const>().ival); // restored
  EXPECT_EQ(55, reg.get<CComponentA const>(e).ival);
  EXPECT_EQ(666, reg.get<CComponentB const>(e).ival); // restored
  EXPECT_EQ(77, reg.get<CComponentAB const>(e).ival);
  EXPECT_EQ(888, reg.get<CComponentWithPadding const>(e).ival);

  // Restore full stat 0
  RestoreState(reg, state0, test::ExpectOK{});
  expectState0();

  // Restore state 1, excluding components with TestAttributeB
  //  Included: CComponentA, CComponentWithPadding
  //  Excluded: CComponentB, CComponentAB
  excludedAttriutes = {attribute::TestAttributeB::GetTypeId()};
  RestorePartialState(reg, state1, MakeConstSpan(excludedAttriutes), test::ExpectOK{});
  EXPECT_EQ(111, reg.ctx<CComponentA const>().ival); // restored
  EXPECT_EQ(22, reg.ctx<CComponentB const>().ival);
  EXPECT_EQ(33, reg.ctx<CComponentAB const>().ival);
  EXPECT_EQ(444, reg.ctx<CComponentWithPadding const>().ival); // restored
  EXPECT_EQ(555, reg.get<CComponentA const>(e).ival); // restored
  EXPECT_EQ(66, reg.get<CComponentB const>(e).ival);
  EXPECT_EQ(77, reg.get<CComponentAB const>(e).ival);
  EXPECT_EQ(888, reg.get<CComponentWithPadding const>(e).ival); // restored

  // Restore full stat 0
  RestoreState(reg, state0, test::ExpectOK{});
  expectState0();

  // Restore state 1, excluding components with TestAttributeA or TestAttributeB
  //  Included: CComponentWithPadding
  //  Excluded: CComponentA, CComponentB, CComponentAB
  excludedAttriutes = {
      attribute::TestAttributeA::GetTypeId(), attribute::TestAttributeB::GetTypeId()};
  RestorePartialState(reg, state1, MakeConstSpan(excludedAttriutes), test::ExpectOK{});
  EXPECT_EQ(11, reg.ctx<CComponentA const>().ival);
  EXPECT_EQ(22, reg.ctx<CComponentB const>().ival);
  EXPECT_EQ(33, reg.ctx<CComponentAB const>().ival);
  EXPECT_EQ(444, reg.ctx<CComponentWithPadding const>().ival); // restored
  EXPECT_EQ(55, reg.get<CComponentA const>(e).ival);
  EXPECT_EQ(66, reg.get<CComponentB const>(e).ival);
  EXPECT_EQ(77, reg.get<CComponentAB const>(e).ival);
  EXPECT_EQ(888, reg.get<CComponentWithPadding const>(e).ival); // restored
}

TEST_F(MochiCapture, ReadCtxComponent) {
  auto& live = reg.set<CComponentA>();
  live.fval = 1.5f;
  live.ival = 42;
  DynamicArray<uint8_t> state;
  CaptureState(reg, state, test::ExpectOK{});
  live.fval = 2.5f;
  live.ival = 43;

  CComponentA captured;
  ReadCtxComponent(reg, state, captured, test::ExpectOK{});
  EXPECT_EQ(1.5f, captured.fval);
  EXPECT_EQ(42, captured.ival);
  EXPECT_EQ(2.5f, reg.ctx<CComponentA const>().fval);
  EXPECT_EQ(43, reg.ctx<CComponentA const>().ival);
}

TEST_F(MochiCapture, ReadCtxComponentIgnoresEntityData) {
  reg.set<CComponentA>().ival = 11;
  // Without entity components, the footer directly follows the ctx section.
  DynamicArray<uint8_t> ctxOnlyState;
  CaptureState(reg, ctxOnlyState, test::ExpectOK{});
  constexpr size_t kFooterSize = 4;
  size_t const entitySectionStart = ctxOnlyState.size() - kFooterSize;

  auto const e = reg.create();
  reg.emplace<CComponentA>(e).ival = 22;
  reg.emplace<CComponentB>(e).strings = {"entity"};
  DynamicArray<uint8_t> state;
  CaptureState(reg, state, test::ExpectOK{});
  ASSERT_GT(state.size(), ctxOnlyState.size());
  std::fill(state.begin() + entitySectionStart, state.end(), uint8_t{0xFF});
  RestoreState(reg, state, test::ExpectNotOK{});

  CComponentA captured;
  ReadCtxComponent(reg, state, captured, test::ExpectOK{});
  EXPECT_EQ(11, captured.ival);
  CComponentAB absent;
  ReadCtxComponent(reg, state, absent, test::ExpectNotOK{});
}

TEST_F(MochiCapture, ReadCtxComponentTruncated) {
  reg.set<CComponentA>();
  DynamicArray<uint8_t> state;
  CaptureState(reg, state, test::ExpectOK{});
  // Capture header, then a ctx component header and part of its data
  constexpr size_t kTruncatedSize = 24 + 24 + 4;
  ASSERT_GT(state.size(), kTruncatedSize);
  CComponentA captured;
  ReadCtxComponent(
      reg, Span<uint8_t const>(state.data(), kTruncatedSize), captured, test::ExpectNotOK{});
}
