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
#include <mochi_core/utils/defer.h>
#include <mochi_core/utils/dynamic_array.h>
#include <mochi_core/utils/log.h>
#include <mochi_physics/src/mochi_ecs.h>
#include <mochi_physics/src/mochi_ecs_registry.h>

#include <mochi_physics/mochi_physics.h>

#include <algorithm>
#include <array>
#include <memory>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

using namespace mochi;

namespace ecs_registry_test {

// Reflection attribute
struct AttrA : public SReflect::Attribute {
  MOCHI_STRUCT_BEGIN(ecs_registry_test::AttrA);
  SR_BaseClass(SReflect::Attribute);
  MOCHI_STRUCT_END();
};

// Reflection attribute with value
struct AttrB : public SReflect::Attribute {
  std::string _string;
  AttrB(std::string_view str) : _string(str) {}
  MOCHI_STRUCT_BEGIN(ecs_registry_test::AttrB);
  MOCHI_BASE_CLASS(SReflect::Attribute);
  MOCHI_FIELD(_string);
  SR_EndStruct();
};

struct AttrC : public SReflect::Attribute {
  MOCHI_STRUCT_BEGIN(ecs_registry_test::AttrC);
  SR_BaseClass(SReflect::Attribute);
  MOCHI_STRUCT_END();
};

// Macros to use the above attributes in reflection markup (AttrC is unused)
#define MOCHI_TEST_ATTR_A()                                                \
  {                                                                        \
    SReflect::detail::AddAttribute(*myInfo, new ecs_registry_test::AttrA); \
  }
#define MOCHI_TEST_ATTR_B(str)                                                  \
  {                                                                             \
    SReflect::detail::AddAttribute(*myInfo, new ecs_registry_test::AttrB{str}); \
  }

// Tag component
struct TagA {};

// Tag component with reflection support
struct TagB {
  MOCHI_STRUCT_BEGIN(ecs_registry_test::TagB);
  MOCHI_STRUCT_END();
};

// Tag component with reflection attribute
struct TagC {
  MOCHI_STRUCT_BEGIN(ecs_registry_test::TagC);
  MOCHI_TEST_ATTR_A();
  MOCHI_STRUCT_END();
};

// Component with value
struct CCompA {
  int32_t value = 0;
};

// Component with value and reflection support
struct CCompB {
  int32_t value = 0;
  MOCHI_STRUCT_BEGIN(ecs_registry_test::CCompB);
  MOCHI_FIELD(value);
  MOCHI_STRUCT_END();
};

// Component with value and reflection attribute A
struct CCompC {
  std::string value;
  MOCHI_STRUCT_BEGIN(ecs_registry_test::CCompC);
  MOCHI_TEST_ATTR_A();
  MOCHI_FIELD(value);
  MOCHI_STRUCT_END();
};

// Component with value and two reflection attributes
struct CCompD {
  double value = 0.0;
  MOCHI_STRUCT_BEGIN(ecs_registry_test::CCompD);
  MOCHI_TEST_ATTR_B("Woot");
  MOCHI_TEST_ATTR_A();
  MOCHI_FIELD(value);
  MOCHI_STRUCT_END();
};

} // namespace ecs_registry_test

using namespace ecs_registry_test;

TEST(EcsRegistry, NoComponents) {
  ecs::Registry reg;
  ecs::InitializeComponentRegistryOnce(reg);
  ecs::FinalizeComponentRegistration(reg);
  EXPECT_EQ(0, ecs::GetAllComponentTypes(reg).size());
}

template <class T>
void ExpectComponentInfo(
    ecs::Registry& reg,
    ecs::ComponentTypeInfo const& info,
    char const* expectedName,
    bool isTag) {
  // IsTag
  EXPECT_EQ(isTag, info.IsTag());

  // GetEntities
  EXPECT_EQ(reg.storage<T>().data(), info.GetEntities(reg).data()); // Same address
  EXPECT_EQ(reg.storage<T>().size(), info.GetEntities(reg).size()); // Same size

  // ContainsEntity
  auto newEntity = reg.create();
  MOCHI_DEFER(reg.destroy(newEntity));
  EXPECT_EQ(false, info.ContainsEntity(reg, newEntity));
  for (auto e : info.GetEntities(reg)) {
    EXPECT_EQ(true, info.ContainsEntity(reg, e));
  }

  // TryGet
  EXPECT_EQ((void*)nullptr, info.TryGet(reg, newEntity));
  for (auto e : info.GetEntities(reg)) {
    EXPECT_EQ(isTag, info.TryGet(reg, e) == nullptr); // Only returns nullptr for tags
  }

  // TryGetReflectionInfo
  auto const* ti = SReflect::TryGetTypeInfo<T>();
  if (ti) {
    // Compare by TypeId, not address
    ASSERT_NE((SReflect::TypeInfo const*)nullptr, info.TryGetReflectionInfo());
    EXPECT_EQ(ti->_typeId, info.TryGetReflectionInfo()->_typeId);
    EXPECT_STREQ(expectedName, info.TryGetReflectionInfo()->_nameWithNamespace);
  } else {
    EXPECT_EQ((SReflect::TypeInfo const*)nullptr, info.TryGetReflectionInfo());
  }
}

TEST(EcsRegistry, RegisterComponent) {
  ecs::Registry reg;
  ecs::InitializeComponentRegistryOnce(reg);
  ecs::RegisterComponent<TagA>(reg);
  ecs::RegisterComponent<CCompA>(reg);
  ecs::RegisterComponent<TagB>(reg);
  ecs::RegisterComponent<CCompB>(reg);
  ecs::RegisterComponent<TagC>(reg);
  ecs::RegisterComponent<CCompC>(reg);
  ecs::RegisterComponent<CCompD>(reg);
  ecs::FinalizeComponentRegistration(reg);

  // Collect component types (already in sorted order)
  auto const& componentTypes = ecs::GetAllComponentTypes(reg);
  ASSERT_EQ(7, componentTypes.size());
  ExpectComponentInfo<CCompA>(reg, componentTypes[0], "ecs_registry_test::CCompA", false);
  ExpectComponentInfo<CCompB>(reg, componentTypes[1], "ecs_registry_test::CCompB", false);
  ExpectComponentInfo<CCompC>(reg, componentTypes[2], "ecs_registry_test::CCompC", false);
  ExpectComponentInfo<CCompD>(reg, componentTypes[3], "ecs_registry_test::CCompD", false);
  ExpectComponentInfo<TagA>(reg, componentTypes[4], "ecs_registry_test::TagA", true);
  ExpectComponentInfo<TagB>(reg, componentTypes[5], "ecs_registry_test::TagB", true);
  ExpectComponentInfo<TagC>(reg, componentTypes[6], "ecs_registry_test::TagC", true);
}

TEST(EcsRegistry, FindPool) {
  // Each registry must find its own pools, even if it creates them in another order.
  ecs::Registry regAB;
  ecs::InitializeComponentRegistryOnce(regAB);
  ecs::RegisterComponent<CCompA>(regAB);
  ecs::RegisterComponent<CCompB>(regAB);
  ecs::FinalizeComponentRegistration(regAB);

  ecs::Registry regBA;
  ecs::InitializeComponentRegistryOnce(regBA);
  ecs::RegisterComponent<CCompB>(regBA);
  ecs::RegisterComponent<CCompA>(regBA);
  ecs::FinalizeComponentRegistration(regBA);

  for (ecs::Registry* reg : {&regAB, &regBA}) {
    ecs::Entity const e = reg->create();
    reg->emplace<CCompA>(e, 11);
    EXPECT_EQ(&reg->storage<CCompA>(), &ecs::FindPool<CCompA>(*reg));
    EXPECT_EQ(&reg->storage<CCompA>(), &ecs::GetOrAddPool<CCompA>(*reg));
    EXPECT_EQ(&reg->storage<CCompB>(), &ecs::FindPool<CCompB const>(std::as_const(*reg)));
    EXPECT_TRUE(ecs::Has<CCompA>(*reg, e));
    EXPECT_EQ(11, ecs::Get<CCompA>(*reg, e).value);
    EXPECT_EQ(&ecs::Get<CCompA>(*reg, e), ecs::TryGet<CCompA>(std::as_const(*reg), e));
    EXPECT_EQ(nullptr, ecs::TryGet<CCompB>(*reg, e));
  }

  // As with the registry, a const registry gives const components.
  static_assert(std::is_same_v<decltype(ecs::Get<CCompA>(regAB, {})), CCompA&>);
  static_assert(std::is_same_v<decltype(ecs::Get<CCompA const>(regAB, {})), CCompA const&>);
  static_assert(
      std::is_same_v<decltype(ecs::TryGet<CCompA>(std::as_const(regAB), {})), CCompA const*>);
  static_assert(std::is_same_v<decltype(std::as_const(regAB).get<CCompA>({})), CCompA const&>);
  static_assert(std::is_same_v<decltype(std::as_const(regAB).try_get<CCompA>({})), CCompA const*>);
  static_assert(
      std::
          is_same_v<decltype(ecs::GetView<CCompA>(std::as_const(regAB))), ecs::View<CCompA const>>);
  static_assert(!ecs::details::kCanIterateView<CCompA, CCompA const>);
  // Swapping components through a storage without its type would leave old addresses in the table.
  static_assert(std::is_same_v<decltype((*regAB.storage().begin()).second), ecs::SparseSet const&>);

  // Without a pool, the lookup returns EnTT's empty placeholder and creates no pool.
  ecs::Registry unregistered;
  EXPECT_TRUE(ecs::FindPool<CCompA>(unregistered).empty());
  EXPECT_TRUE(ecs::FindPool<CCompB>(unregistered).empty());
  EXPECT_TRUE(ecs::GetView<CCompA>(unregistered).empty());
  ecs::Clear<CCompA>(unregistered);
  EXPECT_TRUE(unregistered.storage().begin() == unregistered.storage().end());

  // GetOrAddPool creates it.
  auto& pool = ecs::GetOrAddPool<CCompA>(unregistered);
  ASSERT_EQ(&pool, unregistered.GetTable<CCompA>().GetStorage());
  ecs::Entity const e = unregistered.create();
  pool.emplace(e);

  // A view doesn't see pools that are added after it. The view that a system iterates over does,
  // because it adds the missing pools that it excludes.
  auto view = ecs::GetView<CCompA>(unregistered, entt::exclude<CCompB>);
  auto const systemView = ecs::NonEmptyView<decltype(view)>::Get(unregistered);
  ASSERT_TRUE(systemView && systemView->contains(e));
  unregistered.emplace<CCompB>(e);
  EXPECT_TRUE(view.contains(e));
  EXPECT_FALSE(systemView->contains(e));
  EXPECT_FALSE(ecs::GetView<CCompA>(unregistered, entt::exclude<CCompB>).contains(e));
}

// Lookups must match EnTT's own data however components are added, moved and removed, and the
// tables must only have the pages that they need.
TEST(EcsRegistry, LookupsMatchEntt) {
  ecs::Registry reg;
  constexpr auto kPageSize = ecs::ComponentTable::kPageSize;
  DynamicArray<ecs::Entity> all(4 * kPageSize);
  reg.create(all.begin(), all.end());
  // Only the second and the third share a page of the tables.
  std::array entities{
      all[kPageSize - 1],
      all[kPageSize],
      all[kPageSize + 1],
      all[2 * kPageSize],
      all[3 * kPageSize]};

  auto const expectMatch = [&](DynamicArray<int> const& values, int numPages) {
    auto const& pool = reg.storage<CCompA>();
    entt::basic_storage<ecs::Entity, CCompA> const& components = pool;
    ecs::SparseSet const& tags = reg.storage<TagA>();
    DynamicArray<int> found;
    for (ecs::Entity const e : entities) {
      ASSERT_EQ(components.contains(e), ecs::Has<CCompA>(reg, e));
      EXPECT_EQ(tags.contains(e), ecs::Has<TagA>(reg, e));
      if (components.contains(e)) {
        EXPECT_EQ(&components.get(e), &ecs::Get<CCompA>(reg, e));
        EXPECT_EQ(&components.get(e), &pool.get(e));
        found.push_back(ecs::Get<CCompA>(reg, e).value);
      }
    }
    EXPECT_EQ(values, found);
    EXPECT_EQ(numPages, reg.GetTable<CCompA>().GetNumPages());
  };

  expectMatch({}, 0);
  reg.emplace<CCompA>(entities[2], 1);
  expectMatch({1}, 1);
  reg.emplace<CCompA>(entities[4], 5);
  reg.insert<TagA>(entities.begin(), entities.end());
  // A second pass over this view would miss the inserted entities.
  auto const missing = reg.view<TagA>(entt::exclude<CCompA>);
  reg.insert<CCompA>(missing.begin(), missing.end(), CCompA{1});
  expectMatch({1, 1, 1, 1, 5}, 4);
  reg.get<CCompA>(entities[1]).value = 2;
  expectMatch({1, 2, 1, 1, 5}, 4);
  reg.sort<CCompA>([](CCompA const& a, CCompA const& b) { return a.value > b.value; });
  expectMatch({1, 2, 1, 1, 5}, 4);
  reg.erase<CCompA>(entities[0]);
  expectMatch({2, 1, 1, 5}, 3);

  // The new entity reuses the index of the destroyed one.
  ecs::Entity const destroyed = entities[1];
  reg.destroy(destroyed);
  entities[1] = reg.create();
  EXPECT_EQ(entt::to_entity(destroyed), entt::to_entity(entities[1]));
  expectMatch({1, 1, 5}, 3);
  ecs::SparseSet& untypedStorage = reg.storage<CCompA>();
  untypedStorage.emplace(entities[1]);
  expectMatch({0, 1, 1, 5}, 3);
  reg.erase<CCompA>(entities[2]); // The last component, which takes its place, is in the same page
  expectMatch({0, 1, 5}, 3);
  ecs::Clear<CCompA>(reg);
  expectMatch({}, 0);
  EXPECT_EQ(0, reg.GetTable<CCompA>().GetPageListCapacity());

  // A component that comes and goes keeps the list of pages. It's only trimmed after losing as many
  // pages as it's long, 4.
  reg.emplace<CCompA>(entities[4]);
  reg.erase<CCompA>(entities[4]);
  EXPECT_LE(4, reg.GetTable<CCompA>().GetPageListCapacity());
  reg.remove<TagA>(entities.begin() + 1, entities.end()); // Only the first page is left
  EXPECT_LE(4, reg.GetTable<TagA>().GetPageListCapacity());
  reg.emplace<TagA>(entities[1]);
  reg.erase<TagA>(entities[1]);
  EXPECT_EQ(1, reg.GetTable<TagA>().GetPageListCapacity());

  // Verbose builds detect a component that was added without updating the table.
  entt::basic_storage<ecs::Entity, CCompA>& enttStorage = reg.storage<CCompA>();
  enttStorage.emplace(entities[0]);
  int numFailures = 0;
  auto const prevAssertFn = GetAssertionFailureCallback();
  SetAssertionFailureCallback([&](char const*, char const*, char const*, int) {
    ++numFailures;
    return false;
  });
  MOCHI_DEFER(SetAssertionFailureCallback(prevAssertFn));
  EXPECT_FALSE(ecs::Has<CCompA>(reg, entities[0]));
  EXPECT_EQ(MOCHI_ASSERT_VERBOSE_ENABLED ? 1 : 0, numFailures);

  // Sorting adds it to the table, which the registry's destructor needs.
  reg.sort<CCompA>([](ecs::Entity a, ecs::Entity b) { return a < b; });

  // They also detect lookups of a destroyed entity, even if no other one reuses its index.
  reg.destroy(entities[3]);
  auto const expectAssertion = [&](auto const& lookUp) {
    numFailures = 0;
    EXPECT_FALSE(lookUp(entities[3]));
    EXPECT_EQ(MOCHI_ASSERT_VERBOSE_ENABLED != 0, numFailures > 0);
  };
  expectAssertion([&](ecs::Entity e) { return ecs::Has<CCompA>(reg, e); });
  expectAssertion([&](ecs::Entity e) { return reg.storage<CCompA>().contains(e); });
  expectAssertion([&](ecs::Entity e) { return ecs::GetView<CCompA, TagA>(reg).contains(e); });
}

TEST(EcsRegistry, DestructorsCanLookUpComponents) {
  int found = 0;
  {
    ecs::Registry reg;
    ecs::Entity const e = reg.create();
    // It's destroyed first, because its storage is the first one.
    reg.emplace<std::shared_ptr<void>>(
        e, nullptr, [&, e](void*) { found = ecs::Get<CCompA>(reg, e).value; });
    reg.emplace<CCompA>(e, 1);
  }
  EXPECT_EQ(1, found);
}

TEST(EcsRegistry, TablesDontGrowAsEntitiesAreReplaced) {
  ecs::Registry reg;
  ecs::Entity e = reg.create();
  reg.emplace<CCompA>(e);
  auto const& table = reg.GetTable<CCompA>();
  int const capacity = table.GetPageListCapacity();

  for (int i = 0; i < 10'000; ++i) {
    reg.destroy(e);
    e = reg.create();
    reg.emplace<CCompA>(e);
  }
  EXPECT_EQ(capacity, table.GetPageListCapacity());
}

TEST(EcsRegistry, HasAllAndHasAny) {
  ecs::Registry reg;
  ecs::InitializeComponentRegistryOnce(reg);
  ecs::RegisterComponent<CCompA>(reg);
  ecs::RegisterComponent<CCompB>(reg);
  ecs::RegisterComponent<TagA>(reg);

  // The entity has CCompA and the tag TagA, not CCompB, and CCompC has no pool.
  ecs::Entity const e = reg.create();
  reg.emplace<CCompA>(e);
  reg.emplace<TagA>(e);

  // No components, one present or absent, and several with all, some or none present.
  auto const expectHasAllAndHasAny = [e](auto& registry) {
    EXPECT_TRUE(ecs::HasAll<>(registry, e));
    EXPECT_FALSE(ecs::HasAny<>(registry, e));
    EXPECT_TRUE(ecs::HasAll<CCompA>(registry, e));
    EXPECT_TRUE(ecs::HasAny<CCompA>(registry, e));
    EXPECT_FALSE(ecs::HasAll<CCompB>(registry, e));
    EXPECT_FALSE(ecs::HasAny<CCompB>(registry, e));
    EXPECT_TRUE((ecs::HasAll<CCompA, TagA>(registry, e)));
    EXPECT_TRUE((ecs::HasAny<CCompA, TagA>(registry, e)));
    EXPECT_FALSE((ecs::HasAll<CCompA, CCompB>(registry, e)));
    EXPECT_TRUE((ecs::HasAny<CCompA, CCompB>(registry, e)));
    EXPECT_FALSE((ecs::HasAll<CCompB, CCompC>(registry, e)));
    EXPECT_FALSE((ecs::HasAny<CCompB, CCompC>(registry, e)));
  };
  expectHasAllAndHasAny(reg);
  expectHasAllAndHasAny(std::as_const(reg));
}

TEST(EcsRegistry, EnumerateComponentTypesForEntity) {
  ecs::Registry reg;

  // Collect components via callback
  DynamicArray<ecs::ComponentTypeInfo const*> types;
  types.reserve(4);
  auto onEach = [&](ecs::ComponentTypeInfo const& typeInfo) { types.push_back(&typeInfo); };

  // Helper to collect component types on an entity (already in sorted order)
  auto collectTypesForEntity = [&](ecs::Entity e) {
    types.clear();
    ecs::EnumerateComponentTypesForEntity(reg, e, onEach);
  };

  // Components
  ecs::InitializeComponentRegistryOnce(reg);
  ecs::RegisterComponent<TagA>(reg);
  ecs::RegisterComponent<TagB>(reg);
  ecs::RegisterComponent<CCompA>(reg);
  ecs::RegisterComponent<CCompB>(reg);
  ecs::FinalizeComponentRegistration(reg);

  // Create two entities
  ecs::Entity a = reg.create();
  ecs::Entity b = reg.create();

  // No components yet
  collectTypesForEntity(a);
  EXPECT_EQ(0, types.size());
  collectTypesForEntity(b);
  EXPECT_EQ(0, types.size());

  // Add one tag to each
  reg.emplace<TagA>(a);
  reg.emplace<TagB>(b);
  collectTypesForEntity(a);
  ASSERT_EQ(1, types.size());
  EXPECT_STREQ("ecs_registry_test::TagA", std::string(types[0]->GetTypeName()).c_str());
  collectTypesForEntity(b);
  ASSERT_EQ(1, types.size());
  EXPECT_STREQ("ecs_registry_test::TagB", std::string(types[0]->GetTypeName()).c_str());
}

TEST(EcsRegistry, EnumerateComponentsWithAttribute) {
  ecs::Registry reg;

  // Collect components via callback
  DynamicArray<ecs::ComponentTypeInfo const*> types;
  types.reserve(4);
  auto onEach = [&](ecs::ComponentTypeInfo const& typeInfo) { types.push_back(&typeInfo); };

  // Components
  ecs::InitializeComponentRegistryOnce(reg);
  ecs::RegisterComponent<TagA>(reg);
  ecs::RegisterComponent<TagB>(reg);
  ecs::RegisterComponent<TagC>(reg);
  ecs::RegisterComponent<CCompA>(reg);
  ecs::RegisterComponent<CCompB>(reg);
  ecs::RegisterComponent<CCompC>(reg);
  ecs::RegisterComponent<CCompD>(reg);
  ecs::FinalizeComponentRegistration(reg);

  // Components with AttrA
  ecs::EnumerateComponentsWithAttribute<AttrA>(reg, onEach);
  ASSERT_EQ(3, types.size());
  EXPECT_STREQ("ecs_registry_test::CCompC", std::string(types[0]->GetTypeName()).c_str());
  EXPECT_STREQ("ecs_registry_test::CCompD", std::string(types[1]->GetTypeName()).c_str());
  EXPECT_STREQ("ecs_registry_test::TagC", std::string(types[2]->GetTypeName()).c_str());

  // Components with AttrB
  types.clear();
  ecs::EnumerateComponentsWithAttribute<AttrB>(reg, onEach);
  ASSERT_EQ(1, types.size());
  EXPECT_STREQ("ecs_registry_test::CCompD", std::string(types[0]->GetTypeName()).c_str());

  // Components with AttrC (none)
  types.clear();
  ecs::EnumerateComponentsWithAttribute<AttrC>(reg, onEach);
  EXPECT_EQ(0, types.size());
}

TEST(EcsRegistry, TryGetComponentTypeInfo) {
  ecs::Registry reg;

  // Components
  ecs::InitializeComponentRegistryOnce(reg);
  ecs::RegisterComponent<TagA>(reg);
  ecs::RegisterComponent<TagB>(reg);
  ecs::RegisterComponent<CCompA>(reg);
  ecs::RegisterComponent<CCompB>(reg);
  ecs::FinalizeComponentRegistration(reg);

  // Lookup an invalid TypeId
  EXPECT_EQ(
      (ecs::ComponentTypeInfo const*)nullptr,
      ecs::TryGetComponentTypeInfo(reg, SReflect::TypeId{}));

  // Lookup a TypeId that was not registered.
  EXPECT_EQ(
      (ecs::ComponentTypeInfo const*)nullptr,
      ecs::TryGetComponentTypeInfo(reg, SReflect::GetTypeId<CCompC>()));

  // Lookup TagB
  auto const* info = ecs::TryGetComponentTypeInfo(reg, SReflect::GetTypeId<TagB>());
  ASSERT_NE((ecs::ComponentTypeInfo const*)nullptr, info);
  ExpectComponentInfo<TagB>(reg, *info, "ecs_registry_test::TagB", true);

  // Lookup CCompB
  info = ecs::TryGetComponentTypeInfo(reg, SReflect::GetTypeId<CCompB>());
  ASSERT_NE((ecs::ComponentTypeInfo const*)nullptr, info);
  ExpectComponentInfo<CCompB>(reg, *info, "ecs_registry_test::CCompB", false);

  // Repeat the above, but look up the components by entt::id_type instead.
  EXPECT_EQ(
      (ecs::ComponentTypeInfo const*)nullptr, ecs::TryGetComponentTypeInfo(reg, entt::id_type{}));
  EXPECT_EQ(
      (ecs::ComponentTypeInfo const*)nullptr,
      ecs::TryGetComponentTypeInfo(reg, entt::type_id<CCompC>().hash()));
  info = ecs::TryGetComponentTypeInfo(reg, entt::type_id<TagB>().hash());
  ASSERT_NE((ecs::ComponentTypeInfo const*)nullptr, info);
  ExpectComponentInfo<TagB>(reg, *info, "ecs_registry_test::TagB", true);
  info = ecs::TryGetComponentTypeInfo(reg, entt::type_id<CCompB>().hash());
  ASSERT_NE((ecs::ComponentTypeInfo const*)nullptr, info);
  ExpectComponentInfo<CCompB>(reg, *info, "ecs_registry_test::CCompB", false);
}

TEST(EcsRegistry, DetectUnregisteredComponent) {
  // In debug builds, every way of invoking a system that requires or excludes the unregistered
  // CCompC warns once, naming it, whether or not a check stops early and whatever CCompC's pool
  // holds.
  std::string warnings;
  auto const prevLogFn = GetLogCallback();
  MOCHI_DEFER(SetLogCallback(prevLogFn));
  SetLogCallback([&](LogChannel channel, char const* message, char const* file, int line) {
    if (channel == LogChannel::Warning) {
      warnings += message;
    } else {
      prevLogFn(channel, message, file, line);
    }
  });

  // Each case gets its own registry, since a registry warns at most once. Without entitiesHaveA, a
  // check can stop early at CCompA. With it, none does, and another entity has CCompC.
  auto const expectWarning = [&](auto const& invoke) {
    for (bool const entitiesHaveA : {false, true}) {
      ecs::Registry reg;
      ecs::InitializeComponentRegistryOnce(reg);
      ecs::RegisterComponent<CCompA>(reg);
      ecs::FinalizeComponentRegistration(reg);
      DynamicArray<ecs::Entity> const entities{reg.create(), reg.create()};
      if (entitiesHaveA) {
        reg.insert<CCompA>(entities.begin(), entities.end());
        reg.emplace<CCompC>(reg.create());
      }

      warnings.clear();
      invoke(reg, entities);
      EXPECT_EQ(MOCHI_DEBUG != 0, warnings.find("ecs_registry_test::CCompC") != std::string::npos);

      // Invoking again doesn't warn again. Nor does the pool count of DetectUnregisteredComponents
      // in debug builds, but it does in release builds, where the named check compiles out.
      std::string const firstWarnings = warnings;
      invoke(reg, entities);
      EXPECT_EQ(firstWarnings, warnings);
      reg.emplace<CCompC>(reg.create());
      ecs::DetectUnregisteredComponents(reg);
      EXPECT_EQ(MOCHI_DEBUG == 0, warnings != firstWarnings);
    }
  };

  // Global, list and single-entity invocations, and CanInvokeOnEntity, which build the system's
  // view or test entities against it.
  auto const expectWarningFromEveryInvocation = [&](auto system) {
    expectWarning([&](auto& r, auto const&) { ecs::InvokeForEachGlobal(system, r); });
    expectWarning([&](auto& r, auto const& es) { ecs::InvokeForEach(system, r, es); });
    expectWarning([&](auto& r, auto const& es) { ecs::TryInvokeOnEntity(system, r, es[0]); });
    expectWarning([&](auto& r, auto const& es) { ecs::CanInvokeOnEntity(system, r, es[0]); });
  };
  expectWarningFromEveryInvocation(+[](CCompA const&, CCompC const&) {});
  expectWarningFromEveryInvocation(+[](CCompA const&, ecs::Excluded<CCompC>) {});

  // So does a lookup, whether or not CCompC has a pool.
  expectWarning([](auto& r, auto const& es) { EXPECT_FALSE(ecs::Has<CCompC>(r, es[0])); });

  // The registry's own lookups are ours too: EnTT's wouldn't warn.
  expectWarning([](ecs::Registry& r, auto const& es) { EXPECT_FALSE(r.all_of<CCompC>(es[0])); });
  expectWarning([](ecs::Registry& r, auto const& es) { EXPECT_FALSE(r.any_of<CCompC>(es[0])); });
  expectWarning([](ecs::Registry& r, auto const& es) { EXPECT_FALSE(r.try_get<CCompC>(es[0])); });
  expectWarning([](ecs::Registry& r, auto const& es) {
    auto const& component = r.emplace_or_replace<CCompC>(es[0]);
    EXPECT_EQ(&component, &r.get<CCompC>(es[0]));
  });
}

TEST(EcsRegistry, TryGet) {
  ecs::Registry reg;

  // Components
  ecs::InitializeComponentRegistryOnce(reg);
  ecs::RegisterComponent<TagA>(reg);
  ecs::RegisterComponent<CCompA>(reg);
  ecs::RegisterComponent<CCompB>(reg);
  ecs::RegisterComponent<CCompC>(reg);
  ecs::RegisterComponent<CCompD>(reg);
  ecs::FinalizeComponentRegistration(reg);

  // Get component types (already in sorted order)
  auto const& componentTypes = ecs::GetAllComponentTypes(reg);
  ASSERT_EQ(5, componentTypes.size());

  // Create entiteis
  ecs::Entity entitiesBuffer[] = {reg.create(), reg.create(), reg.create(), reg.create()};
  auto entities = MakeSpan(entitiesBuffer);

  // No entities have components yet
  EXPECT_EQ(0, componentTypes[0].GetEntities(reg).size());
  EXPECT_EQ(0, componentTypes[1].GetEntities(reg).size());
  EXPECT_EQ(0, componentTypes[2].GetEntities(reg).size());

  // Add various components to various entities
  reg.emplace<CCompA>(entities[0], 11);

  reg.emplace<CCompB>(entities[0], 22);
  reg.emplace<CCompB>(entities[1], 33);

  reg.emplace<CCompC>(entities[0], std::string{"44"});
  reg.emplace<CCompC>(entities[1], std::string{"55"});
  reg.emplace<CCompC>(entities[2], std::string{"66"});

  reg.emplace<CCompD>(entities[0], 7.0);
  reg.emplace<CCompD>(entities[1], 7.1);
  reg.emplace<CCompD>(entities[2], 7.2);
  reg.emplace<CCompD>(entities[3], 7.3);

  reg.emplace<TagA>(entities[0]);
  reg.emplace<TagA>(entities[2]);

  // Global context is not reported as part of the per-entity storage.
  reg.set<CCompA>();
  reg.set<TagA>();

  // Access storage for CCompA
  {
    auto const& compType = componentTypes[0];
    ExpectComponentInfo<CCompA>(reg, compType, "ecs_registry_test::CCompA", false);
    ecs::Entity const expectedEntities[] = {entities[0]};
    EXPECT_TRUE(test::EqualSpanUnordered(MakeSpan(expectedEntities), compType.GetEntities(reg)));
    EXPECT_EQ(11, static_cast<CCompA const*>(compType.TryGet(reg, entities[0]))->value);
  }

  // Access storage for CCompB
  {
    auto const& compType = componentTypes[1];
    ExpectComponentInfo<CCompB>(reg, compType, "ecs_registry_test::CCompB", false);
    ecs::Entity const expectedEntities[] = {entities[0], entities[1]};
    EXPECT_TRUE(test::EqualSpanUnordered(MakeSpan(expectedEntities), compType.GetEntities(reg)));
    EXPECT_EQ(22, static_cast<CCompB const*>(compType.TryGet(reg, entities[0]))->value);
    EXPECT_EQ(33, static_cast<CCompB const*>(compType.TryGet(reg, entities[1]))->value);
  }

  // Access storage for CCompC
  {
    auto const& compType = componentTypes[2];
    ExpectComponentInfo<CCompC>(reg, compType, "ecs_registry_test::CCompC", false);
    ecs::Entity const expectedEntities[] = {entities[0], entities[1], entities[2]};
    EXPECT_TRUE(test::EqualSpanUnordered(MakeSpan(expectedEntities), compType.GetEntities(reg)));
    EXPECT_STREQ(
        "44", static_cast<CCompC const*>(compType.TryGet(reg, entities[0]))->value.c_str());
    EXPECT_STREQ(
        "55", static_cast<CCompC const*>(compType.TryGet(reg, entities[1]))->value.c_str());
    EXPECT_STREQ(
        "66", static_cast<CCompC const*>(compType.TryGet(reg, entities[2]))->value.c_str());
  }

  // Access storage for CCompC
  {
    auto const& compType = componentTypes[3];
    ExpectComponentInfo<CCompD>(reg, compType, "ecs_registry_test::CCompD", false);
    ecs::Entity const expectedEntities[] = {entities[0], entities[1], entities[2], entities[3]};
    EXPECT_TRUE(test::EqualSpanUnordered(MakeSpan(expectedEntities), compType.GetEntities(reg)));
    EXPECT_EQ(7.0, static_cast<CCompD const*>(compType.TryGet(reg, entities[0]))->value);
    EXPECT_EQ(7.1, static_cast<CCompD const*>(compType.TryGet(reg, entities[1]))->value);
    EXPECT_EQ(7.2, static_cast<CCompD const*>(compType.TryGet(reg, entities[2]))->value);
    EXPECT_EQ(7.3, static_cast<CCompD const*>(compType.TryGet(reg, entities[3]))->value);
  }

  // Access storage for TagA
  {
    auto const& compType = componentTypes[4];
    ExpectComponentInfo<TagA>(reg, compType, "ecs_registry_test::TagA", true);
    ecs::Entity const expectedEntities[] = {entities[0], entities[2]};
    EXPECT_TRUE(test::EqualSpanUnordered(MakeSpan(expectedEntities), compType.GetEntities(reg)));
    EXPECT_EQ((void const*)nullptr, compType.TryGet(reg, entities[0]));
    EXPECT_EQ((void const*)nullptr, compType.TryGet(reg, entities[2]));
  }
}

TEST(EcsRegistry, TryGetPageTable) {
  // EnTT stores component memory in fixed-size pages. This is useful to know for bulk operations
  // (e.g. memcpy) on POD types. However, it is a detail of EnTT that could change, so we test it.
  ecs::Registry reg;

  // Components
  ecs::InitializeComponentRegistryOnce(reg);
  ecs::RegisterComponent<CCompA>(reg);
  ecs::FinalizeComponentRegistration(reg);
  auto const& compType = ecs::GetAllComponentTypes(reg)[0];
  ExpectComponentInfo<CCompA>(reg, compType, "ecs_registry_test::CCompA", false);

  // Create many entities with the same component type. Each with a unique value.
  int constexpr kPageSize = ENTT_PACKED_PAGE;
  int constexpr kNumEntities = kPageSize * 5 / 2; // More than 2 pages
  DynamicArray<ecs::Entity> entities(kNumEntities);
  for (int i = 0; i < kNumEntities; ++i) {
    entities[i] = reg.create();
    auto& comp = reg.emplace<CCompA>(entities[i]);
    comp.value = i;
  }

  // Global context is not reported as part of the per-entity storage.
  reg.set<CCompA>();

  // Read each component in each page
  auto const* pageTable = reinterpret_cast<CCompA const* const*>(compType.TryGetPageTable(reg));
  for (int i = 0; i < kNumEntities; ++i) {
    int iPage = i / ENTT_PACKED_PAGE;
    int iOffset = i % ENTT_PACKED_PAGE;
    EXPECT_EQ(i, pageTable[iPage][iOffset].value);
  }
}

TEST(EcsRegistry, TryCtx) {
  ecs::Registry reg;
  ecs::Registry const& creg = reg;

  // Components
  ecs::InitializeComponentRegistryOnce(reg);
  ecs::RegisterComponent<CCompA>(reg);
  ecs::RegisterComponent<TagA>(reg);
  ecs::FinalizeComponentRegistration(reg);

  auto const& componentTypes = ecs::GetAllComponentTypes(reg);
  ASSERT_EQ(2, isize(componentTypes));
  auto const& compAInfo = componentTypes[0];
  auto const& tagAInfo = componentTypes[1];
  ExpectComponentInfo<CCompA>(reg, compAInfo, "ecs_registry_test::CCompA", false);
  ExpectComponentInfo<TagA>(reg, tagAInfo, "ecs_registry_test::TagA", true);

  // No components have been set as global context yet
  EXPECT_EQ((void*)nullptr, compAInfo.TryCtx(reg));
  EXPECT_EQ((void*)nullptr, compAInfo.TryCtx(creg));
  EXPECT_EQ((void*)nullptr, tagAInfo.TryCtx(reg));
  EXPECT_EQ((void*)nullptr, tagAInfo.TryCtx(creg));

  // Set CCompA
  reg.set<CCompA>(123);
  auto* compA = static_cast<CCompA*>(compAInfo.TryCtx(reg));
  EXPECT_EQ(compA, compAInfo.TryCtx(creg)); // same address
  ASSERT_NE((CCompA*)nullptr, compA);
  EXPECT_EQ(123, compA->value);
  EXPECT_EQ((void*)nullptr, tagAInfo.TryCtx(reg));
  EXPECT_EQ((void*)nullptr, tagAInfo.TryCtx(creg));

  // Set TagA (unlike tags emplaced on entities, these actually have a storage address)
  reg.set<TagA>();
  EXPECT_EQ(compA, compAInfo.TryCtx(reg)); // no change
  EXPECT_EQ(compA, compAInfo.TryCtx(creg)); // no change
  ASSERT_NE((TagA*)nullptr, static_cast<TagA*>(tagAInfo.TryCtx(reg)));
  ASSERT_NE((TagA*)nullptr, static_cast<TagA const*>(tagAInfo.TryCtx(creg)));
}

TEST(EcsRegistry, EnumerateGlobalCtxComponentTypes) {
  ecs::Registry reg;
  ecs::Registry const& creg = reg;

  // Components
  ecs::InitializeComponentRegistryOnce(reg);
  ecs::RegisterComponent<CCompA>(reg);
  ecs::RegisterComponent<TagA>(reg);
  ecs::FinalizeComponentRegistration(reg);

  auto const& componentTypes = ecs::GetAllComponentTypes(reg);
  ASSERT_EQ(2, isize(componentTypes));
  auto const& compAInfo = componentTypes[0];
  auto const& tagAInfo = componentTypes[1];
  ExpectComponentInfo<CCompA>(reg, compAInfo, "ecs_registry_test::CCompA", false);
  ExpectComponentInfo<TagA>(reg, tagAInfo, "ecs_registry_test::TagA", true);

  // Helper to collect comonent types via callback
  DynamicArray<ecs::ComponentTypeInfo const*> types;
  types.reserve(2);
  auto onEach = [&](ecs::ComponentTypeInfo const& typeInfo) { types.push_back(&typeInfo); };
  auto collectCtxTypes = [&]() {
    types.clear();
    ecs::EnumerateGlobalCtxComponentTypes(creg, onEach);
  };

  // No components have been set as global context yet
  collectCtxTypes();
  EXPECT_EQ(0, isize(types));

  // Components emplaced on entities are not reported as ctx components
  auto e = reg.create();
  reg.emplace<CCompA>(e);
  collectCtxTypes();
  EXPECT_EQ(0, isize(types)); // no change

  // Set CCompA
  reg.set<CCompA>();
  collectCtxTypes();
  ASSERT_EQ(1, isize(types));
  EXPECT_EQ(&compAInfo, types[0]);

  // Set TagA
  reg.set<TagA>();
  collectCtxTypes(); // Note that types are sorted by name
  ASSERT_EQ(2, isize(types));
  EXPECT_EQ(&compAInfo, types[0]); // no change
  EXPECT_EQ(&tagAInfo, types[1]);
}
