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

#include <mochi_core/mochi_platform.h>
#include <mochi_core/utils/basic_utils.h>
#include <mochi_core/utils/debug.h>
#include <mochi_core/utils/dynamic_array.h>
#include <mochi_core/utils/reflection.h>

MOCHI_WARNING_PUSH_IGNORE_ALL();
#include <entt/entity/registry.hpp>
MOCHI_WARNING_POP();

#include <algorithm>
#include <array>
#include <cstddef>
#include <memory>
#include <tuple>
#include <type_traits>
#include <utility>

namespace mochi::ecs {

namespace details {

// Unlike other enums, one inside a class can't be forward-declared without defining the class.
struct EntityScope {
  enum class Entity : entt::id_type {};
};

// Index of each component type. Registries size their tables by the number of types, so unlike
// EnTT's indices, which are assigned on first use, these must exist before the first registry.
// They start at 1, since an index is 0 until it's initialized, before main().
//
// Only code in the same library or program as Mochi can use a registry, since others number the
// types in their own order, as EnTT does. That's why the counter isn't inline: our shared library
// doesn't export it, so others fail to link or load if they create a registry or access components
// by type without their own copy of Mochi.
extern int g_numComponentTypes;
template <typename T>
inline int const g_componentTypeIndex = g_numComponentTypes++;

} // namespace details

/**
 * @brief Identifies an entity of a @ref Registry.
 *
 * This file changes which storage EnTT creates for registries of this type. With `entt::entity`,
 * code that doesn't include this file would compile, and get EnTT's own storage.
 */
using Entity = details::EntityScope::Entity;

using SparseSet = entt::basic_sparse_set<Entity>;

template <typename T>
class ComponentStorage;

} // namespace mochi::ecs

// Makes registries create our type of storage. It must come right after the entity type: code above
// it could use a registry with EnTT's own storage, and still compile.
template <typename T>
struct entt::storage_traits<mochi::ecs::Entity, T> {
  using storage_type = entt::sigh_storage_mixin<mochi::ecs::ComponentStorage<T>>;
};

// Reflect ecs::Entity like its underlying integer type
#if MOCHI_USE_REFLECTION
template <>
struct SReflectTypeTraits<mochi::ecs::Entity> {
  static constexpr SReflect::CoreType coreType = SReflectTypeTraits<entt::id_type>::coreType;

  static SReflect::TypeInfo const& GetTypeInfo() {
    static auto const* const typeInfo = []() {
      // EnTT's name, to keep the reflected type IDs of entities and their containers.
      auto* ti = SReflect::MakePrimitiveInfo(coreType, "entt::entity");
      SReflect::InitTypeInfoFunctionPointers<mochi::ecs::Entity>(ti);
      return ti;
    }();
    return *typeInfo;
  }
};
#endif // MOCHI_USE_REFLECTION

namespace mochi::ecs {

/**
 * @brief Addresses of a registry's components of a type, by entity. Entities must be valid.
 *
 * They are in pages of entities, which only exist while some entity in them has the component. The
 * list of pages reaches up to the highest index that had the component since it was last trimmed.
 * EnTT reuses the indices of destroyed entities, so its length is bounded by the most entities that
 * existed at the same time.
 *
 * As with EnTT's storages, while a thread adds or removes components of a type, no other thread may
 * look up components of that type in the same registry.
 */
class ComponentTable {
 public:
  // Entities per page. Every component type in use takes at least a page. With 4096 entities, like
  // the pages of EnTT's index, that would be 32 KB, which is too much for small scenes.
  static constexpr size_t kPageSize = 64;

  // The components' storage, or null if the registry has none.
  [[nodiscard]] SparseSet const* GetStorage() const {
    return _storage;
  }

  // Finds the entity's component, or null if it has none. Tags have the address of their storage.
  [[nodiscard]] MOCHI_FORCE_INLINE void* TryGet(Entity e) const {
    MOCHI_ASSERT_VERBOSE(IsValid(e), "Invalid entity.");
    size_t const i = ToIndex(e);
    size_t const page = i / kPageSize;
    void* const component =
        page < _pages.size() && _pages[page] ? _pages[page]->components[i % kPageSize] : nullptr;
    MOCHI_ASSERT_VERBOSE(
        MatchesStorage(e, component),
        "The component was added or moved through a base class of the storage.");
    return component;
  }

  // Like TryGet, but the entity must have the component.
  [[nodiscard]] MOCHI_FORCE_INLINE void* Get(Entity e) const {
    MOCHI_ASSERT_VERBOSE(IsValid(e), "Invalid entity.");
    MOCHI_ASSERT_VERBOSE(TryGet(e) != nullptr, "The entity doesn't have the component.");
    size_t const i = ToIndex(e);
    return _pages[i / kPageSize]->components[i % kPageSize];
  }

  // Sets the address of a component that was added or moved.
  void Set(Entity e, void* component) {
    MOCHI_ASSERT_VERBOSE(_storage != nullptr, "The storage of a missing pool is read-only.");
    MOCHI_ASSERT_VERBOSE(IsValid(e), "Invalid entity.");
    MOCHI_ASSERT_VERBOSE(component != nullptr, "Null means that there is no component.");
    size_t const i = ToIndex(e);
    size_t const pageIndex = i / kPageSize;
    if (pageIndex >= _pages.size() || _pages[pageIndex] == nullptr) MOCHI_UNLIKELY {
      AddPage(pageIndex);
    }
    Page& page = *_pages[pageIndex];
    void*& address = page.components[i % kPageSize];
    page.numComponents += address == nullptr;
    address = component;
  }

  // Removes an entity's component. The last one of the storage takes its place.
  void SwapAndPop(Entity e, Entity last) {
    MOCHI_ASSERT_VERBOSE(IsValid(e) && IsValid(last), "Invalid entity.");
    MOCHI_ASSERT_VERBOSE(TryGet(e) && TryGet(last), "Both must have the component.");
    size_t const i = ToIndex(e);
    size_t const iLast = ToIndex(last);
    Page& page = *_pages[i / kPageSize];
    void*& address = page.components[i % kPageSize];
    _pages[iLast / kPageSize]->components[iLast % kPageSize] = address;
    address = nullptr;
    if (--page.numComponents == 0) MOCHI_UNLIKELY {
      RemovePage(i / kPageSize);
    }
  }

  // For testing only.
  [[nodiscard]] int GetNumPages() const {
    return StaticCast<int>(std::count_if(
        _pages.begin(), _pages.end(), [](auto const& page) { return page != nullptr; }));
  }
  [[nodiscard]] int GetPageListCapacity() const {
    return StaticCast<int>(_pages.capacity());
  }

 private:
  friend class Registry;

  struct Page {
    std::array<void*, kPageSize> components{}; // Null for entities without the component
    int numComponents = 0;
  };

  [[nodiscard]] static size_t ToIndex(Entity e) {
    return entt::entt_traits<Entity>::to_entity(e);
  }

#if MOCHI_ASSERT_VERBOSE_ENABLED
  // Whether the entity exists. The table of the storages that stand for missing pools belongs to no
  // registry, so it can't tell, but it's always empty.
  [[nodiscard]] bool IsValid(Entity e) const {
    return _registry == nullptr || _registry->valid(e);
  }
#endif

  // Compares an entity's component with EnTT's own data.
  [[nodiscard]] bool MatchesStorage(Entity e, void const* component) const {
    if (_storage == nullptr || !_storage->contains(e)) {
      return component == nullptr;
    }
    void const* const expected = _storage->get(e); // Null for tags
    return expected ? component == expected : component != nullptr;
  }

  // Adding and removing pages is rare, so it stays out of the code of each component type.
  MOCHI_NO_INLINE void AddPage(size_t pageIndex) {
    // All registries share the storage that stands for missing pools, so adding a component to it
    // is an error in all builds. Its table has no pages, so the attempt gets here.
    MOCHI_ASSERT(_storage != nullptr, "The storage of a missing pool is read-only.");
    if (pageIndex >= _pages.size()) {
      _pages.resize(pageIndex + 1);
    }
    _pages[pageIndex] = std::make_unique<Page>();
  }

  MOCHI_NO_INLINE void RemovePage(size_t pageIndex) {
    _pages[pageIndex].reset();

    // Trimming the list and growing it again takes time proportional to its length. So it's only
    // trimmed after losing that many pages, in case the component comes back.
    if (++_numRemovedPages < _pages.size()) {
      return;
    }
    _numRemovedPages = 0;
    while (!_pages.empty() && _pages.back() == nullptr) {
      _pages.pop_back();
    }
    // Keep spare capacity until three quarters of it are unused, to limit reallocations.
    if (_pages.size() <= _pages.capacity() / 4) {
      _pages.shrink_to_fit();
    }
  }

  SparseSet const* _storage = nullptr;
#if MOCHI_ASSERT_VERBOSE_ENABLED
  entt::basic_registry<Entity> const* _registry = nullptr;
#endif
  DynamicArray<std::unique_ptr<Page>> _pages;
  size_t _numRemovedPages = 0; // Since the list was last trimmed
};

namespace details {

// Table of EnTT's placeholders for missing storages, which belong to no registry and stay empty.
inline ComponentTable g_emptyTable;

} // namespace details

/**
 * @brief EnTT's registry, with a table of the components of each type. All registries of
 * @ref Entity must be of this type. Others assert when they create a storage.
 *
 * EnTT takes seven dependent loads to find a component: three for the type's storage, in a hash
 * map, three for the entity's position in it, and one for the address of that position. A table
 * takes four.
 */
class Registry final : public entt::basic_registry<Entity> {
 public:
  using Base = entt::basic_registry<Entity>;

  MOCHI_DECLARE_NO_COPY_NO_MOVE(Registry);
  Registry() : _tables(details::g_numComponentTypes) {
    set<CRegistryIdentity>(CRegistryIdentity{.self = this});
#if MOCHI_ASSERT_VERBOSE_ENABLED
    for (ComponentTable& table : _tables) {
      table._registry = this;
    }
#endif
  }

  // Destroys the components while the tables exist, so that their destructors can look up those
  // that aren't destroyed yet. They must not add any. Destructors of context variables run later,
  // so they must not use the registry.
  //
  // Unlike EnTT's destructor, this calls the on_destroy listeners. So an object that listens must
  // outlive the registry, or disconnect first.
  ~Registry() {
    clear();
  }

  template <typename T>
  [[nodiscard]] ComponentTable const& GetTable() const {
    MOCHI_ASSERT_VERBOSE(IsRegistry(*this), "The registry was replaced through its base class.");
    static_assert(
        std::is_same_v<std::remove_const_t<T>, std::decay_t<T>>,
        "A component type can only be const-qualified.");
    static_assert(
        !std::is_base_of_v<entt::registry, T> && !std::is_base_of_v<Base, T>,
        "A registry isn't a component. Systems that need it take an ecs::Registry.");
    int const i = details::g_componentTypeIndex<std::remove_const_t<T>>;
    MOCHI_ASSERT_VERBOSE(
        i > 0 && i < isize(_tables),
        "Unknown component type. Was the registry created before main()?");
    return _tables[i];
  }

  // Same as ecs::Get, ecs::TryGet, ecs::HasAll and ecs::HasAny, so the entity must exist. They hide
  // EnTT's functions with these names, which search a hash map. mochi_ecs.h defines them. Without
  // it, calls don't compile, because the return types are deduced.
  template <typename T>
  [[nodiscard]] decltype(auto) get(Entity e);
  template <typename T>
  [[nodiscard]] decltype(auto) get(Entity e) const;
  template <typename T>
  [[nodiscard]] decltype(auto) try_get(Entity e);
  template <typename T>
  [[nodiscard]] decltype(auto) try_get(Entity e) const;
  template <typename... T>
  [[nodiscard]] decltype(auto) all_of(Entity e) const;
  template <typename... T>
  [[nodiscard]] decltype(auto) any_of(Entity e) const;

  // They hide EnTT's functions with this name. Without a type, EnTT's would allow changes that skip
  // the tables, so this one is read-only. With a type, the return type makes sure that EnTT uses
  // our storage. EnTT also takes a name, for storages that we don't support.
  [[nodiscard]] auto storage() const noexcept {
    return Base::storage();
  }
  template <typename T>
  [[nodiscard]] entt::sigh_storage_mixin<ComponentStorage<T>>& storage() {
    return Base::storage<T>();
  }
  template <typename T>
  [[nodiscard]] entt::sigh_storage_mixin<ComponentStorage<T>> const& storage() const {
    return Base::storage<T>();
  }

 private:
  template <typename T>
  friend class ComponentStorage;

  // Context variable that tells this type apart from EnTT's, even if one is moved into the other.
  struct CRegistryIdentity {
    Base const* self = nullptr;
  };

  [[nodiscard]] static bool IsRegistry(Base const& reg) {
    auto const* identity = reg.try_ctx<CRegistryIdentity>();
    return identity != nullptr && identity->self == &reg;
  }

  // Connects a new storage to its table. Runs once per component type, so all builds check it.
  template <typename T>
  [[nodiscard]] static ComponentTable& BindTable(Base& reg, SparseSet& storage) {
    MOCHI_ASSERT(IsRegistry(reg), "Please use ecs::Registry instead of EnTT's own type.");
    auto& tables = static_cast<Registry&>(reg)._tables;
    int const i = details::g_componentTypeIndex<T>;
    MOCHI_ASSERT(
        i > 0 && i < isize(tables),
        "Unknown component type. Was the registry created before main()?");
    tables[i]._storage = &storage;
    return tables[i];
  }

  // Storages point to their tables, so this is never resized.
  DynamicArray<ComponentTable> _tables;
};

/**
 * @brief EnTT's storage of the components of a type, which keeps their @ref ComponentTable. Adding
 * components through its base class would skip the table. The entity passed to its lookups must
 * exist: unlike EnTT's, they don't compare the version of the entity. Verbose builds check it.
 */
template <typename T>
class ComponentStorage : public entt::basic_storage<Entity, T> {
  using Base = entt::basic_storage<Entity, T>;
  static_assert(
      !entt::component_traits<T>::in_place_delete,
      "Only removal by swapping is supported.");

 public:
  MOCHI_DECLARE_NO_COPY_NO_MOVE(ComponentStorage);
  ComponentStorage() = default;
  ~ComponentStorage() override = default;

  [[nodiscard]] bool contains(Entity e) const noexcept {
    return _table->TryGet(e) != nullptr;
  }

  [[nodiscard]] decltype(auto) get(Entity e) const noexcept {
    if constexpr (entt::ignore_as_empty_v<T>) {
      MOCHI_ASSERT_VERBOSE(contains(e), "The entity doesn't have the tag.");
    } else {
      return *static_cast<T const*>(_table->Get(e));
    }
  }

  [[nodiscard]] decltype(auto) get(Entity e) noexcept {
    if constexpr (entt::ignore_as_empty_v<T>) {
      MOCHI_ASSERT_VERBOSE(contains(e), "The entity doesn't have the tag.");
    } else {
      return *static_cast<T*>(_table->Get(e));
    }
  }

  [[nodiscard]] auto get_as_tuple(Entity e) const noexcept {
    if constexpr (entt::ignore_as_empty_v<T>) {
      get(e);
      return std::tuple<>{};
    } else {
      return std::tuple<T const&>{get(e)};
    }
  }

  [[nodiscard]] auto get_as_tuple(Entity e) noexcept {
    if constexpr (entt::ignore_as_empty_v<T>) {
      get(e);
      return std::tuple<>{};
    } else {
      return std::tuple<T&>{get(e)};
    }
  }

  template <typename... Args>
  void emplace(Entity e, Args&&... args) {
    if constexpr (entt::ignore_as_empty_v<T>) {
      Base::emplace(e, std::forward<Args>(args)...);
      _table->Set(e, this);
    } else {
      _table->Set(e, std::addressof(Base::emplace(e, std::forward<Args>(args)...)));
    }
  }

  template <typename... Args>
  void insert(Args&&... args) {
    size_t const oldSize = Base::size();
    Base::insert(std::forward<Args>(args)...);
    for (size_t i = oldSize; i < Base::size(); ++i) {
      UpdateTable(Base::data()[i]);
    }
  }

  template <typename... Args>
  void sort(Args&&... args) {
    Base::sort(std::forward<Args>(args)...);
    SparseSet const& entities = *this;
    for (Entity const e : entities) {
      UpdateTable(e);
    }
  }

  // EnTT's other ways to move components, which would leave the table with old addresses.
  template <typename... Args>
  void respect(Args&&...) = delete;
  template <typename... Args>
  void sort_n(Args&&...) = delete;
  template <typename... Args>
  void swap(Args&&...) noexcept = delete;
  template <typename... Args>
  void swap_elements(Args&&...) = delete;

  // Called with the registry when it creates the storage.
  void bind(entt::any value) noexcept override {
    if (auto* reg = entt::any_cast<Registry::Base>(&value)) {
      MOCHI_ASSERT(
          &std::as_const(*reg).template storage<T>() == this, "Named storages aren't supported.");
      _table = &Registry::BindTable<T>(*reg, *this);
    }
    Base::bind(std::move(value));
  }

 protected:
  // Emplaces a component without knowing its type.
  void try_emplace(Entity e, void const* component) override {
    Base::try_emplace(e, component);
    if (Base::contains(e)) {
      UpdateTable(e);
    }
  }

  void swap_and_pop(Entity e) override {
    _table->SwapAndPop(e, Base::data()[Base::size() - 1]);
    Base::swap_and_pop(e);
  }

 private:
  void UpdateTable(Entity e) {
    if constexpr (entt::ignore_as_empty_v<T>) {
      _table->Set(e, this);
    } else {
      _table->Set(e, std::addressof(Base::get(e)));
    }
  }

  ComponentTable* _table = &details::g_emptyTable;
};

} // namespace mochi::ecs
