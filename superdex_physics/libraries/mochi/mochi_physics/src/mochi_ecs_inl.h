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

#include "mochi_ecs.h" // back-include for Intellisense

#include <mochi_core/utils/debug.h>
#include <mochi_core/utils/reflection.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <functional>
#include <iterator>
#include <memory>
#include <optional>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace mochi::ecs {

/**************************************************************************
  Manipulating entt::type_list
*/

// Return an entt::type_list by concatenating two or more other type_lists
template <typename... Lists>
constexpr auto CatTypeLists(Lists...) {
  return entt::type_list_cat_t<Lists...>{};
}

// Given one or more entt::type_list, return a type_list of just the unique types.
template <typename... Lists>
constexpr auto GetUniqueTypes(Lists... lists) {
  return entt::type_list_unique_t<decltype(CatTypeLists(lists...))>{};
}

// Given an entt::type_list, return a type_list containing just the const types.
template <typename... ArgsT>
constexpr auto SelectConstTypes(entt::type_list<ArgsT...>) {
  return CatTypeLists(
      std::conditional_t<std::is_const_v<ArgsT>, entt::type_list<ArgsT>, entt::type_list<>>{}...);
}

// Given an entt::type_list, return a type_list containing just the non-const types.
template <typename... ArgsT>
constexpr auto SelectNonConstTypes(entt::type_list<ArgsT...>) {
  return CatTypeLists(
      std::conditional_t<std::is_const_v<ArgsT>, entt::type_list<>, entt::type_list<ArgsT>>{}...);
}

// Given an entt::type_list, return the const version of those same types
template <typename... ArgsT>
constexpr auto AddConst(entt::type_list<ArgsT...>) {
  return entt::type_list<std::add_const_t<ArgsT>...>{};
}

// Return an entt::type_list with all the types in both lists
template <typename... A, typename... B>
constexpr auto GetTypeListIntersection(entt::type_list<A...> a, entt::type_list<B...> /*b*/) {
  return GetUniqueTypes(
      std::conditional_t<
          entt::type_list_contains_v<decltype(a), B>,
          entt::type_list<B>,
          entt::type_list<>>{}...);
}

template <typename T, typename S1 = std::void_t<>, typename S2 = std::void_t<>>
struct UnderlyingValueType {
  using type = std::remove_reference_t<std::remove_pointer_t<T>>;
};
template <typename T>
struct UnderlyingValueType<T* const> {
  using type = T;
};
template <typename T>
struct UnderlyingValueType<std::reference_wrapper<T>> {
  using type = T;
};
template <typename T, typename S1> // specialization for smart pointers with T::operator*
struct UnderlyingValueType<T, S1, std::void_t<decltype(*std::declval<T>())>> {
  using type = typename std::remove_reference_t<decltype(*std::declval<T>())>;
};
template <typename T, typename S2> // specialization for containers with T::begin()
struct UnderlyingValueType<T, std::void_t<decltype(*std::declval<T>().begin())>, S2> {
  using type = typename std::remove_reference_t<decltype(*std::declval<T>().begin())>;
};

template <class T, class... Ts>
struct IsAny : std::disjunction<std::is_same<T, Ts>...> {};

// LooksMutable<T> is std::true_type if we can detect a way in which type T exposes mutable data
// access. Used to enforce the policy that per-entity systems should not receive mutable external
// parameters.
template <typename T>
using LooksMutable = std::integral_constant<
    bool,
    !std::is_const_v<typename UnderlyingValueType<T>::type> &&
        !std::is_same_v<T, typename UnderlyingValueType<T>::type>>;

// Return LookMutable<T> is true_type for any of the arguments. See LooksMutable, above.
template <typename... ArgsT>
constexpr bool LooksLikeMutableDataAccess() {
  return IsAny<std::true_type, LooksMutable<ArgsT>...>::value;
}

/**************************************************************************
  Finding Pools and Components
*/

// The type of the registry's pool of component T
template <typename T>
using PoolT = typename entt::storage_traits<entt::entity, std::remove_const_t<T>>::storage_type;

// In debug builds, warns by name if one of the given components isn't registered. System
// invocations call it for every component that their view includes or excludes before they look up
// any pool, so that their warning doesn't depend on which pools exist or on where a check stops.
template <typename... T>
MOCHI_FORCE_INLINE void WarnIfUnregistered([[maybe_unused]] entt::registry const& reg) {
#if MOCHI_DEBUG
  (DetectUnregisteredComponent<T>(reg), ...);
#endif // MOCHI_DEBUG
}

namespace detail {

// FindPool's search through the registry, out of line so that its call sites only inline the check
// of the recorded position.
template <typename ComponentT>
[[nodiscard]] MOCHI_NO_INLINE PoolT<ComponentT> const& FindPoolInRegistry(
    entt::registry const& reg) {
  WarnIfUnregistered<ComponentT>(reg);
  return reg.storage<ComponentT>();
}

} // namespace detail

// Finds the registry's pool of component T at the position RegisterComponent last recorded for it,
// and otherwise through the const registry, which unlike the mutable one never inserts a pool. For
// a missing pool, it returns EnTT's empty placeholder, a static shared by all registries, which
// callers must only read, as views do. In debug builds, the search through the registry also warns
// about an unregistered component, even one without a pool, which DetectUnregisteredComponents
// can't count.
template <typename T>
[[nodiscard]] MOCHI_FORCE_INLINE PoolT<T> const& FindPool(entt::registry const& reg) {
  using ComponentT = std::remove_const_t<T>;
  auto const pools = reg.storage();
  auto const hint = detail::g_poolHint<ComponentT>.load(std::memory_order_relaxed);
  if (hint.position < static_cast<std::size_t>(pools.end() - pools.begin())) MOCHI_LIKELY {
    auto const [id, pool] = pools.begin()[hint.position];
    if (id == hint.id) MOCHI_LIKELY {
      return static_cast<PoolT<T> const&>(pool);
    }
  }
  return detail::FindPoolInRegistry<ComponentT>(reg);
}

template <typename T>
[[nodiscard]] MOCHI_FORCE_INLINE PoolT<T>& FindPool(entt::registry& reg) {
  return const_cast<PoolT<T>&>(FindPool<T>(std::as_const(reg)));
}

// Like entt::registry::try_get, but on a storage returned by entt::registry::storage. Loops over
// many entities fetch the storage once, which skips the registry's storage lookup per entity.
template <class StorageT>
[[nodiscard]] MOCHI_FORCE_INLINE auto* TryGet(StorageT& storage, entt::entity e) {
  return storage.contains(e) ? std::addressof(storage.get(e)) : nullptr;
}

// The component type that Get and TryGet give access to: const for a const registry, as with
// entt::registry.
template <typename T, typename RegistryT>
using ComponentAccessT = std::conditional_t<std::is_const_v<RegistryT>, T const, T>;

// Like entt::registry::all_of, get and try_get for a single component, but faster, since they find
// the pool with FindPool. Prefer them over the registry's members. Empty components (tags) have no
// value to get: use Has.
template <typename T, typename RegistryT>
[[nodiscard]] MOCHI_FORCE_INLINE bool Has(RegistryT& reg, entt::entity e) {
  MOCHI_ASSERT_VERBOSE(reg.valid(e), "Invalid entity.");
  return FindPool<T>(reg).contains(e);
}

template <typename T, typename RegistryT>
[[nodiscard]] MOCHI_FORCE_INLINE ComponentAccessT<T, RegistryT>& Get(
    RegistryT& reg,
    entt::entity e) {
  static_assert(!entt::ignore_as_empty_v<std::remove_const_t<T>>, "Tags have no value: use Has.");
  MOCHI_ASSERT_VERBOSE(reg.valid(e), "Invalid entity.");
  return FindPool<T>(reg).get(e);
}

template <typename T, typename RegistryT>
[[nodiscard]] MOCHI_FORCE_INLINE ComponentAccessT<T, RegistryT>* TryGet(
    RegistryT& reg,
    entt::entity e) {
  static_assert(!entt::ignore_as_empty_v<std::remove_const_t<T>>, "Tags have no value: use Has.");
  MOCHI_ASSERT_VERBOSE(reg.valid(e), "Invalid entity.");
  return TryGet(FindPool<T>(reg), e);
}

// Like entt::registry::all_of and any_of for several components, but on the pools of FindPool.
template <typename... T, typename RegistryT>
[[nodiscard]] MOCHI_FORCE_INLINE bool HasAll(RegistryT& reg, entt::entity e) {
  return (Has<T>(reg, e) && ...);
}

template <typename... T, typename RegistryT>
[[nodiscard]] MOCHI_FORCE_INLINE bool HasAny(RegistryT& reg, entt::entity e) {
  return (Has<T>(reg, e) || ...);
}

/**************************************************************************
  Base Traits for System Parameters
*/

// SystemParamFetchSingleFromRegistry determines how the type T is retrieved from an entity in the
// registry for a given parameter type of a system when a system is called from the invoker. By
// default, SystemParamFetchSingleFromRegistry throws a compile time error if a retrieval
// strategy is not specified.
template <typename T>
struct SystemParamFetchSingleFromRegistry {
  static T Get(entt::registry& /*reg*/, entt::entity /*e*/) {
    static_assert(
        std::is_void_v<T>, "No Matching specialization of SystemParamFetchSingleFromRegistry!");
  }
};

// Same as SystemParamFetchSingleFromRegistry, except that it retrieves the data from a view
// instead of a registry. This is in general more performant.
// This is used as the invoker when the type T has a non-trivial ParamViewIncludeDependencies
// trait.
template <typename T, typename ViewT>
struct SystemParamFetchSingleFromView {
  static T Get(ViewT const& /*view*/, entt::entity /*e*/) {
    static_assert(
        std::is_void_v<T>, "No Matching specialization of SystemParamFetchSingleFromView!");
  }
};

// Trait to determine the include dependencies on the iteration view that a per-entity system
// implies
template <typename T>
struct ParamViewIncludeDependencies : entt::type_list<> {};

// Trait to determine the exclude dependencies on the iteration view that a per-entity system
// implies
template <typename T>
struct ParamViewExcludeDependencies : entt::type_list<> {};

// Trait to list all of the dependencies of a system parameter
template <typename T>
struct ParamDependencies : entt::type_list<> {};

/**************************************************************************
    System Parameter Trait Specializations
*/

// For a constant pointer, the access mode is read and the component type
// is treated as optional.
template <typename T>
struct SystemParamFetchSingleFromRegistry<T const*> {
  MOCHI_FORCE_INLINE static T const* Get(entt::registry const& reg, entt::entity e) {
    return ecs::TryGet<T const>(reg, e);
  }
};

template <typename T>
struct ParamDependencies<T const*> : entt::type_list<T const> {};
template <typename T>
struct ParamViewIncludeDependencies<T const*> : entt::type_list<> {};
template <typename T>
struct ParamViewExcludeDependencies<T const*> : entt::type_list<> {};

// For a constant reference, the access mode is read and the component type
// is not optional
template <typename T>
struct SystemParamFetchSingleFromRegistry<T const&> {
  MOCHI_FORCE_INLINE static T const& Get(entt::registry const& reg, entt::entity e) {
    return ecs::Get<T const>(reg, e);
  }
};

template <typename T, typename... IncludeT, typename... ExcludeT>
struct SystemParamFetchSingleFromView<
    T const&,
    ViewEx<Included<IncludeT...>, Excluded<ExcludeT...>>> {
  MOCHI_FORCE_INLINE static T const& Get(
      ViewEx<Included<IncludeT...>, Excluded<ExcludeT...>> const& view,
      entt::entity e) {
    return view.template get<T const>(e);
  }
};

template <typename T>
struct ParamDependencies<T const&> : entt::type_list<T const> {};
template <typename T>
struct ParamViewIncludeDependencies<T const&> : entt::type_list<T const> {};
template <typename T>
struct ParamViewExcludeDependencies<T const&> : entt::type_list<> {};

// For a pointer, the access mode is write and the component type
// is optional
template <typename T>
struct SystemParamFetchSingleFromRegistry<T*> {
  MOCHI_FORCE_INLINE static T* Get(entt::registry& reg, entt::entity e) {
    return ecs::TryGet<T>(reg, e);
  }
};

template <typename T>
struct ParamDependencies<T*> : entt::type_list<T> {};
template <typename T>
struct ParamViewIncludeDependencies<T*> : entt::type_list<> {};
template <typename T>
struct ParamViewExcludeDependencies<T*> : entt::type_list<> {};

// For a reference, the access mode is write and the component type
// is not optional
template <typename T>
struct SystemParamFetchSingleFromRegistry<T&> {
  MOCHI_FORCE_INLINE static T& Get(entt::registry& reg, entt::entity e) {
    return ecs::Get<T>(reg, e);
  }
};

template <typename T, typename... IncludeT, typename... ExcludeT>
struct SystemParamFetchSingleFromView<T&, ViewEx<Included<IncludeT...>, Excluded<ExcludeT...>>> {
  MOCHI_FORCE_INLINE static T& Get(
      ViewEx<Included<IncludeT...>, Excluded<ExcludeT...>> const& view,
      entt::entity e) {
    return view.template get<T>(e);
  }
};

template <typename T>
struct ParamDependencies<T&> : entt::type_list<T> {};
template <typename T>
struct ParamViewIncludeDependencies<T&> : entt::type_list<T> {};
template <typename T>
struct ParamViewExcludeDependencies<T&> : entt::type_list<> {};

// For an OptionalTag, the access mode is read and a boolean flag is
// returned (wrapped in OptionalTag) whose value is whether or not
// the entity has a tag of type T.
template <typename T>
struct SystemParamFetchSingleFromRegistry<OptionalTag<T>> {
  MOCHI_FORCE_INLINE static OptionalTag<T> Get(entt::registry const& reg, entt::entity e) {
    return OptionalTag<T>(ecs::Has<T>(reg, e));
  }
};

template <typename T>
struct ParamDependencies<OptionalTag<T>> : entt::type_list<std::add_const_t<T>> {};

// For an Required, the access mode is read and an empty structure is returned
template <typename... T>
struct SystemParamFetchSingleFromRegistry<Included<T...>> {
  MOCHI_FORCE_INLINE static Included<T...> Get(entt::registry const& /*reg*/, entt::entity /*e*/) {
    return Included<T...>{};
  }
};

template <typename ViewT, typename... T>
struct SystemParamFetchSingleFromView<Included<T...>, ViewT> {
  MOCHI_FORCE_INLINE static Included<T...> Get(ViewT const& /*view*/, entt::entity /*e*/) {
    return Included<T...>{};
  }
};

template <typename... T>
struct ParamDependencies<Included<T...>> : entt::type_list<std::add_const_t<T>...> {};
template <typename... T>
struct ParamViewIncludeDependencies<Included<T...>> : entt::type_list<std::add_const_t<T>...> {};
template <typename... T>
struct ParamViewExcludeDependencies<Included<T...>> : entt::type_list<> {};

// For an Excluded, the access mode is read and an empty structure is returned
template <typename... T>
struct SystemParamFetchSingleFromRegistry<Excluded<T...>> {
  MOCHI_FORCE_INLINE static Excluded<T...> Get(entt::registry const& /*reg*/, entt::entity /*e*/) {
    return Excluded<T...>{};
  }
};

template <typename... T>
struct ParamDependencies<Excluded<T...>> : entt::type_list<std::add_const_t<T>...> {};
template <typename... T>
struct ParamViewIncludeDependencies<Excluded<T...>> : entt::type_list<> {};
template <typename... T>
struct ParamViewExcludeDependencies<Excluded<T...>> : entt::type_list<T...> {};

// For a registry, the access mode is write, and we simple return
// a reference to the full registry.
template <>
struct SystemParamFetchSingleFromRegistry<entt::registry&> {
  template <typename RegistryT>
  MOCHI_FORCE_INLINE static entt::registry& Get(RegistryT& reg, entt::entity /*e*/) {
    return reg;
  }
};

template <>
struct ParamDependencies<entt::registry&> : entt::type_list<> {};
template <>
struct ParamViewIncludeDependencies<entt::registry&> : entt::type_list<> {};
template <>
struct ParamViewExcludeDependencies<entt::registry&> : entt::type_list<> {};

// Same as above, except access is read-only.
template <>
struct SystemParamFetchSingleFromRegistry<entt::registry const&> {
  MOCHI_FORCE_INLINE static entt::registry const& Get(entt::registry& reg, entt::entity /*e*/) {
    return reg;
  }
};

template <>
struct ParamDependencies<entt::registry const&> : entt::type_list<> {};
template <>
struct ParamViewIncludeDependencies<entt::registry const&> : entt::type_list<> {};
template <>
struct ParamViewExcludeDependencies<entt::registry const&> : entt::type_list<> {};

// If the system requests an entity id, then we simply pass through the current
// entity.
template <>
struct SystemParamFetchSingleFromRegistry<entt::entity> {
  MOCHI_FORCE_INLINE static entt::entity Get(entt::registry& /*reg*/, entt::entity e) {
    return e;
  }
};

template <>
struct SystemParamFetchSingleFromRegistry<NoComponent> {
  MOCHI_FORCE_INLINE static NoComponent Get(entt::registry const& /*reg*/, entt::entity /*e*/) {
    return {};
  }
};

// If the system requests a CtxGlobal, we query the registry context. Note that
// this access is read-only.
template <typename T>
struct SystemParamFetchSingleFromRegistry<CtxGlobal<T const>> {
  MOCHI_FORCE_INLINE static CtxGlobal<T const> Get(entt::registry& reg, entt::entity /*e*/) {
    return CtxGlobal<T const>(reg.ctx<T const>());
  }
};

template <typename T>
struct ParamDependencies<CtxGlobal<T const>> : entt::type_list<T const> {};
template <typename T>
struct ParamViewIncludeDependencies<CtxGlobal<T const>> : entt::type_list<> {};
template <typename T>
struct ParamViewExcludeDependencies<CtxGlobal<T const>> : entt::type_list<> {};

// If the system requests a OptionalCtxGlobal, we query the registry context. Note that
// this access is read-only.
template <typename T>
struct SystemParamFetchSingleFromRegistry<OptionalCtxGlobal<T const>> {
  MOCHI_FORCE_INLINE static OptionalCtxGlobal<T const> Get(
      entt::registry& reg,
      entt::entity /*e*/) {
    return OptionalCtxGlobal<T const>(reg.try_ctx<T const>());
  }
};

template <typename T>
struct ParamDependencies<OptionalCtxGlobal<T const>> : entt::type_list<T const> {};
template <typename T>
struct ParamViewIncludeDependencies<OptionalCtxGlobal<T const>> : entt::type_list<> {};
template <typename T>
struct ParamViewExcludeDependencies<OptionalCtxGlobal<T const>> : entt::type_list<> {};

// Creating a context global in write mode is invalid, otherwise multiple entities
// might write to the same object.
template <typename T>
struct SystemParamFetchSingleFromRegistry<CtxGlobal<T>> {
  template <typename RegistryT>
  static inline CtxGlobal<T> Get(RegistryT& /*reg*/, entt::entity /*e*/) {
    static_assert(
        std::is_void_v<RegistryT>,
        "Per-entity systems are not allowed to write to a CtxGlobal. Please make it const. Example: CtxGlobal<ComponentName const>");
  }
};

template <typename T>
struct ParamDependencies<CtxGlobal<T>> : entt::type_list<T> {};
template <typename T>
struct ParamViewIncludeDependencies<CtxGlobal<T>> : entt::type_list<> {};
template <typename T>
struct ParamViewExcludeDependencies<CtxGlobal<T>> : entt::type_list<> {};

// Creating a context global in write mode is invalid, otherwise multiple entities
// might write to the same object.
template <typename T>
struct SystemParamFetchSingleFromRegistry<OptionalCtxGlobal<T>> {
  template <typename RegistryT>
  static inline OptionalCtxGlobal<T> Get(RegistryT& /*reg*/, entt::entity /*e*/) {
    static_assert(
        std::is_void_v<RegistryT>, "Cannot write to a CtxGlobal in a single-entity system!");
  }
};

template <typename T>
struct ParamDependencies<OptionalCtxGlobal<T>> : entt::type_list<T> {};
template <typename T>
struct ParamViewIncludeDependencies<OptionalCtxGlobal<T>> : entt::type_list<> {};
template <typename T>
struct ParamViewExcludeDependencies<OptionalCtxGlobal<T>> : entt::type_list<> {};

/**************************************************************************
  Access Verification Metafunctions
*/

// A metafunction for determining whether RequestedT is a valid access a single allowed access
// of type AllowedT. The result is true if RequestedT is either AllowedT or const AllowedT.
// If AllowedT is a WildcardWrite, the result is always true.
// If AllowedT is a WildcardRead, the result is true if RequestedT is const
template <typename RequestedT, typename AllowedT>
struct VerifyAccessToTypeSingle : IsAny<RequestedT, std::add_const_t<AllowedT>, AllowedT> {};
template <typename RequestedT>
struct VerifyAccessToTypeSingle<RequestedT, WildcardRead> : std::is_const<RequestedT> {};
template <typename RequestedT>
struct VerifyAccessToTypeSingle<RequestedT, WildcardWrite> : std::true_type {};
template <>
struct VerifyAccessToTypeSingle<WildcardRead, WildcardRead> : std::true_type {};
template <>
struct VerifyAccessToTypeSingle<WildcardWrite, WildcardRead> : std::false_type {};

// A metafunction for determining whether T is a valid access given the entt::type_list
// TokenT. Simply checks VerifyAccessToTypeSingle for every type in the token
template <typename RequestedT, typename AllowedToken>
struct VerifyAccessToType;

template <typename RequestedT, typename... AllowedT>
struct VerifyAccessToType<RequestedT, entt::type_list<AllowedT...>>
    : std::disjunction<VerifyAccessToTypeSingle<RequestedT, AllowedT>...> {};

// A metafunction for determining whether a requested access token is allowed by
// another access token. Every type in the requested token must be a valid access for this
// to be true.
template <typename RequestedToken, typename AllowedToken>
struct VerifyAccessToken;

template <typename... RequestedT, typename... AllowedT>
struct VerifyAccessToken<entt::type_list<RequestedT...>, entt::type_list<AllowedT...>>
    : std::conjunction<VerifyAccessToType<RequestedT, entt::type_list<AllowedT...>>...> {};

template <typename Requested, typename Allowed>
constexpr bool IsAccessTokenValid_v = VerifyAccessToken<Requested, Allowed>::value;

// Metafunction to determine if a type is accessible via a view
template <typename T, typename ViewT>
struct IsParamAccessibleFromView;

// The ParamViewIncludeDependency list must not be empty, and all types must be a valid access
// with respect to the types of the view.
template <typename T, typename... IncludeT, typename... ExcludeT>
struct IsParamAccessibleFromView<T, ViewEx<Included<IncludeT...>, Excluded<ExcludeT...>>>
    : std::conjunction<
          std::negation<
              std::is_same<typename ParamViewIncludeDependencies<T>::type, entt::type_list<>>>,
          VerifyAccessToken<
              typename ParamViewIncludeDependencies<T>::type,
              entt::type_list<IncludeT...>>> {};

// Return an entt::type_list with all of the component types that the system reads or writes,
// including types referenced within PartialRegistry, View, CtxGlobal, etc...
template <typename... ArgsT>
constexpr auto GetAllParamDependencies() {
  return GetUniqueTypes(typename ParamDependencies<ArgsT>::type{}...);
}

// Return an entt::type_list with all the component types that the system reads, including component
// types used referenced PartialRegistry, View, and CtxGlobal. Does not include WildcardRead.
template <typename... ArgsT>
constexpr auto GetReadParamDependencies() {
  return SelectConstTypes(GetAllParamDependencies<ArgsT...>());
}

// Return an entt::type_list with all the component types that the system writes, including
// component types used referenced PartialRegistry, View, and CtxGlobal. Does not include
// WildcardWrite.
template <typename... ArgsT>
constexpr auto GetWriteParamDependencies() {
  return SelectNonConstTypes(GetAllParamDependencies<ArgsT...>());
}

// Return true if one of the arguments is of type 'entt::registry&' or 'entt::registry const&'
template <typename... ArgsT>
constexpr bool HasRegistryReference() {
  return entt::type_list_contains_v<entt::type_list<ArgsT...>, entt::registry&> ||
      entt::type_list_contains_v<entt::type_list<ArgsT...>, entt::registry const&>;
}

// Return false if the system writes to any component that it also reads. Single entity systems
// should always return true. This ensures that the behavior is order-independent, and safe to
// parallelize.
template <typename... ArgsT>
constexpr bool AreReadsAndWritesIndependent() {
  constexpr auto kReadDeps = GetReadParamDependencies<ArgsT...>();
  constexpr auto kWriteDeps = GetWriteParamDependencies<ArgsT...>();
  constexpr auto kConflicts = GetTypeListIntersection(kReadDeps, AddConst(kWriteDeps));
  return (kConflicts.size == 0);
}

/**************************************************************************
  Partial Registry Access Wrapper
*/

template <typename... AccessT>
class PartialRegistryRead;

template <typename... AccessT>
class PartialRegistryWrite {
 private:
  entt::registry& _registry;

 public:
  using _access_token = entt::type_list<AccessT...>;

  PartialRegistryWrite(entt::registry& reg) : _registry(reg) {}

  template <typename... OtherAccessT>
  PartialRegistryWrite(PartialRegistryWrite<OtherAccessT...> reg) : _registry(reg._registry) {
    static_assert(
        IsAccessTokenValid_v<
            _access_token,
            typename PartialRegistryWrite<OtherAccessT...>::_access_token>,
        "You cannot downcast a partial registry!");
  }

  template <typename Component, typename... Args>
  inline decltype(auto) emplace(entt::entity const entity, Args&&... args) {
    using requested_access = entt::type_list<std::remove_const_t<Component>>;
    static_assert(
        IsAccessTokenValid_v<requested_access, _access_token>,
        "You do not have the necessary permission to emplace this component (write-access necessary!)");
    return _registry.template emplace<Component, Args...>(entity, std::forward<Args>(args)...);
  }

  template <typename Component, typename... Args>
  inline decltype(auto) emplace_or_replace(entt::entity const entity, Args&&... args) {
    using requested_access = entt::type_list<std::remove_const_t<Component>>;
    static_assert(
        IsAccessTokenValid_v<requested_access, _access_token>,
        "You do not have the necessary permission to emplace this component (write-access necessary!)");
    return _registry.template emplace_or_replace<Component, Args...>(
        entity, std::forward<Args>(args)...);
  }

  inline decltype(auto) destroy(entt::entity const entity) {
    using requested_access = entt::type_list<WildcardWrite>;
    static_assert(
        IsAccessTokenValid_v<requested_access, _access_token>,
        "You do not have the necessary permission to emplace this component (WildcardWrite necessary!)");
    return _registry.destroy(entity);
  }

  template <typename It>
  inline decltype(auto) destroy(It first, It last) {
    using requested_access = entt::type_list<WildcardWrite>;
    static_assert(
        IsAccessTokenValid_v<requested_access, _access_token>,
        "You do not have the necessary permission to emplace this component (WildcardWrite necessary!)");
    return _registry.template destroy<It>(first, last);
  }

  template <typename Component, typename... Func>
  inline decltype(auto) patch(entt::entity const entity, Func&&... func) {
    using requested_access = entt::type_list<std::remove_const_t<Component>>;
    static_assert(
        IsAccessTokenValid_v<requested_access, _access_token>,
        "You do not have the necessary permission to emplace this component (write-access necessary!)");
    return _registry.template patch<Component, Func...>(entity, std::forward<Func>(func)...);
  }

  template <typename Component, typename... Args>
  inline decltype(auto) replace(entt::entity const entity, Args&&... args) {
    using requested_access = entt::type_list<std::remove_const_t<Component>>;
    static_assert(
        IsAccessTokenValid_v<requested_access, _access_token>,
        "You do not have the necessary permission to emplace this component (write-access necessary!)");
    return _registry.template replace<Component, Args...>(entity, std::forward<Args>(args)...);
  }

  template <typename Component, typename... Other>
  inline decltype(auto) remove(entt::entity const entity) {
    using requested_access =
        entt::type_list<std::remove_const_t<Component>, std::remove_const_t<Other>...>;
    static_assert(
        IsAccessTokenValid_v<requested_access, _access_token>,
        "You do not have the necessary permission to remove this component (write-access necessary!)");
    return _registry.template remove<Component, Other...>(entity);
  }

  template <typename Component, typename... Other, typename It>
  inline decltype(auto) remove(It first, It last) {
    using requested_access =
        entt::type_list<std::remove_const_t<Component>, std::remove_const_t<Other>...>;
    static_assert(
        IsAccessTokenValid_v<requested_access, _access_token>,
        "You do not have the necessary permission to remove this component (write-access necessary!)");
    return _registry.template remove<Component, Other...>(first, last);
  }

  template <typename Component, typename... Other>
  inline decltype(auto) erase(entt::entity const entity) {
    using requested_access =
        entt::type_list<std::remove_const_t<Component>, std::remove_const_t<Other>...>;
    static_assert(
        IsAccessTokenValid_v<requested_access, _access_token>,
        "You do not have the necessary permission to erase this component (write-access necessary!)");
    return _registry.template erase<Component, Other...>(entity);
  }

  template <typename Component, typename... Other, typename It>
  inline decltype(auto) erase(It first, It last) {
    using requested_access =
        entt::type_list<std::remove_const_t<Component>, std::remove_const_t<Other>...>;
    static_assert(
        IsAccessTokenValid_v<requested_access, _access_token>,
        "You do not have the necessary permission to erase this component (write-access necessary!)");
    return _registry.template erase<Component, Other...>(first, last);
  }

  template <typename... Component>
  [[nodiscard]] inline decltype(auto) all_of(entt::entity const entity) const {
    using requested_access = entt::type_list<std::add_const_t<Component>...>;
    static_assert(
        IsAccessTokenValid_v<requested_access, _access_token>,
        "You do not have the necessary permission to check for this component (read-access necessary!)");
    return HasAll<Component...>(_registry, entity);
  }

  template <typename... Component>
  [[nodiscard]] inline decltype(auto) any_of(entt::entity const entity) const {
    using requested_access = entt::type_list<std::add_const_t<Component>...>;
    static_assert(
        IsAccessTokenValid_v<requested_access, _access_token>,
        "You do not have the necessary permission to check for this component (read-access necessary!)");
    return HasAny<Component...>(_registry, entity);
  }

  template <typename... Component>
  [[nodiscard]] decltype(auto) get([[maybe_unused]] entt::entity const entity) {
    using requested_access = entt::type_list<Component...>;
    static_assert(
        IsAccessTokenValid_v<requested_access, _access_token>,
        "You do not have permission to access this component!");
    if constexpr (sizeof...(Component) == 1) {
      return Get<Component...>(_registry, entity);
    } else {
      return std::forward_as_tuple(Get<Component>(_registry, entity)...);
    }
  }

  template <typename Component, typename... Args>
  [[nodiscard]] decltype(auto) get_or_emplace(entt::entity const entity, Args&&... args) {
    using requested_access =
        entt::type_list<std::remove_const_t<Component>, std::remove_const_t<Args>...>;
    static_assert(
        IsAccessTokenValid_v<requested_access, _access_token>,
        "You do not have permission to access this component!");
    return _registry.template get_or_emplace<Component, Args...>(
        entity, std::forward<Args>(args)...);
  }

  template <typename... Component>
  [[nodiscard]] decltype(auto) try_get([[maybe_unused]] entt::entity const entity) {
    using requested_access = entt::type_list<Component...>;
    static_assert(
        IsAccessTokenValid_v<requested_access, _access_token>,
        "You do not have permission to access this component!");
    if constexpr (sizeof...(Component) == 1) {
      return TryGet<Component...>(_registry, entity);
    } else {
      return std::make_tuple(TryGet<Component>(_registry, entity)...);
    }
  }

  template <typename Component, typename... Other>
  decltype(auto) clear() {
    using requested_access =
        entt::type_list<std::remove_const_t<Component>, std::remove_const_t<Other>...>;
    static_assert(
        IsAccessTokenValid_v<requested_access, _access_token>,
        "You do not have permission to access this component!");
    return _registry.template clear<Component, Other...>();
  }

  template <typename Component, typename... Other, typename... Exclude>
  [[nodiscard]] decltype(auto) view(entt::exclude_t<Exclude...> /*param*/ = {}) {
    using requested_access = entt::type_list<Component, Other..., std::add_const_t<Exclude>...>;
    static_assert(
        IsAccessTokenValid_v<requested_access, _access_token>,
        "You do not have permission to create this view!");
    return _registry.template view<Component, Other...>(entt::exclude_t<Exclude...>());
  }

  template <typename Type, typename... Args>
  Type& set(Args&&... args) {
    using requested_access = entt::type_list<WildcardWrite>;
    static_assert(
        IsAccessTokenValid_v<requested_access, _access_token>,
        "Adding/Removing items from global context requires WildcardWrite access!");
    return _registry.template set<Type, Args...>(std::forward<Args>(args)...);
  }

  template <typename Type>
  void unset() {
    using requested_access = entt::type_list<WildcardWrite>;
    static_assert(
        IsAccessTokenValid_v<requested_access, _access_token>,
        "Adding/Removing items from global context requires WildcardWrite access!");
    return _registry.template unset<Type>();
  }

  template <typename Type, typename... Args>
  [[nodiscard]] Type& ctx_or_set(Args&&... args) {
    using requested_access = entt::type_list<WildcardWrite>;
    static_assert(
        IsAccessTokenValid_v<requested_access, _access_token>,
        "Adding/Removing items from global context requires WildcardWrite access!");
    return _registry.template ctx_or_set<Type, Args...>(std::forward<Args>(args)...);
  }

  template <typename Type>
  [[nodiscard]] decltype(auto) try_ctx() {
    using requested_access = entt::type_list<Type>;
    static_assert(
        IsAccessTokenValid_v<requested_access, _access_token>,
        "You do not have permission to access this context variable!");
    return _registry.template try_ctx<Type>();
  }

  template <typename Type>
  [[nodiscard]] decltype(auto) ctx() {
    using requested_access = entt::type_list<Type>;
    static_assert(
        IsAccessTokenValid_v<requested_access, _access_token>,
        "You do not have permission to access this context variable!");
    return _registry.template ctx<Type>();
  }

  template <typename... OtherT>
  friend class PartialRegistryWrite;
  template <typename... OtherT>
  friend class PartialRegistryRead;
};

template <typename... AccessT>
class PartialRegistryRead {
 protected:
  entt::registry const& _registry;

 public:
  using _access_token = entt::type_list<AccessT...>;

  PartialRegistryRead(entt::registry const& reg) : _registry(reg) {}

  template <typename... OtherAccessT>
  PartialRegistryRead(PartialRegistryRead<OtherAccessT...> reg) : _registry(reg._registry) {
    static_assert(
        IsAccessTokenValid_v<
            _access_token,
            typename PartialRegistryRead<OtherAccessT...>::_access_token>,
        "You cannot downcast a partial registry!");
  }

  template <typename... OtherAccessT>
  PartialRegistryRead(PartialRegistryWrite<OtherAccessT...> reg) : _registry(reg._registry) {
    static_assert(
        IsAccessTokenValid_v<
            _access_token,
            typename PartialRegistryWrite<OtherAccessT...>::_access_token>,
        "You cannot downcast a partial registry!");
  }

  template <typename... Component>
  [[nodiscard]] inline decltype(auto) all_of(entt::entity const entity) const {
    using requested_access = entt::type_list<std::add_const_t<Component>...>;
    static_assert(
        IsAccessTokenValid_v<requested_access, _access_token>,
        "You do not have the necessary permission to check for this component (read-access necessary!)");
    return HasAll<Component...>(_registry, entity);
  }

  template <typename... Component>
  [[nodiscard]] inline decltype(auto) any_of(entt::entity const entity) const {
    using requested_access = entt::type_list<std::add_const_t<Component>...>;
    static_assert(
        IsAccessTokenValid_v<requested_access, _access_token>,
        "You do not have the necessary permission to check for this component (read-access necessary!)");
    return HasAny<Component...>(_registry, entity);
  }

  template <typename... Component>
  [[nodiscard]] decltype(auto) get([[maybe_unused]] entt::entity const entity) const {
    using requested_access = entt::type_list<Component...>;
    static_assert(
        IsAccessTokenValid_v<requested_access, _access_token>,
        "You do not have permission to access this component!");
    if constexpr (sizeof...(Component) == 1) {
      return Get<Component...>(_registry, entity);
    } else {
      return std::forward_as_tuple(Get<Component>(_registry, entity)...);
    }
  }

  template <typename... Component>
  [[nodiscard]] decltype(auto) try_get([[maybe_unused]] entt::entity const entity) const {
    using requested_access = entt::type_list<Component...>;
    static_assert(
        IsAccessTokenValid_v<requested_access, _access_token>,
        "You do not have permission to access this component!");
    if constexpr (sizeof...(Component) == 1) {
      return TryGet<Component...>(_registry, entity);
    } else {
      return std::make_tuple(TryGet<Component>(_registry, entity)...);
    }
  }

  template <typename Component, typename... Other, typename... Exclude>
  [[nodiscard]] decltype(auto) view(entt::exclude_t<Exclude...> /*param*/ = {}) {
    using requested_access = entt::type_list<Component, Other..., std::add_const_t<Exclude>...>;
    static_assert(
        IsAccessTokenValid_v<requested_access, _access_token>,
        "You do not have permission to create this view!");
    return _registry.template view<Component, Other...>(entt::exclude_t<Exclude...>());
  }

  template <typename Type>
  [[nodiscard]] decltype(auto) try_ctx() const {
    using requested_access = entt::type_list<Type>;
    static_assert(
        IsAccessTokenValid_v<requested_access, _access_token>,
        "You do not have permission to access this context variable!");
    return _registry.template try_ctx<Type>();
  }

  template <typename Type>
  [[nodiscard]] decltype(auto) ctx() const {
    using requested_access = entt::type_list<Type>;
    static_assert(
        IsAccessTokenValid_v<requested_access, _access_token>,
        "You do not have permission to access this context variable!");
    return _registry.template ctx<Type>();
  }

  template <typename... OtherT>
  friend class PartialRegistryWrite;
  template <typename... OtherT>
  friend class PartialRegistryRead;
};

template <typename... AccessT>
constexpr bool IsAccessConst_v =
    IsAccessTokenValid_v<entt::type_list<AccessT...>, entt::type_list<WildcardRead>>;

/*
    A thin wrapper around entt::registry that verifies that the user actually has the required
    permissions to access the component types given by AccessT. To specify a wildcard use either
    WildcardRead or WildcardWrite as type parameters. Note that this may have severe performance
    implications in the future.
*/
template <typename... AccessT>
using PartialRegistry = std::conditional_t<
    IsAccessConst_v<AccessT...>,
    PartialRegistryRead<AccessT...>,
    PartialRegistryWrite<AccessT...>>;

// Metafunction to assert that the given list of access tokens has no writes
template <typename... AccessT>
struct IsNoWrite : std::conjunction<std::is_const<AccessT>...> {};

template <typename... AccessT>
constexpr bool IsNoWrite_v = IsNoWrite<AccessT...>::value;

// System parameters and fetching for partial registries
template <typename... AccessT>
struct SystemParamFetchSingleFromRegistry<PartialRegistryRead<AccessT...>> {
  MOCHI_FORCE_INLINE static PartialRegistryRead<AccessT...> Get(
      entt::registry& reg,
      entt::entity /*e*/) {
    static_assert(
        !IsAny<WildcardRead, AccessT...>::value && !IsAny<WildcardWrite, AccessT...>::value,
        "Per-entity systems are not allowed to use WildcardRead nor WildcardWrite");
    return PartialRegistryRead<AccessT...>(reg);
  }
};

template <typename... AccessT>
struct ParamDependencies<PartialRegistryRead<AccessT...>>
    : entt::type_list_diff<
          entt::type_list<AccessT...>,
          entt::type_list<WildcardRead, WildcardWrite>> {};
template <typename... AccessT>
struct ParamViewIncludeDependencies<PartialRegistryRead<AccessT...>> : entt::type_list<> {};
template <typename... AccessT>
struct ParamViewExcludeDependencies<PartialRegistryRead<AccessT...>> : entt::type_list<> {};

template <typename... AccessT>
struct SystemParamFetchSingleFromRegistry<PartialRegistryWrite<AccessT...>> {
  MOCHI_FORCE_INLINE static PartialRegistryWrite<AccessT...> Get(
      entt::registry& reg,
      entt::entity /*e*/) {
    static_assert(
        IsAccessConst_v<AccessT...>,
        "Per-entity systems are not allowed to write to components via PartialRegistry. Please add const. Example: PartialRegistry<ComponentName const>");
    return PartialRegistryWrite<AccessT...>(reg);
  }
};

template <typename... AccessT>
struct ParamDependencies<PartialRegistryWrite<AccessT...>>
    : entt::type_list_diff<
          entt::type_list<AccessT...>,
          entt::type_list<WildcardRead, WildcardWrite>> {};
template <typename... AccessT>
struct ParamViewIncludeDependencies<PartialRegistryWrite<AccessT...>> : entt::type_list<> {};
template <typename... AccessT>
struct ParamViewExcludeDependencies<PartialRegistryWrite<AccessT...>> : entt::type_list<> {};

/**************************************************************************
    System parameters and fetching for ENTT views
*/
template <typename... AccessT, typename... ExcludeT>
struct SystemParamFetchSingleFromRegistry<
    entt::basic_view<entt::entity, entt::get_t<AccessT...>, entt::exclude_t<ExcludeT...>>> {
  MOCHI_FORCE_INLINE static entt::
      basic_view<entt::entity, entt::get_t<AccessT...>, entt::exclude_t<ExcludeT...>>
      Get(entt::registry& reg, entt::entity /*e*/) {
    static_assert(
        IsNoWrite_v<AccessT...>,
        "Per-entity systems are not allowed to write to components via View. Please add const. Example: View<ComponentName const>");
    return reg.view<AccessT...>(entt::exclude_t<ExcludeT...>{});
  }
};

template <typename... IncludeT, typename... ExcludeT>
struct ParamDependencies<ViewEx<Included<IncludeT...>, Excluded<ExcludeT...>>>
    : entt::type_list<IncludeT..., std::add_const_t<ExcludeT>...> {};
template <typename... IncludeT, typename... ExcludeT>
struct ParamViewIncludeDependencies<ViewEx<Included<IncludeT...>, Excluded<ExcludeT...>>>
    : entt::type_list<> {};
template <typename... IncludeT, typename... ExcludeT>
struct ParamViewExcludeDependencies<ViewEx<Included<IncludeT...>, Excluded<ExcludeT...>>>
    : entt::type_list<> {};

// Meta function for extracting types from a type list to be used
// as the inclusion parameters for a view of entities to iterate over in
// InvokeForEach.
template <typename T>
struct IncludeInViewFilter;

template <typename... typesT>
struct IncludeInViewFilter<entt::type_list<typesT...>>
    : entt::type_list_cat<typename ParamViewIncludeDependencies<typesT>::type...> {};

template <typename T>
using IncludeInViewFilter_t = typename IncludeInViewFilter<T>::type;

// Meta function for extracting types from a type list to be used
// as the exclusion parameters for a view of entities to iterate over in
// InvokeForEach.
template <typename T>
struct ExcludeFromViewFilter;

template <typename... typesT>
struct ExcludeFromViewFilter<entt::type_list<typesT...>>
    : entt::type_list_cat<typename ParamViewExcludeDependencies<typesT>::type...> {};

template <typename T>
using ExcludeFromViewFilter_t = typename ExcludeFromViewFilter<T>::type;

// Converts an inclusion type list and exclusion type list into an ENTT view
template <typename includeListT, typename excludeListT>
struct ViewFromTypeLists;

template <typename... IncludeT, typename... ExcludeT>
struct ViewFromTypeLists<entt::type_list<IncludeT...>, entt::type_list<ExcludeT...>> {
  static_assert(sizeof...(IncludeT) != 0, "A view must always include at least one type");
  using type = ViewEx<Included<IncludeT...>, Excluded<ExcludeT...>>;

  MOCHI_FORCE_INLINE static auto Get(entt::registry& reg) {
    WarnIfUnregistered<IncludeT..., ExcludeT...>(reg);
    // Excluded pools come from the mutable registry, which creates a missing one, so that a
    // component added during the invocation still excludes its entity.
    return type{FindPool<IncludeT>(reg)..., reg.storage<std::remove_const_t<ExcludeT>>()...};
  }
};

/**************************************************************************
    System Invocation Utilities
*/

// A helper utility to remove std::reference_wrapper from template parameters.
template <typename T>
struct InvokerUnwrap {
  using result = T;
};

template <typename T>
struct InvokerUnwrap<std::reference_wrapper<T>> {
  using result = T&;
};

// Converts a fetch call with a view and registry into a fetch call with only a registry
template <typename T, typename ViewT>
struct FetchWithViewWrapperRegistry {
  MOCHI_FORCE_INLINE static auto Get(entt::registry& reg, ViewT const& /*view*/, entt::entity e)
      -> decltype(SystemParamFetchSingleFromRegistry<T>::Get(reg, e)) {
    return SystemParamFetchSingleFromRegistry<T>::Get(reg, e);
  }
};

// Converts a fetch call with a view and registry into a fetch call with only a view
template <typename T, typename ViewT>
struct FetchWithViewWrapperView {
  MOCHI_FORCE_INLINE static auto Get(entt::registry& /*reg*/, ViewT const& view, entt::entity e)
      -> decltype(SystemParamFetchSingleFromView<T, ViewT>::Get(view, e)) {
    return SystemParamFetchSingleFromView<T, ViewT>::Get(view, e);
  }
};

template <typename T, typename ViewT>
struct SystemParamFetchSingleWithView;

// Use to redirect a fetch to either a provided view or the registry depending on whether the
// requested object is obtainable from the view provided.
template <typename T, typename... IncludeT, typename... ExcludeT>
struct SystemParamFetchSingleWithView<T, ViewEx<Included<IncludeT...>, Excluded<ExcludeT...>>>
    : std::conditional_t<
          IsParamAccessibleFromView<T, ViewEx<Included<IncludeT...>, Excluded<ExcludeT...>>>::value,
          FetchWithViewWrapperView<T, ViewEx<Included<IncludeT...>, Excluded<ExcludeT...>>>,
          FetchWithViewWrapperRegistry<T, ViewEx<Included<IncludeT...>, Excluded<ExcludeT...>>>> {};

// A structure to be used to determine whether an entity would be contained in a given view type.
template <typename ViewT>
struct IsEntityInView;

template <typename... IncludeT, typename... ExcludeT>
struct IsEntityInView<ViewEx<Included<IncludeT...>, Excluded<ExcludeT...>>> {
  static bool Test(entt::registry& reg, entt::entity e) {
    WarnIfUnregistered<IncludeT..., ExcludeT...>(reg);
    // Entity must have all of the component types in IncludeT and none in ExcludeT
    return (Has<IncludeT>(reg, e) && ...) && !(Has<ExcludeT>(reg, e) || ...);
  }
};

// Builds a view of the given type for a single entity, if the entity is in it. Like IsEntityInView,
// it stops at the first pool that rules the entity out, and the view it returns holds the pools it
// looked up, so fetching the entity's components through it looks up no pool again.
template <typename ViewT>
struct ViewOfEntity;

template <typename... IncludeT, typename... ExcludeT>
struct ViewOfEntity<ViewEx<Included<IncludeT...>, Excluded<ExcludeT...>>> {
  using ViewT = ViewEx<Included<IncludeT...>, Excluded<ExcludeT...>>;

  MOCHI_FORCE_INLINE static std::optional<ViewT> Get(entt::registry& reg, entt::entity e) {
    WarnIfUnregistered<IncludeT..., ExcludeT...>(reg);
    return Get(
        reg, e, std::index_sequence_for<IncludeT...>{}, std::index_sequence_for<ExcludeT...>{});
  }

 private:
  // Keeps the pools by position: several of the view's types can share a pool type, like C and
  // C const, or a type excluded twice.
  template <std::size_t... I, std::size_t... J>
  MOCHI_FORCE_INLINE static std::optional<ViewT>
  Get(entt::registry& reg, entt::entity e, std::index_sequence<I...>, std::index_sequence<J...>) {
    MOCHI_ASSERT_VERBOSE(reg.valid(e), "Invalid entity.");
    std::tuple<PoolT<IncludeT>*...> includes{};
    std::tuple<PoolT<ExcludeT>*...> excludes{};
    bool const isInView =
        ((std::get<I>(includes) = &FindPool<IncludeT>(reg))->contains(e) && ...) &&
        (!(std::get<J>(excludes) = &FindPool<ExcludeT>(reg))->contains(e) && ...);
    if (!isInView) {
      return std::nullopt;
    }
    return ViewT{*std::get<I>(includes)..., *std::get<J>(excludes)...};
  }
};

// Builds a view of the given type, unless an included pool is empty, which leaves the view empty.
// It stops at the first empty pool, such as a missing pool's placeholder.
template <typename ViewT, bool kIterable = true>
struct NonEmptyView;

template <typename... IncludeT, typename... ExcludeT, bool kIterable>
struct NonEmptyView<ViewEx<Included<IncludeT...>, Excluded<ExcludeT...>>, kIterable> {
  // EnTT 3.9's view iterator skips every included pool equal to the leading one, the smallest, so
  // two types that share a pool, like C and C const, leave the iterator a null pool when it leads.
  // Callers that only call contains and get pass kIterable = false.
  static_assert(
      !kIterable ||
          entt::type_list_unique_t<entt::type_list<std::remove_const_t<IncludeT>...>>::size ==
              sizeof...(IncludeT),
      "Per-entity systems invoked globally cannot take a component both as C& and as C const& or "
      "Included<C>, because iterating their view can crash. Please take the component once, for "
      "example as C& alone, or invoke the system on a list of entities or a single entity instead.");

  using ViewT = ViewEx<Included<IncludeT...>, Excluded<ExcludeT...>>;

  MOCHI_FORCE_INLINE static std::optional<ViewT> Get(entt::registry& reg) {
    WarnIfUnregistered<IncludeT..., ExcludeT...>(reg);
    return Get(reg, std::index_sequence_for<IncludeT...>{});
  }

 private:
  // Keeps the pools by position, like ViewOfEntity.
  template <std::size_t... I>
  MOCHI_FORCE_INLINE static std::optional<ViewT> Get(
      entt::registry& reg,
      std::index_sequence<I...>) {
    std::tuple<PoolT<IncludeT>*...> includes{};
    if (((std::get<I>(includes) = &FindPool<IncludeT>(reg))->empty() || ...)) {
      return std::nullopt;
    }
    // Excluded pools come from the mutable registry, as in ViewFromTypeLists.
    return ViewT{*std::get<I>(includes)..., reg.storage<std::remove_const_t<ExcludeT>>()...};
  }
};

// A syntactic sugar class that automatically retrieves the necessary component references
// from the registry to invoke a system on a single entity. Here ExternalT is all of the
// parameters of a system that are not retrieved from the registry, but rather passed in by
// the caller.
template <typename PolicyList, typename... ExternalT>
struct InvokerImpl {
  std::tuple<typename InvokerUnwrap<ExternalT>::result...> _externalParams;

  InvokerImpl(ExternalT... extParams) : _externalParams(extParams...) {}

  // Call this to ensure that you have a legal per-entity system. Some exceptions
  // are allowed for now to handle existing systems in MochiPhysics.
  template <typename... LookupT>
  static constexpr bool EnforcePerEntitySystemPolicies(
      void (* /*system*/)(typename InvokerUnwrap<ExternalT>::result..., LookupT...)) {
    static_assert(
        entt::type_list_contains_v<PolicyList, policy::AllowMutableExternalParams> ||
            !LooksLikeMutableDataAccess<ExternalT...>(),
        "You are not allowed to pass mutable external arguments to a per-entity system because that might "
        "introduce a race condition or order dependency. Please make them const or wrap in std::cref(). If "
        "you are certain that your code is safe, then it is possible to bypass this static_assert by using "
        "ecs::policy::AllowMutableExternalParams.");
    static_assert(
        entt::type_list_contains_v<PolicyList, policy::AllowFullRegistryAccess> ||
            !HasRegistryReference<LookupT...>(),
        "Per-entity systems are not allowed access the whole registry because that might introduce a race "
        "condition or order dependency, and we have no programic way to check. Please use a View or "
        "PartialRegistry instead. If you are certain that your code is safe, then it is possible to bypass "
        "this static_assert by using ecs::policy::AllowFullRegistryAccess.");
    static_assert(
        entt::type_list_contains_v<PolicyList, policy::AllowReadWriteSameComponent> ||
            AreReadsAndWritesIndependent<LookupT...>(),
        "Per-entity systems are not allowed to modify components that another invocation of the system might "
        "read, because that might introduce a race condition or order dependency. Please add 'const' to all "
        "types that you do not intend to modify. If you are certain that your code is safe, then it is possible to bypass "
        "this static_assert by using ecs::policy::AllowReadWriteSameComponent.");
    // Always return true so we can wrap this in a static_assert.
    return true;
  };

  template <typename... LookupT>
  MOCHI_FORCE_INLINE static auto GetViewFromSystem(
      void (* /*system*/)(typename InvokerUnwrap<ExternalT>::result..., LookupT...),
      entt::registry& reg) {
    // A view looks its pools up by type, so each required type may appear only once.
    using IncludeList =
        entt::type_list_unique_t<IncludeInViewFilter_t<entt::type_list<LookupT...>>>;
    static_assert(
        IncludeList::size,
        "Per-entity systems must lookup at least one argument which depends on the entity. "
        "They cannot all be optional argument. Also, they cannot all be things like CtxGlobal, "
        "View, or PartialRegistry, because those things do not change per entity.");
    using ExcludeList = ExcludeFromViewFilter_t<entt::type_list<LookupT...>>;
    return ViewFromTypeLists<IncludeList, ExcludeList>::Get(reg);
  }

  // Return true if it the system can be invoked on the given entity
  template <typename... ArgsT>
  static bool
  CanInvokeOnEntity(void (*system)(ArgsT...), entt::registry& reg, entt::entity entity) {
    using ViewType = decltype(GetViewFromSystem(system, reg));
    return IsEntityInView<ViewType>::Test(reg, entity);
  }

  template <typename SystemT>
  MOCHI_FORCE_INLINE static auto
  GetViewFromSystemIfContains(SystemT system, entt::registry& reg, entt::entity entity) {
    return ViewOfEntity<decltype(GetViewFromSystem(system, reg))>::Get(reg, entity);
  }

  // Returns nothing if an included pool is empty. The view it returns may still be empty.
  template <typename SystemT>
  MOCHI_FORCE_INLINE static auto GetViewFromSystemIfNotEmpty(SystemT system, entt::registry& reg) {
    return NonEmptyView<decltype(GetViewFromSystem(system, reg))>::Get(reg);
  }

  // Invokes the system as a single-entity system using a view
  template <typename ViewT, typename... LookupT>
  MOCHI_FORCE_INLINE void InvokeOnEntityInView(
      void (*system)(typename InvokerUnwrap<ExternalT>::result..., LookupT...),
      entt::registry& reg,
      ViewT const& view,
      entt::entity entity) const {
    // This code is used when you invoke a per-entity system for each matching entity in the
    // registry or in a subset. Such invocations should be order-independent and parallelizable.
    static_assert(EnforcePerEntitySystemPolicies(decltype(system){}));

    // Lookup system parameters from the registry
    auto lookupParams = std::tuple<LookupT...>(
        SystemParamFetchSingleWithView<LookupT, ViewT>::Get(reg, view, entity)...);

    // Call the system with both the external parameters passed in during initialization and the
    // lookup parameters from the registry.
    std::apply(system, std::tuple_cat(_externalParams, lookupParams));
  }

  // Invokes the system as a single-entity system.
  // Entity must have all expected types emplaced upon it or this will throw an exception.
  template <typename... LookupT>
  MOCHI_FORCE_INLINE void InvokeOnEntity(
      void (*system)(typename InvokerUnwrap<ExternalT>::result..., LookupT...),
      entt::registry& reg,
      entt::entity entity) const {
    static_assert(EnforcePerEntitySystemPolicies(decltype(system){}));

    // Lookup system parameters from the registry
    auto lookupParams =
        std::tuple<LookupT...>(SystemParamFetchSingleFromRegistry<LookupT>::Get(reg, entity)...);

    // Call the system with both the external parameters passed in during initialization and the
    // lookup parameters from the registry.
    std::apply(system, std::tuple_cat(_externalParams, lookupParams));
  }
};

// Extends Invoker_Impl with helpers for InvokeForEach and friends
template <typename PolicyList, typename... ExternalT>
struct ForEachInvokerImpl : InvokerImpl<PolicyList, ExternalT...> {
  using BaseClass = InvokerImpl<PolicyList, ExternalT...>;
  using BaseClass::InvokerImpl;

  // Invoke for each entities in the view that satisfies the system's requirements
  template <typename SystemT>
  void InvokeForEachEntityInView(SystemT system, entt::registry& reg) const {
    static_assert(BaseClass::EnforcePerEntitySystemPolicies(SystemT{}));
    auto const view = BaseClass::GetViewFromSystemIfNotEmpty(system, reg);
    if (!view) {
      return;
    }
    for (entt::entity e : *view) {
      BaseClass::InvokeOnEntityInView(system, reg, *view, e);
    }
  }

  // Invoke for each entity in the set which satisfies the system's requirements
  template <typename SystemT, typename EntitySetT>
  void InvokeForEachEntityInSet(SystemT system, entt::registry& reg, EntitySetT const& entitySet)
      const {
    static_assert(BaseClass::EnforcePerEntitySystemPolicies(SystemT{}));
    // A view looks up all of the system's pools up front, which only pays off across entities. A
    // single entity stops at the first pool that rules it out.
    if (std::size(entitySet) == 1) {
      entt::entity const e = *std::begin(entitySet);
      if (auto const view = BaseClass::GetViewFromSystemIfContains(system, reg, e)) {
        BaseClass::InvokeOnEntityInView(system, reg, *view, e);
      }
      return;
    }
    auto view = BaseClass::GetViewFromSystem(system, reg);
    for (entt::entity e : entitySet) {
      MOCHI_ASSERT_VERBOSE(reg.valid(e), "Invalid entity in entity set.");
      if (view.contains(e)) {
        BaseClass::InvokeOnEntityInView(system, reg, view, e);
      }
    }
  }
};

/**************************************************************************************************
  Invoking Systems
*/

template <typename... Policies, typename SystemT, typename... ExternalT, bool>
MOCHI_FORCE_INLINE void
InvokeOnEntity(SystemT system, entt::registry& reg, entt::entity e, ExternalT... extParams) {
  auto invoker = InvokerImpl<entt::type_list<Policies...>, ExternalT...>{extParams...};
#if MOCHI_DEBUG || MOCHI_ASSERT_VERBOSE_ENABLED
  // Outside the assert since, in debug builds, the check also warns about unregistered components.
  [[maybe_unused]] bool const canInvoke = invoker.CanInvokeOnEntity(system, reg, e);
  MOCHI_ASSERT_VERBOSE(canInvoke);
#endif // MOCHI_DEBUG || MOCHI_ASSERT_VERBOSE_ENABLED
  invoker.InvokeOnEntity(system, reg, e);
}

template <typename... Policies, typename SystemT, typename... ExternalT, bool>
inline bool
CanInvokeOnEntity(SystemT system, entt::registry& reg, entt::entity e, ExternalT... /*extParams*/) {
  using InvokerT = InvokerImpl<entt::type_list<Policies...>, ExternalT...>;
  return InvokerT::CanInvokeOnEntity(system, reg, e);
}

template <typename... Policies, typename SystemT, typename... ExternalT, bool>
MOCHI_FORCE_INLINE bool
TryInvokeOnEntity(SystemT system, entt::registry& reg, entt::entity e, ExternalT... extParams) {
  using InvokerT = InvokerImpl<entt::type_list<Policies...>, ExternalT...>;
  if (auto const view = InvokerT::GetViewFromSystemIfContains(system, reg, e)) {
    auto invoker = InvokerT{extParams...};
    invoker.InvokeOnEntityInView(system, reg, *view, e);
    return true;
  }
  return false;
}

template <typename... Policies, typename SystemT, typename... ExternalT, bool>
MOCHI_FORCE_INLINE bool TryScheduleInvokeOnEntity(
    TaskSemaphore const& sem,
    std::string_view debugLabel,
    SystemT system,
    entt::registry& reg,
    entt::entity e,
    ExternalT... extParams) {
  using InvokerT = InvokerImpl<entt::type_list<Policies...>, ExternalT...>;
  // The task fetches through the registry: holding a view would make it outgrow std::function's
  // small buffer in some standard libraries, which costs an allocation per task.
  if (InvokerT::CanInvokeOnEntity(system, reg, e)) {
    Schedule(
        sem,
        debugLabel,
        [system, &reg, e, invoker = InvokerT{extParams...}]()
            MOCHI_FORCE_INLINE_LAMBDA { invoker.InvokeOnEntity(system, reg, e); });
    return true;
  }
  return false;
}

template <typename... Policies, typename SystemT, typename... ExternalT, bool>
inline void InvokeForEachGlobal(SystemT system, entt::registry& reg, ExternalT... extParams) {
  auto invoker = ForEachInvokerImpl<entt::type_list<Policies...>, ExternalT...>{extParams...};
  invoker.InvokeForEachEntityInView(system, reg);
}

template <typename... Policies, typename SystemT, typename... ExternalT, bool>
inline void ScheduleInvokeForEachGlobal(
    TaskSemaphore& sem,
    std::string_view debugLabel,
    SystemT system,
    entt::registry& reg,
    ExternalT... extParams) {
  auto invoker = InvokerImpl<entt::type_list<Policies...>, ExternalT...>{extParams...};
  auto const view = invoker.GetViewFromSystemIfNotEmpty(system, reg);
  if (!view) {
    return;
  }

  ScheduleForEach(
      sem,
      debugLabel,
      *view,
      [invoker, system, &reg, view = *view](entt::entity e)
          MOCHI_FORCE_INLINE_LAMBDA { invoker.InvokeOnEntityInView(system, reg, view, e); });
}

template <typename... Policies, typename SystemT, typename... ExternalT, bool>
inline void ParallelInvokeForEachGlobal(
    std::string_view debugLabel,
    SystemT system,
    entt::registry& reg,
    ExternalT... extParams) {
  TaskSemaphore sem;
  ScheduleInvokeForEachGlobal<Policies...>(sem, debugLabel, system, reg, extParams...);
  sem.Wait();
}

// Force inline to avoid cost when entitySet is empty
template <typename... Policies, typename SystemT, typename SubsetT, typename... ExternalT, bool>
MOCHI_FORCE_INLINE void InvokeForEach(
    SystemT system,
    entt::registry& reg,
    SubsetT const& entitySet,
    ExternalT... extParams) {
  if (std::size(entitySet) > 0) {
    auto invoker = ForEachInvokerImpl<entt::type_list<Policies...>, ExternalT...>{extParams...};
    invoker.InvokeForEachEntityInSet(system, reg, entitySet);
  }
}

namespace detail {
template <typename... Policies, typename SystemT, typename SubsetT, typename... ExternalT>
inline void ScheduleInvokeForEachImpl(
    TaskSemaphore& sem,
    std::string_view debugLabel,
    SystemT system,
    entt::registry& reg,
    SubsetT const& entitySet,
    ExternalT... extParams) {
  auto invoker = InvokerImpl<entt::type_list<Policies...>, ExternalT...>{extParams...};
  static_assert(invoker.EnforcePerEntitySystemPolicies(SystemT{})); // no exceptions
#if MOCHI_ASSERT_VERBOSE_ENABLED
  // Paranoid checks for invalid and duplicate entities. Note that entitySet does not have to be a
  // set. It could be any forward iterable container.
  for (entt::entity const e : entitySet) {
    MOCHI_ASSERT_VERBOSE(reg.valid(e), "Invalid entity in entity set.");
  }
  std::vector<entt::entity> sorted(std::begin(entitySet), std::end(entitySet));
  std::sort(sorted.begin(), sorted.end());
  MOCHI_ASSERT_VERBOSE(
      std::unique(sorted.begin(), sorted.end()) == sorted.end(),
      "Repeat entities detected in list!");
#endif // MOCHI_ASSERT_VERBOSE_ENABLED

  // A view looks up all of the system's pools up front, which only pays off across entities.
  if (std::size(entitySet) == 1) {
    entt::entity const e = *std::begin(entitySet);
    // The task fetches through the registry, as in TryScheduleInvokeOnEntity.
    if (invoker.CanInvokeOnEntity(system, reg, e)) {
      Schedule(sem, debugLabel, [invoker, system, &reg, e]() MOCHI_FORCE_INLINE_LAMBDA {
        invoker.InvokeOnEntity(system, reg, e);
      });
    }
    return;
  }

  using ViewType = decltype(invoker.GetViewFromSystem(system, reg));
  auto const view = NonEmptyView<ViewType, /*kIterable=*/false>::Get(reg);
  if (!view) {
    return;
  }

  ScheduleForEachIf(
      sem,
      debugLabel,
      entitySet,
      [&](entt::entity e) MOCHI_FORCE_INLINE_LAMBDA { return view->contains(e); },
      [invoker, system, &reg, view = *view](entt::entity e)
          MOCHI_FORCE_INLINE_LAMBDA { invoker.InvokeOnEntityInView(system, reg, view, e); });
}
} // namespace detail

// Force inline to avoid cost when entitySet is empty
template <typename... Policies, typename SystemT, typename SubsetT, typename... ExternalT, bool>
MOCHI_FORCE_INLINE void ScheduleInvokeForEach(
    TaskSemaphore& sem,
    std::string_view debugLabel,
    SystemT system,
    entt::registry& reg,
    SubsetT const& entitySet,
    ExternalT... extParams) {
  if (std::size(entitySet) > 0) {
    detail::ScheduleInvokeForEachImpl<Policies...>(
        sem, debugLabel, system, reg, entitySet, extParams...);
  }
}

// Force inline to avoid cost when entitySet is empty
template <typename... Policies, typename SystemT, typename SubsetT, typename... ExternalT, bool>
MOCHI_FORCE_INLINE void ParallelInvokeForEach(
    std::string_view debugLabel,
    SystemT system,
    entt::registry& reg,
    SubsetT const& entitySet,
    ExternalT... extParams) {
  if (std::size(entitySet) > 0) {
    TaskSemaphore sem;
    ScheduleInvokeForEach<Policies...>(sem, debugLabel, system, reg, entitySet, extParams...);
    sem.Wait();
  }
}

} // namespace mochi::ecs

// Reflection entt::entity like its underlying integer type
#if MOCHI_USE_REFLECTION
template <>
struct SReflectTypeTraits<entt::entity> {
  static constexpr SReflect::CoreType coreType = SReflectTypeTraits<entt::id_type>::coreType;

  static SReflect::TypeInfo const& GetTypeInfo() {
    static auto const* const typeInfo = []() {
      auto* ti = SReflect::MakePrimitiveInfo(coreType, "entt::entity");
      SReflect::InitTypeInfoFunctionPointers<entt::entity>(ti);
      return ti;
    }();
    return *typeInfo;
  }
};
#endif // MOCHI_USE_REFLECTION
