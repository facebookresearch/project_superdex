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

#include "dr/apply.h"

#include <superdex_lab/controllers/lab_joint_pd.h>

#include <mochi_core/utils/log.h>
#include <mochi_core/utils/reflection.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

/* The building blocks of the built-in field families (fields.cpp), for families in other sources:
 * reflected real fields, the field applier base and reflected controller params. */
namespace superdex::lab::dr {

/* A field of reflected struct T holding one real, by its reflected name; null for any other. */
template <typename T>
SReflect::FieldTypeInfo const* RealField(std::string_view name) {
  constexpr SReflect::CoreType kReal =
      std::is_same_v<real, float> ? SReflect::CoreType::CT_float : SReflect::CoreType::CT_double;
  SReflect::FieldTypeInfo const* const field = SReflect::GetTypeInfo<T>().FindField(name);
  return field != nullptr && field->_innerTypeInfo != nullptr &&
          field->_innerTypeInfo->_coreType == kReal
      ? field
      : nullptr;
}

/* The array type of a field of reflected struct T holding an array of reals, by its reflected name;
   null for any other. */
template <typename T>
SReflect::ArrayTypeInfo const* RealArrayField(std::string_view name) {
  constexpr SReflect::CoreType kReal =
      std::is_same_v<real, float> ? SReflect::CoreType::CT_float : SReflect::CoreType::CT_double;
  SReflect::FieldTypeInfo const* const field = SReflect::GetTypeInfo<T>().FindField(name);
  if (field == nullptr || field->_innerTypeInfo == nullptr ||
      field->_innerTypeInfo->_coreType != SReflect::CoreType::CT_array) {
    return nullptr;
  }
  auto const* const array = static_cast<SReflect::ArrayTypeInfo const*>(field->_innerTypeInfo);
  return array->_innerTypeInfo != nullptr && array->_innerTypeInfo->_coreType == kReal ? array
                                                                                       : nullptr;
}

/* The names of T's real fields (and arrays of reals, with `arrays`), comma separated. */
template <typename T>
std::string RealFieldNames(bool arrays = false) {
  std::string names;
  for (SReflect::FieldTypeInfo const* const field : SReflect::GetTypeInfo<T>()._fields) {
    if (RealField<T>(field->_name) != nullptr ||
        (arrays && RealArrayField<T>(field->_name) != nullptr)) {
      names += (names.empty() ? "" : ", ") + std::string{field->_name};
    }
  }
  return names;
}

inline real& RealAt(SReflect::FieldTypeInfo const& field, void* object) {
  return *reinterpret_cast<real*>(field.GetFieldPtr(object));
}

inline real RealAt(SReflect::FieldTypeInfo const& field, void const* object) {
  return *reinterpret_cast<real const*>(field.GetFieldPtr(object));
}

/* A field entry's applier: `targets` targets of `components` components each, every value written
   from its nominal value as the entry's operation says. Components the entry's axes leave out keep
   their nominal values. */
class FieldApplier : public Applier {
 public:
  void Apply(Span<real const> value, Error& error) final {
    CheckDraw(value, error);
    MOCHI_ERROR_RETURN(error);
    FieldValue(_entry, _components, _nominal, value, {_values.data(), _values.size()}, error);
    MOCHI_ERROR_RETURN(error);
    Write({_values.data(), _values.size()}, error);
  }

  void Restore(Error& error) override {
    Write({_nominal.data(), _nominal.size()}, error);
  }

 protected:
  /* `nominal`: each target's components, target-major. */
  FieldApplier(Entry const& entry, int32_t components, DynamicArray<real> nominal)
      : _entry{entry}, _components{components}, _nominal{std::move(nominal)}, _values{_nominal} {}

  /* Writes every target's components. */
  virtual void Write(Span<real const> values, Error& error) = 0;

  /* Fails for a draw the field does not take. */
  virtual void CheckDraw(Span<real const> /*value*/, Error& /*error*/) {}

  [[nodiscard]] real Nominal(std::size_t i) const {
    return _nominal[i];
  }

  [[nodiscard]] Operation GetOperation() const {
    return _entry.operation;
  }

  /* Declares field `name` of `object` (`index`: a joint or an axis, or -1 for the whole field) as
     written. */
  void Declare(void const* object, std::string_view name, int32_t index = -1) {
    _writes.push_back({.object = object, .name = name, .index = index});
  }

 private:
  Entry const _entry;
  int32_t const _components;
  DynamicArray<real> const _nominal;
  DynamicArray<real> _values;
};

/* Checks a field entry's target kind and draw width against its `targets` targets of `components`
   components (see BuiltinFields). */
inline void CheckFieldTarget(
    Entry const& entry,
    Target const& target,
    std::initializer_list<Target::Kind> kinds,
    std::size_t targets,
    int32_t components,
    Error& error) {
  MOCHI_ERROR_IF(
      std::ranges::find(kinds, target.kind) == kinds.end(),
      error,
      "DR: the field does not apply to this kind of target");
  for (int32_t const axis : entry.axes) {
    MOCHI_ERROR_IF(
        axis < 0 || axis >= components || std::ranges::count(entry.axes, axis) > 1,
        error,
        "DR: an axis is not one of the field's components, or repeats");
  }
  MOCHI_ERROR_RETURN(error);
  auto const drawn = static_cast<std::size_t>(entry.axes.empty() ? components : entry.axes.size());
  auto const width = static_cast<std::size_t>(entry.distribution.Width());
  MOCHI_ERROR_IF(
      width != 1 && width != drawn && width != targets * drawn,
      error,
      "DR: the draw width is neither 1, the field's components drawn, nor that per target");
}

/* A controller's reflected params type. */
template <typename Controller>
struct ParamsOf {
  using type = typename Controller::Params;
};
template <>
struct ParamsOf<LabJointPd> {
  using type = LabJointPdParams;
};

/* `controller.params.<field>`: a field of a controller's reflected params (a real, or one per
   component of an array), written through its SetParams. */
template <typename Controller>
class ControllerParamsField final : public FieldApplier {
 public:
  using Params = typename ParamsOf<Controller>::type;

  ControllerParamsField(
      Entry const& entry,
      Controller& controller,
      SReflect::FieldTypeInfo const& field,
      SReflect::ArrayTypeInfo const* array,
      DynamicArray<real> nominal)
      : FieldApplier{entry, static_cast<int32_t>(nominal.size()), nominal},
        _controller{controller},
        _field{field},
        _array{array},
        _name{"controller.params." + std::string{field._name}} {
    Declare(&controller, _name);
  }

  /* The field's values in `params`. */
  static DynamicArray<real> Read(
      Params const& params,
      SReflect::FieldTypeInfo const& field,
      SReflect::ArrayTypeInfo const* array) {
    if (array == nullptr) {
      return {RealAt(field, &params)};
    }
    void const* const values = field.GetFieldPtr(&params);
    DynamicArray<real> out;
    for (std::size_t i = 0; i < array->GetNumElements(values); ++i) {
      out.push_back(*static_cast<real const*>(array->GetElement(values, i)));
    }
    return out;
  }

 private:
  void Write(Span<real const> values, Error& error) override {
    Params params = _controller.GetParams();
    if (_array == nullptr) {
      RealAt(_field, &params) = values[0];
    } else {
      void* const out = _field.GetFieldPtr(&params);
      for (std::size_t i = 0; i < values.size(); ++i) {
        *static_cast<real*>(_array->GetElement(out, i)) = values[i];
      }
    }
    _controller.SetParams(params, error);
  }

  void CheckDraw(Span<real const> value, Error& error) override {
    MOCHI_ERROR_IF(
        GetOperation() == Operation::Scale &&
            !std::all_of(
                value.begin(), value.end(), [](real s) { return s > 0 && std::isfinite(s); }),
        error,
        "DR: a controller.params scale is not positive and finite");
  }

  Controller& _controller;
  SReflect::FieldTypeInfo const& _field;
  SReflect::ArrayTypeInfo const* const _array;
  std::string const _name;
};

template <typename Controller>
std::unique_ptr<Applier> MakeControllerParams(
    Entry const& entry,
    std::string_view field,
    Target const& target,
    Error& error) {
  using Params = typename ParamsOf<Controller>::type;
  SReflect::FieldTypeInfo const* const scalar = RealField<Params>(field);
  SReflect::ArrayTypeInfo const* const array = RealArrayField<Params>(field);
  if (scalar == nullptr && array == nullptr) {
    MOCHI_LOG_WARNING(
        "DR: %s: %s has no number field '%.*s'; its fields: %s",
        entry.key.c_str(),
        std::string{Controller::TypeName()}.c_str(),
        static_cast<int>(field.size()),
        field.data(),
        RealFieldNames<Params>(true).c_str());
    MOCHI_ERROR_SET(error, "DR: the controller's params have no such number field");
    return nullptr;
  }
  auto& controller = static_cast<Controller&>(*target.controller);
  SReflect::FieldTypeInfo const& info = *SReflect::GetTypeInfo<Params>().FindField(field);
  DynamicArray<real> nominal =
      ControllerParamsField<Controller>::Read(controller.GetParams(), info, array);
  MOCHI_ERROR_IF(nominal.empty(), error, "DR: a controller's params field has no values");
  MOCHI_ERROR_RETURN(error, nullptr);
  CheckFieldTarget(
      entry, target, {Target::Kind::Controller}, 1, static_cast<int32_t>(nominal.size()), error);
  MOCHI_ERROR_RETURN(error, nullptr);
  return std::make_unique<ControllerParamsField<Controller>>(
      entry, controller, info, array, std::move(nominal));
}

} // namespace superdex::lab::dr
