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

#include "pybind_helpers.h"

#include <mochi_core/utils/dynamic_array.h>
#include <mochi_core/utils/span.h>
#include <mochi_core/utils/string_utils.h>

#include <cstdint>

namespace mochi {

template <typename T>
constexpr bool IsArithmeticNdArray() {
  if constexpr (kIsNdArray<T>) {
    using E = typename T::element_type;
    return std::is_arithmetic_v<E>;
  }
  return false;
}

// The array type that a Span<T> views without a copy. The caster of Span<T> imports a Python
// array (numpy, DLPack or buffer protocol) as this type.
//
// For an arithmetic T, the array has one dimension. Element i of the array is element i of the
// Span.
//
// The scalar type keeps the constness of T. A const Span accepts a read-only array. An output Span
// accepts only a writable array, because the function writes into it.
//
// NonConstT is T without const. The specialization below matches on NonConstT, so that it serves
// Span<T> and Span<T const>.
template <typename T, typename NonConstT = std::remove_const_t<T>>
struct SpanArray {
  using type = nanobind::ndarray<T, nanobind::ndim<1>, nanobind::c_contig>;
};

// For an NdArray<E, D0, DIMS...>, the array has the shape (N, D0, DIMS...) and the scalar type E.
// Row i of the array is element i of the Span:
//
//   array (N, 3) of real     Span<Real3> of size N
//   [[x0, y0, z0],      ->   [Real3(x0, y0, z0),
//    [x1, y1, z1], ...]       Real3(x1, y1, z1), ...]
//
// The Span reads each row as an NdArray. Thus an NdArray must contain only its elements, with no
// padding. The static_assert checks this.
template <typename T, typename E, size_t D0, size_t... DIMS>
struct SpanArray<T, NdArray<E, D0, DIMS...>> {
  static_assert(
      sizeof(NdArray<E, D0, DIMS...>) == sizeof(E) * NdArray<E, D0, DIMS...>::flattened_size,
      "A Span can view an array as NdArrays only if an NdArray has no padding");
  using Scalar = std::conditional_t<std::is_const_v<T>, E const, E>;
  using type = nanobind::ndarray<Scalar, nanobind::shape<-1, D0, DIMS...>, nanobind::c_contig>;
};

// A wrapper for the Span class, which Python can iterate without necessarily copying the data
template <typename T>
class PySpan {
 public:
  using NonConstT = std::remove_const_t<T>;

  PySpan() = default;
  PySpan(mochi::Span<T> span) : _span(span) {}

  // Iterator support for Python
  T* begin() const {
    return _span.data();
  }
  T* end() const {
    return _span.end();
  }

  // Size and indexing
  size_t size() const {
    return _span.size();
  }
  T& operator[](size_t index) const {
    if (index >= _span.size()) {
      throw nanobind::index_error();
    }
    return _span[index];
  }

 private:
  mochi::Span<T> _span;
};

template <typename T>
struct SpanBufferProtocol {
  using SpanT = PySpan<T>;
  using NonConstT = std::remove_const_t<T>;

  static int GetBuffer(PyObject* exporter, Py_buffer* view, int flags) noexcept {
    auto* self = nanobind::inst_ptr<SpanT>(nanobind::handle(exporter));
    if constexpr (IsArithmeticNdArray<T>()) {
      using E = typename NonConstT::element_type;
      using Scalar = std::remove_const_t<E>;
      constexpr int kNumDims = NonConstT::num_dims;
      std::array<Py_ssize_t, 1 + kNumDims> shape{};
      shape[0] = static_cast<Py_ssize_t>(self->size());
      for (int i = 0; i < kNumDims; ++i) {
        shape[1 + i] = static_cast<Py_ssize_t>(NonConstT::dims[i]);
      }
      return FillPythonBuffer(
          exporter,
          view,
          flags,
          const_cast<Scalar*>(reinterpret_cast<Scalar const*>(self->begin())),
          sizeof(Scalar),
          PythonBufferFormat<Scalar>(),
          std::is_const_v<T>,
          shape.data(),
          shape.size());
    } else {
      std::array<Py_ssize_t, 1> shape{static_cast<Py_ssize_t>(self->size())};
      return FillPythonBuffer(
          exporter,
          view,
          flags,
          const_cast<NonConstT*>(self->begin()),
          sizeof(NonConstT),
          PythonBufferFormat<NonConstT>(),
          std::is_const_v<T>,
          shape.data(),
          shape.size());
    }
  }

  inline static PyType_Slot kSlots[] = {
      {Py_bf_getbuffer, reinterpret_cast<void*>(GetBuffer)},
      {Py_bf_releasebuffer, reinterpret_cast<void*>(ReleasePythonBuffer)},
      {0, nullptr},
  };
};

} // namespace mochi

namespace nanobind::detail {

// Cast Python object to Span<T>.
template <class T>
struct type_caster<mochi::Span<T>> {
 public:
  using NonConstT = std::remove_const_t<T>;
  NB_TYPE_CASTER(mochi::Span<T>, const_name("Span[") + make_caster<T>::Name + const_name("]"))

  // Conversion from Python to C++. Must be noexcept -- never throw; return false to reject.
  bool from_python(handle src, uint8_t, cleanup_list*) noexcept {
    return mochi::TranslatePythonCasterExceptions(
        [&] { return FromPython(src); }, "Unexpected error converting a Python iterable to Span");
  }

  bool FromPython(handle src) {
    // Direct recognition of a mochi::DynamicArray<NonConstT> instance (zero-copy, all T).
    // convert=false so we only match actual DynamicArray instances, never an implicitly-created
    // temporary.
    {
      mochi::DynamicArray<NonConstT>* dynamicArray = nullptr;
      if (try_cast<mochi::DynamicArray<NonConstT>*>(src, dynamicArray, false) && dynamicArray) {
        value = mochi::Span<T>(dynamicArray->data(), dynamicArray->size());
        _source = borrow<object>(src); // Keep the Python object alive
        return true;
      }
    }

    // A tensor that requires grad would convert without its gradient, or take writes that
    // autograd does not track.
    bool const isTensor = mochi::IsTorchTensor(src);
    if (isTensor && mochi::TensorRequiresGrad(src)) {
      return false;
    }
    // The memory of a lazily negated or conjugated tensor holds other values, and its rows are
    // also lazy views. An output Span rejects such a tensor. A const Span reads the resolved copy
    // of the tensor, with a view if possible.
    if (isTensor && mochi::IsLazyTensorView(src)) {
      if constexpr (std::is_const_v<T>) {
        return FromPython(src.attr("resolve_conj")().attr("resolve_neg")());
      } else {
        return false;
      }
    }

    if constexpr (std::is_arithmetic_v<NonConstT> || mochi::IsArithmeticNdArray<T>()) {
      // bytes -> Span<char const>.
      if constexpr (std::is_same_v<NonConstT, char>) {
        if (PyBytes_Check(src.ptr())) {
          char* buffer = nullptr;
          Py_ssize_t size = 0;
          if (PyBytes_AsStringAndSize(src.ptr(), &buffer, &size) == 0) {
            value = mochi::Span<T>(buffer, static_cast<size_t>(size));
            _source = borrow<object>(src);
            return true;
          }
          PyErr_Clear();
        }
        if (PyByteArray_Check(src.ptr())) {
          value = mochi::Span<T>(
              PyByteArray_AsString(src.ptr()), static_cast<size_t>(PyByteArray_Size(src.ptr())));
          _source = borrow<object>(src);
          return true;
        }
      }
      // A view without a copy: a C-contiguous CPU array with the correct dtype and shape (see
      // mochi::SpanArray). The scalar type keeps the constness of T. Thus a const Span imports a
      // read-only view, and an output Span requires a writable array. convert=false makes sure
      // that nanobind does not make a copy.
      // The Span reads the memory through a T pointer, so the memory must have the alignment of T.
      // A numpy array can start at any byte offset of its buffer.
      using NdArr = typename mochi::SpanArray<T>::type;
      NdArr arr;
      if (try_cast<NdArr>(src, arr, false) && arr.device_type() == nanobind::device::cpu::value &&
          reinterpret_cast<std::uintptr_t>(arr.data()) % alignof(T) == 0) {
        if constexpr (!std::is_const_v<T>) {
          // The function writes into the tensor, and autograd does not see this write. A new
          // version makes autograd stop a backward pass that saved the old values. The caster
          // runs before the call. Thus a call that fails also gives a new version. This is
          // safe: autograd then stops the backward pass, but it never uses wrong values. A
          // forward-mode tangent of the tensor does not change.
          if (isTensor) {
            nanobind::module_::import_("torch.autograd.graph").attr("increment_version")(src);
          }
        }
        value = mochi::Span<T>(reinterpret_cast<T*>(arr.data()), arr.shape(0));
        _array = nanobind::ndarray<>(arr);
        return true;
      }
    }

    // A non-const Span can be used as an output parameter, but we must guard against outputting
    // data to a temporary variable. Conversion to a non-const Span is only allowed if we can get
    // direct access to the destination memory (handled above), so reject here.
    if constexpr (!std::is_const_v<T>) {
      return false;
    } else {
      // Copy a Python iterable into a temporary mochi::DynamicArray held by this caster.
      Py_ssize_t len = PyObject_Length(src.ptr());
      if (len < 0) {
        PyErr_Clear();
        return false;
      }
      _storage.resize(static_cast<size_t>(len));
      PyObject* iter = PyObject_GetIter(src.ptr());
      if (!iter) {
        PyErr_Clear();
        return false;
      }
      size_t i = 0;
      bool ok = true;
      PyObject* item = nullptr;
      while ((item = PyIter_Next(iter)) != nullptr) {
        NonConstT converted{};
        // An element that requires grad would convert without its gradient.
        if (mochi::RequiresGrad(handle(item)) || !try_cast<NonConstT>(handle(item), converted)) {
          Py_DECREF(item);
          ok = false;
          break;
        }
        if (i < _storage.size()) {
          _storage[i] = converted;
        }
        ++i;
        Py_DECREF(item);
      }
      Py_DECREF(iter);
      if (PyErr_Occurred()) {
        PyErr_Clear();
        ok = false;
      }
      if (!ok) {
        return false;
      }
      value = mochi::Span<T>(_storage.data(), _storage.size());
      return true;
    }
  }

  // Zero-copy conversion from C++ to Python: wrap in a PySpan (which exposes iteration/__array__).
  static handle from_cpp(mochi::Span<T> src, rv_policy policy, cleanup_list* cleanup) noexcept {
    handle result = make_caster<mochi::PySpan<T>>::from_cpp(mochi::PySpan<T>(src), policy, cleanup);

    // The temporary PySpan is moved, which drops reference_internal's tie to the span's owner,
    // e.g. the struct whose field it is.
    if (result.is_valid() && policy == rv_policy::reference_internal && cleanup &&
        cleanup->self()) {
      keep_alive(result.ptr(), cleanup->self());
    }
    return result;
  }

 private:
  mochi::DynamicArray<NonConstT> _storage; // Keeps copied iterable data alive during the call
  object _source; // Keeps the source Python object (DynamicArray, bytes, bytearray) alive
  // Keeps an imported array alive, with its DLPack or buffer lease. The lease, not the source
  // object, owns the memory of a DLPack capsule.
  nanobind::ndarray<> _array;
};

} // namespace nanobind::detail

namespace mochi {

// With kElementsAreViews, the elements are views (e.g. SensorGraphNodeView), and nothing would keep
// the memory they point into alive: Python can't put elements into the span, and each view it reads
// keeps the span alive, so there's no tolist or copy.
template <typename T, bool kElementsAreViews = false>
auto DefSpan(nanobind::module_& m, char const* pyName) {
  namespace nb = nanobind;
  using NonConstT = std::remove_const_t<T>;
  auto c = [&]() {
    if constexpr (std::is_arithmetic_v<NonConstT> || IsArithmeticNdArray<T>()) {
      return nb::class_<PySpan<T>>(m, pyName, nb::type_slots(SpanBufferProtocol<T>::kSlots));
    } else {
      return nb::class_<PySpan<T>>(m, pyName);
    }
  }();
  nb::handle scope = c; // Non-owning handle to the class (owned by the module) for make_iterator.
  c.def(nb::init<>());
  c.def(
      "__init__",
      [](PySpan<T>* self, DynamicArray<NonConstT>& arr) {
        new (self) PySpan<T>(Span<T>(arr.data(), arr.size()));
      },
      nb::keep_alive<1, 2>(),
      nb::arg("array").noconvert());
  c.def("__len__", &PySpan<T>::size);
  // For pointer types, return the pointee by reference (a span never owns it).
  // For arithmetic types, return by value (Python ints/floats are immutable anyway).
  // For const spans, also return by copy to prevent mutation through a const view. A copy of a view
  // still points into the memory the view borrows, so it keeps the span alive.
  // For all other types, return by reference so that span[i].field = value modifies the
  // actual element — matching standard Python list semantics.
  if constexpr (std::is_pointer_v<NonConstT>) {
    c.def("__getitem__", &PySpan<T>::operator[], nb::rv_policy::reference);
  } else if constexpr (std::is_arithmetic_v<NonConstT> || std::is_const_v<T>) {
    if constexpr (kElementsAreViews) {
      c.def("__getitem__", &PySpan<T>::operator[], nb::call_policy<KeepSelfAliveIfBound>());
    } else {
      c.def("__getitem__", &PySpan<T>::operator[]);
    }
  } else {
    c.def("__getitem__", &PySpan<T>::operator[], nb::rv_policy::reference_internal);
  }
  if constexpr (!kElementsAreViews) {
    c.def("__setitem__", [](PySpan<T>& self, size_t index, T const& value) {
      if constexpr (std::is_const_v<T>) {
        throw nb::type_error("Cannot modify a const Span");
      } else {
        self[index] = value;
      }
    });
  }
  if constexpr (std::is_pointer_v<NonConstT>) {
    c.def(
        "__iter__",
        [scope](PySpan<T>& s) {
          return nb::make_iterator<nb::rv_policy::reference>(scope, "Iterator", s.begin(), s.end());
        },
        nb::keep_alive<0, 1>());
  } else if constexpr (std::is_arithmetic_v<NonConstT> || std::is_const_v<T>) {
    c.def(
        "__iter__",
        [scope](PySpan<T>& s) {
          if constexpr (kElementsAreViews) {
            return nb::make_iterator<nb::rv_policy::copy>(
                scope, "Iterator", s.begin(), s.end(), nb::call_policy<KeepSelfAliveIfBound>());
          } else {
            return nb::make_iterator<nb::rv_policy::copy>(scope, "Iterator", s.begin(), s.end());
          }
        },
        nb::keep_alive<0, 1>());
  } else {
    c.def(
        "__iter__",
        [scope](PySpan<T>& s) {
          return nb::make_iterator<nb::rv_policy::reference_internal>(
              scope, "Iterator", s.begin(), s.end());
        },
        nb::keep_alive<0, 1>());
  }
  if constexpr (!kElementsAreViews) {
    c.def(
        "tolist",
        [](PySpan<T> const& s) { return std::vector<NonConstT>(s.begin(), s.end()); },
        std::is_pointer_v<NonConstT> ? nb::rv_policy::reference : nb::rv_policy::automatic);

    // copy.copy / copy.deepcopy. A Span is a non-owning view. Copy it to a DynamicArray instead.
    c.def("__copy__", [](PySpan<T> const& self) {
      return DynamicArray<NonConstT>(self.begin(), self.end());
    });
    c.def(
        "__deepcopy__",
        [](PySpan<T> const& self, nb::dict) {
          return DynamicArray<NonConstT>(self.begin(), self.end());
        },
        nb::arg("memo"));
  }

  if constexpr (std::is_arithmetic_v<T>) {
    c.def(
        "__array__",
        [](PySpan<T>& s, nb::object /*dtype*/, nb::object /*copy*/) -> nb::object {
          nb::object owner = nb::find(s);
          nb::ndarray<nb::numpy, T, nb::ndim<1>> arr(s.begin(), {s.size()}, owner);
          return nb::cast(std::move(arr));
        },
        nb::arg("dtype") = nb::none(),
        nb::arg("copy") = nb::none());
  }

  if constexpr (IsArithmeticNdArray<T>()) {
    c.def(
        "__array__",
        [](PySpan<T>& s, nb::object /*dtype*/, nb::object /*copy*/) -> nb::object {
          using E = typename T::element_type;
          using NonConstE = std::remove_const_t<E>;
          using EScalar = std::conditional_t<std::is_const_v<T>, NonConstE const, NonConstE>;
          int constexpr kNumDims = T::num_dims;
          std::array<size_t, 1 + kNumDims> shape{};
          shape[0] = s.size();
          for (int i = 0; i < kNumDims; ++i) {
            shape[1 + i] = static_cast<size_t>(T::dims[i]);
          }
          nb::object owner = nb::find(s);
          auto* dataPtr = reinterpret_cast<EScalar*>(s.begin());
          nb::ndarray<nb::numpy, EScalar> arr(dataPtr, 1 + kNumDims, shape.data(), owner);
          return nb::cast(std::move(arr));
        },
        nb::arg("dtype") = nb::none(),
        nb::arg("copy") = nb::none());
  }

  return c;
}

} // namespace mochi
