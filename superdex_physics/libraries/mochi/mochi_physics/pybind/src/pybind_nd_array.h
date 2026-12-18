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

#include <initializer_list>
#include <type_traits>

namespace mochi {

// An array of N elements that is not a sequence but has __array__, such as a torch tensor.
template <int N>
struct NonSequenceArray {
  nanobind::handle array;
};

// A tuple or list of two elements, such as a (rotation, translation) pair of torch tensors.
struct PairShape {
  nanobind::handle pair;
};

} // namespace mochi

namespace nanobind::detail {

// Sequences, numpy arrays included, keep their own conversion. Arrays of another length, such as
// one-element tensors, keep their meaning as numbers. Python numbers, common operator operands, are
// rejected before the slower attribute lookup.
template <int N>
struct type_caster<mochi::NonSequenceArray<N>> {
  NB_TYPE_CASTER(mochi::NonSequenceArray<N>, const_name("ArrayLike"))

  bool from_python(handle src, uint8_t /*flags*/, cleanup_list* /*cleanup*/) noexcept {
    if (PyFloat_Check(src.ptr()) || PyLong_Check(src.ptr()) || PySequence_Check(src.ptr()) ||
        !hasattr(src, "__array__")) {
      return false;
    }
    Py_ssize_t const size = PyObject_Length(src.ptr());
    if (size < 0) {
      PyErr_Clear();
    }
    value.array = src;
    return size == N;
  }

  static handle from_cpp(mochi::NonSequenceArray<N> const&, rv_policy, cleanup_list*) noexcept {
    return {};
  }
};

// Only checks the shape, so that an implicit conversion converts the elements once, in the
// constructor.
template <>
struct type_caster<mochi::PairShape> {
  NB_TYPE_CASTER(mochi::PairShape, const_name("tuple"))

  bool from_python(handle src, uint8_t /*flags*/, cleanup_list* /*cleanup*/) noexcept {
    value.pair = src;
    return (PyTuple_Check(src.ptr()) || PyList_Check(src.ptr())) && PySequence_Size(src.ptr()) == 2;
  }

  static handle from_cpp(mochi::PairShape const&, rv_policy, cleanup_list*) noexcept {
    return {};
  }
};

} // namespace nanobind::detail

namespace mochi {

// Converts an element of a sequence, rejecting tensors that require grad.

// Defines the constructor and implicit conversion of c, a class of N reals, from a
// NonSequenceArray<N>. numpy converts the array, which then converts as a sequence. torch refuses
// tensors that require grad and lazy negated or conjugated views, which raise TypeError. Binary
// operators return NotImplemented for these arrays, as they did before. Call it after every
// operator of c.
template <int N, class Class>
void DefArrayConversion(Class& c) {
  namespace nb = nanobind;
  using T = typename Class::Type;
  c.def("__init__", [](T* self, NonSequenceArray<N> src) {
    // This also checks tensor rows nested inside a Python iterable.
    CheckTensorValue(src.array);
    nb::object array;
    try {
      // A lookup in sys.modules is cheaper than importing numpy at every call.
      PyObject* numpy = PyImport_GetModule(nb::str("numpy").ptr());
      if (!numpy && PyErr_Occurred()) {
        throw nb::python_error();
      }
      nb::object module = numpy ? nb::steal(numpy) : nb::module_::import_("numpy");
      array = module.attr("asarray")(src.array);
    } catch (nb::python_error& e) {
      nb::raise_from(e, PyExc_TypeError, "The array does not convert to a numpy array.");
    }
    // Torch detaches again during NumPy export. Dispatch can replace just that
    // tensor, leaving the array with an offset into a fake storage.
    if (GetTorchTensorKind(array.attr("base")) == TorchTensorKind::Subclass) {
      throw nb::type_error("The NumPy view must not be backed by a tensor subclass.");
    }
    new (self) T(nb::cast<T>(nb::type<T>()(array)));
  });
  nb::implicitly_convertible<NonSequenceArray<N>, T>();
  for (char const* name :
       {"__add__",
        "__sub__",
        "__mul__",
        "__truediv__",
        "__iadd__",
        "__isub__",
        "__imul__",
        "__itruediv__",
        "__eq__",
        "__ne__"}) {
    if (nb::hasattr(c, name)) {
      c.def(
          name,
          [](T const& /*self*/, NonSequenceArray<N> /*other*/) { return nb::not_implemented(); },
          nb::is_operator());
    }
  }
}

// Clang/GCC gets worried about operators like +=, -=, *=, /=. They work correctly even if the left
// and right sides are the same object
MOCHI_WARNING_PUSH()
MOCHI_WARNING_IGNORE_CLANG(clang diagnostic ignored "-Wself-assign-overloaded")

template <class T, int N>
inline auto DefNdArray(nanobind::module_& m, char const* pyName, char const* doc) {
  namespace nb = nanobind;
  using NdArrayT = NdArray<T, N>;
  auto c = nb::class_<NdArrayT>(m, pyName, doc);
  c.def(nb::init<>());
  c.def("__init__", [pyName](NdArrayT* self, nb::sequence seq) {
    // A tensor subclass can implement __getitem__ and lose grad on its elements.
    CheckTensorValue(seq);
    if (nb::len(seq) != N) {
      throw std::runtime_error(Format("%s requires exactly %d elements", pyName, N));
    }
    new (self) NdArrayT;
    for (int i = 0; i < N; ++i) {
      (*self)[i] = CastElement<T>(seq[i]);
    }
  });
  c.def(
      "__array__",
      [](NdArrayT const& self, nb::object dtype, nb::object /*copy*/) -> nb::object {
        nb::object result = MakeOwningNumpy1D<T>(self.data(), self.size());
        if (!dtype.is_none()) {
          result = result.attr("astype")(dtype);
        }
        return result;
      },
      nb::arg("dtype") = nb::none(),
      nb::arg("copy") = nb::none());
  c.def("__getitem__", [](NdArrayT const& self, size_t index) -> T {
    if (index >= N) {
      throw nb::index_error();
    }
    return self[index];
  });
  c.def("__setitem__", [](NdArrayT& self, size_t index, T value) {
    if (index >= N) {
      throw nb::index_error();
    }
    self[index] = value;
  });
  c.def("__len__", [](NdArrayT const& /*self*/) { return size_t(N); });
  c.def("__reduce__", [](NdArrayT const& self) {
    nb::list values;
    for (auto const& v : self) {
      values.append(v);
    }
    return nb::make_tuple(nb::type<NdArrayT>(), nb::make_tuple(values));
  });
  c.def("__repr__", [](NdArrayT const& self) { return ToPyReplString(self); });
  c.def("__str__", [](NdArrayT const& self) { return ToPyString(self); });
  c.def("tolist", [](NdArrayT const& self) { return std::vector<real>(self.begin(), self.end()); });
  // clang-tidy misreads the nb::self operator-registration idiom (e.g. `nb::self / nb::self`)
  // as a redundant self-operation; nb::self is a binding marker, not a value. These register
  // __sub__/__truediv__/__eq__/__ne__ etc., so suppress the false positive over the block.
  // NOLINTBEGIN(misc-redundant-expression)
  c.def(nb::self + nb::self);
  c.def(nb::self - nb::self);
  c.def(nb::self * nb::self);
  c.def(nb::self / nb::self);
  c.def(nb::self + T());
  c.def(nb::self - T());
  c.def(nb::self * T());
  c.def(nb::self / T());
  c.def(T() + nb::self);
  c.def(T() - nb::self);
  c.def(T() * nb::self);
  c.def(T() / nb::self);
  c.def(nb::self += nb::self);
  c.def(nb::self -= nb::self);
  c.def(nb::self *= nb::self);
  c.def(nb::self /= nb::self);
  c.def(nb::self += T());
  c.def(nb::self -= T());
  c.def(nb::self *= T());
  c.def(nb::self /= T());
  c.def(-nb::self);
  c.def(nb::self == nb::self);
  c.def(nb::self != nb::self);
  // NOLINTEND(misc-redundant-expression)

  // copy.copy / copy.deepcopy. NdArray stores its elements inline so the
  // C++ copy constructor produces an independent copy — correct for both
  // shallow and deep semantics.
  c.def("__copy__", [](NdArrayT const& self) { return NdArrayT(self); });
  c.def(
      "__deepcopy__",
      [](NdArrayT const& self, nb::dict) { return NdArrayT(self); },
      nb::arg("memo"));

  // Allow implicit conversion using the nb::sequence initializer (above)
  nb::implicitly_convertible<nb::sequence, NdArrayT>();
  if constexpr (std::is_same_v<T, real>) {
    DefArrayConversion<N>(c);
  }

  return c;
}

MOCHI_WARNING_POP()

} // namespace mochi
