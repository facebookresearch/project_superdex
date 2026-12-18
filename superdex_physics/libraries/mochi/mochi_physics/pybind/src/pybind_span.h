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
#include <initializer_list>
#include <optional>

namespace mochi {

template <typename T>
constexpr bool IsArithmeticNdArray() {
  if constexpr (kIsNdArray<T>) {
    using E = typename T::element_type;
    return std::is_arithmetic_v<E>;
  }
  return false;
}

// The array type that a Span<T> views without a copy. The caster checks the source before
// letting nanobind import the array. Layout alone does not guarantee a usable view.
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
  using Scalar = T;
  using type = nanobind::ndarray<Scalar, nanobind::ndim<1>, nanobind::c_contig>;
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

namespace details {

inline constexpr char const* kRealDtypeName = std::is_same_v<real, float> ? "float32" : "float64";

template <typename T>
bool HasSpanShape(nb::handle src) {
  Span<size_t const> rowShape;
  if constexpr (kIsNdArray<T>) {
    rowShape = T::dims;
  }
  nb::object const shape = src.attr("shape");
  if (nb::len(shape) != 1 + rowShape.size()) {
    return false;
  }
  for (size_t i = 0; i < rowShape.size(); ++i) {
    if (nb::cast<size_t>(shape[i + 1]) != rowShape[i]) {
      return false;
    }
  }
  return true;
}

// Other dtypes and shapes keep their element-wise conversion rules.
template <typename T>
nb::object CopyRealTensor(nb::handle src) {
  if (!HasSpanShape<T>(src)) {
    return {};
  }
  nb::object const torch = nb::module_::import_("torch");
  nb::object const dtype = src.attr("dtype");
  if (!dtype.is(torch.attr("float32")) && !dtype.is(torch.attr("float64"))) {
    return {};
  }
  return src.attr("to")(
      torch.attr(kRealDtypeName),
      nb::arg("copy") = true,
      nb::arg("memory_format") = torch.attr("contiguous_format"));
}

// convert=false prevents copies by nanobind, not by the tensor exporter. Also, a later
// argument can resize the storage. Check the actual contiguous range just before use.
inline bool TensorAliasesSpan(nb::handle tensor, void const* data, size_t bytes) {
  auto const address = reinterpret_cast<std::uintptr_t>(data);
  if (address != nb::cast<std::uintptr_t>(tensor.attr("data_ptr")())) {
    return false;
  }
  nb::object const storage = tensor.attr("untyped_storage")();
  auto const base = nb::cast<std::uintptr_t>(storage.attr("data_ptr")());
  auto const capacity = nb::cast<size_t>(storage.attr("nbytes")());
  return base != 0 && address >= base && bytes <= capacity && address - base <= capacity - bytes;
}

// Look up the loaded module in this interpreter instead of importing it for every output.
inline void IncrementTensorVersion(nb::handle tensor) {
  nb::str const name("torch.autograd.graph");
  nb::object graph = nb::steal(PyImport_GetModule(name.ptr()));
  if (!graph.is_valid()) {
    if (PyErr_Occurred()) {
      throw nb::python_error();
    }
    graph = nb::module_::import_(name);
  }
  graph.attr("increment_version")(tensor);
}

// Use the buffer protocol, not the exporter's potentially copying __dlpack__. A memoryview
// made from a Py_buffer does not own the export. Hold it until nanobind releases the view.
struct SpanBuffer {
  Py_buffer view{};

  SpanBuffer() = default;
  SpanBuffer(SpanBuffer const&) = delete;
  SpanBuffer& operator=(SpanBuffer const&) = delete;
  SpanBuffer(SpanBuffer&&) = delete;
  SpanBuffer& operator=(SpanBuffer&&) = delete;

  ~SpanBuffer() {
    if (view.obj) {
      PyBuffer_Release(&view);
    }
  }
};

inline nb::object LoadedNumpy() {
  auto numpy = nb::steal(PyImport_GetModule(nb::str("numpy").ptr()));
  if (!numpy.is_valid() && PyErr_Occurred()) {
    throw nb::python_error();
  }
  return numpy;
}

// Only copy plain arrays. Subclasses may expose different values through iteration.
template <typename T>
nb::object CopyRealNumpyArray(nb::handle src) {
  nb::object const numpy = LoadedNumpy();
  if (!numpy.is_valid() || !src.type().is(numpy.attr("ndarray")) || !HasSpanShape<T>(src)) {
    return {};
  }
  nb::object const scalar = src.attr("dtype").attr("type");
  if (!scalar.is(numpy.attr("float32")) && !scalar.is(numpy.attr("float64"))) {
    return {};
  }
  // np.array also copies C-contiguous arrays with a misaligned starting address.
  nb::object copy;
  try {
    copy = numpy.attr("array")(src, numpy.attr(kRealDtypeName), nb::arg("order") = "C");
  } catch (nb::python_error const& error) {
    // A strict NumPy error policy can reject narrowing a small value to zero.
    // Keep the original scalar conversion in that case.
    if (error.matches(PyExc_FloatingPointError) || error.matches(PyExc_RuntimeWarning)) {
      return {};
    }
    throw;
  }
  if (!copy.type().is(src.type())) {
    throw nb::type_error("The NumPy copy must be a plain array.");
  }
  // This view owns the copy's export. The caster still holds the source buffer.
  auto view = nb::steal(PyMemoryView_FromObject(copy.ptr()));
  if (!view.is_valid()) {
    throw nb::python_error();
  }
  return view;
}

// Leave outArray empty to copy convertible elements. A memoryview already holds its
// export, including the null pointer of an empty Mochi span. Do not rewrap it.
template <typename T>
bool GetSpanBuffer(nb::handle src, SpanBuffer& outBuffer, nb::object& outArray) {
  constexpr bool kScalar = std::is_arithmetic_v<std::remove_const_t<T>>;
  if (PyMemoryView_Check(src.ptr())) {
    if constexpr (kScalar || std::is_const_v<T>) {
      outArray = nb::borrow<nb::object>(src);
    }
    return true;
  }

  nb::object const numpy = LoadedNumpy();
  nb::object const arrayType = numpy.is_valid() ? nb::object(numpy.attr("ndarray")) : nb::object();
  if (!src.type().is(arrayType)) {
    if (arrayType.is_valid() && nb::issubclass(src.type(), arrayType)) {
      // Exact memmap and recarray inputs expose the same numeric values as their buffer.
      // Other subclasses can override iteration. Never discard a mask by copying rows.
      if (!std::is_const_v<T> ||
          (!src.type().is(numpy.attr("memmap")) && !src.type().is(numpy.attr("recarray")))) {
        return !nb::issubclass(src.type(), numpy.attr("ma").attr("MaskedArray"));
      }
    } else if (
        nb::isinstance<PySpan<T>>(src) || nb::isinstance<PySpan<std::remove_const_t<T>>>(src)) {
      // PyMemoryView_FromBuffer rejects a null pointer even for an empty span.
      outArray = nb::steal(PyMemoryView_FromObject(src.ptr()));
      if (!outArray.is_valid()) {
        throw nb::python_error();
      }
      return true;
    } else if constexpr (!kScalar) {
      return true;
    }
  }
  // Ask the original exporter for write access. It can return a read-only view by default.
  int const flags = std::is_const_v<T> ? PyBUF_RECORDS_RO : PyBUF_RECORDS;
  if (PyObject_GetBuffer(src.ptr(), &outBuffer.view, flags) != 0) {
    PyErr_Clear();
    return true;
  }
  outArray = nb::steal(PyMemoryView_FromBuffer(&outBuffer.view));
  if (!outArray.is_valid()) {
    throw nb::python_error();
  }
  return true;
}

} // namespace details

// The caster keeps the tensor alive until the generated binding returns.
// Only a nonempty tensor output needs a version increment.
template <typename SpanT>
struct SpanOutput {
  SpanT view;
  nb::handle tensor;
};

// A check on one span can save another output for backward. Notify Torch once,
// after nanobind extracts all arguments and before the native function can write.
inline void NotifySpanWrites(std::initializer_list<nb::handle> outputs) {
  std::optional<nb::list> tensors;
  for (nb::handle output : outputs) {
    if (output.is_valid()) {
      if (!tensors) {
        tensors.emplace();
      }
      tensors->append(output);
    }
  }
  if (tensors) {
    details::IncrementTensorVersion(*tensors);
  }
}

} // namespace mochi

namespace nanobind::detail {

// Borrowed storage, shape, strides and scalar type must stay valid and unchanged
// from the start of argument conversion until the native call returns.
template <class T>
struct type_caster<mochi::Span<T>> {
 public:
  using NonConstT = std::remove_const_t<T>;
  using Value = mochi::Span<T>;
  static constexpr auto Name = const_name("Span[") + make_caster<T>::Name + const_name("]");
  // On Windows nanobind uses static_cast<Cast<...>>(caster). Cast to a reference so it
  // calls the conversion operator instead of passing the caster to Span's container constructor.
  template <typename>
  using Cast = Value&;
  template <typename>
  static constexpr bool can_cast() {
    return true;
  }

  // For a regular Span, notify Torch at extraction. Generated bindings that
  // must check other spans first use SpanOutput instead.
  explicit operator Value&() {
    handle const tensor = CheckedTensor();
    if constexpr (!std::is_const_v<T>) {
      if (tensor.is_valid()) {
        mochi::details::IncrementTensorVersion(tensor);
      }
    }
    return _span;
  }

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
        _span = mochi::Span<T>(dynamicArray->data(), dynamicArray->size());
        _source = borrow<object>(src); // Keep the Python object alive
        return true;
      }
    }

    // Subclasses such as FakeTensor can report a CPU layout without real storage.
    auto const kind = mochi::GetTorchTensorKind(src);
    if (kind == mochi::TorchTensorKind::Subclass) {
      return false;
    }
    // A tensor that requires grad would convert without its gradient, or take writes that
    // autograd does not track.
    bool const isTensor = kind == mochi::TorchTensorKind::Plain;
    if (isTensor && (mochi::TensorRequiresGrad(src) || !mochi::details::HasCpuStorage(src))) {
      return false;
    }
    // The memory of a lazily negated or conjugated tensor holds other values, and its rows are
    // also lazy views. An output Span rejects such a tensor. A const Span reads the resolved copy
    // of the tensor, with a view if possible.
    if (isTensor && mochi::IsLazyTensorView(src)) {
      if constexpr (std::is_const_v<T>) {
        return mochi::details::CanReadTensor(src) &&
            FromPython(src.attr("resolve_conj")().attr("resolve_neg")());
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
            _span = mochi::Span<T>(buffer, static_cast<size_t>(size));
            _source = borrow<object>(src);
            return true;
          }
          PyErr_Clear();
        }
        if (PyByteArray_Check(src.ptr())) {
          _span = mochi::Span<T>(
              PyByteArray_AsString(src.ptr()), static_cast<size_t>(PyByteArray_Size(src.ptr())));
          _source = borrow<object>(src);
          return true;
        }
      }
      // Only torch tensors get to export via DLPack. A raw capsule has lost the tensor's
      // lazy flags and version counter. Other iterables can still convert by value below.
      object array;
      if (isTensor) {
        array = borrow<object>(src);
      } else if (
          PyObject_CheckBuffer(src.ptr()) &&
          !mochi::details::GetSpanBuffer<T>(src, _buffer, array)) {
        return false;
      }
      if (array.is_valid() && TryView(array, isTensor)) {
        return true;
      }
    }

    // A non-const Span can be used as an output parameter, but we must guard against outputting
    // data to a temporary variable. Conversion to a non-const Span is only allowed if we can get
    // direct access to the destination memory (handled above), so reject here.
    if constexpr (!std::is_const_v<T>) {
      return false;
    } else {
      if (isTensor && !mochi::details::CanReadTensor(src)) {
        return false;
      }
      // Copy real arrays in bulk instead of converting each row in Python. The copy
      // must pass the same view and lifetime checks as a borrowed array.
      using Scalar = typename mochi::SpanArray<T>::Scalar;
      if constexpr (std::is_same_v<Scalar, mochi::real const>) {
        if (isTensor) {
          object copy = mochi::details::CopyRealTensor<NonConstT>(src);
          if (copy.is_valid()) {
            return copy.type().is(src.type()) && !mochi::TensorRequiresGrad(copy) &&
                mochi::details::HasCpuStorage(copy) && !mochi::IsLazyTensorView(copy) &&
                copy.attr("shape").equal(src.attr("shape")) && TryView(copy, true) &&
                _span.size() == len(src);
          }
        } else if (_buffer.view.obj) {
          object copy = mochi::details::CopyRealNumpyArray<NonConstT>(src);
          if (copy.is_valid()) {
            return TryView(copy, false) && _span.size() == len(src);
          }
        }
      }
      // Copy a Python iterable into a temporary mochi::DynamicArray held by this caster.
      Py_ssize_t len = PyObject_Length(src.ptr());
      if (len < 0) {
        PyErr_Clear();
        return false;
      }
      _storage.resize(static_cast<size_t>(len));
      auto const iter = steal<object>(PyObject_GetIter(src.ptr()));
      if (!iter.is_valid()) {
        PyErr_Clear();
        return false;
      }
      // A custom iterator can disagree with len(). Never pad or truncate the span.
      size_t i = 0;
      while (auto item = steal<object>(PyIter_Next(iter.ptr()))) {
        if (i == _storage.size()) {
          return false;
        }
        // Fixed-size arrays check tensor rows in their own constructor.
        if constexpr (!mochi::IsArithmeticNdArray<T>()) {
          mochi::CheckTensorValue(item);
        }
        if (!try_cast<NonConstT>(item, _storage[i])) {
          return false;
        }
        ++i;
      }
      if (PyErr_Occurred()) {
        PyErr_Clear();
        return false;
      }
      if (i != _storage.size()) {
        return false;
      }
      _span = mochi::Span<T>(_storage.data(), _storage.size());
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

 protected:
  // Validate the borrowed storage after all arguments have converted. Do not
  // change the tensor version here. Another argument can still fail its check.
  handle CheckedTensor() const {
    if (!_tensor.is_valid() || _span.empty()) {
      return {};
    }
    if (!mochi::details::TensorAliasesSpan(_tensor, _span.data(), _span.size() * sizeof(T))) {
      throw type_error("The Span must refer to the tensor's own storage.");
    }
    return _tensor;
  }

  Value _span;

 private:
  bool TryView(object& array, bool isTensor) {
    using NdArr = typename mochi::SpanArray<T>::type;
    NdArr arr;
    if (!try_cast<NdArr>(array, arr, false) || arr.device_type() != nanobind::device::cpu::value ||
        reinterpret_cast<std::uintptr_t>(arr.data()) % alignof(T) != 0) {
      return false;
    }
    if (arr.shape(0) != 0 && !arr.data()) {
      throw type_error("A nonempty Span must have storage.");
    }
    if (isTensor) {
      _tensor = std::move(array);
    }
    _span = mochi::Span<T>(reinterpret_cast<T*>(arr.data()), arr.shape(0));
    _array = nanobind::ndarray<>(arr);
    return true;
  }

  mochi::DynamicArray<NonConstT> _storage; // Keeps copied iterable data alive during the call
  object _source; // Keeps the source Python object (DynamicArray, bytes, bytearray) alive
  object _tensor;
  mochi::details::SpanBuffer _buffer;
  nanobind::ndarray<> _array; // Release the imported view before its buffer
};

// Use the same Python argument type and storage checks as Span<T>. Pass the
// tensor to the generated binding so it can notify Torch for all outputs.
template <class SpanT>
struct type_caster<mochi::SpanOutput<SpanT>> : type_caster<std::remove_const_t<SpanT>> {
  static_assert(!std::is_const_v<typename SpanT::value_type>);
  using Value = mochi::SpanOutput<SpanT>;
  template <typename>
  using Cast = Value;

  explicit operator Value() {
    return {this->_span, this->CheckedTensor()};
  }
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
