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

#include <mochi_core/linear_algebra/krylov/tools/custom_matrix_traits.h>
#include <mochi_core/linear_algebra/utils/matrix_concepts.h>
#include <mochi_core/mochi_platform.h>
#include <mochi_core/utils/array_utils.h>
#include <mochi_core/utils/debug.h>
#include <mochi_core/utils/math_utils.h>
#include <mochi_core/utils/span.h>
#include <mochi_core/utils/task_scheduler.h>
#include <mochi_core/utils/time.h>

#include <array>
#include <type_traits>
#include <utility>

namespace mochi::krylov {

template <typename MatrixType, typename VectorIn, typename VectorOut>
void Apply(MatrixType const& A, VectorIn const& v, VectorOut&& Av) {
  if constexpr (IsMatrix<MatrixType>) {
    Av = A * v;
  } else if constexpr (IsLinearOperator<MatrixType>) {
    A.Apply(v, Av);
  } else {
    A(v, Av);
  }
}

// TODO: Introduce (Block)SparseMatrix::MiddleRows and deprecate this function.
template <typename MatrixType, typename VectorIn, typename VectorOut, typename Idx>
void ApplyToRange(
    MatrixType const& A,
    VectorIn const& v,
    VectorOut&& Av,
    Idx rowBegin,
    Idx rowEnd) {
  if constexpr (IsMatrix<MatrixType>) {
    Av.MiddleRows(rowBegin, rowEnd - rowBegin) = A.MiddleRows(rowBegin, rowEnd - rowBegin) * v;
  } else {
    static_assert(IsLinearOperator<MatrixType>, "Unsupported matrix type");
    A.ApplyToRange(v, Av, rowBegin, rowEnd);
  }
}

// TODO: Introduce (Block)SparseMatrix::MiddleRows and deprecate this function.
template <typename MatrixType, typename VectorIn, typename VectorOut, typename Idx>
void ApplyAddToRange(
    MatrixType const& A,
    VectorIn const& v,
    VectorOut&& Av,
    Idx rowBegin,
    Idx rowEnd) {
  if constexpr (IsMatrix<MatrixType>) {
    Av.MiddleRows(rowBegin, rowEnd - rowBegin) += A.MiddleRows(rowBegin, rowEnd - rowBegin) * v;
  } else {
    static_assert(
        IsSparseMatrix<MatrixType> || IsBlockSparseMatrix<MatrixType>, "Unsupported matrix type");
    MOCHI_ASSERT_VERBOSE(v.Cols() == Av.Cols(), "Inconsistent number of columns.");
    using DestAccessorType = decltype(mochi::details::GetAccessor(Av));
    A.AccessorApplyToRange(
        mochi::details::GetAccessor(v),
        mochi::details::DestinationAccessor<mochi::details::DestOp::Add, DestAccessorType>{
            mochi::details::GetAccessor(Av)},
        rowBegin,
        rowEnd,
        v.Cols());
  }
}

template <typename MatrixType, typename VectorIn, typename VectorOut>
void Solve(MatrixType const& P, VectorIn const& v, VectorOut&& Pv) {
  P(v, Pv);
}

template <typename MatrixType, typename VectorInOut>
auto UpperSolveInPlace(MatrixType const& mat, VectorInOut&& outMatV)
    -> decltype(mat.solveInPlace(outMatV)) {
  return mat.solveInPlace(outMatV);
}

template <typename MatrixType>
auto Block(MatrixType& mat, int p, int q, int r, int s) -> decltype(mat.block(p, q, r, s)) {
  return mat.block(p, q, r, s);
}

template <typename MatrixType>
auto Block(MatrixType& mat, int p, int q, int r, int s) -> decltype(mat.Block(p, q, r, s)) {
  return mat.Block(p, q, r, s);
}

template <typename MatrixType>
auto Col(MatrixType& mat, int i) -> decltype(mat.col(i)) {
  return mat.col(i);
}

template <typename MatrixType>
auto Col(MatrixType& mat, int i) -> decltype(mat.Col(i)) {
  return mat.Col(i);
}

template <typename MatrixType>
auto LeftCols(MatrixType& mat, int i) -> decltype(mat.leftCols(i)) {
  return mat.leftCols(i);
}

template <typename MatrixType>
auto LeftCols(MatrixType& mat, int i) -> decltype(mat.LeftCols(i)) {
  return mat.LeftCols(i);
}

template <typename MatrixType>
auto NumRows(MatrixType& mat) -> decltype(mat.rows()) {
  return mat.rows();
}

template <typename MatrixType>
auto NumRows(MatrixType& mat) -> decltype(mat.Rows()) {
  return mat.Rows();
}

template <typename T>
void SetZero(T& t) {
  if constexpr (std::is_arithmetic_v<T>) {
    t = T{};
  } else {
    customization::SetZero(t);
  }
}

template <typename T>
void SetZero(T&& t) {
  if constexpr (std::is_arithmetic_v<T>) {
    t = T{};
  } else {
    customization::SetZero(t);
  }
}

template <typename MatrixType>
auto TopRows(MatrixType& mat, int i) -> decltype(mat.topRows(i)) {
  return mat.topRows(i);
}

template <typename MatrixType>
auto TopRows(MatrixType& mat, int i) -> decltype(mat.TopRows(i)) {
  return mat.TopRows(i);
}

/** Dot product functor object that works out of the box.
 * Similar objects can be created for other types of vector/matrices.
 */
struct UsualDot {
  /// @brief Dot product between two vectors.
  ///
  /// @tparam VectorLeft Type of input vector on the left
  /// @tparam VectorRight Type of input vector on the right
  /// @param[in] x Vector on the left (with 1 column)
  /// @param[in] y Vector on the right (with 1 column)
  /// @returns Scalar for the result of dot product between x and y
  /// (mathematically it is x^T y)
  ///
  /// @note The result is expected to be a scalar.
  template <typename VectorLeft, typename VectorRight>
  auto operator()(VectorLeft const& x, VectorRight const& y) {
    return x.Dot(y);
  }

  /// @brief Norm of a vector (consistent with the dot product)
  ///
  /// @tparam VectorIn Type of input vector
  /// @param[in] x Vector (with 1 column)
  /// @returns Scalar for the norm of x
  ///
  template <typename VectorIn>
  auto Norm(VectorIn const& x) {
    return Sqrt((*this)(x, x));
  }

  /// @brief Square of the norm of a vector.
  ///
  /// @tparam VectorIn Type of input vector
  /// @param[in] x Vector (with 1 column)
  /// @returns Scalar for the squared norm of x
  ///
  template <typename VectorIn>
  auto NormSqr(VectorIn const& x) {
    return (*this)(x, x);
  }

  /// @brief Dot product between two matrices.
  ///
  /// @tparam VectorLeft Type of input matrix on the left
  /// @tparam VectorRight Type of input matrix on the right
  /// @param[in] A Matrix on the left (with 1 column)
  /// @param[in] B Matrix on the right (with 1 column)
  /// @returns Matrix for the result of x^T y
  ///
  /// @note The result is expected to be stored as a matrix.
  /// In particular, when x and y have exactly 1 column, the result is
  /// a matrix of size 1 x 1 (and not a scalar).
  template <typename MatrixLeft, typename MatrixRight>
  auto MatrixWise(MatrixLeft const& x, MatrixRight const& y) {
    return Dot(x, y);
  }

  /// @brief Dot product of the operands' views of rows [@p rowStart, @p rowStart + @p numRows): a
  /// copy of this one, which doesn't depend on the rows.
  [[nodiscard]] UsualDot MiddleRows([[maybe_unused]] int rowStart, [[maybe_unused]] int numRows)
      const {
    return *this;
  }
};

/// @brief Dot product weighted by a diagonal matrix: \f$x^T \mathrm{diag}(w) y\f$.
///
/// @note Meant for stopping-criterion norms. As the dot product of CG's own recurrences,
/// non-uniform weights break conjugacy, because the operator isn't self-adjoint in the weighted
/// inner product.
template <typename Scalar>
struct WeightedDot {
  /// @brief One weight per row, or empty to compute @ref UsualDot's products.
  Span<Scalar const> weights;

  template <typename VectorLeft, typename VectorRight>
  [[nodiscard]] Scalar operator()(VectorLeft const& x, VectorRight const& y) const {
    static_assert(
        !mochi::IsCuda<VectorLeft> && !mochi::IsCuda<VectorRight>,
        "Weighted inner products are not supported on CUDA.");
    return weights.empty() ? x.Dot(y) : x.Dot(y, weights);
  }

  template <typename VectorIn>
  [[nodiscard]] Scalar NormSqr(VectorIn const& x) const {
    return (*this)(x, x);
  }

  /// @brief Dot product of the operands' views of rows [@p rowStart, @p rowStart + @p numRows),
  /// with the weights of those rows.
  [[nodiscard]] WeightedDot MiddleRows(int rowStart, int numRows) const {
    return {weights.empty() ? weights : weights.subspan(rowStart, numRows)};
  }
};

/* Utility to perform dot products using an existing pool of parallel workers. It can be used to
 * perform an arbitrary number of dot products, one after another, or two dot products in one
 * reduction. The dot product is a runtime argument so that subsequent dot products can be of
 * different type. Each dot operation provides MiddleRows(rowStart, numRows), the dot operation to
 * apply to the operands' views of the rows that a worker reduces.
 *
 * WARNINGS:
 * - Workers busy-wait for each other, so each worker must run on a different thread (which can be
 *   accomplished through TaskScheduler::BatchEnqueueOnAvailableWorkers) to prevent deadlocks.
 * - Each worker must have a COPY (not a reference) of the parallel dot object.
 * - All workers must make the same collective call in each phase, with matching operations.
 *   Mixing calls or operations produces invalid results.
 *
 * EXAMPLE:
 *     ParallelDot<real> parDot(5);
 *     UsualDot dotType1 = {};
 *     MyCustomDot dotType2 = {};
 *     for (int workerIdx = 0; workerIdx < 5; ++workerIdx) {
 *       scheduler.AddTask("ParallelDot", [&, parDot, workerIdx]() { // Capture parDot BY VALUE
 *         // Each worker contributes the partial dot product of its own rows.
 *         int const rowStart = (workerIdx * x1.Rows()) / 5;
 *         int const rowEnd = ((workerIdx + 1) * x1.Rows()) / 5;
 *         // Do work
 *         parDot.Dot(dotType1, x1, x2, rowStart, rowEnd, workerIdx);
 *         // Do more work
 *         parDot.Dot(dotType2, x3, x4, rowStart, rowEnd, workerIdx);
 *       });
 *     }
 */
template <typename Scalar>
class ParallelDot final {
 public:
  explicit ParallelDot(int numWorkers) : _exchange(numWorkers) {}

  // Reduce the number of workers that use the parallel dot. All of them must call this before their
  // first dot product.
  void ReduceNumWorkers(int numWorkers) {
    _exchange.ReduceNumWorkers(numWorkers);
  }

  template <typename DotType, typename Vec1, typename Vec2, typename Idx>
  Scalar Dot(DotType& dot, Vec1 const& v1, Vec2 const& v2, Idx rowStart, Idx rowEnd, int workerIdx)
      const {
    MOCHI_ASSERT_VERBOSE((rowStart >= 0) && (rowStart <= rowEnd));

    return Reduce({PartialDot(dot, v1, v2, rowStart, rowEnd - rowStart)}, workerIdx)[0];
  }

  // Returns the reduced results as {dot1(v11, v12), dot2(v21, v22)}.
  template <
      typename DotType1,
      typename Vec11,
      typename Vec12,
      typename DotType2,
      typename Vec21,
      typename Vec22,
      typename Idx>
  std::array<Scalar, 2> DotPair(
      DotType1& dot1,
      Vec11 const& v11,
      Vec12 const& v12,
      DotType2& dot2,
      Vec21 const& v21,
      Vec22 const& v22,
      Idx rowStart,
      Idx rowEnd,
      int workerIdx) const {
    MOCHI_ASSERT_VERBOSE((rowStart >= 0) && (rowStart <= rowEnd));

    auto const numRows = rowEnd - rowStart;
    return Reduce(
        {PartialDot(dot1, v11, v12, rowStart, numRows),
         PartialDot(dot2, v21, v22, rowStart, numRows)},
        workerIdx);
  }

 private:
  // The dot operation is restricted to the same rows, which matters for row-dependent ones such as
  // WeightedDot.
  template <typename DotType, typename Vec1, typename Vec2, typename Idx>
  static Scalar
  PartialDot(DotType const& dot, Vec1 const& v1, Vec2 const& v2, Idx rowStart, Idx numRows) {
    return static_cast<Scalar>(dot.MiddleRows(rowStart, numRows)(
        v1.MiddleRows(rowStart, numRows), v2.MiddleRows(rowStart, numRows)));
  }

  // Sum the partial results of all the workers.
  std::array<Scalar, 2> Reduce(std::array<Scalar, 2> const& partialResults, int workerIdx) const {
    std::array<Scalar, 2> results = {};
    _exchange.Exchange(workerIdx, partialResults, [&](std::array<Scalar, 2> const& other) {
      results[0] += other[0];
      results[1] += other[1];
    });
    return results;
  }

  ParallelExchange<std::array<Scalar, 2>> _exchange;
};

} // namespace mochi::krylov
