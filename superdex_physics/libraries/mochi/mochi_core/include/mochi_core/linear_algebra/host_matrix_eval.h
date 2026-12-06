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

#include <mochi_core/linear_algebra/accessor_based_products.h>
#include <mochi_core/linear_algebra/base_tools.h>
#include <mochi_core/linear_algebra/matrix_accessors.h>
#include <mochi_core/linear_algebra/matrix_expressions.h>

#include <cstdint>
#include <limits>
#include <type_traits>
#include <utility>

namespace mochi::details {

template <typename Scalar>
struct Multiplier {
  Scalar factor = {};
  template <typename S2>
  MOCHI_ANY MOCHI_FORCE_INLINE auto Apply(S2 v) {
    return factor * v;
  }

  template <typename T, int N>
  MOCHI_ANY MOCHI_FORCE_INLINE auto Apply(Simd<T, N> v) {
    return T(factor) * v;
  }

  template <typename S2>
  MOCHI_ANY MOCHI_FORCE_INLINE constexpr auto Value() const {
    return S2{factor};
  }
};

template <>
struct Multiplier<void> {
  template <typename S2>
  MOCHI_ANY MOCHI_FORCE_INLINE auto Apply(S2 v) {
    return v;
  }
  template <typename S2>
  MOCHI_ANY MOCHI_FORCE_INLINE constexpr auto Value() const {
    return S2{1};
  }
};

struct SetTag {};

template <typename Accessor>
inline constexpr bool kEvalDidSetBase = false;

template <>
inline constexpr bool kEvalDidSetBase<bool> = true;

template <>
inline constexpr bool kEvalDidSetBase<SetTag> = true;

template <typename T>
inline constexpr bool kEvalDidSetBase<AccessorWithSet<T>> = true;

template <typename T>
inline constexpr bool kEvalDidSet = kEvalDidSetBase<std::decay_t<T>>;

template <typename T>
inline constexpr bool kIsMatrixProduct = false;

template <typename LHS, typename RHS>
inline constexpr bool kIsMatrixProduct<BinOp<LHS, RHS, ops::Mul>> =
    IsMatrixLike<LHS> && IsMatrixLike<RHS>;

/// @brief Whether the matrix at data is a term of expr, possibly scaled, negated or nested in sums
/// and differences, as A is in `2_r * A - B * C`. Empty terms don't count: empty matrices may share
/// an address without aliasing.
template <typename T>
[[nodiscard]] MOCHI_ANY bool IsTermOf(void const* data, T const& expr) {
  if constexpr (IsMatrixLike<T>) {
    return expr.Data() == data && expr.Rows() != 0 && expr.Cols() != 0;
  } else {
    return false;
  }
}

template <typename L, typename R, typename Op>
[[nodiscard]] MOCHI_ANY bool IsTermOf(void const* data, BinOp<L, R, Op> const& expr) {
  if constexpr (Op::kIsElementWise) {
    return IsTermOf(data, expr.lhs) || IsTermOf(data, expr.rhs);
  } else {
    return false;
  }
}

template <typename Scalar, typename E>
[[nodiscard]] MOCHI_ANY bool IsTermOf(void const* data, ScaledExpr<Scalar, E> const& expr) {
  return IsTermOf(data, expr.matExpr);
}

template <typename E>
[[nodiscard]] MOCHI_ANY bool IsTermOf(void const* data, UnaryNeg<E> const& expr) {
  return IsTermOf(data, expr.arg);
}

template <typename T>
  requires std::is_arithmetic_v<T>
MOCHI_ANY auto GetSimpleAccessor(T v) {
  return ScalarAccessor<T>{v};
}

template <typename Mat>
  requires requires(Mat A) { GetAccessor(A); }
MOCHI_ANY auto GetSimpleAccessor(Mat const& mat) {
  return GetAccessor(mat);
}

template <typename Left, typename Right>
MOCHI_ANY auto GetSimpleAccessor(BinOp<Left, Right, ops::Mul> const& expr) {
  static_assert(
      !kIsMatrixProduct<std::decay_t<decltype(expr)>>,
      "Matrix matrix product has no GetSimpleAccessor");
  return BinaryOpAcc{GetSimpleAccessor(expr.lhs), GetSimpleAccessor(expr.rhs), MultOp{}};
}

template <typename T, typename DestAccessor, int kRows, int kCols>
  requires std::is_arithmetic_v<T>
MOCHI_ANY auto Eval(
    T v,
    [[maybe_unused]] DestAccessor&& destAccessor,
    [[maybe_unused]] IntOrEmpty<kRows> rows,
    [[maybe_unused]] IntOrEmpty<kCols> cols) {
  return ScalarAccessor<T>{v};
}

template <
    typename Mat,
    typename DestAccessor,
    int kRows,
    int kCols,
    typename = decltype(GetAccessor(std::declval<Mat>()))>
MOCHI_ANY auto Eval(
    Mat const& mat,
    [[maybe_unused]] DestAccessor&& destAccessor,
    [[maybe_unused]] IntOrEmpty<kRows> rows,
    [[maybe_unused]] IntOrEmpty<kCols> cols) {
  return GetAccessor(mat);
}

/**
 * @brief Adapt the destination accessor to the effect of the evaluation of the lhs.
 *
 * @details The destination accessor can be one that overwrites the destination or does an update.
 * For a simple assignment (A = B + C), the evaluation of B into an accessor does not modify A
 * and the destination for the evaluation is C must be unchanged. When an expression includes
 * a product, (A = B*D + C), the product writes its result into the destination (A) and the
 * accessor for the evaluation of C must be a destination accessor with increment rather than
 * overwrite. The sign associated with the assignment must also be taken into account.
 * @tparam kNegate Whether the sign associated with the next evaluation is negative.
 * @tparam DA The underlying accessor type for the destination.
 * @tparam kOp The operation of the original DestinationAccessor.
 * @tparam Previous The type of Eval(Rhs). It lets us know if that performed an assignment.
 * @param da The initial destination accessor.
 * @return An accessor accounting for existing data in the destination.
 */
template <bool kNegate = false, typename DA, DestOp kOp, typename Previous>
MOCHI_ANY auto After(DestinationAccessor<kOp, DA> da, Previous const& /*unused*/) {
  if constexpr (kEvalDidSet<Previous>) {
    return DestinationAccessor<AfterSet(kOp, kNegate), DA>{da.accessor};
  } else if constexpr (kNegate) {
    return DestinationAccessor<-kOp, DA>{da.accessor};
  } else {
    return da;
  }
}

template <typename DA, DestOp kOp>
MOCHI_ANY auto Negate(DestinationAccessor<kOp, DA> da) {
  return DestinationAccessor<-kOp, DA>{da.accessor};
}

template <typename A, typename T = std::remove_reference_t<A>>
MOCHI_ANY decltype(auto) ForwardStripped(T& t) {
  using Y = std::remove_const_t<T>;
  if constexpr (kIsAccessorWithSet<Y>) {
    return static_cast<typename T::type&&>(t.accessor);
  } else {
    return static_cast<T&&>(t);
  }
}

template <typename A, typename B, typename Op>
MOCHI_ANY auto MakeBinOpAccessor(A&& a, B&& b, Op op) {
  constexpr bool kWithSet = kEvalDidSet<A> || kEvalDidSet<B>;
  if constexpr (std::is_same_v<A, SetTag> && std::is_same_v<B, SetTag>) {
    return SetTag{};
  } else if constexpr (std::is_same_v<A, SetTag>) {
    if constexpr (std::is_same_v<Op, SumOp>) {
      return AccessorWithSet{ForwardStripped<B>(b)};
    } else {
      return AccessorWithSet{NegateAccessor{ForwardStripped<B>(b)}};
    }
  } else if constexpr (std::is_same_v<B, SetTag>) {
    return AccessorWithSet{ForwardStripped<A>(a)};
  } else {
    if constexpr (kWithSet) {
      return AccessorWithSet{BinaryOpAcc{ForwardStripped<A>(a), ForwardStripped<B>(b), op}};
    } else {
      return BinaryOpAcc{std::forward<A>(a), std::forward<B>(b), op};
    }
  }
}

template <typename Scalar, typename Expr, typename DestAccessor, int kRows, int kCols>
MOCHI_ANY auto Eval(
    ScaledExpr<Scalar, Expr> const& expr,
    DestAccessor&& destAccessor,
    IntOrEmpty<kRows> rows,
    IntOrEmpty<kCols> cols) {
  if constexpr (kIsMatrixProduct<Expr>) {
    return EvalProduct(expr.matExpr, destAccessor, rows, cols, Multiplier<Scalar>{expr.scale});
  } else {
    return BinaryOpAcc{
        ScalarAccessor<Scalar>{expr.scale}, Eval(expr.matExpr, destAccessor, rows, cols), MultOp{}};
  }
}

template <typename Expr, typename DestAccessor, int kRows, int kCols>
MOCHI_ANY auto Eval(
    UnaryNeg<Expr> const& expr,
    DestAccessor&& destAccessor,
    IntOrEmpty<kRows> rows,
    IntOrEmpty<kCols> cols) {
  using Scalar = expr_scalar_type<Expr>;
  // The expression destination must account for the negation.
  if constexpr (kIsMatrixProduct<Expr>) {
    return EvalProduct(expr.arg, destAccessor, rows, cols, Multiplier<Scalar>{-1});
  } else {
    auto negDestAccessor = Negate(destAccessor);
    auto exprAccessor = Eval(expr.arg, negDestAccessor, rows, cols);
    if constexpr (kEvalDidSet<decltype(exprAccessor)>) {
      return AccessorWithSet{
          BinaryOpAcc{ScalarAccessor<Scalar>{-1}, std::move(exprAccessor.accessor), MultOp{}}};
    } else {
      return BinaryOpAcc{ScalarAccessor<Scalar>{-1}, std::move(exprAccessor), MultOp{}};
    }
  }
}

template <typename Left, typename Right, typename DestAccessor, int kRows, int kCols>
MOCHI_ANY auto Eval(
    BinOp<Left, Right, ops::Add> const& expr,
    DestAccessor&& destAccessor,
    IntOrEmpty<kRows> rows,
    IntOrEmpty<kCols> cols) {
  // future optimization
  //  if constexpr (kIsMatrixProduct<Left> || kIsMatrixProduct<Right>) {
  //    return SetTag{};
  //  } else {
  auto lhs = Eval(expr.lhs, destAccessor, rows, cols);
  auto rhsDestAccessor = After(destAccessor, lhs);
  auto rhs = Eval(expr.rhs, rhsDestAccessor, rows, cols);
  return MakeBinOpAccessor(std::move(lhs), std::move(rhs), SumOp{});
  //  }
}

template <
    DestOp kOpMode = DestOp::Set,
    typename Left,
    typename Right,
    typename DestAccessor,
    int kRows,
    int kCols>
MOCHI_ANY auto Eval(
    BinOp<Left, Right, ops::Sub> const& expr,
    DestAccessor&& destAccessor,
    IntOrEmpty<kRows> rows,
    IntOrEmpty<kCols> cols) {
  // future optimization
  //  if constexpr (kIsMatrixProduct<Left> || kIsMatrixProduct<Right>) {
  //    return false;
  //  } else {
  auto lhs = Eval(expr.lhs, destAccessor, rows, cols);
  auto rhsDestAccessor = After<true>(destAccessor, lhs);
  auto rhs = Eval(expr.rhs, rhsDestAccessor, rows, cols);
  return MakeBinOpAccessor(std::move(lhs), std::move(rhs), SubtractOp{});
  //  }
}

template <typename T>
inline constexpr bool IsSimple = !IsMatrixExpr<std::decay_t<T>>;

template <typename L, typename R>
inline constexpr bool IsSimple<BinOp<L, R, ops::Mul>> = !IsMatrixLike<L> || !IsMatrixLike<R>;

static_assert(IsSimple<Matrix<float>> && IsSimple<Matrix<double>>);
static_assert(!IsSimple<BinOp<Matrix<float>&, Matrix<float>&, MultOp>>);
static_assert(!IsSimple<BinOp<Matrix<double>&, Matrix<double>&, MultOp>>);

template <typename Expr>
MOCHI_ANY auto ProductArgAccessor(Expr const& expr);

/** @brief Fully evaluate the product of matrices.
 *
 * @tparam Left
 * @tparam Right
 * @tparam DestAccessor
 * @tparam kRows
 * @tparam kCols
 * @param expr
 * @param destAccessor
 * @param rows
 * @param cols
 * @return
 */
template <
    typename Left,
    typename Right,
    typename DestAccessor,
    int kRows,
    int kCols,
    typename Factor = Multiplier<void>>
MOCHI_ANY auto EvalProduct(
    BinOp<Left, Right, ops::Mul> const& expr,
    DestAccessor&& destAccessor,
    IntOrEmpty<kRows> rows,
    IntOrEmpty<kCols> cols,
    Factor factor = Multiplier<void>{}) {
  using Scalar = expr_scalar_type<Left>;
  auto l = ProductArgAccessor(expr.lhs);
  auto r = ProductArgAccessor(expr.rhs);
  details::DoProduct<Scalar>(destAccessor, l, r, rows, cols, expr.lhs.CECols(), factor);
  return SetTag{};
}

template <typename Left, typename Right, typename DestAccessor, int kRows, int kCols>
MOCHI_ANY auto Eval(
    BinOp<Left, Right, ops::Mul> const& expr,
    DestAccessor&& destAccessor,
    IntOrEmpty<kRows> rows,
    IntOrEmpty<kCols> cols) {
  // Determine if we create a temporary for either or both sides or we can
  // directly compute the result into destAccessor.
  // We accept at most a scalar*matrix or -scalar*matrix
  if constexpr (kIsMatrixProduct<std::decay_t<decltype(expr)>>) {
    // If any side of the operator contains itself
    return EvalProduct(expr, destAccessor, rows, cols);
  } else if constexpr (IsBlockSparseMatrix<Left> || IsSparseMatrix<Left>) {
    // Check if the RHS will write to the destAccessor we pass it.
    using EvalType = decltype(Eval(expr.rhs, destAccessor, IntOrEmpty<-1>{1}, IntOrEmpty<-1>{1}));
    static_assert(!kEvalDidSet<EvalType>, "Currently cannot deal with this case");
    // IsTermOf skips an empty right operand, but not an empty output at the operand's address.
    MOCHI_ASSERT_VERBOSE(
        expr.lhs.Rows() == 0 || !IsTermOf(destAccessor.Data(), expr.rhs),
        "In-place product is not supported.");

    auto rhsAcc = Eval(expr.rhs, destAccessor, IntOrEmpty<-1>{1}, IntOrEmpty<-1>{1});
    expr.lhs.AccessorApplyToRange(
        rhsAcc, destAccessor, 0, expr.lhs.Rows(), expr.rhs.CECols().iVal());
    return SetTag{};
  } else {
    return BinaryOpAcc{
        Eval(expr.lhs, destAccessor, rows, cols),
        Eval(expr.rhs, destAccessor, rows, cols),
        MultOp{}};
  }
}

template <typename E, krylov::Direction kDir, typename S>
inline constexpr bool kIsPackedExprDef = false;

/// @brief Whether E, ignoring references and cv-qualifiers, is a Matrix packed in kDir order, or an
/// element-wise binary operation (`Op::kIsElementWise`), negation or scaling of such expressions,
/// where every matrix and scale has scalar type S, ignoring const.
///
/// @details A matrix is packed in kDir order when its leading dimension is its size along kDir
/// (rows if column-major, columns if row-major): automatic, or a compile-time value equal to that
/// size; a run-time leading dimension doesn't qualify, as it can exceed the size. Matrices of one
/// size packed in one order store entry (r, c) at the same offset, and their accessors, like those
/// of these nodes, compute offsets linearly, without bounds checks, so entry i of line 0, for every
/// i below rows * cols, addresses the i-th stored value of each matrix.
///
/// A run can load SIMD vectors of S across lines, even where a line traversal assigns entry by
/// entry. Such vectors load only matrices of scalar type S, and they convert a scale to S before
/// multiplying, while single entries multiply in the promoted type.
///
/// @note Add only element-wise nodes, which compute each entry from their operands' entries at the
/// same position.
template <typename E, krylov::Direction kDir, typename S>
inline constexpr bool kIsPackedExpr = kIsPackedExprDef<std::remove_cvref_t<E>, kDir, S>;

template <
    typename LeafScalar,
    int kR,
    int kC,
    krylov::Direction kDir,
    krylov::Ownership kOwnership,
    int kLeadDim,
    typename S>
inline constexpr bool
    kIsPackedExprDef<Matrix<LeafScalar, kR, kC, kDir, kOwnership, kLeadDim>, kDir, S> =
        std::is_same_v<std::remove_const_t<LeafScalar>, S> &&
    (kLeadDim == krylov::kAutomaticLeadDim ||
     (kLeadDim != krylov::kDynamic && kLeadDim == (kDir == krylov::Direction::ColMajor ? kR : kC)));

template <typename Scale, typename E, krylov::Direction kDir, typename S>
inline constexpr bool kIsPackedExprDef<ScaledExpr<Scale, E>, kDir, S> =
    std::is_same_v<std::remove_const_t<Scale>, S> && kIsPackedExpr<E, kDir, S>;

template <typename E, krylov::Direction kDir, typename S>
inline constexpr bool kIsPackedExprDef<UnaryNeg<E>, kDir, S> = kIsPackedExpr<E, kDir, S>;

template <typename L, typename R, typename Op, krylov::Direction kDir, typename S>
inline constexpr bool kIsPackedExprDef<BinOp<L, R, Op>, kDir, S> =
    Op::kIsElementWise && kIsPackedExpr<L, kDir, S> && kIsPackedExpr<R, kDir, S>;

template <typename Dest, typename Expr>
inline constexpr bool kIsOneRunAssignDef = false;

/// @brief Whether assigning an expression of type Expr to a destination of type Dest, ignoring
/// references and cv-qualifiers on both, can traverse their storage as one run of rows * cols
/// values: Dest is a Matrix packed in its storage order, and Expr is packed in the same order with
/// matrices and scales of Dest's scalar type (@ref kIsPackedExpr), so that the destination and
/// every matrix operand hold each entry at the same offset.
template <typename Dest, typename Expr>
inline constexpr bool kIsOneRunAssign =
    kIsOneRunAssignDef<std::remove_cvref_t<Dest>, std::remove_cvref_t<Expr>>;

template <
    typename S,
    int kR,
    int kC,
    krylov::Direction kDir,
    krylov::Ownership kOwnership,
    int kLeadDim,
    typename E>
inline constexpr bool kIsOneRunAssignDef<Matrix<S, kR, kC, kDir, kOwnership, kLeadDim>, E> =
    kIsPackedExpr<Matrix<S, kR, kC, kDir, kOwnership, kLeadDim>, kDir, S> &&
    kIsPackedExpr<E, kDir, S>;

/// @brief Assigns rhs to the kCount entries of lhs in kDir order from entry i of line `line`, a
/// column if kDir is ColMajor, else a row: as one SIMD vector, or one entry if kCount is 1.
///
/// @note Within a run over packed storage, i can exceed the line's length (@ref AssignRun).
template <typename Scalar, krylov::Direction kDir, int kCount, typename LHS, typename RHS>
MOCHI_ANY MOCHI_FORCE_INLINE void AssignEntries(LHS const& lhs, RHS const& rhs, int line, int i) {
  using VType = Simd<std::remove_const_t<Scalar>, kCount>;
  constexpr bool kIsCol = kDir == krylov::Direction::ColMajor;
  int const r = kIsCol ? i : line;
  int const c = kIsCol ? line : i;
  if constexpr (kCount == 1) {
    lhs.Store(r, c, rhs(r, c));
  } else if constexpr (kIsCol) {
    lhs.StoreColVector(r, c, rhs.template ColVector<VType>(r, c));
  } else {
    lhs.StoreRowVector(r, c, rhs.template RowVector<VType>(r, c));
  }
}

/** @brief Assigns rhs to n consecutive entries of lhs in kDir order from the start of line `line`,
 * a column if kDir is ColMajor, else a row: by full SIMD vectors, at most one half vector and
 * single entries, or entry by entry if Scalar has no SIMD type.
 *
 * @details The run is one line or, for an assignment that @ref kIsOneRunAssign allows, the whole
 * matrix: line 0 continued into the following lines.
 *
 * A compile-time n gives compile-time loop bounds. With a run-time n, the vector tests subtract the
 * vector size from n, so they can't overflow, and the singles loop states its true bound,
 * kMaxSingles: fewer entries than a half vector remain (than a full vector if there is no half
 * vector). Compilers can then compute the vector loop's trip count cheaply and fully unroll the
 * singles loop.
 */
template <typename Scalar, krylov::Direction kDir, typename LHS, typename RHS, int kN>
MOCHI_ANY MOCHI_FORCE_INLINE void
AssignRun(LHS const& lhs, RHS const& rhs, int line, IntOrEmpty<kN> n) {
  using VType = Simd<std::remove_const_t<Scalar>>; // Native SIMD size.
  using VTypeHalf = Simd<std::remove_const_t<Scalar>, VType::kSize / 2>; // Half the size of VType.
  constexpr int kVecSize = VType::kSize;
  constexpr int kVecSizeHalf = VTypeHalf::kSize;

  if constexpr (!VType::kIsSupported) {
    for (int i = 0; i < n; ++i) {
      AssignEntries<Scalar, kDir, 1>(lhs, rhs, line, i);
    }
  } else if constexpr (kN != krylov::kDynamic) {
    // Compile-time loop bounds to help compilers unroll and inline fixed-size assignments.
    constexpr int kFullEnd = (kN / kVecSize) * kVecSize;
    constexpr bool kHasHalf = VTypeHalf::kIsSupported && kN - kFullEnd >= kVecSizeHalf;
    constexpr int kTailBegin = kHasHalf ? kFullEnd + kVecSizeHalf : kFullEnd;

    if constexpr (kFullEnd > 0) {
      for (int i = 0; i < kFullEnd; i += kVecSize) {
        AssignEntries<Scalar, kDir, kVecSize>(lhs, rhs, line, i);
      }
    }

    if constexpr (kHasHalf) {
      AssignEntries<Scalar, kDir, kVecSizeHalf>(lhs, rhs, line, kFullEnd);
    }

    if constexpr (kTailBegin < kN) {
      for (int i = kTailBegin; i < kN; ++i) {
        AssignEntries<Scalar, kDir, 1>(lhs, rhs, line, i);
      }
    }
  } else {
    constexpr int kMaxSingles = (VTypeHalf::kIsSupported ? kVecSizeHalf : kVecSize) - 1;

    int i = 0;
    for (; i <= n.iVal() - kVecSize; i += kVecSize) {
      AssignEntries<Scalar, kDir, kVecSize>(lhs, rhs, line, i);
    }

    if constexpr (VTypeHalf::kIsSupported) {
      if (i <= n.iVal() - kVecSizeHalf) {
        AssignEntries<Scalar, kDir, kVecSizeHalf>(lhs, rhs, line, i);
        i += kVecSizeHalf;
      }
    }

    for (int k = 0; k < kMaxSingles && i < n.iVal(); ++k, ++i) {
      AssignEntries<Scalar, kDir, 1>(lhs, rhs, line, i);
    }
  }
}

/** @brief Assigns rhs to the rows x cols entries of lhs, by column or row vectors, whichever the
 * accessors load and store at the lower cost, or entry by entry if SIMD is unsupported or both cost
 * the same.
 *
 * @note The vector paths assign a compile-time single line directly, without the loop over lines:
 * compilers may transform a loop of one iteration before removing it, e.g. unswitch it, which
 * duplicates its body and can keep small assignments from being inlined.
 */
template <typename Scalar, typename LHS, typename RHS, int kRows, int kCols>
MOCHI_ANY MOCHI_FORCE_INLINE void
AssignLines(LHS const& lhs, RHS const& rhs, IntOrEmpty<kRows> rows, IntOrEmpty<kCols> cols) {
  using VType = Simd<std::remove_const_t<Scalar>>; // Native SIMD size.
  constexpr bool kUseSimd = VType::kIsSupported; // TODO(T158480383): Introduce minimum SIMD size
                                                 // to favor the SIMD implementation.

  constexpr auto kLhsCosts = LHS::RowColCosts();
  constexpr auto kRhsCosts = RHS::RowColCosts();
  if constexpr (
      kUseSimd && (kLhsCosts.first + kRhsCosts.first < kLhsCosts.second + kRhsCosts.second)) {
    // Column vectors are cheaper
    if constexpr (kCols == 1) {
      AssignRun<Scalar, krylov::Direction::ColMajor>(lhs, rhs, /*line=*/0, rows);
    } else {
      for (int c = 0; c < cols; ++c) {
        AssignRun<Scalar, krylov::Direction::ColMajor>(lhs, rhs, c, rows);
      }
    }
  } else if constexpr (
      kUseSimd && (kLhsCosts.first + kRhsCosts.first > kLhsCosts.second + kRhsCosts.second)) {
    // Row vectors are cheaper
    if constexpr (kRows == 1) {
      AssignRun<Scalar, krylov::Direction::RowMajor>(lhs, rhs, /*line=*/0, cols);
    } else {
      for (int r = 0; r < rows; ++r) {
        AssignRun<Scalar, krylov::Direction::RowMajor>(lhs, rhs, r, cols);
      }
    }
  } else {
    // Non-SIMD implementation. Also used if the type has SIMD support but rows and columns have
    // the same cost in order to let the compiler optimize.
    for (int r = 0; r < rows; ++r) {
      for (int c = 0; c < cols; ++c) {
        lhs.Store(r, c, rhs(r, c));
      }
    }
  }
}

/// @brief Assigns expr to lhs line by line: the fallback of a @ref kIsOneRunAssign assignment whose
/// count of values doesn't fit in an int.
///
/// @details Out of line, as it is cold. So that no address of its caller's accessors escapes, it
/// takes lhs by value and evaluates expr again: packed expressions have no product, so evaluating
/// one writes nothing.
template <typename Scalar, typename LHS, typename Expr, int kRows, int kCols>
MOCHI_ANY MOCHI_NO_INLINE void
AssignLinesCold(LHS lhs, Expr const& expr, IntOrEmpty<kRows> rows, IntOrEmpty<kCols> cols) {
  AssignLines<Scalar>(lhs, Eval(expr, lhs, rows, cols), rows, cols);
}

/** @brief Assigns rhs_, which @ref Eval returned for expr, to dest through its destination accessor
 * lhs_.
 *
 * @details Both accessors are locals of the caller, and this function and the loops it runs are
 * force-inlined so that they stay locals: no store through dest can then modify them. When
 * @ref kIsOneRunAssign holds, the values are traversed as one run, of a compile-time length if
 * both dimensions are compile-time, or line by line by @ref AssignLinesCold if their count
 * doesn't fit in an int.
 *
 * @param dest A host matrix or strided matrix.
 * @param expr The expression.
 * @param lhs_ The destination accessor of dest.
 * @param rhs_ The accessor of expr.
 */
template <typename Dest, typename Expr, typename LHS, typename RHS>
MOCHI_ANY MOCHI_FORCE_INLINE void
AssignTo(Dest const& dest, [[maybe_unused]] Expr const& expr, LHS const& lhs_, RHS const& rhs_) {
  // A SetTag accessor has already done full work.
  if constexpr (!std::is_same_v<RHS, SetTag>) {
    using Scalar = typename Dest::Scalar;
    auto const rows = dest.CERows();
    auto const cols = dest.CECols();

    if constexpr (kIsAccessorWithSet<RHS>) {
      MOCHI_ASSERT_VERBOSE(
          !IsTermOf(dest.Data(), expr),
          "The destination can't be a term next to a product, as in C = C + A * B.");
    }

    // If the rhs has partially filled the lhs, the destination accessor must account for it.
    auto const& lhs = After(lhs_, rhs_);

    // Get the underlying accessor if the rhs is wrapped in an AccessorWithSet
    auto const& rhs = [](auto const& r) -> auto const& {
      if constexpr (kEvalDidSet<RHS>) {
        return r.accessor;
      } else {
        return r;
      }
    }(rhs_);

    if constexpr (!kIsOneRunAssign<Dest, Expr>) {
      AssignLines<Scalar>(lhs, rhs, rows, cols);
    } else if constexpr (!Dest::kIsDynamic) {
      constexpr int kCount = MatTraits<Dest>::kNumRows * MatTraits<Dest>::kNumCols;
      AssignRun<Scalar, Dest::kMajorDir>(lhs, rhs, /*line=*/0, IntOrEmpty<kCount>{});
    } else if (int64_t{rows.iVal()} * cols.iVal() <= std::numeric_limits<int>::max()) {
      AssignRun<Scalar, Dest::kMajorDir>(
          lhs, rhs, /*line=*/0, IntOrEmpty<krylov::kDynamic>(rows.iVal() * cols.iVal()));
    } else MOCHI_UNLIKELY {
      AssignLinesCold<Scalar>(lhs, expr, rows, cols);
    }
  }
}

/** @brief Evaluates expr into the host matrix dest with the destination operation kOp.
 *
 * @note Host only, like the accessors of host matrices.
 */
template <DestOp kOp, typename Dest, typename Expr>
void Assign(Dest& dest, Expr const& expr) {
  DestinationAccessor<kOp, decltype(details::GetAccessor(dest))> lhs{details::GetAccessor(dest)};
  details::AssignTo(dest, expr, lhs, details::Eval(expr, lhs, dest.CERows(), dest.CECols()));
}

/// @brief Evaluates expr into the strided matrix dest, on the host or the device, with the
/// destination operation kOp.
template <DestOp kOp, typename Dest, typename Expr>
MOCHI_ANY void AssignStrided(Dest& dest, Expr const& expr) {
  DestinationAccessor<kOp, decltype(GetAccessor(dest))> lhs{GetAccessor(dest)};
  details::AssignTo(dest, expr, lhs, details::Eval(expr, lhs, dest.CERows(), dest.CECols()));
}

template <typename Expr>
MOCHI_ANY auto ProductArgAccessor(Expr const& expr) {
  if constexpr (!IsMatrixLike<Expr> || IsSimple<Expr>) {
    return GetSimpleAccessor(expr);
  } else {
    // For more complex expressions, a temporary matrix must be created.
    // TODO: Some expressions currently handled in this branch don't require a temporary.
    using Scalar = expr_scalar_type<Expr>;
    auto rows = expr.CERows();
    auto cols = expr.CECols();
    constexpr int kRowsAtCT = kValueAtCompileTime<decltype(rows)>;
    constexpr int kColsAtCT = kValueAtCompileTime<decltype(cols)>;
    TempAccessor<typename Expr::scalar_type, kRowsAtCT, kColsAtCT> tmpAccessor(
        rows.iVal(), cols.iVal());
    // TempAccessor stores column-major with a leading dimension of rows, as MatrixView does.
    MatrixView<Scalar, kRowsAtCT, kColsAtCT> tmp(tmpAccessor.ptr(0, 0), rows.iVal(), cols.iVal());
    details::Assign<DestOp::Set>(tmp, expr);
    return std::move(tmpAccessor);
  }
}

} // namespace mochi::details
