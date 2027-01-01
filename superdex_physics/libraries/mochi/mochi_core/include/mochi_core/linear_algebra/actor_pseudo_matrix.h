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

#include <mochi_core/linear_algebra/any_matrix.h>
#include <mochi_core/solvers/interaction_matrix_info.h>
#include <mochi_core/utils/nd_array.h>
#include <mochi_core/utils/span.h>

#include <limits>
#include <type_traits>
#include <vector>

namespace mochi {

/// @brief View of an actor's node positions [m], in the frame of its DoFs: reference coordinates
/// plus displacements. Each span holds 3 values per node, ordered like the actor's DoFs.
/// @tparam Scalar type
template <typename Scalar>
struct NodePositionsView {
  /// @brief Reference coordinates [m].
  Span<Scalar const> reference;

  /// @brief Displacements from the reference coordinates [m].
  Span<Scalar const> displacement;
};

/// @brief Parameters of @ref MissingSparsityPolicy::AddNearbyAbsToDiagonal.
/// @tparam Scalar type
template <typename Scalar>
struct AddNearbyAbsToDiagonalParams {
  static constexpr int kMaxBlockSize = 4;

  /// @brief Largest distance, in blocks, between the row and the column of a compensated entry.
  /// Entries farther apart are discarded, which can make the matrix indefinite. The distance is
  /// cyclic, also for actors whose first and last block aren't neighbors: compensating more is
  /// safe.
  int maxBlockDistance = std::numeric_limits<int>::max();

  /// @brief Typical displacement for a unit value of each DoF in a block, positive. An entry a_ij
  /// adds |a_ij| s_i / s_j to the diagonal, so DoFs with different units are weighted alike.
  NdArray<Scalar, kMaxBlockSize> dofScales = {Scalar(1), Scalar(1), Scalar(1), Scalar(1)};
};

/// @brief Composite matrix structure to represent an actor matrix with interaction matrices, plus
/// what preconditioners need to know about the actor.
/// @tparam Scalar type
template <typename Scalar>
struct ActorPseudoMatrix {
  /// @brief Actor offset.
  int offset;

  /// @brief Actor matrix free of interaction
  AnyMatrixView<Scalar const> const& actorMatrix;

  /// @brief Vector of interaction matrices.
  /// @note It is possible that some interaction matrices do not interact with the actor matrix.
  std::vector<AnyInteractionMatrixViewInfo<Scalar const>> const& interactionMatrices;

  /// @brief Node positions of the actor, fixed during each nonlinear solve, so they may differ from
  /// the configuration at which the matrix is linearized. Empty for actors that provide none.
  /// @note Valid only during the constructor or @ref ActorPreconditioner::Update call that receives
  /// them. Their values may change in place between calls, so copy what must persist, and don't
  /// detect changes by address.
  NodePositionsView<Scalar> nodePositions = {};

  /// @brief How to compensate the interaction entries outside the actor matrix's sparsity pattern,
  /// for preconditioners that use @ref MissingSparsityPolicy::AddNearbyAbsToDiagonal.
  AddNearbyAbsToDiagonalParams<std::remove_const_t<Scalar>> addNearbyAbsToDiagonalParams = {};

  /// @brief Returns the number of rows in the matrix
  /// @return Integral value
  auto Rows() const {
    return GetNumRows(actorMatrix);
  }

  /// @brief Returns the number of columns in the matrix
  /// @return Integral value
  auto Cols() const {
    return GetNumCols(actorMatrix);
  }
};

} // namespace mochi
