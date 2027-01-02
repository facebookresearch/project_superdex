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

#include <mochi_core/linear_algebra/krylov/tools/tensor_functions.h>
#include <mochi_core/linear_algebra/matrix.h>
#include <mochi_core/test/mochi_test_helpers.h>
#include <mochi_core/utils/dynamic_array.h>
#include <mochi_core/utils/span.h>

#include <gtest/gtest.h>

#include <thread>

using namespace mochi;

TEST_IF(MOCHI_HAS_THREADS, TensorFunctions, ParallelDot) {
  for (int numWorkers : {1, 2, 4}) {
    // Overallocate to test ReduceNumWorkers except when exercising the single-worker fast path.
    krylov::ParallelDot<real> const parDot(numWorkers == 1 ? 1 : numWorkers + 3);
    krylov::UsualDot const dot = {};
    // Values and weights that differ between workers, so that each worker must use those of its
    // rows and add the results of all the others.
    ColumnVector<real> x(2 * numWorkers);
    ColumnVector<real> y(2 * numWorkers);
    ColumnVector<real> weights(2 * numWorkers);
    real xSum = 0_r;
    real xNormSqr = 0_r;
    real xWeightedSum = 0_r;
    for (int r = 0; r < x.Rows(); ++r) {
      x[r] = real(1 + r);
      weights[r] = real(1 + r % 3);
      xSum += x[r];
      xNormSqr += x[r] * x[r];
      xWeightedSum += weights[r] * x[r];
    }
    krylov::WeightedDot<real> const weightedDot{MakeConstSpan(weights)};
    auto const runWorker = [&](int workerIdx) {
      auto workerParDot = parDot;
      workerParDot.ReduceNumWorkers(numWorkers);
      int const startRow = 2 * workerIdx;
      int const endRow = 2 * (workerIdx + 1);
      for (int iter = 0; iter < 5; ++iter) {
        for (int r = startRow; r < endRow; ++r) {
          y[r] = real(iter);
        }
        auto const result = workerParDot.Dot(dot, x, y, startRow, endRow, workerIdx);
        EXPECT_NEAR_EQ(xSum * real(iter), result);
        auto const pair =
            workerParDot.DotPair(dot, x, x, weightedDot, x, y, startRow, endRow, workerIdx);
        EXPECT_NEAR_EQ(xNormSqr, pair[0]);
        EXPECT_NEAR_EQ(xWeightedSum * real(iter), pair[1]);
      }
    };

    DynamicArray<std::thread> threads;
    for (int workerIdx = 1; workerIdx < numWorkers; ++workerIdx) {
      threads.emplace_back(runWorker, workerIdx);
    }
    runWorker(0);
    for (auto& thread : threads) {
      thread.join();
    }
  }
}

TEST(TensorFunctions, ParallelDotReducedToSingleWorker) {
  krylov::ParallelDot<real> parDot(2);
  parDot.ReduceNumWorkers(1);

  krylov::UsualDot dot = {};
  ColumnVector<real> const x = {{2_r, 3_r}};
  ColumnVector<real> const y = {{4_r, 5_r}};

  EXPECT_NEAR_EQ(23_r, parDot.Dot(dot, x, y, 0, 2, 0));

  // On rows [1, 2), with and without weights.
  ColumnVector<real> const weights = {{1_r, 2_r}};
  krylov::WeightedDot<real> const weightedDot{MakeConstSpan(weights)};
  krylov::WeightedDot<real> const unweightedDot = {};
  EXPECT_NEAR_EQ(30_r, parDot.Dot(weightedDot, x, y, 1, 2, 0));
  EXPECT_NEAR_EQ(15_r, parDot.Dot(unweightedDot, x, y, 1, 2, 0));
}
