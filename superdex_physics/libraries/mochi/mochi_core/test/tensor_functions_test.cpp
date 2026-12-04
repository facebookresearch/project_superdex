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
#include <mochi_core/utils/array_utils.h>
#include <mochi_core/utils/span.h>
#include <mochi_core/utils/task_scheduler.h>
#include <mochi_core/utils/time.h>

#include <gtest/gtest.h>

using namespace mochi;

static void TestParallelDot(bool singleThreadedMode) {
  int const numThreads = TaskScheduler::GetNumSupportedLogicalProcessors();
  TaskScheduler scheduler(numThreads);
  scheduler.SetGlobalSingleThreadedMode(singleThreadedMode);

  for (int numWorkers : {1, 2, numThreads, 2 * numThreads}) {
    EXPECT_GT(numWorkers, 0);
    TaskSemaphore sem1(numWorkers), sem2(numWorkers);
    auto areWorkersReady = [=](TimePoint timeoutTime) {
      sem1.Done();
      while (!sem1.IsDone() && (Timer::Now() < timeoutTime)) {
      }

      if (!sem1.IsDone()) {
        sem1.Add(1);
      } else {
        sem2.Done();
      }

      while (sem1.IsDone() && !sem2.IsDone()) {
      }
      return static_cast<bool>(sem1.IsDone());
    };

    // Overallocate to test ReduceNumWorkers except when exercising the single-worker fast path.
    krylov::ParallelDot<real> parDot(numWorkers == 1 ? 1 : numWorkers + 3);
    ParallelBarrier barrier(numWorkers);
    krylov::UsualDot dot = {};
    TaskSemaphore sem(numWorkers);
    ColumnVector<real> x(2 * numWorkers);
    ColumnVector<real> y(2 * numWorkers);
    // Weights that differ between workers, so that each worker must use the weights of its rows.
    ColumnVector<real> weights(2 * numWorkers);
    for (int r = 0; r < weights.Rows(); ++r) {
      weights[r] = real(1 + r % 3);
    }
    krylov::WeightedDot<real> const weightedDot{MakeConstSpan(weights)};
    auto const timeoutTime = Timer::Now() +
        TimeSpanFromSeconds(/* Large to increase likelihood of success */
                            0.01);
    for (int workerId = 0; workerId < numWorkers; ++workerId) {
      scheduler.AddTask("ParallelDot", [&, sem, parDot, barrier, workerId]() mutable {
        int const startRow = 2 * workerId;
        int const endRow = 2 * (workerId + 1);
        if (areWorkersReady(timeoutTime)) {
          parDot.ReduceNumWorkers(numWorkers, workerId == 0);
          for (int iter = 0; iter < 5; ++iter) {
            for (int r = startRow; r < endRow; ++r) {
              x[r] = 1_r;
              y[r] = real(iter);
            }
            auto result = parDot.Dot(dot, x, y, startRow, endRow, workerId);
            EXPECT_NEAR_EQ(static_cast<real>(2 * numWorkers * iter), result);
            auto const pair =
                parDot.DotPair(dot, x, x, weightedDot, x, y, startRow, endRow, workerId);
            EXPECT_NEAR_EQ(static_cast<real>(2 * numWorkers), pair[0]);
            EXPECT_NEAR_EQ(HSum(MakeConstSpan(weights)) * real(iter), pair[1]);
          }

          if (numWorkers > 1) {
            barrier.Wait();
            int const reducedNumWorkers = numWorkers - 1;
            if (workerId < reducedNumWorkers) {
              parDot.ReduceNumWorkers(reducedNumWorkers, workerId == 0);
              for (int r = startRow; r < endRow; ++r) {
                x[r] = 1_r;
                y[r] = 1_r;
              }
              auto result = parDot.Dot(dot, x, y, startRow, endRow, workerId);
              EXPECT_NEAR_EQ(static_cast<real>(2 * reducedNumWorkers), result);
            }
          }
        }
        sem.Done();
      });
    }
    sem.Wait();
  }
}

TEST_IF(MOCHI_HAS_THREADS, TensorFunctions, ParallelDot) {
  MOCHI_SKIP_IF_FEWER_PROCESSORS(2);
  TestParallelDot(/*singleThreadedMode*/ true);
  TestParallelDot(/*singleThreadedMode*/ false);
}

TEST(TensorFunctions, ParallelDotReducedToSingleWorker) {
  krylov::ParallelDot<real> parDot(2);
  parDot.ReduceNumWorkers(1, /*isMaster*/ true);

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
