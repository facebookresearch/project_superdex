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

#include "task_scheduler.h" // Reverse include for Intellisense

#include <mochi_core/utils/basic_utils.h>
#include <mochi_core/utils/defer.h>
#include <mochi_core/utils/dynamic_array.h>

#include <algorithm>
#include <functional>
#include <iterator>
#include <optional>
#include <string_view>
#include <thread>
#include <tuple>
#include <type_traits>
#include <utility>

namespace mochi {

/**************************************************************************************************
  TaskScheduler
*/

template <typename FN>
MOCHI_FORCE_INLINE void TaskScheduler::AddTask(
    [[maybe_unused]] std::string_view debugNameStringLiteral,
    FN&& fn) {
#if MOCHI_TASK_PROFILE_VERBOSITY == MOCHI_TASK_PROFILE_VERBOSITY_HIGH
  AddTaskVerboseProfile(debugNameStringLiteral, std::forward<FN>(fn));
#elif MOCHI_TASK_PROFILE_VERBOSITY == MOCHI_TASK_PROFILE_VERBOSITY_LOW
  AddTaskNoProfile([fn = std::forward<FN>(fn)]() mutable {
    MOCHI_PROFILE_SCOPE_N("RunTask");
    fn();
  });
#else
  AddTaskNoProfile(TaskFn{std::forward<FN>(fn)});
#endif
}

template <typename FN>
MOCHI_FORCE_INLINE void TaskScheduler::AddTask(
    TaskSemaphore const& sem,
    [[maybe_unused]] std::string_view debugNameStringLiteral,
    FN&& fn) {
  sem.Add(1);
#if MOCHI_TASK_PROFILE_VERBOSITY == MOCHI_TASK_PROFILE_VERBOSITY_HIGH
  AddTaskVerboseProfile(debugNameStringLiteral, [sem = sem, fn = std::forward<FN>(fn)]() mutable {
    MOCHI_DEFER(sem.Done());
    fn();
  });
#else
  AddTaskNoProfile([sem = sem, fn = std::forward<FN>(fn)]() mutable {
#if MOCHI_TASK_PROFILE_VERBOSITY != MOCHI_TASK_PROFILE_VERBOSITY_NONE
    MOCHI_PROFILE_SCOPE_N("RunTask");
#endif
    MOCHI_DEFER(sem.Done());
    fn();
  });
#endif
}

/**************************************************************************************************
  Utility Functions
*/

template <typename FN>
MOCHI_FORCE_INLINE void Schedule(std::string_view debugNameStringLiteral, FN&& fn) {
  auto* scheduler = TaskScheduler::TryGet();
  if (scheduler && (scheduler->GetNumOtherThreads() > 0)) {
    scheduler->AddTask(debugNameStringLiteral, std::forward<FN>(fn));
  } else { // Single threaded fallback
#if MOCHI_TASK_PROFILE_VERBOSITY == MOCHI_TASK_PROFILE_VERBOSITY_HIGH
    MOCHI_PROFILE_SCOPE();
    MOCHI_PROFILE_LABEL(debugNameStringLiteral);
#endif
    fn();
  }
}

template <typename FN>
MOCHI_FORCE_INLINE void
Schedule(TaskSemaphore const& sem, std::string_view debugNameStringLiteral, FN&& fn) {
  auto* scheduler = TaskScheduler::TryGet();
  if (scheduler && (scheduler->GetNumOtherThreads() > 0)) {
    scheduler->AddTask(sem, debugNameStringLiteral, std::forward<FN>(fn));
  } else { // Single threaded fallback
#if MOCHI_TASK_PROFILE_VERBOSITY == MOCHI_TASK_PROFILE_VERBOSITY_HIGH
    MOCHI_PROFILE_SCOPE();
    MOCHI_PROFILE_LABEL(debugNameStringLiteral);
#endif
    fn();
  }
}

namespace details {
// Claim state of one ParallelForRange call, shared by the calling thread and its tasks.
struct ParallelForClaims {
  explicit ParallelForClaims(int numUnfinished) : unfinished(numUnfinished) {}
  TaskSemaphore const unfinished;
  std::atomic<int> next{0};
};

// Indices [0, count) that any number of threads claim in increasing order until none is left,
// calling forEach on each. They count as one unit on `done` until all of them finish: whichever
// thread finishes last destroys forEach, then signals `done`, so nothing touches forEach once
// `done` reaches zero.
template <typename FN>
class IndexClaims {
 public:
  // Adds the unit to the caller's semaphore.
  template <typename F>
  IndexClaims(F&& forEach, int count, TaskSemaphore const& done)
      : _forEach(std::in_place, std::forward<F>(forEach)),
        _count(count),
        _unfinished(count),
        _done(done) {
    MOCHI_ASSERT_VERBOSE(count > 0, "No indices to claim.");
    _done.Add();
  }

  void RunUnclaimed() {
    int numRun = 0;
    for (int i = _next.fetch_add(1, std::memory_order_relaxed); i < _count;
         i = _next.fetch_add(1, std::memory_order_relaxed)) {
      (*_forEach)(i);
      ++numRun;
    }

    if (numRun > 0 && _unfinished.fetch_sub(numRun, std::memory_order_acq_rel) == numRun) {
      _forEach.reset();
      _done.Done();
    }
  }

 private:
  // Const, so that a mutable lambda, whose concurrent calls would race on its captures, fails to
  // compile.
  std::optional<FN const> _forEach;
  int const _count;
  std::atomic<int> _next{0};
  std::atomic<int> _unfinished;
  TaskSemaphore const _done;
};

// Adds numTasks tasks made in place by makeTask(), which no one waits for. Each task must own the
// state it claims from and claim until nothing is left, since one that starts after everything is
// claimed, possibly after the caller returns, still makes a failing claim. Taking a factory rather
// than the state and a claim loop keeps batch tasks to their one capture, so they fit
// std::function's small buffer on some standard libraries (e.g. libc++).
template <typename MakeTaskT>
void AddClaimingTasks(
    TaskScheduler& scheduler,
    [[maybe_unused]] std::string_view debugNameStringLiteral,
    MakeTaskT const& makeTask,
    int numTasks) {
  for (int t = 0; t < numTasks; ++t) {
#if MOCHI_TASK_PROFILE_VERBOSITY == MOCHI_TASK_PROFILE_VERBOSITY_HIGH
    // TaskScheduler will wrap our std::function in another one, which will add custom formatted
    // profile labels.
    scheduler.AddTask(debugNameStringLiteral, makeTask());
#else
    scheduler.AddTaskNoProfile([task = makeTask()]() {
#if MOCHI_TASK_PROFILE_VERBOSITY == MOCHI_TASK_PROFILE_VERBOSITY_LOW
      MOCHI_PROFILE_SCOPE_N("RunTask");
#endif
      task();
    });
#endif
  }
}

// Calls fn(i) for each i in [0, n) through tasks that claim the indices, one per other thread plus
// one for the caller's own worker if it runs on one, since that worker runs tasks while the caller
// waits.
template <typename FN>
void AddIndexClaimingTasks(
    TaskScheduler& scheduler,
    int numOtherThreads,
    TaskSemaphore const& sem,
    std::string_view debugNameStringLiteral,
    int n,
    FN&& fn) {
  MOCHI_ASSERT_VERBOSE(numOtherThreads > 0, "No other threads to share the indices with.");
  int const maxTasks = numOtherThreads + (TaskScheduler::IsCurrentThreadAWorker() ? 1 : 0);
  auto const claims = std::make_shared<IndexClaims<std::decay_t<FN>>>(std::forward<FN>(fn), n, sem);

  // Each task copies claims into a non-const capture, so converting the task to a TaskFn moves the
  // copy instead of copying it again.
  mochi::details::AddClaimingTasks(
      scheduler,
      debugNameStringLiteral,
      [&claims]() { return [claims = claims]() { claims->RunUnclaimed(); }; },
      Min(n, maxTasks));
}
} // namespace details

template <typename FN>
void ScheduleForN(
    TaskSemaphore const& sem,
    std::string_view debugNameStringLiteral,
    int n,
    FN&& fn) {
  MOCHI_ASSERT_VERBOSE(n >= 0, "Negative count.");
  if (n == 0) {
    return;
  }

  auto* scheduler = TaskScheduler::TryGet();
  int const numOtherThreads = scheduler ? scheduler->GetNumOtherThreads() : 0;
  if (numOtherThreads == 0) { // Single threaded fallback
#if MOCHI_TASK_PROFILE_VERBOSITY == MOCHI_TASK_PROFILE_VERBOSITY_HIGH
    MOCHI_PROFILE_SCOPE();
    MOCHI_PROFILE_LABEL(debugNameStringLiteral);
#endif
    for (int i = 0; i < n; ++i) {
      fn(i);
    }
    return;
  }

  mochi::details::AddIndexClaimingTasks(
      *scheduler, numOtherThreads, sem, debugNameStringLiteral, n, std::forward<FN>(fn));
}

template <typename ContainerT, typename FN>
MOCHI_FORCE_INLINE void ScheduleForEach(
    TaskSemaphore const& sem,
    std::string_view debugNameStringLiteral,
    ContainerT const& items,
    FN&& fn) {
  ScheduleForEachIf(
      sem,
      debugNameStringLiteral,
      items,
      [](auto const& /*item*/) MOCHI_FORCE_INLINE_LAMBDA { return true; },
      std::forward<FN>(fn));
}

template <typename ContainerT, typename PredT, typename FN>
void ScheduleForEachIf(
    TaskSemaphore const& sem,
    std::string_view debugNameStringLiteral,
    ContainerT const& items,
    PredT const& pred,
    FN&& fn) {
  auto const last = std::end(items);
  auto first = std::find_if(std::begin(items), last, pred);
  if (first == last) {
    return;
  }

  auto* scheduler = TaskScheduler::TryGet();
  int const numOtherThreads = scheduler ? scheduler->GetNumOtherThreads() : 0;
  if (numOtherThreads == 0) { // Single threaded fallback
#if MOCHI_TASK_PROFILE_VERBOSITY == MOCHI_TASK_PROFILE_VERBOSITY_HIGH
    MOCHI_PROFILE_SCOPE();
    MOCHI_PROFILE_LABEL(debugNameStringLiteral);
#endif
    fn(*first);
    for (++first; first != last; ++first) {
      if (pred(*first)) {
        fn(*first);
      }
    }
    return;
  }

  // Taking pred instead of a filtered range lets this copy reserve upfront and still call pred once
  // per item.
  DynamicArray<typename std::iterator_traits<decltype(first)>::value_type> copies;
  copies.reserve(static_cast<size_t>(std::distance(first, last)));
  copies.push_back(*first);
  std::copy_if(std::next(first), last, std::back_inserter(copies), pred);

  int const n = isize(copies);
  mochi::details::AddIndexClaimingTasks(
      *scheduler,
      numOtherThreads,
      sem,
      debugNameStringLiteral,
      n,
      [fn = std::forward<FN>(fn), copies = std::move(copies)](int i)
          MOCHI_FORCE_INLINE_LAMBDA { fn(copies[i]); });
}

template <typename FN>
void ParallelForRange(
    std::string_view debugName,
    int globalRangeBegin,
    int globalRangeEnd,
    int minPerTask,
    int maxPerTask,
    FN const& forRange) {
#if MOCHI_TASK_PROFILE_VERBOSITY == MOCHI_TASK_PROFILE_VERBOSITY_HIGH
  MOCHI_PROFILE_SCOPE();
  MOCHI_PROFILE_LABEL_2("ParallelFor ", debugName);
#endif

  MOCHI_ASSERT_VERBOSE(globalRangeEnd >= globalRangeBegin, "Invalid range.");
  MOCHI_ASSERT_VERBOSE(minPerTask > 0, "Non-positive minPerTask.");
  MOCHI_ASSERT_VERBOSE(maxPerTask >= minPerTask, "maxPerTask below minPerTask.");
  auto* scheduler = TaskScheduler::TryGet();
  int numOtherThreads = scheduler ? scheduler->GetNumOtherThreads() : 0;
  if (numOtherThreads == 0) {
    // Single threaded fallback
    forRange(globalRangeBegin, globalRangeEnd);
    return;
  }

  // We have to decide how to subdivide the index range into sub-ranges. If all threads are idle and
  // all callbacks are equally fast, then the optimal subdivision would split the work evenly with
  // one sub-range per thread. However, some threads may already be busy or some callbacks may take
  // longer than others. In that case, an even subdivision would be sub-optimal because we could
  // end up waiting for one sub-range long after the others finish.
  //
  // Therefore, let's shoot for two sub-ranges per thread as a general target, unless we are forced
  // to do otherwise by minPerTask, maxPerTask, or count.
  int count = globalRangeEnd - globalRangeBegin;
  int numThreads = numOtherThreads + 1; // +1 for the current thread
  int const numSubRangesTarget = Min(count, 2 * numThreads);
  int const numPerSubRange =
      numSubRangesTarget ? Clamp(count / numSubRangesTarget, minPerTask, maxPerTask) : count;

  // Split off every sub-range except the last one, which this thread will handle, and add one task
  // for each of up to numClaimableSubRanges other threads. Each task claims unclaimed sub-ranges
  // until none is left. After its own sub-range, this thread claims and handles the rest too, so it
  // never waits for a busy or sleeping worker to start one. A task that starts after every
  // sub-range is claimed does nothing, so it never touches forRange after this call returns. The
  // tasks keep the claim state alive until they finish.
  int const numClaimableSubRanges = numPerSubRange ? (count - 1) / numPerSubRange : 0;
  int const numTasks = Min(numClaimableSubRanges, numOtherThreads);

  // Unlike IndexClaims, which counts a thread's finished indices once it runs out of indices,
  // claimRanges signals each sub-range as soon as it finishes, because this thread waits right
  // after its own claims. Each claimer also reads forRange and the bounds from its own copy of
  // claimRanges rather than from the shared state, which every claim writes.
  std::shared_ptr<mochi::details::ParallelForClaims> claims;
  auto claimRanges = [&forRange, globalRangeBegin, numPerSubRange, numClaimableSubRanges](
                         mochi::details::ParallelForClaims& state) {
    while (true) {
      int const range = state.next.fetch_add(1, std::memory_order_relaxed);
      if (range >= numClaimableSubRanges) {
        return;
      }
      int const localRangeBegin = globalRangeBegin + range * numPerSubRange;
      forRange(localRangeBegin, localRangeBegin + numPerSubRange);
      state.unfinished.Done();
    }
  };
  if (numTasks > 0) {
    claims = std::make_shared<mochi::details::ParallelForClaims>(numClaimableSubRanges);
#if MOCHI_TASK_PROFILE_VERBOSITY == MOCHI_TASK_PROFILE_VERBOSITY_HIGH
    MOCHI_PROFILE_DESCRIPTION_F(
        "%d items, %d sub-ranges, %d tasks", count, numClaimableSubRanges + 1, numTasks);
#endif
    mochi::details::AddClaimingTasks(
        *scheduler,
        debugName,
        [&claimRanges, &claims]() { return [claimRanges, claims]() { claimRanges(*claims); }; },
        numTasks);
  }

  // If the user sets minPerTask to 1, then each item is probably quite expensive to compute. In
  // such cases, we really want each task to be processed in parallel on different worker threads.
  // Unfortunately, marl's task scheduling algorithm sometimes doubles them up on a single thread.
  // Hacky work-around: schedule dummy jobs to wake up more worker threads. They will then enter
  // the spin-for-work state and have the opportunity to steal work from the doubled up thread(s).
  // Waking more than numOtherThreads - numTasks threads cost more than it saved in benchmarks.
  if (minPerTask == 1) {
    scheduler->TryToWakeUpMoreWorkers(
        Min(numClaimableSubRanges / 2, numOtherThreads - numTasks)); // Wake up more workers please
  }

  // Since this is a blocking call, we might as well do part of the work here.
  {
#if MOCHI_TASK_PROFILE_VERBOSITY == MOCHI_TASK_PROFILE_VERBOSITY_HIGH
    MOCHI_PROFILE_SCOPE();
    MOCHI_PROFILE_LABEL(debugName);
#elif MOCHI_TASK_PROFILE_VERBOSITY == MOCHI_TASK_PROFILE_VERBOSITY_LOW
    MOCHI_PROFILE_SCOPE_N("RunTask");
#endif
    forRange(globalRangeBegin + numClaimableSubRanges * numPerSubRange, globalRangeEnd);
    if (numTasks > 0) {
      claimRanges(*claims);
    }
  }

  if (numTasks > 0) {
    claims->unfinished.Wait();
  }
}

template <typename FN>
MOCHI_FORCE_INLINE void
ParallelForN(std::string_view debugNameStringLiteral, int n, int minPerTask, FN const& forEach) {
  ParallelForRange(
      debugNameStringLiteral, 0, n, minPerTask, INT_MAX, [&](int rangeBegin, int rangeEnd) {
        for (int i = rangeBegin; i < rangeEnd; ++i) {
          forEach(i);
        }
      });
}

template <typename ContainerT, typename FN>
MOCHI_FORCE_INLINE void ParallelForEach(
    std::string_view debugNameStringLiteral,
    ContainerT&& container,
    int minPerTask,
    FN const& forEach) {
  ParallelForRange(
      debugNameStringLiteral,
      0,
      static_cast<int>(std::size(container)),
      minPerTask,
      INT_MAX,
      [&](int rangeBegin, int rangeEnd) {
        for (int i = rangeBegin; i < rangeEnd; ++i) {
          forEach(container[i]);
        }
      });
}

template <typename FN, typename... ContainerT>
MOCHI_FORCE_INLINE void ParallelForEach(
    std::string_view debugNameStringLiteral,
    std::tuple<ContainerT&...> containerTuple,
    int minPerTask,
    FN const& forEach) {
  size_t const itemCount = std::size(std::get<0>(containerTuple));
#if MOCHI_ASSERT_ENABLED
  auto checkSizes = [itemCount](ContainerT&... container) {
    MOCHI_ASSERT(((std::size(container) == itemCount) && ... && true), "Container size mismatch");
  };
  std::apply(checkSizes, containerTuple);
#endif // MOCHI_ASSERT_ENABLED
  ParallelForRange(
      debugNameStringLiteral,
      0,
      static_cast<int>(itemCount),
      minPerTask,
      INT_MAX,
      [&](int rangeBegin, int rangeEnd) {
        for (int i = rangeBegin; i < rangeEnd; ++i) {
          auto callForEach = [i, &forEach](ContainerT&... container) { forEach(container[i]...); };
          std::apply(callForEach, containerTuple);
        }
      });
}

template <class Iter, class Less>
inline void ParallelSort(Iter begin, Iter end, Less comp, int taskDepthCoutdown) {
  auto len = std::distance(begin, end);
  if ((len <= 256) || (taskDepthCoutdown == 0)) {
    // Do the rest single-threaded
    std::sort(begin, end, comp);
  } else {
    // Divide and conquer
    Iter middle = std::next(begin, len / 2);
    TaskSemaphore sem;
    Schedule(sem, "MergeSort", [=]() { ParallelSort(begin, middle, comp, taskDepthCoutdown - 1); });
    ParallelSort(middle, end, comp, taskDepthCoutdown - 1);
    sem.Wait();
    std::inplace_merge(begin, middle, end, comp);
  }
}

template <class Predicate>
MOCHI_FORCE_INLINE void BusyWaitFor(Predicate&& condition, TimeSpan yieldPeriod) {
  if (condition()) {
    return; // Without reading the clock.
  }

  Timer timer;
  do {
    if (timer.GetElapsed() >= yieldPeriod) {
      std::this_thread::yield();
      timer.Reset();
    }
    MOCHI_NOP_50();
  } while (!condition());
}

} // namespace mochi
