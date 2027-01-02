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

#include <mochi_core/mochi_config.h>
#include <mochi_core/mochi_platform.h>
#include <mochi_core/utils/profile.h>
#include <mochi_core/utils/time.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <climits>
#include <cmath>
#include <functional>
#include <iterator>
#include <memory>
#include <string_view>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

// Forwards:
namespace marl {
class ConditionVariable;
class Event;
class Scheduler;
class lock;
class mutex;
class WaitGroup;
} // namespace marl

namespace mochi {

/**************************************************************************************************
  Synchronization primitives are available if you take a direct dependency on Marl and include the
  corresponding Marl headers. These work well in both threads and coroutines.
*/
using TaskConditionVariable = marl::ConditionVariable; // #include <marl/conditionvariable.h>
using TaskLock = marl::lock; // #include <marl/mutex.h>
using TaskMutex = marl::mutex; // #include <marl/mutex.h>
class TaskSemaphore; // See below

/**************************************************************************************************
  TaskScheduler:
    - Manages the execution of tasks across multiple threads. A "task" is simply a std::function.
    - Can be restricted to single-threaded execution for debugging.
    - Each task is called from a coroutine.
    - Tasks can schedule additional tasks.
    - Tasks can wait for other tasks (see WaitGroup) without blocking the worker threads.

  IMPLEMENTATION NOTE:
      This class is currently implemented using Marl, an open-source task scheduler. The
      implementation details are hidden in the corresponding cpp file to help reduce our dependence
      on third-party code. See: https://github.com/google/marl
*/
class TaskScheduler final {
  MOCHI_DECLARE_NO_COPY_NO_MOVE(TaskScheduler);

 public:
  using TaskFn = std::function<void()>;

  struct Config {
    Config();
    explicit Config(int numThreads) : numThreads(numThreads) {}

    // Number of threads to create. Can use all logical processors by default.
    int numThreads = 0;

    // Stack size for each fiber (coroutine). May be rounded up to next power-of-two.
    int fiberStackSize = 256 * 1024;
  };

  explicit TaskScheduler(int numThreads);
  explicit TaskScheduler(Config const& config = {});
  ~TaskScheduler();

  /**
    Get the number of independent CPU cores in this machine, capped to the maximum worker thread
    count supported by the task scheduler implementation. Always at least 1.
    On Linux, counts cores available through the calling thread's current CPU affinity. If kernel
    topology is unavailable, returns the available logical processor count instead. CPU-time quotas
    do not change the number of cores counted here.
  */
  static int GetNumSupportedPhysicalProcessors();

  /**
    Get the number of logical processors capped to the maximum worker thread count supported by the
    task scheduler implementation. Always at least 1, and 1 when worker threads cannot be created
    (e.g. WebAssembly builds without threads).
    This number may be greater than GetNumSupportedPhysicalProcessors() due to technologies like
    hyperthreading. On Linux, honors the calling thread's current CPU affinity, including cpuset
    restrictions.
  */
  static int GetNumSupportedLogicalProcessors();

  /**
    If there is a TaskScheduler bound to this thread, then get a pointer to it. Else return nullptr.
  */
  static TaskScheduler* TryGet();

  /**
    Assert that a TaskScheduler is already bound to this thread and return a reference to it.
  */
  static TaskScheduler& Get();

  /**
    Call once from each thread that uses the Scheduler API. Must be called before other API calls
    for the given thread. This sets up some static thread-local state. On Windows, static variables
    are not shared between DLLs. If you use TaskScheduler directly from multiple DLLs, then you may
    need to call BindthisThread() and UnbindThisThread() from your other DLLs as well, even through
    the same thread has already been bound. The internals are reference counted, so this is OK.
  */
  void BindThisThread();

  /**
    Call once for each thread that called BindThisThread().
    Must be called before the Scheduler is destroyed.
  */
  void UnbindThisThread();

  /**
    Return true if the calling thread is a @ref TaskScheduler worker thread.
  */
  [[nodiscard]] static bool IsCurrentThreadAWorker();

  /**
    Get the number of worker threads that this Scheduler was configured with, or zero if
    in single-threaded mode (either global or thread-local).
  */
  [[nodiscard]] int GetNumThreads() const;

  /**
    Get the number of other threads to which concurrent work could be scheduled.
    Returns zero if there are no workers, if the calling thread is the only worker thread, or if
    global or local single-threaded mode is enabled.
  */
  [[nodiscard]] int GetNumOtherThreads() const;

  /**
    Static function to get the number of threads. Returns 0 if there is no TaskScheduler.
  */
  [[nodiscard]] static int StaticGetNumThreads() {
    auto const* scheduler = TryGet();
    return scheduler ? scheduler->GetNumThreads() : 0;
  }

  /**
    Static function to get the number of other threads, not including the calling thread.
    Returns 0 if there is no TaskScheduler.
  */
  [[nodiscard]] static int StaticGetNumOtherThreads() {
    auto const* scheduler = TryGet();
    return scheduler ? scheduler->GetNumOtherThreads() : 0;
  }

  /**
    When forced into global single-threaded mode, all NEW tasks will execute on the same thread that
    schedules them. This does NOT affect existing tasks that have already been scheduled. Handy for
    debugging.
  */
  void SetGlobalSingleThreadedMode(bool singleThreaded);

  /**
    In local single-threaded mode, the calling thread runs each NEW task it schedules before the
    scheduling call returns. Use it to disable nested parallelism, e.g. in tasks that own the
    parallelization strategy. Binding and unbinding a TaskScheduler don't change the mode, so it
    may be enabled before the thread is bound.

    WARNING: The mode is thread-local, but Marl's unit of execution is a fiber. While a fiber in
    this mode is blocked, e.g. waiting for an incomplete TaskSemaphore or a TaskConditionVariable,
    its thread may run unrelated tasks, which inherit the mode. To wait for work that other threads
    can finish on their own, prefer spinning (see BusyWaitFor).

    Example:
      TaskScheduler::PushLocalSingleThreadedMode();
      DoSingleThreadedWork();
      TaskScheduler::PopLocalSingleThreadedMode();

    Prefer ScopedLocalSingleThreadedMode, which pops the mode when it goes out of scope.
  */
  static void PushLocalSingleThreadedMode();
  static void PopLocalSingleThreadedMode();

  /**
    Return true if the calling thread is in local single-thread mode.
  */
  [[nodiscard]] static bool IsLocalSingleThreaded();

  /**
    Schedule a function to be called on an available thread/fiber. If you need to wait for
    completion, then you can use your own TaskSemaphore inside the function. In local
    single-threaded mode, the function is called before AddTask returns, so it must not wait for
    anything the caller does afterwards, and its exceptions propagate to the caller.

    PERFORMANCE: The per-task overhead is significant. You may want to call the function directly
    instead of adding a task if there are no other threads that could perform the work concurrently.
    See GetNumOtherThreads.
  */
  template <typename FN>
  void AddTask(std::string_view debugNameStringLiteral, FN&& fn);

  /**
    Schedule a function to be called on an available thread/fiber. You can use the provided
    TaskSemaphore to wait for completion. In local single-threaded mode, the function is called
    before AddTask returns, so it must not wait for anything the caller does afterwards, and its
    exceptions propagate to the caller.

    PERFORMANCE: The per-task overhead is significant. You may want to call the function directly
    instead of adding a task if there are no other threads that could perform the work concurrently.
    See GetNumOtherThreads.
  */
  template <typename FN>
  void AddTask(TaskSemaphore const& sem, std::string_view debugNameStringLiteral, FN&& fn);

  /**
    Add a task like AddTask, with no profiling overhead. Used to implement parallel algorithms that
    handle the profiling labels for themselves.
  */
  void AddTaskNoProfile(TaskFn&& fn);

  /**
    Add a task like AddTask, with verbose profiling. Used to implement parallel algorithms that
    handle the other verbosity levels for themselves.
  */
  void AddTaskVerboseProfile(std::string_view debugNameStringLiteral, TaskFn&& fn);

  /**
    Add a task to pool of up to 'targetWorkers' workers that are ready to start executing it
    immediately. If fewer than 'minWorkers' are available, no tasks are scheduled. 'targetWorkers'
    must greater than or equal to 'minWorkers'. The return is the number of scheduled tasks. The
    counter of the TaskSemaphore is increased by the same amount as the number of scheduled tasks.

    EXAMPLE:
    TaskSemaphore sem;
    auto task = [sem](int workerIdx, int numWorkers) {
      ScopedLocalSingleThreadedMode const singleThreaded;
      // Do work in local single-threaded mode.
      sem.Done();
    }
    int minWorkers = 1;
    int targetWorkers = 10;
    int scheduledTasks = scheduler.BatchEnqueueOnAvailableWorkers(sem, std::move(task), minWorkers,
          targetWorkers, false);
    sem.Wait();
    bool success = (scheduledTasks > 0) ? true : false;
  */
  using BatchTaskFn = std::function<void(int, int)>;
  int BatchEnqueueOnAvailableWorkers(
      TaskSemaphore const& sem,
      BatchTaskFn&& task,
      int minWorkers,
      int targetWorkers,
      bool includeSelf);

  /**
    Schedule dummy tasks to wake up more worker threads. Workers will then enter the spin-for-work
    state and have the opportunity to steal tasks from other worker(s). Does nothing if
    GetNumOtherThreads() is zero.
  */
  void TryToWakeUpMoreWorkers(int numWorkers, TimeSpan dummyTaskDuration = TimeSpanFromSeconds(0));

 private:
  static thread_local TaskScheduler* s_currentScheduler;
  static thread_local int s_currentSchedulerRefCount;
  static thread_local bool s_marlAlreadyBound;
  static thread_local bool s_isCurrentThreadAWorker;
  static thread_local int s_localSingleThreadedCount;
  marl::Scheduler* _marl = nullptr;
  std::atomic<bool> _isGlobalSingleThreaded{false};
  std::atomic<uint64_t> _profileTaskCounter{0};
};

/**************************************************************************************************
  Enables local single-threaded mode (see TaskScheduler::PushLocalSingleThreadedMode) for the
  lifetime of this object, if 'enabled'.

  Example:
    ScopedLocalSingleThreadedMode const singleThreaded;
    DoSingleThreadedWork();
*/
class [[nodiscard]] ScopedLocalSingleThreadedMode final {
  MOCHI_DECLARE_NO_COPY_NO_MOVE(ScopedLocalSingleThreadedMode);

 public:
  explicit ScopedLocalSingleThreadedMode(bool enabled = true) : _enabled(enabled) {
    if (_enabled) {
      TaskScheduler::PushLocalSingleThreadedMode();
    }
  }

  ~ScopedLocalSingleThreadedMode() {
    if (_enabled) {
      TaskScheduler::PopLocalSingleThreadedMode();
    }
  }

 private:
  bool const _enabled;
};

/**************************************************************************************************
  Profiling

  The TaskScheduler is designed to handle a huge number of tiny tasks. As such, it is possible for
  the overhead of detailed profile scopes to adversely affect performance when the profiling tool is
  connected. This may lead to incorrect conclusions about the efficiency of concurrent algorithms,
  so you can adjust the verbosity as needed.

    MOCHI_TASK_PROFILE_VERBOSITY_NONE:
      Zero overhead. Zero info unless the task has its own profile scopes.

    MOCHI_TASK_PROFILE_VERBOSITY_LOW:
      All tasks will have the label "RunTask" to ensure that they are visible in the tool.
      There will be no way to tell which task it was unless the task has its own profile scopes.

    MOCHI_TASK_PROFILE_VERBOSITY_HIGH:
      Every task will have a descriptive label in the form "RunTask NAME (ID)". The name lets you
      know what it is and the ID lets you match it to the corresponding "AddTask NAME (ID)" scope.
      This is nice for debugging but significantly degrades performance when the profiling tool is
      connected.
*/
#define MOCHI_TASK_PROFILE_VERBOSITY_NONE 0
#define MOCHI_TASK_PROFILE_VERBOSITY_LOW 1
#define MOCHI_TASK_PROFILE_VERBOSITY_HIGH 2

#ifndef MOCHI_TASK_PROFILE_VERBOSITY
#define MOCHI_TASK_PROFILE_VERBOSITY MOCHI_TASK_PROFILE_VERBOSITY_LOW
#endif

/**************************************************************************************************
  TaskSemaphore is a synchronization primitive that holds an internal counter that can be
  incremented, decremented and waited on until it reaches 0 (like a semaphore). TaskSemaphore can be
  used as a simple mechanism for waiting for a number of concurrently executing tasks to complete.
  See marl::WaitGroup: https://github.com/google/marl

  WARNING:
      Copies share one reference-counted counter, which lives as long as any copy, so pass a
      TaskSemaphore to lambdas BY VALUE. A lambda may capture one by reference only if:
      - it calls Done() only on an object that outlives the call, such as its own copy: Wait() can
        return as soon as the count reaches zero, while Done() is still waking the waiters;
      - and the semaphore outlives the lambda's uses of it. For example, a task scheduled on the
        semaphore with Schedule or AddTask may capture it by reference to schedule more tasks on
        it, if the function that owns the semaphore waits on it before destroying it: that wait
        cannot return while the task's code is still running.

  Example:
      TaskSemaphore sem(1);
      scheduler.AddTask("DoWork", [sem]() { // BY VALUE, as Wait() can return while Done() runs
        // Do work
        sem.Done();
      });
      sem.Wait();
*/
class TaskSemaphore {
 public:
  // Constructs the semaphore with a zero count.
  TaskSemaphore() noexcept = default;

  // Constructs the semaphore with the specified initial count.
  explicit TaskSemaphore(int initialCount);

  // Shares the counter of other, creating it if needed. noexcept because std::function stores a
  // callable inline only if copying or moving it cannot throw, so failing to allocate the counter
  // terminates.
  TaskSemaphore(TaskSemaphore const& other) noexcept;

  // Takes the counter of other, leaving other like a default-constructed semaphore. Relaxed, as no
  // other thread may use other while it is moved from.
  TaskSemaphore(TaskSemaphore&& other) noexcept
      : _data(other._data.load(std::memory_order_relaxed)) {
    other._data.store(nullptr, std::memory_order_relaxed);
  }

  MOCHI_DECLARE_NO_ASSIGN(TaskSemaphore);
  ~TaskSemaphore();

  // Increments the internal counter by count.
  void Add(int count = 1) const;

  // Decrements the internal counter by numTasksDone. Returns true if the internal counter reaches
  // zero.
  bool Done(int numTasksDone = 1) const;

  // Return true if the internal counter is already zero.
  bool IsDone() const;

  // Blocks until the internal counter reaches zero.
  void Wait() const;

  // Blocks until the internal counter reaches zero, then returns true.
  // If it takes longer than the specified duration, then it will give up and return false.
  bool WaitFor(TimeSpan duration) const;

 private:
  struct Data;

  Data* GetOrCreateData() const;

  // Creates the shared state for GetOrCreateData. Out of line, as allocating and constructing the
  // state dwarfs a call: callers that inline GetOrCreateData then inline only its null check.
  MOCHI_NO_INLINE Data* CreateData() const;

  // Shared by copies. Created by a non-zero initial count or the first Add, Done or copy, so that a
  // semaphore that is never counted or shared allocates nothing.
  mutable std::atomic<Data*> _data{nullptr};
};

/**************************************************************************************************
  Utility Functions

    If a TaskScheduler is bound to the current thread, then they will use it. Otherwise, they fall
    back on single-threaded implementations to ensure they are valid to use in any context.
*/

// Add a task to call a function. If you need to wait for completion, you can use your own
// TaskSemaphore inside the function.
//
// WARNING: The function will be called IMMEDIATELY if a TaskScheduler is not bound to this thread,
// or if the TaskScheduler has no other threads that could perform the work concurrently. If you
// have a task that must be scheduled to avoid deadlocks, then use TaskScheduler::AddTask directly,
// but not in local single-threaded mode, where it calls the function immediately too.
template <typename FN>
void Schedule(std::string_view debugNameStringLiteral, FN&& fn);

// Add a task to call a function. You can use the provided TaskSemaphore to wait for completion.
//
// WARNING: The function will be called IMMEDIATELY if a TaskScheduler is not bound to this thread,
// or if the TaskScheduler has no other threads that could perform the work concurrently. If you
// have a task that must be scheduled to avoid deadlocks, then use TaskScheduler::AddTask directly,
// but not in local single-threaded mode, where it calls the function immediately too.
template <typename FN>
void Schedule(TaskSemaphore const& sem, std::string_view debugNameStringLiteral, FN&& fn);

// Call fn(i) for each i in [0, n) without waiting, like n calls to Schedule(sem, ...). The indices
// share tasks, which suits items too cheap to pay for a task each. The tasks may call fn
// concurrently. The caller may change or destroy fn once ScheduleForN returns.
//
// WARNING: fn(i) must not wait for a later index or for anything the caller does after the call. A
// task may call fn on several indices, one after another, in increasing order. Like Schedule,
// ScheduleForN calls fn IMMEDIATELY, on every index in order, if no TaskScheduler is bound to this
// thread or it has no other threads.
template <typename FN>
void ScheduleForN(
    TaskSemaphore const& sem,
    std::string_view debugNameStringLiteral,
    int n,
    FN&& fn);

// Call fn(item) for each item in items, like ScheduleForN calls fn(i) for each index. The caller
// may change or destroy items and fn once ScheduleForEach returns.
template <typename ContainerT, typename FN>
void ScheduleForEach(
    TaskSemaphore const& sem,
    std::string_view debugNameStringLiteral,
    ContainerT const& items,
    FN&& fn);

// Call fn(item) like ScheduleForEach, for each item in items for which pred(item) returns true. The
// calling thread calls pred on each item once, before ScheduleForEachIf returns. The caller may
// change or destroy items, pred and fn once ScheduleForEachIf returns.
template <typename ContainerT, typename PredT, typename FN>
void ScheduleForEachIf(
    TaskSemaphore const& sem,
    std::string_view debugNameStringLiteral,
    ContainerT const& items,
    PredT const& pred,
    FN&& fn);

/**
  Subdivide a range of indices into one or more sub-ranges. Then, calls forRange(subRangeBegin,
  subRangeEnd) one or more time. If it distributes work to any async tasks, then it will wait for
  completion before returning. Thus the operation is synchronous, from the caller's perspective.

  If each call is very expensive then set minPerTask to 1 to indicate it is OK to give each index
  its own sub-range. If each call is very cheap, then set minPerTask to a larger value to reduce
  overhead.

  The calling thread runs the last sub-range itself. Callers may rely on this, e.g. to keep work on
  the calling thread. It then runs every sub-range no worker has started, so it waits only for
  sub-ranges already in progress.
*/
template <typename FN>
void ParallelForRange(
    [[maybe_unused]] std::string_view debugName,
    int globalRangeBegin,
    int globalRangeEnd,
    int minPerTask,
    int maxPerTask,
    FN const& forRange);

/**
  Calls forEach(i) for each i in the half-open range [0, n). If it distributes work to any async
  tasks, then it will wait for completion before returning. Thus the operation is synchronous, from
  the caller's perspective.

  If each call is very expensive then set minPerTask to 1 to indicate it is OK to give each index
  its own sub-range. If each call is very cheap, then set minPerTask to a larger value to reduce
  overhead.

  The calling thread runs the sub-range containing index n - 1. Callers may rely on this, e.g. to
  keep work on the calling thread. It then runs every sub-range no worker has started.

  Example:
    ParallelForN("DoSomething", 100, 1, [](int i) { DoSomething(i); });

  Equivalent To:
    for (int i = 0; i < 100; ++i) {
      DoSomething(i);
    }
*/
template <typename FN>
void ParallelForN(
    std::string_view debugNameStringLiteral,
    int n,
    int minPerTask,
    FN const& forEach);

/**
  Calls forEach(container[i]) for each element of the container, which must support random access
  (e.g. Span, std::vector, std::array, etc...). If it distributes work to any async tasks, then it
  will wait for completion before returning. Thus the operation is synchronous, from the caller's
  perspective.

  If each call is very expensive then set minPerTask to 1 to indicate it is OK to give each index
  its own sub-range. If each call is very cheap, then set minPerTask to a larger value to reduce
  overhead.

  Example:
    std::vector<MyClass> vec;
    ParallelForEach("DoSomething", vec, 1, [](MyClass& x) { DoSomething(x); });

  Equivalent To:
    for (auto&& x : container) {
      DoSomething(x);
    }
*/
template <typename ContainerT, typename FN>
void ParallelForEach(
    std::string_view debugNameStringLiteral,
    ContainerT&& container,
    int minPerTask,
    FN const& forEach);

/**
  Similar to ParallelForEach with a single container (see above), but this overload takes a
  std::tuple of references to containers. This provides a convenient way to iterate over multiple
  containers at the same time. They must all have equal size.

  Example:
    std::vector<MyClass> vec1;
    std::vector<int> vec2;
    ParallelForEach(
        "DoSomething", std::tie(vec1, vec2), 1, [](MyClass& x, int& y) { DoSomething(x, y); });

  Example Equivalent To:
    for (int i = 0; i < std::size(vec1); ++i) {
      DoSomething(vec1[i], vec2[i]);
    }
*/
template <typename FN, typename... ContainerT>
void ParallelForEach(
    std::string_view debugNameStringLiteral,
    std::tuple<ContainerT&...> containerTuple,
    int minPerTask,
    FN const& forEach);

/**
  Simple parallel merge sort. Use it just like std::sort.

  Example:
    ParallelSort(std::begin(myData), std::end(myData), optionalCompare);

  Notes:
    The maximum number of async tasks is 2^taskDepthCoutdown.
    The default value should be sufficient to avoid oversubscription.
    If we need something faster in the future, then consider PARADIS or other third-party solutions.

*/
template <class Iter, class Less = std::less<>>
void ParallelSort(
    Iter begin,
    Iter end,
    Less comp = Less{},
    int taskDepthCoutdown = (TaskScheduler::StaticGetNumThreads() > 0)
        ? static_cast<int>(std::log2(TaskScheduler::StaticGetNumThreads()))
        : 0);

/**
  Busy wait until a condition is met. It is a busy wait in the sense that the worker does NOT yield
  to Mochi's task scheduler, but it may yield to the OS scheduler to prevent starvation of non-Mochi
  tasks. It is meant to be used in concurrent parallel algorithms that involve sequential steps.
*/
template <class Predicate>
void BusyWaitFor(Predicate&& condition, TimeSpan yieldPeriod = TimeSpanFromSeconds(1e-3));

/**************************************************************************************************
  ParallelExchange is a synchronization primitive for the workers of a parallel algorithm with
  sequential steps. In each exchange, every worker hands a value to all the others and waits for
  theirs.

  WARNINGS:
    - Workers busy-wait for each other. It's the responsibility of the caller to ensure each worker
      is allocated to a different thread (which can be accomplished through
      TaskScheduler::BatchEnqueueOnAvailableWorkers) to prevent deadlocks.
    - Each worker must own a COPY (not a reference) of the exchange, use it for all its exchanges,
      and pass its own index.
*/
template <typename T>
class ParallelExchange final {
 public:
  ParallelExchange() = delete;
  ~ParallelExchange() = default;
  ParallelExchange(ParallelExchange const&) = default;
  ParallelExchange(ParallelExchange&&) = default;
  MOCHI_DECLARE_NO_ASSIGN(ParallelExchange);

  explicit ParallelExchange(int numWorkers) : _numWorkers(numWorkers) {
    MOCHI_ASSERT_VERBOSE(_numWorkers > 0, "Number of workers must be positive.");
    if (_numWorkers > 1) {
      _mailboxes.reset(new Mailbox[_numWorkers]);
    }
  }

  // Keep only the first workers. All of them must call this before their first exchange.
  void ReduceNumWorkers(int numWorkers) {
    MOCHI_ASSERT_VERBOSE(
        numWorkers > 0 && numWorkers <= _numWorkers, "Invalid new number of workers.");
    MOCHI_ASSERT_VERBOSE(_phase == 0, "The exchange is already in use.");
    _numWorkers = numWorkers;
  }

  // Call fn with the value of every worker, in the order of the workers, as soon as each of them
  // has started this exchange.
  template <typename Fn>
  void Exchange(int workerIdx, T const& value, Fn&& fn) const {
    MOCHI_ASSERT_VERBOSE(workerIdx >= 0 && workerIdx < _numWorkers, "Invalid worker index.");
    ++_phase;
    if (_numWorkers == 1) {
      fn(value);
      return;
    }

    auto& own = _mailboxes[workerIdx];
    own.values[_phase % 2] = value;
    own.phase.store(_phase, std::memory_order_release);
    for (int i = 0; i < _numWorkers; ++i) {
      auto const& mailbox = _mailboxes[i];
      BusyWaitFor([&] { return mailbox.phase.load(std::memory_order_acquire) >= _phase; });
      fn(mailbox.values[_phase % 2]);
    }
  }

 private:
  // Written by a single worker, and alone in its cache line, so that no two workers ever write to
  // the same one.
  struct MOCHI_CONSERVATIVE_CACHE_ALIGN Mailbox {
    std::atomic<uint64_t> phase = 0; // Number of exchanges that the worker has started.

    // The values of its last two exchanges. It may start one while others still read its value of
    // the previous one, but not of the one before, because they have all started the previous one.
    std::array<T, 2> values = {};
  };

  int _numWorkers = {};
  std::shared_ptr<Mailbox[]> _mailboxes;
  mutable uint64_t _phase = 0;
};

/**************************************************************************************************
  ParallelBarrier is a synchronization primitive that enables multiple workers to run concurrently a
  parallel algorithm that involves sequential steps. Each worker runs until it reaches a barrier
  point in the code. The barrier represents the end of one phase of work. When a worker reaches a
  barrier, it waits until all workers reach the same barrier point.

  WARNINGS: See ParallelExchange.

  EXAMPLE:
      ParallelBarrier barrier(5);
      for (int workerId = 0; workerId < 5; ++workerId) {
        scheduler.AddTask("ParallelBarrier", [barrier, workerId]() { // Capture barrier BY VALUE
          // Do work
          barrier.Wait(workerId);
          // Do more work
          for (int iter = 0; iter < 100; ++iter) {
            barrier.Wait(workerId);
            // Do more work
          }
        });
      }
*/
class ParallelBarrier final {
 public:
  explicit ParallelBarrier(int numWorkers) : _exchange(numWorkers) {}

  // Reduce the number of workers that use the parallel barrier. All of them must call this before
  // their first wait.
  void ReduceNumWorkers(int numWorkers) {
    _exchange.ReduceNumWorkers(numWorkers);
  }

  void Wait(int workerIdx) const {
    _exchange.Exchange(workerIdx, {}, [](NoValue) {});
  }

 private:
  struct NoValue {};
  ParallelExchange<NoValue> _exchange;
};

} // namespace mochi

#include "task_scheduler_inl.h"
