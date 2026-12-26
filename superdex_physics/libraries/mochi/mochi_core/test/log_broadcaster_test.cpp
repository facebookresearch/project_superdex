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

#include <mochi_core/utils/dynamic_array.h>
#include <mochi_core/utils/log_broadcaster.h>

#include <mochi_core/test/mochi_test_helpers.h>
#include <mochi_core/test/wait_until.h>
#include <mochi_core/utils/defer.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <future>
#include <memory>
#include <string>
#include <thread>
#include <utility>

using namespace mochi;

namespace {

// Replaces the main logging function for the lifetime of the object.
class ScopedLogCallback {
 public:
  explicit ScopedLogCallback(LogFn fn) : _prevFn{GetLogCallback()} {
    SetLogCallback(std::move(fn));
  }
  ~ScopedLogCallback() {
    SetLogCallback(_prevFn);
  }
  ScopedLogCallback(ScopedLogCallback const&) = delete;
  ScopedLogCallback& operator=(ScopedLogCallback const&) = delete;

 private:
  LogFn _prevFn;
};

} // namespace

// Returns a logging function that appends "<name>: <message>" to events.
static LogFn RecordAs(DynamicArray<std::string>& events, std::string name) {
  return [&events, name = std::move(name)](LogChannel, char const* message, char const*, int) {
    events.push_back(name + ": " + message);
  };
}

TEST(LogBroadcaster, AllCallbacksRunBeforeMainCallback) {
  DynamicArray<std::string> events;
  ScopedLogCallback const mainLog{RecordAs(events, "main")};

  auto const first = AddLogBroadcastCallback(RecordAs(events, "first"));
  auto const second = AddLogBroadcastCallback(RecordAs(events, "second"));
  MOCHI_DEFER(RemoveLogBroadcastCallback(first));
  MOCHI_DEFER(RemoveLogBroadcastCallback(second));

  Log(LogChannel::Info, "msg", __FILE__, __LINE__, /*newline*/ false);

  ASSERT_FALSE(events.empty());
  EXPECT_EQ(events.back(), "main: msg");
  events.pop_back();
  std::ranges::sort(events);
  DynamicArray<std::string> const expected{"first: msg", "second: msg"};
  EXPECT_EQ(events, expected);
}

TEST(LogBroadcaster, CallbackReceivesMessageDetails) {
  ScopedLogCallback const mainLog{[](LogChannel, char const*, char const*, int) {}};

  LogChannel receivedChannel = LogChannel::Count;
  std::string receivedMessage, receivedFile;
  int receivedLine = 0;
  auto const handle = AddLogBroadcastCallback(
      [&](LogChannel channel, char const* message, char const* file, int line) {
        receivedChannel = channel;
        receivedMessage = message;
        receivedFile = file;
        receivedLine = line;
      });
  MOCHI_DEFER(RemoveLogBroadcastCallback(handle));

  int const expectedLine = __LINE__ + 1;
  MOCHI_LOG_WARNING("Value %d", 7);

  EXPECT_EQ(receivedChannel, LogChannel::Warning);
  EXPECT_EQ(receivedMessage, "Value 7\n");
  EXPECT_EQ(receivedFile, __FILE__);
  EXPECT_EQ(receivedLine, expectedLine);
}

TEST(LogBroadcaster, ReplacingMainCallbackDoesNotAffectBroadcast) {
  DynamicArray<std::string> events;
  auto const handle = AddLogBroadcastCallback(RecordAs(events, "broadcast"));
  MOCHI_DEFER(RemoveLogBroadcastCallback(handle));

  ScopedLogCallback const mainLog{RecordAs(events, "main")};
  Log(LogChannel::Info, "msg", __FILE__, __LINE__, /*newline*/ false);

  DynamicArray<std::string> const expected{"broadcast: msg", "main: msg"};
  EXPECT_EQ(events, expected);
}

TEST(LogBroadcaster, RemoveStopsDelivery) {
  DynamicArray<std::string> events;
  ScopedLogCallback const mainLog{RecordAs(events, "main")};

  auto const removed = AddLogBroadcastCallback(RecordAs(events, "removed"));
  auto const kept = AddLogBroadcastCallback(RecordAs(events, "kept"));
  MOCHI_DEFER(RemoveLogBroadcastCallback(kept));

  RemoveLogBroadcastCallback(removed);
  RemoveLogBroadcastCallback(removed); // Already removed: ignored
  RemoveLogBroadcastCallback({}); // Invalid: ignored
  Log(LogChannel::Info, "msg", __FILE__, __LINE__, /*newline*/ false);

  DynamicArray<std::string> const expected{"kept: msg", "main: msg"};
  EXPECT_EQ(events, expected);
}

TEST(LogBroadcaster, EmptyCallbackIsNotAdded) {
  EXPECT_EQ(AddLogBroadcastCallback({}).value, 0u);
}

TEST(LogBroadcaster, AllOfManyCallbacksReceiveMessage) {
  ScopedLogCallback const mainLog{[](LogChannel, char const*, char const*, int) {}};

  // More callbacks than the broadcaster keeps on the stack for each message.
  constexpr int kNumCallbacks = 40;
  DynamicArray<int> callCounts(kNumCallbacks, 0);
  DynamicArray<LogBroadcastHandle> handles;
  handles.reserve(kNumCallbacks);
  for (int i = 0; i < kNumCallbacks; ++i) {
    handles.push_back(AddLogBroadcastCallback(
        [&callCounts, i](LogChannel, char const*, char const*, int) { ++callCounts[i]; }));
  }
  MOCHI_DEFER({
    for (auto const handle : handles) {
      RemoveLogBroadcastCallback(handle);
    }
  });

  Log(LogChannel::Info, "msg", __FILE__, __LINE__, /*newline*/ false);

  EXPECT_EQ(callCounts, DynamicArray<int>(kNumCallbacks, 1));
}

TEST_IF(MOCHI_HAS_THREADS, LogBroadcaster, RemoveWaitsForCallbackOnAnotherThread) {
  std::atomic<int> mainCount{0};
  ScopedLogCallback const mainLog{[&](LogChannel, char const*, char const*, int) { ++mainCount; }};

  std::promise<void> entered;
  std::promise<void> release;
  std::shared_future<void> const mayReturn = release.get_future().share();
  std::atomic<bool> isFirstCall{true};
  std::atomic<bool> removeReturned{false};
  std::atomic<bool> ranAfterRemoveReturned{false};
  auto const handle = AddLogBroadcastCallback([&](LogChannel, char const*, char const*, int) {
    if (isFirstCall.exchange(false)) {
      // Stay inside the first invocation until Remove has been called while it runs.
      entered.set_value();
      mayReturn.wait();
    }
    if (removeReturned) {
      ranAfterRemoveReturned = true;
    }
  });

  std::atomic<bool> stopLogging{false};
  std::thread logger{[&]() {
    while (!stopLogging) {
      Log(LogChannel::Info, "msg", __FILE__, __LINE__, /*newline*/ false);
    }
  }};

  entered.get_future().wait();
  auto removal = std::async(std::launch::async, [&] {
    RemoveLogBroadcastCallback(handle);
    removeReturned = true;
  });
  // Without waiting for the blocked invocation, Remove would return well within this time.
  EXPECT_EQ(removal.wait_for(std::chrono::milliseconds(50)), std::future_status::timeout);
  release.set_value();
  removal.get();

  // Let the logger keep going so that a late callback would be observed.
  int const countAfterRemove = mainCount;
  EXPECT_TRUE(test::WaitUntil([&] { return mainCount >= countAfterRemove + 100; }));
  stopLogging = true;
  logger.join();

  EXPECT_FALSE(ranAfterRemoveReturned);
}

TEST_IF(MOCHI_HAS_THREADS, LogBroadcaster, CallbacksRunConcurrentlyOnDifferentThreads) {
  ScopedLogCallback const mainLog{[](LogChannel, char const*, char const*, int) {}};

  std::atomic<int> callbacksInside{0};
  std::atomic<int> callbacksThatSawBoth{0};
  auto const handle = AddLogBroadcastCallback([&](LogChannel, char const*, char const*, int) {
    ++callbacksInside;
    // If callbacks were serialized, the other thread could never enter while this one waits.
    if (test::WaitUntil([&] { return callbacksInside == 2; }, 10.0f, false)) {
      ++callbacksThatSawBoth;
    }
  });
  MOCHI_DEFER(RemoveLogBroadcastCallback(handle));

  auto const logOnce = [] { Log(LogChannel::Info, "msg", __FILE__, __LINE__, /*newline*/ false); };
  std::thread first{logOnce};
  std::thread second{logOnce};
  first.join();
  second.join();

  EXPECT_EQ(callbacksThatSawBoth, 2);
}

TEST(LogBroadcaster, CallbackCanAddAnotherCallback) {
  DynamicArray<std::string> events;
  ScopedLogCallback const mainLog{[](LogChannel, char const*, char const*, int) {}};

  LogBroadcastHandle added;
  auto const adder = AddLogBroadcastCallback([&](LogChannel, char const*, char const*, int) {
    if (added.value == 0) {
      added = AddLogBroadcastCallback(RecordAs(events, "added"));
    }
  });
  MOCHI_DEFER(RemoveLogBroadcastCallback(adder));
  MOCHI_DEFER(RemoveLogBroadcastCallback(added));

  Log(LogChannel::Info, "first", __FILE__, __LINE__, /*newline*/ false);
  Log(LogChannel::Info, "second", __FILE__, __LINE__, /*newline*/ false);

  DynamicArray<std::string> const expected{"added: second"};
  EXPECT_EQ(events, expected);
}

TEST(LogBroadcaster, RemoveDestroysCallback) {
  auto state = std::make_shared<int>(0);
  std::weak_ptr<int> const weakState = state;
  auto const handle = AddLogBroadcastCallback(
      [state = std::move(state)](LogChannel, char const*, char const*, int) { ++*state; });

  RemoveLogBroadcastCallback(handle);

  EXPECT_TRUE(weakState.expired());
}
