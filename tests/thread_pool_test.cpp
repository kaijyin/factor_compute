#include "utils/thread_pool.h"

#include <atomic>
#include <chrono>
#include <future>
#include <gtest/gtest.h>
#include <stdexcept>
#include <thread>
#include <vector>

using namespace factor_compute;

TEST(ThreadPoolTest, SubmitReturnsValue)
{
  ThreadPool pool(2);

  auto future = pool.Submit([]() { return 42; });

  EXPECT_EQ(future.get(), 42);
}

TEST(ThreadPoolTest, SubmitSupportsArguments)
{
  ThreadPool pool(2);

  auto future =
      pool.Submit([](int left, int right) { return left + right; }, 3, 4);

  EXPECT_EQ(future.get(), 7);
}

TEST(ThreadPoolTest, RunsManyTasks)
{
  ThreadPool pool(4);
  std::vector<std::future<int>> futures;

  for (int index = 0; index < 128; ++index) {
    futures.push_back(pool.Submit([index]() { return index * index; }));
  }

  for (int index = 0; index < 128; ++index) {
    EXPECT_EQ(futures[index].get(), index * index);
  }
}

TEST(ThreadPoolTest, WaitAllWaitsForVoidTasks)
{
  ThreadPool pool(4);
  std::atomic<int> counter{0};

  for (int index = 0; index < 256; ++index) {
    pool.SubmitVoid([&counter]()
                    { counter.fetch_add(1, std::memory_order_relaxed); });
  }

  pool.WaitAll();

  EXPECT_EQ(counter.load(), 256);
}

TEST(ThreadPoolTest, ExecutesConcurrently)
{
  ThreadPool pool(4);
  std::atomic<int> running{0};
  std::atomic<int> max_running{0};

  for (int index = 0; index < 64; ++index) {
    pool.SubmitVoid(
        [&]()
        {
          const int current =
              running.fetch_add(1, std::memory_order_relaxed) + 1;
          int previous = max_running.load(std::memory_order_relaxed);
          while (current > previous &&
                 !max_running.compare_exchange_weak(previous, current)) {
          }

          std::this_thread::sleep_for(std::chrono::milliseconds(2));
          running.fetch_sub(1, std::memory_order_relaxed);
        });
  }

  pool.WaitAll();

  EXPECT_GT(max_running.load(), 1);
}

TEST(ThreadPoolTest, FuturePropagatesTaskException)
{
  ThreadPool pool(2);

  auto future = pool.Submit([]() -> int { throw std::runtime_error("boom"); });

  EXPECT_THROW(static_cast<void>(future.get()), std::runtime_error);
}

TEST(ThreadPoolTest, WaitAllPropagatesVoidTaskException)
{
  ThreadPool pool(2);

  pool.SubmitVoid([]() { throw std::runtime_error("void boom"); });

  EXPECT_THROW(pool.WaitAll(), std::runtime_error);
}

TEST(ThreadPoolTest, ReportsThreadNum)
{
  ThreadPool pool(3);

  EXPECT_EQ(pool.GetThreadNum(), 3);
}
