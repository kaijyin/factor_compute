#pragma once

#include <condition_variable>
#include <cstddef>
#include <exception>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <queue>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace factor_compute {

class ThreadPool {
public:
  explicit ThreadPool(size_t thread_num = 0);
  ~ThreadPool();

  ThreadPool(const ThreadPool &) = delete;
  ThreadPool &operator=(const ThreadPool &) = delete;
  ThreadPool(ThreadPool &&) = delete;
  ThreadPool &operator=(ThreadPool &&) = delete;

  template <typename F, typename... Args>
  auto Submit(F &&function, Args &&...args)
      -> std::future<std::invoke_result_t<F, Args...>>
  {
    using ReturnType = std::invoke_result_t<F, Args...>;

    auto task = std::make_shared<std::packaged_task<ReturnType()>>(
        std::bind(std::forward<F>(function), std::forward<Args>(args)...));
    auto future = task->get_future();

    Enqueue([task]() { (*task)(); });
    return future;
  }

  void SubmitVoid(std::function<void()> task);
  void WaitAll();

  size_t GetThreadNum() const;
  size_t PendingTasks() const;

private:
  void Enqueue(std::function<void()> task);
  void WorkerLoop();
  void RecordException(std::exception_ptr exception);

  std::vector<std::thread> workers_;
  std::queue<std::function<void()>> tasks_;

  mutable std::mutex mutex_;
  std::condition_variable task_cv_;
  std::condition_variable idle_cv_;

  bool stopping_ = false;
  size_t active_tasks_ = 0;
  std::exception_ptr first_exception_;
};

}  // namespace factor_compute
