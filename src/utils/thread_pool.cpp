#include "utils/thread_pool.h"

namespace factor_compute {

ThreadPool::ThreadPool(size_t thread_num)
{
  if (thread_num == 0) {
    thread_num = std::thread::hardware_concurrency();
    if (thread_num == 0) {
      thread_num = 1;
    }
  }

  workers_.reserve(thread_num);
  for (size_t index = 0; index < thread_num; ++index) {
    workers_.emplace_back(&ThreadPool::WorkerLoop, this);
  }
}

ThreadPool::~ThreadPool()
{
  {
    std::lock_guard<std::mutex> lock(mutex_);
    stopping_ = true;
  }
  task_cv_.notify_all();

  for (std::thread &worker : workers_) {
    if (worker.joinable()) {
      worker.join();
    }
  }
}

void ThreadPool::SubmitVoid(std::function<void()> task)
{
  Enqueue(
      [this, task = std::move(task)]() mutable
      {
        try {
          task();
        }
        catch (...) {
          RecordException(std::current_exception());
        }
      });
}

void ThreadPool::WaitAll()
{
  std::exception_ptr exception;
  {
    std::unique_lock<std::mutex> lock(mutex_);
    idle_cv_.wait(lock,
                  [this]() { return tasks_.empty() && active_tasks_ == 0; });
    exception = first_exception_;
    first_exception_ = nullptr;
  }

  if (exception) {
    std::rethrow_exception(exception);
  }
}

size_t ThreadPool::GetThreadNum() const
{
  std::lock_guard<std::mutex> lock(mutex_);
  return workers_.size();
}

size_t ThreadPool::PendingTasks() const
{
  std::lock_guard<std::mutex> lock(mutex_);
  return tasks_.size();
}

void ThreadPool::Enqueue(std::function<void()> task)
{
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (stopping_) {
      throw std::runtime_error("Submit on stopped ThreadPool");
    }
    tasks_.push(std::move(task));
  }
  task_cv_.notify_one();
}

void ThreadPool::WorkerLoop()
{
  while (true) {
    std::function<void()> task;
    {
      std::unique_lock<std::mutex> lock(mutex_);
      task_cv_.wait(lock, [this]() { return stopping_ || !tasks_.empty(); });

      if (stopping_ && tasks_.empty()) {
        return;
      }

      task = std::move(tasks_.front());
      tasks_.pop();
      ++active_tasks_;
    }

    task();

    {
      std::lock_guard<std::mutex> lock(mutex_);
      --active_tasks_;
      if (tasks_.empty() && active_tasks_ == 0) {
        idle_cv_.notify_all();
      }
    }
  }
}

void ThreadPool::RecordException(std::exception_ptr exception)
{
  std::lock_guard<std::mutex> lock(mutex_);
  if (!first_exception_) {
    first_exception_ = exception;
  }
}

}  // namespace factor_compute
