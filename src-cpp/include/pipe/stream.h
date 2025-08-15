#ifndef UTILS_STREAM_H
#define UTILS_STREAM_H
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <functional>
#include <future>
#include <iostream>
#include <mutex>
#include <queue>
#include <thread>
#include <vector>
namespace unpipe {
// 这两个之间的区别还是要好好看看
template <typename T>
class ProducerConsumerQueue {
 private:
  std::queue<T> queue_;
  std::mutex mtx_;
  std::condition_variable cond_;
  const size_t max_size_;
  bool is_finished_ = false;

 public:
  ProducerConsumerQueue(size_t max_size) : max_size_(max_size) {}
  void produce(const T& item) {
    std::unique_lock<std::mutex> lock(mtx_);
    cond_.wait(lock,
               [this] { return queue_.size() < max_size_ || is_finished_; });
    if (is_finished_) return;
    queue_.push(item);
    cond_.notify_all();
  }
  bool consume(T& item) {
    std::unique_lock<std::mutex> lock(mtx_);
    cond_.wait(lock, [this] { return !queue_.empty() || is_finished_; });
    if (queue_.empty() && is_finished_) return false;
    item = queue_.front();
    queue_.pop();
    cond_.notify_all();
    return true;
  }
  void markFinished() {
    std::unique_lock<std::mutex> lock(mtx_);
    is_finished_ = true;
    cond_.notify_all();
  }
};

template <typename T>
class ZeroCopyProducerConsumerQueue {
 private:
  std::queue<T> queue_;
  std::mutex mtx_;
  std::condition_variable cond_;
  const size_t max_size_;
  bool is_finished_ = false;

 public:
  ZeroCopyProducerConsumerQueue(size_t max_size) : max_size_(max_size) {}

  void produce(T&& item) {
    std::unique_lock<std::mutex> lock(mtx_);
    cond_.wait(lock,
               [this] { return queue_.size() < max_size_ || is_finished_; });
    if (is_finished_) return;
    queue_.emplace(std::move(item));
    cond_.notify_all();
  }

  bool consume(T& item) {
    std::unique_lock<std::mutex> lock(mtx_);
    cond_.wait(lock, [this] { return !queue_.empty() || is_finished_; });
    if (queue_.empty() && is_finished_) return false;
    item = std::move(queue_.front());
    queue_.pop();
    cond_.notify_all();
    return true;
  }

  void markFinished() {
    std::unique_lock<std::mutex> lock(mtx_);
    is_finished_ = true;
    cond_.notify_all();
  }
};
template <typename Task, typename Func, typename... Args>
void producer(ProducerConsumerQueue<Task>& queue, Task task, Func&& func,
              Args&&... args) {
  func(task, std::forward<Args>(args)...);
  queue.produce(task);
}

template <typename Task, typename Func, typename... Args>
void consumer(ProducerConsumerQueue<Task>& queue, Func&& func, Args&&... args) {
  Task task;
  while (queue.consume(task)) {
    func(task, std::forward<Args>(args)...);
  }
}

}  // namespace unpipe

#endif  // UTILS_STREAM_H