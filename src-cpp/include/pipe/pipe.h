/*
 * todo list
 * 1. 如何dump出dag图出来
 * 2. 如何设计node 使得node能够自带多线程
 * 3. 如何更好的debug，node要如何表示出来
 */

#ifndef __PIPE_H__
#define __PIPE_H__
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <functional>
#include <future>
#include <iostream>
#include <mutex>
#include <queue>
#include <thread>
#include <unordered_set>
#include <vector>

#include "pool.h"

namespace unpipe {
class TaskNode {
 public:
  std::function<void()> func;
  std::string name;
  int dependencies{
      0};  // Default to 1 so that tasks aren't scheduled until made ready
  std::vector<std::shared_ptr<TaskNode>>
      subsequentTasks;  // Tasks that depend on this task
  TaskNode(std::function<void()> func, std::string node_name = "A")
      : func(func), name(node_name) {}
  void execute() { func(); };
};

class DAGScheduler {
 private:
  static void executeNode(
      const std::shared_ptr<TaskNode>& node,
      std::unordered_set<std::shared_ptr<TaskNode>>& visited_nodes,
      std::vector<std::future<void>>& futures) {
    if (visited_nodes.find(node) != visited_nodes.end()) {
      return;  // 避免重复执行相同节点
    }
    visited_nodes.insert(node);
    // 为每个节点启动一个线程
    std::future<void> fut =
        std::async(std::launch::async, [node]() { node->execute(); });
    futures.push_back(std::move(fut));
    for (auto& subsequent_node : node->subsequentTasks) {
      executeNode(subsequent_node, visited_nodes, futures);
    }
  }

 public:
  static void run(const std::vector<std::shared_ptr<TaskNode>>& start_nodes) {
    std::unordered_set<std::shared_ptr<TaskNode>> visited_nodes;
    std::vector<std::future<void>> futures;
    for (const auto& node : start_nodes) {
      executeNode(node, visited_nodes, futures);
    }
    // 等待所有任务完成
    for (auto& fut : futures) {
      fut.wait();
    }
  }

  static void run(const std::shared_ptr<TaskNode>& start_node) {
    run(std::vector<std::shared_ptr<TaskNode>>{start_node});
  }
};

class PoolDAGScheduler {
 private:
  // 这个函数用于计算DAG中的总任务数，决定线程池的大小
  static int countTasks(
      const std::shared_ptr<TaskNode>& node,
      std::unordered_set<std::shared_ptr<TaskNode>>& visited_nodes) {
    if (visited_nodes.find(node) != visited_nodes.end()) {
      return 0;
    }
    visited_nodes.insert(node);

    int count = 1;  // 当前节点
    for (auto& subsequent_node : node->subsequentTasks) {
      count += countTasks(subsequent_node, visited_nodes);
    }
    return count;
  }

  // 这个函数用于实际执行节点任务
  static void executeNode(
      const std::shared_ptr<TaskNode>& node,
      std::unordered_set<std::shared_ptr<TaskNode>>& visited_nodes,
      unpipe::ThreadPool& thread_pool,
      std::vector<std::future<void>>& futures) {
    if (visited_nodes.find(node) != visited_nodes.end()) {
      return;
    }
    visited_nodes.insert(node);

    // 将任务提交到线程池
    auto fut = thread_pool.enqueue([node]() { node->execute(); });
    futures.push_back(std::move(fut));

    for (auto& subsequent_node : node->subsequentTasks) {
      executeNode(subsequent_node, visited_nodes, thread_pool, futures);
    }
  }

 public:
  static void run(const std::vector<std::shared_ptr<TaskNode>>& start_nodes) {
    std::unordered_set<std::shared_ptr<TaskNode>> visited_nodes;
    int total_tasks = 0;

    // 首先，计算总任务数
    for (const auto& node : start_nodes) {
      total_tasks += countTasks(node, visited_nodes);
    }

    // 创建线程池，大小根据任务数量决定
    unpipe::ThreadPool thread_pool(total_tasks);
    std::vector<std::future<void>> futures;
    visited_nodes.clear();  // 清空访问记录，准备执行任务

    // 然后，执行每个起始节点
    for (const auto& node : start_nodes) {
      executeNode(node, visited_nodes, thread_pool, futures);
    }

    // 等待所有任务完成
    for (auto& fut : futures) {
      fut.wait();
    }
  }

  static void run(const std::shared_ptr<TaskNode>& start_node) {
    run(std::vector<std::shared_ptr<TaskNode>>{start_node});
  }
};

}  // namespace unpipe
#endif  // __PIPE_H__