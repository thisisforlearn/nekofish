// Copyright (C) 2026 Vaibhav - nekofish. GPL-3.0-only. See LICENSE.
#include "nekofish/game_scheduler.hpp"

#include <chrono>
#include <thread>
#include <utility>

namespace nekofish {

GameScheduler::GameScheduler(int workers, std::size_t perWorkerCapacity,
                             const std::atomic<bool>* abortFlag)
    : workers_(workers > 0 ? workers : 1),
      capacity_(perWorkerCapacity == 0 ? 1 : perWorkerCapacity),
      abortFlag_(abortFlag),
      queues_(static_cast<std::size_t>(workers_)) {}

int GameScheduler::nextWorkerForGame() {
  const int n = nextWorker_.fetch_add(1, std::memory_order_relaxed);
  return n % workers_;
}

bool GameScheduler::push(int worker, ScheduledJob&& job) {
  if (worker < 0 || worker >= workers_) return false;
  const auto aborted = [&]() {
    return abortFlag_ != nullptr && abortFlag_->load(std::memory_order_relaxed);
  };
  // Fast path: the owning worker's queue (game affinity -- TT locality).
  // Audit H1 (R3): if that queue is FULL (slow worker / hard positions),
  // spill to the least-loaded worker queue instead of blocking the
  // producer while every other worker drains idle. Affinity is a
  // preference, not a correctness requirement.
  for (;;) {
    {
      WorkerQueue& q = queues_[static_cast<std::size_t>(worker)];
      std::unique_lock<std::mutex> lock(q.mutex);
      if (q.closed) return false;
      if (aborted()) return false;
      if (q.queue.size() < capacity_) {
        q.queue.push_back(std::move(job));
        lock.unlock();
        q.notEmpty.notify_one();
        return true;
      }
      if (!spillEnabled_) {
        // Strict affinity: block on the OWNER queue only (backpressure
        // preserves TT locality; producer stalls instead of scattering).
        q.notFull.wait_for(lock, std::chrono::milliseconds(200));
        continue;
      }
    }
    // Owner full: find any worker with free capacity.
    int spill = -1;
    std::size_t bestSize = capacity_;
    for (int i = 0; i < workers_; ++i) {
      if (i == worker) continue;
      WorkerQueue& cand = queues_[static_cast<std::size_t>(i)];
      std::lock_guard<std::mutex> lock(cand.mutex);
      if (cand.closed) continue;
      if (cand.queue.size() < bestSize) {
        bestSize = cand.queue.size();
        spill = i;
      }
    }
    if (spill >= 0) {
      WorkerQueue& q = queues_[static_cast<std::size_t>(spill)];
      std::unique_lock<std::mutex> lock(q.mutex);
      if (!q.closed && !aborted() && q.queue.size() < capacity_) {
        job.worker = spill;
        q.queue.push_back(std::move(job));
        lock.unlock();
        q.notEmpty.notify_one();
        return true;
      }
    }
    if (aborted()) return false;
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
}

bool GameScheduler::pop(int worker, ScheduledJob& out) {
  if (worker < 0 || worker >= workers_) return false;
  WorkerQueue& q = queues_[static_cast<std::size_t>(worker)];
  std::unique_lock<std::mutex> lock(q.mutex);
  for (;;) {
    if (abortFlag_ != nullptr && abortFlag_->load(std::memory_order_relaxed)) {
      return false;  // abort discards queued work (by design)
    }
    if (!q.queue.empty()) {
      out = std::move(q.queue.front());
      q.queue.pop_front();
      lock.unlock();
      q.notFull.notify_one();
      return true;
    }
    if (q.closed) return false;
    q.notEmpty.wait_for(lock, std::chrono::milliseconds(200));
  }
}

void GameScheduler::closeAll() {
  for (auto& q : queues_) {
    {
      std::lock_guard<std::mutex> lock(q.mutex);
      q.closed = true;
    }
    q.notEmpty.notify_all();
    q.notFull.notify_all();
  }
}

}  // namespace nekofish
