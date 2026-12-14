// Copyright (C) 2026 Vaibhav - nekofish. GPL-3.0-only. See LICENSE.
#pragma once
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <vector>

namespace nekofish {

struct ScheduledJob {
  std::string fen;
  int result_stm = 0;
  int ply = 0;
  bool is_val = false;
  std::uint64_t seq = 0;
  int worker = 0;  // owning worker index (game affinity)
  std::uint64_t hash = 0;  // Board::hash() at enqueue time (label cache key)
};

// Per-worker bounded queues with round-robin GAME assignment.
// All positions of one game go to ONE worker queue, so that worker's
// Stockfish process sees consecutive positions from the same game:
// its transposition table stays warm across positions (the big
// quality-identical speed lever -- random job stealing destroys TT
// locality). Abort-aware: waits poll an external abort flag every
// 200ms and fail fast when set, matching BoundedQueue semantics.
class GameScheduler {
 public:
  GameScheduler(int workers, std::size_t perWorkerCapacity,
                const std::atomic<bool>* abortFlag);
  GameScheduler(const GameScheduler&) = delete;
  GameScheduler& operator=(const GameScheduler&) = delete;

  // Round-robin worker for the next game (0..workers-1).
  int nextWorkerForGame();
  // Bounded push to one worker's queue. False when closed/aborted.
  bool push(int worker, ScheduledJob&& job);
  // Bounded pop from one worker's queue. False when closed+empty or
  // aborted (queued work is discarded on abort, by design).
  bool pop(int worker, ScheduledJob& out);
  void closeAll();
  int workers() const { return workers_; }
  // Spill-over (default ON): when the owning worker's queue is full,
  // push to the least-loaded worker instead of blocking the producer.
  // Strict mode (spill off): push blocks on the OWNER queue only --
  // preserves per-game TT locality at the cost of head-of-line blocking
  // when one worker's games are all hard positions. Set before use.
  void setSpillEnabled(bool enabled) { spillEnabled_ = enabled; }

 private:
  struct WorkerQueue {
    mutable std::mutex mutex;
    std::condition_variable notEmpty;
    std::condition_variable notFull;
    std::deque<ScheduledJob> queue;
    bool closed = false;
  };
  const int workers_;
  const std::size_t capacity_;
  bool spillEnabled_ = true;
  const std::atomic<bool>* abortFlag_;
  std::atomic<int> nextWorker_{0};
  std::vector<WorkerQueue> queues_;
};

}  // namespace nekofish
