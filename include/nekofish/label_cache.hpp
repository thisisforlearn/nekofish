// Copyright (C) 2026 Vaibhav - nekofish. GPL-3.0-only. See LICENSE.
#pragma once
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <unordered_map>

namespace nekofish {

// Thread-safe bounded cache of Stockfish labels keyed by board hash
// (Board::hash(): pieces + castling + capturable-ep + side to move).
// Duplicate positions (frequent in opening phases across thousands of
// elite games) reuse the first computed cp instead of re-searching.
// Honest caveat (audit M8): a depth-limited label is not a pure
// function of position -- TT warmth makes same-depth searches return
// slightly different cp (±10-20cp noise) -- so a reused label is one
// valid depth-limited sample for that position, frozen by whichever
// worker computed it first. 64-bit hash collisions are treated like
// TT collisions in chess engines (negligible probability, documented).
//
// Eviction: at capacity, the oldest-eighth (iteration order) is
// erased so the hot opening set survives capacity cycles.
// Capacity 0 disables the cache entirely.
class LabelCache {
 public:
  explicit LabelCache(std::size_t maxEntries);
  LabelCache(const LabelCache&) = delete;
  LabelCache& operator=(const LabelCache&) = delete;

  bool lookup(std::uint64_t hash, int& cpOut) const;
  void store(std::uint64_t hash, int cp);

  // Single-flight API (audit H3/M4): begin() atomically checks the
  // cache AND reserves the slot. Exactly one worker gets Compute for a
  // given position hash; concurrent duplicates get InFlight (retry
  // briefly, then compute as fallback) instead of duplicating a
  // depth-12 search. store() publishes + clears the reservation;
  // release() abandons it (on compute failure) without a value.
  enum class BeginResult { Hit, Compute, InFlight };
  BeginResult begin(std::uint64_t hash, int& cpOut);
  void release(std::uint64_t hash);
  std::size_t size() const;
  void clear();
  std::uint64_t hits() const { return hits_.load(std::memory_order_relaxed); }
  std::uint64_t misses() const { return misses_.load(std::memory_order_relaxed); }
  std::uint64_t stores() const { return stores_.load(std::memory_order_relaxed); }

 private:
  const std::size_t maxEntries_;
  mutable std::mutex mutex_;
  mutable std::unordered_map<std::uint64_t, int> map_;
  std::unordered_map<std::uint64_t, char> inFlight_;  // guarded by mutex_
  mutable std::atomic<std::uint64_t> hits_{0};
  mutable std::atomic<std::uint64_t> misses_{0};
  std::atomic<std::uint64_t> stores_{0};
};

}  // namespace nekofish
