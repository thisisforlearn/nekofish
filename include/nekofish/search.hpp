// Copyright (C) 2026 Vaibhav - nekofish. GPL-3.0-only. See LICENSE.
#pragma once
#include <atomic>
#include <cstdint>
#include <string>
#include <vector>
#include "nekofish/board.hpp"
#include "nekofish/nnue.hpp"

namespace nekofish {

struct SearchLimits {
  int depth = 0;             // 0 = unlimited (use time)
  std::uint64_t nodes = 0;   // 0 = unlimited
  std::int64_t movetimeMs = 0;
  std::int64_t wtimeMs = 0, btimeMs = 0, wincMs = 0, bincMs = 0;
  int movestogo = 0;
  bool infinite = false;
};

// Transposition-table entry (flag: 0 exact, 1 lower bound, 2 upper bound).
// Defined here so Searcher can OWN a persistent TT across go() calls
// (audit M1: wiping it every call cost ~1M-entry zeroing per move).
struct TtEntry {
  std::uint64_t key = 0;
  int score = 0;
  int depth = 0;
  std::uint8_t flag = 0;
  Move best = Move::none();
  bool valid = false;
};

struct SearchInfo {
  Move best = Move::none();
  int scoreCp = 0;
  int depthReached = 0;
  std::uint64_t nodes = 0;
  std::int64_t elapsedMs = 0;
  std::string pvLineUci;
};

class Searcher {
 public:
  explicit Searcher(const NeuralNet* net) : net_(net) {}
  // Thread count is accepted for UCI compatibility; v1 search is single
  // threaded (documented) — setThreads only stores the value.
  void setThreads(int n) { threads_.store(n, std::memory_order_relaxed); }
  // Race-free stop (audit C1): bump the epoch AND set the flag. go()
  // captures the epoch at entry; a stop() that lands BEFORE go() clears
  // stopped_ still changes the epoch, so the search aborts immediately
  // instead of the stop being overwritten and lost forever.
  void stop() {
    stopped_.store(true, std::memory_order_relaxed);
    stopEpoch_.fetch_add(1, std::memory_order_relaxed);
  }
  // Game history hashes (UCI): consecutive position hashes BEFORE the
  // current root position, oldest first. Enables cross-move repetition
  // detection in addition to in-tree path repetition.
  void setGameHistory(std::vector<std::uint64_t> h) { gameHistory_ = std::move(h); }
  SearchInfo go(Board& b, const SearchLimits& lim);
  std::uint64_t positionsSearched() const { return nodes_.load(); }

 private:
  const NeuralNet* net_;
  std::atomic<int> threads_{1};  // written from UCI thread; never read in search
  std::atomic<std::uint64_t> nodes_{0};
  std::atomic<bool> stopped_{false};
  std::atomic<std::uint64_t> stopEpoch_{0};
  std::vector<std::uint64_t> gameHistory_;
  std::vector<TtEntry> tt_;  // persistent across go() calls
};

}  // namespace nekofish
