// Copyright (C) 2026 Vaibhav - nekofish. GPL-3.0-only. See LICENSE.
#include <atomic>
#include <chrono>
#include <iostream>
#include <thread>

#include "nekofish/game_scheduler.hpp"

namespace {
int g_failures = 0;
int g_checks = 0;
void report(bool ok, const char* expr, const char* file, int line) {
  ++g_checks;
  if (!ok) {
    ++g_failures;
    std::cerr << "FAIL " << file << ":" << line << ": " << expr << "\n";
  }
}
#define CHECK(cond) report(static_cast<bool>(cond), #cond, __FILE__, __LINE__)

nekofish::ScheduledJob makeJob(std::uint64_t seq) {
  nekofish::ScheduledJob j;
  j.fen = "test-fen-" + std::to_string(seq);
  j.seq = seq;
  j.hash = seq * 2654435761ULL;
  return j;
}
}  // namespace

int main() {
  using nekofish::GameScheduler;
  using nekofish::ScheduledJob;
  {
    GameScheduler s(4, 16, nullptr);
    CHECK(s.nextWorkerForGame() == 0);
    CHECK(s.nextWorkerForGame() == 1);
    CHECK(s.nextWorkerForGame() == 2);
    CHECK(s.nextWorkerForGame() == 3);
    CHECK(s.nextWorkerForGame() == 0);
    for (std::uint64_t i = 0; i < 5; ++i) {
      CHECK(s.push(1, makeJob(i)));
    }
    for (std::uint64_t i = 0; i < 5; ++i) {
      ScheduledJob out;
      CHECK(s.pop(1, out));
      CHECK(out.seq == i);
      CHECK(out.fen == "test-fen-" + std::to_string(i));
    }
    s.closeAll();
    ScheduledJob out;
    CHECK(!s.pop(1, out));  // drained + closed
    CHECK(!s.push(1, makeJob(99)));
  }
  {
    // Worker isolation: pop(0) must block while only worker 1 has items.
    GameScheduler s(2, 16, nullptr);
    std::atomic<bool> returned{false};
    std::atomic<bool> gotRight{false};
    std::thread th([&]() {
      ScheduledJob out;
      if (s.pop(0, out)) {
        returned.store(true);
        gotRight.store(out.seq == 77);
      }
    });
    CHECK(s.push(1, makeJob(5)));
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    CHECK(!returned.load());
    CHECK(s.push(0, makeJob(77)));
    th.join();
    CHECK(returned.load() && gotRight.load());
    s.closeAll();
  }
  {
    // Capacity bound: 5th push blocks until a pop frees a slot.
    GameScheduler s(1, 4, nullptr);
    for (std::uint64_t i = 0; i < 4; ++i) CHECK(s.push(0, makeJob(i)));
    std::atomic<bool> pushed{false};
    std::thread th([&]() {
      if (s.push(0, makeJob(4))) pushed.store(true);
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    CHECK(!pushed.load());
    ScheduledJob out;
    CHECK(s.pop(0, out) && out.seq == 0);
    th.join();
    CHECK(pushed.load());
    s.closeAll();
  }
  {
    // Abort flag wakes a blocked pop promptly.
    std::atomic<bool> abort{false};
    GameScheduler s(1, 4, &abort);
    std::atomic<bool> finished{false};
    std::thread th([&]() {
      ScheduledJob out;
      (void)s.pop(0, out);
      finished.store(true);
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    CHECK(!finished.load());
    abort.store(true);
    th.join();
    CHECK(finished.load());
  }
  {
    // Spill-over (audit M5): owner queue full -> least-loaded worker,
    // job.worker updated, exactly-once delivery.
    GameScheduler s(2, 2, nullptr);
    CHECK(s.push(0, makeJob(1)));
    CHECK(s.push(0, makeJob(2)));  // worker 0 full (cap 2)
    ScheduledJob spillJob = makeJob(3);
    CHECK(s.push(0, std::move(spillJob)));  // must spill to worker 1
    ScheduledJob out;
    CHECK(s.pop(1, out));
    CHECK(out.seq == 3);
    CHECK(out.worker == 1);
    s.closeAll();
  }
  std::cout << (g_failures == 0 ? "All game scheduler tests passed" : "FAILURES")
            << " (" << g_checks << " checks)\n";
  return g_failures == 0 ? 0 : 1;
}
