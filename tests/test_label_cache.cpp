// Copyright (C) 2026 Vaibhav - nekofish. GPL-3.0-only. See LICENSE.
#include <atomic>
#include <cstdint>
#include <iostream>
#include <thread>
#include <vector>

#include "nekofish/label_cache.hpp"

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
}  // namespace

int main() {
  using nekofish::LabelCache;
  {
    LabelCache c(100);
    int cp = 0;
    CHECK(!c.lookup(12345, cp));
    c.store(12345, -350);
    CHECK(c.lookup(12345, cp) && cp == -350);
    c.store(12345, 42);  // overwrite
    CHECK(c.lookup(12345, cp) && cp == 42);
    CHECK(c.hits() == 2 && c.misses() == 1 && c.stores() == 2);
    CHECK(c.size() == 1);
  }
  {
    LabelCache cap(4);
    for (std::uint64_t i = 0; i < 4; ++i) cap.store(100 + i, static_cast<int>(i));
    CHECK(cap.size() == 4);
    cap.store(999, 7);  // triggers evict-oldest-eighth policy (audit H3)
    CHECK(cap.size() == 4);  // erased 1, inserted 1: still at capacity
    int cp = 0;
    CHECK(cap.lookup(999, cp) && cp == 7);
  }
  {
    LabelCache off(0);
    off.store(1, 5);
    int cp = 0;
    CHECK(!off.lookup(1, cp));
    CHECK(off.size() == 0);
  }
  {
    LabelCache shared(100000);
    std::atomic<bool> threadOk{true};
    std::vector<std::thread> ts;
    for (int t = 0; t < 4; ++t) {
      ts.emplace_back([&shared, &threadOk, t]() {
        for (int i = 0; i < 20000; ++i) {
          const std::uint64_t h = static_cast<std::uint64_t>(t * 100000 + i);
          shared.store(h, i);
          int cp = 0;
          if (shared.lookup(h, cp) && cp != i) threadOk.store(false);
        }
      });
    }
    for (auto& th : ts) th.join();
    CHECK(threadOk.load());
    CHECK(shared.hits() + shared.misses() > 0);
    CHECK(shared.size() <= 100000);
  }
  std::cout << (g_failures == 0 ? "All label cache tests passed" : "FAILURES")
            << " (" << g_checks << " checks)\n";
  return g_failures == 0 ? 0 : 1;
}
