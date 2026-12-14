// Copyright (C) 2026 Vaibhav - nekofish. GPL-3.0-only. See LICENSE.
#include "nekofish/label_cache.hpp"

#include <algorithm>

namespace nekofish {

LabelCache::LabelCache(std::size_t maxEntries) : maxEntries_(maxEntries) {
  if (maxEntries_ > 0) {
    map_.reserve(std::min<std::size_t>(maxEntries_, std::size_t{1} << 20));
  }
}

bool LabelCache::lookup(std::uint64_t hash, int& cpOut) const {
  if (maxEntries_ == 0) {
    misses_.fetch_add(1, std::memory_order_relaxed);
    return false;
  }
  std::lock_guard<std::mutex> lock(mutex_);
  const auto it = map_.find(hash);
  if (it == map_.end()) {
    misses_.fetch_add(1, std::memory_order_relaxed);
    return false;
  }
  cpOut = it->second;
  hits_.fetch_add(1, std::memory_order_relaxed);
  return true;
}

void LabelCache::store(std::uint64_t hash, int cp) {
  stores_.fetch_add(1, std::memory_order_relaxed);
  if (maxEntries_ == 0) return;
  std::lock_guard<std::mutex> lock(mutex_);
  if (map_.size() >= maxEntries_) {
    // Audit H3 (R3): evict the oldest-eighth (iteration order) instead
    // of clear-all -- the hot opening set survives capacity cycles
    // instead of re-accumulating (and re-searching) from zero.
    const std::size_t evictCount = std::max<std::size_t>(1, map_.size() / 8);
    auto it = map_.begin();
    for (std::size_t n = 0; n < evictCount && it != map_.end(); ++n) {
      it = map_.erase(it);
    }
  }
  map_[hash] = cp;
}

std::size_t LabelCache::size() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return map_.size();
}

void LabelCache::clear() {
  std::lock_guard<std::mutex> lock(mutex_);
  map_.clear();
}

}  // namespace nekofish
