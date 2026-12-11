// Copyright (C) 2026 Vaibhav - nekofish. GPL-3.0-only. See LICENSE.
#pragma once
#include <array>
#include <cstdint>
#include <string>
#include <vector>
#include "nekofish/board.hpp"

namespace nekofish {

inline constexpr int kFtInput = 24576;   // 32 king buckets * 768
inline constexpr int kL1 = 1024;
inline constexpr int kQA = 256;
inline constexpr int kQB = 128;
inline constexpr int kOutScale = 600;

// Feature index for one piece, exactly per docs/SPEC.md.
// kingSq is the ABSOLUTE king square of `perspective` (mirror decision needs it).
int nnueFeature(Color perspective, int kingSqAbsolute, int square, int relCode);
// Oriented square for a perspective: square if White else square ^ 56.
int orientSquare(Color perspective, int square);
int kingBucket(Color perspective, int kingSqAbsolute);  // 0..31 after orientation+mirror

// Build feature list (count returned, <=64) of all pieces from `perspective`.
int buildFeatures(Color perspective, const Board& b, int* out, int maxOut);

class NeuralNet {
 public:
  struct State {
    std::array<std::int32_t, kL1> accW{};
    std::array<std::int32_t, kL1> accB{};
  };
  bool load(const std::string& path, std::string& err);
  bool ready() const { return ready_; }
  // From-scratch eval (centipawns, STM perspective). Requires ready().
  int evaluate(const Board& b) const;
  // From-scratch state (both accumulators).
  State refresh(const Board& b) const;
  // Incremental helpers operating on one accumulator array.
  void addFeature(std::int32_t* acc, int featureIdx) const;
  void removeFeature(std::int32_t* acc, int featureIdx) const;
  // Eval from a maintained state (STM accumulator of state).
  int evaluateFromState(const Board& b, const State& s) const;
  // Apply exact feature diff between two boards to both accumulators.
  // Used by search: state must correspond to `before`; result -> `after`.
  void advanceState(const Board& before, const Board& after, State& s) const;
  void retreatState(const Board& before, const Board& after, State& s) const;

 private:
  bool ready_ = false;
  std::vector<std::int16_t> ft_;       // [kFtInput][kL1]
  std::vector<std::int32_t> ftBias_;
  std::vector<std::int16_t> headW_;
  std::int32_t headBias_ = 0;
  int evalFromAcc(const std::int32_t* acc) const;
};

// Fallback material+PST eval (centipawns, STM perspective) defined in eval.cpp
// is declared in eval.hpp; nnue.cpp must NOT depend on it.

}  // namespace nekofish
