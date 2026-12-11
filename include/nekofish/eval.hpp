// Copyright (C) 2026 Vaibhav - nekofish. GPL-3.0-only. See LICENSE.
#pragma once
#include "nekofish/board.hpp"
#include "nekofish/nnue.hpp"

namespace nekofish {
// Material + simple PST eval, centipawns from side-to-move perspective.
int materialEvaluate(const Board& b);
// Dispatch: NNUE if net!=nullptr && net->ready(), else material.
int evaluateBoard(const Board& b, const NeuralNet* net);
}  // namespace nekofish
