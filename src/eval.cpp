// Copyright (C) 2026 Vaibhav - nekofish. GPL-3.0-only. See LICENSE.
#include "nekofish/eval.hpp"

namespace nekofish {
namespace {

// Piece values in centipawns, indexed by PieceType (P, N, B, R, Q, K).
// The king is priceless (0): it contributes only through its PST.
constexpr int kPieceValues[] = {100, 320, 330, 500, 1000, 0};

// Simple piece-square tables, from White's perspective, indexed by
// square a1=0 .. h8=63 (rank 1 row first, rank 8 row last).
// Black pieces use the vertically mirrored square (sq ^ 56).
constexpr int kPawnPst[64] = {
    0, 0, 0, 0, 0, 0, 0, 0,
    5, 10, 10, -20, -20, 10, 10, 5,
    5, -5, -10, 0, 0, -10, -5, 5,
    0, 0, 0, 20, 20, 0, 0, 0,
    5, 5, 10, 25, 25, 10, 5, 5,
    10, 10, 20, 30, 30, 20, 10, 10,
    50, 50, 50, 50, 50, 50, 50, 50,
    0, 0, 0, 0, 0, 0, 0, 0,
};

constexpr int kKnightPst[64] = {
    -50, -40, -30, -30, -30, -30, -40, -50,
    -40, -20, 0, 5, 5, 0, -20, -40,
    -30, 5, 10, 15, 15, 10, 5, -30,
    -30, 0, 15, 20, 20, 15, 0, -30,
    -30, 5, 15, 20, 20, 15, 5, -30,
    -30, 0, 10, 15, 15, 10, 0, -30,
    -40, -20, 0, 0, 0, 0, -20, -40,
    -50, -40, -30, -30, -30, -30, -40, -50,
};

constexpr int kBishopPst[64] = {
    -20, -10, -10, -10, -10, -10, -10, -20,
    -10, 5, 0, 0, 0, 0, 5, -10,
    -10, 10, 10, 10, 10, 10, 10, -10,
    -10, 0, 10, 10, 10, 10, 0, -10,
    -10, 5, 5, 10, 10, 5, 5, -10,
    -10, 0, 5, 10, 10, 5, 0, -10,
    -10, 0, 0, 0, 0, 0, 0, -10,
    -20, -10, -10, -10, -10, -10, -10, -20,
};

constexpr int kRookPst[64] = {
    0, 0, 0, 5, 5, 0, 0, 0,
    -5, 0, 0, 0, 0, 0, 0, -5,
    -5, 0, 0, 0, 0, 0, 0, -5,
    -5, 0, 0, 0, 0, 0, 0, -5,
    -5, 0, 0, 0, 0, 0, 0, -5,
    -5, 0, 0, 0, 0, 0, 0, -5,
    5, 10, 10, 10, 10, 10, 10, 5,
    0, 0, 0, 0, 0, 0, 0, 0,
};

constexpr int kQueenPst[64] = {
    -20, -10, -10, -5, -5, -10, -10, -20,
    -10, 0, 5, 0, 0, 0, 0, -10,
    -10, 5, 5, 5, 5, 5, 0, -10,
    0, 0, 5, 5, 5, 5, 0, -5,
    -5, 0, 5, 5, 5, 5, 0, -5,
    -10, 0, 5, 5, 5, 5, 0, -10,
    -10, 0, 0, 0, 0, 0, 0, -10,
    -20, -10, -10, -5, -5, -10, -10, -20,
};

// King: midgame table encourages castled kings; endgame table encourages
// centralization. The two are tapered by remaining non-pawn material.
constexpr int kKingMidgamePst[64] = {
    20, 30, 10, 0, 0, 10, 30, 20,
    20, 20, 0, 0, 0, 0, 20, 20,
    -10, -20, -20, -20, -20, -20, -20, -10,
    -20, -30, -30, -40, -40, -30, -30, -20,
    -30, -40, -40, -50, -50, -40, -40, -30,
    -30, -40, -40, -50, -50, -40, -40, -30,
    -30, -40, -40, -50, -50, -40, -40, -30,
    -30, -40, -40, -50, -50, -40, -40, -30,
};

constexpr int kKingEndgamePst[64] = {
    -50, -30, -30, -30, -30, -30, -30, -50,
    -30, -30, 0, 0, 0, 0, -30, -30,
    -30, -10, 20, 30, 30, 20, -10, -30,
    -30, -10, 30, 40, 40, 30, -10, -30,
    -30, -10, 30, 40, 40, 30, -10, -30,
    -30, -10, 20, 30, 30, 20, -10, -30,
    -30, -20, -10, 0, 0, -10, -20, -30,
    -50, -40, -30, -20, -20, -30, -40, -50,
};

// Game-phase weights per piece type; full startpos phase is 24.
constexpr int kPhaseWeights[] = {0, 1, 1, 2, 4, 0};
constexpr int kMaxPhase = 24;
constexpr int kBishopPairBonus = 30;

}  // namespace

int materialEvaluate(const Board& b) {
  int scoreWhite = 0;      // accumulated from White's perspective
  int phase = 0;
  int kingMidgameWhite = 0;
  int kingEndgameWhite = 0;
  int bishopsWhite = 0;
  int bishopsBlack = 0;

  for (int sq = 0; sq < 64; ++sq) {
    const int code = b.pieceAt(sq);
    if (code < 0) {
      continue;
    }
    const int color = colorOfCode(code);
    const int type = typeOfCode(code);
    const int oriented = (color == WHITE) ? sq : (sq ^ 56);
    const int sign = (color == WHITE) ? 1 : -1;

    scoreWhite += sign * kPieceValues[type];
    phase += kPhaseWeights[type];

    switch (type) {
      case PAWN:
        scoreWhite += sign * kPawnPst[oriented];
        break;
      case KNIGHT:
        scoreWhite += sign * kKnightPst[oriented];
        break;
      case BISHOP:
        scoreWhite += sign * kBishopPst[oriented];
        if (color == WHITE) {
          ++bishopsWhite;
        } else {
          ++bishopsBlack;
        }
        break;
      case ROOK:
        scoreWhite += sign * kRookPst[oriented];
        break;
      case QUEEN:
        scoreWhite += sign * kQueenPst[oriented];
        break;
      case KING:
        kingMidgameWhite += sign * kKingMidgamePst[oriented];
        kingEndgameWhite += sign * kKingEndgamePst[oriented];
        break;
      default:
        break;
    }
  }

  // Taper only the king PST: midgame while material remains, endgame
  // (centralizing) once it is gone. Other pieces use their midgame
  // tables at every phase -- deliberately simple for the fallback.
  if (phase > kMaxPhase) {
    phase = kMaxPhase;
  }
  scoreWhite += (kingMidgameWhite * phase +
                 kingEndgameWhite * (kMaxPhase - phase)) /
                kMaxPhase;

  if (bishopsWhite >= 2) {
    scoreWhite += kBishopPairBonus;
  }
  if (bishopsBlack >= 2) {
    scoreWhite -= kBishopPairBonus;
  }

  return (b.sideToMove() == WHITE) ? scoreWhite : -scoreWhite;
}

int evaluateBoard(const Board& b, const NeuralNet* net) {
  if (net != nullptr && net->ready()) {
    return net->evaluate(b);
  }
  return materialEvaluate(b);
}

}  // namespace nekofish
