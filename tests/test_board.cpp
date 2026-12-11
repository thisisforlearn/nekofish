// Copyright (C) 2026 Vaibhav - nekofish. GPL-3.0-only. See LICENSE.
// Plain C++17 test main (no framework). Tests are written against the
// public API in include/nekofish/board.hpp only.

#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

#include "nekofish/board.hpp"

using namespace nekofish;

namespace {

int g_checks = 0;
int g_failures = 0;
int g_failuresAtTestStart = 0;
std::string g_currentTest;

void beginTest(const std::string& name) {
  g_currentTest = name;
  g_failuresAtTestStart = g_failures;
}

void endTest() {
  std::cout << g_currentTest << ": "
            << (g_failures == g_failuresAtTestStart ? "PASS" : "FAIL")
            << '\n';
}

}  // namespace

#define CHECK(cond)                                                     \
  do {                                                                  \
    ++g_checks;                                                         \
    if (!(cond)) {                                                      \
      ++g_failures;                                                     \
      std::cerr << "  FAIL " << __FILE__ << ':' << __LINE__ << " in "   \
                << g_currentTest << ": " #cond "\n";                    \
    }                                                                   \
  } while (0)

namespace {

constexpr const char* kStartposFen =
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
constexpr const char* kKiwipeteFen =
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1";
constexpr const char* kPosition3Fen =
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1";
constexpr const char* kPosition4Fen =
    "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1";
constexpr const char* kPromotionFen = "8/P7/8/8/8/8/k6K/8 w - - 0 1";

std::vector<Move> legalMoves(const Board& board) {
  std::vector<Move> moves;
  board.generateLegalMoves(moves);
  return moves;
}

void checkPerft(Board& board, const char* label, int depth,
                std::uint64_t expected) {
  const std::uint64_t got = board.perft(depth);
  if (got != expected) {
    std::cout << "  perft " << label << " depth " << depth << ": got "
              << got << ", expected " << expected << '\n';
  }
  CHECK(got == expected);
}

void testStartposPerft() {
  beginTest("startpos_perft");
  Board board;
  board.setStartpos();
  checkPerft(board, "startpos", 1, 20);
  checkPerft(board, "startpos", 2, 400);
  checkPerft(board, "startpos", 3, 8902);
  checkPerft(board, "startpos", 4, 197281);
  endTest();
}

void testKiwipetePerft() {
  beginTest("kiwipete_perft");
  Board board;
  CHECK(board.setFen(kKiwipeteFen));
  checkPerft(board, "kiwipete", 1, 48);
  checkPerft(board, "kiwipete", 2, 2039);
  checkPerft(board, "kiwipete", 3, 97862);
  endTest();
}

void testPosition3Perft() {
  beginTest("position3_perft");
  Board board;
  CHECK(board.setFen(kPosition3Fen));
  checkPerft(board, "position3", 1, 14);
  checkPerft(board, "position3", 2, 191);
  checkPerft(board, "position3", 3, 2812);
  checkPerft(board, "position3", 4, 43238);
  endTest();
}

void testPosition4Perft() {
  beginTest("position4_perft");
  Board board;
  CHECK(board.setFen(kPosition4Fen));
  checkPerft(board, "position4", 1, 6);
  checkPerft(board, "position4", 2, 264);
  checkPerft(board, "position4", 3, 9467);
  // Depth 4 (422333) omitted for speed.
  endTest();
}

void testFenRoundtrip() {
  beginTest("fen_roundtrip");
  const char* fens[] = {kStartposFen, kKiwipeteFen, kPosition3Fen,
                        kPosition4Fen};
  for (const char* fenStr : fens) {
    Board board;
    CHECK(board.setFen(fenStr));
    const std::string got = board.fen();
    if (got != fenStr) {
      std::cout << "  fen roundtrip: got \"" << got << "\", expected \""
                << fenStr << "\"\n";
    }
    CHECK(got == fenStr);
  }
  endTest();
}

void testMakeUnmakeIntegrity() {
  beginTest("make_unmake_integrity");
  {
    Board board;
    CHECK(board.setFen(kKiwipeteFen));
    const std::string fen0 = board.fen();
    const std::uint64_t hash0 = board.hash();
    const std::vector<Move> moves = legalMoves(board);
    CHECK(!moves.empty());
    for (const Move& move : moves) {
      Undo undo;
      board.makeMove(move, undo);
      board.undoMove(move, undo);
      CHECK(board.fen() == fen0);
      CHECK(board.hash() == hash0);
    }
  }
  {
    // Nested: make the first 10 legal moves sequentially (re-generating
    // the legal list at each ply), then undo all in reverse order.
    Board board;
    CHECK(board.setFen(kKiwipeteFen));
    const std::string fen0 = board.fen();
    const std::uint64_t hash0 = board.hash();

    std::vector<Move> played;
    std::vector<Undo> undos;
    for (int i = 0; i < 10; ++i) {
      const std::vector<Move> moves = legalMoves(board);
      if (moves.empty()) {
        break;
      }
      const Move move = moves.front();
      Undo undo;
      board.makeMove(move, undo);
      played.push_back(move);
      undos.push_back(undo);
    }
    CHECK(played.size() == 10);

    for (int i = static_cast<int>(played.size()) - 1; i >= 0; --i) {
      board.undoMove(played[static_cast<std::size_t>(i)],
                     undos[static_cast<std::size_t>(i)]);
    }
    CHECK(board.fen() == fen0);
    CHECK(board.hash() == hash0);
  }
  endTest();
}

void testMoveUci() {
  beginTest("move_uci");
  {
    Board board;
    board.setStartpos();
    Move move;
    CHECK(moveFromUci(board, "e2e4", move));
    CHECK(move.from == makeSquare(4, 1));  // e2, a1=0 convention
    CHECK(move.to == makeSquare(4, 3));    // e4
    CHECK(move.promo == 0);
    CHECK(board.isLegal(move));
    CHECK(moveToUci(move) == "e2e4");
  }
  {
    Board board;
    CHECK(board.setFen(kPromotionFen));
    Move move;
    CHECK(moveFromUci(board, "a7a8q", move));
    CHECK(move.from == makeSquare(0, 6));  // a7
    CHECK(move.to == makeSquare(0, 7));    // a8
    CHECK(move.promo == QUEEN);            // QUEEN == 4
    CHECK(moveToUci(move) == "a7a8q");
  }
  endTest();
}

}  // namespace

int main() {
  testStartposPerft();
  testKiwipetePerft();
  testPosition3Perft();
  testPosition4Perft();
  testFenRoundtrip();
  testMakeUnmakeIntegrity();
  testMoveUci();

  std::cout << (g_checks - g_failures) << '/' << g_checks
            << " checks passed\n";
  return g_failures == 0 ? 0 : 1;
}
