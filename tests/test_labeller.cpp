// Copyright (C) 2026 Vaibhav - nekofish. GPL-3.0-only. See LICENSE.
// Plain C++17 test main (no framework). Tests are written against the
// public API in nekofish/board.hpp, nekofish/pgn_reader.hpp and
// nekofish/stockfish_client.hpp only.

#include <cstddef>
#include <cstdio>
#include <cstdint>
#include <exception>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "nekofish/board.hpp"
#include "nekofish/pgn_reader.hpp"
#include "nekofish/stockfish_client.hpp"

using namespace nekofish;

namespace {

int g_checks = 0;
int g_failures = 0;

}  // namespace

#define CHECK(cond)                                                     \
  do {                                                                  \
    ++g_checks;                                                         \
    if (!(cond)) {                                                      \
      ++g_failures;                                                     \
      std::cerr << "FAIL " << __FILE__ << ':' << __LINE__ << ": "       \
                << #cond "\n";                                          \
    }                                                                   \
  } while (0)

namespace {

constexpr const char* kStartposFen =
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
constexpr const char* kKiwipeteFen =
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1";
constexpr const char* kCastlingFen =
    "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1";
constexpr const char* kPromotionFen =
    "8/P7/8/8/8/8/k6K/8 w - - 0 1";
constexpr const char* kEnPassantFen =
    "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1";
constexpr const char* kDisambiguationFen =
    "4k3/8/8/8/8/5N2/8/1N2K3 w - - 0 1";

constexpr const char* kTmpPgnPath = "test_labeller_tmp.pgn";

std::vector<Move> legalMoves(const Board& board) {
  std::vector<Move> moves;
  board.generateLegalMoves(moves);
  return moves;
}

bool startsWith(const std::string& s, const std::string& prefix) {
  return s.size() >= prefix.size() && s.compare(0, prefix.size(), prefix) == 0;
}

// Round-trip every legal move of `board` through SAN.
void checkSanRoundTrip(const Board& board, const char* label) {
  const std::vector<Move> moves = legalMoves(board);
  CHECK(!moves.empty());
  for (const Move& move : moves) {
    const std::string san = moveToSan(board, move);
    Move back;
    const bool ok = sanToMove(board, san, back);
    if (!ok || back != move) {
      std::cerr << "  SAN round-trip failure in " << label << ": san=\""
                << san << "\" move=" << moveToUci(move)
                << " ok=" << ok << " back=" << moveToUci(back) << "\n";
    }
    CHECK(ok);
    CHECK(back == move);
  }
}

void testParseUciScore() {
  {
    const ScoreParse r = parseUciScore(
        "info depth 12 seldepth 18 multipv 1 score cp -707 nodes 11567 "
        "nps 1445875 hashfull 1 tbhits 0 time 8 pv h8g8");
    CHECK(r.ok);
    CHECK(r.cp == -707);
  }
  {
    const ScoreParse r =
        parseUciScore("info depth 10 score cp 31 nodes 5728");
    CHECK(r.ok);
    CHECK(r.cp == 31);
  }
  {
    const ScoreParse r =
        parseUciScore("info depth 30 score mate 3 nodes 1");
    CHECK(r.ok);
    CHECK(r.cp == 30000);
  }
  {
    const ScoreParse r =
        parseUciScore("info depth 30 score mate -2 nodes 1");
    CHECK(r.ok);
    CHECK(r.cp == -30000);
  }
  {
    // mate 0: side to move is already mated.
    const ScoreParse r =
        parseUciScore("info depth 5 score mate 0 nodes 0");
    CHECK(r.ok);
    CHECK(r.cp == -30000);
  }
  {
    const ScoreParse r =
        parseUciScore("info depth 5 nodes 100 (no score here)");
    CHECK(!r.ok);
  }
  {
    const ScoreParse r = parseUciScore(
        "info depth 12 score cp 1500 nodes 999 lowerbound");
    CHECK(r.ok);
    CHECK(r.cp == 1500);
  }
}

void testSanRoundTrip() {
  // Startpos.
  {
    Board board;
    board.setStartpos();
    CHECK(board.fen() == std::string(kStartposFen));
    checkSanRoundTrip(board, "startpos");
  }

  // Kiwipete (dense middlegame: pins, captures, castling rights).
  {
    Board board;
    CHECK(board.setFen(kKiwipeteFen));
    checkSanRoundTrip(board, "kiwipete");
  }

  // Bare castling position.
  {
    Board board;
    CHECK(board.setFen(kCastlingFen));
    checkSanRoundTrip(board, "castling");

    bool foundKingside = false;
    bool foundQueenside = false;
    for (const Move& move : legalMoves(board)) {
      if (move.from == makeSquare(4, 0) && move.to == makeSquare(6, 0) &&
          move.promo == 0) {
        foundKingside = true;
        const std::string san = moveToSan(board, move);
        if (san != "O-O") {
          std::cerr << "  kingside castle SAN is \"" << san
                    << "\", expected \"O-O\"\n";
        }
        CHECK(san == "O-O");
      }
      if (move.from == makeSquare(4, 0) && move.to == makeSquare(2, 0) &&
          move.promo == 0) {
        foundQueenside = true;
        const std::string san = moveToSan(board, move);
        if (san != "O-O-O") {
          std::cerr << "  queenside castle SAN is \"" << san
                    << "\", expected \"O-O-O\"\n";
        }
        CHECK(san == "O-O-O");
      }
    }
    CHECK(foundKingside);
    CHECK(foundQueenside);
  }

  // Promotion: a7a8q SAN must start with "a8=".
  {
    Board board;
    CHECK(board.setFen(kPromotionFen));
    checkSanRoundTrip(board, "promotion");

    bool found = false;
    for (const Move& move : legalMoves(board)) {
      if (move.from == makeSquare(0, 6) && move.to == makeSquare(0, 7) &&
          move.promo == QUEEN) {
        found = true;
        const std::string san = moveToSan(board, move);
        if (!startsWith(san, "a8=")) {
          std::cerr << "  promotion SAN is \"" << san
                    << "\", expected prefix \"a8=\"\n";
        }
        CHECK(startsWith(san, "a8="));
        CHECK(san.find("=Q") != std::string::npos);
      }
    }
    CHECK(found);
  }

  // En passant.
  {
    Board board;
    CHECK(board.setFen(kEnPassantFen));
    checkSanRoundTrip(board, "en-passant");
  }

  // Disambiguation: knights on b1 and f3 can both move to d2, so their
  // SANs must differ (canonical SAN disambiguates by file here).
  {
    Board board;
    CHECK(board.setFen(kDisambiguationFen));
    checkSanRoundTrip(board, "disambiguation");

    bool foundFromB1 = false;
    bool foundFromF3 = false;
    std::string sanFromB1;
    std::string sanFromF3;
    for (const Move& move : legalMoves(board)) {
      if (move.to == makeSquare(3, 1) && move.promo == 0 &&
          move.from == makeSquare(1, 0)) {
        foundFromB1 = true;
        sanFromB1 = moveToSan(board, move);
      }
      if (move.to == makeSquare(3, 1) && move.promo == 0 &&
          move.from == makeSquare(5, 2)) {
        foundFromF3 = true;
        sanFromF3 = moveToSan(board, move);
      }
    }
    CHECK(foundFromB1);
    CHECK(foundFromF3);
    if (foundFromB1 && foundFromF3) {
      if (sanFromB1 == sanFromF3) {
        std::cerr << "  ambiguous SAN \"" << sanFromB1
                  << "\" generated for both Nb1-d2 and Nf3-d2\n";
      }
      CHECK(sanFromB1 != sanFromF3);
      CHECK(startsWith(sanFromB1, "Nb"));
      CHECK(startsWith(sanFromF3, "Nf"));
      CHECK(sanFromB1.find("d2") != std::string::npos);
      CHECK(sanFromF3.find("d2") != std::string::npos);
    }
  }
}

void writeTmpPgn() {
  std::ofstream out(kTmpPgnPath, std::ios::trunc);
  CHECK(out.good());
  out << "[Event \"Test Game 1\"]\n"
         "[Site \"Test Site\"]\n"
         "[Date \"2026.12.11\"]\n"
         "[Round \"1\"]\n"
         "[White \"White Player\"]\n"
         "[Black \"Black Player\"]\n"
         "[Result \"1-0\"]\n"
         "\n"
         "1. e4 {comment} e5 2. Nf3 (2. d4 d5) Nc6 $1 3. Bb5 a6 1-0\n"
         "\n"
         "[Event \"Test Game 2\"]\n"
         "[Site \"Test Site\"]\n"
         "[Date \"2026.12.11\"]\n"
         "[Round \"2\"]\n"
         "[White \"White Player\"]\n"
         "[Black \"Black Player\"]\n"
         "[Result \"0-1\"]\n"
         "[SetUp \"1\"]\n"
         "[FEN \"rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq "
         "e6 0 2\"]\n"
         "\n"
         "1. Nf3 Nc6 0-1\n"
         "\n"
         "[Event \"Test Game 3\"]\n"
         "[Site \"Test Site\"]\n"
         "[Date \"2026.12.11\"]\n"
         "[Round \"3\"]\n"
         "[White \"White Player\"]\n"
         "[Black \"Black Player\"]\n"
         "[Result \"*\"]\n"
         "\n"
         "1. d4 d5 *\n";
  out.flush();
  CHECK(out.good());
}

void testPgnReader() {
  writeTmpPgn();

  std::vector<RawGame> games;
  std::uint64_t gamesReadCount = 0;
  bool readerOk = true;
  try {
    // Reader is confined to this scope so the file is closed (required
    // before std::remove on Windows) before cleanup below.
    PgnReader reader(kTmpPgnPath);
    RawGame game;
    while (reader.next(game)) {
      games.push_back(game);
    }
    gamesReadCount = reader.gamesRead();
  } catch (const std::exception& e) {
    readerOk = false;
    std::cerr << "  PgnReader threw: " << e.what() << "\n";
  }
  CHECK(readerOk);

  CHECK(games.size() == std::size_t{3});
  CHECK(gamesReadCount == std::uint64_t{3});
  CHECK(countPgnGames(kTmpPgnPath) == std::uint64_t{3});

  // Audit H1: EOF inside an unclosed comment must flag truncatedInput
  // (and the following valid game must be swallowed -- that is exactly
  // the failure mode the flag exists to catch at the pipeline level).
  {
    const char* kTruncPath = "test_labeller_trunc_tmp.pgn";
    {
      std::ofstream out(kTruncPath, std::ios::binary | std::ios::trunc);
      out << "[Event \"Unclosed\"]\n[Result \"1-0\"]\n\n1. e4 {unclosed comment\n";
      out << "[Event \"Swallowed\"]\n[Result \"1-0\"]\n\n1. d4 d5 1-0\n";
    }
    bool truncFlag = false;
    std::uint64_t truncGames = 0;
    try {
      PgnReader truncReader(kTruncPath);
      RawGame g;
      while (truncReader.next(g)) {
      }
      truncFlag = truncReader.truncatedInput();
      truncGames = truncReader.gamesRead();
    } catch (const std::exception& e) {
      std::cerr << "  truncated-input reader threw: " << e.what() << "\n";
    }
    CHECK(truncFlag);
    CHECK(truncGames < std::uint64_t{2});
    std::remove(kTruncPath);
  }

  if (games.size() >= 1) {
    const RawGame& g1 = games[0];
    const std::vector<std::string> expected1 = {"e4", "e5", "Nf3",
                                                "Nc6", "Bb5", "a6"};
    CHECK(g1.result == "1-0");
    if (g1.sanTokens != expected1) {
      std::cerr << "  game 1 SAN tokens:";
      for (const std::string& tok : g1.sanTokens) {
        std::cerr << ' ' << tok;
      }
      std::cerr << " (expected e4 e5 Nf3 Nc6 Bb5 a6)\n";
    }
    CHECK(g1.sanTokens == expected1);
  }

  if (games.size() >= 2) {
    const RawGame& g2 = games[1];
    const std::vector<std::string> expected2 = {"Nf3", "Nc6"};
    CHECK(g2.result == "0-1");
    if (g2.fen.find("e6") == std::string::npos) {
      std::cerr << "  game 2 FEN is \"" << g2.fen
                << "\", expected it to contain \"e6\"\n";
    }
    CHECK(g2.fen.find("e6") != std::string::npos);
    CHECK(g2.sanTokens == expected2);
  }

  if (games.size() >= 3) {
    const RawGame& g3 = games[2];
    const std::vector<std::string> expected3 = {"d4", "d5"};
    CHECK(g3.result == "*");
    CHECK(g3.sanTokens == expected3);
  }

  // Replay game 1 from the start position.
  if (!games.empty()) {
    Board board;
    board.setStartpos();
    bool allOk = true;
    for (const std::string& token : games[0].sanTokens) {
      Move move;
      const bool ok = sanToMove(board, token, move);
      if (!ok) {
        std::cerr << "  replay: sanToMove failed for \"" << token
                  << "\" at FEN \"" << board.fen() << "\"\n";
        allOk = false;
        break;
      }
      Undo undo;
      board.makeMove(move, undo);
    }
    CHECK(allOk);

    const std::string expectedPrefix =
        "r1bqkbnr/1ppp1ppp/p1n5/1B2p3/4P3/5N2/PPPP1PPP/RNBQK2R";
    const std::string finalFen = board.fen();
    if (!startsWith(finalFen, expectedPrefix)) {
      std::cerr << "  replay: final FEN is \"" << finalFen
                << "\", expected placement prefix \"" << expectedPrefix
                << "\"\n";
    }
    CHECK(startsWith(finalFen, expectedPrefix));
  }

  // Cleanup: reader (and countPgnGames) are out of scope by now, so the
  // file is closed even on Windows. Reached on all paths above: no
  // early return in this function bypasses it.
  std::remove(kTmpPgnPath);
}

// Audit C1 regression: a NON-pawn landing on the en-passant square is a
// quiet move (no 'x' in SAN). Position: White Nf5 + Pe5, Black pawn just
// played d7-d5, ep=d6, White to move. Nf5-d6 must generate "Nd6" (not
// "Nxd6") and sanToMove("Nd6") must find it; pawn e5xd6 e.p. stays "exd6".
void testEnPassantNonPawn() {
  Board board;
  CHECK(board.setFen("4k3/8/8/3pPN2/8/8/8/4K3 w - d6 0 1"));
  bool foundKnight = false;
  bool foundPawn = false;
  std::vector<Move> legal;
  board.generateLegalMoves(legal);
  for (const Move& m : legal) {
    const std::string san = moveToSan(board, m);
    // Nf5 (f5=37) -> d6 (43); Pe5 (36) -> d6 is the ep capture.
    if (m.from == 37 && m.to == 43) {
      foundKnight = true;
      // Nd6 gives check along the 6th rank/diag to Ke8 via knight? Knight
      // on d6 attacks e8/f7/b7/b5/c4/e4/f5/c8 -- e8 is attacked => "Nd6+".
      // Accept the check suffix, but a capture marker 'x' is the bug.
      CHECK(san.rfind("Nd6", 0) == 0 && san.find('x') == std::string::npos);
      Move back;
      CHECK(sanToMove(board, "Nd6", back) && back == m);
    }
    if (m.from == 36 && m.to == 43) {
      foundPawn = true;
      CHECK(san.rfind("exd6", 0) == 0);
      Move back;
      CHECK(sanToMove(board, "exd6", back) && back == m);
    }
  }
  CHECK(foundKnight);
  CHECK(foundPawn);
}

}  // namespace

int main() {
  testParseUciScore();
  testSanRoundTrip();
  testEnPassantNonPawn();
  testPgnReader();

  std::cout << "test_labeller: " << g_checks << " checks, " << g_failures
            << " failures\n";
  if (g_failures == 0) {
    std::cout << "test_labeller: PASS\n";
    return 0;
  }
  std::cout << "test_labeller: FAIL\n";
  return 1;
}
