// Copyright (C) 2026 Vaibhav - nekofish. GPL-3.0-only. See LICENSE.
#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <vector>
#include "nekofish/board.hpp"

namespace nekofish {

// One raw PGN game: header fields we care about + SAN movetext tokens
// with move numbers, comments {..}, variations (..) and NAGs ($n)
// already stripped. `result` is the game result token ("1-0", "0-1",
// "1/2-1/2", "*" or "" when absent). `fen` is the FEN header value
// ("" = startpos from the SetUp/FEN headers).
struct RawGame {
  std::string result;
  std::string fen;
  std::vector<std::string> sanTokens;
  // True when the movetext itself ended with a result token (1-0/0-1/
  // 1/2-1/2/*). A game without it was cut short mid-stream (audit R3 F3:
  // such a tail game must not certify a complete conversion).
  bool hasMovetextResult = false;
};

// Streaming PGN reader (line-buffered, low RAM: one game in memory).
// Handles: [Tag "Value"] headers (Result, FEN), movetext with move
// numbers ("1.", "1...", "23."), {comments}, (variations) nested,
// $NAG tokens, ";" rest-of-line comments, % escape lines.
class PgnReader {
 public:
  explicit PgnReader(const std::string& path);  // throws std::runtime_error on open failure
  ~PgnReader();
  PgnReader(const PgnReader&) = delete;
  PgnReader& operator=(const PgnReader&) = delete;
  bool next(RawGame& out);  // false at EOF
  std::uint64_t gamesRead() const;
  // True when EOF was reached inside an unclosed {comment} or (variation:
  // everything after it was swallowed, so the run is NOT a complete file
  // conversion regardless of per-game results (audit H1).
  bool truncatedInput() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// Fast pre-scan: count "[Event " header lines (0 when unreadable).
// Used only for progress-bar totals.
std::uint64_t countPgnGames(const std::string& path);

// Canonical SAN generation for a legal move in `board` (with checking
// +/# suffixes, castling O-O/O-O-O, promotion =Q, en-passant as a
// normal pawn capture). sanToMove is its inverse over legal moves:
// input is normalized (trailing +#!? stripped, 0-0 -> O-O, e.p.
 // suffix stripped) and matched against generated SAN (with and
// without the check suffix). Returns false when nothing matches.
std::string moveToSan(const Board& board, const Move& move);
bool sanToMove(const Board& board, const std::string& san, Move& out);

}  // namespace nekofish
