// Copyright (C) 2026 Vaibhav - nekofish. GPL-3.0-only. See LICENSE.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace nekofish {

enum Color : int { WHITE = 0, BLACK = 1 };
enum PieceType : int { PAWN = 0, KNIGHT = 1, BISHOP = 2, ROOK = 3, QUEEN = 4, KING = 5, NO_PIECE = 6 };
inline constexpr int colorOfCode(int code) { return code / 6; }        // 0..11
inline constexpr int typeOfCode(int code) { return code % 6; }
inline constexpr int makeCode(int color, int type) { return color * 6 + type; }
// Squares: a1=0, b1=1, ..., h8=63 (rank*8+file)
inline constexpr int fileOf(int sq) { return sq & 7; }
inline constexpr int rankOf(int sq) { return sq >> 3; }
inline constexpr int makeSquare(int file, int rank) { return rank * 8 + file; }

// Move: from/to squares plus promo PieceType (0 = none, else KNIGHT..QUEEN).
// Castle/ep/double-push are derived from board context in makeMove.
struct Move {
  std::uint16_t from = 0, to = 0;
  std::uint8_t promo = 0;  // 0 none, else PieceType (KNIGHT..QUEEN)
  bool operator==(const Move& o) const { return from == o.from && to == o.to && promo == o.promo; }
  bool operator!=(const Move& o) const { return !(*this == o); }
  static Move none() { return Move{0, 0, 0}; }
  bool isNone() const { return from == to && promo == 0; }
};

struct Undo {
  Move move;
  int captured = -1;      // absolute piece code captured, -1 none
  int capturedSquare = -1;
  int castling = 0;
  int epSquare = -1;
  int halfmove = 0;
  int fullmove = 1;
  std::uint64_t hash = 0;
};

class Board {
 public:
  Board();
  void setStartpos();
  bool setFen(const std::string& fen);   // false on parse error (board unchanged)
  std::string fen() const;

  int pieceAt(int sq) const { return piece_[sq]; }          // absolute code 0..11 or -1
  int pieceTypeAt(int sq) const { int p = piece_[sq]; return p < 0 ? NO_PIECE : typeOfCode(p); }
  int pieceColorAt(int sq) const { int p = piece_[sq]; return p < 0 ? -1 : colorOfCode(p); }
  Color sideToMove() const { return stm_; }
  int kingSquare(Color c) const { return kingSq_[c]; }
  std::uint64_t bitboard(Color c, int type) const { return bb_[c][type]; }
  std::uint64_t hash() const { return hash_; }
  int halfmoveClock() const { return halfmove_; }
  int epSquare() const { return epSquare_; }
  // Board keeps no game history: this always returns false. Repetition
  // detection lives in Searcher (path hashes + UCI game history).
  bool isRepetition(int plyFromRootHint = 0) const;

  bool inCheck(Color c) const;
  bool squareAttacked(int sq, Color by) const;

  // Legal moves; if capturesOnly, only captures (+promotions) pseudo-legal
  // promotions are included in legal generation when capturesOnly=false.
  void generateLegalMoves(std::vector<Move>& out) const;
  // Quiescence: captures (incl. en-passant) + QUEEN promotions only.
  void generateCaptures(std::vector<Move>& out) const;

  void makeMove(const Move& m, Undo& u);
  void undoMove(const Move& m, const Undo& u);
  bool isLegal(const Move& m) const;                          // membership in legal list

  std::uint64_t perft(int depth);  // exact; perft(0)=1, depth<0 returns 0

 private:
  void recomputeHash();
  bool epHashActive() const;  // ep square hashed only if a pawn can capture it
  void putPiece(int sq, int code);
  void removePiece2(int sq);
  std::uint64_t bb_[2][6]{};
  int piece_[64];
  int kingSq_[2]{0, 60};
  Color stm_ = WHITE;
  int castling_ = 0;      // bit0 WK, bit1 WQ, bit2 BK, bit3 BQ
  int epSquare_ = -1;
  int halfmove_ = 0;
  int fullmove_ = 1;
  std::uint64_t hash_ = 0;
};

std::string moveToUci(const Move& m);
bool moveFromUci(const Board& b, const std::string& s, Move& out);
std::uint64_t zobristPiece(int code, int sq);
std::uint64_t zobristCastling(int castlingMask);
std::uint64_t zobristEp(int file);          // -1 -> 0
std::uint64_t zobristSide();

}  // namespace nekofish
