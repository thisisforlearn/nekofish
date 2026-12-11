// Copyright (C) 2026 Vaibhav - nekofish. GPL-3.0-only. See LICENSE.
#include "nekofish/board.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace nekofish {

namespace {

Color opponentOf(Color c) { return c == WHITE ? BLACK : WHITE; }

bool insideBoard(int file, int rank) { return file >= 0 && file < 8 && rank >= 0 && rank < 8; }

void addMove(std::vector<Move>& out, int from, int to, int promo = 0) {
  out.push_back(Move{static_cast<std::uint16_t>(from), static_cast<std::uint16_t>(to),
                     static_cast<std::uint8_t>(promo)});
}

// Pseudo-legal move generation for the side to move. Castling rights are
// passed in because castling_ is private to Board (this helper is a free
// function); member functions pass their own castling_ value.
void generatePseudo(const Board& board, int castlingRights, bool capturesOnly,
                    std::vector<Move>& out) {
  out.clear();
  const Color us = board.sideToMove();
  const Color them = opponentOf(us);
  const int ep = board.epSquare();
  const int pawnDirRank = (us == WHITE) ? 1 : -1;
  const int pawnStartRank = (us == WHITE) ? 1 : 6;
  const int pawnPromoRank = (us == WHITE) ? 7 : 0;

  // Emit a pawn push/capture, expanding promotions. In captures-only mode
  // only queen promotions are emitted (pushes and captures alike); other
  // quiet pawn moves are emitted only in full mode.
  auto emitPawnMove = [&](int from, int to, bool isCapture) {
    if (rankOf(to) == pawnPromoRank) {
      if (capturesOnly) {
        addMove(out, from, to, QUEEN);
      } else {
        addMove(out, from, to, KNIGHT);
        addMove(out, from, to, BISHOP);
        addMove(out, from, to, ROOK);
        addMove(out, from, to, QUEEN);
      }
    } else if (isCapture || !capturesOnly) {
      addMove(out, from, to, 0);
    }
  };

  constexpr int knightDf[8] = {1, 2, 2, 1, -1, -2, -2, -1};
  constexpr int knightDr[8] = {2, 1, -1, -2, -2, -1, 1, 2};
  constexpr int kingDf[8] = {1, 1, 0, -1, -1, -1, 0, 1};
  constexpr int kingDr[8] = {0, 1, 1, 1, 0, -1, -1, -1};
  constexpr int diagDf[4] = {1, 1, -1, -1};
  constexpr int diagDr[4] = {1, -1, 1, -1};
  constexpr int orthDf[4] = {1, -1, 0, 0};
  constexpr int orthDr[4] = {0, 0, 1, -1};

  for (int sq = 0; sq < 64; ++sq) {
    const int code = board.pieceAt(sq);
    if (code < 0) continue;
    if (colorOfCode(code) != static_cast<int>(us)) continue;
    const int type = typeOfCode(code);
    const int f = fileOf(sq);
const int r = rankOf(sq);

    if (type == PAWN) {
      const int oneRank = r + pawnDirRank;
      if (insideBoard(f, oneRank)) {
        const int one = makeSquare(f, oneRank);
        if (board.pieceAt(one) < 0) {
          emitPawnMove(sq, one, false);
          const int twoRank = r + 2 * pawnDirRank;
          if (!capturesOnly && r == pawnStartRank && insideBoard(f, twoRank)) {
            const int two = makeSquare(f, twoRank);
            if (board.pieceAt(two) < 0) addMove(out, sq, two, 0);
          }
        }
      }
      for (int i = 0; i < 2; ++i) {
        const int df = (i == 0) ? -1 : 1;
        const int nf = f + df;
        const int nr = r + pawnDirRank;
        if (!insideBoard(nf, nr)) continue;
        const int dest = makeSquare(nf, nr);
        const int target = board.pieceAt(dest);
        if (target >= 0 && colorOfCode(target) == static_cast<int>(them)) {
          emitPawnMove(sq, dest, true);
        } else if (target < 0 && ep >= 0 && dest == ep) {
          emitPawnMove(sq, dest, true);  // en passant capture
        }
      }
      continue;
    }

    if (type == KNIGHT || type == KING) {
      const int* dfs = (type == KNIGHT) ? knightDf : kingDf;
      const int* drs = (type == KNIGHT) ? knightDr : kingDr;
      for (int i = 0; i < 8; ++i) {
        const int nf = f + dfs[i];
        const int nr = r + drs[i];
        if (!insideBoard(nf, nr)) continue;
        const int dest = makeSquare(nf, nr);
        const int target = board.pieceAt(dest);
        if (target < 0) {
          if (!capturesOnly) addMove(out, sq, dest, 0);
        } else if (colorOfCode(target) == static_cast<int>(them)) {
          addMove(out, sq, dest, 0);
        }
      }
      continue;
    }

    // Sliding pieces: bishop, rook, queen.
    if (type == BISHOP || type == QUEEN) {
      for (int d = 0; d < 4; ++d) {
        int nf = f;
        int nr = r;
        for (;;) {
          nf += diagDf[d];
          nr += diagDr[d];
          if (!insideBoard(nf, nr)) break;
          const int dest = makeSquare(nf, nr);
          const int target = board.pieceAt(dest);
          if (target < 0) {
            if (!capturesOnly) addMove(out, sq, dest, 0);
            continue;
          }
          if (colorOfCode(target) == static_cast<int>(them)) addMove(out, sq, dest, 0);
          break;
        }
      }
    }
    if (type == ROOK || type == QUEEN) {
      for (int d = 0; d < 4; ++d) {
        int nf = f;
        int nr = r;
        for (;;) {
          nf += orthDf[d];
          nr += orthDr[d];
          if (!insideBoard(nf, nr)) break;
          const int dest = makeSquare(nf, nr);
          const int target = board.pieceAt(dest);
          if (target < 0) {
            if (!capturesOnly) addMove(out, sq, dest, 0);
            continue;
          }
          if (colorOfCode(target) == static_cast<int>(them)) addMove(out, sq, dest, 0);
          break;
        }
      }
    }
  }

  // Castling (full generation only). Rights bits: 1 WK, 2 WQ, 4 BK, 8 BQ.
  if (!capturesOnly) {
    const int homeRank = (us == WHITE) ? 0 : 7;
    const int kingHome = makeSquare(4, homeRank);
    if (board.kingSquare(us) == kingHome) {
      const int kingSideBit = (us == WHITE) ? 1 : 4;
      const int queenSideBit = (us == WHITE) ? 2 : 8;
      const int rookCode = makeCode(static_cast<int>(us), ROOK);
      if ((castlingRights & kingSideBit) != 0) {
        const int rookSq = makeSquare(7, homeRank);
        const int fSq = makeSquare(5, homeRank);
        const int gSq = makeSquare(6, homeRank);
        if (board.pieceAt(rookSq) == rookCode && board.pieceAt(fSq) < 0 &&
            board.pieceAt(gSq) < 0 && !board.squareAttacked(kingHome, them) &&
            !board.squareAttacked(fSq, them) && !board.squareAttacked(gSq, them)) {
          addMove(out, kingHome, gSq, 0);
        }
      }
      if ((castlingRights & queenSideBit) != 0) {
        const int rookSq = makeSquare(0, homeRank);
        const int dSq = makeSquare(3, homeRank);
        const int cSq = makeSquare(2, homeRank);
        const int bSq = makeSquare(1, homeRank);
        if (board.pieceAt(rookSq) == rookCode && board.pieceAt(dSq) < 0 &&
            board.pieceAt(cSq) < 0 && board.pieceAt(bSq) < 0 &&
            !board.squareAttacked(kingHome, them) && !board.squareAttacked(dSq, them) &&
            !board.squareAttacked(cSq, them)) {
          addMove(out, kingHome, cSq, 0);
        }
      }
    }
  }
}

// Keep only pseudo-legal moves that do not leave the mover's king attacked.
void filterLegal(const Board& board, const std::vector<Move>& pseudo,
                 std::vector<Move>& out) {
  out.clear();
  out.reserve(pseudo.size());
  const Color us = board.sideToMove();
  const Color them = opponentOf(us);
  for (const Move& m : pseudo) {
    // Defence in depth (audit H2): capturing the enemy king is NEVER
    // legal, even from an illegal FEN that slipped past setFen checks.
    const int victim = board.pieceAt(m.to);
    if (victim >= 0 && typeOfCode(victim) == KING) continue;
    Board copy = board;
    Undo undo{};
    copy.makeMove(m, undo);
    const int ks = copy.kingSquare(us);
    const bool kingSafe =
        (ks < 0 || ks >= 64) || !copy.squareAttacked(ks, them);
    if (kingSafe) out.push_back(m);
  }
}

struct ZobristTables {
  std::uint64_t piece[12][64];
  std::uint64_t castlingBit[4];
  std::uint64_t ep[8];
  std::uint64_t side;
};

ZobristTables makeZobristTables() {
  ZobristTables tables{};
  std::uint64_t state = 0x9E3779B97F4A7C15ULL;
  auto nextRandom = [&state]() -> std::uint64_t {
    std::uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
  };
  for (int code = 0; code < 12; ++code) {
    for (int sq = 0; sq < 64; ++sq) tables.piece[code][sq] = nextRandom();
  }
  for (int i = 0; i < 4; ++i) tables.castlingBit[i] = nextRandom();
  for (int i = 0; i < 8; ++i) tables.ep[i] = nextRandom();
  tables.side = nextRandom();
  return tables;
}

const ZobristTables& zobristTables() {
  static const ZobristTables tables = makeZobristTables();
  return tables;
}

}  // namespace

bool Board::squareAttacked(int sq, Color by) const {
  if (sq < 0 || sq >= 64) return false;
  const int f = fileOf(sq);
  const int r = rankOf(sq);
  const int byCode = static_cast<int>(by);

  // Pawn attacks: a white pawn attacks from one rank below the target,
  // a black pawn from one rank above it.
  {
    const int pawnRank = (by == WHITE) ? (r - 1) : (r + 1);
    const int pawnCode = makeCode(byCode, PAWN);
    if (pawnRank >= 0 && pawnRank < 8) {
      for (int i = 0; i < 2; ++i) {
        const int nf = f + ((i == 0) ? -1 : 1);
        if (nf < 0 || nf >= 8) continue;
        if (pieceAt(makeSquare(nf, pawnRank)) == pawnCode) return true;
      }
    }
  }

  // Knight attacks.
  {
    constexpr int knightDf[8] = {1, 2, 2, 1, -1, -2, -2, -1};
    constexpr int knightDr[8] = {2, 1, -1, -2, -2, -1, 1, 2};
    const int knightCode = makeCode(byCode, KNIGHT);
    for (int i = 0; i < 8; ++i) {
      const int nf = f + knightDf[i];
      const int nr = r + knightDr[i];
      if (!insideBoard(nf, nr)) continue;
      if (pieceAt(makeSquare(nf, nr)) == knightCode) return true;
    }
  }

  // King attacks.
  {
    const int kingCode = makeCode(byCode, KING);
    for (int df = -1; df <= 1; ++df) {
      for (int dr = -1; dr <= 1; ++dr) {
        if (df == 0 && dr == 0) continue;
        const int nf = f + df;
        const int nr = r + dr;
        if (!insideBoard(nf, nr)) continue;
        if (pieceAt(makeSquare(nf, nr)) == kingCode) return true;
      }
    }
  }

  // Sliding attacks along diagonals (bishop/queen) and orthogonals
  // (rook/queen), stopping at the first piece on each ray.
  {
    constexpr int diagDf[4] = {1, 1, -1, -1};
    constexpr int diagDr[4] = {1, -1, 1, -1};
    constexpr int orthDf[4] = {1, -1, 0, 0};
    constexpr int orthDr[4] = {0, 0, 1, -1};
    const int bishopCode = makeCode(byCode, BISHOP);
    const int rookCode = makeCode(byCode, ROOK);
    const int queenCode = makeCode(byCode, QUEEN);

    for (int d = 0; d < 4; ++d) {
      int nf = f;
      int nr = r;
      for (;;) {
        nf += diagDf[d];
        nr += diagDr[d];
        if (!insideBoard(nf, nr)) break;
        const int target = pieceAt(makeSquare(nf, nr));
        if (target < 0) continue;
        if (target == bishopCode || target == queenCode) return true;
        break;
      }
    }
    for (int d = 0; d < 4; ++d) {
      int nf = f;
      int nr = r;
      for (;;) {
        nf += orthDf[d];
        nr += orthDr[d];
        if (!insideBoard(nf, nr)) break;
        const int target = pieceAt(makeSquare(nf, nr));
        if (target < 0) continue;
        if (target == rookCode || target == queenCode) return true;
        break;
      }
    }
  }

  return false;
}

bool Board::inCheck(Color c) const {
  const int ks = kingSquare(c);
  if (ks < 0 || ks >= 64) return false;
  return squareAttacked(ks, opponentOf(c));
}

void Board::generateLegalMoves(std::vector<Move>& out) const {
  std::vector<Move> pseudo;
  pseudo.reserve(256);
  generatePseudo(*this, castling_, false, pseudo);
  filterLegal(*this, pseudo, out);
}

void Board::generateCaptures(std::vector<Move>& out) const {
  std::vector<Move> pseudo;
  pseudo.reserve(256);
  generatePseudo(*this, castling_, true, pseudo);
  filterLegal(*this, pseudo, out);
}

std::uint64_t Board::perft(int depth) {
  if (depth == 0) return 1;
  if (depth < 0) return 0;
  std::vector<Move> moves;
  moves.reserve(256);
  generateLegalMoves(moves);
  if (depth == 1) return static_cast<std::uint64_t>(moves.size());
  std::uint64_t nodes = 0;
  for (const Move& m : moves) {
    Undo undo{};
    makeMove(m, undo);
    nodes += perft(depth - 1);
    undoMove(m, undo);
  }
  return nodes;
}

std::uint64_t zobristPiece(int code, int sq) {
  if (code < 0 || code >= 12 || sq < 0 || sq >= 64) return 0;
  return zobristTables().piece[code][sq];
}

std::uint64_t zobristCastling(int castlingMask) {
  // XOR of the per-bit keys for the rights set in the mask (mask 0 -> 0).
  const unsigned int mask = static_cast<unsigned int>(castlingMask) & 15u;
  std::uint64_t h = 0;
  for (int bit = 0; bit < 4; ++bit) {
    if ((mask & (1u << bit)) != 0u) h ^= zobristTables().castlingBit[bit];
  }
  return h;
}

std::uint64_t zobristEp(int file) {
  if (file < 0 || file >= 8) return 0;
  return zobristTables().ep[file];
}

std::uint64_t zobristSide() { return zobristTables().side; }

std::string moveToUci(const Move& m) {
  std::string s;
  s.reserve(5);
  s.push_back(static_cast<char>('a' + fileOf(static_cast<int>(m.from))));
  s.push_back(static_cast<char>('1' + rankOf(static_cast<int>(m.from))));
  s.push_back(static_cast<char>('a' + fileOf(static_cast<int>(m.to))));
  s.push_back(static_cast<char>('1' + rankOf(static_cast<int>(m.to))));
  switch (static_cast<int>(m.promo)) {
    case KNIGHT: s.push_back('n'); break;
    case BISHOP: s.push_back('b'); break;
    case ROOK: s.push_back('r'); break;
    case QUEEN: s.push_back('q'); break;
    default: break;
  }
  return s;
}

bool moveFromUci(const Board& b, const std::string& s, Move& out) {
  // Trim surrounding whitespace (e.g. a trailing newline from UCI input).
  std::size_t begin = 0;
  while (begin < s.size() &&
         (s[begin] == ' ' || s[begin] == '\t' || s[begin] == '\r' || s[begin] == '\n')) {
    ++begin;
  }
  std::size_t end = s.size();
  while (end > begin &&
         (s[end - 1] == ' ' || s[end - 1] == '\t' || s[end - 1] == '\r' || s[end - 1] == '\n')) {
    --end;
  }
  const std::string needle = s.substr(begin, end - begin);
  if (needle.size() != 4 && needle.size() != 5) return false;
  std::vector<Move> moves;
  moves.reserve(256);
  b.generateLegalMoves(moves);
  for (const Move& m : moves) {
    if (moveToUci(m) == needle) {
      out = m;
      return true;
    }
  }
  return false;
}

}  // namespace nekofish
