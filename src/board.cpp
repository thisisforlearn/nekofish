// Copyright (C) 2026 Vaibhav - nekofish. GPL-3.0-only. See LICENSE.
#include "nekofish/board.hpp"

#include <cassert>
#include <climits>
#include <sstream>
#include <string>

namespace nekofish {
namespace {

int pieceCodeFromChar(char c) {
  switch (c) {
    case 'P': return makeCode(WHITE, PAWN);
    case 'N': return makeCode(WHITE, KNIGHT);
    case 'B': return makeCode(WHITE, BISHOP);
    case 'R': return makeCode(WHITE, ROOK);
    case 'Q': return makeCode(WHITE, QUEEN);
    case 'K': return makeCode(WHITE, KING);
    case 'p': return makeCode(BLACK, PAWN);
    case 'n': return makeCode(BLACK, KNIGHT);
    case 'b': return makeCode(BLACK, BISHOP);
    case 'r': return makeCode(BLACK, ROOK);
    case 'q': return makeCode(BLACK, QUEEN);
    case 'k': return makeCode(BLACK, KING);
    default: return -1;
  }
}

char pieceCharFromCode(int code) {
  const char whiteChars[] = "PNBRQK";
  const char blackChars[] = "pnbrqk";
  return colorOfCode(code) == WHITE ? whiteChars[typeOfCode(code)]
                                     : blackChars[typeOfCode(code)];
}

// Digits only (no sign), value in [minValue, INT_MAX].
bool parseClockField(const std::string& s, int minValue, int& out) {
  if (s.empty()) return false;
  long long value = 0;
  for (char c : s) {
    if (c < '0' || c > '9') return false;
    value = value * 10 + (c - '0');
    if (value > INT_MAX) return false;
  }
  if (value < minValue) return false;
  out = static_cast<int>(value);
  return true;
}

int absDiff(int a, int b) { return a >= b ? a - b : b - a; }

}  // namespace

Board::Board() {
  for (int sq = 0; sq < 64; ++sq) piece_[sq] = -1;
  setStartpos();
}

void Board::setStartpos() {
  for (int c = 0; c < 2; ++c)
    for (int t = 0; t < 6; ++t) bb_[c][t] = 0;
  for (int sq = 0; sq < 64; ++sq) piece_[sq] = -1;
  kingSq_[WHITE] = -1;
  kingSq_[BLACK] = -1;
  stm_ = WHITE;
  castling_ = 0xF;  // KQkq
  epSquare_ = -1;
  halfmove_ = 0;
  fullmove_ = 1;
  hash_ = 0;

  const int backRank[8] = {ROOK, KNIGHT, BISHOP, QUEEN, KING, BISHOP, KNIGHT, ROOK};
  for (int file = 0; file < 8; ++file) {
    putPiece(makeSquare(file, 0), makeCode(WHITE, backRank[file]));
    putPiece(makeSquare(file, 1), makeCode(WHITE, PAWN));
    putPiece(makeSquare(file, 6), makeCode(BLACK, PAWN));
    putPiece(makeSquare(file, 7), makeCode(BLACK, backRank[file]));
  }
  recomputeHash();
}

bool Board::setFen(const std::string& fen) {
  Board backup = *this;  // rollback if post-commit legality validation fails
  std::string placement, sideTok, castTok, epTok, halfTok, fullTok, extraTok;
  std::istringstream iss(fen);
  if (!(iss >> placement)) return false;
  const bool hasSide = static_cast<bool>(iss >> sideTok);
  const bool hasCast = hasSide && static_cast<bool>(iss >> castTok);
  const bool hasEp = hasCast && static_cast<bool>(iss >> epTok);
  const bool hasHalf = hasEp && static_cast<bool>(iss >> halfTok);
  const bool hasFull = hasHalf && static_cast<bool>(iss >> fullTok);
  if (iss >> extraTok) return false;

  // Parse everything into locals; *this is only touched on full success.
  int newPiece[64];
  for (int sq = 0; sq < 64; ++sq) newPiece[sq] = -1;
  int newKingSq[2] = {-1, -1};
  int kingCount[2] = {0, 0};

  int rank = 7;
  int file = 0;
  int slashes = 0;
  bool prevDigit = false;
  for (char c : placement) {
    if (c == '/') {
      if (file != 8 || rank == 0) return false;
      --rank;
      file = 0;
      ++slashes;
      prevDigit = false;
      continue;
    }
    if (c >= '0' && c <= '9') {
      if (c == '0' || c == '9' || prevDigit) return false;
      const int n = c - '0';
      if (file + n > 8) return false;
      file += n;
      prevDigit = true;
      continue;
    }
    const int code = pieceCodeFromChar(c);
    if (code < 0 || file >= 8) return false;
    prevDigit = false;
    const int type = typeOfCode(code);
    const int color = colorOfCode(code);
    if (type == PAWN && (rank == 0 || rank == 7)) return false;
    const int sq = makeSquare(file, rank);
    newPiece[sq] = code;
    if (type == KING) {
      if (++kingCount[color] > 1) return false;
      newKingSq[color] = sq;
    }
    ++file;
  }
  if (slashes != 7 || rank != 0 || file != 8) return false;
  if (kingCount[WHITE] != 1 || kingCount[BLACK] != 1) return false;

  // Audit H2: piece/pawn counts + king adjacency (illegal FENs must not
  // reach movegen, which would otherwise generate king captures).
  {
    int pawnCount[2] = {0, 0};
    int pieceCount[2] = {0, 0};
    for (int sq = 0; sq < 64; ++sq) {
      const int code = newPiece[sq];
      if (code < 0) continue;
      pieceCount[colorOfCode(code)]++;
      if (typeOfCode(code) == PAWN) pawnCount[colorOfCode(code)]++;
    }
    if (pawnCount[WHITE] > 8 || pawnCount[BLACK] > 8) return false;
    if (pieceCount[WHITE] > 16 || pieceCount[BLACK] > 16) return false;
    const int wk = newKingSq[WHITE], bk = newKingSq[BLACK];
    if (absDiff(fileOf(wk), fileOf(bk)) <= 1 && absDiff(rankOf(wk), rankOf(bk)) <= 1)
      return false;  // adjacent kings
  }

  Color newStm = WHITE;
  if (hasSide) {
    if (sideTok == "w") {
      newStm = WHITE;
    } else if (sideTok == "b") {
      newStm = BLACK;
    } else {
      return false;
    }
  }

  int newCastling = 0;
  if (hasCast && castTok != "-") {
    if (castTok.empty()) return false;
    for (char c : castTok) {
      int bit = 0;
      switch (c) {
        case 'K': bit = 0x1; break;
        case 'Q': bit = 0x2; break;
        case 'k': bit = 0x4; break;
        case 'q': bit = 0x8; break;
        default: return false;
      }
      if (newCastling & bit) return false;  // duplicate right
      newCastling |= bit;
    }
    // Audit M3: claimed castling rights require king+rook on home squares.
    if ((newCastling & 0x1) && !(newKingSq[WHITE] == 4 && newPiece[7] == makeCode(WHITE, ROOK))) return false;
    if ((newCastling & 0x2) && !(newKingSq[WHITE] == 4 && newPiece[0] == makeCode(WHITE, ROOK))) return false;
    if ((newCastling & 0x4) && !(newKingSq[BLACK] == 60 && newPiece[63] == makeCode(BLACK, ROOK))) return false;
    if ((newCastling & 0x8) && !(newKingSq[BLACK] == 60 && newPiece[56] == makeCode(BLACK, ROOK))) return false;
  }

  int newEp = -1;
  if (hasEp && epTok != "-") {
    if (epTok.size() != 2) return false;
    const int epFile = epTok[0] - 'a';
    if (epFile < 0 || epFile > 7) return false;
    int epRank = -1;
    if (epTok[1] == '3') {
      epRank = 2;
    } else if (epTok[1] == '6') {
      epRank = 5;
    } else {
      return false;
    }
    newEp = makeSquare(epFile, epRank);
    // Audit M3: ep square must agree with side to move and the double
    // push that created it (pawn present, ep+origin squares empty).
    const bool epForWhite = (newStm == WHITE);
    if (epForWhite && epRank != 5) return false;
    if (!epForWhite && epRank != 2) return false;
    const int pawnRank = epForWhite ? 4 : 3;
    const int originRank = epForWhite ? 6 : 1;
    const int pawnCode = makeCode(epForWhite ? BLACK : WHITE, PAWN);
    if (newPiece[makeSquare(epFile, pawnRank)] != pawnCode) return false;
    if (newPiece[newEp] != -1) return false;
    if (newPiece[makeSquare(epFile, originRank)] != -1) return false;
  }

  int newHalfmove = 0;
  int newFullmove = 1;
  if (hasHalf && !parseClockField(halfTok, 0, newHalfmove)) return false;
  if (hasFull && !parseClockField(fullTok, 1, newFullmove)) return false;
  // Audit H3: cap clocks far below INT_MAX so makeMove increments can
  // never signed-overflow (UB), whatever untrusted FEN arrives.
  if (newHalfmove > 10000 || newFullmove > 100000) return false;

  // Commit.
  for (int c = 0; c < 2; ++c)
    for (int t = 0; t < 6; ++t) bb_[c][t] = 0;
  for (int sq = 0; sq < 64; ++sq) {
    piece_[sq] = newPiece[sq];
    const int code = newPiece[sq];
    if (code >= 0) bb_[colorOfCode(code)][typeOfCode(code)] |= (1ULL << sq);
  }
  kingSq_[WHITE] = newKingSq[WHITE];
  kingSq_[BLACK] = newKingSq[BLACK];
  stm_ = newStm;
  castling_ = newCastling;
  epSquare_ = newEp;
  halfmove_ = newHalfmove;
  fullmove_ = newFullmove;
  recomputeHash();
  // Audit H2: the side NOT to move may not be in check (unreachable in
  // legal play; accepting it lets movegen "capture" the enemy king).
  if (squareAttacked(kingSq_[stm_ ^ 1], stm_)) {
    *this = backup;
    return false;
  }
  return true;
}

std::string Board::fen() const {
  std::string out;
  out.reserve(90);
  for (int rank = 7; rank >= 0; --rank) {
    int empty = 0;
    for (int file = 0; file < 8; ++file) {
      const int code = piece_[makeSquare(file, rank)];
      if (code < 0) {
        ++empty;
      } else {
        if (empty > 0) {
          out += static_cast<char>('0' + empty);
          empty = 0;
        }
        out += pieceCharFromCode(code);
      }
    }
    if (empty > 0) out += static_cast<char>('0' + empty);
    if (rank > 0) out += '/';
  }
  out += ' ';
  out += (stm_ == WHITE ? 'w' : 'b');
  out += ' ';
  std::string cast;
  if (castling_ & 0x1) cast += 'K';
  if (castling_ & 0x2) cast += 'Q';
  if (castling_ & 0x4) cast += 'k';
  if (castling_ & 0x8) cast += 'q';
  out += cast.empty() ? "-" : cast;
  out += ' ';
  if (epSquare_ < 0) {
    out += '-';
  } else {
    out += static_cast<char>('a' + fileOf(epSquare_));
    out += static_cast<char>('1' + rankOf(epSquare_));
  }
  out += ' ';
  out += std::to_string(halfmove_);
  out += ' ';
  out += std::to_string(fullmove_);
  return out;
}

bool Board::epHashActive() const {
  // Audit L1: the ep file is hashed only when a pawn of the side to
  // move can actually capture en passant (Stockfish-style suppression),
  // so identical placements hash identically with/without a phantom ep.
  if (epSquare_ < 0) return false;
  const int f = fileOf(epSquare_);
  const int r = rankOf(epSquare_);
  const int pawnRank = (stm_ == WHITE) ? r - 1 : r + 1;
  if (pawnRank < 0 || pawnRank > 7) return false;
  const int pawnCode = makeCode(stm_, PAWN);
  for (int df = -1; df <= 1; df += 2) {
    const int nf = f + df;
    if (nf < 0 || nf > 7) continue;
    if (piece_[makeSquare(nf, pawnRank)] == pawnCode) return true;
  }
  return false;
}

void Board::recomputeHash() {
  hash_ = 0;
  for (int sq = 0; sq < 64; ++sq) {
    const int code = piece_[sq];
    if (code >= 0) hash_ ^= zobristPiece(code, sq);
  }
  hash_ ^= zobristCastling(castling_);
  if (epHashActive()) hash_ ^= zobristEp(fileOf(epSquare_));
  if (stm_ == BLACK) hash_ ^= zobristSide();
}

void Board::putPiece(int sq, int code) {
  if (sq < 0 || sq >= 64 || code < 0 || code > 11) return;
  if (piece_[sq] >= 0) removePiece2(sq);
  bb_[colorOfCode(code)][typeOfCode(code)] |= (1ULL << sq);
  piece_[sq] = code;
  if (typeOfCode(code) == KING) kingSq_[colorOfCode(code)] = sq;
  // hash_ intentionally untouched; callers maintain it (see makeMove).
}

void Board::removePiece2(int sq) {
  if (sq < 0 || sq >= 64) return;
  const int code = piece_[sq];
  if (code < 0) return;
  bb_[colorOfCode(code)][typeOfCode(code)] &= ~(1ULL << sq);
  piece_[sq] = -1;
  if (typeOfCode(code) == KING) kingSq_[colorOfCode(code)] = -1;
  // hash_ intentionally untouched; callers maintain it (see makeMove).
}

void Board::makeMove(const Move& m, Undo& u) {
  // Fill Undo first so the snapshot is complete even on the guards below.
  u.move = m;
  u.captured = -1;
  u.capturedSquare = -1;
  u.castling = castling_;
  u.epSquare = epSquare_;
  u.halfmove = halfmove_;
  u.fullmove = fullmove_;
  u.hash = hash_;

  const int from = m.from;
  const int to = m.to;
  assert(from >= 0 && from < 64 && to >= 0 && to < 64);
  if (from < 0 || from >= 64 || to < 0 || to >= 64) return;
  if (from == to && m.promo == 0) return;  // null move: nothing to do
  const int movingCode = piece_[from];
  assert(movingCode >= 0);
  if (movingCode < 0) return;

  const int moverColor = colorOfCode(movingCode);
  const int movingType = typeOfCode(movingCode);
  const bool isPawn = movingType == PAWN;

  // En-passant capture: pawn moves diagonally onto the (empty) ep square;
  // the captured pawn sits beside the mover, on the mover's rank.
  const int epCapturedSq = makeSquare(fileOf(to), rankOf(from));
  const bool isEpCapture = isPawn && epSquare_ >= 0 && to == epSquare_ &&
                           piece_[to] < 0 && fileOf(from) != fileOf(to) &&
                           piece_[epCapturedSq] >= 0 &&
                           typeOfCode(piece_[epCapturedSq]) == PAWN &&
                           colorOfCode(piece_[epCapturedSq]) != moverColor;
  if (isEpCapture) {
    u.captured = piece_[epCapturedSq];
    u.capturedSquare = epCapturedSq;
  } else if (piece_[to] >= 0) {
    u.captured = piece_[to];
    u.capturedSquare = to;
  }
  const bool isCapture = u.captured >= 0;

  // Castling: king moving two files. promo is a PieceType (KNIGHT..QUEEN)
  // when set, so it can never coincide with a king move.
  const bool isCastle = movingType == KING &&
                        absDiff(fileOf(to), fileOf(from)) == 2;
  int rookFrom = -1, rookTo = -1, rookCode = -1;
  if (isCastle) {
    if (fileOf(to) > fileOf(from)) {  // kingside
      rookFrom = makeSquare(7, rankOf(from));
      rookTo = makeSquare(5, rankOf(from));
    } else {  // queenside
      rookFrom = makeSquare(0, rankOf(from));
      rookTo = makeSquare(3, rankOf(from));
    }
    rookCode = piece_[rookFrom];
    assert(rookCode >= 0 && typeOfCode(rookCode) == ROOK);
    if (rookCode < 0 || typeOfCode(rookCode) != ROOK) rookCode = -1;
  }

  // Promotion: m.promo holds the promoted-to PieceType (KNIGHT..QUEEN).
  int promoType = QUEEN;
  if (m.promo != 0) {
    promoType = (m.promo >= KNIGHT && m.promo <= QUEEN)
                    ? static_cast<int>(m.promo)
                    : static_cast<int>(QUEEN);
  }
  const int placedCode =
      m.promo != 0 ? makeCode(moverColor, promoType) : movingCode;

  // New castling rights.
  int newCastling = castling_;
  auto clearRightForSquare = [&newCastling](int sq, int color) {
    if (color == WHITE) {
      if (sq == 0) newCastling &= ~0x2;       // a1: lose WQ
      else if (sq == 7) newCastling &= ~0x1;  // h1: lose WK
    } else {
      if (sq == 56) newCastling &= ~0x8;      // a8: lose BQ
      else if (sq == 63) newCastling &= ~0x4; // h8: lose BK
    }
  };
  if (movingType == KING) {
    newCastling &= (moverColor == WHITE) ? ~0x3 : ~0xC;
  }
  if (movingType == ROOK) clearRightForSquare(from, moverColor);
  if (u.captured >= 0 && typeOfCode(u.captured) == ROOK) {
    clearRightForSquare(u.capturedSquare, colorOfCode(u.captured));
  }

  // New en-passant square: the skipped square of a double push.
  int newEp = -1;
  if (isPawn && absDiff(rankOf(to), rankOf(from)) == 2) {
    newEp = makeSquare(fileOf(from), (rankOf(from) + rankOf(to)) / 2);
  }

  // Incremental hash: xor out old castling/ep/side and the changed piece
  // bits, then xor in the new castling/ep below. Side is xored
  // unconditionally because stm always flips exactly once here.
  const bool oldEpActive = epHashActive();
  hash_ ^= zobristCastling(castling_);
  if (oldEpActive) hash_ ^= zobristEp(fileOf(epSquare_));
  hash_ ^= zobristSide();
  if (isCapture) hash_ ^= zobristPiece(u.captured, u.capturedSquare);
  hash_ ^= zobristPiece(movingCode, from);
  hash_ ^= zobristPiece(placedCode, to);
  if (isCastle && rookCode >= 0) {
    hash_ ^= zobristPiece(rookCode, rookFrom);
    hash_ ^= zobristPiece(rookCode, rookTo);
  }

  // Piece mutation (helpers keep bb_/piece_/kingSq_ consistent; no hash).
  if (isEpCapture) {
    removePiece2(epCapturedSq);
  } else if (isCapture) {
    removePiece2(to);
  }
  removePiece2(from);
  putPiece(to, placedCode);
  if (isCastle && rookCode >= 0) {
    removePiece2(rookFrom);
    putPiece(rookTo, rookCode);
  }

  castling_ = newCastling;
  epSquare_ = newEp;
  hash_ ^= zobristCastling(newCastling);

  // Saturating clocks (audit H3 + R2 consistency): caps MATCH setFen's
  // acceptance caps (10000 / 100000) so fen() output is always re-parseable.
  halfmove_ = (isPawn || isCapture) ? 0 : (halfmove_ >= 10000 ? 10000 : halfmove_ + 1);
  if (moverColor == BLACK && fullmove_ < 100000) ++fullmove_;
  stm_ = static_cast<Color>(stm_ ^ 1);
  if (epHashActive()) hash_ ^= zobristEp(fileOf(epSquare_));
}

void Board::undoMove(const Move& m, const Undo& u) {
  const int from = m.from;
  const int to = m.to;
  assert(from >= 0 && from < 64 && to >= 0 && to < 64);
  if (from < 0 || from >= 64 || to < 0 || to >= 64) return;
  if (from == to && m.promo == 0) return;  // mirrors makeMove's null guard
  const int placedCode = piece_[to];
  assert(placedCode >= 0);
  if (placedCode < 0) return;

  const int moverColor = colorOfCode(placedCode);
  const int placedType = typeOfCode(placedCode);
  const int originalCode =
      m.promo != 0 ? makeCode(moverColor, PAWN) : placedCode;

  const bool isCastle = m.promo == 0 && placedType == KING &&
                        absDiff(fileOf(to), fileOf(from)) == 2;
  int rookFrom = -1, rookTo = -1, rookCode = -1;
  if (isCastle) {
    if (fileOf(to) > fileOf(from)) {  // kingside
      rookFrom = makeSquare(7, rankOf(from));
      rookTo = makeSquare(5, rankOf(from));
    } else {  // queenside
      rookFrom = makeSquare(0, rankOf(from));
      rookTo = makeSquare(3, rankOf(from));
    }
    rookCode = piece_[rookTo];
    assert(rookCode >= 0 && typeOfCode(rookCode) == ROOK);
    if (rookCode < 0 || typeOfCode(rookCode) != ROOK) rookCode = -1;
  }

  removePiece2(to);
  putPiece(from, originalCode);
  if (isCastle && rookCode >= 0) {
    removePiece2(rookTo);
    putPiece(rookFrom, rookCode);
  }
  if (u.captured >= 0) putPiece(u.capturedSquare, u.captured);

  castling_ = u.castling;
  epSquare_ = u.epSquare;
  halfmove_ = u.halfmove;
  fullmove_ = u.fullmove;  // exact snapshot (audit R3 Low-1: saturation-safe)
  hash_ = u.hash;
  stm_ = static_cast<Color>(moverColor);
}

bool Board::isLegal(const Move& m) const {
  std::vector<Move> moves;
  moves.reserve(256);
  generateLegalMoves(moves);
  for (const Move& legal : moves) {
    if (legal == m) return true;
  }
  return false;
}

bool Board::isRepetition(int /*plyFromRootHint*/) const {
  // Board keeps no history; repetition detection is owned by search.
  return false;
}

}  // namespace nekofish
