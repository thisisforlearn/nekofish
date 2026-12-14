// Copyright (C) 2026 Vaibhav - nekofish. GPL-3.0-only. See LICENSE.
#include "nekofish/pgn_reader.hpp"

#include <algorithm>
#include <fstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace nekofish {
namespace {

void stripTrailingCr(std::string& s) {
  if (!s.empty() && s.back() == '\r') s.pop_back();
}

bool isBlankLine(const std::string& line) {
  for (char c : line) {
    if (c != ' ' && c != '\t' && c != '\r') return false;
  }
  return true;
}

std::size_t firstNonSpacePos(const std::string& line) {
  std::size_t i = 0;
  while (i < line.size() && (line[i] == ' ' || line[i] == '\t' || line[i] == '\r')) ++i;
  return i;
}

bool isEscapeLine(const std::string& line) {
  const std::size_t pos = firstNonSpacePos(line);
  return pos < line.size() && line[pos] == '%';
}

bool isHeaderLine(const std::string& line) {
  const std::size_t pos = firstNonSpacePos(line);
  return pos < line.size() && line[pos] == '[';
}

char asciiLower(char c) {
  return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
}

bool tagEqualsIgnoreCase(const std::string& tag, const char* expected) {
  std::size_t i = 0;
  while (expected[i] != '\0') {
    if (i >= tag.size() || asciiLower(tag[i]) != asciiLower(expected[i])) return false;
    ++i;
  }
  return i == tag.size();
}

// Parse one header line, capturing Result / FEN into `game`.
void parseHeaderLine(const std::string& line, RawGame& game) {
  const std::size_t bracket = line.find('[');
  if (bracket == std::string::npos) return;
  std::size_t i = bracket + 1;
  const auto skipSpaces = [&i, &line]() {
    while (i < line.size() && (line[i] == ' ' || line[i] == '\t')) ++i;
  };
  skipSpaces();
  const std::size_t tagStart = i;
  while (i < line.size() && line[i] != ' ' && line[i] != '\t' && line[i] != ']' &&
         line[i] != '"') {
    ++i;
  }
  const std::string tag = line.substr(tagStart, i - tagStart);
  skipSpaces();
  std::string value;
  if (i < line.size() && line[i] == '"') {
    ++i;
    while (i < line.size()) {
      const char c = line[i];
      if (c == '\\' && i + 1 < line.size() && (line[i + 1] == '"' || line[i + 1] == '\\')) {
        value.push_back(line[i + 1]);
        i += 2;
      } else if (c == '"') {
        ++i;
        break;
      } else {
        value.push_back(c);
        ++i;
      }
    }
  }
  if (tagEqualsIgnoreCase(tag, "Result")) {
    game.result = value;
  } else if (tagEqualsIgnoreCase(tag, "FEN")) {
    game.fen = value;
  }
}

bool isResultToken(const std::string& tok) {
  return tok == "1-0" || tok == "0-1" || tok == "1/2-1/2" || tok == "*";
}

struct MovetextState {
  bool inComment = false;
  int variationDepth = 0;
  std::string movetextResult;
  bool finishedByResult = false;
};

void processToken(const std::string& raw, RawGame& game, MovetextState& state) {
  if (raw.empty()) return;
  std::string tok = raw;

  // Strip a move-number prefix: digits followed by one or more dots.
  // Handles "1.", "1...", "1.e4", "23...e5"; a bare number+dots token
  // (remainder empty) is discarded entirely.
  std::size_t i = 0;
  while (i < tok.size() && tok[i] >= '0' && tok[i] <= '9') ++i;
  if (i > 0 && i < tok.size() && tok[i] == '.') {
    std::size_t j = i;
    while (j < tok.size() && tok[j] == '.') ++j;
    if (j == tok.size()) return;
    tok = tok.substr(j);
    if (tok.empty()) return;
  }
  // Bare ellipsis token ("...") with no move attached.
  if (tok.find_first_not_of('.') == std::string::npos) return;

  // NAG tokens: "$n" standalone, or a trailing "$n" glued to a token.
  const std::size_t dollar = tok.find('$');
  if (dollar == 0) return;
  if (dollar != std::string::npos) {
    tok = tok.substr(0, dollar);
    if (tok.empty()) return;
  }

  if (isResultToken(tok)) {
    state.movetextResult = tok;
    state.finishedByResult = true;
    return;
  }
  game.sanTokens.push_back(tok);
}

// Tokenize one movetext line, honoring comment/variation state that
// persists across lines.
void processMovetextLine(const std::string& line, RawGame& game, MovetextState& state) {
  std::string buf;
  const auto flush = [&buf, &game, &state]() {
    if (!buf.empty()) {
      processToken(buf, game, state);
      buf.clear();
    }
  };

  std::size_t i = 0;
  while (i < line.size() && !state.finishedByResult) {
    const char c = line[i];
    if (state.inComment) {
      if (c == '}') state.inComment = false;
      ++i;
      continue;
    }
    if (c == '{') {
      flush();
      if (state.finishedByResult) break;
      state.inComment = true;
      ++i;
      continue;
    }
    if (c == ';') {
      flush();
      break;  // rest of line is a comment
    }
    if (state.variationDepth > 0) {
      if (c == '(') ++state.variationDepth;
      else if (c == ')') --state.variationDepth;
      ++i;
      continue;
    }
    if (c == '(') {
      flush();
      if (state.finishedByResult) break;
      state.variationDepth = 1;
      ++i;
      continue;
    }
    if (c == '}' || c == ')') {
      flush();  // stray delimiter outside comment/variation
      ++i;
      continue;
    }
    if (c == ' ' || c == '\t' || c == '\r') {
      flush();
      ++i;
      continue;
    }
    buf.push_back(c);
    ++i;
  }
  if (!state.finishedByResult) flush();
}

std::string trimCopy(const std::string& s) {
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
  return s.substr(begin, end - begin);
}

bool startsWith(const std::string& s, const char* prefix) {
  const std::size_t n = std::string(prefix).size();
  return s.size() >= n && s.compare(0, n, prefix) == 0;
}

bool endsWith(const std::string& s, const std::string& suffix) {
  return s.size() >= suffix.size() &&
         s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

std::string normalizeSanInput(const std::string& input) {
  std::string s = trimCopy(input);
  while (!s.empty() && s.front() == '.') s.erase(s.begin());  // glued "...Nc6"
  if (startsWith(s, "o-o-o")) {
    s = std::string("O-O-O") + s.substr(5);
  } else if (startsWith(s, "o-o")) {
    s = std::string("O-O") + s.substr(3);
  }
  // Zero-form castling (longest first so "0-0-0" is not mangled by "0-0").
  if (startsWith(s, "0-0-0")) {
    s = std::string("O-O-O") + s.substr(5);
  } else if (startsWith(s, "0-0")) {
    s = std::string("O-O") + s.substr(3);
  }
  const char* epSuffixes[] = {" e.p.", "e.p.", " e.p", "e.p"};
  bool changed = true;
  while (changed) {
    changed = false;
    const std::string trimmed = trimCopy(s);
    if (trimmed != s) {
      s = trimmed;
      changed = true;
    }
    while (!s.empty()) {
      const char last = s.back();
      if (last == '+' || last == '#' || last == '!' || last == '?') {
        s.pop_back();
        changed = true;
      } else {
        break;
      }
    }
    for (const char* suffix : epSuffixes) {
      const std::string suf(suffix);
      if (endsWith(s, suf)) {
        s.erase(s.size() - suf.size());
        changed = true;
        break;
      }
    }
  }
  return trimCopy(s);
}

std::string squareNameOf(int sq) {
  std::string name;
  name.push_back(static_cast<char>('a' + fileOf(sq)));
  name.push_back(static_cast<char>('1' + rankOf(sq)));
  return name;
}

char pieceLetterOfType(int type) {
  switch (type) {
    case KNIGHT: return 'N';
    case BISHOP: return 'B';
    case ROOK: return 'R';
    case QUEEN: return 'Q';
    case KING: return 'K';
    case PAWN: return 'P';
    default: return '?';
  }
}

}  // namespace

struct PgnReader::Impl {
  std::ifstream in;
  std::uint64_t gamesRead = 0;
  bool truncatedInput = false;
  bool hasPending = false;
  std::string pending;

  bool readLine(std::string& out) {
    if (hasPending) {
      out = pending;
      pending.clear();
      hasPending = false;
      return true;
    }
    if (!std::getline(in, out)) return false;
    stripTrailingCr(out);
    return true;
  }

  void unreadLine(const std::string& line) {
    pending = line;
    hasPending = true;
  }
};

PgnReader::PgnReader(const std::string& path) : impl_(std::make_unique<Impl>()) {
  impl_->in.open(path);
  if (!impl_->in) {
    throw std::runtime_error("PgnReader: cannot open file: " + path);
  }
}

PgnReader::~PgnReader() = default;

bool PgnReader::next(RawGame& out) {
  if (!impl_) return false;
  Impl& impl = *impl_;

  // Outer loop: skip content-less segments (e.g. a lone comment line
  // between games) so a spurious empty segment never ends iteration
  // when a real game is pending behind it.
  while (true) {
    RawGame cur;
    bool foundHeader = false;
    MovetextState state;
    bool endedByBoundary = false;
    bool atEof = false;
    std::string line;

    // Seek the first content line of the game.
    bool haveFirst = false;
    bool firstIsHeader = false;
    while (true) {
      if (!impl.readLine(line)) {
        atEof = true;
        break;
      }
      if (isBlankLine(line) || isEscapeLine(line)) continue;
      haveFirst = true;
      firstIsHeader = isHeaderLine(line);
      break;
    }
    if (atEof) return false;
    if (!haveFirst) return false;  // unreachable, keeps flow explicit

    if (firstIsHeader) {
      foundHeader = true;
      std::string curLine = line;
      while (true) {
        parseHeaderLine(curLine, cur);
        if (!impl.readLine(line)) {
          atEof = true;
          break;
        }
        if (isBlankLine(line) || isEscapeLine(line)) continue;
        if (isHeaderLine(line)) {
          curLine = line;
          continue;
        }
        impl.unreadLine(line);  // first movetext line
        break;
      }
      if (atEof) {
        // Headers-only game at EOF.
        out = cur;
        ++impl.gamesRead;
        return true;
      }
    } else {
      impl.unreadLine(line);  // headerless movetext
    }

    // Movetext phase: consume lines until a following game header, a
    // result token, or EOF.
    while (true) {
      if (!impl.readLine(line)) {
        atEof = true;
        if (state.inComment || state.variationDepth > 0) {
          impl.truncatedInput = true;  // audit H1: EOF inside comment/variation
        }
        break;
      }
      if ((isBlankLine(line) || isEscapeLine(line)) && !state.inComment &&
          state.variationDepth == 0) {
        continue;
      }
      if (!state.inComment && state.variationDepth == 0 && isHeaderLine(line)) {
        impl.unreadLine(line);
        endedByBoundary = true;
        break;
      }
      processMovetextLine(line, cur, state);
      if (state.finishedByResult) break;
    }
    (void)atEof;

    if (!state.movetextResult.empty()) cur.result = state.movetextResult;
    cur.hasMovetextResult = state.finishedByResult;
    // Otherwise cur.result already holds the header Result (if any).

    const bool hasContent =
        foundHeader || !cur.sanTokens.empty() || !state.movetextResult.empty();
    if (!hasContent) {
      if (endedByBoundary) continue;  // pending header starts the next game
      return false;
    }
    out = cur;
    ++impl.gamesRead;
    return true;
  }
}

std::uint64_t PgnReader::gamesRead() const {
  return impl_ ? impl_->gamesRead : 0;
}

bool PgnReader::truncatedInput() const {
  return impl_ ? impl_->truncatedInput : false;
}

std::uint64_t countPgnGames(const std::string& path) {
  std::ifstream in(path);
  if (!in) return 0;
  std::uint64_t count = 0;
  std::string line;
  while (std::getline(in, line)) {
    stripTrailingCr(line);
    const std::size_t pos = firstNonSpacePos(line);
    if (pos < line.size() && line.compare(pos, 7, "[Event ") == 0) ++count;
  }
  return count;
}

std::string moveToSan(const Board& board, const Move& move) {
  if (move.from > 63 || move.to > 63) return "";
  const int piece = board.pieceAt(static_cast<int>(move.from));
  if (piece < 0) return "";
  const int type = typeOfCode(piece);
  const int color = colorOfCode(piece);
  const int from = static_cast<int>(move.from);
  const int to = static_cast<int>(move.to);
  // Audit C1 (R3): only a PAWN landing on the ep square is a capture;
  // any other piece moving there is a quiet move (SAN has no 'x').
  const bool capture =
      board.pieceAt(to) >= 0 || (type == PAWN && to == board.epSquare());

  std::string san;
  const int fromFile = fileOf(from);
  const int toFile = fileOf(to);
  if (type == KING && (toFile - fromFile == 2 || fromFile - toFile == 2)) {
    san = (toFile > fromFile) ? "O-O" : "O-O-O";
  } else if (type == PAWN) {
    if (capture) {
      san.push_back(static_cast<char>('a' + fromFile));
      san.push_back('x');
    }
    san += squareNameOf(to);
    if (move.promo != 0) {
      san.push_back('=');
      san.push_back(pieceLetterOfType(static_cast<int>(move.promo)));
    }
  } else {
    san.push_back(pieceLetterOfType(type));
    // Disambiguation against other legal moves of the same piece
    // type+color landing on the same destination from another square.
    std::vector<Move> legal;
    board.generateLegalMoves(legal);
    bool anyOther = false;
    bool sharesFile = false;
    bool sharesRank = false;
    for (const Move& other : legal) {
      if (other == move) continue;
      if (static_cast<int>(other.to) != to) continue;
      if (static_cast<int>(other.from) == from) continue;
      if (other.from > 63) continue;
      const int otherPiece = board.pieceAt(static_cast<int>(other.from));
      if (otherPiece < 0) continue;
      if (typeOfCode(otherPiece) != type || colorOfCode(otherPiece) != color) continue;
      anyOther = true;
      if (fileOf(static_cast<int>(other.from)) == fromFile) sharesFile = true;
      if (rankOf(static_cast<int>(other.from)) == rankOf(from)) sharesRank = true;
    }
    if (anyOther) {
      if (!sharesFile) {
        san.push_back(static_cast<char>('a' + fromFile));
      } else if (!sharesRank) {
        san.push_back(static_cast<char>('1' + rankOf(from)));
      } else {
        san.push_back(static_cast<char>('a' + fromFile));
        san.push_back(static_cast<char>('1' + rankOf(from)));
      }
    }
    if (capture) san.push_back('x');
    san += squareNameOf(to);
  }

  // Check / checkmate suffix.
  Board copy = board;
  Undo undo;
  copy.makeMove(move, undo);
  const Color opponent = copy.sideToMove();
  if (copy.inCheck(opponent)) {
    std::vector<Move> replies;
    copy.generateLegalMoves(replies);
    san.push_back(replies.empty() ? '#' : '+');
  }
  return san;
}

bool sanToMove(const Board& board, const std::string& san, Move& out) {
  const std::string normalized = normalizeSanInput(san);
  if (normalized.empty()) return false;
  std::vector<Move> legal;
  board.generateLegalMoves(legal);

  // Semantic-primary matching (audit perf): parse the input ONCE into
  // fields and match legal moves by fields -- no per-candidate SAN
  // generation (moveToSan does disambiguation scans + board copies).
  // Handles over-disambiguation ("Nb1d2"), bare promo ("a8Q"), missing
  // 'x' tolerated only via exact-flag consistency below. Falls through
  // to the exact-canonical loop when semantic matching is not unique.
  {
    const auto typeOfLetter = [](char c) -> int {
      switch (c) {
        case 'N': return KNIGHT;
        case 'B': return BISHOP;
        case 'R': return ROOK;
        case 'Q': return QUEEN;
        case 'K': return KING;
        default: return -1;
      }
    };
    std::string s = normalized;
    int promoType = 0;
    if (s.size() >= 3) {
      const int pt = typeOfLetter(s.back());
      const char df0 = s[s.size() - 3];
      const char dr0 = s[s.size() - 2];
      if (pt > 0 && df0 >= 'a' && df0 <= 'h' && dr0 >= '1' && dr0 <= '8') {
        promoType = pt;
        s.pop_back();
        if (!s.empty() && s.back() == '=') s.pop_back();
      }
    }
    if (s.size() >= 2) {
      const char df = s[s.size() - 2];
      const char dr = s[s.size() - 1];
      if (df >= 'a' && df <= 'h' && dr >= '1' && dr <= '8') {
        const int dest = makeSquare(df - 'a', dr - '1');
        std::string pre = s.substr(0, s.size() - 2);
        const bool capture = pre.find('x') != std::string::npos;
        pre.erase(std::remove(pre.begin(), pre.end(), 'x'), pre.end());
        int type = PAWN;
        std::size_t pi = 0;
        if (!pre.empty() && typeOfLetter(pre[0]) > 0) {
          type = typeOfLetter(pre[0]);
          pi = 1;
        }
        int fromFile = -1, fromRank = -1;
        bool fieldsOk = true;
        for (std::size_t k = pi; k < pre.size(); ++k) {
          if (pre[k] >= 'a' && pre[k] <= 'h') fromFile = pre[k] - 'a';
          else if (pre[k] >= '1' && pre[k] <= '8') fromRank = pre[k] - '1';
          else fieldsOk = false;
        }
        if (fieldsOk) {
          int matches = 0;
          Move found = Move::none();
          for (const Move& move : legal) {
            const int piece = board.pieceAt(static_cast<int>(move.from));
            if (piece < 0 || typeOfCode(piece) != type) continue;
            if (static_cast<int>(move.to) != dest) continue;
            if (promoType != 0 ? static_cast<int>(move.promo) != promoType
                               : move.promo != 0) continue;
            const bool isCapture =
                board.pieceAt(dest) >= 0 ||
                (type == PAWN && dest == board.epSquare());  // audit C1 (R3)
            if (isCapture != capture) continue;
            if (fromFile >= 0 && fileOf(static_cast<int>(move.from)) != fromFile) continue;
            if (fromRank >= 0 && rankOf(static_cast<int>(move.from)) != fromRank) continue;
            found = move;
            ++matches;
          }
          if (matches == 1) {
            out = found;
            return true;
          }
        }
      }
    }
  }

  for (const Move& move : legal) {
    const std::string generated = moveToSan(board, move);
    std::string withoutSuffix = generated;
    if (!withoutSuffix.empty() &&
        (withoutSuffix.back() == '+' || withoutSuffix.back() == '#')) {
      withoutSuffix.pop_back();
    }
    if (normalized == generated || normalized == withoutSuffix) {
      out = move;
      return true;
    }
  }

  // Semantic fallback (audit Medium): over-disambiguated or otherwise
  // non-canonical SAN ("Nb1d2", "N1d2", "a8Q", "Bb5?." already stripped)
  // is parsed into fields and matched against legal moves semantically,
  // like python-chess parse_san. Exact-canonical ambiguity (0 matches
  // or >1 semantic matches) still fails.
  {
    const auto typeOfLetter = [](char c) -> int {
      switch (c) {
        case 'N': return KNIGHT;
        case 'B': return BISHOP;
        case 'R': return ROOK;
        case 'Q': return QUEEN;
        case 'K': return KING;
        default: return -1;
      }
    };
    std::string s = normalized;
    int promoType = 0;
    if (s.size() >= 3) {
      const int pt = typeOfLetter(s.back());
      const char destFileCh = s[s.size() - 3];
      const char destRankCh = s[s.size() - 2];
      if (pt > 0 && destFileCh >= 'a' && destFileCh <= 'h' && destRankCh >= '1' &&
          destRankCh <= '8') {
        promoType = pt;
        s.pop_back();
        if (!s.empty() && s.back() == '=') s.pop_back();
      }
    }
    if (s.size() >= 2) {
      const char df = s[s.size() - 2];
      const char dr = s[s.size() - 1];
      if (df >= 'a' && df <= 'h' && dr >= '1' && dr <= '8') {
        const int dest = makeSquare(df - 'a', dr - '1');
        std::string pre = s.substr(0, s.size() - 2);
        const bool capture = pre.find('x') != std::string::npos;
        pre.erase(std::remove(pre.begin(), pre.end(), 'x'), pre.end());
        int type = PAWN;
        std::size_t pi = 0;
        if (!pre.empty() && typeOfLetter(pre[0]) > 0) {
          type = typeOfLetter(pre[0]);
          pi = 1;
        }
        int fromFile = -1, fromRank = -1;
        bool fieldsOk = true;
        for (std::size_t k = pi; k < pre.size(); ++k) {
          if (pre[k] >= 'a' && pre[k] <= 'h') fromFile = pre[k] - 'a';
          else if (pre[k] >= '1' && pre[k] <= '8') fromRank = pre[k] - '1';
          else fieldsOk = false;
        }
        if (fieldsOk) {
          int matches = 0;
          Move found = Move::none();
          for (const Move& move : legal) {
            const int piece = board.pieceAt(static_cast<int>(move.from));
            if (piece < 0 || typeOfCode(piece) != type) continue;
            if (static_cast<int>(move.to) != dest) continue;
            if (promoType != 0 ? static_cast<int>(move.promo) != promoType
                               : move.promo != 0) continue;
            const bool isCapture =
                board.pieceAt(dest) >= 0 ||
                (type == PAWN && dest == board.epSquare());  // audit C1 (R3)
            if (isCapture != capture) continue;
            if (fromFile >= 0 && fileOf(static_cast<int>(move.from)) != fromFile) continue;
            if (fromRank >= 0 && rankOf(static_cast<int>(move.from)) != fromRank) continue;
            found = move;
            ++matches;
          }
          if (matches == 1) {
            out = found;
            return true;
          }
        }
      }
    }
  }
  return false;
}

}  // namespace nekofish
