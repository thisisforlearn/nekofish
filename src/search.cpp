// Copyright (C) 2026 Vaibhav - nekofish. GPL-3.0-only. See LICENSE.
#include "nekofish/search.hpp"

#include "nekofish/eval.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace nekofish {
namespace {

// Internal scores use a large INF so mate scores (-INF+ply .. INF-ply) are
// preferred when the mating distance is shorter.
constexpr int kInf = 100000;
constexpr int kMateScore = 100000;
constexpr int kMateThreshold = 99000;
constexpr int kMaxPly = 128;
constexpr std::size_t kTtSize = std::size_t{1} << 20;
constexpr std::uint8_t kFlagExact = 0;
constexpr std::uint8_t kFlagLower = 1;
constexpr std::uint8_t kFlagUpper = 2;
constexpr int kPieceValues[6] = {100, 320, 330, 500, 1000, 20000};

// Repetition: in-tree path hashes + UCI-supplied game history; a
// repeated position (same hash, same stm, within the halfmove window)
// scores 0 at ply>0 (twofold-in-search = draw, standard practice).

int scoreToCp(int score) {
  if (score > kMateThreshold) {
    const int matePly = kMateScore - score;
    return std::clamp(31000 - matePly, 0, 31000);
  }
  if (score < -kMateThreshold) {
    const int matePly = kMateScore + score;
    return std::clamp(-(31000 - matePly), -31000, 0);
  }
  return std::clamp(score, -31000, 31000);
}

// TtEntry is defined in search.hpp (Searcher owns a persistent TT).

struct RootResult {
  Move best = Move::none();
  int score = 0;
  std::vector<Move> pv;
  bool completed = false;
};

std::vector<Move> validatedPv(const Board& root, const std::vector<Move>& pv) {
  std::vector<Move> out;
  Board b = root;
  for (const Move& m : pv) {
    if (!b.isLegal(m)) break;
    out.push_back(m);
    Undo u;
    b.makeMove(m, u);
    if (b.halfmoveClock() >= 100) break;
  }
  return out;
}

struct SearchContext {
  Board& board_;
  const NeuralNet* net_;
  bool netReady_;
  const SearchLimits& limits_;
  std::atomic<std::uint64_t>& nodes_;
  std::atomic<bool>& stopped_;
  std::atomic<std::uint64_t>& stopEpoch_;
  std::uint64_t stopEpochAtStart_;
  std::chrono::steady_clock::time_point start_;
  bool hasDeadline_;
  std::int64_t budgetMs_;
  std::vector<NeuralNet::State> nnueStack_;
  std::vector<TtEntry>& tt_;
  std::vector<std::uint64_t> history_;  // game history + root + path hashes
  Move killers_[kMaxPly + 1][2];
  int histHeuristic_[64][64]{};  // move-ordering heuristic (not path hashes)
  Move pvTable_[kMaxPly + 1][kMaxPly + 1];
  int pvLength_[kMaxPly + 1]{};

  SearchContext(Board& board, const NeuralNet* net, bool netReady,
                const SearchLimits& limits, std::atomic<std::uint64_t>& nodes,
                std::atomic<bool>& stopped,
                std::atomic<std::uint64_t>& stopEpoch,
                std::uint64_t stopEpochAtStart,
                std::vector<TtEntry>& tt,
                std::chrono::steady_clock::time_point start, bool hasDeadline,
                std::int64_t budgetMs)
      : board_(board),
        net_(net),
        netReady_(netReady),
        limits_(limits),
        nodes_(nodes),
        stopped_(stopped),
        stopEpoch_(stopEpoch),
        stopEpochAtStart_(stopEpochAtStart),
        start_(start),
        hasDeadline_(hasDeadline),
        budgetMs_(budgetMs),
        tt_(tt) {
    nnueStack_.assign(256, NeuralNet::State{});
    if (netReady_) nnueStack_[0] = net_->refresh(board_);
    if (tt_.empty()) tt_.assign(kTtSize, TtEntry{});  // persistent TT
    for (int ply = 0; ply <= kMaxPly; ++ply) {
      killers_[ply][0] = Move::none();
      killers_[ply][1] = Move::none();
    }
  }

  std::int64_t elapsedMs() const {
    return static_cast<std::int64_t>(
        std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - start_)
            .count());
  }

  bool timeExpired() const {
    return hasDeadline_ && elapsedMs() >= budgetMs_;
  }

  bool stopRequested() const {
    return stopped_.load(std::memory_order_relaxed) ||
           stopEpoch_.load(std::memory_order_relaxed) != stopEpochAtStart_;
  }

  bool isRepetitionDraw() const {
    // history_.back() == current hash (pushed by caller). Previous
    // occurrence at same-stm parity within the halfmove window = draw.
    const int sz = static_cast<int>(history_.size());
    if (sz < 3) return false;
    const int hm = board_.halfmoveClock();
    const std::uint64_t h = board_.hash();
    for (int i = sz - 3; i >= 0 && (sz - 1 - i) <= hm; i -= 2) {
      if (history_[static_cast<std::size_t>(i)] == h) return true;
    }
    return false;
  }

  bool noteNode() {
    const std::uint64_t n =
        nodes_.fetch_add(1, std::memory_order_relaxed) + 1;
    if (limits_.nodes != 0 && n >= limits_.nodes) {
      stopped_.store(true, std::memory_order_relaxed);
      return false;
    }
    if ((n & 1023ULL) == 0ULL && timeExpired()) {
      stopped_.store(true, std::memory_order_relaxed);
      return false;
    }
    return !stopRequested();
  }

  int evaluateCurrent(int ply) const {
    int value = 0;
    if (netReady_) {
      int p = ply;
      if (p < 0) p = 0;
      const int maxIdx = static_cast<int>(nnueStack_.size()) - 1;
      if (p > maxIdx) p = maxIdx;
      value = net_->evaluateFromState(
          board_, nnueStack_[static_cast<std::size_t>(p)]);
    } else {
      value = materialEvaluate(board_);
    }
    return std::clamp(value, -31000, 31000);
  }

  void makeMoveWithState(const Move& m, Undo& u, int ply) {
    if (netReady_) {
      Board before = board_;
      board_.makeMove(m, u);
      nnueStack_[static_cast<std::size_t>(ply + 1)] =
          nnueStack_[static_cast<std::size_t>(ply)];
      net_->advanceState(before, board_,
                         nnueStack_[static_cast<std::size_t>(ply + 1)]);
    } else {
      board_.makeMove(m, u);
    }
  }

  int capturedTypeBefore(const Move& m) const {
    const int captured = board_.pieceAt(m.to);
    if (captured >= 0) return typeOfCode(captured);
    if (board_.epSquare() == static_cast<int>(m.to)) {
      const int attacker = board_.pieceAt(m.from);
      if (attacker >= 0 && typeOfCode(attacker) == PAWN) return PAWN;
    }
    return -1;
  }

  int scoreMove(const Move& m, const Move* ttMove, int ply) const {
    if (ttMove != nullptr && m == *ttMove) return 1000000000;
    int score = 0;
    const int victim = capturedTypeBefore(m);
    const int attackerPiece = board_.pieceAt(m.from);
    const int attackerType =
        attackerPiece >= 0 ? typeOfCode(attackerPiece) : PAWN;
    if (victim >= 0) {
      score += 1000000 + 10 * kPieceValues[victim] -
               kPieceValues[attackerType] / 10;
    }
    if (m.promo != 0) {
      const int promoType = static_cast<int>(m.promo);
      if (promoType >= 0 && promoType < 6) score += 900000 + kPieceValues[promoType];
    }
    if (victim < 0 && m.promo == 0) {
      if (ply >= 0 && ply <= kMaxPly) {
        if (m == killers_[ply][0]) {
          score += 800000;
        } else if (m == killers_[ply][1]) {
          score += 700000;
        }
      }
      int h = histHeuristic_[m.from][m.to];
      if (h > 700000) h = 700000;
      score += h;
    }
    return score;
  }

  void orderMoves(std::vector<Move>& moves, const Move* ttMove, int ply) const {
    if (moves.size() <= 1) return;
    std::vector<std::pair<int, Move>> scored;
    scored.reserve(moves.size());
    for (const Move& m : moves) scored.emplace_back(scoreMove(m, ttMove, ply), m);
    std::sort(scored.begin(), scored.end(),
              [](const std::pair<int, Move>& a, const std::pair<int, Move>& b) {
                return a.first > b.first;
              });
    for (std::size_t i = 0; i < moves.size(); ++i) moves[i] = scored[i].second;
  }

  std::size_t ttIndex(std::uint64_t key) const {
    return static_cast<std::size_t>((key ^ (key >> 32)) &
                                    static_cast<std::uint64_t>(kTtSize - 1));
  }

  const TtEntry* ttProbe(std::uint64_t key) const {
    const TtEntry& e = tt_[ttIndex(key)];
    return (e.valid && e.key == key) ? &e : nullptr;
  }

  void ttStore(std::uint64_t key, int depth, int score, std::uint8_t flag,
               const Move& best, int ply) {
    TtEntry& e = tt_[ttIndex(key)];
    if (e.valid && e.key == key && e.depth > depth) return;
    int stored = score;
    if (score > kMateThreshold) {
      stored = score + ply;
    } else if (score < -kMateThreshold) {
      stored = score - ply;
    }
    e.key = key;
    e.score = stored;
    e.depth = depth;
    e.flag = flag;
    e.best = best;
    e.valid = true;
  }

  int negamax(int depth, int ply, int alpha, int beta);
  int quiescence(int ply, int alpha, int beta);
  RootResult searchRoot(int depth);
  std::vector<Move> extractTtPv() const;
};

int SearchContext::negamax(int depth, int ply, int alpha, int beta) {
  if (!noteNode()) return 0;
  if (ply >= 0 && ply <= kMaxPly) pvLength_[ply] = ply;
  if (ply >= kMaxPly) return evaluateCurrent(ply);
  if (ply > 0 && board_.halfmoveClock() >= 100) return 0;
  if (ply > 0 && isRepetitionDraw()) return 0;
  if (depth <= 0) return quiescence(ply, alpha, beta);

  const int alphaOrig = alpha;
  const TtEntry* entry = ttProbe(board_.hash());
  Move ttMove = Move::none();
  bool hasTtMove = false;
  if (entry != nullptr) {
    ttMove = entry->best;
    hasTtMove = true;
    // Audit M5: a TT score stored far from the 100-halfmove draw must
    // not be returned as exact when the draw is imminent.
    if (ply > 0 && entry->depth >= depth && board_.halfmoveClock() < 90) {
      int ttScore = entry->score;
      if (ttScore > kMateThreshold) {
        ttScore -= ply;
      } else if (ttScore < -kMateThreshold) {
        ttScore += ply;
      }
      if (entry->flag == kFlagExact) return ttScore;
      if (entry->flag == kFlagLower && ttScore >= beta) return ttScore;
      if (entry->flag == kFlagUpper && ttScore <= alpha) return ttScore;
    }
  }

  std::vector<Move> moves;
  board_.generateLegalMoves(moves);
  if (moves.empty()) {
    return board_.inCheck(board_.sideToMove()) ? (-kMateScore + ply) : 0;
  }
  orderMoves(moves, hasTtMove ? &ttMove : nullptr, ply);

  int bestScore = -kInf;
  Move bestMove = moves[0];
  std::uint8_t flag = kFlagUpper;
  for (const Move& move : moves) {
    Undo undo;
    makeMoveWithState(move, undo, ply);
    history_.push_back(board_.hash());
    const int score = -negamax(depth - 1, ply + 1, -beta, -alpha);
    history_.pop_back();
    board_.undoMove(move, undo);
    if (stopRequested()) return 0;

    if (score > bestScore) {
      bestScore = score;
      bestMove = move;
      if (score > alphaOrig && score < beta && ply + 1 <= kMaxPly) {
        pvTable_[ply][ply] = move;
        const int childLen = pvLength_[ply + 1];
        for (int i = ply + 1; i < childLen && i <= kMaxPly; ++i) {
          pvTable_[ply][i] = pvTable_[ply + 1][i];
        }
        pvLength_[ply] = childLen;
      }
    }
    if (score > alpha) alpha = score;
    if (alpha >= beta) {
      flag = kFlagLower;
      if (undo.captured < 0 && move.promo == 0) {
        if (!(killers_[ply][0] == move)) {
          killers_[ply][1] = killers_[ply][0];
          killers_[ply][0] = move;
        }
        int& h = histHeuristic_[move.from][move.to];
        h += depth * depth;
        if (h > 1000000) h = 1000000;
      }
      break;
    }
  }

  // Audit M3 (R2): never store a repetition-/clock-context-dependent
  // score into the persistent TT keyed only by hash -- a later probe
  // from a different history/clock would return it as exact.
  if (!stopRequested() && !isRepetitionDraw() && board_.halfmoveClock() < 90) {
    if (bestScore <= alphaOrig) {
      flag = kFlagUpper;
    } else if (flag != kFlagLower) {
      flag = kFlagExact;
    }
    ttStore(board_.hash(), depth, bestScore, flag, bestMove, ply);
  }
  return bestScore;
}

int SearchContext::quiescence(int ply, int alpha, int beta) {
  if (!noteNode()) return 0;
  if (ply >= 0 && ply <= kMaxPly) pvLength_[ply] = ply;
  if (ply >= kMaxPly) return evaluateCurrent(ply);
  if (board_.halfmoveClock() >= 100) return 0;
  if (ply > 0 && isRepetitionDraw()) return 0;

  const bool inCheck = board_.inCheck(board_.sideToMove());
  int best = -kInf;
  std::vector<Move> moves;
  if (inCheck) {
    board_.generateLegalMoves(moves);
    if (moves.empty()) return -kMateScore + ply;
  } else {
    const int standPat = evaluateCurrent(ply);
    best = standPat;
    board_.generateCaptures(moves);
    if (moves.empty()) {
      // Audit M4 + R2: stalemate at the horizon scores 0, not static
      // eval -- checked BEFORE the stand-pat beta cutoff can return it.
      std::vector<Move> legal;
      board_.generateLegalMoves(legal);
      if (legal.empty()) return 0;
    }
    if (standPat >= beta) return standPat;
    if (standPat > alpha) alpha = standPat;
    // Delta pruning is intentionally omitted: it can miss discovered-check
    // mates, and the capture list here is already restricted.
  }
  orderMoves(moves, nullptr, ply);

  for (const Move& move : moves) {
    Undo undo;
    makeMoveWithState(move, undo, ply);
    history_.push_back(board_.hash());
    const int score = -quiescence(ply + 1, -beta, -alpha);
    history_.pop_back();
    board_.undoMove(move, undo);
    if (stopRequested()) return 0;
    if (score > best) best = score;
    if (score > alpha) alpha = score;
    if (alpha >= beta) break;
  }
  return best;
}

RootResult SearchContext::searchRoot(int depth) {
  RootResult result;
  std::vector<Move> moves;
  board_.generateLegalMoves(moves);
  if (moves.empty()) {
    result.completed = true;
    result.score =
        board_.inCheck(board_.sideToMove()) ? -kMateScore : 0;
    return result;
  }
  const TtEntry* entry = ttProbe(board_.hash());
  Move ttMove = Move::none();
  bool hasTtMove = false;
  if (entry != nullptr) {
    ttMove = entry->best;
    hasTtMove = true;
  }
  orderMoves(moves, hasTtMove ? &ttMove : nullptr, 0);

  result.best = moves[0];
  result.score = evaluateCurrent(0);
  result.pv = std::vector<Move>{moves[0]};
  result.completed = false;
  if (!noteNode()) return result;

  const int beta = kInf;
  int alpha = -kInf;
  int bestScore = -kInf;
  Move bestMove = moves[0];
  std::vector<Move> bestPv{moves[0]};

  for (const Move& move : moves) {
    Undo undo;
    makeMoveWithState(move, undo, 0);
    history_.push_back(board_.hash());
    const int score = -negamax(depth - 1, 1, -beta, -alpha);
    history_.pop_back();
    board_.undoMove(move, undo);
    if (stopRequested()) {
      result.best = bestMove;
      result.score = bestScore != -kInf ? bestScore : result.score;
      result.pv = bestPv;
      result.completed = false;
      return result;
    }
    if (score > bestScore) {
      bestScore = score;
      bestMove = move;
      bestPv.clear();
      bestPv.push_back(move);
      const int len = pvLength_[1];
      for (int i = 1; i < len && i <= kMaxPly; ++i) {
        bestPv.push_back(pvTable_[1][i]);
      }
    }
    if (score > alpha) alpha = score;
  }

  result.best = bestMove;
  result.score = bestScore;
  result.pv = bestPv;
  result.completed = true;
  if (board_.halfmoveClock() < 90) {
    ttStore(board_.hash(), depth, bestScore, kFlagExact, bestMove, 0);
  }
  return result;
}

std::vector<Move> SearchContext::extractTtPv() const {
  std::vector<Move> pv;
  Board b = board_;
  std::vector<std::uint64_t> seen;
  for (int i = 0; i < kMaxPly; ++i) {
    const std::uint64_t h = b.hash();
    if (std::find(seen.begin(), seen.end(), h) != seen.end()) break;
    seen.push_back(h);
    const TtEntry* e = ttProbe(h);
    if (e == nullptr || e->best.isNone()) break;
    if (!b.isLegal(e->best)) break;
    pv.push_back(e->best);
    Undo u;
    b.makeMove(e->best, u);
    if (b.halfmoveClock() >= 100) break;
  }
  return pv;
}

}  // namespace

SearchInfo Searcher::go(Board& board, const SearchLimits& lim) {
  const auto start = std::chrono::steady_clock::now();
  nodes_.store(0, std::memory_order_relaxed);
  // Epoch first (audit C1): a stop() that raced ahead of this go() has
  // already bumped stopEpoch_; capturing it here compares correctly
  // even if stopped_ is cleared by the store below.
  const std::uint64_t epoch0 = stopEpoch_.load(std::memory_order_relaxed);
  stopped_.store(false, std::memory_order_relaxed);

  SearchInfo info;
  std::vector<Move> rootMoves;
  board.generateLegalMoves(rootMoves);
  if (rootMoves.empty()) {
    info.best = Move::none();
    info.scoreCp = board.inCheck(board.sideToMove()) ? -31000 : 0;
    info.depthReached = 0;
    info.nodes = 0;
    info.elapsedMs = static_cast<std::int64_t>(
        std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - start)
            .count());
    info.pvLineUci.clear();
    return info;
  }

  bool hasDeadline = false;
  std::int64_t budgetMs = 0;
  if (lim.movetimeMs > 0) {
    hasDeadline = true;
    budgetMs = lim.movetimeMs;
  } else if (lim.infinite) {
    hasDeadline = false;
  } else {
    const Color stm = board.sideToMove();
    const std::int64_t timeLeft = stm == WHITE ? lim.wtimeMs : lim.btimeMs;
    const std::int64_t inc = stm == WHITE ? lim.wincMs : lim.bincMs;
    if (timeLeft > 0) {
      const std::int64_t movesToGo = lim.movestogo > 0 ? lim.movestogo : 20;
      std::int64_t budget =
          timeLeft / movesToGo +
          static_cast<std::int64_t>((static_cast<__int128>(inc) * 3) / 4);
      const std::int64_t cap = timeLeft / 2;
      if (budget > cap) budget = cap;
      if (budget < 1) budget = 1;
      hasDeadline = true;
      budgetMs = budget;
    } else if (lim.depth > 0 || lim.nodes > 0) {
      hasDeadline = false;
    } else {
      hasDeadline = true;
      budgetMs = 1000;
    }
  }

  const bool netReady = (net_ != nullptr && net_->ready());
  SearchContext ctx(board, net_, netReady, lim, nodes_, stopped_, stopEpoch_,
                    epoch0, tt_, start, hasDeadline, budgetMs);
  ctx.history_ = gameHistory_;
  ctx.history_.push_back(board.hash());

  ctx.orderMoves(rootMoves, nullptr, 0);
  // Root already at the 100-halfmove limit: drawn game; return the best
  // ORDERED legal move with score 0 (audit H1 root case + R3 Low-2).
  if (board.halfmoveClock() >= 100) {
    info.best = rootMoves[0];
    info.scoreCp = 0;
    info.depthReached = 0;
    info.nodes = 0;
    info.elapsedMs = ctx.elapsedMs();
    info.pvLineUci = moveToUci(rootMoves[0]);
    return info;
  }
  RootResult completed;
  completed.best = rootMoves[0];
  completed.score = ctx.evaluateCurrent(0);
  completed.pv = std::vector<Move>{rootMoves[0]};
  completed.completed = false;

  const int maxDepth = lim.depth > 0 ? std::min(lim.depth, kMaxPly) : kMaxPly;
  int depthReached = 0;
  for (int depth = 1; depth <= maxDepth; ++depth) {
    if (ctx.stopRequested()) break;
    if (depth > 1 && ctx.timeExpired()) break;
    if (lim.nodes > 0 && nodes_.load(std::memory_order_relaxed) >= lim.nodes) {
      break;
    }
    RootResult rr = ctx.searchRoot(depth);
    if (ctx.stopRequested() || !rr.completed) break;
    completed = rr;
    depthReached = depth;
    if (lim.nodes > 0 && nodes_.load(std::memory_order_relaxed) >= lim.nodes) {
      break;
    }
  }

  if (depthReached == 0) {
    // Audit M2: no iteration completed (tiny budget/node cap). Instead
    // of returning the ordering heuristic's first move with the ROOT
    // static score, score every root move by the static eval AFTER it
    // and report that move with its (negated) eval.
    int bestVal = -kInf;
    Move bestMove = rootMoves[0];
    for (const Move& m : rootMoves) {
      Undo u;
      ctx.makeMoveWithState(m, u, 0);
      ctx.history_.push_back(ctx.board_.hash());
      // Audit R2 Low: a repeating fallback move scores 0, not its eval.
      const int val = ctx.isRepetitionDraw() || ctx.board_.halfmoveClock() >= 100
                          ? 0
                          : -ctx.evaluateCurrent(1);
      ctx.history_.pop_back();
      ctx.board_.undoMove(m, u);
      if (val > bestVal) {
        bestVal = val;
        bestMove = m;
      }
    }
    completed.best = bestMove;
    completed.score = bestVal;
    completed.pv = std::vector<Move>{bestMove};
  }

  info.best = completed.best;
  info.scoreCp = scoreToCp(completed.score);
  info.depthReached = depthReached;
  info.nodes = nodes_.load(std::memory_order_relaxed);
  info.elapsedMs = ctx.elapsedMs();

  std::vector<Move> pv = validatedPv(board, completed.pv);
  if (pv.empty() || pv[0] != completed.best) {
    std::vector<Move> ttPv = validatedPv(board, ctx.extractTtPv());
    if (!ttPv.empty() && ttPv[0] == completed.best) {
      pv = ttPv;
    } else if (pv.empty() && !ttPv.empty()) {
      pv = ttPv;
    }
  }
  if (pv.empty() || pv[0] != completed.best) {
    pv.clear();
    if (!completed.best.isNone()) pv.push_back(completed.best);
  }

  std::string pvLine;
  for (std::size_t i = 0; i < pv.size(); ++i) {
    if (i > 0) pvLine.push_back(' ');
    pvLine += moveToUci(pv[i]);
  }
  info.pvLineUci = pvLine;
  return info;
}

}  // namespace nekofish
