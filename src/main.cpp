// Copyright (C) 2026 Vaibhav - nekofish. GPL-3.0-only. See LICENSE.
//
// CLI entry point. No std::thread is used in this file: Searcher::go() is
// synchronous, so the CMake owner needs no Threads linking for main.cpp.
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <string>
#include <system_error>
#include <vector>

#include "nekofish/board.hpp"
#include "nekofish/eval.hpp"
#include "nekofish/nnue.hpp"
#include "nekofish/search.hpp"
#include "nekofish/uci.hpp"

namespace {

using nekofish::Board;
using nekofish::Move;
using nekofish::NeuralNet;
using nekofish::Searcher;
using nekofish::SearchInfo;
using nekofish::SearchLimits;
using nekofish::Undo;

constexpr const char* kDefaultNetName = "nekofish.nnue";
constexpr const char* kKiwipeteFen =
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1";
constexpr int kMaxSelfplayPly = 512;
constexpr int kDefaultSelfplayDepth = 3;

const char* g_argv0 = nullptr;  // set in main(); for exe-relative net probe

std::string defaultNetPath() {
  // Audit M1: probe CWD first, then the executable's own directory, so
  // running build/nekofish_engine.exe from the repo root still finds
  // build/nekofish.nnue (previously a silent material fallback).
  std::error_code ec;
  if (std::filesystem::exists(kDefaultNetName, ec)) {
    return std::string(kDefaultNetName);
  }
  ec.clear();
  if (g_argv0 != nullptr) {
    const std::filesystem::path exeDir =
        std::filesystem::path(g_argv0).parent_path();
    if (!exeDir.empty()) {
      const std::filesystem::path candidate = exeDir / kDefaultNetName;
      if (std::filesystem::exists(candidate, ec)) {
        return candidate.string();
      }
    }
  }
  return std::string{};
}

// Load the default net if present. Returns true iff a net is ready; on a
// load failure a warning goes to stderr and the caller falls back to the
// material eval.
bool loadDefaultNet(NeuralNet& net) {
  const std::string path = defaultNetPath();
  if (path.empty()) {
    return false;
  }
  std::string err;
  if (!net.load(path, err)) {
    std::cerr << "[main] warning: failed to load NNUE '" << path << "': "
              << err << " (using material fallback)\n";
    return false;
  }
  return true;
}

const NeuralNet* netPtrOrNull(const NeuralNet& net, bool loaded) {
  return loaded ? &net : nullptr;
}

void printUsage(std::ostream& os, const char* prog) {
  os << "Usage:\n"
     << "  " << prog << "                 UCI loop (default net nekofish.nnue if present)\n"
     << "  " << prog << " --bench [depth]      bench startpos + kiwipete at depth (default 4)\n"
     << "  " << prog << " perft <depth> [fen]  print nodes timeMs nps\n"
     << "  " << prog << " --selfplay <games> [depth]\n"
     << "                            engine-vs-itself games (default depth "
     << kDefaultSelfplayDepth << ")\n"
     << "  " << prog << " --eval [fen]         print evaluateBoard cp for fen/startpos\n";
}

bool parseNonNegativeInt(const char* s, int& out) {
  try {
    std::size_t pos = 0;
    const int value = std::stoi(std::string(s), &pos);
    if (pos != std::string(s).size() || value < 0) {
      return false;
    }
    out = value;
    return true;
  } catch (...) {
    return false;
  }
}

// Join argv[start..argc) with spaces, so a FEN may be passed quoted as one
// argument or as its individual fields.
std::string joinArgs(int argc, char** argv, int start) {
  std::string out;
  for (int i = start; i < argc; ++i) {
    if (i > start) {
      out += ' ';
    }
    out += argv[i];
  }
  return out;
}

// ASCII progress bar to stderr: "[####------] 40% <label> <state> elapsedMs N"
void printProgress(const std::string& label, int done, int total,
                   const std::string& state, std::int64_t elapsedMs) {
  constexpr int kBarWidth = 20;
  int filled = 0;
  int pct = 0;
  if (total > 0) {
    filled = (done * kBarWidth) / total;
    pct = (done * 100) / total;
  }
  std::cerr << '[';
  for (int i = 0; i < kBarWidth; ++i) {
    std::cerr << (i < filled ? '#' : '-');
  }
  std::cerr << "] " << pct << "% " << label << ' ' << state << " elapsedMs "
            << elapsedMs << '\n';
  std::cerr.flush();
}

std::int64_t elapsedMsSince(std::chrono::steady_clock::time_point start) {
  return std::chrono::duration_cast<std::chrono::milliseconds>(
             std::chrono::steady_clock::now() - start)
      .count();
}

std::uint64_t npsFrom(std::uint64_t nodes, std::int64_t elapsedMs) {
  if (elapsedMs <= 0) {
    return 0;
  }
  return nodes * 1000ULL / static_cast<std::uint64_t>(elapsedMs);
}

// Audit L5: bench NPS from MICROsecond wall time (ms truncation made
// sub-ms positions report 0 nps and skewed short searches).
std::int64_t elapsedUsSince(std::chrono::steady_clock::time_point start) {
  return std::chrono::duration_cast<std::chrono::microseconds>(
             std::chrono::steady_clock::now() - start)
      .count();
}

std::uint64_t npsFromUs(std::uint64_t nodes, std::int64_t elapsedUs) {
  if (elapsedUs <= 0) return 0;
  return nodes * 1000000ULL / static_cast<std::uint64_t>(elapsedUs);
}

bool setBoard(Board& b, const std::string& fen) {
  if (fen.empty()) {
    b.setStartpos();
    return true;
  }
  return b.setFen(fen);
}

int runBench(int depth) {
  NeuralNet net;
  const bool loaded = loadDefaultNet(net);
  std::cerr << "[bench] eval: "
            << (loaded ? "NNUE (nekofish.nnue)" : "material fallback") << '\n';

  struct BenchPos {
    const char* name;
    const char* fen;  // nullptr => startpos
  };
  const std::vector<BenchPos> positions = {
      {"startpos", nullptr},
      {"kiwipete", kKiwipeteFen},
  };
  const int total = static_cast<int>(positions.size());

  std::uint64_t totalNodes = 0;
  std::int64_t totalMs = 0;
  std::int64_t totalUs = 0;

  for (int i = 0; i < total; ++i) {
    const BenchPos& pos = positions[static_cast<std::size_t>(i)];
    const std::string label =
        "bench " + std::to_string(i + 1) + "/" + std::to_string(total) +
        " " + pos.name;
    printProgress(label, i, total, "searching...", totalMs);

    Board board;
    if (pos.fen == nullptr) {
      board.setStartpos();
    } else if (!board.setFen(pos.fen)) {
      std::cerr << "[bench] internal error: bad FEN for " << pos.name << '\n';
      return 1;
    }

    Searcher searcher(netPtrOrNull(net, loaded));
    SearchLimits limits;
    limits.depth = depth;
    const auto start = std::chrono::steady_clock::now();
    const SearchInfo info = searcher.go(board, limits);
    const std::int64_t wallUs = elapsedUsSince(start);
    const std::int64_t elapsedMs = wallUs / 1000;
    const std::uint64_t nps = npsFromUs(info.nodes, wallUs);
    const std::string best =
        info.best.isNone() ? "(none)" : nekofish::moveToUci(info.best);

    totalNodes += info.nodes;
    totalMs += elapsedMs;
    totalUs += wallUs;

    printProgress(label, i + 1, total,
                  "done nodes=" + std::to_string(info.nodes) +
                      " nps=" + std::to_string(nps) + " bestmove=" + best +
                      " score=" + std::to_string(info.scoreCp),
                  elapsedMs);
    std::cout << "bench " << (i + 1) << "/" << total << " " << pos.name
              << " depth " << depth << " nodes " << info.nodes << " nps "
              << nps << " bestmove " << best << " score " << info.scoreCp
              << " timeMs " << elapsedMs << '\n';
    std::cout.flush();
  }

  std::cout << "bench summary depth " << depth << " positions " << total
            << " nodes " << totalNodes << " timeMs " << totalMs << " nps "
            << npsFromUs(totalNodes, totalUs) << " eval "
            << (loaded ? "nnue" : "material") << '\n';
  return 0;
}

int runPerft(int argc, char** argv) {
  int depth = 0;
  if (argc < 3 || !parseNonNegativeInt(argv[2], depth)) {
    printUsage(std::cerr, argv[0]);
    return 2;
  }
  const std::string fen = (argc > 3) ? joinArgs(argc, argv, 3) : std::string{};

  Board board;
  if (!setBoard(board, fen)) {
    std::cerr << "perft: invalid FEN: " << fen << '\n';
    return 2;
  }

  const auto start = std::chrono::steady_clock::now();
  const std::uint64_t nodes = board.perft(depth);
  const auto end = std::chrono::steady_clock::now();

  const std::int64_t timeMs =
      std::chrono::duration_cast<std::chrono::milliseconds>(end - start)
          .count();
  const std::int64_t timeUs =
      std::chrono::duration_cast<std::chrono::microseconds>(end - start)
          .count();
  const std::uint64_t nps =
      timeUs > 0 ? nodes * 1000000ULL / static_cast<std::uint64_t>(timeUs) : 0;

  std::cout << "nodes " << nodes << " timeMs " << timeMs << " nps " << nps
            << '\n';
  return 0;
}

int runEval(int argc, char** argv) {
  const std::string fen = (argc > 2) ? joinArgs(argc, argv, 2) : std::string{};

  Board board;
  if (!setBoard(board, fen)) {
    std::cerr << "--eval: invalid FEN: " << fen << '\n';
    return 2;
  }

  NeuralNet net;
  const bool loaded = loadDefaultNet(net);
  std::cerr << "[eval] eval: "
            << (loaded ? "NNUE (nekofish.nnue)" : "material fallback") << '\n';

  const int score = nekofish::evaluateBoard(board, netPtrOrNull(net, loaded));
  std::cout << score << '\n';
  return 0;
}

int countHash(const std::vector<std::uint64_t>& hashes, std::uint64_t hash) {
  int count = 0;
  for (const std::uint64_t h : hashes) {
    if (h == hash) {
      ++count;
    }
  }
  return count;
}

int runSelfplay(int games, int depth) {
  NeuralNet net;
  const bool loaded = loadDefaultNet(net);
  std::cerr << "[selfplay] eval: "
            << (loaded ? "NNUE (nekofish.nnue)" : "material fallback") << '\n';

  int whiteWins = 0;
  int draws = 0;
  int blackWins = 0;

  // Games are deterministic (no RNG). To diversify the otherwise identical
  // games, game index i (0-based) with i > 0 starts by applying
  // legalMoves[i % legalCount] (from startpos) as its first move; game 0
  // plays the engine's own first move.
  for (int game = 0; game < games; ++game) {
    const std::string label = "selfplay " + std::to_string(game + 1) + "/" +
                              std::to_string(games);
    printProgress(label, game, games, "playing...", 0);
    const auto gameStart = std::chrono::steady_clock::now();

    Board board;
    board.setStartpos();
    std::vector<std::uint64_t> hashes;
    hashes.push_back(board.hash());

    std::string result;
    std::string reason;
    int ply = 0;

    while (true) {
      std::vector<Move> legalMoves;
      board.generateLegalMoves(legalMoves);
      if (legalMoves.empty()) {
        if (board.inCheck(board.sideToMove())) {
          reason = "mate";
          if (board.sideToMove() == nekofish::WHITE) {
            result = "0-1";
          } else {
            result = "1-0";
          }
        } else {
          result = "1/2-1/2";
          reason = "stalemate";
        }
        break;
      }
      if (board.halfmoveClock() >= 100) {
        result = "1/2-1/2";
        reason = "fifty-move";
        break;
      }
      if (ply >= kMaxSelfplayPly) {
        result = "1/2-1/2";
        reason = "max-ply";
        break;
      }

      Move chosen = legalMoves.front();
      if (ply == 0 && game > 0) {
        chosen = legalMoves[static_cast<std::size_t>(game) %
                            legalMoves.size()];
      } else {
        // Fresh Searcher each ply: go() is synchronous (no std::thread).
        Searcher searcher(netPtrOrNull(net, loaded));
        SearchLimits limits;
        limits.depth = depth;
        const SearchInfo info = searcher.go(board, limits);
        // info.best is already a Move; apply it directly if legal, else
        // fall back to the first legal move rather than stalling.
        for (const Move& m : legalMoves) {
          if (m == info.best) {
            chosen = m;
            break;
          }
        }
      }

      Undo undo;
      board.makeMove(chosen, undo);
      ++ply;
      hashes.push_back(board.hash());
      if (countHash(hashes, board.hash()) >= 3) {
        result = "1/2-1/2";
        reason = "repetition";
        break;
      }
    }

    if (result == "1-0") {
      ++whiteWins;
    } else if (result == "0-1") {
      ++blackWins;
    } else {
      ++draws;
    }

    printProgress(label, game + 1, games,
                  "done " + result + " " + reason,
                  elapsedMsSince(gameStart));
    std::cout << "game " << (game + 1) << ": " << result << ' ' << reason
              << '\n';
    std::cout.flush();
  }

  std::cout << "selfplay summary games " << games << " whiteWins " << whiteWins
            << " draws " << draws << " blackWins " << blackWins
            << " (deterministic: games beyond the 20 distinct openings "
               "repeat earlier games exactly)\n";
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  g_argv0 = (argc > 0 ? argv[0] : nullptr);
  if (argc == 1) {
    return nekofish::runUci(std::cin, std::cout, defaultNetPath());
  }

  const std::string arg = argv[1];

  if (arg == "--bench") {
    int depth = 4;
    if (argc == 3 && !parseNonNegativeInt(argv[2], depth)) {
      printUsage(std::cerr, argv[0]);
      return 2;
    }
    if (argc > 3 || depth < 1) {
      printUsage(std::cerr, argv[0]);
      return 2;
    }
    return runBench(depth);
  }

  if (arg == "perft") {
    return runPerft(argc, argv);
  }

  if (arg == "--selfplay") {
    int games = 0;
    int depth = kDefaultSelfplayDepth;
    if (argc < 3 || argc > 4 || !parseNonNegativeInt(argv[2], games) ||
        games < 1 || (argc == 4 && !parseNonNegativeInt(argv[3], depth)) ||
        depth < 1) {
      printUsage(std::cerr, argv[0]);
      return 2;
    }
    return runSelfplay(games, depth);
  }

  if (arg == "--eval") {
    return runEval(argc, argv);
  }

  std::cerr << "Unknown argument: " << arg << '\n';
  printUsage(std::cerr, argv[0]);
  return 2;
}
