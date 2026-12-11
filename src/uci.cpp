// Copyright (C) 2026 Vaibhav - nekofish. GPL-3.0-only. See LICENSE.
#include "nekofish/uci.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdint>
#include <limits>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace nekofish {
namespace {

std::string trim(const std::string& s) {
  std::size_t first = 0;
  while (first < s.size() && std::isspace(static_cast<unsigned char>(s[first])) != 0) {
    ++first;
  }
  std::size_t last = s.size();
  while (last > first && std::isspace(static_cast<unsigned char>(s[last - 1])) != 0) {
    --last;
  }
  return s.substr(first, last - first);
}

std::vector<std::string> splitTokens(const std::string& s) {
  std::vector<std::string> tokens;
  std::istringstream iss(s);
  std::string token;
  while (iss >> token) {
    tokens.push_back(token);
  }
  return tokens;
}

bool parseInt64(const std::string& s, std::int64_t& out) {
  try {
    std::size_t pos = 0;
    const long long value = std::stoll(s, &pos);
    if (pos != s.size()) {
      return false;
    }
    out = static_cast<std::int64_t>(value);
    return true;
  } catch (...) {
    return false;
  }
}

bool parseUInt64(const std::string& s, std::uint64_t& out) {
  if (!s.empty() && s[0] == '-') {
    return false;
  }
  try {
    std::size_t pos = 0;
    const unsigned long long value = std::stoull(s, &pos);
    if (pos != s.size()) {
      return false;
    }
    out = static_cast<std::uint64_t>(value);
    return true;
  } catch (...) {
    return false;
  }
}

bool equalsIgnoreCase(const std::string& a, const std::string& b) {
  if (a.size() != b.size()) {
    return false;
  }
  for (std::size_t i = 0; i < a.size(); ++i) {
    const unsigned char ca = static_cast<unsigned char>(a[i]);
    const unsigned char cb = static_cast<unsigned char>(b[i]);
    if (std::tolower(ca) != std::tolower(cb)) {
      return false;
    }
  }
  return true;
}

int clampToInt(std::int64_t v) {
  if (v > std::numeric_limits<int>::max()) {
    return std::numeric_limits<int>::max();
  }
  if (v < std::numeric_limits<int>::min()) {
    return std::numeric_limits<int>::min();
  }
  return static_cast<int>(v);
}

}  // namespace

int runUci(std::istream& in, std::ostream& out, const std::string& defaultNetPath) {
  Board board;
  board.setStartpos();

  // The Searcher holds a pointer to this NeuralNet for the whole session,
  // so its address must stay stable: reloads load into a temporary and
  // move-assign over `net` only on success (a failed reload keeps the
  // previously loaded net, and a failed startup load leaves the fallback
  // material eval in charge).
  NeuralNet net;
  const bool hasDefaultNet = !defaultNetPath.empty() && defaultNetPath != "none";
  std::string evalFileValue = hasDefaultNet ? defaultNetPath : std::string("none");
  std::string startupNetErr;
  if (hasDefaultNet) {
    NeuralNet loaded;
    if (loaded.load(defaultNetPath, startupNetErr)) {
      net = std::move(loaded);
    }
    // Audit M1: a failed/corrupt DEFAULT net must not silently play
    // material eval while the GUI believes EvalFile loaded -- say so.
  }

  Searcher searcher(&net);
  std::thread searchThread;
  std::atomic<bool> searchStarted{false};
  std::atomic<bool> searchFinished{true};
  std::mutex outMutex;

  const auto writeLine = [&](const std::string& line) {
    std::lock_guard<std::mutex> lock(outMutex);
    out << line << '\n';
    out.flush();
  };

  if (hasDefaultNet && !net.ready()) {
    writeLine("info string failed to load default EvalFile '" + defaultNetPath +
              "': " + startupNetErr + " (material eval fallback)");
  }

  const auto printSearchResult = [&](const SearchInfo& info) {
    std::ostringstream oss;
    oss << "info depth " << info.depthReached << " score ";
    const long long score = info.scoreCp;
    const long long absScore = score < 0 ? -score : score;
    if (absScore > 30000) {
      long long matePlies = (31000LL - absScore + 1) / 2;
      if (matePlies < 0) {
        matePlies = 0;
      }
      const long long signedMate = score < 0 ? -matePlies : matePlies;
      oss << "mate " << signedMate;
    } else {
      oss << "cp " << score;
    }
    oss << " nodes " << info.nodes << " time " << info.elapsedMs;
    const std::string pv = trim(info.pvLineUci);
    if (!pv.empty()) {
      oss << " pv " << pv;
    }
    const std::string bestmove =
        info.best.isNone() ? std::string("bestmove (none)") : "bestmove " + moveToUci(info.best);
    std::lock_guard<std::mutex> lock(outMutex);
    out << oss.str() << '\n' << bestmove << '\n';
    out.flush();
  };

  const auto joinSearchThread = [&](bool stopFirst) {
    if (!searchThread.joinable()) {
      return;
    }
    if (stopFirst) {
      searcher.stop();
      // go() on the search side may clear the stop flag on entry, so a
      // stop that landed before the search thread got scheduled could be
      // lost. Re-assert it until the thread reports done; without this a
      // batch-fed `go infinite` / `stop` / `quit` sequence can deadlock.
      while (!searchFinished.load()) {
        searcher.stop();
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
      }
    }
    searchThread.join();
  };

  std::string rawLine;
  while (std::getline(in, rawLine)) {
    const std::string line = trim(rawLine);
    if (line.empty()) {
      continue;
    }
    const std::vector<std::string> tokens = splitTokens(line);
    if (tokens.empty()) {
      continue;
    }
    const std::string& cmd = tokens[0];

    if (cmd == "uci") {
      std::lock_guard<std::mutex> lock(outMutex);
      out << "id name nekofish\n"
          << "id author Vaibhav\n"
          << "option name EvalFile type string default " << evalFileValue << "\n"
          << "option name Threads type spin default 1 min 1 max 1\n"
          << "uciok\n";
      out.flush();
    } else if (cmd == "isready") {
      writeLine("readyok");
    } else if (cmd == "ucinewgame") {
      joinSearchThread(true);
      board.setStartpos();
      searcher.setGameHistory({});
      // Searcher has no reset API (and is not assignable due to its atomics);
      // go() on the search side is expected to clear its stop flag/state.
    } else if (cmd == "position") {
      joinSearchThread(true);
      if (tokens.size() >= 2) {
        Board candidate;
        candidate.setStartpos();
        std::size_t idx = 1;
        bool ok = false;
        if (tokens[idx] == "startpos") {
          ++idx;
          ok = true;
        } else if (tokens[idx] == "fen") {
          ++idx;
          std::string fen;
          while (idx < tokens.size() && tokens[idx] != "moves") {
            if (!fen.empty()) {
              fen += ' ';
            }
            fen += tokens[idx];
            ++idx;
          }
          if (!fen.empty() && candidate.setFen(fen)) {
            ok = true;
          }
        }
        if (ok) {
          std::vector<std::uint64_t> hist;
          hist.push_back(candidate.hash());
          if (idx < tokens.size() && tokens[idx] == "moves") {
            ++idx;
            for (; idx < tokens.size(); ++idx) {
              Move move;
              if (!moveFromUci(candidate, tokens[idx], move)) {
                // Audit M2: never silently drop moves -- tell the GUI.
                writeLine("info string illegal move '" + tokens[idx] +
                          "' ignored; remaining moves dropped");
                break;
              }
              Undo undo;
              candidate.makeMove(move, undo);
              hist.push_back(candidate.hash());
            }
          }
          board = candidate;
          // Seed cross-move repetition: hashes BEFORE the root position.
          if (hist.size() > 1) {
            searcher.setGameHistory(
                std::vector<std::uint64_t>(hist.begin(), hist.end() - 1));
          } else {
            searcher.setGameHistory({});
          }
        } else {
          // Audit M2: bad FEN keeps the previous board -- but SAY so.
          writeLine("info string invalid position command; keeping previous position");
        }
      }
    } else if (cmd == "go") {
      joinSearchThread(true);
      SearchLimits limits;
      for (std::size_t i = 1; i < tokens.size(); ++i) {
        const std::string key = tokens[i];
        const auto badValue = [&](const std::string& v) {
          writeLine("info string ignoring invalid go " + key + " value '" + v + "'");
        };
        const auto readInt = [&](std::int64_t& out) -> bool {
          if (i + 1 >= tokens.size()) {
            badValue("<missing>");
            return false;
          }
          const std::string v = tokens[++i];
          if (!parseInt64(v, out)) {
            badValue(v);
            return false;
          }
          if (out < 0) {
            writeLine("info string negative go value '" + v + "' treated as 0");
            out = 0;
          }
          // Audit: clamp clocks to <= 24h in ms so downstream budget
          // arithmetic (inc*3 etc.) can never overflow int64 meaningfully.
          constexpr std::int64_t kMaxClockMs = 24LL * 3600 * 1000;
          if (out > kMaxClockMs &&
              (key == "wtime" || key == "btime" || key == "winc" || key == "binc" ||
               key == "movetime")) {
            out = kMaxClockMs;
          }
          return true;
        };
        std::int64_t intValue = 0;
        if (key == "depth") {
          if (readInt(intValue)) limits.depth = clampToInt(std::max<std::int64_t>(intValue, 0));
        } else if (key == "nodes") {
          if (i + 1 >= tokens.size()) {
            badValue("<missing>");
          } else {
            const std::string v = tokens[++i];
            std::uint64_t uv = 0;
            if (parseUInt64(v, uv)) {
              limits.nodes = uv;
            } else {
              badValue(v);
            }
          }
        } else if (key == "movetime") {
          if (readInt(intValue)) limits.movetimeMs = std::max<std::int64_t>(intValue, 0);
        } else if (key == "wtime") {
          if (readInt(intValue)) limits.wtimeMs = std::max<std::int64_t>(intValue, 0);
        } else if (key == "btime") {
          if (readInt(intValue)) limits.btimeMs = std::max<std::int64_t>(intValue, 0);
        } else if (key == "winc") {
          if (readInt(intValue)) limits.wincMs = std::max<std::int64_t>(intValue, 0);
        } else if (key == "binc") {
          if (readInt(intValue)) limits.bincMs = std::max<std::int64_t>(intValue, 0);
        } else if (key == "movestogo") {
          if (readInt(intValue)) limits.movestogo = clampToInt(std::max<std::int64_t>(intValue, 0));
        } else if (key == "infinite") {
          limits.infinite = true;
        } else if (key == "searchmoves") {
          // Audit M2 (R2): continue, don't break -- move tokens that follow
          // are parsed as unknown keys and ignored, but later real limits
          // (depth/wtime/...) must still take effect.
          writeLine("info string searchmoves is not supported; ignoring it");
          continue;
        }
        // Other unknown keys (ponder, mate, ...) are ignored.
      }

      // Audit H2/C1: EVERY search runs on the thread so stop/isready/quit
      // stay responsive for bounded searches too (previously only
      // infinite/unbounded did, and a timed search ignored stop until
      // natural completion). The epoch-based stop in Searcher makes an
      // immediate stop race-free; the thread prints info+bestmove on
      // completion and is joined before any board/net mutation.
      searchStarted.store(false);
      searchFinished.store(false);
      searchThread =
          std::thread([&searcher, &board, limits, &printSearchResult, &searchStarted,
                       &searchFinished]() {
            searchStarted.store(true);
            const SearchInfo info = searcher.go(board, limits);
            printSearchResult(info);
            searchFinished.store(true);
          });
      while (!searchStarted.load()) {
        std::this_thread::yield();
      }
    } else if (cmd == "stop") {
      // Join WITH stop re-assertion: joining waits until the thread has
      // printed info+bestmove, so after `stop` the GUI reliably has its
      // bestmove before any further command is processed (audit C1:
      // a single store could be overwritten by go()'s entry clear).
      searcher.stop();
      joinSearchThread(true);
    } else if (cmd == "setoption") {
      std::size_t nameIdx = tokens.size();
      std::size_t valueIdx = tokens.size();
      for (std::size_t i = 1; i < tokens.size(); ++i) {
        // Audit M1 (R2): NAME/VALUE keywords are case-insensitive too
        // (uppercase VALUE previously made the whole option silently ignored).
        if (equalsIgnoreCase(tokens[i], "name") && nameIdx == tokens.size()) {
          nameIdx = i;
        } else if (equalsIgnoreCase(tokens[i], "value") && valueIdx == tokens.size()) {
          valueIdx = i;
        }
      }
      std::string optionName;
      if (nameIdx != tokens.size()) {
        const std::size_t nameEnd = (valueIdx != tokens.size()) ? valueIdx : tokens.size();
        for (std::size_t i = nameIdx + 1; i < nameEnd; ++i) {
          if (!optionName.empty()) {
            optionName += ' ';
          }
          optionName += tokens[i];
        }
      }

      if (equalsIgnoreCase(optionName, "EvalFile")) {
        // Path may contain spaces: everything after "value " in the raw
        // line. Fall back to joining the tokens after `value` (e.g. tabs).
        std::string path;
        // Audit L4: match " value " case-insensitively (VALUE accepted).
        std::string lowerLine = line;
        for (char& c : lowerLine) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        const std::size_t valuePos = lowerLine.find(" value ");
        if (valuePos != std::string::npos) {
          path = trim(line.substr(valuePos + 7));
        } else if (valueIdx != tokens.size()) {
          for (std::size_t i = valueIdx + 1; i < tokens.size(); ++i) {
            if (!path.empty()) {
              path += ' ';
            }
            path += tokens[i];
          }
          path = trim(path);
        }
        if (!path.empty()) {
          // Reloading the net races a running search's reads through the
          // net pointer, so stop and join first.
          joinSearchThread(true);
          if (equalsIgnoreCase(path, "none")) {
            net = NeuralNet{};
            evalFileValue = "none";
          } else {
            NeuralNet loaded;
            std::string err;
            if (loaded.load(path, err)) {
              net = std::move(loaded);
              evalFileValue = path;
            } else {
              writeLine("info string failed to load EvalFile: " +
                        (err.empty() ? std::string("could not load file") : err));
            }
          }
        }
      } else if (equalsIgnoreCase(optionName, "Threads")) {
        std::string valueToken;
        if (valueIdx != tokens.size() && valueIdx + 1 < tokens.size()) {
          valueToken = tokens[valueIdx + 1];
        } else if (nameIdx != tokens.size() && nameIdx + 2 < tokens.size() &&
                   valueIdx == tokens.size()) {
          // Non-standard `setoption name Threads <n>` without `value`.
          valueToken = tokens[nameIdx + 2];
        }
        std::int64_t intValue = 0;
        if (!valueToken.empty() && parseInt64(valueToken, intValue)) {
          searcher.setThreads(clampToInt(std::max<std::int64_t>(intValue, 1)));
        }
      }
      // Unknown options are ignored.
    } else if (cmd == "quit") {
      joinSearchThread(true);
      return 0;
    } else {
      // Unknown command: ignore silently.
    }

    {
      std::lock_guard<std::mutex> lock(outMutex);
      out.flush();
    }
  }

  // EOF: never let a joinable thread outlive the locals it references.
  joinSearchThread(true);
  return 0;
}

}  // namespace nekofish
