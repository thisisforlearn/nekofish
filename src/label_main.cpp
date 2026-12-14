// Copyright (C) 2026 Vaibhav - nekofish. GPL-3.0-only. See LICENSE.
#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <csignal>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#endif

#include "nekofish/board.hpp"
#include "nekofish/data_format.hpp"
#include "nekofish/game_scheduler.hpp"
#include "nekofish/label_cache.hpp"
#include "nekofish/pgn_reader.hpp"
#include "nekofish/stockfish_client.hpp"

namespace {

namespace fs = std::filesystem;
using nekofish::Board;
using nekofish::Move;
using nekofish::Undo;

std::atomic<bool> g_abortRequested{false};

void handleSignal(int) { g_abortRequested.store(true); }

#ifdef _WIN32
// Audit H2: std::signal(SIGINT) does NOT fire for console Ctrl+C events
// in this MinGW/UCRT build (verified empirically: pipeline kept
// labelling after GenerateConsoleCtrlEvent). SetConsoleCtrlHandler is
// the native mechanism and DOES fire.
BOOL WINAPI nekofishConsoleHandler(DWORD type) {
  if (type == CTRL_C_EVENT || type == CTRL_BREAK_EVENT) {
    g_abortRequested.store(true);
    return TRUE;
  }
  return FALSE;
}
#endif

void printUsage(std::ostream& os, const char* prog) {
  const char* name = (prog != nullptr && prog[0] != '\0') ? prog : "nekofish_label";
  os << "Usage: " << name << " --pgn PATH --stockfish PATH [options]\n"
     << "\n"
     << "Labelling pipeline: streams a PGN, labels sampled positions with\n"
     << "Stockfish (one client per worker thread), and writes NKBIN001 shards.\n"
     << "\n"
     << "Required:\n"
     << "  --pgn PATH            input PGN file\n"
     << "  --stockfish PATH      Stockfish binary\n"
     << "\n"
     << "Options:\n"
     << "  --out PREFIX          output prefix (default: data/labelled/nekofish)\n"
     << "  --depth N             Stockfish search depth (default: 12)\n"
     << "  --threads N           worker threads / Stockfish clients (default: 6)\n"
     << "  --stride N            label every Nth ply at/after --min-ply (default: 2)\n"
     << "  --min-ply N           first ply considered for labelling (default: 6)\n"
     << "  --max-games N         stop after N accepted games; 0 = all (default: 0)\n"
     << "  --max-positions N     stop after N enqueued positions; 0 = all (default: 0)\n"
     << "  --val-modulo N        every Nth accepted game is validation; 0 = none (default: 10)\n"
     << "  --shard-records N     records per output shard (default: 200000)\n"
     << "  --max-ms N            per-position movetime cap in ms; 0 = none (default: 0)\n"
     << "  --max-nodes N         per-position node cap; 0 = none (default: 0)\n"
     << "  --cache-entries N     position label cache size; 0 = off (default: 1000000)\n"
     << "  --hash-mb N           engine Hash option MB per worker (default: 32)\n"
     << "  --affinity LIST       pin workers to logical CPUs, e.g. 0,1,2,3 or p4 (=0,1,2,3); off by default\n"
     << "  --engine-priority P   Stockfish process priority: normal|above|high (default: normal)\n"
     << "  --affinity-mode M     spill (default) | strict (block on owner queue, max TT locality)\n"
     << "  --help, -h            show this help and exit\n";
}

bool parseU64Strict(const std::string& text, std::uint64_t& out) {
  if (text.empty()) return false;
  for (char c : text) {
    if (c < '0' || c > '9') return false;
  }
  try {
    std::size_t pos = 0;
    unsigned long long value = std::stoull(text, &pos, 10);
    if (pos != text.size()) return false;
    out = static_cast<std::uint64_t>(value);
    return true;
  } catch (...) {
    return false;
  }
}

bool startsWith(const std::string& text, const std::string& prefix) {
  return text.size() >= prefix.size() &&
         text.compare(0, prefix.size(), prefix) == 0;
}

bool endsWith(const std::string& text, const std::string& suffix) {
  return text.size() >= suffix.size() &&
         text.compare(text.size() - suffix.size(), suffix.size(), suffix) == 0;
}

// Bounded blocking queue. close() wakes all waiters; pop() still drains
// items queued before close and only returns false once empty+closed.
template <typename T>
class BoundedQueue {
 public:
  explicit BoundedQueue(std::size_t capacity)
      : capacity_(capacity == 0 ? 1 : capacity) {}

  BoundedQueue(const BoundedQueue&) = delete;
  BoundedQueue& operator=(const BoundedQueue&) = delete;

  // Audit H2: waits poll the abort flag every 200ms so Ctrl+C actually
  // wakes blocked producers/consumers (a bare predicate wait would hang
  // forever when the other side is stuck in a long engine search).
  bool push(T value) {
    {
      std::unique_lock<std::mutex> lock(mutex_);
      while (!closed_ && queue_.size() >= capacity_) {
        if (g_abortRequested.load()) return false;
        notFull_.wait_for(lock, std::chrono::milliseconds(200));
      }
      if (closed_ || g_abortRequested.load()) return false;
      queue_.push_back(std::move(value));
    }
    notEmpty_.notify_one();
    return true;
  }

  bool pop(T& out) {
    {
      std::unique_lock<std::mutex> lock(mutex_);
      while (queue_.empty()) {
        if (closed_ || g_abortRequested.load()) return false;
        notEmpty_.wait_for(lock, std::chrono::milliseconds(200));
      }
      if (g_abortRequested.load()) return false;  // abort discards queued work
      out = std::move(queue_.front());
      queue_.pop_front();
    }
    notFull_.notify_one();
    return true;
  }

  void close() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      closed_ = true;
    }
    notEmpty_.notify_all();
    notFull_.notify_all();
  }

 private:
  std::mutex mutex_;
  std::condition_variable notEmpty_;
  std::condition_variable notFull_;
  std::deque<T> queue_;
  std::size_t capacity_;
  bool closed_ = false;
};

struct Result {
  std::uint64_t seq = 0;
  bool ok = false;
  int cp = 0;
  bool is_val = false;
  nekofish::ScheduledJob job;
};

void putU32LE(std::uint8_t* dst, std::uint32_t value) {
  dst[0] = static_cast<std::uint8_t>(value & 0xFFu);
  dst[1] = static_cast<std::uint8_t>((value >> 8) & 0xFFu);
  dst[2] = static_cast<std::uint8_t>((value >> 16) & 0xFFu);
  dst[3] = static_cast<std::uint8_t>((value >> 24) & 0xFFu);
}

void putU64LE(std::uint8_t* dst, std::uint64_t value) {
  for (int i = 0; i < 8; ++i) {
    dst[i] = static_cast<std::uint8_t>((value >> (8 * i)) & 0xFFu);
  }
}

// Writes one split's NKBIN001 shards: <prefix>_<split>_%06d.nkbin, via
// "<final>.tmp" files renamed on shard completion. abortShard() closes and
// deletes the in-flight tmp without renaming (completed shards stay).
class ShardWriter {
 public:
  ShardWriter(std::string prefix, std::string split, std::uint64_t maxRecords,
              std::vector<std::string>* completed)
      : prefix_(std::move(prefix)),
        split_(std::move(split)),
        maxRecords_(maxRecords == 0 ? 1 : maxRecords),
        completed_(completed) {}

  ShardWriter(const ShardWriter&) = delete;
  ShardWriter& operator=(const ShardWriter&) = delete;

  bool writeRecord(const nekofish::datafmt::Record& rec) {
    if (!open_ && !openTmp()) return false;
    out_.write(reinterpret_cast<const char*>(&rec), sizeof(rec));
    if (!out_) return false;
    ++count_;
    if (count_ >= maxRecords_) {
      if (!closeShard(true)) return false;
    }
    return true;
  }

  bool finishCommit() { return closeShard(true); }
  void abortShard() { (void)closeShard(false); }

 private:
  std::string nextFinalPath() const {
    std::ostringstream oss;
    oss << prefix_ << '_' << split_ << '_' << std::setw(6) << std::setfill('0')
        << nextIndex_ << ".nkbin";
    return oss.str();
  }

  bool openTmp() {
    finalPath_ = nextFinalPath();
    tmpPath_ = finalPath_ + ".tmp";
    out_.clear();
    out_.open(tmpPath_, std::ios::binary | std::ios::trunc);
    if (!out_) return false;
    std::array<std::uint8_t, 64> header{};
    header.fill(0);
    std::memcpy(header.data(), nekofish::datafmt::kFileMagic, 8);
    putU32LE(header.data() + 8, nekofish::datafmt::kRecordSize);
    putU32LE(header.data() + 12, 0);
    putU64LE(header.data() + 16, 0);  // placeholder, patched on close
    out_.write(reinterpret_cast<const char*>(header.data()),
               static_cast<std::streamsize>(header.size()));
    if (!out_) {
      out_.close();
      std::error_code ec;
      fs::remove(tmpPath_, ec);
      return false;
    }
    count_ = 0;
    open_ = true;
    return true;
  }

  bool closeShard(bool commit) {
    if (!open_) return true;
    open_ = false;
    out_.flush();
    bool ok = static_cast<bool>(out_);
    if (ok) {
      std::array<std::uint8_t, 8> buf{};
      putU64LE(buf.data(), count_);
      out_.seekp(16, std::ios::beg);
      out_.write(reinterpret_cast<const char*>(buf.data()),
                 static_cast<std::streamsize>(buf.size()));
      out_.flush();
      ok = static_cast<bool>(out_);
    }
    out_.close();
    std::error_code ec;
    if (!commit) {
      fs::remove(tmpPath_, ec);
      tmpPath_.clear();
      finalPath_.clear();
      count_ = 0;
      return ok;
    }
    if (!ok) {
      fs::remove(tmpPath_, ec);
      tmpPath_.clear();
      finalPath_.clear();
      count_ = 0;
      return false;
    }
    fs::rename(tmpPath_, finalPath_, ec);
    if (ec) {
      std::error_code ec2;
      fs::remove(finalPath_, ec2);
      ec.clear();
      fs::rename(tmpPath_, finalPath_, ec);
      if (ec) {
        std::error_code ec3;
        fs::remove(tmpPath_, ec3);
        tmpPath_.clear();
        finalPath_.clear();
        count_ = 0;
        return false;
      }
    }
    if (completed_ != nullptr) completed_->push_back(finalPath_);
    ++nextIndex_;
    count_ = 0;
    tmpPath_.clear();
    finalPath_.clear();
    return true;
  }

  std::string prefix_;
  std::string split_;
  std::uint64_t maxRecords_;
  std::vector<std::string>* completed_;
  std::ofstream out_;
  std::string tmpPath_;
  std::string finalPath_;
  std::uint64_t count_ = 0;
  std::uint64_t nextIndex_ = 1;
  bool open_ = false;
};

int pieceTypeFromChar(char c) {
  switch (std::toupper(static_cast<unsigned char>(c))) {
    case 'P': return 0;
    case 'N': return 1;
    case 'B': return 2;
    case 'R': return 3;
    case 'Q': return 4;
    case 'K': return 5;
    default: return -1;
  }
}

// Pack a labelled job into a 72-byte record. Returns false on any FEN parse
// problem or when the placement does not hold exactly one king per side
// (the producer guarantees legal replay, so this is a sanity net).
bool packRecord(const nekofish::ScheduledJob& job, int cp,
                nekofish::datafmt::Record& rec) {
  std::istringstream fields(job.fen);
  std::string placement;
  std::string stmTok;
  if (!(fields >> placement >> stmTok)) return false;
  int stm = 0;
  if (stmTok == "b") {
    stm = 1;
  } else if (stmTok == "w") {
    stm = 0;
  } else {
    return false;
  }

  std::vector<std::pair<int, int>> pieces;  // (square, absolute code)
  int rowIdx = 0;                           // 0 == rank 8
  int file = 0;
  int whiteKings = 0;
  int blackKings = 0;
  for (char c : placement) {
    if (c == '/') {
      ++rowIdx;
      file = 0;
      continue;
    }
    if (c >= '1' && c <= '8') {
      file += (c - '0');
      continue;
    }
    const int type = pieceTypeFromChar(c);
    if (type < 0 || rowIdx > 7 || file > 7) return false;
    const int color = std::isupper(static_cast<unsigned char>(c)) ? 0 : 1;
    const int code = (color == 0 ? 0 : 6) + type;
    const int sq = (7 - rowIdx) * 8 + file;
    pieces.emplace_back(sq, code);
    if (code == 5) ++whiteKings;
    if (code == 11) ++blackKings;
    ++file;
  }
  if (whiteKings != 1 || blackKings != 1) return false;
  if (pieces.size() > 32) return false;
  std::sort(pieces.begin(), pieces.end(),
            [](const std::pair<int, int>& a, const std::pair<int, int>& b) {
              return a.first < b.first;
            });

  std::memset(&rec, 0, sizeof(rec));
  for (std::size_t i = 0; i < 32; ++i) {
    rec.pieceSq[i] = 0xFF;
    rec.pieceCode[i] = 0;
  }
  for (std::size_t i = 0; i < pieces.size(); ++i) {
    rec.pieceSq[i] = static_cast<std::uint8_t>(pieces[i].first);
    rec.pieceCode[i] = static_cast<std::uint8_t>(pieces[i].second);
  }
  rec.stm = static_cast<std::uint8_t>(stm);
  rec.resultSTM = static_cast<std::int8_t>(job.result_stm);
  int clampedCp = cp;
  if (clampedCp > 30000) clampedCp = 30000;
  if (clampedCp < -30000) clampedCp = -30000;
  rec.scoreCpSTM = static_cast<std::int16_t>(clampedCp);
  rec.ply = static_cast<std::uint8_t>(job.ply % 256);
  return true;
}

int parseInitialPly(const Board& board) {
  std::istringstream fields(board.fen());
  std::string placement;
  std::string stmTok;
  std::string castlingTok;
  std::string epTok;
  long long halfmove = 0;
  long long fullmove = 1;
  if (!(fields >> placement >> stmTok >> castlingTok >> epTok >> halfmove >>
        fullmove)) {
    fullmove = 1;
  }
  if (fullmove < 1) fullmove = 1;
  const long long stmBlack = (board.sideToMove() == nekofish::BLACK) ? 1 : 0;
  long long ply = (fullmove - 1) * 2 + stmBlack;
  const long long kMax = static_cast<long long>(std::numeric_limits<int>::max());
  if (ply > kMax) ply = kMax;
  if (ply < 0) ply = 0;
  return static_cast<int>(ply);
}

std::string jsonEscape(const std::string& text) {
  std::string out;
  out.reserve(text.size() + 8);
  for (char c : text) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\b': out += "\\b"; break;
      case '\f': out += "\\f"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (static_cast<unsigned char>(c) < 0x20) {
          std::ostringstream oss;
          oss << "\\u" << std::hex << std::setw(4) << std::setfill('0')
              << static_cast<int>(static_cast<unsigned char>(c));
          out += oss.str();
        } else {
          out += c;
        }
        break;
    }
  }
  return out;
}

std::string formatEta(double etaSec) {
  const long long totalSec = static_cast<long long>(etaSec);
  std::ostringstream oss;
  oss << std::setw(2) << std::setfill('0') << (totalSec / 60) << ':'
      << std::setw(2) << std::setfill('0') << (totalSec % 60);
  return oss.str();
}

// Delete previous run outputs next to the prefix for a deterministic
// rebuild: <basename>_train_*.nkbin, <basename>_val_*.nkbin, *.tmp and
// <basename>_complete.json. Creates the parent directory if needed.
bool precleanOutputs(const std::string& prefix, std::mutex& cerrMutex) {
  fs::path prefixPath(prefix);
  fs::path parent = prefixPath.parent_path();
  if (parent.empty()) parent = ".";
  const std::string basename = prefixPath.filename().string();
  if (basename.empty()) return false;

  std::error_code ec;
  fs::create_directories(parent, ec);
  if (ec) {
    std::lock_guard<std::mutex> lock(cerrMutex);
    std::cerr << "error: cannot create output directory '" << parent.string()
              << "': " << ec.message() << "\n";
    return false;
  }

  const std::string trainPrefix = basename + "_train_";
  const std::string valPrefix = basename + "_val_";
  const std::string markerName = basename + "_complete.json";
  fs::directory_iterator it(parent, ec);
  if (ec) {
    std::lock_guard<std::mutex> lock(cerrMutex);
    std::cerr << "error: cannot list output directory '" << parent.string()
              << "': " << ec.message() << "\n";
    return false;
  }
  const fs::directory_iterator end;
  bool precleanOk = true;
  for (; it != end; it.increment(ec)) {
    if (ec) break;
    std::error_code entryEc;
    if (!it->is_regular_file(entryEc) || entryEc) continue;
    const std::string name = it->path().filename().string();
    const bool match =
        (startsWith(name, trainPrefix) && endsWith(name, ".nkbin")) ||
        (startsWith(name, valPrefix) && endsWith(name, ".nkbin")) ||
        // Scoped .tmp: only OUR prefix's temp files (audit Medium: never
        // delete unrelated *.tmp files in a shared output directory).
        (startsWith(name, basename + "_") && endsWith(name, ".tmp")) ||
        name == markerName;
    if (match) {
      std::error_code removeEc;
      fs::remove(it->path(), removeEc);
      if (removeEc) {
        // Audit F10 (R3): a failed removal (locked stale shard/marker)
        // must fail loudly instead of silently certifying over debris.
        std::lock_guard<std::mutex> lock(cerrMutex);
        std::cerr << "error: failed to remove stale output '" << it->path().string()
                  << "': " << removeEc.message() << "\n";
        precleanOk = false;
      }
    }
  }
  if (ec) {
    std::lock_guard<std::mutex> lock(cerrMutex);
    std::cerr << "error: failed listing output directory during preclean: "
              << ec.message() << "\n";
    return false;
  }
  return precleanOk;
}

}  // namespace

int main(int argc, char** argv) {
  // Audit F2 (R3): install abort handlers FIRST -- Ctrl+C during the
  // prescan/probe/preclean window must set the flag too, not default-kill.
  std::signal(SIGINT, handleSignal);
  std::signal(SIGTERM, handleSignal);
#ifdef _WIN32
  SetConsoleCtrlHandler(nekofishConsoleHandler, TRUE);
#endif
  std::string pgnPath;
  std::string stockfishPath;
  std::string outPrefix = "data/labelled/nekofish";
  std::uint64_t depth = 12;
  std::uint64_t threads = 6;
  std::uint64_t stride = 2;
  std::uint64_t minPly = 6;
  std::uint64_t maxGames = 0;
  std::uint64_t maxPositions = 0;
  std::uint64_t valModulo = 10;
  std::uint64_t shardRecords = 200000;
  std::uint64_t maxMs = 0;
  std::uint64_t maxNodes = 0;
  std::uint64_t cacheEntries = 1000000;
  std::uint64_t hashMb = 32;
  std::string affinitySpec;
  std::string enginePrioritySpec = "normal";
  std::string affinityModeSpec = "spill";

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto needValue = [&](std::uint64_t& dst, const char* flag) -> bool {
      if (i + 1 >= argc) {
        std::cerr << "error: " << flag << " requires a value\n";
        printUsage(std::cerr, argv[0]);
        return false;
      }
      const std::string value = argv[++i];
      if (!parseU64Strict(value, dst)) {
        std::cerr << "error: invalid value '" << value << "' for " << flag
                  << " (expected a non-negative integer)\n";
        printUsage(std::cerr, argv[0]);
        return false;
      }
      return true;
    };
    auto needString = [&](std::string& dst, const char* flag) -> bool {
      if (i + 1 >= argc) {
        std::cerr << "error: " << flag << " requires a value\n";
        printUsage(std::cerr, argv[0]);
        return false;
      }
      dst = argv[++i];
      return true;
    };

    if (arg == "--help" || arg == "-h") {
      printUsage(std::cout, argv[0]);
      return 0;
    } else if (arg == "--pgn") {
      if (!needString(pgnPath, "--pgn")) return 2;
    } else if (arg == "--stockfish") {
      if (!needString(stockfishPath, "--stockfish")) return 2;
    } else if (arg == "--out") {
      if (!needString(outPrefix, "--out")) return 2;
    } else if (arg == "--depth") {
      if (!needValue(depth, "--depth")) return 2;
    } else if (arg == "--threads") {
      if (!needValue(threads, "--threads")) return 2;
    } else if (arg == "--stride") {
      if (!needValue(stride, "--stride")) return 2;
    } else if (arg == "--min-ply") {
      if (!needValue(minPly, "--min-ply")) return 2;
    } else if (arg == "--max-games") {
      if (!needValue(maxGames, "--max-games")) return 2;
    } else if (arg == "--max-positions") {
      if (!needValue(maxPositions, "--max-positions")) return 2;
    } else if (arg == "--val-modulo") {
      if (!needValue(valModulo, "--val-modulo")) return 2;
    } else if (arg == "--shard-records") {
      if (!needValue(shardRecords, "--shard-records")) return 2;
    } else if (arg == "--max-ms") {
      if (!needValue(maxMs, "--max-ms")) return 2;
    } else if (arg == "--max-nodes") {
      if (!needValue(maxNodes, "--max-nodes")) return 2;
    } else if (arg == "--cache-entries") {
      if (!needValue(cacheEntries, "--cache-entries")) return 2;
    } else if (arg == "--hash-mb") {
      if (!needValue(hashMb, "--hash-mb")) return 2;
    } else if (arg == "--affinity") {
      if (!needString(affinitySpec, "--affinity")) return 2;
    } else if (arg == "--engine-priority") {
      if (!needString(enginePrioritySpec, "--engine-priority")) return 2;
    } else if (arg == "--affinity-mode") {
      if (!needString(affinityModeSpec, "--affinity-mode")) return 2;
    } else {
      std::cerr << "error: unknown argument '" << arg << "'\n";
      printUsage(std::cerr, argv[0]);
      return 2;
    }
  }

  const std::uint64_t kIntMax =
      static_cast<std::uint64_t>(std::numeric_limits<int>::max());
  // Specific validation messages naming the actual offending flag (audit Medium).
  const auto invalidArg = [&](const char* msg) {
    std::cerr << "error: " << msg << "\n";
    printUsage(std::cerr, argv[0]);
    return 2;
  };
  if (pgnPath.empty()) return invalidArg("--pgn is required");
  if (stockfishPath.empty()) return invalidArg("--stockfish is required");
  if (outPrefix.empty()) return invalidArg("--out must not be empty");
  if (depth < 1 || depth > 64) return invalidArg("--depth must be in [1,64]");
  if (threads < 1 || threads > 64) return invalidArg("--threads must be in [1,64]");
  if (stride < 1 || stride > kIntMax) return invalidArg("--stride must be >= 1");
  if (minPly > kIntMax) return invalidArg("--min-ply is too large");
  if (shardRecords < 1 || shardRecords > 10000000)
    return invalidArg("--shard-records must be in [1,10000000]");
  if (hashMb < 1 || hashMb > 1024) return invalidArg("--hash-mb must be in [1,1024]");
  if (cacheEntries > 16000000)
    return invalidArg("--cache-entries must be in [0,16000000]");

  // Parse --affinity: "p4" preset, "none", or comma list of logical CPUs.
  std::vector<unsigned> affinityCpus;
  std::string affinityLower = affinitySpec;
  for (char& c : affinityLower) {
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  }
  if (affinityLower == "p4") {
    affinityCpus = {0, 1, 2, 3};
  } else if (!affinitySpec.empty() && affinityLower != "none") {
    std::uint64_t v = 0;
    std::size_t pos = 0;
    const std::string& spec = affinitySpec;
    while (pos <= spec.size()) {
      const std::size_t comma = spec.find(',', pos);
      const std::string tok = spec.substr(pos, comma == std::string::npos
          ? std::string::npos : comma - pos);
      if (!parseU64Strict(tok, v) || v > 63) {
        return invalidArg("--affinity must be a comma list of logical CPUs 0..63, 'p4', or 'none'");
      }
      affinityCpus.push_back(static_cast<unsigned>(v));
      if (comma == std::string::npos) break;
      pos = comma + 1;
    }
    if (affinityCpus.empty()) {
      return invalidArg("--affinity must be a comma list of logical CPUs 0..63, 'p4', or 'none'");
    }
    {  // duplicate CPUs would silently double-book one core (audit M2)
      std::vector<unsigned> sorted = affinityCpus;
      std::sort(sorted.begin(), sorted.end());
      if (std::unique(sorted.begin(), sorted.end()) != sorted.end()) {
        return invalidArg("--affinity list contains duplicate CPUs");
      }
    }
  }
  if (!affinityCpus.empty() && threads > affinityCpus.size()) {
    std::cerr << "warning: --threads (" << threads << ") > --affinity CPUs ("
              << affinityCpus.size() << "); excess workers share cores\n";
  }
  nekofish::EnginePriority enginePriority = nekofish::EnginePriority::Normal;
  {
    std::string low = enginePrioritySpec;
    for (char& c : low) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (low == "normal") enginePriority = nekofish::EnginePriority::Normal;
    else if (low == "above") enginePriority = nekofish::EnginePriority::AboveNormal;
    else if (low == "high") enginePriority = nekofish::EnginePriority::High;
    else if (low == "realtime") enginePriority = nekofish::EnginePriority::Realtime;
    else return invalidArg("--engine-priority must be normal|above|high|realtime");
  }
  const auto affinityMaskFor = [&](std::uint64_t workerIdx) -> std::uint64_t {
    if (affinityCpus.empty()) return 0;
    const unsigned cpu = affinityCpus[workerIdx % affinityCpus.size()];
    return std::uint64_t{1} << cpu;
  };

  // Normalize trailing separators so basename/marker derivation is stable.
  while (outPrefix.size() > 1 &&
         (outPrefix.back() == '/' || outPrefix.back() == '\\')) {
    outPrefix.pop_back();
  }

  std::mutex cerrMutex;
  if (fs::path(outPrefix).filename().string().empty()) {
    std::cerr << "error: invalid --out prefix '" << outPrefix << "'\n";
    printUsage(std::cerr, argv[0]);
    return 2;
  }
  const std::uint64_t totalGames = nekofish::countPgnGames(pgnPath);

  std::unique_ptr<nekofish::PgnReader> readerPtr;
  try {
    readerPtr = std::make_unique<nekofish::PgnReader>(pgnPath);
  } catch (const std::exception& e) {
    std::cerr << "error: cannot open PGN '" << pgnPath << "': " << e.what()
              << "\n";
    return 1;
  }
  nekofish::PgnReader& reader = *readerPtr;

  // Audit Medium + R2: validate inputs BEFORE preclean deletes anything --
  // a typo'd --pgn/--stockfish must never destroy a previous run's output.
  // Existence alone is not enough (a directory/corrupt file passes it):
  // require a regular file AND a successful probe launch+handshake.
  {
    std::error_code ec;
    if (!fs::is_regular_file(stockfishPath, ec)) {
      std::cerr << "error: Stockfish binary is not a regular file: '"
                << stockfishPath << "'\n";
      return 1;
    }
    nekofish::StockfishClient probe;
    std::string probeErr;
    if (!probe.start(stockfishPath, 1, 16, &probeErr)) {
      std::cerr << "error: Stockfish probe launch failed for '" << stockfishPath
                << "': " << probeErr << "\n";
      return 1;
    }
    probe.shutdown();
  }
  if (!precleanOutputs(outPrefix, cerrMutex)) {
    return 1;
  }

  const auto startTime = std::chrono::steady_clock::now();

  nekofish::GameScheduler scheduler(static_cast<int>(threads), 4096,
                                    &g_abortRequested);
  {
    std::string lowMode = affinityModeSpec;
    for (char& c : lowMode) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (lowMode == "spill") {
      scheduler.setSpillEnabled(true);
    } else if (lowMode == "strict") {
      scheduler.setSpillEnabled(false);
    } else {
      return invalidArg("--affinity-mode must be spill|strict");
    }
  }
  nekofish::LabelCache labelCache(static_cast<std::size_t>(cacheEntries));
  BoundedQueue<Result> resultQueue(4096);
  std::atomic<std::uint64_t> totalNodesLabelled{0};
  std::atomic<std::uint64_t> searchLabelled{0};  // cache-miss searches (avg_nodes denominator, audit M1)

  std::atomic<std::uint64_t> gamesRead{0};
  std::atomic<std::uint64_t> acceptedGames{0};
  std::atomic<std::uint64_t> enqueued{0};
  std::atomic<std::uint64_t> labelled{0};
  std::atomic<std::uint64_t> valLabelled{0};
  std::atomic<std::uint64_t> failed{0};
  std::atomic<std::uint64_t> truncatedGames{0};
  std::atomic<std::uint64_t> skippedNoResult{0};
  std::atomic<std::uint64_t> invalidGames{0};
  std::atomic<bool> fatalAbort{false};
  std::atomic<bool> writerIoError{false};
  std::atomic<bool> progressDone{false};

  std::vector<std::string> completedShards;  // writer thread only, until join
  ShardWriter trainWriter(outPrefix, "train", shardRecords, &completedShards);
  ShardWriter valWriter(outPrefix, "val", shardRecords, &completedShards);

  const int depthInt = static_cast<int>(depth);
  const int maxMsInt = static_cast<int>(
      std::min<std::uint64_t>(maxMs, static_cast<std::uint64_t>(std::numeric_limits<int>::max())));

  // Live client registry so the producer can shutdown() every engine
  // on abort/fatal -- that is what actually unblocks workers stuck in
  // a blocking engine read (audit H2).
  std::mutex clientsMutex;
  std::vector<nekofish::StockfishClient*> liveClients;

  auto workerFunc = [&](int workerIdx) {
    // Audit F4 (R3): client lives OUTSIDE the try block and is registered
    // exactly once BEFORE start() -- an exception mid-worker can then
    // always unregister before destruction (no dangling registry ptr).
    nekofish::StockfishClient client;
    const auto unregisterClient = [&]() {
      std::lock_guard<std::mutex> lock(clientsMutex);
      liveClients.erase(
          std::remove(liveClients.begin(), liveClients.end(), &client),
          liveClients.end());
    };
    {
      std::lock_guard<std::mutex> lock(clientsMutex);
      liveClients.push_back(&client);
    }
   try {
    std::string err;
    if (!client.start(stockfishPath, 1, static_cast<int>(hashMb), &err,
                      affinityMaskFor(static_cast<std::uint64_t>(workerIdx)),
                      enginePriority)) {
      unregisterClient();
      {
        std::lock_guard<std::mutex> lock(cerrMutex);
        std::cerr << "error: failed to start Stockfish client '" << stockfishPath
                  << "': " << err << "\n";
      }
      fatalAbort.store(true);
      scheduler.closeAll();
      return;
    }
    int consecutiveFailures = 0;
    while (true) {
      nekofish::ScheduledJob job;
      if (!scheduler.pop(workerIdx, job)) break;
      if (g_abortRequested.load() || fatalAbort.load()) {
        scheduler.closeAll();
        break;
      }
      int cp = 0;
      std::string ferr;
      bool ok = false;
      // Single-flight cache: exactly one worker searches a given position;
      // concurrent duplicates briefly wait for the in-flight label, then
      // fall back to computing. Only 3x2ms retries: a depth-12 owner
      // needs 70-300ms, so longer waits almost never pay off (audit #1).
      nekofish::LabelCache::BeginResult beginRes =
          nekofish::LabelCache::BeginResult::Compute;
      for (int attempt = 0; attempt < 3; ++attempt) {
        beginRes = labelCache.begin(job.hash, cp);
        if (beginRes != nekofish::LabelCache::BeginResult::InFlight) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
      }
      if (beginRes == nekofish::LabelCache::BeginResult::Hit) {
        ok = true;  // exact duplicate position: stored label reused
      } else {
        nekofish::StockfishClient::TimedResult timed;
        ok = client.labelFenTimed(job.fen, depthInt, maxMsInt, maxNodes, timed, &ferr);
        if (!ok && !g_abortRequested.load() && !fatalAbort.load()) {
          std::string rerr;
          client.restart(&rerr);
          // Audit H1 (R2): abort may have landed during restart -- do not
          // start a fresh search the abort path can no longer reach.
          if (!g_abortRequested.load() && !fatalAbort.load()) {
            ok = client.labelFenTimed(job.fen, depthInt, maxMsInt, maxNodes, timed, &ferr);
          }
        }
        if (ok) {
          cp = timed.cp;
          totalNodesLabelled.fetch_add(timed.nodes, std::memory_order_relaxed);
          searchLabelled.fetch_add(1, std::memory_order_relaxed);
          labelCache.store(job.hash, cp);
        } else {
          labelCache.release(job.hash);  // free the reservation for a retry elsewhere
        }
      }
      if (ok) {
        consecutiveFailures = 0;
      } else if (++consecutiveFailures > 50) {
        // Circuit breaker (audit Medium): a binary that handshakes then
        // dies on every `go` must abort fast, not burn the whole month.
        std::lock_guard<std::mutex> lock(cerrMutex);
        std::cerr << "error: Stockfish client failed >50 consecutive positions "
                     "(last error: " << ferr << "); aborting run\n";
        fatalAbort.store(true);
        scheduler.closeAll();
      }
      Result res;
      res.seq = job.seq;
      res.ok = ok;
      res.cp = cp;
      res.is_val = job.is_val;
      res.job = std::move(job);
      if (!resultQueue.push(std::move(res))) break;
    }
    unregisterClient();
    client.shutdown();
   } catch (const std::exception& e) {
    unregisterClient();
    client.shutdown();
    std::lock_guard<std::mutex> lock(cerrMutex);
    std::cerr << "error: worker thread failed: " << e.what() << "\n";
    fatalAbort.store(true);
    scheduler.closeAll();
   }
  };

  auto writerFunc = [&]() {
   try {
    bool ioError = false;
    Result res;
    while (resultQueue.pop(res)) {
      if (g_abortRequested.load() || fatalAbort.load()) {
        continue;  // drain only; shards are aborted below
      }
      if (!res.ok) {
        failed.fetch_add(1);
        continue;
      }
      nekofish::datafmt::Record rec;
      if (!packRecord(res.job, res.cp, rec)) {
        failed.fetch_add(1);
        continue;
      }
      ShardWriter& writer = res.is_val ? valWriter : trainWriter;
      if (!writer.writeRecord(rec)) {
        ioError = true;
        writerIoError.store(true);
        {
          std::lock_guard<std::mutex> lock(cerrMutex);
          std::cerr << "error: failed writing output shard for prefix '"
                    << outPrefix << "'\n";
        }
        fatalAbort.store(true);
        scheduler.closeAll();  // wake a producer blocked on push
        continue;
      }
      labelled.fetch_add(1);
      if (res.is_val) valLabelled.fetch_add(1);
    }
    if (ioError) {
      writerIoError.store(true);
    }
    if (g_abortRequested.load() || fatalAbort.load() || ioError) {
      trainWriter.abortShard();
      valWriter.abortShard();
    } else {
      const bool trainOk = trainWriter.finishCommit();
      const bool valOk = valWriter.finishCommit();
      if (!trainOk || !valOk) {
        writerIoError.store(true);
        trainWriter.abortShard();
        valWriter.abortShard();
      }
    }
   } catch (const std::exception& e) {
    trainWriter.abortShard();
    valWriter.abortShard();
    std::lock_guard<std::mutex> lock(cerrMutex);
    std::cerr << "error: writer thread failed: " << e.what() << "\n";
    writerIoError.store(true);
    fatalAbort.store(true);
    scheduler.closeAll();
    resultQueue.close();  // audit H2 (R3): wake workers blocked in result push
   }
  };

  auto progressFunc = [&]() {
    const char* frames = "-\\|/";
    std::uint64_t tick = 0;
    while (!progressDone.load()) {
      ++tick;
      const auto now = std::chrono::steady_clock::now();
      const double elapsed =
          std::chrono::duration<double>(now - startTime).count();
      const std::uint64_t gamesReadNow = gamesRead.load();
      const std::uint64_t labelledNow = labelled.load();
      const double rate = elapsed > 0.0
                              ? static_cast<double>(labelledNow) / elapsed
                              : 0.0;
      std::string eta = "--:--";
      if (totalGames > 0 && gamesReadNow >= totalGames) {
        eta = "00:00";
      } else if (totalGames > 0 && elapsed > 0.0 && gamesReadNow > 0) {
        const double gamesPerSec =
            static_cast<double>(gamesReadNow) / elapsed;
        if (gamesPerSec > 0.0) {
          const double etaSec = static_cast<double>(totalGames - gamesReadNow) /
                                gamesPerSec;
          eta = formatEta(etaSec);
        }
      }
      std::ostringstream line;
      if (totalGames > 0) {
        const double pctD =
            static_cast<double>(gamesReadNow) * 100.0 /
            static_cast<double>(totalGames);
        int pct = static_cast<int>(pctD);
        if (pct > 100) pct = 100;
        if (pct < 0) pct = 0;
        int filled = static_cast<int>(pctD / 100.0 * 40.0);
        if (filled > 40) filled = 40;
        if (filled < 0) filled = 0;
        std::string bar(40, '-');
        for (int i = 0; i < filled; ++i) bar[static_cast<std::size_t>(i)] = '#';
        line << '[' << bar << "] " << pct << "% games " << gamesReadNow << '/'
             << totalGames;
      } else {
        line << '[' << frames[tick % 4] << "] --% games " << gamesReadNow
             << "/0";
      }
      line << " accepted " << acceptedGames.load() << " pos enqueued "
           << enqueued.load() << " labelled " << labelledNow << " failed "
           << failed.load() << " rate " << std::fixed << std::setprecision(1)
           << rate << " pos/s ETA " << eta;
      {
        std::lock_guard<std::mutex> lock(cerrMutex);
        std::cerr << '\r' << line.str() << std::flush;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(250));
    }
  };

  std::thread writerThread;
  std::thread progressThread;
  std::vector<std::thread> workers;
  workers.reserve(static_cast<std::size_t>(threads));
  try {
    writerThread = std::thread(writerFunc);
    progressThread = std::thread(progressFunc);
    for (std::uint64_t t = 0; t < threads; ++t) {
      workers.emplace_back(workerFunc, static_cast<int>(t));
    }
  } catch (const std::exception& e) {
    {
      std::lock_guard<std::mutex> lock(cerrMutex);
      std::cerr << "error: failed to launch worker threads: " << e.what()
                << "\n";
    }
    fatalAbort.store(true);
    scheduler.closeAll();
    for (auto& w : workers) {
      if (w.joinable()) w.join();
    }
    resultQueue.close();
    if (writerThread.joinable()) writerThread.join();
    progressDone.store(true);
    if (progressThread.joinable()) progressThread.join();
    return 1;
  }

  // Abort watchdog (audit F2 R3): repeatedly shutdown()s every live
  // engine while abort/fatal is set, including during tail-drain joins
  // after the producer has finished. Holding clientsMutex during the
  // calls keeps registry pointers valid (workers unregister-block).
  std::atomic<bool> watchdogDone{false};
  std::thread watchdogThread([&]() {
    while (!watchdogDone.load()) {
      if (g_abortRequested.load() || fatalAbort.load()) {
        std::lock_guard<std::mutex> lock(clientsMutex);
        for (auto* c : liveClients) c->shutdown();
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(200));
    }
  });

  // ---- Producer (main thread) ----
  try {
    Board board;
    std::uint64_t nextSeq = 0;
    bool stopProduction = false;
    while (!stopProduction) {
      if (g_abortRequested.load() || fatalAbort.load()) break;
      if (maxGames > 0 && acceptedGames.load() >= maxGames) break;
      nekofish::RawGame game;
      if (!reader.next(game)) break;
      gamesRead.fetch_add(1);
      if (g_abortRequested.load() || fatalAbort.load()) break;

      int whiteVal = 0;
      if (game.result == "1-0") {
        whiteVal = 1;
      } else if (game.result == "0-1") {
        whiteVal = -1;
      } else if (game.result == "1/2-1/2") {
        whiteVal = 0;
      } else {
        skippedNoResult.fetch_add(1);
        continue;
      }

      // Audit H3: set up the board BEFORE counting the game accepted --
      // an invalid-FEN game consumes no val slot and no --max-games slot.
      if (!game.fen.empty()) {
        if (!board.setFen(game.fen)) {
          invalidGames.fetch_add(1);
          continue;
        }
      } else {
        board.setStartpos();
      }
      const std::uint64_t acceptedIdx = acceptedGames.fetch_add(1);
      const bool isVal =
          valModulo > 0 && (acceptedIdx % valModulo == 0);
      // Game affinity: every position of this game goes to ONE worker
      // queue so its Stockfish TT stays warm across consecutive
      // positions (quality-identical speedup, measured A/B).
      const int jobWorker = scheduler.nextWorkerForGame();

      int plyCount = parseInitialPly(board);
      bool gameTruncated = false;
      for (const std::string& token : game.sanTokens) {
        if (g_abortRequested.load() || fatalAbort.load()) {
          stopProduction = true;
          break;
        }
        if (plyCount >= static_cast<int>(minPly) &&
            plyCount % static_cast<int>(stride) == 0) {
          if (maxPositions > 0 && enqueued.load() >= maxPositions) {
            stopProduction = true;
            break;
          }
          const int stmBlack = (board.sideToMove() == nekofish::BLACK) ? 1 : 0;
          const int resultStm = stmBlack ? -whiteVal : whiteVal;
          nekofish::ScheduledJob job{board.fen(), resultStm, plyCount, isVal,
                                     nextSeq++, jobWorker, board.hash()};
          if (!scheduler.push(jobWorker, std::move(job))) {
            stopProduction = true;
            break;
          }
          enqueued.fetch_add(1);
        }
        Move mv;
        if (!nekofish::sanToMove(board, token, mv)) {
          truncatedGames.fetch_add(1);
          gameTruncated = true;
          break;
        }
        Undo undo;
        board.makeMove(mv, undo);
        ++plyCount;
      }
      // Audit F3 (R3): a game whose movetext never reached a result
      // token was cut short (truncated download/copy) -- count it
      // truncated so it blocks certification, even though the positions
      // enqueued before the cut are validly labelled.
      if (!game.hasMovetextResult && !gameTruncated) {
        truncatedGames.fetch_add(1);
      }
    }
  } catch (const std::exception& e) {
    // Audit Medium: a reader/producer exception (bad_alloc on pathological
    // input, etc.) must fail the run cleanly, never terminate with
    // joinable threads still outstanding.
    std::lock_guard<std::mutex> lock(cerrMutex);
    std::cerr << "error: producer failed: " << e.what() << "\n";
    fatalAbort.store(true);
  }

  // Abort shutdown is handled by the watchdog thread (audit F2 R3: a
  // one-shot pass here misses aborts that land after this point while
  // main parks in join()).
  scheduler.closeAll();
  for (auto& w : workers) {
    if (w.joinable()) w.join();
  }
  resultQueue.close();
  if (writerThread.joinable()) writerThread.join();
  progressDone.store(true);
  if (progressThread.joinable()) progressThread.join();
  watchdogDone.store(true);
  if (watchdogThread.joinable()) watchdogThread.join();
  {
    std::lock_guard<std::mutex> lock(cerrMutex);
    std::cerr << '\r' << std::string(160, ' ') << '\r' << '\n' << std::flush;
  }
  // readerPtr intentionally lives until after the marker decision below
  // (reader.truncatedInput() is read there); destroyed at return.

  const double elapsedSec =
      std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                    startTime)
          .count();
  const std::uint64_t labelledNow = labelled.load();
  const double posPerSec =
      elapsedSec > 0.0 ? static_cast<double>(labelledNow) / elapsedSec : 0.0;
  const bool aborted = g_abortRequested.load();
  const bool fatal = fatalAbort.load();
  const bool ioError = writerIoError.load();
  const std::uint64_t failedNow = failed.load();

  if (aborted) {
    std::lock_guard<std::mutex> lock(cerrMutex);
    std::cerr << "Aborted; in-flight shard .tmp files removed, no completion "
                 "marker written.\n";
    return 130;
  }

  // Audit H1/H3: the marker certifies a COMPLETE conversion only.
  // Truncated input (EOF in comment/variation), a games-read vs
  // prescan-count mismatch, truncated games, or invalid-FEN games all
  // block certification (shards remain on disk, usable, but uncertified).
  const bool inputTruncated = reader.truncatedInput();
  const bool gamesMismatch =
      maxGames == 0 && totalGames > 0 && gamesRead.load() != totalGames;
  // Audit Medium (R2): a --max-games/--max-positions-limited run and a
  // zero-game input must NEVER be certified as a complete conversion.
  const bool limitedRun =
      (maxGames > 0 && acceptedGames.load() >= maxGames) ||
      (maxPositions > 0 && enqueued.load() >= maxPositions);
  const bool emptyInput = (totalGames == 0 && gamesRead.load() == 0);
  const bool canWriteMarker = !fatal && !ioError && failedNow == 0 &&
                              labelledNow > 0 &&
                              !inputTruncated && !gamesMismatch && !limitedRun &&
                              !emptyInput && truncatedGames.load() == 0 &&
                              invalidGames.load() == 0;
  const std::string markerPath = outPrefix + "_complete.json";
  bool markerWritten = false;
  if (canWriteMarker) {
    std::ostringstream json;
    json << "{\"games\":" << acceptedGames.load()
         << ",\"positions\":" << labelledNow
         << ",\"val_positions\":" << valLabelled.load() << ",\"shards\":[";
    for (std::size_t i = 0; i < completedShards.size(); ++i) {
      if (i > 0) json << ',';
      json << '"' << jsonEscape(completedShards[i]) << '"';
    }
    json << "],\"skipped_invalid\":" << invalidGames.load()
         << ",\"labeller_failures\":0,"
         << "\"truncated_games\":" << truncatedGames.load()
         << ",\"complete_marker\":\"" << jsonEscape(markerPath) << "\"}";
    const std::string tmpMarker = markerPath + ".tmp";
    bool wrote = false;
    {
      std::ofstream out(tmpMarker, std::ios::binary | std::ios::trunc);
      out << json.str();
      out.flush();
      wrote = static_cast<bool>(out);
      out.close();
      wrote = wrote && static_cast<bool>(out);
    }
    if (wrote) {
      std::error_code ec;
      fs::rename(tmpMarker, markerPath, ec);
      if (ec) {
        std::error_code ec2;
        fs::remove(markerPath, ec2);
        ec.clear();
        fs::rename(tmpMarker, markerPath, ec);
      }
      markerWritten = !ec;
      if (!markerWritten) {
        std::error_code ec3;
        fs::remove(tmpMarker, ec3);
      }
    }
    if (!markerWritten) {
      std::lock_guard<std::mutex> lock(cerrMutex);
      std::cerr << "error: failed to write completion marker '" << markerPath
                << "'\n";
    }
  }

  std::cout << "games: " << acceptedGames.load() << "\n"
            << "games_read: " << gamesRead.load() << "\n"
            << "total_games_prescan: " << totalGames << "\n"
            << "skipped_invalid: " << invalidGames.load() << "\n"
            << "input_truncated: " << (inputTruncated ? "true" : "false") << "\n"
            << "limited_run: " << (limitedRun ? "true" : "false") << "\n"
            << "positions: " << labelledNow << "\n"
            << "val_positions: " << valLabelled.load() << "\n"
            << "failed: " << failedNow << "\n"
            << "truncated_games: " << truncatedGames.load() << "\n"
            << "elapsed_sec: " << std::fixed << std::setprecision(1)
            << elapsedSec << "\n"
            << "positions_per_sec: " << std::fixed << std::setprecision(1)
            << posPerSec << "\n"
            << "cache_hits: " << labelCache.hits() << "\n"
            << "cache_misses: " << labelCache.misses() << "\n"
            << "cache_size: " << labelCache.size() << "\n"
            << "avg_nodes_per_label: "
            << (searchLabelled.load() > 0
                    ? static_cast<double>(totalNodesLabelled.load()) /
                          static_cast<double>(searchLabelled.load())
                    : 0.0)
            << "\n"
            << "out_prefix: " << outPrefix << "\n"
            << "marker: " << (markerWritten ? markerPath : std::string("none"))
            << "\n"
            << "Done: labelled " << labelledNow << " positions ("
            << valLabelled.load() << " val) from " << acceptedGames.load()
            << " games in " << std::fixed << std::setprecision(1) << elapsedSec
            << "s (" << std::fixed << std::setprecision(1) << posPerSec
            << " pos/s); failed=" << failedNow
            << " truncated=" << truncatedGames.load() << " -> " << outPrefix
            << "\n";
  std::cout << std::flush;

  if (fatal || ioError || failedNow > 0 || !markerWritten) {
    if (!fatal && !ioError && failedNow == 0) {
      std::lock_guard<std::mutex> lock(cerrMutex);
      std::cerr << "WARNING: shards written but NOT certified complete "
                   "(truncated_games=" << truncatedGames.load()
                << " invalid_games=" << invalidGames.load()
                << " input_truncated=" << (inputTruncated ? "true" : "false")
                << " games_mismatch=" << (gamesMismatch ? "true" : "false")
                << " limited=" << (limitedRun ? "true" : "false")
                << " empty=" << (emptyInput ? "true" : "false")
                << "); no marker written. Shards remain usable for training.\n";
    }
    return 1;
  }
  return 0;
}
