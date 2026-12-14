// Copyright (C) 2026 Vaibhav - nekofish. GPL-3.0-only. See LICENSE.
#pragma once
#include <atomic>
#include <cstdint>
#include <memory>
#include <string>

namespace nekofish {

// Result of parsing a UCI "score" token out of an info line.
// cp is ALWAYS side-to-move-relative (verified empirically against
// Stockfish sf_19: same board scored -707 with Black to move losing,
// vs +cp with White to move winning). Mate scores map to +/-30000
// (mate 0 == side to move is mated == -30000).
struct ScoreParse {
  bool ok = false;
  int cp = 0;  // centipawns STM-relative, clamped to [-30000, 30000]
};
ScoreParse parseUciScore(const std::string& infoLine);

// Optional OS scheduling priority for the spawned engine process.
// Windows only (SetPriorityClass); accepted and ignored on POSIX.
// Normal preserves the default CreateProcess/fork priority bit-for-bit.
// WARNING: Realtime (REALTIME_PRIORITY_CLASS) can starve OS/input
// threads on saturated machines; opt-in only.
enum class EnginePriority { Normal, AboveNormal, High, Realtime };

// One single-threaded Stockfish UCI process. NOT thread-safe: each
// worker thread must own its own client. start() spawns the process and
// completes the UCI handshake (uci/isready) before returning.
class StockfishClient {
 public:
  StockfishClient();
  ~StockfishClient();
  StockfishClient(const StockfishClient&) = delete;
  StockfishClient& operator=(const StockfishClient&) = delete;

  // threadsPerEngine is forced to 1 by the labeller design (parallelism
  // comes from multiple clients); values >1 are passed through anyway.
  // affinityMask != 0 pins the spawned process to those logical
  // processors (Windows SetProcessAffinityMask; best-effort, ignored
  // where unsupported). 0 = no pinning.
  // priority: Windows-only best-effort process priority (see
  // EnginePriority); Normal = no SetPriorityClass call. Ignored on POSIX.
  bool start(const std::string& binaryPath, int threadsPerEngine = 1,
             int hashMb = 32, std::string* err = nullptr,
             std::uint64_t affinityMask = 0,
             EnginePriority priority = EnginePriority::Normal);
  void shutdown();
  // Kill and respawn with the stored parameters (after start()).
  bool restart(std::string* err = nullptr);
  bool alive() const;

  // Label one position: sends "position fen <fen>" then
  // "go depth <depth>" (+ "movetime <ms>" when movetimeMs > 0, +
  // "nodes <n>" when nodesLimit > 0; UCI stops at the first limit hit)
  // and reads info lines until bestmove. Returns STM-relative cp in
  // cpOut (mate mapped to +/-30000). On any engine/IO failure returns
  // false and sets *err; the client may be dead -- caller restarts.
  bool labelFen(const std::string& fen, int depth, int movetimeMs,
                std::uint64_t nodesLimit, int& cpOut,
                std::string* err = nullptr);

  // Timed variant: also reports the engine's own node count for the
  // search (last info line's "nodes" field, 0 if absent) and wall time.
  struct TimedResult {
    int cp = 0;
    std::uint64_t nodes = 0;
    double millis = 0.0;
  };
  bool labelFenTimed(const std::string& fen, int depth, int movetimeMs,
                     std::uint64_t nodesLimit, TimedResult& out,
                     std::string* err = nullptr);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  std::string binaryPath_;
  int threadsPerEngine_ = 1;
  int hashMb_ = 32;
  std::uint64_t affinityMask_ = 0;
  EnginePriority priority_ = EnginePriority::Normal;
  // Atomic: shutdown() may be called concurrently by the producer
  // (abort path) and the owning worker (exit path); shutdown is always
  // safe to call (Impl::terminate is mutex-serialized + idempotent)
  // and effective even mid-handshake.
  std::atomic<bool> started_{false};
};

}  // namespace nekofish
