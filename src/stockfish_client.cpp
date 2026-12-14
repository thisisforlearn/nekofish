// Copyright (C) 2026 Vaibhav - nekofish. GPL-3.0-only. See LICENSE.
#include "nekofish/stockfish_client.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <cerrno>
#include <csignal>
#include <poll.h>
#include <pthread.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace nekofish {
namespace {

bool startsWith(const std::string& s, const char* prefix) {
  const std::size_t n = std::strlen(prefix);
  return s.size() >= n && s.compare(0, n, prefix) == 0;
}

void setErr(std::string* err, const std::string& msg) {
  if (err != nullptr) {
    *err = msg;
  }
}

int clampCp(long long v) {
  if (v > 30000) {
    return 30000;
  }
  if (v < -30000) {
    return -30000;
  }
  return static_cast<int>(v);
}

// Parse a signed decimal integer starting at s[start]. Saturates the
// magnitude far above the +-30000 clamp range while still consuming all
// digits, so arbitrarily long digit runs cannot overflow.
bool parseSignedAt(const std::string& s, std::size_t start, long long& out) {
  std::size_t i = start;
  bool neg = false;
  if (i < s.size() && (s[i] == '-' || s[i] == '+')) {
    neg = (s[i] == '-');
    ++i;
  }
  if (i >= s.size() || std::isdigit(static_cast<unsigned char>(s[i])) == 0) {
    return false;
  }
  long long value = 0;
  while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i])) != 0) {
    const int digit = s[i] - '0';
    if (value <= 100000000LL) {
      value = value * 10 + digit;
    }
    ++i;
  }
  out = neg ? -value : value;
  return true;
}

}  // namespace

ScoreParse parseUciScore(const std::string& infoLine) {
  ScoreParse result;
  const char* cpToken = " score cp ";
  const std::size_t cpPos = infoLine.find(cpToken);
  if (cpPos != std::string::npos) {
    long long v = 0;
    if (!parseSignedAt(infoLine, cpPos + std::strlen(cpToken), v)) {
      return result;
    }
    result.ok = true;
    result.cp = clampCp(v);  // UCI cp is side-to-move relative.
    return result;
  }
  const char* mateToken = " score mate ";
  const std::size_t matePos = infoLine.find(mateToken);
  if (matePos != std::string::npos) {
    long long v = 0;
    if (!parseSignedAt(infoLine, matePos + std::strlen(mateToken), v)) {
      return result;
    }
    result.ok = true;
    // Positive mate is a win for the side to move; negative or zero
    // (mate 0 == side to move is mated) is a loss.
    result.cp = (v > 0 ? 30000 : -30000);
    return result;
  }
  return result;
}

struct StockfishClient::Impl {
#ifdef _WIN32
  PROCESS_INFORMATION processInfo{};
  HANDLE childStdinWrite = nullptr;
  HANDLE childStdoutRead = nullptr;
  bool hasProcess = false;
  // Windows reader thread (audit F1 R3): blocking ReadFile on this thread
  // feeds readBuffer under bufferMutex; readLine() waits on bufferCv with
  // a real deadline. (Anonymous-pipe handles are NOT overlapped-capable
  // here, so overlapped ReadFile+Wait blocked synchronously -- the thread
  // design is the reliable deadline mechanism.)
  std::thread readerThread;
  std::mutex bufferMutex;
  std::condition_variable bufferCv;
#else
  pid_t pid = -1;
  int childStdinWrite = -1;
  int childStdoutRead = -1;
#endif
  std::string readBuffer;
  bool readEof = false;
  // Serializes terminate() callers (owning worker vs abort-path producer
  // shutdown): exactly one performs the kill/close sequence (audit H2 R2).
  std::mutex terminateMutex;

  bool spawn(const std::string& binaryPath, std::string* err,
             std::uint64_t affinityMask = 0,
             EnginePriority priority = EnginePriority::Normal) {
    // Audit H1 (final): serialize spawn against terminate() so a watchdog
    // shutdown can never interleave with handle/processInfo/thread
    // assignment here. terminate() takes the same mutex.
    std::lock_guard<std::mutex> spawnLock(terminateMutex);
    readBuffer.clear();
    readEof = false;
#ifdef _WIN32
    HANDLE stdinRead = nullptr;
    HANDLE stdinWrite = nullptr;
    HANDLE stdoutRead = nullptr;
    HANDLE stdoutWrite = nullptr;
    SECURITY_ATTRIBUTES sa{};
    sa.nLength = sizeof(sa);
    sa.bInheritHandle = TRUE;
    if (CreatePipe(&stdinRead, &stdinWrite, &sa, 0) == FALSE) {
      setErr(err, "CreatePipe(stdin) failed, GetLastError=" +
                      std::to_string(static_cast<unsigned long>(GetLastError())));
      return false;
    }
    if (CreatePipe(&stdoutRead, &stdoutWrite, &sa, 0) == FALSE) {
      setErr(err, "CreatePipe(stdout) failed, GetLastError=" +
                      std::to_string(static_cast<unsigned long>(GetLastError())));
      CloseHandle(stdinRead);
      CloseHandle(stdinWrite);
      return false;
    }
    // Our ends must not be inherited by the child (or its children).
    SetHandleInformation(stdinWrite, HANDLE_FLAG_INHERIT, 0);
    SetHandleInformation(stdoutRead, HANDLE_FLAG_INHERIT, 0);

    std::string cmdLine = binaryPath;
    if (binaryPath.find(' ') != std::string::npos ||
        binaryPath.find('\t') != std::string::npos) {
      cmdLine = "\"" + binaryPath + "\"";
    }
    std::vector<char> cmdBuf(cmdLine.begin(), cmdLine.end());
    cmdBuf.push_back('\0');

    STARTUPINFOA si{};
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESTDHANDLES | STARTF_USESHOWWINDOW;
    si.wShowWindow = SW_HIDE;
    si.hStdInput = stdinRead;
    si.hStdOutput = stdoutWrite;
    si.hStdError = GetStdHandle(STD_ERROR_HANDLE);

    PROCESS_INFORMATION pi{};
    const BOOL created =
        CreateProcessA(nullptr, cmdBuf.data(), nullptr, nullptr, TRUE,
                       CREATE_NO_WINDOW, nullptr, nullptr, &si, &pi);
    CloseHandle(stdinRead);
    CloseHandle(stdoutWrite);
    if (created == FALSE) {
      setErr(err, "CreateProcessA failed for '" + binaryPath +
                      "', GetLastError=" +
                      std::to_string(static_cast<unsigned long>(GetLastError())));
      CloseHandle(stdinWrite);
      CloseHandle(stdoutRead);
      return false;
    }
    processInfo = pi;
    childStdinWrite = stdinWrite;
    childStdoutRead = stdoutRead;
    hasProcess = true;
    if (affinityMask != 0) {
      // Best-effort core pinning (hybrid P/E scheduling): failure is
      // non-fatal -- the OS scheduler remains free to place the thread.
      SetProcessAffinityMask(pi.hProcess, static_cast<DWORD_PTR>(affinityMask));
    }
    if (priority != EnginePriority::Normal) {
      // Documented EcoQoS opt-out (Microsoft Learn, SetProcessInformation):
      // PROCESS_POWER_THROTTLING_EXECUTION_SPEED with StateMask=0 turns
      // execution-speed throttling OFF for this child. Best-effort.
      PROCESS_POWER_THROTTLING_STATE throttleState{};
      throttleState.Version = PROCESS_POWER_THROTTLING_CURRENT_VERSION;
      throttleState.ControlMask = PROCESS_POWER_THROTTLING_EXECUTION_SPEED;
      throttleState.StateMask = 0;
      SetProcessInformation(pi.hProcess, ProcessPowerThrottling,
                            &throttleState, sizeof(throttleState));
    }
    if (priority != EnginePriority::Normal) {
      // Best-effort priority raise (EcoQoS/background-throttling A/B):
      // hidden/background children may otherwise be demoted by Windows.
      // Failure is non-fatal; Normal leaves the default priority untouched.
      DWORD priorityClass = ABOVE_NORMAL_PRIORITY_CLASS;
      switch (priority) {
        case EnginePriority::Realtime:
          priorityClass = REALTIME_PRIORITY_CLASS;
          break;
        case EnginePriority::High:
          priorityClass = HIGH_PRIORITY_CLASS;
          break;
        case EnginePriority::AboveNormal:
        case EnginePriority::Normal:
          priorityClass = ABOVE_NORMAL_PRIORITY_CLASS;
          break;
      }
      (void)SetPriorityClass(processInfo.hProcess, priorityClass);
    }
    readEof = false;
    readerThread = std::thread([this]() {
      char rbuf[4096];
      for (;;) {
        DWORD n = 0;
        const BOOL ok = ReadFile(childStdoutRead, rbuf,
                                 static_cast<DWORD>(sizeof(rbuf)), &n, nullptr);
        {
          std::lock_guard<std::mutex> lock(bufferMutex);
          if (n > 0) readBuffer.append(rbuf, n);
          if (ok == FALSE || n == 0) readEof = true;
        }
        bufferCv.notify_all();
        if (ok == FALSE || n == 0) break;
      }
    });
    return true;
#else
    // TODO: POSIX priority (setpriority/nice) could be added later; for
    // now the priority argument is accepted and ignored on POSIX.
    (void)priority;
    int stdinPipe[2] = {-1, -1};
    int stdoutPipe[2] = {-1, -1};
    if (pipe(stdinPipe) != 0) {
      setErr(err, std::string("pipe(stdin) failed: ") + std::strerror(errno));
      return false;
    }
    if (pipe(stdoutPipe) != 0) {
      setErr(err, std::string("pipe(stdout) failed: ") + std::strerror(errno));
      close(stdinPipe[0]);
      close(stdinPipe[1]);
      return false;
    }
    const pid_t childPid = fork();
    if (childPid < 0) {
      setErr(err, std::string("fork failed: ") + std::strerror(errno));
      close(stdinPipe[0]);
      close(stdinPipe[1]);
      close(stdoutPipe[0]);
      close(stdoutPipe[1]);
      return false;
    }
    if (childPid == 0) {
      if (dup2(stdinPipe[0], STDIN_FILENO) < 0 ||
          dup2(stdoutPipe[1], STDOUT_FILENO) < 0) {
        _exit(127);
      }
      close(stdinPipe[0]);
      close(stdinPipe[1]);
      close(stdoutPipe[0]);
      close(stdoutPipe[1]);
      execl(binaryPath.c_str(), binaryPath.c_str(),
            static_cast<char*>(nullptr));
      _exit(127);
    }
    close(stdinPipe[0]);
    close(stdoutPipe[1]);
    pid = childPid;
    childStdinWrite = stdinPipe[1];
    childStdoutRead = stdoutPipe[0];
    return true;
#endif
  }

  bool writeAll(const std::string& data, std::string* err) {
    if (data.empty()) {
      return true;
    }
#ifdef _WIN32
    if (childStdinWrite == nullptr) {
      setErr(err, "stockfish stdin handle is null");
      return false;
    }
    std::size_t offset = 0;
    while (offset < data.size()) {
      const DWORD remaining =
          static_cast<DWORD>(data.size() - offset);
      DWORD written = 0;
      const BOOL ok = WriteFile(childStdinWrite, data.data() + offset,
                                remaining, &written, nullptr);
      if (ok == FALSE || written == 0) {
        setErr(err, "WriteFile to stockfish failed, GetLastError=" +
                        std::to_string(static_cast<unsigned long>(GetLastError())));
        return false;
      }
      offset += written;
    }
    return true;
#else
    if (childStdinWrite < 0) {
      setErr(err, "stockfish stdin fd is invalid");
      return false;
    }
    // Block SIGPIPE for this thread so writing to a dead engine yields
    // EPIPE instead of killing the host process.
    sigset_t pipeSet;
    sigset_t oldSet;
    sigemptyset(&pipeSet);
    sigaddset(&pipeSet, SIGPIPE);
    const bool masked = (pthread_sigmask(SIG_BLOCK, &pipeSet, &oldSet) == 0);
    bool ok = true;
    std::string failMsg;
    std::size_t offset = 0;
    while (offset < data.size()) {
      const ssize_t n = ::write(childStdinWrite, data.data() + offset,
                                data.size() - offset);
      if (n < 0) {
        if (errno == EINTR) {
          continue;
        }
        failMsg = std::string("write to stockfish failed: ") + std::strerror(errno);
        ok = false;
        break;
      }
      if (n == 0) {
        failMsg = "write to stockfish returned 0";
        ok = false;
        break;
      }
      offset += static_cast<std::size_t>(n);
    }
    if (masked) {
      pthread_sigmask(SIG_SETMASK, &oldSet, nullptr);
    }
    if (!ok) {
      setErr(err, failMsg);
    }
    return ok;
#endif
  }

  // Reads one '\n'-terminated line (trailing '\r' stripped). Deadlines
  // are enforced on both platforms: POSIX via poll(), Windows via a
  // reader thread + condition variable (audit F1 R3).
  bool readLine(std::string& out, std::string* err, bool deadlineActive,
                std::chrono::steady_clock::time_point deadline) {
    (void)deadlineActive;
    (void)deadline;
    out.clear();
    char buf[4096];
    for (;;) {
#ifdef _WIN32
      // Reader thread appends under bufferMutex; hold it across the
      // find/EOF checks and the wait below (wait releases it).
      std::unique_lock<std::mutex> bufLock(bufferMutex);
#endif
      const std::size_t nl = readBuffer.find('\n');
      if (nl != std::string::npos) {
        out = readBuffer.substr(0, nl);
        readBuffer.erase(0, nl + 1);
        if (!out.empty() && out.back() == '\r') {
          out.pop_back();
        }
        return true;
      }
      if (readEof) {
        if (!readBuffer.empty()) {
          out = readBuffer;
          readBuffer.clear();
          if (!out.empty() && out.back() == '\r') {
            out.pop_back();
          }
          return true;
        }
        setErr(err, "stockfish output ended (EOF)");
        return false;
      }
#ifdef _WIN32
      // Audit F1 (R3): condvar wait on the reader thread's buffer with a
      // REAL deadline (anonymous-pipe handles here are synchronous, so
      // overlapped ReadFile still blocked -- thread+cv is the mechanism
      // that actually enforces timeouts on Windows).
      if (readBuffer.size() > (1u << 20)) {
        setErr(err, "stockfish output line too long (no newline)");
        return false;
      }
      if (deadlineActive) {
        if (std::chrono::steady_clock::now() >= deadline) {
          setErr(err, "stockfish read timed out (deadline exceeded)");
          return false;
        }
        bufferCv.wait_until(bufLock, deadline);
      } else {
        bufferCv.wait(bufLock);
      }
      (void)buf;
#else
      if (childStdoutRead < 0) {
        setErr(err, "stockfish stdout fd is invalid");
        return false;
      }
      int pollResult = -1;
      bool timedOut = false;
      bool pollFailed = false;
      int pollErrno = 0;
      for (;;) {
        int timeoutMs = -1;
        if (deadlineActive) {
          const auto now = std::chrono::steady_clock::now();
          if (now >= deadline) {
            timedOut = true;
            break;
          }
          const auto remMs =
              std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now)
                  .count();
          const long long cap =
              static_cast<long long>(std::numeric_limits<int>::max());
          timeoutMs =
              remMs > cap ? std::numeric_limits<int>::max()
                          : static_cast<int>(remMs < 1 ? 1 : remMs);
        }
        pollfd pfd{};
        pfd.fd = childStdoutRead;
        pfd.events = POLLIN;
        pollResult = ::poll(&pfd, 1, timeoutMs);
        if (pollResult >= 0) {
          break;
        }
        if (errno != EINTR) {
          pollFailed = true;
          pollErrno = errno;
          break;
        }
      }
      if (timedOut) {
        setErr(err, "timed out waiting for stockfish output");
        return false;
      }
      if (pollFailed) {
        setErr(err, std::string("poll on stockfish stdout failed: ") +
                        std::strerror(pollErrno));
        return false;
      }
      if (pollResult == 0) {
        setErr(err, "timed out waiting for stockfish output");
        return false;
      }
      const ssize_t n = ::read(childStdoutRead, buf, sizeof(buf));
      if (n < 0) {
        if (errno == EINTR) {
          continue;
        }
        setErr(err, std::string("read from stockfish failed: ") +
                        std::strerror(errno));
        return false;
      }
      if (n == 0) {
        readEof = true;
      } else {
        readBuffer.append(buf, static_cast<std::size_t>(n));
      }
#endif
    }
  }

  bool isAlive() const {
#ifdef _WIN32
    if (!hasProcess || processInfo.hProcess == nullptr) {
      return false;
    }
    DWORD code = 0;
    if (GetExitCodeProcess(processInfo.hProcess, &code) == FALSE) {
      return false;
    }
    return code == STILL_ACTIVE;
#else
    if (pid <= 0) {
      return false;
    }
    if (::kill(pid, 0) == 0) {
      return true;
    }
    return errno == EPERM;
#endif
  }

  void closeHandles() {
#ifdef _WIN32
    if (childStdinWrite != nullptr) {
      CloseHandle(childStdinWrite);
      childStdinWrite = nullptr;
    }
    if (childStdoutRead != nullptr) {
      CloseHandle(childStdoutRead);
      childStdoutRead = nullptr;
    }
    if (hasProcess) {
      if (processInfo.hProcess != nullptr) {
        CloseHandle(processInfo.hProcess);
      }
      if (processInfo.hThread != nullptr) {
        CloseHandle(processInfo.hThread);
      }
      processInfo = PROCESS_INFORMATION{};
      hasProcess = false;
    }
#else
    if (childStdinWrite >= 0) {
      close(childStdinWrite);
      childStdinWrite = -1;
    }
    if (childStdoutRead >= 0) {
      close(childStdoutRead);
      childStdoutRead = -1;
    }
#endif
#ifdef _WIN32
    {
      std::lock_guard<std::mutex> lock(bufferMutex);
      readBuffer.clear();
      readEof = false;
    }
#else
    readBuffer.clear();
    readEof = false;
#endif
  }

  // graceful=true: send "quit" and give the engine a brief chance to exit
  // before terminating it. graceful=false: terminate immediately.
  // Thread-safe: serialized by terminateMutex; concurrent callers (owning
  // worker error path vs producer abort shutdown) cannot double-close
  // handles or race PROCESS_INFORMATION (audit H2 R2).
  void terminate(bool graceful) {
    std::lock_guard<std::mutex> lock(terminateMutex);
#ifdef _WIN32
    if (childStdoutRead != nullptr) {
      CancelIoEx(childStdoutRead, nullptr);  // wake any pending overlapped read
    }
    if (hasProcess && processInfo.hProcess != nullptr) {
      if (graceful) {
        if (isAlive()) {
          std::string ignored;
          writeAll("quit\n", &ignored);
          if (WaitForSingleObject(processInfo.hProcess, 2000) != WAIT_OBJECT_0) {
            TerminateProcess(processInfo.hProcess, 1);
          }
        }
      } else if (isAlive()) {
        TerminateProcess(processInfo.hProcess, 1);
      }
      WaitForSingleObject(processInfo.hProcess, 2000);
    }
    // Reader thread exits once the process dies (ReadFile fails/EOF);
    // join it BEFORE closing its handle (audit F1 R3).
    if (readerThread.joinable()) {
      readerThread.join();
    }
    closeHandles();
#else
    if (pid > 0) {
      bool reaped = false;
      if (graceful) {
        std::string ignored;
        writeAll("quit\n", &ignored);
        const auto begin = std::chrono::steady_clock::now();
        bool sentTerm = false;
        while (std::chrono::steady_clock::now() - begin <
               std::chrono::milliseconds(2000)) {
          const pid_t r = ::waitpid(pid, nullptr, WNOHANG);
          if (r == pid) {
            reaped = true;
            break;
          }
          if (r < 0) {
            if (errno == ECHILD) {
              reaped = true;
            }
            break;
          }
          const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
              std::chrono::steady_clock::now() - begin);
          if (!sentTerm && elapsed.count() >= 500) {
            ::kill(pid, SIGTERM);
            sentTerm = true;
          }
          std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        if (!reaped) {
          ::kill(pid, SIGKILL);
        }
      } else {
        ::kill(pid, SIGKILL);
      }
      if (!reaped) {
        pid_t r = 0;
        do {
          r = ::waitpid(pid, nullptr, 0);
        } while (r < 0 && errno == EINTR);
      }
      pid = -1;
    }
    closeHandles();
#endif
  }
};

StockfishClient::StockfishClient() : impl_(std::make_unique<Impl>()) {}

StockfishClient::~StockfishClient() { shutdown(); }

bool StockfishClient::start(const std::string& binaryPath, int threadsPerEngine,
                            int hashMb, std::string* err,
                            std::uint64_t affinityMask,
                            EnginePriority priority) {
  if (!impl_) {
    impl_ = std::make_unique<Impl>();
  }
  binaryPath_ = binaryPath;
  threadsPerEngine_ = threadsPerEngine;
  hashMb_ = hashMb;
  affinityMask_ = affinityMask;
  priority_ = priority;

  impl_->terminate(true);

  if (!impl_->spawn(binaryPath, err, affinityMask, priority)) {
    started_ = false;
    return false;
  }

  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(10);
  const int kMaxHandshakeLines = 10000;

  auto failStart = [&](const std::string& msg) {
    impl_->terminate(false);
    started_ = false;
    setErr(err, msg);
    return false;
  };

  auto waitForToken = [&](const char* token) {
    for (int i = 0; i < kMaxHandshakeLines; ++i) {
      std::string line;
      std::string readErr;
      if (!impl_->readLine(line, &readErr, true, deadline)) {
        setErr(err, std::string("waiting for '") + token + "': " + readErr);
        return false;
      }
      if (line == token) {
        return true;
      }
    }
    setErr(err, std::string("too many lines while waiting for '") + token + "'");
    return false;
  };

  std::string ioErr;
  if (!impl_->writeAll("uci\n", &ioErr)) {
    return failStart("sending 'uci': " + ioErr);
  }
  if (!waitForToken("uciok")) {
    impl_->terminate(false);
    started_ = false;
    return false;
  }
  if (!impl_->writeAll("setoption name Threads value " +
                           std::to_string(threadsPerEngine) + "\n",
                       &ioErr)) {
    return failStart("sending Threads option: " + ioErr);
  }
  if (!impl_->writeAll("setoption name Hash value " + std::to_string(hashMb) +
                           "\n",
                       &ioErr)) {
    return failStart("sending Hash option: " + ioErr);
  }
  if (!impl_->writeAll("isready\n", &ioErr)) {
    return failStart("sending 'isready': " + ioErr);
  }
  if (!waitForToken("readyok")) {
    impl_->terminate(false);
    started_ = false;
    return false;
  }
  started_ = true;
  return true;
}

void StockfishClient::shutdown() {
  // Audit H1/H2 (R2): effective even DURING start()/restart() handshake
  // (started_ is still false then, so an exchange-gated shutdown was a
  // no-op and a hung handshake blocked forever). Idempotency/thread-
  // safety lives in Impl::terminate (mutex-serialized, handle-safe).
  started_.store(false);
  if (impl_) {
    impl_->terminate(true);
  }
}

bool StockfishClient::restart(std::string* err) {
  if (binaryPath_.empty()) {
    setErr(err, "stockfish client not started (no binary path stored)");
    return false;
  }
  shutdown();
  return start(binaryPath_, threadsPerEngine_, hashMb_, err, affinityMask_,
               priority_);
}

bool StockfishClient::alive() const {
  return started_ && impl_ && impl_->isAlive();
}

bool StockfishClient::labelFenTimed(const std::string& fen, int depth,
                                    int movetimeMs, std::uint64_t nodesLimit,
                                    TimedResult& out, std::string* err) {
  if (!started_ || !impl_) {
    setErr(err, "stockfish client not started");
    return false;
  }
  if (!impl_->isAlive()) {
    started_ = false;
    setErr(err, "stockfish process is not alive");
    return false;
  }

  std::string ioErr;
  if (!impl_->writeAll("position fen " + fen + "\n", &ioErr)) {
    impl_->terminate(false);
    started_ = false;
    setErr(err, "sending 'position fen': " + ioErr);
    return false;
  }
  std::string goCmd = "go depth " + std::to_string(depth);
  if (movetimeMs > 0) {
    goCmd += " movetime " + std::to_string(movetimeMs);
  }
  if (nodesLimit > 0) {
    goCmd += " nodes " + std::to_string(nodesLimit);
  }
  goCmd += "\n";
  const auto goStart = std::chrono::steady_clock::now();
  if (!impl_->writeAll(goCmd, &ioErr)) {
    impl_->terminate(false);
    started_ = false;
    setErr(err, "sending 'go': " + ioErr);
    return false;
  }

  bool haveScore = false;
  int lastCp = 0;
  std::uint64_t lastNodes = 0;
  // Audit H1 (R2): per-position read watchdog. 120 s is far above any
  // legitimate depth-limited search here (bounded by the depth/nodes/
  // movetime limits the caller chose) and turns a frozen engine into a
  // clean label failure + restart instead of an infinite hang.
  const auto readDeadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(120);
  for (;;) {
    std::string line;
    std::string readErr;
    if (!impl_->readLine(line, &readErr, true, readDeadline)) {
      impl_->terminate(false);
      started_ = false;
      setErr(err, "stockfish died before bestmove: " + readErr);
      return false;
    }
    if (startsWith(line, "bestmove")) {
      break;
    }
    if (startsWith(line, "info ")) {
      const ScoreParse parsed = parseUciScore(line);
      if (parsed.ok) {
        haveScore = true;
        lastCp = parsed.cp;
      }
      const std::size_t nodesPos = line.find(" nodes ");
      if (nodesPos != std::string::npos) {
        long long nv = 0;
        if (parseSignedAt(line, nodesPos + 7, nv) && nv > 0) {
          lastNodes = static_cast<std::uint64_t>(nv);
        }
      }
    }
  }

  if (!haveScore) {
    setErr(err, "no score parsed from stockfish info lines");
    return false;
  }
  out.cp = lastCp;
  out.nodes = lastNodes;
  out.millis = std::chrono::duration<double, std::milli>(
                   std::chrono::steady_clock::now() - goStart)
                   .count();
  return true;
}

bool StockfishClient::labelFen(const std::string& fen, int depth,
                               int movetimeMs, std::uint64_t nodesLimit,
                               int& cpOut, std::string* err) {
  TimedResult timed;
  if (!labelFenTimed(fen, depth, movetimeMs, nodesLimit, timed, err)) {
    return false;
  }
  cpOut = timed.cp;
  return true;
}

}  // namespace nekofish
