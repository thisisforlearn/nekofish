// Copyright (C) 2026 Vaibhav - nekofish. GPL-3.0-only. See LICENSE.
//
// NNUE tests: synthetic NKNN1 net generation (per docs/SPEC.md),
// loader integrity checks, feature building, from-scratch vs
// maintained-state evaluation, incremental accumulator exactness
// over every legal move, and mate-in-1 search (net + material).

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "nekofish/board.hpp"
#include "nekofish/eval.hpp"
#include "nekofish/nnue.hpp"
#include "nekofish/search.hpp"

namespace {

int g_failures = 0;

}  // namespace

#define CHECK(cond)                                                          \
  do {                                                                       \
    if (!(cond)) {                                                           \
      ++g_failures;                                                          \
      std::cerr << "CHECK failed: " #cond " at " __FILE__ << ':' << __LINE__  \
                << '\n';                                                     \
    }                                                                        \
  } while (0)

namespace {

// splitmix32: deterministic PRNG for synthetic net values.
std::uint32_t splitmix32(std::uint32_t& state) {
  std::uint32_t z = (state += 0x9e3779b9u);
  z = (z ^ (z >> 16)) * 0x85ebca6bu;
  z = (z ^ (z >> 13)) * 0xc2b2ae35u;
  return z ^ (z >> 16);
}

// Value in the inclusive range [lo, hi], derived from the RNG stream.
int randInRange(std::uint32_t& state, int lo, int hi) {
  const std::uint32_t span = static_cast<std::uint32_t>(hi - lo + 1);
  return lo + static_cast<int>(splitmix32(state) % span);
}

std::uint64_t fnv1a64Update(std::uint64_t hash, const void* data,
                            std::size_t size) {
  const unsigned char* p = static_cast<const unsigned char*>(data);
  for (std::size_t i = 0; i < size; ++i) {
    hash ^= static_cast<std::uint64_t>(p[i]);
    hash *= 1099511628211ULL;
  }
  return hash;
}

// Writes a synthetic NKNN1 net file exactly per docs/SPEC.md:
//   char magic[8] = "NKNN0001"
//   u32 version=1, u32 ftInput=24576, u32 l1=1024
//   i32 qa=256, i32 qb=128, i32 outScale=600
//   i16 ft[24576*1024]   in [-64, 64]
//   i32 ftBias[1024]     in [-256, 256]
//   i16 headW[1024]      in [-64, 64]
//   i32 headBias = 0
//   u64 FNV-1a64 over all preceding bytes
// Written via ofstream binary; scalars are memcpy'd into byte buffers
// (host is little-endian x86, matching the file format).
bool writeSyntheticNet(const std::string& path) {
  constexpr std::size_t kFtCount =
      static_cast<std::size_t>(nekofish::kFtInput) *
      static_cast<std::size_t>(nekofish::kL1);

  // Header: 8 (magic) + 3*u32 + 3*i32 = 32 bytes.
  unsigned char header[32]{};
  const char magic[8] = {'N', 'K', 'N', 'N', '0', '0', '0', '1'};
  std::memcpy(header, magic, 8);
  const std::uint32_t version = 1;
  const std::uint32_t ftInput =
      static_cast<std::uint32_t>(nekofish::kFtInput);
  const std::uint32_t l1 = static_cast<std::uint32_t>(nekofish::kL1);
  const std::int32_t qa = nekofish::kQA;
  const std::int32_t qb = nekofish::kQB;
  const std::int32_t outScale = nekofish::kOutScale;
  std::memcpy(header + 8, &version, sizeof(version));
  std::memcpy(header + 12, &ftInput, sizeof(ftInput));
  std::memcpy(header + 16, &l1, sizeof(l1));
  std::memcpy(header + 20, &qa, sizeof(qa));
  std::memcpy(header + 24, &qb, sizeof(qb));
  std::memcpy(header + 28, &outScale, sizeof(outScale));

  std::uint32_t rng = 0x2545F491u;
  std::vector<std::int16_t> ft(kFtCount);
  for (std::size_t i = 0; i < kFtCount; ++i) {
    ft[i] = static_cast<std::int16_t>(randInRange(rng, -64, 64));
  }
  std::vector<std::int32_t> ftBias(
      static_cast<std::size_t>(nekofish::kL1));
  for (std::size_t i = 0; i < ftBias.size(); ++i) {
    ftBias[i] = static_cast<std::int32_t>(randInRange(rng, -256, 256));
  }
  std::vector<std::int16_t> headW(
      static_cast<std::size_t>(nekofish::kL1));
  for (std::size_t i = 0; i < headW.size(); ++i) {
    headW[i] = static_cast<std::int16_t>(randInRange(rng, -64, 64));
  }
  const std::int32_t headBias = 0;
  unsigned char headBiasBytes[sizeof(headBias)];
  std::memcpy(headBiasBytes, &headBias, sizeof(headBias));

  // FNV-1a64 footer over all preceding bytes, in file order.
  std::uint64_t hash = 14695981039346656037ULL;
  hash = fnv1a64Update(hash, header, sizeof(header));
  hash = fnv1a64Update(hash, ft.data(), ft.size() * sizeof(std::int16_t));
  hash = fnv1a64Update(hash, ftBias.data(),
                       ftBias.size() * sizeof(std::int32_t));
  hash = fnv1a64Update(hash, headW.data(),
                       headW.size() * sizeof(std::int16_t));
  hash = fnv1a64Update(hash, headBiasBytes, sizeof(headBiasBytes));
  unsigned char footer[sizeof(hash)];
  std::memcpy(footer, &hash, sizeof(hash));

  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  if (!out) return false;
  out.write(reinterpret_cast<const char*>(header),
            static_cast<std::streamsize>(sizeof(header)));
  out.write(reinterpret_cast<const char*>(ft.data()),
            static_cast<std::streamsize>(ft.size() * sizeof(std::int16_t)));
  out.write(reinterpret_cast<const char*>(ftBias.data()),
            static_cast<std::streamsize>(ftBias.size() *
                                         sizeof(std::int32_t)));
  out.write(reinterpret_cast<const char*>(headW.data()),
            static_cast<std::streamsize>(headW.size() *
                                         sizeof(std::int16_t)));
  out.write(reinterpret_cast<const char*>(headBiasBytes),
            static_cast<std::streamsize>(sizeof(headBiasBytes)));
  out.write(reinterpret_cast<const char*>(footer),
            static_cast<std::streamsize>(sizeof(footer)));
  out.flush();
  return static_cast<bool>(out);
}

bool readAllBytes(const std::string& path,
                  std::vector<unsigned char>& out) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in) return false;
  const std::streampos end = in.tellg();
  if (end <= 0) return false;
  const std::size_t size = static_cast<std::size_t>(end);
  out.resize(size);
  in.seekg(0, std::ios::beg);
  in.read(reinterpret_cast<char*>(out.data()),
          static_cast<std::streamsize>(size));
  return static_cast<bool>(in);
}

bool writeAllBytes(const std::string& path,
                   const std::vector<unsigned char>& bytes,
                   std::size_t count) {
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  if (!out) return false;
  out.write(reinterpret_cast<const char*>(bytes.data()),
            static_cast<std::streamsize>(count));
  out.flush();
  return static_cast<bool>(out);
}

int countPieces(const nekofish::Board& b) {
  int n = 0;
  for (int sq = 0; sq < 64; ++sq) {
    if (b.pieceAt(sq) >= 0) ++n;
  }
  return n;
}

// State has no operator== in nnue.hpp; compare both accumulators.
bool statesEqual(const nekofish::NeuralNet::State& a,
                 const nekofish::NeuralNet::State& b) {
  return a.accW == b.accW && a.accB == b.accB;
}

bool allFeaturesInRange(const int* feats, int count) {
  for (int i = 0; i < count; ++i) {
    if (feats[i] < 0 || feats[i] >= nekofish::kFtInput) return false;
  }
  return true;
}

const char* kStartposFen =
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
const char* kKiwipeteFen =
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1";
const char* kMateFen = "6k1/5ppp/8/8/8/8/8/R3K3 w - - 0 1";  // legal: Ra8# mate in 1
// (The older Qf7-vs-Kg8 sketch was itself illegal -- black already in
// check with White to move -- and setFen now rightly rejects those.)

void checkEvaluateEquality(const nekofish::NeuralNet& net,
                           const nekofish::Board& b) {
  const nekofish::NeuralNet::State st = net.refresh(b);
  CHECK(net.evaluate(b) == net.evaluateFromState(b, st));
}

// For every legal move: advanceState(before -> after) must reproduce
// refresh(after) exactly (both accumulators), and retreatState must
// restore the original state exactly. `b` is taken by value and
// mutated/restored locally; each move is undone before the next.
void checkIncremental(const nekofish::NeuralNet& net,
                      nekofish::Board b, const char* label) {
  std::vector<nekofish::Move> moves;
  b.generateLegalMoves(moves);
  CHECK(!moves.empty());
  for (const nekofish::Move& m : moves) {
    const nekofish::Board before = b;
    const nekofish::NeuralNet::State st = net.refresh(before);
    nekofish::Undo u;
    b.makeMove(m, u);
    nekofish::NeuralNet::State st2 = st;
    net.advanceState(before, b, st2);
    const nekofish::NeuralNet::State expected = net.refresh(b);
    const bool advanced =
        st2.accW == expected.accW && st2.accB == expected.accB;
    if (!advanced) {
      std::cerr << "advanceState mismatch in " << label << " after move "
                << nekofish::moveToUci(m) << '\n';
    }
    CHECK(advanced);
    net.retreatState(before, b, st2);
    const bool retreated = statesEqual(st2, st);
    if (!retreated) {
      std::cerr << "retreatState mismatch in " << label << " after move "
                << nekofish::moveToUci(m) << '\n';
    }
    CHECK(retreated);
    b.undoMove(m, u);
  }
}

}  // namespace

int main(int argc, char* argv[]) {
  using namespace nekofish;

  const std::string synthPath =
      (argc > 1) ? argv[1] : "test_synth.nnue";
  const std::string corruptFtPath = synthPath + ".corrupt_ft.nnue";
  const std::string corruptFooterPath =
      synthPath + ".corrupt_footer.nnue";
  const std::string truncatedPath = synthPath + ".truncated.nnue";
  const auto cleanup = [&]() {
    std::remove(synthPath.c_str());
    std::remove(corruptFtPath.c_str());
    std::remove(corruptFooterPath.c_str());
    std::remove(truncatedPath.c_str());
  };

  // Synthetic net file.
  const bool wroteSynth = writeSyntheticNet(synthPath);
  CHECK(wroteSynth);
  if (!wroteSynth) {
    cleanup();
    return 1;
  }

  // 1. load() succeeds on the synthetic file; ready().
  NeuralNet net;
  std::string err;
  const bool loaded = net.load(synthPath, err);
  CHECK(loaded);
  CHECK(net.ready());
  if (!loaded) {
    std::cerr << "load failed: " << err << '\n';
    cleanup();
    return 1;
  }

  // 2. Corruption: one flipped byte in the ft region, and (separately)
  //    one flipped byte in the FNV footer. Both must fail to load.
  std::vector<unsigned char> bytes;
  const bool readOk = readAllBytes(synthPath, bytes);
  CHECK(readOk);
  if (!readOk) {
    cleanup();
    return 1;
  }
  {
    std::vector<unsigned char> corrupted = bytes;
    // ft region starts right after the 32-byte header.
    const std::size_t ftOffset = 32 + 12345;
    CHECK(ftOffset < corrupted.size());
    corrupted[ftOffset] = static_cast<unsigned char>(corrupted[ftOffset] ^ 0xFF);
    CHECK(writeAllBytes(corruptFtPath, corrupted, corrupted.size()));
    NeuralNet corruptNet;
    std::string corruptErr;
    CHECK(!corruptNet.load(corruptFtPath, corruptErr));
  }
  {
    std::vector<unsigned char> corrupted = bytes;
    CHECK(!corrupted.empty());
    const std::size_t footerOffset = corrupted.size() - 1;
    corrupted[footerOffset] =
        static_cast<unsigned char>(corrupted[footerOffset] ^ 0xFF);
    CHECK(writeAllBytes(corruptFooterPath, corrupted, corrupted.size()));
    NeuralNet corruptNet;
    std::string corruptErr;
    CHECK(!corruptNet.load(corruptFooterPath, corruptErr));
  }

  // 3. Truncated file (half size) must fail to load.
  {
    const std::size_t half = bytes.size() / 2;
    CHECK(writeAllBytes(truncatedPath, bytes, half));
    NeuralNet truncatedNet;
    std::string truncatedErr;
    CHECK(!truncatedNet.load(truncatedPath, truncatedErr));
  }

  // 3b. Audit Round-1 loader holes: (a) absurd ftBias must be rejected
  //     even with a VALID FNV footer (signed-overflow UB guard);
  //     (b) a corrupted header field with a recomputed valid FNV must
  //     still be rejected by the header-field validation.
  {
    auto patchFooter = [](std::vector<unsigned char>& b) {
      std::uint64_t h = 14695981039346656037ULL;
      h = fnv1a64Update(h, b.data(), b.size() - sizeof(h));
      std::memcpy(b.data() + b.size() - sizeof(h), &h, sizeof(h));
    };
    const std::string biasPath = "test_biasoverflow.nnue";
    std::vector<unsigned char> badBias = bytes;
    const std::size_t ftBiasOff =
        32 + static_cast<std::size_t>(nekofish::kFtInput) *
                 static_cast<std::size_t>(nekofish::kL1) * sizeof(std::int16_t);
    const std::int32_t huge = INT32_MAX;
    std::memcpy(badBias.data() + ftBiasOff, &huge, sizeof(huge));
    patchFooter(badBias);
    CHECK(writeAllBytes(biasPath, badBias, badBias.size()));
    NeuralNet biasNet;
    std::string biasErr;
    CHECK(!biasNet.load(biasPath, biasErr));
    CHECK(!biasNet.ready());
    std::remove(biasPath.c_str());

    const std::string hdrPath = "test_badhdr.nnue";
    std::vector<unsigned char> badHdr = bytes;
    const std::int32_t badQa = 999;
    std::memcpy(badHdr.data() + 20, &badQa, sizeof(badQa));  // qa field
    patchFooter(badHdr);
    CHECK(writeAllBytes(hdrPath, badHdr, badHdr.size()));
    NeuralNet hdrNet;
    std::string hdrErr;
    CHECK(!hdrNet.load(hdrPath, hdrErr));
    std::remove(hdrPath.c_str());
  }

  // Positions used below.
  Board startpos;
  CHECK(startpos.setFen(kStartposFen));
  Board kiwipete;
  CHECK(kiwipete.setFen(kKiwipeteFen));
  Board mate;
  CHECK(mate.setFen(kMateFen));

  // 4. buildFeatures: counts and index range.
  {
    std::array<int, 64> feats{};
    const int nWhite =
        buildFeatures(WHITE, startpos, feats.data(), 64);
    CHECK(nWhite == 32);
    CHECK(allFeaturesInRange(feats.data(), nWhite));
    const int nBlack =
        buildFeatures(BLACK, startpos, feats.data(), 64);
    CHECK(nBlack == 32);
    CHECK(allFeaturesInRange(feats.data(), nBlack));

    const int pieces = countPieces(kiwipete);
    const int kWhite =
        buildFeatures(WHITE, kiwipete, feats.data(), 64);
    CHECK(kWhite == pieces);
    CHECK(allFeaturesInRange(feats.data(), kWhite));
    const int kBlack =
        buildFeatures(BLACK, kiwipete, feats.data(), 64);
    CHECK(kBlack == pieces);
    CHECK(allFeaturesInRange(feats.data(), kBlack));
  }

  // 5. evaluate(board) == evaluateFromState(board, refresh(board)).
  checkEvaluateEquality(net, startpos);
  checkEvaluateEquality(net, kiwipete);
  checkEvaluateEquality(net, mate);

  // 6. Incremental exactness over every legal move.
  checkIncremental(net, startpos, "startpos");
  checkIncremental(net, kiwipete, "kiwipete");

  // 7. Mate-in-1 search with the net; board restored after go().
  {
    Board b;
    CHECK(b.setFen(kMateFen));
    const std::string fenBefore = b.fen();
    Searcher searcher(&net);
    SearchLimits lim;
    lim.depth = 3;
    const SearchInfo info = searcher.go(b, lim);
    CHECK(moveToUci(info.best) == "a1a8");
    // search.hpp carries no named mate constant; per SPEC scores are
    // clamped to [-31000, 31000], so assert mate is encoded > 29000.
    CHECK(info.scoreCp > 29000);
    CHECK(b.fen() == fenBefore);
  }

  // 8. Mate-in-1 search with material fallback; board restored.
  {
    Board b;
    CHECK(b.setFen(kMateFen));
    const std::string fenBefore = b.fen();
    Searcher searcher(nullptr);
    SearchLimits lim;
    lim.depth = 3;
    const SearchInfo info = searcher.go(b, lim);
    CHECK(moveToUci(info.best) == "a1a8");
    CHECK(b.fen() == fenBefore);
  }

  cleanup();

  if (g_failures != 0) {
    std::cerr << g_failures << " CHECK(s) failed\n";
    return 1;
  }
  std::cout << "All NNUE tests passed\n";
  return 0;
}
