// Copyright (C) 2026 Vaibhav - nekofish. GPL-3.0-only. See LICENSE.
#include "nekofish/nnue.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace nekofish {
namespace {

// NKNN1 layout offsets (little-endian; see docs/SPEC.md).
constexpr std::size_t kMagicSize = 8;
constexpr std::size_t kHeaderBytes = 8 + 24;  // magic + version/ftInput/l1/qa/qb/outScale
constexpr std::size_t kFtBytes =
    static_cast<std::size_t>(kFtInput) * static_cast<std::size_t>(kL1) * 2;
constexpr std::size_t kFtBiasBytes = static_cast<std::size_t>(kL1) * 4;
constexpr std::size_t kHeadWBytes = static_cast<std::size_t>(kL1) * 2;
constexpr std::size_t kFtOffset = kHeaderBytes;
constexpr std::size_t kFtBiasOffset = kFtOffset + kFtBytes;
constexpr std::size_t kHeadWOffset = kFtBiasOffset + kFtBiasBytes;
constexpr std::size_t kHeadBiasOffset = kHeadWOffset + kHeadWBytes;
constexpr std::size_t kFooterOffset = kHeadBiasOffset + 4;
constexpr std::size_t kExpectedFileSize = kFooterOffset + 8;

// Little-endian host assumed (x86), but every scalar is read with memcpy
// from the byte buffer so alignment / strict-aliasing are never an issue.
std::uint32_t readU32(const unsigned char* p) {
  std::uint32_t v = 0;
  std::memcpy(&v, p, sizeof(v));
  return v;
}
std::int32_t readI32(const unsigned char* p) {
  std::int32_t v = 0;
  std::memcpy(&v, p, sizeof(v));
  return v;
}
std::uint64_t readU64(const unsigned char* p) {
  std::uint64_t v = 0;
  std::memcpy(&v, p, sizeof(v));
  return v;
}

// Saturating int32 add/sub for the scalar paths: with the load-time
// ftBias bound (|bias| <= 2^26) and int16 FT rows, accumulators are
// provably within ~2^27 in magnitude, so saturation never triggers on
// validated nets -- it exists to make UB structurally impossible.
inline std::int32_t satAdd32(std::int32_t a, std::int32_t b) {
  const std::int64_t s = static_cast<std::int64_t>(a) + b;
  if (s > INT32_MAX) return INT32_MAX;
  if (s < INT32_MIN) return INT32_MIN;
  return static_cast<std::int32_t>(s);
}

std::uint64_t fnv1a64(const unsigned char* data, std::size_t size) {
  std::uint64_t hash = 14695981039346656037ULL;
  for (std::size_t i = 0; i < size; ++i) {
    hash ^= static_cast<std::uint64_t>(data[i]);
    hash *= 1099511628211ULL;
  }
  return hash;
}

}  // namespace

int orientSquare(Color perspective, int square) {
  return perspective == WHITE ? square : (square ^ 56);
}

int kingBucket(Color perspective, int kingSqAbsolute) {
  if (kingSqAbsolute < 0 || kingSqAbsolute > 63) return 0;  // audit L2 guard
  int orientedKing = orientSquare(perspective, kingSqAbsolute);
  if (fileOf(orientedKing) >= 4) orientedKing ^= 7;
  return rankOf(orientedKing) * 4 + fileOf(orientedKing);  // 0..31
}

int nnueFeature(Color perspective, int kingSqAbsolute, int square, int relCode) {
  if (kingSqAbsolute < 0 || kingSqAbsolute > 63 || square < 0 || square > 63 ||
      relCode < 0 || relCode > 11) {
    return -1;  // audit L2: invalid inputs are -1, never a garbage index
  }
  // relCode is the caller's job: (pieceColour == perspective ? 0 : 6) + type,
  // with type P=0 N=1 B=2 R=3 Q=4 K=5, i.e. relCode in 0..11.
  int orientedKing = orientSquare(perspective, kingSqAbsolute);
  const bool mirrorFile = fileOf(orientedKing) >= 4;
  if (mirrorFile) orientedKing ^= 7;
  const int bucket = rankOf(orientedKing) * 4 + fileOf(orientedKing);
  int orientedSq = orientSquare(perspective, square);
  if (mirrorFile) orientedSq ^= 7;
  return bucket * 768 + relCode * 64 + orientedSq;
}

int buildFeatures(Color perspective, const Board& b, int* out, int maxOut) {
  if (out == nullptr || maxOut <= 0) return 0;
  const int kingSq = b.kingSquare(perspective);
  if (kingSq < 0 || kingSq > 63) return 0;  // audit L2: kingless board
  int count = 0;
  for (int sq = 0; sq < 64; ++sq) {
    const int code = b.pieceAt(sq);
    if (code < 0) continue;
    const int relCode = (colorOfCode(code) == perspective ? 0 : 6) + typeOfCode(code);
    if (count < maxOut) {
      out[count] = nnueFeature(perspective, kingSq, sq, relCode);
      ++count;
    }
    // Past maxOut pieces are dropped; return value stays clamped to maxOut.
  }
  return count;
}

bool NeuralNet::load(const std::string& path, std::string& err) {
  auto fail = [this, &err](const std::string& msg) {
    ready_ = false;
    err = msg;
    ft_.clear();
    ftBias_.clear();
    headW_.clear();
    headBias_ = 0;
    return false;
  };

  std::ifstream in(path, std::ios::binary);
  if (!in) return fail("nnue: cannot open net file '" + path + "'");

  in.seekg(0, std::ios::end);
  const std::streamoff endOff = static_cast<std::streamoff>(in.tellg());
  if (endOff < 0) return fail("nnue: cannot determine size of net file '" + path + "'");
  const std::uint64_t fileSize = static_cast<std::uint64_t>(endOff);
  if (fileSize != static_cast<std::uint64_t>(kExpectedFileSize)) {
    return fail("nnue: net file '" + path + "' has size " + std::to_string(fileSize) +
                ", expected " + std::to_string(static_cast<std::uint64_t>(kExpectedFileSize)));
  }

  std::vector<unsigned char> bytes(static_cast<std::size_t>(fileSize));
  in.seekg(0, std::ios::beg);
  const std::streamsize expectedRead = static_cast<std::streamsize>(fileSize);
  in.read(reinterpret_cast<char*>(bytes.data()), expectedRead);
  if (in.gcount() != expectedRead) {
    return fail("nnue: short read on net file '" + path + "'");
  }

  if (std::memcmp(bytes.data(), "NKNN0001", kMagicSize) != 0) {
    return fail("nnue: bad magic in net file '" + path + "' (expected NKNN0001)");
  }
  const unsigned char* hdr = bytes.data() + kMagicSize;
  const std::uint32_t version = readU32(hdr + 0);
  const std::uint32_t ftInput = readU32(hdr + 4);
  const std::uint32_t l1 = readU32(hdr + 8);
  const std::int32_t qa = readI32(hdr + 12);
  const std::int32_t qb = readI32(hdr + 16);
  const std::int32_t outScale = readI32(hdr + 20);
  if (version != 1u) {
    return fail("nnue: unsupported net version " + std::to_string(version) + " in '" + path + "'");
  }
  if (ftInput != static_cast<std::uint32_t>(kFtInput)) {
    return fail("nnue: net ftInput " + std::to_string(ftInput) + ", expected " +
                std::to_string(kFtInput));
  }
  if (l1 != static_cast<std::uint32_t>(kL1)) {
    return fail("nnue: net l1 " + std::to_string(l1) + ", expected " + std::to_string(kL1));
  }
  if (qa != kQA) {
    return fail("nnue: net qa " + std::to_string(qa) + ", expected " + std::to_string(kQA));
  }
  if (qb != kQB) {
    return fail("nnue: net qb " + std::to_string(qb) + ", expected " + std::to_string(kQB));
  }
  if (outScale != kOutScale) {
    return fail("nnue: net outScale " + std::to_string(outScale) + ", expected " +
                std::to_string(kOutScale));
  }

  const std::uint64_t storedHash = readU64(bytes.data() + kFooterOffset);
  const std::uint64_t computedHash = fnv1a64(bytes.data(), kFooterOffset);
  if (storedHash != computedHash) {
    return fail("nnue: FNV-1a64 footer mismatch in net file '" + path + "'");
  }

  std::vector<std::int16_t> ft(static_cast<std::size_t>(kFtInput) * static_cast<std::size_t>(kL1));
  std::memcpy(ft.data(), bytes.data() + kFtOffset, kFtBytes);
  std::vector<std::int32_t> ftBias(static_cast<std::size_t>(kL1));
  std::memcpy(ftBias.data(), bytes.data() + kFtBiasOffset, kFtBiasBytes);
  std::vector<std::int16_t> headW(static_cast<std::size_t>(kL1));
  std::memcpy(headW.data(), bytes.data() + kHeadWOffset, kHeadWBytes);
  const std::int32_t headBias = readI32(bytes.data() + kHeadBiasOffset);

  // Audit H1: reject absurd ftBias values. With |bias| <= 2^26 and int16
  // FT rows over <=64 features, |acc| <= 2^26 + 64*32768 << INT32_MAX,
  // so accumulator overflow (signed-overflow UB) is unreachable for any
  // net this loader accepts. (headBias needs no bound: eval sums in i64.)
  for (std::int32_t b : ftBias) {
    if (b > (1 << 26) || b < -(1 << 26)) {
      return fail("nnue: ftBias value out of safe range in net file '" + path + "'");
    }
  }

  ft_ = std::move(ft);
  ftBias_ = std::move(ftBias);
  headW_ = std::move(headW);
  headBias_ = headBias;
  ready_ = true;
  err.clear();
  return true;
}

void NeuralNet::addFeature(std::int32_t* acc, int featureIdx) const {
  if (acc == nullptr || featureIdx < 0 || featureIdx >= kFtInput) return;
  const std::size_t base = static_cast<std::size_t>(featureIdx) * static_cast<std::size_t>(kL1);
  if (ft_.size() < base + static_cast<std::size_t>(kL1)) return;
  const std::int16_t* row = ft_.data() + base;
#if defined(__AVX2__)
  // Plain epi32 adds: overflow-safe by the load-time bias bound (above).
  for (int i = 0; i < kL1; i += 8) {
    const __m256i widened =
        _mm256_cvtepi16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(row + i)));
    const __m256i cur = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc + i));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(acc + i), _mm256_add_epi32(cur, widened));
  }
#else
  for (int i = 0; i < kL1; ++i) {
    acc[i] = satAdd32(acc[i], static_cast<std::int32_t>(row[i]));
  }
#endif
}

void NeuralNet::removeFeature(std::int32_t* acc, int featureIdx) const {
  if (acc == nullptr || featureIdx < 0 || featureIdx >= kFtInput) return;
  const std::size_t base = static_cast<std::size_t>(featureIdx) * static_cast<std::size_t>(kL1);
  if (ft_.size() < base + static_cast<std::size_t>(kL1)) return;
  const std::int16_t* row = ft_.data() + base;
#if defined(__AVX2__)
  for (int i = 0; i < kL1; i += 8) {
    const __m256i widened =
        _mm256_cvtepi16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(row + i)));
    const __m256i cur = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc + i));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(acc + i), _mm256_sub_epi32(cur, widened));
  }
#else
  for (int i = 0; i < kL1; ++i) {
    acc[i] = satAdd32(acc[i], -static_cast<std::int32_t>(row[i]));
  }
#endif
}

NeuralNet::State NeuralNet::refresh(const Board& b) const {
  State state{};
  if (ftBias_.size() == static_cast<std::size_t>(kL1)) {
    std::copy(ftBias_.begin(), ftBias_.end(), state.accW.begin());
    std::copy(ftBias_.begin(), ftBias_.end(), state.accB.begin());
  }
  if (!ready_ || ft_.size() != static_cast<std::size_t>(kFtInput) * static_cast<std::size_t>(kL1)) {
    return state;
  }
  std::int32_t* accs[2] = {state.accW.data(), state.accB.data()};
  const Color perspectives[2] = {WHITE, BLACK};
  int features[64]{};
  for (int p = 0; p < 2; ++p) {
    const int n = buildFeatures(perspectives[p], b, features, 64);
    for (int i = 0; i < n; ++i) {
      addFeature(accs[p], features[i]);
    }
  }
  return state;
}

int NeuralNet::evalFromAcc(const std::int32_t* acc) const {
  if (acc == nullptr || headW_.size() != static_cast<std::size_t>(kL1)) return 0;
  std::int64_t sum = 0;
#if defined(__AVX2__)
  {
    // Blocked epi32 accumulation: 128 terms/lane-block max
    // 128 * QA(256) * 32767 ~= 1.07e9 < INT32_MAX, then widen to i64.
    const __m256i qa = _mm256_set1_epi32(kQA);
    const __m256i zero = _mm256_setzero_si256();
    for (int base = 0; base < kL1; base += 128) {
      __m256i acc32 = _mm256_setzero_si256();
      for (int i = base; i < base + 128; i += 8) {
        __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc + i));
        a = _mm256_max_epi32(a, zero);
        a = _mm256_min_epi32(a, qa);
        const __m256i w = _mm256_cvtepi16_epi32(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(headW_.data() + i)));
        acc32 = _mm256_add_epi32(acc32, _mm256_mullo_epi32(a, w));
      }
      alignas(32) std::int32_t lanes[8];
      _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), acc32);
      for (int lane = 0; lane < 8; ++lane) sum += static_cast<std::int64_t>(lanes[lane]);
    }
  }
#else
  for (int i = 0; i < kL1; ++i) {
    const std::int32_t a = acc[i];
    const std::int64_t act = a < 0 ? 0 : (a > kQA ? kQA : a);
    sum += act * static_cast<std::int64_t>(headW_[static_cast<std::size_t>(i)]);
  }
#endif
  // headBias_ is already scaled by QA*QB (see docs/SPEC.md).
  const std::int64_t outInt = static_cast<std::int64_t>(headBias_) + sum;
  const double v = static_cast<double>(outInt) / static_cast<double>(kQA * kQB) *
                   static_cast<double>(kOutScale);
  const long rounded = std::lround(v);
  if (rounded > 31000L) return 31000;
  if (rounded < -31000L) return -31000;
  return static_cast<int>(rounded);
}

int NeuralNet::evaluate(const Board& b) const {
  const State state = refresh(b);
  return evaluateFromState(b, state);
}

int NeuralNet::evaluateFromState(const Board& b, const State& s) const {
  const std::int32_t* acc = (b.sideToMove() == WHITE) ? s.accW.data() : s.accB.data();
  return evalFromAcc(acc);
}

void NeuralNet::advanceState(const Board& before, const Board& after, State& s) const {
  // Feature lists contain no duplicates (orientation is a bijection), so
  // sorting both lists and merge-diffing is exact and O(n log n) instead
  // of the old O(n*m) membership scans (audit M3; king moves change
  // every feature, which was the worst case). Integer addition/
  // subtraction is commutative, hence applying the diff to the `before`
  // state yields exactly refresh(after).
  auto applyPerspective = [this, &before, &after](Color perspective, std::int32_t* acc) {
    int beforeFeatures[64]{};
    int afterFeatures[64]{};
    const int nBefore = buildFeatures(perspective, before, beforeFeatures, 64);
    const int nAfter = buildFeatures(perspective, after, afterFeatures, 64);
    std::sort(beforeFeatures, beforeFeatures + nBefore);
    std::sort(afterFeatures, afterFeatures + nAfter);
    int i = 0, j = 0;
    while (i < nBefore && j < nAfter) {
      if (beforeFeatures[i] == afterFeatures[j]) {
        ++i;
        ++j;
      } else if (beforeFeatures[i] < afterFeatures[j]) {
        removeFeature(acc, beforeFeatures[i++]);
      } else {
        addFeature(acc, afterFeatures[j++]);
      }
    }
    while (i < nBefore) removeFeature(acc, beforeFeatures[i++]);
    while (j < nAfter) addFeature(acc, afterFeatures[j++]);
  };

  applyPerspective(WHITE, s.accW.data());
  applyPerspective(BLACK, s.accB.data());
}

void NeuralNet::retreatState(const Board& before, const Board& after, State& s) const {
  // Exact inverse of advanceState: s currently holds `after`, restore `before`.
  advanceState(after, before, s);
}

}  // namespace nekofish
