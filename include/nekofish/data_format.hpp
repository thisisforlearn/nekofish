// Copyright (C) 2026 Vaibhav - nekofish. GPL-3.0-only. See LICENSE.
// NKBIN001 layout. See docs/SPEC.md. Keep in sync with trainer/data.py.
#pragma once
#include <cstdint>
#include <cstring>

namespace nekofish::datafmt {
inline constexpr char kFileMagic[9] = "NKBIN001";
inline constexpr std::uint32_t kRecordSize = 72;
inline constexpr std::uint32_t kHeaderSize = 64;
inline constexpr std::uint64_t kMaxWorkBytes = 13000000000ULL;  // <13 GB decimal

#pragma pack(push, 1)
struct Record {
  std::uint8_t pieceSq[32];
  std::uint8_t pieceCode[32];
  std::uint8_t stm;        // 0 white, 1 black
  std::int8_t resultSTM;   // -1,0,1
  std::int16_t scoreCpSTM; // clamp +-30000
  std::uint8_t ply;
  std::uint8_t pad[3];
};
#pragma pack(pop)
static_assert(sizeof(Record) == kRecordSize, "Record must be 72 bytes");
}  // namespace nekofish::datafmt
