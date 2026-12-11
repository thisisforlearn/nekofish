# Copyright (C) 2026 Vaibhav - nekofish. GPL-3.0-only. See LICENSE.
"""Streaming NKBIN001 training-data reader/writer and disk-budget guard.

Layout is defined in docs/SPEC.md and include/nekofish/data_format.hpp;
keep this file in sync with both. Library functions never print progress.
"""

from __future__ import annotations

import inspect
import math
import os
import random
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, List, Tuple, Union

__all__ = [
    "RECORD_SIZE",
    "HEADER_SIZE",
    "MAX_WORK_BYTES",
    "MAGIC",
    "RECORD_STRUCT",
    "Record",
    "target_value",
    "write_records",
    "read_records",
    "iter_batches",
    "disk_usage_bytes",
    "assert_within_budget",
    "ensure_budget_for_new_file",
]

RECORD_SIZE = 72
HEADER_SIZE = 64
MAX_WORK_BYTES = 13_000_000_000
MAGIC = b"NKBIN001"

# C++ packed Record: pieceSq[32], pieceCode[32], stm u8, resultSTM i8,
# scoreCpSTM i16, ply u8, pad[3]. '<' means no alignment padding.
RECORD_STRUCT = struct.Struct("<32B32B B b h B 3x")
assert RECORD_STRUCT.size == RECORD_SIZE, (
    f"RECORD_STRUCT size {RECORD_STRUCT.size} != {RECORD_SIZE}"
)

# File header: magic[8], u32 recordSize, u32 reserved, u64 recordCount,
# then zero padding to HEADER_SIZE bytes.
_HEADER_STRUCT = struct.Struct("<8sIIQ")
_HEADER_COUNT_OFFSET = 16  # 8 (magic) + 4 (recordSize) + 4 (reserved)
assert _HEADER_STRUCT.size == 24 and _HEADER_COUNT_OFFSET + 8 == _HEADER_STRUCT.size

_READ_CHUNK_RECORDS = 8192
_PATHLIKE = Union[str, os.PathLike]


@dataclass
class Record:
    """One NKBIN001 training position.

    pieces: list of (square 0..63 a1=0, absolute piece code colour*6+type).
    Padding squares (0xFF) are never represented here.
    stm_white: True if White to move, False if Black to move.
    result_stm: game result from STM perspective, -1/0/+1.
    score_cp_stm: teacher centipawns from STM perspective.
    ply: halfmove/ply count modulo 256 (informational only).
    """

    pieces: List[Tuple[int, int]]
    stm_white: bool
    result_stm: int
    score_cp_stm: int
    ply: int
    corrupt: bool = False  # audit M3: unreadable stm byte etc. (reader-set)

    def __post_init__(self) -> None:
        self.pieces = [(int(sq), int(code)) for sq, code in self.pieces]
        self.stm_white = bool(self.stm_white)
        self.result_stm = int(self.result_stm)
        self.score_cp_stm = int(self.score_cp_stm)
        self.ply = int(self.ply)


def target_value(cp, result) -> float:
    """Trainer target for one position, as a pure Python function.

    Formula (docs/SPEC.md, NKBIN001)::
        t = clamp(0.85*tanh(scoreCpSTM/600) + 0.15*resultSTM, -1, 1)

    REIMPLEMENTED here (rather than imported from trainer.model) so this
    module has no circular import on the model. Keep in sync with
    trainer/model.py ``target_from_labels``.
    """
    t = 0.85 * math.tanh(float(cp) / 600.0) + 0.15 * float(result)
    return max(-1.0, min(1.0, t))


def _record_fields(record) -> Tuple[List[Tuple[int, int]], bool, int, int, int]:
    """Extract (pieces, stm_white, result_stm, score_cp_stm, ply)."""
    if isinstance(record, dict):
        pieces = record["pieces"]
        stm_white = record.get("stm_white", record.get("stmWhite", False))
        result_stm = record.get("result_stm", record.get("resultSTM", 0))
        score_cp_stm = record.get(
            "score_cp_stm", record.get("scoreCpSTM", record.get("score_cp", 0))
        )
        ply = record.get("ply", 0)
    else:
        pieces = record.pieces
        stm_white = record.stm_white
        result_stm = record.result_stm
        score_cp_stm = record.score_cp_stm
        ply = record.ply
    norm_pieces = [(int(sq), int(code)) for sq, code in pieces]
    return norm_pieces, bool(stm_white), int(result_stm), int(score_cp_stm), int(ply)


class DiskBudgetError(RuntimeError):
    """Disk-budget breach (subclass of RuntimeError for compatibility)."""


def _validate_pieces(pieces) -> None:
    """Chess-legality checks for one record's pieces (audit C3).

    Exactly one king per colour, codes 0..11, squares 0..63 unique,
    at most 8 pawns and 16 pieces per colour. Raises ValueError.
    """
    # Audit R2 perf: scalar locals + square bitmask (was set+3 dicts per
    # record; validation is on the per-record hot path at ~7k pos/s).
    seen_mask = 0
    white_kings = black_kings = 0
    white_pawns = black_pawns = 0
    white_total = black_total = 0
    for sq, code in pieces:
        if not 0 <= sq <= 63:
            raise ValueError(f"piece square out of range 0..63: {sq}")
        bit = 1 << sq
        if seen_mask & bit:
            raise ValueError(f"duplicate piece square: {sq}")
        seen_mask |= bit
        if not 0 <= code <= 11:
            raise ValueError(f"piece code out of range 0..11: {code}")
        if code < 6:
            white_total += 1
            if code == 5:
                white_kings += 1
            elif code == 0:
                white_pawns += 1
        else:
            black_total += 1
            if code == 11:
                black_kings += 1
            elif code == 6:
                black_pawns += 1
    if white_kings != 1 or black_kings != 1:
        raise ValueError(
            f"record must contain exactly one white king (code 5) and one "
            f"black king (code 11), got {white_kings} white / {black_kings} black"
        )
    if white_pawns > 8 or black_pawns > 8:
        raise ValueError(
            f"too many pawns per colour (max 8): white={white_pawns} black={black_pawns}"
        )
    if white_total > 16 or black_total > 16:
        raise ValueError(
            f"too many pieces per colour (max 16): white={white_total} black={black_total}"
        )


def _validate_record(record) -> None:
    if getattr(record, "corrupt", False):
        raise ValueError("record is marked corrupt (invalid stm byte on disk)")
    if record.result_stm not in (-1, 0, 1):
        raise ValueError(f"result_stm must be -1/0/+1, got {record.result_stm}")
    if len(record.pieces) > 32:
        raise ValueError(f"record has {len(record.pieces)} pieces, max 32")
    _validate_pieces(record.pieces)


def _pack_record(record) -> bytes:
    pieces, stm_white, result_stm, score_cp_stm, ply = _record_fields(record)
    if result_stm not in (-1, 0, 1):
        raise ValueError(f"result_stm must be -1/0/+1, got {result_stm}")
    if len(pieces) > 32:
        raise ValueError(f"record has {len(pieces)} pieces, max 32")
    # Canonical on-disk order: sorted by square ascending.
    pieces = sorted(pieces, key=lambda p: p[0])
    _validate_pieces(pieces)
    # Teacher scores are clamped to +-30000 on disk (mate saturates).
    score_cp_stm = max(-30000, min(30000, score_cp_stm))
    piece_sq = [sq for sq, _ in pieces] + [0xFF] * (32 - len(pieces))
    piece_code = [code for _, code in pieces] + [0] * (32 - len(pieces))
    return RECORD_STRUCT.pack(
        *piece_sq,
        *piece_code,
        0 if stm_white else 1,
        result_stm,
        score_cp_stm,
        ply & 0xFF,
    )


def write_records(path, records_iterable, fsync: bool = False) -> int:
    """Write ``records_iterable`` (Record objects) to an NKBIN001 file.

    Pieces are sorted by square before packing; unused slots are padded
    with 0xFF (squares) / 0 (codes). The header recordCount is patched
    in place (via seek) once the record count is known. If ``fsync`` is
    true the file is flushed and fsynced before returning. Returns the
    number of records written.
    """
    p = Path(path)
    if str(p.parent) not in ("", "."):
        p.parent.mkdir(parents=True, exist_ok=True)
    # Atomic write (audit M4): tmp file in the same dir, rename on success.
    # A killed writer never truncates a previously good file at `path`.
    tmp = Path(str(p) + ".tmp")
    count = 0
    try:
        count = _write_records_tmp(tmp, records_iterable, fsync)
    except BaseException:
        tmp.unlink(missing_ok=True)  # audit L2: no orphan .tmp left behind
        raise
    os.replace(tmp, p)
    return count


def _write_records_tmp(tmp, records_iterable, fsync) -> int:
    count = 0
    with open(tmp, "wb") as f:
        f.write(_HEADER_STRUCT.pack(MAGIC, RECORD_SIZE, 0, 0))
        f.write(b"\x00" * (HEADER_SIZE - _HEADER_STRUCT.size))
        for record in records_iterable:
            f.write(_pack_record(record))
            count += 1
        f.seek(_HEADER_COUNT_OFFSET)
        f.write(struct.pack("<Q", count))
        f.seek(0, os.SEEK_END)
        f.flush()
        if fsync:
            os.fsync(f.fileno())
    return count


def _iter_records_from_file(f, expected_count: int, path: Path,
                            skip_records: int = 0, validate: bool = True) -> Iterator[Record]:
    if skip_records > 0:
        # Record-seek skip (resume fast-forward): fixed 72-byte records.
        f.seek(HEADER_SIZE + int(skip_records) * RECORD_SIZE)
    remaining = max(0, expected_count - int(skip_records))
    try:
        while remaining > 0:
            n = min(_READ_CHUNK_RECORDS, remaining)
            chunk = f.read(n * RECORD_SIZE)
            if len(chunk) < n * RECORD_SIZE:
                raise ValueError(
                    f"truncated NKBIN001 file {path}: expected {n} more "
                    f"records ({n * RECORD_SIZE} bytes), got {len(chunk)} bytes"
                )
            for values in RECORD_STRUCT.iter_unpack(chunk):
                piece_sq = values[0:32]
                piece_code = values[32:64]
                stm = values[64]
                # Audit M3: do NOT raise inside the generator here -- that
                # would kill iter_batches epochs instead of skip+count.
                # Mark corrupt; _validate_record (strict read) or
                # iter_batches' per-record catch handles it.
                corrupt = stm not in (0, 1)
                pieces = [
                    (int(sq), int(code))
                    for sq, code in zip(piece_sq, piece_code)
                    if sq != 0xFF
                ]
                rec = Record(
                    pieces=pieces,
                    stm_white=(stm == 0),
                    result_stm=int(values[65]),
                    score_cp_stm=int(values[66]),
                    ply=int(values[67]),
                    corrupt=corrupt,
                )
                if validate:
                    _validate_record(rec)
                yield rec
            remaining -= n
    finally:
        f.close()


def read_records(path, skip_records: int = 0, validate: bool = True) -> Iterator[Record]:
    """Stream Records from an NKBIN001 file without loading it whole.

    Validates the header eagerly (magic, recordSize) and STRICTLY
    (audit M4): the header recordCount must exactly equal the payload
    record count inferred from file size -- an unpatched/crashed writer
    (count 0 with payload, or any mismatch) is a corrupt file, never
    silently truncated data. Each record is chess-validated (audit C3)
    unless ``validate=False`` (used by iter_batches, which skips+counts
    invalid records itself). ``skip_records`` seeks past that many
    whole records (resume fast-forward).
    """
    p = Path(path)
    file_size = p.stat().st_size
    if file_size < HEADER_SIZE:
        raise ValueError(
            f"truncated NKBIN001 file {p}: size {file_size} < header "
            f"size {HEADER_SIZE}"
        )
    f = open(p, "rb")
    try:
        header = f.read(HEADER_SIZE)
        if len(header) < HEADER_SIZE:
            raise ValueError(
                f"truncated NKBIN001 header in {p}: got {len(header)} of "
                f"{HEADER_SIZE} bytes"
            )
        magic, record_size, _reserved, header_count = _HEADER_STRUCT.unpack_from(
            header, 0
        )
        if magic != MAGIC:
            raise ValueError(
                f"corrupt NKBIN001 header in {p}: bad magic {magic!r}, "
                f"expected {MAGIC!r}"
            )
        if record_size != RECORD_SIZE:
            raise ValueError(
                f"corrupt NKBIN001 header in {p}: recordSize {record_size}, "
                f"expected {RECORD_SIZE}"
            )
        payload = file_size - HEADER_SIZE
        if payload % RECORD_SIZE != 0:
            raise ValueError(
                f"truncated/corrupt NKBIN001 file {p}: payload {payload} "
                f"bytes is not a multiple of record size {RECORD_SIZE}"
            )
        inferred_count = payload // RECORD_SIZE
        if header_count != inferred_count:
            raise ValueError(
                f"corrupt/truncated NKBIN001 file {p}: header recordCount "
                f"{header_count} != records present {inferred_count} "
                "(writer crashed before patching, or file truncated)"
            )
        if int(skip_records) < 0 or int(skip_records) > inferred_count:
            raise ValueError(
                f"skip_records={skip_records} out of range for {p} "
                f"({inferred_count} records)"
            )
    except BaseException:
        f.close()
        raise
    return _iter_records_from_file(
        f, inferred_count, p, skip_records=int(skip_records), validate=validate
    )


def _load_stm_features():
    """Lazily import trainer.features.stm_features (relative or absolute)."""
    errors = []
    try:
        from .features import stm_features

        return stm_features
    except Exception as exc:  # relative import unavailable (run as script) etc.
        errors.append(exc)
    try:
        from trainer.features import stm_features

        return stm_features
    except Exception as exc:
        errors.append(exc)
    try:
        from features import stm_features  # script run from trainer/ dir

        return stm_features
    except Exception as exc:
        errors.append(exc)
    raise ImportError(
        "trainer.data.iter_batches requires trainer.features.stm_features"
    ) from errors[-1]


_STM_ARITY_CACHE: dict[int, bool] = {}


def _call_stm_features(stm_features_fn, record: Record):
    """Call stm_features, supporting both known signatures.

    trainer/features.py defines ``stm_features(pieces, stm_white)``;
    the one-argument ``stm_features(record)`` form is also supported.
    The callable's arity is inspected ONCE and cached (audit H5:
    per-record inspect.signature() cost ~5x the feature call itself).
    Returns True-ish two-arg dispatch cached by callable identity.
    """
    # Audit L3: key by qualname+module, not id() (id reuse after GC could
    # mis-dispatch arity for a recycled callable object).
    key = (getattr(stm_features_fn, "__module__", "?"),
           getattr(stm_features_fn, "__qualname__", repr(stm_features_fn)))
    two_arg = _STM_ARITY_CACHE.get(key)
    if two_arg is None:
        try:
            params = list(inspect.signature(stm_features_fn).parameters.values())
            n_pos = sum(
                1 for p in params
                if p.kind in (inspect.Parameter.POSITIONAL_ONLY,
                              inspect.Parameter.POSITIONAL_OR_KEYWORD)
            )
            has_var = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params)
            two_arg = n_pos >= 2 or (has_var and n_pos == 0)
        except (TypeError, ValueError):
            two_arg = False
        _STM_ARITY_CACHE[key] = two_arg
    if two_arg:
        return stm_features_fn(record.pieces, record.stm_white)
    return stm_features_fn(record)


def _coerce_feature_list(features) -> List[int]:
    if features is None:
        return []
    # Audit R2 perf: trainer.features returns list[int] already -- the
    # generic path below did isinstance+int() per feature (6.4M calls
    # per 200k records). Fast-path the exact type.
    if type(features) is list:
        return features
    # torch tensors and numpy arrays both provide tolist(); flatten one level.
    tolist = getattr(features, "tolist", None)
    if callable(tolist):
        features = tolist()
    out: List[int] = []
    for item in features:
        if isinstance(item, (list, tuple)):
            out.extend(int(x) for x in item)
        else:
            out.append(int(item))
    return out


def iter_batches(paths, batch_size, device=None, shuffle_files=False, seed=0,
                 skip_records=0, stats_out=None, shuffle_buffer=0):
    """Yield batches of tensors streamed across NKBIN001 files.

    ``paths`` is a single path or an iterable of paths. Features come
    from trainer.features.stm_features (called as
    ``stm_features(pieces, stm_white)`` per trainer/features.py, with
    the one-argument ``stm_features(record)`` form also supported).
    Yields dicts with indices/offsets/targets/score_cp/result tensors.

    Streaming across files; the last partial batch is yielded too.
    ``shuffle_files`` shuffles file order only, using ``seed``.
    ``skip_records`` seeks past that many records globally (record-seek,
    per file -- resume fast-forward without re-decoding skipped data).
    Invalid records (audit C3) are SKIPPED and counted in
    ``stats_out['skipped_invalid']`` when a dict is passed, instead of
    killing the epoch mid-run. ``shuffle_buffer`` > 0 enables bounded
    streaming shuffle: records are held in a buffer of that size and
    emitted in random order (seeded); the tail is flushed shuffled.
    """
    batch_size = int(batch_size)
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    if isinstance(paths, (str, os.PathLike)):
        file_list = [paths]
    else:
        file_list = list(paths)
    if shuffle_files:
        random.Random(seed).shuffle(file_list)

    stm_features = _load_stm_features()
    import torch  # lazy: keeps read/write/disk helpers usable without torch

    rng = random.Random(seed + 7919)
    skip_remaining = int(skip_records)
    indices: List[int] = []
    offsets: List[int] = []
    targets: List[float] = []
    scores: List[int] = []
    results: List[int] = []
    buffer: list = []

    def make_batch():
        return {
            "indices": torch.tensor(indices, dtype=torch.long, device=device),
            "offsets": torch.tensor(offsets, dtype=torch.long, device=device),
            "targets": torch.tensor(targets, dtype=torch.float32, device=device),
            "score_cp": torch.tensor(scores, dtype=torch.long, device=device),
            "result": torch.tensor(results, dtype=torch.long, device=device),
        }

    def emit(item):
        feats, tgt, sc, res = item
        offsets.append(len(indices))
        indices.extend(feats)
        targets.append(tgt)
        scores.append(sc)
        results.append(res)
        if len(offsets) == batch_size:
            batch = make_batch()
            indices.clear()
            offsets.clear()
            targets.clear()
            scores.clear()
            results.clear()
            return batch
        return None

    for path in file_list:
        p = Path(path)
        # Apportion the global record-skip by whole files (seek, no decode).
        file_skip = 0
        if skip_remaining > 0:
            n_records = max(0, (p.stat().st_size - HEADER_SIZE) // RECORD_SIZE)
            file_skip = min(skip_remaining, n_records)
            skip_remaining -= file_skip
        for record in read_records(p, skip_records=file_skip, validate=False):
            try:
                _validate_record(record)
                feats = _coerce_feature_list(
                    _call_stm_features(stm_features, record)
                )
            except ValueError:
                if stats_out is not None:
                    stats_out["skipped_invalid"] = (
                        stats_out.get("skipped_invalid", 0) + 1
                    )
                continue
            item = (
                feats,
                target_value(record.score_cp_stm, record.result_stm),
                int(record.score_cp_stm),
                int(record.result_stm),
            )
            if shuffle_buffer and int(shuffle_buffer) > 0:
                buffer.append(item)
                if len(buffer) > int(shuffle_buffer):
                    batch = emit(buffer.pop(rng.randrange(len(buffer))))
                    if batch is not None:
                        yield batch
            else:
                batch = emit(item)
                if batch is not None:
                    yield batch
    while buffer:
        batch = emit(buffer.pop(rng.randrange(len(buffer))))
        if batch is not None:
            yield batch
    if skip_remaining > 0:
        # Audit L1: skipping past the end is a caller bug, never silent.
        raise ValueError(
            f"skip_records={skip_records} exceeds total records in {file_list!r} "
            f"by {skip_remaining}"
        )
    if offsets:
        yield make_batch()


def disk_usage_bytes(path) -> int:
    """Total size in bytes of a file, or of all files under a directory."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"path does not exist: {p}")
    if p.is_file():
        return int(p.stat().st_size)
    total = 0
    for root, _dirs, files in os.walk(p):
        for name in files:
            total += int((Path(root) / name).stat().st_size)
    return total


def _usage_of(workdir: Path) -> int:
    return disk_usage_bytes(workdir) if workdir.exists() else 0


def _sizes_breakdown(workdir: Path) -> str:
    if not workdir.exists():
        return "<missing>"
    if workdir.is_file():
        return f"{workdir.name}={disk_usage_bytes(workdir)}"
    parts = []
    for child in sorted(workdir.iterdir(), key=lambda c: c.name):
        try:
            parts.append(f"{child.name}={disk_usage_bytes(child)}")
        except OSError:
            continue
    return ", ".join(parts) if parts else "<empty>"


def assert_within_budget(workdir, limit: int = MAX_WORK_BYTES) -> int:
    """Return current usage if within ``limit`` bytes, else RuntimeError.

    The error message includes a per-entry sizes breakdown. A missing
    workdir counts as 0 bytes.
    """
    workdir = Path(workdir)
    usage = _usage_of(workdir)
    if usage > limit:
        raise DiskBudgetError(
            f"disk budget exceeded for {workdir}: usage {usage} bytes > "
            f"limit {limit} bytes (over by {usage - limit}); "
            f"sizes: {_sizes_breakdown(workdir)}"
        )
    return usage


def ensure_budget_for_new_file(workdir, incoming_bytes, limit: int = MAX_WORK_BYTES) -> int:
    """Check budget for a file not yet created; raise before creation.

    Returns the projected total usage (current + incoming) if it fits
    within ``limit``; raises RuntimeError (with sizes breakdown) if not.
    """
    incoming_bytes = int(incoming_bytes)
    if incoming_bytes < 0:
        raise ValueError(f"incoming_bytes must be >= 0, got {incoming_bytes}")
    workdir = Path(workdir)
    usage = _usage_of(workdir)
    projected = usage + incoming_bytes
    if projected > limit:
        raise DiskBudgetError(
            f"disk budget exceeded for new file in {workdir}: current "
            f"{usage} + incoming {incoming_bytes} = {projected} bytes > "
            f"limit {limit} bytes (over by {projected - limit}); "
            f"sizes: {_sizes_breakdown(workdir)}"
        )
    return projected
