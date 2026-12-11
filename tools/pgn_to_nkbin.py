# Copyright (C) 2026 Vaibhav - nekofish. GPL-3.0-only. See LICENSE.
"""Convert PGN games to NKBIN001 training shards, labelled by Stockfish.

Layout is docs/SPEC.md (NKBIN001), mirrored locally in this file:
struct '<32B32B B b h B 3x' (72-byte records) under a 64-byte header
('<8sIIQ' magic/recordSize/reserved/recordCount, zero padded to 64).
This duplication of ~15 lines of packing is deliberate: this tool must
not depend on trainer.data.Record's constructor. trainer.data is used
only for its disk-budget guard (assert_within_budget), if importable;
otherwise a local equivalent check is used. Keep the packing in sync
with trainer/data.py and docs/SPEC.md.

No-look-ahead rule: a position is labelled with the score of the board
*before* the next move is pushed (features and label describe the same
position). Train/val split is by whole game, never per-position.
"""

from __future__ import annotations

import argparse
import gzip
import io
import json
import os
import struct
import sys
from pathlib import Path

import chess
import chess.engine
import chess.pgn

__all__ = [
    "RECORD_SIZE",
    "HEADER_SIZE",
    "MAX_WORK_BYTES",
    "MAGIC",
    "RECORD_STRUCT",
    "HEADER_STRUCT",
    "record_for_position",
    "record_fields_for_position",
    "result_stm_from_headers",
    "white_result_from_headers",
    "write_shard",
    "StockfishLabeller",
    "open_pgn",
    "convert_stream",
    "main",
]

RECORD_SIZE = 72
HEADER_SIZE = 64
MAX_WORK_BYTES = 13_000_000_000
MAGIC = b"NKBIN001"

# C-packed record: pieceSq[32], pieceCode[32], stm u8, resultSTM i8,
# scoreCpSTM i16, ply u8, pad[3]. '<' = little-endian, no alignment.
RECORD_STRUCT = struct.Struct("<32B32B B b h B 3x")
assert RECORD_STRUCT.size == RECORD_SIZE

HEADER_STRUCT = struct.Struct("<8sIIQ")  # magic, recordSize, reserved, count
_HEADER_COUNT_OFFSET = 16  # 8 (magic) + 4 (recordSize) + 4 (reserved)
assert HEADER_STRUCT.size == 24

_RESULT_WHITE = {"1-0": 1, "0-1": -1, "1/2-1/2": 0}


# --------------------------------------------------------------------------
# Disk budget (trainer.data if importable, else local equivalent)
# --------------------------------------------------------------------------

_trainer_assert_within_budget = ...  # ... = not tried yet; None = unavailable


def _load_trainer_budget_fn():
    global _trainer_assert_within_budget
    if _trainer_assert_within_budget is not ...:
        return _trainer_assert_within_budget
    fn = None
    try:
        from trainer.data import assert_within_budget as fn  # type: ignore
    except Exception:
        try:
            # Running as `python tools/pgn_to_nkbin.py` puts tools/ (not the
            # repo root) on sys.path; add the repo root and retry once.
            root = str(Path(__file__).resolve().parent.parent)
            if root not in sys.path and (Path(root) / "trainer" / "data.py").is_file():
                sys.path.insert(0, root)
            from trainer.data import assert_within_budget as fn  # type: ignore
        except Exception:
            fn = None
    _trainer_assert_within_budget = fn
    return fn


def _local_disk_usage(path) -> int:
    p = Path(path)
    if not p.exists():
        return 0
    if p.is_file():
        return int(p.stat().st_size)
    total = 0
    for root, _dirs, files in os.walk(p):
        for name in files:
            total += int((Path(root) / name).stat().st_size)
    return total


class _DiskBudgetExceeded(RuntimeError):
    """Typed budget breach (audit: never string-match RuntimeError text)."""


def _check_budget(workdir, incoming_bytes=0) -> int:
    """Raise _DiskBudgetExceeded if usage + incoming would reach 13 GB."""
    fn = _load_trainer_budget_fn()
    if fn is not None:
        try:
            fn(workdir)
        except RuntimeError as e:
            raise _DiskBudgetExceeded(str(e)) from e
        except Exception:
            pass  # fall through to the local check below
    usage = _local_disk_usage(workdir)
    if usage + int(incoming_bytes) >= MAX_WORK_BYTES:
        raise _DiskBudgetExceeded(
            f"disk budget exceeded for {workdir}: usage {usage} bytes + "
            f"incoming {int(incoming_bytes)} bytes >= limit "
            f"{MAX_WORK_BYTES} bytes; refusing to create new shard"
        )
    return usage


# --------------------------------------------------------------------------
# Position -> record
# --------------------------------------------------------------------------

def record_fields_for_position(board, score_cp_stm, result_stm):
    """Field tuple for RECORD_STRUCT.pack for one position.

    Pieces sorted by square (python-chess square index: a1=0, rank*8+file,
    i.e. chess.square(0, 0) == 0). Absolute piece code =
    colour(0=white, 1=black)*6 + typeord, typeord P=0,N=1,B=2,R=3,Q=4,K=5
    (python-chess piece_type is PAWN=1..KING=6, so typeord = type-1).
    """
    result_stm = int(result_stm)
    if result_stm not in (-1, 0, 1):
        raise ValueError(f"result_stm must be -1/0/+1, got {result_stm}")
    score_cp_stm = max(-30000, min(30000, int(score_cp_stm)))

    items = sorted(board.piece_map().items())  # by square ascending
    if len(items) > 32:
        raise ValueError(f"position has {len(items)} pieces, max 32")

    piece_sq = []
    piece_code = []
    for sq, piece in items:
        colour_idx = 0 if piece.color == chess.WHITE else 1
        piece_sq.append(int(sq))
        piece_code.append(colour_idx * 6 + (int(piece.piece_type) - 1))
    piece_sq.extend([0xFF] * (32 - len(piece_sq)))
    piece_code.extend([0] * (32 - len(piece_code)))

    stm = 0 if board.turn == chess.WHITE else 1
    ply = int(board.ply()) % 256
    return (*piece_sq, *piece_code, stm, result_stm, score_cp_stm, ply)


def record_for_position(board, score_cp_stm, result_stm):
    """Pack one position into a 72-byte NKBIN001 record (bytes).

    score_cp_stm / result_stm are STM-perspective labels only; they are
    never part of the features implied by the record.
    """
    return RECORD_STRUCT.pack(
        *record_fields_for_position(board, score_cp_stm, result_stm)
    )


def _coerce_record_to_bytes(record) -> bytes:
    """Accept packed bytes, a 68-field tuple, a dict, or a Record-like object."""
    if isinstance(record, (bytes, bytearray, memoryview)):
        data = bytes(record)
        if len(data) != RECORD_SIZE:
            raise ValueError(
                f"packed record must be {RECORD_SIZE} bytes, got {len(data)}"
            )
        return data
    if isinstance(record, (tuple, list)):
        if len(record) == 68:  # 32 + 32 + stm/result/score/ply fields
            return RECORD_STRUCT.pack(*record)
        if len(record) == RECORD_SIZE and all(
            isinstance(v, int) and 0 <= v <= 255 for v in record
        ):
            return bytes(record)
        raise ValueError(
            f"record tuple must have 68 struct fields (or 72 raw bytes), "
            f"got {len(record)} fields"
        )
    # Duck-typed fallback (e.g. trainer.data.Record) without importing it.
    if isinstance(record, dict):
        pieces = record["pieces"]
        stm_white = record.get("stm_white", True)
        result_stm = record.get("result_stm", record.get("resultSTM", 0))
        score = record.get(
            "score_cp_stm", record.get("scoreCpSTM", record.get("score_cp", 0))
        )
        ply = record.get("ply", 0)
    else:
        pieces = record.pieces
        stm_white = record.stm_white
        result_stm = record.result_stm
        score = record.score_cp_stm
        ply = record.ply
    pieces = sorted((int(sq), int(code)) for sq, code in pieces)
    if len(pieces) > 32:
        raise ValueError(f"record has {len(pieces)} pieces, max 32")
    piece_sq = [sq for sq, _ in pieces] + [0xFF] * (32 - len(pieces))
    piece_code = [code for _, code in pieces] + [0] * (32 - len(pieces))
    return RECORD_STRUCT.pack(
        *piece_sq,
        *piece_code,
        0 if stm_white else 1,
        int(result_stm),
        max(-30000, min(30000, int(score))),
        int(ply) & 0xFF,
    )


def _write_header(fh) -> None:
    fh.write(HEADER_STRUCT.pack(MAGIC, RECORD_SIZE, 0, 0))
    fh.write(b"\x00" * (HEADER_SIZE - HEADER_STRUCT.size))


def _patch_count(fh, count: int) -> None:
    fh.seek(_HEADER_COUNT_OFFSET)
    fh.write(struct.pack("<Q", int(count)))
    fh.seek(0, os.SEEK_END)
    fh.flush()


def write_shard(path, records) -> int:
    """Write records (packed bytes / field tuples / Record-like) to one
    NKBIN001 shard at path, patching the header recordCount on close.
    Returns the number of records written. Mirrors trainer.data.write_records.
    """
    p = Path(path)
    if str(p.parent) not in ("", "."):
        p.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(p) + ".tmp")
    count = 0
    with open(tmp, "wb") as fh:
        _write_header(fh)
        for record in records:
            fh.write(_coerce_record_to_bytes(record))
            count += 1
        _patch_count(fh, count)
    os.replace(tmp, p)
    return count


# --------------------------------------------------------------------------
# Game result -> STM result
# --------------------------------------------------------------------------

def white_result_from_headers(headers):
    """+1/-1/0 for a 1-0 / 0-1 / 1/2-1/2 result, else None ('*', missing...).

    headers: a chess.pgn.Headers / mapping with a "Result" entry, or the
    result string itself.
    """
    if headers is None:
        return None
    if isinstance(headers, str):
        result = headers.strip()
    else:
        try:
            result = headers.get("Result")  # mapping-like (chess.pgn.Headers)
        except Exception:
            try:
                result = headers["Result"]
            except Exception:
                return None
        if result is None:
            return None
        result = str(result).strip()
    return _RESULT_WHITE.get(result)


def result_stm_from_headers(headers, stm_white):
    """Game result from side-to-move perspective (-1/0/+1), or None to skip."""
    white_val = white_result_from_headers(headers)
    if white_val is None:
        return None
    return white_val if stm_white else -white_val


# --------------------------------------------------------------------------
# Stockfish labeller
# --------------------------------------------------------------------------

def _quit_engine_with_timeout(engine, timeout_sec=5.0) -> None:
    """quit() a python-chess engine without risking an indefinite hang
    on a wedged engine (audit R2: quit() itself can block forever)."""
    import threading

    def _q():
        try:
            engine.quit()
        except Exception:
            pass

    t = threading.Thread(target=_q, daemon=True)
    t.start()
    t.join(timeout_sec)
    if t.is_alive():
        proc = getattr(engine, "_proc", None) or getattr(engine, "process", None)
        if proc is not None:
            try:
                proc.kill()
            except Exception:
                pass


class StockfishLabeller:
    """Wraps a UCI Stockfish process; callable(board) -> cp from STM.

    score_cp_stm(board, depth=None) does a fixed-depth analyse and returns
    the score from the side-to-move perspective; mate is clamped to
    +/-30000 (mate_score=30000). Engine death raises a clear RuntimeError.
    """

    def __init__(self, binary, depth=12, time_limit_sec=30.0):
        self.binary = str(binary)
        self.depth = int(depth)
        if self.depth <= 0:
            raise ValueError(f"depth must be positive, got {depth}")
        # Audit C4: a per-position WALL-CLOCK cap in addition to depth, so
        # one hung analysis can never stall a Kaggle session forever.
        self.time_limit_sec = float(time_limit_sec)
        self._engine = None
        self._start_engine()

    def _start_engine(self):
        try:
            self._engine = chess.engine.SimpleEngine.popen_uci([self.binary])
        except (OSError, chess.engine.EngineError) as exc:
            raise RuntimeError(
                f"failed to start Stockfish engine at {self.binary!r}: {exc} "
                f"(check the --stockfish path)"
            ) from exc

    def _restart_engine(self):
        if self._engine is not None:
            _quit_engine_with_timeout(self._engine)
        self._engine = None
        self._start_engine()

    def score_cp_stm(self, board, depth=None) -> int:
        if self._engine is None:
            raise RuntimeError("StockfishLabeller is closed (engine not running)")
        depth = self.depth if depth is None else int(depth)
        if depth <= 0:
            raise ValueError(f"depth must be positive, got {depth}")
        poll = getattr(self._engine, "poll", None)
        if callable(poll):
            try:
                rc = poll()
            except Exception:
                rc = None
            if rc is not None:
                raise RuntimeError(
                    f"Stockfish engine died before analysis (exit code {rc}) "
                    f"at {self.binary!r}"
                )
        if not board.is_valid():
            raise ValueError(f"refusing to label invalid board: {board.fen()!r}")
        try:
            analysis = self._engine.analyse(
                board,
                chess.engine.Limit(depth=depth, time=self.time_limit_sec),
            )
        except Exception as exc:
            # Engine died/timed out: restart ONCE and retry, else fail
            # this position loudly for the caller (converter skips+counts).
            try:
                self._restart_engine()
                analysis = self._engine.analyse(
                    board,
                    chess.engine.Limit(depth=depth, time=self.time_limit_sec),
                )
            except Exception as exc2:
                raise RuntimeError(
                    f"Stockfish engine analysis failed at depth {depth} "
                    f"after restart (first error: {exc}; retry: {exc2})"
                ) from exc2
        try:
            score = analysis["score"]
        except Exception as exc:
            raise RuntimeError(
                f"Stockfish analysis returned no score: {analysis!r}"
            ) from exc
        pov = score.pov(board.turn) if hasattr(score, "pov") else score
        cp = pov.score(mate_score=30000)
        if cp is None:
            raise RuntimeError(f"Stockfish analysis has no cp/mate score: {score!r}")
        return max(-30000, min(30000, int(cp)))

    def __call__(self, board) -> int:
        return self.score_cp_stm(board)

    def close(self) -> None:
        engine, self._engine = self._engine, None
        if engine is None:
            return
        _quit_engine_with_timeout(engine)

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        self.close()
        return False


# --------------------------------------------------------------------------
# PGN opening
# --------------------------------------------------------------------------

def open_pgn(path):
    """Open a PGN path as a text stream: '-', .zst/.zstd, .gz, or plain."""
    if isinstance(path, (str, os.PathLike)) and str(path) == "-":
        return sys.stdin
    p = str(path)
    lower = p.lower()
    if lower.endswith((".zst", ".zstd")):
        try:
            import zstandard
        except ImportError as exc:
            raise RuntimeError(
                f"cannot read zstandard-compressed PGN {p!r}: the 'zstandard' "
                f"package is not installed. Install it with "
                f"'python -m pip install zstandard' or decompress the file first."
            ) from exc
        raw = open(p, "rb")
        try:
            stream = zstandard.ZstdDecompressor().stream_reader(raw)
            return io.TextIOWrapper(stream, encoding="utf-8", errors="replace")
        except Exception:
            raw.close()
            raise
    if lower.endswith(".gz"):
        return gzip.open(p, "rt", encoding="utf-8", errors="replace")
    if lower.endswith(".zip"):
        # Lichess Elite Database monthly zips (database.nikonoel.fr) hold
        # a single .pgn member; stream it without extracting to disk.
        import zipfile

        zf = zipfile.ZipFile(p)
        members = [n for n in zf.namelist() if n.lower().endswith(".pgn")]
        if not members:
            zf.close()
            raise RuntimeError(f"zip {p!r} contains no .pgn member")
        return io.TextIOWrapper(zf.open(members[0]), encoding="utf-8", errors="replace")
    return open(p, "r", encoding="utf-8", errors="replace")


# --------------------------------------------------------------------------
# Conversion
# --------------------------------------------------------------------------

def _call_labeller(labeller_or_fn, board, depth=None) -> int:
    if labeller_or_fn is None:
        raise TypeError("labeller_or_fn must not be None")
    score_fn = getattr(labeller_or_fn, "score_cp_stm", None)
    if callable(score_fn):
        result = score_fn(board, depth) if depth is not None else score_fn(board)
    elif callable(labeller_or_fn):
        result = labeller_or_fn(board)
    else:
        raise TypeError(
            "labeller_or_fn must be callable(board) -> int cp or provide "
            "score_cp_stm(board)"
        )
    try:
        return int(result)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"labeller returned a non-integer cp score: {result!r}") from exc


class _ShardWriter:
    """Streaming shard writer: header first, count patched on close.

    Opens the file lazily on the first record of each shard (after a
    disk-budget check), so empty shards never create files.
    """

    def __init__(self, path_maker, shard_max_records, workdir, completed):
        self._path_maker = path_maker
        self.shard_max_records = int(shard_max_records)
        self.workdir = workdir
        self._completed = completed  # shared list, chronological order
        self.index = 0
        self.count = 0
        self.path = None
        self._fh = None

    def write(self, record_bytes: bytes) -> None:
        if self._fh is None:
            self._open()
        self._fh.write(record_bytes)
        self.count += 1
        if self.count >= self.shard_max_records:
            self.close()

    def _open(self) -> None:
        # Reserve the full shard size against the budget up-front (audit H4).
        _check_budget(
            self.workdir,
            incoming_bytes=self.shard_max_records * RECORD_SIZE,
        )
        path = Path(self._path_maker(self.index))
        if str(path.parent) not in ("", "."):
            path.parent.mkdir(parents=True, exist_ok=True)
        # Atomic shards (audit C3): write to <path>.tmp, rename on close.
        # A crash mid-shard therefore never leaves a plausible-looking
        # final .nkbin; only the completion marker certifies a whole month.
        tmp_path = Path(str(path) + ".tmp")
        tmp_path.unlink(missing_ok=True)
        fh = open(tmp_path, "wb")
        try:
            _write_header(fh)
        except BaseException:
            fh.close()
            try:
                tmp_path.unlink()
            except OSError:
                pass
            raise
        self.path = path
        self._tmp_path = tmp_path
        self.count = 0
        self._fh = fh

    def close(self) -> None:
        """Patch header count and finish the current shard (if any)."""
        if self._fh is None:
            return
        fh, self._fh = self._fh, None
        try:
            _patch_count(fh, self.count)
        finally:
            fh.close()
        if self.count > 0 and self.path is not None:
            os.replace(self._tmp_path, self.path)
            self._completed.append(str(self.path))
        elif getattr(self, "_tmp_path", None) is not None:
            self._tmp_path.unlink(missing_ok=True)
        self.path = None
        self._tmp_path = None
        self.count = 0
        self.index += 1

    def abort(self) -> None:
        """Close and delete the current (partial, unpatched) shard file."""
        if self._fh is not None:
            try:
                self._fh.close()
            except Exception:
                pass
            self._fh = None
        tmp = getattr(self, "_tmp_path", None)
        if tmp is not None:
            try:
                Path(tmp).unlink()
            except OSError:
                pass
        self.path = None
        self._tmp_path = None
        self.count = 0


def convert_stream(pgn_fileobj, labeller_or_fn, out_prefix,
                   shard_max_records=200000, min_ply=6, max_records=None,
                   val_modulo=10, workdir='.', max_games=None, depth=None,
                   label_stride=1):
    """Convert a PGN text stream to NKBIN001 train/val shards.

    Every position with board.ply() >= min_ply encountered *before* a move
    is pushed is labelled (labeller(board)) and written; the final position
    after the last move is not labelled. Games with result '*' (or missing)
    are skipped entirely. Split is by game: game_index % val_modulo == 0
    (only when val_modulo is a positive int) goes to val.

    Returns {"games", "positions", "val_positions", "shards"} where games is
    the number of converted (non-skipped) games and shards lists completed
    shard paths in creation order.
    """
    if int(shard_max_records) <= 0:
        raise ValueError(f"shard_max_records must be positive, got {shard_max_records}")
    if int(min_ply) < 0:
        raise ValueError(f"min_ply must be >= 0, got {min_ply}")
    if max_records is not None and int(max_records) <= 0:
        raise ValueError(f"max_records must be positive or None, got {max_records}")
    if max_games is not None and int(max_games) < 0:
        raise ValueError(f"max_games must be >= 0 or None, got {max_games}")
    if val_modulo is not None and int(val_modulo) < 0:
        raise ValueError(f"val_modulo must be >= 0 or None, got {val_modulo}")
    if int(label_stride) <= 0:
        raise ValueError(f"label_stride must be positive, got {label_stride}")

    prefix = str(out_prefix)
    # Deterministic rebuild (audit C3): a re-run for this prefix first
    # deletes prior shards/tmp/marker, so stale partial output can never
    # be mistaken for a complete month. Completion is certified ONLY by
    # the marker JSON written at the end of a successful conversion.
    import glob as _glob
    for _stale in (
        _glob.glob(f"{prefix}_train_*.nkbin")
        + _glob.glob(f"{prefix}_val_*.nkbin")
        + _glob.glob(f"{prefix}_*.nkbin.tmp")
        + [f"{prefix}_complete.json"]
    ):
        Path(_stale).unlink(missing_ok=True)
    completed = []
    train_writer = _ShardWriter(
        lambda i: f"{prefix}_train_{i:05d}.nkbin",
        shard_max_records, workdir, completed,
    )
    val_writer = _ShardWriter(
        lambda i: f"{prefix}_val_{i:05d}.nkbin",
        shard_max_records, workdir, completed,
    )

    games_read = 0
    games_accepted = 0
    games = 0
    positions = 0
    val_positions = 0
    skipped_invalid = 0
    labeller_failures = 0
    consecutive_labeller_failures = 0
    progress_printed = False
    try:
        if max_games is not None and int(max_games) == 0:
            return {"games": 0, "positions": 0, "val_positions": 0, "shards": []}
        while True:
            game = chess.pgn.read_game(pgn_fileobj)
            if game is None:
                break
            games_read += 1

            white_val = white_result_from_headers(game.headers)
            if white_val is None:  # '*' / unknown: skip the whole game
                continue
            # Val split indexes ACCEPTED games only (audit LOW: *-games
            # previously skewed the val fraction).
            game_index = games_accepted
            games_accepted += 1

            is_val = (
                val_modulo is not None
                and int(val_modulo) > 0
                and game_index % int(val_modulo) == 0
            )
            writer = val_writer if is_val else train_writer

            board = game.board()
            stop = False
            for move in game.mainline_moves():
                if board.ply() >= int(min_ply) and (
                    board.ply() % int(label_stride) == 0
                ):
                    stm_white = board.turn == chess.WHITE
                    result_stm = white_val if stm_white else -white_val
                    # Audit M7/C4: never abort a whole month for one bad
                    # position; terminal positions need no engine at all.
                    if not board.is_valid():
                        skipped_invalid += 1
                        score = None
                    elif board.is_checkmate():
                        score = -30000  # side to move is mated
                    elif (
                        board.is_stalemate()
                        or board.is_seventyfive_moves()
                        or board.is_fivefold_repetition()
                    ):
                        score = 0
                    else:
                        try:
                            score = _call_labeller(labeller_or_fn, board, depth)
                        except (RuntimeError, ValueError, TypeError):
                            labeller_failures += 1
                            consecutive_labeller_failures += 1
                            if consecutive_labeller_failures > 50:
                                raise RuntimeError(
                                    "labeller failed on >50 consecutive "
                                    "positions; aborting conversion "
                                    "(engine dead?)"
                                )
                            if labeller_failures > 1000:
                                raise RuntimeError(
                                    "labeller failed on >1000 positions; "
                                    "aborting conversion (engine unusable?)"
                                )
                            score = None
                        else:
                            consecutive_labeller_failures = 0
                    if score is None:
                        try:
                            board.push(move)
                        except (chess.IllegalMoveError, ValueError):
                            break
                        continue
                    writer.write(record_for_position(board, score, result_stm))
                    positions += 1
                    if is_val:
                        val_positions += 1
                    if max_records is not None and positions >= int(max_records):
                        stop = True
                        break
                try:
                    board.push(move)
                except (chess.IllegalMoveError, ValueError):
                    break

            games += 1
            if games_read % 200 == 0:
                print(
                    f"\rpgn_to_nkbin: games={games} positions={positions}",
                    file=sys.stderr, end="", flush=True,
                )
                progress_printed = True
            if stop:
                break
            if max_games is not None and games >= int(max_games):
                break
    except _DiskBudgetExceeded:
        train_writer.abort()
        val_writer.abort()
        raise
    except BaseException:
        # Audit H1 (R2): abort the in-flight shard (delete its .tmp)
        # instead of close()-finalizing a plausible-looking partial
        # shard. Completed earlier shards stay, but NO marker is
        # written and reruns pre-clean the prefix deterministically.
        train_writer.abort()
        val_writer.abort()
        raise
    train_writer.close()
    val_writer.close()
    if progress_printed:
        print(file=sys.stderr, flush=True)
    # Audit C1 (R2): ANY labeller failure means positions were silently
    # skipped -- the month is NOT completely converted. Refuse to write
    # the completion marker (callers keep the raw PGN and reconvert).
    if labeller_failures > 0:
        raise RuntimeError(
            f"labeller failed on {labeller_failures} position(s); refusing "
            "to certify this conversion complete (raw PGN kept by caller)"
        )
    stats = {
        "games": games,
        "positions": positions,
        "val_positions": val_positions,
        "shards": completed,
        "skipped_invalid": skipped_invalid,
        "labeller_failures": labeller_failures,
        "complete_marker": f"{prefix}_complete.json",
    }
    # Completion certificate (audit C3): written last, atomically.
    import json as _json

    marker_tmp = Path(f"{prefix}_complete.json.tmp")
    marker_tmp.write_text(_json.dumps(stats), encoding="utf-8")
    os.replace(marker_tmp, f"{prefix}_complete.json")
    return stats


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Label PGN games with Stockfish and write NKBIN001 shards."
    )
    parser.add_argument("--pgn", required=True,
                        help="PGN file (.pgn/.pgn.gz/.pgn.zst) or '-' for stdin")
    parser.add_argument("--stockfish", required=True, help="path to Stockfish binary")
    parser.add_argument("--depth", type=int, default=12,
                        help="Stockfish labelling depth (default 12)")
    parser.add_argument("--out-prefix", default="data/nekofish",
                        help="output prefix, e.g. data/nekofish -> "
                             "data/nekofish_train_00000.nkbin")
    parser.add_argument("--min-ply", type=int, default=6,
                        help="skip positions with ply < this (default 6)")
    parser.add_argument("--max-records", type=int, default=None,
                        help="stop after writing this many positions")
    parser.add_argument("--max-games", type=int, default=None,
                        help="stop after converting this many games (smoke runs)")
    parser.add_argument("--shard-max-records", type=int, default=200000,
                        help="records per shard file (default 200000)")
    parser.add_argument("--workdir", default=".",
                        help="directory checked against the 13 GB disk budget")
    parser.add_argument("--label-stride", type=int, default=1,
                        help="label every Nth ply (default 1 = all; 2 halves "
                             "labelling time at some data-density cost)")
    args = parser.parse_args(argv)

    try:
        labeller = StockfishLabeller(args.stockfish, depth=args.depth)
    except (RuntimeError, OSError, ValueError) as exc:
        print(f"pgn_to_nkbin: error: {exc}", file=sys.stderr)
        return 1
    try:
        with open_pgn(args.pgn) as pgn_file:
            stats = convert_stream(
                pgn_file, labeller, args.out_prefix,
                shard_max_records=args.shard_max_records,
                min_ply=args.min_ply,
                max_records=args.max_records,
                max_games=args.max_games,
                workdir=args.workdir,
                label_stride=args.label_stride,
            )
    except (RuntimeError, OSError, ValueError) as exc:
        print(f"pgn_to_nkbin: error: {exc}", file=sys.stderr)
        return 1
    finally:
        labeller.close()
    print(json.dumps(stats))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
