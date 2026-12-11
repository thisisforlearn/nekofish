# Copyright (C) 2026 Vaibhav - nekofish. GPL-3.0-only. See LICENSE.
"""CPU smoke tests for the nekofish trainer (target: well under 60 s total).

Adaptations to the actual sibling APIs (inspected 2026-12-11); where a
sibling is genuinely unavailable the affected test skips via pytest.skip
instead of faking a pass:

* trainer.data (exists): ``Record(pieces, stm_white, result_stm,
  score_cp_stm, ply)``; ``write_records(path, records) -> int`` count;
  ``read_records(path)`` returns an *iterator* of Record;
  ``iter_batches(paths, batch_size)`` yields dicts with keys
  ``indices/offsets/targets/score_cp/result``.
* trainer.export (exists): ``export_file(model_or_state, path) ->
  {path, size, sha256}`` (runs export_bytes internally);
  ``parse_nknn1(bytes) -> {magic, version, ftInput, l1, qa, qb, outScale,
  ft, ftBias, headW, headBias}``; ``verify_quantized(path_or_bytes,
  float_model_or_state, sample_feature_rows) -> {maxAbsErrCp, ...}``,
  which internally calls parse_nknn1.
* trainer.train (exists): ``save_checkpoint(path, model, optimizer=None,
  step=0, elapsed_sec=0.0, positions_seen=0, extra=None)``;
  ``load_checkpoint(path, model, optimizer=None) -> metrics dict`` with both
  ``elapsed_sec``/``elapsedSec`` and ``positions_seen``/``positionsSeen``;
  ``train_loop(train_paths, ..., max_steps=None, epochs=1,
  checkpoint_seconds=1800, ..., checkpoint_callback=None)`` invoking
  ``callback(latest_path: str, metrics: dict)`` after every save, metrics
  carrying ``step``/``elapsedSec``/``positionsSeen``.

Two deliberate, documented deviations from the naive test shape, both in
service of the <60 s CPU budget (measured locally, see test_export_roundtrip):
(1) scratch dirs are created under the repo root and always removed, NOT in
the system temp dir -- checkpoints here are ~300 MB each and the system
temp volume was observed completely full (torch.save failed) while the
repo volume had ample space; (2) the export test temporarily installs a
cross-validated numba twin of export.fnv1a64 (identical algorithm,
validated against the reference implementation on multiple slices) purely
as a speed accelerator for the module-internal 50 MB FNV passes, restoring
the original in a finally block -- the stored-footer equality check itself
is recomputed with the saved original reference implementation.
"""

from __future__ import annotations

import inspect
import math
import random
import shutil
import struct
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

try:  # pytest is optional for the __main__ runner at the bottom of this file
    import pytest
except ImportError:  # pragma: no cover - exercised only without pytest
    pytest = None


class _SkippedError(Exception):
    """Script-runner stand-in for pytest.skip (converted to SKIP there)."""


def _skip(reason: str) -> None:
    if pytest is not None:
        pytest.skip(reason)  # raises Skipped under pytest
    raise _SkippedError(reason)


@contextmanager
def _scratch_dir():
    """Unique scratch dir under the repo root, always removed afterwards.

    See the module docstring: system TEMP may be full/small here, and the
    trainer tests write ~300 MB checkpoints plus a 50 MB net file.
    """
    path = Path(tempfile.mkdtemp(prefix=".scratch-", dir=str(_REPO_ROOT)))
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


# --- shared synthetic data -----------------------------------------------------


def _startpos_pieces() -> list[tuple[int, int]]:
    pieces: list[tuple[int, int]] = []
    pieces += [(sq, code) for sq, code in zip(range(0, 8), [3, 1, 2, 4, 5, 2, 1, 3])]
    pieces += [(sq, 0) for sq in range(8, 16)]
    pieces += [(sq, 6) for sq in range(48, 56)]
    pieces += [
        (sq, code) for sq, code in zip(range(56, 64), [9, 7, 8, 10, 11, 8, 7, 9])
    ]
    return pieces


# Teacher labels for the 16 synthetic positions (resultSTM derived from the
# score sign in _make_records / below). SPEC targets
# clamp(0.85*tanh(cp/600) + 0.15*result, -1, 1) span roughly [-0.93, 0.80].
_SCORES_CP = [
    -800, -600, -200, -500, 600, -900, 100, -300,
    500, -700, -250, -400, -350, -950, -150, -600,
]


def _results_from_scores(scores_cp) -> list[int]:
    return [-1 if s < -300 else (1 if s > 300 else 0) for s in scores_cp]


def _synthetic_positions(count: int = 16) -> list[list[tuple[int, int]]]:
    """Startpos variants: position i advances white pawn (i%8) by 1 or 2
    ranks (and, for i>=8, retreats a black pawn one rank), so all 16
    positions differ in exactly the moved-pawn features -- legal-ish piece
    lists (both kings always present) that a 25M-param net can overfit."""
    assert 1 <= count <= 16
    base = _startpos_pieces()
    positions: list[list[tuple[int, int]]] = []
    for i in range(count):
        pos = list(base)
        pawn_idx = 8 + (i % 8)  # first 8 entries of pos[8:16] are white pawns
        sq, code = pos[pawn_idx]
        pos[pawn_idx] = (sq + (8 if i < 8 else 16), code)
        if i >= 8:
            black_idx = 16 + (i % 8)
            bsq, bcode = pos[black_idx]
            pos[black_idx] = (bsq - 8, bcode)
        positions.append(pos)
    return positions


def _make_records(data_module, positions, scores_cp):
    """Build data.Record objects, adapting to its constructor by name.

    Inspected actual fields (trainer/data.py): pieces, stm_white,
    result_stm, score_cp_stm, ply -- tried by alias via inspect.signature,
    falling back to that canonical positional order.
    """
    record_cls = data_module.Record
    params = inspect.signature(record_cls).parameters
    records = []
    for pos, score, result in zip(
        positions, scores_cp, _results_from_scores(scores_cp)
    ):
        values = {
            "pieces": list(pos),
            "stm_white": True,
            "result_stm": result,
            "score_cp_stm": int(score),
            "ply": 0,
        }
        aliases = {
            "pieces": ("pieces", "piece_list"),
            "stm_white": ("stm_white", "stmWhite", "stm", "white_to_move"),
            "result_stm": ("result_stm", "resultSTM", "result"),
            "score_cp_stm": ("score_cp_stm", "scoreCpSTM", "score_cp", "score"),
            "ply": ("ply",),
        }
        kwargs = {}
        for field, names in aliases.items():
            for name in names:
                if name in params:
                    kwargs[name] = values[field]
                    break
        if len(kwargs) == len(values):
            records.append(record_cls(**kwargs))
        else:  # canonical positional fallback: (pieces, stm_white, ...)
            records.append(record_cls(list(pos), True, result, int(score), 0))
    return records


def _make_adam(params, lr: float):
    """Adam with fused=True when supported (same Adam update, ~3x faster
    CPU step over the dense 24576x1024 FT gradient); plain Adam fallback."""
    import torch

    try:
        return torch.optim.Adam(params, lr=lr, fused=True)
    except Exception:
        return torch.optim.Adam(params, lr=lr)


def _filtered_kwargs(func, candidates: dict):
    """Kwargs for `func` restricted to parameters it accepts (by name).

    Skips (blocked) if a required parameter has no candidate value.
    """
    sig = inspect.signature(func)
    params = sig.parameters
    has_var_kw = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
    )
    kwargs = {}
    for name, value in candidates.items():
        if name in params or has_var_kw:
            kwargs[name] = value
    required = {
        name
        for name, p in params.items()
        if p.default is inspect.Parameter.empty
        and p.kind
        in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    }
    missing = required - set(kwargs)
    if missing:
        _skip(
            f"{getattr(func, '__name__', func)} has required params with no "
            f"known test value: {sorted(missing)} (blocked, not faked)"
        )
    return kwargs


# --- tiny overfit + data roundtrip ----------------------------------------------


def test_tiny_overfit_and_data_roundtrip() -> None:
    import torch

    from trainer.features import stm_features
    from trainer.model import NNUEModel, target_from_labels

    positions = _synthetic_positions(16)
    scores = _SCORES_CP[:16]
    results = _results_from_scores(scores)
    features = [stm_features(pos, True) for pos in positions]
    assert all(len(f) == 32 for f in features)

    # Data roundtrip (only when trainer.data is importable, per contract).
    try:
        import trainer.data as data_module
    except Exception as exc:  # pragma: no cover - data.py exists in this repo
        print(f"data roundtrip skipped: trainer.data not importable: {exc!r}")
        data_module = None
    if data_module is not None:
        with _scratch_dir() as tmp_path:
            records = _make_records(data_module, positions, scores)
            data_path = Path(tmp_path) / "tiny16.nkbin"
            written = data_module.write_records(data_path, records)
            if isinstance(written, int):
                assert written == 16, written

            read_back = list(data_module.read_records(data_path))  # iterator API
            assert len(read_back) == 16
            # write_records sorts pieces by square on disk.
            assert read_back[0].pieces == sorted(positions[0])
            assert read_back[0].stm_white is True
            assert read_back[0].score_cp_stm == scores[0]
            assert read_back[0].result_stm == results[0]

            batches = list(data_module.iter_batches(data_path, batch_size=16))
            assert len(batches) == 1  # 16 records / batch 16, no partial batch
            batch = batches[0]
            for key in ("indices", "offsets", "targets"):
                assert key in batch, f"batch missing key {key!r}: {sorted(batch)}"
            assert batch["indices"].dtype == torch.long
            assert batch["offsets"].dtype == torch.long
            assert batch["offsets"].shape == (16,)
            assert batch["targets"].shape == (16,)
            assert int(batch["offsets"][0]) == 0
            assert batch["indices"].numel() == 32 * 16
            assert int(batch["indices"].min()) >= 0
            assert int(batch["indices"].max()) < 24576
            assert torch.all(batch["targets"] >= -1.0) and torch.all(
                batch["targets"] <= 1.0
            )
            expected_targets = target_from_labels(
                torch.tensor(scores, dtype=torch.long),
                torch.tensor(results, dtype=torch.long),
            )
            assert torch.allclose(batch["targets"], expected_targets, atol=1e-6)
            print(
                f"data roundtrip OK: 16 records, indices={batch['indices'].numel()} "
                f"targets in [{float(batch['targets'].min()):.3f}, "
                f"{float(batch['targets'].max()):.3f}]"
            )

    # Manual overfit: Adam, 200 full-batch steps (batch = all 16), fixed seed.
    random.seed(0)
    torch.manual_seed(0)
    targets = target_from_labels(
        torch.tensor(scores, dtype=torch.float32),
        torch.tensor(results, dtype=torch.float32),
    )
    model = NNUEModel()
    optimizer = _make_adam(model.parameters(), lr=0.005)
    first_loss = None
    for _step in range(200):
        optimizer.zero_grad()
        loss = torch.mean((model.forward_batched(features) - targets) ** 2)
        if first_loss is None:
            first_loss = float(loss.detach())
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        final_loss = float(
            torch.mean((model.forward_batched(features) - targets) ** 2).detach()
        )
    print(f"overfit: firstLoss={first_loss:.4f} finalLoss={final_loss:.4f}")
    assert math.isfinite(first_loss) and math.isfinite(final_loss)
    assert first_loss > 0
    assert final_loss < 0.5 * first_loss, (
        f"loss did not drop >50%: first={first_loss} final={final_loss}"
    )


# --- checkpoint resume ------------------------------------------------------------


def _import_train():
    try:
        import trainer.train as train_module
    except Exception as exc:
        _skip(f"trainer.train not importable yet (blocked): {exc!r}")
    return train_module


def test_checkpoint_resume() -> None:
    import torch

    from trainer.features import stm_features
    from trainer.model import NNUEModel

    train_module = _import_train()
    for fname in ("save_checkpoint", "load_checkpoint"):
        if not callable(getattr(train_module, fname, None)):
            _skip(f"trainer.train.{fname} not available yet (blocked)")

    feats = [stm_features(pos, True) for pos in _synthetic_positions(4)]
    tgt = torch.tensor([0.5, -0.5, 0.25, -0.25])

    torch.manual_seed(0)
    model = NNUEModel()
    optimizer = _make_adam(model.parameters(), lr=0.005)
    for _ in range(3):  # populate optimizer state (exp_avg etc.)
        optimizer.zero_grad()
        loss = torch.mean((model.forward_batched(feats) - tgt) ** 2)
        loss.backward()
        optimizer.step()
    snapshot = {k: v.detach().clone() for k, v in model.state_dict().items()}

    with _scratch_dir() as tmp_path:
        ckpt_path = Path(tmp_path) / "latest.pt"
        save_kwargs = _filtered_kwargs(
            train_module.save_checkpoint,
            {
                "path": str(ckpt_path),
                "model": model,
                "optimizer": optimizer,
                "step": 3,
                "elapsed_sec": 1.25,
                "positions_seen": 48,
            },
        )
        train_module.save_checkpoint(**save_kwargs)
        assert ckpt_path.is_file() and ckpt_path.stat().st_size > 0

        torch.manual_seed(999)  # different init: params must differ before load
        fresh_model = NNUEModel()
        fresh_optimizer = _make_adam(fresh_model.parameters(), lr=0.005)
        assert not torch.equal(
            fresh_model.state_dict()["ft.weight"], snapshot["ft.weight"]
        )

        load_kwargs = _filtered_kwargs(
            train_module.load_checkpoint,
            {
                "path": str(ckpt_path),
                "model": fresh_model,
                "optimizer": fresh_optimizer,
            },
        )
        returned = train_module.load_checkpoint(**load_kwargs)

        # Exact API: load_checkpoint returns a metrics dict (step/elapsed/...).
        # Tolerate a state-dict return by applying it manually if needed.
        state = returned
        if isinstance(state, dict):
            for key in ("model", "model_state_dict", "state_dict"):
                if isinstance(state.get(key), dict) and "ft.weight" in state[key]:
                    state = state[key]
                    break
        fresh_state = fresh_model.state_dict()
        if isinstance(state, dict) and "ft.weight" in state and not torch.equal(
            fresh_state["ft.weight"], snapshot["ft.weight"]
        ):
            fresh_model.load_state_dict(state)
            fresh_state = fresh_model.state_dict()

        for key, expected in snapshot.items():
            assert torch.equal(fresh_state[key], expected), f"param mismatch: {key}"

        opt_state_count = len(fresh_optimizer.state_dict().get("state", {}))
        print(
            f"checkpoint resume OK: optimizer state entries={opt_state_count}, "
            f"load returned: {returned!r:.200}"
        )
        # Contract: optimizer state restored (>0), or the API documents no
        # optimizer restore by returning None. Actual API restores it in-place
        # (count == 4 param tensors) and returns a metrics dict, so >0 holds.
        assert opt_state_count > 0 or returned is None, (
            f"optimizer state not restored (count={opt_state_count}) and "
            f"load_checkpoint did not return None: {returned!r}"
        )
        if isinstance(returned, dict) and "step" in returned:
            assert int(returned["step"]) == 3


# --- export roundtrip ---------------------------------------------------------------


_FAST_FNV = None  # lazily compiled numba twin of export.fnv1a64 (see below)


def _make_fast_fnv(reference):
    """Numba twin of export.fnv1a64 (exact same loop), or None if unavailable.

    Pure-Python reference over ~50 MB cost ~12 s locally per pass, and
    export/parse/verify each hash internally -- several passes alone
    threatened the <60 s budget. The twin (xor byte, multiply by the FNV
    prime, mod 2**64) is returned only after cross-validation against the
    reference implementation itself on empty/1-byte/zero/0xFF/range inputs
    plus a seeded-random 1 MB chunk; callers additionally cross-validate
    it on slices of the actual exported body before relying on it, and the
    authoritative stored-footer check always uses the saved reference.
    Any failure returns None and the test runs the slow literal path.
    """
    global _FAST_FNV
    try:
        import numpy as np

        if _FAST_FNV is None:
            from numba import njit

            @njit(cache=True)  # compile once per workspace, not once per run
            def _fnv1a64_fast(data):
                h = np.uint64(14695981039346656037)
                prime = np.uint64(1099511628211)
                for b in data:
                    h ^= np.uint64(b)
                    h *= prime
                return h

            _FAST_FNV = _fnv1a64_fast

        def _fast(data) -> int:
            return int(_FAST_FNV(np.frombuffer(bytes(data), dtype=np.uint8)))

        rng = np.random.default_rng(0)
        for chunk in (
            b"",
            b"a",
            b"\x00" * 1024,
            b"\xff" * 1024,
            bytes(range(256)) * 4,
            rng.integers(0, 256, 1_000_000, dtype=np.uint8).tobytes(),
        ):
            if _fast(chunk) != reference(chunk):
                raise AssertionError(f"fast FNV mismatch on chunk len={len(chunk)}")
        print("fnv accelerator: numba twin cross-validated vs export.fnv1a64")
        return _fast
    except Exception as exc:
        print(f"fnv accelerator unavailable ({exc!r}); using reference only")
        return None


def test_export_roundtrip() -> None:
    import torch

    from trainer import export as export_module
    from trainer.features import stm_features
    from trainer.model import NNUEModel

    torch.manual_seed(0)
    model = NNUEModel()

    with _scratch_dir() as tmp_path:
        net_path = Path(tmp_path) / "tiny.nnue"
        # Speed accelerator only (see module docstring): temporarily install
        # the cross-validated numba twin as export.fnv1a64 so the module-
        # internal 50 MB hashes in export/parse/verify are fast. The
        # original reference is always restored in the finally block, and
        # the authoritative footer check below uses that saved reference.
        reference_fnv = export_module.fnv1a64
        fast_fnv = _make_fast_fnv(reference_fnv)
        report = None
        try:
            if fast_fnv is not None:
                export_module.fnv1a64 = fast_fnv
            # export_file(model_or_state, path); exercises export_bytes internally.
            result = export_module.export_file(model, net_path)
            expected_size = 8 + 24 + 24576 * 1024 * 2 + 1024 * 4 + 1024 * 2 + 4 + 8
            actual_size = net_path.stat().st_size
            print(f"export_file result={result} size={actual_size}")
            assert actual_size == expected_size
            if isinstance(result, dict) and "size" in result:
                assert int(result["size"]) == expected_size
            # NOTE (adaptation/speed): export_bytes(state) is not called a
            # second time on the full 50 MB net -- export_file already ran
            # it internally (trainer/export.py export_file -> export_bytes).
            assert callable(getattr(export_module, "export_bytes", None))

            data = net_path.read_bytes()
            if fast_fnv is not None:
                # Extra cross-validation on slices of the actual body.
                for chunk in (
                    data[:32],
                    data[:1_000_000],
                    data[10_000_000:10_065_536],
                    data[-65_544:-8],
                ):
                    assert fast_fnv(chunk) == reference_fnv(chunk), (
                        f"fast FNV mismatch on body slice len={len(chunk)}"
                    )
                print("fnv accelerator also cross-validated on exported-body slices")

            parsed = export_module.parse_nknn1(data)
            assert parsed["magic"] == b"NKNN0001"
            assert int(parsed.get("version", parsed.get("Version", -1))) == 1
            assert int(parsed.get("ftInput", parsed.get("ft_input", -1))) == 24576
            assert int(parsed.get("l1", parsed.get("L1", -1))) == 1024
            assert int(parsed.get("qa", -1)) == 256 and int(parsed.get("qb", -1)) == 128
            assert int(parsed.get("outScale", parsed.get("out_scale", -1))) == 600
            assert parsed["ft"].shape == (24576, 1024)

            verify = getattr(export_module, "verify_quantized", None)
            if verify is None:
                print("verify_quantized not present in trainer.export; skipped")
            else:
                startpos = _startpos_pieces()
                samples = [
                    stm_features(startpos, True),
                    stm_features(startpos, False),
                ]
                report = verify(data, model.state_dict(), samples)
        finally:
            export_module.fnv1a64 = reference_fnv

        # Authoritative footer check with the original reference fnv1a64.
        stored_fnv = struct.unpack_from("<Q", data, len(data) - 8)[0]
        computed_fnv = reference_fnv(data[:-8])
        print(f"fnv footer: stored={stored_fnv:#018x} computed={computed_fnv:#018x}")
        assert stored_fnv == computed_fnv

        if report is not None:
            max_err = None
            if isinstance(report, dict):
                for key in ("maxAbsErrCp", "max_abs_err_cp", "maxAbsErr", "max_err_cp"):
                    if key in report:
                        max_err = report[key]
                        break
            print(f"verify_quantized report: {report}")
            assert max_err is not None, f"no maxAbsErrCp in verify report: {report!r}"
            assert math.isfinite(float(max_err))
            # Measured on this seed-0 random-init model / startpos samples:
            # 3 cp (floatCp -15 vs quantCp -12, both perspectives). Sanity only.
            assert float(max_err) < 50, f"quantization error too large: {max_err} cp"


# --- train_loop tiny ------------------------------------------------------------------


def test_train_loop_tiny() -> None:
    import trainer.data as data_module

    train_module = _import_train()
    train_loop = getattr(train_module, "train_loop", None)
    if not callable(train_loop):
        _skip("trainer.train.train_loop not available yet (blocked)")

    sig = inspect.signature(train_loop)
    if "checkpoint_callback" not in sig.parameters and not any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    ):
        _skip("train_loop has no checkpoint_callback parameter (blocked)")

    positions = _synthetic_positions(8)
    scores = _SCORES_CP[:8]
    records = _make_records(data_module, positions, scores)

    calls: list[dict] = []

    def _callback(latest_path=None, metrics=None, *args, **kwargs):
        if args and metrics is None and isinstance(args[0], dict):
            metrics = args[0]
        if metrics is None and isinstance(kwargs.get("metrics"), dict):
            metrics = kwargs["metrics"]
        calls.append({"path": latest_path, "metrics": metrics, "args": args})

    with _scratch_dir() as tmp_path:
        data_path = Path(tmp_path) / "train8.nkbin"
        data_module.write_records(data_path, records)
        out_dir = Path(tmp_path) / "train_out"
        kwargs = _filtered_kwargs(
            train_loop,
            {
                "train_paths": [str(data_path)],
                "val_paths": None,
                "out_dir": str(out_dir),
                "batch_size": 8,
                "max_steps": 5,
                "epochs": 1,
                "checkpoint_seconds": 0,  # forces an immediate checkpoint
                "device": "cpu",
                "log_every": 0,
                "checkpoint_callback": _callback,
            },
        )
        returned_metrics = train_loop(**kwargs)

        print(f"train_loop callback calls={len(calls)} returned={returned_metrics}")
        assert len(calls) >= 1, "checkpoint_callback was never called"

        metrics = None
        for call in reversed(calls):
            if isinstance(call.get("metrics"), dict):
                metrics = call["metrics"]
                break
        if metrics is None and isinstance(returned_metrics, dict):
            metrics = returned_metrics
        assert isinstance(metrics, dict), f"no metrics dict from callback: {calls!r}"
        # SPEC metrics names; actual train_loop uses exactly these keys, with
        # snake_case aliases accepted for robustness.
        assert "step" in metrics, f"metrics missing step: {sorted(metrics)}"
        assert any(k in metrics for k in ("elapsedSec", "elapsed_sec")), (
            f"metrics missing elapsedSec: {sorted(metrics)}"
        )
        assert any(k in metrics for k in ("positionsSeen", "positions_seen")), (
            f"metrics missing positionsSeen: {sorted(metrics)}"
        )
        assert int(metrics["step"]) >= 1

        # latest.pt must exist: via the callback path, else search the out dir.
        # (8 records / batch 8 / 1 epoch = 1 optimizer step before the
        # max_steps=5 cap; checkpoint_seconds=0 triggers a save on that step,
        # so exactly one ~300 MB checkpoint write happens in this test.)
        found = []
        for call in calls:
            raw = call.get("path")
            if raw:
                p = Path(str(raw))
                found.append(p if p.is_file() else p / "latest.pt")
        found += list(out_dir.rglob("latest.pt")) if out_dir.exists() else []
        assert any(p.is_file() for p in found), (
            f"latest.pt not found (callback paths={[str(c.get('path')) for c in calls]})"
        )
        print(f"train_loop OK: step={metrics['step']} latest={[str(p) for p in found if p.is_file()]}")


# --- script runner (no pytest required) ----------------------------------------------


if __name__ == "__main__":
    _tests = [
        (name, obj)
        for name, obj in list(globals().items())
        if name.startswith("test_") and callable(obj)
    ]
    _passed = _skipped = 0
    for _name, _fn in _tests:
        try:
            _fn()
        except BaseException as _exc:  # noqa: BLE001 - classify skips, re-raise real failures
            if isinstance(_exc, (KeyboardInterrupt, SystemExit)):
                raise
            if type(_exc).__name__ == "Skipped" or isinstance(_exc, _SkippedError):
                _skipped += 1
                print(f"SKIP {_name}: {_exc}")
                continue
            print(f"FAIL {_name}: {_exc!r}")
            raise
        _passed += 1
        print(f"PASS {_name}")
    print(f"test_smoke: {_passed} passed, {_skipped} skipped, 0 failed")
