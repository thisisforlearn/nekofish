# Copyright (C) 2026 Vaibhav - nekofish. GPL-3.0-only. See LICENSE.
"""PyTorch training loop for the nekofish NNUE trainer.

Contracts (docs/SPEC.md): checkpoint dict saved with ``torch.save`` as
``{model, optimizer, step, elapsed_sec, positions_seen, extra}`` (model
state unwrapped from DataParallel), AdamW + manual cosine LR, MSE loss,
gradient clipping, an EMA loss log line, a tqdm progress bar (or a manual
stderr bar when tqdm is unavailable -- never both), periodic checkpoints
with rotation keeping the latest two local checkpoints, held-out
validation loss, signal-safe shutdown with a final checkpoint, resume,
and the hard disk budget from ``trainer.data``.

``trainer.export`` and ``trainer.checkpoint_hf`` are imported lazily
inside functions only: this module must be importable and trainable
without them (the notebook wires the HF upload callback in ``main``).
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import hashlib
import importlib
import inspect
import math
import os
import random
import signal
import sys
import threading
import time
import traceback
from pathlib import Path

import torch
import torch.nn.functional as F

# --- sys.path bootstrap for direct script runs (`python trainer/train.py`)
if __package__ in (None, ""):
    _ROOT_DIR = Path(__file__).resolve().parent.parent
    if str(_ROOT_DIR) not in sys.path:
        sys.path.insert(0, str(_ROOT_DIR))

# --- sibling imports: relative, then absolute, then bare (script fallback)
try:
    from .model import NNUEModel
except ImportError:
    try:
        from trainer.model import NNUEModel
    except ImportError:
        try:
            from model import NNUEModel  # type: ignore[no-redef]
        except Exception:
            NNUEModel = None  # type: ignore[assignment]

try:
    from .data import assert_within_budget
    from .data import iter_batches
except ImportError:
    try:
        from trainer.data import assert_within_budget
        from trainer.data import iter_batches
    except ImportError:
        try:
            from data import assert_within_budget  # type: ignore[no-redef]
            from data import iter_batches  # type: ignore[no-redef]
        except Exception:
            assert_within_budget = None  # type: ignore[assignment]
            iter_batches = None  # type: ignore[assignment]

__all__ = [
    "NNUEModel",
    "iter_batches",
    "assert_within_budget",
    "save_checkpoint",
    "load_checkpoint",
    "cosine_lr",
    "estimate_total_steps",
    "train_loop",
    "main",
]

DEFAULT_MAX_STEPS = 100000
_RECORD_SIZE = 72
_EMA_DECAY = 0.98

# Remember the objects imported above so train_loop can honour a
# monkeypatch applied either here (trainer.train.X) or in the defining
# sibling module (trainer.model.X / trainer.data.X).
_ORIGINALS = {
    "NNUEModel": NNUEModel,
    "iter_batches": iter_batches,
    "assert_within_budget": assert_within_budget,
}

# The live (unwrapped) model of the most recent train_loop call. main()
# uses this for --export-final / the HF callback, which need a model
# reference that the (path, metrics) callback signature does not carry.
_LAST_MODEL_REF: dict = {}


def _try_import_sibling(short_name: str):
    """Import a trainer sibling module by relative/absolute/bare name."""
    attempts = []
    if __package__:
        attempts.append((f".{short_name}", __package__))
    attempts.append((f"trainer.{short_name}", None))
    attempts.append((short_name, None))
    for name, package in attempts:
        try:
            return importlib.import_module(name, package)
        except Exception:
            continue
    return None


def _resolve_sibling(global_name: str, module_short: str, attr_name: str):
    """Resolve NNUEModel/iter_batches/assert_within_budget at call time.

    Prefers a monkeypatch installed on this module, then one installed
    on the defining sibling module, then the object imported at load.
    """
    original = _ORIGINALS.get(global_name)
    current = globals().get(global_name)
    if current is not None and current is not original:
        return current
    module = _try_import_sibling(module_short)
    if module is not None:
        attr = getattr(module, attr_name, None)
        if attr is not None and attr is not original:
            return attr
        if attr is not None:
            return attr
    return current


def _unwrap_model(model):
    """Return the DataParallel-unwrapped module (``model.module``)."""
    return getattr(model, "module", model)


def _model_device(model) -> torch.device:
    try:
        return next(model.parameters()).device
    except Exception:
        try:
            return next(model.buffers()).device
        except Exception:
            return torch.device("cpu")


def _redact_secrets(text: str) -> str:
    """Replace the HF token (if set in env) in any text about to print."""
    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACEHUB_API_TOKEN")
    if tok:
        text = text.replace(tok, "***")
    return text


def _print_redacted_traceback() -> None:
    """Audit H2: traceback.print_exc() bypasses redaction (frames print
    local values / exception messages unsanitized) -- always route
    through here so a token can never reach notebook logs via stderr."""
    print(_redact_secrets(traceback.format_exc()), file=sys.stderr, flush=True)


def _load_checkpoint_dict(path, map_location) -> dict:
    # Audit C1 (tools): weights_only=True -- a downloaded latest.pt must
    # never get code execution via pickle in the Kaggle kernel (which
    # holds the HF_TOKEN secret). Our checkpoint dicts contain only
    # tensors + primitives, which weights_only loads fine.
    try:
        data = torch.load(path, map_location=map_location, weights_only=True)
    except TypeError as exc:
        # Audit R2: fall back to pickle ONLY when the kwarg itself is
        # unsupported (old torch). A TypeError from the restricted
        # unpickler on a crafted file must NOT downgrade to full pickle
        # execution in a kernel holding the HF token -- re-raise.
        if "weights_only" not in str(exc):
            raise
        print(
            "WARNING: torch lacks weights_only; loading checkpoint with "
            "pickle (only resume from checkpoints YOU uploaded)",
            flush=True,
        )
        data = torch.load(path, map_location=map_location, weights_only=False)
    if not isinstance(data, dict):
        raise TypeError(f"checkpoint at {path} is not a dict, got {type(data).__name__}")
    return data


# --- checkpoint save/load ---------------------------------------------------


def save_checkpoint(path, model, optimizer=None, step: int = 0,
                    elapsed_sec: float = 0.0, positions_seen: int = 0,
                    extra: dict | None = None) -> None:
    """Save a full resume checkpoint with ``torch.save``.

    The saved dict is ``{model, optimizer, step, elapsed_sec,
    positions_seen, extra}`` where ``model`` is the *unwrapped* state
    dict (``getattr(model, 'module', model).state_dict()``), so a
    DataParallel-wrapped training model checkpoints identically to a
    bare one. Parent directories are created as needed.
    """
    payload = {
        "model": _unwrap_model(model).state_dict(),
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "step": int(step),
        "elapsed_sec": float(elapsed_sec),
        "positions_seen": int(positions_seen),
        "extra": extra,
    }
    out_path = Path(path)
    if str(out_path.parent) not in ("", "."):
        out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, str(out_path))


def load_checkpoint(path, model, optimizer=None) -> dict:
    """Load a checkpoint saved by :func:`save_checkpoint` into ``model``.

    Weights (and optimizer state, when ``optimizer`` is given) are
    loaded with ``map_location`` set to the model's device. ``module.``
    prefixes are added/removed as needed to match a DataParallel-wrapped
    vs bare target model. Returns a metrics dict with ``step``,
    ``elapsed_sec``/``elapsedSec``, ``positions_seen``/``positionsSeen``
    and ``extra`` (plus any extra keys stored in the checkpoint).
    """
    device = _model_device(model)
    ckpt = _load_checkpoint_dict(path, map_location=device)

    state = ckpt.get("model", ckpt if "optimizer" not in ckpt else None)
    if state is None:
        raise KeyError(f"checkpoint {path} has no 'model' entry")
    if isinstance(state, dict) and state:
        wrapped = hasattr(model, "module")
        # Audit LOW: normalize MIXED prefixes key-by-key (was all-or-nothing).
        state = {
            (str(k)[len("module."):] if str(k).startswith("module.") else str(k)): v
            for k, v in state.items()
        }
        if wrapped:
            state = {f"module.{k}": v for k, v in state.items()}
    model.load_state_dict(state)
    if optimizer is not None and ckpt.get("optimizer") is not None:
        optimizer.load_state_dict(ckpt["optimizer"])

    elapsed = ckpt.get("elapsed_sec", ckpt.get("elapsedSec", 0.0))
    positions_seen = ckpt.get("positions_seen", ckpt.get("positionsSeen", 0))
    extra = ckpt.get("extra")
    metrics = {
        "step": int(ckpt.get("step", 0)),
        "elapsed_sec": float(elapsed),
        "elapsedSec": float(elapsed),
        "positions_seen": int(positions_seen),
        "positionsSeen": int(positions_seen),
        "extra": extra,
        "path": str(path),
    }
    if isinstance(extra, dict):
        for key, value in extra.items():
            metrics.setdefault(key, value)
    for key, value in ckpt.items():
        if key not in ("model", "optimizer"):
            metrics.setdefault(key, value)
    return metrics


# --- LR schedule / step estimation -----------------------------------------


def cosine_lr(step: int, lr: float, min_lr: float, max_steps: int) -> float:
    """Cosine LR at ``step``: min_lr + 0.5*(lr-min_lr)*(1+cos(pi*step/max))."""
    if not max_steps or int(max_steps) <= 0:
        return float(lr)
    frac = min(1.0, max(0.0, float(step) / float(max_steps)))
    return float(min_lr + 0.5 * (lr - min_lr) * (1.0 + math.cos(math.pi * frac)))


def _as_path_list(paths) -> list:
    if paths is None:
        return []
    if isinstance(paths, (str, os.PathLike)):
        return [paths]
    return list(paths)


def estimate_total_steps(train_paths, epochs: int = 1, batch_size: int = 2048) -> int:
    """Estimate total optimizer steps from input file sizes.

    ``epochs * sum((size-64)//72 for p in paths) / batch_size`` -- the
    64-byte header is excluded per file (audit M1: ignoring it inflated
    small-shard estimates ~2x). FAILS LOUDLY (audit M1/C2): no paths, a
    missing file, or zero records raise instead of silently falling
    back to a 100k denominator that would disable LR decay forever.
    """
    paths = _as_path_list(train_paths)
    if not paths:
        raise ValueError("estimate_total_steps: no training paths given")
    if int(epochs) <= 0 or int(batch_size) <= 0:
        raise ValueError("epochs and batch_size must be positive")
    total_records = 0
    for p in paths:
        try:
            size = os.path.getsize(p)
        except OSError as exc:
            raise FileNotFoundError(
                f"training file not found for step estimation: {p}"
            ) from exc
        total_records += max(0, (size - 64) // _RECORD_SIZE)
    if total_records <= 0:
        raise ValueError(f"training files contain no records: {paths}")
    return max(1, int(math.ceil(int(epochs) * total_records / int(batch_size))))


def _print_gpu_names() -> None:
    """Print each CUDA device name (the Kaggle check cell relies on this)."""
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            try:
                name = torch.cuda.get_device_name(i)
            except Exception as exc:  # pragma: no cover - defensive
                name = f"<unknown: {exc}>"
            print(f"GPU {i}: {name}", flush=True)
    else:
        print("GPU: none (CUDA not available)", flush=True)


@contextlib.contextmanager
def _autocast_context(device: torch.device):
    """bf16 autocast on CUDA where supported, else fp32 (nullcontext)."""
    if device.type == "cuda":
        try:
            supported = torch.cuda.is_bf16_supported()
        except Exception:
            supported = False
        if supported:
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                yield
            return
    with contextlib.nullcontext():
        yield


# --- disk budget / rotation --------------------------------------------------


def _prune_local_exports(out_dir, keep: int = 2) -> int:
    """Delete old locally-exported step_*.nnue nets beyond the newest
    ``keep`` (HF retains every step forever; local copies are scratch).
    Only files matching OUR export naming are ever touched (audit H2)."""
    out = Path(out_dir)
    if not out.is_dir():
        return 0
    exports = sorted(
        (p for p in out.iterdir()
         if p.is_file() and p.name.startswith("step_") and p.name.endswith(".nnue")),
        key=lambda p: p.stat().st_mtime_ns,
    )
    deleted = 0
    for p in exports[: max(0, len(exports) - int(keep))]:
        try:
            p.unlink()
            deleted += 1
            print(f"disk budget: deleted old local export {p}", flush=True)
        except OSError as exc:
            print(f"WARNING: could not delete old export {p}: {exc}", flush=True)
    return deleted


def _prune_old_checkpoint_backups(out_dir) -> int:
    """Delete OUR stale checkpoint temps (step_*.pt*.tmp) only -- never
    unrelated user .pt files (audit H2). Returns count."""
    out = Path(out_dir)
    if not out.is_dir():
        return 0
    keep = {"latest.pt", "prev.pt"}
    candidates = [
        p for p in out.iterdir()
        if p.is_file() and p.name not in keep
        and p.name.startswith("step_")
        and (p.suffix == ".pt" or p.name.endswith(".pt.tmp") or p.suffix == ".bak")
    ]
    try:
        candidates.sort(key=lambda p: p.stat().st_mtime)
    except OSError:
        pass
    deleted = 0
    for p in candidates:
        try:
            p.unlink()
            deleted += 1
            print(f"disk budget: deleted old checkpoint backup {p}", flush=True)
        except OSError as exc:
            print(f"WARNING: could not delete old checkpoint backup {p}: {exc}", flush=True)
    return deleted


def _enforce_budget_before_save(out_dir, budget_root=None) -> None:
    """Hard-budget check before a checkpoint save (docs/SPEC.md, audit H2).

    The budget root defaults to ``out_dir`` (notebook passes the whole
    Kaggle working dir). Over-budget: prune ONLY our own stale files
    (old step exports beyond newest 2, our checkpoint temps), re-check,
    and if STILL over, RAISE -- the <13 GB budget is hard; a save that
    would breach it fails loudly instead of silently growing the disk.
    The previous latest.pt on disk/HF remains intact for resume.
    """
    root = str(budget_root) if budget_root is not None else str(out_dir)
    assert_fn = _resolve_sibling("assert_within_budget", "data", "assert_within_budget")
    if assert_fn is None:
        return
    # Audit M6 (R2): reserve the INCOMING checkpoint too (tmp write +
    # rotation peak is roughly 2x the current latest.pt size), not just
    # current usage -- a save starting 1 MB under the limit must fail
    # BEFORE writing, not breach mid-save.
    _latest = Path(out_dir) / "latest.pt"
    try:
        _incoming = 2 * _latest.stat().st_size if _latest.is_file() else 400_000_000
    except OSError:
        _incoming = 400_000_000
    usage_fn = _resolve_sibling("disk_usage_bytes", "data", "disk_usage_bytes")
    def _projected_ok() -> bool:
        if usage_fn is None:
            return True
        try:
            return int(usage_fn(root)) + int(_incoming) <= 13_000_000_000
        except Exception:
            return True
    try:
        assert_fn(root)
        if _projected_ok():
            return
        print("WARNING: disk budget would be exceeded by incoming checkpoint", flush=True)
    except RuntimeError as exc:
        print(f"WARNING: disk budget exceeded before checkpoint save: {exc}", flush=True)
    _prune_local_exports(out_dir, keep=2)
    _prune_old_checkpoint_backups(out_dir)
    assert_fn(root)  # raises DiskBudgetError (RuntimeError) if still over
    if not _projected_ok():
        raise RuntimeError(
            "disk budget exceeded: projected usage with incoming "
            f"checkpoint (~{int(_incoming)} bytes reserve) exceeds 13 GB; "
            "refusing save (previous latest.pt intact)"
        )


def _rotate_latest(out_dir) -> None:
    """Rotate latest.pt -> prev.pt (keeping at most 2 local checkpoints)."""
    latest = Path(out_dir) / "latest.pt"
    prev = Path(out_dir) / "prev.pt"
    if latest.is_file():
        os.replace(latest, prev)


# --- training loop ------------------------------------------------------------


class _StopFlag:
    __slots__ = ("stop",)

    def __init__(self) -> None:
        self.stop = False


def _manual_bar(step: int, total: int) -> str:
    width = 30
    frac = 0.0 if not total else min(1.0, max(0.0, step / float(total)))
    filled = int(frac * width)
    bar = "#" * filled + "-" * (width - filled)
    return f"\r[{bar}] step {step}/{total} ({frac * 100:.1f}%)"


def _batch_targets(batch: dict, device: torch.device) -> torch.Tensor:
    if "targets" in batch and batch["targets"] is not None:
        return batch["targets"].to(device, non_blocking=device.type == "cuda").float().view(-1)
    # Fallback for batches carrying labels instead of precomputed targets:
    # SPEC target t = clamp(0.85*tanh(cp/600) + 0.15*result, -1, 1).
    cp = batch["score_cp"].to(device, non_blocking=device.type == "cuda").float()
    result = batch["result"].to(device, non_blocking=device.type == "cuda").float()
    return torch.clamp(0.85 * torch.tanh(cp / 600.0) + 0.15 * result, -1.0, 1.0).view(-1)


def train_loop(train_paths, val_paths=None, out_dir='.', batch_size=2048, lr=1e-3,
               min_lr=1e-5, max_steps=None, epochs=1, checkpoint_seconds=1800,
               resume_from=None, device=None, seed=0, log_every=50, val_batches=20,
               checkpoint_callback=None, devices=None, workdir=None,
               single_gpu=False) -> dict:
    """Train the NNUE and return the final metrics dict.

    Args:
        train_paths/val_paths: NKBIN001 files (list, or a single path).
        max_steps: cosine denominator and hard step cap when given. When
            None, the cosine denominator/progress total is estimated as
            ``epochs * sum(file sizes/72) / batch_size`` (see
            :func:`estimate_total_steps`; 100000 when not estimable) and
            training runs for ``epochs`` full passes over the data.
        checkpoint_seconds: save ``<out_dir>/latest.pt`` (rotating the
            previous one to ``prev.pt``) whenever this many wall seconds
            elapsed since the last checkpoint, and once more at loop
            end. ``None`` disables periodic saves (final save remains).
        resume_from: checkpoint path to resume from when it exists
            (restores model, optimizer, step, elapsed, positionsSeen).
        checkpoint_callback: ``callback(latest_path, dict(metrics))``
            invoked after every save (and at the end). Exceptions are
            caught, printed, and training continues -- an upload failure
            must never kill training.

    Returns:
        Final metrics dict ``{step, elapsedSec, lossEma, trainLoss,
        valLoss, lr, positionsSeen, batchSize}`` where ``elapsedSec``
        is cumulative (resumed elapsed + this session) and stale values
        are ``None`` when no step/val batch ran.
    """
    train_paths = _as_path_list(train_paths)
    val_paths = _as_path_list(val_paths) if val_paths else None
    out_dir = str(out_dir)
    batch_size = int(batch_size)
    epochs = int(epochs)
    # Audit H3: a sub-10s checkpoint interval turns every step into a
    # 300 MB save + 50 MB export + upload; clamp with a loud warning.
    if checkpoint_seconds is not None and float(checkpoint_seconds) < 10:
        print(
            f"WARNING: checkpoint_seconds={checkpoint_seconds} is below "
            "the 10s floor (would checkpoint every step); clamping to 10s",
            flush=True,
        )
        checkpoint_seconds = 10.0

    random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    elif not isinstance(device, torch.device):
        device = torch.device(device)

    model_cls = _resolve_sibling("NNUEModel", "model", "NNUEModel")
    if model_cls is None:
        raise ImportError(
            "trainer.train requires trainer.model.NNUEModel, which could not be imported"
        )
    iter_batches_fn = _resolve_sibling("iter_batches", "data", "iter_batches")
    if iter_batches_fn is None:
        raise ImportError(
            "trainer.train requires trainer.data.iter_batches, which could not be imported"
        )

    # --- multi-device replicas (audit C1: nn.DataParallel CANNOT scatter
    # EmbeddingBag indices/offsets correctly -- it chunks each tensor
    # independently along dim 0, so replica 1 receives offsets >= its
    # indices length and crashes on the first step, deterministically).
    # We instead split ROWS manually: each replica gets a contiguous row
    # range with rebased offsets, forwards/backwards locally, gradients
    # are row-weighted-averaged onto replica 0 and broadcast back, then
    # every replica optimizer steps identically. `devices=` overrides
    # the device list (used by CPU tests simulating replicas on cpu).
    if devices is not None:
        device_list = [d if isinstance(d, torch.device) else torch.device(d)
                       for d in devices]
    elif single_gpu or device.type != "cuda":
        device_list = [device]
    else:
        device_list = [torch.device(f"cuda:{i}")
                       for i in range(torch.cuda.device_count())]
    if not device_list:
        device_list = [device]
    device = device_list[0]

    raw_model = model_cls().to(device)
    replicas = [raw_model]
    for dev in device_list[1:]:
        replicas.append(copy.deepcopy(raw_model).to(dev))
    optimizers = [
        torch.optim.AdamW(r.parameters(), lr=float(lr),
                          weight_decay=0.01, betas=(0.9, 0.999))
        for r in replicas
    ]
    _LAST_MODEL_REF.clear()
    _LAST_MODEL_REF["model"] = raw_model
    _LAST_MODEL_REF["device"] = device
    model = raw_model          # replica 0: eval/checkpoint/export paths
    optimizer = optimizers[0]  # replica 0 optimizer: checkpoint path
    if len(device_list) > 1:
        print(f"manual replicas over devices {device_list} "
              f"(row-split EmbeddingBag; DataParallel is incompatible)", flush=True)
    print(f"device={device} batchSize={batch_size} lr={lr} minLr={min_lr} seed={seed}", flush=True)

    def _data_fingerprint(paths) -> str:
        # Audit M5: basename + size + head/tail 1MB content hash per file.
        # Same-size regenerated shards (different games) change the hash;
        # the same file under a different path still matches.
        h = hashlib.sha256()
        for p in _as_path_list(paths):
            p = Path(p)
            try:
                size = p.stat().st_size
                h.update(f"{p.name}:{size}:".encode())
                with open(p, "rb") as fh:
                    h.update(fh.read(1 << 20))
                    if size > (1 << 20):
                        fh.seek(max(0, size - (1 << 20)))
                        h.update(fh.read(1 << 20))
                h.update(b";")
            except OSError:
                h.update(f"{p.name}:missing;".encode())
        return h.hexdigest()[:16]

    def _records_per_epoch(paths) -> int:
        total = 0
        for p in _as_path_list(paths):
            total += max(0, (os.path.getsize(p) - 64) // 72)
        return total

    def _steps_per_epoch(paths) -> int:
        total = 0
        for p in _as_path_list(paths):
            total += max(0, (os.path.getsize(p) - 64) // 72)
        return max(1, math.ceil(total / int(batch_size))) if total else 0

    def _iter_batches_for(paths, epoch_seed, shuffle=True, skip_records=0,
                          stats_out=None):
        """Call iter_batches with only the kwargs it actually supports."""
        kwargs = {}
        try:
            supported = set(inspect.signature(iter_batches_fn).parameters)
        except (TypeError, ValueError):
            supported = set()
        candidates = {
            "device": str(device),
            "shuffle_files": bool(shuffle),
            "seed": int(epoch_seed),
            "skip_records": int(skip_records),
            "stats_out": stats_out,
            # Audit R2-C1: NO shuffle buffer in training order. A bounded
            # shuffle buffer makes mid-epoch resume land on different
            # records than an uninterrupted run (buffer state cannot be
            # recreated by record-seek). File-order shuffle (seeded per
            # epoch) + sequential records is deterministic and resumes
            # EXACTLY; shuffle_buffer remains available in data.py API.
            "shuffle_buffer": 0,
        }
        for k, v in candidates.items():
            if k in supported:
                kwargs[k] = v
        return iter_batches_fn(paths, batch_size, **kwargs)

    # Cosine denominator: explicit max_steps, else size-based estimate.
    effective_max_steps = (
        int(max_steps) if max_steps is not None
        else estimate_total_steps(train_paths, epochs=epochs, batch_size=batch_size)
    )

    step = 0
    positions_seen = 0
    resumed_elapsed = 0.0
    persisted_denom = None
    persisted_steps_per_epoch = 0
    persisted_batch_size = 0
    persisted_records_per_epoch = 0
    persisted_callback_failures = 0
    persisted_loss_ema = None
    resume_fingerprint_ok = False
    _steps_per_epoch_val = _steps_per_epoch(train_paths) if train_paths else 0
    resume_path = str(resume_from) if resume_from else None
    if resume_path and not os.path.exists(resume_path):
        # Audit H1: latest.pt missing (rotation/disk incident) -> fall
        # back to prev.pt instead of silently discarding all training.
        prev_candidate = str(Path(resume_path).with_name("prev.pt"))
        if os.path.exists(prev_candidate):
            print(
                f"WARNING: resume checkpoint {resume_path} missing; "
                f"falling back to prev.pt {prev_candidate}",
                flush=True,
            )
            resume_path = prev_candidate
    if resume_path and os.path.exists(resume_path):
        metrics_in = load_checkpoint(resume_path, model, optimizer)
        step = int(metrics_in.get("step", 0))
        resumed_elapsed = float(metrics_in.get("elapsed_sec", metrics_in.get("elapsedSec", 0.0)))
        positions_seen = int(metrics_in.get("positions_seen", metrics_in.get("positionsSeen", 0)))
        extra_in = metrics_in.get("extra") if isinstance(metrics_in.get("extra"), dict) else {}
        denom_saved = extra_in.get("totalStepsDenom") if extra_in else None
        if denom_saved:
            persisted_denom = int(denom_saved)
        # Audit H1 (R2): persisted resume geometry (steps/epoch + batch
        # size at save time) -- geometry is computed from THESE, never
        # from the resumed command's possibly-different batch size.
        if extra_in:
            if extra_in.get("stepsPerEpoch"):
                persisted_steps_per_epoch = int(extra_in["stepsPerEpoch"])
            if extra_in.get("batchSize"):
                persisted_batch_size = int(extra_in["batchSize"])
            if extra_in.get("recordsPerEpoch"):
                persisted_records_per_epoch = int(extra_in["recordsPerEpoch"])
            if extra_in.get("callbackFailuresTotal"):
                persisted_callback_failures = int(extra_in["callbackFailuresTotal"])
            if extra_in.get("lossEma") is not None:
                # Audit R3 Low: restore EMA smoothing state so reported
                # trainLoss is continuous across sessions (training itself
                # was already exact; this is reporting fidelity).
                persisted_loss_ema = float(extra_in["lossEma"])
        saved_fp = extra_in.get("dataFingerprint") if extra_in else None
        resume_fingerprint_ok = (
            saved_fp is not None and saved_fp == _data_fingerprint(train_paths)
        )
        if saved_fp is not None and not resume_fingerprint_ok:
            print(
                "WARNING: training data fingerprint differs from the "
                "checkpoint's; resuming weights/optimizer but restarting "
                "at epoch 0 (no record skip) and keeping the persisted "
                "LR denominator",
                flush=True,
            )
        # Sync replica copies + optimizers to the loaded replica-0 state.
        if len(replicas) > 1:
            _sd = raw_model.state_dict()
            for _r in replicas[1:]:
                _r.load_state_dict({k: v.detach().clone() for k, v in _sd.items()})
            _opt_sd = optimizer.state_dict()
            for _o in optimizers[1:]:
                _o.load_state_dict(copy.deepcopy(_opt_sd))
        print(
            f"resumed from {resume_path} step={step} elapsed={resumed_elapsed:.1f}s "
            f"positionsSeen={positions_seen} persistedDenom={persisted_denom}",
            flush=True,
        )
    elif resume_path:
        print(f"WARNING: resume_from {resume_path} does not exist; starting fresh", flush=True)

    # Audit C2: the cosine denominator is PERSISTED in the checkpoint and
    # reused verbatim on resume (never recomputed from possibly-changed
    # data/batch), so LR cannot jump or pin at min_lr across sessions.
    if max_steps is None and persisted_denom:
        effective_max_steps = int(persisted_denom)
        print(f"using persisted cosine denominator {effective_max_steps}", flush=True)

    session_start = time.monotonic()
    # perf_counter (also monotonic, finer-grained on Windows) drives the
    # reported elapsed/pos-per-second; last_checkpoint_wall stays on
    # time.monotonic() per the checkpoint-timing contract.
    session_start_perf = time.perf_counter()
    _session_start_positions = int(positions_seen)
    last_checkpoint_wall = session_start
    last_checkpoint_step = None
    last_metrics: dict | None = None
    loss_ema: float | None = persisted_loss_ema
    last_loss: float | None = None
    current_lr = float(lr)

    def cumulative_elapsed() -> float:
        return resumed_elapsed + (time.perf_counter() - session_start_perf)

    # --- held-out evaluation -------------------------------------------
    # Audit M3: a PERSISTENT val iterator rotates through the whole val
    # set across checkpoints instead of re-measuring the same first batches.
    _val_iterator = [None]

    def evaluate_val():
        model.eval()
        try:
            total = 0.0
            count = 0
            with torch.no_grad():
                _wrapped = False
                while count < int(val_batches):
                    if _val_iterator[0] is None:
                        _val_iterator[0] = iter(
                            _iter_batches_for(val_paths, seed, shuffle=False)
                        )
                    try:
                        batch = next(_val_iterator[0])
                    except StopIteration:
                        # Audit M2 (R2): wrap-fill instead of returning
                        # None on alternating checkpoints when val_batches
                        # divides the val set exactly.
                        if _wrapped:
                            break
                        _wrapped = True
                        _val_iterator[0] = iter(
                            _iter_batches_for(val_paths, seed, shuffle=False)
                        )
                        continue
                    indices = batch["indices"].to(device, non_blocking=device.type == "cuda").long()
                    offsets = batch["offsets"].to(device, non_blocking=device.type == "cuda").long()
                    targets = _batch_targets(batch, device)
                    with _autocast_context(device):
                        pred = model(indices, offsets)
                    total += float(F.mse_loss(pred.float().view(-1), targets).item())
                    count += 1
            return (total / count) if count else None
        except Exception as exc:
            _print_redacted_traceback()
            print(f"ERROR: validation evaluation failed: {exc}", flush=True)
            return None
        finally:
            model.train()

    # --- checkpointing ---------------------------------------------------
    callback_failures = [int(persisted_callback_failures)]
    train_stats: dict = {}

    def do_checkpoint(reason: str) -> dict:
        nonlocal last_checkpoint_wall, last_checkpoint_step, last_metrics
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        _enforce_budget_before_save(out_dir, budget_root=workdir)
        # Resync replicas from replica 0 before saving (drift guard).
        if len(replicas) > 1:
            _sd = raw_model.state_dict()
            for _r in replicas[1:]:
                _r.load_state_dict({k: v.detach().clone() for k, v in _sd.items()})
        val_loss = evaluate_val() if val_paths else None
        metrics = {
            "step": int(step),
            "elapsedSec": float(cumulative_elapsed()),
            "lossEma": float(loss_ema) if loss_ema is not None else None,
            "trainLoss": float(loss_ema) if loss_ema is not None else (
                float(last_loss) if last_loss is not None else None
            ),
            "valLoss": float(val_loss) if val_loss is not None else None,
            "lr": float(current_lr),
            "positionsSeen": int(positions_seen),
            "batchSize": int(batch_size),
            "callbackFailures": int(callback_failures[0]),
            "skippedInvalid": int(train_stats.get("skipped_invalid", 0)),
        }
        # Audit C2: persist everything needed to resume HONESTLY --
        # cosine denominator, schedule params, epoch geometry and the
        # data fingerprint -- never recompute them from changed inputs.
        extra = {
            "valLoss": metrics["valLoss"],
            "trainLoss": metrics["trainLoss"],
            "lossEma": metrics["lossEma"],
            "lr": metrics["lr"],
            "reason": reason,
            "totalStepsDenom": int(effective_max_steps),
            "minLr": float(min_lr),
            "baseLr": float(lr),
            "epochs": int(epochs),
            "batchSize": int(batch_size),
            "stepsPerEpoch": int(_steps_per_epoch_val),
            "recordsPerEpoch": int(_records_per_epoch(train_paths)),
            "callbackFailuresTotal": int(callback_failures[0]),
            "dataFingerprint": _data_fingerprint(train_paths),
        }
        latest_path = out_path / "latest.pt"
        tmp_path = out_path / "latest.pt.tmp"
        # Audit H1: save the NEW checkpoint to tmp FIRST; only rotate
        # latest->prev once the new file is complete on disk. A failed
        # save leaves the previous latest.pt intact and resumable.
        try:
            save_checkpoint(
                str(tmp_path), model, optimizer, step=int(step),
                elapsed_sec=float(cumulative_elapsed()),
                positions_seen=int(positions_seen), extra=extra,
            )
            _rotate_latest(out_dir)
            os.replace(tmp_path, latest_path)
        finally:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
        last_checkpoint_wall = time.monotonic()
        last_checkpoint_step = int(step)
        last_metrics = dict(metrics)
        print(
            f"checkpoint saved step={step} path={latest_path} "
            f"valLoss={metrics['valLoss']} elapsed={metrics['elapsedSec']:.1f}s",
            flush=True,
        )
        if checkpoint_callback is not None:
            try:
                checkpoint_callback(str(latest_path), dict(metrics))
            except Exception as exc:  # upload failure must never kill training
                # Audit H3: full traceback + a VISIBLE failure counter in
                # metrics (was: one WARNING line, success-looking exit).
                callback_failures[0] += 1
                _print_redacted_traceback()
                print(
                    f"ERROR: checkpoint callback failed "
                    f"(#{callback_failures[0]}): {_redact_secrets(str(exc))}",
                    flush=True,
                )
                # Audit M1 (R2): patch the RETURNED metrics dict too, not
                # only last_metrics -- final_metrics comes from the return.
                metrics["callbackFailures"] = int(callback_failures[0])
                if last_metrics is not None:
                    last_metrics["callbackFailures"] = int(callback_failures[0])
        return metrics

    # --- signals ---------------------------------------------------------
    stop_flag = _StopFlag()

    def _signal_handler(signum, frame):
        stop_flag.stop = True

    old_handlers: dict = {}
    if threading.current_thread() is threading.main_thread():
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                old_handlers[sig] = signal.getsignal(sig)
                signal.signal(sig, _signal_handler)
            except (ValueError, OSError, RuntimeError):
                old_handlers.pop(sig, None)

    # --- progress bar: tqdm if available, else manual stderr bar --------
    pbar = None
    last_pbar_step = step
    try:
        from tqdm.auto import tqdm as _tqdm

        pbar = _tqdm(
            total=int(effective_max_steps), initial=int(step),
            desc="train", unit="step", dynamic_ncols=True,
        )
    except Exception:
        pbar = None

    def replica_step(batch, lr_now: float) -> tuple[float, int]:
        """One optimizer step across all replicas (audit C1).

        Rows are split contiguously; each replica rebases its offsets,
        forwards/backwards locally; gradients are row-weighted-averaged
        and broadcast so every replica steps identically. Returns
        (row-weighted mean loss, row count)."""
        indices_all = batch["indices"].long().cpu()
        offsets_all = batch["offsets"].long().cpu()
        targets_all = _batch_targets(batch, torch.device("cpu")).float().view(-1)
        rows = int(targets_all.shape[0])
        if rows == 0:
            return 0.0, 0
        offs = offsets_all.tolist()
        n_rep = len(replicas)
        bounds = [round(i * rows / n_rep) for i in range(n_rep + 1)]
        for opt in optimizers:
            for group in opt.param_groups:
                group["lr"] = float(lr_now)
        weighted_loss = 0.0
        for r, replica in enumerate(replicas):
            r0, r1 = bounds[r], bounds[r + 1]
            optimizers[r].zero_grad(set_to_none=True)
            if r1 <= r0:
                continue
            dev_r = device_list[r]
            idx_end = offs[r1] if r1 < rows else int(indices_all.shape[0])
            idx_r = indices_all[offs[r0]:idx_end].to(dev_r)
            off_r = (offsets_all[r0:r1] - offs[r0]).to(dev_r)
            tgt_r = targets_all[r0:r1].to(dev_r)
            with _autocast_context(dev_r):
                pred = replica(idx_r, off_r)
            loss_r = F.mse_loss(pred.float().view(-1), tgt_r)
            loss_r.backward()
            weighted_loss += float(loss_r.item()) * (r1 - r0)
        # Gradient sync: row-weighted mean onto replica 0, clip there,
        # broadcast the clipped grads back to every replica.
        params0 = list(replicas[0].parameters())
        replica_params = [list(rep.parameters()) for rep in replicas]
        for j, p0 in enumerate(params0):
            gsum = None
            for r in range(n_rep):
                r0, r1 = bounds[r], bounds[r + 1]
                if r1 <= r0:
                    continue
                g = replica_params[r][j].grad
                if g is None:
                    continue
                w = (r1 - r0) / rows
                contrib = g.detach().to(device_list[0]) * w
                gsum = contrib if gsum is None else gsum + contrib
            p0.grad = gsum if gsum is not None else torch.zeros_like(p0)
        torch.nn.utils.clip_grad_norm_(params0, 1.0)
        if n_rep > 1:
            for r in range(1, n_rep):
                for j, p_r in enumerate(replica_params[r]):
                    p_r.grad = params0[j].grad.detach().clone().to(device_list[r])
        for opt in optimizers:
            opt.step()
        return weighted_loss / rows, rows

    # Audit C2/H1 (R2) resume geometry: continue mid-epoch via record-seek
    # skip when the data fingerprint matches, computed from the PERSISTED
    # steps-per-epoch + batch size (never the resumed command's batch).
    _start_epoch = 0
    _first_epoch_skip = 0
    if step > 0 and resume_fingerprint_ok:
        _spe = int(persisted_steps_per_epoch or _steps_per_epoch_val)
        _bs = int(persisted_batch_size or batch_size)
        _rpe = int(persisted_records_per_epoch or _records_per_epoch(train_paths))
        if _spe > 0 and _bs > 0:
            _start_epoch = int(step) // _spe
            _first_epoch_skip = min(int(step % _spe) * _bs, _rpe)
            if _first_epoch_skip >= _rpe > 0 and _start_epoch + 1 < epochs:
                _start_epoch += 1
                _first_epoch_skip = 0
            print(
                f"resume geometry (persisted spe={_spe} bs={_bs}): start "
                f"epoch {_start_epoch}, skipping {_first_epoch_skip} "
                "records into it (exact continuation, deterministic order)",
                flush=True,
            )

    final_metrics = last_metrics
    try:
        model.train()
        stop_loop = False
        for _epoch in range(_start_epoch, epochs):
            if stop_flag.stop or stop_loop:
                break
            _skip = _first_epoch_skip if _epoch == _start_epoch else 0
            for batch in _iter_batches_for(
                train_paths, seed + _epoch, shuffle=True,
                skip_records=_skip, stats_out=train_stats,
            ):
                if stop_flag.stop:
                    break
                if max_steps is not None and step >= int(max_steps):
                    stop_loop = True
                    break

                current_lr = cosine_lr(step, float(lr), float(min_lr), effective_max_steps)
                loss_val, rows_done = replica_step(batch, current_lr)
                if rows_done == 0:
                    continue
                last_loss = loss_val
                loss_ema = loss_val if loss_ema is None else (
                    _EMA_DECAY * loss_ema + (1.0 - _EMA_DECAY) * loss_val
                )
                step += 1
                positions_seen += int(rows_done)

                if log_every and int(log_every) > 0 and step % int(log_every) == 0:
                    session_elapsed = time.perf_counter() - session_start_perf
                    # positions seen this session / session seconds:
                    session_positions = positions_seen - _session_start_positions
                    rate = (session_positions / session_elapsed) if session_elapsed > 0 else 0.0
                    print(
                        f"step {step} loss {loss_ema:.4f} lr {current_lr:.6g} "
                        f"positionsSeen {positions_seen} elapsed {cumulative_elapsed():.1f} "
                        f"pos/s {rate:.1f}",
                        flush=True,
                    )
                    if pbar is not None:
                        pbar.update(step - last_pbar_step)
                        last_pbar_step = step
                    else:
                        sys.stderr.write(_manual_bar(step, int(effective_max_steps)))
                        sys.stderr.flush()

                if (
                    checkpoint_seconds is not None
                    and float(checkpoint_seconds) >= 0
                    and (time.monotonic() - last_checkpoint_wall) >= float(checkpoint_seconds)
                ):
                    do_checkpoint("interval")

                if max_steps is not None and step >= int(max_steps):
                    stop_loop = True
                    break

        if stop_flag.stop:
            print(f"stop requested (signal); saving final checkpoint at step {step}", flush=True)

        if last_checkpoint_step != step or last_metrics is None:
            final_metrics = do_checkpoint("final")
        else:
            final_metrics = last_metrics
        if pbar is not None:
            pbar.update(step - last_pbar_step)
            last_pbar_step = step
    except Exception:
        # Audit C3: never lose up to 30 min of training to an uncaught
        # data/step error -- emergency-checkpoint, then re-raise loudly.
        _print_redacted_traceback()
        print(f"ERROR: training loop crashed at step {step}; "
              "attempting emergency checkpoint", flush=True)
        try:
            do_checkpoint("emergency")
        except Exception:
            _print_redacted_traceback()
            print("ERROR: emergency checkpoint also failed", flush=True)
        raise
    finally:
        if pbar is not None:
            try:
                pbar.close()
            except Exception:
                pass
        else:
            sys.stderr.write("\n")
            sys.stderr.flush()
        for sig, old in old_handlers.items():
            try:
                signal.signal(sig, old)
            except (ValueError, OSError, RuntimeError):
                pass

    if final_metrics is None:  # pragma: no cover - do_checkpoint always sets it
        final_metrics = {
            "step": int(step), "elapsedSec": float(cumulative_elapsed()),
            "lossEma": None, "trainLoss": None, "valLoss": None,
            "lr": float(current_lr), "positionsSeen": int(positions_seen),
            "batchSize": int(batch_size),
        }
    return dict(final_metrics)


# --- lazy export / HF imports -------------------------------------------------


def _load_export_file():
    patched = globals().get("export_file")
    if patched is not None:
        return patched
    module = _try_import_sibling("export")
    fn = getattr(module, "export_file", None) if module is not None else None
    if fn is None:
        raise ImportError("trainer.export.export_file could not be imported")
    return fn


def _load_hf_uploader():
    """Instantiate HFCheckpointUploader lazily (no-arg constructor)."""
    cls = globals().get("HFCheckpointUploader")
    if cls is None:
        module = _try_import_sibling("checkpoint_hf")
        cls = getattr(module, "HFCheckpointUploader", None) if module is not None else None
    if cls is None:
        raise ImportError(
            "trainer.checkpoint_hf.HFCheckpointUploader could not be imported "
            "(required only by --hf-upload)"
        )
    return cls()


def _model_or_checkpoint_state(latest_path):
    """Live unwrapped model for this run, else the saved state dict."""
    live = _LAST_MODEL_REF.get("model")
    if live is not None:
        return _unwrap_model(live)
    ckpt = _load_checkpoint_dict(latest_path, map_location="cpu")
    return ckpt.get("model", ckpt)


# --- CLI -----------------------------------------------------------------------


def main(argv=None) -> dict:
    """CLI entry point. Returns the final metrics dict from train_loop."""
    parser = argparse.ArgumentParser(description="nekofish NNUE trainer")
    parser.add_argument("--data", nargs="+", required=True, help="training NKBIN001 files")
    parser.add_argument("--val-data", nargs="+", default=None, help="held-out NKBIN001 files")
    parser.add_argument("--out-dir", default=".", help="checkpoint output directory")
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--min-lr", type=float, default=1e-5)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--checkpoint-seconds", type=float, default=1800)
    parser.add_argument("--resume", default=None, help="checkpoint to resume from")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--val-batches", type=int, default=20)
    parser.add_argument("--device", default=None, help="e.g. cuda, cuda:0, cpu (auto if unset)")
    parser.add_argument("--single-gpu", action="store_true",
                        help="use only the first CUDA device (skip manual replicas)")
    parser.add_argument("--workdir", default=None,
                        help="disk-budget root (default: --out-dir); on Kaggle pass /kaggle/working")
    parser.add_argument("--export-final", default=None, metavar="PATH",
                        help="export the unwrapped final model to this NKNN1 path at the end")
    parser.add_argument("--hf-upload", action="store_true",
                        help="upload latest.pt + step_<step>.nnue via HFCheckpointUploader on each checkpoint")
    args = parser.parse_args(argv)

    _print_gpu_names()

    checkpoint_callback = None
    if args.hf_upload:
        uploader = _load_hf_uploader()
        out_dir = args.out_dir

        def _hf_callback(latest_path, metrics):
            step_now = int(metrics.get("step", 0))
            step_path = os.path.join(out_dir, f"step_{step_now}.nnue")
            # Audit H2/H4: prune stale local exports BEFORE adding a new
            # ~50 MB one, and VERIFY the quantized net before uploading
            # (a diverged/garbage net must never reach HF marked good).
            _prune_local_exports(out_dir, keep=2)
            state = _model_or_checkpoint_state(latest_path)
            _load_export_file()(state, step_path)
            print(f"exported step net to {step_path}", flush=True)
            verify_fn = None
            try:
                _exp_mod = _try_import_sibling("export")
                verify_fn = getattr(_exp_mod, "verify_quantized", None)
            except Exception:
                verify_fn = None
            if verify_fn is None:
                print("WARNING: verify_quantized unavailable; uploading "
                      "unverified net (export-side NaN/clip guards only)", flush=True)
            if verify_fn is not None:
                report = verify_fn(step_path, state, [[0, 1, 2, 3], [4, 5, 6, 7, 8, 9], []])
                print(f"quantization verify: {report}", flush=True)
                if int(report.get("maxAbsErrCp", 0)) > 200:
                    raise RuntimeError(
                        f"quantized net diverges from float model by "
                        f"{report['maxAbsErrCp']} cp (>200); refusing upload"
                    )
            uploader.upload_checkpoint(latest_path, step_path, metrics)

        checkpoint_callback = _hf_callback

    metrics = train_loop(
        train_paths=args.data,
        val_paths=args.val_data,
        out_dir=args.out_dir,
        batch_size=args.batch_size,
        lr=args.lr,
        min_lr=args.min_lr,
        max_steps=args.max_steps,
        epochs=args.epochs,
        checkpoint_seconds=args.checkpoint_seconds,
        resume_from=args.resume,
        device=args.device,
        seed=args.seed,
        log_every=args.log_every,
        val_batches=args.val_batches,
        checkpoint_callback=checkpoint_callback,
        single_gpu=bool(args.single_gpu),
        workdir=args.workdir,
    )

    if args.export_final:
        info = _load_export_file()(
            _model_or_checkpoint_state(os.path.join(args.out_dir, "latest.pt")),
            args.export_final,
        )
        print(f"exported final net to {args.export_final}: {info}", flush=True)

    print(f"final metrics: {metrics}", flush=True)
    return metrics


if __name__ == "__main__":
    main()
