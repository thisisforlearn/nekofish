# Copyright (C) 2026 Vaibhav - nekofish. GPL-3.0-only. See LICENSE.
"""Quantize a trained NNUE to the NKNN1 net format and verify it.

Format (docs/SPEC.md, little-endian, exact):
    char  magic[8] = "NKNN0001"
    u32   version=1, u32 ftInput=24576, u32 l1=1024
    i32   qa=256, i32 qb=128, i32 outScale=600
    i16   ft[ftInput*l1]        (row-major, feature-major)
    i32   ftBias[l1]
    i16   headW[l1]
    i32   headBias
    u64   fnv1a64 over all preceding bytes

Float forward:   acc = ftBias + sum_rows FT[f]; act = clamp(acc, 0, 1);
                 out = headBias + sum(act * headW);  cp = round(out*600)
Quantized fwd:   FTint = round(w*QA) i16; ftBiasInt = round(b*QA) i32;
                 accInt = ftBiasInt + sum FTint[f]; actInt = clamp(accInt, 0, QA);
                 headWint = round(w*QB) i16; headBiasInt = round(b*QA*QB) i32;
                 outInt = headBiasInt + sum(actInt*headWint);
                 cp = round(outInt / (QA*QB) * OUT_SCALE)
"""
from __future__ import annotations

import hashlib
import os
import struct
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

__all__ = [
    "QA",
    "QB",
    "OUT_SCALE",
    "FT_INPUT",
    "L1",
    "MAGIC",
    "VERSION",
    "EXPECTED_SIZE",
    "fnv1a64",
    "export_bytes",
    "export_file",
    "parse_nknn1",
    "verify_quantized",
]

# --- Constants (docs/SPEC.md) ---------------------------------------------
QA = 256
QB = 128
OUT_SCALE = 600
FT_INPUT = 24576
L1 = 1024
MAGIC = b"NKNN0001"
VERSION = 1

_HEADER = struct.Struct("<8sIIIIII")  # magic + version,ftInput,l1 + qa,qb,outScale
_HEADER_SIZE = _HEADER.size  # 32 (8s magic + 24 bytes of u32 fields)
_FOOTER = struct.Struct("<Q")

_FT_OFFSET = _HEADER_SIZE
_FT_BIAS_OFFSET = _FT_OFFSET + FT_INPUT * L1 * 2
_HEAD_W_OFFSET = _FT_BIAS_OFFSET + L1 * 4
_HEAD_BIAS_OFFSET = _HEAD_W_OFFSET + L1 * 2
_FNV_OFFSET = _HEAD_BIAS_OFFSET + 4

EXPECTED_SIZE = (
    _HEADER_SIZE
    + FT_INPUT * L1 * 2
    + L1 * 4
    + L1 * 2
    + 4
    + _FOOTER.size
)

assert _HEADER_SIZE == 32
assert _FNV_OFFSET + _FOOTER.size == EXPECTED_SIZE

_INT16_MIN, _INT16_MAX = -32768, 32767
_INT32_MIN, _INT32_MAX = -(2**31), 2**31 - 1

# State-dict key aliases: the canonical names from the trainer contract come
# first; a few obvious synonyms are accepted as fallbacks.
_FT_KEYS = ("ft.weight", "ft_weight", "ftWeight")
_FT_BIAS_KEYS = ("ft_bias", "ftBias", "ft.bias")
_HEAD_W_KEYS = ("head.weight", "head_weight", "linear.weight", "output.weight")
_HEAD_BIAS_KEYS = ("head.bias", "head_bias", "linear.bias", "output.bias")


# --- FNV-1a 64 --------------------------------------------------------------
_FNV_NUMBA_TRIED = False
_FNV_NUMBA_FN = None


def _try_load_numba_fnv():
    """Optional numba JIT for the 50 MB FNV pass (audit M2: the pure-Python
    loop costs ~18 s per export). Loaded lazily on first large input;
    any failure silently falls back to the reference Python loop."""
    global _FNV_NUMBA_TRIED, _FNV_NUMBA_FN
    if _FNV_NUMBA_TRIED:
        return _FNV_NUMBA_FN
    _FNV_NUMBA_TRIED = True
    try:
        from numba import njit

        @njit(cache=False)
        def _fnv(a):
            h = np.uint64(14695981039346656037)
            prime = np.uint64(1099511628211)
            for i in range(a.shape[0]):
                h ^= np.uint64(a[i])
                h *= prime
            return h

        _FNV_NUMBA_FN = _fnv
    except Exception:
        _FNV_NUMBA_FN = None
        # Audit R2 perf: make the slow path VISIBLE instead of silently
        # costing ~20 s per 50 MB export on Kaggle.
        print(
            "[export] numba unavailable: FNV-1a will use the slow Python "
            "path (~20s per 50MB export). Install numba to speed this up.",
            file=sys.stderr,
        )
    return _FNV_NUMBA_FN


def fnv1a64(data: bytes) -> int:
    """FNV-1a 64-bit hash: xor-then-multiply per byte, modulo 2**64."""
    if isinstance(data, str) or not isinstance(data, (bytes, bytearray, memoryview)):
        raise TypeError(f"fnv1a64 expects bytes-like data, got {type(data).__name__}")
    if len(data) >= (1 << 20):
        fast = _try_load_numba_fnv()
        if fast is not None:
            try:
                return int(fast(np.frombuffer(bytes(data), dtype=np.uint8)))
            except Exception:
                pass  # fall through to the reference loop
    h = 14695981039346656037
    prime = 1099511628211
    mask = (1 << 64) - 1
    for b in data:
        h ^= b
        h = (h * prime) & mask
    return h


def _lround_half_away(x: float) -> int:
    """Round half away from zero, matching C++ std::lround (audit M4:
    np.rint is half-even and disagreed with the engine on exact ties)."""
    import math

    return int(math.floor(x + 0.5)) if x >= 0 else int(math.ceil(x - 0.5))


# --- State extraction -------------------------------------------------------
def _coerce_state(model_or_state: Any) -> Mapping[str, Any]:
    """Accept a state dict (Mapping) or an nn.Module (via ``state_dict()``)."""
    if isinstance(model_or_state, Mapping):
        return model_or_state
    state_dict = getattr(model_or_state, "state_dict", None)
    if callable(state_dict):
        sd = state_dict()
        if isinstance(sd, Mapping):
            return sd
        raise TypeError(f"state_dict() returned {type(sd).__name__}, expected a mapping")
    raise TypeError(
        "expected a state dict (Mapping) or an object with state_dict() "
        f"(e.g. nn.Module), got {type(model_or_state).__name__}"
    )


def _lookup(state: Mapping[str, Any], names: tuple[str, ...], what: str) -> Any:
    for name in names:
        # Audit LOW: transparently unwrap DataParallel 'module.' prefixes.
        for candidate in (name, "module." + name):
            if candidate in state:
                return state[candidate]
    raise KeyError(
        f"missing {what}: none of {list(names)} present in state dict "
        f"(keys present: {sorted(str(k) for k in state)})"
    )


def _to_float64(value: Any, what: str) -> np.ndarray:
    """Convert a torch Tensor / ndarray / array-like to a float64 ndarray."""
    if hasattr(value, "detach") and hasattr(value, "cpu") and hasattr(value, "numpy"):
        arr = value.detach().cpu().numpy()
    else:
        arr = np.asarray(value)
    if arr.dtype == object:
        try:
            arr = arr.astype(np.float64)
        except (TypeError, ValueError) as exc:
            raise TypeError(f"{what}: cannot convert to a float array: {exc}") from exc
    if np.iscomplexobj(arr):
        raise TypeError(f"{what}: complex values are not supported")
    if arr.dtype.kind not in "fiu":
        raise TypeError(f"{what}: expected a real numeric array, got dtype {arr.dtype}")
    out = arr.astype(np.float64, copy=False)
    # Audit H4: NaN/Inf weights (diverged training) must NEVER silently
    # quantize into a plausible-looking net (np.rint(NaN)->0 previously).
    if not np.isfinite(out).all():
        raise ValueError(
            f"{what}: contains non-finite values (NaN/Inf); refusing to "
            "export a diverged/garbage net"
        )
    return out


def _extract_weights(
    model_or_state: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Return (ft [FT_INPUT][L1], ft_bias [L1], head_w [L1], head_bias scalar) float64."""
    state = _coerce_state(model_or_state)

    ft = _to_float64(_lookup(state, _FT_KEYS, "FT weight"), "ft.weight")
    if ft.shape != (FT_INPUT, L1):
        raise ValueError(f"ft.weight: expected shape ({FT_INPUT}, {L1}), got {ft.shape}")

    ft_bias = _to_float64(_lookup(state, _FT_BIAS_KEYS, "FT bias"), "ft_bias").reshape(-1)
    if ft_bias.shape != (L1,):
        raise ValueError(f"ft_bias: expected shape ({L1},), got {ft_bias.shape}")

    head_w = _to_float64(_lookup(state, _HEAD_W_KEYS, "head weight"), "head.weight").reshape(-1)
    if head_w.shape != (L1,):
        raise ValueError(f"head.weight: expected {L1} elements ([1][{L1}] or [{L1}]), got shape {head_w.shape}")

    head_bias_arr = _to_float64(_lookup(state, _HEAD_BIAS_KEYS, "head bias"), "head.bias").reshape(-1)
    if head_bias_arr.size != 1:
        raise ValueError(f"head.bias: expected a scalar or [1], got {head_bias_arr.size} elements")
    head_bias = float(head_bias_arr[0])

    return ft, ft_bias, head_w, head_bias


# --- Quantization + packing -------------------------------------------------
def export_bytes(state: Mapping[str, Any]) -> bytes:
    """Quantize a float state dict to NKNN1 bytes (see module docstring).

    Accepts keys 'ft.weight' [24576][1024], 'ft_bias' [1024],
    'head.weight' [1][1024] or [1024], 'head.bias' scalar or [1].
    Values may be torch Tensors or ndarrays (any float dtype).
    """
    ft, ft_bias, head_w, head_bias = _extract_weights(state)

    # Audit H4: quantization clipping is a divergence symptom, not a
    # rounding detail. Healthy NNUE weights sit orders of magnitude
    # below the int16 thresholds (|ft| < 128/QA... i.e. |w*QA| <= 32767);
    # a material clip fraction means the float model has blown up.
    ft_scaled = ft * QA
    head_scaled = head_w * QB
    ft_clip = int(np.count_nonzero(np.abs(ft_scaled) > _INT16_MAX))
    head_clip = int(np.count_nonzero(np.abs(head_scaled) > _INT16_MAX))
    if ft_clip > 0.001 * ft.size or head_clip > 0.001 * head_w.size:
        raise ValueError(
            f"quantization would clip {ft_clip}/{ft.size} FT weights and "
            f"{head_clip}/{head_w.size} head weights (>0.1%); the float "
            "model has diverged -- refusing to export a garbage net"
        )
    if ft_clip or head_clip:
        import warnings

        warnings.warn(
            f"quantization clipped {ft_clip} FT / {head_clip} head weights",
            stacklevel=2,
        )
    # The C++ loader rejects |ftBias| > 2**26 (accumulator headroom); the
    # exporter must never write a file its own engine refuses to load.
    if np.max(np.abs(ft_bias * QA)) > (1 << 26):
        raise ValueError(
            "ft_bias magnitude too large for the int32 accumulator "
            "(|bias*QA| > 2**26); refusing to export an unloadable net"
        )
    # Audit M4 (R2): headBias silently saturating to INT32_MAX hid
    # divergence exactly like the refused cases above -- refuse instead.
    if abs(head_bias * QA * QB) > _INT32_MAX:
        raise ValueError(
            "head_bias magnitude too large for int32 quantization "
            f"(|bias*QA*QB|={abs(head_bias * QA * QB):.3g} > {_INT32_MAX}); "
            "refusing to export a diverged net"
        )

    def _rint_half_away(x):
        # Audit L5 (R2): ONE tie policy in this file -- half-away (matches
        # the engine's lround); np.rint half-even was inconsistent.
        return np.sign(x) * np.floor(np.abs(x) + 0.5)

    ft_int = np.clip(_rint_half_away(ft_scaled), _INT16_MIN, _INT16_MAX).astype("<i2")
    ft_bias_int = np.clip(_rint_half_away(ft_bias * QA), _INT32_MIN, _INT32_MAX).astype("<i4")
    head_w_int = np.clip(_rint_half_away(head_w * QB), _INT16_MIN, _INT16_MAX).astype("<i2")
    head_bias_int = np.clip(
        _rint_half_away(head_bias * QA * QB), _INT32_MIN, _INT32_MAX
    ).astype("<i4")

    header = _HEADER.pack(MAGIC, VERSION, FT_INPUT, L1, QA, QB, OUT_SCALE)
    body = b"".join(
        [
            header,
            ft_int.tobytes(order="C"),
            ft_bias_int.tobytes(order="C"),
            head_w_int.tobytes(order="C"),
            head_bias_int.tobytes(order="C"),
        ]
    )
    data = body + _FOOTER.pack(fnv1a64(body))
    assert len(data) == EXPECTED_SIZE, f"NKNN1 size {len(data)} != EXPECTED_SIZE {EXPECTED_SIZE}"
    return data


def export_file(model_or_state: Any, path: str | os.PathLike[str]) -> dict[str, Any]:
    """Quantize and write an NKNN1 file. Accepts an nn.Module or a state dict.

    Returns {"path": str, "size": int, "sha256": hex digest}.
    """
    data = export_bytes(_coerce_state(model_or_state))
    out_path = Path(path)
    if out_path.parent and str(out_path.parent) not in ("", "."):
        out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = Path(str(out_path) + ".tmp")
    try:
        tmp_path.write_bytes(data)
        os.replace(tmp_path, out_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)  # audit L2 (R2): no orphan .tmp
        raise
    return {
        "path": str(out_path),
        "size": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
    }


# --- Parsing / validation ---------------------------------------------------
def parse_nknn1(data: bytes) -> dict[str, Any]:
    """Parse and validate NKNN1 bytes.

    Raises ValueError on any mismatch: wrong length, magic, header fields,
    or FNV-1a footer. Returns a dict with the header fields plus arrays
    'ft' (int16 [24576][1024]), 'ftBias' (int32 [1024]),
    'headW' (int16 [1024]) and 'headBias' (int).
    """
    if isinstance(data, (bytearray, memoryview)):
        data = bytes(data)
    if not isinstance(data, bytes):
        raise TypeError(f"parse_nknn1 expects bytes, got {type(data).__name__}")

    if len(data) != EXPECTED_SIZE:
        raise ValueError(f"NKNN1 size mismatch: got {len(data)} bytes, expected {EXPECTED_SIZE}")

    magic, version, ft_input, l1, qa, qb, out_scale = _HEADER.unpack_from(data, 0)
    if magic != MAGIC:
        raise ValueError(f"NKNN1 magic mismatch: got {magic!r}, expected {MAGIC!r}")
    if version != VERSION:
        raise ValueError(f"NKNN1 version mismatch: got {version}, expected {VERSION}")
    if ft_input != FT_INPUT:
        raise ValueError(f"NKNN1 ftInput mismatch: got {ft_input}, expected {FT_INPUT}")
    if l1 != L1:
        raise ValueError(f"NKNN1 l1 mismatch: got {l1}, expected {L1}")
    if qa != QA:
        raise ValueError(f"NKNN1 qa mismatch: got {qa}, expected {QA}")
    if qb != QB:
        raise ValueError(f"NKNN1 qb mismatch: got {qb}, expected {QB}")
    if out_scale != OUT_SCALE:
        raise ValueError(f"NKNN1 outScale mismatch: got {out_scale}, expected {OUT_SCALE}")

    (stored_fnv,) = _FOOTER.unpack_from(data, _FNV_OFFSET)
    computed_fnv = fnv1a64(data[:_FNV_OFFSET])
    if computed_fnv != stored_fnv:
        raise ValueError(
            f"NKNN1 FNV-1a mismatch: stored {stored_fnv:#018x}, computed {computed_fnv:#018x}"
        )

    ft = np.frombuffer(data, dtype="<i2", count=FT_INPUT * L1, offset=_FT_OFFSET).reshape(
        FT_INPUT, L1
    ).copy()
    ft_bias = np.frombuffer(data, dtype="<i4", count=L1, offset=_FT_BIAS_OFFSET).copy()
    head_w = np.frombuffer(data, dtype="<i2", count=L1, offset=_HEAD_W_OFFSET).copy()
    (head_bias,) = np.frombuffer(data, dtype="<i4", count=1, offset=_HEAD_BIAS_OFFSET)

    return {
        "magic": magic,
        "version": int(version),
        "ftInput": int(ft_input),
        "l1": int(l1),
        "qa": int(qa),
        "qb": int(qb),
        "outScale": int(out_scale),
        "ft": ft,
        "ftBias": ft_bias,
        "headW": head_w,
        "headBias": int(head_bias),
    }


# --- Verification -----------------------------------------------------------
def _read_source(path_or_bytes: Any) -> bytes:
    if isinstance(path_or_bytes, (bytes, bytearray, memoryview)):
        return bytes(path_or_bytes)
    if isinstance(path_or_bytes, (str, os.PathLike)):
        return Path(path_or_bytes).read_bytes()
    raise TypeError(
        "expected NKNN1 bytes or a filesystem path, got "
        f"{type(path_or_bytes).__name__}"
    )


def verify_quantized(
    path_or_bytes: str | os.PathLike[str] | bytes,
    float_model_or_state: Any,
    sample_feature_rows: list[list[int]],
) -> dict[str, Any]:
    """Compare float and quantized eval (in centipawns) on sample positions.

    Reloads and validates the NKNN1 net (magic/size/FNV), then for each
    sample feature-index list computes:
      floatCp = round(OUT_SCALE * (headBias + clamp(ftBias+sum FT[f],0,1) @ headW))
      quantCp = round(OUT_SCALE * outInt/(QA*QB)) with int64 arithmetic per SPEC.
    Returns {"maxAbsErrCp": int, "nSamples": int, "perSample": [...]} where
    each per-sample entry is {"index", "floatCp", "quantCp", "absErrCp"}.
    An empty sample list yields maxAbsErrCp = 0.
    """
    parsed = parse_nknn1(_read_source(path_or_bytes))
    ft_f, ft_bias_f, head_w_f, head_bias_f = _extract_weights(float_model_or_state)

    ft_int = parsed["ft"].astype(np.int64)
    ft_bias_int = parsed["ftBias"].astype(np.int64)
    head_w_int = parsed["headW"].astype(np.int64)
    head_bias_int = np.int64(parsed["headBias"])

    per_sample: list[dict[str, int]] = []
    max_abs_err = 0
    for idx, rows_value in enumerate(sample_feature_rows):
        rows = np.asarray(rows_value)
        if rows.size == 0:
            rows = np.empty(0, dtype=np.int64)
        elif rows.dtype.kind not in "iu":
            raise TypeError(f"sample {idx}: feature indices must be integers, got dtype {rows.dtype}")
        rows = rows.astype(np.int64, copy=False).reshape(-1)
        if rows.size and (int(rows.min()) < 0 or int(rows.max()) >= FT_INPUT):
            raise ValueError(f"sample {idx}: feature index out of range [0, {FT_INPUT})")

        # Float forward.
        acc_f = ft_bias_f + ft_f[rows].sum(axis=0)
        act_f = np.clip(acc_f, 0.0, 1.0)
        out_f = head_bias_f + float(act_f @ head_w_f)
        # Audit L4 (R2): clamp like the engine does (SPEC: engine clamps
        # evalCp to +-31000; verify must report what the engine returns).
        float_cp = max(-31000, min(31000, _lround_half_away(out_f * OUT_SCALE)))

        # Quantized forward (int64).
        acc_int = ft_bias_int + ft_int[rows].sum(axis=0)
        act_int = np.clip(acc_int, 0, QA)
        out_int = head_bias_int + act_int @ head_w_int
        quant_cp = max(-31000, min(31000, _lround_half_away(
            float(np.float64(out_int) / np.float64(QA * QB) * OUT_SCALE)
        )))

        abs_err = abs(float_cp - quant_cp)
        max_abs_err = max(max_abs_err, abs_err)
        per_sample.append(
            {
                "index": idx,
                "floatCp": float_cp,
                "quantCp": quant_cp,
                "absErrCp": abs_err,
            }
        )

    return {
        "maxAbsErrCp": int(max_abs_err),
        "nSamples": len(per_sample),
        "perSample": per_sample,
    }
