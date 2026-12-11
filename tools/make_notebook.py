# Copyright (C) 2026 Vaibhav - nekofish. GPL-3.0-only. See LICENSE.
"""Generate kaggle/nekofish_train.ipynb (nbformat 4) from the CELLS list.

Run from the repo root:  python tools/make_notebook.py
The builder self-checks: the written JSON is re-loaded, its nbformat /
kernelspec fields are asserted, and every code cell source is compile()d.
Facts encoded here (Kaggle free GPU, verified 2026): GPU T4 x2 is the only
free accelerator (P100 retired 2026-09-15), ~30 GPU-hours/week, 12 h max
session, Internet must be ON, accelerator is a notebook Settings choice,
and the Hugging Face token comes from Kaggle Secrets named HF_TOKEN.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "kaggle" / "nekofish_train.ipynb"

# Each entry: (cell_type, source_str). cell_type is "markdown" or "code".
CELLS: list[tuple[str, str]] = [
    (
        "markdown",
        r'''# nekofish-train — Kaggle training notebook

Author: **Vaibhav** · Licence: **GPL-3.0-only** (see `LICENSE`) · Project: **nekofish**, a HalfKA-style NNUE chess engine with its own NKNN1 net format (contract: `docs/SPEC.md`).

This notebook trains the float NNUE on Kaggle free GPU and checkpoints to Hugging Face every 30 minutes: `latest.pt` (full resume), an exported `checkpoints/step_<step>.nnue`, and `checkpoints/step_<step>_metrics.json` in the HF repo **`neko-i-am-a-cat/nekofish`**. Data pipeline: Lichess elite PGN shards (Lichess Elite Database at `database.nikonoel.fr`, linked from database.lichess.org; monthly `.zip` files containing a `.pgn`) labelled by a Stockfish binary used **only as a teacher**, converted to NKBIN001 shards, raw downloads deleted. No Elo is claimed here — Elo vs Stockfish is measured locally, never assumed.

---

## Before you Run All — checklist

- [ ] **Settings → Accelerator: GPU T4 x2** (set in the notebook Settings pane, not in code)
- [ ] **Settings → Internet: ON** (required: clone, downloads, HF uploads)
- [ ] **Add Kaggle Secret `HF_TOKEN`** (Secrets pane; a token with write access to `neko-i-am-a-cat/nekofish`. Never paste the token into a cell or log it.)
- [ ] **Phone-verified Kaggle account** (GPU access may require phone verification)
- [ ] Edit cell 4 (`MONTHS=[...]`) and cell 5 (`STOCKFISH_URL=...`) — both have EDIT-ME markers

Verified Kaggle free-GPU facts (re-verify at run time; see `docs/SPEC.md`): free GPU = **GPU T4 x2 only** (P100 retired 2026-09-15), ~15 GB VRAM per T4, **~30 GPU-hours/week**, **12 h max session**, Internet must be **ON**, accelerator chosen in notebook **Settings**, HF token via **Kaggle Secrets** (name `HF_TOKEN`).

## How resume works (HF `latest.pt` + 30-min uploads)

Every 1800 s (also at end / exit signals) the training callback exports `step_<step>.nnue` from the checkpoint state and uploads `latest.pt` + step net + metrics to HF. Kaggle `/kaggle/working` is ephemeral — **a successful save is the HF upload, not the Kaggle disk**. If a session dies you lose **< 30 min** since the last upload. To resume in a new session, re-run cells **2, 3, 4, 6 (marker-gated), then 7**: cell 7 loads the `HF_TOKEN` Kaggle Secret into the environment (fails loudly if absent), downloads `latest.pt` from HF, verifies it loads with `weights_only=True`, and passes it as `resume_from`.

## Disk budget (< 13 GB at any time)

Hard budget: 13 GB (`MAX_WORK_BYTES`, `config/data_sources.toml` `max_work_gb = 13.0`). Per month: download the elite `.zip` (the downloader extracts its `.pgn` and deletes the zip) → convert to `.nkbin` shards → **delete the raw `.pgn`** → print disk usage and assert the budget. Keep `MONTHS` small enough that the converted shards still fit.

## Run order

2 GPU check → 3 clone repo → 4 CONFIG → 5 Stockfish download → 6 data loop → 7 HF resume + train → 8 final export + upload. **Keep this notebook's output logs** — they are the training record.''',
    ),
    (
        "code",
        r'''# --- Cell 2: GPU check — expect 2x Tesla T4 (~15 GB each) ---
import importlib.util
import shutil
import subprocess
import sys

# Dependency bootstrap (audit H5): install only what is missing.
for _pkg, _mod in [("python-chess", "chess"), ("zstandard", "zstandard"),
                   ("huggingface_hub", "huggingface_hub"), ("tqdm", "tqdm")]:
    if importlib.util.find_spec(_mod) is None:
        print(f"installing missing dependency: {_pkg}")
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", _pkg], check=True)

import torch

print("torch:", torch.__version__)
print("cuda available:", torch.cuda.is_available())
count = torch.cuda.device_count()
print("torch.cuda.device_count():", count)
for i in range(count):
    props = torch.cuda.get_device_properties(i)
    print(f"GPU {i}: {props.name}  {props.total_memory / 1024**3:.1f} GiB")

if count == 0:
    print("=" * 80)
    print("*** WARNING: 0 CUDA DEVICES — GPU IS NOT ENABLED ***")
    print("*** Training will fail or run on CPU. Fix: notebook Settings ->")
    print("*** Accelerator = GPU T4 x2, Internet = ON, account phone-verified,")
    print("*** then restart the runtime and re-run this cell.")
    print("=" * 80)
elif count != 2:
    print(f"*** WARNING: expected 2x Tesla T4 (GPU T4 x2), found {count} device(s). ***")
    print("*** Check Settings -> Accelerator = GPU T4 x2 before training. ***")
else:
    print("OK: 2 CUDA devices found (expected 2x Tesla T4, ~15 GB each).")

if shutil.which("nvidia-smi"):
    subprocess.run(["nvidia-smi"], check=False)
else:
    print("nvidia-smi: not available on PATH (continuing; torch listing above is authoritative).")''',
    ),
    (
        "code",
        r'''# --- Cell 3: clone nekofish into /kaggle/working (skip if present) ---
import os
import subprocess
import sys

REPO_DIR = "/kaggle/working/nekofish"
REPO_URL = "https://github.com/thisisforlearn/nekofish.git"
EXPECTED_COMMIT = "7a5cc5982ab94ae581d30696a855f18efc73bae1"  # pinned commit with verified nikonoel elite-zip data source; bump deliberately per release

if os.path.isdir(os.path.join(REPO_DIR, ".git")):
    print(f"repo already present, skipping clone: {REPO_DIR}")
else:
    # Audit H7: clone to a temp dir then move into place, so a partial
    # clone is never mistaken for a usable repo. Crashed-clone debris
    # (.partial leftovers, .git-less REPO_DIR) is cleaned first.
    import shutil as _shutil
    _tmp_clone = REPO_DIR + ".partial"
    if os.path.isdir(_tmp_clone):
        _shutil.rmtree(_tmp_clone)
    subprocess.run(["git", "clone", REPO_URL, _tmp_clone], check=True)
    if os.path.isdir(REPO_DIR):  # empty or .git-less pre-created dir
        _shutil.rmtree(REPO_DIR)
    os.replace(_tmp_clone, REPO_DIR)

if EXPECTED_COMMIT:
    subprocess.run(["git", "-C", REPO_DIR, "checkout", "-q", EXPECTED_COMMIT], check=True)
    print(f"pinned repo at commit {EXPECTED_COMMIT}")
_HEAD = subprocess.run(["git", "-C", REPO_DIR, "rev-parse", "HEAD"],
                       capture_output=True, text=True, check=False)
print("repo HEAD:", (_HEAD.stdout or "").strip() or "<unknown>")

if REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)
os.chdir(REPO_DIR)

print("cwd:", os.getcwd())
print("repo files:", sorted(os.listdir(REPO_DIR)))''',
    ),
    (
        "code",
        r'''# --- Cell 4: CONFIG — EDIT-ME section (edit before running cells 5-7) ---
import os

MONTHS = []  # EDIT-ME: e.g. ["2025-11"] (files: lichess_elite_YYYY-MM.zip at database.nikonoel.fr; latest = 2025-11 at verification)
LABEL_DEPTH = 12  # EDIT-ME: Stockfish labelling depth (single-PV); config/data_sources.toml label_depth OVERRIDES this if set
WORKDIR = "/kaggle/working/nekofish_data"  # EDIT-ME: work area, total disk budget < 13 GB
BATCH = 4096  # EDIT-ME: positions per batch
LR = 1e-3  # EDIT-ME: AdamW peak learning rate (cosine schedule)
CHECKPOINT_SECONDS = 1800  # EDIT-ME: HF checkpoint/upload interval (30 min)
REPO_ID = "neko-i-am-a-cat/nekofish"  # EDIT-ME: HF repo holding latest.pt + step_<step>.nnue nets
LABEL_STRIDE = 2  # EDIT-ME: label every Nth ply (2 halves labelling time; 1 = densest data, slowest)
BUDGET_ROOT = "/kaggle/working"  # EDIT-ME: disk-budget root (counts repo clone + data + outputs, < 13 GB total)

# Audit M10: honour config/data_sources.toml from the cloned repo when
# the EDIT-ME cell values above are unset (toml is the single source
# of truth for months/label depth when filled in).
try:
    import tomllib
    with open(os.path.join(REPO_DIR, "config", "data_sources.toml"), "rb") as _f:
        _toml_cfg = tomllib.load(_f)
    _toml_months = (_toml_cfg.get("lichess_elite") or {}).get("months") or []
    if not MONTHS and _toml_months:
        MONTHS = list(_toml_months)
        print(f"MONTHS from config/data_sources.toml: {MONTHS}")
    _toml_depth = (_toml_cfg.get("data") or {}).get("label_depth")
    if _toml_depth:
        LABEL_DEPTH = int(_toml_depth)
        print(f"LABEL_DEPTH from config: {LABEL_DEPTH}")
except Exception as _cfg_exc:
    print(f"config/data_sources.toml not applied ({_cfg_exc}); using cell values")

assert MONTHS, (
    "MONTHS is empty. Edit this CONFIG cell first, e.g. MONTHS = ['2024-01'] "
    "(Lichess elite files look like lichess_elite_2025-11.zip at "
    "https://database.nikonoel.fr/ -- the Lichess Elite Database linked "
    "from database.lichess.org). Keep the converted shards under the "
    "13 GB disk budget."
)

DATA_DIR = os.path.join(WORKDIR, "data")
OUT_DIR = os.path.join(WORKDIR, "out")
for _dir in (WORKDIR, DATA_DIR, OUT_DIR):
    os.makedirs(_dir, exist_ok=True)

print(f"MONTHS={MONTHS}")
print(f"LABEL_DEPTH={LABEL_DEPTH} BATCH={BATCH} LR={LR} CHECKPOINT_SECONDS={CHECKPOINT_SECONDS}")
print(f"WORKDIR={WORKDIR} DATA_DIR={DATA_DIR} OUT_DIR={OUT_DIR}")
print(f"REPO_ID={REPO_ID}")''',
    ),
    (
        "code",
        r'''# --- Cell 5: download the Stockfish teacher binary (EDIT-ME URL) ---
import os
import subprocess

from tools.download_data import download_stockfish

STOCKFISH_URL_PLACEHOLDER = "<EDIT-ME release tar.xz URL>"
STOCKFISH_URL = "<EDIT-ME release tar.xz URL>"  # EDIT-ME: paste a verified Linux Stockfish release .tar.xz URL

if STOCKFISH_URL == STOCKFISH_URL_PLACEHOLDER:
    # Audit M10: fall back to [stockfish] url in config/data_sources.toml.
    try:
        import tomllib
        with open(os.path.join(REPO_DIR, "config", "data_sources.toml"), "rb") as _f:
            STOCKFISH_URL = (tomllib.load(_f).get("stockfish") or {}).get("url") or ""
    except Exception:
        STOCKFISH_URL = ""
if not STOCKFISH_URL.startswith("https://"):
    raise RuntimeError(
        "STOCKFISH_URL is unset or not https://. Edit this cell (or "
        "[stockfish] url in config/data_sources.toml): a verified Linux "
        "x86-64 Stockfish release .tar.xz URL over HTTPS -- plaintext "
        "HTTP is refused (the binary gets executed). Verify the URL "
        "resolves before the long run -- do not guess a URL."
    )

cfg = {
    "stockfish": {"url": STOCKFISH_URL, "binary_path": ""},
    "data": {"max_work_gb": 13.0},
}
download_result = download_stockfish(cfg, WORKDIR)
STOCKFISH_BIN = (
    str(download_result)
    if download_result
    else os.path.join(WORKDIR, "stockfish", "stockfish")
)

if not os.path.isfile(STOCKFISH_BIN):
    raise FileNotFoundError(
        f"Stockfish binary not found at {STOCKFISH_BIN} after download_stockfish(cfg, WORKDIR). "
        "Check STOCKFISH_URL and the archive layout, then re-run this cell."
    )
if not os.access(STOCKFISH_BIN, os.X_OK):
    os.chmod(STOCKFISH_BIN, 0o755)

print(f"Stockfish teacher binary: {STOCKFISH_BIN}")
_uci = subprocess.run(
    [STOCKFISH_BIN, "uci"],
    input="uci\nquit\n",
    text=True,
    capture_output=True,
    timeout=30,
    check=False,
)
print("Stockfish UCI probe (first lines):")
print("\n".join((_uci.stdout or "").splitlines()[:3]))''',
    ),
    (
        "code",
        r'''# --- Cell 6: per-month download -> convert -> DELETE raw .pgn ---
import glob
import json
import os

from trainer.data import assert_within_budget, disk_usage_bytes
from tools.download_data import download_lichess_months
from tools.pgn_to_nkbin import StockfishLabeller, convert_stream, open_pgn

SHARD_PATHS = []
VAL_PATHS = []
for month in MONTHS:
    # Audit C3: shards alone prove NOTHING (a crashed conversion used to
    # leave header-patched partial shards that looked complete). Only
    # the converter's <prefix>_complete.json marker certifies a month.
    marker_path = os.path.join(DATA_DIR, f"lichess_elite_{month}_complete.json")
    existing = sorted(glob.glob(os.path.join(DATA_DIR, f"lichess_elite_{month}_train_*.nkbin")))
    if existing and os.path.isfile(marker_path):
        _meta = json.load(open(marker_path))
        _listed = [os.path.basename(p) for p in _meta.get("shards", [])]
        _missing = [b for b in _listed if not os.path.isfile(os.path.join(DATA_DIR, b))]
        if int(_meta.get("positions", 0)) > 0 and not _missing:
            print(f"[{month}] complete marker found (positions={_meta['positions']}, shards verified), skipping conversion")
            SHARD_PATHS.extend(existing)
            VAL_PATHS.extend(sorted(glob.glob(os.path.join(DATA_DIR, f"lichess_elite_{month}_val_*.nkbin"))))
            continue
        print(f"[{month}] marker exists but conversion is INCOMPLETE (positions={_meta.get('positions')}, missing shards={_missing}) -- reconverting")
    elif existing:
        print(f"[{month}] shards exist but NO completion marker (crashed/partial conversion) -- reconverting from scratch")

    # Real API: download_lichess_months(cfg, workdir) -> list[Path] in workdir/raw/
    month_cfg = {
        "lichess_elite": {
            # Elite DB host (linked from database.lichess.org); a toml
            # lichess_elite.base_url in the cloned repo wins if set.
            "base_url": ((_toml_cfg.get("lichess_elite") or {}).get("base_url")
                         if "_toml_cfg" in globals() else None) or "https://database.nikonoel.fr/",
            "months": [month],
        },
        "data": {"max_work_gb": 13.0, "label_depth": LABEL_DEPTH},
    }
    print(f"[{month}] downloading Lichess elite PGN (.zip -> extracted .pgn) via download_lichess_months ...")
    pgn_zst = str(download_lichess_months(month_cfg, WORKDIR)[0])
    print(f"[{month}] downloaded: {pgn_zst} ({os.path.getsize(pgn_zst)} bytes)")
    out_prefix = os.path.join(DATA_DIR, f"lichess_elite_{month}")

    pgn_stream = open_pgn(pgn_zst)
    try:
        labeller = StockfishLabeller(STOCKFISH_BIN, depth=LABEL_DEPTH)
        try:
            # Real API: convert_stream(stream, labeller, out_prefix, workdir=WORKDIR, label_stride=N)
            # -> {"games", "positions", "val_positions", "shards": [...]} with shard
            # files named <out_prefix>_train_NNNNN.nkbin / <out_prefix>_val_NNNNN.nkbin
            result = convert_stream(pgn_stream, labeller, out_prefix, workdir=WORKDIR,
                                    label_stride=LABEL_STRIDE)
            month_shards = [str(p) for p in result["shards"]]
            n_records = result["positions"]
            # Audit C3: NEVER delete the raw PGN after an empty/degenerate
            # conversion -- that data would be irrecoverable.
            assert int(result.get("games", 0)) > 0 and int(result.get("positions", 0)) > 0, (
                f"conversion produced games={result.get('games')} positions={result.get('positions')}; "
                "keeping raw PGN for inspection instead of deleting it"
            )
        finally:
            labeller.close()
    finally:
        pgn_stream.close()

    os.remove(pgn_zst)  # hard rule: delete the raw download right after a VERIFIED conversion
    train_shards = [p for p in month_shards if "_train_" in os.path.basename(p)]
    val_shards = [p for p in month_shards if "_val_" in os.path.basename(p)]
    SHARD_PATHS.extend(train_shards)  # trained on in cell 7
    VAL_PATHS.extend(val_shards)  # held-out only: passed as val_paths, never trained on
    print(
        f"[{month}] converted games={result['games']} positions={n_records} "
        f"shards={month_shards}; deleted raw {pgn_zst}"
    )

    # Audit H4: budget counts the WHOLE working dir (repo clone + data).
    usage = disk_usage_bytes(BUDGET_ROOT)
    print(
        f"[{month}] disk_usage_bytes(BUDGET_ROOT)={usage} ({usage / 1e9:.2f} GB / 13.00 GB)"
    )
    assert_within_budget(BUDGET_ROOT)

print(f"SHARD_PATHS (train shards, {len(SHARD_PATHS)}):")
for _path in SHARD_PATHS:
    print(f"  {_path}  ({os.path.getsize(_path)} bytes)")
print(f"VAL_PATHS (held-out val shards, {len(VAL_PATHS)}):")
for _path in VAL_PATHS:
    print(f"  {_path}  ({os.path.getsize(_path)} bytes)")''',
    ),
    (
        "code",
        r'''# --- Cell 7: HF resume + train (checkpoint to HF every 30 min) ---
import os

import torch
from trainer.checkpoint_hf import HFCheckpointUploader
from trainer.export import export_bytes
from trainer.train import train_loop

os.makedirs(OUT_DIR, exist_ok=True)

# Audit H2: bridge the Kaggle Secret into the environment -- HFCheckpointUploader
# reads HF_TOKEN from os.environ, and Kaggle Secrets are NOT auto-exported
# there. Without this bridge every 30-min upload 401s (and train_loop would
# swallow it, silently running 12h with zero backups). Fail LOUDLY instead.
try:
    from kaggle_secrets import UserSecretsClient
    os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
    print("HF_TOKEN loaded from Kaggle Secret (value never printed)")
except Exception as _secret_exc:
    # Print only the exception TYPE (audit R3 Low): exception text is
    # never printed anywhere in this notebook, redaction discipline.
    print(f"WARNING: could not load HF_TOKEN via UserSecretsClient ({type(_secret_exc).__name__}); "
          "falling back to any pre-set HF_TOKEN env var")

uploader = HFCheckpointUploader(REPO_ID)
assert uploader.token, (
    "HF_TOKEN is missing. Add a Kaggle Secret named HF_TOKEN "
    "(Settings -> Secrets, write token for neko-i-am-a-cat/nekofish) and "
    "re-run this cell -- otherwise every checkpoint upload will fail."
)
print("HF token present (masked): ***")
latest = os.path.join(OUT_DIR, "latest.pt")

resumed = uploader.download_latest(latest, expected_sha256="auto")
if resumed:
    # Audit C1/M4: a downloaded latest.pt is UNTRUSTED until it loads
    # with weights_only=True (no pickle code execution in this kernel,
    # which holds the HF_TOKEN secret). Corrupt file -> fresh start.
    try:
        _probe = torch.load(latest, map_location="cpu", weights_only=True)
        print(f"RESUMED from HF latest.pt: {latest} ({os.path.getsize(latest)} bytes), "
              f"step={_probe.get('step') if isinstance(_probe, dict) else '?'}")
        del _probe
    except Exception as _corrupt_exc:
        print(f"WARNING: downloaded latest.pt failed weights_only load ({_corrupt_exc}); "
              "renaming to latest.pt.bad and starting fresh")
        os.replace(latest, latest + ".bad")
        resumed = False
else:
    print(f"no HF checkpoint found at {REPO_ID} — training from scratch (latest.pt will be created + uploaded).")


def checkpoint_callback(latest_path, metrics):
    """train_loop callback(latest_path, metrics) -> export step net + HF upload.

    train_loop creates its own model internally, so recover the weights from
    the checkpoint file it just wrote: torch.load -> model state -> export.
    """
    metrics = dict(metrics or {})
    step = int(metrics.get("step", metrics.get("global_step", 0)) or 0)
    ckpt = torch.load(latest_path, map_location="cpu", weights_only=True)
    state = ckpt
    if isinstance(ckpt, dict):
        for _key in ("model", "model_state", "state_dict"):
            if _key in ckpt:
                state = ckpt[_key]
                break
    # Strip DataParallel "module." prefixes (train_loop may wrap the model).
    state = {
        (k[len("module."):] if k.startswith("module.") else k): v
        for k, v in dict(state).items()
    }
    step_path = os.path.join(OUT_DIR, f"step_{step}.nnue")
    with open(step_path, "wb") as f:
        f.write(export_bytes(state))
    try:
        # Audit H5 (R2): verify quantization BEFORE uploading to forever-HF
        # (CLI callback does this; notebook callback must too).
        from trainer.export import verify_quantized
        _report = verify_quantized(step_path, state, [[0, 1, 2, 3], [4, 5, 6, 7, 8, 9], []])
        print(f"[checkpoint] quant verify: {_report}")
        assert int(_report.get("maxAbsErrCp", 0)) <= 200, (
            f"quantized net diverges by {_report['maxAbsErrCp']} cp (>200); refusing upload"
        )
        uploader.upload_checkpoint(latest_path, step_path, metrics)
        print(f"[checkpoint] step={step}: exported {step_path}; uploaded latest.pt + step net + metrics to {REPO_ID}")
    finally:
        # Audit H4/H5: HF keeps every step forever; locally the exported
        # net is scratch -- delete after upload ATTEMPT (finally) so
        # failed-upload sessions cannot accumulate 50 MB per checkpoint.
        try:
            os.remove(step_path)
        except OSError:
            pass
    return step_path


FINAL_METRICS = train_loop(
    train_paths=SHARD_PATHS,
    val_paths=globals().get("VAL_PATHS") or None,
    out_dir=OUT_DIR,
    batch_size=BATCH,
    lr=LR,
    checkpoint_seconds=CHECKPOINT_SECONDS,
    resume_from=latest if resumed else None,
    checkpoint_callback=checkpoint_callback,
    workdir=BUDGET_ROOT,
)
print("train_loop done. FINAL_METRICS =", FINAL_METRICS)''',
    ),
    (
        "code",
        r'''# --- Cell 8: final export + upload once more, then summary ---
import os

import torch
from trainer.checkpoint_hf import HFCheckpointUploader
from trainer.data import disk_usage_bytes
from trainer.export import export_bytes

latest = os.path.join(OUT_DIR, "latest.pt")
if not os.path.isfile(latest):
    raise FileNotFoundError(
        f"no latest.pt at {latest} — run cell 7 (HF resume + train) first; "
        "training saves latest.pt locally and uploads it to HF every 30 min."
    )

if "FINAL_METRICS" not in globals() or not FINAL_METRICS:
    raise RuntimeError(
        "FINAL_METRICS is undefined/empty -- run cell 7 (HF resume + train) "
        "in THIS session first; refusing to upload sparse metrics that "
        "would clobber the rich per-step metrics JSON on HF."
    )
metrics = dict(FINAL_METRICS)
ckpt = torch.load(latest, map_location="cpu", weights_only=True)
state = ckpt
ckpt_step = 0
if isinstance(ckpt, dict):
    ckpt_step = int(ckpt.get("step", ckpt.get("global_step", 0)) or 0)
    for _key in ("model", "model_state", "state_dict"):
        if _key in ckpt:
            state = ckpt[_key]
            break
state = {
    (k[len("module."):] if k.startswith("module.") else k): v
    for k, v in dict(state).items()
}
step = int(metrics.get("step", metrics.get("global_step", ckpt_step)) or ckpt_step)
if not metrics:
    metrics = {"step": step}
step_path = os.path.join(OUT_DIR, f"step_{step}.nnue")
with open(step_path, "wb") as f:
    f.write(export_bytes(state))

uploader = HFCheckpointUploader(REPO_ID)
uploader.upload_checkpoint(latest, step_path, metrics)
print(f"[final] uploaded latest.pt + {step_path} + metrics to {REPO_ID}")
try:
    os.remove(step_path)  # HF keeps it; local copy is scratch (audit H4)
    step_path_local_note = "(deleted locally after upload; on HF)"
except OSError:
    step_path_local_note = ""

usage = disk_usage_bytes(BUDGET_ROOT)
print("=" * 80)
print(f"nekofish training summary (final step may repeat the last 30-min checkpoint upload):")
print(f"  HF repo:        {REPO_ID}  (latest.pt + checkpoints/step_{step}.nnue + metrics)")
print(f"  final metrics:  {metrics}")
print(f"  latest.pt:      {latest} ({os.path.getsize(latest)} bytes)")
print(f"  step net:       {step_path} {step_path_local_note}")
print(f"  data shards:    {len(SHARD_PATHS)}")
print(f"  disk usage:     {usage} bytes ({usage / 1e9:.2f} GB / 13.00 GB budget)")
print("IMPORTANT: keep/download this notebook's output logs (Save Version / download")
print("outputs) — they are the training record. Verify the step net + metrics on the")
print("HF repo, then download the .nnue locally and measure Elo honestly (never")
print("claim 3100 unmeasured). A new Kaggle session resumes by re-running cells 2, 3, 4, 5, 6, 7.")
print("=" * 80)''',
    ),
]


def _source_lines(source: str) -> list[str]:
    """Split a cell source string into nbformat list-of-lines form."""
    return source.strip("\n").splitlines(keepends=True)


def build_notebook() -> dict:
    """Build the nbformat 4 notebook dict from CELLS."""
    cells = []
    for idx, (cell_type, source) in enumerate(CELLS, start=1):
        if cell_type not in ("markdown", "code"):
            raise ValueError(f"cell {idx}: unknown cell_type {cell_type!r}")
        cell = {
            "cell_type": cell_type,
            "id": f"cell-{idx:04d}",
            "metadata": {},
            "source": _source_lines(source),
        }
        if cell_type == "code":
            cell["execution_count"] = None
            cell["outputs"] = []
        cells.append(cell)
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def _joined_source(cell: dict) -> str:
    source = cell.get("source", "")
    return "".join(source) if isinstance(source, list) else source


def check_notebook(nb: dict, label: str = "") -> tuple[int, int]:
    """Validate nbformat fields and compile() every code cell.

    Returns (total_cells, code_cells). Raises AssertionError/ SyntaxError.
    """
    assert nb["nbformat"] == 4, f"{label}: nbformat != 4"
    assert nb["nbformat_minor"] == 5, f"{label}: nbformat_minor != 5"
    kernelspec = nb["metadata"]["kernelspec"]
    assert kernelspec["name"] == "python3", f"{label}: kernelspec.name != python3"
    assert kernelspec["language"] == "python", f"{label}: kernelspec.language != python"
    assert nb["metadata"]["language_info"]["name"] == "python", (
        f"{label}: language_info.name != python"
    )
    cells = nb["cells"]
    assert len(cells) >= 8, f"{label}: expected >= 8 cells, got {len(cells)}"
    ids = [c.get("id") for c in cells]
    assert len(set(ids)) == len(ids), f"{label}: duplicate cell ids {ids}"
    code_cells = 0
    for i, cell in enumerate(cells, start=1):
        if cell["cell_type"] == "code":
            code_cells += 1
            compile(_joined_source(cell), f"<{label} cell {i}>", "exec")
    return len(cells), code_cells


def main() -> None:
    nb = build_notebook()
    total, code = check_notebook(nb, label="generated")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(
        json.dumps(nb, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    loaded = json.loads(OUTPUT.read_text(encoding="utf-8"))
    total2, code2 = check_notebook(loaded, label="written")
    assert (total, code) == (total2, code2), "cell counts changed after JSON round-trip"
    markdown = total2 - code2
    print(
        f"OK wrote {OUTPUT} cells={total2} code_cells={code2} "
        f"markdown_cells={markdown} nbformat=4.5"
    )
    print("compile check: all code cells compiled OK (pre-write and post-write)")


if __name__ == "__main__":
    main()
