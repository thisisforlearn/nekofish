# nekofish — ONE-PASTE Kaggle cell

**HF account:** `neko-i-am-a-cat`  
**HF repo:** https://huggingface.co/neko-i-am-a-cat/nekofish  
**GitHub (source):** https://github.com/thisisforlearn/nekofish

## How to use (30 seconds)

1. Create a **new Kaggle notebook**.
2. Settings → Accelerator: **GPU T4 x2** · Internet: **ON** · add Secret **`HF_TOKEN`** (write token for `neko-i-am-a-cat/nekofish`).
3. Delete the default cell, **paste the entire code block below into ONE cell**, press Run.
4. It downloads everything it needs (Python deps, this repo, Stockfish `sf_19` teacher, Lichess elite month), converts data, then trains — uploading a checkpoint to the HF repo **every 30 minutes**. If the session dies, paste+run again in a new session: it resumes from HF exactly where it left off.

Optional edits **before** running: `MONTHS` (default `["2025-11"]`, the latest verified elite month) and `LABEL_DEPTH`/`LABEL_STRIDE` at the top of the cell.

```python
# === NEKOFISH ONE-PASTE BOOTSTRAP ============================================
# Paste into ONE new Kaggle notebook cell and Run. Downloads everything,
# then trains with HF checkpoints every 30 min.
#   HF account : neko-i-am-a-cat
#   HF repo    : https://huggingface.co/neko-i-am-a-cat/nekofish
#   GitHub     : https://github.com/thisisforlearn/nekofish
# EDIT-ME (optional): months + labelling economics
MONTHS = ["2025-11"]          # Lichess elite YYYY-MM at database.nikonoel.fr
LABEL_DEPTH = 12              # Stockfish teacher depth
LABEL_STRIDE = 2              # label every 2nd ply (2 = 2x faster labelling)

import glob, importlib.util, json, os, shutil, subprocess, sys

HF_ACCOUNT = "neko-i-am-a-cat"
HF_REPO = "neko-i-am-a-cat/nekofish"
HF_URL = "https://huggingface.co/neko-i-am-a-cat/nekofish"
REPO_DIR = "/kaggle/working/nekofish"
REPO_URL = "https://github.com/thisisforlearn/nekofish.git"
WORKDIR = "/kaggle/working/nekofish_data"
BUDGET_ROOT = "/kaggle/working"   # hard <13GB budget counted over this tree
DATA_DIR = os.path.join(WORKDIR, "data")
OUT_DIR = os.path.join(WORKDIR, "out")
STOCKFISH_URL = ("https://github.com/official-stockfish/Stockfish/releases/"
                 "download/sf_19/stockfish-linux-x86-64-universal.tar.gz")

print("=" * 78)
print(f"HF ACCOUNT : {HF_ACCOUNT}")
print(f"HF REPO    : {HF_URL}")
print("=" * 78)

# 1) Python deps (install only what is missing)
for _pkg, _mod in [("python-chess", "chess"), ("zstandard", "zstandard"),
                   ("huggingface_hub", "huggingface_hub"), ("tqdm", "tqdm")]:
    if importlib.util.find_spec(_mod) is None:
        print(f"installing {_pkg} ...")
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", _pkg], check=True)

# 2) Clone nekofish (to a .partial dir first, so a crashed clone is never trusted)
if os.path.isdir(os.path.join(REPO_DIR, ".git")):
    print(f"repo already present: {REPO_DIR}")
else:
    _tmp = REPO_DIR + ".partial"
    if os.path.isdir(_tmp):
        shutil.rmtree(_tmp)
    subprocess.run(["git", "clone", REPO_URL, _tmp], check=True)
    if os.path.isdir(REPO_DIR):
        shutil.rmtree(REPO_DIR)
    os.replace(_tmp, REPO_DIR)
sys.path.insert(0, REPO_DIR)
os.chdir(REPO_DIR)
_head = subprocess.run(["git", "-C", REPO_DIR, "rev-parse", "HEAD"],
                       capture_output=True, text=True, check=False)
print("repo HEAD:", (_head.stdout or "").strip() or "<unknown>")

# 3) HF token from Kaggle Secret -> env (fail LOUDLY if absent; uploads would 401 silently)
try:
    from kaggle_secrets import UserSecretsClient
    os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
    print("HF_TOKEN loaded from Kaggle Secret (value never printed)")
except Exception as _e:
    print(f"WARNING: UserSecretsClient failed ({type(_e).__name__}); "
          "falling back to any pre-set HF_TOKEN env var")
from trainer.checkpoint_hf import HFCheckpointUploader
_uploader0 = HFCheckpointUploader(HF_REPO)
assert _uploader0.token, ("HF_TOKEN missing: add a Kaggle Secret named HF_TOKEN "
                          "(write token for neko-i-am-a-cat/nekofish) and re-run.")
print(f"HF token present for repo {HF_REPO} (masked): ***")

# 4) GPU check (expect 2x Tesla T4 = Kaggle free GPU T4 x2)
import torch
print("torch:", torch.__version__, "| cuda:", torch.cuda.is_available(),
      "| devices:", torch.cuda.device_count())
for _i in range(torch.cuda.device_count()):
    _p = torch.cuda.get_device_properties(_i)
    print(f"GPU {_i}: {_p.name} {_p.total_memory / 1024**3:.1f} GiB")
assert torch.cuda.is_available(), "No CUDA GPU: Settings -> Accelerator = GPU T4 x2, then restart runtime."

# 5) Download Stockfish teacher (verified sf_19 linux x86-64 asset) + probe it
from tools.download_data import download_stockfish, download_lichess_months
for _d in (WORKDIR, DATA_DIR, OUT_DIR):
    os.makedirs(_d, exist_ok=True)
STOCKFISH_BIN = str(download_stockfish(
    {"stockfish": {"url": STOCKFISH_URL, "binary_path": ""},
     "data": {"max_work_gb": 13.0}}, WORKDIR))
print("Stockfish teacher:", STOCKFISH_BIN)

# 6) Data: per month download elite zip -> extract .pgn -> label+convert -> delete raw.
#    Marker-gated: a crashed conversion is reconverted, never trusted.
from trainer.data import assert_within_budget, disk_usage_bytes
from tools.pgn_to_nkbin import StockfishLabeller, convert_stream, open_pgn

SHARD_PATHS, VAL_PATHS = [], []
for month in MONTHS:
    prefix = os.path.join(DATA_DIR, f"lichess_elite_{month}")
    marker = f"{prefix}_complete.json"
    train_now = sorted(glob.glob(f"{prefix}_train_*.nkbin"))
    if train_now and os.path.isfile(marker):
        _meta = json.load(open(marker))
        _missing = [p for p in _meta.get("shards", []) if not os.path.isfile(p)]
        if int(_meta.get("positions", 0)) > 0 and not _missing:
            print(f"[{month}] complete marker verified, skipping conversion")
            SHARD_PATHS.extend(train_now)
            VAL_PATHS.extend(sorted(glob.glob(f"{prefix}_val_*.nkbin")))
            continue
    print(f"[{month}] downloading elite zip (database.nikonoel.fr) ...")
    pgn_path = str(download_lichess_months(
        {"lichess_elite": {"base_url": "https://database.nikonoel.fr/",
                           "months": [month]},
         "data": {"max_work_gb": 13.0}}, WORKDIR)[0])
    print(f"[{month}] converting {pgn_path} (depth={LABEL_DEPTH} stride={LABEL_STRIDE}) ...")
    _stream = open_pgn(pgn_path)
    try:
        _lab = StockfishLabeller(STOCKFISH_BIN, depth=LABEL_DEPTH)
        try:
            result = convert_stream(_stream, _lab, prefix, workdir=WORKDIR,
                                    label_stride=LABEL_STRIDE)
        finally:
            _lab.close()
    finally:
        _stream.close()
    assert result["games"] > 0 and result["positions"] > 0, result
    os.remove(pgn_path)  # raw deleted ONLY after a verified conversion
    SHARD_PATHS.extend(p for p in result["shards"] if "_train_" in os.path.basename(p))
    VAL_PATHS.extend(p for p in result["shards"] if "_val_" in os.path.basename(p))
    print(f"[{month}] games={result['games']} positions={result['positions']} "
          f"disk={disk_usage_bytes(BUDGET_ROOT)/1e9:.2f}/13 GB")
    assert_within_budget(BUDGET_ROOT)
assert SHARD_PATHS, "no train shards produced -- check MONTHS and logs above"

# 7) Resume from HF (SHA-pinned + weights_only probe), then train with
#    a checkpoint upload every 30 min: latest.pt + step net + metrics.
from trainer.export import export_bytes, verify_quantized
from trainer.train import train_loop

latest = os.path.join(OUT_DIR, "latest.pt")
resumed = _uploader0.download_latest(latest, expected_sha256="auto")
if resumed:
    try:
        _probe = torch.load(latest, map_location="cpu", weights_only=True)
        print(f"RESUMED from {HF_URL} latest.pt step={_probe.get('step')}")
    except Exception as _e:
        print(f"WARNING: downloaded checkpoint failed load ({type(_e).__name__}); "
              "renaming to .bad and starting fresh")
        os.replace(latest, latest + ".bad")
        resumed = False
else:
    print(f"no checkpoint at {HF_URL} yet -- training from scratch")


def checkpoint_callback(latest_path, metrics):
    metrics = dict(metrics or {})
    step = int(metrics.get("step", 0) or 0)
    ckpt = torch.load(latest_path, map_location="cpu", weights_only=True)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    state = {(k[len("module."):] if k.startswith("module.") else k): v
             for k, v in dict(state).items()}
    step_path = os.path.join(OUT_DIR, f"step_{step}.nnue")
    with open(step_path, "wb") as f:
        f.write(export_bytes(state))
    try:
        report = verify_quantized(step_path, state, [[0, 1, 2, 3], [4, 5, 6, 7, 8, 9], []])
        print(f"[checkpoint] quant verify maxAbsErrCp={report['maxAbsErrCp']}")
        assert int(report["maxAbsErrCp"]) <= 200, "quantized net diverged; refusing upload"
        _uploader0.upload_checkpoint(latest_path, step_path, metrics)
        print(f"[checkpoint] step={step} uploaded to {HF_URL} "
              f"(latest.pt + step_{step}.nnue + metrics)")
    finally:
        try:
            os.remove(step_path)  # HF keeps it forever; local copy is scratch
        except OSError:
            pass
    return step_path


FINAL_METRICS = train_loop(
    train_paths=SHARD_PATHS, val_paths=VAL_PATHS or None, out_dir=OUT_DIR,
    batch_size=4096, lr=1e-3, checkpoint_seconds=1800,
    resume_from=latest if resumed else None,
    checkpoint_callback=checkpoint_callback, workdir=BUDGET_ROOT,
)
print("=" * 78)
print("DONE. Metrics:", FINAL_METRICS)
print(f"Checkpoints (every step net kept): {HF_URL}")
print("=" * 78)
```
