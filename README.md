# nekofish

HalfKA-style NNUE chess engine (own NKNN1 format, NOT Stockfish-compatible) with a Kaggle-GPU PyTorch trainer checkpointing to Hugging Face every 30 minutes.

## Author and licence

- Author: Vaibhav (legal name)
- Copyright (C) 2026 Vaibhav
- Licence: GPL-3.0-only — https://www.gnu.org/licenses/gpl-3.0.en.html (the `LICENSE` file in this repository carries the full text)

## Official places

The official places where the code is available is at:
1. github - https://github.com/thisisforlearn/nekofish (most updated)
2. gitlab - https://gitlab.com/neko-meow/nekofish
3. email request:
   a. nekomeowpurr@proton.me
   b. nekosite@proton.me (backup)

Hugging Face: https://huggingface.co/neko-i-am-a-cat/nekofish

The HF repository is created automatically by the trainer uploader on its first checkpoint upload (create_repo exist_ok); until the first Kaggle run completes a checkpoint it may not exist yet. Every exported step_<step>.nnue + metrics is kept forever; latest.pt (full resume) and latest_metrics.json are overwritten.

## Contributing and commit rules

The code can be committed by using the official project links in this README through: 1. GitHub.com 2. by e-mail. Priority: a. nekomeowpurr@proton.me b. nekosite@proton.me (backup). If you want to give a suggestion for the project, you can email by suggestion to the same addresses.

All commits are credited to https://github.com/thisisforlearn (author Vaibhav).

## What it is

nekofish is a chess engine plus its own training pipeline, built as one project:

- a C++ UCI engine that evaluates positions with a HalfKA-style NNUE in its own quantized NKNN1 net format (deliberately **not** Stockfish-compatible: the nets cannot be loaded by Stockfish binaries, and Stockfish nets cannot be loaded by nekofish);
- a PyTorch trainer that runs on Kaggle GPU and checkpoints to Hugging Face every 30 minutes;
- a data pipeline that turns Lichess elite games into training shards labelled by a Stockfish teacher binary.

The design contract shared by the trainer and the engine is [`docs/SPEC.md`](docs/SPEC.md). Where this README and the SPEC disagree, the SPEC is authoritative — but they are kept in sync.

### Network architecture

The net is identical in the trainer (float) and in the C++ engine (quantized):

| Property | Value |
|---|---|
| Feature set | HalfKA-style, king-bucket-indexed piece-square features |
| King buckets | 32 buckets × 768 = 24576 feature-transformer (FT) inputs |
| Bucket mirroring | Buckets are mirrored so only the king's half of the board matters: if the oriented king file is >= 4, squares are mirrored horizontally (`square ^= 7`); `bucket = rank(king)*4 + file(king)` in 0..31 |
| Perspectives | Dual-perspective: separate accumulators oriented by White's king and by Black's king; the side-to-move accumulator is used for the score |
| FT layer | 24576 inputs, L1 = 1024 hidden units, feature-major weight rows |
| Activation | Clipped ReLU: `clamp(acc, 0, 1)` in float (not squared clipped ReLU) |
| Head | Single linear output on the clipped accumulator |
| Quantized inference (engine) | QA = 256, QB = 128; output scaled by OUT_SCALE = 600 to centipawns, clamped to [-31000, 31000] in search |
| Net file | NKNN1 (magic `NKNN0001`, version 1), little-endian, exact-size validated by the loader, with an FNV-1a 64-bit footer over all preceding bytes |

### C++ engine

- Negamax alpha-beta search with quiescence (captures, stand-pat), iterative deepening, and a persistent transposition table across `go()` calls.
- Repetition detection over the in-tree path hashes **and** the UCI game history; twofold repetition inside search counts as a draw. The 50-move rule is also applied.
- NNUE accumulators for both perspectives are maintained incrementally; a release test requires `evaluate(incremental) == evaluate(from-scratch)` exactly in integer arithmetic.
- Standard UCI subset: `uci`, `isready`, `ucinewgame`, `position startpos/fen ... moves ...`, `go depth/wtime/btime/winc/binc/movestogo/infinite`, `stop`, `quit`, plus `setoption name EvalFile value <path>` and `setoption name Threads`.
- Material fallback evaluation (with piece-square tables) is used when no net is loaded; the engine never crashes without a net.
- Command-line modes: no arguments starts the UCI loop; `--bench` runs a fixed-depth bench printing nodes/nps; `perft <depth> [fen]` prints perft counts; `--selfplay N` plays N engine-vs-engine games as a smoke test.

### Trainer

- PyTorch model: the feature transformer is an `nn.EmbeddingBag(24576, 1024, mode='sum')` plus an FT bias, followed by a linear head on `clamp(acc, 0, 1)` for the side-to-move accumulator only.
- Optimizer AdamW with cosine learning-rate schedule; the schedule denominator is persisted in checkpoints and reused verbatim on resume.
- Multi-GPU: manual row-split replicas over all CUDA devices with custom scatter and row-weighted gradient sync, because `nn.DataParallel` is incompatible with EmbeddingBag offsets — it chunks indices/offsets independently and crashes.
- bf16 autocast where supported, otherwise fp32. Streaming NKBIN reader (no full-dataset RAM materialization). Progress bar to stderr (tqdm if available). Checkpoints load downloaded files with `torch.weights_only=True` because `latest.pt` from HF is untrusted input.
- Every 30 minutes (and at the end / on exit signals) the trainer exports a quantized `step_<step>.nnue` (NKNN1) plus `step_<step>_metrics.json`, uploads them to Hugging Face, and overwrites `latest.pt` (full resume state: model + optimizer + step + elapsed).

### Data pipeline

- Source: Lichess elite PGN months (`lichess_elite_YYYY-MM.zip` from `https://database.nikonoel.fr/`, the Lichess Elite Database linked from database.lichess.org; configured in `config/data_sources.toml`) → a Stockfish teacher binary labels positions at a configurable depth (default 12, single-PV) every `LABEL_STRIDE` plies → `NKBIN001` shards (72-byte records: pieces, side to move, game result, teacher score in centipawns).
- Hard disk budget: < 13 GB at any time (`MAX_WORK_BYTES`), enforced before creating each file and counted over the whole `/kaggle/working` tree on Kaggle; consumed raw `.pgn` downloads are deleted after conversion (their `.zip` right after extraction). Locally at most 2 full checkpoints are kept.
- Completion-marker certification: a month's conversion is only treated as done once its `<prefix>_complete.json` marker exists and its shards verify; shards without a marker are partial output from a crashed run and are reconverted from scratch.
- Train/val split is **by game** (by source file/game shard), never random per-position across the same game.
- No-look-ahead rule (hard): features are a pure function of (piece placement, side to move). Labels (teacher score, game result) are targets only and are never inputs. Castling rights, en-passant square and clocks are not features in v1 (documented simplification).

## Kaggle quickstart

The full runbook is [`kaggle/README.md`](kaggle/README.md) — follow it step by step. Summary:

- **GPU T4 x2 is the only free Kaggle GPU** (since the P100 retirement on 2026-09-15), ~30 GPU-hours/week quota, 12-hour max sessions. Re-verify these facts at run time; Kaggle terms change.
- Notebook Settings: Accelerator = GPU T4 x2, Internet = ON (needed to clone the repo, download Lichess/Stockfish, and upload to HF), phone-verified account.
- Add a Kaggle Secret named **`HF_TOKEN`** holding a Hugging Face token with write access to `neko-i-am-a-cat/nekofish`. Never paste the token into a cell, never log it, never commit it.
- Edit the CONFIG cells (`MONTHS`, and a verified Stockfish release `STOCKFISH_URL`) before Run-All, then run the cells in order. The notebook is generated by `python tools/make_notebook.py` — edit that generator, not the `.ipynb` directly.
- Resume semantics: weights resume from HF `latest.pt`; data does not (shards live only on the ephemeral session disk and must be rebuilt in a fresh session). A successful save is the HF upload every 30 minutes — if a session dies you lose < 30 minutes of training since the last upload, nothing older.
- Conversion economics, honestly: depth-12 labelling every 2nd ply (`LABEL_STRIDE = 2` in the notebook CONFIG) ran at ~5-8k positions/sec pipeline throughput measured locally, so a month of elite games takes hours, not minutes. Estimate your run from the first shard logs rather than assuming a month fits comfortably in one session; one month per fresh session is a safe default, and the 13 GB budget counts the whole `/kaggle/working` tree.

After training, verify `latest.pt`, `checkpoints/step_<step>.nnue` and the metrics JSON on the HF repo, download the net locally, and measure Elo honestly (see below).

## Build

### C++ engine (Windows/MSYS2 ucrt64, GCC + CMake + Ninja)

```powershell
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build
```

CMake options:

| Option | Default | Meaning |
|---|---|---|
| `NEKOFISH_AVX2` | ON on x86_64 | Compile the core with `-mavx2` (AVX2 NNUE kernels); the target machine (i5-1335U) has AVX2 |
| `NEKOFISH_NATIVE` | OFF | Build with `-march=native` for the local machine instead |
| `NEKOFISH_SANITIZERS` | OFF | Build with ASan+UBSan (`-fsanitize=address,undefined`) |

Note on sanitizers: `NEKOFISH_SANITIZERS=ON` needs `libasan`/`libubsan`, which the author's MSYS2 install lacked, so the shipped verification used a `_GLIBCXX_DEBUG` build instead:

```powershell
cmake -S . -B build-gdebug -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS="-D_GLIBCXX_DEBUG -fstack-protector-strong"
cmake --build build-gdebug -j
ctest --test-dir build-gdebug
```

### Python trainer / tools

```powershell
python -m pip install -r requirements.txt
python -m trainer.train --help
python -m pytest trainer/tests -q
```

The trainer test suite has 16 tests. (On Kaggle, torch/numpy come with the Kaggle image; `requirements.txt` adds python-chess, zstandard, huggingface_hub and tqdm.)

## Measured results

Everything in this section was measured on the author's machine/configurations noted. Nodes-per-second figures are speed measurements only and say nothing about playing strength. Nothing here is extrapolated to other depths, hardware, or nets.

### Engine bench (speed only, untrained net)

Configuration: i5-1335U, depth 5, startpos + kiwipete, using an **untrained** smoke net purely so the NNUE path is exercised for speed measurement. The two rows search different trees (different evals → different pruning), so nps is **not** a pure eval-cost comparison.

| Eval path | Nodes | NPS |
|---|---|---|
| NNUE (untrained smoke net) | 760,636 | 502,015 |
| Material fallback (no net) | 296,362 | 1,190,577 |

### Correctness

- Perft is exact on 6 standard positions (e.g. startpos depth 4 = 197281).
- C++ test suites: 2/2 pass — 139 board checks, plus NNUE/search tests including incremental-accumulator == from-scratch-refresh exactness and mate-in-1 finding.
- Python trainer tests: 16 tests pass (`python -m pytest trainer/tests -q`).
- Trainer → export → engine cross-check: float (trainer) vs quantized (engine) evaluation agreed within 5 cp on startpos for a tiny overfit smoke net.
- Export verification (quantized forward reimplemented in numpy): quantization error ~3-16 cp at random init.

### Strength

Strength target: 3100 Elo is the project's aspiration. It has NOT been measured and is NOT claimed for any current net. No trained net ships in this repository (`build\nekofish.nnue` in a local build dir, if present, is an untrained smoke-test artifact). Measure honestly: play the exported .nnue under the nekofish UCI engine against Stockfish at fixed nodes/time (e.g. via cutechess-cli) over hundreds of games and report SPRT/Elo with error bars.

## Local CPU labeller (`nekofish_label`)

Ultra-optimized C++ CLI that labels PGN data with Stockfish on this machine's CPU — 6 worker threads, each driving its own single-threaded Stockfish process, bounded queues (flat RAM on multi-GB files), streaming NKBIN001 shard writer, live progress bar. Output shards are exactly the trainer's format (verified cross-language: C++ writer → Python strict reader).

One-time downloads (project dir only):

```powershell
mkdir data\stockfish, data\raw, data\labelled -Force
curl.exe -L "https://github.com/official-stockfish/Stockfish/releases/download/sf_19/stockfish-windows-x86-64-universal.zip" -o data\stockfish\stockfish.zip
curl.exe -L "https://database.nikonoel.fr/lichess_elite_2025-11.zip" -o data\raw\lichess_elite_2025-11.zip
python -c "import zipfile; zipfile.ZipFile('data/stockfish/stockfish.zip').extractall('data/stockfish'); zipfile.ZipFile('data/raw/lichess_elite_2025-11.zip').extractall('data/raw')"
```

Run (recommended settings — measured 117 positions/sec burst on the i5-1335U at pure depth 12):

```powershell
.\build\nekofish_label.exe --pgn data\raw\lichess_elite_2025-11.pgn --stockfish data\stockfish\stockfish.exe --out data\labelled\nekofish --depth 12 --threads 12 --engine-priority high --stride 2
```

> **Why `--engine-priority high` matters (measured 2.15×):** our hidden Stockfish children were being throttled at normal priority (Windows QoS/EcoQoS heuristics demote background processes; the documented opt-out is `PROCESS_POWER_THROTTLING` with `StateMask=0`, also applied). `HIGH_PRIORITY_CLASS` + throttling-off restored full sustained clocks (52.2 → 112.4 pos/s at 8 threads, identical positions/depth). If your throughput looks capped near ~15–50 pos/s, check this first.

Notes:

- Measured on the i5-1335U at pure depth 12 (identical position sets): baseline 44.6 pos/s → game-affinity+cache 47.9 (6 threads) → 58.2 (8 threads) → 60.9 (12 threads), and **`--engine-priority high` gave 112–121 pos/s sustained** (12,000-position run, windows 110–144 — Windows EcoQoS was throttling the hidden engines; see above). Without the priority fix, sustained rates decay as the laptop throttles (one heat-soaked 200-game run averaged 14.8 pos/s). The 2025-11 month has 280,246 games ≈ 12.8M positions at stride 2 — at ~110 pos/s sustained that is roughly **32 h** of continuous labelling. Depth-capped labels are weaker on hard positions; depth 12 is the quality reference. `--max-nodes N` is supported as an alternative cap (average depth-12 cost measured at ~17.7k nodes/position).
- Optimizations that do not change labels: per-game worker affinity (each Stockfish keeps its transposition table warm across consecutive positions of the same game) and a position-label cache keyed by board hash (exact duplicates reuse the identical cp; measured ~1.8% hit rate on the first 4,000 positions). Core pinning (`--affinity p4`) measured *slower* on this machine (41.9 vs 47.9 pos/s — oversubscribing the 4 P-core threads) and is off by default. Reproduce measurements with `python tools/bench_labeller.py --pgn data/raw/lichess_elite_2025-11.pgn --stockfish data/stockfish/stockfish.exe`.
- Ctrl+C aborts cleanly (engines are shut down, in-flight shard `.tmp` removed, no marker, exit 130); re-running pre-cleans the prefix and rebuilds deterministically.
- `<prefix>_complete.json` is written **only** for a certified-complete conversion (zero labeller failures, zero truncated/invalid games, games-read == pre-scan count). With any truncated game the run still writes usable shards but exits 1 with a warning and no marker — the shards remain trainable; the marker is the completeness certificate.
- Memory is bounded by fixed queue capacities plus one game/token buffer, independent of file size; progress (games, positions, rate, ETA) goes to stderr, summary JSON-ish lines to stdout.

## Known limitations

- Own net format: NKNN1 is not compatible with Stockfish binaries (neither direction). This is a deliberate v1 scope decision (see SPEC), not an oversight.
- Single-threaded search: the UCI `Threads` option is accepted but capped at 1; there is no SMP search.
- No opening book.
- Repetition inside search uses a twofold = draw rule (the UCI game history and the in-tree path are both checked, but it is still a simplification versus exact threefold handling in search).
- Material fallback evaluation is used whenever no net is loaded (or `EvalFile` is unset/empty).
- NNUE smoke-net calibration is meaningless: the bench/cross-check nets above are untrained or tiny overfit nets used only for speed and plumbing checks; their evaluations say nothing about strength.
- A sanitizer build (`NEKOFISH_SANITIZERS=ON`) needs `libasan`/`libubsan`; installs without them should use the `_GLIBCXX_DEBUG` build shown above instead.
- Castling rights, en-passant square and clocks are not net features in v1 (the engine still handles all rules correctly in movegen/search; only the feature set omits them).

## Repository layout

```
nekofish/
├── CMakeLists.txt            # C++ build (engine + tests), AVX2/NATIVE/SANITIZERS options
├── LICENSE                   # GPL-3.0-only full text (Copyright (C) 2026 Vaibhav)
├── README.md                 # this file
├── requirements.txt          # Python deps for trainer/tools
├── config/
│   └── data_sources.toml     # Lichess elite + Stockfish teacher URLs, label depth, 13 GB budget
├── docs/
│   └── SPEC.md               # design contract: net arch, NKNN1/NKBIN001 formats, no-look-ahead rule
├── include/nekofish/
│   ├── board.hpp             # board state, Zobrist hash
│   ├── data_format.hpp       # shared NKNN1/NKBIN001 layout constants
│   ├── eval.hpp              # material fallback + NNUE evaluation entry points
│   ├── nnue.hpp              # feature construction, accumulators, quantized forward
│   ├── search.hpp            # alpha-beta + qsearch + TT
│   └── uci.hpp               # UCI protocol handling
├── src/
│   ├── board.cpp             # board make/unmake, hash maintenance
│   ├── movegen.cpp           # full legal movegen (castling, ep, promotions)
│   ├── nnue.cpp              # NKNN1 loader, incremental accumulators, quantized eval
│   ├── eval.cpp              # material fallback evaluation
│   ├── search.cpp            # negamax alpha-beta, qsearch, persistent TT, repetition
│   ├── uci.cpp               # UCI loop, options, time management
│   └── main.cpp              # CLI: UCI loop, --bench, perft, --selfplay
├── tests/
│   ├── test_board.cpp        # board/perft/movegen checks (ctest: board)
│   └── test_nnue.cpp         # NNUE + search checks (ctest: nnue_search)
├── trainer/
│   ├── features.py           # record -> feature indices (matches C++ exactly)
│   ├── model.py              # EmbeddingBag FT + clipped-ReLU head
│   ├── data.py               # streaming NKBIN001 reader, disk-budget guard
│   ├── train.py              # training loop, manual multi-GPU row-split, resume
│   ├── export.py             # float -> quantized NKNN1, numpy verify
│   ├── checkpoint_hf.py      # 30-min HF checkpoint uploader
│   └── tests/                # 16 pytest tests
├── tools/
│   ├── download_data.py      # verified Lichess elite downloads, budget checks
│   ├── pgn_to_nkbin.py       # PGN -> Stockfish-labelled NKBIN001 shards (+ completion marker)
│   └── make_notebook.py      # generates kaggle/nekofish_train.ipynb (edit this, not the .ipynb)
└── kaggle/
    ├── README.md             # Kaggle runbook (read this before a run)
    ├── nekofish_train.ipynb  # generated notebook: convert -> train -> export/upload
    └── kernel-metadata.json  # CLI push metadata (GPU T4, internet on)
```

## Links

- Design contract (SPEC): [`docs/SPEC.md`](docs/SPEC.md)
- Kaggle runbook: [`kaggle/README.md`](kaggle/README.md)
- GitHub (most updated): https://github.com/thisisforlearn/nekofish
- GitLab (mirror): https://gitlab.com/neko-meow/nekofish
- Hugging Face (nets + checkpoints): https://huggingface.co/neko-i-am-a-cat/nekofish
