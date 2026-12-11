# nekofish SPEC v1 (contract — do not change without updating every implementation)

Author: Vaibhav. Licence: GPL-3.0-only (see LICENSE).

## Goal
Train a HalfKA-style NNUE in PyTorch on Kaggle free GPU (GPU T4 x2, the only
free Kaggle GPU since the P100 retirement on 2026-09-15; ~30 GPU-hours/week,
12 h max session — re-verify at run time), checkpoint to Hugging Face every
30 minutes, export a quantized net, and run it in an ultra-optimized C++
UCI engine locally (GNU toolchain, AVX2, i5-1335U). Target: measure Elo vs
Stockfish honestly; 3100 is the aspiration, **never claim it unmeasured**.

Deviation from Stockfish NNUE, with reason: nekofish v1 uses its own net
file (NKNN1) and its own training-data format (NKBIN001), NOT a
Stockfish-compatible .nnue. Stockfish-compatible dual-perspective nets are
far larger (50M+ FT params x wider hidden) and cannot be meaningfully
trained inside Kaggle free hours; an own-format medium net + own engine is
the correct v1 scope. Lichess-elite + Stockfish-labelled data follows the
Stockfish recipe (teacher cp + game result) without claiming net compat.

## No-look-ahead rule (hard)
Features are a pure function of (piece placement, side to move). Labels
(scoreCpSTM, resultSTM) are targets only and are never inputs. Train/val
split is by source file/game shard, never random per-position across the
same game. Castling rights, en-passant square and clocks are NOT features
in v1 (documented simplification).

## Net architecture (identical in trainer and C++ engine)
- Perspectives: both colours. accW is oriented by White's king, accB by
  Black's king. The score uses the side-to-move accumulator.
- Orientation for perspective P: square' = square if P==White else
  square ^ 56 (vertical mirror). King square oriented likewise.
- King buckets: if file(kingSq') >= 4 then mirror horizontally
  (square' ^= 7 for every piece and for kingSq'). bucket =
  rank(king')*4 + file(king')  in 0..31.
- Piece code (relative): (pieceColour == P ? 0 : 6) + type,
  type P=0 N=1 B=2 R=3 Q=4 K=5, absolute colour*6+type in data files.
- Feature index = bucket*768 + relCode*64 + squareOriented. 32*768=24576.
- FT weight shape [24576][1024] (feature-major rows). L1 = 1024.
- Float forward: acc = ftBias + sum_rows FT[f]; act = clamp(acc, 0, 1);
  out = headBias + sum(act * headW).  (Clipped ReLU, not squared —
  deviation reason: faster convergence + smaller quant error for v1.)
- Quantized forward (engine): QA=256, QB=128.
  FTint = round(w*QA) int16; ftBiasInt = round(b*QA) int32;
  accInt = ftBiasInt + sum FTint[f]; actInt = clamp(accInt, 0, QA);
  headWint = round(w*QB) int16; headBiasInt = round(b*QA*QB) int32;
  outInt = headBiasInt + sum(actInt*headWint);
  outFloat = outInt / (QA*QB);  evalCp = round(outFloat * OUT_SCALE),
  OUT_SCALE = 600. Clamp evalCp to [-31000, 31000] in engine search use.

## NKNN1 net file (little-endian, exact size validated by loader)
  char magic[8] = "NKNN0001"
  u32 version = 1, u32 ftInput = 24576, u32 l1 = 1024
  i32 qa = 256, i32 qb = 128, i32 outScale = 600
  i16 ft[ftInput*l1]   (row-major, feature-major)
  i32 ftBias[l1]
  i16 headW[l1]
  i32 headBias
  u64 fnv1a64 over all preceding bytes
Total = 8+24 + 24576*1024*2 + 1024*4 + 1024*2 + 4 + 8 bytes.

## NKBIN001 training data (little-endian, 72-byte records)
File header 64 bytes: magic "NKBIN001" (8), u32 recordSize=72,
u32 reserved=0, u64 recordCount (patched on close; readers may infer
from file size), zeros to 64 bytes.
Record (72 bytes, packed):
  u8 pieceSq[32]     square 0..63 (a1=0), 0xFF padding, sorted by square
  u8 pieceCode[32]   absolute colour*6+type, aligned with pieceSq
  u8 stm             0 White, 1 Black
  i8 resultSTM       -1/0/+1 game result from STM perspective
  i16 scoreCpSTM     teacher centipawns from STM (mate clamped +-30000)
  u8 ply             halfmove clock-ish ply count modulo 256 (info only)
  u8 pad[3]          zero on write, ignored on read
Trainer target: t = clamp(0.85*tanh(scoreCpSTM/600) + 0.15*resultSTM, -1, 1)
Loss: MSE(out, t) averaged. (Mate scores saturate tanh to +-1 by design.)

## Disk budget (hard, < 13 GB at any time on Kaggle/local)
MAX_WORK_BYTES = 13 * 1000^3. Data download, shard conversion and local
checkpoints must check the budget before creating each new file and must
delete consumed download shards. HF keeps every exported step_N.nnue +
metrics.json; only latest.pt (full resume) is overwritten on HF.
Locally keep at most 2 full checkpoints.

## Checkpoint contract (every 30 min of training, also on exit signals)
Upload to HF repo neko-i-am-a-cat/nekofish (public):
  latest.pt                          full resume (model+optimizer+step+elapsed)
  checkpoints/step_<step>.nnue       exported NKNN1 net (kept forever)
  checkpoints/step_<step>_metrics.json  loss, train/heldout loss, step,
                     elapsedSec, lr, positionsSeen, gpu names, timestamp
  README.md model card updated with the metrics table row
Token from env HF_TOKEN or Kaggle Secret only. Never logged, never committed.

## C++ engine contract
- Board: a1=0..h8=63 (rank*8+file). Full legal movegen (castling, ep,
  promotions, double push). make/unmake must restore bitboards, hash,
  castling, ep, clocks exactly. Zobrist hash maintained incrementally.
- Search: negamax alpha-beta, quiescence (captures, stand-pat), persistent
  TT across go() calls, iterative deepening, repetition detection
  (in-tree path hashes + UCI game history; twofold-in-search = draw),
  50-move rule, race-free epoch-based stop. Time-managed by UCI.
- NNUE accumulators: maintain accW/accB incrementally. Any feature-diff
  method is acceptable iff evaluate(incremental) == evaluate(from-scratch)
  exactly (integer arithmetic) — this equality is a release test.
- UCI: standard subset: uci, isready, ucinewgame, position startpos/fen
  moves..., go depth/wtime/btime/winc/binc/movestogo/infinite, stop,
  quit, setoption name EvalFile value <path>, setoption name Threads.
- CLI in main: no args = UCI loop; `--bench` fixed-depth bench printing
  nodes/nps; `perft <depth> [fen]` prints nodes; `--selfplay N` plays
  N legal games engine-vs-engine (smoke).
- Fallback material eval (PST) used when no net loaded; never crash.
- Progress bars: any long-running mode (bench with depth>4, selfplay,
  data conversion, training) prints a terminal progress bar to stderr.

## Python trainer contract
- features.py: pure function record->feature indices for one perspective,
  matching C++ buildFeatures exactly (golden-vector tested).
- model.py: FT as nn.EmbeddingBag(24576, 1024, mode='sum') +
  ftBias parameter + Linear head on clamp(acc,0,1) for the STM acc only.
  Accumulator computed for both perspectives in data preprocessing is
  NOT required; training uses STM perspective features only (the other
  perspective is used at inference in the engine via its own accumulator).
- data.py: streaming NKBIN reader -> tensors (indices, offsets), no
  full-dataset RAM materialization; disk-budget guard.
- train.py: argparse CLI; AdamW; cosine LR (denominator PERSISTED in
  checkpoints and reused verbatim on resume); MANUAL row-split replicas
  over all CUDA devices when >1 (nn.DataParallel is incompatible with
  EmbeddingBag offsets -- it chunks indices/offsets independently and
  crashes; custom scatter + row-weighted gradient sync instead);
  bf16 autocast where supported else fp32; progress bar (tqdm if
  available else manual stderr bar); checkpoint callback invoked when
  elapsed >= interval (default 1800 s, floored at 10 s) and at end,
  failures loud (traceback + counter in metrics); resume restores
  optimizer + step + elapsed AND continues mid-epoch via record-seek
  skip when the data fingerprint matches; checkpoints load with
  torch weights_only=True (downloaded latest.pt is untrusted).
- export.py: quantize -> NKNN1; verify by reimplementing quantized
  forward in numpy and reporting max |floatEval - quantEval| in cp.
