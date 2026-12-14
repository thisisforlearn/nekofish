# Copyright (C) 2026 Vaibhav - nekofish. GPL-3.0-only. See LICENSE.
"""Benchmark nekofish_label configurations (sustained throughput).

Runs each preset once (warmup run discarded), then a timed run sampling
the labeller's stderr progress lines into 20s window rates, and prints a
markdown table. Stdlib only.

Usage:
  python tools/bench_labeller.py --pgn data/raw/lichess_elite_2025-11.pgn \
      --stockfish data/stockfish/stockfish.exe [--configs base6,t8,ms250] \
      [--max-positions 4000] [--out build/bench_report.md]
"""
import argparse
import re
import subprocess
import sys
import time
from pathlib import Path

PRESETS = {
    "base6": ["--depth", "12", "--threads", "6"],
    "t4": ["--depth", "12", "--threads", "4"],
    "t8": ["--depth", "12", "--threads", "8"],
    "nodes50k": ["--depth", "12", "--threads", "6", "--max-nodes", "50000"],
    "ms250": ["--depth", "12", "--threads", "6", "--max-ms", "250"],
    "depth10": ["--depth", "10", "--threads", "6"],
    "pin": ["--depth", "12", "--threads", "6", "--affinity", "p4"],
    "t8hi": ["--depth", "12", "--threads", "8", "--engine-priority", "high"],
    "t10hi": ["--depth", "12", "--threads", "10", "--engine-priority", "high"],
    "t12hi": ["--depth", "12", "--threads", "12", "--engine-priority", "high"],
    "t12hiStrict": ["--depth", "12", "--threads", "12", "--engine-priority", "high", "--affinity-mode", "strict"],
    "hash8": ["--depth", "12", "--threads", "8", "--engine-priority", "high", "--hash-mb", "8"],
    "hash64": ["--depth", "12", "--threads", "8", "--engine-priority", "high", "--hash-mb", "64"],
    "bigcache": ["--depth", "12", "--threads", "8", "--engine-priority", "high", "--cache-entries", "4000000"],
}


def run_once(exe, pgn, sf, out_prefix, args, max_positions, timeout):
    cmd = [str(exe), "--pgn", str(pgn), "--stockfish", str(sf),
           "--out", str(out_prefix), "--stride", "2",
           "--max-positions", str(max_positions)] + args
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                         text=True, bufsize=1)
    t0 = time.time(); last = 0; lt = t0; rates = []
    try:
        while True:
            line = p.stderr.readline()
            if not line:
                break
            now = time.time()
            m = re.search(r"labelled (\d+)", line)
            if m:
                lab = int(m.group(1)); dt = now - lt
                if dt >= 20 and lab > last:
                    rates.append(round((lab - last) / dt, 1)); last = lab; lt = now
        rc = p.wait(timeout=60)
    except subprocess.TimeoutExpired:
        p.kill(); rc = -1
    out = p.stdout.read() if p.stdout else ""
    def grab(pat, default="?"):
        m = re.search(pat, out, re.M)
        return m.group(1) if m else default
    return {
        "rc": rc,
        "elapsed": round(time.time() - t0, 1),
        "pos_s": grab(r"positions_per_sec: ([\d.]+)"),
        "positions": grab(r"^positions: (\d+)", "0"),
        "failed": grab(r"^failed: (\d+)", "?"),
        "cache_hits": grab(r"cache_hits: (\d+)", "-"),
        "avg_nodes": grab(r"avg_nodes_per_label: ([\d.]+)", "-"),
        "windows": rates,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description="Benchmark nekofish_label configs")
    ap.add_argument("--exe", default="build/nekofish_label.exe")
    ap.add_argument("--pgn", required=True)
    ap.add_argument("--stockfish", required=True)
    ap.add_argument("--configs", default="base6,t4,t8,ms250,depth10",
                    help="comma-separated presets: " + ",".join(PRESETS))
    ap.add_argument("--max-positions", type=int, default=4000)
    ap.add_argument("--warmup-positions", type=int, default=1000)
    ap.add_argument("--out", default=None, help="write markdown report here")
    ap.add_argument("--timeout", type=int, default=900)
    args = ap.parse_args(argv)

    names = [c.strip() for c in args.configs.split(",") if c.strip()]
    for n in names:
        if n not in PRESETS:
            ap.error(f"unknown config preset: {n} (choose from {sorted(PRESETS)})")

    rows = []
    for name in names:
        print(f"== {name}: warmup ({args.warmup_positions} pos) ...", file=sys.stderr, flush=True)
        if args.warmup_positions > 0:
            run_once(args.exe, args.pgn, args.stockfish, f"build/bench_{name}_warm",
                     PRESETS[name], args.warmup_positions, args.timeout)
        print(f"== {name}: timed run ({args.max_positions} pos) ...", file=sys.stderr, flush=True)
        r = run_once(args.exe, args.pgn, args.stockfish, f"build/bench_{name}",
                     PRESETS[name], args.max_positions, args.timeout)
        rows.append((name, r))
        print(f"   -> {r['pos_s']} pos/s overall, windows={r['windows']}", file=sys.stderr, flush=True)

    lines = ["| config | positions | elapsed_s | overall pos/s | sustained(last window) | cache_hits | avg_nodes | failed |",
             "|---|---|---|---|---|---|---|---|"]
    for name, r in rows:
        last_w = r["windows"][-1] if r["windows"] else "?"
        lines.append(f"| {name} | {r['positions']} | {r['elapsed']} | {r['pos_s']} | {last_w} | {r['cache_hits']} | {r['avg_nodes']} | {r['failed']} |")
    report = "\n".join(lines) + "\n"
    print(report)
    if args.out:
        Path(args.out).write_text(report, encoding="utf-8")
        print(f"wrote {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
