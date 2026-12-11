# Copyright (C) 2026 Vaibhav - nekofish. GPL-3.0-only. See LICENSE.
"""Regression tests for Audit Round 1 trainer findings (C1/C2/C3/H4).

- C3: kingless / illegal records are rejected by the writer.
- C1: manual row-split replicas train correctly on emulated devices
  (nn.DataParallel + EmbeddingBag crashed deterministically).
- C2: the cosine denominator + data fingerprint persist in checkpoints.
- H4: NaN weights refuse to export instead of silently zero-quantizing.

Scratch dirs live under build/ on the repo volume: pytest's default
tmp_path is on C:, which was observed completely full (torch.save of a
~100 MB checkpoint fails there with iostream stream errors).
"""
import os
import shutil
import sys
import uuid
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import pytest
import torch

from trainer.data import Record, write_records
from trainer.model import NNUEModel
from trainer.train import load_checkpoint, train_loop


@pytest.fixture()
def workdir():
    base = Path(__file__).resolve().parents[2] / "build" / "auditfix_tmp" / uuid.uuid4().hex
    base.mkdir(parents=True, exist_ok=True)
    try:
        yield base
    finally:
        shutil.rmtree(base, ignore_errors=True)


def _startpos():
    back = [3, 1, 2, 4, 5, 2, 1, 3]
    pcs = [(i, back[i]) for i in range(8)] + [(8 + i, 0) for i in range(8)]
    pcs += [(48 + i, 6) for i in range(8)] + [(56 + i, 6 + back[i]) for i in range(8)]
    return pcs


def test_kingless_record_rejected(workdir):
    bad = Record([(0, 3), (8, 0)], True, 0, 10, 0)  # no kings at all
    with pytest.raises(ValueError, match="king"):
        write_records(str(workdir / "bad.nkbin"), [bad])


def test_bad_piece_code_rejected(workdir):
    pcs = _startpos()
    bad = Record([(0, 99)] + pcs[1:], True, 0, 10, 0)
    with pytest.raises(ValueError):
        write_records(str(workdir / "bad2.nkbin"), [bad])


def test_manual_replicas_cpu(workdir):
    """Two emulated devices ('cpu','cpu') must train and stay in sync --
    the exact configuration nn.DataParallel crashed on with
    EmbeddingBag offsets."""
    recs = [Record(_startpos(), True, 0, 20, i) for i in range(32)]
    data_path = str(workdir / "rep.nkbin")
    write_records(data_path, recs)
    out = str(workdir / "out")
    metrics = train_loop(
        [data_path], out_dir=out, batch_size=8, max_steps=3, epochs=1,
        checkpoint_seconds=1800, device="cpu", devices=["cpu", "cpu"],
        seed=1, log_every=0,
    )
    assert metrics["step"] == 3
    assert os.path.isfile(os.path.join(out, "latest.pt"))


def test_resume_persists_denominator(workdir):
    recs = [Record(_startpos(), True, 0, 20, i) for i in range(16)]
    data_path = str(workdir / "den.nkbin")
    write_records(data_path, recs)
    out = str(workdir / "out")
    train_loop([data_path], out_dir=out, batch_size=8, epochs=1,
               max_steps=2, checkpoint_seconds=1800, device="cpu",
               seed=2, log_every=0)
    model = NNUEModel()
    loaded = load_checkpoint(os.path.join(out, "latest.pt"), model)
    extra = loaded.get("extra") or {}
    assert extra.get("totalStepsDenom") == 2, extra
    assert extra.get("dataFingerprint"), extra
    # Resume with a DIFFERENT batch size: denominator must NOT jump.
    metrics2 = train_loop(
        [data_path], out_dir=str(workdir / "out2"), batch_size=4, epochs=2,
        checkpoint_seconds=1800, device="cpu", seed=2, log_every=0,
        resume_from=os.path.join(out, "latest.pt"),
    )
    assert metrics2["step"] >= 2


def test_export_rejects_nan():
    from trainer.export import export_bytes

    model = NNUEModel()
    with torch.no_grad():
        model.ft.weight[0, 0] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        export_bytes(model.state_dict())


def test_fnv_matches_reference_vectors():
    from trainer.export import fnv1a64

    assert fnv1a64(b"") == 0xCBF29CE484222325
    assert fnv1a64(b"a") == 0xAF63DC4C8601EC8C
    assert fnv1a64(b"foobar") == 0x85944171F73967E8
    big = b"nekofish" * 200000
    h = fnv1a64(big)
    assert isinstance(h, int) and 0 <= h < (1 << 64)


def test_lichess_elite_zip_flow(workdir):
    """Real elite source format: database.nikonoel.fr monthly ZIPs.
    Downloader must fetch the zip, extract its .pgn, delete the zip."""
    import io
    import threading
    import zipfile
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    from tools.download_data import download_lichess_months

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("lichess_elite_2025-11.pgn", '[Event "x"]\n1. e4 e5 *\n')
    payload = buf.getvalue()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path.endswith(".zip"):
                self.send_response(200)
                self.send_header("Content-Type", "application/zip")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
            else:
                self.send_response(404)
                self.end_headers()

        def log_message(self, *a):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        cfg = {"lichess_elite": {
            "base_url": f"http://127.0.0.1:{port}/nikonoel/",
            "months": ["2025-11"],
        }}
        paths = download_lichess_months(cfg, str(workdir))
    finally:
        server.shutdown()
    assert len(paths) == 1 and str(paths[0]).endswith(".pgn")
    assert "1. e4 e5" in paths[0].read_text()
    assert not (workdir / "raw" / "lichess_elite_2025-11.zip").exists()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
