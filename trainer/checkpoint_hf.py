# Copyright (C) 2026 Vaibhav - nekofish. GPL-3.0-only. See LICENSE.
"""Hugging Face checkpoint upload/download for nekofish.

Implements the checkpoint contract in docs/SPEC.md:

* ``latest.pt`` -- full resume checkpoint, always overwritten on HF.
* ``checkpoints/step_<step>.nnue`` -- exported NKNN1 net, kept forever.
* ``checkpoints/step_<step>_metrics.json`` -- metrics for that step.
* ``README.md`` model card with a training-metrics table, updated on
  every checkpoint without duplicating a step's row.

``huggingface_hub`` is imported lazily inside methods only, so importing
this module never fails when the package is not installed. The HF token
is read from the environment (``HF_TOKEN``, then
``HUGGINGFACEHUB_API_TOKEN``) and is never printed or logged; only a
masked form (``***`` / ``<not set>``) is ever shown.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

__all__ = [
    "DEFAULT_REPO_ID",
    "HFCheckpointUploader",
    "build_model_card",
]

DEFAULT_REPO_ID = "neko-i-am-a-cat/nekofish"

_TABLE_HEADER = "| step | loss | valLoss | elapsedSec | positionsSeen | lr |"
_TABLE_SEPARATOR = "|---|---|---|---|---|---|"

_CARD_HEADER_LINES = [
    "# nekofish",
    "",
    "Author: Vaibhav",
    "",
    "License: GPL-3.0",
    "",
    "This is a public checkpoint repository for nekofish. Exported nets "
    "(`checkpoints/step_<step>.nnue`) and per-step metrics JSON files are "
    "kept public so every checkpoint is reproducible, "
    "while `latest.pt` (the full resume checkpoint) is overwritten on "
    "every upload. `elapsedSec` is cumulative TRAINING seconds across "
    "resumed sessions (excludes download/conversion/idle time).",
    "",
]


def _mask_token(token=None) -> str:
    """Return a leak-free mask for ``token``: ``***`` or ``<not set>``."""
    if not token:
        return "<not set>"
    return "***"


# Public-ish alias: some callers/tests import the helper as ``_mask``.
_mask = _mask_token


def _redact(text, token=None) -> str:
    """Return ``str(text)`` with any occurrence of ``token`` masked."""
    out = str(text)
    if token:
        out = out.replace(str(token), "***")
    return out


def _metric_value(metrics, *names):
    """First non-None value among ``names`` in ``metrics``, else None."""
    if not isinstance(metrics, dict):
        return None
    for name in names:
        if name in metrics and metrics[name] is not None:
            return metrics[name]
    return None


def _fmt_cell(value) -> str:
    """Format one markdown table cell; None/missing renders as '—'."""
    if value is None:
        return "—"
    # bool is an int subclass; keep its plain spelling.
    text = str(value)
    text = text.replace("\r", " ").replace("\n", " ").replace("|", "\\|")
    return text


def _metrics_row(metrics) -> str:
    """Build the single markdown metrics-table row for ``metrics``."""
    if not isinstance(metrics, dict):
        metrics = {}
    step = metrics.get("step")
    step_cell = "—" if step is None else _fmt_cell(f"step_{step}")
    loss = _fmt_cell(
        _metric_value(metrics, "loss", "trainLoss", "train_loss", "trainingLoss")
    )
    val_loss = _fmt_cell(
        _metric_value(
            metrics,
            "valLoss",
            "val_loss",
            "heldoutLoss",
            "heldout_loss",
            "heldOutLoss",
            "validationLoss",
            "validation_loss",
        )
    )
    elapsed = _fmt_cell(
        _metric_value(
            metrics, "elapsedSec", "elapsed_sec", "elapsedSeconds", "elapsed"
        )
    )
    positions = _fmt_cell(
        _metric_value(
            metrics,
            "positionsSeen",
            "positions_seen",
            "positions",
            "samplesSeen",
            "examplesSeen",
        )
    )
    lr = _fmt_cell(
        _metric_value(metrics, "lr", "learningRate", "learning_rate")
    )
    return f"| {step_cell} | {loss} | {val_loss} | {elapsed} | {positions} | {lr} |"


def build_model_card(existing_text: str | None, metrics: dict) -> str:
    """Build/extend the nekofish model card. Pure function, no network.

    Includes the ``# nekofish`` header (Author: Vaibhav, GPL-3.0, public
    checkpoint note) and a metrics table with columns
    ``step|loss|valLoss|elapsedSec|positionsSeen|lr``. A null/missing
    ``valLoss`` renders as ``—``.

    If ``existing_text`` is non-empty it is preserved: a row containing
    ``step_<step>`` is appended only when that literal is not already
    present (simple de-duplication), and the table header is added when
    the existing text has no metrics table yet.
    """
    if metrics is None:
        metrics = {}
    row = _metrics_row(metrics)
    step = metrics.get("step") if isinstance(metrics, dict) else None

    if not existing_text or not str(existing_text).strip():
        lines = list(_CARD_HEADER_LINES)
        lines.extend(
            [
                "## Training metrics",
                "",
                _TABLE_HEADER,
                _TABLE_SEPARATOR,
                row,
                "",
            ]
        )
        return "\n".join(lines)

    text = str(existing_text)
    # Audit LOW: match the actual table ROW, not the bare word, so prose
    # mentioning "step_11" cannot suppress the real step_11 row.
    has_step = step is not None and f"| step_{step} |" in text
    if has_step and "# nekofish" in text.lower():
        # Already carded and this step's row exists: unchanged.
        return text

    if "# nekofish" not in text.lower():
        text = "\n".join(_CARD_HEADER_LINES) + "\n" + text.lstrip("\n")

    if has_step:
        return text.rstrip("\n") + "\n"

    body = text.rstrip("\n")
    has_table = "valLoss" in text or "positionsSeen" in text
    if has_table:
        body += "\n" + row + "\n"
    else:
        body += (
            "\n\n## Training metrics\n\n"
            + _TABLE_HEADER
            + "\n"
            + _TABLE_SEPARATOR
            + "\n"
            + row
            + "\n"
        )
    return body


def _is_not_found_error(exc: BaseException) -> bool:
    """True if ``exc`` looks like HTTP 404 / entry-not-found."""
    if isinstance(exc, FileNotFoundError):
        return True
    status = getattr(exc, "status_code", None)
    if status == 404:
        return True
    response = getattr(exc, "response", None)
    if getattr(response, "status_code", None) == 404:
        return True
    name = type(exc).__name__.lower()
    if "404" in name or "notfound" in name:
        return True
    msg = str(exc).lower()
    return "404" in msg or "not found" in msg or "no such file" in msg


def _is_unexpected_keyword_error(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return (
        "unexpected keyword" in msg
        or "unexpected argument" in msg
        or "multiple values" in msg
        or "got an unexpected" in msg
    )


def _try_call_variants(variants):
    """Call zero-arg factories until one succeeds.

    Only TypeErrors about unexpected keywords fall through to the next
    (less-optioned) variant; any other error propagates immediately.
    Raises the last TypeError if every variant rejects the call shape.
    """
    last_exc: BaseException | None = None
    for factory in variants:
        try:
            return factory()
        except TypeError as exc:
            if _is_unexpected_keyword_error(exc):
                last_exc = exc
                continue
            raise
    if last_exc is not None:
        raise last_exc
    raise TypeError("no call variants provided")


class HFCheckpointUploader:
    """Upload/download nekofish checkpoints on Hugging Face.

    Token resolution: explicit ``token`` argument, else ``HF_TOKEN``,
    else ``HUGGINGFACEHUB_API_TOKEN``. The token is never printed,
    logged, repr'd, or included in receipts/cards; use ``_mask()`` for
    any display.
    """

    def __init__(
        self,
        repo_id: str = DEFAULT_REPO_ID,
        token: str | None = None,
        private: bool = False,
    ) -> None:
        self.repo_id = repo_id or DEFAULT_REPO_ID
        self.token = (
            token
            or os.environ.get("HF_TOKEN")
            or os.environ.get("HUGGINGFACEHUB_API_TOKEN")
            or None
        )
        self.private = bool(private)

    @classmethod
    def from_env(
        cls,
        repo_id: str = DEFAULT_REPO_ID,
        token: str | None = None,
        private: bool = False,
    ) -> "HFCheckpointUploader":
        """Build from the environment.

        ``HF_REPO_ID`` overrides the ``repo_id`` argument/default;
        token resolution matches ``__init__`` (explicit, else
        ``HF_TOKEN``, else ``HUGGINGFACEHUB_API_TOKEN``).
        """
        resolved_repo = os.environ.get("HF_REPO_ID") or repo_id or DEFAULT_REPO_ID
        resolved_token = (
            token
            or os.environ.get("HF_TOKEN")
            or os.environ.get("HUGGINGFACEHUB_API_TOKEN")
            or None
        )
        return cls(repo_id=resolved_repo, token=resolved_token, private=private)

    def _mask(self, token=None) -> str:
        """Mask ``token`` (default: this uploader's token).

        Callable as ``uploader._mask()``, ``uploader._mask(tok)``, or
        unbound ``HFCheckpointUploader._mask(tok)``.
        """
        if isinstance(self, str):
            return _mask_token(self if token is None else token)
        effective = token if token is not None else getattr(self, "token", None)
        return _mask_token(effective)

    def _sanitize(self, text) -> str:
        return _redact(text, getattr(self, "token", None))

    def __repr__(self) -> str:
        return (
            f"HFCheckpointUploader(repo_id={self.repo_id!r}, "
            f"token={_mask_token(self.token)}, private={self.private!r})"
        )

    def _api(self):
        """Lazily create a ``huggingface_hub.HfApi`` (clear error if absent)."""
        try:
            from huggingface_hub import HfApi
        except ImportError as exc:
            raise ImportError(
                "huggingface_hub is required for HFCheckpointUploader; "
                "install it with `pip install huggingface_hub` and set "
                "the HF_TOKEN environment variable"
            ) from exc
        return HfApi(token=self.token)

    # -- upload helpers -------------------------------------------------

    def _upload_once(self, api, path, path_in_repo) -> object:
        path_str = str(path)
        return _try_call_variants(
            [
                lambda: api.upload_file(
                    path_or_fileobj=path_str,
                    path_in_repo=path_in_repo,
                    repo_id=self.repo_id,
                    repo_type="model",
                ),
                lambda: api.upload_file(
                    path_or_fileobj=path_str,
                    path_in_repo=path_in_repo,
                    repo_id=self.repo_id,
                ),
                lambda: api.upload_file(path_str, path_in_repo, self.repo_id),
                lambda: api.upload_file(path_str, path_in_repo),
            ]
        )

    def _upload_file_with_retry(
        self, path, path_in_repo, attempts: int = 3, base_delay: float = 5, api=None
    ) -> object:
        """Upload one file with exponential-backoff retries.

        Prints each failed attempt (sanitized: never the token) to
        stderr, sleeps ``base_delay * 2**(attempt-1)`` seconds between
        attempts, and re-raises the last exception. Returns whatever
        ``upload_file`` returns on success.
        """
        attempts = int(attempts)
        if attempts < 1:
            raise ValueError(f"attempts must be >= 1, got {attempts}")
        base_delay = float(base_delay)
        if api is None:
            api = self._api()
        last_exc: BaseException | None = None
        for attempt in range(1, attempts + 1):
            try:
                return self._upload_once(api, path, path_in_repo)
            except Exception as exc:  # retry any upload failure
                last_exc = exc
                safe_msg = _redact(exc, self.token)
                if attempt < attempts:
                    delay = base_delay * (2 ** (attempt - 1))
                    print(
                        f"[hf] upload attempt {attempt}/{attempts} failed "
                        f"for {path_in_repo}: {safe_msg} "
                        f"(retrying in {delay:g}s)",
                        file=sys.stderr,
                    )
                    if delay > 0:
                        time.sleep(delay)
                else:
                    print(
                        f"[hf] upload attempt {attempt}/{attempts} failed "
                        f"for {path_in_repo}: {safe_msg}",
                        file=sys.stderr,
                    )
        # attempts >= 1 and every iteration either returned or recorded
        # an exception, so this is unreachable in practice.
        assert last_exc is not None
        raise last_exc

    def _create_repo(self, api) -> None:
        create_repo = getattr(api, "create_repo", None)
        if not callable(create_repo):
            return
        _try_call_variants(
            [
                lambda: create_repo(
                    repo_id=self.repo_id,
                    private=self.private,
                    exist_ok=True,
                    repo_type="model",
                ),
                lambda: create_repo(
                    repo_id=self.repo_id, private=self.private, exist_ok=True
                ),
                lambda: create_repo(self.repo_id, private=self.private, exist_ok=True),
            ]
        )

    def _fetch_existing_readme(self, api) -> str | None:
        """Best-effort fetch of the repo README text; None on any failure
        (including 404 on a fresh repo)."""
        download = getattr(api, "hf_hub_download", None)
        if not callable(download):
            return None
        # Download into a throwaway temp dir (never the cwd), read it
        # there, and let the temp dir be cleaned up on exit.
        with tempfile.TemporaryDirectory(prefix="nekofish_hf_readme_") as tmp_dir:
            try:
                result = _try_call_variants(
                    [
                        lambda: download(
                            repo_id=self.repo_id,
                            filename="README.md",
                            local_dir=tmp_dir,
                        ),
                        lambda: download(repo_id=self.repo_id, filename="README.md"),
                        lambda: download(self.repo_id, "README.md"),
                    ]
                )
            except Exception as exc:
                if _is_not_found_error(exc):
                    return None  # fresh repo: no card yet (expected)
                # Audit H3: any OTHER failure (transient network/auth)
                # must abort the upload instead of overwriting the
                # existing model card with a one-row fresh card.
                raise RuntimeError(
                    "failed to fetch existing README.md model card; "
                    "refusing to overwrite it with a fresh card "
                    f"({type(exc).__name__})"
                ) from exc
            # A real/fake download returns a local path; read it if it exists.
            if isinstance(result, (str, os.PathLike)):
                try:
                    candidate = Path(result)
                    if candidate.is_file():
                        return candidate.read_text(
                            encoding="utf-8", errors="replace"
                        )
                except OSError:
                    return None
                # Some fakes return the content itself rather than a path.
                text = str(result)
                if "\n" in text and ("#" in text or "|" in text):
                    return text
                fallback = Path(tmp_dir) / "README.md"
                try:
                    if fallback.is_file():
                        return fallback.read_text(
                            encoding="utf-8", errors="replace"
                        )
                except OSError:
                    return None
            return None

    # -- main operations --------------------------------------------------

    def upload_checkpoint(
        self,
        latest_pt_path: str,
        exported_nnue_path: str | None,
        metrics: dict,
    ) -> dict:
        """Upload one checkpoint set; returns a receipt dict.

        Order (audit M8/H3): fetch the existing model card FIRST (a
        transient fetch failure aborts before anything is overwritten),
        then (1) ``latest.pt`` (always overwritten -- the resume point
        lands before decorations), (2) exported ``.nnue`` if given,
        (3) metrics JSON (including ``latestSha256`` of latest.pt),
        (4) model-card ``README.md``. The repo is created first if
        needed. Receipt: ``{'repo', 'step', 'uploaded', 'latestSha256'}``.
        """
        if not isinstance(metrics, dict) or "step" not in metrics:
            raise ValueError("metrics['step'] is required for upload_checkpoint")
        if not latest_pt_path:
            raise ValueError("latest_pt_path is required for upload_checkpoint")
        step = metrics["step"]
        api = self._api()
        self._create_repo(api)
        # Fetch the model card BEFORE uploading anything (audit H3).
        existing_text = self._fetch_existing_readme(api)

        # Integrity pin for the resume file (audit C1 mitigation layer 1;
        # layer 2 is weights_only torch.load in the trainer): record the
        # SHA256 of latest.pt in this step's metrics JSON so a downloader
        # can verify what it fetched against what was uploaded.
        _h = hashlib.sha256()
        with open(latest_pt_path, "rb") as _f:
            for _chunk in iter(lambda: _f.read(1 << 20), b""):
                _h.update(_chunk)
        latest_sha256 = _h.hexdigest()
        metrics_out = dict(metrics)
        metrics_out["latestSha256"] = latest_sha256

        uploaded: list[str] = []
        base_dir = Path(latest_pt_path).expanduser().parent
        if str(base_dir) == "":
            base_dir = Path(".")

        # (1) Full resume checkpoint FIRST -- always overwrites latest.pt.
        self._upload_file_with_retry(latest_pt_path, "latest.pt", api=api)
        uploaded.append("latest.pt")
        print(f"[hf] uploaded latest.pt -> {self.repo_id}")

        # (2) Exported quantized net, kept forever per step.
        if exported_nnue_path:
            path_in_repo = f"checkpoints/step_{step}.nnue"
            self._upload_file_with_retry(
                exported_nnue_path, path_in_repo, api=api
            )
            uploaded.append(path_in_repo)
            print(f"[hf] uploaded {path_in_repo} -> {self.repo_id}")

        # (3) Metrics JSON for this step (temp file in the same dir).
        metrics_in_repo = f"checkpoints/step_{step}_metrics.json"
        tmp_metrics: Path | None = None
        try:
            fd, tmp_name = tempfile.mkstemp(
                prefix=f"step_{step}_metrics_",
                suffix=".json",
                dir=str(base_dir),
            )
            tmp_metrics = Path(tmp_name)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(metrics_out, f, indent=2, sort_keys=True, default=str)
                f.write("\n")
            self._upload_file_with_retry(tmp_metrics, metrics_in_repo, api=api)
            uploaded.append(metrics_in_repo)
            print(f"[hf] uploaded {metrics_in_repo} -> {self.repo_id}")
            # Audit H2 (R2): also publish the newest metrics as
            # latest_metrics.json so download_latest(expected='auto') can
            # fetch latestSha256 without knowing the step number.
            self._upload_file_with_retry(tmp_metrics, "latest_metrics.json", api=api)
            uploaded.append("latest_metrics.json")
            print(f"[hf] uploaded latest_metrics.json -> {self.repo_id}")
        finally:
            if tmp_metrics is not None:
                try:
                    tmp_metrics.unlink(missing_ok=True)
                except OSError:
                    pass

        # (4) Model card README.md (temp file in the same dir), built
        # from the card fetched before any upload (audit H3).
        card_text = build_model_card(existing_text, metrics)
        tmp_readme: Path | None = None
        try:
            fd, tmp_name = tempfile.mkstemp(
                prefix="nekofish_README_", suffix=".md", dir=str(base_dir)
            )
            tmp_readme = Path(tmp_name)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(card_text)
            self._upload_file_with_retry(tmp_readme, "README.md", api=api)
            uploaded.append("README.md")
            print(f"[hf] uploaded README.md -> {self.repo_id}")
        finally:
            if tmp_readme is not None:
                try:
                    tmp_readme.unlink(missing_ok=True)
                except OSError:
                    pass

        return {
            "repo": self.repo_id,
            "step": step,
            "uploaded": uploaded,
            "latestSha256": latest_sha256,
        }

    def download_latest(
        self, dest_path: str, expected_sha256: str | None = None
    ) -> bool:
        """Download ``latest.pt`` to ``dest_path`` atomically.

        Returns True only if a downloaded file verifiably arrived at
        ``dest_path`` (audit M4: a bogus/library path or a stale local
        file is NOT success); False on 404 / entry-not-found (fresh
        start). If ``expected_sha256`` is given (see the step metrics
        JSON ``latestSha256``), a mismatch deletes the file and raises.
        ``expected_sha256="auto"`` fetches the pin from
        ``latest_metrics.json`` in the repo (audit H2 R2: makes notebook
        verification actually happen instead of being dead code; a
        missing/unreadable pin file falls back to no-SHA with a warning,
        for repos uploaded before the pin existed).
        Never prints the token.
        """
        dest = Path(dest_path).expanduser()
        if dest.exists() and dest.is_dir():
            dest = dest / "latest.pt"
        parent = dest.parent
        if str(parent) == "":
            parent = Path(".")
        parent.mkdir(parents=True, exist_ok=True)

        api = self._api()
        if expected_sha256 == "auto":
            expected_sha256 = None
            try:
                _dl = getattr(api, "hf_hub_download", None)
                if callable(_dl):
                    with tempfile.TemporaryDirectory(prefix="nekofish_hf_meta_") as _td:
                        _res = _try_call_variants([
                            lambda: _dl(repo_id=self.repo_id, filename="latest_metrics.json", local_dir=_td),
                            lambda: _dl(repo_id=self.repo_id, filename="latest_metrics.json"),
                        ])
                        _mp = Path(_res) if isinstance(_res, (str, os.PathLike)) else Path(_td) / "latest_metrics.json"
                        if _mp.is_file():
                            _pin = json.loads(_mp.read_text(encoding="utf-8")).get("latestSha256")
                            if _pin:
                                expected_sha256 = str(_pin)
                                print("[hf] fetched latestSha256 pin from latest_metrics.json")
            except Exception as _pin_exc:
                print(f"[hf] WARNING: could not fetch latest_metrics.json pin "
                      f"({_pin_exc}); proceeding without SHA verification")
        attempts = []
        hf_download = getattr(api, "hf_hub_download", None)
        if callable(hf_download):
            attempts.append(
                lambda: _try_call_variants(
                    [
                        lambda: hf_download(
                            repo_id=self.repo_id,
                            filename="latest.pt",
                            local_dir=str(parent),
                        ),
                        lambda: hf_download(
                            repo_id=self.repo_id, filename="latest.pt"
                        ),
                        lambda: hf_download(self.repo_id, "latest.pt"),
                    ]
                )
            )
        snapshot = getattr(api, "snapshot_download", None)
        if callable(snapshot):
            attempts.append(
                lambda: _try_call_variants(
                    [
                        lambda: snapshot(
                            repo_id=self.repo_id,
                            local_dir=str(parent),
                            allow_patterns=["latest.pt"],
                        ),
                        lambda: snapshot(
                            repo_id=self.repo_id, allow_patterns=["latest.pt"]
                        ),
                        lambda: snapshot(
                            self.repo_id, allow_patterns=["latest.pt"]
                        ),
                    ]
                )
            )
        if not attempts:
            raise AttributeError(
                "HfApi object provides neither hf_hub_download nor "
                "snapshot_download; cannot download latest.pt"
            )

        def _stat_sig(p: Path):
            try:
                st = p.stat()
                return (st.st_mtime_ns, st.st_size)
            except OSError:
                return None

        # Snapshot pre-existing local candidates: a fallback candidate
        # that is byte-identical in mtime+size to before the download
        # was NOT fetched by this call (audit M4 stale-file lie).
        watched = {dest.resolve() if dest.exists() else dest,
                   (parent / "latest.pt").resolve()
                   if (parent / "latest.pt").exists() else parent / "latest.pt"}
        before = {p: _stat_sig(Path(p)) for p in watched}

        last_exc: BaseException | None = None
        for attempt in attempts:
            try:
                result = attempt()
            except Exception as exc:
                if _is_not_found_error(exc):
                    return False
                last_exc = exc
                continue
            downloaded = self._find_downloaded_file(result, dest, before=before)
            if downloaded is None:
                last_exc = RuntimeError(
                    "download call returned no verifiable local file"
                )
                continue
            try:
                same = downloaded.resolve() == dest.resolve()
            except OSError:
                same = str(downloaded) == str(dest)
            if not same:
                tmp_dest = dest.with_suffix(dest.suffix + ".download-tmp")
                shutil.copyfile(downloaded, tmp_dest)
                os.replace(tmp_dest, dest)
            if not (dest.is_file() and dest.stat().st_size > 0):
                last_exc = RuntimeError("downloaded latest.pt is missing/empty")
                continue
            if expected_sha256:
                _h = hashlib.sha256()
                with open(dest, "rb") as _f:
                    for _chunk in iter(lambda: _f.read(1 << 20), b""):
                        _h.update(_chunk)
                if _h.hexdigest().lower() != str(expected_sha256).lower():
                    dest.unlink(missing_ok=True)
                    raise ValueError(
                        "latest.pt SHA256 mismatch vs expected "
                        f"{expected_sha256}; refusing corrupt/hostile file"
                    )
            return True
        if last_exc is not None:
            raise last_exc
        return False

    @staticmethod
    def _find_downloaded_file(result, dest: Path, before=None) -> Path | None:
        candidates: list[Path] = []
        if isinstance(result, (str, os.PathLike)):
            result_path = Path(result)
            candidates.append(result_path)
            try:
                if result_path.is_dir():
                    candidates.append(result_path / "latest.pt")
            except OSError:
                pass
        candidates.append(dest.parent / "latest.pt")
        candidates.append(dest)
        for candidate in candidates:
            try:
                if candidate.is_file():
                    if before is not None:
                        key = candidate.resolve() if candidate.exists() else candidate
                        try:
                            st = candidate.stat()
                            sig = (st.st_mtime_ns, st.st_size)
                        except OSError:
                            sig = None
                        # Explicit download-result paths always count;
                        # only unchanged fallback candidates are stale.
                        is_explicit = (
                            isinstance(result, (str, os.PathLike))
                            and Path(result) == candidate
                        )
                        if not is_explicit and key in before and before[key] == sig and sig is not None:
                            continue
                    return candidate
            except OSError:
                continue
        return None


def main(argv=None) -> int:
    """Notebook smoke CLI: ``--check-token`` / ``--download-latest DEST``."""
    parser = argparse.ArgumentParser(
        prog="checkpoint_hf",
        description=(
            "nekofish HF checkpoint smoke tools (token is never printed; "
            "masked presence only)"
        ),
    )
    parser.add_argument(
        "--download-latest",
        metavar="DEST",
        help="download latest.pt from the HF repo to DEST",
    )
    parser.add_argument(
        "--check-token",
        action="store_true",
        help="print masked HF token presence only (no network, no hub import)",
    )
    parser.add_argument(
        "--repo-id",
        default=None,
        help=f"HF repo id (default: $HF_REPO_ID or {DEFAULT_REPO_ID})",
    )
    parser.add_argument(
        "--private",
        action="store_true",
        help="treat the repo as private (download only uses repo id/token)",
    )
    args = parser.parse_args(argv)

    if args.repo_id:
        uploader = HFCheckpointUploader(
            repo_id=args.repo_id, private=args.private
        )
    else:
        uploader = HFCheckpointUploader.from_env(private=args.private)

    acted = False

    if args.check_token:
        acted = True
        print(
            f"HF token present: {'yes' if uploader.token else 'no'} "
            f"(token: {_mask_token(uploader.token)})"
        )

    if args.download_latest:
        acted = True
        try:
            downloaded = uploader.download_latest(args.download_latest)
        except ImportError as exc:
            print(f"error: {_redact(exc, uploader.token)}", file=sys.stderr)
            return 1
        if downloaded:
            print(f"Downloaded latest.pt to {args.download_latest}")
            return 0
        print(
            "No latest.pt found on HF (fresh start).",
            file=sys.stderr,
        )
        return 1

    if not acted:
        parser.print_help()
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
