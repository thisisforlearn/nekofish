# Copyright (C) 2026 Vaibhav - nekofish. GPL-3.0-only. See LICENSE.
"""Download external data (Stockfish tarball, Lichess elite PGN shards).

Stdlib only. Enforces the <13 GB disk budget from docs/SPEC.md before
creating/overwriting files and during downloads. Progress goes to stderr;
main() prints a final JSON summary line to stdout.
"""

import argparse
import hashlib
import http.client
import json
import os
import re
import subprocess
import sys
import tarfile
import time
import zipfile
import tomllib
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

DEFAULT_LIMIT = 13_000_000_000
__all__ = [
    "load_config",
    "disk_usage_bytes",
    "ensure_budget",
    "download_with_resume",
    "check_url",
    "download_stockfish",
    "download_lichess_months",
    "main",
]


class _DiskBudgetExceeded(RuntimeError):
    pass


def load_config(path="config/data_sources.toml"):
    """Load TOML config via tomllib."""
    p = Path(path)
    try:
        with open(p, "rb") as f:
            return tomllib.load(f)
    except FileNotFoundError as e:
        raise FileNotFoundError(f"Config file not found: {path}") from e
    except tomllib.TOMLDecodeError as e:
        raise ValueError(f"Invalid TOML in config file {path}: {e}") from e


def disk_usage_bytes(root):
    """Total size in bytes of all files under root (0 if missing)."""
    root = Path(root)
    if not root.exists():
        return 0
    if root.is_file():
        try:
            return int(root.stat().st_size)
        except OSError:
            return 0
    total = 0
    for dirpath, _dirnames, filenames in os.walk(root):
        for name in filenames:
            try:
                total += int((Path(dirpath) / name).stat().st_size)
            except OSError:
                continue
    return int(total)


def ensure_budget(workdir, incoming_bytes, limit=13_000_000_000):
    """Raise RuntimeError if current usage + incoming would exceed limit.

    Limit is in decimal bytes (SPEC: 13 * 1000^3). Message includes GB.
    Call before creating/overwriting any new file.
    """
    incoming_bytes = int(incoming_bytes)
    limit = int(limit)
    if incoming_bytes < 0:
        raise ValueError(f"incoming_bytes must be non-negative, got {incoming_bytes}")
    if limit < 0:
        raise ValueError(f"limit must be non-negative, got {limit}")
    usage = disk_usage_bytes(workdir)
    projected = usage + incoming_bytes
    if projected > limit:
        raise RuntimeError(
            "Disk budget exceeded: current usage "
            f"{usage} bytes ({usage / 1e9:.4f} GB) + incoming "
            f"{incoming_bytes} bytes ({incoming_bytes / 1e9:.4f} GB) = "
            f"{projected} bytes ({projected / 1e9:.4f} GB) exceeds limit "
            f"{limit} bytes ({limit / 1e9:.4f} GB)"
        )


def _budget_limit(cfg):
    try:
        gb = (cfg or {}).get("data", {}).get("max_work_gb", 13.0)
        limit = int(float(gb) * 1000**3)
        return limit if limit > 0 else DEFAULT_LIMIT
    except Exception:
        return DEFAULT_LIMIT


def _parse_int(value):
    try:
        if value is None:
            return None
        return int(str(value).strip())
    except (TypeError, ValueError):
        return None


def _header(headers, name):
    if headers is None:
        return None
    try:
        return headers.get(name)
    except Exception:
        return None


def _accept_ranges(headers):
    value = _header(headers, "Accept-Ranges")
    return bool(value and "bytes" in str(value).lower())


def _content_range_total(value):
    # e.g. "bytes 0-0/12345" or "bytes */12345"
    if not value:
        return None
    m = re.search(r"/(\d+)\s*$", str(value).strip())
    if m:
        return int(m.group(1))
    return None


def _content_range_start(value):
    if not value:
        return None
    m = re.search(r"bytes\s+(\d+)-", str(value).strip(), re.IGNORECASE)
    if m:
        return int(m.group(1))
    return None


class _NoDowngradeRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Refuse https->http downgrade redirects (audit R2): the initial
    URL check alone doesn't stop a redirect to plaintext."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        old_scheme = urllib.parse.urlparse(req.full_url).scheme
        new_scheme = urllib.parse.urlparse(newurl).scheme
        if old_scheme == "https" and new_scheme != "https":
            raise urllib.error.URLError(
                f"refusing redirect from https to {new_scheme}: {newurl}"
            )
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _urlopen(req, timeout=30):
    opener = urllib.request.build_opener(_NoDowngradeRedirectHandler())
    return opener.open(req, timeout=timeout)


def _validate_url(url):
    if not url or not isinstance(url, str) or not url.strip():
        raise RuntimeError("Invalid URL: URL is empty")
    parsed = urllib.parse.urlparse(url.strip())
    loopback = (parsed.hostname or "") in ("localhost", "127.0.0.1", "::1")
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise RuntimeError(
            f"Invalid URL {url!r}: expected an http(s) URL with a host, e.g. "
            "'https://database.nikonoel.fr/lichess_elite_2025-11.zip'"
        )
    if parsed.scheme == "http" and not loopback:
        # Audit H8: never fetch executable/data payloads over plaintext HTTP.
        raise RuntimeError(
            f"Refusing plaintext HTTP URL {url!r}: use https:// (only "
            "loopback http://127.0.0.1 / localhost is allowed)"
        )
    return url.strip()


def check_url(url):
    """Check a URL without downloading the full file.

    Tries HEAD first; falls back to a GET with 'Range: bytes=0-0' for
    servers that reject HEAD. Returns dict(status, length, accept_ranges)
    (plus error for HTTP error statuses). Raises RuntimeError with a clear
    message for invalid URLs / connection failures.
    """
    url = _validate_url(url)
    headers = {"User-Agent": "nekofish-downloader"}
    head_error = None
    try:
        req = urllib.request.Request(url, method="HEAD", headers=headers)
        with _urlopen(req, timeout=30) as resp:
            status = int(getattr(resp, "status", None) or resp.getcode())
            return {
                "status": status,
                "length": _parse_int(_header(resp.headers, "Content-Length")),
                "accept_ranges": _accept_ranges(resp.headers),
            }
    except urllib.error.HTTPError as e:
        if e.code not in (405, 501):
            hdrs = getattr(e, "headers", None) or getattr(e, "hdrs", None)
            return {
                "status": int(e.code),
                "length": _parse_int(_header(hdrs, "Content-Length")),
                "accept_ranges": _accept_ranges(hdrs),
                "error": f"HTTP {e.code} {e.reason}",
            }
        head_error = f"HTTP {e.code} {e.reason}"
    except (urllib.error.URLError, http.client.HTTPException, OSError, ValueError) as e:
        head_error = str(e)

    # Fallback: single-range GET, read at most one byte, never the full file.
    try:
        req = urllib.request.Request(
            url,
            method="GET",
            headers={**headers, "Range": "bytes=0-0"},
        )
        with _urlopen(req, timeout=30) as resp:
            status = int(getattr(resp, "status", None) or resp.getcode())
            try:
                resp.read(1)
            except Exception:
                pass
            length = _content_range_total(_header(resp.headers, "Content-Range"))
            if length is None:
                length = _parse_int(_header(resp.headers, "Content-Length"))
            accept = _accept_ranges(resp.headers) or status == 206
            return {
                "status": status,
                "length": length,
                "accept_ranges": bool(accept),
            }
    except urllib.error.HTTPError as e:
        hdrs = getattr(e, "headers", None) or getattr(e, "hdrs", None)
        return {
            "status": int(e.code),
            "length": _parse_int(_header(hdrs, "Content-Length")),
            "accept_ranges": _accept_ranges(hdrs),
            "error": f"HTTP {e.code} {e.reason}",
        }
    except (urllib.error.URLError, http.client.HTTPException, OSError, ValueError) as e:
        detail = f"HEAD failed ({head_error}); " if head_error else ""
        raise RuntimeError(f"Failed to check URL {url!r}: {detail}{e}") from e


def _sha256_file(path, chunk_size=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            data = f.read(chunk_size)
            if not data:
                break
            h.update(data)
    return h.hexdigest()


def _hash_existing(path, hasher, chunk_size):
    with open(path, "rb") as f:
        while True:
            data = f.read(chunk_size)
            if not data:
                break
            hasher.update(data)


def download_with_resume(url, dest, expected_sha256=None, chunk=1 << 20,
                         expected_size=None, workdir=None, limit=13_000_000_000):
    """Download url to dest, resuming via dest+'.part' Range requests.

    Streams with a progress bar to stderr (throttled to 0.2 s), verifies
    Content-Length/total size when known and sha256 when expected, then
    atomically os.replace()s the .part file onto dest. Checks the disk
    budget before starting and every ~64 MB during the download; on a
    mid-download budget breach the .part file is deleted and RuntimeError
    is raised. Returns dict(bytes=<int>, sha256=<hex str>).
    """
    url = _validate_url(url)
    dest = Path(dest)
    if dest.parent and str(dest.parent) != "":
        dest.parent.mkdir(parents=True, exist_ok=True)
    part = Path(str(dest) + ".part")
    chunk = int(chunk) if chunk else 1 << 20
    if chunk <= 0:
        raise ValueError(f"chunk must be positive, got {chunk}")
    budget_root = Path(workdir) if workdir is not None else (dest.parent or Path("."))
    limit = int(limit)

    part_size = int(part.stat().st_size) if part.is_file() else 0

    total_known = _parse_int(expected_size)
    if total_known is None:
        try:
            total_known = check_url(url).get("length")
        except Exception:
            total_known = None

    # Bind any existing .part to THIS url+total (audit C2 splice guard):
    # a .part seeded from a different URL (or a since-changed total size)
    # must never be appended to. Residual: same URL+same size content
    # mutation is only detectable via expected_sha256 (config-supported).
    meta_path = Path(str(part) + ".meta.json")
    if part_size > 0:
        meta = None
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            meta = None
        stale = (
            not isinstance(meta, dict)
            or meta.get("url") != url
            or (
                total_known is not None
                and meta.get("total") is not None
                and int(meta.get("total")) != int(total_known)
            )
        )
        if stale:
            print(
                f"[download] Discarding stale .part {part} "
                "(URL/size changed since it was created); restarting",
                file=sys.stderr,
            )
            part.unlink(missing_ok=True)
            meta_path.unlink(missing_ok=True)
            part_size = 0
    try:
        meta_path.write_text(
            json.dumps({"url": url, "total": total_known}), encoding="utf-8"
        )
    except OSError:
        pass

    # Budget check before start (before any GET / overwrite).
    if total_known is not None:
        incoming = max(0, int(total_known) - part_size)
    else:
        incoming = 0
    ensure_budget(budget_root, incoming, limit=limit)

    # Already-complete .part file: verify and finalize without re-downloading.
    if part_size > 0 and total_known is not None and part_size == int(total_known):
        sha = _sha256_file(part, chunk)
        if expected_sha256 and sha.lower() != str(expected_sha256).lower():
            print(
                f"[download] Existing {part} failed SHA256 check "
                f"(expected {expected_sha256}, got {sha}); deleting and restarting",
                file=sys.stderr,
            )
            part.unlink()
            part_size = 0
        else:
            print(
                f"\r{dest.name}: 100.0% {part_size} bytes "
                f"({part_size / 1e6:.1f} MB) complete (resumed)",
                file=sys.stderr, end="\n", flush=True,
            )
            meta_path.unlink(missing_ok=True)
            os.replace(part, dest)
            return {"bytes": int(part_size), "sha256": sha}

    hasher = None
    expected_total = None
    for _attempt in range(2):
        offset = int(part.stat().st_size) if part.is_file() else 0
        req_headers = {"User-Agent": "nekofish-downloader"}
        if offset > 0:
            req_headers["Range"] = f"bytes={offset}-"
        request = urllib.request.Request(url, headers=req_headers, method="GET")
        try:
            with _urlopen(request, timeout=60) as resp:
                status = int(getattr(resp, "status", None) or resp.getcode() or 0)
                append = offset > 0 and status == 206
                if status == 206 and offset > 0:
                    start = _content_range_start(_header(resp.headers, "Content-Range"))
                    if start is None or start != offset:
                        # No/mismatched Content-Range start: blind append
                        # could splice wrong bytes (audit M1) — restart clean.
                        try:
                            part.unlink()
                        except OSError:
                            pass
                        continue
                resp_len = _parse_int(_header(resp.headers, "Content-Length"))
                if append and resp_len is not None:
                    expected_total = offset + resp_len
                elif not append and resp_len is not None:
                    expected_total = resp_len
                elif total_known is not None:
                    expected_total = int(total_known)
                else:
                    expected_total = None

                hasher = hashlib.sha256()
                if append:
                    _hash_existing(part, hasher, chunk)
                    downloaded = offset
                else:
                    downloaded = 0

                session_start = time.monotonic()
                last_print = session_start
                session_bytes = 0
                since_budget_check = 0
                with open(part, "ab" if append else "wb") as f:
                    while True:
                        data = resp.read(chunk)
                        if not data:
                            break
                        f.write(data)
                        hasher.update(data)
                        n = len(data)
                        downloaded += n
                        session_bytes += n
                        since_budget_check += n
                        if since_budget_check >= (8 << 20):
                            since_budget_check = 0
                            remaining = (
                                max(0, int(expected_total) - downloaded)
                                if expected_total is not None
                                else 0
                            )
                            try:
                                ensure_budget(budget_root, remaining, limit=limit)
                            except RuntimeError as e:
                                raise _DiskBudgetExceeded(str(e)) from e
                        now = time.monotonic()
                        if now - last_print >= 0.2:
                            last_print = now
                            elapsed = max(now - session_start, 1e-9)
                            mbps = (session_bytes / elapsed) / (1024 * 1024)
                            if expected_total:
                                pct = min(100.0, 100.0 * downloaded / expected_total)
                                print(
                                    f"\r{dest.name}: {pct:5.1f}% "
                                    f"{downloaded / 1e6:.1f}/{expected_total / 1e6:.1f} MB "
                                    f"{mbps:.1f} MB/s",
                                    file=sys.stderr, end="", flush=True,
                                )
                            else:
                                print(
                                    f"\r{dest.name}: {downloaded / 1e6:.1f} MB "
                                    f"{mbps:.1f} MB/s",
                                    file=sys.stderr, end="", flush=True,
                                )
            break
        except _DiskBudgetExceeded as e:
            try:
                part.unlink()
            except OSError:
                pass
            raise RuntimeError(
                f"Download aborted, disk budget exceeded mid-download for {url!r}: {e}"
            ) from e
        except urllib.error.HTTPError as e:
            if e.code == 416 and part.is_file():
                # Stale .part larger than the resource: evict and retry
                # from scratch instead of bricking forever (audit M2).
                print(
                    f"[download] HTTP 416 for {url!r}: evicting stale "
                    f"{part} and restarting",
                    file=sys.stderr,
                )
                part.unlink(missing_ok=True)
                meta_path.unlink(missing_ok=True)
                continue
            raise RuntimeError(
                f"Download failed for {url!r}: HTTP {e.code} {e.reason}"
            ) from e
        except (urllib.error.URLError, http.client.HTTPException, OSError, ValueError) as e:
            raise RuntimeError(f"Download failed for {url!r}: {e}") from e
    else:
        raise RuntimeError(f"Download failed for {url!r}: too many restarts (range mismatch)")

    if hasher is None:
        raise RuntimeError(f"Download failed for {url!r}: no data received")

    actual_size = int(part.stat().st_size) if part.is_file() else 0
    if expected_total is not None and actual_size != int(expected_total):
        raise RuntimeError(
            f"Size mismatch for {url!r}: expected {expected_total} bytes "
            f"(Content-Length/total), got {actual_size} bytes in {part}"
        )
    if total_known is not None and actual_size != int(total_known):
        raise RuntimeError(
            f"Size mismatch for {url!r}: expected {total_known} bytes, "
            f"got {actual_size} bytes in {part}"
        )
    sha = hasher.hexdigest()
    if expected_sha256 and sha.lower() != str(expected_sha256).lower():
        # Audit H3 (R2): delete the poisoned .part+meta so a later no-SHA
        # run can never finalize these exact bytes cleanly.
        part.unlink(missing_ok=True)
        meta_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"SHA256 mismatch for {url!r}: expected {expected_sha256}, got {sha} "
            f"(partial file at {part} deleted, not moved to {dest})"
        )

    print(
        f"\r{dest.name}: 100.0% {actual_size / 1e6:.1f} MB done",
        file=sys.stderr, end="\n", flush=True,
    )
    meta_path.unlink(missing_ok=True)
    os.replace(part, dest)
    return {"bytes": int(actual_size), "sha256": sha}


_ARCHIVE_SUFFIXES = (".tar.xz", ".tar.gz", ".tar.bz2", ".tgz", ".txz", ".zip", ".part")


def _find_stockfish_binary(root):
    root = Path(root)
    if not root.is_dir():
        return None
    candidates = []
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        name = p.name
        lower = name.lower()
        if lower.endswith(_ARCHIVE_SUFFIXES):
            continue
        if name == "stockfish" or name == "stockfish.exe" or name.startswith("stockfish-"):
            # Audit LOW: exclude docs/readmes (tiny) sharing the prefix;
            # a real Stockfish binary is multiple MB.
            try:
                if p.stat().st_size < 1_000_000:
                    continue
            except OSError:
                continue
            candidates.append(p)
    if not candidates:
        return None

    def sort_key(p):
        exact = 0 if p.name in ("stockfish", "stockfish.exe") else 1
        return (exact, len(p.parts), str(p))

    candidates.sort(key=sort_key)
    return candidates[0]


def _probe_stockfish_binary(path, timeout=10):
    """True iff `path` runs and answers the UCI handshake (audit H1:
    never trust a leftover/partial extraction without probing it)."""
    try:
        proc = subprocess.run(
            [str(path)], input="uci\nquit\n", capture_output=True,
            text=True, timeout=timeout,
        )
    except Exception:
        return False
    return "uciok" in (proc.stdout or "")


def download_stockfish(cfg, workdir, force=False):
    """Download + extract Stockfish tarball; return Path to the binary."""
    workdir = Path(workdir)
    sf_cfg = (cfg or {}).get("stockfish") or {}
    if not isinstance(sf_cfg, dict):
        raise RuntimeError("Invalid config: [stockfish] section in config/data_sources.toml must be a table")

    binary_path_raw = str(sf_cfg.get("binary_path") or "").strip()
    if binary_path_raw:
        bp = Path(binary_path_raw).expanduser()
        if bp.is_file():
            print(f"[stockfish] Using configured binary_path: {bp}", file=sys.stderr)
            return bp
        print(
            f"[stockfish] Warning: configured binary_path {bp} does not exist; "
            "falling back to url download",
            file=sys.stderr,
        )

    url = str(sf_cfg.get("url") or "").strip()
    if not url:
        raise RuntimeError(
            "Stockfish URL not configured: set stockfish.url in "
            "config/data_sources.toml to a verified Stockfish release "
            ".tar.xz URL (or set stockfish.binary_path to a local binary)"
        )

    dest_dir = workdir / "stockfish"
    dest_dir.mkdir(parents=True, exist_ok=True)

    if not force:
        existing = _find_stockfish_binary(dest_dir)
        if existing is not None and _probe_stockfish_binary(existing):
            print(
                f"[stockfish] Binary already exists at {existing}; skipping "
                "download (use --force to re-download)",
                file=sys.stderr,
            )
            return existing
        if existing is not None:
            print(
                f"[stockfish] Existing {existing} failed the uci probe; "
                "re-downloading",
                file=sys.stderr,
            )

    archive_name = Path(urllib.parse.urlparse(url).path).name or "stockfish.tar.xz"
    archive = dest_dir / archive_name
    expected_sha = sf_cfg.get("sha256") or sf_cfg.get("expected_sha256") or None
    limit = _budget_limit(cfg)

    need_download = force or not archive.is_file()
    archive_url_file = Path(str(archive) + ".url.txt")
    if not need_download and not archive_url_file.is_file() and not expected_sha:
        # Audit H3 (R2): an archive with unverifiable origin (no URL
        # sidecar, no SHA) is never trusted for an executed binary.
        print(
            f"[stockfish] Existing archive {archive} has no origin "
            "record (no .url.txt sidecar, no configured SHA); re-downloading",
            file=sys.stderr,
        )
        need_download = True
    if not need_download and archive_url_file.is_file():
        try:
            prev_url = archive_url_file.read_text(encoding="utf-8").strip()
        except OSError:
            prev_url = ""
        if prev_url and prev_url != url:
            print(
                f"[stockfish] Existing archive {archive} came from a "
                "different URL; re-downloading",
                file=sys.stderr,
            )
            need_download = True
    if not need_download and expected_sha and archive.is_file():
        actual = _sha256_file(archive)
        if actual.lower() != str(expected_sha).lower():
            print(
                f"[stockfish] Existing archive {archive} failed SHA256 check; re-downloading",
                file=sys.stderr,
            )
            need_download = True

    if need_download:
        print(f"[stockfish] Downloading {url} -> {archive}", file=sys.stderr)
        download_with_resume(
            url, archive, expected_sha256=expected_sha,
            workdir=workdir, limit=limit,
        )
        try:
            archive_url_file.write_text(url, encoding="utf-8")
        except OSError:
            pass
    else:
        print(f"[stockfish] Reusing existing archive {archive}", file=sys.stderr)

    print(f"[stockfish] Extracting {archive} -> {dest_dir}", file=sys.stderr)
    try:
        with tarfile.open(archive, "r:*") as tf:
            # Budget-count the EXPANDED size before extracting (audit H1):
            # a small tarball must not expand past the 13 GB work budget.
            expanded = sum(m.size for m in tf.getmembers() if m.isfile())
            ensure_budget(workdir, int(expanded), limit=limit)
            try:
                tf.extractall(dest_dir, filter="data")
            except TypeError as e:
                # NO unfiltered fallback: traversal-safe extraction is
                # mandatory. Requires Python >= 3.12 tarfile data filter.
                raise RuntimeError(
                    "This Python's tarfile lacks the 'data' extraction "
                    "filter (need Python >= 3.12); refusing unsafe "
                    f"unfiltered extraction of {archive}"
                ) from e
    except (tarfile.TarError, EOFError, OSError) as e:
        raise RuntimeError(f"Failed to extract Stockfish archive {archive}: {e}") from e

    binary = _find_stockfish_binary(dest_dir)
    if binary is None:
        raise RuntimeError(
            f"Stockfish binary not found in archive {archive} extracted to {dest_dir}: "
            "expected a file named 'stockfish' or 'stockfish-*' inside the tarball"
        )
    if os.name == "posix":
        try:
            os.chmod(binary, 0o755)
        except OSError:
            pass
    return binary


def download_lichess_months(cfg, workdir, force=False):
    """Download Lichess elite monthly PGN shards; return list[Path]."""
    workdir = Path(workdir)
    lich = (cfg or {}).get("lichess_elite") or {}
    if not isinstance(lich, dict):
        raise RuntimeError("Invalid config: [lichess_elite] section in config/data_sources.toml must be a table")
    months = lich.get("months") or []
    if isinstance(months, str):
        months = [months]
    if not months:
        raise RuntimeError(
            "No Lichess elite months configured: set lichess_elite.months in "
            "config/data_sources.toml, e.g. months = ['2025-11'], and "
            "lichess_elite.base_url (the Lichess Elite Database is hosted at "
            "'https://database.nikonoel.fr/'); each month downloads as "
            "<base_url>lichess_elite_<YYYY-MM>.zip (PGN inside the zip)"
        )
    base_url = str(lich.get("base_url") or "").strip()
    if not base_url:
        raise RuntimeError(
            "lichess_elite.base_url not configured: set it in "
            "config/data_sources.toml, e.g. "
            "base_url = 'https://database.nikonoel.fr/' "
            "with months = ['2025-11']"
        )

    raw_dir = workdir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    limit = _budget_limit(cfg)
    sha_map = lich.get("sha256") or lich.get("expected_sha256") or {}
    if not isinstance(sha_map, dict):
        sha_map = {}

    results = []
    for month in months:
        month_str = str(month).strip()
        if not re.fullmatch(r"\d{4}-\d{2}", month_str) or not (
            1 <= int(month_str[5:7]) <= 12
        ):
            raise ValueError(
                f"Invalid Lichess elite month {month!r}: expected 'YYYY-MM' "
                "with month 01-12, e.g. '2024-01' in lichess_elite.months "
                "in config/data_sources.toml"
            )
        # The Lichess Elite Database (linked from database.lichess.org) is
        # hosted at database.nikonoel.fr as monthly ZIPs containing a .pgn
        # -- verified live 2026-12 (HTTP 200). .pgn.zst flow kept for any
        # mirror configured with format="pgn.zst".
        use_zip = (
            "nikonoel" in base_url
            or str(lich.get("format", "")).lower() == "zip"
        )
        filename = (
            f"lichess_elite_{month_str}.zip" if use_zip
            else f"lichess_elite_{month_str}.pgn.zst"
        )
        dest = raw_dir / filename
        pgn_dest = raw_dir / f"lichess_elite_{month_str}.pgn" if use_zip else dest
        if use_zip and pgn_dest.is_file() and pgn_dest.stat().st_size > 0 and not force:
            print(
                f"[lichess_elite] Skipping existing extracted {pgn_dest} "
                "(use --force to re-download)",
                file=sys.stderr,
            )
            results.append(pgn_dest)
            continue
        if dest.is_file() and dest.stat().st_size == 0 and not force:
            print(
                f"[lichess_elite] Deleting zero-byte {dest}; re-downloading",
                file=sys.stderr,
            )
            dest.unlink()
        url = base_url.rstrip("/") + "/" + filename
        if dest.is_file() and not force:
            # Audit H3 (R2): an existing file is trusted only if its size
            # matches the server's (or its SHA256 matches config).
            _expected = sha_map.get(month_str)
            _trusted = False
            if _expected:
                _trusted = _sha256_file(dest).lower() == str(_expected).lower()
            else:
                try:
                    _len = check_url(url).get("length")
                    _trusted = _len is None or int(_len) == dest.stat().st_size
                except Exception:
                    _trusted = dest.stat().st_size > 0
            if _trusted:
                print(
                    f"[lichess_elite] Skipping existing {dest} (use --force to re-download)",
                    file=sys.stderr,
                )
                results.append(dest)
                continue
            print(
                f"[lichess_elite] Existing {dest} failed size/SHA trust check; re-downloading",
                file=sys.stderr,
            )
            dest.unlink()
        expected = sha_map.get(month_str)
        print(f"[lichess_elite] Downloading {url} -> {dest}", file=sys.stderr)
        download_with_resume(
            url, dest, expected_sha256=expected,
            workdir=workdir, limit=limit,
        )
        if use_zip:
            # Extract the single .pgn member (basename only -- traversal
            # members are never honored), then delete the zip (budget).
            with zipfile.ZipFile(dest) as zf:
                members = [n for n in zf.namelist() if n.lower().endswith(".pgn")]
                if not members:
                    raise RuntimeError(
                        f"Lichess elite zip {dest} contains no .pgn member"
                    )
                with zf.open(members[0]) as src, open(pgn_dest, "wb") as out:
                    while True:
                        chunk = src.read(1 << 20)
                        if not chunk:
                            break
                        out.write(chunk)
            dest.unlink(missing_ok=True)
            print(f"[lichess_elite] Extracted {pgn_dest} from zip (zip deleted)", file=sys.stderr)
            results.append(pgn_dest)
        else:
            results.append(dest)
    return results


def _check_entries(cfg, stockfish_only=False):
    """Build (source, url) check entries without raising on missing config."""
    entries = []
    sf_cfg = (cfg or {}).get("stockfish") or {}
    sf_url = str(sf_cfg.get("url") or "").strip() if isinstance(sf_cfg, dict) else ""
    sf_binary = str(sf_cfg.get("binary_path") or "").strip() if isinstance(sf_cfg, dict) else ""
    if sf_binary and Path(sf_binary).expanduser().is_file():
        entries.append(("stockfish (binary_path)", "", None))
        # marker: handled specially in main check loop via empty url + status file
        entries[-1] = ("stockfish (binary_path)", sf_binary, "local-file")
    else:
        entries.append(("stockfish", sf_url, None))

    if not stockfish_only:
        lich = (cfg or {}).get("lichess_elite") or {}
        months = lich.get("months") or [] if isinstance(lich, dict) else []
        if isinstance(months, str):
            months = [months]
        base_url = str(lich.get("base_url") or "").strip() if isinstance(lich, dict) else ""
        if not months:
            entries.append(("lichess_elite", "", "months not configured"))
        elif not base_url:
            for m in months:
                entries.append((f"lichess_elite {m}", "", "base_url not configured"))
        else:
            for m in months:
                m_str = str(m).strip()
                if not re.fullmatch(r"\d{4}-\d{2}", m_str):
                    entries.append((f"lichess_elite {m}", "", "invalid month format"))
                else:
                    _ext = "zip" if "nikonoel" in base_url else "pgn.zst"
                    entries.append((
                        f"lichess_elite {m_str}",
                        base_url.rstrip("/") + f"/lichess_elite_{m_str}.{_ext}",
                        None,
                    ))
    return entries


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Download Stockfish + Lichess elite data within the 13 GB disk budget."
    )
    parser.add_argument("--config", default="config/data_sources.toml",
                        help="path to data_sources.toml (default: config/data_sources.toml)")
    parser.add_argument("--workdir", default="data",
                        help="working/data directory (default: data)")
    parser.add_argument("--check-only", action="store_true",
                        help="only check URLs (HEAD/range) for stockfish + each month; print a table")
    parser.add_argument("--stockfish-only", action="store_true",
                        help="only download Stockfish, skip Lichess elite months")
    parser.add_argument("--force", action="store_true",
                        help="re-download even if destination files already exist")
    args = parser.parse_args(argv)

    workdir = Path(args.workdir)
    summary = {
        "status": "error",
        "config": args.config,
        "workdir": str(workdir),
        "force": bool(args.force),
        "stockfish_only": bool(args.stockfish_only),
        "check_only": bool(args.check_only),
        "stockfish": None,
        "lichess_elite": [],
        "disk_usage_bytes": disk_usage_bytes(workdir),
        "budget_bytes": None,
        "errors": [],
    }

    try:
        cfg = load_config(args.config)
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        summary["errors"].append(str(e))
        summary["error"] = str(e)
        print(json.dumps(summary))
        return 1

    limit = _budget_limit(cfg)
    summary["budget_bytes"] = limit

    if args.check_only:
        checks = []
        all_ok = True
        # Header + rows to stdout; final JSON summary is the last stdout line.
        print(f"{'Source':<28} {'Status':<8} {'Length (bytes)':>16} {'Ranges':<8} URL")
        for source, url, note in _check_entries(cfg, stockfish_only=args.stockfish_only):
            if note == "local-file" and url:
                ok = True
                checks.append({
                    "source": source, "url": url, "status": 200,
                    "length": None, "accept_ranges": False, "ok": True,
                    "note": "local binary_path exists",
                })
                print(f"{source:<28} {'OK':<8} {'-':>16} {'-':<8} {url} (local file)")
                continue
            if not url:
                ok = False
                all_ok = False
                err = note or "URL not configured (set it in config/data_sources.toml)"
                checks.append({
                    "source": source, "url": url, "status": None,
                    "length": None, "accept_ranges": False, "ok": False,
                    "error": err,
                })
                print(f"{source:<28} {'FAIL':<8} {'-':>16} {'-':<8} ({err})")
                continue
            try:
                info = check_url(url)
            except Exception as e:
                ok = False
                all_ok = False
                checks.append({
                    "source": source, "url": url, "status": None,
                    "length": None, "accept_ranges": False, "ok": False,
                    "error": str(e),
                })
                print(f"{source:<28} {'ERR':<8} {'-':>16} {'-':<8} {url}  [{e}]")
                continue
            status = info.get("status")
            ok = isinstance(status, int) and 200 <= status < 300
            if not ok:
                all_ok = False
            length = info.get("length")
            checks.append({
                "source": source,
                "url": url,
                "status": status,
                "length": length,
                "accept_ranges": bool(info.get("accept_ranges")),
                "ok": ok,
                **({"error": info["error"]} if info.get("error") else {}),
            })
            print(
                f"{source:<28} {str(status):<8} "
                f"{str(length) if length is not None else '-':>16} "
                f"{str(bool(info.get('accept_ranges'))):<8} {url}"
            )
        summary["checks"] = checks
        summary["status"] = "ok" if all_ok else "error"
        summary["disk_usage_bytes"] = disk_usage_bytes(workdir)
        if not all_ok:
            summary["errors"].append("one or more URL checks failed")
        print(json.dumps(summary))
        return 0 if all_ok else 1

    try:
        stockfish_path = download_stockfish(cfg, workdir, force=args.force)
        summary["stockfish"] = str(stockfish_path)
        if not args.stockfish_only:
            lich_paths = download_lichess_months(cfg, workdir, force=args.force)
            summary["lichess_elite"] = [str(p) for p in lich_paths]
        summary["status"] = "ok"
        summary["disk_usage_bytes"] = disk_usage_bytes(workdir)
        print(json.dumps(summary))
        return 0
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        summary["errors"].append(str(e))
        summary["error"] = str(e)
        try:
            summary["disk_usage_bytes"] = disk_usage_bytes(workdir)
        except Exception:
            pass
        print(json.dumps(summary))
        return 1


if __name__ == "__main__":
    sys.exit(main())
