#!/usr/bin/env python3
"""Download the corpus PDFs listed in the corpus lock file and verify their sha256.

The PDFs are not committed: several of their licenses do not allow
redistribution. A clean clone runs `make fetch` before `make ingest`.
Files that already exist and match their hash are left alone.

Examples:
  python scripts/fetch_corpus.py                  # download what is missing, verify everything
  python scripts/fetch_corpus.py --verify-only    # no network; only check local files
  python scripts/fetch_corpus.py --only S001,S016
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Dict, List

USER_AGENT = "Personal-Research-Portal-corpus-fetch/1.0 (+https://github.com/torqueda/Personal-Research-Portal---RAG)"
REQUIRED_COLS = ["source_id", "file", "sha256", "url"]
RETRYABLE_HTTP = {406, 429, 500, 502, 503, 504}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_lock(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        missing = [c for c in REQUIRED_COLS if c not in (reader.fieldnames or [])]
        if missing:
            raise SystemExit(f"{path} is missing columns: {', '.join(missing)}")
        return list(reader)


def download(url: str, dest: Path, timeout: int, attempts: int = 3) -> None:
    """Stream `url` into `dest`, retrying transient HTTP and network errors."""
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/pdf,*/*"})
    for attempt in range(1, attempts + 1):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp, dest.open("wb") as out:
                while block := resp.read(1024 * 1024):
                    out.write(block)
            return
        except urllib.error.HTTPError as e:
            dest.unlink(missing_ok=True)
            if e.code not in RETRYABLE_HTTP or attempt == attempts:
                raise
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            dest.unlink(missing_ok=True)
            if attempt == attempts:
                raise
        time.sleep(10 * attempt)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lock", default="data/manifest/corpus.lock.csv", help="CSV with source_id, file, sha256, url (plus optional bytes, landing_page, license)")
    ap.add_argument("--root", default=".", help="Directory that the lock file's `file` paths are relative to")
    ap.add_argument("--only", default="", help="Comma-separated source_ids to process (default: all)")
    ap.add_argument("--verify-only", action="store_true", help="Do not download; only check files that are already present")
    ap.add_argument("--delay", type=float, default=3.0, help="Seconds to wait between downloads (arXiv asks automated clients for 3)")
    ap.add_argument("--timeout", type=int, default=120, help="Per-request timeout in seconds")
    args = ap.parse_args()

    rows = read_lock(Path(args.lock))
    if args.only:
        wanted = {s.strip() for s in args.only.split(",") if s.strip()}
        unknown = sorted(wanted - {r["source_id"] for r in rows})
        if unknown:
            print(f"Unknown source_id(s): {', '.join(unknown)}", file=sys.stderr)
            return 2
        rows = [r for r in rows if r["source_id"] in wanted]

    root = Path(args.root)
    problems: List[str] = []
    downloads = 0

    for row in rows:
        sid, url = row["source_id"], row["url"]
        expected = row["sha256"].strip().lower()
        dest = root / row["file"]

        if dest.exists():
            actual = sha256_file(dest)
            if actual == expected:
                print(f"{sid}: ok ({dest})")
            else:
                problems.append(f"{sid}: {dest} does not match the lock (sha256 {actual}); delete it and re-run to download a fresh copy")
            continue

        if args.verify_only:
            problems.append(f"{sid}: missing {dest}")
            continue

        if downloads:
            time.sleep(args.delay)
        downloads += 1

        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_name(dest.name + ".part")
        try:
            download(url, part, timeout=args.timeout)
        except Exception as e:
            problems.append(f"{sid}: download failed from {url} ({e})")
            continue

        # Only a verified file ever lands at `dest`.
        actual = sha256_file(part)
        if actual != expected:
            part.unlink()
            where = row.get("landing_page") or url
            problems.append(f"{sid}: downloaded file does not match the lock (sha256 {actual}); the publisher may have changed it, see {where}")
            continue

        os.replace(part, dest)
        print(f"{sid}: downloaded ({dest})")

    sys.stdout.flush()  # keep problems after the per-file lines when output is piped
    for p in problems:
        print(p, file=sys.stderr)
    print(f"{len(rows) - len(problems)}/{len(rows)} corpus files verified")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
