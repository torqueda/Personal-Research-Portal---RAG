#!/usr/bin/env python3
"""Download the corpus PDFs listed in the corpus lock file and verify their sha256.

The PDFs are not committed: several of their licenses do not allow
redistribution. A clean clone runs `make fetch` before `make ingest`.
Files that already exist and match their hash are left alone.

To add a document, give it a lock row with `source_id`, `file`, `url`, and
`landing_page` but no `sha256`, then run with --record-new: the file is
downloaded, checked to be a PDF, and its size and hash are written to the lock.

Examples:
  python scripts/fetch_corpus.py                  # download what is missing, verify everything
  python scripts/fetch_corpus.py --verify-only    # no network; only check local files
  python scripts/fetch_corpus.py --record-new     # also download unhashed rows and record their hashes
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
from typing import Dict, List, Tuple

USER_AGENT = "Personal-Research-Portal-corpus-fetch/1.0 (+https://github.com/torqueda/Personal-Research-Portal---RAG)"
REQUIRED_COLS = ["source_id", "file", "sha256", "url"]
RETRYABLE_HTTP = {406, 429, 500, 502, 503, 504}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def is_pdf(path: Path) -> bool:
    with path.open("rb") as f:
        return b"%PDF-" in f.read(1024)


def read_lock(path: Path) -> Tuple[List[str], List[Dict[str, str]]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        missing = [c for c in REQUIRED_COLS if c not in fieldnames]
        if missing:
            raise SystemExit(f"{path} is missing columns: {', '.join(missing)}")
        return fieldnames, list(reader)


def write_lock(path: Path, fieldnames: List[str], rows: List[Dict[str, str]]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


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
    ap.add_argument("--lock", default="data/manifest/corpus.lock.csv", help="CSV with source_id, file, sha256, url (plus optional bytes, landing_page, note)")
    ap.add_argument("--root", default=".", help="Directory that the lock file's `file` paths are relative to")
    ap.add_argument("--only", default="", help="Comma-separated source_ids to process (default: all)")
    ap.add_argument("--verify-only", action="store_true", help="Do not download; only check files that are already present")
    ap.add_argument("--record-new", action="store_true", help="Download rows that have no sha256 yet and write their hash and size to the lock")
    ap.add_argument("--delay", type=float, default=3.0, help="Seconds to wait between downloads (arXiv asks automated clients for 3)")
    ap.add_argument("--timeout", type=int, default=120, help="Per-request timeout in seconds")
    args = ap.parse_args()

    lock_path = Path(args.lock)
    fieldnames, all_rows = read_lock(lock_path)
    rows = all_rows
    if args.only:
        wanted = {s.strip() for s in args.only.split(",") if s.strip()}
        unknown = sorted(wanted - {r["source_id"] for r in all_rows})
        if unknown:
            print(f"Unknown source_id(s): {', '.join(unknown)}", file=sys.stderr)
            return 2
        rows = [r for r in all_rows if r["source_id"] in wanted]

    root = Path(args.root)
    problems: List[str] = []
    downloads = 0
    recorded = 0

    for row in rows:
        sid, url = row["source_id"], row["url"]
        expected = row["sha256"].strip().lower()
        dest = root / row["file"]

        if not expected and (args.verify_only or not args.record_new):
            problems.append(f"{sid}: no sha256 in the lock; run with --record-new to download it and record its hash")
            continue

        if expected and dest.exists():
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

        if not is_pdf(part):
            part.unlink()
            problems.append(f"{sid}: {url} did not return a PDF (the server may have sent an error or login page)")
            continue

        # Only a verified (or newly recorded) file ever lands at `dest`.
        actual = sha256_file(part)
        if expected and actual != expected:
            part.unlink()
            where = row.get("landing_page") or url
            problems.append(f"{sid}: downloaded file does not match the lock (sha256 {actual}); the publisher may have changed it, see {where}")
            continue

        os.replace(part, dest)
        if expected:
            print(f"{sid}: downloaded ({dest})")
        else:
            row["sha256"] = actual
            if "bytes" in row:
                row["bytes"] = str(dest.stat().st_size)
            recorded += 1
            print(f"{sid}: downloaded and recorded sha256 {actual[:12]}… ({dest})")

    if recorded:
        write_lock(lock_path, fieldnames, all_rows)
        print(f"Recorded {recorded} new hash(es) in {lock_path}")

    sys.stdout.flush()  # keep problems after the per-file lines when output is piped
    for p in problems:
        print(p, file=sys.stderr)
    print(f"{len(rows) - len(problems)}/{len(rows)} corpus files verified")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
