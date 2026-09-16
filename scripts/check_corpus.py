#!/usr/bin/env python3
"""Check the corpus manifest and lock file against docs/CORPUS_POLICY.md.

Errors (exit 1) are problems that make a corpus version ambiguous or unfetchable:
missing fields, duplicates, unknown roles or licenses, dates outside the policy,
or a manifest and lock that disagree. Warnings are policy targets not yet met,
such as the corpus size or the core/adjacent mix.
"""
from __future__ import annotations

import argparse
import csv
import io
import re
import sys
from collections import Counter
from datetime import date
from pathlib import Path
from typing import Dict, List, Tuple

MANIFEST_COLS = ["source_id", "title", "authors", "year", "type", "venue", "link_or_doi",
                 "relevance_note", "role", "corpus_version", "license", "added_on"]
LOCK_COLS = ["source_id", "file", "bytes", "sha256", "url", "landing_page"]
ROLES = {"core", "adjacent"}
LICENSES = {
    "CC-BY-4.0", "CC-BY-SA-4.0", "CC-BY-NC-4.0", "CC-BY-NC-SA-4.0", "CC-BY-NC-ND-4.0",
    "CC0-1.0", "arXiv-nonexclusive-distrib-1.0",
}
LINK_RE = re.compile(r"^(arXiv:\d{4}\.\d{4,5}v\d+|doi:10\.\S+|acl:\S+)$")
POLICY_YEARS = (2023, 2026)      # applies to documents added in v2 or later
TARGET_SIZE = (60, 80)
TARGET_ADJACENT_SHARE = (0.25, 0.35)
GARBLED_RE = re.compile("[-�]")


def read_csv(path: Path) -> Tuple[List[str], List[Dict[str, str]]]:
    try:
        text = path.read_bytes().decode("utf-8")
    except UnicodeDecodeError as e:
        raise SystemExit(f"{path} is not valid UTF-8 ({e})")
    reader = csv.DictReader(io.StringIO(text, newline=""))
    rows = list(reader)
    return list(reader.fieldnames or []), rows


def norm_title(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", title.lower()).strip()


def duplicates(values: List[str]) -> List[str]:
    return sorted(v for v, n in Counter(values).items() if v and n > 1)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default="data/manifest/Corpus.csv")
    ap.add_argument("--lock", default="data/manifest/corpus.lock.csv")
    args = ap.parse_args()

    errors: List[str] = []
    warnings: List[str] = []

    m_cols, manifest = read_csv(Path(args.manifest))
    l_cols, lock = read_csv(Path(args.lock))
    missing = [f"manifest column {c}" for c in MANIFEST_COLS if c not in m_cols]
    missing += [f"lock column {c}" for c in LOCK_COLS if c not in l_cols]
    if missing:
        print("error: missing " + ", ".join(missing), file=sys.stderr)
        return 1

    for label, values in (
        ("source_id", [r["source_id"] for r in manifest]),
        ("link_or_doi", [r["link_or_doi"].lower() for r in manifest]),
        ("title", [norm_title(r["title"]) for r in manifest]),
        ("lock source_id", [r["source_id"] for r in lock]),
        ("lock file", [r["file"] for r in lock]),
        ("lock url", [r["url"] for r in lock]),
        ("lock sha256", [r["sha256"] for r in lock]),
    ):
        for v in duplicates(values):
            errors.append(f"duplicate {label}: {v}")

    for r in manifest:
        sid = r["source_id"]
        if not re.fullmatch(r"S\d{3}", sid):
            errors.append(f"{sid}: source_id must look like S001")
        for c in MANIFEST_COLS:
            if not (r.get(c) or "").strip():
                errors.append(f"{sid}: empty {c}")
            elif GARBLED_RE.search(r[c]):
                errors.append(f"{sid}: garbled characters in {c}")
        if r["role"] not in ROLES:
            errors.append(f"{sid}: role {r['role']!r} is not one of {sorted(ROLES)}")
        if r["license"] not in LICENSES:
            errors.append(f"{sid}: unknown license {r['license']!r}")
        if not LINK_RE.match(r["link_or_doi"]):
            errors.append(f"{sid}: link_or_doi {r['link_or_doi']!r} must be arXiv:<id>v<n>, doi:10.<...>, or acl:<id>")
        try:
            date.fromisoformat(r["added_on"])
        except ValueError:
            errors.append(f"{sid}: added_on {r['added_on']!r} is not a YYYY-MM-DD date")
        version = re.fullmatch(r"v(\d+)", r["corpus_version"])
        if not version:
            errors.append(f"{sid}: corpus_version {r['corpus_version']!r} must look like v2")
        try:
            year = int(r["year"])
        except ValueError:
            errors.append(f"{sid}: year {r['year']!r} is not a number")
            continue
        if version and int(version.group(1)) >= 2 and not POLICY_YEARS[0] <= year <= POLICY_YEARS[1]:
            errors.append(f"{sid}: year {year} is outside the policy's {POLICY_YEARS[0]}-{POLICY_YEARS[1]} range")

    manifest_ids = {r["source_id"] for r in manifest}
    lock_ids = {r["source_id"] for r in lock}
    for sid in sorted(manifest_ids - lock_ids):
        errors.append(f"{sid}: in the manifest but not in the lock")
    for sid in sorted(lock_ids - manifest_ids):
        errors.append(f"{sid}: in the lock but not in the manifest")

    for r in lock:
        sid = r["source_id"]
        if not re.fullmatch(r"[0-9a-f]{64}", r["sha256"]):
            errors.append(f"{sid}: lock has no valid sha256 (run scripts/fetch_corpus.py --record-new)")
        if not r["bytes"].isdigit():
            errors.append(f"{sid}: lock bytes {r['bytes']!r} is not a number")
        if not r["url"].startswith("https://"):
            errors.append(f"{sid}: lock url must use https")
        if not r["file"].startswith("data/raw/") or not r["file"].lower().endswith(".pdf"):
            errors.append(f"{sid}: lock file must be a PDF under data/raw/")

    roles = Counter(r["role"] for r in manifest)
    total = len(manifest)
    share = roles["adjacent"] / total if total else 0.0
    if not TARGET_SIZE[0] <= total <= TARGET_SIZE[1]:
        warnings.append(f"{total} documents; the policy targets {TARGET_SIZE[0]}-{TARGET_SIZE[1]}")
    if not TARGET_ADJACENT_SHARE[0] <= share <= TARGET_ADJACENT_SHARE[1]:
        warnings.append(f"adjacent share is {share:.0%}; the policy targets about 30%")

    versions = Counter(r["corpus_version"] for r in manifest)
    print(f"{total} documents: {roles['core']} core, {roles['adjacent']} adjacent ({share:.0%}); "
          f"by corpus_version: {dict(sorted(versions.items()))}")
    for w in warnings:
        print(f"warning: {w}")
    for e in errors:
        print(f"error: {e}", file=sys.stderr)
    print(f"{len(errors)} error(s), {len(warnings)} warning(s)")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
