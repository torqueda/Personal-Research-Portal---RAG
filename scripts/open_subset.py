#!/usr/bin/env python3
"""Write the manifest of the openly licensed papers (CC BY 4.0 and CC0), the only ones the public demo indexes.

The demo's index holds chunk text, so it may only contain papers whose license allows redistribution.

    python scripts/open_subset.py                 # writes data/manifest/open/Corpus.csv
    python scripts/open_subset.py --ids           # prints the source IDs, comma-separated (for fetch_corpus.py --only)
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

OPEN_LICENSES = ("CC-BY-4.0", "CC0-1.0")


def open_rows(manifest: Path):
    with manifest.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        return list(reader.fieldnames or []), [r for r in reader if r["license"] in OPEN_LICENSES]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default="data/manifest/Corpus.csv")
    # its own folder, because src.ingest writes manifest.enriched.csv next to the manifest it reads
    ap.add_argument("--out", default="data/manifest/open/Corpus.csv")
    ap.add_argument("--ids", action="store_true", help="print the source IDs instead of writing the manifest")
    args = ap.parse_args()

    fields, rows = open_rows(Path(args.manifest))
    if args.ids:
        print(",".join(r["source_id"] for r in rows))
        return
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {out}: {len(rows)} openly licensed papers ({', '.join(OPEN_LICENSES)})")


if __name__ == "__main__":
    main()
