"""Shared helpers for the gold question set: quote normalization and matching, PDF page lookup, and per-item checks.

Used by scripts/validate_gold.py, scripts/locate_quote.py, scripts/fill_evidence_pages.py, and the portal's Gold Review page.
"""
from __future__ import annotations

import csv
import re
import unicodedata
from datetime import date
from difflib import SequenceMatcher
from pathlib import Path
from typing import Dict, List, Optional, Tuple

TYPE_TARGETS = {"single_fact": 35, "mechanism": 25, "synthesis": 25, "numeric": 10, "unanswerable": 15, "false_premise": 10}
SPLIT_TARGETS = {"dev": 30, "test": 90}
DIFFICULTIES = {"easy", "medium", "hard"}
REQUIRED = {"id": str, "type": str, "difficulty": str, "question": str, "answerable": bool,
            "gold_answer": str, "key_points": list, "evidence": list, "author": str, "created": str}
MAX_QUOTE_CHARS = 400  # keep quotes to a sentence or two (see docs/CORPUS_POLICY.md, Licensing)


def normalize(text: str) -> str:
    """Make PDF text and typed quotes comparable: unify quotes/dashes/ligatures, drop hyphenation, collapse whitespace."""
    text = unicodedata.normalize("NFKC", text)
    text = text.translate(str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"',
                                         "–": "-", "—": "-", "−": "-", "­": ""}))
    text = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", text)
    return re.sub(r"\s+", " ", text).strip()


def best_match(quote: str, text: str, max_anchors: int = 50) -> float:
    """Similarity (0-1) between the quote and its best-aligned, same-length window in the text.

    Candidate alignments come from where pieces of the quote occur verbatim, plus the longest
    common substring, so one extraction glitch in the quote doesn't hide the match.
    """
    if not quote:
        return 0.0
    if quote in text:
        return 1.0
    starts = set()
    k = min(30, max(10, len(quote) // 4))
    for i in range(0, max(1, len(quote) - k + 1), max(1, k // 2)):
        piece = quote[i:i + k]
        pos = text.find(piece)
        while pos != -1 and len(starts) < max_anchors:
            starts.add(max(0, pos - i))
            pos = text.find(piece, pos + 1)
    if not starts:  # no piece matched verbatim: fall back to the (slow) longest common substring
        anchor = SequenceMatcher(None, text, quote, autojunk=False).find_longest_match(0, len(text), 0, len(quote))
        if anchor.size:
            starts.add(max(0, anchor.a - anchor.b))
    best = 0.0
    for start in starts:
        for shift in (-10, 0, 10):  # tolerate small insertions or deletions before the anchored piece
            a = max(0, start + shift)
            best = max(best, SequenceMatcher(None, text[a:a + len(quote)], quote, autojunk=False).ratio())
    return best


class Corpus:
    def __init__(self, manifest: Path, processed_dir: Path, lock: Optional[Path]):
        with manifest.open(encoding="utf-8", newline="") as f:
            self.sources = {r["source_id"]: r for r in csv.DictReader(f)}
        self.processed_dir = processed_dir
        self.pdf_paths: Dict[str, Path] = {}
        if lock and lock.exists():
            with lock.open(encoding="utf-8", newline="") as f:
                self.pdf_paths = {r["source_id"]: Path(r["file"]) for r in csv.DictReader(f)}
        self._text: Dict[str, Optional[str]] = {}
        self._pages: Dict[str, Optional[List[str]]] = {}

    def text(self, sid: str) -> Optional[str]:
        if sid not in self._text:
            path = self.processed_dir / f"{sid}.txt"
            self._text[sid] = normalize(path.read_text(encoding="utf-8")) if path.exists() else None
        return self._text[sid]

    def pages(self, sid: str) -> Optional[List[str]]:
        if sid not in self._pages:
            path = self.pdf_paths.get(sid)
            if not path or not path.exists():
                self._pages[sid] = None
            else:
                import fitz  # PyMuPDF; only needed for --check-pages
                with fitz.open(path) as doc:
                    self._pages[sid] = [normalize(p.get_text("text")) for p in doc]
        return self._pages[sid]


def find_page(pages: List[str], quote: str, min_ratio: float) -> Tuple[Optional[int], float]:
    """Best page (1-based) for a normalized quote. A quote crossing a page break is credited to its first page."""
    page, best = None, 0.0
    for n, text in enumerate(pages, 1):
        r = best_match(quote, text)
        if r > best:
            page, best = n, r
        if best == 1.0:
            return page, best
    if best < min_ratio:
        for n in range(1, len(pages)):
            r = best_match(quote, pages[n - 1] + " " + pages[n])
            if r > best:
                page, best = n, r
    return page, best


def check_item(item: Dict, corpus: Corpus, min_ratio: float, check_pages: bool, drafts: bool = False) -> Tuple[List[str], List[str]]:
    errors: List[str] = []
    warnings: List[str] = []
    for field, kind in REQUIRED.items():
        if field not in item:
            errors.append(f"missing {field}")
        elif not isinstance(item[field], kind):
            errors.append(f"{field} must be {kind.__name__}")
    if errors:
        return errors, warnings

    id_pattern, id_example = (r"D\d{3}", "D001") if drafts else (r"G\d{3}", "G001")
    if not re.fullmatch(id_pattern, item["id"]):
        errors.append(f"id must look like {id_example}")
    if item["type"] not in TYPE_TARGETS:
        errors.append(f"type {item['type']!r} is not one of {sorted(TYPE_TARGETS)}")
    if item["difficulty"] not in DIFFICULTIES:
        errors.append(f"difficulty {item['difficulty']!r} is not one of {sorted(DIFFICULTIES)}")
    if item.get("split") and item["split"] not in SPLIT_TARGETS:
        errors.append(f"split {item['split']!r} is not dev or test")
    if "drafted_by" in item and not (isinstance(item["drafted_by"], str) and item["drafted_by"].strip()):
        errors.append("drafted_by, when present, must be a non-empty string")
    try:
        date.fromisoformat(item["created"])
    except ValueError:
        errors.append("created must be YYYY-MM-DD")
    for field in ("question", "gold_answer") if drafts else ("question", "gold_answer", "author"):
        if not item[field].strip():
            errors.append(f"empty {field}")

    evidence = item["evidence"]
    if item["type"] == "unanswerable":
        if item["answerable"]:
            errors.append("unanswerable items must have answerable=false")
        if evidence:
            errors.append("unanswerable items must not list evidence")
        check = item.get("absence_check") or {}
        if not check.get("queries") or not check.get("checked_on"):
            errors.append("unanswerable items need absence_check with the search queries and checked_on date")
    else:
        if not item["answerable"]:
            errors.append(f"{item['type']} items must have answerable=true")
        if not evidence:
            errors.append("answerable items need at least one evidence quote")
        if not item["key_points"] or not all(isinstance(k, str) and k.strip() for k in item["key_points"]):
            errors.append("answerable items need non-empty key_points")
    if item["type"] == "synthesis" and len({e.get("source_id") for e in evidence if isinstance(e, dict)}) < 2:
        errors.append("synthesis items need evidence from at least two sources")

    for n, ev in enumerate(evidence, 1):
        where = f"evidence {n}"
        if not isinstance(ev, dict) or not {"source_id", "page", "quote"} <= set(ev):
            errors.append(f"{where}: needs source_id, page, quote")
            continue
        sid, page, quote = ev["source_id"], ev["page"], ev["quote"]
        if sid not in corpus.sources:
            errors.append(f"{where}: unknown source_id {sid}")
            continue
        if page is None and drafts:
            warnings.append(f"{where}: no page yet (run scripts/fill_evidence_pages.py)")
        elif not isinstance(page, int) or page < 1:
            errors.append(f"{where}: page must be a positive integer")
        if not isinstance(quote, str) or len(quote.strip()) < 20:
            errors.append(f"{where}: quote must be at least 20 characters")
            continue
        if len(quote) > MAX_QUOTE_CHARS:
            warnings.append(f"{where}: quote is {len(quote)} characters; keep it to a sentence or two")
        text = corpus.text(sid)
        if text is None:
            errors.append(f"{where}: no processed text for {sid} (run make ingest)")
            continue
        q = normalize(quote)
        ratio = best_match(q, text)
        if ratio < min_ratio:
            errors.append(f"{where}: quote not found in {sid} (best match {ratio:.2f} < {min_ratio})")
            continue
        if check_pages and isinstance(page, int):
            pages = corpus.pages(sid)
            if pages is None:
                warnings.append(f"{where}: no PDF for {sid}, page not checked")
            elif not 1 <= page <= len(pages):
                errors.append(f"{where}: page {page} is outside 1-{len(pages)}")
            else:
                nearby = [p for p in (page - 1, page) if 1 <= p <= len(pages)]  # two-page windows cover page-1 .. page+1
                page_ratio = max(best_match(q, pages[p - 1] + " " + (pages[p] if p < len(pages) else "")) for p in nearby)
                if page_ratio < min_ratio:
                    errors.append(f"{where}: quote not found on or next to page {page} of {sid} (best {page_ratio:.2f})")
    return errors, warnings
