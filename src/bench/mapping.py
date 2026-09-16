"""Map gold evidence quotes to the chunks that contain them, at run time, so labels survive re-chunking."""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

from src.gold import best_match, normalize

MIN_RATIO = 0.9
PIECE = 30
MIN_JOIN_OVERLAP = 10


def _pieces_found(quote: str, text: str) -> int:
    step = PIECE // 2
    return sum(1 for i in range(0, max(1, len(quote) - PIECE + 1), step) if quote[i:i + PIECE] in text)


def join_adjacent(a: str, b: str) -> str:
    """Join consecutive chunks, dropping the overlap the chunker repeated at the start of b."""
    for k in range(min(len(a), len(b)), MIN_JOIN_OVERLAP - 1, -1):
        if a.endswith(b[:k]):
            return a + b[k:]
    return a + " " + b


class EvidenceMapper:
    """Finds, for a (source_id, quote), every set of chunks that together contain the whole quote.

    A quote inside one chunk maps to single-chunk sets (overlapping chunks can each hold it). A quote
    that straddles a chunk boundary maps to the pair of adjacent chunks. An empty result means the quote
    isn't in any chunk, e.g. because it sits in a section the chunker skips.
    """

    def __init__(self, chunks: Sequence[Dict]):
        self.by_source: Dict[str, List[Tuple[str, str]]] = {}
        for c in chunks:
            self.by_source.setdefault(c["source_id"], []).append((c["chunk_id"], normalize(c["text"])))
        self._cache: Dict[Tuple[str, str], List[List[str]]] = {}

    def map(self, source_id: str, quote: str) -> List[List[str]]:
        key = (source_id, quote)
        if key not in self._cache:
            self._cache[key] = self._find(self.by_source.get(source_id, []), normalize(quote))
        return self._cache[key]

    @staticmethod
    def _find(chunks: List[Tuple[str, str]], quote: str) -> List[List[str]]:
        likely = [c for c in chunks if _pieces_found(quote, c[1])] or chunks
        singles = [[cid] for cid, text in likely if best_match(quote, text) >= MIN_RATIO]
        if singles:
            return singles
        return [
            [a_id, b_id]
            for (a_id, a_text), (b_id, b_text) in zip(chunks, chunks[1:])
            if _pieces_found(quote, a_text + " " + b_text) and best_match(quote, join_adjacent(a_text, b_text)) >= MIN_RATIO
        ]


def evidence_rank(chunk_sets: List[List[str]], ranks: Dict[str, int]) -> Optional[int]:
    """Rank at which a piece of evidence becomes fully retrieved: the best set's worst chunk rank, or None."""
    covered = [max(ranks[c] for c in s) for s in chunk_sets if all(c in ranks for c in s)]
    return min(covered) if covered else None
