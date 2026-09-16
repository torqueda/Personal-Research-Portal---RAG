"""Retrieval over a benchmark index: dense (course scoring), BM25, or hybrid by reciprocal rank fusion, with an optional reranker."""
from __future__ import annotations

from typing import Any, Callable, Dict, List

from src.bench.corpus import Embedder, IndexBundle
from src.retrieve import rank_candidates, tokenize


class Retriever:
    def __init__(self, cfg: Dict[str, Any], bundle: IndexBundle, get_embedder: Callable[[], Embedder], query_prefix: str = ""):
        self.cfg = cfg
        self.bundle = bundle
        self.get_embedder = get_embedder
        self.query_prefix = query_prefix
        self.meta = [{k: c.get(k, "") for k in ("chunk_id", "source_id", "section", "title")} for c in bundle.chunks]
        self.text = {c["chunk_id"]: c["text"] for c in bundle.chunks}
        self._bm25 = None
        self._reranker = None

    def warm_up(self) -> None:
        """Load models and build the BM25 index up front, so the first question's latency isn't inflated."""
        if self.cfg["method"] in ("dense", "hybrid"):
            self.get_embedder()
        if self.cfg["method"] in ("bm25", "hybrid"):
            self._bm25_index()
        if self.cfg["reranker"]:
            self._cross_encoder()

    def search(self, question: str) -> List[Dict[str, Any]]:
        k = self.cfg["k"]
        n = self.cfg["rerank_candidates"] if self.cfg["reranker"] else k
        method = self.cfg["method"]
        if method == "dense":
            results = self._dense(question, n)
        elif method == "bm25":
            results = self._bm25_search(question, n)
        else:
            results = self._hybrid(question, n)
        if self.cfg["reranker"]:
            results = self._rerank(question, results)[:k]
        for rank, r in enumerate(results, start=1):
            r["rank"] = rank
        return results

    def _dense(self, question: str, n: int) -> List[Dict[str, Any]]:
        q = self.get_embedder().encode([self.query_prefix + question])
        scores, ids = self.bundle.index.search(q, max(self.cfg["candidate_k"], n))
        boost = self.cfg["lexical_boost"]
        results, _ = rank_candidates(
            question, scores[0].tolist(), ids[0].tolist(), self.meta, self.text, n,
            min_score_ratio=self.cfg["min_score_ratio"], min_score_abs_delta=self.cfg["min_score_abs_delta"],
            lexical_rerank=bool(boost), lexical_boost=boost, score_filter=self.cfg["score_filter"],
        )
        return results

    def _bm25_index(self):
        if self._bm25 is None:
            from rank_bm25 import BM25Okapi

            self._bm25 = BM25Okapi([tokenize(c["text"]) for c in self.bundle.chunks])
        return self._bm25

    def _bm25_search(self, question: str, n: int) -> List[Dict[str, Any]]:
        scores = self._bm25_index().get_scores(tokenize(question))
        order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))[:n]
        return [self._record(i, float(scores[i])) for i in order]

    def _hybrid(self, question: str, n: int) -> List[Dict[str, Any]]:
        depth, rrf_k = self.cfg["candidate_k"], self.cfg["rrf_k"]
        fused: Dict[int, float] = {}
        ranks: Dict[int, Dict[str, int]] = {}
        for name, hits in (("dense", self._dense(question, depth)), ("bm25", self._bm25_search(question, depth))):
            for rank, hit in enumerate(hits, start=1):
                fused[hit["row_id"]] = fused.get(hit["row_id"], 0.0) + 1.0 / (rrf_k + rank)
                ranks.setdefault(hit["row_id"], {})[name] = rank
        order = sorted(fused, key=lambda i: (-fused[i], i))[:n]
        return [{**self._record(i, fused[i]), "component_ranks": ranks[i]} for i in order]

    def _cross_encoder(self):
        if self._reranker is None:
            from sentence_transformers import CrossEncoder

            name, revision = self.cfg["reranker"], self.cfg["reranker_revision"]
            try:  # a pinned revision already on disk needs no network
                self._reranker = CrossEncoder(name, revision=revision, local_files_only=True)
            except (OSError, ValueError):
                self._reranker = CrossEncoder(name, revision=revision)
        return self._reranker

    def _rerank(self, question: str, results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        scores = self._cross_encoder().predict([(question, r["text"]) for r in results]) if results else []
        for r, s in zip(results, scores):
            r["retrieval_score"] = r["score"]
            r["score"] = float(s)
        return sorted(results, key=lambda r: -r["score"])

    def _record(self, row_id: int, score: float) -> Dict[str, Any]:
        m = self.meta[row_id]
        return {
            "score": score, "combined_score": score, "lexical": None, "row_id": row_id,
            "chunk_id": m["chunk_id"], "source_id": m["source_id"], "section": m["section"], "title": m["title"],
            "text": self.text[m["chunk_id"]],
        }
