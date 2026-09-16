"""Chunk and embed the corpus for a benchmark config, cached per (corpus content, chunking, embedding).

The section strategy reuses the course chunker (src/chunk.py) and embeds in the same batch order
as src/index.py, so the baseline config reproduces the course index.
"""
from __future__ import annotations

import csv
import hashlib
import json
import shutil
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Protocol, Sequence

import faiss
import numpy as np

from src.chunk import chunk_document, should_skip_section, sliding_chunks, split_into_sections

CACHE_DIR = Path("cache/index")
META_FIELDS = ("title", "year", "type", "link_or_doi")


class Embedder(Protocol):
    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """Return L2-normalized float32 vectors, one row per text."""


def l2_normalize(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.clip(norms, 1e-12, None)


class SentenceTransformerEmbedder:
    """A pinned sentence-transformers model, loaded once, encoding in fixed-size batches like src/index.py."""

    def __init__(self, model: str, revision: str, batch_size: int = 64):
        from sentence_transformers import SentenceTransformer  # heavy import; only when embedding for real
        from transformers.utils import logging as hf_logging

        hf_logging.disable_progress_bar()
        try:  # a pinned revision already on disk needs no network
            self.model = SentenceTransformer(model, revision=revision, local_files_only=True)
        except (OSError, ValueError):
            self.model = SentenceTransformer(model, revision=revision)
        self.batch_size = batch_size

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        texts = list(texts)
        batches = [
            self.model.encode(texts[i:i + self.batch_size], convert_to_numpy=True, show_progress_bar=False).astype(np.float32)
            for i in range(0, len(texts), self.batch_size)
        ]
        return l2_normalize(np.vstack(batches)) if batches else np.zeros((0, 0), dtype=np.float32)


@dataclass
class IndexBundle:
    key: str
    chunks: List[Dict[str, Any]]
    embeddings: np.ndarray
    index: faiss.Index
    info: Dict[str, Any]


def read_manifest(path: Path) -> List[Dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def corpus_fingerprint(corpus_cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Hashes of the manifest and every processed text, plus a check that the corpus version matches."""
    manifest = read_manifest(Path(corpus_cfg["manifest"]))
    versions = sorted({r["corpus_version"] for r in manifest}, key=lambda v: int(v.lstrip("v")))
    if versions[-1] != corpus_cfg["version"]:
        raise ValueError(f"config asks for corpus {corpus_cfg['version']}, but the manifest is at {versions[-1]}")
    processed = Path(corpus_cfg["processed_dir"])
    text_hash = hashlib.sha256()
    missing = []
    for row in manifest:
        path = processed / f"{row['source_id']}.txt"
        if not path.exists():
            missing.append(row["source_id"])
            continue
        text_hash.update(row["source_id"].encode())
        text_hash.update(hashlib.sha256(path.read_bytes()).digest())
    if missing:
        raise FileNotFoundError(f"no processed text for {', '.join(missing[:5])}{'…' if len(missing) > 5 else ''}; run make fetch ingest")
    manifest_hash = hashlib.sha256(Path(corpus_cfg["manifest"]).read_bytes()).hexdigest()
    return {"version": corpus_cfg["version"], "documents": len(manifest), "manifest_sha256": manifest_hash, "text_sha256": text_hash.hexdigest()}


def fixed_windows(source_id: str, text: str, meta: Dict[str, Any], size: int, overlap: int, min_chars: int, start_index: int) -> List[Dict[str, Any]]:
    """Windows over the document with skipped sections removed, ignoring section boundaries.

    Each window is labeled with the section it starts in, so the prompt-time section filter still applies.
    """
    sections = [s for s in split_into_sections(text) if not should_skip_section(s["section"])]
    labels, parts, pos = [], [], 0
    for sec in sections:
        labels.append((pos, sec["section"]))
        parts.append(sec["text"])
        pos += len(sec["text"]) + 2
    body = "\n\n".join(parts)
    rows, idx = [], start_index
    for rel_start, rel_end, chunk_text in (sliding_chunks(body, size, overlap) if body else []):
        if len(chunk_text) < min_chars:
            continue
        section = [name for offset, name in labels if offset <= rel_start][-1]
        rows.append({
            "chunk_id": f"{source_id}::c{idx:05d}", "source_id": source_id, "section": section,
            "chunk_index_global": idx, "text": chunk_text, "char_start": rel_start, "char_end": rel_end,
            "num_chars": len(chunk_text), **{k: meta.get(k, "") for k in META_FIELDS},
        })
        idx += 1
    return rows


def build_chunks(corpus_cfg: Dict[str, Any], chunking_cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
    size, overlap, min_chars = chunking_cfg["size_chars"], chunking_cfg["overlap_chars"], chunking_cfg["min_chars"]
    processed = Path(corpus_cfg["processed_dir"])
    chunks: List[Dict[str, Any]] = []
    for row in read_manifest(Path(corpus_cfg["manifest"])):
        sid = row["source_id"]
        text = (processed / f"{sid}.txt").read_text(encoding="utf-8", errors="replace").strip()
        if len(text) < min_chars:
            continue
        meta = {k: row.get(k, "") for k in META_FIELDS}
        if chunking_cfg["strategy"] == "section":
            rows, _ = chunk_document(sid, text, meta, size, overlap, min_chars, start_index=len(chunks))
            rows = [{k: v for k, v in r.items() if k not in ("created_at", "approx_tokens", "chunk_size_chars", "overlap_chars")} for r in rows]
        else:
            rows = fixed_windows(sid, text, meta, size, overlap, min_chars, start_index=len(chunks))
        chunks.extend(rows)
    return chunks


def index_key(fingerprint: Dict[str, Any], chunking_cfg: Dict[str, Any], embedding_cfg: Dict[str, Any]) -> str:
    embedding = {k: v for k, v in embedding_cfg.items() if k != "batch_size"}
    payload = json.dumps({"corpus": fingerprint, "chunking": chunking_cfg, "embedding": embedding}, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def load_or_build_index(cfg: Dict[str, Any], get_embedder: Callable[[], Embedder], cache_dir: Path = CACHE_DIR, log: Callable[[str], None] = print) -> IndexBundle:
    fingerprint = corpus_fingerprint(cfg["corpus"])
    key = index_key(fingerprint, cfg["chunking"], cfg["embedding"])
    target = Path(cache_dir) / key
    if (target / "info.json").exists():
        info = json.loads((target / "info.json").read_text(encoding="utf-8"))
        chunks = [json.loads(line) for line in (target / "chunks.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        embeddings = np.load(target / "embeddings.npy")
        log(f"index {key}: loaded {len(chunks)} chunks from cache")
    else:
        chunks = build_chunks(cfg["corpus"], cfg["chunking"])
        log(f"index {key}: embedding {len(chunks)} chunks with {cfg['embedding']['model']}@{cfg['embedding']['revision'][:8]}")
        prefix = cfg["embedding"]["passage_prefix"]
        embeddings = get_embedder().encode([prefix + c["text"] for c in chunks]).astype(np.float32)
        info = {
            "key": key, "created_at": datetime.now(timezone.utc).isoformat(), "corpus": fingerprint,
            "chunking": cfg["chunking"], "embedding": cfg["embedding"], "num_chunks": len(chunks), "dimension": int(embeddings.shape[1]),
        }
        tmp = Path(cache_dir) / f".{key}.tmp"
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        (tmp / "chunks.jsonl").write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in chunks), encoding="utf-8")
        np.save(tmp / "embeddings.npy", embeddings)
        (tmp / "info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
        tmp.replace(target)
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    return IndexBundle(key=key, chunks=chunks, embeddings=embeddings, index=index, info=info)
