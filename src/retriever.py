"""
retriever.py
------------
Three retrieval classes:

VectorStore
    FAISS flat-IP index (cosine similarity on L2-normalised vectors).
    Persists to disk so it survives restarts.

BM25Retriever
    rank_bm25 keyword index. Graceful no-op if library not installed.

HybridRetriever
    Fuses VectorStore + BM25 results via Reciprocal Rank Fusion (RRF).
"""

import logging
import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import faiss
import numpy as np

logger = logging.getLogger(__name__)


# ── Helpers ─────────────────────────────────────────────────────────────── #

def _l2_normalise(mat: np.ndarray) -> np.ndarray:
    """Normalise rows so inner-product equals cosine similarity."""
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1e-9, norms)
    return mat / norms


def _rrf(ranked_lists: List[List[str]], k: int = 60) -> List[Tuple[str, float]]:
    """
    Reciprocal Rank Fusion.
    Input : list of lists of chunk_ids ordered best-first.
    Output: sorted (chunk_id, score) descending.
    """
    scores: Dict[str, float] = {}
    for ranked in ranked_lists:
        for rank, cid in enumerate(ranked):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank + 1)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


# ── VectorStore ──────────────────────────────────────────────────────────── #

class VectorStore:
    """
    FAISS-backed dense vector store with optional persistence.

    store = VectorStore("vectordb")
    store.build(chunks, embeddings)
    results = store.search(query_vec, top_k=5)
    store.save()   # persists to disk
    store.load()   # restores from disk
    """

    def __init__(self, index_dir: str = "vectordb"):
        self.index_dir = Path(index_dir)
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.index: Optional[faiss.Index] = None
        self.chunks: List[Dict[str, Any]] = []

    # ── Build / extend ─────────────────────────────────────────────── #

    def build(self, chunks: List[Dict[str, Any]], embeddings: List[np.ndarray]) -> None:
        """Build a fresh index from chunks + their embedding vectors."""
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have the same length.")
        dim = embeddings[0].shape[0]
        mat = _l2_normalise(np.vstack(embeddings).astype(np.float32))
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(mat)
        self.chunks = list(chunks)
        logger.info(f"FAISS index built: {self.index.ntotal} vectors, dim={dim}")

    def add(self, chunks: List[Dict[str, Any]], embeddings: List[np.ndarray]) -> None:
        """Incrementally add vectors to an existing index."""
        if self.index is None:
            return self.build(chunks, embeddings)
        mat = _l2_normalise(np.vstack(embeddings).astype(np.float32))
        self.index.add(mat)
        self.chunks.extend(chunks)
        logger.info(f"Added {len(chunks)} chunks. Total: {self.index.ntotal}")

    # ── Search ─────────────────────────────────────────────────────── #

    def search(self, query_vec: np.ndarray, top_k: int = 5) -> List[Dict[str, Any]]:
        """Return top-k chunks by cosine similarity."""
        if self.index is None or self.index.ntotal == 0:
            logger.warning("VectorStore is empty.")
            return []
        q = _l2_normalise(query_vec.astype(np.float32).reshape(1, -1))
        k = min(top_k, self.index.ntotal)
        scores, indices = self.index.search(q, k)
        results: List[Dict[str, Any]] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            chunk = dict(self.chunks[idx])
            chunk["score"] = float(score)
            results.append(chunk)
        return results

    # ── Persistence ────────────────────────────────────────────────── #

    def save(self) -> None:
        faiss.write_index(self.index, str(self.index_dir / "faiss.index"))
        with open(self.index_dir / "chunks.pkl", "wb") as f:
            pickle.dump(self.chunks, f)
        logger.info("VectorStore saved to disk.")

    def load(self) -> bool:
        idx_p = self.index_dir / "faiss.index"
        chk_p = self.index_dir / "chunks.pkl"
        if not idx_p.exists() or not chk_p.exists():
            return False
        self.index = faiss.read_index(str(idx_p))
        with open(chk_p, "rb") as f:
            self.chunks = pickle.load(f)
        logger.info(f"VectorStore loaded: {self.index.ntotal} vectors")
        return True

    def clear(self) -> None:
        self.index = None
        self.chunks = []
        for fname in ("faiss.index", "chunks.pkl"):
            p = self.index_dir / fname
            if p.exists():
                p.unlink()
        logger.info("VectorStore cleared.")


# ── BM25Retriever ────────────────────────────────────────────────────────── #

class BM25Retriever:
    """Sparse keyword search using BM25Okapi. No-op if rank_bm25 missing."""

    def __init__(self):
        self._bm25 = None
        self._chunks: List[Dict[str, Any]] = []

    def build(self, chunks: List[Dict[str, Any]]) -> None:
        try:
            from rank_bm25 import BM25Okapi
        except ImportError:
            logger.warning("rank_bm25 not installed — BM25 disabled. Install with: pip install rank_bm25")
            return
        self._chunks = chunks
        tokenised = [c["text"].lower().split() for c in chunks]
        self._bm25 = BM25Okapi(tokenised)
        logger.info(f"BM25 index built over {len(chunks)} chunks.")

    def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        if self._bm25 is None:
            return []
        tokens = query.lower().split()
        scores = self._bm25.get_scores(tokens)
        top_idx = np.argsort(scores)[::-1][:top_k]
        results: List[Dict[str, Any]] = []
        for idx in top_idx:
            if scores[idx] <= 0:
                continue
            chunk = dict(self._chunks[idx])
            chunk["bm25_score"] = float(scores[idx])
            results.append(chunk)
        return results


# ── HybridRetriever ──────────────────────────────────────────────────────── #

class HybridRetriever:
    """
    Combines dense (FAISS) and sparse (BM25) results with RRF.
    Falls back to pure dense when BM25 is unavailable.
    """

    def __init__(self, vector_store: VectorStore, bm25: BM25Retriever):
        self.vs = vector_store
        self.bm25 = bm25

    def search(
        self,
        query: str,
        query_vec: np.ndarray,
        top_k: int = 5,
    ) -> List[Dict[str, Any]]:
        over_k = max(top_k * 3, 20)

        dense = self.vs.search(query_vec, top_k=over_k)
        sparse = self.bm25.search(query, top_k=over_k)

        # Collect all unique chunks by chunk_id
        pool: Dict[str, Dict[str, Any]] = {}
        dense_ids: List[str] = []
        for c in dense:
            cid = c["chunk_id"]
            pool[cid] = c
            dense_ids.append(cid)

        sparse_ids: List[str] = []
        for c in sparse:
            cid = c["chunk_id"]
            pool[cid] = c
            sparse_ids.append(cid)

        if not sparse_ids:
            # BM25 unavailable — return dense only
            return dense[:top_k]

        fused = _rrf([dense_ids, sparse_ids])
        results: List[Dict[str, Any]] = []
        for cid, rrf_score in fused[:top_k]:
            chunk = dict(pool[cid])
            chunk["rrf_score"] = rrf_score
            results.append(chunk)
        return results
