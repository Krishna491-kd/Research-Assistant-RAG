"""
embeddings.py
-------------
Generates dense vector embeddings using HuggingFace sentence-transformers.
100 % free — no external API calls.

Model (configurable via env):
    EMBED_MODEL  →  default: sentence-transformers/all-MiniLM-L6-v2
                    alternatives: BAAI/bge-small-en-v1.5  (better quality)
                                  all-mpnet-base-v2        (higher accuracy)

Disk cache:
    Each chunk's embedding is stored as a pickle file keyed by MD5(text).
    Re-running the pipeline skips re-computing unchanged chunks.
"""

import hashlib
import logging
import os
import pickle
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

# ── Defaults (override via environment variables) ────────────────────────── #
DEFAULT_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
BATCH_SIZE = int(os.getenv("EMBED_BATCH_SIZE", "64"))


class Embedder:
    """
    Wraps SentenceTransformer with transparent on-disk caching.

    Usage
    -----
    embedder = Embedder(cache_dir="embeddings")
    vectors  = embedder.embed_chunks(chunks)     # list of np.ndarray
    q_vec    = embedder.embed_query("my query")  # np.ndarray
    """

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        cache_dir: str = "embeddings",
    ):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"Loading embedding model: {model_name}")
        self._model = SentenceTransformer(model_name)
        logger.info("Embedding model ready.")

    # ------------------------------------------------------------------ #
    # Public API                                                           #
    # ------------------------------------------------------------------ #

    def embed_chunks(self, chunks: List[Dict[str, Any]]) -> List[np.ndarray]:
        """
        Embed a list of chunk dicts.
        Cache hits are loaded from disk; misses are computed then saved.
        Returns a list of float32 numpy arrays aligned with `chunks`.
        """
        texts = [c["text"] for c in chunks]
        return self._embed_with_cache(texts)

    def embed_query(self, query: str) -> np.ndarray:
        """Embed a single query string (not cached — queries are transient)."""
        vec = self._model.encode(
            [query],
            show_progress_bar=False,
            convert_to_numpy=True,
            batch_size=1,
        )[0]
        return vec.astype(np.float32)

    # ------------------------------------------------------------------ #
    # Internals                                                            #
    # ------------------------------------------------------------------ #

    def _embed_with_cache(self, texts: List[str]) -> List[np.ndarray]:
        vectors: List[np.ndarray | None] = [None] * len(texts)
        miss_indices: List[int] = []
        miss_texts: List[str] = []

        # ── 1. Check cache ────────────────────────────────────────── #
        for i, text in enumerate(texts):
            cp = self._cache_path(text)
            if cp.exists():
                with open(cp, "rb") as f:
                    vectors[i] = pickle.load(f)
            else:
                miss_indices.append(i)
                miss_texts.append(text)

        # ── 2. Batch-compute cache misses ─────────────────────────── #
        if miss_texts:
            logger.info(f"Computing embeddings for {len(miss_texts)} new chunks …")
            new_vecs = self._model.encode(
                miss_texts,
                show_progress_bar=True,
                convert_to_numpy=True,
                batch_size=BATCH_SIZE,
            )
            for idx, vec in zip(miss_indices, new_vecs):
                v = vec.astype(np.float32)
                vectors[idx] = v
                cp = self._cache_path(texts[idx])
                with open(cp, "wb") as f:
                    pickle.dump(v, f)

        return vectors  # type: ignore[return-value]

    def _cache_path(self, text: str) -> Path:
        key = hashlib.md5(text.encode("utf-8")).hexdigest()
        return self.cache_dir / f"{key}.pkl"
