"""
pipeline.py
-----------
End-to-end RAG orchestrator using only free/open-source tools:
  HuggingFace sentence-transformers  (embeddings)
  FAISS                              (vector store)
  BM25                               (sparse retrieval)
  Ollama / llama3                    (answer generation)

Public API
----------
pipeline = RAGPipeline()
pipeline.ingest(["paper1.pdf", "paper2.pdf"])
result   = pipeline.query("What is the main finding?")
print(result["answer"])
"""

import logging
import os
import time
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional

from src.ingestion import DocumentIngester
from src.chunking import SectionAwareChunker
from src.embeddings import Embedder
from src.retriever import VectorStore, BM25Retriever, HybridRetriever
from src.generator import OllamaGenerator, build_prompt
from src.memory import ChatMemory

logger = logging.getLogger(__name__)


# ── Basic evaluation ─────────────────────────────────────────────────────── #

def _metrics(
    answer: str,
    chunks: List[Dict[str, Any]],
    latency: float,
) -> Dict[str, Any]:
    return {
        "retrieval_count": len(chunks),
        "answer_words": len(answer.split()),
        "latency_sec": round(latency, 3),
        "has_citations": "[Doc:" in answer,
    }


# ── Pipeline ─────────────────────────────────────────────────────────────── #

class RAGPipeline:

    def __init__(
        self,
        data_dir: str = "data",
        vector_dir: str = "vectordb",
        embed_cache: str = "embeddings",
        top_k: int = int(os.getenv("DEFAULT_TOP_K", "5")),
        chunk_size: int = int(os.getenv("CHUNK_SIZE", "400")),
        chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "80")),
    ):
        self.top_k = top_k

        self.ingester = DocumentIngester(data_dir=data_dir)
        self.chunker = SectionAwareChunker(chunk_size=chunk_size, overlap=chunk_overlap)
        self.embedder = Embedder(cache_dir=embed_cache)
        self.vs = VectorStore(index_dir=vector_dir)
        self.bm25 = BM25Retriever()
        self.memory = ChatMemory(max_turns=10)
        self._gen: Optional[OllamaGenerator] = None  # lazy init

        # Restore persisted index if available
        if self.vs.load():
            self.bm25.build(self.vs.chunks)

        self.retriever = HybridRetriever(self.vs, self.bm25)
        logger.info("RAGPipeline initialised.")

    # ── Ingestion ─────────────────────────────────────────────────── #

    def ingest(self, file_paths: List[str]) -> Dict[str, Any]:
        """
        PDF → chunk → embed → index.
        Incrementally adds to any existing index.
        Returns a summary dict.
        """
        t0 = time.time()

        pages = self.ingester.load_multiple_pdfs(file_paths)
        if not pages:
            return {"status": "error", "message": "No text extracted from provided PDFs."}

        chunks = self.chunker.chunk_pages(pages)
        embeddings = self.embedder.embed_chunks(chunks)

        self.vs.add(chunks, embeddings)
        self.vs.save()

        # Rebuild BM25 over full corpus
        self.bm25.build(self.vs.chunks)
        self.retriever = HybridRetriever(self.vs, self.bm25)

        elapsed = round(time.time() - t0, 2)
        result = {
            "status": "ok",
            "pages": len(pages),
            "chunks": len(chunks),
            "total_indexed": self.vs.index.ntotal,
            "elapsed_sec": elapsed,
        }
        logger.info(f"Ingestion done: {result}")
        return result

    # ── Query (blocking) ──────────────────────────────────────────── #

    def query(
        self,
        question: str,
        summary_mode: Optional[str] = None,
        top_k: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Full RAG pipeline for one question.

        Returns
        -------
        {
            "answer":  str,
            "sources": list[dict],   # unique doc + page pairs
            "chunks":  list[dict],   # raw retrieved chunks
            "metrics": dict,
        }
        """
        t0 = time.time()

        if self.vs.index is None or self.vs.index.ntotal == 0:
            return {
                "answer": "No documents indexed yet. Please upload PDFs first.",
                "sources": [],
                "chunks": [],
                "metrics": {},
            }

        k = top_k or self.top_k
        q_vec = self.embedder.embed_query(question)
        retrieved = self.retriever.search(question, q_vec, top_k=k)

        messages = build_prompt(
            query=question,
            chunks=retrieved,
            summary_mode=summary_mode,
            history=self.memory.get(),
        )

        gen = self._get_generator()
        answer = gen.generate(messages)

        self.memory.add_user(question)
        self.memory.add_assistant(answer)

        sources = self._dedupe_sources(retrieved)
        metrics = _metrics(answer, retrieved, time.time() - t0)

        return {
            "answer": answer,
            "sources": sources,
            "chunks": retrieved,
            "metrics": metrics,
        }

    # ── Streaming query ───────────────────────────────────────────── #

    def query_stream(
        self,
        question: str,
        summary_mode: Optional[str] = None,
        top_k: Optional[int] = None,
    ) -> Generator[str, None, None]:
        """
        Yields text deltas from Ollama for use with st.write_stream.
        Call `finalize_stream` afterwards to update memory.
        """
        if self.vs.index is None or self.vs.index.ntotal == 0:
            yield "No documents indexed yet. Please upload PDFs first."
            return

        k = top_k or self.top_k
        q_vec = self.embedder.embed_query(question)
        self._last_retrieved = self.retriever.search(question, q_vec, top_k=k)

        messages = build_prompt(
            query=question,
            chunks=self._last_retrieved,
            summary_mode=summary_mode,
            history=self.memory.get(),
        )

        gen = self._get_generator()
        full_answer_parts: List[str] = []

        for delta in gen.generate_stream(messages):
            full_answer_parts.append(delta)
            yield delta

        full_answer = "".join(full_answer_parts)
        self.memory.add_user(question)
        self.memory.add_assistant(full_answer)
        self._last_answer = full_answer

    def get_last_result_meta(self) -> Dict[str, Any]:
        """Call after query_stream to get sources + metrics."""
        answer = getattr(self, "_last_answer", "")
        chunks = getattr(self, "_last_retrieved", [])
        return {
            "sources": self._dedupe_sources(chunks),
            "metrics": _metrics(answer, chunks, 0.0),
        }

    # ── Utilities ─────────────────────────────────────────────────── #

    def clear_memory(self) -> None:
        self.memory.clear()

    def clear_index(self) -> None:
        self.vs.clear()
        self.bm25 = BM25Retriever()
        self.retriever = HybridRetriever(self.vs, self.bm25)
        logger.info("Index cleared.")

    @property
    def indexed_documents(self) -> List[str]:
        return sorted(set(c["doc_name"] for c in self.vs.chunks)) if self.vs.chunks else []

    # ── Private ───────────────────────────────────────────────────── #

    def _get_generator(self) -> OllamaGenerator:
        if self._gen is None:
            self._gen = OllamaGenerator()
        return self._gen

    @staticmethod
    def _dedupe_sources(chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        seen: set = set()
        out: List[Dict[str, Any]] = []
        for c in chunks:
            key = (c["doc_name"], c["page_number"])
            if key not in seen:
                seen.add(key)
                out.append(
                    {
                        "doc_name": c["doc_name"],
                        "page_number": c["page_number"],
                        "section": c.get("section"),
                    }
                )
        return out
