"""
chunking.py
-----------
Splits page text into overlapping chunks suitable for embedding.

SectionAwareChunker (default)
  1. Scans each page for academic section headings.
  2. Groups lines under their nearest heading.
  3. Applies a sliding word-window to oversized sections.

FixedSizeChunker
  Simple sliding-window fallback (no heading detection).

Each chunk dict:
    {
        "chunk_id":    str,
        "doc_name":    str,
        "page_number": int,
        "section":     str | None,
        "text":        str,
        "doc_hash":    str,
    }
"""

import re
import logging
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

# ── Common academic section headings ────────────────────────────────────── #
_SECTION_PATTERNS = [
    r"^abstract$",
    r"^(1\.?\s*)?introduction$",
    r"^([\d]+\.?\s*)?related\s+work(s)?$",
    r"^([\d]+\.?\s*)?background$",
    r"^([\d]+\.?\s*)?method(ology|s)?$",
    r"^([\d]+\.?\s*)?experiment(s|al\s+(setup|results))?$",
    r"^([\d]+\.?\s*)?result(s)?$",
    r"^([\d]+\.?\s*)?discussion$",
    r"^([\d]+\.?\s*)?conclusion(s)?$",
    r"^([\d]+\.?\s*)?references$",
    r"^([\d]+\.?\s*)?appendix$",
    r"^([\d]+\.?\s*)?acknowledgment(s)?$",
]
_SECTION_RE = re.compile(
    "|".join(f"(?:{p})" for p in _SECTION_PATTERNS),
    re.IGNORECASE,
)


def _is_heading(line: str) -> bool:
    stripped = line.strip()
    return bool(stripped) and len(stripped) <= 80 and bool(_SECTION_RE.fullmatch(stripped))


def _word_chunks(text: str, size: int, overlap: int) -> List[str]:
    """Sliding word-level window split."""
    words = text.split()
    if not words:
        return []
    out: List[str] = []
    start = 0
    while start < len(words):
        end = min(start + size, len(words))
        out.append(" ".join(words[start:end]))
        if end == len(words):
            break
        start += size - overlap
    return out


# ──────────────────────────────────────────────────────────────────────────── #
# Section-aware chunker                                                         #
# ──────────────────────────────────────────────────────────────────────────── #

class SectionAwareChunker:
    """
    Detects academic section headings and keeps each section's text together
    before applying a sliding window for oversized sections.
    """

    def __init__(self, chunk_size: int = 400, overlap: int = 80):
        self.chunk_size = chunk_size
        self.overlap = overlap

    def chunk_pages(self, pages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Convert a list of page dicts into chunk dicts."""
        all_chunks: List[Dict[str, Any]] = []
        counter = 0
        for page in pages:
            for c in self._chunk_page(page):
                c["chunk_id"] = f"{page['doc_name']}_p{page['page_number']}_c{counter}"
                counter += 1
                all_chunks.append(c)
        logger.info(f"SectionAwareChunker produced {len(all_chunks)} chunks.")
        return all_chunks

    def _chunk_page(self, page: Dict[str, Any]) -> List[Dict[str, Any]]:
        lines = page["text"].splitlines()
        sections: List[Dict[str, Any]] = []
        cur_section: Optional[str] = None
        buf: List[str] = []

        for line in lines:
            if _is_heading(line):
                if buf:
                    sections.append({"section": cur_section, "text": "\n".join(buf).strip()})
                cur_section = line.strip()
                buf = []
            else:
                buf.append(line)
        if buf:
            sections.append({"section": cur_section, "text": "\n".join(buf).strip()})

        if not sections:
            sections = [{"section": None, "text": page["text"].strip()}]

        result: List[Dict[str, Any]] = []
        for sec in sections:
            if not sec["text"]:
                continue
            for sub in _word_chunks(sec["text"], self.chunk_size, self.overlap):
                result.append(
                    {
                        "doc_name": page["doc_name"],
                        "page_number": page["page_number"],
                        "section": sec["section"],
                        "text": sub,
                        "doc_hash": page.get("doc_hash", ""),
                    }
                )
        return result


# ──────────────────────────────────────────────────────────────────────────── #
# Fixed-size chunker (fallback)                                                 #
# ──────────────────────────────────────────────────────────────────────────── #

class FixedSizeChunker:
    """Plain sliding-window; no section detection."""

    def __init__(self, chunk_size: int = 400, overlap: int = 80):
        self.chunk_size = chunk_size
        self.overlap = overlap

    def chunk_pages(self, pages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        chunks: List[Dict[str, Any]] = []
        for page in pages:
            for ci, sub in enumerate(
                _word_chunks(page["text"], self.chunk_size, self.overlap)
            ):
                chunks.append(
                    {
                        "chunk_id": f"{page['doc_name']}_p{page['page_number']}_c{ci}",
                        "doc_name": page["doc_name"],
                        "page_number": page["page_number"],
                        "section": None,
                        "text": sub,
                        "doc_hash": page.get("doc_hash", ""),
                    }
                )
        logger.info(f"FixedSizeChunker produced {len(chunks)} chunks.")
        return chunks
