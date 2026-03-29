"""
ingestion.py
------------
PDF loading and raw text extraction.
Uses PyMuPDF (fitz) for fast, accurate page-level extraction.

Each page becomes a dict:
    {
        "doc_name":    str,   # stem of the PDF filename
        "page_number": int,   # 1-indexed
        "text":        str,   # raw extracted text
        "doc_hash":    str,   # MD5 for deduplication / caching
        "file_path":   str,
    }
"""

import hashlib
import logging
from pathlib import Path
from typing import Any, Dict, List

import fitz  # PyMuPDF

logger = logging.getLogger(__name__)


class DocumentIngester:
    """Loads one or many PDFs and returns per-page dicts."""

    def __init__(self, data_dir: str = "data"):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(exist_ok=True)

    # ------------------------------------------------------------------ #
    # Public API                                                           #
    # ------------------------------------------------------------------ #

    def load_pdf(self, file_path: str) -> List[Dict[str, Any]]:
        """
        Extract text from every page of a PDF.
        Skips pages that are nearly blank (< 30 non-whitespace chars).
        """
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"PDF not found: {path}")
        if path.suffix.lower() != ".pdf":
            raise ValueError(f"Expected .pdf, got '{path.suffix}'")

        doc_name = path.stem
        doc_hash = self._md5(path)
        logger.info(f"Ingesting '{doc_name}' (hash={doc_hash[:8]})")

        try:
            pdf = fitz.open(str(path))
        except Exception as exc:
            raise RuntimeError(f"Cannot open '{path}': {exc}") from exc

        pages: List[Dict[str, Any]] = []
        for i in range(len(pdf)):
            text = pdf[i].get_text("text").strip()
            if len(text) < 30:
                logger.debug(f"  Skipping sparse page {i + 1}")
                continue
            pages.append(
                {
                    "doc_name": doc_name,
                    "page_number": i + 1,
                    "text": text,
                    "doc_hash": doc_hash,
                    "file_path": str(path),
                }
            )
        pdf.close()
        logger.info(f"  → {len(pages)} pages extracted from '{doc_name}'")
        return pages

    def load_multiple_pdfs(self, file_paths: List[str]) -> List[Dict[str, Any]]:
        """Load several PDFs; skips files that fail with a logged warning."""
        all_pages: List[Dict[str, Any]] = []
        for fp in file_paths:
            try:
                all_pages.extend(self.load_pdf(fp))
            except Exception as exc:
                logger.warning(f"Skipping '{fp}': {exc}")
        logger.info(f"Total pages across all PDFs: {len(all_pages)}")
        return all_pages

    def save_uploaded_pdf(self, file_bytes: bytes, filename: str) -> str:
        """Persist an in-memory upload (e.g. from Streamlit) to disk."""
        dest = self.data_dir / Path(filename).name
        dest.write_bytes(file_bytes)
        logger.info(f"Saved upload → {dest}")
        return str(dest)

    # ------------------------------------------------------------------ #
    # Helpers                                                              #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _md5(path: Path) -> str:
        h = hashlib.md5()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                h.update(chunk)
        return h.hexdigest()
