"""
generator.py
------------
Sends prompts to a locally-running Ollama server and streams back answers.
Zero external API calls — 100 % free and offline-capable.

Ollama setup:
    brew install ollama          # macOS
    # or: https://ollama.com/download
    ollama serve                 # starts server on http://localhost:11434
    ollama pull llama3           # download the model once

Environment variables:
    OLLAMA_HOST   – default: http://localhost:11434
    OLLAMA_MODEL  – default: llama3
    LLM_TEMPERATURE – default: 0.1
"""

import logging
import os
from typing import Any, Dict, Generator, List, Optional

logger = logging.getLogger(__name__)

OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3")
TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.1"))
MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "1500"))

# ── System prompt ────────────────────────────────────────────────────────── #
SYSTEM_PROMPT = """\
You are a professional research assistant specialising in academic literature.

Rules (follow strictly):
1. Answer ONLY from the provided context excerpts — never invent facts.
2. If the context does not contain the answer, respond exactly:
   "The answer was not found in the uploaded documents."
3. Cite every factual claim with [Doc: <document_name>, Page: <page_number>].
4. When comparing papers, use clear headings (e.g., **Paper A vs Paper B**).
5. Be concise and academically precise.
"""


# ── Prompt builder ───────────────────────────────────────────────────────── #

def build_prompt(
    query: str,
    chunks: List[Dict[str, Any]],
    summary_mode: Optional[str] = None,
    history: Optional[List[Dict[str, str]]] = None,
) -> List[Dict[str, str]]:
    """
    Construct the Ollama chat messages list.

    Parameters
    ----------
    query        : user question
    chunks       : retrieved context chunks
    summary_mode : None | "short" | "detailed" | "bullet"
    history      : prior turns for conversational memory
    """
    # Build context block
    parts: List[str] = []
    for i, c in enumerate(chunks, 1):
        doc = c.get("doc_name", "Unknown")
        page = c.get("page_number", "?")
        sec = f" | Section: {c['section']}" if c.get("section") else ""
        parts.append(
            f"--- Excerpt {i} [Doc: {doc}, Page: {page}{sec}] ---\n{c['text']}"
        )
    context = "\n\n".join(parts) if parts else "No context available."

    # Summary-mode instruction
    mode_note = {
        "short": "\n\nWrite a SHORT summary (2-3 sentences only).",
        "detailed": "\n\nWrite a DETAILED summary covering all key points.",
        "bullet": "\n\nWrite a BULLET-POINT summary.",
    }.get(summary_mode or "", "")

    user_content = (
        f"Context:\n{context}\n\n"
        f"Question: {query}{mode_note}\n\n"
        "Remember to cite every claim as [Doc: <name>, Page: <number>]."
    )

    messages: List[Dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    if history:
        messages.extend(history)
    messages.append({"role": "user", "content": user_content})
    return messages


# ── Ollama generator ─────────────────────────────────────────────────────── #

class OllamaGenerator:
    """
    Wraps the `ollama` Python package to call a locally running model.

    Streaming is supported — `generate_stream` yields text deltas so
    Streamlit can use `st.write_stream`.
    """

    def __init__(
        self,
        host: str = OLLAMA_HOST,
        model: str = OLLAMA_MODEL,
    ):
        try:
            import ollama as _ollama
        except ImportError as exc:
            raise ImportError(
                "Install the ollama package: pip install ollama"
            ) from exc

        self._ollama = _ollama
        self.host = host
        self.model = model
        self._client = _ollama.Client(host=host)
        logger.info(f"OllamaGenerator ready (host={host}, model={model})")

    # ── Non-streaming ────────────────────────────────────────────── #

    def generate(self, messages: List[Dict[str, str]]) -> str:
        """Blocking call — returns the full answer as a string."""
        self._check_server()
        response = self._client.chat(
            model=self.model,
            messages=messages,
            options={
                "temperature": TEMPERATURE,
                "num_predict": MAX_TOKENS,
            },
        )
        return response["message"]["content"].strip()

    # ── Streaming ────────────────────────────────────────────────── #

    def generate_stream(
        self, messages: List[Dict[str, str]]
    ) -> Generator[str, None, None]:
        """
        Streaming generator — yields text deltas.
        Use with Streamlit's `st.write_stream(generator)`.
        """
        self._check_server()
        stream = self._client.chat(
            model=self.model,
            messages=messages,
            stream=True,
            options={
                "temperature": TEMPERATURE,
                "num_predict": MAX_TOKENS,
            },
        )
        for chunk in stream:
            delta = chunk.get("message", {}).get("content", "")
            if delta:
                yield delta

    # ── Health check ─────────────────────────────────────────────── #

    def _check_server(self) -> None:
        """Raise a descriptive error if Ollama is not reachable."""
        import urllib.request, urllib.error
        try:
            urllib.request.urlopen(f"{self.host}/api/tags", timeout=3)
        except Exception:
            raise ConnectionError(
                f"Cannot reach Ollama at {self.host}.\n"
                "Please run:  ollama serve\n"
                f"Then ensure model '{self.model}' is available:  ollama pull {self.model}"
            )

    def list_models(self) -> List[str]:
        """Return names of locally available Ollama models."""
        try:
            resp = self._client.list()
            return [m["name"] for m in resp.get("models", [])]
        except Exception:
            return []
