"""
memory.py
---------
Rolling window chat memory for multi-turn conversations.

Keeps the last `max_turns` question-answer pairs so the LLM can
handle follow-up questions with full context.
"""

import logging
from typing import Dict, List

logger = logging.getLogger(__name__)


class ChatMemory:
    """
    Stores conversation as a list of {role, content} dicts.
    Auto-trims to the last `max_turns` exchanges (1 exchange = user + assistant).
    """

    def __init__(self, max_turns: int = 10):
        self.max_turns = max_turns
        self._history: List[Dict[str, str]] = []

    # ── Write ──────────────────────────────────────────────────────── #

    def add_user(self, text: str) -> None:
        self._history.append({"role": "user", "content": text})
        self._trim()

    def add_assistant(self, text: str) -> None:
        self._history.append({"role": "assistant", "content": text})
        self._trim()

    # ── Read ───────────────────────────────────────────────────────── #

    def get(self) -> List[Dict[str, str]]:
        """Return a shallow copy safe for downstream mutation."""
        return list(self._history)

    def summary(self) -> str:
        """Human-readable transcript for the Streamlit sidebar."""
        if not self._history:
            return "No conversation yet."
        lines = []
        for i, m in enumerate(self._history):
            label = "You" if m["role"] == "user" else "Bot"
            snippet = m["content"][:100].replace("\n", " ")
            lines.append(f"[{i + 1}] {label}: {snippet}…")
        return "\n".join(lines)

    # ── Housekeeping ──────────────────────────────────────────────── #

    def clear(self) -> None:
        self._history.clear()
        logger.info("Chat memory cleared.")

    def __len__(self) -> int:
        return len(self._history)

    def _trim(self) -> None:
        limit = self.max_turns * 2  # user + assistant per turn
        if len(self._history) > limit:
            self._history = self._history[-limit:]
