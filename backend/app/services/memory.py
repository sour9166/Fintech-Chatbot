"""Session-based in-memory conversation memory and follow-up query resolution."""

from __future__ import annotations

import re
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Dict, List, Optional

from app.schemas.chat_schema import SourceReference

FOLLOW_UP_PREFIXES = (
    "what about",
    "how about",
    "and for",
    "what if",
    "and what",
    "does it",
    "is it",
    "can it",
    "can i",
    "what are its",
    "what is its",
    "its ",
    "their ",
    "those ",
    "that ",
    "same for",
    "also ",
    "how long does it",
    "when does it",
)


@dataclass
class TurnRecord:
    """Single message stored in a conversation session."""

    role: str  # "user" or "assistant"
    content: str
    grounded: Optional[bool] = None
    sources: List[SourceReference] = field(default_factory=list)
    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


class ConversationMemory:
    """Thread-safe in-memory conversation store keyed by conversation_id.

    Note: History is strictly used to disambiguate follow-up questions during query
    rewriting. It is NEVER used as an alternative source of financial facts.
    """

    def __init__(self, max_turns: int = 6) -> None:
        self.max_turns = max_turns
        self._sessions: Dict[str, List[TurnRecord]] = {}
        self._lock = threading.Lock()

    def get_history(self, conversation_id: str) -> List[TurnRecord]:
        with self._lock:
            return list(self._sessions.get(conversation_id, []))

    def add_user_message(self, conversation_id: str, question: str) -> None:
        with self._lock:
            history = self._sessions.setdefault(conversation_id, [])
            history.append(TurnRecord(role="user", content=question))
            self._trim(history)

    def add_assistant_message(
        self,
        conversation_id: str,
        answer: str,
        grounded: bool,
        sources: List[SourceReference],
    ) -> None:
        with self._lock:
            history = self._sessions.setdefault(conversation_id, [])
            history.append(
                TurnRecord(
                    role="assistant",
                    content=answer,
                    grounded=grounded,
                    sources=list(sources),
                )
            )
            self._trim(history)

    def clear(self, conversation_id: str) -> bool:
        with self._lock:
            return self._sessions.pop(conversation_id, None) is not None

    def _trim(self, history: List[TurnRecord]) -> None:
        max_messages = self.max_turns * 2
        if len(history) > max_messages:
            del history[:-max_messages]

    def get_last_user_question(self, conversation_id: str) -> Optional[str]:
        history = self.get_history(conversation_id)
        for record in reversed(history):
            if record.role == "user":
                return record.content
        return None


def looks_like_follow_up(question: str) -> bool:
    """Detect short or elliptical follow-up questions that likely reference prior context."""
    cleaned = re.sub(r"\s+", " ", question.strip().lower())
    word_count = len(cleaned.split())
    if any(cleaned.startswith(prefix) for prefix in FOLLOW_UP_PREFIXES):
        return True
    if word_count <= 4 and re.search(r"\b(it|its|that|this|those|them|there|senior|same)\b", cleaned):
        return True
    return False


def heuristic_rewrite_follow_up(question: str, previous_user_question: Optional[str]) -> str:
    """Lightweight deterministic fallback when an LLM rewriter is unavailable."""
    if not previous_user_question or not looks_like_follow_up(question):
        return question
    cleaned_prev = previous_user_question.rstrip("?").strip()
    return f"{cleaned_prev} — {question.strip()}"
