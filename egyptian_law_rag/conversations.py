"""Conversations: what was said in each chat, kept on disk so that it can be reopened.

A conversation is one JSON file. The reply of the assistant keeps the articles
it relied on, so an old conversation can be shown again without searching.
"""

from __future__ import annotations

import os
import re
import secrets
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from egyptian_law_rag.config import CONVERSATIONS_DIR
from egyptian_law_rag.retrieval import SearchResult

# The title of a conversation is the start of its first message.
TITLE_LENGTH = 48

_ID = re.compile(r"^[0-9a-f]{8}$")


def now() -> str:
    """The moment now, written in a form every language can read back."""
    return datetime.now(UTC).isoformat(timespec="seconds")


class Source(BaseModel):
    """An article a reply relied on, kept with it."""

    id: str
    citation_ar: str
    citation_en: str
    chapter: str
    text: str
    url: str
    law_status: str
    rank: int
    score: float

    @classmethod
    def of(cls, result: SearchResult) -> Source:
        chunk = result.chunk
        return cls(
            id=chunk.id,
            citation_ar=chunk.citation_ar,
            citation_en=chunk.citation_en,
            chapter=chunk.chapter,
            text=chunk.text,
            url=chunk.url,
            law_status=chunk.law_status,
            rank=result.rank,
            score=result.score,
        )


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str
    at: str  # when it was written, in UTC

    # Only a reply has these.
    found: bool | None = None
    # The reply asks the user for facts the answer depends on.
    needs_details: bool | None = None
    # The search that was made for this reply, after rewriting the message.
    search_query: str = ""
    sources: list[Source] = Field(default_factory=list)
    model: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0

    @classmethod
    def user(cls, content: str) -> Message:
        return cls(role="user", content=content, at=now())


class ConversationSummary(BaseModel):
    id: str
    title: str
    updated_at: str
    message_count: int


class Conversation(BaseModel):
    id: str
    title: str = ""
    created_at: str = Field(default_factory=now)
    updated_at: str = Field(default_factory=now)
    messages: list[Message] = Field(default_factory=list)

    def add(self, message: Message) -> None:
        self.messages.append(message)
        self.updated_at = message.at
        if message.role == "user" and not self.title:
            self.title = title_of(message.content)

    def summary(self) -> ConversationSummary:
        return ConversationSummary(
            id=self.id,
            title=self.title,
            updated_at=self.updated_at,
            message_count=len(self.messages),
        )


def title_of(text: str) -> str:
    """The first line of a message, shortened."""
    line = " ".join(text.split())
    if len(line) > TITLE_LENGTH:
        return line[: TITLE_LENGTH - 1].rstrip() + "…"
    return line


class ConversationStore:
    """Conversations as files in one folder."""

    def __init__(self, directory: Path = CONVERSATIONS_DIR) -> None:
        self.directory = directory

    def list(self) -> list[ConversationSummary]:
        """Every conversation, the most recently used first."""
        summaries = []
        for path in self.directory.glob("*.json"):
            try:
                conversation = Conversation.model_validate_json(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                # A file that cannot be read, or is not a conversation, is left alone.
                continue
            summaries.append(conversation.summary())
        return sorted(summaries, key=lambda item: item.updated_at, reverse=True)

    def get(self, conversation_id: str) -> Conversation | None:
        """None when there is no conversation with that id."""
        if not _ID.match(conversation_id):
            return None
        try:
            return Conversation.model_validate_json(
                self._path(conversation_id).read_text(encoding="utf-8")
            )
        except FileNotFoundError:
            return None

    def create(self) -> Conversation:
        conversation = Conversation(id=secrets.token_hex(4))
        self.save(conversation)
        return conversation

    def save(self, conversation: Conversation) -> None:
        """Write the conversation, in a way that cannot leave it half written."""
        path = self._path(conversation.id)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        temporary.write_text(conversation.model_dump_json(indent=1), encoding="utf-8")
        os.replace(temporary, path)

    def delete(self, conversation_id: str) -> bool:
        """False when there was nothing to delete."""
        if not _ID.match(conversation_id):
            return False
        try:
            self._path(conversation_id).unlink()
        except FileNotFoundError:
            return False
        return True

    def _path(self, conversation_id: str) -> Path:
        return self.directory / f"{conversation_id}.json"
