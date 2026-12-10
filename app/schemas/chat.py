"""The API's view of chats and messages. (The database's view is app/models/.)"""

from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

# Whitespace is stripped first, so "   " fails min_length -> 422.
Title = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=255)]
# 2,000 characters: a real question is a sentence or a paragraph. The cap keeps one
# request from filling the prompt (and our token quota) with pasted text.
Question = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]


class ChatCreate(BaseModel):
    """Body of POST /chats. No title -> "New chat", renamed after the first question."""

    title: Title | None = None


class ChatOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    title: str
    created_at: datetime
    updated_at: datetime


class ChatPage(BaseModel):
    items: list[ChatOut]
    total: int
    limit: int
    offset: int


class MessageCreate(BaseModel):
    """Body of POST /chats/{id}/messages."""

    question: Question


class SourceOut(BaseModel):
    """One chunk an answer used. `rank` is the number the answer cites: [rank]."""

    rank: int
    chunk_id: int
    document_id: int
    filename: str
    chunk_index: int
    excerpt: str  # the chunk's text, so the client can show it without another request


class MessageOut(BaseModel):
    id: int
    role: Literal["user", "assistant"]
    content: str
    created_at: datetime
    sources: list[SourceOut] = Field(default_factory=list)  # empty for the user's messages


class ExchangeOut(BaseModel):
    """What POST /chats/{id}/messages creates: the question and its answer (two rows)."""

    question: MessageOut
    answer: MessageOut
