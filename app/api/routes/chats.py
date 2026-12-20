"""/api/v1/chats: create, list, history, ask. Every route needs a logged-in user.

    POST /chats                    201  a new, empty chat
    GET  /chats                    200  my chats, most recently used first (paginated)
    GET  /chats/{id}/messages      200  the conversation, with each answer's sources
    POST /chats/{id}/messages      201  question in -> answer + sources out (both saved)

Someone else's chat -> 404, exactly like a chat that doesn't exist.

Asking is rate-limited per user (Gate 1): QUESTIONS_PER_MINUTE and QUESTIONS_PER_DAY.
Over either -> 429 + Retry-After, before any database or Gemini work is done for it.

POST /chats/{id}/messages is SYNCHRONOUS, unlike an upload (202 + background task): the
answer IS the response, and it takes seconds, not minutes. A plain `def` endpoint runs in
FastAPI's thread pool, so a thread waiting on Gemini doesn't block other requests.
(Streaming the answer word by word is Layer 6.)
"""

import math
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, status

from app.api.deps import CurrentUser, DbSession
from app.core.config import settings
from app.core.ratelimit import SlidingWindowLimiter
from app.llm import LLMRejected, LLMUnavailable
from app.models.chat import Chat
from app.schemas.chat import ChatCreate, ChatOut, ChatPage, ExchangeOut, MessageCreate, MessageOut
from app.services import chat as chat_service

router = APIRouter(prefix="/chats", tags=["chats"])


def _not_found() -> HTTPException:
    return HTTPException(status.HTTP_404_NOT_FOUND, "Chat not found")


# Import time: ONE limiter for the whole process, shared by every request (and thread).
_questions_per_minute = SlidingWindowLimiter(settings.questions_per_minute, 60)


def _too_many(detail: str, wait_s: float) -> HTTPException:
    return HTTPException(
        status.HTTP_429_TOO_MANY_REQUESTS, detail, headers={"Retry-After": str(max(1, math.ceil(wait_s)))}
    )


def question_quota(user: CurrentUser, db: DbSession) -> None:
    """Gate 1: runs before ask(), once per question (never per Gemini retry).

    429 = "YOU are asking too fast": the client's doing, unlike 503 ("WE are busy").
    The cheap in-memory check goes first, so a flood is turned away without a DB query.
    `user` and `db` are the same objects ask() gets: FastAPI resolves each dependency
    once per request and reuses the result.
    """
    if wait := _questions_per_minute.acquire(user.id):
        raise _too_many(f"Too many questions: at most {settings.questions_per_minute} a minute.", wait)
    if chat_service.questions_today(db, user.id) >= settings.questions_per_day:
        raise _too_many(
            f"Daily limit reached: {settings.questions_per_day} questions a day (resets 00:00 UTC).",
            chat_service.seconds_until_tomorrow_utc(),
        )


@router.post("", response_model=ChatOut, status_code=status.HTTP_201_CREATED)
def create_chat(user: CurrentUser, db: DbSession, body: ChatCreate | None = None) -> Chat:
    """The body is optional: no title -> "New chat", renamed after the first question."""
    return chat_service.create_chat(db, user.id, body.title if body else None)


@router.get("", response_model=ChatPage)
def list_chats(
    user: CurrentUser,
    db: DbSession,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> ChatPage:
    items, total = chat_service.list_chats(db, user.id, limit, offset)
    return ChatPage(items=[ChatOut.model_validate(c) for c in items], total=total, limit=limit, offset=offset)


@router.get("/{chat_id}/messages", response_model=list[MessageOut])
def list_messages(
    chat_id: int,
    user: CurrentUser,
    db: DbSession,
    # The latest `limit` messages, oldest first: what a chat screen shows when it opens.
    limit: Annotated[int, Query(ge=1, le=200)] = 100,
) -> list[MessageOut]:
    if chat_service.get_owned_chat(db, user.id, chat_id) is None:
        raise _not_found()
    return chat_service.list_messages(db, chat_id, limit)


@router.post(
    "/{chat_id}/messages",
    response_model=ExchangeOut,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(question_quota)],  # runs first; raises 429, returns nothing
)
def ask(chat_id: int, body: MessageCreate, user: CurrentUser, db: DbSession) -> ExchangeOut:
    """Ask a question. 201 with the saved question and answer (+ the chunks it cites).

    429 + Retry-After: this user is over their per-minute or daily limit (question_quota).
    If the AI provider fails, NOTHING is saved, so asking again is safe:
      503 + Retry-After  busy / rate-limited / down / too slow (temporary: try again)
      502                it refused the request or sent back no usable answer
    """
    user_id = user.id  # read now: the service commits, which expires loaded objects
    try:
        return chat_service.ask(db, user_id, chat_id, body.question)
    except chat_service.ChatNotFound:
        raise _not_found() from None
    except LLMUnavailable as e:
        retry_after = math.ceil(e.retry_after) if e.retry_after else 30
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE, str(e), headers={"Retry-After": str(retry_after)}
        ) from None
    except LLMRejected as e:
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, str(e)) from None
