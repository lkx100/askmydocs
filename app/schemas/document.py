"""The API's view of a document. (The database's view is app/models/document.py.)

There's no DocumentCreate schema: an upload's only input is the file itself. That also
means a client has no way to send user_id, status or id (mass assignment is impossible).
"""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict


class DocumentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    filename: str
    status: Literal["processing", "ready", "failed"]
    error: str | None  # why it failed (status 'failed'), else null
    created_at: datetime


class DocumentPage(BaseModel):
    """One page of GET /documents. `total` lets a client show "page 3 of 8"
    (it costs one extra COUNT query per request)."""

    items: list[DocumentOut]
    total: int
    limit: int
    offset: int
