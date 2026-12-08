"""Documents business logic. Plain Python: no HTTP, no status codes.

Every function takes the owner's id and filters by it, so no query here can reach
another user's documents. The routes translate the outcomes into HTTP
(None -> 404, FileTooLarge -> 413, NotAPdf -> 415).
"""

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.models.document import Document
from app.models.document_file import DocumentFile

PDF_MAGIC = b"%PDF-"  # every real PDF starts with these 5 bytes


class FileTooLarge(Exception):
    pass


class NotAPdf(Exception):
    pass


def clean_filename(name: str | None) -> str:
    """The client's filename is display text only, never a path.
    '../../etc/passwd' -> 'passwd'; 'C:\\x\\a.pdf' -> 'a.pdf'; capped at the column's 255 chars."""
    base = (name or "").replace("\\", "/").rsplit("/", 1)[-1].strip()
    return base[:255] or "untitled.pdf"


def create_document(db: Session, user_id: int, filename: str | None, data: bytes, max_bytes: int) -> Document:
    # Check the bytes, not the client's labels (filename, Content-Type).
    if len(data) > max_bytes:
        raise FileTooLarge(len(data))
    if not data.startswith(PDF_MAGIC):
        raise NotAPdf()

    # user_id comes from the token (the caller passes current_user.id), never from the request.
    doc = Document(user_id=user_id, filename=clean_filename(filename))
    db.add(doc)
    # flush = send the INSERT now, inside the still-open transaction, so Postgres hands back
    # doc.id. Nothing is committed yet: if the next INSERT fails, both are rolled back.
    db.flush()
    db.add(DocumentFile(document_id=doc.id, data=data))
    db.commit()  # one transaction: the row and its bytes exist together, or not at all
    db.refresh(doc)  # load status and created_at, which Postgres filled in
    return doc


def list_documents(db: Session, user_id: int, limit: int, offset: int) -> tuple[list[Document], int]:
    """One page of the user's documents, newest first, plus the total count."""
    mine = Document.user_id == user_id
    # ORDER BY is required for paging: without it Postgres promises no order, and a row
    # could show up on two pages. id is unique, so the order has no ties.
    items = db.scalars(
        select(Document).where(mine).order_by(Document.id.desc()).limit(limit).offset(offset)
    ).all()
    total = db.scalar(select(func.count()).select_from(Document).where(mine))
    return list(items), total


def get_owned_document(db: Session, user_id: int, doc_id: int) -> Document | None:
    """The document if it exists AND belongs to this user, else None.
    "Not yours" and "doesn't exist" look exactly the same to the caller, on purpose."""
    return db.scalar(select(Document).where(Document.id == doc_id, Document.user_id == user_id))


def delete_document(db: Session, doc: Document) -> None:
    # One DELETE on documents; Postgres's ON DELETE CASCADE removes its file and chunks.
    db.delete(doc)
    db.commit()
