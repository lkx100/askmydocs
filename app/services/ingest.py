"""Ingestion: PDF bytes -> text -> chunks -> embeddings -> rows. Runs as a background task.

    upload (request)            background task (same process, a worker thread, after the 202)
    ----------------            --------------------------------------------------------------
    row: processing  ──202──>   1. read the bytes          short DB session, closed at once
                                2. extract text            no DB connection held
                                3. chunk + embed           no DB connection held (minutes, on
                                                           the free tier's quota)
                                4. write                   ONE transaction: old chunks out,
                                                           new chunks in, status 'ready'
                                on any failure: roll back, then 'failed' + a reason,
                                in a NEW transaction

Why the task opens its own sessions instead of using the request's: the request's
session belongs to the request (its lifetime, its transaction). And holding a pooled
connection open for minutes while we wait on the embedding API would starve the pool
and leave an "idle in transaction" connection on Neon.

Nothing here survives the process dying: a restart mid-task leaves the document
'processing' forever. claim_for_reprocessing (+ POST /documents/{id}/reprocess) is the
way out; a real job queue (Celery/RQ + Redis) would retry on its own.
"""

import io
import logging
import re
from collections.abc import Iterator
from datetime import timedelta
from itertools import batched

from pypdf import PdfReader
from pypdf.errors import PyPdfError
from sqlalchemy import and_, delete, func, or_, select, update
from sqlalchemy.orm import Session

from app.db.session import SessionLocal
from app.llm import EmbeddingError, get_provider
from app.models.chunk import Chunk
from app.models.document import Document
from app.models.document_file import DocumentFile

log = logging.getLogger(__name__)

# ~800 chars ≈ 175 tokens of English: well under gemini-embedding-001's 2,048-token input
# limit (past it, the rest is cut off silently), and small enough that one chunk is about
# one topic. 150 overlap: a fact cut by a boundary appears whole in the next chunk.
# Cost: overlap/size more text to embed (about 1.2x here).
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150

# Ingestion takes minutes at most. A document 'processing' for longer than this was
# orphaned by a restart and may be claimed again.
STALE_AFTER = timedelta(minutes=15)


class IngestError(Exception):
    """A known reason this document can't be ingested. The message is shown to the user."""


# ---------- 1. text extraction ----------

def extract_text(data: bytes) -> str:
    """All the text pypdf can find, pages joined by blank lines.

    A PDF is drawing instructions ("put these glyphs at x, y"), not text, so the result
    can have odd line breaks, columns in the wrong order and repeated headers. Good
    enough to embed; not a faithful copy.
    """
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted and not reader.decrypt(""):  # many PDFs encrypt with an empty password
            raise IngestError("This PDF is password-protected.")
        pages = [page.extract_text() or "" for page in reader.pages]
    except PyPdfError as e:  # damaged, truncated, or only *starts* like a PDF
        raise IngestError("This PDF is damaged and can't be read.") from e
    # Postgres TEXT can't hold NUL (0x00) bytes, and some PDFs produce them.
    text = "\n\n".join(pages).replace("\x00", "")
    if not text.strip():
        raise IngestError("No text found. Scanned PDFs (pictures of pages) aren't supported yet.")
    return text


# ---------- 2. chunking ----------

def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> Iterator[str]:
    """Yield overlapping windows of ~`size` characters, cut at spaces, one at a time.

    A generator: the caller pulls chunks as it needs them; no list of every chunk is built.
    Each window starts `size - overlap` characters after the previous one.
    """
    if not 0 <= overlap < size:  # overlap >= size: the window never moves forward (endless)
        raise ValueError("need 0 <= overlap < size")
    text = re.sub(r"\s+", " ", text).strip()  # PDF line breaks are layout, not meaning
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):  # don't cut a word in half: back up to the last space
            cut = text.rfind(" ", start, end)
            if cut > start + overlap:  # ...unless that would leave almost nothing new
                end = cut
        yield text[start:end]
        if end == len(text):
            return
        start = end - overlap
        if start > 0 and text[start - 1] != " ":  # start on a word, too
            nxt = text.find(" ", start, end)
            if nxt != -1:
                start = nxt + 1


# ---------- 3 + 4. the background task ----------

def ingest_document(document_id: int) -> None:
    """Background task entry point. Catches every pipeline error, so each run ends in
    'ready' or 'failed'. (An exception escaping a background task is only logged by the
    server, and the status would stay 'processing' forever.)"""
    try:
        with SessionLocal() as db:  # 1. read the bytes; the session closes right after
            data = db.scalar(select(DocumentFile.data).where(DocumentFile.document_id == document_id))
        if data is None:
            return  # deleted before we started: nothing to do

        text = extract_text(data)
        del data  # the PDF bytes aren't needed any more; let them be freed

        provider = get_provider()
        rows: list[tuple[str, list[float]]] = []
        # The provider's per-call limit (100 for Gemini). The chunks generator is consumed
        # 100 at a time; we keep every (chunk, vector) pair because they are all written
        # in one transaction at the end.
        for batch in batched(chunk_text(text), provider.max_batch_size):
            rows.extend(zip(batch, provider.embed_documents(list(batch)), strict=True))

        _save_chunks(document_id, rows)
        log.info("document %s ready: %d chunks", document_id, len(rows))
    except (IngestError, EmbeddingError) as e:
        _mark_failed(document_id, str(e))
    except Exception:
        log.exception("ingestion of document %s crashed", document_id)
        _mark_failed(document_id, "Something went wrong while processing this document.")


def _save_chunks(document_id: int, rows: list[tuple[str, list[float]]]) -> None:
    """Replace the document's chunks and mark it ready, all in ONE transaction.

    Readers (chat, in Layer 5) see the old chunks until the commit, then the new ones:
    never none, never both. Delete-then-insert also makes re-ingestion safe: inserting
    again without the delete would hit UNIQUE (document_id, chunk_index).
    """
    with SessionLocal() as db, db.begin():  # begin(): commit at the end, rollback on error
        # FOR UPDATE locks the document row until commit: a delete of this document, or a
        # second ingestion of it, waits here instead of interleaving with us.
        doc = db.scalar(select(Document).where(Document.id == document_id).with_for_update())
        if doc is None:
            return  # deleted while we were embedding; its chunks went with it (CASCADE)
        db.execute(delete(Chunk).where(Chunk.document_id == document_id))
        db.add_all(
            Chunk(document_id=document_id, chunk_index=i, content=content, embedding=vector)
            for i, (content, vector) in enumerate(rows)
        )
        doc.status, doc.error = "ready", None


def _mark_failed(document_id: int, reason: str) -> None:
    """Record a failure in its own, new transaction. (Setting 'failed' inside the
    transaction that is being rolled back would be rolled back with it.)"""
    log.warning("document %s failed: %s", document_id, reason)
    with SessionLocal() as db, db.begin():
        db.execute(
            update(Document)
            .where(Document.id == document_id, Document.status == "processing")
            .values(status="failed", error=reason)
        )


# ---------- recovery ----------

def claim_for_reprocessing(db: Session, doc: Document) -> bool:
    """Atomically move a document back to 'processing', if it may be: it failed, or it has
    been 'processing' so long that its task must have died (a restart, a deploy).

    One guarded UPDATE, not "SELECT the status, then UPDATE": two clicks at once both
    run this, the second waits for the first's row lock, re-checks the WHERE against the
    committed row (now freshly 'processing'), matches nothing, and gets False.
    """
    stale = and_(
        Document.status == "processing",
        Document.processing_started_at < func.now() - STALE_AFTER,
    )
    claimed = db.scalar(
        update(Document)
        .where(Document.id == doc.id, or_(Document.status == "failed", stale))
        .values(status="processing", error=None, processing_started_at=func.now())
        .returning(Document.id)
    )
    db.commit()
    db.refresh(doc)
    return claimed is not None
