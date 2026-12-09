"""/api/v1/documents: upload, list, get, delete, reprocess. Every route needs a logged-in user.

    import time (once):  the router, its 5 routes, and the check that python-multipart is
                         installed (needed to read UploadFile; the @router.post line fails without it)
    call time (per request): body parsed -> get_current_user -> params validated -> our code
"""

from typing import Annotated

from fastapi import APIRouter, BackgroundTasks, HTTPException, Query, UploadFile, status

from app.api.deps import CurrentUser, DbSession
from app.core.config import settings
from app.models.document import Document
from app.schemas.document import DocumentOut, DocumentPage
from app.services import documents as doc_service
from app.services import ingest

router = APIRouter(prefix="/documents", tags=["documents"])

MAX_BYTES = settings.max_upload_mb * 1024 * 1024


def _not_found() -> HTTPException:
    return HTTPException(status.HTTP_404_NOT_FOUND, "Document not found")


@router.post("", response_model=DocumentOut, status_code=status.HTTP_202_ACCEPTED)
def upload_document(
    file: UploadFile, user: CurrentUser, db: DbSession, background_tasks: BackgroundTasks
) -> Document:
    """Upload a PDF (multipart/form-data, field name "file").

    202, not 201: the row exists now, but the document isn't usable until it's processed.
    The client polls GET /documents/{id} and watches `status` (-> ready, or failed + error).
    """
    # Read at most one byte over the limit: enough to know it's too big, without loading
    # all of a 500 MB upload into memory. (FastAPI has already received the whole body into
    # a temp file by now; real protection against huge bodies belongs in a proxy in front.)
    data = file.file.read(MAX_BYTES + 1)
    try:
        doc = doc_service.create_document(db, user.id, file.filename, data, MAX_BYTES)
    except doc_service.FileTooLarge:
        raise HTTPException(
            status.HTTP_413_CONTENT_TOO_LARGE, f"File too large (max {settings.max_upload_mb} MB)"
        ) from None
    except doc_service.NotAPdf:
        raise HTTPException(
            status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, "Only PDF files are supported"
        ) from None
    # Runs AFTER the 202 has been sent, in this same process (a worker thread). Only the
    # id is passed: the task reads the bytes from document_files with its own session.
    background_tasks.add_task(ingest.ingest_document, doc.id)
    return doc


@router.get("", response_model=DocumentPage)
def list_documents(
    user: CurrentUser,
    db: DbSession,
    # Query params with rules: a bad value -> 422 before this function runs.
    # le=100 caps the page size, so no client can ask for a million rows.
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> DocumentPage:
    items, total = doc_service.list_documents(db, user.id, limit, offset)
    return DocumentPage(
        items=[DocumentOut.model_validate(d) for d in items], total=total, limit=limit, offset=offset
    )


@router.get("/{doc_id}", response_model=DocumentOut)
def get_document(doc_id: int, user: CurrentUser, db: DbSession) -> Document:
    doc = doc_service.get_owned_document(db, user.id, doc_id)
    if doc is None:
        raise _not_found()  # not yours == doesn't exist: never confirm someone else's id
    return doc


@router.delete("/{doc_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_document(doc_id: int, user: CurrentUser, db: DbSession) -> None:
    """204 with an empty body. Deleting again -> 404, but the state is the same:
    the document is gone (DELETE is idempotent)."""
    doc = doc_service.get_owned_document(db, user.id, doc_id)
    if doc is None:
        raise _not_found()
    doc_service.delete_document(db, doc)


@router.post("/{doc_id}/reprocess", response_model=DocumentOut, status_code=status.HTTP_202_ACCEPTED)
def reprocess_document(
    doc_id: int, user: CurrentUser, db: DbSession, background_tasks: BackgroundTasks
) -> Document:
    """Run ingestion again for a document that failed, or that has been stuck in
    'processing' long enough that its task must have died (a restart mid-task).
    409 if it's ready, or still legitimately processing."""
    doc = doc_service.get_owned_document(db, user.id, doc_id)
    if doc is None:
        raise _not_found()
    if not ingest.claim_for_reprocessing(db, doc):
        detail = "Document is already processed" if doc.status == "ready" else "Document is still being processed"
        raise HTTPException(status.HTTP_409_CONFLICT, detail)
    background_tasks.add_task(ingest.ingest_document, doc.id)
    return doc
