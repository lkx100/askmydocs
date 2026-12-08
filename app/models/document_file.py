from sqlalchemy import ForeignKey, LargeBinary
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base


class DocumentFile(Base):
    """The raw bytes of an uploaded file, one row per document.

    Why Postgres (BYTEA) and not a folder on the server: Render's filesystem is wiped on
    every deploy, restart and free-tier spin-down, so a file saved there would vanish while
    its row still pointed at it. In the database, the file and its row live and die together.

    Why a separate table and not a column on documents: listing documents must never drag
    megabytes of PDF along. Only code that really needs the bytes (Layer 4 ingestion) asks
    for this table.
    """

    __tablename__ = "document_files"

    # The PK is also the FK: one file per document, at most (a one-to-one relationship).
    # CASCADE: deleting a document deletes its bytes in the same transaction.
    document_id: Mapped[int] = mapped_column(
        ForeignKey("documents.id", ondelete="CASCADE"), primary_key=True
    )
    data: Mapped[bytes] = mapped_column(LargeBinary)  # LargeBinary -> BYTEA in Postgres

    def __repr__(self) -> str:
        return f"DocumentFile(document_id={self.document_id!r}, bytes={len(self.data)!r})"
