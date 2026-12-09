from datetime import datetime
from typing import TYPE_CHECKING

from sqlalchemy import CheckConstraint, DateTime, ForeignKey, String, Text, func
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base

if TYPE_CHECKING:
    from app.models.chunk import Chunk
    from app.models.user import User


class Document(Base):
    __tablename__ = "documents"
    # A plain string + CHECK instead of a Postgres ENUM: ENUMs are awkward to change
    # in migrations; a CHECK constraint is easy to drop and recreate.
    __table_args__ = (
        CheckConstraint(
            "status IN ('processing', 'ready', 'failed')", name="status_valid"
        ),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    # FK on the "many" side. CASCADE: a document means nothing without its owner.
    # index=True: Postgres does NOT index FKs automatically, and we filter by
    # user_id on every request (ownership) and when cascading a user delete.
    user_id: Mapped[int] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), index=True
    )
    filename: Mapped[str] = mapped_column(String(255))  # displayed, never searched: no index
    status: Mapped[str] = mapped_column(String(20), server_default="processing")
    # Why it failed, in words the user can act on. NULL unless status is 'failed'.
    error: Mapped[str | None] = mapped_column(Text)
    # When the current processing run started (at upload, and again on reprocess).
    # A document 'processing' for much longer than ingestion takes was orphaned (the
    # server restarted mid-task) and may be claimed again: see claim_for_reprocessing.
    processing_started_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    owner: Mapped["User"] = relationship(back_populates="documents")
    chunks: Mapped[list["Chunk"]] = relationship(
        back_populates="document",
        cascade="all, delete",
        passive_deletes=True,
        order_by="Chunk.chunk_index",
    )

    def __repr__(self) -> str:
        return f"Document(id={self.id!r}, filename={self.filename!r}, status={self.status!r})"
