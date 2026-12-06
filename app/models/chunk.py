from typing import TYPE_CHECKING

from sqlalchemy import ForeignKey, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base

if TYPE_CHECKING:
    from app.models.document import Document


class Chunk(Base):
    """One searchable piece of a document.

    The `embedding` (vector) column is added in Layer 4, in its own migration,
    together with the pgvector extension.
    """

    __tablename__ = "chunks"
    # One chunk per position per document. This UNIQUE constraint's index starts with
    # document_id, so it also serves "WHERE document_id = ?" (an index can be used
    # from its leftmost column). That's why document_id has no separate index=True.
    __table_args__ = (UniqueConstraint("document_id", "chunk_index"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    # CASCADE: a chunk means nothing without its document.
    document_id: Mapped[int] = mapped_column(
        ForeignKey("documents.id", ondelete="CASCADE")
    )
    chunk_index: Mapped[int]  # 0, 1, 2 ... order within the document
    content: Mapped[str] = mapped_column(Text)  # Text = no length limit

    document: Mapped["Document"] = relationship(back_populates="chunks")

    def __repr__(self) -> str:
        return f"Chunk(id={self.id!r}, document_id={self.document_id!r}, index={self.chunk_index!r})"
