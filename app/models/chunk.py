from typing import TYPE_CHECKING

from pgvector.sqlalchemy import Vector
from sqlalchemy import ForeignKey, Index, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base
from app.llm.base import EMBEDDING_DIM

if TYPE_CHECKING:
    from app.models.document import Document


class Chunk(Base):
    """One searchable piece of a document: its text and the vector of its meaning.

    Chunks are only ever written by ingestion, all of a document's chunks in one
    transaction (app/services/ingest.py), so a document never has half its chunks.
    """

    __tablename__ = "chunks"
    # One chunk per position per document. This UNIQUE constraint's index starts with
    # document_id, so it also serves "WHERE document_id = ?" (an index can be used
    # from its leftmost column). That's why document_id has no separate index=True.
    __table_args__ = (
        UniqueConstraint("document_id", "chunk_index"),
        # HNSW: an approximate nearest-neighbour index (a graph of "close" vectors), so a
        # search visits a few hundred chunks instead of all of them. vector_cosine_ops
        # makes it serve ORDER BY embedding <=> :q (cosine distance); a query using
        # another operator (<->, <#>) can't use this index and scans every row.
        Index(
            "ix_chunks_embedding_hnsw",
            "embedding",
            postgresql_using="hnsw",
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    # CASCADE: a chunk means nothing without its document.
    document_id: Mapped[int] = mapped_column(
        ForeignKey("documents.id", ondelete="CASCADE")
    )
    chunk_index: Mapped[int]  # 0, 1, 2 ... order within the document
    content: Mapped[str] = mapped_column(Text)  # Text = no length limit
    # vector(768): pgvector's column type. Postgres rejects a vector of any other length.
    embedding: Mapped[list[float]] = mapped_column(Vector(EMBEDDING_DIM))

    document: Mapped["Document"] = relationship(back_populates="chunks")

    def __repr__(self) -> str:
        return f"Chunk(id={self.id!r}, document_id={self.document_id!r}, index={self.chunk_index!r})"
