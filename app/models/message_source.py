from typing import TYPE_CHECKING

from sqlalchemy import CheckConstraint, ForeignKey, SmallInteger
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base

if TYPE_CHECKING:
    from app.models.chunk import Chunk
    from app.models.message import Message


class MessageSource(Base):
    """Which chunks an assistant answer used: the join table of a many-to-many
    (one answer cites many chunks; one chunk can be cited by many answers).

    `rank` is the number the answer cites it by: "[2]" in the text = the row with rank 2.

    Both FKs CASCADE. Deleting a message removes its links. Deleting a document removes
    its chunks and so their links: the answer text stays, but its "[2]" no longer points
    anywhere ("deleted" means the document's text is gone everywhere). Chunks are never
    deleted otherwise: re-ingestion only runs for failed or stuck documents, which have no
    chunks an answer could have cited.
    """

    __tablename__ = "message_sources"
    __table_args__ = (CheckConstraint("rank >= 1", name="rank_positive"),)

    # Composite primary key: a chunk is linked to a message at most once. Its index starts
    # with message_id, so it also serves "the sources of these messages".
    message_id: Mapped[int] = mapped_column(
        ForeignKey("messages.id", ondelete="CASCADE"), primary_key=True
    )
    # Its own index: deleting a document deletes chunks, and Postgres must then find the
    # links pointing at each one (WHERE chunk_id = ?). The PK index can't help (it starts
    # with message_id).
    chunk_id: Mapped[int] = mapped_column(
        ForeignKey("chunks.id", ondelete="CASCADE"), primary_key=True, index=True
    )
    rank: Mapped[int] = mapped_column(SmallInteger)

    message: Mapped["Message"] = relationship(back_populates="sources")
    chunk: Mapped["Chunk"] = relationship()

    def __repr__(self) -> str:
        return f"MessageSource(message_id={self.message_id!r}, chunk_id={self.chunk_id!r}, rank={self.rank!r})"
