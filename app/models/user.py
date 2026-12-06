from datetime import datetime
from typing import TYPE_CHECKING

from sqlalchemy import DateTime, String, func
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base

if TYPE_CHECKING:  # only for editors/type checkers; never runs, so no circular import
    from app.models.chat import Chat
    from app.models.document import Document


class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(primary_key=True)
    # unique=True -> a UNIQUE constraint (and its index, which Postgres creates for free).
    # It closes the signup race: of two identical inserts, the second gets IntegrityError.
    email: Mapped[str] = mapped_column(String(320), unique=True)
    hashed_password: Mapped[str] = mapped_column(String(255))
    # timezone=True -> TIMESTAMPTZ. server_default -> Postgres fills it in with now().
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    # Not columns: Python shortcuts built on the FKs in documents/chats.
    # cascade + passive_deletes = "deleting a user deletes their rows; let Postgres's
    # ON DELETE CASCADE do it" (otherwise SQLAlchemy would try to set user_id = NULL).
    documents: Mapped[list["Document"]] = relationship(
        back_populates="owner", cascade="all, delete", passive_deletes=True
    )
    chats: Mapped[list["Chat"]] = relationship(
        back_populates="owner", cascade="all, delete", passive_deletes=True
    )

    def __repr__(self) -> str:
        return f"User(id={self.id!r}, email={self.email!r})"
