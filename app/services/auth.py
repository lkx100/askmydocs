"""Auth business logic. Plain Python: no HTTP, no status codes.

The routes translate the outcomes into HTTP (e.g. EmailAlreadyRegistered -> 409).
"""

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.core.security import DUMMY_HASH, hash_password, verify_password
from app.models.user import User


class EmailAlreadyRegistered(Exception):
    pass


def create_user(db: Session, email: str, password: str) -> User:
    user = User(email=email, hashed_password=hash_password(password))
    db.add(user)
    try:
        db.commit()
    except IntegrityError:
        # No "SELECT first, then INSERT": two signups can race past that check.
        # The UNIQUE constraint on users.email is the real guard.
        db.rollback()
        raise EmailAlreadyRegistered(email) from None
    db.refresh(user)  # load id and created_at, which Postgres filled in
    return user


def authenticate(db: Session, email: str, password: str) -> User | None:
    """The user if email + password match, else None. Never says WHICH part was wrong."""
    user = db.scalar(select(User).where(User.email == email.lower()))
    if user is None:
        verify_password(password, DUMMY_HASH)  # same ~70 ms as a real check
        return None
    if not verify_password(password, user.hashed_password):
        return None
    return user
