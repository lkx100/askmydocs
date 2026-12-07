"""The API's view of a user. (The database's view is app/models/user.py.)"""

from datetime import datetime

from pydantic import BaseModel, ConfigDict, EmailStr, Field, field_validator


class UserCreate(BaseModel):
    """Body of POST /auth/signup. Invalid input -> 422 before our code runs."""

    email: EmailStr
    # max_length: Argon2 accepts any length, but a 1 MB "password" would make
    # hashing slow on purpose for the wrong person (us).
    password: str = Field(min_length=8, max_length=128)

    @field_validator("email")
    @classmethod
    def lowercase_email(cls, email: str) -> str:
        # A@X.com and a@x.com are the same person. Login lowercases too, and the
        # UNIQUE constraint then catches duplicates regardless of case.
        return email.lower()


class UserOut(BaseModel):
    """What we send back. No password field at all, so even the hash can't leak."""

    # Lets FastAPI build this from a SQLAlchemy User object (reads its attributes).
    model_config = ConfigDict(from_attributes=True)

    id: int
    email: str
    created_at: datetime
