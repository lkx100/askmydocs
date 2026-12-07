"""POST /api/v1/auth/signup and POST /api/v1/auth/login: the only public routes besides /health."""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import OAuth2PasswordRequestForm

from app.api.deps import DbSession
from app.core.security import create_access_token
from app.models.user import User
from app.schemas.auth import Token
from app.schemas.user import UserCreate, UserOut
from app.services import auth as auth_service

router = APIRouter(prefix="/auth", tags=["auth"])


@router.post("/signup", response_model=UserOut, status_code=status.HTTP_201_CREATED)
def signup(body: UserCreate, db: DbSession) -> User:
    """Create an account. No token here: the client logs in next (one place issues tokens)."""
    try:
        return auth_service.create_user(db, body.email, body.password)
    except auth_service.EmailAlreadyRegistered:
        raise HTTPException(status.HTTP_409_CONFLICT, "Email already registered") from None


@router.post("/login", response_model=Token)
def login(form: Annotated[OAuth2PasswordRequestForm, Depends()], db: DbSession) -> Token:
    """Trade email + password for a 30-minute access token.

    The body is a FORM (username=...&password=...), not JSON: that's the OAuth2
    password flow, and it's what /docs' Authorize button sends. `username` holds the email.
    """
    user = auth_service.authenticate(db, form.username, form.password)
    if user is None:
        # Same answer for "no such email" and "wrong password".
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED,
            "Incorrect email or password",
            headers={"WWW-Authenticate": "Bearer"},
        )
    # Nothing is written to the database: the server keeps no session.
    return Token(access_token=create_access_token(user.id))
