"""Shared dependencies. Endpoints ask for `db: DbSession` or `user: CurrentUser`.

    import time (once):        oauth2_scheme is created; the Annotated aliases are built.
    call time (every request): oauth2_scheme reads the header -> get_current_user
                               checks the token and loads the user, before the endpoint runs.
"""

from typing import Annotated

import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer
from sqlalchemy.orm import Session

from app.core.security import decode_access_token
from app.db.session import get_db
from app.models.user import User

# scope="function": the session closes as soon as the endpoint returns, before the
# response is sent. The default ("request") closes it after the response AND after any
# background tasks, so an upload's session (and the pooled connection its open
# transaction holds) would sit idle for the minutes ingestion takes.
DbSession = Annotated[Session, Depends(get_db, scope="function")]

# Created once. Per request it reads "Authorization: Bearer <token>" and returns the
# token; no header (or not Bearer) -> 401 "Not authenticated". tokenUrl only tells
# /docs where its Authorize button should send the username and password.
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/api/v1/auth/login")


def _credentials_error() -> HTTPException:
    # A new exception each time (raising one shared instance from many threads
    # would share its traceback). WWW-Authenticate: Bearer is what the HTTP spec
    # says a 401 should carry: "authenticate with a bearer token".
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Could not validate credentials",
        headers={"WWW-Authenticate": "Bearer"},
    )


def get_current_user(token: Annotated[str, Depends(oauth2_scheme)], db: DbSession) -> User:
    try:
        user_id = decode_access_token(token)  # signature + expiry (HMAC, no DB)
    except (jwt.InvalidTokenError, ValueError):
        raise _credentials_error() from None
    # A valid signature isn't enough: the user may have been deleted since login.
    user = db.get(User, user_id)
    if user is None:
        raise _credentials_error()
    return user


CurrentUser = Annotated[User, Depends(get_current_user)]
