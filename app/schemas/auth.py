from typing import Literal

from pydantic import BaseModel


class Token(BaseModel):
    """Body of a successful POST /auth/login. This exact shape (access_token +
    token_type "bearer") is what OAuth2 clients, including the /docs Authorize
    button, expect."""

    access_token: str
    token_type: Literal["bearer"] = "bearer"
