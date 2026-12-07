"""Passwords (Argon2) and access tokens (JWT). Pure functions: no HTTP, no database.

Two separate locks that never meet:
    Argon2       checks a PASSWORD.  Runs at signup (hash) and login (verify).  Slow on purpose.
    HMAC-SHA256  checks a TOKEN.     Signs at login, verifies on every request. Fast on purpose.
"""

from datetime import datetime, timedelta, timezone

import jwt
from pwdlib import PasswordHash

from app.core.config import settings

ALGORITHM = "HS256"  # HMAC with SHA-256, keyed with settings.jwt_secret

# Import time (once): the hasher with the recommended Argon2id settings
# (64 MiB memory, 3 passes, 4 lanes; ~70 ms per hash).
password_hash = PasswordHash.recommended()

# Also import time, so it costs one hash at startup, not per request. Login verifies
# against this when the email doesn't exist, so "unknown email" takes as long as
# "wrong password" and response times don't reveal which accounts exist.
DUMMY_HASH = password_hash.hash("not-a-real-password")


def hash_password(password: str) -> str:
    """Return the full Argon2 string: algorithm, version, costs, a new random salt, the hash.
    The salt lives inside this string, so one column (users.hashed_password) holds it all."""
    return password_hash.hash(password)


def verify_password(password: str, hashed: str) -> bool:
    """Read the salt + costs back out of `hashed`, hash `password` the same way, compare."""
    return password_hash.verify(password, hashed)


def create_access_token(user_id: int) -> str:
    """Signed, readable-by-anyone pass: {"sub": "<user id>", "exp": <expiry>}.

    Never put secrets in the payload: it's only base64-encoded, not encrypted.
    `sub` must be a string (PyJWT rejects an int subject when decoding).
    """
    expire = datetime.now(timezone.utc) + timedelta(minutes=settings.access_token_expire_minutes)
    payload = {"sub": str(user_id), "exp": expire}
    return jwt.encode(payload, settings.jwt_secret, algorithm=ALGORITHM)


def decode_access_token(token: str) -> int:
    """Return the user id inside a valid token.

    Raises jwt.InvalidTokenError if the signature doesn't match (tampered, or signed with
    another key), if it has expired, or if sub/exp are missing.
    """
    payload = jwt.decode(
        token,
        settings.jwt_secret,
        algorithms=[ALGORITHM],  # a fixed list: never trust the token's own "alg" header
        options={"require": ["exp", "sub"]},
    )
    return int(payload["sub"])
