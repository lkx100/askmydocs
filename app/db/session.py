"""Engine (one per app) and sessions (one per request).

    import time (once):  engine + its connection pool, and the SessionLocal factory
    call time (per request):  get_db() -> SessionLocal() -> borrow a connection
                              -> yield to the endpoint -> close -> connection back to the pool
"""

from collections.abc import Iterator

from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import settings

# Lazy: this only parses the URL. The first real connection opens at the first query.
# pool_pre_ping: before lending out a pooled connection, check it's still alive. Neon
# closes idle connections (and suspends the whole database when idle), so without
# this the first request after a quiet period could get a dead connection -> 500.
engine = create_engine(settings.database_url, pool_pre_ping=True)

# A factory: calling SessionLocal() makes a new, independent Session (a new "cart").
SessionLocal = sessionmaker(bind=engine)


def get_db() -> Iterator[Session]:
    """FastAPI dependency: one session per request.

    FastAPI runs this up to `yield` (setup), hands `db` to the endpoint, and after
    the response resumes it, so `finally` always runs, even if the endpoint raised.
    Closing without a commit rolls back anything unfinished (the safety net).
    """
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()  # returns the connection to the pool; doesn't disconnect
