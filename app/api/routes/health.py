from fastapi import APIRouter

from app.core.config import settings
from app.schemas.health import HealthOut

# This router keeps its own small route table. main.py copies it into the app.
router = APIRouter(tags=["health"])


# Import time: the decorator writes "GET /health -> health" into router's table
# and returns health unchanged. Request time: FastAPI calls health().
@router.get("/health", response_model=HealthOut)
async def health() -> HealthOut:
    """Liveness check: "is this process up and answering?"

    Deliberately shallow: it does NOT touch the database (later layers), so a DB
    outage can't make Render restart a perfectly healthy app.

    `async def`, unlike the other routes: it does no blocking I/O, so it runs on the event
    loop itself. A plain `def` needs one of the 40 pool threads, and while 40 chat
    questions wait on the LLM it queued behind them (measured: 1.5 s with 40 in flight,
    3.6 s with 80), long enough for Render's health check to give up on a healthy app.
    """
    return HealthOut(status="ok", app=settings.app_name, environment=settings.environment)
