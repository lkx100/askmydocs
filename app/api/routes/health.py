from fastapi import APIRouter

from app.core.config import settings
from app.schemas.health import HealthOut

# This router keeps its own small route table. main.py copies it into the app.
router = APIRouter(tags=["health"])


# Import time: the decorator writes "GET /health -> health" into router's table
# and returns health unchanged. Request time: FastAPI calls health().
@router.get("/health", response_model=HealthOut)
def health() -> HealthOut:
    """Liveness check: "is this process up and answering?"

    Deliberately shallow: it does NOT touch the database (later layers), so a DB
    outage can't make Render restart a perfectly healthy app.
    """
    return HealthOut(status="ok", app=settings.app_name, environment=settings.environment)
