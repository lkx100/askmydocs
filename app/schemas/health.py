from pydantic import BaseModel


class HealthOut(BaseModel):
    """Response body of GET /health. Anything not listed here is dropped."""

    status: str
    app: str
    environment: str
