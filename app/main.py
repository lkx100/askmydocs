"""Entry point. Uvicorn runs:  uvicorn app.main:app
    app.main -> import this file (all top-level code below runs once, at startup)
    :app     -> use the variable named `app` to handle every request
"""

from fastapi import FastAPI

from app.api.routes import health
from app.core.config import settings

app = FastAPI(title=settings.app_name, version="0.1.0")

# Copy the health router's routes into the app's route table.
# No prefix: /health is for infrastructure (Render), not part of the versioned /api/v1.
app.include_router(health.router)
