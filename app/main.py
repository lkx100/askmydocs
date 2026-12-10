"""Entry point. Uvicorn runs:  uvicorn app.main:app
    app.main -> import this file (all top-level code below runs once, at startup)
    :app     -> use the variable named `app` to handle every request
"""

from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse

from app.api.routes import auth, chats, documents, health, users
from app.core.config import settings

app = FastAPI(title=settings.app_name, version="0.1.0")

# Copy the health router's routes into the app's route table.
# No prefix: /health is for infrastructure (Render), not part of the versioned /api/v1.
app.include_router(health.router)

# Everything else lives under /api/v1 (versioning: a breaking change can become /api/v2).
API_V1 = "/api/v1"
app.include_router(auth.router, prefix=API_V1)   # /api/v1/auth/signup, /api/v1/auth/login
app.include_router(users.router, prefix=API_V1)  # /api/v1/users/me
app.include_router(documents.router, prefix=API_V1)  # /api/v1/documents, /api/v1/documents/{doc_id}
app.include_router(chats.router, prefix=API_V1)  # /api/v1/chats, /api/v1/chats/{chat_id}/messages

# A one-file test UI (plain HTML + JS) that calls the API above. Same origin as the API,
# so the browser needs no CORS setup. Not part of the API: hidden from /docs.
UI_FILE = Path(__file__).parent / "static" / "index.html"


@app.get("/", include_in_schema=False)
def ui() -> FileResponse:
    return FileResponse(UI_FILE)
