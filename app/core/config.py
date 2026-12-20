"""App settings, read from environment variables (and a local .env file).

Priority, highest first:
    1. a real environment variable   (on Render: set in the dashboard)
    2. the .env file                 (your laptop only; git-ignored)
    3. the default written below
"""

from typing import Literal

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # Env var names are matched case-insensitively: APP_NAME -> app_name.
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    app_name: str = "AskMyDocs"
    # Literal = only these exact values are allowed. A typo like
    # ENVIRONMENT=production fails validation instead of being silently accepted.
    environment: Literal["dev", "prod"] = "dev"

    # No default -> required. A missing DATABASE_URL crashes the app at startup
    # (fail fast) instead of failing on the first request.
    database_url: str

    # Signs every JWT (HMAC-SHA256). Required, and at least 32 characters: a short
    # secret can be brute-forced from any single token. Generate one with:
    #   python -c "import secrets; print(secrets.token_urlsafe(48))"
    # Changing it logs everyone out (every existing signature stops matching).
    jwt_secret: str = Field(min_length=32)
    # How long a login lasts. No refresh tokens (yet): after this, log in again.
    access_token_expire_minutes: int = 30

    # Largest upload we accept (bigger -> 413). The bytes are stored in Postgres, and
    # Neon's free plan has 1 GB per project, so keep this modest.
    max_upload_mb: int = 10

    # Who turns text into embeddings. "fake" needs no key and no network (local dev,
    # tests): its vectors only match on shared words, so search quality is poor.
    llm_provider: Literal["gemini", "fake"] = "gemini"
    # Required when llm_provider is "gemini" (checked below). Never commit it: .env or
    # the Render dashboard only.
    gemini_api_key: str | None = None
    # Changing the model makes every stored vector meaningless (each model has its own
    # coordinate system): all documents would have to be re-embedded.
    embedding_model: str = "gemini-embedding-001"
    # Who writes chat answers. Checked with real calls on 2026-12-10: the full "flash"
    # models were answering 503 "high demand" on the free tier, the "flash-lite" ones
    # answered in about 1-10 s. The fallback is tried when the first is busy or refuses.
    # Changing these needs no re-embedding (answers aren't stored as vectors).
    chat_model: str = "gemini-3.5-flash-lite"
    chat_fallback_model: str | None = "gemini-2.5-flash-lite"

    # ---- Rate limits ----
    # Gate 1, per user (fairness): checked in the chat route before any work -> 429.
    # The daily cap counts saved questions since 00:00 UTC, so it survives restarts.
    questions_per_minute: int = Field(default=10, ge=1)
    questions_per_day: int = Field(default=200, ge=1)
    # Gate 2, per model (our copy of Gemini's quota, about 90% of it, so we stop first).
    # Gemini counts per PROJECT and per MODEL; the numbers are on the AI Studio rate-limit
    # page (signed in). Embeddings count per TEXT, not per call: we measured ~100/min on
    # the free tier (Layer 4). Chat: requests per minute, applied to each chat model.
    gemini_chat_rpm: int = Field(default=10, ge=1)
    gemini_embed_texts_per_minute: int = Field(default=90, ge=1)

    @model_validator(mode="after")
    def gemini_needs_a_key(self) -> "Settings":
        # Fail fast at startup, not on the first upload minutes later.
        if self.llm_provider == "gemini" and not self.gemini_api_key:
            raise ValueError("GEMINI_API_KEY is required when LLM_PROVIDER=gemini")
        return self

    @field_validator("database_url")
    @classmethod
    def use_psycopg3_driver(cls, url: str) -> str:
        """Neon gives "postgresql://...". For that scheme SQLAlchemy picks the old
        psycopg2 driver, which we don't install. "postgresql+psycopg://" tells it
        to use psycopg 3, so the URL in .env stays the standard one Neon shows."""
        for prefix in ("postgres://", "postgresql://"):
            if url.startswith(prefix):
                return "postgresql+psycopg://" + url.removeprefix(prefix)
        return url


# Module level: runs ONCE, at import time (= server startup).
# If any value is invalid or missing, the app crashes here and never starts (fail fast).
settings = Settings()
