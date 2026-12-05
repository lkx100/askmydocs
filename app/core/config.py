"""App settings, read from environment variables (and a local .env file).

Priority, highest first:
    1. a real environment variable   (on Render: set in the dashboard)
    2. the .env file                 (your laptop only; git-ignored)
    3. the default written below
"""

from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # Env var names are matched case-insensitively: APP_NAME -> app_name.
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    app_name: str = "AskMyDocs"
    # Literal = only these exact values are allowed. A typo like
    # ENVIRONMENT=production fails validation instead of being silently accepted.
    environment: Literal["dev", "prod"] = "dev"

    # Later layers add their settings here, e.g. Layer 1:
    #   database_url: str        (no default -> required)


# Module level: runs ONCE, at import time (= server startup).
# If any value is invalid, the app crashes here and never starts (fail fast).
settings = Settings()
