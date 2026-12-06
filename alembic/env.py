"""Alembic's entry point: runs for every `alembic ...` command.

Two jobs:
    1. Tell Alembic which database to talk to  -> settings.database_url (from DATABASE_URL)
    2. Tell Alembic what the code says the tables should be -> Base.metadata
"""

from logging.config import fileConfig

from sqlalchemy import create_engine, pool

from alembic import context

# This import is REQUIRED, not decoration. It runs every model module, and each
# `class X(Base)` registers its table in Base.metadata as it runs. Without it,
# Base.metadata is empty, and autogenerate would write DROP TABLE for every table.
import app.models  # noqa: F401
from app.core.config import settings
from app.db.base import Base

config = context.config

# Set up logging from the [loggers] sections of alembic.ini.
if config.config_file_name is not None:
    fileConfig(config.config_file_name)

# "What the code says": autogenerate compares this with the live database.
target_metadata = Base.metadata


def run_migrations_offline() -> None:
    """`alembic upgrade head --sql`: print the SQL instead of running it."""
    context.configure(
        url=settings.database_url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    """Connect and run the migrations, all inside one transaction (Postgres can
    roll back schema changes too, so a failed migration leaves nothing half-done)."""
    # NullPool: a migration is a one-off command, so no need to keep connections around.
    engine = create_engine(settings.database_url, poolclass=pool.NullPool)

    with engine.connect() as connection:
        context.configure(connection=connection, target_metadata=target_metadata)
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
