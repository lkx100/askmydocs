"""The one shared Base that every model inherits from.

Subclassing DeclarativeBase ONCE creates one registry, Base.metadata: the app's single
list of "tables that should exist". Each `class X(Base)` adds its table to it at the
moment its module is imported. Alembic reads this list to write migrations.
"""

from sqlalchemy import MetaData
from sqlalchemy.orm import DeclarativeBase

# Every constraint gets a predictable name, e.g. fk_documents_user_id_users,
# instead of one Postgres makes up. A later migration that drops or changes a
# constraint has to refer to it by name, and this name is the same on every database.
NAMING_CONVENTION = {
    "pk": "pk_%(table_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "uq": "uq_%(table_name)s_%(column_0_N_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "ix": "ix_%(column_0_label)s",
}


class Base(DeclarativeBase):
    metadata = MetaData(naming_convention=NAMING_CONVENTION)
