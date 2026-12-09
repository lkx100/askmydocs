"""ingestion: pgvector, chunk embeddings, document error + processing_started_at

Revision ID: 0003
Revises: 0002
Create Date: 2026-12-09

"""
from typing import Sequence, Union

import pgvector.sqlalchemy
import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = '0003'
down_revision: Union[str, Sequence[str], None] = '0002'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema.

    1. The pgvector extension (the `vector` type and its operators). Neon has it; it just
       has to be switched on once per database.
    2. chunks.embedding vector(768), NOT NULL. Fine without a default: no chunk has been
       written before this layer, so the table is empty.
    3. An HNSW index for cosine distance. Built now while the table is empty (instant);
       on a big table, building it takes minutes and lots of memory.
    4. documents.error and documents.processing_started_at. Existing rows get now() as
       their start time.
    """
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")
    op.add_column('chunks', sa.Column('embedding', pgvector.sqlalchemy.Vector(dim=768), nullable=False))
    op.create_index(
        'ix_chunks_embedding_hnsw', 'chunks', ['embedding'], unique=False,
        postgresql_using='hnsw', postgresql_ops={'embedding': 'vector_cosine_ops'},
    )
    op.add_column('documents', sa.Column('error', sa.Text(), nullable=True))
    op.add_column('documents', sa.Column(
        'processing_started_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False,
    ))


def downgrade() -> None:
    """Downgrade schema. The extension stays: dropping it would fail if anything else
    used it, and keeping it costs nothing."""
    op.drop_column('documents', 'processing_started_at')
    op.drop_column('documents', 'error')
    op.drop_index('ix_chunks_embedding_hnsw', table_name='chunks', postgresql_using='hnsw')
    op.drop_column('chunks', 'embedding')
