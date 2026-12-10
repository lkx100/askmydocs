"""chat: message_sources join table, chats.updated_at

Revision ID: 0004
Revises: 0003
Create Date: 2026-12-10

"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = '0004'
down_revision: Union[str, Sequence[str], None] = '0003'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema.

    1. message_sources: which chunks each assistant answer cited. Composite PK
       (message_id, chunk_id), both FKs ON DELETE CASCADE, its own index on chunk_id
       (deleting a document's chunks must find their links fast).
    2. chats.updated_at, for "most recently used first". Existing chats get now().
    """
    op.create_table(
        'message_sources',
        sa.Column('message_id', sa.Integer(), nullable=False),
        sa.Column('chunk_id', sa.Integer(), nullable=False),
        sa.Column('rank', sa.SmallInteger(), nullable=False),
        sa.CheckConstraint('rank >= 1', name=op.f('ck_message_sources_rank_positive')),
        sa.ForeignKeyConstraint(['chunk_id'], ['chunks.id'], name=op.f('fk_message_sources_chunk_id_chunks'), ondelete='CASCADE'),
        sa.ForeignKeyConstraint(['message_id'], ['messages.id'], name=op.f('fk_message_sources_message_id_messages'), ondelete='CASCADE'),
        sa.PrimaryKeyConstraint('message_id', 'chunk_id', name=op.f('pk_message_sources')),
    )
    op.create_index(op.f('ix_message_sources_chunk_id'), 'message_sources', ['chunk_id'], unique=False)
    op.add_column('chats', sa.Column(
        'updated_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False,
    ))


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_column('chats', 'updated_at')
    op.drop_index(op.f('ix_message_sources_chunk_id'), table_name='message_sources')
    op.drop_table('message_sources')
