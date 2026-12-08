"""GPU allocations.

Grant individual accelerator cards of a cluster to an Organization.

Revision ID: 5d1e7a3c9b42
Revises: 921586f4a09b
Create Date: 2026-12-08 12:00:00.000000
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

from gpustack.migrations.utils import table_exists


revision: str = '5d1e7a3c9b42'
down_revision: Union[str, None] = '921586f4a09b'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


_INDEXED_COLUMNS = ('cluster_id', 'worker_id', 'principal_id')


def upgrade() -> None:
    if not table_exists('gpu_allocations'):
        op.create_table(
            'gpu_allocations',
            sa.Column('id', sa.Integer(), nullable=False),
            sa.Column('cluster_id', sa.Integer(), nullable=False),
            sa.Column('worker_id', sa.Integer(), nullable=False),
            sa.Column('principal_id', sa.Integer(), nullable=False),
            sa.Column('gpu_type', sa.String(length=64), nullable=False),
            sa.Column('device_key', sa.String(length=255), nullable=False),
            sa.Column('uuid', sa.String(length=255), nullable=True),
            sa.Column('device_index', sa.Integer(), nullable=True),
            sa.Column('device_chip_index', sa.Integer(), nullable=True),
            sa.Column('gpu_index', sa.Integer(), nullable=True),
            sa.Column('gpu_name', sa.String(length=255), nullable=True),
            sa.Column('granted_by', sa.Integer(), nullable=True),
            sa.Column('created_at', sa.TIMESTAMP(), nullable=False),
            sa.Column('updated_at', sa.TIMESTAMP(), nullable=False),
            sa.Column('deleted_at', sa.TIMESTAMP(), nullable=True),
            sa.ForeignKeyConstraint(
                ['cluster_id'], ['clusters.id'], ondelete='CASCADE',
            ),
            sa.ForeignKeyConstraint(
                ['worker_id'], ['workers.id'], ondelete='CASCADE',
            ),
            sa.ForeignKeyConstraint(
                ['principal_id'], ['principals.id'], ondelete='CASCADE',
            ),
            sa.ForeignKeyConstraint(
                ['granted_by'], ['principals.id'], ondelete='SET NULL',
            ),
            sa.PrimaryKeyConstraint('id'),
            sa.UniqueConstraint(
                'worker_id', 'gpu_type', 'device_key',
                name='uix_gpu_allocations_worker_device',
            ),
        )

    if table_exists('gpu_allocations'):
        indexes = sa.inspect(op.get_bind()).get_indexes('gpu_allocations')
        for column in _INDEXED_COLUMNS:
            # MySQL-compatible databases create a supporting index for each
            # foreign key; keep it rather than adding a duplicate.
            name = f'ix_gpu_allocations_{column}'
            if not any(ix['column_names'][:1] == [column] for ix in indexes):
                op.create_index(name, 'gpu_allocations', [column])


def downgrade() -> None:
    # Dropping the table drops its indexes; dropping them one by one first
    # would fail on MySQL-compatible databases, where an index can still back
    # a foreign key.
    if table_exists('gpu_allocations'):
        op.drop_table('gpu_allocations')
