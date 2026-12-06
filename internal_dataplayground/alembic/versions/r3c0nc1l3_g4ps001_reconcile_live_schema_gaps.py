"""reconcile live schema gaps (finance, jobs, medium) -- WO#50

Revision ID: r3c0nc1l3_g4ps001
Revises: nb4_dr0pd34db0x001
Create Date: 2026-12-06

down_revision assumes nb4_dr0pd34db0x001 is the current single head (verify
with `alembic heads` before applying; if it prints a different single hash,
change down_revision; if more than one, merge heads first).

Pre-checks run on 2026-12-06 found zero NULLs in every column tightened below
and zero transactions rows with NULL category_id, so there are no backfills.
upgrade() re-checks and aborts if any NULL has appeared since.

Disk/lock caveat: MariaDB rebuilds linkedin_jobs for each NOT NULL change and
index build. Free space on the volume holding ./mariadb_data must exceed the
table size. Pause the job scout, ATS, staging promoter and medium ingest DAGs
while this runs.

Changes:
  linkedin_jobs   job_title, remote, fit_score, search_date -> NOT NULL;
                  adds ix_linkedin_jobs_fit_score_id, ix_linkedin_jobs_search_date
  medium_articles tags -> NOT NULL (JSON CHECK must survive; compare
                  SHOW CREATE TABLE before/after)
  transactions    adds ix_transactions_category_id, drops legacy
                  idx_transactions_category_id (FK needs an index at all
                  times, so the new one is created first), drops legacy
                  `category` column (category_id is the source of truth)

Downgrade restores schema only. transactions.category is repopulated from
categories.name (fallback 'Other'); other loosened columns keep their data.
"""
from typing import Sequence, Union

from alembic import context, op
import sqlalchemy as sa

revision: str = 'r3c0nc1l3_g4ps001'
down_revision: Union[str, None] = 'nb4_dr0pd34db0x001'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

_NOT_NULL_CHECKS = [
    ('linkedin_jobs', 'job_title'),
    ('linkedin_jobs', 'remote'),
    ('linkedin_jobs', 'fit_score'),
    ('linkedin_jobs', 'search_date'),
    ('medium_articles', 'tags'),
]


def upgrade() -> None:
    # Guard: never tighten a column that holds NULLs. Skipped in offline mode.
    if not context.is_offline_mode():
        conn = op.get_bind()
        bad = []
        for table, col in _NOT_NULL_CHECKS:
            n = conn.execute(
                sa.text(f"SELECT COUNT(*) FROM {table} WHERE {col} IS NULL")
            ).scalar()
            if n:
                bad.append(f"{table}.{col}={n}")
        if bad:
            raise RuntimeError(
                "NULLs found, nothing changed: " + ", ".join(bad)
                + ". Decide a backfill (WO#50 Step 3) before retrying."
            )

    # linkedin_jobs: NOT NULL (MariaDB MODIFY needs existing_type).
    op.alter_column('linkedin_jobs', 'job_title',
                    existing_type=sa.String(255), existing_server_default=None,
                    nullable=False)
    op.alter_column('linkedin_jobs', 'remote',
                    existing_type=sa.Boolean(), existing_server_default=None,
                    nullable=False)
    op.alter_column('linkedin_jobs', 'fit_score',
                    existing_type=sa.Integer(), existing_server_default=None,
                    nullable=False)
    op.alter_column('linkedin_jobs', 'search_date',
                    existing_type=sa.Date(), existing_server_default=None,
                    nullable=False)

    # medium_articles.tags: NOT NULL.
    op.alter_column('medium_articles', 'tags',
                    existing_type=sa.JSON(), existing_server_default=None,
                    nullable=False)

    # linkedin_jobs indexes declared in the model.
    op.create_index('ix_linkedin_jobs_fit_score_id', 'linkedin_jobs',
                    ['fit_score', 'ID'])
    op.create_index('ix_linkedin_jobs_search_date', 'linkedin_jobs',
                    ['search_date'])

    # transactions: new index first, then drop the legacy one, then the column.
    op.create_index('ix_transactions_category_id', 'transactions', ['category_id'])
    op.drop_index('idx_transactions_category_id', table_name='transactions')
    op.drop_column('transactions', 'category')


def downgrade() -> None:
    op.add_column(
        'transactions',
        sa.Column('category', sa.String(100), nullable=False,
                  server_default='Other'),
    )
    op.execute(
        "UPDATE transactions t LEFT JOIN categories c ON c.id = t.category_id "
        "SET t.category = COALESCE(c.name, 'Other')"
    )
    op.create_index('idx_transactions_category_id', 'transactions', ['category_id'])
    op.drop_index('ix_transactions_category_id', table_name='transactions')

    op.drop_index('ix_linkedin_jobs_search_date', table_name='linkedin_jobs')
    op.drop_index('ix_linkedin_jobs_fit_score_id', table_name='linkedin_jobs')

    op.alter_column('medium_articles', 'tags',
                    existing_type=sa.JSON(), existing_server_default=None,
                    nullable=True)

    op.alter_column('linkedin_jobs', 'search_date',
                    existing_type=sa.Date(), existing_server_default=None,
                    nullable=True)
    op.alter_column('linkedin_jobs', 'fit_score',
                    existing_type=sa.Integer(), existing_server_default=None,
                    nullable=True)
    op.alter_column('linkedin_jobs', 'remote',
                    existing_type=sa.Boolean(), existing_server_default=None,
                    nullable=True)
    op.alter_column('linkedin_jobs', 'job_title',
                    existing_type=sa.String(255), existing_server_default=None,
                    nullable=True)
