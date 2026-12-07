"""restore medium_articles.raw_item server default ('') dropped by the 004 widening

Revision ID: m3d1um_d0ma1n005
Revises: b80965cfe3ac
Create Date: 2026-12-06

⚠ down_revision assumes b80965cfe3ac (dynamic_categories) is your current single head. Before
applying this migration (run alembic inside the life_os_web container):
  1. Run `alembic heads`.
  2. If it prints exactly one hash and it's b80965cfe3ac, apply as-is.
  3. If it prints a different single hash, change down_revision below to
     that hash.
  4. If it prints more than one, run
       alembic merge heads -m "merge before medium raw_item default"
     first, then point down_revision at that new merge revision instead.

Ticket T1. m3d1um_d0ma1n002 added raw_item as NOT NULL with server_default=''.
m3d1um_d0ma1n004 then widened it TEXT -> MEDIUMTEXT via alter_column without
existing_server_default, which on MySQL/MariaDB is a full MODIFY COLUMN and
dropped the default. A raw SQL INSERT that omits raw_item now fails under
strict mode (error 1364). The ORM and the ingest path always write raw_item,
so nothing has broken in practice; this restores the original intent.

Only the default changes. Type and nullability are restated unchanged, so no
data is touched and no NULL/size guard is needed. Alembic may render this as a
cheap `ALTER COLUMN ... SET DEFAULT` rather than a table rebuild; confirm with
`alembic upgrade --sql` on scratch before applying (see the T1 runbook).

Downgrade removes the default again (back to the post-004 state).
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.mysql import MEDIUMTEXT

revision: str = 'm3d1um_d0ma1n005'
down_revision: Union[str, None] = 'b80965cfe3ac'  # ← verify per the note above
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.alter_column(
        'medium_articles', 'raw_item',
        existing_type=MEDIUMTEXT(),
        existing_nullable=False,
        server_default='',
    )


def downgrade() -> None:
    op.alter_column(
        'medium_articles', 'raw_item',
        existing_type=MEDIUMTEXT(),
        existing_nullable=False,
        existing_server_default='',
        server_default=None,
    )
