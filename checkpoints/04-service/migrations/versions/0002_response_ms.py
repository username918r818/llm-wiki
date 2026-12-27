"""Keep server response latency separate from the model-only timing."""

import sqlalchemy as sa
from alembic import op

revision = "0002_response_ms"
down_revision = "0001_searches"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # Old predictions only have model time. Their HTTP duration is unknown.
    op.add_column("searches", sa.Column("response_ms", sa.Float(), nullable=True))


def downgrade() -> None:
    op.drop_column("searches", "response_ms")
