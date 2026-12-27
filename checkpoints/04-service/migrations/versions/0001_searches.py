"""Store the original ranked response for each successful search."""

import sqlalchemy as sa
from alembic import op

revision = "0001_searches"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "searches",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("owner", sa.String(128), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("query", sa.Text(), nullable=False),
        sa.Column("model_version", sa.String(100), nullable=False),
        sa.Column("elapsed_ms", sa.Float(), nullable=False),
        sa.Column("hits", sa.JSON(), nullable=False),
    )
    op.create_index("ix_searches_owner_id", "searches", ["owner", "id"])


def downgrade() -> None:
    op.drop_table("searches")
