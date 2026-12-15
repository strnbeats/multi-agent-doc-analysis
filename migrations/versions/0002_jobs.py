"""Private histories and restartable jobs."""
from alembic import op
import sqlalchemy as sa

revision = "0002"
down_revision = "0001"


def upgrade():
    op.add_column("documents", sa.Column("owner", sa.Text(), nullable=False, server_default=""))
    op.add_column("documents", sa.Column("upload_name", sa.Text()))
    op.add_column("documents", sa.Column("run_mode", sa.Text()))
    op.add_column("documents", sa.Column("attempts", sa.Integer(), nullable=False, server_default="0"))
    op.create_index("ix_documents_owner_history", "documents", ["owner", "created_at", "id"])


def downgrade():
    op.drop_index("ix_documents_owner_history", table_name="documents")
    with op.batch_alter_table("documents") as batch:
        for name in ("owner", "upload_name", "run_mode", "attempts"):
            batch.drop_column(name)
