import os
from collections.abc import Iterator
from datetime import UTC, datetime

from fastapi import Request
from sqlalchemy import JSON, DateTime, Float, Index, String, Text, create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column


def engine_from_env() -> Engine:
    # libpq reads PGHOST, PGUSER, PGDATABASE and PGPASSWORD from Compose.
    return create_engine(os.getenv("DATABASE_URL", "postgresql+psycopg://"), pool_pre_ping=True)


class Base(DeclarativeBase):
    pass


class Search(Base):
    __tablename__ = "searches"
    __table_args__ = (Index("ix_searches_owner_id", "owner", "id"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    owner: Mapped[str] = mapped_column(String(128))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(UTC)
    )
    query: Mapped[str] = mapped_column(Text)
    model_version: Mapped[str] = mapped_column(String(100))
    elapsed_ms: Mapped[float] = mapped_column(Float)
    response_ms: Mapped[float | None] = mapped_column(Float)
    hits: Mapped[list[dict[str, str | float]]] = mapped_column(JSON)


def get_session(request: Request) -> Iterator[Session]:
    with Session(request.app.state.engine, expire_on_commit=False) as session:
        yield session
