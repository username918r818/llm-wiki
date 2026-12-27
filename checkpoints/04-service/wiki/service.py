from datetime import datetime
from time import perf_counter

import numpy as np
from sqlalchemy import delete, func, select, update
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from .database import Search
from .retrieval import SearchIndex
from .schemas import History, Latency, Prediction, Query, Stats


def predict(index: SearchIndex, session: Session, owner: str, data: Query) -> Prediction:
    started = perf_counter()
    hits = index.search(data.query, data.top_k)
    elapsed_ms = (perf_counter() - started) * 1000
    record = Search(
        owner=owner,
        query=data.query,
        model_version=index.version,
        elapsed_ms=elapsed_ms,
        hits=[hit.model_dump(mode="json") for hit in hits],
    )
    session.add(record)
    session.flush()
    result = Prediction.model_validate(record)
    session.commit()
    return result


def history(session: Session, owner: str, q: str | None, offset: int, limit: int) -> History:
    stmt = select(Search).where(Search.owner == owner)
    if q:
        stmt = stmt.where(Search.query.icontains(q, autoescape=True))
    total = session.scalar(select(func.count()).select_from(stmt.subquery()))
    records = session.scalars(stmt.order_by(Search.id.desc()).offset(offset).limit(limit))
    return History(total=total or 0, items=[Prediction.model_validate(row) for row in records])


def save_response_time(
    engine: Engine, search_id: int, owner: str, created_at: datetime, duration: float
) -> None:
    # The response has already gone out. A concurrent DELETE must win.
    with engine.begin() as conn:
        conn.execute(
            update(Search)
            .where(Search.id == search_id, Search.owner == owner, Search.created_at == created_at)
            .values(response_ms=duration)
        )


def latency(durations: list[float]) -> Latency:
    if not durations:
        return Latency(calls=0, mean_ms=None, p50_ms=None, p95_ms=None, p99_ms=None)
    p50, p95, p99 = np.percentile(durations, [50, 95, 99])
    return Latency(
        calls=len(durations),
        mean_ms=float(np.mean(durations)),
        p50_ms=p50,
        p95_ms=p95,
        p99_ms=p99,
    )


def stats(session: Session, owner: str) -> Stats:
    rows = session.execute(
        select(Search.elapsed_ms, Search.response_ms).where(Search.owner == owner)
    ).all()
    unique = session.scalar(
        select(func.count(Search.query.distinct())).where(Search.owner == owner)
    )
    search = latency([row.elapsed_ms for row in rows])
    responses = latency([row.response_ms for row in rows if row.response_ms is not None])
    return Stats(**search.model_dump(), unique_queries=unique or 0, response_ms=responses)


def clear_history(session: Session, owner: str) -> int:
    result = session.connection().execute(delete(Search).where(Search.owner == owner))
    session.commit()
    return result.rowcount
