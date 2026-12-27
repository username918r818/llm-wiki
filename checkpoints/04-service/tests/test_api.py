import json
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import jwt
import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import inspect, text
from sqlalchemy.orm import Session

from wiki import service, timing
from wiki.database import Search, engine_from_env
from wiki.main import app

ROOT = Path(__file__).resolve().parents[1]
USER = "tester"
PASSWORD = "local-test-password"
SECRET = "test-only-signing-key-for-integration-tests"


@pytest.fixture(scope="module")
def api(tmp_path_factory: pytest.TempPathFactory) -> Iterator[TestClient]:
    path = tmp_path_factory.mktemp("db") / "test.sqlite"
    with pytest.MonkeyPatch.context() as env:
        env.setenv("DATABASE_URL", f"sqlite:///{path}")
        env.setenv("WIKI_USER", USER)
        env.setenv("WIKI_PASSWORD", PASSWORD)
        env.setenv("JWT_SECRET", SECRET)
        config = Config(str(ROOT / "alembic.ini"))
        command.upgrade(config, "head")
        with TestClient(app) as client:
            yield client
        command.downgrade(config, "base")
        engine = engine_from_env()
        assert not inspect(engine).has_table("searches")
        engine.dispose()


@pytest.fixture
def auth(api: TestClient) -> dict[str, str]:
    response = api.post("/token", data={"username": USER, "password": PASSWORD})
    assert response.status_code == 200 and response.json()["token_type"] == "bearer"
    headers = {"Authorization": f"Bearer {response.json()['access_token']}"}
    assert api.delete("/history", headers=headers).status_code == 200
    return headers


def test_info_and_docs(api: TestClient) -> None:
    result = api.get("/info")
    assert result.status_code == 200
    assert "MiniLM" in result.json()["model"]
    assert (result.json()["documents"], result.json()["chunks"]) == (29, 871)
    assert api.get("/health").json() == {"status": "ok"}
    assert api.get("/docs").status_code == 200
    schema = api.get("/openapi.json").json()
    assert schema["paths"]["/forward"]["post"]["security"]
    assert schema["paths"]["/history"]["delete"]["security"]


def test_access(api: TestClient) -> None:
    assert api.post("/token", data={"username": USER, "password": "bad"}).status_code == 401
    assert api.post("/forward", json={"query": "hello"}).status_code == 401
    assert api.get("/history").status_code == 401
    assert api.get("/stats").status_code == 401
    assert api.delete("/history").status_code == 401
    now = datetime.now(UTC)
    for sub, expiry, key in [
        (USER, now - timedelta(seconds=5), SECRET),
        ("other", now + timedelta(minutes=5), SECRET),
        (USER, now + timedelta(minutes=5), "unrelated-signing-key-for-testing-123"),
    ]:
        token = jwt.encode({"sub": sub, "iat": now, "exp": expiry}, key, algorithm="HS256")
        response = api.delete("/history", headers={"Authorization": f"Bearer {token}"})
        assert response.status_code == 401


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"query": "   "},
        {"query": "x" * 1001},
        {"query": "bad\x00input"},
        {"query": "json", "top_k": 0},
        {"query": "json", "top_k": 11},
        {"query": "json", "top_k": True},
        {"query": "json", "unknown": 1},
    ],
)
def test_invalid_input(api: TestClient, auth: dict[str, str], body: dict[str, Any]) -> None:
    assert api.post("/forward", json=body, headers=auth).status_code == 422
    assert api.get("/history?limit=0", headers=auth).status_code == 422
    assert api.get("/stats", headers=auth).json()["calls"] == 0


def test_search_history_and_stats(api: TestClient, auth: dict[str, str]) -> None:
    query = "What happens when Path.resolve is called with strict=False?"
    for q in (query, "How to parse JSON?", query):
        r = api.post("/forward", headers=auth, json={"query": q, "top_k": 3})
        assert r.status_code == 200, r.text
    result = r.json()
    hits = result["hits"]
    assert len({hit["doc_id"] for hit in hits}) == 3
    assert hits[0]["doc_id"] == "library/pathlib"
    assert hits[0]["citation"].startswith("https://github.com/python/cpython/blob/")
    assert "#L" in hits[0]["citation"] and hits[0]["excerpt"]
    assert result["elapsed_ms"] > 0
    assert api.get(f"/history/{result['id']}", headers=auth).json()["hits"] == hits
    page = api.get("/history?q=PATH&limit=1&offset=1", headers=auth).json()
    assert page["total"] == 2 and len(page["items"]) == 1
    assert page["items"][0]["id"] < result["id"]
    assert api.get("/history", headers=auth, params={"q": "%"}).json()["total"] == 0
    stats = api.get("/stats", headers=auth).json()
    assert stats["calls"] == 3 and stats["unique_queries"] == 2
    assert 0 < stats["p50_ms"] <= stats["p95_ms"] <= stats["p99_ms"]
    response = stats["response_ms"]
    assert response["calls"] == 3
    for field in ("mean_ms", "p50_ms", "p95_ms", "p99_ms"):
        assert response[field] >= stats[field] > 0
    assert api.delete("/history", headers=auth).json() == {"deleted": 3}
    assert api.get(f"/history/{result['id']}", headers=auth).status_code == 404
    empty = api.get("/stats", headers=auth).json()
    assert empty["p95_ms"] is None
    assert empty["response_ms"]["calls"] == 0
    assert empty["response_ms"]["p99_ms"] is None
    assert api.delete("/history", headers=auth).json() == {"deleted": 0}


def test_history_isolation(api: TestClient, auth: dict[str, str]) -> None:
    with Session(app.state.engine) as session:
        record = Search(owner="other", query="private", model_version="v0", elapsed_ms=2, hits=[])
        session.add(record)
        session.flush()
        other_id = record.id
        session.commit()
    assert api.get(f"/history/{other_id}", headers=auth).status_code == 404
    assert api.get("/history", headers=auth).json()["total"] == 0
    assert api.get("/stats", headers=auth).json()["calls"] == 0
    assert api.delete("/history", headers=auth).json()["deleted"] == 0
    with Session(app.state.engine) as session:
        assert session.get(Search, other_id) is not None


def test_checkpoint_3_rankings(api: TestClient, auth: dict[str, str]) -> None:
    cases = json.loads((ROOT / "tests/reference.json").read_bytes())
    assert len(cases) == 42
    reciprocal_ranks = []
    for case in cases:
        answer = api.post("/forward", json={"query": case["query"], "top_k": 10}, headers=auth)
        assert answer.status_code == 200, answer.text
        pages = [hit["doc_id"] for hit in answer.json()["hits"]]
        assert pages == case["top"], case["query"]
        rank = pages.index(case["target"]) + 1 if case["target"] in pages else 0
        reciprocal_ranks.append(1 / rank if rank else 0)
    assert sum(reciprocal_ranks) / len(cases) == pytest.approx(0.90555556)


def test_response_percentiles(
    api: TestClient, auth: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    # Vary just the ASGI clock so the two timing series cannot be confused.
    clock = iter([1.0, 1.125, 3.0, 3.25, 4.0, 4.75])
    monkeypatch.setattr(timing, "perf_counter", lambda: next(clock))
    for _ in range(3):
        assert api.post("/forward", headers=auth, json={"query": "json.loads"}).status_code == 200
    stats = api.get("/stats", headers=auth).json()
    assert stats["response_ms"] == pytest.approx(
        {"calls": 3, "mean_ms": 375, "p50_ms": 250, "p95_ms": 700, "p99_ms": 740}
    )


def test_legacy_rows_have_no_response_sample(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'old.sqlite'}")
    config = Config(str(ROOT / "alembic.ini"))
    command.upgrade(config, "0001_searches")
    engine = engine_from_env()
    try:
        with engine.begin() as conn:
            conn.execute(
                text(
                    "INSERT INTO searches(owner, created_at, query, "
                    "model_version, elapsed_ms, hits) "
                    "VALUES ('tester', CURRENT_TIMESTAMP, 'legacy', 'v0', 7.5, '[]')"
                )
            )
        command.upgrade(config, "head")
        with Session(engine) as session:
            result = service.stats(session, USER)
            assert result.calls == 1 and result.mean_ms == 7.5
            assert result.response_ms.calls == 0 and result.response_ms.p50_ms is None
        command.downgrade(config, "0001_searches")
        with engine.connect() as conn:
            assert conn.scalar(text("SELECT elapsed_ms FROM searches")) == 7.5
    finally:
        engine.dispose()
