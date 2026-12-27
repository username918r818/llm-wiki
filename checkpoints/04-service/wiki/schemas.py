from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints


class Query(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: Annotated[
        str,
        StringConstraints(
            strip_whitespace=True, min_length=1, max_length=1000, pattern=r"^[^\x00]+$"
        ),
        Field(description="Вопрос на английском", examples=["How do I read a JSON file?"]),
    ]
    top_k: int = Field(default=3, ge=1, le=10, strict=True, description="Число разных страниц")


class Hit(BaseModel):
    doc_id: str
    chunk_id: str
    score: float = Field(allow_inf_nan=False, description="Оценка ранжирования MiniLM + MLP")
    excerpt: str
    citation: str = Field(description="Ссылка на точные строки версии документации CPython")


class Prediction(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    created_at: datetime
    query: str
    model_version: str
    elapsed_ms: float = Field(description="Время поиска до записи результата в БД, мс")
    hits: list[Hit]


class History(BaseModel):
    total: int
    items: list[Prediction]


class Latency(BaseModel):
    calls: int
    mean_ms: float | None
    p50_ms: float | None
    p95_ms: float | None
    p99_ms: float | None


class Stats(Latency):
    unique_queries: int
    response_ms: Latency = Field(
        description="Серверное время POST /forward, включая авторизацию, запись и выдачу ответа"
    )


class Deletion(BaseModel):
    deleted: int


class Token(BaseModel):
    access_token: str
    token_type: Literal["bearer"] = "bearer"
    expires_in: int


class Info(BaseModel):
    purpose: str
    model: str
    model_version: str
    documents: int
    chunks: int


class Health(BaseModel):
    status: Literal["ok"] = "ok"


class Error(BaseModel):
    detail: str
