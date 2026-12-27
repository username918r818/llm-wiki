from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from .auth import Credentials
from .database import engine_from_env
from .retrieval import SearchIndex
from .routes import private, public
from .timing import ResponseTiming


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    app.state.credentials = Credentials.from_env()
    app.state.index = SearchIndex()
    engine = engine_from_env()
    app.state.engine = engine
    try:
        yield
    finally:
        engine.dispose()


app = FastAPI(
    title="LLM Wiki · поиск по документации Python",
    version="1.0.0",
    description=(
        "Введите логин и пароль через Authorize. Отправьте английский вопрос в "
        "POST /forward. История, статистика и удаление доступны владельцу токена."
    ),
    lifespan=lifespan,
)
app.add_middleware(ResponseTiming)
app.include_router(public)
app.include_router(private)
