from typing import Annotated, cast

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi import Query as QueryParam
from fastapi.security import OAuth2PasswordRequestForm
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from . import service
from .auth import Credentials, current_user
from .database import Search, get_session
from .retrieval import MODEL, SearchIndex
from .schemas import Deletion, Error, Health, History, Info, Prediction, Query, Stats, Token

Database = Annotated[Session, Depends(get_session)]
User = Annotated[str, Depends(current_user)]
public = APIRouter()
private = APIRouter(responses={401: {"model": Error, "description": "Требуется действующий JWT"}})


def get_index(request: Request) -> SearchIndex:
    return cast(SearchIndex, request.app.state.index)


Index = Annotated[SearchIndex, Depends(get_index)]


@public.get("/info", tags=["Сервис"], summary="Задача, модель и размер корпуса")
def info(index: Index) -> Info:
    return Info(
        purpose="Поиск по английской документации CPython с цитатами и ссылками на исходники.",
        model=MODEL,
        model_version=index.version,
        documents=len(index.groups),
        chunks=len(index.passages),
    )


@public.get(
    "/health",
    tags=["Сервис"],
    summary="Готовность БД и поискового индекса",
    responses={503: {"model": Error, "description": "История недоступна"}},
)
def health(session: Database, index: Index) -> Health:
    try:
        session.execute(select(Search.id).limit(1))
    except SQLAlchemyError as exc:
        raise HTTPException(503, "База данных недоступна") from exc
    return Health()


@public.post(
    "/token",
    tags=["Доступ"],
    summary="Получить JWT на 30 минут",
    responses={401: {"model": Error, "description": "Ошибка входа"}},
)
def login(request: Request, credentials: Annotated[OAuth2PasswordRequestForm, Depends()]) -> Token:
    """Введите WIKI_USER и WIKI_PASSWORD в полях username и password формы OAuth2."""
    account: Credentials = request.app.state.credentials
    return account.issue(credentials.username, credentials.password)


@private.post("/forward", tags=["Поиск"], summary="Найти страницы CPython по вопросу")
def forward(
    request: Request, data: Query, user: User, session: Database, index: Index
) -> Prediction:
    """Возвращает до top_k разных страниц и записывает результат в историю текущего пользователя."""
    result = service.predict(index, session, user, data)
    request.state.completed_search = (result.id, user, result.created_at)
    return result


@private.get("/history", tags=["История"], summary="Свои запросы от новых к старым")
def history(
    user: User,
    session: Database,
    q: Annotated[str | None, QueryParam(max_length=1000, description="Подстрока запроса")] = None,
    offset: Annotated[int, QueryParam(ge=0)] = 0,
    limit: Annotated[int, QueryParam(ge=1, le=100)] = 20,
) -> History:
    return service.history(session, user, q, offset, limit)


@private.get(
    "/history/{search_id}",
    tags=["История"],
    summary="Получить сохранённый результат",
    responses={404: {"model": Error, "description": "Запись не найдена"}},
)
def get_result(search_id: int, user: User, session: Database) -> Prediction:
    record = session.scalar(select(Search).where(Search.owner == user, Search.id == search_id))
    if record is None:
        raise HTTPException(404, "Запись не найдена")
    return Prediction.model_validate(record)


@private.delete("/history", tags=["История"], summary="Очистить свою историю и статистику")
def clear_history(user: User, session: Database) -> Deletion:
    return Deletion(deleted=service.clear_history(session, user))


@private.get("/stats", tags=["История"], summary="Статистика успешных запросов пользователя")
def stats(user: User, session: Database) -> Stats:
    """В response_ms — время успешных POST /forward до отправки последней части ответа.
    Поля верхнего уровня содержат время поиска модели. Оба замера в миллисекундах.
    """
    return service.stats(session, user)
