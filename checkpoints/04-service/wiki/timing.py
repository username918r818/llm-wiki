"""Measure /forward through the last response body sent by the application."""

import logging
from time import perf_counter

from sqlalchemy.exc import SQLAlchemyError
from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from .service import save_response_time

logger = logging.getLogger(__name__)


class ResponseTiming:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["method"] != "POST":
            await self.app(scope, receive, send)
            return

        started = perf_counter()
        request = Request(scope)
        status = 0

        async def timed_send(message: Message) -> None:
            nonlocal status
            await send(message)
            if message["type"] == "http.response.start":
                status = message["status"]
            if message["type"] != "http.response.body" or message.get("more_body", False):
                return
            # Only /forward sets this key, after committing the original search.
            key = getattr(request.state, "completed_search", None)
            if status == 200 and key is not None:
                duration = (perf_counter() - started) * 1000
                try:
                    await run_in_threadpool(
                        save_response_time,
                        request.app.state.engine,
                        key[0],
                        key[1],
                        key[2],
                        duration,
                    )
                except SQLAlchemyError:
                    logger.exception("Could not save response time for search %s", key[0])

        await self.app(scope, receive, timed_send)
