import os
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from secrets import compare_digest
from typing import Annotated

import jwt
from fastapi import Depends, HTTPException, Request
from fastapi.security import OAuth2PasswordBearer

from .schemas import Token

oauth2 = OAuth2PasswordBearer(tokenUrl="token")
LIFETIME = 1800


@dataclass(frozen=True)
class Credentials:
    user: str
    password: str = field(repr=False)
    secret: str = field(repr=False)

    @classmethod
    def from_env(cls) -> "Credentials":
        values = cls(os.environ["WIKI_USER"], os.environ["WIKI_PASSWORD"], os.environ["JWT_SECRET"])
        if not values.user.strip() or len(values.user) > 128:
            raise ValueError("WIKI_USER must contain 1–128 characters")
        if len(values.password.strip()) < 12 or len(values.secret.strip()) < 32:
            raise ValueError("Set WIKI_PASSWORD (12+ characters) and JWT_SECRET (32+ characters)")
        return values

    def issue(self, username: str, password: str) -> Token:
        valid_user = compare_digest(self.user.encode(), username.encode())
        valid_password = compare_digest(self.password.encode(), password.encode())
        if not (valid_user and valid_password):
            raise unauthorized()
        now = datetime.now(UTC)
        token = jwt.encode(
            {"sub": self.user, "iat": now, "exp": now + timedelta(seconds=LIFETIME)},
            self.secret,
            algorithm="HS256",
        )
        return Token(access_token=token, expires_in=LIFETIME)


def unauthorized() -> HTTPException:
    return HTTPException(
        401, "Неверные учётные данные или токен", headers={"WWW-Authenticate": "Bearer"}
    )


def current_user(request: Request, token: Annotated[str, Depends(oauth2)]) -> str:
    credentials: Credentials = request.app.state.credentials
    try:
        claims = jwt.decode(
            token,
            credentials.secret,
            algorithms=["HS256"],
            options={"require": ["sub", "exp", "iat"]},
        )
    except jwt.InvalidTokenError as exc:
        raise unauthorized() from exc
    if claims["sub"] != credentials.user:
        raise unauthorized()
    return credentials.user
