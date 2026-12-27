# ЧП4 · Поиск по документации CPython

## Запуск

В каталоге `04-service` выполните команды ниже. Нужны Docker Compose v2 и OpenSSL.
Секреты в `.env` создаются один раз. При первой сборке Docker скачает веса MiniLM (около 91 МБ).

```bash
(
  umask 077
  if [ ! -f .env ]; then
    {
      echo 'WIKI_USER=reader'
      echo "WIKI_PASSWORD=$(openssl rand -hex 16)"
      echo "JWT_SECRET=$(openssl rand -hex 32)"
      echo "POSTGRES_PASSWORD=$(openssl rand -hex 24)"
    } > .env
  fi
)
docker compose up -d --build --wait
```

Откройте [Swagger UI](http://127.0.0.1:18084/docs), нажмите **Authorize** и введите `WIKI_USER` и `WIKI_PASSWORD` из `.env`.

## Пример запроса

В том же каталоге получите JWT и отправьте вопрос. Для чтения токена из JSON нужен Python 3.

```bash
. ./.env
API="http://127.0.0.1:${WIKI_PORT:-18084}"
TOKEN=$(curl -fsS "$API/token" \
  --data-urlencode "username=$WIKI_USER" \
  --data-urlencode "password=$WIKI_PASSWORD" | \
  python3 -c 'import json, sys; print(json.load(sys.stdin)["access_token"])')

curl -fsS "$API/forward" -H "Authorization: Bearer $TOKEN" \
  -H 'Content-Type: application/json' \
  -d '{"query":"How can I open a sqlite3 connection?","top_k":3}' | python3 -m json.tool
```

В ответе будут три страницы со ссылками на исходники. Первый результат — `library/sqlite3:0008` про `connect()`.
