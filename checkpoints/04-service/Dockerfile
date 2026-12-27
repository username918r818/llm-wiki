FROM python:3.12-slim-bookworm
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
WORKDIR /app
COPY requirements.lock ./
RUN pip install --no-cache-dir --disable-pip-version-check -r requirements.lock
COPY scripts/get_encoder.py scripts/
COPY encoder/ encoder/
RUN python scripts/get_encoder.py
COPY artifacts/ artifacts/
COPY alembic.ini ./
COPY migrations/ migrations/
COPY wiki/ wiki/
USER 10001:10001
EXPOSE 8000
CMD ["sh", "-ec", "alembic upgrade head && exec uvicorn wiki.main:app --host 0.0.0.0 --port 8000"]
