FROM python:3.13-slim

COPY --from=ghcr.io/astral-sh/uv:0.12.5 /uv /uvx /bin/
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
RUN uv sync --locked --no-dev
COPY scripts/download_model.py ./scripts/download_model.py
RUN uv run --no-sync python scripts/download_model.py \
    && useradd --system --uid 10001 --home-dir /app aegis \
    && chown -R aegis:aegis /app
USER aegis
EXPOSE 8000
CMD ["/app/.venv/bin/uvicorn", "aegis.adapters.http:app", "--host", "0.0.0.0", "--port", "8000"]
