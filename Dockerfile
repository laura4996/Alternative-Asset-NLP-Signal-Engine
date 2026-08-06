# ─── Build stage ────────────────────────────────────────
FROM python:3.12-slim AS builder

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

COPY pyproject.toml ./

RUN pip install --upgrade pip && \
    pip install uv && \
    uv venv /opt/venv && \
    . /opt/venv/bin/activate && \
    uv pip install --no-cache-dir ".[dev]"

# ─── Runtime stage ──────────────────────────────────────
FROM python:3.12-slim AS runtime

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH"

COPY --from=builder /opt/venv /opt/venv

COPY src/ ./src/
COPY alembic/ ./alembic/
COPY alembic.ini ./

RUN useradd -m -u 1000 aaip && \
    mkdir -p /app/logs && \
    chown -R aaip:aaip /app

USER aaip

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"

CMD ["uvicorn", "aaip.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "4"]
