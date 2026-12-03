# Stage 1: Build React + Vite frontend
FROM node:22-slim AS frontend-builder

WORKDIR /build/frontend
COPY frontend/package.json frontend/package-lock.json* ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# Stage 2: Python backend serving API + built frontend/dist
FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    CITELENS_DATA_DIR=/app/data \
    CITELENS_FRONTEND_DIST=/app/frontend/dist

WORKDIR /app

# Create non-root user
RUN groupadd --system appuser \
    && useradd --system --gid appuser --create-home appuser \
    && mkdir -p /app/data /app/frontend/dist \
    && chown -R appuser:appuser /app

# Install backend package
COPY backend/pyproject.toml /app/backend/pyproject.toml
COPY backend/src /app/backend/src
RUN pip install --no-cache-dir /app/backend

# Copy built frontend static bundle
COPY --from=frontend-builder --chown=appuser:appuser /build/frontend/dist /app/frontend/dist

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=3)" || exit 1

CMD ["uvicorn", "citelens.main:app", "--host", "0.0.0.0", "--port", "8000"]
