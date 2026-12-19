FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    API_REQUIRE_AUTH=true \
    RAG_PROVIDER=bedrock \
    RAG_DATA_DIR=/var/lib/agriculture-rag \
    RAG_LOG_DIR=/tmp/agriculture-rag/logs \
    GA_RAG_TRACE_DIR=/tmp/agriculture-rag/traces \
    AGENT_MEMORY_DB=/var/lib/agriculture-rag/agent-memory.sqlite3

WORKDIR /app
COPY requirements ./requirements
ARG RUNTIME_PROFILE=runtime
RUN case "$RUNTIME_PROFILE" in runtime|local) ;; *) exit 2 ;; esac && \
    pip install --no-cache-dir --require-hashes -r "requirements/$RUNTIME_PROFILE.lock"

RUN apt-get update && apt-get install -y --no-install-recommends libexpat1 libgomp1 && rm -rf /var/lib/apt/lists/*

RUN useradd --create-home --uid 10001 appuser && \
    mkdir -p /var/lib/agriculture-rag && chown appuser:appuser /var/lib/agriculture-rag

COPY --chown=appuser:appuser src ./src
COPY --chown=appuser:appuser eval ./eval
COPY scripts/smoke_runtime.py ./scripts/smoke_runtime.py
COPY --chown=appuser:appuser documents ./documents
COPY .env.example .

USER appuser

VOLUME ["/var/lib/agriculture-rag"]
EXPOSE 8000
CMD ["uvicorn", "src.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
