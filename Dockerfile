# Backend image: FastAPI app (api.py) plus ingest.py and the evaluation harness.
#
#   docker build -t rag-study-api .
#   docker run -p 8000:8000 --env-file .env rag-study-api
#
# docker-compose.yml runs it together with Postgres + pgvector and the Next.js frontend.

FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/app/.cache/huggingface

# uv installs the requirements in seconds (pip's resolver is slow on this dependency tree).
RUN pip install "uv>=0.11,<0.12"

# CPU-only PyTorch wheels: several GB smaller than the default CUDA build, and the
# embedding model runs fine on CPU. Build with --build-arg TORCH_BACKEND= for PyPI's default wheels.
ARG TORCH_BACKEND=cpu

# Node.js runs the local (stdio) MCP servers in mcp_servers.json through npx: Tavily, Canvas, Notion.
# Google's Drive and Calendar MCP servers are remote and need nothing here. --build-arg WITH_NODE=0 skips it.
ARG WITH_NODE=1
RUN if [ "$WITH_NODE" = "1" ]; then \
      apt-get update && apt-get install -y --no-install-recommends nodejs npm && rm -rf /var/lib/apt/lists/*; \
    fi

WORKDIR /app

COPY requirements.txt .
RUN uv pip install --system --no-cache ${TORCH_BACKEND:+--torch-backend "$TORCH_BACKEND"} -r requirements.txt

# Download the embedding model at build time, so containers start without network access
# to Hugging Face. Build with --build-arg PRELOAD_MODEL=0 to skip (it is then fetched on first use).
ARG EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
ARG PRELOAD_MODEL=1
ENV EMBEDDING_MODEL=${EMBEDDING_MODEL}
RUN if [ "$PRELOAD_MODEL" = "1" ]; then \
      python -c "from sentence_transformers import SentenceTransformer as S; import os; S(os.environ['EMBEDDING_MODEL'])"; \
    fi

COPY . .

RUN useradd --create-home --uid 1000 app \
    && mkdir -p /app/data /app/.cache \
    && chown -R app:app /app/data /app/.cache
USER app

# Learner model (mastery, review schedule, quiz bank). Mount a volume here to keep it.
ENV LEARNER_DB=/app/data/learner.db
VOLUME ["/app/data"]

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://localhost:{os.getenv(\"PORT\", \"8000\")}/health', timeout=4)"

CMD ["sh", "-c", "uvicorn api:app --host 0.0.0.0 --port ${PORT:-8000}"]
