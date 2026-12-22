# Cloud Run backend. Differences to ../backend.Dockerfile:
#   - the BM25 model is baked in, so a cold start does not download it
#   - runs as a non-root user
#
# Build context is the repo root:
#   docker build -f google-cloud/backend.Dockerfile -t backend .

FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    FASTEMBED_CACHE_PATH=/opt/fastembed

WORKDIR /app

RUN apt-get update \
 && apt-get install -y --no-install-recommends libgomp1 ca-certificates \
 && rm -rf /var/lib/apt/lists/*

COPY requirements-backend.txt ./requirements.txt
RUN pip install -r requirements.txt

RUN useradd --create-home --uid 1001 appuser \
 && mkdir -p /opt/fastembed /app/scripts \
 && chown appuser /opt/fastembed /app/scripts
USER appuser
RUN python -c "from fastembed import SparseTextEmbedding; SparseTextEmbedding('Qdrant/bm25')"

COPY app ./app

# Cloud Run overrides PORT at runtime.
ENV PORT=8080
EXPOSE 8080
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT}"]
