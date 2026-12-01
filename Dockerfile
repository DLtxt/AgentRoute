FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /srv

# The ML stack is opt-in. It roughly triples the image, and only the old
# classifier (python -m app.classifier.*) uses it -- the gateway does not.
#   docker compose build --build-arg INSTALL_ML=true
ARG INSTALL_ML=false

# Dependencies first, so application edits don't invalidate the layer.
COPY requirements.txt requirements-ml.txt ./
RUN pip install --no-cache-dir -r requirements.txt && \
    if [ "$INSTALL_ML" = "true" ]; then \
        pip install --no-cache-dir -r requirements-ml.txt; \
    fi

# The embedding model is part of the image (about 65 MB), not fetched when a
# replica starts: startup needs no route to Hugging Face, and every replica
# runs the identical model. lazy_load downloads the files without loading
# them, which keeps the emulated arm64 build fast. EMBEDDING_LOCAL_ONLY then
# makes a missing model fail at startup rather than quietly download.
# /opt, not /srv/models: Compose mounts a host directory over the latter.
ARG EMBEDDING_MODEL=BAAI/bge-small-en-v1.5
ENV EMBEDDING_MODEL=${EMBEDDING_MODEL} \
    EMBEDDING_CACHE_DIR=/opt/models/fastembed
RUN python -c "import os; from fastembed import TextEmbedding; \
TextEmbedding(os.environ['EMBEDDING_MODEL'], cache_dir=os.environ['EMBEDDING_CACHE_DIR'], lazy_load=True)"
ENV EMBEDDING_LOCAL_ONLY=true

COPY app ./app

EXPOSE 8000

# Liveness is checked by the orchestrator, not by Docker, in every environment
# that matters. Kept here so `docker compose ps` is informative locally. The
# start period covers loading the embedding model.
HEALTHCHECK --interval=10s --timeout=3s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/healthz').status==200 else 1)"

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
