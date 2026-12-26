# API image for rag-hibrido-pgvector.  Build:  docker build -t rag-hibrido-pgvector .
#
# What is NOT in the image, on purpose:
#   * no secrets: API keys and database passwords come from the environment at run time;
#   * no embedding model: fastembed downloads it (~220 MB) on the first /ask into $FASTEMBED_CACHE_PATH (/models).
#     Mount a volume there to keep it across restarts, or run with RAGH_EMBEDDER=hashing (deterministic, NOT semantic).
#     /health does not need the model.
# The server binds 0.0.0.0 INSIDE the container (that is the only way a published port can reach it). Safety comes from how
# the port is published: bind it to 127.0.0.1 or a private network, never `-p 8000:8000` on an exposed host.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    RAGH_HOST=0.0.0.0 \
    RAGH_PORT=8000 \
    FASTEMBED_CACHE_PATH=/models

RUN useradd --system --uid 10001 --no-create-home --shell /usr/sbin/nologin app \
 && mkdir /models && chown app:app /models

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY ragh ./ragh
USER app
EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=4s --start-period=15s --retries=3 \
  CMD ["python", "-c", "import os,sys,urllib.request; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:%s/health' % os.environ.get('RAGH_PORT','8000'), timeout=3).status == 200 else 1)"]

CMD ["python", "-m", "ragh", "serve"]
