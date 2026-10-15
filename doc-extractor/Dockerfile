FROM python:3.12-slim@sha256:2c941e860699f878900b0edc2403613c234d4b32eda3cc9fa7036991a2a63c4a

WORKDIR /app

# PaddleOCR draws on libgl and libglib at runtime; without them the model loads
# and then fails on the first page it is given.
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 && \
    rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY server.py config.py extraction.py ocr.py metrics.py ./

# Models baked in at build: the runtime user has no writable home to download to.
ENV HOME=/app
RUN python -c "from ocr import _reader; _reader()"

ARG APP_USER=deploy
RUN useradd -r -u 1001 -s /sbin/nologin ${APP_USER} && chown -R ${APP_USER}:${APP_USER} /app
USER ${APP_USER}

EXPOSE 3006

HEALTHCHECK --interval=10s --timeout=5s --start-period=60s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:3006/health').read()"]

ENTRYPOINT ["python", "server.py"]
