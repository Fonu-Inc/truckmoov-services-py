FROM python:3.12-slim@sha256:5e2bdb1b0d542d5039cffb8181c65930093949194a65c365dfb1b0fe13a4fa5b

WORKDIR /app

# PaddleOCR draws on libgl and libglib at runtime; without them the model loads
# and then fails on the first page it is given. No upgrade: the base digest is
# pinned, and an unpinned upgrade makes two builds of one commit differ.
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 && \
    rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY server.py config.py extraction.py ocr.py auth.py metrics.py ./

# Models baked in at build: PaddleOCR downloads them into $HOME/.paddleocr, and
# in the cluster the container has no route out and no writable home. The first
# request after a rollout would otherwise wait on a download that never comes.
# This step is why the image is large; it is also why startup is ~10 s rather
# than the minutes a cold download takes.
ENV HOME=/app
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
RUN python -c "from ocr import _reader; _reader()"

ARG APP_USER=deploy
RUN useradd -r -u 1001 -s /sbin/nologin ${APP_USER} && chown -R ${APP_USER}:${APP_USER} /app
USER ${APP_USER}

# A read-only root filesystem is supported: the models in /app/.paddleocr are
# only ever read, and the process writes nothing except /tmp. Mount an
# emptyDir/tmpfs at /tmp and pass --read-only.
EXPOSE 3006

# The server answers /health with 503 until the model is loaded, so the probe
# tolerates a cold start. Measured warmup on a 2-CPU slice is ~7-10 s; the
# 60 s start period leaves room for a slow node.
HEALTHCHECK --interval=10s --timeout=5s --start-period=60s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:3006/health').read()"]

ENTRYPOINT ["python", "server.py"]
