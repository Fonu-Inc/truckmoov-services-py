FROM python:3.12-slim@sha256:5e2bdb1b0d542d5039cffb8181c65930093949194a65c365dfb1b0fe13a4fa5b

WORKDIR /app

# OpenCV and ONNX Runtime draw on libgl, libglib and libgomp at runtime; without them the
# model loads and then fails on the first page it is given.
# The build cache keeps old Debian packages; change the date to fetch current ones.
ARG PATCHED_ON=2026-12-24
RUN apt-get update && apt-get upgrade -y && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 libgomp1 && \
    rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY server.py config.py extraction.py ocr.py metrics.py service_auth.py ./

# Models baked in at build: the runtime user has no writable home to download to.
ENV HOME=/app \
    OMP_NUM_THREADS=2
RUN python -c "from ocr import _build_engine; _build_engine()"

ARG APP_USER=deploy
RUN useradd -r -u 1001 -s /sbin/nologin ${APP_USER} && chown -R ${APP_USER}:${APP_USER} /app
USER ${APP_USER}

EXPOSE 3006

HEALTHCHECK --interval=10s --timeout=5s --start-period=60s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:3006/health').read()"]

ENTRYPOINT ["python", "server.py"]
