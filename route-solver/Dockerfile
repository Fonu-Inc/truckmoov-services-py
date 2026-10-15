FROM python:3.12-slim@sha256:2c941e860699f878900b0edc2403613c234d4b32eda3cc9fa7036991a2a63c4a AS builder

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends curl && \
    rm -rf /var/lib/apt/lists/*

ARG GRPC_HEALTH_PROBE_VERSION=v0.4.28
ARG TARGETARCH
RUN curl -fsSL \
    https://github.com/grpc-ecosystem/grpc-health-probe/releases/download/${GRPC_HEALTH_PROBE_VERSION}/grpc_health_probe-linux-${TARGETARCH} \
    -o /usr/local/bin/grpc_health_probe && \
    chmod +x /usr/local/bin/grpc_health_probe

COPY requirements.lock .
RUN pip install --no-cache-dir --prefix=/install --require-hashes -r requirements.lock

COPY proto/ proto/
COPY generated/ generated/
RUN PYTHONPATH=/install/lib/python3.12/site-packages python -m grpc_tools.protoc \
    -I proto \
    --python_out=generated \
    --grpc_python_out=generated \
    proto/solver.proto && \
    sed -i 's/^import solver_pb2/from generated import solver_pb2/' generated/solver_pb2_grpc.py


FROM python:3.12-slim@sha256:2c941e860699f878900b0edc2403613c234d4b32eda3cc9fa7036991a2a63c4a

WORKDIR /app

COPY --from=builder /usr/local/bin/grpc_health_probe /usr/local/bin/grpc_health_probe
COPY --from=builder /install /usr/local
COPY --from=builder /app/generated/ generated/

COPY server.py config.py solver.py metrics.py ./

ARG APP_USER=deploy
RUN useradd -r -u 1001 -s /sbin/nologin ${APP_USER} && chown -R ${APP_USER}:${APP_USER} /app
USER ${APP_USER}

EXPOSE 50051

HEALTHCHECK --interval=10s --timeout=5s --start-period=15s --retries=3 \
    CMD ["grpc_health_probe", "-addr=:50051"]

ENTRYPOINT ["python", "server.py"]
