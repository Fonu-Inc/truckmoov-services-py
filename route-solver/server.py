import hmac
import json
import logging
import signal
import sys
import time
from concurrent import futures
from datetime import UTC, datetime
from pathlib import Path

import grpc
from grpc_health.v1 import health, health_pb2, health_pb2_grpc
from prometheus_client import start_http_server

import config
import metrics
from generated import solver_pb2, solver_pb2_grpc
from solver import (
    InvalidSolveRequestError,
    Job,
    Precedence,
    SolveStatus,
    StopType,
    Visit,
    solve_pdp,
)

_STATUS_MAP = {
    SolveStatus.SUCCESS: solver_pb2.SUCCESS,
    SolveStatus.NO_SOLUTION: solver_pb2.NO_SOLUTION,
    SolveStatus.TIMEOUT: solver_pb2.TIMEOUT,
}

_STOP_TYPE_MAP = {
    StopType.PICKUP: solver_pb2.PICKUP,
    StopType.DELIVERY: solver_pb2.DELIVERY,
    StopType.VISIT: solver_pb2.VISIT,
}


def _setup_logging() -> None:
    level = getattr(logging, config.LOG_LEVEL.upper(), logging.INFO)

    class JsonFormatter(logging.Formatter):
        def format(self, record: logging.LogRecord) -> str:
            entry = {
                "time": datetime.fromtimestamp(record.created, UTC).isoformat(timespec="milliseconds"),
                "level": record.levelname,
                "msg": record.getMessage(),
                "service": "route-solver-service",
                "logger": record.name,
            }
            if record.exc_info:
                entry["stack"] = self.formatException(record.exc_info)
            return json.dumps(entry)

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    logging.root.setLevel(level)
    logging.root.handlers = [handler]


log = logging.getLogger(__name__)

_HEALTH_METHOD_PREFIX = "/grpc.health.v1.Health/"


class AuthInterceptor(grpc.ServerInterceptor):
    """Checks a shared-secret bearer token on every call except Health.

    Fails closed: when ``token`` is unset, every non-Health RPC is rejected
    unless ``auth_optional`` is True, in which case requests are allowed with a
    loud warning (rollout-only opt-out). See config.AUTH_OPTIONAL.
    """

    def __init__(self, token: str, auth_optional: bool = False):
        self._token = token
        self._auth_optional = auth_optional
        self._warned_unconfigured = False

        def _reject(_ignored_request, context):
            context.abort(grpc.StatusCode.UNAUTHENTICATED, "missing or invalid authorization")

        self._reject_unary_unary = grpc.unary_unary_rpc_method_handler(_reject)

    def intercept_service(self, continuation, handler_call_details):
        if handler_call_details.method.startswith(_HEALTH_METHOD_PREFIX):
            return continuation(handler_call_details)

        if not self._token:
            if not self._auth_optional:
                # Fail closed: token unset and no explicit opt-out.
                return self._reject_unary_unary
            if not self._warned_unconfigured:
                log.warning(
                    "route_solver_auth_disabled: ROUTE_SOLVER_AUTH_TOKEN is unset and "
                    "AUTH_OPTIONAL=true — accepting ALL requests without authentication. "
                    "This is a rollout-only opt-out; set the token (identically) on this "
                    "service and on dispatch, then remove AUTH_OPTIONAL."
                )
                self._warned_unconfigured = True
            return continuation(handler_call_details)

        metadata = dict(handler_call_details.invocation_metadata or [])
        presented = metadata.get("authorization", "")
        if not hmac.compare_digest(presented.encode(), f"Bearer {self._token}".encode()):
            return self._reject_unary_unary

        return continuation(handler_call_details)


class RouteSolverServicer(solver_pb2_grpc.RouteSolverServicer):
    def SolvePDP(self, request, context):
        jobs = [
            Job(
                id=j.id,
                pickup_index=j.pickup_index,
                delivery_index=j.delivery_index,
                demand=j.demand if j.HasField("demand") else 1,
            )
            for j in request.jobs
        ]

        visits = [Visit(id=v.id, index=v.index) for v in request.visits]
        precedences = [Precedence(before_index=p.before_index, after_index=p.after_index) for p in request.precedences]
        capacity = request.vehicle_capacity if request.HasField("vehicle_capacity") else 0
        max_duration = request.max_route_duration if request.HasField("max_route_duration") else 0

        log.info(
            "solving pdp: jobs=%d visits=%d precedences=%d matrix_size=%d",
            len(jobs), len(visits), len(precedences), request.matrix_size,
        )

        start = time.perf_counter()
        try:
            result = solve_pdp(
                duration_matrix=list(request.duration_matrix),
                matrix_size=request.matrix_size,
                jobs=jobs,
                vehicle_capacity=capacity,
                max_route_duration=max_duration,
                time_limit_seconds=config.SOLVER_TIME_LIMIT_SECONDS,
                max_matrix_size=config.MAX_MATRIX_SIZE,
                visits=visits,
                precedences=precedences,
            )
        except InvalidSolveRequestError as err:
            metrics.SOLVE_STATUS_TOTAL.labels(status="INVALID_ARGUMENT").inc()
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(err))
        finally:
            metrics.SOLVE_DURATION_SECONDS.observe(time.perf_counter() - start)

        metrics.SOLVE_STATUS_TOTAL.labels(status=result.status.value).inc()
        log.info("solve complete: status=%s total_duration=%d", result.status.value, result.total_duration)

        return solver_pb2.PDPSolution(
            ordered_stops=[
                solver_pb2.Stop(
                    index=s.index,
                    job_id=s.job_id,
                    stop_type=_STOP_TYPE_MAP[s.stop_type],
                    cumulative_duration=s.cumulative_duration,
                )
                for s in result.ordered_stops
            ],
            total_duration=result.total_duration,
            status=_STATUS_MAP[result.status],
        )

    def Health(self, request, context):
        return solver_pb2.HealthResponse(status="SERVING")


def serve() -> None:
    _setup_logging()

    if not config.ROUTE_SOLVER_AUTH_TOKEN and not config.AUTH_OPTIONAL:
        log.error(
            "route_solver_auth_unconfigured: ROUTE_SOLVER_AUTH_TOKEN is unset. Refusing to "
            "start. Set the token (identically) on this service and on dispatch, or set "
            "AUTH_OPTIONAL=true to explicitly run without authentication (rollout only)."
        )
        raise SystemExit(1)

    server = grpc.server(
        futures.ThreadPoolExecutor(max_workers=config.MAX_WORKERS),
        interceptors=[AuthInterceptor(config.ROUTE_SOLVER_AUTH_TOKEN, config.AUTH_OPTIONAL)],
        options=[
            ("grpc.max_receive_message_length", config.MAX_MESSAGE_LENGTH_BYTES),
            ("grpc.max_send_message_length", config.MAX_MESSAGE_LENGTH_BYTES),
        ],
    )
    solver_pb2_grpc.add_RouteSolverServicer_to_server(RouteSolverServicer(), server)
    health_servicer = health.HealthServicer()
    health_pb2_grpc.add_HealthServicer_to_server(health_servicer, server)
    health_servicer.set("", health_pb2.HealthCheckResponse.SERVING)
    if config.TLS_DIR:
        pair = tuple(Path(config.TLS_DIR, name).read_bytes() for name in ("tls.key", "tls.crt"))
        server.add_secure_port(f"[::]:{config.TLS_PORT}", grpc.ssl_server_credentials([pair]))
    if config.PLAIN_PORT_OPEN:
        server.add_insecure_port(f"[::]:{config.GRPC_PORT}")
    server.start()
    log.info("server started: port=%d", config.GRPC_PORT)

    start_http_server(config.METRICS_PORT)
    log.info("metrics endpoint started: port=%d", config.METRICS_PORT)

    def _shutdown(signum, frame):
        log.info("shutting down: signal=%d", signum)
        server.stop(grace=5)

    signal.signal(signal.SIGTERM, _shutdown)
    signal.signal(signal.SIGINT, _shutdown)
    server.wait_for_termination()


if __name__ == "__main__":
    serve()
