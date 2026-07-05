import json
import logging
import signal
import sys
from concurrent import futures
from datetime import datetime, timezone

import grpc
from grpc_health.v1 import health, health_pb2, health_pb2_grpc

import config
from generated import solver_pb2, solver_pb2_grpc
from solver import Job, SolveStatus, StopType, solve_pdp

_STATUS_MAP = {
    SolveStatus.SUCCESS: solver_pb2.SUCCESS,
    SolveStatus.NO_SOLUTION: solver_pb2.NO_SOLUTION,
    SolveStatus.TIMEOUT: solver_pb2.TIMEOUT,
}

_STOP_TYPE_MAP = {
    StopType.PICKUP: solver_pb2.PICKUP,
    StopType.DELIVERY: solver_pb2.DELIVERY,
}


def _setup_logging() -> None:
    level = getattr(logging, config.LOG_LEVEL.upper(), logging.INFO)

    class JsonFormatter(logging.Formatter):
        def format(self, record: logging.LogRecord) -> str:
            entry = {
                "time": datetime.fromtimestamp(record.created, timezone.utc).isoformat(timespec="milliseconds"),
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

        capacity = request.vehicle_capacity if request.HasField("vehicle_capacity") else 0
        max_duration = request.max_route_duration if request.HasField("max_route_duration") else 0

        log.info("solving pdp: jobs=%d matrix_size=%d", len(jobs), request.matrix_size)

        result = solve_pdp(
            duration_matrix=list(request.duration_matrix),
            matrix_size=request.matrix_size,
            jobs=jobs,
            vehicle_capacity=capacity,
            max_route_duration=max_duration,
            time_limit_seconds=config.SOLVER_TIME_LIMIT_SECONDS,
        )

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
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=config.MAX_WORKERS))
    solver_pb2_grpc.add_RouteSolverServicer_to_server(RouteSolverServicer(), server)
    health_servicer = health.HealthServicer()
    health_pb2_grpc.add_HealthServicer_to_server(health_servicer, server)
    health_servicer.set("", health_pb2.HealthCheckResponse.SERVING)
    server.add_insecure_port(f"[::]:{config.GRPC_PORT}")
    server.start()
    log.info("server started: port=%d", config.GRPC_PORT)

    stop_event = [False]

    def _shutdown(signum, frame):
        log.info("shutting down: signal=%d", signum)
        server.stop(grace=5)
        stop_event[0] = True

    signal.signal(signal.SIGTERM, _shutdown)
    signal.signal(signal.SIGINT, _shutdown)
    server.wait_for_termination()


if __name__ == "__main__":
    serve()
