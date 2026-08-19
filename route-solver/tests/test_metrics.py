from prometheus_client import REGISTRY

import metrics
import server
from generated import solver_pb2


class _FakeContext:
    def abort(self, code, details):  # mirrors grpc.ServicerContext.abort (raises)
        raise RuntimeError(f"aborted: {code} {details}")


def _sample(name, labels=None):
    return REGISTRY.get_sample_value(name, labels) or 0.0


def _valid_request():
    matrix = [0, 10, 20, 10, 0, 5, 20, 5, 0]
    return solver_pb2.PDPRequest(
        duration_matrix=matrix,
        matrix_size=3,
        jobs=[solver_pb2.Job(id="j1", pickup_index=1, delivery_index=2)],
    )


def test_metrics_are_registered():
    # Histogram registers its _count series at 0.0 on import.
    assert REGISTRY.get_sample_value("route_solver_solve_duration_seconds_count") is not None
    assert metrics.SOLVE_STATUS_TOTAL is not None


def test_solve_observes_duration_and_increments_success():
    servicer = server.RouteSolverServicer()

    before_count = _sample("route_solver_solve_duration_seconds_count")
    before_success = _sample("route_solver_solve_status_total", {"status": "SUCCESS"})

    result = servicer.SolvePDP(_valid_request(), _FakeContext())
    assert result.status == solver_pb2.SUCCESS

    assert _sample("route_solver_solve_duration_seconds_count") == before_count + 1
    assert _sample("route_solver_solve_status_total", {"status": "SUCCESS"}) == before_success + 1


def test_invalid_request_increments_invalid_argument():
    servicer = server.RouteSolverServicer()

    before = _sample("route_solver_solve_status_total", {"status": "INVALID_ARGUMENT"})
    before_count = _sample("route_solver_solve_duration_seconds_count")

    bad = solver_pb2.PDPRequest(duration_matrix=[1, 2, 3, 4], matrix_size=3)
    try:
        servicer.SolvePDP(bad, _FakeContext())
    except RuntimeError:
        pass  # _FakeContext.abort raises, as grpc's does

    assert _sample("route_solver_solve_status_total", {"status": "INVALID_ARGUMENT"}) == before + 1
    # Duration is observed even on the failure path (finally block).
    assert _sample("route_solver_solve_duration_seconds_count") == before_count + 1
