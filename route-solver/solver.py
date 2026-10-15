from dataclasses import dataclass, field
from enum import Enum

from ortools.constraint_solver import pywrapcp, routing_enums_pb2

DEFAULT_MAX_DURATION = 8 * 3600


class SolveStatus(Enum):
    SUCCESS = "SUCCESS"
    NO_SOLUTION = "NO_SOLUTION"
    TIMEOUT = "TIMEOUT"


class StopType(Enum):
    PICKUP = "PICKUP"
    DELIVERY = "DELIVERY"


@dataclass
class Job:
    id: str
    pickup_index: int
    delivery_index: int
    demand: int = 1


@dataclass
class Stop:
    index: int
    job_id: str
    stop_type: StopType
    cumulative_duration: int


@dataclass
class SolveResult:
    status: SolveStatus
    ordered_stops: list[Stop] = field(default_factory=list)
    total_duration: int = 0


class InvalidSolveRequestError(ValueError):
    """Raised for malformed input — mapped to INVALID_ARGUMENT at the gRPC layer."""


DEFAULT_MAX_MATRIX_SIZE = 200


def _validate_solve_request(
    duration_matrix: list[int],
    matrix_size: int,
    jobs: list[Job],
    max_matrix_size: int,
) -> None:
    if matrix_size < 0:
        raise InvalidSolveRequestError(f"matrix_size must be non-negative, got {matrix_size}")
    if matrix_size > max_matrix_size:
        raise InvalidSolveRequestError(f"matrix_size {matrix_size} exceeds the maximum of {max_matrix_size}")
    if len(duration_matrix) != matrix_size * matrix_size:
        raise InvalidSolveRequestError(
            f"duration_matrix length {len(duration_matrix)} does not match "
            f"matrix_size {matrix_size} (expected {matrix_size * matrix_size})"
        )
    for job in jobs:
        for index, label in ((job.pickup_index, "pickup_index"), (job.delivery_index, "delivery_index")):
            if not (0 <= index < matrix_size):
                raise InvalidSolveRequestError(
                    f"job {job.id!r} {label} {index} is out of range for matrix_size {matrix_size}"
                )
        if job.demand < 0:
            raise InvalidSolveRequestError(f"job {job.id!r} demand must be non-negative, got {job.demand}")
    # OR-Tools visits every node exactly once and node 0 is the driver: a job on node 0 segfaults
    # the process, and a shared or unused node breaks the stop mapping.
    stops = sorted(index for job in jobs for index in (job.pickup_index, job.delivery_index))
    if jobs and stops != list(range(1, matrix_size)):
        raise InvalidSolveRequestError(
            "every node 1..matrix_size-1 must be exactly one pickup or delivery; node 0 is the driver"
        )


def solve_pdp(
    duration_matrix: list[int],
    matrix_size: int,
    jobs: list[Job],
    vehicle_capacity: int = 0,
    max_route_duration: int = 0,
    time_limit_seconds: int = 5,
    max_matrix_size: int = DEFAULT_MAX_MATRIX_SIZE,
) -> SolveResult:
    _validate_solve_request(duration_matrix, matrix_size, jobs, max_matrix_size)

    if not jobs:
        return SolveResult(status=SolveStatus.SUCCESS)

    matrix = _reshape_matrix(duration_matrix, matrix_size)
    horizon = max_route_duration if max_route_duration > 0 else DEFAULT_MAX_DURATION

    manager = pywrapcp.RoutingIndexManager(matrix_size, 1, 0)
    routing = pywrapcp.RoutingModel(manager)

    transit_cb_index = routing.RegisterTransitMatrix(matrix)
    routing.SetArcCostEvaluatorOfAllVehicles(transit_cb_index)

    routing.AddDimension(transit_cb_index, 0, horizon, True, "Duration")
    duration_dim = routing.GetDimensionOrDie("Duration")

    solver = routing.solver()
    for job in jobs:
        pickup_node = manager.NodeToIndex(job.pickup_index)
        delivery_node = manager.NodeToIndex(job.delivery_index)
        routing.AddPickupAndDelivery(pickup_node, delivery_node)
        solver.Add(
            duration_dim.CumulVar(pickup_node) <= duration_dim.CumulVar(delivery_node)
        )

    if vehicle_capacity > 0:
        demand_cb_index = _register_demand_vector(routing, jobs, matrix_size)
        routing.AddDimensionWithVehicleCapacity(
            demand_cb_index, 0, [vehicle_capacity], True, "Capacity"
        )

    params = _build_search_params(time_limit_seconds)
    assignment = routing.SolveWithParameters(params)

    if assignment is None:
        if routing.status() == routing_enums_pb2.RoutingSearchStatus.ROUTING_FAIL_TIMEOUT:
            return SolveResult(status=SolveStatus.TIMEOUT)
        return SolveResult(status=SolveStatus.NO_SOLUTION)

    return _extract_solution(manager, routing, assignment, duration_dim, jobs)


def _reshape_matrix(flat: list[int], n: int) -> list[list[int]]:
    # Column 0 zeroed: the route ends at the last stop, not back at the driver's start.
    return [[0] + flat[i * n + 1 : (i + 1) * n] for i in range(n)]


def _register_demand_vector(routing: pywrapcp.RoutingModel, jobs: list[Job], matrix_size: int) -> int:
    demands = [0] * matrix_size
    for job in jobs:
        demands[job.pickup_index] += job.demand
        demands[job.delivery_index] -= job.demand

    return routing.RegisterUnaryTransitVector(demands)


def _build_search_params(time_limit_seconds: int):
    params = pywrapcp.DefaultRoutingSearchParameters()
    params.first_solution_strategy = (
        routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    )
    params.local_search_metaheuristic = (
        routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    )
    params.time_limit.seconds = time_limit_seconds
    return params


def _extract_solution(
    manager: pywrapcp.RoutingIndexManager,
    routing: pywrapcp.RoutingModel,
    assignment,
    duration_dim,
    jobs: list[Job],
) -> SolveResult:
    stop_map: dict[int, tuple[str, StopType]] = {}
    for job in jobs:
        stop_map[job.pickup_index] = (job.id, StopType.PICKUP)
        stop_map[job.delivery_index] = (job.id, StopType.DELIVERY)

    stops: list[Stop] = []
    index = routing.Start(0)

    while not routing.IsEnd(index):
        node = manager.IndexToNode(index)
        if node != 0:
            job_id, stop_type = stop_map[node]
            cumul = assignment.Value(duration_dim.CumulVar(index))
            stops.append(Stop(index=node, job_id=job_id, stop_type=stop_type, cumulative_duration=cumul))
        index = assignment.Value(routing.NextVar(index))

    total = assignment.Value(duration_dim.CumulVar(index))
    return SolveResult(status=SolveStatus.SUCCESS, ordered_stops=stops, total_duration=total)
