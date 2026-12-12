from dataclasses import dataclass, field
from enum import Enum

from ortools.constraint_solver import pywrapcp, routing_enums_pb2


class SolveStatus(Enum):
    SUCCESS = "SUCCESS"
    NO_SOLUTION = "NO_SOLUTION"
    TIMEOUT = "TIMEOUT"


class StopType(Enum):
    PICKUP = "PICKUP"
    DELIVERY = "DELIVERY"
    VISIT = "VISIT"


@dataclass
class Job:
    id: str
    pickup_index: int
    delivery_index: int
    demand: int = 1


@dataclass
class Visit:
    id: str
    index: int


@dataclass
class Precedence:
    before_index: int
    after_index: int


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
    visits: list[Visit],
    precedences: list[Precedence],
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
    for visit in visits:
        if not (0 <= visit.index < matrix_size):
            raise InvalidSolveRequestError(
                f"visit {visit.id!r} index {visit.index} is out of range for matrix_size {matrix_size}"
            )
    for rule in precedences:
        if not (1 <= rule.before_index < matrix_size and 1 <= rule.after_index < matrix_size):
            raise InvalidSolveRequestError(
                f"precedence {rule.before_index}->{rule.after_index} is out of range for matrix_size {matrix_size}"
            )
        if rule.before_index == rule.after_index:
            raise InvalidSolveRequestError(f"precedence {rule.before_index}->{rule.after_index} names one node twice")
    # OR-Tools visits every node exactly once and node 0 is the driver: a job on node 0 segfaults
    # the process, and a shared or unused node breaks the stop mapping.
    stops = sorted(
        [index for job in jobs for index in (job.pickup_index, job.delivery_index)]
        + [visit.index for visit in visits]
    )
    if (jobs or visits) and stops != list(range(1, matrix_size)):
        raise InvalidSolveRequestError(
            "every node 1..matrix_size-1 must be exactly one pickup, delivery or visit; node 0 is the driver"
        )


def solve_pdp(
    duration_matrix: list[int],
    matrix_size: int,
    jobs: list[Job],
    vehicle_capacity: int = 0,
    max_route_duration: int = 0,
    time_limit_seconds: int = 5,
    max_matrix_size: int = DEFAULT_MAX_MATRIX_SIZE,
    visits: list[Visit] | None = None,
    precedences: list[Precedence] | None = None,
) -> SolveResult:
    visits = visits or []
    precedences = precedences or []
    _validate_solve_request(duration_matrix, matrix_size, jobs, max_matrix_size, visits, precedences)

    if not jobs and not visits:
        return SolveResult(status=SolveStatus.SUCCESS)

    matrix = _reshape_matrix(duration_matrix, matrix_size)
    horizon = max_route_duration if max_route_duration > 0 else _unbounded_horizon(matrix)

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

    if precedences:
        # Counts stops rather than seconds, so two stops at one place still keep their order.
        sequence_cb_index = routing.RegisterTransitCallback(lambda _from, _to: 1)
        routing.AddDimension(sequence_cb_index, 0, matrix_size, True, "Sequence")
        sequence_dim = routing.GetDimensionOrDie("Sequence")
        for rule in precedences:
            solver.Add(
                sequence_dim.CumulVar(manager.NodeToIndex(rule.before_index))
                < sequence_dim.CumulVar(manager.NodeToIndex(rule.after_index))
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

    return _extract_solution(manager, routing, assignment, duration_dim, jobs, visits)


def _reshape_matrix(flat: list[int], n: int) -> list[list[int]]:
    # Column 0 zeroed: the route ends at the last stop, not back at the driver's start.
    return [[0] + flat[i * n + 1 : (i + 1) * n] for i in range(n)]


def _unbounded_horizon(matrix: list[list[int]]) -> int:
    # Each node is left at most once, so no route can take longer than the sum of each row's longest arc.
    return max(1, sum(max(row) for row in matrix))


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
    visits: list[Visit],
) -> SolveResult:
    stop_map: dict[int, tuple[str, StopType]] = {}
    for job in jobs:
        stop_map[job.pickup_index] = (job.id, StopType.PICKUP)
        stop_map[job.delivery_index] = (job.id, StopType.DELIVERY)
    for visit in visits:
        stop_map[visit.index] = (visit.id, StopType.VISIT)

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
