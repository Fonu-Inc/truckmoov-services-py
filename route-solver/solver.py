from dataclasses import dataclass, field
from enum import Enum

from ortools.constraint_solver import pywrapcp, routing_enums_pb2

DEFAULT_MAX_DURATION = 8 * 3600
DEFAULT_CAPACITY = 10_000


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


def solve_pdp(
    duration_matrix: list[int],
    matrix_size: int,
    jobs: list[Job],
    vehicle_capacity: int = 0,
    max_route_duration: int = 0,
    time_limit_seconds: int = 5,
) -> SolveResult:
    if not jobs:
        return SolveResult(status=SolveStatus.SUCCESS)

    matrix = _reshape_matrix(duration_matrix, matrix_size)
    horizon = max_route_duration if max_route_duration > 0 else DEFAULT_MAX_DURATION
    capacity = vehicle_capacity if vehicle_capacity > 0 else DEFAULT_CAPACITY

    manager = pywrapcp.RoutingIndexManager(matrix_size, 1, 0)
    routing = pywrapcp.RoutingModel(manager)

    transit_cb_index = routing.RegisterTransitCallback(
        lambda i, j: matrix[manager.IndexToNode(i)][manager.IndexToNode(j)]
    )
    routing.SetArcCostEvaluatorOfAllVehicles(transit_cb_index)

    routing.AddDimension(transit_cb_index, 0, horizon, True, "Duration")
    duration_dim = routing.GetDimensionOrDie("Duration")

    solver = routing.solver()
    for job in jobs:
        pickup_node = manager.NodeToIndex(job.pickup_index)
        delivery_node = manager.NodeToIndex(job.delivery_index)
        routing.AddPickupAndDelivery(pickup_node, delivery_node)
        routing.solver().Add(
            routing.VehicleVar(pickup_node) == routing.VehicleVar(delivery_node)
        )
        solver.Add(
            duration_dim.CumulVar(pickup_node) <= duration_dim.CumulVar(delivery_node)
        )

    if vehicle_capacity > 0:
        demand_cb_index = _register_demand_callback(routing, manager, jobs, matrix_size)
        routing.AddDimensionWithVehicleCapacity(
            demand_cb_index, 0, [capacity], True, "Capacity"
        )

    params = _build_search_params(time_limit_seconds)
    assignment = routing.SolveWithParameters(params)

    if routing.status() == pywrapcp.RoutingModel.ROUTING_NOT_SOLVED:
        return SolveResult(status=SolveStatus.NO_SOLUTION)

    if routing.status() == pywrapcp.RoutingModel.ROUTING_FAIL_TIMEOUT:
        return SolveResult(status=SolveStatus.TIMEOUT)

    if assignment is None:
        return SolveResult(status=SolveStatus.NO_SOLUTION)

    return _extract_solution(manager, routing, assignment, duration_dim, jobs)


def _reshape_matrix(flat: list[int], n: int) -> list[list[int]]:
    return [flat[i * n : (i + 1) * n] for i in range(n)]


def _register_demand_callback(
    routing: pywrapcp.RoutingModel,
    manager: pywrapcp.RoutingIndexManager,
    jobs: list[Job],
    matrix_size: int,
) -> int:
    demands = [0] * matrix_size
    for job in jobs:
        demands[job.pickup_index] += job.demand
        demands[job.delivery_index] -= job.demand

    return routing.RegisterUnaryTransitCallback(
        lambda i: demands[manager.IndexToNode(i)]
    )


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
