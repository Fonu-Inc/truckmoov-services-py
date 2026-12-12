import pytest

from solver import (
    InvalidSolveRequestError,
    Job,
    Precedence,
    SolveStatus,
    StopType,
    Visit,
    solve_pdp,
)


def _flat(matrix: list[list[int]]) -> list[int]:
    return [v for row in matrix for v in row]


def test_single_job():
    matrix = [
        [0, 10, 20],
        [10, 0, 5],
        [20, 5, 0],
    ]
    jobs = [Job(id="j1", pickup_index=1, delivery_index=2)]
    result = solve_pdp(_flat(matrix), 3, jobs)

    assert result.status == SolveStatus.SUCCESS
    assert len(result.ordered_stops) == 2
    assert result.ordered_stops[0].index == 1
    assert result.ordered_stops[0].stop_type == StopType.PICKUP
    assert result.ordered_stops[1].index == 2
    assert result.ordered_stops[1].stop_type == StopType.DELIVERY


def test_multiple_jobs_interleaving():
    # Layout (rough distances):
    # 0=depot, 1=P1, 2=P2, 3=D1, 4=P3, 5=D2, 6=D3
    # Optimal: P1,P2,D1,P3,D2,D3 beats P1,D1,P2,D2,P3,D3
    matrix = [
        [0,   2,   3,  20,   5,  25,  30],
        [2,   0,   1,   4,   8,  20,  25],
        [3,   1,   0,   3,   7,   5,  22],
        [20,  4,   3,   0,   6,  18,  10],
        [5,   8,   7,   6,   0,   3,   4],
        [25, 20,   5,  18,   3,   0,   2],
        [30, 25,  22,  10,   4,   2,   0],
    ]
    jobs = [
        Job(id="j1", pickup_index=1, delivery_index=3),
        Job(id="j2", pickup_index=2, delivery_index=5),
        Job(id="j3", pickup_index=4, delivery_index=6),
    ]
    result = solve_pdp(_flat(matrix), 7, jobs)

    assert result.status == SolveStatus.SUCCESS
    assert len(result.ordered_stops) == 6

    naive_duration = (
        matrix[0][1] + matrix[1][3] +
        matrix[3][2] + matrix[2][5] +
        matrix[5][4] + matrix[4][6] + matrix[6][0]
    )
    assert result.total_duration < naive_duration


def test_precedence_constraint():
    import random
    random.seed(42)
    n = 7
    base = [[random.randint(1, 50) for _ in range(n)] for _ in range(n)]
    for i in range(n):
        base[i][i] = 0

    jobs = [
        Job(id="j1", pickup_index=1, delivery_index=2),
        Job(id="j2", pickup_index=3, delivery_index=4),
        Job(id="j3", pickup_index=5, delivery_index=6),
    ]
    result = solve_pdp(_flat(base), n, jobs)
    assert result.status == SolveStatus.SUCCESS

    visit_order: dict[str, dict[StopType, int]] = {}
    for pos, stop in enumerate(result.ordered_stops):
        visit_order.setdefault(stop.job_id, {})[stop.stop_type] = pos

    for job in jobs:
        jid = job.id
        assert visit_order[jid][StopType.PICKUP] < visit_order[jid][StopType.DELIVERY], (
            f"pickup before delivery violated for {jid}"
        )


def test_empty_jobs():
    matrix = [0]
    result = solve_pdp(matrix, 1, [])
    assert result.status == SolveStatus.SUCCESS
    assert result.ordered_stops == []
    assert result.total_duration == 0


def test_capacity_constraint():
    n = 7
    matrix = [[abs(i - j) * 5 for j in range(n)] for i in range(n)]
    jobs = [
        Job(id="j1", pickup_index=1, delivery_index=4, demand=1),
        Job(id="j2", pickup_index=2, delivery_index=5, demand=1),
        Job(id="j3", pickup_index=3, delivery_index=6, demand=1),
    ]
    result = solve_pdp(_flat(matrix), n, jobs, vehicle_capacity=2)

    assert result.status == SolveStatus.SUCCESS

    pickup_indices = {j.pickup_index for j in jobs}
    delivery_indices = {j.delivery_index for j in jobs}
    in_vehicle = 0

    for stop in result.ordered_stops:
        if stop.index in pickup_indices:
            in_vehicle += 1
        elif stop.index in delivery_indices:
            in_vehicle -= 1
        assert in_vehicle <= 2, f"capacity exceeded: {in_vehicle} at stop {stop.index}"


def test_rejects_mismatched_matrix_size():
    # matrix_size=3 implies a 9-element flat matrix; only 4 supplied.
    with pytest.raises(InvalidSolveRequestError, match="does not match"):
        solve_pdp([1, 2, 3, 4], 3, [Job(id="j1", pickup_index=0, delivery_index=1)])


def test_rejects_out_of_range_pickup_index():
    matrix = [[0, 1, 2], [1, 0, 1], [2, 1, 0]]
    with pytest.raises(InvalidSolveRequestError, match="out of range"):
        solve_pdp(_flat(matrix), 3, [Job(id="j1", pickup_index=5, delivery_index=1)])


def test_rejects_out_of_range_delivery_index():
    matrix = [[0, 1, 2], [1, 0, 1], [2, 1, 0]]
    with pytest.raises(InvalidSolveRequestError, match="out of range"):
        solve_pdp(_flat(matrix), 3, [Job(id="j1", pickup_index=0, delivery_index=-1)])


def test_rejects_negative_demand():
    matrix = [[0, 1, 2], [1, 0, 1], [2, 1, 0]]
    with pytest.raises(InvalidSolveRequestError, match="non-negative"):
        solve_pdp(_flat(matrix), 3, [Job(id="j1", pickup_index=0, delivery_index=1, demand=-1)])


def test_rejects_matrix_size_over_the_configured_maximum():
    with pytest.raises(InvalidSolveRequestError, match="exceeds the maximum"):
        solve_pdp([0] * 4, 2, [], max_matrix_size=1)


def test_accepts_zero_capacity_and_zero_duration_as_defaults():
    # Regression guard: 0 means "use the default," not "invalid" — this must
    # keep working exactly like the pre-validation behavior these other
    # tests already rely on (vehicle_capacity=0, max_route_duration=0 are
    # both the implicit default in every test above that doesn't pass them).
    matrix = [[0, 10, 20], [10, 0, 5], [20, 5, 0]]
    jobs = [Job(id="j1", pickup_index=1, delivery_index=2)]
    result = solve_pdp(_flat(matrix), 3, jobs, vehicle_capacity=0, max_route_duration=0)
    assert result.status == SolveStatus.SUCCESS


@pytest.mark.parametrize(
    "jobs",
    [
        [Job(id="j1", pickup_index=0, delivery_index=1)],
        [Job(id="j1", pickup_index=1, delivery_index=1)],
        [Job(id="j1", pickup_index=1, delivery_index=2), Job(id="j2", pickup_index=1, delivery_index=3)],
        [Job(id="j1", pickup_index=1, delivery_index=2)],
    ],
    ids=["driver-node", "same-node", "shared-node", "unused-node"],
)
def test_rejects_nodes_that_are_not_exactly_one_stop(jobs):
    with pytest.raises(InvalidSolveRequestError, match="exactly one"):
        solve_pdp([1] * 16, 4, jobs)


def test_does_not_count_a_return_to_the_driver_start():
    matrix = [[0, 100, 3000], [100, 0, 3000], [3000, 3000, 0]]
    jobs = [Job(id="j1", pickup_index=1, delivery_index=2)]
    result = solve_pdp(_flat(matrix), 3, jobs, max_route_duration=3500)

    assert result.status == SolveStatus.SUCCESS
    assert result.total_duration == 3100


def test_long_route_without_a_shift_is_not_capped():
    # Lagos to Abuja is roughly 11 hours of driving.
    matrix = [[0, 1200, 40000], [1200, 0, 39000], [40000, 39000, 0]]
    jobs = [Job(id="j1", pickup_index=1, delivery_index=2)]
    result = solve_pdp(_flat(matrix), 3, jobs)

    assert result.status == SolveStatus.SUCCESS
    assert result.total_duration == 40200


def test_shift_still_caps_the_route():
    matrix = [[0, 1200, 40000], [1200, 0, 39000], [40000, 39000, 0]]
    jobs = [Job(id="j1", pickup_index=1, delivery_index=2)]
    result = solve_pdp(_flat(matrix), 3, jobs, max_route_duration=8 * 3600, time_limit_seconds=1)

    assert result.status != SolveStatus.SUCCESS


def test_keeps_in_between_stops_between_the_job_pickup_and_delivery():
    # Minutes between depot, Lagos(1), Ibadan(2), Ogbomosho(3), Ilorin(4), Lokoja(5), Ore(6), Abuja(7).
    # Ore is closest to the depot, so without precedences it would be visited before Lagos.
    minutes = [
        [0, 20, 140, 260, 300, 560, 10, 790],
        [20, 0, 130, 250, 290, 550, 180, 780],
        [140, 130, 0, 110, 160, 400, 200, 620],
        [260, 250, 110, 0, 55, 380, 320, 510],
        [300, 290, 160, 55, 0, 330, 360, 460],
        [560, 550, 400, 380, 330, 0, 450, 200],
        [10, 180, 200, 320, 360, 450, 0, 700],
        [790, 780, 620, 510, 460, 200, 700, 0],
    ]
    jobs = [
        Job(id="main", pickup_index=1, delivery_index=7),
        Job(id="a", pickup_index=2, delivery_index=5),
        Job(id="b", pickup_index=3, delivery_index=4),
    ]
    middle = [2, 3, 4, 5, 6]
    precedences = [Precedence(1, i) for i in middle] + [Precedence(i, 7) for i in middle]

    result = solve_pdp(
        _flat(minutes), 8, jobs, max_route_duration=7 * 86400,
        visits=[Visit(id="main", index=6)], precedences=precedences,
    )

    assert result.status == SolveStatus.SUCCESS
    order = [stop.index for stop in result.ordered_stops]
    assert order[0] == 1 and order[-1] == 7
    assert sorted(order) == list(range(1, 8))
    assert order.index(2) < order.index(5) and order.index(3) < order.index(4)
    assert next(s for s in result.ordered_stops if s.index == 6).stop_type == StopType.VISIT


def test_precedence_holds_for_stops_at_the_same_place():
    matrix = [[0, 5, 5, 9], [5, 0, 0, 4], [5, 0, 0, 4], [9, 4, 4, 0]]
    jobs = [Job(id="j1", pickup_index=1, delivery_index=3)]
    result = solve_pdp(
        _flat(matrix), 4, jobs,
        visits=[Visit(id="j1", index=2)], precedences=[Precedence(2, 1)],
    )

    assert [stop.index for stop in result.ordered_stops] == [2, 1, 3]


def test_rejects_a_precedence_outside_the_matrix():
    jobs = [Job(id="j1", pickup_index=1, delivery_index=2)]
    with pytest.raises(InvalidSolveRequestError, match="out of range"):
        solve_pdp([1] * 9, 3, jobs, precedences=[Precedence(1, 5)])
