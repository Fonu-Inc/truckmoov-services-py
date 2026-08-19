"""Prometheus metrics for the route-solver service.

Metrics register against the default global REGISTRY on import, so the
servicer and any test importing this module share the same collectors.
"""

from prometheus_client import Counter, Histogram

# Wall-clock time spent inside solve_pdp per SolvePDP request.
SOLVE_DURATION_SECONDS = Histogram(
    "route_solver_solve_duration_seconds",
    "Time spent solving a PDP request, in seconds.",
)

# Solve outcomes labelled by status (SUCCESS/NO_SOLUTION/TIMEOUT/INVALID_ARGUMENT).
SOLVE_STATUS_TOTAL = Counter(
    "route_solver_solve_status_total",
    "PDP solve outcomes, labelled by resulting status.",
    ["status"],
)
