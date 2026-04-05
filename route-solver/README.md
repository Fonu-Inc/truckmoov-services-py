# route-solver

gRPC microservice that solves the Pickup and Delivery Problem (PDP) using Google OR-Tools. Receives a pre-computed duration matrix and job definitions from the Go backend, returns an optimal stop sequence with per-stop ETAs. Stateless — no database, no routing engine calls.

## Generate proto stubs

```bash
pip install grpcio-tools
make proto
```

## Run locally

```bash
pip install -r requirements.txt
make proto
python server.py
```

## Run tests

```bash
make test
```

## Docker

```bash
make build
make run
```

## Environment variables

| Variable                   | Default | Description                          |
|----------------------------|---------|--------------------------------------|
| `GRPC_PORT`                | `50051` | Port the gRPC server listens on      |
| `MAX_WORKERS`              | `4`     | Thread pool size                     |
| `SOLVER_TIME_LIMIT_SECONDS`| `5`     | OR-Tools time limit per request      |
| `LOG_LEVEL`                | `INFO`  | Logging level                        |

## gRPC API

### `SolvePDP(PDPRequest) → PDPSolution`

Solves a PDP given a flattened NxN duration matrix (index 0 = driver position) and a list of pickup/delivery jobs. Returns the optimal stop sequence with cumulative durations (ETAs from start).

### `Health(Empty) → HealthResponse`

Returns `{ "status": "SERVING" }`. Used for K8s readiness/liveness probes via `grpc_health_probe`.
