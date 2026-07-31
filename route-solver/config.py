import os

GRPC_PORT: int = int(os.getenv("GRPC_PORT", "50051"))
MAX_WORKERS: int = int(os.getenv("MAX_WORKERS", "4"))
SOLVER_TIME_LIMIT_SECONDS: int = int(os.getenv("SOLVER_TIME_LIMIT_SECONDS", "5"))
LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")
MAX_MESSAGE_LENGTH_BYTES: int = int(os.getenv("MAX_MESSAGE_LENGTH_BYTES", str(4 * 1024 * 1024)))
MAX_MATRIX_SIZE: int = int(os.getenv("MAX_MATRIX_SIZE", "200"))
# Shared-secret bearer token checked against the "authorization" gRPC
# metadata key. Empty by default: this service is reachable only from
# within the cluster (dispatch is the sole caller), and rolling out
# enforcement here and in dispatch's client at the same instant across two
# independently-deployed services isn't guaranteed — so an unset token
# WARNS and allows rather than fails closed, matching the same rollout-safety
# rationale as JWT_SECRET's default elsewhere in this codebase. Set this
# (identically) on both services to actually activate enforcement.
ROUTE_SOLVER_AUTH_TOKEN: str = os.getenv("ROUTE_SOLVER_AUTH_TOKEN", "")
