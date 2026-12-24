import os

GRPC_PORT: int = int(os.getenv("GRPC_PORT", "50051"))
MAX_WORKERS: int = int(os.getenv("MAX_WORKERS", "4"))
SOLVER_TIME_LIMIT_SECONDS: int = int(os.getenv("SOLVER_TIME_LIMIT_SECONDS", "5"))
LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")
MAX_MESSAGE_LENGTH_BYTES: int = int(os.getenv("MAX_MESSAGE_LENGTH_BYTES", str(4 * 1024 * 1024)))
MAX_MATRIX_SIZE: int = int(os.getenv("MAX_MATRIX_SIZE", "200"))
METRICS_PORT: int = int(os.getenv("METRICS_PORT", "9090"))
# Holds tls.crt and tls.key. Unset outside the cluster, which leaves plain gRPC on GRPC_PORT.
TLS_DIR: str = os.getenv("TLS_DIR", "")
TLS_PORT: int = int(os.getenv("TLS_PORT", "8443"))


def _env_bool(name: str, default: bool = False) -> bool:
    return os.getenv(name, str(default)).strip().lower() in ("1", "true", "yes", "on")


# Shared-secret bearer token checked against the "authorization" gRPC
# metadata key. Set this (identically) on this service and on dispatch to
# activate enforcement.
ROUTE_SOLVER_AUTH_TOKEN: str = os.getenv("ROUTE_SOLVER_AUTH_TOKEN", "")

# Fail-closed by default: when ROUTE_SOLVER_AUTH_TOKEN is unset the service
# REFUSES to start and rejects all non-Health RPCs. AUTH_OPTIONAL=true is an
# explicit, loudly-logged opt-out that restores the legacy warn-and-allow
# behavior for rollout only — enabling enforcement on this service and on
# dispatch's client can't be guaranteed to land in the same instant across two
# independently-deployed services. Remove the opt-out once both sides ship.
AUTH_OPTIONAL: bool = _env_bool("AUTH_OPTIONAL", False)

# shortcut: only for the move to TLS, while dispatch may still use the plain port; delete afterwards.
PLAIN_PORT_OPEN: bool = not TLS_DIR or _env_bool("PLAIN_HTTP", False)
