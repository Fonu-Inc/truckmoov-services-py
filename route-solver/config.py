import os

GRPC_PORT: int = int(os.getenv("GRPC_PORT", "50051"))
MAX_WORKERS: int = int(os.getenv("MAX_WORKERS", "4"))
SOLVER_TIME_LIMIT_SECONDS: int = int(os.getenv("SOLVER_TIME_LIMIT_SECONDS", "5"))
LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")
