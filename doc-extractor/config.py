import math
import os

HTTP_PORT: int = int(os.getenv("HTTP_PORT", "3006"))
LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")
METRICS_PORT: int = int(os.getenv("METRICS_PORT", "9091"))

OCR_LANGUAGE: str = os.getenv("OCR_LANGUAGE", "en")

# Beyond this a document is an upload mistake, not a certificate. Rendering
# every page of a long PDF is also the easy way to exhaust the box. A document
# with more pages is refused rather than silently truncated: a partial read
# that looks complete is worse than no read.
MAX_PAGES: int = int(os.getenv("MAX_PAGES", "5"))
MAX_DOCUMENT_BYTES: int = int(os.getenv("MAX_DOCUMENT_BYTES", str(10 * 1024 * 1024)))
# A small compressed file can still decode to gigabytes; this caps one page.
MAX_PAGE_PIXELS: int = int(os.getenv("MAX_PAGE_PIXELS", str(50_000_000)))

# 200 DPI equivalent. Below this the small print on a CAC certificate stops
# resolving; above it the read gets slower without reading any better.
PDF_RENDER_SCALE: float = float(os.getenv("PDF_RENDER_SCALE", "2.8"))

# A page that produces fewer lines than this is read again in horizontal
# bands, which gives the detector a higher effective resolution and is what
# recovers a long address line alone on a continuation page.
OCR_RETRY_MIN_LINES: int = int(os.getenv("OCR_RETRY_MIN_LINES", "5"))

# Every OCR call runs on one worker thread. A request waits at most this long
# for its turn and its read; past that it is answered 503 and, if it has not
# started yet, dropped from the queue instead of being read for nobody. The
# caller gives up after 60 s, so this must stay below that.
OCR_WORKER_TIMEOUT_SECONDS: float = float(os.getenv("OCR_WORKER_TIMEOUT_SECONDS", "55"))

# Jobs waiting for the worker, not counting the one being read. A full queue
# is answered 503 with Retry-After immediately rather than held indefinitely.
# Ten callers in flight is the measured peak; 16 leaves headroom.
OCR_MAX_QUEUE: int = int(os.getenv("OCR_MAX_QUEUE", "16"))

# Longest a startup model load may take before the worker is called unhealthy.
OCR_WARMUP_TIMEOUT_SECONDS: float = float(os.getenv("OCR_WARMUP_TIMEOUT_SECONDS", "300"))

# Unreadable documents in a row before the engine, not the document, is broken.
MAX_CONSECUTIVE_ENGINE_FAILURES: int = int(
    os.getenv("MAX_CONSECUTIVE_ENGINE_FAILURES", "5")
)

# Requests admitted at once, counted before the body is read. A maximum-size
# body is about 14 MB once base64-encoded, so this also bounds memory waiting
# on the queue. Past it a request is answered 503 before its body is read.
MAX_CONCURRENT_REQUESTS: int = int(os.getenv("MAX_CONCURRENT_REQUESTS", "32"))

# Longest a client may take to deliver a declared request body. Without this a
# stalled upload holds a handler thread for as long as the socket lives.
REQUEST_TIMEOUT_SECONDS: float = float(os.getenv("REQUEST_TIMEOUT_SECONDS", "30"))

# How long in-flight requests are given to finish after SIGTERM. Past it the
# process exits and they are dropped, which is the only bounded choice.
SHUTDOWN_GRACE_SECONDS: float = float(os.getenv("SHUTDOWN_GRACE_SECONDS", "30"))

# Projected service-account tokens. The token's audience is this service's
# name, and auth is the only caller allowed through.
SERVICE_AUDIENCE: str = "doc-extractor"
ALLOWED_CALLER: str = "auth"

# Signs tokens for local development only. Ignored, and its tokens refused,
# whenever KUBERNETES_SERVICE_HOST is set.
SERVICE_AUTH_DEV_SECRET: str = os.getenv("SERVICE_AUTH_DEV_SECRET", "")

# Clock skew tolerated on exp and nbf; small, because the kubelet rotates tokens.
TOKEN_LEEWAY_SECONDS: float = float(os.getenv("TOKEN_LEEWAY_SECONDS", "30"))

# Smallest and largest client-supplied string accepted in the JSON envelope.
# documentId and documentType are free strings the caller controls; without a
# cap they reach the response and the log at whatever length was sent.
MAX_FIELD_LENGTH: int = int(os.getenv("MAX_FIELD_LENGTH", "256"))


def cgroup_cpu_limit(
    v2_path: str = "/sys/fs/cgroup/cpu.max",
    v1_quota_path: str = "/sys/fs/cgroup/cpu/cpu.cfs_quota_us",
    v1_period_path: str = "/sys/fs/cgroup/cpu/cpu.cfs_period_us",
) -> float | None:
    """CPUs this container may use, or None when there is no cgroup limit.

    Paddle picks a thread count from the CPUs the host reports, which inside a
    limited container is every core on the node: the process then spends its
    time in scheduler contention and is killed for using CPU it was not
    granted, instead of using the quota it was.
    """
    limit = _read_quota_v2(v2_path)
    if limit is None:
        limit = _read_quota_v1(v1_quota_path, v1_period_path)
    return limit if limit and limit > 0 else None


def _read_quota_v2(path: str) -> float | None:
    try:
        with open(path, encoding="utf-8") as handle:
            quota, period = handle.read().split()
    except (OSError, ValueError):
        return None
    if quota == "max":
        return None
    try:
        return int(quota) / int(period)
    except (ValueError, ZeroDivisionError):
        return None


def _read_quota_v1(quota_path: str, period_path: str) -> float | None:
    try:
        with open(quota_path, encoding="utf-8") as handle:
            quota = int(handle.read().strip())
        with open(period_path, encoding="utf-8") as handle:
            period = int(handle.read().strip())
    except (OSError, ValueError):
        return None
    if quota <= 0 or period <= 0:
        return None
    return quota / period


def cpu_threads() -> int:
    """Threads one OCR read may use: the container's share, not the node's."""
    override = os.getenv("OCR_CPU_THREADS", "").strip()
    if override:
        try:
            return max(1, int(override))
        except ValueError:
            pass

    available = os.cpu_count() or 1
    limit = cgroup_cpu_limit()
    if limit is None:
        return available
    # A fractional quota (500m) still gets one thread; 2.5 CPUs round up to 3
    # so a burst is not serialised by an integer floor.
    return max(1, min(available, math.ceil(limit)))


CPU_THREADS: int = cpu_threads()
