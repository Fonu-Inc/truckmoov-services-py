import os

HTTP_PORT: int = int(os.getenv("HTTP_PORT", "3006"))
LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")
METRICS_PORT: int = int(os.getenv("METRICS_PORT", "9091"))
# Holds tls.crt and tls.key. Unset outside the cluster, which leaves plain HTTP on HTTP_PORT.
TLS_DIR: str = os.getenv("TLS_DIR", "")
TLS_PORT: int = int(os.getenv("TLS_PORT", "8443"))

# Beyond this a document is an upload mistake, not a certificate. Rendering
# every page of a long PDF is also the easy way to exhaust the box.
MAX_PAGES: int = int(os.getenv("MAX_PAGES", "5"))
# A licence is one page and an ID card two sides; reading past that only adds time.
MAX_PAGES_BY_TYPE: dict[str, int] = {"vehicle_license": 1, "identification_card": 2}
# Under the 15 s the API waits, so a request it has given up on is dropped, not read.
QUEUE_WAIT_SECONDS: float = float(os.getenv("QUEUE_WAIT_SECONDS", "12"))
MAX_DOCUMENT_BYTES: int = int(os.getenv("MAX_DOCUMENT_BYTES", str(10 * 1024 * 1024)))
# A small compressed file can still decode to gigabytes; this caps one page.
MAX_PAGE_PIXELS: int = int(os.getenv("MAX_PAGE_PIXELS", str(50_000_000)))

# ~144 DPI, then capped by MAX_IMAGE_SIDE. The detector works at 960 px on the
# long side regardless, so a larger page only slows recognition down.
PDF_RENDER_SCALE: float = float(os.getenv("PDF_RENDER_SCALE", "2.0"))
MAX_IMAGE_SIDE: int = int(os.getenv("MAX_IMAGE_SIDE", "1600"))

# The exposure the second pass flattens to. A page that only reads at one
# exposure is one the engine is guessing at.
BINARISE_THRESHOLD: int = int(os.getenv("BINARISE_THRESHOLD", "160"))
# The second pass runs only when the first left a key field unread or read a
# field from a line the engine was less sure of than this.
SECOND_PASS_BELOW: float = float(os.getenv("SECOND_PASS_BELOW", "0.9"))

# Sized for a pod limited to 2 CPUs.
OCR_CPU_THREADS: int = int(os.getenv("OCR_CPU_THREADS", "2"))
# Consecutive inferences that fail even after a rebuild before /health reports unhealthy.
OCR_MAX_ENGINE_FAILURES: int = int(os.getenv("OCR_MAX_ENGINE_FAILURES", "2"))


def _env_bool(name: str, default: bool = False) -> bool:
    return os.getenv(name, str(default)).strip().lower() in ("1", "true", "yes", "on")


# Callers present a Kubernetes service account token bound to this audience.
# The documents passing through here are identity documents, so the service
# fails closed: outside the cluster, with no dev secret, it refuses to start.
SERVICE_NAME: str = os.getenv("SERVICE_NAME", "doc-extractor")
ALLOWED_CALLERS: frozenset[str] = frozenset(
    name.strip() for name in os.getenv("ALLOWED_CALLERS", "auth").split(",") if name.strip()
)
SERVICE_AUTH_DEV_SECRET: str = os.getenv("SERVICE_AUTH_DEV_SECRET", "")
AUTH_OPTIONAL: bool = _env_bool("AUTH_OPTIONAL", False)

# shortcut: only for the move to TLS, while auth may still use the plain port; delete afterwards.
PLAIN_HTTP: bool = _env_bool("PLAIN_HTTP", False)

