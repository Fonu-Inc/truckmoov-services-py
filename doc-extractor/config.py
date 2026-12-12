import os

HTTP_PORT: int = int(os.getenv("HTTP_PORT", "3006"))
LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")
METRICS_PORT: int = int(os.getenv("METRICS_PORT", "9091"))

OCR_LANGUAGE: str = os.getenv("OCR_LANGUAGE", "en")

# Beyond this a document is an upload mistake, not a certificate. Rendering
# every page of a long PDF is also the easy way to exhaust the box.
MAX_PAGES: int = int(os.getenv("MAX_PAGES", "5"))
MAX_DOCUMENT_BYTES: int = int(os.getenv("MAX_DOCUMENT_BYTES", str(10 * 1024 * 1024)))
# A small compressed file can still decode to gigabytes; this caps one page.
MAX_PAGE_PIXELS: int = int(os.getenv("MAX_PAGE_PIXELS", str(50_000_000)))

# 200 DPI equivalent. Below this the small print on a CAC certificate stops
# resolving; above it the read gets slower without reading any better.
PDF_RENDER_SCALE: float = float(os.getenv("PDF_RENDER_SCALE", "2.8"))

# The exposure the second pass flattens to. A page that only reads at one
# exposure is one the engine is guessing at.
BINARISE_THRESHOLD: int = int(os.getenv("BINARISE_THRESHOLD", "160"))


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
