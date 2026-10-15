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


# Shared-secret bearer token, checked against the Authorization header. The
# documents passing through here are identity documents, so the service fails
# closed: with no token set it refuses to start rather than serving them to
# anything that can reach the port.
DOC_EXTRACTOR_AUTH_TOKEN: str = os.getenv("DOC_EXTRACTOR_AUTH_TOKEN", "")
AUTH_OPTIONAL: bool = _env_bool("AUTH_OPTIONAL", False)
