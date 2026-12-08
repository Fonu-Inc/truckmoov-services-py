import base64
import binascii
import json
import logging
import os
import signal
import sys
import threading
import time
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from prometheus_client import start_http_server

import auth
import config
import metrics
from extraction import extract_fields, reconcile
from ocr import (
    ENGINE,
    DocumentUnreadableError,
    OcrBusyError,
    OcrUnavailableError,
    UnsupportedDocumentError,
    begin_shutdown,
    engine_version,
    read_document,
    warmup,
    worker_status,
)

logger = logging.getLogger("doc-extractor")

# One verifier per process: it caches the cluster's signing keys between
# requests. Exposed as a module attribute so tests can replace it.
AUTH = auth.ServiceTokenVerifier(
    audience=config.SERVICE_AUDIENCE,
    caller=config.ALLOWED_CALLER,
    dev_secret=config.SERVICE_AUTH_DEV_SECRET,
)


class Admission:
    """Bounds requests in flight, and lets shutdown wait for them.

    Counted before the body is read, so a burst cannot pile up maximum-size
    bodies in memory, and counted for shutdown so SIGTERM finishes what it
    accepted instead of killing it mid-response.
    """

    def __init__(self, limit: int):
        self._limit = limit
        self._active = 0
        self._condition = threading.Condition()

    def try_enter(self) -> bool:
        with self._condition:
            if self._active >= self._limit:
                return False
            self._active += 1
            return True

    def leave(self) -> None:
        with self._condition:
            self._active = max(0, self._active - 1)
            self._condition.notify_all()

    def wait_idle(self, timeout: float) -> bool:
        with self._condition:
            return self._condition.wait_for(lambda: self._active == 0, timeout)


ADMISSION = Admission(config.MAX_CONCURRENT_REQUESTS)


def _setup_logging() -> None:
    level = getattr(logging, config.LOG_LEVEL.upper(), logging.INFO)

    class JsonFormatter(logging.Formatter):
        def format(self, record: logging.LogRecord) -> str:
            entry = {
                "time": datetime.fromtimestamp(record.created, UTC).isoformat(
                    timespec="milliseconds"
                ),
                "level": record.levelname,
                "msg": record.getMessage(),
                "service": "doc-extractor-service",
            }
            return json.dumps(entry)

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    logging.basicConfig(level=level, handlers=[handler], force=True)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    # A declared body that never arrives must not hold a thread for as long as
    # the socket lives.
    timeout = config.REQUEST_TIMEOUT_SECONDS

    def do_GET(self) -> None:
        if self.path == "/health":
            worker = worker_status()
            healthy = worker["status"] == "ok"
            # No free text: the worker's failure detail can quote engine
            # internals, and this endpoint is reachable without a token.
            self._respond(
                200 if healthy else 503,
                {
                    "status": worker["status"],
                    "engine": ENGINE,
                    "ready": worker["status"] == "ok",
                    "restarts": int(worker["restarts"]),
                },
            )
            return
        self._respond(404, {"message": "Not found"})

    def do_POST(self) -> None:
        if self.path != "/extract":
            self._respond(404, {"message": "Not found"})
            return

        if not ADMISSION.try_enter():
            metrics.EXTRACTION_TOTAL.labels(result="overloaded").inc()
            self._respond(
                503, {"message": "The service is busy"}, retry_after=5
            )
            return

        try:
            self._handle_extract()
        finally:
            ADMISSION.leave()

    def _handle_extract(self) -> None:
        try:
            AUTH.verify(auth.presented_token(self.headers))
        except auth.AuthFailure as error:
            metrics.EXTRACTION_TOTAL.labels(result="unauthorised").inc()
            self._respond(error.status, {"message": error.message})
            return

        try:
            payload = self._read_json()
        except ValueError as error:
            metrics.EXTRACTION_TOTAL.labels(result="invalid").inc()
            self._respond(400, {"message": str(error)})
            return

        started = time.monotonic()
        try:
            result = self._extract(payload)
        except UnsupportedDocumentError as error:
            # Bad input: 400, and the caller must not retry it.
            metrics.EXTRACTION_TOTAL.labels(result="unsupported").inc()
            self._respond(400, {"message": str(error)})
            return
        except DocumentUnreadableError:
            metrics.EXTRACTION_TOTAL.labels(result="unreadable").inc()
            logger.warning(f"document_unreadable:documentId={payload['documentId']}")
            self._respond(422, {"error": "document_unreadable"})
            return
        except OcrBusyError:
            metrics.EXTRACTION_TOTAL.labels(result="overloaded").inc()
            self._respond(
                503, {"message": "The service is busy"}, retry_after=5
            )
            return
        except OcrUnavailableError:
            metrics.EXTRACTION_TOTAL.labels(result="unavailable").inc()
            self._respond(
                503, {"message": "Extraction is unavailable"}, retry_after=30
            )
            return
        except Exception as error:  # noqa: BLE001 - the last resort, handled as unreadable
            # Only the exception's class: its text can quote the document.
            metrics.EXTRACTION_TOTAL.labels(result="unreadable").inc()
            logger.error(
                f"document_unreadable:documentId={payload['documentId']}:"
                f"{type(error).__name__}"
            )
            self._respond(422, {"error": "document_unreadable"})
            return
        finally:
            metrics.EXTRACTION_DURATION_SECONDS.observe(time.monotonic() - started)

        metrics.EXTRACTION_TOTAL.labels(result="ok").inc()
        self._respond(200, result)

    def _extract(self, payload: dict) -> dict:
        content = _decode(payload)
        first, second = read_document(content, payload["mimeType"])
        fields = reconcile(extract_fields(first.lines), extract_fields(second.lines))

        for field in fields:
            if field.confidence == 0.0 and field.value is not None:
                metrics.FIELD_DISAGREEMENT_TOTAL.labels(field=field.field).inc()

        return {
            "documentId": payload["documentId"],
            "documentType": payload["documentType"],
            "engine": ENGINE,
            "engineVersion": engine_version(),
            "extractedAt": datetime.now(UTC).isoformat(timespec="seconds"),
            "fields": [
                {
                    "field": field.field,
                    "value": field.value,
                    # Capped by how sure the engine was overall: a clean mapping
                    # over a barely-legible scan is still a barely-legible scan.
                    "confidence": round(
                        min(field.confidence, first.mean_confidence or 0.0), 3
                    ),
                }
                for field in fields
            ],
        }

    def _read_json(self) -> dict:
        length = int(self.headers.get("content-length") or 0)
        if length <= 0:
            raise ValueError("A request body is required")
        # Bounded before reading: the body carries a document, and an
        # unbounded read is how one request takes the process down.
        if length > config.MAX_DOCUMENT_BYTES * 2:
            raise ValueError("The document is too large")

        try:
            raw = self.rfile.read(length)
        except (TimeoutError, OSError) as error:
            raise ValueError("The request body was not received") from error
        if len(raw) < length:
            raise ValueError("The request body was not received")

        try:
            payload = json.loads(raw)
        except json.JSONDecodeError as error:
            raise ValueError("The request body is not valid JSON") from error
        if not isinstance(payload, dict):
            # The request reader reports every malformed body as a ValueError.
            raise ValueError("The request body must be a JSON object")  # noqa: TRY004

        for key in ("documentId", "documentType", "mimeType", "contentBase64"):
            if not isinstance(payload.get(key), str) or not payload[key]:
                raise ValueError(f"{key} is required")
        for key in ("documentId", "documentType"):
            # A free string the caller controls and that is echoed and logged.
            if len(payload[key]) > config.MAX_FIELD_LENGTH:
                raise ValueError(f"{key} is too long")

        return payload

    def _respond(self, status: int, body: dict, retry_after: int | None = None) -> None:
        encoded = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(encoded)))
        if retry_after is not None:
            self.send_header("retry-after", str(retry_after))
        if status >= 400:
            # An error is returned before the body is necessarily read; reusing
            # the connection would parse the unread body as the next request.
            self.send_header("connection", "close")
            self.close_connection = True
        self.end_headers()
        self.wfile.write(encoded)

    def log_message(self, *_args) -> None:
        """Silences the default stderr access log; this service logs as JSON."""


def _decode(payload: dict) -> bytes:
    try:
        content = base64.b64decode(payload["contentBase64"], validate=True)
    except (binascii.Error, ValueError) as error:
        raise UnsupportedDocumentError("The document is not valid base64") from error

    if not content:
        raise UnsupportedDocumentError("The document is empty")
    if len(content) > config.MAX_DOCUMENT_BYTES:
        raise UnsupportedDocumentError("The document is too large")
    return content


def main() -> None:
    _setup_logging()

    if os.getenv("KUBERNETES_SERVICE_HOST"):
        logger.info(
            "doc_extractor_auth: mode=cluster "
            f"audience={config.SERVICE_AUDIENCE} caller={config.ALLOWED_CALLER}"
        )
    elif config.SERVICE_AUTH_DEV_SECRET:
        logger.warning(
            "doc_extractor_auth: mode=dev_secret (outside the cluster only) "
            f"audience={config.SERVICE_AUDIENCE} caller={config.ALLOWED_CALLER}"
        )
    else:
        logger.warning(
            "doc_extractor_auth_unconfigured: no cluster signing keys and no "
            "SERVICE_AUTH_DEV_SECRET; every request will be refused"
        )

    start_http_server(config.METRICS_PORT)
    server = ThreadingHTTPServer(("0.0.0.0", config.HTTP_PORT), Handler)

    def shutdown(*_args) -> None:
        logger.info("doc_extractor_stopping")
        # New work is refused from here; what is queued keeps its slot.
        begin_shutdown()
        # shutdown() blocks until serve_forever() returns, which runs on this thread.
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, shutdown)
    signal.signal(signal.SIGINT, shutdown)

    logger.info(
        f"doc_extractor_listening:port={config.HTTP_PORT} "
        f"cpu_threads={config.CPU_THREADS}"
    )
    # Load the predictor on its owning thread before accepting work: the first
    # request would otherwise pay for it while holding the only worker.
    threading.Thread(target=warmup, name="ocr-warmup", daemon=True).start()
    server.serve_forever()

    drained = ADMISSION.wait_idle(config.SHUTDOWN_GRACE_SECONDS)
    logger.info(f"doc_extractor_stopped:drained={drained}")
    server.server_close()


if __name__ == "__main__":
    main()
