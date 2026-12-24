import base64
import binascii
import json
import logging
import signal
import ssl
import sys
import threading
import time
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from prometheus_client import start_http_server

import config
import metrics
from extraction import extract_fields, needs_second_pass, reconcile
from ocr import (
    ENGINE,
    WORKER,
    EngineUnavailableError,
    UnsupportedDocumentError,
    engine_version,
    read_document,
)
from service_auth import (
    SERVICE_TOKEN_HEADER,
    ServiceTokenVerifier,
    fetch_cluster_keys,
    in_cluster,
)

logger = logging.getLogger("doc-extractor")


def _setup_logging() -> None:
    level = getattr(logging, config.LOG_LEVEL.upper(), logging.INFO)

    class JsonFormatter(logging.Formatter):
        def format(self, record: logging.LogRecord) -> str:
            entry = {
                "time": datetime.fromtimestamp(record.created, timezone.utc).isoformat(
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

    def do_GET(self) -> None:  # noqa: N802 - name fixed by BaseHTTPRequestHandler
        if self.path == "/health":
            if not WORKER.healthy:
                self._respond(503, {"status": "unhealthy", "engine": ENGINE})
            elif not WORKER.ready:
                self._respond(503, {"status": "starting", "engine": ENGINE})
            else:
                self._respond(200, {"status": "ok", "engine": ENGINE})
            return
        self._respond(404, {"message": "Not found"})

    def do_POST(self) -> None:  # noqa: N802 - name fixed by BaseHTTPRequestHandler
        if self.path != "/extract":
            self._respond(404, {"message": "Not found"})
            return

        if not self._authorised():
            self._respond(401, {"message": "Unauthorised"})
            return

        try:
            payload = self._read_json()
        except ValueError as error:
            self._respond(400, {"message": str(error)})
            return

        started = time.monotonic()
        try:
            result = self._extract(payload)
        except UnsupportedDocumentError as error:
            metrics.EXTRACTION_TOTAL.labels(result="unsupported").inc()
            self._respond(400, {"message": str(error)})
            return
        except EngineUnavailableError as error:
            metrics.EXTRACTION_TOTAL.labels(result="failed").inc()
            self._respond(503, {"message": str(error)})
            return
        except Exception as error:  # noqa: BLE001 - reported, never raised at the caller
            metrics.EXTRACTION_TOTAL.labels(result="failed").inc()
            logger.error(f"extraction_failed:{error}")
            self._respond(503, {"message": "Extraction failed"})
            return
        finally:
            metrics.EXTRACTION_DURATION_SECONDS.observe(time.monotonic() - started)

        metrics.EXTRACTION_TOTAL.labels(result="ok").inc()
        self._respond(200, result)

    def _extract(self, payload: dict) -> dict:
        content = _decode(payload)
        document_type = payload["documentType"]

        def wants_second_pass(first) -> bool:
            return needs_second_pass(
                extract_fields(first.lines, document_type),
                document_type,
                first.confidence_of,
                config.SECOND_PASS_BELOW,
            )

        first, second = read_document(
            content,
            payload["mimeType"],
            wants_second_pass,
            config.MAX_PAGES_BY_TYPE.get(document_type, config.MAX_PAGES),
        )
        fields = extract_fields(first.lines, document_type)
        metrics.SECOND_PASS_TOTAL.labels(ran=str(second is not None).lower()).inc()
        if second is not None:
            fields = reconcile(fields, extract_fields(second.lines, document_type))

        for field in fields:
            if field.confidence == 0.0 and field.value is not None:
                metrics.FIELD_DISAGREEMENT_TOTAL.labels(field=field.field).inc()

        return {
            "documentId": payload["documentId"],
            "documentType": payload["documentType"],
            "engine": ENGINE,
            "engineVersion": engine_version(),
            "extractedAt": datetime.now(timezone.utc).isoformat(timespec="seconds"),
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

    def _authorised(self) -> bool:
        if VERIFIER is None:
            return config.AUTH_OPTIONAL
        return VERIFIER.verify(self.headers.get(SERVICE_TOKEN_HEADER)) is not None

    def _read_json(self) -> dict:
        length = int(self.headers.get("content-length") or 0)
        if length <= 0:
            raise ValueError("A request body is required")
        # Bounded before reading: the body carries a document, and an
        # unbounded read is how one request takes the process down.
        if length > config.MAX_DOCUMENT_BYTES * 2:
            raise ValueError("The document is too large")

        try:
            payload = json.loads(self.rfile.read(length))
        except json.JSONDecodeError as error:
            raise ValueError("The request body is not valid JSON") from error
        if not isinstance(payload, dict):
            raise ValueError("The request body must be a JSON object")

        for key in ("documentId", "documentType", "mimeType", "contentBase64"):
            if not isinstance(payload.get(key), str) or not payload[key]:
                raise ValueError(f"{key} is required")

        return payload

    def _respond(self, status: int, body: dict) -> None:
        encoded = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def log_message(self, *_args) -> None:
        """Silences the default stderr access log; this service logs as JSON."""


def _verifier() -> ServiceTokenVerifier | None:
    if not in_cluster() and not config.SERVICE_AUTH_DEV_SECRET:
        return None
    return ServiceTokenVerifier(
        config.SERVICE_NAME,
        config.ALLOWED_CALLERS,
        dev_secret=config.SERVICE_AUTH_DEV_SECRET,
        cluster_keys=fetch_cluster_keys if in_cluster() else None,
    )


VERIFIER: ServiceTokenVerifier | None = None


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


def tls_server(port: int) -> ThreadingHTTPServer:
    context = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH)
    context.load_cert_chain(f"{config.TLS_DIR}/tls.crt", f"{config.TLS_DIR}/tls.key")
    server = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    # The handshake waits for the first read, in the request's own thread, so a silent caller cannot block the rest.
    server.socket = context.wrap_socket(server.socket, server_side=True, do_handshake_on_connect=False)
    return server


def main() -> None:
    _setup_logging()

    global VERIFIER
    VERIFIER = _verifier()
    if VERIFIER is None and not config.AUTH_OPTIONAL:
        logger.error(
            "service_auth_unavailable: refusing to start outside the cluster without "
            "SERVICE_AUTH_DEV_SECRET. Identity documents pass through this service."
        )
        sys.exit(1)
    if VERIFIER is None:
        logger.warning("doc_extractor_auth_disabled: AUTH_OPTIONAL is set")

    WORKER.start()
    start_http_server(config.METRICS_PORT)
    server = tls_server(config.TLS_PORT) if config.TLS_DIR else ThreadingHTTPServer(("0.0.0.0", config.HTTP_PORT), Handler)
    if config.TLS_DIR and config.PLAIN_HTTP:
        plain = ThreadingHTTPServer(("0.0.0.0", config.HTTP_PORT), Handler)
        threading.Thread(target=plain.serve_forever, daemon=True).start()

    def shutdown(*_args) -> None:
        logger.info("doc_extractor_stopping")
        # shutdown() blocks until serve_forever() returns, which runs on this thread.
        threading.Thread(target=server.shutdown).start()

    signal.signal(signal.SIGTERM, shutdown)
    signal.signal(signal.SIGINT, shutdown)

    logger.info(f"doc_extractor_listening:port={server.server_port}")
    server.serve_forever()


if __name__ == "__main__":
    main()
