import base64
import io
import json
import os
import socket
import ssl
import subprocess
import sys
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import config  # noqa: E402
import server  # noqa: E402
from service_auth import ServiceTokenVerifier, dev_token  # noqa: E402

SECRET = "s3cret"


@pytest.fixture
def url(monkeypatch):
    monkeypatch.delenv("KUBERNETES_SERVICE_HOST", raising=False)
    monkeypatch.setattr(
        server, "VERIFIER", ServiceTokenVerifier("doc-extractor", frozenset({"auth"}), SECRET)
    )
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_port}/extract"
    httpd.shutdown()


def post(url, body, token=None):
    request = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST")
    request.add_header("x-service-token", token or dev_token(SECRET, "auth", "doc-extractor"))
    try:
        with urllib.request.urlopen(request) as response:
            return response.status
    except urllib.error.HTTPError as error:
        return error.code


def document(content, mime_type):
    return {
        "documentId": "d1",
        "documentType": "cac",
        "mimeType": mime_type,
        "contentBase64": base64.b64encode(content).decode(),
    }


def test_rejects_a_wrong_token(url):
    assert post(url, document(b"x", "image/png"), token="wrong") == 401


def test_rejects_a_token_signed_with_another_secret(url):
    token = dev_token("other", "auth", "doc-extractor")
    assert post(url, document(b"x", "image/png"), token=token) == 401


def test_rejects_a_caller_other_than_auth(url):
    token = dev_token(SECRET, "fleet", "doc-extractor")
    assert post(url, document(b"x", "image/png"), token=token) == 401


def test_rejects_a_token_for_another_audience(url):
    token = dev_token(SECRET, "auth", "fleet")
    assert post(url, document(b"x", "image/png"), token=token) == 401


def test_rejects_a_body_that_is_not_an_object(url):
    assert post(url, []) == 400


@pytest.mark.parametrize("mime_type", ["image/png", "application/pdf"])
def test_rejects_an_unreadable_document_as_bad_input(url, mime_type):
    assert post(url, document(b"not a document", mime_type)) == 400


def test_rejects_an_image_with_too_many_pixels(url, monkeypatch):
    from PIL import Image

    monkeypatch.setattr(config, "MAX_PAGE_PIXELS", 100)
    buffer = io.BytesIO()
    Image.new("RGB", (20, 20)).save(buffer, format="PNG")
    assert post(url, document(buffer.getvalue(), "image/png")) == 400


class StubWorker:
    def __init__(self, ready, healthy):
        self.ready = ready
        self.healthy = healthy


@pytest.mark.parametrize(
    "ready,healthy,status",
    [(True, True, 200), (False, True, 503), (True, False, 503), (False, False, 503)],
)
def test_health_reports_ok_only_once_the_engine_is_warm_and_working(
    url, monkeypatch, ready, healthy, status
):
    monkeypatch.setattr(server, "WORKER", StubWorker(ready, healthy))
    try:
        with urllib.request.urlopen(url.replace("/extract", "/health")) as response:
            assert response.status == status
    except urllib.error.HTTPError as error:
        assert error.code == status


def test_serves_tls_and_a_silent_caller_does_not_block_others(tmp_path, monkeypatch):
    subprocess.run(
        ["openssl", "req", "-x509", "-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:prime256v1", "-nodes",
         "-days", "1", "-subj", "/CN=localhost", "-addext", "subjectAltName=DNS:localhost",
         "-keyout", tmp_path / "tls.key", "-out", tmp_path / "tls.crt"],
        check=True, capture_output=True,
    )
    monkeypatch.setattr(config, "TLS_DIR", str(tmp_path))
    httpd = server.tls_server(0)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    trusted = ssl.create_default_context(cafile=tmp_path / "tls.crt")
    with socket.create_connection(("localhost", httpd.server_port)):
        with pytest.raises(urllib.error.HTTPError) as answer:
            urllib.request.urlopen(f"https://localhost:{httpd.server_port}/nothing", context=trusted, timeout=5)
    assert answer.value.code == 404
    httpd.shutdown()
