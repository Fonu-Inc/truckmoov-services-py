import base64
import io
import json
import os
import sys
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import config  # noqa: E402
import server  # noqa: E402


@pytest.fixture
def url(monkeypatch):
    monkeypatch.setattr(config, "DOC_EXTRACTOR_AUTH_TOKEN", "s3cret")
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_port}/extract"
    httpd.shutdown()


def post(url, body, token="s3cret"):
    request = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST")
    request.add_header("Authorization", f"Bearer {token}")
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


def test_rejects_a_token_with_non_ascii_text(url):
    assert post(url, document(b"x", "image/png"), token="s3crét") == 401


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
