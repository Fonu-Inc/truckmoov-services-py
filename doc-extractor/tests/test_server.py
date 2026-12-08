import base64
import hashlib
import hmac
import http.client
import io
import json
import os
import socket
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from http.server import ThreadingHTTPServer

import pytest
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import auth
import config
import metrics
import ocr
import server
from ocr import DocumentUnreadableError, OcrLine, OcrPass, OcrUnavailableError

DEV_SECRET = "test-dev-secret"


def dev_token(caller: str = "auth", audience: str = "doc-extractor") -> str:
    payload = {
        "iss": "truckmoov-dev",
        "sub": f"system:serviceaccount:dev:{caller}",
        "aud": [audience],
        "exp": int(time.time()) + 3600,
    }
    encoded = base64.urlsafe_b64encode(
        json.dumps(payload, separators=(",", ":")).encode()
    ).rstrip(b"=").decode()
    signature = hmac.new(DEV_SECRET.encode(), encoded.encode(), hashlib.sha256).digest()
    return f"{encoded}.{base64.urlsafe_b64encode(signature).rstrip(b'=').decode()}"


@pytest.fixture
def url(monkeypatch):
    monkeypatch.setattr(
        server,
        "AUTH",
        auth.ServiceTokenVerifier(
            "doc-extractor", "auth", dev_secret=DEV_SECRET, in_cluster=False
        ),
    )
    monkeypatch.setattr(server, "ADMISSION", server.Admission(config.MAX_CONCURRENT_REQUESTS))
    ocr._SHUTDOWN.clear()
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_port}/extract"
    httpd.shutdown()
    httpd.server_close()
    ocr._SHUTDOWN.clear()


def document(content, mime_type="image/png"):
    return {
        "documentId": "d1",
        "documentType": "identification_card",
        "mimeType": mime_type,
        "contentBase64": base64.b64encode(content).decode(),
    }


def png(width: int = 40, height: int = 40) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), "white").save(buffer, format="PNG")
    return buffer.getvalue()


def pdf(pages: int) -> bytes:
    buffer = io.BytesIO()
    rendered = [Image.new("RGB", (595, 842), "white") for _ in range(pages)]
    rendered[0].save(
        buffer, format="PDF", save_all=True, append_images=rendered[1:], resolution=72
    )
    return buffer.getvalue()


def post_response(url, body, token=None, header=True, authorization=None):
    request = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST")
    if authorization is not None:
        request.add_header("Authorization", authorization)
    elif header:
        request.add_header("X-Service-Token", dev_token() if token is None else token)
    try:
        return urllib.request.urlopen(request)
    except urllib.error.HTTPError as error:
        return error


def post(url, body, token=None, header=True, authorization=None):
    response = post_response(url, body, token=token, header=header, authorization=authorization)
    try:
        return response.status, json.loads(response.read())
    finally:
        response.close()


def health(url):
    request = urllib.request.Request(url.replace("/extract", "/health"), method="GET")
    try:
        return urllib.request.urlopen(request)
    except urllib.error.HTTPError as error:
        return error


def fake_read_document(_content, _mime_type):
    lines = [
        OcrLine("ADDRESS: 12 MAZI FEDELIS STREET, IKEJA, LAGOS", (10, 10, 500, 40), 0.99),
        OcrLine("DATE OF ISSUE: 22/11/2024", (10, 60, 400, 90), 0.99),
    ]
    return OcrPass(lines, 0.99), OcrPass(lines, 0.99)


@pytest.fixture
def reading(monkeypatch):
    monkeypatch.setattr(server, "read_document", fake_read_document)


@pytest.fixture
def ready(monkeypatch):
    monkeypatch.setattr(
        server,
        "worker_status",
        lambda: {"status": "ok", "detail": "ready", "restarts": "1"},
    )


def test_rejects_a_request_with_no_token(url):
    assert post(url, document(b"x"), header=False)[0] == 401


def test_rejects_a_malformed_token(url):
    assert post(url, document(b"x"), token="not-a-token")[0] == 401


def test_rejects_a_token_with_non_ascii_text(url):
    assert post(url, document(b"x"), token="s3crét")[0] == 401


def test_rejects_a_token_for_another_service(url):
    assert post(url, document(b"x"), token=dev_token(audience="fleet"))[0] == 403


def test_rejects_a_token_for_another_caller(url):
    assert post(url, document(b"x"), token=dev_token(caller="dispatch"))[0] == 403


def test_accepts_the_token_in_the_standard_bearer_header(url, reading):
    status, body = post(
        url, document(b"x"), header=False, authorization=f"Bearer {dev_token()}"
    )

    assert status == 200
    assert body["fields"]


def test_accepts_the_token_in_the_custom_header(url, reading):
    status, _body = post(url, document(b"x"), token=dev_token())

    assert status == 200


def test_a_401_closes_the_connection_so_the_unread_body_is_not_the_next_request(url):
    parsed = urllib.parse.urlparse(url)
    connection = http.client.HTTPConnection(parsed.hostname, parsed.port, timeout=5)
    try:
        connection.request(
            "POST",
            parsed.path,
            body=json.dumps(document(b"x")),
            headers={"Content-Type": "application/json"},
        )
        response = connection.getresponse()
        assert response.status == 401
        assert (response.getheader("connection") or "").lower() == "close"
        response.read()
    finally:
        connection.close()


def test_accepts_a_valid_token_and_keeps_the_response_shape(url, reading):
    status, body = post(url, document(b"x"))

    assert status == 200
    assert set(body) == {
        "documentId",
        "documentType",
        "engine",
        "engineVersion",
        "extractedAt",
        "fields",
    }
    fields = {entry["field"]: entry for entry in body["fields"]}
    assert set(fields) == {
        "organization_name",
        "rc_number",
        "tax_identification_number",
        "identification_number",
        "address",
        "issued_on",
    }
    assert fields["address"]["value"] == "12 MAZI FEDELIS STREET, IKEJA, LAGOS"
    assert fields["issued_on"]["value"] == "22/11/2024"


def test_health_is_open_without_a_token(url, ready):
    response = health(url)
    try:
        assert response.status == 200
        body = json.loads(response.read())
        assert body["engine"] == "paddleocr"
        assert body["ready"] is True
    finally:
        response.close()


def test_health_reports_a_worker_that_is_still_loading(url, monkeypatch):
    monkeypatch.setattr(
        server,
        "worker_status",
        lambda: {"status": "loading", "detail": "loading the model", "restarts": "1"},
    )
    response = health(url)
    assert response.status == 503
    body = json.loads(response.read())
    assert body["status"] == "loading"
    assert body["ready"] is False


def test_health_reports_an_unhealthy_worker(url, monkeypatch):
    monkeypatch.setattr(
        server,
        "worker_status",
        lambda: {"status": "unhealthy", "detail": "predictor failed: could not execute", "restarts": "2"},
    )
    response = health(url)
    assert response.status == 503
    body = json.loads(response.read())
    assert body["status"] == "unhealthy"
    # No free text from the worker: this endpoint needs no token.
    assert "detail" not in body
    assert "could not execute" not in json.dumps(body)


def test_rejects_a_body_that_is_not_an_object(url):
    assert post(url, [])[0] == 400


@pytest.mark.parametrize("mime_type", ["image/png", "application/pdf"])
def test_rejects_an_unreadable_document_as_bad_input(url, mime_type):
    assert post(url, document(b"not a document", mime_type))[0] == 400


def test_rejects_an_image_with_too_many_pixels(url, monkeypatch):
    monkeypatch.setattr(config, "MAX_PAGE_PIXELS", 100)
    buffer = io.BytesIO()
    Image.new("RGB", (20, 20)).save(buffer, format="PNG")
    assert post(url, document(buffer.getvalue()))[0] == 400


def test_rejects_malformed_base64(url):
    body = document(b"x")
    body["contentBase64"] = "!!!!not base64!!!!"

    assert post(url, body)[0] == 400


def test_rejects_a_document_one_byte_over_the_limit(url):
    body = document(b"\0" * (config.MAX_DOCUMENT_BYTES + 1))

    assert post(url, body)[0] == 400


def test_rejects_a_pdf_declared_as_an_image(url):
    assert post(url, document(pdf(1), "image/png"))[0] == 400


def test_rejects_an_image_declared_as_a_pdf(url):
    assert post(url, document(png(), "application/pdf"))[0] == 400


def test_rejects_a_document_with_more_pages_than_the_limit(url):
    assert post(url, document(pdf(config.MAX_PAGES + 1), "application/pdf"))[0] == 400


def test_rejects_an_oversized_identifier(url):
    body = document(b"x")
    body["documentId"] = "d" * (config.MAX_FIELD_LENGTH + 1)

    assert post(url, body)[0] == 400


def test_answers_422_for_a_document_the_engine_could_not_read(url, monkeypatch):
    def unreadable(_content, _mime_type):
        raise DocumentUnreadableError("The document could not be read")

    monkeypatch.setattr(server, "read_document", unreadable)
    response = post_response(url, document(b"x"))
    try:
        assert response.status == 422
        assert json.loads(response.read()) == {"error": "document_unreadable"}
    finally:
        response.close()


def test_an_unexpected_failure_is_answered_422_without_its_message(url, monkeypatch, caplog):
    def buggy(_content, _mime_type):
        raise RuntimeError("a document-derived string")

    monkeypatch.setattr(server, "read_document", buggy)
    response = post_response(url, document(b"x"))
    try:
        assert response.status == 422
        body = response.read().decode()
        assert json.loads(body) == {"error": "document_unreadable"}
        assert "document-derived" not in body
    finally:
        response.close()

    logged = " ".join(record.getMessage() for record in caplog.records)
    assert "document_unreadable" in logged
    assert "document-derived" not in logged


def test_refuses_new_work_while_shutting_down(url):
    ocr.begin_shutdown()

    response = post_response(url, document(b"x"))
    try:
        assert response.status == 503
        assert response.headers["retry-after"] == "30"
    finally:
        response.close()


def test_the_outcome_metric_is_not_labelled_by_document_type():
    assert metrics.EXTRACTION_TOTAL._labelnames == ("result",)


def test_reports_an_unavailable_worker_as_503_with_retry_after(url, monkeypatch):
    def unavailable(_content, _mime_type):
        raise OcrUnavailableError("The OCR worker did not answer in time")

    monkeypatch.setattr(server, "read_document", unavailable)
    response = post_response(url, document(b"x"))
    try:
        assert response.status == 503
        assert response.headers["retry-after"] == "30"
    finally:
        response.close()


def test_refuses_a_request_above_the_admission_limit_immediately(url, monkeypatch):
    monkeypatch.setattr(server, "ADMISSION", server.Admission(1))
    entered = threading.Event()
    release = threading.Event()

    def blocking(_content, _mime_type):
        entered.set()
        release.wait(5)
        return fake_read_document(b"", "")

    monkeypatch.setattr(server, "read_document", blocking)

    first = threading.Thread(target=lambda: post(url, document(b"x")))
    first.start()
    try:
        assert entered.wait(2)
        started_at = time.monotonic()
        response = post_response(url, document(b"x"))
        assert response.status == 503
        assert response.headers["retry-after"] == "5"
        assert time.monotonic() - started_at < 2
        response.close()
    finally:
        release.set()
        first.join(5)


def test_admission_reports_drained_only_after_the_last_request_leaves():
    admission = server.Admission(2)
    assert admission.try_enter()
    assert admission.try_enter()
    assert not admission.try_enter()

    assert admission.wait_idle(0.05) is False
    admission.leave()
    assert admission.wait_idle(0.05) is False
    admission.leave()

    assert admission.wait_idle(0.05) is True


def test_a_body_that_never_arrives_does_not_hold_the_thread(url, monkeypatch):
    monkeypatch.setattr(server.Handler, "timeout", 0.3)
    parsed = urllib.parse.urlparse(url)
    token = dev_token()
    sock = socket.create_connection((parsed.hostname, parsed.port), timeout=5)
    received = b""
    started_at = time.monotonic()
    try:
        sock.sendall(
            (
                "POST /extract HTTP/1.1\r\n"
                "Host: localhost\r\n"
                "Content-Type: application/json\r\n"
                f"Content-Length: 1000\r\n"
                f"X-Service-Token: {token}\r\n"
                "\r\n"
                "{"
            ).encode()
        )
        while time.monotonic() - started_at < 5:
            chunk = sock.recv(4096)
            if not chunk:
                break
            received += chunk
            if b"\r\n\r\n" in received:
                break
    finally:
        sock.close()

    assert time.monotonic() - started_at < 5
    # Either a clean 400 or a closed connection; never a hung handler.
    assert received == b"" or b" 400 " in received


def test_ten_parallel_requests_all_return_the_same_fields(url, reading):
    with ThreadPoolExecutor(max_workers=10) as pool:
        responses = list(pool.map(lambda _: post(url, document(b"x")), range(10)))

    assert [status for status, _ in responses] == [200] * 10
    first = responses[0][1]
    for _, body in responses[1:]:
        assert body["fields"] == first["fields"]


def test_a_new_connection_works_after_the_first_one_disconnects(url, reading):
    parsed = urllib.parse.urlparse(url)
    body = json.dumps(document(b"x"))
    headers = {"X-Service-Token": dev_token(), "Content-Type": "application/json"}

    def once():
        connection = http.client.HTTPConnection(parsed.hostname, parsed.port, timeout=10)
        try:
            connection.request("POST", parsed.path, body=body, headers=headers)
            response = connection.getresponse()
            payload = json.loads(response.read())
            return response.status, payload
        finally:
            # Close abruptly, the way the first client in the report did.
            connection.close()

    first = once()
    second = once()
    third = once()

    assert [first[0], second[0], third[0]] == [200, 200, 200]
    assert second[1]["fields"] == first[1]["fields"]
    assert third[1]["fields"] == first[1]["fields"]
