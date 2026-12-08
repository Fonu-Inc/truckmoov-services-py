import io
import os
import sys
import threading
import time
import types
from functools import lru_cache

import pytest
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import config
import ocr
from ocr import (
    DocumentUnreadableError,
    OcrBusyError,
    OcrUnavailableError,
    read_document,
    worker_status,
)


@pytest.fixture(autouse=True)
def fresh_worker_state():
    """Each test starts from a worker that has served a document."""
    worker = ocr._WORKER
    worker._broken = False
    worker._engine_failures = 0
    worker._healthy = True
    worker._ready = True
    worker._detail = "ready"
    ocr._SHUTDOWN.clear()
    yield
    ocr._SHUTDOWN.clear()


def png(width: int = 400, height: int = 500) -> bytes:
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


class ThreadBoundReader:
    """A predictor with the same thread affinity as Paddle's."""

    def __init__(self) -> None:
        self.owner: int | None = None
        self.calls = 0

    def ocr(self, image, cls=True):
        identity = threading.get_ident()
        if self.owner is None:
            self.owner = identity
        elif self.owner != identity:
            raise RuntimeError("could not execute a primitive")
        self.calls += 1
        return [
            [
                [[[0, 0], [300, 0], [300, 30], [0, 30]], ("ADDRESS: 12 MAZI FEDELIS STREET", 0.99)]
            ]
        ]


class FailingReader(ThreadBoundReader):
    def __init__(self) -> None:
        super().__init__()
        self.fail = True

    def ocr(self, image, cls=True):
        if self.fail:
            raise RuntimeError("could not execute a primitive")
        return super().ocr(image, cls)


class SparsePageReader(ThreadBoundReader):
    """Finds three lines on the whole page and four in a horizontal band."""

    def ocr(self, image, cls=True):
        identity = threading.get_ident()
        if self.owner is None:
            self.owner = identity
        elif self.owner != identity:
            raise RuntimeError("could not execute a primitive")
        self.calls += 1

        if image.shape[0] >= 1200:
            texts = ["FEDERAL REPUBLIC OF NIGERIA", "22/05/2022", "PAGE 1 OF 1"]
        else:
            texts = [
                "FEDERAL REPUBLIC OF NIGERIA",
                "ADDRESS: 23 RING ROAD, KADUNA SOUTH, KADUNA",
                "22/05/2022",
                "PAGE 1 OF 1",
            ]
        return [
            [
                [
                    [[0, index * 100], [900, index * 100], [900, index * 100 + 40], [0, index * 100 + 40]],
                    (text, 0.9),
                ]
                for index, text in enumerate(texts)
            ]
        ]


def read(content: bytes):
    return read_document(content, "image/png")


def wait_for(predicate, timeout: float = 2.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return False


def test_read_document_works_from_two_threads_then_the_first_again(monkeypatch):
    reader = ThreadBoundReader()
    monkeypatch.setattr(ocr, "_reader", lambda: reader)

    results = [None, None, None]
    errors = []

    def call(index):
        try:
            results[index] = read(png())
        except Exception as error:  # noqa: BLE001 - asserted below
            errors.append(error)

    first = threading.Thread(target=call, args=(0,))
    second = threading.Thread(target=call, args=(1,))
    first.start()
    second.start()
    first.join()
    second.join()
    call(2)

    assert errors == []
    texts = [result[0].lines[0].text for result in results]
    assert texts == ["ADDRESS: 12 MAZI FEDELIS STREET"] * 3
    # Only the worker ever touched the predictor.
    assert reader.owner is not None
    assert reader.owner != threading.get_ident()


def test_a_document_the_engine_fails_on_is_retried_once_on_a_fresh_predictor(monkeypatch):
    builds: list[ThreadBoundReader] = []

    class FailsOnFirstBuild(ThreadBoundReader):
        def ocr(self, image, cls=True):
            if not builds[1:]:
                raise RuntimeError("could not execute a primitive")
            return super().ocr(image, cls=True)

    @lru_cache(maxsize=1)
    def factory():
        reader = FailsOnFirstBuild()
        builds.append(reader)
        return reader

    monkeypatch.setattr(ocr, "_reader", factory)

    first, _second = read(png())

    assert len(builds) == 2
    assert first.lines[0].text == "ADDRESS: 12 MAZI FEDELIS STREET"
    assert worker_status()["status"] == "ok"


def test_a_document_the_engine_fails_on_twice_is_unreadable_but_not_a_broken_worker(monkeypatch):
    reader = FailingReader()
    monkeypatch.setattr(ocr, "_reader", lambda: reader)

    with pytest.raises(DocumentUnreadableError):
        read(png())

    # One poison document is a 422, not a worker failure.
    assert worker_status()["status"] == "ok"

    reader.fail = False
    result = read(png())
    assert result[0].lines[0].text == "ADDRESS: 12 MAZI FEDELIS STREET"


def test_consecutive_unreadable_documents_mark_the_worker_unhealthy_and_refuse_work(monkeypatch):
    reader = FailingReader()
    monkeypatch.setattr(ocr, "_reader", lambda: reader)

    for index in range(config.MAX_CONSECUTIVE_ENGINE_FAILURES):
        with pytest.raises(DocumentUnreadableError):
            read_document(png(400 + index, 500), "image/png")
        if index < config.MAX_CONSECUTIVE_ENGINE_FAILURES - 1:
            assert worker_status()["status"] == "ok"

    assert worker_status()["status"] == "unhealthy"
    with pytest.raises(OcrUnavailableError):
        read(png())


def test_one_success_resets_the_consecutive_failure_count(monkeypatch):
    reader = FailingReader()
    monkeypatch.setattr(ocr, "_reader", lambda: reader)

    for _ in range(config.MAX_CONSECUTIVE_ENGINE_FAILURES - 1):
        with pytest.raises(DocumentUnreadableError):
            read(png())

    reader.fail = False
    read(png())
    assert worker_status()["status"] == "ok"
    assert ocr._WORKER._engine_failures == 0

    # A fresh run of failures still stops one short of the threshold.
    reader.fail = True
    for _ in range(config.MAX_CONSECUTIVE_ENGINE_FAILURES - 1):
        with pytest.raises(DocumentUnreadableError):
            read(png())

    assert worker_status()["status"] == "ok"


def test_a_shutting_down_service_refuses_new_work(monkeypatch):
    reader = ThreadBoundReader()
    monkeypatch.setattr(ocr, "_reader", lambda: reader)
    ocr.begin_shutdown()

    with pytest.raises(OcrUnavailableError):
        read(png())
    assert reader.calls == 0


def test_a_sparse_page_is_read_again_in_bands(monkeypatch):
    reader = SparsePageReader()
    monkeypatch.setattr(ocr, "_reader", lambda: reader)

    first, _second = read(png(900, 1600))

    texts = [line.text for line in first.lines]
    assert any("23 RING ROAD" in text for text in texts)
    assert reader.calls > 2


def test_an_unsupported_document_never_reaches_the_predictor(monkeypatch):
    reader = ThreadBoundReader()
    monkeypatch.setattr(ocr, "_reader", lambda: reader)

    with pytest.raises(ocr.UnsupportedDocumentError):
        read_document(b"not a document", "text/plain")

    assert reader.calls == 0


def test_a_truncated_image_is_bad_input_not_a_worker_failure(monkeypatch):
    reader = ThreadBoundReader()
    monkeypatch.setattr(ocr, "_reader", lambda: reader)
    truncated = png()[:80]

    with pytest.raises(ocr.UnsupportedDocumentError):
        read(truncated)

    # Rendering happens on the worker now, so the error has to survive the
    # future: a bad upload must be a 400, not a broken worker.
    assert read(png())[0].lines[0].text == "ADDRESS: 12 MAZI FEDELIS STREET"
    assert worker_status()["status"] == "ok"


def test_a_document_with_too_many_pages_is_refused(monkeypatch):
    reader = ThreadBoundReader()
    monkeypatch.setattr(ocr, "_reader", lambda: reader)

    with pytest.raises(ocr.UnsupportedDocumentError):
        read_document(pdf(6), "application/pdf")

    assert reader.calls == 0


def test_check_mime_type_calls_no_native_library(monkeypatch):
    import pypdfium2
    from PIL import Image as PillowImage

    def forbidden(*_args, **_kwargs):
        raise AssertionError("native library used on the request thread")

    monkeypatch.setattr(pypdfium2, "PdfDocument", forbidden)
    monkeypatch.setattr(PillowImage, "open", forbidden)

    ocr._check_mime_type(pdf(1), "application/pdf")
    ocr._check_mime_type(png(), "image/png")
    with pytest.raises(ocr.UnsupportedDocumentError):
        ocr._check_mime_type(pdf(1), "image/png")


def test_pdfium_and_pillow_only_ever_run_on_the_worker_thread(monkeypatch):
    import pypdfium2
    from PIL import Image as PillowImage

    reader = ThreadBoundReader()
    monkeypatch.setattr(ocr, "_reader", lambda: reader)

    calls: list[tuple[str, int]] = []
    original_pdf_document = pypdfium2.PdfDocument
    original_open = PillowImage.open

    class RecordingDocument:
        def __init__(self, *args, **kwargs):
            calls.append(("pdfium", threading.get_ident()))
            self._document = original_pdf_document(*args, **kwargs)

        def __len__(self):
            return len(self._document)

        def __getitem__(self, index):
            return self._document[index]

        def close(self):
            self._document.close()

    def recording_open(*args, **kwargs):
        calls.append(("pillow", threading.get_ident()))
        return original_open(*args, **kwargs)

    monkeypatch.setattr(pypdfium2, "PdfDocument", RecordingDocument)
    monkeypatch.setattr(PillowImage, "open", recording_open)

    documents = [(pdf(1), "application/pdf"), (png(), "image/png")] * 2
    errors: list[BaseException] = []

    def call(document):
        try:
            read_document(*document)
        except BaseException as error:  # noqa: BLE001 - asserted below
            errors.append(error)

    threads = [threading.Thread(target=call, args=(document,)) for document in documents]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(30)

    assert errors == []
    assert {name for name, _ident in calls} == {"pdfium", "pillow"}
    identities = {ident for _name, ident in calls}
    assert len(identities) == 1
    assert threading.get_ident() not in identities


def test_a_document_at_the_page_limit_is_accepted(monkeypatch):
    reader = ThreadBoundReader()
    monkeypatch.setattr(ocr, "_reader", lambda: reader)

    first, second = read_document(pdf(5), "application/pdf")

    assert first.lines and second.lines


class TestWorkerQueue:
    def test_a_full_queue_is_refused_immediately(self):
        worker = ocr._OcrWorker(max_queue=1)
        started = threading.Event()
        release = threading.Event()

        def blocking():
            started.set()
            release.wait(5)
            return "first"

        first = threading.Thread(target=worker.run, args=(blocking, 5))
        first.start()
        assert started.wait(2)

        second = threading.Thread(target=worker.run, args=(lambda: "second", 5))
        second.start()
        assert wait_for(lambda: worker._queue.qsize() == 1)

        started_at = time.monotonic()
        with pytest.raises(OcrBusyError):
            worker.run(lambda: "third", timeout=5)
        assert time.monotonic() - started_at < 1

        release.set()
        first.join(5)
        second.join(5)
        assert not first.is_alive() and not second.is_alive()

    def test_a_job_whose_caller_gave_up_before_it_started_never_runs(self):
        worker = ocr._OcrWorker(max_queue=2)
        started = threading.Event()
        release = threading.Event()
        ran: list[str] = []

        def blocking():
            started.set()
            release.wait(5)
            return "first"

        first = threading.Thread(target=worker.run, args=(blocking, 5))
        first.start()
        assert started.wait(2)

        with pytest.raises(OcrBusyError):
            worker.run(lambda: ran.append("abandoned"), timeout=0.05)

        release.set()
        first.join(5)
        # The worker is free again; give it a moment to have run anything queued.
        time.sleep(0.1)
        assert ran == []

    def test_a_job_that_overruns_its_deadline_is_reported_and_left_to_finish(self):
        worker = ocr._OcrWorker()
        started = threading.Event()
        release = threading.Event()

        def slow():
            started.set()
            release.wait(5)
            return "slow"

        with pytest.raises(OcrUnavailableError):
            worker.run(slow, timeout=0.1)
        assert started.is_set()
        assert worker.status()["status"] == "unhealthy"
        # The predictor is not replaced: it is still executing the call. Doing
        # that is what segfaulted the process, so the count must stay zero.
        assert worker.status()["restarts"] == "0"

        release.set()
        assert wait_for(lambda: worker.status()["status"] == "ok")
        # Same thread, same predictor, and the next request is served.
        assert worker.run(lambda: "after", timeout=5) == "after"
        assert worker.status()["restarts"] == "0"

    def test_a_dead_worker_thread_is_restarted_and_fails_that_request(self):
        worker = ocr._OcrWorker()
        assert worker.run(lambda: "first", timeout=5) == "first"

        dead = threading.Thread(target=lambda: None)
        dead.start()
        dead.join()
        worker._thread = dead

        with pytest.raises(OcrUnavailableError):
            worker.run(lambda: "second", timeout=5)

        assert worker.run(lambda: "third", timeout=5) == "third"

    def test_a_fresh_worker_reports_loading_not_ready(self):
        status = ocr._OcrWorker().status()

        assert status["status"] == "loading"
        # A first start is not a restart; otherwise every deploy looks broken.
        assert status["restarts"] == "0"

    def test_a_restart_is_counted_and_a_first_start_is_not(self):
        worker = ocr._OcrWorker()
        assert worker.run(lambda: "first", timeout=5) == "first"
        assert worker.status()["restarts"] == "0"

        dead = threading.Thread(target=lambda: None)
        dead.start()
        dead.join()
        worker._thread = dead
        with pytest.raises(OcrUnavailableError):
            worker.run(lambda: "second", timeout=5)

        assert worker.status()["restarts"] == "1"


def test_the_predictor_follows_the_container_cpu_allowance(monkeypatch):
    monkeypatch.setattr(config, "CPU_THREADS", 3)

    options = ocr._paddle_options()

    assert options["cpu_threads"] == 3
    assert options["use_angle_cls"] is True
    assert options["show_log"] is False


def test_the_reader_is_built_with_those_options(monkeypatch):
    seen = {}

    class FakePaddleOCR:
        def __init__(self, **kwargs):
            seen.update(kwargs)

    fake = types.ModuleType("paddleocr")
    fake.PaddleOCR = FakePaddleOCR
    monkeypatch.setitem(sys.modules, "paddleocr", fake)
    ocr._reader.cache_clear()
    try:
        assert isinstance(ocr._reader(), FakePaddleOCR)
    finally:
        ocr._reader.cache_clear()

    assert seen == ocr._paddle_options()


def test_warmup_loads_the_model_without_a_request(monkeypatch):
    reader = ThreadBoundReader()
    monkeypatch.setattr(ocr, "_reader", lambda: reader)

    ocr.warmup()

    assert reader.calls == 0  # loading is not a read
    assert worker_status()["status"] == "ok"
