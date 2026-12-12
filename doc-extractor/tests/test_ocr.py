import os
import sys
import threading

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import config  # noqa: E402
import ocr  # noqa: E402
from ocr import EngineUnavailableError, OcrPass, OcrWorker  # noqa: E402


class Engine:
    def __init__(self, built_on):
        self.built_on = built_on


def started(build):
    worker = OcrWorker(build=build)
    worker.start()
    assert worker.wait_until_ready(5)
    return worker


def test_refuses_work_before_the_engine_is_ready():
    with pytest.raises(EngineUnavailableError):
        OcrWorker(build=lambda: Engine(None)).run(lambda engine: None)


def test_runs_every_read_on_the_thread_that_built_the_engine():
    worker = started(lambda: Engine(threading.get_ident()))
    seen = []

    def call():
        seen.append(worker.run(lambda engine: (engine.built_on, threading.get_ident())))

    callers = [threading.Thread(target=call) for _ in range(4)]
    for caller in callers:
        caller.start()
    for caller in callers:
        caller.join()

    assert len(seen) == 4
    assert all(built_on == ran_on for built_on, ran_on in seen)
    assert len(set(seen)) == 1


def test_rebuilds_the_engine_and_retries_once_after_a_failure():
    builds = []
    worker = started(lambda: builds.append(1) or Engine(len(builds)))

    def flaky(engine):
        if engine.built_on == 1:
            raise RuntimeError("could not execute a primitive")
        return "read"

    assert worker.run(flaky) == "read"
    assert len(builds) == 2
    assert worker.healthy


def test_reports_unhealthy_when_the_engine_keeps_failing(monkeypatch):
    monkeypatch.setattr(config, "OCR_MAX_ENGINE_FAILURES", 2)
    worker = started(lambda: Engine(None))

    def broken(engine):
        raise RuntimeError("could not execute a primitive")

    for _ in range(2):
        with pytest.raises(RuntimeError):
            worker.run(broken)

    assert not worker.healthy


def test_a_good_read_clears_earlier_failures(monkeypatch):
    monkeypatch.setattr(config, "OCR_MAX_ENGINE_FAILURES", 2)
    worker = started(lambda: Engine(None))

    with pytest.raises(ZeroDivisionError):
        worker.run(lambda engine: 1 / 0)
    worker.run(lambda engine: None)
    with pytest.raises(ZeroDivisionError):
        worker.run(lambda engine: 1 / 0)

    assert worker.healthy


def test_reports_unhealthy_when_the_engine_never_loads():
    def fail():
        raise RuntimeError("no models")

    worker = OcrWorker(build=fail)
    worker.start()
    worker._thread.join(5)

    assert not worker.ready
    assert not worker.healthy


def test_scores_a_value_by_the_lines_it_was_read_from():
    read = OcrPass(lines=["Surname", "ADEBAYO", "NIN", "12345678901"], confidences=[0.99, 0.7, 0.98, 0.95])

    assert read.confidence_of("ADEBAYO") == 0.7
    assert read.confidence_of("12345678901") == 0.95


def test_drops_a_request_that_waited_too_long_for_the_reader(monkeypatch):
    monkeypatch.setattr(config, "QUEUE_WAIT_SECONDS", 0.05)
    with ocr._LOCK, pytest.raises(EngineUnavailableError, match="busy"):
        ocr.read_document(b"", "application/pdf", lambda first: False, 1)


def test_renders_no_more_pages_than_asked_for():
    import io

    from PIL import Image

    pages = [Image.new("RGB", (200, 280), "white") for _ in range(3)]
    pdf = io.BytesIO()
    pages[0].save(pdf, "PDF", save_all=True, append_images=pages[1:])

    assert len(ocr._render_pages(pdf.getvalue(), "application/pdf", 1)) == 1
    assert len(ocr._render_pages(pdf.getvalue(), "application/pdf", 5)) == 3
