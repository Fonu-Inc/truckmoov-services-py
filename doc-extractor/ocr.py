"""PaddleOCR on one worker thread, with the two passes the reconciler needs.

One thread owns the predictor, the PDF renderer and the image decoder, because
none of them is safe to enter from two threads at once. Request threads only
hand work to it through a bounded queue.
"""

from __future__ import annotations

import io
import logging
import os
import queue
import threading
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import Future
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, TypeVar

import config

if TYPE_CHECKING:
    from PIL.Image import Image

logger = logging.getLogger(__name__)

ENGINE = "paddleocr"

T = TypeVar("T")

SUPPORTED_MIME_TYPES = ("image/png", "image/jpeg", "application/pdf")

# Magic bytes, and how far into the file a PDF signature may start.
_SIGNATURES = {
    "application/pdf": (b"%PDF-", 1024),
    "image/png": (b"\x89PNG\r\n\x1a\n", 0),
    "image/jpeg": (b"\xff\xd8\xff", 0),
}


class UnsupportedDocumentError(Exception):
    """Bad input: the upload cannot be read at all. Answered 400, never retried."""


class DocumentUnreadableError(Exception):
    """The engine failed twice on this document. Answered 422, never retried."""


class OcrEngineError(RuntimeError):
    """The predictor raised; a fresh one is built for the next document."""


class OcrBusyError(RuntimeError):
    """The worker could not take the job: its queue is full, or too slow."""


class OcrUnavailableError(RuntimeError):
    """The worker is stopped, still loading, failing or shutting down."""


@dataclass(frozen=True)
class OcrLine:
    """One line the engine found: its text, its box and its confidence."""

    text: str
    box: tuple[float, float, float, float] | None = None
    confidence: float = 0.0


@dataclass(frozen=True)
class OcrPass:
    """One reading of a document: lines in detector order, mean confidence."""

    lines: list[OcrLine]
    mean_confidence: float


_SHUTDOWN = threading.Event()


def begin_shutdown() -> None:
    """Refuses new work; requests already queued keep their slot."""
    _SHUTDOWN.set()


def _paddle_options() -> dict:
    return {
        "use_angle_cls": True,
        "lang": config.OCR_LANGUAGE,
        "show_log": False,
        # Paddle defaults to 10 threads per model, five times a 2-CPU allowance;
        # paddle.set_num_threads does not exist in Paddle 3.
        "cpu_threads": config.CPU_THREADS,
    }


@lru_cache(maxsize=1)
def _reader():
    # Loading costs seconds and hundreds of megabytes, so it happens once per
    # process and never at import time, which keeps the unit tests model-free.
    os.environ.setdefault("OMP_NUM_THREADS", str(config.CPU_THREADS))

    from paddleocr import PaddleOCR

    return PaddleOCR(**_paddle_options())


def engine_version() -> str:
    try:
        import paddleocr

        return str(getattr(paddleocr, "__version__", "unknown"))
    except Exception:  # noqa: BLE001 - the model is optional here
        # pragma: no cover - only when the model is absent
        return "unavailable"


def _reset_reader() -> None:
    """Drops the predictor so the next call builds a fresh one on the worker."""
    cache_clear = getattr(_reader, "cache_clear", None)
    if cache_clear is not None:
        cache_clear()


class _OcrWorker:
    """One thread that owns the predictor and a bounded queue of work for it."""

    def __init__(self, max_queue: int | None = None) -> None:
        self._max_queue = config.OCR_MAX_QUEUE if max_queue is None else max_queue
        self._queue: queue.Queue = queue.Queue(maxsize=self._max_queue)
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._healthy = True
        self._ready = False
        self._detail = "not started"
        self._restarts = 0
        self._started = False
        self._engine_failures = 0
        self._broken = False

    def run(self, job: Callable[[], T], timeout: float) -> T:
        future: Future[T] = Future()
        with self._lock:
            # Five different documents in a row that the engine cannot read
            # means the engine, not the documents; only a restart clears it.
            if self._broken:
                raise OcrUnavailableError("The OCR engine is failing")

            if self._thread is not None and not self._thread.is_alive():
                # Restart it, but fail this request: its result died with it.
                self._thread = None
                self._healthy = False
                self._detail = "worker stopped and was restarted"
                self._start_locked()
                raise OcrUnavailableError("The OCR worker stopped")

            if self._thread is None:
                self._start_locked()

            try:
                self._queue.put_nowait((job, future))
            except queue.Full as error:
                raise OcrBusyError("The OCR worker is saturated") from error

        try:
            return future.result(timeout=timeout)
        except FutureTimeout as error:
            # True means it never started: drop it and leave the worker alone.
            if future.cancel():
                raise OcrBusyError("The OCR worker is saturated") from error

            # Still inside the predictor, so it must not be dropped here.
            with self._lock:
                self._healthy = False
                self._detail = "did not answer in time"
            raise OcrUnavailableError("The OCR worker did not answer in time") from error

    def status(self) -> dict[str, str]:
        with self._lock:
            if self._thread is not None and not self._thread.is_alive():
                return {
                    "status": "unhealthy",
                    "detail": "worker thread stopped",
                    "restarts": str(self._restarts),
                }
            if not self._healthy:
                return {
                    "status": "unhealthy",
                    "detail": self._detail,
                    "restarts": str(self._restarts),
                }
            if not self._ready:
                return {
                    "status": "loading",
                    "detail": "loading the model",
                    "restarts": str(self._restarts),
                }
            return {"status": "ok", "detail": "ready", "restarts": str(self._restarts)}

    def _start_locked(self) -> None:
        # Each thread gets its own queue, so an abandoned thread can only
        # finish work nobody is waiting for.
        self._queue = queue.Queue(maxsize=self._max_queue)
        self._thread = threading.Thread(
            target=self._loop, args=(self._queue,), name="ocr-worker", daemon=True
        )
        self._thread.start()
        # The first start is not a restart, or a rolling deploy looks broken.
        if self._started:
            self._restarts += 1
        self._started = True

    def _loop(self, work: queue.Queue) -> None:
        while True:
            job, future = work.get()
            try:
                if not future.set_running_or_notify_cancel():
                    continue
                value = job()
            except DocumentUnreadableError as error:
                self._unreadable()
                future.set_exception(error)
            except OcrEngineError:
                _reset_reader()
                with self._lock:
                    self._healthy = False
                    self._detail = "predictor failed"
                future.set_exception(OcrEngineError("The OCR engine failed"))
            except BaseException as error:  # noqa: BLE001 - handed to the caller
                future.set_exception(error)
            else:
                with self._lock:
                    self._engine_failures = 0
                    self._broken = False
                    self._ready = True
                    self._healthy = True
                    self._detail = "ready"
                future.set_result(value)
            finally:
                work.task_done()

    def _unreadable(self) -> None:
        """Counts consecutive unreadable documents; trips on a broken engine."""
        with self._lock:
            self._engine_failures += 1
            if self._engine_failures < config.MAX_CONSECUTIVE_ENGINE_FAILURES:
                return
            self._broken = True
            self._healthy = False
            self._detail = "engine failing"
        _reset_reader()


_WORKER = _OcrWorker()


def worker_status() -> dict[str, str]:
    return _WORKER.status()


def warmup() -> None:
    """Loads the predictor before the first request, on its owning thread."""
    try:
        _WORKER.run(_reader, timeout=config.OCR_WARMUP_TIMEOUT_SECONDS)
    except (OcrBusyError, OcrUnavailableError, OcrEngineError):
        # /health reports the worker's state; the reason is not exposed.
        logger.warning("ocr_warmup_failed")
    except Exception:  # noqa: BLE001 - a warmup failure is not fatal
        logger.warning("ocr_warmup_failed")


def read_document(content: bytes, mime_type: str) -> tuple[OcrPass, OcrPass]:
    """Reads the document twice, both times on the worker."""
    if mime_type not in SUPPORTED_MIME_TYPES:
        raise UnsupportedDocumentError(f"Cannot read a {mime_type} document")
    if _SHUTDOWN.is_set():
        raise OcrUnavailableError("The service is shutting down")

    # Pure-Python checks only: a wrong envelope never takes a worker slot.
    _check_mime_type(content, mime_type)

    return _WORKER.run(
        lambda: _read_with_retry(content, mime_type),
        timeout=config.OCR_WORKER_TIMEOUT_SECONDS,
    )


def _read_with_retry(content: bytes, mime_type: str) -> tuple[OcrPass, OcrPass]:
    """One read; on an engine failure a fresh predictor and one retry."""
    try:
        return _read_document(content, mime_type)
    except UnsupportedDocumentError:
        raise
    except Exception as first:  # noqa: BLE001 - the retry decides the class
        logger.warning(f"ocr_engine_retry:{type(first).__name__}")
        _reset_reader()
        try:
            return _read_document(content, mime_type)
        except UnsupportedDocumentError:
            raise
        except Exception as second:
            logger.warning(f"ocr_engine_failed:{type(second).__name__}")
            raise DocumentUnreadableError("The document could not be read") from second


def _read_document(content: bytes, mime_type: str) -> tuple[OcrPass, OcrPass]:
    _validate_document(content, mime_type)

    first = _read_pages(_iter_pages(content, mime_type), mode=None)
    second = _read_pages(_iter_pages(content, mime_type), mode="adaptive")

    # A binarised pass that found nothing while the first read the page is a
    # broken rendering, not a disagreement.
    if first.lines and not second.lines:
        second = _read_pages(_iter_pages(content, mime_type), mode="enhance")

    return first, second


def _read_pages(pages: Iterable[Image], mode: str | None) -> OcrPass:
    lines: list[OcrLine] = []

    for page in pages:
        lines.extend(_read_page(page, mode))

    mean = sum(line.confidence for line in lines) / len(lines) if lines else 0.0
    return OcrPass(lines=lines, mean_confidence=mean)


def _read_page(page: Image, mode: str | None) -> list[OcrLine]:
    prepared = _prepare(page, mode)
    lines = _ocr_image(prepared)

    # A page with few lines is where one long isolated line is most likely to
    # have been dropped; read it again in bands, at a higher effective scale.
    if len(lines) < config.OCR_RETRY_MIN_LINES:
        banded = _read_bands(page, mode)
        if len(banded) > len(lines):
            lines = banded

    return lines


def _read_bands(page: Image, mode: str | None) -> list[OcrLine]:
    width, height = page.size
    if height < 600:
        return []

    overlap = max(40, height // 20)
    bands = (
        (0, min(height, height // 2 + overlap)),
        (max(0, height // 2 - overlap), height),
    )

    found: list[OcrLine] = []
    for top, bottom in bands:
        band = page.crop((0, top, width, bottom))
        for line in _ocr_image(_prepare(band, mode)):
            if line.box is not None:
                x0, y0, x1, y1 = line.box
                line = OcrLine(line.text, (x0, y0 + top, x1, y1 + top), line.confidence)
            found.append(line)

    return _dedupe(found)


def _dedupe(lines: list[OcrLine]) -> list[OcrLine]:
    """Drops the same line read twice in the overlapping part of two bands."""

    def key(line: OcrLine) -> str:
        return " ".join(line.text.casefold().split())

    ordered = sorted(
        lines,
        key=lambda line: (
            line.box[1] if line.box else 0.0,
            line.box[0] if line.box else 0.0,
        ),
    )
    kept: list[OcrLine] = []
    for line in ordered:
        duplicate = False
        for other in kept:
            if key(other) != key(line):
                continue
            if other.box is None or line.box is None or _overlaps(other.box, line.box):
                duplicate = True
                break
        if not duplicate:
            kept.append(line)
    return kept


def _overlaps(
    left: tuple[float, float, float, float], right: tuple[float, float, float, float]
) -> bool:
    top = max(left[1], right[1])
    bottom = min(left[3], right[3])
    if bottom <= top:
        return False
    shorter = min(left[3] - left[1], right[3] - right[1])
    return shorter > 0 and (bottom - top) / shorter > 0.5


def _ocr_image(image: Image) -> list[OcrLine]:
    import numpy as np

    try:
        result = _reader().ocr(np.array(image), cls=True)
    except Exception as error:
        raise OcrEngineError(str(error)) from error

    lines: list[OcrLine] = []
    for block in result or []:
        for entry in block or []:
            text, confidence = entry[1]
            text = str(text).strip()
            if not text:
                continue
            lines.append(OcrLine(text, _box(entry[0]), float(confidence)))

    return lines


def _box(points) -> tuple[float, float, float, float] | None:
    try:
        xs = [float(point[0]) for point in points]
        ys = [float(point[1]) for point in points]
    except (TypeError, IndexError, ValueError):
        return None
    if not xs or not ys:
        return None
    return min(xs), min(ys), max(xs), max(ys)


def _prepare(page: Image, mode: str | None) -> Image:
    if mode is None:
        return page.convert("RGB")
    if mode == "adaptive":
        return _binarise(page)
    if mode == "enhance":
        return _enhance(page)
    raise ValueError(f"unknown rendering mode {mode!r}")


def _binarise(page: Image) -> Image:
    """Flattens the page with a threshold taken from its own histogram."""
    grey = page.convert("L")
    threshold = _otsu_threshold(grey)
    return grey.point(lambda value: 255 if value > threshold else 0, mode="1").convert("RGB")


def _otsu_threshold(grey: Image) -> int:
    histogram = grey.histogram()[:256]
    total = sum(histogram)
    if total == 0:
        return 128

    sum_all = sum(index * count for index, count in enumerate(histogram))
    weight_background = 0
    sum_background = 0
    best_threshold = 128
    best_variance = -1.0

    for threshold, count in enumerate(histogram):
        weight_background += count
        if weight_background == 0:
            continue
        weight_foreground = total - weight_background
        if weight_foreground == 0:
            break

        sum_background += threshold * count
        mean_background = sum_background / weight_background
        mean_foreground = (sum_all - sum_background) / weight_foreground
        variance = (
            weight_background * weight_foreground * (mean_background - mean_foreground) ** 2
        )
        if variance > best_variance:
            best_variance = variance
            best_threshold = threshold

    return best_threshold


def _enhance(page: Image) -> Image:
    """Contrast stretch plus a mild sharpen, for a page binarising to nothing."""
    from PIL import ImageFilter, ImageOps

    grey = ImageOps.autocontrast(page.convert("L"), cutoff=(1, 1))
    sharpened = grey.filter(ImageFilter.UnsharpMask(radius=1.5, percent=150, threshold=3))
    return sharpened.convert("RGB")


def _check_mime_type(content: bytes, mime_type: str) -> None:
    """Size and magic bytes: pure Python, so it can run on the request thread."""
    if len(content) > config.MAX_DOCUMENT_BYTES:
        raise UnsupportedDocumentError("The document is too large")

    signature, offset = _SIGNATURES[mime_type]
    if signature not in content[: offset + len(signature)]:
        raise UnsupportedDocumentError("The document does not match its declared type")


def _validate_document(content: bytes, mime_type: str) -> None:
    """Page count and page size, on the worker: both open the document."""
    if mime_type == "application/pdf":
        pages = _pdf_page_count(content)
        if pages <= 0:
            raise UnsupportedDocumentError("The document has no readable pages")
        if pages > config.MAX_PAGES:
            raise UnsupportedDocumentError("The document has too many pages")
        return

    _open_image(content).close()


def _iter_pages(content: bytes, mime_type: str) -> Iterator[Image]:
    """Yields one rendered page at a time, so only one is in memory."""
    if mime_type == "application/pdf":
        yield from _iter_pdf_pages(content)
        return
    yield _render_image(content)


def _open_image(content: bytes) -> Image:
    from PIL import Image

    try:
        # Opening reads only the header, so the size is checked before decoding.
        image = Image.open(io.BytesIO(content))
        _check_pixels(image.width, image.height)
        return image
    except (Image.DecompressionBombError, OSError, ValueError) as error:
        raise UnsupportedDocumentError("The image cannot be read") from error


def _render_image(content: bytes) -> Image:
    image = _open_image(content)
    try:
        return image.convert("RGB")
    except (OSError, ValueError) as error:
        raise UnsupportedDocumentError("The image cannot be read") from error
    finally:
        image.close()


def _pdf_page_count(content: bytes) -> int:
    import pypdfium2

    try:
        document = pypdfium2.PdfDocument(content)
    except Exception as error:
        raise UnsupportedDocumentError("The PDF cannot be read") from error

    try:
        return len(document)
    except Exception as error:
        raise UnsupportedDocumentError("The PDF cannot be read") from error
    finally:
        document.close()


def _iter_pdf_pages(content: bytes) -> Iterator[Image]:
    import pypdfium2

    try:
        document = pypdfium2.PdfDocument(content)
    except Exception as error:
        raise UnsupportedDocumentError("The PDF cannot be read") from error

    try:
        for index in range(min(len(document), config.MAX_PAGES)):
            yield _render_pdf_page(document[index])
    except UnsupportedDocumentError:
        raise
    except Exception as error:
        raise UnsupportedDocumentError("The PDF cannot be read") from error
    finally:
        document.close()


def _render_pdf_page(page) -> Image:
    width, height = page.get_size()
    _check_pixels(width * config.PDF_RENDER_SCALE, height * config.PDF_RENDER_SCALE)
    return page.render(scale=config.PDF_RENDER_SCALE).to_pil().convert("RGB")


def _check_pixels(width: float, height: float) -> None:
    if width * height > config.MAX_PAGE_PIXELS:
        raise UnsupportedDocumentError("The page is too large to read")
