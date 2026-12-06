"""PaddleOCR, rendered documents, and the two passes the reconciler needs.

PaddleOCR is deterministic for a given image, so running it twice over the same
bytes proves nothing. The second pass is over a differently preprocessed
rendering of the same page, which is what makes a disagreement mean the read
was marginal rather than that the engine is random.

The Paddle predictor has one owning thread. It raises "could not execute a
primitive" when it is used from another one, and after the owning thread dies
no later thread can use it at all. Every OCR call therefore runs on a single
dedicated worker thread; request threads hand work to it through a bounded
queue and wait for the result. One predictor, a predictable memory footprint,
and no thread affinity left for a caller to trip over.

The predictor is only ever dropped on that thread, after a call has returned.
Replacing it while a call is still running in the background frees C++ objects
the kernel is using, which segfaults the whole process.

Rendering happens on the worker too, one page at a time, so a queued request
holds only the uploaded bytes (10 MiB at most) instead of every page of a PDF
decoded at once.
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


class UnsupportedDocumentError(Exception):
    """The upload is not something this service can render into pages."""


class OcrEngineError(RuntimeError):
    """The predictor failed; it has been rebuilt for the next request."""


class OcrBusyError(RuntimeError):
    """The worker could not take the job: its queue is full, or too slow."""


class OcrUnavailableError(RuntimeError):
    """The worker stopped or did not answer in time."""


@dataclass(frozen=True)
class OcrLine:
    """One line the engine found: its text, where it sits, and how sure it was.

    The box matters: OCR line order follows the detector's own ordering, not
    the document's rows. Keeping the geometry lets extraction pair a label with
    the value beside it instead of assuming the next line is the next value.
    """

    text: str
    box: tuple[float, float, float, float] | None = None
    confidence: float = 0.0


@dataclass(frozen=True)
class OcrPass:
    """One reading of a document, as text lines in reading order."""

    lines: list[OcrLine]
    mean_confidence: float


def _paddle_options() -> dict:
    """The predictor settings, kept separate so a test can check them."""
    return {
        "use_angle_cls": True,
        "lang": config.OCR_LANGUAGE,
        "show_log": False,
        # PaddleOCR defaults this to 10 threads per model, which on a 2-CPU
        # container is five times the allowance and makes three predictors
        # fight over the same cores. This keyword is the only knob Paddle 3
        # honours; paddle.set_num_threads does not exist there.
        "cpu_threads": config.CPU_THREADS,
    }


@lru_cache(maxsize=1)
def _reader():
    # Imported lazily and cached: loading the models costs seconds and hundreds
    # of megabytes, so it happens once per process and never at import time,
    # which would make the unit tests need the models.
    #
    # The thread count is the container's CPU allowance, not the node's. Paddle
    # reads OMP_NUM_THREADS when it is imported, so it is set first: that covers
    # the maths kernels, cpu_threads covers the inference config.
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
    """Drops the predictor so the next call builds a fresh one on the worker.

    A predictor that raised is not trusted again: rebuilding costs a second or
    two, while reusing one that has already failed costs every later request.
    """
    cache_clear = getattr(_reader, "cache_clear", None)
    if cache_clear is not None:
        cache_clear()


class _OcrWorker:
    """One thread that owns the predictor, and a bounded queue of work for it.

    Replaces the old lock. The lock made callers take turns but did not keep
    the predictor on one thread; the queue does both.

    A job whose caller gave up before it started is cancelled and skipped, so a
    disconnected client does not still consume the worker. A job that is
    already running when its caller gives up is left to finish: it is inside the
    predictor, and destroying a predictor mid-call crashes the process. The
    caller gets the deadline, /health says the worker is unhealthy, and the
    worker marks itself ready when the call does return.
    """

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

    def run(self, job: Callable[[], T], timeout: float) -> T:
        future: Future[T] = Future()
        with self._lock:
            if self._thread is not None and not self._thread.is_alive():
                # It died between jobs (or during one). Restart it, but fail
                # this request: the result it was carrying is gone.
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

            # It is running and has overrun its deadline. Do not abandon the
            # thread and do not drop the predictor: the call is still executing
            # inside it, and freeing it under a running Paddle kernel segfaults
            # the process (observed, on a low-contrast PDF). Report the deadline
            # and leave the job to finish; the worker marks itself ready again
            # when it does. A predictor that never returns leaves /health
            # unhealthy, which is what the liveness probe is for.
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
                # No model loaded yet: the process is up but cannot read a
                # document, so it is not ready to be sent one.
                return {
                    "status": "loading",
                    "detail": "loading the model",
                    "restarts": str(self._restarts),
                }
            return {"status": "ok", "detail": "ready", "restarts": str(self._restarts)}

    def _start_locked(self) -> None:
        # Each thread gets its own queue. An abandoned thread can then only
        # finish work nobody is waiting for, never take a job from its
        # successor.
        self._queue = queue.Queue(maxsize=self._max_queue)
        self._thread = threading.Thread(
            target=self._loop, args=(self._queue,), name="ocr-worker", daemon=True
        )
        self._thread.start()
        # The first start is not a restart: /health on a fresh process has to
        # say 0, or a rolling deploy looks like a service that keeps crashing.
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
            except OcrEngineError:
                # The predictor raised: drop it here, on the owning thread, and
                # let the next request build a fresh one. Only this request
                # fails.
                _reset_reader()
                with self._lock:
                    self._healthy = False
                    self._detail = "predictor failed"
                future.set_exception(OcrEngineError("The OCR engine failed"))
            except BaseException as error:  # noqa: BLE001 - handed to the caller
                future.set_exception(error)
            else:
                with self._lock:
                    self._ready = True
                    self._healthy = True
                    self._detail = "ready"
                future.set_result(value)
            finally:
                work.task_done()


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
    """Reads the document twice, the second time over a harsher rendering.

    Rendering and every engine call happen on the worker. The two passes are
    submitted as one job so a document is not interleaved with another between
    its passes.
    """
    if mime_type not in SUPPORTED_MIME_TYPES:
        raise UnsupportedDocumentError(f"Cannot read a {mime_type} document")

    # Cheap checks on the calling thread: a document that is the wrong shape
    # never takes a worker slot.
    _check_mime_type(content, mime_type)

    return _WORKER.run(
        lambda: _read_document(content, mime_type),
        timeout=config.OCR_WORKER_TIMEOUT_SECONDS,
    )


def _read_document(content: bytes, mime_type: str) -> tuple[OcrPass, OcrPass]:
    first = _read_pages(_iter_pages(content, mime_type), mode=None)
    second = _read_pages(_iter_pages(content, mime_type), mode="adaptive")

    # A binarised pass that finds nothing while the first pass read the page is
    # not a disagreement, it is a broken rendering. Re-render it with a
    # contrast stretch and a mild sharpen before scoring anything.
    if first.lines and not second.lines:
        second = _read_pages(_iter_pages(content, mime_type), mode="enhance")

    return first, second


def _read_pages(pages: Iterable[Image], mode: str | None) -> OcrPass:
    lines: list[OcrLine] = []

    for page in pages:
        lines.extend(_read_page(page, mode))

    mean = (
        sum(line.confidence for line in lines) / len(lines)
        if lines
        else 0.0
    )
    return OcrPass(lines=lines, mean_confidence=mean)


def _read_page(page: Image, mode: str | None) -> list[OcrLine]:
    prepared = _prepare(page, mode)
    lines = _ocr_image(prepared)

    # A page the detector only found a few lines on is the one where a single
    # long line, alone in a white field, is most likely to have been dropped.
    # Read it again in horizontal bands: each band is a shorter image, so the
    # detector's fixed input size leaves it at a higher effective resolution.
    # The reading that found more text wins.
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
    """Flattens the page using its own histogram, not a fixed exposure.

    A fixed threshold renders a faded page blank: the ink and the paper both
    sit above 160, so the second pass finds nothing and every field disagrees
    with a first pass that read the page correctly. Otsu picks the split from
    the page itself, which is the difference between a second opinion and no
    opinion at all.
    """
    grey = page.convert("L")
    threshold = _otsu_threshold(grey)
    return grey.point(
        lambda value: 255 if value > threshold else 0, mode="1"
    ).convert("RGB")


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
            weight_background
            * weight_foreground
            * (mean_background - mean_foreground) ** 2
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
    """Rejects a document with no pages, or more pages than the limit.

    A PDF with more than MAX_PAGES is refused, not truncated: silently reading
    the first five pages of a six-page document returns a partial extraction
    that looks complete.
    """
    if mime_type == "application/pdf":
        pages = _pdf_page_count(content)
        if pages <= 0:
            raise UnsupportedDocumentError("The document has no readable pages")
        if pages > config.MAX_PAGES:
            raise UnsupportedDocumentError("The document has too many pages")
        return

    image = _open_image(content)
    image.close()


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
