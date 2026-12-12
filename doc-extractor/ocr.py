"""PaddleOCR, rendered documents, and the passes the reconciler needs.

PaddleOCR is deterministic for a given image, so running it twice over the same
bytes proves nothing. The second pass is over a differently preprocessed
rendering of the same page, which is what makes a disagreement mean the read
was marginal rather than that the engine is random.

Every Paddle call runs on one long-lived worker thread: the predictor carries
oneDNN state bound to the thread that created it, and reusing it from another
thread fails with "could not execute a primitive".
"""

from __future__ import annotations

import io
import logging
import queue
import threading
from concurrent.futures import Future
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, Sequence

import config

if TYPE_CHECKING:
    from PIL.Image import Image

logger = logging.getLogger("doc-extractor.ocr")

ENGINE = "paddleocr"

# One document at a time keeps rendered pages from piling up in memory.
_LOCK = threading.Lock()


class UnsupportedDocumentError(Exception):
    """The upload is not something this service can render into pages."""


class EngineUnavailableError(Exception):
    """The OCR engine is still warming up or has stopped working."""


@dataclass(frozen=True)
class OcrPass:
    """One reading of a document, as text lines in reading order."""

    lines: list[str]
    confidences: list[float]

    @property
    def mean_confidence(self) -> float:
        return sum(self.confidences) / len(self.confidences) if self.confidences else 0.0

    def confidence_of(self, value: str) -> float:
        """The engine's confidence in the lines a value was read from."""
        words = {word.lower() for word in value.split()}
        matched = [
            confidence
            for line, confidence in zip(self.lines, self.confidences)
            if words & {word.lower().strip(".,:") for word in line.split()}
            or value.lower() in line.lower()
        ]
        return min(matched) if matched else self.mean_confidence


def _build_engine():
    """Loads the models and runs one tiny read, so no request pays for either."""
    import numpy as np
    from paddle import inference
    from paddleocr import PaddleOCR

    create_predictor = inference.create_predictor
    if _has_onednn() and not config.OCR_ENABLE_MKLDNN:
        # Paddle 3 turns oneDNN on by default and PaddleOCR never turns it off.
        # Its per-shape cache grows with every new line width until the pod is killed.
        def without_onednn(predictor_config):
            predictor_config.disable_mkldnn()
            predictor_config.set_cpu_math_library_num_threads(config.OCR_CPU_THREADS)
            return create_predictor(predictor_config)

        inference.create_predictor = without_onednn
    try:
        engine = PaddleOCR(
            use_angle_cls=False,
            lang=config.OCR_LANGUAGE,
            # PaddleOCR applies cpu_threads only alongside oneDNN, which arm builds lack.
            enable_mkldnn=config.OCR_ENABLE_MKLDNN and _has_onednn(),
            cpu_threads=config.OCR_CPU_THREADS,
            # Lines are padded to the widest in a batch; one wide line already costs ~1 GB.
            rec_batch_num=1,
            show_log=False,
        )
    finally:
        inference.create_predictor = create_predictor
    engine.ocr(np.full((64, 256, 3), 255, dtype=np.uint8), cls=False)
    return engine


def _has_onednn() -> bool:
    from paddle import inference

    return hasattr(inference.Config, "set_mkldnn_cache_capacity")


def engine_version() -> str:
    try:
        import paddleocr

        return str(getattr(paddleocr, "__version__", "unknown"))
    except Exception:  # pragma: no cover - only when the model is absent
        return "unavailable"


class OcrWorker:
    """Owns the engine and runs every inference on its own thread."""

    def __init__(self, build: Callable[[], object] = _build_engine) -> None:
        self._build = build
        self._engine = None
        self._jobs: queue.Queue = queue.Queue()
        self._thread: threading.Thread | None = None
        self._ready = threading.Event()
        self._failures = 0

    @property
    def ready(self) -> bool:
        return self._ready.is_set()

    @property
    def healthy(self) -> bool:
        return self._failures < config.OCR_MAX_ENGINE_FAILURES

    def wait_until_ready(self, timeout: float | None = None) -> bool:
        return self._ready.wait(timeout)

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="ocr-worker", daemon=True)
        self._thread.start()

    def run(self, task: Callable[[object], object]):
        """Runs task(engine) on the worker thread and returns its result."""
        if not self.ready:
            raise EngineUnavailableError("The OCR engine is not ready")
        future: Future = Future()
        self._jobs.put((task, future))
        return future.result()

    def _run(self) -> None:
        try:
            self._load()
        except Exception as error:  # noqa: BLE001 - reported through health
            self._failures = config.OCR_MAX_ENGINE_FAILURES
            logger.error(f"ocr_engine_load_failed:{error}")
            return
        self._ready.set()

        while True:
            task, future = self._jobs.get()
            if not future.set_running_or_notify_cancel():
                continue
            try:
                future.set_result(self._attempt(task))
            except Exception as error:  # noqa: BLE001 - handed to the caller
                future.set_exception(error)

    def _load(self) -> None:
        self._engine = self._build()
        logger.info("ocr_engine_ready")

    def _attempt(self, task):
        try:
            result = task(self._engine)
        except Exception as error:  # noqa: BLE001 - retried once on a fresh engine
            logger.error(f"ocr_inference_failed:{error}; rebuilding the engine")
            try:
                self._load()
                result = task(self._engine)
            except Exception:
                self._failures += 1
                if not self.healthy:
                    logger.error("ocr_engine_broken: reporting unhealthy")
                raise
        self._failures = 0
        return result


WORKER = OcrWorker()


def read_document(
    content: bytes,
    mime_type: str,
    wants_second_pass: Callable[[OcrPass], bool],
    max_pages: int,
) -> tuple[OcrPass, OcrPass | None]:
    """Reads the document, and again over a harsher rendering when asked to."""
    # Past this the caller has given up, so reading it would only delay the requests behind it.
    if not _LOCK.acquire(timeout=config.QUEUE_WAIT_SECONDS):
        raise EngineUnavailableError("The reader is busy")
    try:
        pages = _render_pages(content, mime_type, max_pages)
        if not pages:
            raise UnsupportedDocumentError("The document has no readable pages")

        first = _read_pages(pages, binarised=False)
        if not wants_second_pass(first):
            return first, None
        return first, _read_pages(pages, binarised=True)
    finally:
        _LOCK.release()


def _read_pages(pages: Sequence[Image], binarised: bool) -> OcrPass:
    import numpy as np

    images = [
        np.array(_binarise(page, config.BINARISE_THRESHOLD) if binarised else page)
        for page in pages
    ]

    def task(engine) -> OcrPass:
        lines: list[str] = []
        confidences: list[float] = []
        for image in images:
            for block in engine.ocr(image, cls=False) or []:
                for entry in block or []:
                    text, confidence = entry[1]
                    text = text.strip()
                    if text:
                        lines.append(text)
                        confidences.append(float(confidence))
        return OcrPass(lines=lines, confidences=confidences)

    return WORKER.run(task)


def _binarise(page: Image, threshold: int) -> Image:
    """Flattens the page to black and white.

    A scan that reads cleanly only at one exposure is a scan the engine is
    guessing at, and this is what surfaces that as a disagreement.
    """
    return page.convert("L").point(lambda value: 255 if value > threshold else 0, mode="1").convert("RGB")


def _render_pages(content: bytes, mime_type: str, max_pages: int) -> list[Image]:
    if mime_type == "application/pdf":
        return _render_pdf(content, max_pages)

    if mime_type in ("image/png", "image/jpeg"):
        return [_render_image(content)]

    raise UnsupportedDocumentError(f"Cannot read a {mime_type} document")


def _render_image(content: bytes) -> Image:
    from PIL import Image, ImageOps

    try:
        # Opening reads only the header, so the size is checked before decoding.
        image = Image.open(io.BytesIO(content))
        _check_pixels(image.width, image.height)
        # A phone photo carries its rotation in EXIF and the engine reads upright text only.
        image.draft("RGB", _fit(image.width, image.height))
        return _downscale(ImageOps.exif_transpose(image).convert("RGB"))
    except (Image.DecompressionBombError, OSError) as error:
        raise UnsupportedDocumentError("The image cannot be read") from error


def _render_pdf(content: bytes, max_pages: int) -> list[Image]:
    import pypdfium2

    try:
        document = pypdfium2.PdfDocument(content)
    except pypdfium2.PdfiumError as error:
        raise UnsupportedDocumentError("The PDF cannot be read") from error

    try:
        return [
            _render_pdf_page(document[index])
            for index in range(min(len(document), max_pages))
        ]
    except pypdfium2.PdfiumError as error:
        raise UnsupportedDocumentError("The PDF cannot be read") from error
    finally:
        document.close()


def _render_pdf_page(page) -> Image:
    width, height = page.get_size()
    _check_pixels(width * config.PDF_RENDER_SCALE, height * config.PDF_RENDER_SCALE)
    return _downscale(page.render(scale=config.PDF_RENDER_SCALE).to_pil().convert("RGB"))


def _fit(width: int, height: int) -> tuple[int, int]:
    scale = min(1.0, config.MAX_IMAGE_SIDE / max(width, height, 1))
    return max(1, round(width * scale)), max(1, round(height * scale))


def _downscale(image: Image) -> Image:
    """Past this size the engine reads no better, only slower."""
    from PIL import Image as PilImage

    size = _fit(image.width, image.height)
    return image if size == image.size else image.resize(size, PilImage.LANCZOS)


def _check_pixels(width: float, height: float) -> None:
    if width * height > config.MAX_PAGE_PIXELS:
        raise UnsupportedDocumentError("The page is too large to read")
