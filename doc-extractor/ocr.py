"""PaddleOCR, rendered documents, and the two passes the reconciler needs.

PaddleOCR is deterministic for a given image, so running it twice over the same
bytes proves nothing. The second pass is over a differently preprocessed
rendering of the same page, which is what makes a disagreement mean the read
was marginal rather than that the engine is random.
"""

from __future__ import annotations

import io
import logging
import threading
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, Sequence

import config

if TYPE_CHECKING:
    from PIL.Image import Image

logger = logging.getLogger(__name__)

ENGINE = "paddleocr"

# The Paddle predictor is not safe across threads, and one document at a time
# keeps rendered pages from piling up in memory.
_LOCK = threading.Lock()


class UnsupportedDocumentError(Exception):
    """The upload is not something this service can render into pages."""


@dataclass(frozen=True)
class OcrPass:
    """One reading of a document, as text lines in reading order."""

    lines: list[str]
    mean_confidence: float


@lru_cache(maxsize=1)
def _reader():
    # Imported lazily and cached: loading the models costs seconds and hundreds
    # of megabytes, so it happens once per process and never at import time,
    # which would make the unit tests need the models.
    from paddleocr import PaddleOCR

    return PaddleOCR(
        use_angle_cls=True,
        lang=config.OCR_LANGUAGE,
        show_log=False,
    )


def engine_version() -> str:
    try:
        import paddleocr

        return str(getattr(paddleocr, "__version__", "unknown"))
    except Exception:  # pragma: no cover - only when the model is absent
        return "unavailable"


def read_document(content: bytes, mime_type: str) -> tuple[OcrPass, OcrPass]:
    """Reads the document twice, the second time over a harsher rendering."""
    with _LOCK:
        pages = _render_pages(content, mime_type)
        if not pages:
            raise UnsupportedDocumentError("The document has no readable pages")

        return _read_pages(pages, threshold=None), _read_pages(
            pages, threshold=config.BINARISE_THRESHOLD
        )


def _read_pages(pages: Sequence[Image], threshold: int | None) -> OcrPass:
    import numpy as np

    lines: list[str] = []
    confidences: list[float] = []

    for page in pages[: config.MAX_PAGES]:
        prepared = _binarise(page, threshold) if threshold is not None else page
        result = _reader().ocr(np.array(prepared), cls=True)

        for block in result or []:
            for entry in block or []:
                text, confidence = entry[1]
                text = text.strip()
                if not text:
                    continue
                lines.append(text)
                confidences.append(float(confidence))

    mean = sum(confidences) / len(confidences) if confidences else 0.0
    return OcrPass(lines=lines, mean_confidence=mean)


def _binarise(page: Image, threshold: int) -> Image:
    """Flattens the page to black and white.

    A scan that reads cleanly only at one exposure is a scan the engine is
    guessing at, and this is what surfaces that as a disagreement.
    """
    return page.convert("L").point(lambda value: 255 if value > threshold else 0, mode="1").convert("RGB")


def _render_pages(content: bytes, mime_type: str) -> list[Image]:
    if mime_type == "application/pdf":
        return _render_pdf(content)

    if mime_type in ("image/png", "image/jpeg"):
        return [_render_image(content)]

    raise UnsupportedDocumentError(f"Cannot read a {mime_type} document")


def _render_image(content: bytes) -> Image:
    from PIL import Image

    try:
        # Opening reads only the header, so the size is checked before decoding.
        image = Image.open(io.BytesIO(content))
        _check_pixels(image.width, image.height)
        return image.convert("RGB")
    except (Image.DecompressionBombError, OSError) as error:
        raise UnsupportedDocumentError("The image cannot be read") from error


def _render_pdf(content: bytes) -> list[Image]:
    import pypdfium2

    try:
        document = pypdfium2.PdfDocument(content)
    except pypdfium2.PdfiumError as error:
        raise UnsupportedDocumentError("The PDF cannot be read") from error

    try:
        return [
            _render_pdf_page(document[index])
            for index in range(min(len(document), config.MAX_PAGES))
        ]
    except pypdfium2.PdfiumError as error:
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
