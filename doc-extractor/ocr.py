"""PaddleOCR, rendered documents, and the two passes the reconciler needs.

PaddleOCR is deterministic for a given image, so running it twice over the same
bytes proves nothing. The second pass is over a differently preprocessed
rendering of the same page, which is what makes a disagreement mean the read
was marginal rather than that the engine is random.
"""

from __future__ import annotations

import io
import logging
from dataclasses import dataclass
from functools import lru_cache
from typing import Sequence

import config

logger = logging.getLogger(__name__)

ENGINE = "paddleocr"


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
    pages = _render_pages(content, mime_type)
    if not pages:
        raise UnsupportedDocumentError("The document has no readable pages")

    return _read_pages(pages, threshold=None), _read_pages(
        pages, threshold=config.BINARISE_THRESHOLD
    )


def _read_pages(pages: Sequence["ImageLike"], threshold: int | None) -> OcrPass:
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


def _binarise(page: "ImageLike", threshold: int):
    """Flattens the page to black and white.

    A scan that reads cleanly only at one exposure is a scan the engine is
    guessing at, and this is what surfaces that as a disagreement.
    """
    return page.convert("L").point(lambda value: 255 if value > threshold else 0, mode="1").convert("RGB")


def _render_pages(content: bytes, mime_type: str) -> list["ImageLike"]:
    from PIL import Image

    if mime_type == "application/pdf":
        return _render_pdf(content)

    if mime_type in ("image/png", "image/jpeg"):
        return [Image.open(io.BytesIO(content)).convert("RGB")]

    raise UnsupportedDocumentError(f"Cannot read a {mime_type} document")


def _render_pdf(content: bytes) -> list["ImageLike"]:
    import pypdfium2

    document = pypdfium2.PdfDocument(content)
    try:
        return [
            document[index].render(scale=config.PDF_RENDER_SCALE).to_pil().convert("RGB")
            for index in range(min(len(document), config.MAX_PAGES))
        ]
    finally:
        document.close()


# Only used for typing; PIL is imported where it is needed so the module stays
# importable without the imaging stack.
ImageLike = "PIL.Image.Image"
