from dataclasses import dataclass
from enum import StrEnum
from io import BytesIO

import pdfplumber
from pdfminer.pdfparser import PDFSyntaxError
from pdfplumber.utils.exceptions import PdfminerException
from PIL import Image, UnidentifiedImageError

from docextract.domain.errors import (
    DocumentTooLargeError,
    InvalidDocumentError,
    UnsupportedDocumentError,
)
from docextract.extraction.ocr import OcrEngine


class DocumentKind(StrEnum):
    PDF = "pdf"
    JPEG = "jpeg"
    PNG = "png"


class TextSource(StrEnum):
    PDF_TEXT_LAYER = "pdf_text_layer"
    OCR = "ocr"


@dataclass(frozen=True)
class ExtractedText:
    text: str
    source: TextSource
    page_count: int


_SIGNATURES = (
    (b"%PDF-", DocumentKind.PDF),
    (b"\xff\xd8\xff", DocumentKind.JPEG),
    (b"\x89PNG\r\n\x1a\n", DocumentKind.PNG),
)


def detect_kind(data: bytes) -> DocumentKind:
    for signature, kind in _SIGNATURES:
        if data.startswith(signature):
            return kind
    raise UnsupportedDocumentError("Only PDF, JPEG and PNG files are supported")


class DocumentTextExtractor:
    def __init__(
        self,
        ocr: OcrEngine,
        max_pages: int = 10,
        min_chars_per_page: int = 50,
        render_resolution: int = 200,
    ) -> None:
        self._ocr = ocr
        self._max_pages = max_pages
        self._min_chars_per_page = min_chars_per_page
        self._render_resolution = render_resolution

    def extract(self, data: bytes) -> ExtractedText:
        if detect_kind(data) is DocumentKind.PDF:
            return self._extract_pdf(data)
        return self._extract_image(data)

    def _extract_pdf(self, data: bytes) -> ExtractedText:
        try:
            with pdfplumber.open(BytesIO(data)) as pdf:
                pages = pdf.pages
                if len(pages) > self._max_pages:
                    raise DocumentTooLargeError(
                        f"PDF has {len(pages)} pages, the limit is {self._max_pages}"
                    )
                page_texts = [page.extract_text() or "" for page in pages]
                if self._has_text_layer(page_texts):
                    return ExtractedText(
                        _join_pages(page_texts), TextSource.PDF_TEXT_LAYER, len(pages)
                    )
                ocr_texts = [
                    self._ocr.read(page.to_image(resolution=self._render_resolution).original)
                    for page in pages
                ]
                return ExtractedText(_join_pages(ocr_texts), TextSource.OCR, len(pages))
        except (PDFSyntaxError, PdfminerException) as exc:
            raise InvalidDocumentError(f"Cannot parse PDF: {exc}") from exc

    def _has_text_layer(self, page_texts: list[str]) -> bool:
        total_chars = sum(len(text.strip()) for text in page_texts)
        return total_chars >= self._min_chars_per_page * max(len(page_texts), 1)

    def _extract_image(self, data: bytes) -> ExtractedText:
        with _open_image(data) as image:
            return ExtractedText(self._ocr.read(image), TextSource.OCR, page_count=1)


def _open_image(data: bytes) -> Image.Image:
    try:
        image = Image.open(BytesIO(data))
        image.load()
    except Image.DecompressionBombError as exc:
        raise InvalidDocumentError("Image dimensions are too large") from exc
    except (UnidentifiedImageError, OSError) as exc:
        raise InvalidDocumentError(f"Cannot read image: {exc}") from exc
    return image


def _join_pages(texts: list[str]) -> str:
    return "\n\n".join(text.strip() for text in texts if text.strip())
