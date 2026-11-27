import pytest

from docextract.domain.errors import (
    DocumentTooLargeError,
    InvalidDocumentError,
    UnsupportedDocumentError,
)
from docextract.extraction.text import (
    DocumentKind,
    DocumentTextExtractor,
    ExtractedText,
    TextSource,
    detect_kind,
)
from tests.conftest import FakeOcr, make_image, make_scanned_pdf, make_text_pdf

INVOICE_LINES = [
    "INVOICE no: 12345",
    "Seller: ACME Corporation, 1 Main Street, Springfield",
    "Client: Globex Ltd, 42 Industrial Way, Shelbyville",
    "Total: 1,250.00",
]


@pytest.mark.parametrize(
    ("data", "kind"),
    [
        (make_text_pdf(["x"]), DocumentKind.PDF),
        (make_image("x", "JPEG"), DocumentKind.JPEG),
        (make_image("x", "PNG"), DocumentKind.PNG),
    ],
)
def test_detect_kind_by_magic_bytes(data: bytes, kind: DocumentKind) -> None:
    assert detect_kind(data) is kind


@pytest.mark.parametrize("data", [b"", b"GIF89a....", b"<html>%PDF-</html>"])
def test_detect_kind_rejects_other_formats(data: bytes) -> None:
    with pytest.raises(UnsupportedDocumentError):
        detect_kind(data)


def test_pdf_with_text_layer_skips_ocr() -> None:
    ocr = FakeOcr()

    result = DocumentTextExtractor(ocr).extract(make_text_pdf(INVOICE_LINES))

    assert result.source is TextSource.PDF_TEXT_LAYER
    assert result.page_count == 1
    assert "12345" in result.text
    assert "Globex Ltd" in result.text
    assert ocr.images == []


def test_pdf_without_text_layer_falls_back_to_ocr() -> None:
    ocr = FakeOcr("INVOICE 777")

    result = DocumentTextExtractor(ocr).extract(make_scanned_pdf("INVOICE 777"))

    assert result.source is TextSource.OCR
    assert result.text == "INVOICE 777"
    assert len(ocr.images) == 1


def test_sparse_text_layer_is_treated_as_scan() -> None:
    ocr = FakeOcr()

    result = DocumentTextExtractor(ocr, min_chars_per_page=50).extract(make_text_pdf(["p. 1"]))

    assert result.source is TextSource.OCR


def test_pdf_over_page_limit_is_rejected() -> None:
    with pytest.raises(DocumentTooLargeError):
        DocumentTextExtractor(FakeOcr(), max_pages=2).extract(make_text_pdf(["x"], pages=3))


def test_corrupted_pdf_is_invalid() -> None:
    with pytest.raises(InvalidDocumentError):
        DocumentTextExtractor(FakeOcr()).extract(b"%PDF-1.7\nthis is not a pdf")


@pytest.mark.parametrize("image_format", ["PNG", "JPEG"])
def test_image_goes_through_ocr(image_format: str) -> None:
    ocr = FakeOcr("INVOICE 12345")

    result = DocumentTextExtractor(ocr).extract(make_image("whatever", image_format))

    assert result == ExtractedText("INVOICE 12345", TextSource.OCR, page_count=1)
    assert ocr.images[0].size == (900, 200)


def test_truncated_image_is_invalid() -> None:
    data = make_image("INVOICE 12345", "PNG")

    with pytest.raises(InvalidDocumentError):
        DocumentTextExtractor(FakeOcr()).extract(data[: len(data) // 2])
