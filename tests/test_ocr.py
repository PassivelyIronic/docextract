from io import BytesIO

import pytest
from PIL import Image

from docextract.extraction.ocr import OCR_PRESETS, OcrConfig, TesseractOcr
from docextract.extraction.text import DocumentTextExtractor, TextSource
from tests.conftest import make_image, make_scanned_pdf, requires_tesseract


def load(data: bytes) -> Image.Image:
    return Image.open(BytesIO(data))


def test_from_preset_applies_language() -> None:
    ocr = TesseractOcr.from_preset("psm6_binarized", lang="pol")

    assert ocr.config == OcrConfig(psm=6, grayscale=True, threshold=160, lang="pol")


def test_unknown_preset_lists_available_ones() -> None:
    with pytest.raises(ValueError, match="baseline"):
        TesseractOcr.from_preset("nope")


def test_preprocess_scales_and_binarizes() -> None:
    ocr = TesseractOcr(OcrConfig(scale=1.5, threshold=128))

    image = ocr.preprocess(load(make_image("x")))

    assert image.size == (1350, 300)
    assert image.mode == "L"
    assert image.getextrema() == (0, 255)
    assert len(image.getcolors() or []) == 2


def test_baseline_preprocess_keeps_image_unchanged() -> None:
    original = load(make_image("x"))

    image = TesseractOcr().preprocess(original)

    assert (image.size, image.mode) == (original.size, "RGB")


@pytest.mark.ocr
@requires_tesseract
@pytest.mark.parametrize("preset", sorted(OCR_PRESETS))
def test_tesseract_reads_rendered_text(preset: str) -> None:
    text = TesseractOcr.from_preset(preset).read(load(make_image("INVOICE 12345")))

    assert "12345" in text


@pytest.mark.ocr
@requires_tesseract
def test_scanned_pdf_end_to_end() -> None:
    result = DocumentTextExtractor(TesseractOcr()).extract(make_scanned_pdf("INVOICE 12345"))

    assert result.source is TextSource.OCR
    assert "12345" in result.text
