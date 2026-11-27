import shutil
from collections.abc import Iterable, Iterator
from io import BytesIO
from pathlib import Path

import pytest
from fpdf import FPDF
from PIL import Image, ImageDraw, ImageFont
from sqlalchemy.orm import Session

from docextract.db.models import Base
from docextract.db.session import build_engine, build_session_factory
from docextract.extraction.llm import LLMResponse, Message

PROMPTS_DIR = Path(__file__).resolve().parents[1] / "prompts"

requires_tesseract = pytest.mark.skipif(
    shutil.which("tesseract") is None, reason="tesseract binary not installed"
)


def make_text_pdf(lines: Iterable[str], pages: int = 1) -> bytes:
    pdf = FPDF()
    pdf.set_font("Helvetica", size=12)
    for _ in range(pages):
        pdf.add_page()
        for line in lines:
            pdf.cell(text=line, new_x="LMARGIN", new_y="NEXT")
    return bytes(pdf.output())


def make_image(text: str, image_format: str = "PNG") -> bytes:
    image = Image.new("RGB", (900, 200), "white")
    font = ImageFont.load_default(size=48)
    ImageDraw.Draw(image).text((40, 70), text, fill="black", font=font)
    buffer = BytesIO()
    image.save(buffer, format=image_format)
    return buffer.getvalue()


def make_scanned_pdf(text: str) -> bytes:
    pdf = FPDF()
    pdf.add_page()
    pdf.image(BytesIO(make_image(text)), x=10, y=10, w=180)
    return bytes(pdf.output())


class FakeOcr:
    def __init__(self, text: str = "OCR TEXT") -> None:
        self.text = text
        self.images: list[Image.Image] = []

    def read(self, image: Image.Image) -> str:
        self.images.append(image)
        return self.text


class FakeLLM:
    def __init__(
        self,
        responses: Iterable[str] = (),
        model: str = "fake-model",
        tokens_per_call: tuple[int, int] = (100, 20),
    ) -> None:
        self._responses = list(responses)
        self._model = model
        self._tokens = tokens_per_call
        self.calls: list[list[Message]] = []

    @property
    def model(self) -> str:
        return self._model

    def add_responses(self, responses: Iterable[str]) -> None:
        self._responses.extend(responses)

    def complete_json(self, messages: list[Message]) -> LLMResponse:
        self.calls.append(list(messages))
        if not self._responses:
            raise AssertionError("FakeLLM ran out of scripted responses")
        input_tokens, output_tokens = self._tokens
        return LLMResponse(
            content=self._responses.pop(0),
            model=self._model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )


@pytest.fixture
def prompts_dir() -> Path:
    return PROMPTS_DIR


@pytest.fixture
def session() -> Iterator[Session]:
    engine = build_engine("sqlite+pysqlite:///:memory:")
    Base.metadata.create_all(engine)
    with build_session_factory(engine)() as db_session:
        yield db_session
    engine.dispose()
