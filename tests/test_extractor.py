import json
from datetime import date
from decimal import Decimal

import pytest

from docextract.domain.errors import ExtractionError
from docextract.extraction.extractor import InvoiceExtractor
from docextract.extraction.prompts import PromptTemplate
from tests.conftest import FakeLLM

PROMPT = PromptTemplate(version="test_v1", system="Schema: $schema", user="<doc>$document</doc>")

VALID_JSON = json.dumps(
    {
        "invoice_number": "INV-001",
        "invoice_date": "2024-03-01",
        "seller": {"name": "ACME", "address": "1 Main St"},
        "items": [{"description": "Widget", "quantity": "2", "total_price": "19.98"}],
        "total": 19.98,
    }
)
INVALID_JSON = json.dumps({"invoice_date": "not a date", "items": [{"quantity": 1}]})


def make_extractor(llm: FakeLLM, **kwargs: int) -> InvoiceExtractor:
    return InvoiceExtractor(llm, PROMPT, **kwargs)


def test_valid_response_on_first_attempt() -> None:
    llm = FakeLLM([VALID_JSON])

    result = make_extractor(llm).extract("some invoice text")

    assert result.attempts == 1
    assert result.invoice.invoice_number == "INV-001"
    assert result.invoice.invoice_date == date(2024, 3, 1)
    assert result.invoice.items[0].total_price == Decimal("19.98")
    assert result.invoice.client.name is None
    assert result.model == "fake-model"
    assert result.prompt_version == "test_v1"
    assert len(llm.calls) == 1


def test_invalid_response_is_repaired_on_second_attempt() -> None:
    llm = FakeLLM([INVALID_JSON, VALID_JSON])

    result = make_extractor(llm).extract("some invoice text")

    assert result.attempts == 2
    repair_call = llm.calls[1]
    assert [m["role"] for m in repair_call] == ["system", "user", "assistant", "user"]
    assert repair_call[2]["content"] == INVALID_JSON
    feedback = repair_call[3]["content"]
    assert "invoice_date" in feedback
    assert "items.0.description" in feedback


def test_raises_after_exhausting_attempts() -> None:
    llm = FakeLLM([INVALID_JSON, "not json at all"])

    with pytest.raises(ExtractionError):
        make_extractor(llm, max_attempts=2).extract("some invoice text")
    assert len(llm.calls) == 2


@pytest.mark.parametrize("text", ["", "   \n\t "])
def test_empty_text_fails_without_calling_llm(text: str) -> None:
    llm = FakeLLM()

    with pytest.raises(ExtractionError, match="no readable text"):
        make_extractor(llm).extract(text)
    assert llm.calls == []


def test_tokens_are_summed_across_attempts() -> None:
    llm = FakeLLM([INVALID_JSON, VALID_JSON], tokens_per_call=(150, 40))

    result = make_extractor(llm).extract("some invoice text")

    assert (result.input_tokens, result.output_tokens) == (300, 80)


def test_document_is_truncated_to_limit() -> None:
    llm = FakeLLM([VALID_JSON])

    make_extractor(llm, max_document_chars=5).extract("ABCDEFGHIJ")

    assert llm.calls[0][1]["content"] == "<doc>ABCDE</doc>"


def test_rejects_non_positive_attempts() -> None:
    with pytest.raises(ValueError):
        make_extractor(FakeLLM(), max_attempts=0)
