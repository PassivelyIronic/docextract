import json

import pytest
from sqlalchemy.orm import Session

from docextract.db.models import DocumentStatus
from docextract.db.repository import DocumentRepository
from docextract.domain.errors import (
    DocumentProcessingError,
    ExtractionError,
    InvalidDocumentError,
    LLMError,
    UnsupportedDocumentError,
)
from docextract.extraction.extractor import InvoiceExtractor
from docextract.extraction.llm import LLMResponse, Message
from docextract.extraction.prompts import PromptTemplate
from docextract.extraction.text import DocumentTextExtractor
from docextract.services.documents import DocumentService
from tests.conftest import FakeLLM, FakeOcr, make_image, make_text_pdf

PROMPT = PromptTemplate(version="test_v1", system="$schema", user="$document")
INVOICE_JSON = json.dumps({"invoice_number": "INV-7", "total": "99.50"})
PDF = make_text_pdf(["INVOICE INV-7 issued by ACME Corporation, total due 99.50 USD"])


class FailingLLM(FakeLLM):
    def complete_json(self, messages: list[Message]) -> LLMResponse:
        self.calls.append(messages)
        raise LLMError("upstream unavailable")


def make_service(session: Session, llm: FakeLLM, ocr_text: str = "OCR TEXT") -> DocumentService:
    return DocumentService(
        DocumentRepository(session),
        DocumentTextExtractor(FakeOcr(ocr_text)),
        InvoiceExtractor(llm, PROMPT),
    )


def test_completed_document_is_stored_with_metadata(session: Session) -> None:
    service = make_service(session, FakeLLM([INVOICE_JSON], tokens_per_call=(200, 50)))

    record, created = service.process("invoice.pdf", PDF)

    assert created
    assert record.status is DocumentStatus.COMPLETED
    assert record.kind == "pdf"
    assert record.text_source == "pdf_text_layer"
    assert "ACME Corporation" in (record.extracted_text or "")
    assert record.result is not None
    assert record.result["invoice_number"] == "INV-7"
    assert record.result["total"] == "99.50"
    assert (record.model, record.prompt_version, record.attempts) == ("fake-model", "test_v1", 1)
    assert (record.input_tokens, record.output_tokens) == (200, 50)
    assert record.latency_ms is not None
    assert len(record.sha256) == 64


def test_same_file_is_deduplicated_without_calling_llm_again(session: Session) -> None:
    llm = FakeLLM([INVOICE_JSON])
    service = make_service(session, llm)

    first, first_created = service.process("a.pdf", PDF)
    second, second_created = service.process("renamed.pdf", PDF)

    assert (first_created, second_created) == (True, False)
    assert second.id == first.id
    assert len(llm.calls) == 1


def test_new_prompt_version_reprocesses_same_file(session: Session) -> None:
    make_service(session, FakeLLM([INVOICE_JSON])).process("a.pdf", PDF)
    llm = FakeLLM([INVOICE_JSON])
    service = DocumentService(
        DocumentRepository(session),
        DocumentTextExtractor(FakeOcr()),
        InvoiceExtractor(llm, PromptTemplate("test_v2", "$schema", "$document")),
    )

    _, created = service.process("a.pdf", PDF)

    assert created
    assert len(llm.calls) == 1


def test_image_is_processed_through_ocr(session: Session) -> None:
    service = make_service(session, FakeLLM([INVOICE_JSON]), ocr_text="INVOICE INV-7")

    record, _ = service.process("scan.png", make_image("whatever"))

    assert (record.kind, record.text_source) == ("png", "ocr")
    assert record.extracted_text == "INVOICE INV-7"


def test_llm_failure_is_stored_as_failed_record(session: Session) -> None:
    service = make_service(session, FailingLLM())

    with pytest.raises(DocumentProcessingError) as exc_info:
        service.process("invoice.pdf", PDF)

    assert isinstance(exc_info.value.cause, LLMError)
    stored = DocumentRepository(session).get(exc_info.value.document_id)
    assert stored is not None
    assert stored.status is DocumentStatus.FAILED
    assert stored.error == "upstream unavailable"
    assert "ACME Corporation" in (stored.extracted_text or "")
    assert stored.result is None


def test_failed_document_is_retried_on_next_upload(session: Session) -> None:
    with pytest.raises(DocumentProcessingError):
        make_service(session, FailingLLM()).process("invoice.pdf", PDF)

    record, created = make_service(session, FakeLLM([INVOICE_JSON])).process("invoice.pdf", PDF)

    assert created
    assert record.status is DocumentStatus.COMPLETED


def test_empty_ocr_result_is_stored_as_extraction_failure(session: Session) -> None:
    llm = FakeLLM()
    service = make_service(session, llm, ocr_text="")

    with pytest.raises(DocumentProcessingError) as exc_info:
        service.process("blank.png", make_image(""))

    assert isinstance(exc_info.value.cause, ExtractionError)
    assert llm.calls == []


@pytest.mark.parametrize(
    ("data", "error"),
    [
        (b"GIF89a not supported", UnsupportedDocumentError),
        (b"%PDF-1.7 broken", InvalidDocumentError),
    ],
)
def test_rejected_files_are_not_stored(
    session: Session, data: bytes, error: type[Exception]
) -> None:
    with pytest.raises(error):
        make_service(session, FakeLLM()).process("bad", data)

    assert DocumentRepository(session).list() == []
