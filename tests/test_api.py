import json
from collections.abc import Iterator
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from docextract.config import Settings
from docextract.domain.errors import LLMError
from docextract.extraction.llm import LLMResponse, Message
from docextract.main import create_app
from tests.conftest import PROMPTS_DIR, FakeLLM, FakeOcr, make_image, make_text_pdf

INVOICE_JSON = json.dumps(
    {
        "invoice_number": "INV-42",
        "invoice_date": "2024-05-01",
        "seller": {"name": "ACME"},
        "items": [{"description": "Widget", "quantity": 2, "total_price": 20}],
        "total": 21.5,
    }
)
PDF = make_text_pdf(["INVOICE INV-42 from ACME Corporation, two widgets, total due 21.50"])
MAX_UPLOAD_BYTES = 50_000


def make_settings() -> Settings:
    return Settings(
        _env_file=None,
        database_url="sqlite+pysqlite:///:memory:",
        prompts_dir=PROMPTS_DIR,
        prompt_version="invoice_v2",
        max_upload_bytes=MAX_UPLOAD_BYTES,
    )


@pytest.fixture
def llm() -> FakeLLM:
    return FakeLLM([INVOICE_JSON])


@pytest.fixture
def client(llm: FakeLLM) -> Iterator[TestClient]:
    app = create_app(make_settings(), llm_client=llm, ocr=FakeOcr("INVOICE INV-42 scanned"))
    with TestClient(app) as test_client:
        yield test_client


def upload(client: TestClient, data: bytes, filename: str = "invoice.pdf") -> Any:
    return client.post("/documents", files={"file": (filename, data, "application/pdf")})


def test_upload_creates_document_and_get_returns_it(client: TestClient) -> None:
    created = upload(client, PDF)

    assert created.status_code == 201
    body = created.json()
    assert body["status"] == "completed"
    assert body["filename"] == "invoice.pdf"
    assert body["text_source"] == "pdf_text_layer"
    assert body["prompt_version"] == "invoice_v2"
    assert body["result"]["invoice_number"] == "INV-42"
    assert body["result"]["total"] == "21.5"
    assert "extracted_text" not in body

    fetched = client.get(f"/documents/{body['id']}")
    assert fetched.status_code == 200
    assert fetched.json() == body


def test_extracted_text_is_available_as_plain_text(client: TestClient) -> None:
    document_id = upload(client, PDF).json()["id"]

    response = client.get(f"/documents/{document_id}/text")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")
    assert "ACME Corporation" in response.text


def test_image_upload_goes_through_ocr(client: TestClient) -> None:
    response = upload(client, make_image("x"), filename="scan.png")

    assert response.status_code == 201
    assert response.json()["text_source"] == "ocr"


def test_duplicate_upload_returns_existing_document(client: TestClient, llm: FakeLLM) -> None:
    first = upload(client, PDF)
    second = upload(client, PDF, filename="copy.pdf")

    assert (first.status_code, second.status_code) == (201, 200)
    assert second.json()["id"] == first.json()["id"]
    assert len(llm.calls) == 1


def test_unsupported_file_type_is_415(client: TestClient) -> None:
    response = upload(client, b"GIF89a fake image", filename="x.gif")

    assert response.status_code == 415
    assert "PDF, JPEG and PNG" in response.json()["detail"]


def test_file_over_limit_is_413(client: TestClient, llm: FakeLLM) -> None:
    response = upload(client, b"%PDF-" + b"0" * MAX_UPLOAD_BYTES)

    assert response.status_code == 413
    assert llm.calls == []


@pytest.mark.parametrize("data", [b"", b"%PDF-1.7 corrupted"])
def test_empty_or_corrupted_file_is_422(client: TestClient, data: bytes) -> None:
    assert upload(client, data).status_code == 422


def test_missing_file_field_is_422(client: TestClient) -> None:
    assert client.post("/documents").status_code == 422


def test_unknown_document_is_404(client: TestClient) -> None:
    missing = "00000000-0000-0000-0000-000000000000"

    assert client.get(f"/documents/{missing}").status_code == 404
    assert client.get(f"/documents/{missing}/text").status_code == 404


class FailingLLM(FakeLLM):
    def complete_json(self, messages: list[Message]) -> LLMResponse:
        raise LLMError("401 invalid key sk-secret for account 123")


def test_llm_failure_is_502_with_stored_failed_document() -> None:
    app = create_app(make_settings(), llm_client=FailingLLM(), ocr=FakeOcr())
    with TestClient(app) as client:
        response = upload(client, PDF)

        assert response.status_code == 502
        body = response.json()
        assert body["detail"] == "Language model request failed"
        assert "sk-secret" not in response.text

        failed = client.get("/documents", params={"status": "failed"}).json()["items"]
        assert [item["id"] for item in failed] == [body["document_id"]]
        assert client.get("/documents", params={"status": "completed"}).json()["items"] == []


def test_invalid_model_output_is_422_with_document_id() -> None:
    llm = FakeLLM(['{"items": "nope"}', '{"invoice_date": "never"}'])
    app = create_app(make_settings(), llm_client=llm, ocr=FakeOcr())
    with TestClient(app) as client:
        response = upload(client, PDF)

    assert response.status_code == 422
    assert "document_id" in response.json()


def test_list_documents_paginates_newest_first(client: TestClient, llm: FakeLLM) -> None:
    llm.add_responses([INVOICE_JSON, INVOICE_JSON])
    ids = [upload(client, make_text_pdf([f"INVOICE {i} " * 10])).json()["id"] for i in range(3)]

    page = client.get("/documents", params={"limit": 2, "offset": 0}).json()

    assert [item["id"] for item in page["items"]] == ids[::-1][:2]
    assert (page["limit"], page["offset"]) == (2, 0)


@pytest.mark.parametrize("params", [{"limit": 0}, {"limit": 101}, {"offset": -1}, {"status": "x"}])
def test_list_documents_validates_query(client: TestClient, params: dict[str, Any]) -> None:
    assert client.get("/documents", params=params).status_code == 422


def test_health_reports_database_ok(client: TestClient) -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "database": "ok"}


def test_health_is_503_when_database_fails(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken_execute(*args: object, **kwargs: object) -> None:
        raise OperationalError("SELECT 1", {}, Exception("connection refused"))

    monkeypatch.setattr(Session, "execute", broken_execute)

    response = client.get("/health")

    assert response.status_code == 503
    assert response.json()["database"] == "error"


def test_request_id_is_echoed_or_generated(client: TestClient) -> None:
    echoed = client.get("/health", headers={"X-Request-ID": "abc-123"})
    generated = client.get("/health", headers={"X-Request-ID": "bad id\nINJECTED"})

    assert echoed.headers["X-Request-ID"] == "abc-123"
    assert len(generated.headers["X-Request-ID"]) == 32
