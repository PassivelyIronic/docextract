import uuid
from datetime import datetime

from pydantic import BaseModel, ConfigDict

from docextract.db.models import DocumentStatus
from docextract.domain.invoice import Invoice


class DocumentSummary(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    filename: str
    kind: str
    status: DocumentStatus
    text_source: str | None
    model: str
    prompt_version: str
    created_at: datetime


class DocumentRead(DocumentSummary):
    sha256: str
    result: Invoice | None
    error: str | None
    attempts: int | None
    input_tokens: int | None
    output_tokens: int | None
    latency_ms: int | None


class DocumentPage(BaseModel):
    items: list[DocumentSummary]
    limit: int
    offset: int


class HealthRead(BaseModel):
    status: str
    database: str


class ErrorRead(BaseModel):
    detail: str
    document_id: uuid.UUID | None = None
