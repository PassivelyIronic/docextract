import uuid
from typing import Annotated

from fastapi import APIRouter, HTTPException, Query, Response, UploadFile, status
from fastapi.responses import PlainTextResponse
from starlette.concurrency import run_in_threadpool

from docextract.api.deps import DocumentServiceDep, RepositoryDep, SettingsDep
from docextract.api.schemas import DocumentPage, DocumentRead, DocumentSummary, ErrorRead
from docextract.db.models import DocumentRecord, DocumentStatus
from docextract.db.repository import DocumentRepository
from docextract.domain.errors import DocumentTooLargeError, InvalidDocumentError

router = APIRouter(prefix="/documents", tags=["documents"])


@router.post(
    "",
    status_code=status.HTTP_201_CREATED,
    responses={
        200: {"model": DocumentRead, "description": "Same file was already processed"},
        413: {"model": ErrorRead},
        415: {"model": ErrorRead},
        422: {"model": ErrorRead},
        502: {"model": ErrorRead},
    },
)
async def upload_document(
    file: UploadFile,
    response: Response,
    service: DocumentServiceDep,
    settings: SettingsDep,
) -> DocumentRead:
    data = await file.read(settings.max_upload_bytes + 1)
    if len(data) > settings.max_upload_bytes:
        raise DocumentTooLargeError(f"File exceeds {settings.max_upload_bytes} bytes")
    if not data:
        raise InvalidDocumentError("Uploaded file is empty")

    # OCR and the LLM call are blocking, keep them off the event loop.
    record, created = await run_in_threadpool(service.process, file.filename or "upload", data)
    if not created:
        response.status_code = status.HTTP_200_OK
    return DocumentRead.model_validate(record)


@router.get("")
def list_documents(
    repository: RepositoryDep,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0)] = 0,
    status_filter: Annotated[DocumentStatus | None, Query(alias="status")] = None,
) -> DocumentPage:
    records = repository.list(limit=limit, offset=offset, status=status_filter)
    return DocumentPage(
        items=[DocumentSummary.model_validate(record) for record in records],
        limit=limit,
        offset=offset,
    )


@router.get("/{document_id}", responses={404: {"model": ErrorRead}})
def get_document(document_id: uuid.UUID, repository: RepositoryDep) -> DocumentRead:
    return DocumentRead.model_validate(_get_or_404(repository, document_id))


@router.get(
    "/{document_id}/text",
    response_class=PlainTextResponse,
    responses={404: {"model": ErrorRead}},
)
def get_document_text(document_id: uuid.UUID, repository: RepositoryDep) -> str:
    return _get_or_404(repository, document_id).extracted_text or ""


def _get_or_404(repository: DocumentRepository, document_id: uuid.UUID) -> DocumentRecord:
    record = repository.get(document_id)
    if record is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Document not found")
    return record
