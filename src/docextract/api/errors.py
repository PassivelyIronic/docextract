import logging

from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse

from docextract.domain.errors import (
    DocExtractError,
    DocumentProcessingError,
    DocumentTooLargeError,
    ExtractionError,
    InvalidDocumentError,
    LLMError,
    UnsupportedDocumentError,
)

logger = logging.getLogger(__name__)

_STATUS_BY_ERROR: dict[type[DocExtractError], int] = {
    UnsupportedDocumentError: status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
    DocumentTooLargeError: status.HTTP_413_CONTENT_TOO_LARGE,
    InvalidDocumentError: status.HTTP_422_UNPROCESSABLE_CONTENT,
    ExtractionError: status.HTTP_422_UNPROCESSABLE_CONTENT,
    LLMError: status.HTTP_502_BAD_GATEWAY,
}


def register_exception_handlers(app: FastAPI) -> None:
    app.add_exception_handler(DocExtractError, _handle_domain_error)


async def _handle_domain_error(request: Request, exc: Exception) -> JSONResponse:
    error = exc.cause if isinstance(exc, DocumentProcessingError) else exc
    status_code = _status_for(error)
    body: dict[str, str] = {"detail": _public_message(error)}
    if isinstance(exc, DocumentProcessingError):
        body["document_id"] = str(exc.document_id)
    if status_code >= 500:
        logger.error("%s %s failed: %s", request.method, request.url.path, exc)
    return JSONResponse(body, status_code=status_code)


def _status_for(error: Exception) -> int:
    for error_type, status_code in _STATUS_BY_ERROR.items():
        if isinstance(error, error_type):
            return status_code
    return status.HTTP_500_INTERNAL_SERVER_ERROR


def _public_message(error: Exception) -> str:
    # Upstream errors can include provider details (URLs, account info); keep them in logs only.
    if isinstance(error, LLMError):
        return "Language model request failed"
    if _status_for(error) >= 500:
        return "Internal server error"
    return str(error)
