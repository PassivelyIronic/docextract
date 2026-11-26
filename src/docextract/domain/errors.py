import uuid


class DocExtractError(Exception):
    pass


class UnsupportedDocumentError(DocExtractError):
    pass


class DocumentTooLargeError(DocExtractError):
    pass


class InvalidDocumentError(DocExtractError):
    pass


class LLMError(DocExtractError):
    pass


class ExtractionError(DocExtractError):
    pass


class DocumentProcessingError(DocExtractError):
    """Extraction failed after the document was already stored as a failed record."""

    def __init__(self, document_id: uuid.UUID, cause: LLMError | ExtractionError) -> None:
        super().__init__(str(cause))
        self.document_id = document_id
        self.cause = cause
