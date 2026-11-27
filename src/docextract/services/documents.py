import hashlib
import logging
import time

from docextract.db.models import DocumentRecord, DocumentStatus
from docextract.db.repository import DocumentRepository
from docextract.domain.errors import DocumentProcessingError, ExtractionError, LLMError
from docextract.extraction.extractor import InvoiceExtractor
from docextract.extraction.text import DocumentTextExtractor, detect_kind

logger = logging.getLogger(__name__)


class DocumentService:
    def __init__(
        self,
        repository: DocumentRepository,
        text_extractor: DocumentTextExtractor,
        invoice_extractor: InvoiceExtractor,
    ) -> None:
        self._repository = repository
        self._text_extractor = text_extractor
        self._invoice_extractor = invoice_extractor

    def process(self, filename: str, data: bytes) -> tuple[DocumentRecord, bool]:
        """Return the stored record and whether it was created by this call."""
        sha256 = hashlib.sha256(data).hexdigest()
        model = self._invoice_extractor.model
        prompt_version = self._invoice_extractor.prompt_version

        existing = self._repository.find_completed(sha256, prompt_version, model)
        if existing is not None:
            logger.info("document %s reused for sha256=%s", existing.id, sha256[:12])
            return existing, False

        kind = detect_kind(data)
        started = time.perf_counter()
        extracted = self._text_extractor.extract(data)
        record = DocumentRecord(
            filename=filename[:255],
            sha256=sha256,
            kind=kind,
            text_source=extracted.source,
            extracted_text=extracted.text,
            model=model,
            prompt_version=prompt_version,
        )

        try:
            result = self._invoice_extractor.extract(extracted.text)
        except (LLMError, ExtractionError) as exc:
            record.status = DocumentStatus.FAILED
            record.error = str(exc)
            record.latency_ms = _elapsed_ms(started)
            self._repository.save(record)
            logger.warning(
                "document %s failed source=%s model=%s prompt=%s latency_ms=%d error=%s",
                record.id,
                extracted.source,
                model,
                prompt_version,
                record.latency_ms,
                exc,
            )
            raise DocumentProcessingError(record.id, exc) from exc

        record.status = DocumentStatus.COMPLETED
        record.result = result.invoice.model_dump(mode="json")
        record.attempts = result.attempts
        record.input_tokens = result.input_tokens
        record.output_tokens = result.output_tokens
        record.latency_ms = _elapsed_ms(started)
        self._repository.save(record)
        logger.info(
            "document %s completed source=%s model=%s prompt=%s attempts=%d latency_ms=%d "
            "tokens=%d+%d",
            record.id,
            extracted.source,
            model,
            prompt_version,
            result.attempts,
            record.latency_ms,
            result.input_tokens,
            result.output_tokens,
        )
        return record, True


def _elapsed_ms(started: float) -> int:
    return round((time.perf_counter() - started) * 1000)
