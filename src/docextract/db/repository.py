import uuid
from collections.abc import Sequence

from sqlalchemy import select
from sqlalchemy.orm import Session

from docextract.db.models import DocumentRecord, DocumentStatus


class DocumentRepository:
    def __init__(self, session: Session) -> None:
        self._session = session

    def save(self, record: DocumentRecord) -> DocumentRecord:
        self._session.add(record)
        self._session.commit()
        self._session.refresh(record)
        return record

    def get(self, document_id: uuid.UUID) -> DocumentRecord | None:
        return self._session.get(DocumentRecord, document_id)

    def list(
        self, limit: int = 20, offset: int = 0, status: DocumentStatus | None = None
    ) -> Sequence[DocumentRecord]:
        query = select(DocumentRecord).order_by(DocumentRecord.created_at.desc())
        if status is not None:
            query = query.where(DocumentRecord.status == status)
        return self._session.scalars(query.limit(limit).offset(offset)).all()

    def find_completed(self, sha256: str, prompt_version: str, model: str) -> DocumentRecord | None:
        query = (
            select(DocumentRecord)
            .where(
                DocumentRecord.sha256 == sha256,
                DocumentRecord.prompt_version == prompt_version,
                DocumentRecord.model == model,
                DocumentRecord.status == DocumentStatus.COMPLETED,
            )
            .order_by(DocumentRecord.created_at.desc())
            .limit(1)
        )
        return self._session.scalars(query).first()
