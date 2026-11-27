from collections.abc import Iterator
from typing import Annotated

from fastapi import Depends, Request
from sqlalchemy.orm import Session, sessionmaker

from docextract.config import Settings
from docextract.db.repository import DocumentRepository
from docextract.extraction.extractor import InvoiceExtractor
from docextract.extraction.text import DocumentTextExtractor
from docextract.services.documents import DocumentService


def get_settings(request: Request) -> Settings:
    settings: Settings = request.app.state.settings
    return settings


def get_session(request: Request) -> Iterator[Session]:
    session_factory: sessionmaker[Session] = request.app.state.session_factory
    with session_factory() as session:
        yield session


SettingsDep = Annotated[Settings, Depends(get_settings)]
SessionDep = Annotated[Session, Depends(get_session)]


def get_repository(session: SessionDep) -> DocumentRepository:
    return DocumentRepository(session)


RepositoryDep = Annotated[DocumentRepository, Depends(get_repository)]


def get_document_service(request: Request, repository: RepositoryDep) -> DocumentService:
    text_extractor: DocumentTextExtractor = request.app.state.text_extractor
    invoice_extractor: InvoiceExtractor = request.app.state.invoice_extractor
    return DocumentService(repository, text_extractor, invoice_extractor)


DocumentServiceDep = Annotated[DocumentService, Depends(get_document_service)]
