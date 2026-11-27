import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from docextract.api.errors import register_exception_handlers
from docextract.api.middleware import request_context
from docextract.api.routes import documents, health
from docextract.config import Settings, get_settings
from docextract.db.models import Base
from docextract.db.session import build_engine, build_session_factory
from docextract.extraction.extractor import InvoiceExtractor
from docextract.extraction.llm import LLMClient, OpenAICompatibleClient
from docextract.extraction.ocr import OcrEngine, TesseractOcr
from docextract.extraction.prompts import load_prompt
from docextract.extraction.text import DocumentTextExtractor


def create_app(
    settings: Settings | None = None,
    llm_client: LLMClient | None = None,
    ocr: OcrEngine | None = None,
) -> FastAPI:
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        engine = build_engine(settings.database_url)
        Base.metadata.create_all(engine)
        app.state.settings = settings
        app.state.session_factory = build_session_factory(engine)
        app.state.text_extractor = DocumentTextExtractor(
            ocr or TesseractOcr.from_preset(settings.ocr_preset, settings.ocr_lang),
            max_pages=settings.max_pages,
            min_chars_per_page=settings.min_chars_per_page,
        )
        app.state.invoice_extractor = InvoiceExtractor(
            llm_client or _connect_llm(settings),
            load_prompt(settings.prompts_dir, settings.prompt_version),
            max_attempts=settings.max_extraction_attempts,
            max_document_chars=settings.max_document_chars,
        )
        yield
        engine.dispose()

    _configure_logging()
    app = FastAPI(
        title="docextract",
        summary="Extract structured data from invoices with OCR and an LLM",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.middleware("http")(request_context)
    register_exception_handlers(app)
    app.include_router(documents.router)
    app.include_router(health.router)
    return app


def _connect_llm(settings: Settings) -> OpenAICompatibleClient:
    return OpenAICompatibleClient.connect(
        model=settings.llm_model,
        api_key=settings.llm_api_key.get_secret_value(),
        base_url=settings.llm_base_url,
        timeout_s=settings.llm_timeout_s,
        max_retries=settings.llm_max_retries,
    )


def _configure_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
