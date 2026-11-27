from functools import lru_cache
from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="DOCEXTRACT_", env_file=".env", extra="ignore")

    database_url: str = "postgresql+psycopg://docextract:docextract@localhost:5432/docextract"

    llm_base_url: str | None = None
    llm_api_key: SecretStr = SecretStr("")
    llm_model: str = "gpt-4o-mini"
    llm_timeout_s: float = 60.0
    llm_max_retries: int = 2

    prompts_dir: Path = Path("prompts")
    prompt_version: str = "invoice_v2"
    max_extraction_attempts: int = 2
    max_document_chars: int = 20_000

    max_upload_bytes: int = 10 * 1024 * 1024
    max_pages: int = 10
    min_chars_per_page: int = 50

    ocr_preset: str = "psm6_binarized_upscaled"
    ocr_lang: str = "eng"


@lru_cache
def get_settings() -> Settings:
    return Settings()
