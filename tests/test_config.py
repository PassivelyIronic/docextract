import pytest

from docextract.config import Settings


def test_reads_prefixed_environment_variables(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DOCEXTRACT_LLM_MODEL", "gemini-test")
    monkeypatch.setenv("DOCEXTRACT_LLM_API_KEY", "secret-value")
    monkeypatch.setenv("DOCEXTRACT_MAX_PAGES", "3")

    settings = Settings(_env_file=None)

    assert settings.llm_model == "gemini-test"
    assert settings.max_pages == 3
    assert settings.llm_api_key.get_secret_value() == "secret-value"


def test_api_key_is_masked_in_repr() -> None:
    settings = Settings(_env_file=None, llm_api_key="secret-value")

    assert "secret-value" not in repr(settings)
