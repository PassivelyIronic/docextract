from collections.abc import Iterable
from pathlib import Path

import pytest

from docextract.extraction.llm import LLMResponse, Message

PROMPTS_DIR = Path(__file__).resolve().parents[1] / "prompts"


class FakeLLM:
    def __init__(
        self,
        responses: Iterable[str] = (),
        model: str = "fake-model",
        tokens_per_call: tuple[int, int] = (100, 20),
    ) -> None:
        self._responses = list(responses)
        self._model = model
        self._tokens = tokens_per_call
        self.calls: list[list[Message]] = []

    @property
    def model(self) -> str:
        return self._model

    def complete_json(self, messages: list[Message]) -> LLMResponse:
        self.calls.append(list(messages))
        if not self._responses:
            raise AssertionError("FakeLLM ran out of scripted responses")
        input_tokens, output_tokens = self._tokens
        return LLMResponse(
            content=self._responses.pop(0),
            model=self._model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )


@pytest.fixture
def prompts_dir() -> Path:
    return PROMPTS_DIR
