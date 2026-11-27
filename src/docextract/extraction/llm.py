from dataclasses import dataclass
from typing import Literal, Protocol, TypedDict, cast

import openai
from openai.types.chat import ChatCompletionMessageParam

from docextract.domain.errors import LLMError


class Message(TypedDict):
    role: Literal["system", "user", "assistant"]
    content: str


@dataclass(frozen=True)
class LLMResponse:
    content: str
    model: str
    input_tokens: int
    output_tokens: int


class LLMClient(Protocol):
    @property
    def model(self) -> str: ...

    def complete_json(self, messages: list[Message]) -> LLMResponse: ...


class OpenAICompatibleClient:
    """Works with OpenAI and any server exposing the same API (Gemini, Ollama, vLLM)."""

    def __init__(self, client: openai.OpenAI, model: str) -> None:
        self._client = client
        self._model = model

    @classmethod
    def connect(
        cls,
        model: str,
        api_key: str,
        base_url: str | None = None,
        timeout_s: float = 60.0,
        max_retries: int = 2,
    ) -> "OpenAICompatibleClient":
        client = openai.OpenAI(
            # Local servers such as Ollama ignore the key, but the SDK refuses an empty one.
            api_key=api_key or "unused",
            base_url=base_url,
            timeout=timeout_s,
            max_retries=max_retries,
        )
        return cls(client, model)

    @property
    def model(self) -> str:
        return self._model

    def complete_json(self, messages: list[Message]) -> LLMResponse:
        try:
            completion = self._client.chat.completions.create(
                model=self._model,
                messages=cast("list[ChatCompletionMessageParam]", messages),
                temperature=0,
                response_format={"type": "json_object"},
            )
        except openai.APIError as exc:
            raise LLMError(f"LLM request failed: {exc}") from exc

        content = completion.choices[0].message.content if completion.choices else None
        if not content:
            raise LLMError("LLM returned an empty response")
        usage = completion.usage
        return LLMResponse(
            content=content,
            model=completion.model or self._model,
            input_tokens=usage.prompt_tokens if usage else 0,
            output_tokens=usage.completion_tokens if usage else 0,
        )
