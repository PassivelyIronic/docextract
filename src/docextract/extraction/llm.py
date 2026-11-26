from dataclasses import dataclass
from typing import Literal, Protocol, TypedDict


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
