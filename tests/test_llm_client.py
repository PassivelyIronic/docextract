import json
from collections.abc import Callable
from typing import Any

import httpx2
import openai
import pytest

from docextract.domain.errors import LLMError
from docextract.extraction.llm import Message, OpenAICompatibleClient

MESSAGES: list[Message] = [
    {"role": "system", "content": "Return JSON."},
    {"role": "user", "content": "<document>INVOICE 1</document>"},
]

Handler = Callable[[httpx2.Request], httpx2.Response]


def completion_body(content: str | None, usage: dict[str, int] | None = None) -> dict[str, Any]:
    return {
        "id": "cmpl-1",
        "object": "chat.completion",
        "created": 0,
        "model": "served-model-001",
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": content},
            }
        ],
        "usage": usage,
    }


def make_client(handler: Handler) -> OpenAICompatibleClient:
    sdk = openai.OpenAI(
        api_key="test-key",
        base_url="https://llm.test/v1",
        max_retries=0,
        http_client=openai.DefaultHttpxClient(transport=httpx2.MockTransport(handler)),
    )
    return OpenAICompatibleClient(sdk, model="test-model")


def test_sends_json_mode_request_and_parses_usage() -> None:
    requests: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        usage = {"prompt_tokens": 120, "completion_tokens": 30, "total_tokens": 150}
        return httpx2.Response(200, json=completion_body('{"total": 10}', usage))

    response = make_client(handler).complete_json(MESSAGES)

    payload = json.loads(requests[0].content)
    assert requests[0].url.path == "/v1/chat/completions"
    assert payload["model"] == "test-model"
    assert payload["messages"] == MESSAGES
    assert payload["temperature"] == 0
    assert payload["response_format"] == {"type": "json_object"}
    assert response.content == '{"total": 10}'
    assert response.model == "served-model-001"
    assert (response.input_tokens, response.output_tokens) == (120, 30)


def test_missing_usage_counts_as_zero_tokens() -> None:
    client = make_client(lambda _: httpx2.Response(200, json=completion_body("{}")))

    response = client.complete_json(MESSAGES)

    assert (response.input_tokens, response.output_tokens) == (0, 0)


@pytest.mark.parametrize("status", [400, 401, 429, 500])
def test_http_errors_become_llm_error(status: int) -> None:
    client = make_client(lambda _: httpx2.Response(status, json={"error": {"message": "nope"}}))

    with pytest.raises(LLMError):
        client.complete_json(MESSAGES)


def test_connection_error_becomes_llm_error() -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError("connection refused", request=request)

    with pytest.raises(LLMError):
        make_client(handler).complete_json(MESSAGES)


@pytest.mark.parametrize("content", [None, ""])
def test_empty_content_becomes_llm_error(content: str | None) -> None:
    client = make_client(lambda _: httpx2.Response(200, json=completion_body(content)))

    with pytest.raises(LLMError, match="empty"):
        client.complete_json(MESSAGES)


def test_connect_uses_placeholder_key_for_keyless_servers() -> None:
    client = OpenAICompatibleClient.connect(
        model="qwen2.5:7b-instruct", api_key="", base_url="http://ollama:11434/v1"
    )

    assert client.model == "qwen2.5:7b-instruct"
