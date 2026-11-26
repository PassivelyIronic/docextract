from dataclasses import dataclass

from pydantic import ValidationError

from docextract.domain.errors import ExtractionError
from docextract.domain.invoice import INVOICE_JSON_SCHEMA, Invoice
from docextract.extraction.llm import LLMClient, Message
from docextract.extraction.prompts import PromptTemplate


@dataclass(frozen=True)
class ExtractionResult:
    invoice: Invoice
    model: str
    prompt_version: str
    attempts: int
    input_tokens: int
    output_tokens: int


class InvoiceExtractor:
    def __init__(
        self,
        llm: LLMClient,
        prompt: PromptTemplate,
        max_attempts: int = 2,
        max_document_chars: int = 20_000,
    ) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        self._llm = llm
        self._prompt = prompt
        self._max_attempts = max_attempts
        self._max_document_chars = max_document_chars

    @property
    def model(self) -> str:
        return self._llm.model

    @property
    def prompt_version(self) -> str:
        return self._prompt.version

    def extract(self, text: str) -> ExtractionResult:
        if not text.strip():
            raise ExtractionError("Document contains no readable text")

        messages = self._prompt.render(
            document=text[: self._max_document_chars], schema=INVOICE_JSON_SCHEMA
        )
        input_tokens = output_tokens = 0

        for attempt in range(1, self._max_attempts + 1):
            response = self._llm.complete_json(messages)
            input_tokens += response.input_tokens
            output_tokens += response.output_tokens
            try:
                invoice = Invoice.model_validate_json(response.content)
            except ValidationError as exc:
                messages = [
                    *messages,
                    {"role": "assistant", "content": response.content},
                    _repair_request(exc),
                ]
                continue
            return ExtractionResult(
                invoice=invoice,
                model=response.model,
                prompt_version=self._prompt.version,
                attempts=attempt,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
            )

        raise ExtractionError(f"Model output failed validation after {self._max_attempts} attempts")


def _repair_request(error: ValidationError) -> Message:
    problems = "\n".join(
        f"- {'.'.join(str(part) for part in item['loc']) or '<root>'}: {item['msg']}"
        for item in error.errors()
    )
    return {
        "role": "user",
        "content": (
            "Your JSON does not match the schema:\n"
            f"{problems}\n"
            "Return the corrected JSON object only."
        ),
    }
