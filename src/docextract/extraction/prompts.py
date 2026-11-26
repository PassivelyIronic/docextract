import re
import tomllib
from dataclasses import dataclass
from pathlib import Path
from string import Template

from docextract.extraction.llm import Message

_CLOSING_TAG_PATTERN = re.compile(r"<\s*/\s*document\s*>", re.IGNORECASE)


@dataclass(frozen=True)
class PromptTemplate:
    version: str
    system: str
    user: str

    def render(self, *, document: str, schema: str) -> list[Message]:
        values = {"document": sanitize_document(document), "schema": schema}
        return [
            {"role": "system", "content": Template(self.system).substitute(values)},
            {"role": "user", "content": Template(self.user).substitute(values)},
        ]


def sanitize_document(text: str) -> str:
    # The document must not be able to close its own delimiter and smuggle in instructions.
    return _CLOSING_TAG_PATTERN.sub("", text)


def load_prompt(prompts_dir: Path, version: str) -> PromptTemplate:
    path = prompts_dir / f"{version}.toml"
    with path.open("rb") as file:
        data = tomllib.load(file)
    return PromptTemplate(version=version, system=data["system"], user=data["user"])
