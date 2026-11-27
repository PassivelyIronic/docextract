import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class InvoiceSample:
    id: str
    image_path: Path
    ocr_text: str
    annotation: dict[str, Any]


def load_samples(manifest: Path, limit: int | None = None) -> list[InvoiceSample]:
    """Read a JSONL manifest; image paths in it are relative to the manifest's directory."""
    samples = []
    with manifest.open(encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue
            row = json.loads(line)
            samples.append(
                InvoiceSample(
                    id=row["id"],
                    image_path=manifest.parent / row["image_path"],
                    ocr_text=row["ocr_text"],
                    annotation=row["annotation"],
                )
            )
            if limit is not None and len(samples) >= limit:
                break
    return samples
