"""Measure field-level extraction accuracy against the dataset's ground-truth annotations.

--source reference feeds the dataset's own OCR text to the LLM (isolates prompt and model),
--source ocr runs our Tesseract first (full pipeline). The gap between them is the cost of OCR.
"""

import argparse
import json
import os
import re
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from PIL import Image

from docextract.config import get_settings
from docextract.domain.errors import ExtractionError, LLMError
from docextract.evaluation.dataset import InvoiceSample, load_samples
from docextract.evaluation.field_metrics import (
    aggregate,
    compare_invoices,
    ground_truth_to_invoice,
    group_scores,
)
from docextract.extraction.extractor import InvoiceExtractor
from docextract.extraction.llm import OpenAICompatibleClient
from docextract.extraction.ocr import OCR_PRESETS, TesseractOcr
from docextract.extraction.prompts import load_prompt

os.environ.setdefault("OMP_THREAD_LIMIT", "1")

Source = Literal["reference", "ocr"]


@dataclass(frozen=True)
class Pipeline:
    source: Source
    ocr: TesseractOcr
    extractor: InvoiceExtractor


def document_text(pipeline: Pipeline, sample: InvoiceSample) -> str:
    if pipeline.source == "reference":
        return sample.ocr_text
    with Image.open(sample.image_path) as image:
        return pipeline.ocr.read(image)


def evaluate_sample(pipeline: Pipeline, sample: InvoiceSample) -> dict[str, Any]:
    truth = ground_truth_to_invoice(sample.annotation)
    row: dict[str, Any] = {"id": sample.id, "truth": truth.model_dump(mode="json")}
    started = time.perf_counter()
    try:
        result = pipeline.extractor.extract(document_text(pipeline, sample))
    except (ExtractionError, LLMError) as exc:
        return row | {
            "error": f"{type(exc).__name__}: {exc}",
            "scores": dict.fromkeys(compare_invoices(truth, truth), 0.0),
            "latency_s": time.perf_counter() - started,
        }
    return row | {
        "prediction": result.invoice.model_dump(mode="json"),
        "scores": compare_invoices(result.invoice, truth),
        "attempts": result.attempts,
        "input_tokens": result.input_tokens,
        "output_tokens": result.output_tokens,
        "latency_s": time.perf_counter() - started,
    }


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    succeeded = [r for r in rows if "error" not in r]
    fields = aggregate(r["scores"] for r in rows)
    return {
        "samples": len(rows),
        "failed": len(rows) - len(succeeded),
        "needed_repair": sum(r["attempts"] > 1 for r in succeeded),
        "mean_attempts": _mean(r["attempts"] for r in succeeded),
        "mean_input_tokens": _mean(r["input_tokens"] for r in succeeded),
        "mean_output_tokens": _mean(r["output_tokens"] for r in succeeded),
        "mean_latency_s": _mean(r["latency_s"] for r in rows),
        "fields": fields,
        "groups": group_scores(fields),
    }


def markdown_report(config: dict[str, Any], summary: dict[str, Any]) -> str:
    fields = summary["fields"]
    groups = summary["groups"]
    tokens = summary["mean_input_tokens"] + summary["mean_output_tokens"]
    lines = [
        "| source | prompt | model | invoice_no | dates | parties | amounts | items | overall "
        "| tokens/doc |",
        "|---|---|---|---|---|---|---|---|---|---|",
        f"| {config['source']} | {config['prompt']} | {config['model']} "
        + "".join(f"| {groups[g]:.2f} " for g in ("invoice_no", "dates", "parties", "amounts"))
        + f"| {groups['items']:.2f} | **{fields['overall']:.3f}** | {tokens:.0f} |",
        "",
        "| field | accuracy |",
        "|---|---|",
        *(f"| {name} | {value:.2f} |" for name, value in fields.items() if name != "overall"),
        "",
        f"samples: {summary['samples']}, failed: {summary['failed']}, "
        f"needed repair: {summary['needed_repair']}, "
        f"mean attempts: {summary['mean_attempts']:.2f}, "
        f"mean latency: {summary['mean_latency_s']:.1f}s",
    ]
    return "\n".join(lines)


def main() -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--manifest", type=Path, default=Path("eval/data/manifest.jsonl"))
    parser.add_argument("--source", choices=["reference", "ocr"], default="reference")
    parser.add_argument("--ocr-preset", default=settings.ocr_preset, choices=OCR_PRESETS)
    parser.add_argument("--prompt", default="invoice_v1")
    parser.add_argument("--model", default=settings.llm_model)
    parser.add_argument("--base-url", default=settings.llm_base_url)
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out-dir", type=Path, default=Path("eval/results"))
    args = parser.parse_args()

    llm = OpenAICompatibleClient.connect(
        model=args.model,
        api_key=settings.llm_api_key.get_secret_value(),
        base_url=args.base_url,
        timeout_s=settings.llm_timeout_s,
        max_retries=6,
    )
    pipeline = Pipeline(
        source=args.source,
        ocr=TesseractOcr.from_preset(args.ocr_preset, settings.ocr_lang),
        extractor=InvoiceExtractor(
            llm,
            load_prompt(settings.prompts_dir, args.prompt),
            max_attempts=settings.max_extraction_attempts,
            max_document_chars=settings.max_document_chars,
        ),
    )
    samples = load_samples(args.manifest, args.limit)

    rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for row in pool.map(lambda sample: evaluate_sample(pipeline, sample), samples):
            rows.append(row)
            status = row.get("error") or f"overall={statistics.mean(row['scores'].values()):.2f}"
            print(f"[{len(rows)}/{len(samples)}] {row['id']} {status}")

    config = {
        "source": args.source,
        "ocr_preset": args.ocr_preset if args.source == "ocr" else None,
        "prompt": args.prompt,
        "model": args.model,
        "base_url": args.base_url,
    }
    summary = summarize(rows)
    report = markdown_report(config, summary)
    print(f"\n{report}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    model_slug = re.sub(r"[^A-Za-z0-9.]+", "-", args.model)
    out_path = args.out_dir / f"extraction_{args.source}_{args.prompt}_{model_slug}_{stamp}.json"
    out_path.write_text(
        json.dumps({"config": config, "summary": summary, "samples": rows}, indent=2),
        encoding="utf-8",
        newline="\n",
    )
    print(f"\nSaved {out_path}")


def _mean(values: Any) -> float:
    values = list(values)
    return statistics.mean(values) if values else 0.0


if __name__ == "__main__":
    main()
