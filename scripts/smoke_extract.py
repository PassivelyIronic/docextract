"""Run the extraction pipeline on one file against the LLM configured in .env (no database)."""

import argparse
import json
import time
from pathlib import Path

from docextract.config import get_settings
from docextract.extraction.extractor import InvoiceExtractor
from docextract.extraction.llm import OpenAICompatibleClient
from docextract.extraction.ocr import TesseractOcr
from docextract.extraction.prompts import load_prompt
from docextract.extraction.text import DocumentTextExtractor


def main() -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    parser.add_argument("--prompt", default=settings.prompt_version)
    parser.add_argument("--ocr-preset", default=settings.ocr_preset)
    args = parser.parse_args()

    llm = OpenAICompatibleClient.connect(
        model=settings.llm_model,
        api_key=settings.llm_api_key.get_secret_value(),
        base_url=settings.llm_base_url,
        timeout_s=settings.llm_timeout_s,
        max_retries=settings.llm_max_retries,
    )
    ocr = TesseractOcr.from_preset(args.ocr_preset, settings.ocr_lang)
    extracted = DocumentTextExtractor(ocr).extract(args.file.read_bytes())
    print(f"--- text ({extracted.source}, pages={extracted.page_count}) ---\n{extracted.text}\n")

    extractor = InvoiceExtractor(llm, load_prompt(settings.prompts_dir, args.prompt))
    started = time.perf_counter()
    result = extractor.extract(extracted.text)
    elapsed = time.perf_counter() - started

    print(
        f"--- {result.model} / {result.prompt_version} / attempts={result.attempts} / "
        f"tokens={result.input_tokens}+{result.output_tokens} / {elapsed:.1f}s ---"
    )
    print(json.dumps(result.invoice.model_dump(mode="json"), indent=2))


if __name__ == "__main__":
    main()
