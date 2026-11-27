"""Compare Tesseract preprocessing presets against the dataset's reference OCR text."""

import argparse
import json
import os
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from functools import partial
from pathlib import Path

from PIL import Image

from docextract.evaluation.dataset import InvoiceSample, load_samples
from docextract.evaluation.ocr_metrics import bow_f1, cer, wer
from docextract.extraction.ocr import OCR_PRESETS, TesseractOcr

# Tesseract spawns several OpenMP threads per process; with many parallel runs that only adds
# contention, so each process gets one thread and parallelism comes from the pool instead.
os.environ.setdefault("OMP_THREAD_LIMIT", "1")


@dataclass(frozen=True)
class SampleScore:
    sample_id: str
    cer: float
    wer: float
    bow_f1: float
    seconds: float


def score_sample(ocr: TesseractOcr, sample: InvoiceSample) -> SampleScore:
    with Image.open(sample.image_path) as image:
        started = time.perf_counter()
        text = ocr.read(image)
        seconds = time.perf_counter() - started
    return SampleScore(
        sample_id=sample.id,
        cer=cer(sample.ocr_text, text),
        wer=wer(sample.ocr_text, text),
        bow_f1=bow_f1(sample.ocr_text, text),
        seconds=seconds,
    )


def summarize(scores: list[SampleScore]) -> dict[str, float]:
    return {
        "cer": statistics.mean(s.cer for s in scores),
        "wer": statistics.mean(s.wer for s in scores),
        "bow_f1": statistics.mean(s.bow_f1 for s in scores),
        "seconds_per_page": statistics.mean(s.seconds for s in scores),
    }


def markdown_table(summaries: dict[str, dict[str, float]]) -> str:
    rows = [
        "| preset | CER | WER | BoW F1 | s/page |",
        "|---|---|---|---|---|",
    ]
    for preset, m in sorted(summaries.items(), key=lambda item: -item[1]["bow_f1"]):
        rows.append(
            f"| {preset} | {m['cer']:.3f} | {m['wer']:.3f} | {m['bow_f1']:.3f} "
            f"| {m['seconds_per_page']:.2f} |"
        )
    return "\n".join(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("eval/data/manifest.jsonl"))
    parser.add_argument("--presets", nargs="+", default=list(OCR_PRESETS), choices=OCR_PRESETS)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 4)
    parser.add_argument("--out-dir", type=Path, default=Path("eval/results"))
    args = parser.parse_args()

    samples = load_samples(args.manifest, args.limit)
    summaries: dict[str, dict[str, float]] = {}
    per_sample: dict[str, list[dict[str, object]]] = {}

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for preset in args.presets:
            ocr = TesseractOcr.from_preset(preset)
            started = time.perf_counter()
            scores = list(pool.map(partial(score_sample, ocr), samples))
            summaries[preset] = summarize(scores)
            per_sample[preset] = [asdict(score) for score in scores]
            print(
                f"{preset:<16} bow_f1={summaries[preset]['bow_f1']:.3f} "
                f"cer={summaries[preset]['cer']:.3f} ({time.perf_counter() - started:.0f}s)"
            )

    table = markdown_table(summaries)
    print(f"\n{len(samples)} samples (CER/WER: lower is better, BoW F1: higher)\n\n{table}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    report = {
        "created_at": stamp,
        "samples": len(samples),
        "presets": {name: asdict(OCR_PRESETS[name]) for name in args.presets},
        "summary": summaries,
        "per_sample": per_sample,
    }
    out_path = args.out_dir / f"ocr_{stamp}.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8", newline="\n")
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
