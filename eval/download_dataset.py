"""Download a reproducible subset of annotated invoices from the Voxel51 dataset on Hugging Face.

Images are not committed to the repository; only this script and evaluation results are.
"""

import argparse
import json
import random
import shutil
from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_download

REPO_ID = "Voxel51/high-quality-invoice-images-for-ocr"


def annotated_samples(samples_json: Path) -> list[dict[str, Any]]:
    with samples_json.open(encoding="utf-8") as file:
        samples: list[dict[str, Any]] = json.load(file)["samples"]
    usable = [s for s in samples if s.get("json_annotation") and s.get("ocr_text")]
    return sorted(usable, key=lambda s: str(s["filepath"]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, default=Path("eval/data"))
    args = parser.parse_args()

    samples_json = Path(hf_hub_download(REPO_ID, "samples.json", repo_type="dataset"))
    usable = annotated_samples(samples_json)
    selected = random.Random(args.seed).sample(usable, min(args.limit, len(usable)))
    print(f"{len(usable)} annotated samples, selected {len(selected)} with seed {args.seed}")

    images_dir = args.out_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    manifest = args.out_dir / "manifest.jsonl"
    with manifest.open("w", encoding="utf-8") as out:
        for index, sample in enumerate(selected, start=1):
            remote_path = str(sample["filepath"])
            target = images_dir / Path(remote_path).name
            if not target.exists():
                cached = hf_hub_download(REPO_ID, remote_path, repo_type="dataset")
                shutil.copyfile(cached, target)
            row = {
                "id": target.stem,
                "image_path": target.relative_to(args.out_dir).as_posix(),
                "ocr_text": sample["ocr_text"],
                "annotation": json.loads(sample["json_annotation"]),
            }
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            if index % 10 == 0:
                print(f"downloaded {index}/{len(selected)}")
    print(f"Wrote {manifest}")


if __name__ == "__main__":
    main()
