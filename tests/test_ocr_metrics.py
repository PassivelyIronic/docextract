import json
from pathlib import Path

import pytest

from docextract.evaluation.dataset import load_samples
from docextract.evaluation.ocr_metrics import bow_f1, cer, normalize_text, wer


def test_normalize_text_casefolds_and_collapses_whitespace() -> None:
    assert normalize_text("  Invoice\n\tNO:  42 ") == "invoice no: 42"


def test_identical_texts_score_perfectly() -> None:
    text = "Invoice no: 84652373\nTotal $ 232,95"

    assert cer(text, text) == 0.0
    assert wer(text, text) == 0.0
    assert bow_f1(text, text) == 1.0


def test_known_error_rates() -> None:
    assert cer("abcd efgh", "abxd efgh") == pytest.approx(1 / 9)
    assert wer("total 232 usd", "total 282 usd") == pytest.approx(1 / 3)


def test_whitespace_and_case_differences_are_ignored() -> None:
    assert cer("Seller: ACME", "seller:\n\nacme") == 0.0


def test_bow_f1_ignores_reading_order_but_cer_does_not() -> None:
    reference = "Seller: Client: Nguyen-Roach Clark-Foster"
    reordered = "Seller: Nguyen-Roach Client: Clark-Foster"

    assert bow_f1(reference, reordered) == 1.0
    assert cer(reference, reordered) > 0.2


def test_bow_f1_counts_repeated_tokens() -> None:
    # reference has 4 tokens, hypothesis 2, both "10%" tokens match only once
    assert bow_f1("10% 10% 46,55 39,00", "10% 46,55") == pytest.approx(2 * 1.0 * 0.5 / 1.5)


@pytest.mark.parametrize(("reference", "hypothesis", "expected"), [("", "", 0.0), ("", "x", 1.0)])
def test_empty_reference(reference: str, hypothesis: str, expected: float) -> None:
    assert cer(reference, hypothesis) == expected
    assert wer(reference, hypothesis) == expected


def test_bow_f1_ignores_edge_punctuation() -> None:
    assert bow_f1("1 Apt: 853 Sharifurt;", "1. Apt. 853 Sharifurt,") == 1.0
    assert bow_f1("1 . 2", "1 2") == 1.0


def test_bow_f1_without_overlap_is_zero() -> None:
    assert bow_f1("invoice", "") == 0.0
    assert bow_f1("", "") == 1.0


def test_load_samples_resolves_paths_and_respects_limit(tmp_path: Path) -> None:
    rows = [
        {"id": f"s{i}", "image_path": f"images/s{i}.jpg", "ocr_text": "t", "annotation": {}}
        for i in range(3)
    ]
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text("\n".join(json.dumps(r) for r in rows) + "\n\n", encoding="utf-8")

    samples = load_samples(manifest, limit=2)

    assert [s.id for s in samples] == ["s0", "s1"]
    assert samples[0].image_path == tmp_path / "images" / "s0.jpg"
