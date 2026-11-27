from collections import Counter

import jiwer

_EDGE_PUNCTUATION = ".,;:"


def normalize_text(text: str) -> str:
    return " ".join(text.casefold().split())


def cer(reference: str, hypothesis: str) -> float:
    reference, hypothesis = normalize_text(reference), normalize_text(hypothesis)
    if not reference:
        return 0.0 if not hypothesis else 1.0
    return float(jiwer.cer(reference, hypothesis))


def wer(reference: str, hypothesis: str) -> float:
    reference, hypothesis = normalize_text(reference), normalize_text(hypothesis)
    if not reference:
        return 0.0 if not hypothesis else 1.0
    return float(jiwer.wer(reference, hypothesis))


def bow_f1(reference: str, hypothesis: str) -> float:
    """F1 over the multiset of tokens, so it does not depend on reading order."""
    reference_tokens = _bag_of_words(reference)
    hypothesis_tokens = _bag_of_words(hypothesis)
    if not reference_tokens and not hypothesis_tokens:
        return 1.0
    overlap = sum((reference_tokens & hypothesis_tokens).values())
    if overlap == 0:
        return 0.0
    precision = overlap / hypothesis_tokens.total()
    recall = overlap / reference_tokens.total()
    return 2 * precision * recall / (precision + recall)


def _bag_of_words(text: str) -> Counter[str]:
    # Row numbers come out as "1." from Tesseract and "1" in the reference; edge punctuation
    # carries no content, so it is dropped instead of being counted as a recognition error.
    tokens = (token.strip(_EDGE_PUNCTUATION) for token in normalize_text(text).split())
    return Counter(token for token in tokens if token)
