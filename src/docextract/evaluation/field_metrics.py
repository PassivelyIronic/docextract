import re
import statistics
from collections import Counter
from collections.abc import Callable, Iterable
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
from typing import Any

from rapidfuzz import fuzz, utils

from docextract.domain.invoice import Invoice, LineItem, Party, PaymentDetails

ADDRESS_MATCH_THRESHOLD = 90

FIELD_GROUPS: dict[str, tuple[str, ...]] = {
    "invoice_no": ("invoice_number",),
    "dates": ("invoice_date", "due_date"),
    "parties": ("seller_name", "client_name", "seller_address", "client_address"),
    "amounts": ("tax", "total"),
    "items": ("items_count", "items_total_price_f1"),
}


def parse_amount(raw: str | None) -> Decimal | None:
    """Parse "232.95", "5,00", "70 577,35" or "$ 3 838.87"; a trailing 1-2 digits group is cents."""
    if raw is None or "%" in raw:
        return None
    cleaned = re.sub(r"[^\d.,-]", "", raw)
    if not re.search(r"\d", cleaned):
        return None
    separator = max(cleaned.rfind("."), cleaned.rfind(","))
    if separator != -1 and len(cleaned) - separator - 1 in (1, 2):
        whole = re.sub(r"[.,]", "", cleaned[:separator])
        cleaned = f"{whole}.{cleaned[separator + 1 :]}"
    else:
        cleaned = re.sub(r"[.,]", "", cleaned)
    try:
        return Decimal(cleaned)
    except InvalidOperation:
        return None


def ground_truth_to_invoice(annotation: dict[str, Any]) -> Invoice:
    header = annotation.get("invoice") or {}
    summary = annotation.get("subtotal") or {}
    payment = annotation.get("payment_instructions") or {}
    return Invoice(
        invoice_number=_blank_to_none(header.get("invoice_number")),
        invoice_date=_parse_us_date(header.get("invoice_date")),
        due_date=_parse_us_date(header.get("due_date") or payment.get("due_date")),
        seller=Party(
            name=_blank_to_none(header.get("seller_name")),
            address=_blank_to_none(header.get("seller_address")),
        ),
        client=Party(
            name=_blank_to_none(header.get("client_name")),
            address=_blank_to_none(header.get("client_address")),
        ),
        items=[
            LineItem(
                description=item.get("description") or "",
                quantity=parse_amount(item.get("quantity")),
                total_price=parse_amount(item.get("total_price")),
            )
            for item in annotation.get("items") or []
        ],
        tax=parse_amount(summary.get("tax")),
        discount=parse_amount(summary.get("discount")),
        total=parse_amount(summary.get("total")),
        payment=PaymentDetails(
            bank_name=_blank_to_none(payment.get("bank_name")),
            account_number=_blank_to_none(payment.get("account_number")),
            payment_method=_blank_to_none(payment.get("payment_method")),
        ),
    )


def compare_invoices(predicted: Invoice, truth: Invoice) -> dict[str, float]:
    return {
        "invoice_number": _match(
            predicted.invoice_number, truth.invoice_number, _normalize_identifier
        ),
        "invoice_date": float(predicted.invoice_date == truth.invoice_date),
        "due_date": float(predicted.due_date == truth.due_date),
        "seller_name": _match(predicted.seller.name, truth.seller.name, _normalize_name),
        "client_name": _match(predicted.client.name, truth.client.name, _normalize_name),
        "seller_address": _address_match(predicted.seller.address, truth.seller.address),
        "client_address": _address_match(predicted.client.address, truth.client.address),
        "tax": float(predicted.tax == truth.tax),
        "total": float(predicted.total == truth.total),
        "items_count": float(len(predicted.items) == len(truth.items)),
        "items_total_price_f1": _multiset_f1(
            (item.total_price for item in predicted.items),
            (item.total_price for item in truth.items),
        ),
    }


def aggregate(results: Iterable[dict[str, float]]) -> dict[str, float]:
    results = list(results)
    if not results:
        return {}
    fields = {field: statistics.mean(r[field] for r in results) for field in results[0]}
    return {**fields, "overall": statistics.mean(fields.values())}


def group_scores(field_scores: dict[str, float]) -> dict[str, float]:
    return {
        group: statistics.mean(field_scores[field] for field in fields)
        for group, fields in FIELD_GROUPS.items()
    }


def _blank_to_none(value: str | None) -> str | None:
    return value.strip() or None if value else None


def _parse_us_date(value: str | None) -> date | None:
    if not value or not value.strip():
        return None
    return datetime.strptime(value.strip(), "%m/%d/%Y").date()


def _normalize_identifier(value: str) -> str:
    return re.sub(r"\s+", "", value).upper()


def _normalize_name(value: str) -> str:
    return " ".join(value.casefold().split())


def _match(predicted: str | None, truth: str | None, normalize: Callable[[str], str]) -> float:
    if predicted is None or truth is None:
        return float(predicted is None and truth is None)
    return float(normalize(predicted) == normalize(truth))


def _address_match(predicted: str | None, truth: str | None) -> float:
    if predicted is None or truth is None:
        return float(predicted is None and truth is None)
    score = fuzz.token_sort_ratio(predicted, truth, processor=utils.default_process)
    return float(score >= ADDRESS_MATCH_THRESHOLD)


def _multiset_f1(predicted: Iterable[Decimal | None], truth: Iterable[Decimal | None]) -> float:
    predicted_values = Counter(value for value in predicted if value is not None)
    truth_values = Counter(value for value in truth if value is not None)
    if not predicted_values and not truth_values:
        return 1.0
    overlap = sum((predicted_values & truth_values).values())
    if overlap == 0:
        return 0.0
    precision = overlap / predicted_values.total()
    recall = overlap / truth_values.total()
    return 2 * precision * recall / (precision + recall)
