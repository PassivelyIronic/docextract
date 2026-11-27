from datetime import date
from decimal import Decimal
from typing import Any

import pytest

from docextract.domain.invoice import Invoice
from docextract.evaluation.field_metrics import (
    FIELD_GROUPS,
    aggregate,
    compare_invoices,
    ground_truth_to_invoice,
    group_scores,
    parse_amount,
)

ANNOTATION: dict[str, Any] = {
    "invoice": {
        "client_name": "Clark-Foster",
        "client_address": "77477 Troy Cliff Apt. 853\nWashingtonbury, MS 78346",
        "seller_name": "Nguyen-Roach",
        "seller_address": "247 David Highway\nLake John, WV 84178",
        "invoice_number": "84652373",
        "invoice_date": "02/23/2021",
        "due_date": "",
    },
    "items": [
        {"description": "Stemware Rack", "quantity": "1.00", "total_price": "46.55"},
        {"description": "Wine Rack", "quantity": "4,00", "total_price": "1 110,00"},
    ],
    "subtotal": {"tax": "21.18", "discount": "", "total": "$ 1 232.95"},
    "payment_instructions": {
        "due_date": "03/25/2021",
        "bank_name": "",
        "account_number": "",
        "payment_method": "",
    },
}


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("232.95", "232.95"),
        ("5,00", "5.00"),
        ("70 577,35", "70577.35"),
        ("3 838.87", "3838.87"),
        ("$ 1,234.56", "1234.56"),
        ("1.234,5", "1234.5"),
        ("1,234", "1234"),
        ("42", "42"),
    ],
)
def test_parse_amount_formats(raw: str, expected: str) -> None:
    assert parse_amount(raw) == Decimal(expected)


@pytest.mark.parametrize("raw", [None, "", "  ", "$", "10%"])
def test_parse_amount_non_amounts(raw: str | None) -> None:
    assert parse_amount(raw) is None


def test_ground_truth_to_invoice_normalizes_dataset_strings() -> None:
    invoice = ground_truth_to_invoice(ANNOTATION)

    assert invoice.invoice_number == "84652373"
    assert invoice.invoice_date == date(2021, 2, 23)
    assert invoice.due_date == date(2021, 3, 25)
    assert invoice.seller.name == "Nguyen-Roach"
    assert invoice.client.address == "77477 Troy Cliff Apt. 853\nWashingtonbury, MS 78346"
    assert invoice.discount is None
    assert invoice.total == Decimal("1232.95")
    assert [item.total_price for item in invoice.items] == [Decimal("46.55"), Decimal("1110.00")]
    assert invoice.items[1].quantity == Decimal("4.00")
    assert invoice.payment.bank_name is None


def test_identical_invoices_score_one_everywhere() -> None:
    truth = ground_truth_to_invoice(ANNOTATION)

    scores = compare_invoices(truth, truth)

    assert set(scores.values()) == {1.0}


def test_formatting_differences_are_not_penalized() -> None:
    truth = ground_truth_to_invoice(ANNOTATION)
    predicted = truth.model_copy(
        update={
            "invoice_number": " 8465 2373 ",
            "seller": truth.seller.model_copy(
                update={"name": "NGUYEN-ROACH", "address": "247 David Highway, Lake John, WV 84178"}
            ),
        }
    )

    scores = compare_invoices(predicted, truth)

    assert scores["invoice_number"] == 1.0
    assert scores["seller_name"] == 1.0
    assert scores["seller_address"] == 1.0


def test_single_wrong_field_is_isolated() -> None:
    truth = ground_truth_to_invoice(ANNOTATION)
    predicted = truth.model_copy(update={"total": Decimal("1232.90")})

    scores = compare_invoices(predicted, truth)

    assert scores["total"] == 0.0
    assert sum(scores.values()) == len(scores) - 1


def test_missing_and_hallucinated_values() -> None:
    truth = ground_truth_to_invoice(ANNOTATION).model_copy(update={"due_date": None})
    predicted = truth.model_copy(
        update={
            "due_date": date(2021, 3, 1),
            "client": truth.client.model_copy(update={"name": None}),
        }
    )

    scores = compare_invoices(predicted, truth)

    assert scores["due_date"] == 0.0
    assert scores["client_name"] == 0.0


def test_items_total_price_f1_is_partial() -> None:
    truth = ground_truth_to_invoice(ANNOTATION)
    predicted = truth.model_copy(update={"items": truth.items[:1]})

    scores = compare_invoices(predicted, truth)

    assert scores["items_count"] == 0.0
    assert scores["items_total_price_f1"] == pytest.approx(2 * 1.0 * 0.5 / 1.5)


def test_empty_prediction_scores_low() -> None:
    scores = compare_invoices(Invoice(), ground_truth_to_invoice(ANNOTATION))

    assert scores["total"] == 0.0
    assert scores["items_total_price_f1"] == 0.0
    assert scores["due_date"] == 0.0


def test_aggregate_averages_fields_and_overall() -> None:
    summary = aggregate([{"a": 1.0, "b": 0.0}, {"a": 0.0, "b": 0.0}])

    assert summary == {"a": 0.5, "b": 0.0, "overall": 0.25}
    assert aggregate([]) == {}


def test_group_scores_cover_every_compared_field() -> None:
    truth = ground_truth_to_invoice(ANNOTATION)
    scores = compare_invoices(truth, truth)

    assert group_scores(scores) == dict.fromkeys(group_scores(scores), 1.0)
    assert {field for fields in FIELD_GROUPS.values() for field in fields} == set(scores)
