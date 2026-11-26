import json
from datetime import date
from decimal import Decimal

from pydantic import BaseModel, ConfigDict, Field


class _Model(BaseModel):
    model_config = ConfigDict(extra="ignore")


class Party(_Model):
    name: str | None = None
    address: str | None = None


class LineItem(_Model):
    description: str
    quantity: Decimal | None = None
    total_price: Decimal | None = Field(default=None, description="Line total, not unit price")


class PaymentDetails(_Model):
    bank_name: str | None = None
    account_number: str | None = None
    payment_method: str | None = None


class Invoice(_Model):
    invoice_number: str | None = None
    invoice_date: date | None = None
    due_date: date | None = None
    seller: Party = Field(default_factory=Party)
    client: Party = Field(default_factory=Party)
    items: list[LineItem] = Field(default_factory=list)
    tax: Decimal | None = None
    discount: Decimal | None = None
    total: Decimal | None = None
    payment: PaymentDetails = Field(default_factory=PaymentDetails)


INVOICE_JSON_SCHEMA = json.dumps(Invoice.model_json_schema(), indent=2)
