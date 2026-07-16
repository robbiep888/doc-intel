"""Pydantic models defining the structured data we extract from documents.

Milestone 1 ships a single hardcoded invoice schema. In milestone 2 this
becomes a pluggable per-document-type schema system under app/schemas/.
"""

from datetime import date
from decimal import Decimal

from pydantic import BaseModel, Field


class LineItem(BaseModel):
    """A single billable line on an invoice."""

    description: str = Field(description="What was sold, as written on the invoice.")
    quantity: float = Field(description="Number of units. Use 1 if not stated.")
    unit_price: Decimal = Field(description="Price per unit, without currency symbol.")
    total: Decimal = Field(description="Line total (quantity x unit_price).")


class InvoiceData(BaseModel):
    """Structured contents of an invoice.

    Money fields use Decimal, not float: floats cannot represent values like
    0.1 exactly, and rounding errors are unacceptable in financial data.
    Pydantic serializes Decimal as a JSON string (e.g. "1234.50") to preserve
    exactness on the wire.
    """

    invoice_number: str = Field(description="The invoice's identifier, exactly as printed.")
    invoice_date: date = Field(description="Date the invoice was issued (ISO 8601).")
    due_date: date | None = Field(
        default=None, description="Payment due date (ISO 8601), or null if not stated."
    )
    vendor_name: str = Field(description="Name of the company issuing the invoice.")
    vendor_address: str | None = Field(
        default=None, description="Vendor's postal address, or null if not stated."
    )
    customer_name: str = Field(description="Name of the party being billed.")
    customer_address: str | None = Field(
        default=None, description="Customer's postal address, or null if not stated."
    )
    line_items: list[LineItem] = Field(description="Every billable line on the invoice.")
    subtotal: Decimal = Field(description="Sum of line totals before tax.")
    tax: Decimal | None = Field(default=None, description="Tax amount, or null if no tax is shown.")
    total: Decimal = Field(description="Final amount due.")
    currency: str = Field(description="ISO 4217 currency code, e.g. USD or EUR.")
