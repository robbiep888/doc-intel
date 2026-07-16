"""Generate synthetic invoice PDFs for testing and evaluation.

All data here is fictional. The generator is committed (not just its output)
so the test set is reproducible and new layouts can be added for the
milestone-4 evaluation without hand-crafting PDFs.

Usage:
    python sample_docs/generate_samples.py
"""

from dataclasses import dataclass, field
from pathlib import Path

from reportlab.lib.pagesizes import LETTER
from reportlab.lib.units import inch
from reportlab.pdfgen.canvas import Canvas

OUTPUT_DIR = Path(__file__).parent


@dataclass
class Invoice:
    """Plain data describing one synthetic invoice."""

    filename: str
    number: str
    invoice_date: str
    due_date: str
    vendor_name: str
    vendor_address: str
    customer_name: str
    customer_address: str
    # (description, quantity, unit_price)
    items: list[tuple[str, float, float]] = field(default_factory=list)
    tax_rate: float = 0.0
    currency: str = "USD"

    @property
    def subtotal(self) -> float:
        return sum(qty * price for _, qty, price in self.items)

    @property
    def tax(self) -> float:
        return round(self.subtotal * self.tax_rate, 2)

    @property
    def total(self) -> float:
        return round(self.subtotal + self.tax, 2)


SAMPLES = [
    Invoice(
        filename="invoice_acme.pdf",
        number="INV-2026-0042",
        invoice_date="2026-06-30",
        due_date="2026-07-30",
        vendor_name="Acme Web Services LLC",
        vendor_address="500 Fictional Ave, Springfield, IL 62701",
        customer_name="Northwind Traders Inc.",
        customer_address="1 Harbor Blvd, Portland, OR 97201",
        items=[
            ("Cloud hosting - June 2026", 1, 149.00),
            ("Managed database (Postgres), 2 instances", 2, 85.00),
            ("Support hours", 3.5, 120.00),
        ],
        tax_rate=0.0875,
    ),
    Invoice(
        filename="invoice_globex.pdf",
        number="GBX-7719",
        invoice_date="2026-05-14",
        due_date="2026-06-13",
        vendor_name="Globex Consulting Group",
        vendor_address="42 Imaginary Street, Austin, TX 78701",
        customer_name="Initech Solutions",
        customer_address="9 Nowhere Lane, Denver, CO 80202",
        items=[
            ("On-site workshop (2 days)", 1, 3200.00),
            ("Travel expenses", 1, 418.75),
        ],
        tax_rate=0.0,
    ),
]


def build_invoice_pdf(invoice: Invoice, path: Path) -> None:
    """Render one invoice to a single-page PDF at the given path."""
    canvas = Canvas(str(path), pagesize=LETTER)
    width, height = LETTER
    margin = 1 * inch
    y = height - margin

    def line(text: str, size: int = 10, dy: float = 14, font: str = "Helvetica") -> None:
        # Closure over `y`: each call draws a line and advances the cursor.
        nonlocal y
        canvas.setFont(font, size)
        canvas.drawString(margin, y, text)
        y -= dy

    line("INVOICE", size=20, dy=30, font="Helvetica-Bold")
    line(f"Invoice number: {invoice.number}")
    line(f"Invoice date: {invoice.invoice_date}")
    line(f"Due date: {invoice.due_date}", dy=24)

    line("From:", font="Helvetica-Bold")
    line(invoice.vendor_name)
    line(invoice.vendor_address, dy=24)

    line("Bill to:", font="Helvetica-Bold")
    line(invoice.customer_name)
    line(invoice.customer_address, dy=30)

    line(
        f"{'Description':<48}{'Qty':>6}{'Unit price':>14}{'Amount':>12}",
        font="Courier-Bold",
    )
    for description, qty, price in invoice.items:
        line(
            f"{description:<48}{qty:>6g}{price:>14,.2f}{qty * price:>12,.2f}",
            font="Courier",
        )
    y -= 10

    line(f"{'Subtotal:':>68}{invoice.subtotal:>12,.2f}", font="Courier")
    if invoice.tax_rate:
        line(
            f"{'Tax (' + format(invoice.tax_rate * 100, '.2f') + '%):':>68}{invoice.tax:>12,.2f}",
            font="Courier",
        )
    line(
        f"{'Total due (' + invoice.currency + '):':>68}{invoice.total:>12,.2f}",
        font="Courier-Bold",
    )

    canvas.showPage()
    canvas.save()


def main() -> None:
    for invoice in SAMPLES:
        path = OUTPUT_DIR / invoice.filename
        build_invoice_pdf(invoice, path)
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
