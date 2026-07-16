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
        """Sum of all line amounts before tax."""
        amount = 0.0
        for _description, quantity, unit_price in self.items:
            amount += quantity * unit_price
        return amount

    @property
    def tax(self) -> float:
        """Tax owed on the subtotal, rounded to cents."""
        return round(self.subtotal * self.tax_rate, 2)

    @property
    def total(self) -> float:
        """Final amount due (subtotal + tax)."""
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


class LineWriter:
    """Writes lines of text top-to-bottom on a PDF canvas, tracking the vertical position.

    ReportLab has no concept of "the next line" — every drawString call needs
    explicit x/y coordinates. This class remembers the current y position so
    the layout code below reads like a sequence of print statements.
    """

    def __init__(self, canvas: Canvas, x: float, y: float) -> None:
        self.canvas = canvas
        self.x = x
        self.y = y

    def write(self, text: str, size: int = 10, dy: float = 14, font: str = "Helvetica") -> None:
        """Draw one line of text, then move the cursor down by dy points."""
        self.canvas.setFont(font, size)
        self.canvas.drawString(self.x, self.y, text)
        self.y -= dy

    def skip(self, dy: float) -> None:
        """Move the cursor down without drawing anything."""
        self.y -= dy


def build_invoice_pdf(invoice: Invoice, path: Path) -> None:
    """Render one invoice to a single-page PDF at the given path."""
    canvas = Canvas(str(path), pagesize=LETTER)
    page_height = LETTER[1]
    margin = 1 * inch
    writer = LineWriter(canvas, x=margin, y=page_height - margin)

    writer.write("INVOICE", size=20, dy=30, font="Helvetica-Bold")
    writer.write(f"Invoice number: {invoice.number}")
    writer.write(f"Invoice date: {invoice.invoice_date}")
    writer.write(f"Due date: {invoice.due_date}", dy=24)

    writer.write("From:", font="Helvetica-Bold")
    writer.write(invoice.vendor_name)
    writer.write(invoice.vendor_address, dy=24)

    writer.write("Bill to:", font="Helvetica-Bold")
    writer.write(invoice.customer_name)
    writer.write(invoice.customer_address, dy=30)

    # The line-item table is plain text in a monospaced font (Courier), using
    # format specs to pad each value into a fixed-width column: {x:<48} means
    # left-aligned in 48 characters, {x:>12,.2f} right-aligned in 12 with
    # thousands separators and 2 decimals. {qty:>6g} drops trailing zeros
    # (prints "2" not "2.0", but keeps "3.5").
    header = f"{'Description':<48}{'Qty':>6}{'Unit price':>14}{'Amount':>12}"
    writer.write(header, font="Courier-Bold")
    for description, quantity, unit_price in invoice.items:
        amount = quantity * unit_price
        row = f"{description:<48}{quantity:>6g}{unit_price:>14,.2f}{amount:>12,.2f}"
        writer.write(row, font="Courier")
    writer.skip(10)

    writer.write(f"{'Subtotal:':>68}{invoice.subtotal:>12,.2f}", font="Courier")
    if invoice.tax_rate > 0:
        tax_label = f"Tax ({invoice.tax_rate * 100:.2f}%):"
        writer.write(f"{tax_label:>68}{invoice.tax:>12,.2f}", font="Courier")
    total_label = f"Total due ({invoice.currency}):"
    writer.write(f"{total_label:>68}{invoice.total:>12,.2f}", font="Courier-Bold")

    canvas.showPage()
    canvas.save()


def main() -> None:
    """Write every sample invoice into this script's directory."""
    for invoice in SAMPLES:
        path = OUTPUT_DIR / invoice.filename
        build_invoice_pdf(invoice, path)
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
