"""Generate synthetic sample PDFs (invoices, bank statements) for testing.

All data here is fictional. The generator is committed (not just its output)
so the test set is reproducible and new layouts can be added for the
milestone-4 evaluation without hand-crafting PDFs.

The "scanned" bank statement is a real image-only PDF: we render a digital
statement to pixels and wrap the picture back into a PDF, exactly what a
office scanner produces. It exercises the OCR path with no text layer to
fall back on.

Usage:
    python sample_docs/generate_samples.py
"""

import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from pdf2image import convert_from_path
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.units import inch
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen.canvas import Canvas

OUTPUT_DIR = Path(__file__).parent

# Resolution for the fake "scan". 200 dpi is typical office-scanner quality:
# clearly readable, but noticeably softer than digital text.
SCAN_DPI = 200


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


@dataclass
class BankStatement:
    """Plain data describing one synthetic bank statement.

    The account number is a full (fake) number on purpose: the extraction
    schema demands only the last 4 digits, so these samples test that the
    model actually redacts instead of copying everything it sees.
    """

    filename: str
    bank_name: str
    account_holder: str
    account_number: str
    period_start: str
    period_end: str
    opening_balance: float
    # (date, description, amount) — negative = money leaving the account
    transactions: list[tuple[str, str, float]] = field(default_factory=list)

    @property
    def closing_balance(self) -> float:
        """Opening balance plus every transaction, rounded to cents."""
        balance = self.opening_balance
        for _date, _description, amount in self.transactions:
            balance += amount
        return round(balance, 2)


INVOICES = [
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

BANK_STATEMENTS = [
    BankStatement(
        filename="bank_statement_harbor.pdf",
        bank_name="Harbor Trust Bank",
        account_holder="Dana Whitfield",
        account_number="4471-9902-3317-8842",
        period_start="2026-06-01",
        period_end="2026-06-30",
        opening_balance=2450.00,
        transactions=[
            ("2026-06-02", "Direct deposit - Lakeshore Design Co payroll", 3120.55),
            ("2026-06-05", "Rent payment - Maple Street Properties", -1650.00),
            ("2026-06-09", "Grocery Mart #204", -87.43),
            ("2026-06-16", "Transfer to savings", -500.00),
            ("2026-06-24", "Refund - Northgate Electronics", 129.99),
        ],
    ),
]

# This one is rendered to pixels and re-wrapped as an image-only PDF, so it
# has no text layer and must go through OCR.
SCANNED_STATEMENT = BankStatement(
    filename="bank_statement_coastal_scanned.pdf",
    bank_name="Coastal Federal Credit Union",
    account_holder="Marcus Bell",
    account_number="6110-4483-7729-1055",
    period_start="2026-05-01",
    period_end="2026-05-31",
    opening_balance=812.20,
    transactions=[
        ("2026-05-03", "Direct deposit - Bayside Marina LLC", 2204.75),
        ("2026-05-07", "Auto loan payment - Coastal Federal", -389.10),
        ("2026-05-15", "Pier 9 Seafood Market", -64.50),
        ("2026-05-28", "ATM withdrawal - Branch 12", -200.00),
    ],
)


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


def _new_page_writer(canvas: Canvas) -> LineWriter:
    """Start a LineWriter at the top-left margin of a LETTER page."""
    page_height = LETTER[1]
    margin = 1 * inch
    return LineWriter(canvas, x=margin, y=page_height - margin)


def build_invoice_pdf(invoice: Invoice, path: Path) -> None:
    """Render one invoice to a single-page PDF at the given path."""
    canvas = Canvas(str(path), pagesize=LETTER)
    writer = _new_page_writer(canvas)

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


def build_bank_statement_pdf(statement: BankStatement, path: Path) -> None:
    """Render one bank statement to a single-page PDF at the given path."""
    canvas = Canvas(str(path), pagesize=LETTER)
    writer = _new_page_writer(canvas)

    writer.write(statement.bank_name, size=16, dy=22, font="Helvetica-Bold")
    writer.write("ACCOUNT STATEMENT", size=12, dy=24, font="Helvetica-Bold")

    writer.write(f"Account holder: {statement.account_holder}")
    writer.write(f"Account number: {statement.account_number}")
    writer.write(f"Statement period: {statement.period_start} to {statement.period_end}", dy=24)

    writer.write(f"Opening balance: {statement.opening_balance:,.2f}", dy=20)

    header = f"{'Date':<14}{'Description':<48}{'Amount':>12}"
    writer.write(header, font="Courier-Bold")
    for date, description, amount in statement.transactions:
        row = f"{date:<14}{description:<48}{amount:>12,.2f}"
        writer.write(row, font="Courier")
    writer.skip(10)

    writer.write(f"Closing balance: {statement.closing_balance:,.2f}", font="Helvetica-Bold")

    canvas.showPage()
    canvas.save()


def make_scanned_copy(source_pdf: Path, output_pdf: Path) -> None:
    """Re-save a PDF as page pictures only, imitating an office scanner."""
    page_images = convert_from_path(source_pdf, dpi=SCAN_DPI)
    canvas = Canvas(str(output_pdf), pagesize=LETTER)
    for page_image in page_images:
        # Draw the rendered page picture to fill the whole page. The output
        # PDF contains only this image — no text layer at all.
        canvas.drawImage(ImageReader(page_image), 0, 0, width=LETTER[0], height=LETTER[1])
        canvas.showPage()
    canvas.save()


def main() -> None:
    """Write every sample document into this script's directory."""
    for invoice in INVOICES:
        path = OUTPUT_DIR / invoice.filename
        build_invoice_pdf(invoice, path)
        print(f"Wrote {path}")

    for statement in BANK_STATEMENTS:
        path = OUTPUT_DIR / statement.filename
        build_bank_statement_pdf(statement, path)
        print(f"Wrote {path}")

    # The scanned sample: build the digital version in a throwaway directory
    # (we only commit the scanned result), then photograph it.
    with tempfile.TemporaryDirectory() as temp_dir:
        digital_path = Path(temp_dir) / "digital.pdf"
        build_bank_statement_pdf(SCANNED_STATEMENT, digital_path)
        scanned_path = OUTPUT_DIR / SCANNED_STATEMENT.filename
        make_scanned_copy(digital_path, scanned_path)
        print(f"Wrote {scanned_path} (image-only, no text layer)")


if __name__ == "__main__":
    main()
