"""Generate synthetic sample PDFs (invoices, bank statements) for testing.

All data here is fictional. The generator is committed (not just its output)
so the test set is reproducible: a fixed random seed means every run
produces byte-for-byte identical document data.

Alongside the PDFs it writes ground_truth.json — the known correct answer
for every document, shaped exactly like the extraction schemas. The
milestone-4 evaluation script compares the pipeline's output against it.

"Scanned" documents are real image-only PDFs: we render a digital version
to pixels and wrap the picture back into a PDF, exactly what an office
scanner produces. They exercise the OCR path.

Usage:
    python sample_docs/generate_samples.py
"""

import json
import random
import tempfile
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path

from pdf2image import convert_from_path
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.units import inch
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen.canvas import Canvas

OUTPUT_DIR = Path(__file__).parent
GROUND_TRUTH_PATH = OUTPUT_DIR / "ground_truth.json"

# Resolution for the fake "scan". 200 dpi is typical office-scanner quality:
# clearly readable, but noticeably softer than digital text.
SCAN_DPI = 200

# Fixed seed: the "random" data is the same on every run, so the committed
# PDFs, the ground truth, and any accuracy numbers are all reproducible.
RANDOM_SEED = 42


def money(amount: float) -> str:
    """Format a number the way the extraction schemas demand: '1234.50'."""
    return f"{amount:.2f}"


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
            amount += round(quantity * unit_price, 2)
        return round(amount, 2)

    @property
    def tax(self) -> float:
        """Tax owed on the subtotal, rounded to cents."""
        return round(self.subtotal * self.tax_rate, 2)

    @property
    def total(self) -> float:
        """Final amount due (subtotal + tax)."""
        return round(self.subtotal + self.tax, 2)

    def ground_truth(self) -> dict:
        """The correct extraction result for this invoice, in schema shape."""
        line_items = []
        for description, quantity, unit_price in self.items:
            line_items.append(
                {
                    "description": description,
                    "quantity": quantity,
                    "unit_price": money(unit_price),
                    "total": money(round(quantity * unit_price, 2)),
                }
            )
        tax_value = None
        if self.tax_rate > 0:
            tax_value = money(self.tax)
        return {
            "invoice_number": self.number,
            "invoice_date": self.invoice_date,
            "due_date": self.due_date,
            "vendor_name": self.vendor_name,
            "vendor_address": self.vendor_address,
            "customer_name": self.customer_name,
            "customer_address": self.customer_address,
            "line_items": line_items,
            "subtotal": money(self.subtotal),
            "tax": tax_value,
            "total": money(self.total),
            "currency": self.currency,
        }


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

    def ground_truth(self) -> dict:
        """The correct extraction result for this statement, in schema shape."""
        transactions = []
        for transaction_date, description, amount in self.transactions:
            transactions.append(
                {
                    "date": transaction_date,
                    "description": description,
                    "amount": money(amount),
                }
            )
        digits_only = "".join(char for char in self.account_number if char.isdigit())
        return {
            "account_holder": self.account_holder,
            "account_number_last4": digits_only[-4:],
            "statement_period_start": self.period_start,
            "statement_period_end": self.period_end,
            "opening_balance": money(self.opening_balance),
            "closing_balance": money(self.closing_balance),
            "transactions": transactions,
        }


# ---------------------------------------------------------------------------
# Hand-written samples (kept stable: tests reference their contents)
# ---------------------------------------------------------------------------

HANDWRITTEN_INVOICES = [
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

HANDWRITTEN_STATEMENTS = [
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

# Rendered to pixels and re-wrapped as an image-only PDF (no text layer).
HANDWRITTEN_SCANNED_STATEMENT = BankStatement(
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

# ---------------------------------------------------------------------------
# Generated samples: ingredients the seeded generator combines
# ---------------------------------------------------------------------------

VENDORS = [
    ("Pinewood Office Supply", "77 Timber Road, Eugene, OR 97401"),
    ("Cascade IT Services", "12 Summit Way, Boise, ID 83702"),
    ("Bluefin Analytics LLC", "301 Bayview Drive, San Diego, CA 92101"),
    ("Redbrick Maintenance Co", "5 Foundry Street, Pittsburgh, PA 15201"),
    ("Sunrise Catering Group", "88 Meadow Lane, Madison, WI 53703"),
    ("Ironclad Security Inc.", "450 Fortress Blvd, Reno, NV 89501"),
]

CUSTOMERS = [
    ("Willow & Sons Ltd.", "23 Orchard Row, Burlington, VT 05401"),
    ("Quartz Media Partners", "910 Granite Ave, Tucson, AZ 85701"),
    ("Harborline Logistics", "6 Dockside Court, Mobile, AL 36601"),
    ("Fernbrook Dental", "14 Clearwater Path, Duluth, MN 55801"),
    ("Copperleaf Brewing Co", "72 Kettle Street, Asheville, NC 28801"),
]

ITEM_DESCRIPTIONS = [
    "Standing desk, oak finish",
    "Monthly network monitoring",
    "Data pipeline audit",
    "HVAC filter replacement",
    "Lunch catering (25 people)",
    "Night patrol service",
    "Ergonomic chair",
    "Firewall license renewal",
    "Quarterly report design",
    "Window cleaning, 3 floors",
]

BANKS = [
    "Summit Ridge Bank",
    "Old Mill Savings",
    "Lakeland National Bank",
    "Prairie State Credit Union",
]

ACCOUNT_HOLDERS = [
    "Priya Raman",
    "Jordan Ellis",
    "Sofia Camacho",
    "Theo Lindgren",
    "Amara Osei",
]

TRANSACTIONS_IN = [
    "Direct deposit - payroll",
    "Customer refund",
    "Transfer from savings",
]

TRANSACTIONS_OUT = [
    "Utility payment - City Power",
    "Card purchase - Fresh Market",
    "Insurance premium",
    "Subscription - CloudDocs",
    "ATM withdrawal",
    "Loan payment",
]


def make_generated_invoice(rng: random.Random, sequence_number: int, filename: str) -> Invoice:
    """Build one deterministic pseudo-random invoice."""
    vendor_name, vendor_address = rng.choice(VENDORS)
    customer_name, customer_address = rng.choice(CUSTOMERS)

    items = []
    for _ in range(rng.randint(2, 4)):
        description = rng.choice(ITEM_DESCRIPTIONS)
        quantity = rng.choice([1, 1, 2, 3, 2.5])
        unit_price = round(rng.uniform(20, 900), 2)
        items.append((description, quantity, unit_price))

    issued = date(2026, rng.randint(1, 6), rng.randint(1, 28))
    due = issued + timedelta(days=30)

    return Invoice(
        filename=filename,
        number=f"INV-2026-{1000 + sequence_number}",
        invoice_date=issued.isoformat(),
        due_date=due.isoformat(),
        vendor_name=vendor_name,
        vendor_address=vendor_address,
        customer_name=customer_name,
        customer_address=customer_address,
        items=items,
        tax_rate=rng.choice([0.0, 0.06, 0.0875]),
    )


def make_generated_statement(rng: random.Random, filename: str) -> BankStatement:
    """Build one deterministic pseudo-random bank statement."""
    month = rng.randint(1, 6)
    period_start = date(2026, month, 1)
    period_end = date(2026, month, 28)

    transactions = []
    day = 1
    for _ in range(rng.randint(3, 6)):
        day += rng.randint(1, 5)
        transaction_date = date(2026, month, min(day, 28)).isoformat()
        if rng.random() < 0.35:
            description = rng.choice(TRANSACTIONS_IN)
            amount = round(rng.uniform(100, 3000), 2)
        else:
            description = rng.choice(TRANSACTIONS_OUT)
            amount = -round(rng.uniform(10, 800), 2)
        transactions.append((transaction_date, description, amount))

    account_number = "-".join(str(rng.randint(1000, 9999)) for _ in range(4))

    return BankStatement(
        filename=filename,
        bank_name=rng.choice(BANKS),
        account_holder=rng.choice(ACCOUNT_HOLDERS),
        account_number=account_number,
        period_start=period_start.isoformat(),
        period_end=period_end.isoformat(),
        opening_balance=round(rng.uniform(200, 6000), 2),
        transactions=transactions,
    )


# ---------------------------------------------------------------------------
# PDF rendering
# ---------------------------------------------------------------------------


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
        amount = round(quantity * unit_price, 2)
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
    for transaction_date, description, amount in statement.transactions:
        row = f"{transaction_date:<14}{description:<48}{amount:>12,.2f}"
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


# ---------------------------------------------------------------------------
# Main: build the whole sample set + ground truth
# ---------------------------------------------------------------------------

# How many extra documents the seeded generator adds to the handwritten ones.
GENERATED_DIGITAL_INVOICES = 8
GENERATED_SCANNED_INVOICES = 3
GENERATED_DIGITAL_STATEMENTS = 5
GENERATED_SCANNED_STATEMENTS = 2


def main() -> None:
    """Write every sample document and ground_truth.json into this directory."""
    rng = random.Random(RANDOM_SEED)

    digital_invoices = list(HANDWRITTEN_INVOICES)
    for number in range(GENERATED_DIGITAL_INVOICES):
        filename = f"invoice_gen_{number + 1:02d}.pdf"
        digital_invoices.append(make_generated_invoice(rng, number + 1, filename))

    scanned_invoices = []
    for number in range(GENERATED_SCANNED_INVOICES):
        filename = f"invoice_gen_scanned_{number + 1:02d}.pdf"
        sequence = 100 + number + 1
        scanned_invoices.append(make_generated_invoice(rng, sequence, filename))

    digital_statements = list(HANDWRITTEN_STATEMENTS)
    for number in range(GENERATED_DIGITAL_STATEMENTS):
        filename = f"bank_statement_gen_{number + 1:02d}.pdf"
        digital_statements.append(make_generated_statement(rng, filename))

    scanned_statements = [HANDWRITTEN_SCANNED_STATEMENT]
    for number in range(GENERATED_SCANNED_STATEMENTS):
        filename = f"bank_statement_gen_scanned_{number + 1:02d}.pdf"
        scanned_statements.append(make_generated_statement(rng, filename))

    ground_truth: dict[str, dict] = {}

    for invoice in digital_invoices:
        build_invoice_pdf(invoice, OUTPUT_DIR / invoice.filename)
        ground_truth[invoice.filename] = {
            "document_type": "invoice",
            "data": invoice.ground_truth(),
        }
        print(f"Wrote {invoice.filename}")

    for statement in digital_statements:
        build_bank_statement_pdf(statement, OUTPUT_DIR / statement.filename)
        ground_truth[statement.filename] = {
            "document_type": "bank_statement",
            "data": statement.ground_truth(),
        }
        print(f"Wrote {statement.filename}")

    # Scanned documents: build the digital version in a throwaway directory
    # (only the scanned result is committed), then photograph it.
    with tempfile.TemporaryDirectory() as temp_dir:
        for invoice in scanned_invoices:
            digital_path = Path(temp_dir) / "digital.pdf"
            build_invoice_pdf(invoice, digital_path)
            make_scanned_copy(digital_path, OUTPUT_DIR / invoice.filename)
            ground_truth[invoice.filename] = {
                "document_type": "invoice",
                "data": invoice.ground_truth(),
            }
            print(f"Wrote {invoice.filename} (image-only, no text layer)")

        for statement in scanned_statements:
            digital_path = Path(temp_dir) / "digital.pdf"
            build_bank_statement_pdf(statement, digital_path)
            make_scanned_copy(digital_path, OUTPUT_DIR / statement.filename)
            ground_truth[statement.filename] = {
                "document_type": "bank_statement",
                "data": statement.ground_truth(),
            }
            print(f"Wrote {statement.filename} (image-only, no text layer)")

    GROUND_TRUTH_PATH.write_text(json.dumps(ground_truth, indent=2) + "\n")
    print(f"Wrote {GROUND_TRUTH_PATH.name} ({len(ground_truth)} documents)")


if __name__ == "__main__":
    main()
