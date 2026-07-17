"""Shared pytest fixtures."""

from pathlib import Path

import pytest

SAMPLE_DOCS = Path(__file__).parent.parent / "sample_docs"


@pytest.fixture(scope="session")
def acme_invoice_pdf() -> bytes:
    """Raw bytes of the committed synthetic Acme invoice (digital PDF)."""
    return (SAMPLE_DOCS / "invoice_acme.pdf").read_bytes()


@pytest.fixture(scope="session")
def scanned_statement_pdf() -> bytes:
    """Raw bytes of the committed scanned-style bank statement (image-only PDF)."""
    return (SAMPLE_DOCS / "bank_statement_coastal_scanned.pdf").read_bytes()
