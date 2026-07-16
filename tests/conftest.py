"""Shared pytest fixtures."""

from pathlib import Path

import pytest

SAMPLE_DOCS = Path(__file__).parent.parent / "sample_docs"


@pytest.fixture(scope="session")
def acme_invoice_pdf() -> bytes:
    """Raw bytes of the committed synthetic Acme invoice."""
    return (SAMPLE_DOCS / "invoice_acme.pdf").read_bytes()
