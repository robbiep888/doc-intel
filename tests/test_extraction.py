"""Tests for the PDF text-extraction layer."""

import pytest

from app import extraction


def test_extracts_text_from_digital_pdf(acme_invoice_pdf: bytes) -> None:
    text = extraction.extract_text(acme_invoice_pdf)
    assert "INVOICE" in text
    assert "INV-2026-0042" in text
    assert "Acme Web Services LLC" in text


def test_rejects_non_pdf_bytes() -> None:
    with pytest.raises(extraction.InvalidPDFError):
        extraction.extract_text(b"this is definitely not a pdf")
