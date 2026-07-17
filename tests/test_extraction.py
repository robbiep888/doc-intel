"""Tests for the PDF text-extraction layer (digital path and OCR fallback)."""

import pytest

from app import extraction


def test_extracts_text_from_digital_pdf(acme_invoice_pdf: bytes) -> None:
    text = extraction.extract_text(acme_invoice_pdf)
    assert "INVOICE" in text
    assert "INV-2026-0042" in text
    assert "Acme Web Services LLC" in text


def test_falls_back_to_ocr_for_scanned_pdf(scanned_statement_pdf: bytes) -> None:
    """The scanned sample has no text layer, so this text can only come from OCR."""
    text = extraction.extract_text(scanned_statement_pdf)
    assert "Marcus Bell" in text
    assert "Coastal Federal Credit Union" in text


def test_rejects_non_pdf_bytes() -> None:
    with pytest.raises(extraction.InvalidPDFError):
        extraction.extract_text(b"this is definitely not a pdf")
