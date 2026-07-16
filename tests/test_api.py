"""Tests for the HTTP layer: status codes and response shapes.

The LLM call is monkeypatched out — these tests cover routing, upload
validation, and error mapping, not the model.
"""

import pytest
from fastapi.testclient import TestClient

from app import llm
from app.main import app
from app.models import InvoiceData

client = TestClient(app)

FAKE_RESULT = InvoiceData(
    invoice_number="INV-1",
    invoice_date="2026-01-15",
    vendor_name="Vendor Co",
    customer_name="Customer Co",
    line_items=[],
    subtotal="0.00",
    total="0.00",
    currency="USD",
)


def _upload(content: bytes, content_type: str = "application/pdf") -> dict:
    return {"file": ("test.pdf", content, content_type)}


def test_extract_returns_invoice_json(
    acme_invoice_pdf: bytes, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(llm, "extract_invoice", lambda text: FAKE_RESULT)

    response = client.post("/extract", files=_upload(acme_invoice_pdf))

    assert response.status_code == 200
    body = response.json()
    assert body["invoice_number"] == "INV-1"
    assert body["currency"] == "USD"


def test_rejects_non_pdf_content_type() -> None:
    response = client.post("/extract", files=_upload(b"hello", content_type="text/plain"))
    assert response.status_code == 415


def test_rejects_empty_upload() -> None:
    response = client.post("/extract", files=_upload(b""))
    assert response.status_code == 400


def test_rejects_unparseable_pdf() -> None:
    response = client.post("/extract", files=_upload(b"not a real pdf"))
    assert response.status_code == 400


def test_llm_failure_maps_to_502(acme_invoice_pdf: bytes, monkeypatch: pytest.MonkeyPatch) -> None:
    def _boom(text: str) -> InvoiceData:
        raise llm.ExtractionFailedError("validation failed twice")

    monkeypatch.setattr(llm, "extract_invoice", _boom)

    response = client.post("/extract", files=_upload(acme_invoice_pdf))
    assert response.status_code == 502


def test_health() -> None:
    assert client.get("/health").json() == {"status": "ok"}
