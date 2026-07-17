"""Tests for the HTTP layer: status codes, parameters, and response shapes.

The LLM call is monkeypatched out — these tests cover routing, upload
validation, and error mapping, not the model.
"""

import pytest
from fastapi.testclient import TestClient

from app import llm
from app.main import app
from app.models import DocumentType

client = TestClient(app)

FAKE_RESULT = {"invoice_number": "INV-1", "total": "20.00", "currency": "USD"}


def _upload(content: bytes, content_type: str = "application/pdf") -> dict:
    return {"file": ("test.pdf", content, content_type)}


def _fake_extract(text: str, doc_type: DocumentType) -> dict:
    return FAKE_RESULT


def test_extract_returns_extracted_json(
    acme_invoice_pdf: bytes, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(llm, "extract_document", _fake_extract)

    response = client.post("/extract", files=_upload(acme_invoice_pdf))

    assert response.status_code == 200
    assert response.json() == FAKE_RESULT


def test_document_type_parameter_selects_the_schema(
    acme_invoice_pdf: bytes, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen_types = []

    def _spy_extract(text: str, doc_type: DocumentType) -> dict:
        seen_types.append(doc_type.name)
        return FAKE_RESULT

    monkeypatch.setattr(llm, "extract_document", _spy_extract)

    response = client.post("/extract?document_type=bank_statement", files=_upload(acme_invoice_pdf))

    assert response.status_code == 200
    assert seen_types == ["bank_statement"]


def test_unknown_document_type_is_400_and_lists_valid_types() -> None:
    response = client.post("/extract?document_type=receipt", files=_upload(b"%PDF-fake"))

    assert response.status_code == 400
    detail = response.json()["detail"]
    assert "invoice" in detail
    assert "bank_statement" in detail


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
    def _boom(text: str, doc_type: DocumentType) -> dict:
        raise llm.ExtractionFailedError("validation failed twice")

    monkeypatch.setattr(llm, "extract_document", _boom)

    response = client.post("/extract", files=_upload(acme_invoice_pdf))
    assert response.status_code == 502


def test_health() -> None:
    assert client.get("/health").json() == {"status": "ok"}
