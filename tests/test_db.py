"""Tests for the Postgres storage layer, against a throwaway test database."""

import pytest

from app import db

pytestmark = pytest.mark.usefixtures("test_database", "fresh_tables")


def test_insert_and_fetch_a_document() -> None:
    document_id = db.insert_document("invoice.pdf", "invoice", "some raw text")

    document = db.get_document(document_id)

    assert document["filename"] == "invoice.pdf"
    assert document["document_type"] == "invoice"
    assert document["raw_text"] == "some raw text"
    assert document["extractions"] == []


def test_unknown_document_returns_none() -> None:
    assert db.get_document(99999) is None


def test_extraction_attempts_attach_to_their_document() -> None:
    document_id = db.insert_document("statement.pdf", "bank_statement", "text")
    db.insert_extraction(document_id, "claude-opus-4-8", "failed", None, "validation failed")
    db.insert_extraction(document_id, "claude-opus-4-8", "succeeded", {"total": "10.00"}, None)

    document = db.get_document(document_id)

    assert len(document["extractions"]) == 2
    failed, succeeded = document["extractions"]
    assert failed["status"] == "failed"
    assert failed["error"] == "validation failed"
    assert failed["data"] is None
    assert succeeded["status"] == "succeeded"
    # JSONB round-trips as a real dict, not a string.
    assert succeeded["data"] == {"total": "10.00"}


def test_list_documents_newest_first_with_latest_status() -> None:
    first_id = db.insert_document("a.pdf", "invoice", "text a")
    second_id = db.insert_document("b.pdf", "invoice", "text b")
    db.insert_extraction(first_id, "claude-opus-4-8", "failed", None, "boom")
    db.insert_extraction(first_id, "claude-opus-4-8", "succeeded", {"x": 1}, None)

    documents = db.list_documents()

    assert [d["id"] for d in documents] == [second_id, first_id]
    by_id = {d["id"]: d for d in documents}
    # Latest attempt for the first document succeeded, so that's its status.
    assert by_id[first_id]["latest_status"] == "succeeded"
    # No attempts recorded for the second document yet.
    assert by_id[second_id]["latest_status"] is None


def test_list_documents_respects_the_limit() -> None:
    for number in range(5):
        db.insert_document(f"doc_{number}.pdf", "invoice", "text")

    documents = db.list_documents(limit=2)

    assert len(documents) == 2
