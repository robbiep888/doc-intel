"""Tests for the document-type schema loading layer."""

import json
from pathlib import Path

import pytest

from app import models


def test_lists_the_committed_document_types() -> None:
    names = models.list_document_types()
    assert "invoice" in names
    assert "bank_statement" in names


def test_loads_a_document_type_definition() -> None:
    doc_type = models.load_document_type("invoice")

    assert doc_type.name == "invoice"
    assert doc_type.description  # plain-English description doubles as prompt text
    assert doc_type.input_schema["type"] == "object"
    assert "invoice_number" in doc_type.input_schema["properties"]


def test_unknown_type_raises_with_the_valid_options() -> None:
    with pytest.raises(models.UnknownDocumentTypeError) as exc_info:
        models.load_document_type("receipt")

    # The error message is what the API's 400 response shows, so it must
    # tell the caller what IS valid.
    assert "invoice" in str(exc_info.value)
    assert "bank_statement" in str(exc_info.value)


def test_adding_one_schema_file_adds_a_document_type(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The core pluggability promise: one new file, zero code changes."""
    new_schema = {
        "description": "A pet adoption form.",
        "input_schema": {
            "type": "object",
            "properties": {"pet_name": {"type": "string", "description": "The pet's name."}},
            "required": ["pet_name"],
        },
    }
    (tmp_path / "pet_adoption.json").write_text(json.dumps(new_schema))
    monkeypatch.setattr(models, "SCHEMAS_DIR", tmp_path)

    assert models.list_document_types() == ["pet_adoption"]
    doc_type = models.load_document_type("pet_adoption")
    assert doc_type.description == "A pet adoption form."
