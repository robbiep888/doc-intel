"""Document type definitions, loaded from JSON schema files.

Each supported document type is one file in app/schemas/ (invoice.json,
bank_statement.json, ...). The file holds a plain-English description and a
JSON Schema describing the fields to extract. Adding a new document type
means adding one file there — no code changes.
"""

import json
from dataclasses import dataclass
from pathlib import Path

SCHEMAS_DIR = Path(__file__).parent / "schemas"


class UnknownDocumentTypeError(Exception):
    """The requested document type has no schema file in app/schemas/."""


# frozen=True makes instances read-only after creation: a loaded definition
# is reference data, and nothing should be able to modify it mid-request.
@dataclass(frozen=True)
class DocumentType:
    """One supported document type, as defined by its schema file."""

    name: str
    description: str
    input_schema: dict


def list_document_types() -> list[str]:
    """Return the names of all supported document types, one per schema file."""
    names = []
    for schema_file in sorted(SCHEMAS_DIR.glob("*.json")):
        names.append(schema_file.stem)
    return names


def load_document_type(name: str) -> DocumentType:
    """Load one document type's definition from its JSON schema file."""
    valid_names = list_document_types()
    # Checking against the directory listing (instead of building a path from
    # user input) also blocks path tricks like name="../../etc/passwd".
    if name not in valid_names:
        raise UnknownDocumentTypeError(
            f"Unknown document type '{name}'. Valid types: {', '.join(valid_names)}."
        )

    schema_path = SCHEMAS_DIR / f"{name}.json"
    file_contents = json.loads(schema_path.read_text())
    return DocumentType(
        name=name,
        description=file_contents["description"],
        input_schema=file_contents["input_schema"],
    )
