"""FastAPI application: HTTP surface for the extraction pipeline."""

from dotenv import load_dotenv

# Load .env into os.environ before importing modules that read configuration.
# load_dotenv() never overrides variables already set in the real environment,
# so deployment platforms that inject env vars directly keep working.
load_dotenv()

from pathlib import Path

import anthropic
import jsonschema
from fastapi import FastAPI, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse

from app import db, extraction, llm
from app.models import UnknownDocumentTypeError, list_document_types, load_document_type

STATIC_DIR = Path(__file__).parent / "static"

app = FastAPI(
    title="doc-intel",
    description="Document intelligence pipeline: upload a PDF, get validated JSON.",
    version="0.3.0",
)


# Registered handlers convert these exceptions to a 500 wherever they occur,
# so every endpoint that touches the database doesn't need its own try/except.
@app.exception_handler(db.DatabaseNotConfiguredError)
@app.exception_handler(db.DatabaseUnavailableError)
def database_error_to_500(request: Request, exc: Exception) -> JSONResponse:
    """Turn database configuration/availability errors into a clear 500."""
    return JSONResponse(status_code=500, content={"detail": str(exc)})


@app.get("/health")
def health() -> dict[str, str]:
    """Liveness probe."""
    return {"status": "ok"}


@app.get("/")
def review_ui() -> FileResponse:
    """Serve the single-page review UI."""
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/document-types")
def document_types() -> list[str]:
    """List the document types this service can extract."""
    return list_document_types()


# A plain `def` (not `async def`) endpoint: FastAPI runs it in a worker
# thread pool, so the blocking PDF/OCR work and the synchronous Anthropic
# client don't stall the event loop.
@app.post("/extract")
def extract(file: UploadFile, document_type: str = "invoice") -> dict:
    """Extract structured data from an uploaded PDF, and record the result.

    `document_type` selects which schema to extract against. Returns the
    stored ids plus the validated data:
        {"document_id": ..., "extraction_id": ..., "document_type": ..., "data": {...}}
    Errors:
    - 400 if the file is empty/not parseable, or document_type is unknown
    - 415 if the upload is not a PDF at all
    - 422 if no text could be read from the PDF, even with OCR
    - 500 if the server is misconfigured (API key, OCR tooling, database)
    - 502 if the LLM fails or returns data that never validates
    """
    try:
        doc_type = load_document_type(document_type)
    except UnknownDocumentTypeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if file.content_type != "application/pdf":
        raise HTTPException(
            status_code=415,
            detail=f"Expected a PDF upload, got content type '{file.content_type}'.",
        )

    pdf_bytes = file.file.read()
    if not pdf_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    try:
        text = extraction.extract_text(pdf_bytes)
    except extraction.InvalidPDFError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except extraction.NoTextLayerError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except extraction.OCRNotAvailableError as exc:
        # Server misconfiguration: the OCR system packages are missing.
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    # The document is recorded before the LLM runs, so even a failed
    # extraction attempt has a document row to hang its audit trail on.
    document_id = db.insert_document(file.filename or "upload.pdf", doc_type.name, text)
    model = llm.current_model_name()

    try:
        data = llm.extract_document(text, doc_type)
    except llm.MissingAPIKeyError as exc:
        # Server misconfiguration, not a client mistake. No extraction row:
        # the model was never actually asked.
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except llm.ExtractionFailedError as exc:
        db.insert_extraction(document_id, model, "failed", None, str(exc))
        # 502: we are acting as a gateway to the LLM, and the upstream
        # response was unusable even after a retry.
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except anthropic.APIError as exc:
        db.insert_extraction(document_id, model, "failed", None, str(exc))
        raise HTTPException(status_code=502, detail=f"Upstream LLM request failed: {exc}") from exc

    extraction_id = db.insert_extraction(document_id, model, "succeeded", data, None)
    return {
        "document_id": document_id,
        "extraction_id": extraction_id,
        "document_type": doc_type.name,
        "data": data,
    }


@app.get("/documents")
def list_documents(limit: int = 50) -> list[dict]:
    """List recent documents, newest first, with their latest extraction status."""
    return db.list_documents(limit=limit)


@app.get("/documents/{document_id}")
def get_document(document_id: int) -> dict:
    """Fetch one document with its raw text and every extraction attempt."""
    document = db.get_document(document_id)
    if document is None:
        raise HTTPException(status_code=404, detail=f"No document with id {document_id}.")
    return document


@app.put("/extractions/{extraction_id}/correction")
def save_correction(extraction_id: int, corrected_data: dict) -> dict:
    """Store a human reviewer's corrected version of an extraction result.

    The correction must pass the same schema validation as the model's own
    output — a reviewer's typo is no better than the model's.
    """
    extraction_row = db.get_extraction(extraction_id)
    if extraction_row is None:
        raise HTTPException(status_code=404, detail=f"No extraction with id {extraction_id}.")

    doc_type = load_document_type(extraction_row["document_type"])
    try:
        llm.validate_data(corrected_data, doc_type)
    except jsonschema.ValidationError as error:
        raise HTTPException(
            status_code=422,
            detail=f"Correction failed schema validation. {llm.describe_validation_error(error)}",
        ) from error

    db.set_correction(extraction_id, corrected_data)
    return {"extraction_id": extraction_id, "corrected_data": corrected_data}
