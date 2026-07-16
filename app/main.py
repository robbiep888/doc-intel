"""FastAPI application: HTTP surface for the extraction pipeline."""

from dotenv import load_dotenv

# Load .env into os.environ before importing modules that read configuration.
# load_dotenv() never overrides variables already set in the real environment,
# so deployment platforms that inject env vars directly keep working.
load_dotenv()

import anthropic
from fastapi import FastAPI, HTTPException, UploadFile

from app import extraction, llm
from app.models import InvoiceData

app = FastAPI(
    title="doc-intel",
    description="Document intelligence pipeline: upload a PDF, get validated JSON.",
    version="0.1.0",
)


@app.get("/health")
def health() -> dict[str, str]:
    """Liveness probe."""
    return {"status": "ok"}


# A plain `def` (not `async def`) endpoint: FastAPI runs it in a worker
# thread pool, so the blocking pdfplumber parsing and the synchronous
# Anthropic client don't stall the event loop. Async would require an async
# PDF story we don't need yet.
@app.post("/extract")
def extract(file: UploadFile) -> InvoiceData:
    """Extract structured invoice data from an uploaded PDF.

    Returns the validated invoice JSON, or:
    - 400 if the file is empty or not a parseable PDF
    - 415 if the upload is not a PDF at all
    - 422 if the PDF has no text layer (scanned document; OCR comes later)
    - 502 if the LLM fails or returns data that never validates
    """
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

    try:
        return llm.extract_invoice(text)
    except llm.MissingAPIKeyError as exc:
        # Server misconfiguration, not a client mistake.
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except llm.ExtractionFailedError as exc:
        # 502: we are acting as a gateway to the LLM, and the upstream
        # response was unusable even after a retry.
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except anthropic.APIError as exc:
        raise HTTPException(status_code=502, detail=f"Upstream LLM request failed: {exc}") from exc
