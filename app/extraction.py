"""PDF -> text extraction.

Milestone 1 handles digital PDFs only (those with an embedded text layer).
Scanned PDFs need OCR, which arrives in milestone 2 as a fallback path.
"""

import io

import pdfplumber
from pdfplumber.utils.exceptions import PdfminerException


class InvalidPDFError(Exception):
    """The uploaded bytes are not a parseable PDF."""


class NoTextLayerError(Exception):
    """The PDF parsed fine but contains no extractable text (likely scanned)."""


def extract_text(pdf_bytes: bytes) -> str:
    """Extract the text layer from a digital PDF.

    Args:
        pdf_bytes: Raw bytes of the uploaded PDF file.

    Returns:
        The concatenated text of all pages, separated by blank lines.

    Raises:
        InvalidPDFError: If the bytes cannot be parsed as a PDF.
        NoTextLayerError: If the PDF has no text layer (e.g. a scanned image).
    """
    try:
        # pdfplumber wants a file-like object; BytesIO wraps the in-memory
        # upload so we never touch the filesystem.
        with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
            # extract_text() returns None for pages with no text layer, so
            # filter those out before joining.
            pages = [page.extract_text() for page in pdf.pages]
    # pdfplumber wraps every pdfminer parsing failure in PdfminerException,
    # so one except clause covers corrupt files, non-PDFs, bad xrefs, etc.
    except PdfminerException as exc:
        raise InvalidPDFError("File could not be parsed as a PDF.") from exc

    text = "\n\n".join(p for p in pages if p)
    if not text.strip():
        raise NoTextLayerError(
            "PDF contains no extractable text. It may be a scanned document; "
            "OCR support is planned for a future release."
        )
    return text
