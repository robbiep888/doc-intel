"""PDF -> text extraction, with automatic OCR fallback for scanned pages.

Digital PDFs carry an embedded text layer that pdfplumber reads directly
(fast, exact). Scanned PDFs are just pictures of pages, so for any page with
no text layer we render it to an image (poppler) and read the pixels with
OCR (tesseract). The decision is made per page, so mixed documents work,
and callers never need to know which path ran.
"""

import io

import pdfplumber
import pytesseract
from pdf2image import convert_from_bytes
from pdf2image.exceptions import PDFInfoNotInstalledError
from pdfplumber.utils.exceptions import PdfminerException

# 300 dots-per-inch is the standard sweet spot for OCR: sharp enough for
# accurate character recognition, small enough to render quickly.
OCR_DPI = 300


class InvalidPDFError(Exception):
    """The uploaded bytes are not a parseable PDF."""


class NoTextLayerError(Exception):
    """No text could be read from the PDF, even after trying OCR."""


class OCRNotAvailableError(Exception):
    """OCR was needed, but the tesseract/poppler system packages are missing."""


def extract_text(pdf_bytes: bytes) -> str:
    """Pull the text out of a PDF, using OCR for pages that need it."""
    try:
        # pdfplumber wants a file-like object; BytesIO wraps the in-memory
        # upload so we never touch the filesystem.
        with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
            page_texts = []
            for page_number, page in enumerate(pdf.pages, start=1):
                page_text = page.extract_text()
                # extract_text() returns None or "" when the page has no text
                # layer (a scanned image) — that's the signal to try OCR.
                if not page_text or not page_text.strip():
                    page_text = _ocr_page(pdf_bytes, page_number)
                if page_text.strip():
                    page_texts.append(page_text)
    # pdfplumber wraps every pdfminer parsing failure in PdfminerException,
    # so one except clause covers corrupt files, non-PDFs, bad xrefs, etc.
    except PdfminerException as exc:
        raise InvalidPDFError("File could not be parsed as a PDF.") from exc

    text = "\n\n".join(page_texts)
    if not text.strip():
        raise NoTextLayerError(
            "No text could be read from this PDF, even with OCR. "
            "The pages may be blank or too low-quality to recognize."
        )
    return text


def _ocr_page(pdf_bytes: bytes, page_number: int) -> str:
    """Read one page's text out of its pixels using OCR."""
    try:
        # Render just this page to an image; poppler does the rasterizing.
        images = convert_from_bytes(
            pdf_bytes, dpi=OCR_DPI, first_page=page_number, last_page=page_number
        )
    except PDFInfoNotInstalledError as exc:
        raise OCRNotAvailableError(
            "OCR is unavailable: poppler is not installed (brew install poppler)."
        ) from exc

    page_image = images[0]
    try:
        return pytesseract.image_to_string(page_image)
    except pytesseract.TesseractNotFoundError as exc:
        raise OCRNotAvailableError(
            "OCR is unavailable: tesseract is not installed (brew install tesseract)."
        ) from exc
