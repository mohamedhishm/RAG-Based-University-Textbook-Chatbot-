"""PDF text extraction with page-level metadata.

The module uses PyMuPDF (``fitz``) to read the text layer of each page. It
reports clear errors for empty, corrupted, password-protected, and scanned
(image-only) PDFs instead of returning an empty document silently.
"""

from __future__ import annotations

from dataclasses import dataclass, field

try:  # PyMuPDF >= 1.24 exposes the "pymupdf" name, older builds use "fitz".
    import pymupdf as fitz
except ImportError:  # pragma: no cover - depends on the installed PyMuPDF
    import fitz  # type: ignore[no-redef]

# A page with fewer characters than this is treated as having no usable text.
MIN_TEXT_CHARS_PER_PAGE = 25
# The whole document needs at least this many characters to be indexable.
MIN_TOTAL_TEXT_CHARS = 100


class PDFProcessingError(Exception):
    """Raised when a PDF cannot be processed."""


class ScannedPDFError(PDFProcessingError):
    """Raised when the PDF has no usable text layer and needs OCR."""


@dataclass(frozen=True)
class PDFPage:
    """Text of one PDF page. ``number`` is 1-based, as shown in a PDF reader."""

    number: int
    text: str


@dataclass(frozen=True)
class ExtractedDocument:
    """Result of a successful PDF text extraction."""

    filename: str
    page_count: int
    pages: list[PDFPage] = field(default_factory=list)
    extracted_characters: int = 0
    pages_without_text: list[int] = field(default_factory=list)

    @property
    def usable_pages(self) -> int:
        """Number of pages that contain usable text."""
        return sum(1 for page in self.pages if page.text)

    @property
    def requires_ocr(self) -> bool:
        """True when at least one page looks like an image without text."""
        return bool(self.pages_without_text)


def _clean_page_text(text: str) -> str:
    """Normalise whitespace in text extracted from one page."""
    text = text.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")
    lines = [line.strip() for line in text.split("\n")]
    cleaned = "\n".join(lines)
    while "\n\n\n" in cleaned:
        cleaned = cleaned.replace("\n\n\n", "\n\n")
    return cleaned.strip()


def extract_pdf(file_bytes: bytes, filename: str = "document.pdf") -> ExtractedDocument:
    """Extract the text of every page from a PDF file.

    Args:
        file_bytes: Raw bytes of the uploaded PDF file.
        filename: Original file name, stored as source metadata.

    Returns:
        An :class:`ExtractedDocument` with one :class:`PDFPage` per page.

    Raises:
        ScannedPDFError: The PDF has no usable text layer and needs OCR.
        PDFProcessingError: The file is empty, unsupported, corrupted, or
            password-protected.
    """
    if not file_bytes or not file_bytes.strip():
        raise PDFProcessingError("The uploaded file is empty. Please upload a PDF chapter.")
    if not filename.lower().endswith(".pdf"):
        raise PDFProcessingError(
            f"Unsupported file type: '{filename}'. Only PDF (.pdf) files are supported."
        )

    try:
        document = fitz.open(stream=file_bytes, filetype="pdf")
    except Exception as exc:
        raise PDFProcessingError(
            f"'{filename}' could not be opened as a PDF. The file may be corrupted "
            "or may not be a real PDF file."
        ) from exc

    try:
        if document.needs_pass:
            raise PDFProcessingError(
                f"'{filename}' is password-protected. Remove the password and upload it again."
            )
        page_count = document.page_count
        if page_count == 0:
            raise PDFProcessingError(f"'{filename}' has no pages.")

        pages: list[PDFPage] = []
        for index in range(page_count):
            try:
                raw_text = document.load_page(index).get_text("text")
            except Exception:
                # A single damaged page must not stop the whole extraction.
                raw_text = ""
            pages.append(PDFPage(number=index + 1, text=_clean_page_text(raw_text or "")))
    finally:
        document.close()

    total_chars = sum(len(page.text) for page in pages)
    pages_without_text = [
        page.number for page in pages if len(page.text) < MIN_TEXT_CHARS_PER_PAGE
    ]

    if len(pages_without_text) == page_count or total_chars < MIN_TOTAL_TEXT_CHARS:
        raise ScannedPDFError(
            f"'{filename}' appears to be a scanned or image-only PDF: no selectable text "
            f"was found on its {page_count} page(s). OCR is required before this chapter "
            "can be indexed. Please upload a PDF that contains a text layer."
        )
    if len(pages_without_text) > page_count / 2:
        raise ScannedPDFError(
            f"Most pages of '{filename}' ({len(pages_without_text)} of {page_count}) contain "
            "no selectable text. The file is probably a scanned PDF and needs OCR before it "
            "can be used as a textbook chapter."
        )

    return ExtractedDocument(
        filename=filename,
        page_count=page_count,
        pages=pages,
        extracted_characters=total_chars,
        pages_without_text=pages_without_text,
    )
