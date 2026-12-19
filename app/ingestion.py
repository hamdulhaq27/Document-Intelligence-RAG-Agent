"""Upload validation and text extraction.

This module only checks files and pulls raw text out of them. It does not
clean text, store files, or detect duplicates; other modules do that.
"""

import hashlib
from dataclasses import dataclass, field
from pathlib import PurePath
import pymupdf
import hashlib
import re
from dataclasses import dataclass, field

SUPPORTED_EXTENSIONS = {".pdf", ".txt"}
_LINE_END_HYPHEN = re.compile(r"(\w)-\n(\w)")

class IngestionError(Exception):
    """A file was rejected. `message` is safe to show to the user."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class PageText:
    page_number: int | None  # 1-based for PDFs; None for TXT files
    text: str


@dataclass(frozen=True)
class ExtractionResult:
    pages: list[PageText]
    page_count: int
    skipped_pages: list[int] = field(default_factory=list)
    encoding: str | None = None  # TXT only
    warnings: list[str] = field(default_factory=list)


def validate_upload(file_bytes: bytes, filename: str, max_bytes: int) -> str:
    """Check size, extension and basic content. Return '.pdf' or '.txt'."""
    if len(file_bytes) == 0:
        raise IngestionError("empty", "The file is empty.")

    if len(file_bytes) > max_bytes:
        limit_mb = max_bytes / (1024 * 1024)
        raise IngestionError("too_large", f"The file is larger than {limit_mb:g} MB.")

    extension = PurePath(filename).suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        raise IngestionError("unsupported_type", "Only .pdf and .txt files are supported.")

    if extension == ".pdf" and b"%PDF-" not in file_bytes[:1024]:
        raise IngestionError("corrupt", "The file has a .pdf extension but is not a PDF.")

    return extension


def compute_sha256(file_bytes: bytes) -> str:
    """Return the SHA-256 fingerprint of the file, used to detect duplicates."""
    return hashlib.sha256(file_bytes).hexdigest()


def count_meaningful_chars(text: str) -> int:
    """Count letters and digits, ignoring whitespace and punctuation."""
    return sum(1 for char in text if char.isalnum())

def block_to_paragraph(block_text: str) -> str:
    """Turn one PyMuPDF text block into a single clean paragraph.

    Line breaks inside a block are visual wrapping, not sentence ends, so
    they become spaces. A hyphen at a line end joins the word back together.
    """
    joined = _LINE_END_HYPHEN.sub(r"\1\2", block_text)
    return " ".join(joined.split())


def page_to_text(page: pymupdf.Page) -> str:
    """Rebuild a page's text with one blank line between paragraphs.

    The blank lines let the chunker split on paragraph boundaries first.
    """
    paragraphs = []
    for block in page.get_text("blocks"):
        block_text, block_type = block[4], block[6]
        if block_type != 0:  # 1 means an image block
            continue
        paragraph = block_to_paragraph(block_text)
        if paragraph:
            paragraphs.append(paragraph)
    return "\n\n".join(paragraphs)

def extract_pdf(file_bytes: bytes, min_page_chars: int) -> ExtractionResult:
    """Extract text page by page. Skip pages that have almost no text."""
    try:
        document = pymupdf.open(stream=file_bytes, filetype="pdf")
    except pymupdf.FileDataError:
        # EmptyFileError is a subclass, so it is caught here too.
        raise IngestionError("corrupt", "The PDF is damaged or unreadable.") from None

    with document:
        if document.needs_pass:
            raise IngestionError("encrypted", "The PDF is password-protected.")

        pages: list[PageText] = []
        skipped_pages: list[int] = []
        for page in document:
            page_number = page.number + 1  # PyMuPDF counts from 0
            text = page_to_text(page)  
            if count_meaningful_chars(text) < min_page_chars:
                skipped_pages.append(page_number)
            else:
                pages.append(PageText(page_number=page_number, text=text))

        page_count = document.page_count

    if not pages:
        raise IngestionError(
            "no_text",
            "No extractable text was found. The PDF may be scanned; OCR is not supported.",
        )

    warnings = []
    if skipped_pages:
        page_list = ", ".join(str(number) for number in skipped_pages)
        warnings.append(f"Pages with no extractable text were skipped: {page_list}.")

    return ExtractionResult(
        pages=pages,
        page_count=page_count,
        skipped_pages=skipped_pages,
        warnings=warnings,
    )


def extract_txt(file_bytes: bytes) -> ExtractionResult:
    """Decode a text file as UTF-8, falling back to Windows-1252."""
    if b"\x00" in file_bytes:
        raise IngestionError(
            "undecodable",
            "The file is not plain text (it may be UTF-16 or binary). Save it as UTF-8.",
        )

    warnings = []
    try:
        text = file_bytes.decode("utf-8-sig")  # utf-8-sig also removes a BOM
        encoding = "utf-8"
    except UnicodeDecodeError:
        try:
            text = file_bytes.decode("cp1252")
        except UnicodeDecodeError:
            raise IngestionError(
                "undecodable", "The text encoding is not supported. Save it as UTF-8."
            ) from None
        encoding = "cp1252"
        warnings.append(
            "The file is not UTF-8 and was read as Windows-1252. Check that the text looks right."
        )

    if not text.strip():
        raise IngestionError("no_text", "The text file contains no text.")

    return ExtractionResult(
        pages=[PageText(page_number=None, text=text)],
        page_count=1,
        encoding=encoding,
        warnings=warnings,
    )