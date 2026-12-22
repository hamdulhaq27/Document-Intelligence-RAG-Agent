"""Tests for app/ingestion.py.

PDFs are generated in memory with PyMuPDF, so no binary test files are
committed and each test shows exactly what its input contains.
"""

import pymupdf
import pytest

from app.ingestion import (
    IngestionError,
    block_to_paragraph,
    compute_sha256,
    extract_pdf,
    extract_txt,
    validate_upload,
)

MIN_CHARS = 20
ONE_MB = 1024 * 1024
LONG_TEXT = "Retrieval augmented generation grounds answers in documents."


def make_pdf(page_texts: list[str], password: str | None = None) -> bytes:
    """Build a PDF with one page per string. An empty string makes a blank page."""
    document = pymupdf.open()
    for text in page_texts:
        page = document.new_page()
        if text:
            page.insert_text((72, 72), text, fontsize=11)
    if password:
        return document.tobytes(
            encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw=password, owner_pw=password
        )
    return document.tobytes()


# ---------- validate_upload ----------


def test_accepts_pdf_and_txt():
    assert validate_upload(make_pdf([LONG_TEXT]), "report.pdf", ONE_MB) == ".pdf"
    assert validate_upload(b"hello", "notes.txt", ONE_MB) == ".txt"


def test_extension_check_ignores_letter_case():
    assert validate_upload(make_pdf([LONG_TEXT]), "REPORT.PDF", ONE_MB) == ".pdf"


@pytest.mark.parametrize(
    ("file_bytes", "filename", "max_bytes", "expected_code"),
    [
        (b"", "empty.txt", ONE_MB, "empty"),
        (b"x" * 101, "big.txt", 100, "too_large"),
        (b"hello", "slides.docx", ONE_MB, "unsupported_type"),
        (b"hello", "no_extension", ONE_MB, "unsupported_type"),
        (b"just text, renamed", "fake.pdf", ONE_MB, "corrupt"),
    ],
)
def test_rejects_invalid_uploads(file_bytes, filename, max_bytes, expected_code):
    with pytest.raises(IngestionError) as error:
        validate_upload(file_bytes, filename, max_bytes)
    assert error.value.code == expected_code


def test_file_exactly_at_limit_is_accepted():
    assert validate_upload(b"x" * 100, "edge.txt", 100) == ".txt"


# ---------- compute_sha256 ----------


def test_sha256_is_stable_and_content_based():
    assert compute_sha256(b"abc") == compute_sha256(b"abc")
    assert compute_sha256(b"abc") != compute_sha256(b"abd")
    assert len(compute_sha256(b"abc")) == 64


# ---------- extract_pdf ----------


def test_pdf_pages_keep_one_based_page_numbers():
    result = extract_pdf(
        make_pdf(["First page. " + LONG_TEXT, "Second page. " + LONG_TEXT]), MIN_CHARS
    )
    assert result.page_count == 2
    assert [page.page_number for page in result.pages] == [1, 2]
    assert "First page" in result.pages[0].text
    assert "Second page" in result.pages[1].text
    assert result.skipped_pages == []
    assert result.warnings == []


def test_pdf_textless_pages_are_skipped_and_reported():
    # Pages 2 and 3 imitate scans: blank, or only a printed page number.
    result = extract_pdf(make_pdf([LONG_TEXT, "", "3", LONG_TEXT]), MIN_CHARS)
    assert result.page_count == 4
    assert [page.page_number for page in result.pages] == [1, 4]
    assert result.skipped_pages == [2, 3]
    assert "2, 3" in result.warnings[0]


def test_pdf_with_no_text_at_all_fails():
    with pytest.raises(IngestionError) as error:
        extract_pdf(make_pdf(["", "2"]), MIN_CHARS)
    assert error.value.code == "no_text"


def test_encrypted_pdf_is_rejected():
    with pytest.raises(IngestionError) as error:
        extract_pdf(make_pdf([LONG_TEXT], password="secret"), MIN_CHARS)
    assert error.value.code == "encrypted"


@pytest.mark.parametrize("file_bytes", [b"", b"%PDF-1.7 truncated garbage"])
def test_corrupt_pdf_is_rejected(file_bytes):
    with pytest.raises(IngestionError) as error:
        extract_pdf(file_bytes, MIN_CHARS)
    assert error.value.code == "corrupt"


# ---------- extract_txt ----------


def test_utf8_text_is_read_as_one_unit():
    result = extract_txt("Café notes about RAG.".encode())
    assert result.pages[0].text == "Café notes about RAG."
    assert result.pages[0].page_number is None
    assert result.encoding == "utf-8"
    assert result.warnings == []


def test_utf8_bom_is_removed():
    result = extract_txt("\ufeffHello".encode("utf-8"))
    assert result.pages[0].text == "Hello"


def test_windows_1252_falls_back_with_warning():
    result = extract_txt("Café – naïve".encode("cp1252"))
    assert result.pages[0].text == "Café – naïve"
    assert result.encoding == "cp1252"
    assert len(result.warnings) == 1


def test_utf16_text_is_rejected():
    with pytest.raises(IngestionError) as error:
        extract_txt("hello".encode("utf-16"))
    assert error.value.code == "undecodable"


def test_whitespace_only_text_is_rejected():
    with pytest.raises(IngestionError) as error:
        extract_txt(b"  \n\t  ")
    assert error.value.code == "no_text"


# ---------- paragraph rebuilding ----------


def test_block_lines_become_one_paragraph():
    assert (
        block_to_paragraph("the existing\ndocument is\nrejected.\n")
        == "the existing document is rejected."
    )


def test_line_end_hyphen_is_joined():
    assert (
        block_to_paragraph("The retrieval sys-\ntem returns chunks.")
        == "The retrieval system returns chunks."
    )


def test_pdf_paragraphs_are_separated_by_blank_lines():
    document = pymupdf.open()
    page = document.new_page()
    page.insert_text((72, 72), "First paragraph wraps onto", fontsize=11)
    page.insert_text((72, 86), "a second line here.", fontsize=11)
    page.insert_text((72, 200), "Second paragraph is far below the first.", fontsize=11)
    result = extract_pdf(document.tobytes(), MIN_CHARS)
    assert result.pages[0].text == (
        "First paragraph wraps onto a second line here.\n\nSecond paragraph is far below the first."
    )
