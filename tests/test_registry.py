import pytest

from app.registry import DELETING, PROCESSING, READY, DuplicateDocumentError, Registry


@pytest.fixture
def registry(tmp_path):
    return Registry(tmp_path / "registry.db")


def add(registry, document_id="doc-1", sha256="aaa"):
    registry.create(document_id, "notes.pdf", ".pdf", sha256, 1234)


def test_new_document_starts_as_processing(registry):
    add(registry)

    record = registry.get("doc-1")

    assert record is not None
    assert record.status == PROCESSING
    assert record.filename == "notes.pdf"
    assert record.page_count is None
    assert record.skipped_pages == []


def test_mark_ready_saves_the_results(registry):
    add(registry)

    registry.mark_ready("doc-1", page_count=5, chunk_count=12, skipped_pages=[2, 4], encoding=None)

    record = registry.get("doc-1")
    assert record.status == READY
    assert record.page_count == 5
    assert record.chunk_count == 12
    assert record.skipped_pages == [2, 4]


def test_same_content_is_rejected_even_with_another_name(registry):
    add(registry, "doc-1", sha256="same")

    with pytest.raises(DuplicateDocumentError):
        registry.create("doc-2", "renamed.pdf", ".pdf", "same", 1234)

    assert len(registry.list_documents()) == 1


def test_same_name_with_different_content_is_allowed(registry):
    add(registry, "doc-1", sha256="one")
    add(registry, "doc-2", sha256="two")

    assert len(registry.list_documents()) == 2


def test_find_by_hash(registry):
    add(registry, sha256="abc")

    assert registry.find_by_hash("abc").document_id == "doc-1"
    assert registry.find_by_hash("missing") is None


def test_deleting_status_then_remove(registry):
    add(registry)

    registry.mark_deleting("doc-1")
    assert registry.get("doc-1").status == DELETING

    registry.remove("doc-1")
    assert registry.get("doc-1") is None


def test_removed_content_can_be_uploaded_again(registry):
    add(registry, "doc-1", sha256="abc")
    registry.remove("doc-1")

    add(registry, "doc-2", sha256="abc")

    assert registry.get("doc-2") is not None


def test_records_survive_reopening_the_database(tmp_path):
    first = Registry(tmp_path / "registry.db")
    first.create("doc-1", "a.txt", ".txt", "abc", 10)
    first.mark_ready("doc-1", 1, 3, [], "utf-8")

    second = Registry(tmp_path / "registry.db")

    assert second.get("doc-1").encoding == "utf-8"


def test_a_quote_in_a_filename_is_just_text(registry):
    # Values go in as parameters, never pasted into the SQL (no SQL injection).
    registry.create("doc-1", "x'); DROP TABLE documents;--.txt", ".txt", "abc", 10)

    assert registry.get("doc-1").filename == "x'); DROP TABLE documents;--.txt"
