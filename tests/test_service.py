"""Tests for app/service.py.

They use a fake embedder, so no 133 MB model is loaded and each test runs in
milliseconds. The registry, vector store and upload folder are real.
"""

import hashlib

import numpy as np
import pymupdf
import pytest

from app import config
from app.ingestion import IngestionError
from app.registry import DELETING, PROCESSING, DuplicateDocumentError, Registry
from app.service import DocumentService
from app.vector_store import VectorStore

TEXT = b"Refunds are issued within 14 days of purchase. Shipping takes five days."


class FakeEmbedder:
    """Gives every text a small fixed vector made from its hash."""

    def embed_documents(self, texts):
        rows = [list(hashlib.sha256(t.encode()).digest()[:4]) for t in texts]
        return np.array(rows, dtype=np.float32) + 1  # +1 avoids an all-zero vector


class BrokenEmbedder:
    def embed_documents(self, texts):
        raise RuntimeError("model crashed")


@pytest.fixture
def parts(tmp_path):
    return {
        "registry": Registry(tmp_path / "registry.db"),
        "store": VectorStore(tmp_path / "chroma", "fake-model"),
        "upload_dir": tmp_path / "uploads",
    }


@pytest.fixture
def service(parts):
    return DocumentService(embedder=FakeEmbedder(), **parts)


def saved_files(parts):
    folder = parts["upload_dir"]
    return list(folder.iterdir()) if folder.exists() else []


def chunks_in_store(parts):
    # Ask for more results than can exist; the vector does not matter here.
    return parts["store"].search(np.ones(4, dtype=np.float32), top_k=100)


def make_pdf(text: str) -> bytes:
    document = pymupdf.open()
    document.new_page().insert_text((72, 72), text, fontsize=11)
    return document.tobytes()


def test_ingest_saves_everything(service, parts):
    result = service.ingest(TEXT, "policy.txt")

    record = parts["registry"].get(result.document_id)
    assert record.status == "ready"
    assert record.chunk_count == result.chunk_count == 1
    assert record.encoding == "utf-8"
    found = chunks_in_store(parts)
    assert [c.filename for c in found] == ["policy.txt"]
    assert found[0].document_id == result.document_id


def test_original_file_is_saved_under_the_random_id(service, parts):
    result = service.ingest(TEXT, "policy.txt")

    files = saved_files(parts)
    assert [f.name for f in files] == [f"{result.document_id}.txt"]
    assert files[0].read_bytes() == TEXT


def test_a_pdf_keeps_its_page_numbers(service, parts):
    service.ingest(make_pdf("Refunds are issued within 14 days of purchase."), "p.pdf")

    found = chunks_in_store(parts)
    assert (found[0].page_start, found[0].page_end) == (1, 1)


def test_folder_parts_are_removed_from_the_filename(service, parts):
    result = service.ingest(TEXT, "../../evil.txt")

    assert result.filename == "evil.txt"
    assert parts["registry"].get(result.document_id).filename == "evil.txt"
    assert [f.name for f in saved_files(parts)] == [f"{result.document_id}.txt"]


def test_the_same_file_twice_is_rejected_and_adds_nothing(service, parts):
    service.ingest(TEXT, "policy.txt")

    with pytest.raises(DuplicateDocumentError):
        service.ingest(TEXT, "renamed.txt")

    assert len(parts["registry"].list_documents()) == 1
    assert len(saved_files(parts)) == 1
    assert len(chunks_in_store(parts)) == 1


@pytest.mark.parametrize(
    ("file_bytes", "filename", "code"),
    [
        (b"", "empty.txt", "empty"),
        (b"MZ not a document", "program.exe", "unsupported_type"),
        (b"   \n  ", "blank.txt", "no_text"),
        (b"not a pdf at all", "fake.pdf", "corrupt"),
    ],
)
def test_rejected_files_leave_no_trace(service, parts, file_bytes, filename, code):
    with pytest.raises(IngestionError) as error:
        service.ingest(file_bytes, filename)

    assert error.value.code == code
    assert parts["registry"].list_documents() == []
    assert saved_files(parts) == []
    assert chunks_in_store(parts) == []


def test_a_file_over_the_size_limit_is_rejected(service, monkeypatch):
    monkeypatch.setattr(config, "MAX_UPLOAD_BYTES", 10)

    with pytest.raises(IngestionError) as error:
        service.ingest(TEXT, "policy.txt")

    assert error.value.code == "too_large"


def test_a_failure_halfway_undoes_everything(parts):
    broken = DocumentService(embedder=BrokenEmbedder(), **parts)

    with pytest.raises(RuntimeError, match="model crashed"):
        broken.ingest(TEXT, "policy.txt")

    assert parts["registry"].list_documents() == []
    assert saved_files(parts) == []
    assert chunks_in_store(parts) == []


def test_the_same_file_can_be_uploaded_after_a_failure(service, parts):
    broken = DocumentService(embedder=BrokenEmbedder(), **parts)
    with pytest.raises(RuntimeError):
        broken.ingest(TEXT, "policy.txt")

    result = service.ingest(TEXT, "policy.txt")

    assert parts["registry"].get(result.document_id).status == "ready"


def test_an_interrupted_upload_is_cleaned_up_by_the_next_try(service, parts):
    # Simulate a crash: a 'processing' row exists, and nothing else was saved.
    sha256 = hashlib.sha256(TEXT).hexdigest()
    parts["registry"].create("old-crash", "policy.txt", ".txt", sha256, len(TEXT))
    assert parts["registry"].get("old-crash").status == PROCESSING

    result = service.ingest(TEXT, "policy.txt")

    assert parts["registry"].get("old-crash") is None
    assert [d.document_id for d in parts["registry"].list_documents()] == [result.document_id]


def test_delete_removes_chunks_file_and_row(service, parts):
    result = service.ingest(TEXT, "policy.txt")

    service.delete_document(result.document_id)

    assert parts["registry"].get(result.document_id) is None
    assert saved_files(parts) == []
    assert chunks_in_store(parts) == []


def test_delete_only_touches_the_chosen_document(service, parts):
    keep = service.ingest(TEXT, "keep.txt")
    remove = service.ingest(b"Shipping takes five days to most cities.", "remove.txt")

    service.delete_document(remove.document_id)

    assert [d.document_id for d in parts["registry"].list_documents()] == [keep.document_id]
    assert [c.document_id for c in chunks_in_store(parts)] == [keep.document_id]


def test_deleting_twice_is_fine_and_the_file_can_come_back(service):
    result = service.ingest(TEXT, "policy.txt")

    service.delete_document(result.document_id)
    service.delete_document(result.document_id)

    assert service.ingest(TEXT, "policy.txt").chunk_count == 1


def test_an_interrupted_delete_is_finished_by_a_new_upload(service, parts):
    result = service.ingest(TEXT, "policy.txt")
    parts["registry"].mark_deleting(result.document_id)  # crash after this step

    new = service.ingest(TEXT, "policy.txt")

    assert parts["registry"].get(result.document_id) is None
    assert parts["registry"].get(new.document_id).status != DELETING
    assert len(chunks_in_store(parts)) == 1


def test_a_legacy_encoding_gives_a_warning(service):
    result = service.ingest("Caf\u00e9 refunds take 14 days.".encode("cp1252"), "old.txt")

    assert any("Windows-1252" in warning for warning in result.warnings)


def test_a_document_with_too_many_chunks_is_rejected_before_embedding(parts, monkeypatch):
    monkeypatch.setattr(config, "MAX_CHUNKS_PER_DOCUMENT", 2)
    # This embedder crashes when used, so the test also proves it was never called.
    service = DocumentService(embedder=BrokenEmbedder(), **parts)

    with pytest.raises(IngestionError) as error:
        service.ingest(b"One sentence about refunds. " * 200, "long.txt")

    assert error.value.code == "too_long"
    assert parts["registry"].list_documents() == []
    assert saved_files(parts) == []


def test_a_visit_cannot_hold_more_documents_than_the_limit(service, parts, monkeypatch):
    monkeypatch.setattr(config, "MAX_DOCUMENTS_PER_VISIT", 2)
    first = service.ingest(b"The first document is about refunds.", "one.txt")
    service.ingest(b"The second document is about shipping.", "two.txt")

    with pytest.raises(IngestionError) as error:
        service.ingest(b"The third document is about returns.", "three.txt")
    assert error.value.code == "too_many_documents"

    # Deleting one makes room again.
    service.delete_document(first.document_id)
    service.ingest(b"The third document is about returns.", "three.txt")
    assert len(parts["registry"].list_documents()) == 2
