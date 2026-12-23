"""Tests for the vector store. Each test uses its own temporary Chroma folder."""

import numpy as np
import pytest

from app.chunking import Chunk
from app.vector_store import ModelMismatchError, SearchResult, VectorStore

# Tiny hand-made vectors, so the right answer is obvious without a real model.
EAST = [1.0, 0.0, 0.0]
NORTH = [0.0, 1.0, 0.0]
MOSTLY_EAST = [0.8, 0.6, 0.0]


def vectors(*rows):
    return np.array(rows, dtype=np.float32)


@pytest.fixture
def store(tmp_path) -> VectorStore:
    store = VectorStore(tmp_path, "model-a")
    store.add_chunks(
        "doc1",
        "policy.pdf",
        [Chunk(0, "Refunds take 14 days.", 1, 1), Chunk(1, "We ship to Lahore.", 1, 2)],
        vectors(EAST, NORTH),
    )
    store.add_chunks("doc2", "notes.txt", [Chunk(0, "A note.", None, None)], vectors(MOSTLY_EAST))
    return store


def test_best_match_comes_first_with_similarity_not_distance(store):
    results = store.search(np.array(EAST, dtype=np.float32), top_k=3)
    assert [result.chunk_id for result in results] == ["doc1-0", "doc2-0", "doc1-1"]
    assert [result.similarity for result in results] == pytest.approx([1.0, 0.8, 0.0], abs=1e-5)


def test_result_carries_everything_a_citation_needs(store):
    [result] = store.search(np.array(NORTH, dtype=np.float32), top_k=1)
    assert result == SearchResult(
        "doc1-1", "doc1", "policy.pdf", "We ship to Lahore.", 1, 2, pytest.approx(1.0)
    )


def test_txt_result_has_no_pages(store):
    [result] = store.search(np.array(EAST, dtype=np.float32), top_k=1, document_ids=["doc2"])
    assert (result.filename, result.page_start, result.page_end) == ("notes.txt", None, None)


def test_deleted_document_is_never_found_again(store):
    store.delete_document("doc1")
    results = store.search(np.array(EAST, dtype=np.float32), top_k=3)
    assert [result.document_id for result in results] == ["doc2"]


def test_chunks_are_still_there_after_reopening_the_folder(store, tmp_path):
    reopened = VectorStore(tmp_path, "model-a")
    assert len(reopened.search(np.array(EAST, dtype=np.float32), top_k=3)) == 3


def test_a_different_embedding_model_is_refused(store, tmp_path):
    with pytest.raises(ModelMismatchError):
        VectorStore(tmp_path, "model-b")


def test_empty_store_returns_nothing(tmp_path):
    store = VectorStore(tmp_path, "model-a")
    assert store.search(np.array(EAST, dtype=np.float32), top_k=3) == []


def test_document_larger_than_one_chroma_batch_is_saved_completely(tmp_path):
    store = VectorStore(tmp_path, "model-a")
    count = 6000  # Chroma accepts at most 5461 at a time
    chunks = [Chunk(index, f"Fact {index}.", 1, 1) for index in range(count)]
    different = np.random.default_rng(seed=0).normal(size=(count, 16)).astype(np.float32)
    store.add_chunks("big", "big.pdf", chunks, different)
    [first] = store.search(different[0], top_k=1)
    [last] = store.search(different[-1], top_k=1)
    assert [first.text, last.text] == ["Fact 0.", "Fact 5999."]
