"""Tests for app/retrieval.py.

A fake embedder gives the question a vector we choose, and the stored chunks
have hand-made vectors, so the right scores are known in advance.
"""

import numpy as np
import pytest

from app.chunking import Chunk
from app.retrieval import retrieve
from app.vector_store import VectorStore

# Cosine similarity of each stored vector with EAST: 1.0, 0.8, 0.6 and 0.0.
EAST = [1.0, 0.0]
FOUR_FIFTHS = [0.8, 0.6]
THREE_FIFTHS = [0.6, 0.8]
NORTH = [0.0, 1.0]


class FakeEmbedder:
    """Always returns EAST as the question's vector."""

    def embed_query(self, question):
        return np.array(EAST, dtype=np.float32)


@pytest.fixture
def store(tmp_path):
    store = VectorStore(tmp_path, "model-a")
    chunks = [Chunk(i, f"chunk {i}", 1, 1) for i in range(4)]
    vectors = np.array([NORTH, THREE_FIFTHS, EAST, FOUR_FIFTHS], dtype=np.float32)
    store.add_chunks("doc1", "a.pdf", chunks, vectors)
    store.add_chunks("doc2", "b.txt", [Chunk(0, "other", None, None)], np.array([EAST]))
    return store


def ask(store, **options):
    settings = {"top_k": 5, "min_similarity": 0.5, "document_ids": None}
    return retrieve("any question", FakeEmbedder(), store, **{**settings, **options})


def test_results_are_best_first(store):
    result = ask(store)

    scores = [chunk.similarity for chunk in result.candidates]
    assert scores == sorted(scores, reverse=True)
    assert scores[0] == pytest.approx(1.0)


def test_top_k_limits_how_many_are_fetched(store):
    assert len(ask(store, top_k=2).candidates) == 2


def test_chunks_below_the_cutoff_are_not_evidence(store):
    result = ask(store, min_similarity=0.7)

    assert [round(c.similarity, 2) for c in result.evidence] == [1.0, 1.0, 0.8]
    assert len(result.candidates) == 5  # the weak ones are still there to inspect


def test_a_chunk_exactly_at_the_cutoff_counts(store):
    # Use a real score as the cutoff, so the test does not depend on rounding.
    weakest_wanted = ask(store).candidates[3]

    result = ask(store, min_similarity=weakest_wanted.similarity)

    assert weakest_wanted.chunk_id in [c.chunk_id for c in result.evidence]


def test_nothing_similar_enough_means_no_evidence(store):
    result = ask(store, min_similarity=1.01)

    assert not result.has_evidence
    assert result.evidence == []
    assert len(result.candidates) == 5


def test_an_empty_store_has_no_evidence(tmp_path):
    result = ask(VectorStore(tmp_path, "model-a"))

    assert not result.has_evidence
    assert result.candidates == []


def test_search_can_be_limited_to_chosen_documents(store):
    result = ask(store, document_ids=["doc2"])

    assert [c.document_id for c in result.candidates] == ["doc2"]


def test_an_empty_document_list_finds_nothing(store):
    # Chroma raises an error for an empty filter, so we return early instead.
    result = ask(store, document_ids=[])

    assert not result.has_evidence


@pytest.mark.parametrize("question", ["", "   ", "\n\t"])
def test_a_blank_question_is_rejected(store, question):
    with pytest.raises(ValueError, match="empty"):
        retrieve(question, FakeEmbedder(), store, top_k=5, min_similarity=0.5)


def test_top_k_below_one_is_rejected(store):
    with pytest.raises(ValueError, match="top_k"):
        ask(store, top_k=0)
