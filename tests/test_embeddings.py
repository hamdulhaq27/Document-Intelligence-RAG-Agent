"""Tests for the embedding model. They run the real model, not a fake one."""

import numpy as np
import pytest

from app import config
from app.embeddings import QUERY_PREFIX, Embedder


@pytest.fixture(scope="session")
def embedder() -> Embedder:
    return Embedder(config.EMBEDDING_MODEL, config.EMBEDDING_REVISION)


def test_each_text_gets_one_vector_of_length_one(embedder):
    vectors = embedder.embed_documents(["Refunds take 14 days.", "Cats purr."])
    assert vectors.shape == (2, 384)
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0)


def test_vector_matches_the_official_library(embedder):
    vector = embedder.embed_documents(["Refunds are accepted within 30 days."])[0]
    # The first four numbers from sentence-transformers 6.3.0 with the same model files.
    assert np.allclose(vector[:4], [-0.0739, -0.0326, 0.0092, 0.0175], atol=1e-3)


def test_similar_meaning_scores_higher_than_unrelated_text(embedder):
    documents = embedder.embed_documents(
        ["You can get your money back during the first month.", "Cats purr when they are happy."]
    )
    money_back, cats = documents @ embedder.embed_query("How do I return a product?")
    assert money_back > cats + 0.1


def test_prefix_is_added_to_questions_but_not_documents(embedder):
    question = "How do refunds work?"
    with_prefix, without_prefix = embedder.embed_documents([QUERY_PREFIX + question, question])
    vector = embedder.embed_query(question)
    assert np.allclose(vector, with_prefix, atol=1e-4)
    assert not np.allclose(vector, without_prefix, atol=1e-2)


def test_batches_keep_order_and_do_not_change_vectors(embedder):
    texts = [f"Fact number {number}. " * (number % 5 + 1) for number in range(40)]
    together = embedder.embed_documents(texts)
    one_by_one = np.stack([embedder.embed_documents([text])[0] for text in texts])
    assert np.allclose(together, one_by_one, atol=1e-4)


def test_text_longer_than_the_model_limit_is_accepted(embedder):
    assert embedder.embed_documents(["refund " * 2000]).shape == (1, 384)


def test_no_text_is_rejected(embedder):
    with pytest.raises(ValueError):
        embedder.embed_documents([])
