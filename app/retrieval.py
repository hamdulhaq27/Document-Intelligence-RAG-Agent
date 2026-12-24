"""Finds the chunks that may answer a question, and decides if there are enough."""

import logging
from dataclasses import dataclass

from app.embeddings import Embedder
from app.vector_store import SearchResult, VectorStore

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RetrievalResult:
    candidates: list[SearchResult]  # everything found, best first; for debugging
    evidence: list[SearchResult]  # the candidates that are similar enough to use

    @property
    def has_evidence(self) -> bool:
        return bool(self.evidence)


def retrieve(
    question: str,
    embedder: Embedder,
    store: VectorStore,
    top_k: int,
    min_similarity: float,
    document_ids: list[str] | None = None,
) -> RetrievalResult:
    """Find the `top_k` closest chunks, then keep those at or above `min_similarity`.

    This is Gate A. If nothing is similar enough, `has_evidence` is False and
    the caller must not ask the language model to answer.
    """
    if not question.strip():
        raise ValueError("The question is empty.")
    if top_k < 1:
        raise ValueError("top_k must be at least 1.")
    if document_ids is not None and not document_ids:
        return RetrievalResult(candidates=[], evidence=[])  # no documents to search in

    candidates = store.search(embedder.embed_query(question), top_k, document_ids)
    evidence = [chunk for chunk in candidates if chunk.similarity >= min_similarity]

    # Log ids and scores only. The question, filename and chunk text may be private.
    logger.info(
        "Retrieved %d chunks, %d above %.2f: %s",
        len(candidates),
        len(evidence),
        min_similarity,
        ", ".join(f"{chunk.chunk_id}={chunk.similarity:.3f}" for chunk in candidates) or "none",
    )
    return RetrievalResult(candidates=candidates, evidence=evidence)
