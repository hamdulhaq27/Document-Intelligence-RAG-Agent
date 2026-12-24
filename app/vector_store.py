"""Saves chunks and their vectors in Chroma, and finds the closest ones."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import chromadb
import numpy as np
from numpy.typing import NDArray

from app.chunking import Chunk


class ModelMismatchError(Exception):
    """The saved vectors were made by a different embedding model."""


@dataclass(frozen=True)
class SearchResult:
    chunk_id: str
    document_id: str
    filename: str
    text: str
    page_start: int | None  # None for TXT files
    page_end: int | None
    similarity: float  # higher is better


class VectorStore:
    def __init__(self, folder: Path, embedding_model: str):
        # Any, because Chroma's type hints leave out close().
        self._client: Any = chromadb.PersistentClient(path=folder)
        self._collection = self._client.get_or_create_collection(
            "chunks",
            configuration={"hnsw": {"space": "cosine"}},
            metadata={"embedding_model": embedding_model},
            embedding_function=None,  # we always pass our own vectors
        )
        # An existing collection keeps the model name it was created with.
        saved_model = (self._collection.metadata or {}).get("embedding_model")
        if saved_model != embedding_model:
            raise ModelMismatchError(
                f"Saved vectors use {saved_model}, but the app is set to {embedding_model}. "
                "Switch the setting back or re-index every document."
            )

    def add_chunks(
        self, document_id: str, filename: str, chunks: list[Chunk], vectors: NDArray[np.float32]
    ) -> None:
        """Save a document's chunks. `vectors` must be in the same order."""
        batch_size = self._client.get_max_batch_size()
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            self._collection.add(
                ids=[f"{document_id}-{chunk.index}" for chunk in batch],
                embeddings=vectors[start : start + batch_size],
                documents=[chunk.text for chunk in batch],
                metadatas=[_to_metadata(document_id, filename, chunk) for chunk in batch],
            )

    def search(
        self, vector: NDArray[np.float32], top_k: int, document_ids: list[str] | None = None
    ) -> list[SearchResult]:
        """Return the `top_k` closest chunks, best first."""
        only_these: Any = None
        if document_ids is not None:
            only_these = {"document_id": {"$in": document_ids}}
        found: Any = self._collection.query(
            query_embeddings=vector.reshape(1, -1),  # Chroma expects a list of questions
            n_results=top_k,
            where=only_these,
        )
        # [0] because we asked one question.
        rows = zip(
            found["ids"][0],
            found["documents"][0],
            found["metadatas"][0],
            found["distances"][0],
            strict=True,
        )
        return [
            SearchResult(
                chunk_id=chunk_id,
                document_id=metadata["document_id"],
                filename=metadata["filename"],
                text=text,
                page_start=metadata.get("page_start"),
                page_end=metadata.get("page_end"),
                similarity=1 - distance,  # Chroma returns distance: lower is better
            )
            for chunk_id, text, metadata, distance in rows
        ]

    def delete_document(self, document_id: str) -> None:
        """Remove every chunk of one document."""
        self._collection.delete(where={"document_id": document_id})

    def close(self) -> None:
        """Release Chroma's memory and open files. The store can't be used afterwards."""
        self._client.close()


def _to_metadata(document_id: str, filename: str, chunk: Chunk) -> dict[str, str | int]:
    metadata: dict[str, str | int] = {"document_id": document_id, "filename": filename}
    # Chroma does not accept None, so TXT chunks simply have no page fields.
    if chunk.page_start is not None and chunk.page_end is not None:
        metadata["page_start"] = chunk.page_start
        metadata["page_end"] = chunk.page_end
    return metadata
