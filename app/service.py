"""Adds and removes documents by running every step in the right order.

The other modules each do one job. This one decides the order, and undoes
the earlier steps when a later step fails, so nothing is left half-saved.
"""

import logging
import uuid
from dataclasses import dataclass
from pathlib import Path, PurePath

from app import config
from app.chunking import chunk_pages, remove_repeated_edges
from app.embeddings import Embedder
from app.ingestion import (
    ExtractionResult,
    IngestionError,
    compute_sha256,
    extract_pdf,
    extract_txt,
    validate_upload,
)
from app.registry import READY, DuplicateDocumentError, Registry
from app.vector_store import VectorStore

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class IngestResult:
    document_id: str
    filename: str
    page_count: int
    chunk_count: int
    skipped_pages: list[int]
    warnings: list[str]


class DocumentService:
    def __init__(
        self, registry: Registry, store: VectorStore, embedder: Embedder, upload_dir: Path
    ):
        self._registry = registry
        self._store = store
        self._embedder = embedder
        self._upload_dir = upload_dir

    def ingest(self, file_bytes: bytes, filename: str) -> IngestResult:
        """Check, read, chunk, embed and save one uploaded file."""
        # Keep only the last part of the name, so "../../x.txt" becomes "x.txt".
        # The name is shown on screen and never used as a path on disk.
        display_name = PurePath(filename).name

        # 1. Reject bad or duplicate files before doing any expensive work.
        extension = validate_upload(file_bytes, display_name, config.MAX_UPLOAD_BYTES)
        sha256 = compute_sha256(file_bytes)
        self._reject_duplicate(sha256)
        if len(self._registry.list_documents()) >= config.MAX_DOCUMENTS_PER_VISIT:
            raise IngestionError(
                "too_many_documents",
                f"You can add up to {config.MAX_DOCUMENTS_PER_VISIT} documents. "
                "Delete one to add another.",
            )

        # 2. Read and chunk. Nothing is saved yet, so a rejected file leaves no trace.
        if extension == ".pdf":
            extraction: ExtractionResult = extract_pdf(file_bytes, config.MIN_PAGE_CHARS)
        else:
            extraction = extract_txt(file_bytes)
        pages = remove_repeated_edges(extraction.pages)
        chunks = chunk_pages(pages, config.CHUNK_SIZE, config.CHUNK_OVERLAP)
        if not chunks:
            raise IngestionError("no_text", "No text was left after removing headers and footers.")
        if len(chunks) > config.MAX_CHUNKS_PER_DOCUMENT:
            # Embedding is the slow step, so stop here, before it starts.
            raise IngestionError(
                "too_long", "This document has too much text. Try splitting it into smaller files."
            )

        # 3. Save. From here on, any failure must undo what was already saved.
        document_id = uuid.uuid4().hex
        self._registry.create(document_id, display_name, extension, sha256, len(file_bytes))
        try:
            self._upload_dir.mkdir(parents=True, exist_ok=True)
            (self._upload_dir / f"{document_id}{extension}").write_bytes(file_bytes)
            vectors = self._embedder.embed_documents([chunk.text for chunk in chunks])
            self._store.add_chunks(document_id, display_name, chunks, vectors)
            self._registry.mark_ready(
                document_id,
                page_count=extraction.page_count,
                chunk_count=len(chunks),
                skipped_pages=extraction.skipped_pages,
                encoding=extraction.encoding,
            )
        except Exception:
            # Log the id and the error, never the document's text.
            logger.exception("Ingest failed for document %s; undoing it", document_id)
            self._undo(document_id)
            raise

        logger.info("Ingested document %s with %d chunks", document_id, len(chunks))
        return IngestResult(
            document_id=document_id,
            filename=display_name,
            page_count=extraction.page_count,
            chunk_count=len(chunks),
            skipped_pages=extraction.skipped_pages,
            warnings=extraction.warnings,
        )

    def delete_document(self, document_id: str) -> None:
        """Remove a document's chunks, saved file and registry row."""
        if self._registry.get(document_id) is None:
            return  # already gone: deleting twice is not an error
        # Marked first, so a crash halfway leaves a visible 'deleting' row to retry.
        self._registry.mark_deleting(document_id)
        self._remove_everything(document_id)
        logger.info("Deleted document %s", document_id)

    def _reject_duplicate(self, sha256: str) -> None:
        existing = self._registry.find_by_hash(sha256)
        if existing is None:
            return
        if existing.status == READY:
            raise DuplicateDocumentError(f"This file was already uploaded as {existing.filename}.")
        # An earlier upload or delete was interrupted. Finish cleaning it, then go on.
        logger.warning("Cleaning up unfinished document %s", existing.document_id)
        self._remove_everything(existing.document_id)

    def _undo(self, document_id: str) -> None:
        try:
            self._remove_everything(document_id)
        except Exception:
            # Keep the original error visible. The row stays 'processing', and the
            # next upload of the same file will clean it up.
            logger.exception("Could not undo document %s", document_id)

    def _remove_everything(self, document_id: str) -> None:
        self._store.delete_document(document_id)
        for saved_file in self._upload_dir.glob(f"{document_id}.*"):
            saved_file.unlink(missing_ok=True)
        self._registry.remove(document_id)  # last, so a crash above can be retried
