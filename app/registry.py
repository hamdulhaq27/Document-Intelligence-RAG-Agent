"""A small SQLite list of every uploaded document and its status.

Chroma holds the chunks, but it cannot answer "which files did I upload?"
or "is this file already here?". This list can.
"""

import json
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

PROCESSING = "processing"  # being read, chunked and embedded
READY = "ready"  # can be searched
DELETING = "deleting"  # removal started but not finished

_COLUMNS = (
    "document_id, filename, file_type, sha256, size_bytes, status, page_count, "
    "chunk_count, skipped_pages, encoding, uploaded_at"
)


class DuplicateDocumentError(Exception):
    """A file with the same content was already uploaded."""


@dataclass(frozen=True)
class DocumentRecord:
    document_id: str
    filename: str
    file_type: str  # ".pdf" or ".txt"
    sha256: str
    size_bytes: int
    status: str
    page_count: int | None
    chunk_count: int | None
    skipped_pages: list[int]
    encoding: str | None  # TXT only
    uploaded_at: str  # UTC, ISO format


class Registry:
    def __init__(self, db_path: Path):
        self._db_path = db_path
        db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.execute(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    document_id   TEXT PRIMARY KEY,
                    filename      TEXT NOT NULL,
                    file_type     TEXT NOT NULL,
                    sha256        TEXT NOT NULL UNIQUE,
                    size_bytes    INTEGER NOT NULL,
                    status        TEXT NOT NULL,
                    page_count    INTEGER,
                    chunk_count   INTEGER,
                    skipped_pages TEXT NOT NULL DEFAULT '[]',
                    encoding      TEXT,
                    uploaded_at   TEXT NOT NULL
                )
                """
            )

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        # A new connection per call keeps things simple and safe when Streamlit
        # runs our code on different threads. The `with` block commits or rolls back.
        with closing(sqlite3.connect(self._db_path)) as db, db:
            yield db

    def create(
        self, document_id: str, filename: str, file_type: str, sha256: str, size_bytes: int
    ) -> None:
        """Add a new document with status 'processing'."""
        uploaded_at = datetime.now(UTC).isoformat(timespec="seconds")
        try:
            with self._connect() as db:
                db.execute(
                    "INSERT INTO documents (document_id, filename, file_type, sha256, "
                    "size_bytes, status, uploaded_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (document_id, filename, file_type, sha256, size_bytes, PROCESSING, uploaded_at),
                )
        except sqlite3.IntegrityError:
            # The only rule that can break is the UNIQUE fingerprint (new ids are random).
            raise DuplicateDocumentError("This file was already uploaded.") from None

    def mark_ready(
        self,
        document_id: str,
        page_count: int,
        chunk_count: int,
        skipped_pages: list[int],
        encoding: str | None,
    ) -> None:
        with self._connect() as db:
            db.execute(
                "UPDATE documents SET status = ?, page_count = ?, chunk_count = ?, "
                "skipped_pages = ?, encoding = ? WHERE document_id = ?",
                (READY, page_count, chunk_count, json.dumps(skipped_pages), encoding, document_id),
            )

    def mark_deleting(self, document_id: str) -> None:
        with self._connect() as db:
            db.execute(
                "UPDATE documents SET status = ? WHERE document_id = ?", (DELETING, document_id)
            )

    def remove(self, document_id: str) -> None:
        with self._connect() as db:
            db.execute("DELETE FROM documents WHERE document_id = ?", (document_id,))

    def get(self, document_id: str) -> DocumentRecord | None:
        with self._connect() as db:
            row = db.execute(
                f"SELECT {_COLUMNS} FROM documents WHERE document_id = ?", (document_id,)
            ).fetchone()
        return _to_record(row) if row else None

    def find_by_hash(self, sha256: str) -> DocumentRecord | None:
        with self._connect() as db:
            row = db.execute(
                f"SELECT {_COLUMNS} FROM documents WHERE sha256 = ?", (sha256,)
            ).fetchone()
        return _to_record(row) if row else None

    def list_documents(self) -> list[DocumentRecord]:
        """Return every document, newest first."""
        with self._connect() as db:
            rows = db.execute(
                f"SELECT {_COLUMNS} FROM documents ORDER BY uploaded_at DESC, document_id"
            ).fetchall()
        return [_to_record(row) for row in rows]


def _to_record(row: tuple[Any, ...]) -> DocumentRecord:
    return DocumentRecord(
        document_id=row[0],
        filename=row[1],
        file_type=row[2],
        sha256=row[3],
        size_bytes=row[4],
        status=row[5],
        page_count=row[6],
        chunk_count=row[7],
        skipped_pages=json.loads(row[8]),
        encoding=row[9],
        uploaded_at=row[10],
    )
